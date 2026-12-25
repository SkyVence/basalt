"""One engine's settings while the server runs: what they are, the ones taken at once, and the reload with other ones."""
from __future__ import annotations

import time
from pathlib import Path

from serve import settings
from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy, ModelBusy
from serve.engine.flags import flag_value
from serve.engine.vision import model_plan


class ServiceSettings:
    """Service's changeable settings (serve/settings.py names them). They hold until the server ends."""
    engine_arch = None                                  # the engine's name for the model's family
    before_reload = None                                # what the engine last started with, until its new settings did too
    last_reload = None                                  # {"settings", "at", "seconds", "error"} of the last reload

    def settings_now(self) -> dict:
        """{name: {"value", "applies"}} of the settings this model has; a None is the engine's own choice."""
        out = {"speed-limit": (self.speed_limit, "now")}
        if hasattr(self.engine, "limit_slots"):
            out["slots-in-use"] = (self.engine.expected_slots, "now")
        for name in (*settings.ENGINE_NOW, *settings.RELOAD) if hasattr(self.engine, "reconfigure") else ():
            if settings.takes(name, self.engine_arch):
                out[name] = (settings.value_of(self.engine.spawn[1], name), "now" if name in settings.ENGINE_NOW else "reload")
        return {name: {"value": value, "applies": applies} for name, (value, applies) in out.items()}

    def check_settings(self, now: dict, later: dict) -> None:
        """ValueError for a change this model or engine would refuse: `now` on what runs, `later` at the next reload."""
        has = self.settings_now()
        for name in (*now, *later):
            if name not in has:
                raise ValueError(f"{name}: this model has no such setting")
        slots = now.get("slots-in-use")
        most = later.get("max-running") or (1 if "max-running" in later else getattr(self.engine, "own_slots", 1))
        if slots is not None and slots > most:
            raise ValueError(f"slots-in-use: at most {most}, the slots the engine has (max-running)")
        words = {name: value for name, value in {**now, **later}.items() if name not in settings.SERVER_NOW}
        if not words:
            return
        engine_bin, args, _, _, env = self.engine.spawn
        if "model" in words:
            settings.check_model_file(flag_value(args, "--model"), words["model"], self.vision is not None)
        new = settings.changed_args(args, words)
        settings.check_args(new)
        self._plan(engine_bin, new, env)

    @staticmethod
    def _plan(engine_bin: str, args: list[str], env) -> None:
        """ValueError for flags the engine refuses by the model's own rules; nothing is loaded."""
        path = flag_value(args, "--model")
        words = [w for group in settings.engine_groups(args) if group[0] != "--model" for w in group]
        model_plan(engine_bin, path, None, words, env=env)

    def take_settings(self, now: dict) -> bool:
        """The settings that need no reload, checked before. False: the running engine takes its own at its next gap."""
        done, words = True, {name: now[name] for name in settings.ENGINE_NOW if name in now}
        if words:
            done = self._engine_takes(words)
        if "speed-limit" in now:
            self.speed_limit = now["speed-limit"]
        if "slots-in-use" in now:
            self.engine.limit_slots(now["slots-in-use"] or 0)
        return done

    def _engine_takes(self, words: dict) -> bool:
        """The engine's next start has `words`, and a running engine takes them now. ValueError, and nothing changed, when
        it refuses."""
        free = self.fifo.acquire(blocking=False)        # held: a load, or the reply of an engine of one slot, runs
        try:
            if not free and not self.loaded():
                raise ModelBusy("the model is loading: try again shortly")
            if getattr(self.engine, "asleep", False) is True:
                raise ModelBusy("the model is asleep: wake it first")
            before = self.engine.spawn[1]
            self.engine.keep_args(settings.changed_args(before, words))
        finally:
            if free:
                self.fifo.release()
        if not self.loaded():
            return True
        try:
            return self.engine.set_running(words)
        except EngineDied:                              # its next start has them
            return True
        except ValueError:
            self.engine.keep_args(before)
            raise

    def reload(self, changes: dict) -> None:
        """Start the engine again with `changes`; no request runs (the router drained them). An unloaded or sleeping one
        takes them at its next load. `last_reload` says how it went."""
        began = time.time()
        with self.fifo:
            running = self.loaded() and getattr(self.engine, "asleep", False) is not True
            self.last_reload = {"settings": dict(changes), "at": int(began), "seconds": None, "error": None}
            try:
                if running:
                    self.load_kind, self.loading = "weights", True      # until ensure_loaded ends it: a reload is a load
                self.engine.unload()                    # QUIT: the engine writes its conversations to the disk tier
                self._reconfigure(changes)
                if running:
                    print(f"[server] reloading with {', '.join(f'{k}={v}' for k, v in changes.items())}", flush=True)
                    self.ensure_loaded()
                    self.last_reload["seconds"] = round(time.time() - began, 1)
            except (EngineDied, EngineStuck, GpuBusy, OSError, ValueError) as e:
                self.last_reload["error"] = str(e)
                print(f"[server] error: reload: {e}", flush=True)
            finally:
                self.loading = False

    def _reconfigure(self, changes: dict) -> None:
        """The engine's next start has `changes`; what it had goes back if that start fails (`_start_engine`)."""
        args = settings.changed_args(self.engine.spawn[1], changes)
        if where := flag_value(args, "--conversation-cache-dir"):
            Path(where).parent.mkdir(parents=True, exist_ok=True)
        if self.before_reload is None:                  # two reloads of an unloaded engine: the older one is the proven one
            self.before_reload = (self.engine.spawn[1], self.vram_reserve)
        if "vram-reserve-mib" in changes:               # a POST /v1/vram for the old reserve ends with it
            self.vram_reserve = None
        self._use_args(args)

    def _use_args(self, args: list[str]) -> None:
        self.engine.reconfigure(args)
        if self.card is not None:                       # the console's model menu
            shown = {"kv": flag_value(args, "--kv"), "slots": settings.value_of(args, "max-running")}
            self.card = {**{k: v for k, v in self.card.items() if k not in shown}, **{k: v for k, v in shown.items() if v}}

    def _start_engine(self, tries: int | None) -> None:
        """Start the engine. New settings get one try; when it fails, the ones before them start instead."""
        if self.before_reload is not None:
            try:
                self.engine.restart(tries=1)
                self.before_reload = None
                return
            except EngineStartError as e:
                print(f"[server] error: {self.model} did not load with its new settings, the ones before them load again: {e}",
                      flush=True)
                self.last_reload = {**(self.last_reload or {}), "error": str(e)}
                args, self.vram_reserve = self.before_reload
                self.before_reload = None
                self._use_args(args)
        self.engine.restart(tries=tries) if tries else self.engine.restart()
