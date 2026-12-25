"""Changing settings while the server runs: what a model's settings are, and the one reload that may wait or run."""
from __future__ import annotations

import threading
import time

from serve import settings
from serve.adapted import base_of
from serve.engine.errors import ModelBusy


class RouterSettings:
    """The Router's part of /v1/settings. A reload waits, without a time limit, until its model's granted requests have
    left; from the POST until it ends, that model's new requests wait in the router's queue (`_held_back`)."""
    reload = None                                       # {"svc", "changes", "state": "waiting" | "running", "since"}

    def settings_of(self, svc) -> dict:
        """GET /v1/settings: a model's settings, its waiting or running reload, and how its last one went."""
        svc = base_of(svc)
        return {"model": svc.model, "settings": svc.settings_now(), **self.reload_state(svc)}

    def reload_state(self, svc) -> dict:
        svc = base_of(svc)
        with self.cv:
            job = self.reload if self.reload is not None and self.reload["svc"] is svc else None
            now = {"state": job["state"], "settings": dict(job["changes"]), "since": int(job["since"])} if job else None
        return {"reload": now, "last_reload": dict(svc.last_reload) if svc.last_reload else None}

    def change_settings(self, svc, asked: dict) -> bool:
        """POST /v1/settings: every one of `asked` is checked before any is taken. True when all of them hold now, False
        when some wait, for a reload or for the engine's next gap. A second change before the reload starts joins it."""
        svc = base_of(svc)
        want = {name: settings.checked(name, value) for name, value in asked.items()}
        now = {name: value for name, value in want.items() if name not in settings.RELOAD}
        later = {name: value for name, value in want.items() if name in settings.RELOAD}
        replicas = self.replicas_for(svc)
        if later and len(replicas) > 1:
            raise ModelBusy(f"{', '.join(later)}: a pool of GPUs takes this from the config file, at a start")
        with self.settings_lock:                        # the reload's worker takes it to start one: none starts meanwhile
            with self.cv:
                job = self.reload
                if job is not None and (job["state"] == "running" or job["svc"] is not svc):
                    raise ModelBusy(f"{job['svc'].model} is reloading: try again when it is done")
                waiting = job["changes"] if job is not None else {}
            later = {**waiting, **later}
            if later:
                later = settings.differing(svc.engine.spawn[1], later) if hasattr(svc.engine, "reconfigure") else later
            for replica in replicas:
                replica.check_settings(now, later)
            done = all([replica.take_settings(now) for replica in replicas])
            with self.cv:
                if later:
                    self.reload = {"svc": svc, "changes": later, "state": "waiting",
                                   "since": job["since"] if job is not None else time.time()}
                    if job is None:
                        threading.Thread(target=self._reload, daemon=True, name="reload").start()
                elif job is not None:                   # back to what the engine runs with: nothing to reload
                    self.reload = None
                self.cv.notify_all()                    # held requests, and those that wait for one of the slots in use
        return done and not later

    def _reload(self) -> None:
        """Wait for the model's running requests, then start its engine again."""
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.stopping or self.reload is None or self._may_reload())
            with self.settings_lock, self.cv:
                if self.stopping or self.reload is None:
                    self.reload = None
                    self.cv.notify_all()
                    return
                if self._may_reload():
                    job = self.reload
                    job["state"] = "running"
                    svc = self._unloading = job["svc"]  # no swap, unload or sleep overlaps it
                    break
        try:
            if self.cache is not None:
                with self.park_lock:
                    if svc in self.cache:
                        self._evict(svc, "its settings change")
            svc.reload(job["changes"])
        finally:
            with self.cv:
                self.reload = self._unloading = None
                self.cv.notify_all()

    def _may_reload(self) -> bool:
        return not (self.busy[self.reload["svc"]] or self.swap or self._unloading or self._sleep_control or self.slept)
