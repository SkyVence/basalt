"""Settings changed while the server runs: /v1/settings over the real ProcessEngine and router, a fake engine behind them."""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import settings
from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
KEY = "test-key"
FAKE = r'''import json, sys
argv = sys.argv[1:]
def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
if "--gpu-plan" in argv:            # the flags read by the model's rules, nothing loaded
    if arg("--kv") == "refused":
        print("basalt: error: --kv refused: invalid value", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"arch": "qwen4exp", "devices": "0", "cards": []}))
    sys.exit(0)
open(arg("--log") + ".starts", "a").write(" ".join(argv) + "\n")
if arg("--kv") == "unloadable":     # the rules take it, the card does not
    print("basalt load: error: out of memory", file=sys.stderr, flush=True)
    sys.exit(1)
''' + FAKE_BATCH.replace('''    if line == "STATS":''', '''    if line.startswith("SET "):
        open(args[args.index("--log") + 1] + ".set", "a").write(line + "\\n")
        n = line.split()[1]
        print(f"SET {n} ERR not here" if "=4097" in line else f"SET {n} OK", flush=True)
        continue
    if line == "STATS":''').replace('STEP = 0.02', 'STEP = float(arg("--step", "0.005"))').replace(
    'if "--ready" in args else 4096', 'if "--ready" in args else int(arg("--max-context", "4096"))')


def until(what, timeout=20):
    end = time.monotonic() + timeout
    while not what():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.01)


class Values(unittest.TestCase):
    def test_values(self):
        for name, value, want in (("speed-limit", 100, 100.0), ("speed-limit", None, 0.0), ("slots-in-use", 3, 3),
                                  ("slots-in-use", None, None), ("beside-decode-percent", 0, 0), ("max-running", 64, 64),
                                  ("kv", "nvfp4", "nvfp4"), ("drafter", None, None), ("model", "/packs/a.basalt", "/packs/a.basalt")):
            with self.subTest(name, value=value):
                self.assertEqual(settings.checked(name, value), want)

    def test_refused_values(self):
        for name, value in (("api-key", "x"), ("speed-limit", -1), ("speed-limit", "fast"), ("slots-in-use", 0), ("max-running", 65),
                            ("max-running", True), ("max-context", 4096.5), ("max-context", "4096"), ("kv", ""), ("kv", "--gpu"),
                            ("kv", 4), ("drafter", "a\nb"), ("model", None), ("beside-chunk-tokens", None),
                            ("conversation-idle-seconds", -1)):
            with self.subTest(name, value=value), self.assertRaisesRegex(ValueError, name):
                settings.checked(name, value)

    def test_the_arguments_change_in_place(self):
        args = ["--model", "/m", "--kv", "int8", "--resident-experts", "--max-running", "8", "--gpu", "0"]
        self.assertEqual(settings.changed_args(args, {"kv": "nvfp4", "max-running": None}),
                         ["--model", "/m", "--resident-experts", "--gpu", "0", "--kv", "nvfp4"])
        self.assertEqual(settings.differing(args, {"kv": "int8", "max-running": 4, "drafter": None}), {"max-running": 4})

    def test_the_servers_own_conversation_directory_follows_the_disk_budget(self):
        named = ["--model", "/m", "--conversation-cache-dir", "/mine"]
        with mock.patch.object(settings, "ModelFile", side_effect=lambda path: path), \
                mock.patch.object(settings, "cache_dir", side_effect=lambda mf: Path("/cache" + mf)):
            on = settings.changed_args(["--model", "/m"], {"conversation-cache-disk-mib": 100})
            self.assertEqual(settings.flag_value(on, "--conversation-cache-dir"), str(Path("/cache/m/conversations")))
            moved = settings.changed_args(on, {"model": "/n"})
            self.assertEqual(settings.flag_value(moved, "--conversation-cache-dir"), str(Path("/cache/n/conversations")))
            self.assertNotIn("--conversation-cache-dir", settings.changed_args(on, {"conversation-cache-disk-mib": 0}))
            kept = settings.changed_args(named, {"conversation-cache-disk-mib": 100, "model": "/n"})
            self.assertEqual(settings.flag_value(kept, "--conversation-cache-dir"), "/mine")

    def test_a_model_without_the_setting(self):
        self.assertFalse(settings.takes("drafter", "gemma4"))
        self.assertTrue(settings.takes("drafter", "qwen4exp") and settings.takes("max-context", "gemma4"))
        self.assertFalse(settings.takes("max-running", "ernie55"))

    def test_only_another_file_of_the_same_model(self):
        same = {"architecture": "a", "chat protocol": None, "tokenizer": {"vocab.json": b"1"}, "vision": True}
        files = {"/old": same, "/quant": {**same}, "/blind": {**same, "vision": False}, "/other": {**same, "tokenizer": {}}}
        with mock.patch.object(settings, "ModelFile", side_effect=lambda path: path), \
                mock.patch.object(settings, "chat_identity", side_effect=lambda mf: dict(files[mf])):
            settings.check_model_file("/old", "/quant", True)
            settings.check_model_file("/old", "/blind", False)
            for path, vision in (("/blind", True), ("/other", False)):
                with self.subTest(path), self.assertRaisesRegex(ValueError, "another model"):
                    settings.check_model_file("/old", path, vision)
        with self.assertRaisesRegex(ValueError, "model: "):
            settings.check_model_file("/none-a", "/none-b", False)


class Case(unittest.TestCase):
    SLOTS = 4

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = subprocess.Popen
        patched = mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patched.start()
        self.addCleanup(patched.stop)
        self.engine = ProcessEngine("basalt", ["--model", "/packs/a.basalt", "--max-running", str(self.SLOTS), "--log", str(self.log),
                                               "--continuous", "--multi", "1"], log=str(Path(self.tmp.name) / "engine.log"))
        self.addCleanup(self.engine.unload)
        self.engine.RESTART_RETRY_S = 0.05
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE), model_name="A")
        self.svc.api_key, self.svc.engine_arch = KEY, "qwen4exp"
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.router.stop)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def call(self, path, body=None, key=KEY):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def set(self, **values):
        return self.call("/v1/settings", {"set": {k.replace("_", "-"): v for k, v in values.items()}})

    def value(self, name):
        return self.call("/v1/settings")[1]["settings"][name]["value"]

    def chat(self, text="LONGREPLY"):
        status, body = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 200,
                                                          "reasoning_effort": "none"})
        return status, body["choices"][0]["message"]["content"] if status == 200 else body

    def chats(self, n):
        out, threads = [], []
        for _ in range(n):
            threads.append(threading.Thread(target=lambda: out.append(self.chat())))
            threads[-1].start()
        return out, threads

    def busy(self):
        return sum(map(bool, self.engine.slot_busy))

    def lines(self, suffix):
        path = Path(str(self.log) + suffix)
        return path.read_text().splitlines() if path.exists() else []

    def reloaded(self):
        until(lambda: self.router.reload is None)
        return self.call("/v1/settings")[1]["last_reload"]


class AtOnce(Case):
    def test_the_settings_and_when_they_apply(self):
        status, body = self.call("/v1/settings")
        self.assertEqual((status, body["model"], body["reload"], body["last_reload"]), (200, "A", None, None))
        self.assertEqual(list(body["settings"]), list(settings.NAMES))
        self.assertEqual({n for n, s in body["settings"].items() if s["applies"] == "reload"}, set(settings.RELOAD))
        self.assertEqual({n: body["settings"][n]["value"] for n in ("model", "max-running", "slots-in-use", "speed-limit", "kv")},
                         {"model": "/packs/a.basalt", "max-running": 4, "slots-in-use": 4, "speed-limit": 0.0, "kv": None})

    def test_the_engine_takes_them_now_and_at_its_next_start(self):
        status, body = self.set(beside_decode_percent=80, conversation_idle_seconds=120, speed_limit=100)
        self.assertEqual((status, body["status"]), (200, "ok"), body)
        self.assertEqual(self.lines(".set"), ["SET 1 beside-decode-percent=80 conversation-idle-seconds=120"])
        self.assertEqual((self.svc.speed_limit, self.value("beside-decode-percent")), (100.0, 80))
        self.engine.unload()
        self.assertEqual(self.set(conversation_idle_seconds=60)[0], 200)     # nothing runs: the next start has it
        self.assertEqual(self.chat("hi"), (200, "ok, done."))
        self.assertEqual(len(self.lines(".set")), 1)
        self.assertIn("--beside-decode-percent 80 --conversation-idle-seconds 60", self.lines(".starts")[-1])

    def test_one_bad_value_changes_nothing(self):
        for bad in ({"kv": "refused"}, {"slots_in_use": 5}, {"max_context": -1}, {"nonsense": 1}, {"beside_chunk_tokens": 4097}):
            with self.subTest(bad):
                status, body = self.set(speed_limit=50, conversation_idle_seconds=9, **bad)
                self.assertEqual((status, body["error"]["type"]), (400, "invalid_request_error"))
                self.assertEqual((self.svc.speed_limit, self.value("conversation-idle-seconds"), self.router.reload), (0.0, None, None))
        self.assertEqual(len(self.lines(".starts")), 1)

    def test_who_may_and_what_a_body_holds(self):
        self.assertEqual(self.call("/v1/settings", key="wrong")[0], 401)
        self.assertEqual(self.call("/v1/settings", {"set": {"speed-limit": 1}}, key="wrong")[0], 401)
        self.assertEqual(self.call("/v1/settings?model=nobody")[0], 404)
        self.assertEqual(self.call("/v1/settings", {"set": {"speed-limit": 1}, "model": "nobody"})[0], 404)
        for body in ({}, {"set": {}}, {"set": 3}, {"speed-limit": 5}):
            with self.subTest(body):
                self.assertEqual(self.call("/v1/settings", body)[0], 400)
        self.svc.api_key = ""
        self.assertEqual(self.set(speed_limit=1)[0], 403)
        self.assertEqual(self.svc.speed_limit, 0.0)

    def test_fewer_slots_in_use_let_running_replies_finish(self):
        out, threads = self.chats(4)
        until(lambda: self.busy() == 4)
        self.assertEqual(self.set(slots_in_use=1)[0], 200)
        self.assertEqual(self.busy(), 4)                                    # none was ended
        self.assertEqual(self.call("/v1/status")[1]["concurrency"]["serving"], 1)
        more, late = self.chats(3)
        for t in threads:
            t.join(30)
        most = 0
        while any(t.is_alive() for t in late):
            most = max(most, self.busy())
            time.sleep(0.002)
        self.assertEqual(most, 1)
        self.assertEqual({s for s, _ in out + more}, {200})
        self.set(slots_in_use=None)
        self.assertEqual(self.value("slots-in-use"), 4)

    def test_a_waiting_request_takes_a_slot_given_back(self):
        self.set(slots_in_use=1)
        _, threads = self.chats(3)
        until(lambda: self.busy() == 1 and self.engine.queue_depth() == 2)
        self.set(slots_in_use=3)
        until(lambda: self.busy() == 3)
        for t in threads:
            t.join(30)

    def test_an_engine_with_only_the_servers_settings(self):
        svc = Service(MockEngine(ByteTokenizer(), "ok"), ByteTokenizer(), ChatTemplate.from_file(TEMPLATE))
        self.assertEqual(list(svc.settings_now()), ["speed-limit"])
        router = Router([svc])
        self.assertTrue(router.change_settings(svc, {"speed-limit": 5}))
        with self.assertRaisesRegex(ValueError, "no such setting"):
            router.change_settings(svc, {"max-context": 5})


class SetLine(Case):
    def test_an_earlier_lines_late_answer_is_not_this_ones(self):
        self.engine.set_seq = 6
        self.engine._run.set_q.put("SET 6 ERR too late\n")
        self.assertTrue(self.engine.set_running({"beside-decode-percent": 1}))

    def test_no_answer_yet(self):
        with mock.patch.object(self.engine, "_send"), mock.patch.object(ProcessEngine, "SET_WAIT_S", 0.05):
            self.assertFalse(self.engine.set_running({"beside-decode-percent": 1}))
            status, body = self.set(beside_decode_percent=70)
        self.assertEqual((status, body["status"], body["reload"]), (202, "pending", None))
        self.assertEqual(self.value("beside-decode-percent"), 70)

    def test_the_engine_ends_before_it_answers(self):
        with mock.patch.object(self.engine, "_send"), self.assertRaises(EngineDied):
            self.engine._run.set_q.put(None)
            self.engine.set_running({"beside-decode-percent": 1})


class Reload(Case):
    def test_running_replies_finish_and_new_requests_wait_for_the_new_engine(self):
        out, threads = self.chats(3)
        until(lambda: self.busy() == 3)
        status, body = self.set(max_context=8192, max_running=2)
        self.assertEqual((status, body["status"], body["reload"]["state"]), (202, "pending", "waiting"))
        self.assertEqual(body["reload"]["settings"], {"max-context": 8192, "max-running": 2})
        self.assertEqual(body["settings"]["max-context"]["value"], None)       # what runs, until the reload is done
        held, late = self.chats(2)
        until(lambda: len(self.router.queue) == 2)
        self.assertEqual(self.busy(), 3)
        self.assertEqual(self.call("/v1/status")[1]["reload"]["state"], "waiting")
        for t in threads + late:
            t.join(30)
        self.assertEqual([s for s, _ in out + held], [200] * 5)
        self.assertTrue(all(text.startswith("ok, la") for _, text in out + held))
        last = self.reloaded()
        self.assertEqual((last["error"], last["settings"]), (None, {"max-context": 8192, "max-running": 2}))
        self.assertIsNotNone(last["seconds"])
        self.assertEqual((self.engine.max_context, self.engine.batch, self.value("max-context")), (8192, 2, 8192))
        self.assertEqual(len(self.lines(".starts")), 2)

    def test_the_server_answers_its_health_check_during_a_reload(self):
        gate, start = threading.Event(), self.engine._start
        with mock.patch.object(self.engine, "_start", side_effect=lambda **kw: (gate.wait(20), start(**kw))):
            self.set(kv="nvfp4")
            until(lambda: self.router.reload and self.router.reload["state"] == "running" and self.engine.starting)
            status, body = self.call("/health")
            self.assertEqual((status, body["loading"], "reload" in body), (200, True, False))
            self.assertEqual(self.set(speed_limit=1)[0], 409)                  # one at a time
            out, threads = self.chats(1)
            until(lambda: len(self.router.queue) == 1)
            gate.set()
            threads[0].join(30)
        self.assertEqual(out[0][0], 200)
        self.assertIsNone(self.reloaded()["error"])

    def test_settings_that_do_not_load_go_back(self):
        self.svc.vram_reserve = 900
        self.set(kv="unloadable", vram_reserve_mib=300)
        self.assertEqual(self.chat("hi"), (200, "ok, done."))                    # held, then served by the old settings
        last = self.reloaded()
        self.assertIn("out of memory", last["error"])
        self.assertEqual((self.value("kv"), self.value("vram-reserve-mib"), self.svc.vram_reserve), (None, None, 900))
        starts = self.lines(".starts")
        self.assertEqual((len(starts), "unloadable" in starts[1], starts[2]), (3, True, starts[0]))
        self.set(kv="nvfp4")
        self.assertIsNone(self.reloaded()["error"])
        self.assertEqual(self.value("kv"), "nvfp4")

    def test_an_unloaded_model_takes_them_at_its_next_load(self):
        self.engine.unload()
        self.set(kv="int8")
        self.assertIsNone(self.reloaded()["seconds"])
        self.set(kv="unloadable")
        self.reloaded()
        self.assertEqual((len(self.lines(".starts")), self.value("kv")), (1, "unloadable"))
        self.assertEqual(self.chat("hi"), (200, "ok, done."))                    # back to what last loaded
        self.assertIn("out of memory", self.reloaded()["error"])
        self.assertIsNone(self.value("kv"))

    def test_changes_join_a_waiting_reload_and_the_old_values_cancel_it(self):
        out, threads = self.chats(1)
        until(lambda: self.busy() == 1)
        self.set(max_context=8192)
        body = self.set(kv="nvfp4", conversation_idle_seconds=5)[1]
        self.assertEqual(body["reload"]["settings"], {"max-context": 8192, "kv": "nvfp4"})
        status, body = self.set(max_context=None, kv=None)
        self.assertEqual((status, body["reload"]), (200, None))
        self.assertEqual(self.chat("hi")[0], 200)
        threads[0].join(30)
        self.assertEqual((out[0][0], len(self.lines(".starts"))), (200, 1))

    def test_what_already_holds_reloads_nothing(self):
        self.assertEqual(self.set(max_running=4, kv=None)[0], 200)
        self.assertEqual(len(self.lines(".starts")), 1)

    def test_slots_in_use_go_by_the_new_slots(self):
        self.assertEqual(self.set(max_running=8, slots_in_use=6)[0], 202)
        self.assertIsNone(self.reloaded()["error"])
        self.assertEqual((self.engine.batch, self.value("slots-in-use")), (8, 6))

    def test_a_pool_reloads_from_its_config_file_only(self):
        other = Service(MockEngine(ByteTokenizer(), "ok"), ByteTokenizer(), ChatTemplate.from_file(TEMPLATE))
        self.router.pools[self.svc] = [self.svc, other]
        self.assertEqual(self.set(kv="nvfp4")[0], 409)
        self.assertEqual(self.set(speed_limit=9)[0], 200)
        self.assertEqual((self.svc.speed_limit, other.speed_limit), (9.0, 9.0))


if __name__ == "__main__":
    unittest.main()
