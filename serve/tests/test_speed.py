"""A request's output speed: its headers, the keys it puts on the engine's line, and where its figures show."""
import contextlib
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

from serve.api.speed import SPEED_KEY, SpeedRefused, requested_speed
from serve.engine.console import ConsoleLines
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.service_core import done_line
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
KEY = "test-key"


def headers(*pairs):
    m = Message()
    for k, v in pairs:
        m[k] = v
    return m


class Headers(unittest.TestCase):
    def test_absent_leaves_the_servers_default(self):
        self.assertEqual(requested_speed(headers(), True, 100), (None, 0.0))
        self.assertEqual(requested_speed(headers(), False, 0), (None, 0.0))

    def test_values(self):
        self.assertEqual(requested_speed(headers(("X-Basalt-Speed-Limit", " 100 ")), True), (100.0, 0.0))
        self.assertEqual(requested_speed(headers(("X-Basalt-Speed-Limit", "0")), True, 100), (0.0, 0.0))
        self.assertEqual(requested_speed(headers(("X-Basalt-Speed-Limit", "200"), ("X-Basalt-Min-Speed", "150")), True, 100),
                         (200.0, 150.0))

    def test_refused_values(self):
        for v in ("", "fast", "-1", "nan", "inf", "1e9"):
            with self.subTest(v), self.assertRaisesRegex(ValueError, "x-basalt-speed-limit"):
                requested_speed(headers(("X-Basalt-Speed-Limit", v)), True)

    def test_a_minimum_above_the_limit(self):
        with self.assertRaisesRegex(ValueError, "above"):
            requested_speed(headers(("X-Basalt-Speed-Limit", "100"), ("X-Basalt-Min-Speed", "200")), True)
        with self.assertRaisesRegex(ValueError, "above"):
            requested_speed(headers(("X-Basalt-Min-Speed", "200")), True, 100)      # the server's own limit

    def test_a_header_sent_twice(self):
        with self.assertRaisesRegex(ValueError, "2 times"):
            requested_speed(headers(("X-Basalt-Speed-Limit", "100"), ("X-Basalt-Speed-Limit", "900")), True)

    def test_a_server_without_a_key_takes_none(self):
        with self.assertRaises(SpeedRefused):
            requested_speed(headers(("X-Basalt-Speed-Limit", "100")), False)


class Requests(unittest.TestCase):
    def server(self, key=KEY, limit=0.0):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok, done.")
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key, self.svc.speed_limit = key, limit
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, path="/v1/chat/completions", body=None, **hdrs):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, **(body or {})} \
            if path != "/v1/completions" else {"prompt": "hi", "max_tokens": 20, **(body or {})}
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}",
                                              **{k.replace("_", "-"): v for k, v in hdrs.items()}})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def sent(self):
        """The speed the engine was given with the last request."""
        return self.engine.requests[-1][1].get(SPEED_KEY)

    def test_a_request_without_a_speed_sends_none(self):
        self.server()
        self.assertEqual(self.post()[0], 200)
        self.assertNotIn(SPEED_KEY, self.engine.requests[-1][1])

    def test_the_headers_reach_the_engine_on_every_api(self):
        self.server()
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/completions"):
            with self.subTest(path):
                self.assertEqual(self.post(path, X_Basalt_Speed_Limit="200", X_Basalt_Min_Speed="150")[0], 200)
                self.assertEqual(self.sent(), (200.0, 150.0))

    def test_the_default_holds_until_a_header_names_another(self):
        self.server(limit=100.0)
        self.post()
        self.assertEqual(self.sent(), (100.0, 0.0))
        self.post(X_Basalt_Speed_Limit="200")
        self.assertEqual(self.sent(), (200.0, 0.0))
        self.post(X_Basalt_Speed_Limit="0")
        self.assertIsNone(self.sent())

    def test_a_body_cannot_set_a_speed(self):
        self.server(limit=100.0)
        body = {"speed": [900, 900], "speed_limit": 900, "min_speed": 900, "x-basalt-speed-limit": 900, "('speed',)": [900, 0]}
        for path in ("/v1/chat/completions", "/v1/completions"):
            with self.subTest(path):
                self.assertEqual(self.post(path, body)[0], 200)
                self.assertEqual(self.sent(), (100.0, 0.0))
                self.assertEqual(ProcessEngine.sampling_keys({**self.engine.requests[-1][1]}).count("speed"), 1)

    def test_a_bad_value_is_a_400_and_nothing_runs(self):
        self.server()
        status, body = self.post(X_Basalt_Speed_Limit="fast")
        self.assertEqual((status, body["error"]["type"]), (400, "invalid_request_error"))
        self.assertEqual(self.engine.requests, [])

    def test_a_server_without_a_key_answers_403(self):
        self.server(key="")
        self.assertEqual(self.post(X_Basalt_Speed_Limit="100")[0], 403)
        self.assertEqual(self.engine.requests, [])
        self.assertEqual(self.post()[0], 200)


class Reports(unittest.TestCase):
    def test_the_engines_line(self):
        self.assertEqual(ProcessEngine.sampling_keys({SPEED_KEY: (100.0, 0.0)}), " speed_limit=100")
        self.assertEqual(ProcessEngine.sampling_keys({SPEED_KEY: (200.0, 150.5)}), " speed_limit=200 min_speed=150.5")
        self.assertEqual(ProcessEngine.sampling_keys({}), "")

    def test_held_time_adds_up_over_a_requests_runs(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        carry = [0, 0, 0, 0.0]
        e._parse_done("DONE 1 10 5.0 1.0 length 0 0 0 0 0 0 0 0.0 10 0 1 5.0 250.0")
        self.assertEqual(e.last["held_ms"], 250.0)
        e._carry_drafts(carry, False)
        e._bdone_last("BDONE 0 30 stop 9.0 20 40 6 100 200 10 37 1000.5".split())
        e._carry_drafts(carry, True)
        self.assertEqual(e.last["held_ms"], 1250.5)
        e._bdone_last("BDONE 0 30 stop 9.0 20 40 6 100 200 10 37".split())      # an engine that reports none
        self.assertNotIn("held_ms", e.last)

    def test_the_done_line(self):
        self.assertIn("  limit=100t/s held=3.2s  ",
                      done_line(0, 10, 5, "stop", False, None, None, 0.0, speed=(100.0, 0.0), held_ms=3210.0))
        self.assertIn("  limit=200t/s min=150t/s held=0.0s  ",
                      done_line(0, 10, 5, "stop", False, None, None, 0.0, speed=(200.0, 150.0)))
        self.assertIn("  held=1.0s  ",                      # held back for another request's minimum
                      done_line(0, 10, 5, "stop", False, None, None, 0.0, speed=(0, 0), held_ms=1000.0))
        self.assertNotIn("held", done_line(0, 10, 5, "stop", False, None, None, 0.0, speed=(0, 0), held_ms=0.0))

    def test_the_console_line_carries_the_running_requests_held_time(self):
        c = ConsoleLines()
        c.feed("XSLOT 0 2 6 80 100 10 5 2/2,1/2 4 1500")
        self.assertEqual(c.slot(0)["held_ms"], 1500)
        c.feed("XSLOT 1 2 6 80 100 10 5 2/2,1/2 4")
        self.assertEqual(c.slot(1)["held_ms"], 0)

    def test_status_history_and_timings_show_the_limit_and_the_held_time(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok, done.")
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.speed_limit = 100.0
        plain, rows = engine._run, []

        def run(ids, max_new, sampling, cancel, embeddings=None):
            try:
                for t in plain(ids, max_new, sampling, cancel, embeddings):
                    rows.append(svc.slot_table()[0][0])
                    yield t
            finally:                    # the service leaves at the end token
                engine.last = {"generated": 10, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 100.0,
                               "finish": "stop", "held_ms": 60.0}
        engine._run = run
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for kind, x in svc.run_raw("hi", 20, None, threading.Event()):
                done = x
            list(svc.run([1, 2, 3], False, None, 20, None, threading.Event()))
        self.assertEqual((rows[1]["speed_limit"], rows[1]["min_speed"]), (100.0, None))
        self.assertEqual((done["timings"]["speed_limit"], done["timings"]["held_ms"]), (100.0, 60.0))
        for r in svc.history:
            self.assertEqual((r["speed_limit"], r["held_ms"]), (100.0, 60.0), r["path"])
        self.assertEqual(out.getvalue().count("limit=100t/s held=0.1s"), 2, out.getvalue())
        self.assertEqual(svc.v1_status()["speed_limit"], 100.0)
        self.assertEqual(svc.slot_table()[0][0]["speed_limit"], None)       # an idle slot has none


if __name__ == "__main__":
    unittest.main()
