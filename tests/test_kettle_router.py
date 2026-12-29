"""CPU output safety and retry regressions. Uses synthetic HTTP exchanges only."""
import collections
import io
import json
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

spec = spec_from_file_location("_test_router", Path(__file__).resolve().parents[1] /
                               "tools" / "kettle_router.py")
r = module_from_spec(spec)
with patch.dict(sys.modules, {spec.name: r}):
    spec.loader.exec_module(r)


def frame(delta, finish=None, index=0):
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\r\n\r\n"


DONE = b"data: [DONE]\r\n\r\n"
JSON = {"response_format": {"type": "json_object"}}


def completion(text):
    return json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()


def tool(index, arguments, name=""):
    return {"index": index, "function": {"name": name, "arguments": arguments}}


class OutputTest(unittest.TestCase):
    def test_all_choices_and_strict_json(self):
        for answer in ('{"x":NaN}', '{"x":1e999}', '{"a":0,"a":1}', '"text"', '[]',
                       '{"x":"\\ud800"}', '{"x":', '', 'null'):
            with self.subTest(answer=answer):
                self.assertTrue(r._validate_sidecar(completion(answer), JSON, False))
        self.assertFalse(r._validate_sidecar(completion('{"answer":297}'), JSON, False))
        self.assertFalse(r._validate_sidecar(completion('[draft] 日本語, però'), {}, False))
        for raw in (b'{', b'{"error":{}}', b'{"choices":[]}', b'\xff', b'null'):
            self.assertTrue(r._validate_sidecar(raw, {}, False))
        with patch.object(r, "MAX_GUARDED_BYTES", 4):
            self.assertTrue(r._validate_sidecar(completion('ok'), {}, False))

    def test_fragmented_json_and_truncation(self):
        prefix = frame({"content": '{"answer":'})
        finish = frame({"content": '42}'}, "stop")
        wire = prefix + finish + DONE
        self.assertFalse(r._validate_sidecar(wire, JSON, True))
        for bad in (prefix, prefix + DONE, prefix + finish, wire + DONE, wire + prefix,
                    prefix + frame({}, "length") + DONE, DONE, b"data: invalid\n\n" + DONE,
                    b"data: \xff\n\n" + DONE, prefix + frame({}, "stop") + DONE):
            self.assertTrue(r._validate_sidecar(bad, JSON, True))

    def test_interleaved_tools(self):
        first = frame({"tool_calls": [tool(0, '{"x":', "first"), tool(1, '{"y":', "second")]})
        last = frame({"tool_calls": [tool(1, "1}"), tool(0, "2}")]}, "tool_calls")
        self.assertFalse(r._validate_sidecar(first + last + DONE, {}, True))
        for bad in ("not_json", "NaN}", "1", '1,"x":1}'):
            wire = first + frame({"tool_calls": [tool(1, "1}"), tool(0, bad)]}, "tool_calls") + DONE
            self.assertTrue(r._validate_sidecar(wire, {}, True))

    def test_repetition_and_multiple_choices(self):
        wire = frame({"content": "ò" * 20}) + frame({"content": "ò" * 20}, "stop") + DONE
        self.assertIn("corrupt_char_run", r._validate_sidecar(wire, {}, True))
        a = frame({"content": "{}"}, "stop")
        b = frame({"content": "{}"}, "stop", index=1)
        request = dict(JSON, n=2)
        self.assertFalse(r._validate_sidecar(a + b + DONE, request, True))
        self.assertTrue(r._validate_sidecar(a + DONE, request, True))
        self.assertTrue(r._validate_sidecar(a + frame({"content": "{"}, "stop", 1) + DONE,
                                           request, True))

    def test_linux_uses_hottest_and_rejects_missing_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, (name, label, value) in enumerate([
                    ("acpitz", "CPU", "39000"), ("coretemp", "Package id 0", "57000"),
                    ("dell_smm", "CPU", "81000")]):
                base = root / f"hwmon{i}"
                base.mkdir()
                (base / "name").write_text(name)
                (base / "temp1_label").write_text(label)
                (base / "temp1_input").write_text(value)
            s = object.__new__(r.HardwareSensors)
            s._smc = None
            s._cpu_inputs = s._linux_cpu_inputs(root)
            self.assertEqual(len(s._cpu_inputs), 2)
            self.assertEqual(s.read_cpu_temp_c(), 81)
            (base / "temp1_input").unlink()
            self.assertEqual(s.read_cpu_temp_c(), -1)


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.slots = [r.BackendSlot(f"cpu-{i}", "http://127.0.0.1", "cpu", "test", False, 1, 10)
                      for i in range(2)]
        for slot in self.slots:
            slot.pool = Mock()
        self.router = Mock(slots={}, state=r.GovernorState.COEXIST_FULL, g_net_tps=1.0,
                           cfg=r.GovernorConfig(enable_sidecar_output_guard=True),
                           fallback_counts=collections.Counter(), req_counts=collections.Counter())
        self.router.build_candidate_chain.return_value = (self.slots, r.TaskClass.FAST_DRAFT, "test")

        def reserve(slot, **kwargs):
            slot.active_requests += 1
            return True

        self.router.try_acquire_slot.side_effect = reserve

    def send(self, raw, stream=True, status=200, length=None):
        handler = object.__new__(r.KettleRequestHandler)
        handler.server = SimpleNamespace(router=self.router)
        handler.command = "POST"
        handler.request_version = "HTTP/1.1"
        handler.requestline = "POST /v1/chat/completions HTTP/1.1"
        handler.path = "/v1/chat/completions"
        body = json.dumps(dict(JSON, stream=stream)).encode()
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        for slot in self.slots:
            resp = io.BytesIO(raw)
            resp.status, resp.will_close, resp.length = status, True, length
            slot.pool.acquire.return_value.getresponse.return_value = resp
        handler.do_POST()
        self.assertEqual([s.active_requests for s in self.slots], [0, 0])
        self.assertEqual(handler.wfile.getvalue().count(b"HTTP/1.1 "), 1)
        return handler.wfile.getvalue()

    def test_invalid_guard_never_leaks_prefix_or_marks_success(self):
        raw = frame({"content": '{"secret":'}) + frame({}, "stop") + DONE
        out = self.send(raw)
        self.assertIn(b"502", out)
        self.assertNotIn(b"secret", out)
        self.assertEqual(self.slots[0].requests_ok, 0)
        self.assertEqual(self.slots[0].requests_err, 1)
        self.router.remember_affinity.assert_not_called()
        self.slots[1].pool.acquire.assert_not_called()

    def test_guarded_stream_success_preserves_wire(self):
        raw = frame({"content": '{"v":1}'}, "stop") + DONE
        out = self.send(raw)
        self.assertTrue(out.endswith(raw))
        self.assertIn(b"X-Kettle-Quality-Guard: syntax-only", out)
        self.assertEqual(self.slots[0].requests_ok, 1)

    def test_guarded_json_truncated_content_length(self):
        raw = completion("{}")
        self.assertIn(b"502", self.send(raw, False, length=len(raw)+1))

    def test_http_error_not_counted_as_success(self):
        self.assertIn(b"400", self.send(b'{"error":"bad"}', status=400))
        self.assertEqual(self.slots[0].requests_ok, 0)
        self.router.remember_affinity.assert_not_called()

    def test_skipped_capacity_is_not_a_retry(self):
        self.router.try_acquire_slot.side_effect = [False, True]
        self.assertIn(b"200", self.send(completion("{}"), False))
        self.assertFalse(self.router.fallback_counts)

    def test_pre_header_failure_uses_second_slot(self):
        self.slots[0].pool.acquire.side_effect = TimeoutError
        self.assertIn(b"200", self.send(completion("{}"), False))
        self.assertEqual(self.router.fallback_counts[("cpu-0", "cpu-1", "TimeoutError")], 1)

    def test_no_mid_stream_retry(self):
        self.router.cfg.enable_sidecar_output_guard = False

        def partial(handler, **kwargs):
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(b"data: first\n\n")
            raise TimeoutError

        with patch.object(r.KettleRequestHandler, "_relay_sse_stream", partial):
            self.assertIn(b"data: first", self.send(b""))
        self.slots[1].pool.acquire.assert_not_called()


class LoopbackTest(unittest.TestCase):
    """Exercise the actual handler and upstream parser on ephemeral loopback ports."""

    def test_thermal_during_blocked_response(self):
        from http.client import HTTPConnection
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        def serve(server):
            t = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            t.start()
            self.addCleanup(server.server_close)
            self.addCleanup(t.join, 3)
            self.addCleanup(server.shutdown)
            return server.server_port

        cancelled = threading.Event()
        requests = []
        available = [{"id": 0, "is_processing": False}]
        slots = available
        answer = frame({"content": '{"result":42}'}, "stop") + DONE

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, raw):
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.reply(json.dumps(slots).encode() if self.path == "/slots" else b"{}")

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                # Headers are complete but generation is blocked in the upstream.
                # Advertise a body and send a private prefix, then wait for EOF.
                self.send_response(200)
                self.send_header("Content-Length", "512")
                self.end_headers()
                self.wfile.write(b"private-prefix")
                self.wfile.flush()
                sensors.read_cpu_temp_c.return_value = 80.0
                self.connection.settimeout(2.0)
                if self.connection.recv(1) == b"":
                    cancelled.set()

        backend = serve(ThreadingHTTPServer(("127.0.0.1", 0), Upstream))
        cpu = r.BackendSlot("cpu-local", f"http://127.0.0.1:{backend}", "cpu", "test", True, 1, 25)
        sensors = Mock(startup_swap_mib=0, _os="fixture")
        sensors.read_smc_snapshot.return_value = {}
        sensors.read_cpu_temp_c.return_value = 50
        sensors.read_gpu_telemetry.return_value = (0, 20, False)
        sensors.read_mem_and_swap.return_value = (8, 0)
        with patch.object(r, "HardwareSensors", return_value=sensors):
            core = r.KettleRouterCore({"cpu-local": cpu}, r.GovernorConfig(strict_coexistence=True))
        core._evaluate_governor_step()
        front = serve(r.ThreadingKettleHTTPServer(("127.0.0.1", 0), core))

        def ask():
            conn = HTTPConnection("127.0.0.1", front, timeout=3)
            try:
                req = dict(JSON, model="kettle/sidecar-cpu", stream=True,
                           messages=[dict(role="user", content="extract")])
                conn.request("POST", "/v1/chat/completions", json.dumps(req))
                reply = conn.getresponse()
                return reply.status, reply.read()
            finally:
                conn.close()


        code, payload = ask()
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(payload)["error"]["type"], "thermal_abort")
        self.assertNotIn(b"private", payload)
        self.assertTrue(cancelled.wait(2))
        self.assertEqual(len(requests), 1)
        self.assertTrue(cpu.drain_pending)
        self.assertTrue(core.host_hard_lockout)
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertTrue(core.thermal_lockout_active)
        self.assertFalse(cpu.drain_pending)
        cpu.drain_pending = True
        sensors.read_cpu_temp_c.return_value = 50.0
        slots = [{"id": 0, "is_processing": True}]
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertTrue(cpu.drain_pending)
        slots = available
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertTrue(cpu.drain_pending)
        slots = []
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertEqual(cpu.drain_idle_samples, 0)
        slots = available
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertTrue(cpu.drain_pending)
        self.assertFalse(core.try_acquire_slot(cpu))
        self.assertFalse(cpu.drain_pending)
        # A drained slot does not erase the thermal cooldown.
        self.assertTrue(core.host_hard_lockout)
        core._last_breach_ts -= 25
        for _ in range(3):
            core._last_clean_sample_ts -= 1
            core._evaluate_governor_step()
        self.assertTrue(core.try_acquire_slot(cpu))
        self.assertEqual(len(requests), 1)

    def test_live_slot_check_and_guarded_relay(self):
        from http.client import HTTPConnection
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        def serve(server):
            t = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            t.start()
            self.addCleanup(server.server_close)
            self.addCleanup(t.join, 3)
            self.addCleanup(server.shutdown)
            return server.server_port

        requests = []
        available = [{"id": 0, "is_processing": False}]
        slots = available
        answer = frame({"content": '{"result":42}'}, "stop") + DONE

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, raw):
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.reply(json.dumps(slots).encode() if self.path == "/slots" else b"{}")

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.reply(answer)

        backend = serve(ThreadingHTTPServer(("127.0.0.1", 0), Upstream))
        cpu = r.BackendSlot("cpu-local", f"http://127.0.0.1:{backend}", "cpu", "test", True, 1, 25)
        sensors = Mock(startup_swap_mib=0, _os="fixture")
        sensors.read_smc_snapshot.return_value = {}
        sensors.read_cpu_temp_c.return_value = 50
        sensors.read_gpu_telemetry.return_value = (0, 20, False)
        sensors.read_mem_and_swap.return_value = (8, 0)
        with patch.object(r, "HardwareSensors", return_value=sensors):
            core = r.KettleRouterCore({"cpu-local": cpu}, r.GovernorConfig(strict_coexistence=True))
        core._evaluate_governor_step()
        front = serve(r.ThreadingKettleHTTPServer(("127.0.0.1", 0), core))

        def ask():
            conn = HTTPConnection("127.0.0.1", front, timeout=3)
            try:
                req = dict(JSON, model="kettle/sidecar-cpu", stream=True,
                           messages=[dict(role="user", content="extract")])
                conn.request("POST", "/v1/chat/completions", json.dumps(req))
                reply = conn.getresponse()
                return reply.status, reply.read()
            finally:
                conn.close()

        for slots in ([{"id": 0, "is_processing": True}], [], available * 2,
                      [{"id": 0, "is_processing": "false"}], [{"id": 0}]):
            self.assertEqual(ask()[0], 503)
        self.assertEqual(len(requests), 0)
        slots = available
        self.assertEqual(ask(), (200, answer))
        answer = frame({"content": '{"private":'}) + DONE
        status, error = ask()
        self.assertEqual(status, 502)
        self.assertNotIn(b"private", error)
        self.assertEqual(json.loads(error)["error"]["type"], "malformed_sidecar_output")
        sensors.read_cpu_temp_c.return_value = 81
        self.assertEqual(ask()[0], 503)
        self.assertEqual(len(requests), 2)
        self.assertEqual(cpu.requests_ok, 1)
        self.assertEqual(cpu.requests_err, 1)


if __name__ == "__main__":
    unittest.main()
