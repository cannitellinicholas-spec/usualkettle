"""Opt-in request contract tests. All upstream replies are synthetic."""
import collections
import io
import json
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

spec = spec_from_file_location("_contract_router", Path(__file__).resolve().parents[1] /
                               "tools" / "kettle_router.py")
r = module_from_spec(spec)
with patch.dict(sys.modules, {spec.name: r}):
    spec.loader.exec_module(r)

SCHEMA = {"type": "object", "required": ["n"], "additionalProperties": False,
          "properties": {"n": {"type": "integer"},
                         "labels": {"type": "array", "minItems": 1, "maxItems": 2,
                                    "items": {"type": "string", "enum": ["a", "b"]}}}}
REQUEST = {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": SCHEMA}},
                     {"type": "function", "function": {"name": "ping"}}]}


def call(name="lookup", args='{"n":1}', ident="abc", index=0):
    return {"index": index, "id": ident, "type": "function",
            "function": {"name": name, "arguments": args}}


def reply(*calls, content=None):
    msg = {"tool_calls": list(calls)} if calls else {"content": content}
    data = {"message": msg, "finish_reason": "tool_calls" if calls else "stop"}
    return json.dumps({"choices": [data]}).encode()


def frame(*calls, done=False):
    data = {"delta": {"tool_calls": calls}, "finish_reason": "tool_calls" if done else None}
    return b"data: " + json.dumps({"choices": [data]}).encode() + b"\n\n"


class ContractTest(unittest.TestCase):
    def check(self, raw, request=REQUEST, stream=False):
        return r._validate_sidecar(raw, request, stream, r._SidecarContract(request))

    def test_opt_in_only(self):
        raw = reply(call("unknown"))
        self.assertFalse(r._validate_sidecar(raw, REQUEST, False))
        self.assertTrue(self.check(raw))
        self.assertTrue(self.check(reply(call()), {}))
        self.assertFalse(self.check(reply(content="answer"), {}))

    def test_required_types_and_closed_objects(self):
        self.assertFalse(self.check(reply(call(args='{"n":2,"labels":["b"]}'))))
        for invalid in ('{}', '{"n":true}', '{"n":1.2}', '{"n":"1"}', '{"n":null}',
                        '{"n":2,"n":1}', '{"n":1,"extra":7}', '{"n":2,"labels":[]}',
                        '{"n":2,"labels":["c"]}', '{"n":2,"labels":["a","a","a"]}'):
            with self.subTest(args=invalid):
                self.assertTrue(self.check(reply(call(args=invalid))))

    def test_tool_modes_and_ids(self):
        ping = call("ping", "{}", "def", 1)
        forced = dict(REQUEST, tool_choice={"type": "function", "function": {"name": "ping"}})
        self.assertTrue(self.check(reply(call()), forced))
        self.assertFalse(self.check(reply(ping), forced))
        self.assertTrue(self.check(reply(call("ping"))))
        self.assertTrue(self.check(reply(call(ident=" "))))
        self.assertTrue(self.check(reply(call(), call())))
        self.assertFalse(self.check(reply(call(), ping)))
        self.assertTrue(self.check(reply(call(), ping), dict(REQUEST, parallel_tool_calls=False)))
        self.assertTrue(self.check(reply(call()), dict(REQUEST, tool_choice="none")))
        self.assertTrue(self.check(reply(content="no"), dict(REQUEST, tool_choice="required")))

    def test_interleaved_sse(self):
        prefix = frame(call("look", '{"n":'), call("ping", "{", "def", 1))
        def complete(value):
            return prefix + frame(call("", "}", "", 1), call("up", value, ""),
                                  done=True) + b"data: [DONE]\n\n"
        self.assertFalse(self.check(complete("1}"), stream=True))
        self.assertTrue(self.check(complete("true}"), stream=True))
        self.assertTrue(self.check(prefix, stream=True))

    def test_response_contract(self):
        def fmt(schema):
            return {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}
        self.assertFalse(self.check(reply(content='{"n":7}'), fmt(SCHEMA)))
        self.assertTrue(self.check(reply(content='{"n":true}'), fmt(SCHEMA)))
        self.assertFalse(self.check(reply(content="null"), fmt({"type": "null"})))
        self.assertTrue(self.check(reply(content="false"), fmt({"type": "integer", "const": 0})))
        self.assertFalse(self.check(reply(content="2"), fmt({"type": "number", "const": 2.0})))
        self.assertTrue(self.check(reply(content="1"), fmt({"type": "number", "const": 2.0})))

    def test_preflight_rejects_incomplete_or_unsupported_contract(self):
        for request in ({"tools": REQUEST["tools"] * 2}, {"tools": "bad"},
                        {"tool_choice": "required"}, {"functions": []},
                        {"response_format": {"type": "json_schema"}},
                        {"response_format": {"type": "unknown"}},
                        dict(REQUEST, parallel_tool_calls="false"),
                        dict(REQUEST, tool_choice={"type": "function", "function": {"name": "no"}})):
            with self.subTest(request=request), self.assertRaises(ValueError):
                r._SidecarContract(request)
        deep = {"type": "boolean"}
        for _ in range(18):
            deep = {"type": "array", "items": deep}
        for sub in ({"type": "string", "pattern": "x"}, {"type": "array"},
                    {"type": "integer", "enum": [True]}, {"type": "object", "required": ["x"]},
                    {"type": "object", "additionalProperties": 0}, {"$ref": "x"}, deep):
            with self.subTest(schema=sub), self.assertRaises(ValueError):
                r._SidecarContract({"response_format": {"type": "json_schema", "json_schema": {"schema": sub}}})

    def test_relay_preflight_and_buffered_results(self):
        slot = r.BackendSlot("cpu-test", "http://127.0.0.1", "cpu", "test", False, 1, 10)
        slot.pool = Mock()
        cfg = r.GovernorConfig(enable_sidecar_output_guard=True, strict_sidecar_contract=True)
        router = Mock(cfg=cfg, state=r.GovernorState.COEXIST_FULL, g_net_tps=1.0,
                      req_counts=collections.Counter(), fallback_counts=collections.Counter())
        router.build_candidate_chain.return_value = ([slot], r.TaskClass.FAST_DRAFT, "test")

        def reserve(slot, **kwargs):
            slot.active_requests += 1
            return True

        router.try_acquire_slot.side_effect = reserve

        def send(body, raw):
            h = object.__new__(r.KettleRequestHandler)
            h.server = SimpleNamespace(router=router)
            h.command = "POST"
            h.request_version = "HTTP/1.1"
            h.requestline = "POST /v1/chat/completions HTTP/1.1"
            h.path = "/v1/chat/completions"
            data = json.dumps(body).encode()
            h.headers = {"Content-Length": str(len(data))}
            h.rfile, h.wfile = io.BytesIO(data), io.BytesIO()
            resp = io.BytesIO(raw)
            resp.status, resp.will_close, resp.length = 200, True, len(raw)
            slot.pool.acquire.return_value.getresponse.return_value = resp
            h.do_POST()
            self.assertEqual(slot.active_requests, 0)
            return h.wfile.getvalue()

        self.assertIn(b"400", send({"tool_choice": "required"}, b""))
        router.try_acquire_slot.assert_not_called()
        rejected = send(REQUEST, reply(call("undeclared_private_call")))
        self.assertIn(b"502", rejected)
        self.assertNotIn(b"undeclared_private_call", rejected)
        self.assertEqual(slot.requests_ok, 0)
        router.remember_affinity.assert_not_called()
        good = reply(call())
        wire = send(REQUEST, good)
        self.assertIn(b"X-Kettle-Quality-Guard: contract", wire)
        self.assertTrue(wire.endswith(good))
