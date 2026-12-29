import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kettle_checked as c


def reply(text, finish="stop", **kw):
    return {"choices":[dict(finish_reason=finish,message=dict(content=text,**kw))]}


class TestChecked(unittest.TestCase):
    def test_python(self):
        source = "def f(n):\n    raise Exception(n)"
        self.assertEqual(c.validate(reply(source), "python")[0], source)
        for bad in ("  ", "# comment only", "return 1", "def foo("):
            with self.assertRaises((ValueError, SyntaxError)):
                c.validate(reply(bad), "python")

    def test_json(self):
        for bad in ('{"x":1,"x":2}', '{"x":1e500}', '{"x":NaN}', '[]','~~~json\n{}\n~~~'):
            with self.assertRaises(ValueError):
                c.validate(reply(bad), "object")
        a = c.validate(reply('{"x":2,"a":true}'), "object")
        b = c.validate(reply('{ "a": true,"x": 2}'), "object")
        self.assertEqual(a[1],b[1])

    def test_incomplete(self):
        for r in (reply("[]","length"), reply("[]",tool_calls=[1]), reply("[]",refusal="refused")):
            with self.assertRaises(ValueError):
                c.validate(r,"array")

    def test_payload(self):
        a=c.request("KAT-Coder","Compute", "object",192)
        self.assertEqual(a["response_format"]["json_schema"]["schema"]["type"],"object")
        self.assertEqual(c.request("glimmer","Compute","object",192)["max_tokens"],2048)

    @patch.object(c, "ready")
    @patch.object(c, "discover", return_value="kat-coder")
    def test_disagreement(self, *_):
        with patch.object(c,"exchange",side_effect=lambda p,*_:dict(reply("[true]" if p==18082 else "[1]"),model="kat-coder")):
            with self.assertRaisesRegex(ValueError,"disagree"):
                c.generate("Compute","array",192,True)
            self.assertEqual(c.generate("Compute","array",192,False), "[true]")

    @patch.object(c, "ready", side_effect=ValueError("guard not ready"))
    def test_guard(self, _):
        with patch.object(c,"discover") as discover, self.assertRaisesRegex(ValueError,"guard"):
            c.generate("Compute","array",192,True)
        discover.assert_not_called()

    def test_number_lexemes(self):
        def key(value):
            return c.validate(reply('['+value+']'),"array")[1]
        self.assertNotEqual(key("1e-400"),key("0.0"))
        self.assertNotEqual(key("1.0000000000000001"),key("1.0"))
        self.assertNotEqual(key("1"),key('["number","1"]'))

    def test_discovery(self):
        with patch.object(c, 'exchange', return_value={'data':[{'id':'kat-coder-glimmer'}]}):
            for port in (18081,18082):
                with self.assertRaises(ValueError):
                    c.discover(port)
