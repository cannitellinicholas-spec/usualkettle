"""Parameter-only edits and validation of complete Python replies."""
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import kettle_rename as edit
import semantic_watchdog as sw


SOURCE = "def tag(n):\n    return ('n', n + 1)"
EXACT = "def tag(size):\n    return ('n', size + 1)"
WRONG = "def tag(size):\n    return ('size', size + 1)"
PACKET = ("def lookup(raw): return raw.get('raw')\n"
          "def field(raw): return raw.raw\n"
          "def plus(raw, raw_count): return raw_count + raw")
TARGET = ("def lookup(item): return item.get('raw')\n"
          "def field(item): return item.raw\n"
          "def plus(item, raw_count): return raw_count + item")


def report(answer, contract=(SOURCE, "n", "size"), **options):
    spec = sw.TaskSpec(task_id="rename", expect_python=True, python_rename=contract)
    return sw.validate_response(sw.ModelResponse(content=answer, **options), spec)


class TestRename(unittest.TestCase):
    def test_source_reproduction(self):
        self.assertEqual(edit.rename_parameter(SOURCE, "n", "size"), EXACT)
        self.assertEqual(edit.rename_parameter("def f(n): return bool(n)", "n", "size"),
                         "def f(size): return bool(size)")
        self.assertEqual(edit.rename_parameter(PACKET, "raw", "item"), TARGET)
        src = "def f(n):\r\n    return ('café', n.n, n)  # n\r\n"
        out = "def f(size):\r\n    return ('café', size.n, size)  # n\r\n"
        self.assertEqual(edit.rename_parameter(src, "n", "size"), out)
        self.assertTrue(edit.matches(out, out[:-2]))
        self.assertFalse(edit.matches(out, out + "\r\n"))

    def test_rejects_collisions_and_unsupported_scopes(self):
        for src in ("def f(n): return size + n", "def f(n, size): return n",
                    "def f(n): return [n for n in n]", "def f(n=1): return n",
                    "def f(n): return lambda n: n", "def f(n): return eval(n)",
                    "def f(n): return f'{n}'", "def f(ｎ): return n",
                    "def f(n): return n\ndef g(a): return a", "print(1)"):
            with self.subTest(src=src), self.assertRaises(edit.UnsupportedRename):
                edit.rename_parameter(src, "n", "size")
        for name in ("", "size\nx", "def", "__debug__", "n"):
            with self.assertRaises(edit.UnsupportedRename):
                edit.rename_parameter(SOURCE, "n", name)

    def test_rejects_unrelated_edits_even_when_valid_python(self):
        self.assertTrue(report(WRONG, None).ok)
        self.assertTrue(report(EXACT).ok)
        self.assertTrue(report(EXACT + "\n").ok)
        for answer in (WRONG, EXACT + "\n\n", EXACT + "  ", EXACT + " # edited",
                       "```python\n" + EXACT + "\n```", SOURCE):
            self.assertIn("WRONG_PYTHON_RENAME", [x.code for x in report(answer).hard_rejects])
        contract = (PACKET, "raw", "item")
        self.assertTrue(report(TARGET, contract).ok)
        for bad in (TARGET.replace("raw_count", "item_count"), TARGET.replace(".raw", ".item"),
                    TARGET.replace("'raw'", "'item'")):
            self.assertFalse(report(bad, contract).ok)

    def test_existing_stop_checks_and_contract_identity(self):
        self.assertFalse(report(EXACT, finish_reason="length").ok)
        self.assertFalse(report(EXACT, exit_code=1).ok)
        invalid = report(EXACT, (SOURCE, "absent", "size"))
        issue = next(x for x in invalid.hard_rejects if x.code == "UNSUPPORTED_PYTHON_RENAME")
        self.assertFalse(issue.retryable)
        digest = lambda n: sw.TaskSpec("id", python_rename=(SOURCE, "n", n)).payload_digest()
        self.assertNotEqual(digest("width"), digest("size"))

    def test_cli_and_reply_exit_codes(self):
        for cmd in (["kettle_cli.py", "rename"], ["kettle_rename.py"]):
            def invoke(args, stdin):
                return subprocess.run([sys.executable, "-B", *cmd, *args], cwd=TOOLS,
                                      input=stdin.encode(), capture_output=True)
            completed = invoke(["n", "size"], SOURCE)
            self.assertEqual((completed.returncode, completed.stdout), (0, EXACT.encode()))
            bad = invoke(["n", "size"], "def f(n, size): return n")
            self.assertEqual((bad.returncode, bad.stdout), (2, b""))
            import tempfile
            with tempfile.TemporaryDirectory() as folder:
                src = Path(folder) / "input.py"
                src.write_bytes(SOURCE.encode())
                for reply, code in ((EXACT, 0), (WRONG, 1)):
                    result = invoke(["n", "size", str(src), "--check", "-"], reply)
                    self.assertEqual((result.returncode, result.stdout), (code, b""))
                self.assertEqual(src.read_bytes(), SOURCE.encode())
