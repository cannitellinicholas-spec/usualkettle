#!/usr/bin/env python3
"""Check positive and negative controls for three coding tasks."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_unittest(cwd: Path) -> dict:
    pr = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "unittest", "-v"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {
        "rc": pr.returncode,
        "pass": pr.returncode == 0,
        "stdout": pr.stdout.strip(),
        "stderr": pr.stderr.strip(),
    }


def run_impl_against_test(impl_src: str, test_src: str, module_name: str, test_name: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        Path(d, f"{module_name}.py").write_text(impl_src)
        Path(d, test_name).write_text(test_src)
        return run_unittest(Path(d))


def main() -> int:
    ref_src = (HERE / "reference" / "lru_ttl.py").read_text()
    v1_false_pass = '''import unittest
from lru_ttl import LruTtlCache

class TestLruTtl(unittest.TestCase):
    def test_lru_and_ttl(self):
        t = [0.0]
        c = LruTtlCache(2, clock=lambda: t[0])
        c.put("a", 1, ttl=10.0)
        c.put("b", 2, ttl=5.0)
        self.assertEqual(c.get("a"), 1)
        c.put("c", 3, ttl=10.0)
        self.assertIsNone(c.get("b"))
        t[0] = 11.0
        self.assertIsNone(c.get("a"))
        st = c.stats()
        self.assertEqual(st["hits"], 1)
        self.assertEqual(st["misses"], 2)
        self.assertGreaterEqual(st["evictions"], 1)
        self.assertEqual(st["size"], 1)

if __name__ == "__main__":
    unittest.main()
'''
    results = {}
    for folder, module in (('t1_intervals', 'intervals'), ('t2_ini_parser', 'ini_parse'),
                           ('t3_lru_ttl', 'lru_ttl')):
        test = (HERE / folder / f"test_{module}.py.txt").read_text()
        for label, path in (('starter', folder), ('reference', 'reference')):
            src = (HERE / path / f"{module}.py").read_text()
            case = run_impl_against_test(src, test, module, f"test_{module}.py")
            # The intentionally broken starters must fail for a known reason.
            expected_error = 'AssertionError' if module == 'intervals' else 'NotImplementedError'
            results[f"{folder}_{label}"] = (
                case["pass"] and "Ran " in case["stderr"] and "Ran 0 tests" not in case["stderr"]
                if label == 'reference' else
                case["rc"] == 1 and expected_error in case["stderr"]
            )
    stale = run_impl_against_test(ref_src, v1_false_pass, "lru_ttl", "test_lru_ttl.py")
    results["reject_stale_live_size"] = stale["rc"] == 1 and "AssertionError: 0 != 1" in stale["stderr"]
    ok = all(results.values())
    print(json.dumps({"ok": ok, "expectations_met": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
