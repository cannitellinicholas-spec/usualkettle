import hashlib
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluation.receipt import FIELDS, check


class TestReceipt(unittest.TestCase):
    def setUp(self):
        self.plan = dict.fromkeys(FIELDS, "demo")
        self.plan.update(variant="OpenCode xhigh", prompt_sha256=hashlib.sha256(b"test").hexdigest(),
                         submitted_at="2026-12-28T00:00:00Z")
        self.receipt = dict(meta=dict(self.plan, runtime_id="run", exit_code=0, status="returned",
                                      finished_at="2026-12-28T00:01:00Z"), answer=["[1]"], info=[dict(reason="stop")])

    def status(self):
        return check(self.plan, b"test", self.receipt, [1])

    def test_good(self):
        self.assertEqual(self.status(), "pass")

    def test_wrong_result(self):
        for raw in ["[true]", "1", "[2]", "[1.0]", "[1] trailing", "[]", "{\"index\":1}"]:
            self.receipt["answer"] = [raw]
            self.assertNotEqual(self.status(), "pass")

    def test_wrong_job(self):
        self.receipt["meta"]["job_id"] = "other"
        self.assertEqual(self.status(), "attribution_mismatch")

    def test_incomplete(self):
        self.receipt["info"] = [dict(reason="length")]
        self.assertEqual(self.status(), "incomplete")

    def test_steps_before_final_text(self):
        self.receipt.update(info=[dict(reason="stop"), dict(reason="stop")])
        self.assertEqual(self.status(), "ambiguous_steps")
        self.receipt["kinds"] = ["step_start", "step_finish", "step_start", "text", "step_finish"]
        self.assertEqual(self.status(), "pass")
        self.receipt["answer"] = ["[0,1]"]
        self.assertEqual(self.status(), "wrong_result")
        self.receipt["answer"] = ["[1]"]
        self.receipt["info"][0]["reason"] = "length"
        self.assertEqual(self.status(), "incomplete")
        self.receipt["info"][0]["reason"] = "stop"
        for kind in ("tool_use", "text", "error"):
            self.receipt["kinds"] = ["step_start", kind, "step_finish", "step_start", "text", "step_finish"]
            self.assertEqual(self.status(), "ambiguous_steps")
