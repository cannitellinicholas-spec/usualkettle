"""Validate an OpenCode JSON-array answer against a pre-launch record and an independent key."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

FIELDS = ("dispatched_by", "session", "project", "source_host", "target",
          "job_id", "purpose", "submitted_at", "prompt_sha256", "variant")


def check(plan, prompt, receipt, expected):
    if not isinstance(plan, dict) or not isinstance(receipt, dict):
        return "invalid_record"
    meta = receipt.get("meta")
    if not isinstance(meta, dict) or any(
        not isinstance(plan.get(k), str) or not plan[k].strip() or meta.get(k) != plan[k]
        for k in FIELDS
    ):
        return "attribution_mismatch"
    if plan["variant"] != "OpenCode xhigh" or plan["prompt_sha256"] != hashlib.sha256(prompt).hexdigest():
        return "input_mismatch"
    if type(meta.get("exit_code")) is not int or meta["exit_code"] or meta.get("abort") or meta.get("status") != "returned":
        return "failed"
    try:
        start, end = [datetime.fromisoformat(meta[k].replace("Z", "+00:00")) for k in ("submitted_at", "finished_at")]
        if not start.tzinfo or not end.tzinfo or end < start:
            return "bad_clock"
    except (ValueError, AttributeError, TypeError, KeyError):
        return "bad_clock"
    if not isinstance(meta.get("runtime_id"), str) or not meta["runtime_id"].strip():
        return "missing_runtime"
    info = receipt.get("info")
    if not isinstance(info, list) or len(info) != 1 or not isinstance(info[0], dict) or info[0].get("reason") != "stop":
        return "incomplete"
    payload = receipt.get("answer")
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], str):
        return "invalid_output"
    try:
        actual = json.loads(payload[0])
    except (ValueError, RecursionError):
        return "invalid_output"
    if not isinstance(actual, list) or not all(type(x) is int for x in actual):
        return "wrong_shape"
    if not isinstance(expected, list) or not all(type(x) is int for x in expected):
        return "invalid_key"
    return "pass" if actual == expected else "wrong_result"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "prompt", "receipt", "expected"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    status = check(json.loads(a.plan.read_text()), a.prompt.read_bytes(),
                   json.loads(a.receipt.read_text()), json.loads(a.expected.read_text()))
    print(status)
    return int(status != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
