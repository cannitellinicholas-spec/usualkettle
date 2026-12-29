"""Mutation tests for score_4arm_v2.py."""
import copy, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "evaluation"))
import score_4arm_v2 as sc

def make_sample():
    p6_probs = [
        {"id": 100 + i, "logprob": -0.1 * (i + 1), "top_logprobs": [
            {"id": 10 + j, "logprob": -2.0 - 0.2 * (j + 1)} for j in range(10)
        ]}
        for i in range(96)
    ]
    return {
        "arm1_fullhead_nospec": {
            "p3_math_t0": {"content": "17*23+41 = 432", "reasoning_content": "ok", "tool_calls": [], "finish_reason": "stop"},
            "p5_tool_read_t0": {
                "content": "", "reasoning_content": "", "finish_reason": "tool_calls",
                "tool_calls": [{"name": "read_file", "parse_ok": True, "parsed_args": {"path": "/repo/app.py", "start_line": 10, "end_line": 30}}],
            },
            "p6_raw_completion_nprobs": {"tokens": list(range(96)), "probs": p6_probs},
        },
        "arm3_tshead_nospec": {
            "p3_math_t0": {"content": "17*23+41 = 432", "reasoning_content": "ok", "tool_calls": [], "finish_reason": "stop"},
            "p5_tool_read_t0": {
                "content": "", "reasoning_content": "", "finish_reason": "tool_calls",
                "tool_calls": [{"name": "read_file", "parse_ok": True, "parsed_args": {"path": "/repo/app.py", "start_line": 10, "end_line": 30}}],
            },
            "p6_raw_completion_nprobs": {"tokens": list(range(96)), "probs": copy.deepcopy(p6_probs)},
        },
    }

# 1. Baseline clean
r0 = sc.score_all(make_sample())
p6_0 = r0["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_0["selected_tokens_exact"] is True
assert p6_0["ranked_top10_matches"] == 96
assert p6_0["max_abs_dp_shared"] == 0.0
assert r0["correctness"]["arm1_fullhead_nospec"]["p3_math_t0"]["correct"] is True
assert r0["correctness"]["arm1_fullhead_nospec"]["p5_tool_read_t0"]["correct"] is True

# 2. Mutate one top_logprobs logprob -> exact |dp| caught
d2 = make_sample()
orig_lp = d2["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][5]["top_logprobs"][0]["logprob"]
new_lp = orig_lp - 0.15
d2["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][5]["top_logprobs"][0]["logprob"] = new_lp
p6_2 = sc.score_all(d2)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
expected_dp = abs(math.exp(orig_lp) - math.exp(new_lp))
assert abs(p6_2["max_abs_dp_shared"] - expected_dp) < 1e-12, (p6_2["max_abs_dp_shared"], expected_dp)

# 3. Swap rank 1 and rank 2 -> ranked_top10_matches drops 96 -> 95
d3 = make_sample()
tl = d3["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][3]["top_logprobs"]
tl[0], tl[1] = tl[1], tl[0]
p6_3 = sc.score_all(d3)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_3["ranked_top10_matches"] == 95, p6_3["ranked_top10_matches"]

# 4. Remove top_logprobs -> explicit UNAVAILABLE
d4 = make_sample()
for row in d4["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"]:
    row.pop("top_logprobs", None)
p6_4 = sc.score_all(d4)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_4["prob_status"] == "UNAVAILABLE", p6_4

# 5. Truncated p3 with empty content -> correct=False & TRUNCATED_LENGTH
d5 = make_sample()
d5["arm3_tshead_nospec"]["p3_math_t0"]["finish_reason"] = "length"
d5["arm3_tshead_nospec"]["p3_math_t0"]["content"] = ""
c5 = sc.score_all(d5)["correctness"]["arm3_tshead_nospec"]["p3_math_t0"]
assert c5["correct"] is False and "TRUNCATED_LENGTH" in c5["reasons"] and "EMPTY_CONTENT" in c5["reasons"], c5

# 6. Typed arg check: start_line as string "10" fails
d6 = make_sample()
d6["arm3_tshead_nospec"]["p5_tool_read_t0"]["tool_calls"][0]["parsed_args"]["start_line"] = "10"
c6 = sc.score_all(d6)["correctness"]["arm3_tshead_nospec"]["p5_tool_read_t0"]
assert c6["correct"] is False and "BAD_START_LINE_OR_TYPE" in c6["reasons"], c6


# 7. Non-numeric logprob -> UNAVAILABLE (no crash)
d7 = make_sample()
d7["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][0]["top_logprobs"][0]["logprob"] = "bad"
p6_7 = sc.score_all(d7)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_7["prob_status"] == "PARTIAL_UNAVAILABLE" and p6_7["unavailable_positions"] == 1

# 8. Disjoint top_logprobs ids -> max_abs_dp_shared is None (not 0.0)
d8 = make_sample()
for row in d8["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"]:
    for j, it in enumerate(row["top_logprobs"]):
        it["id"] = 9000 + j
p6_8 = sc.score_all(d8)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_8["max_abs_dp_shared"] is None and p6_8["shared_entry_count"] == 0

# 9. Truncated p3 WITH correct answer "432" still fails due to TRUNCATED_LENGTH
d9 = make_sample()
d9["arm3_tshead_nospec"]["p3_math_t0"]["finish_reason"] = "length"
c9 = sc.score_all(d9)["correctness"]["arm3_tshead_nospec"]["p3_math_t0"]
assert c9["correct"] is False and "TRUNCATED_LENGTH" in c9["reasons"]

# 10. Unknown pid is rejected (not vacuously correct)
assert sc.check_task_correctness("p99_unknown", {"finish_reason": "stop", "content": "hi"})["correct"] is False

# 11. p4 calculator check + bool rejection in _safe_arith_eval
p4_ok = {"finish_reason": "tool_calls", "content": "", "tool_calls": [{"name": "calculator", "parse_ok": True, "parsed_args": {"expression": "(12 + 8) * 3"}}]}
assert sc.check_task_correctness("p4_tool_calc_t0", p4_ok)["correct"] is True
p4_neg = {"finish_reason": "tool_calls", "content": "", "tool_calls": [{"name": "calculator", "parse_ok": True, "parsed_args": {"expression": "-5 + 65"}}]}
assert sc.check_task_correctness("p4_tool_calc_t0", p4_neg)["correct"] is True
try:
    sc._safe_arith_eval("True + 59")
    raise AssertionError("bool constant should have been rejected")
except ValueError:
    pass

# 12. p5 end_line="30" rejected
p5_bad = {"finish_reason": "tool_calls", "content": "", "tool_calls": [{"name": "read_file", "parse_ok": True, "parsed_args": {"path": "/repo/app.py", "start_line": 10, "end_line": "30"}}]}
assert sc.check_task_correctness("p5_tool_read_t0", p5_bad)["correct"] is False


# 13. p6 mismatched token lengths -> first_mm EOF
d13 = make_sample()
d13["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["tokens"].append(999)
p6_13 = sc.score_all(d13)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_13["selected_tokens_exact"] is False and p6_13["first_mm"] == {"pos": 96, "ref": "EOF", "cand": 999}

# 14. p6 partial empty top_logprobs -> PARTIAL_UNAVAILABLE
d14 = make_sample()
d14["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][2]["top_logprobs"] = []
p6_14 = sc.score_all(d14)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_14["prob_status"] == "PARTIAL_UNAVAILABLE" and p6_14["unavailable_positions"] == 1

# 15. p6 item missing "id" -> PARTIAL_UNAVAILABLE
d15 = make_sample()
d15["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][4]["top_logprobs"][0].pop("id")
p6_15 = sc.score_all(d15)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert p6_15["prob_status"] == "PARTIAL_UNAVAILABLE" and p6_15["unavailable_positions"] == 1

# 16. p5 wrong path rejected
p5_bad_path = {"finish_reason": "tool_calls", "content": "", "tool_calls": [{"name": "read_file", "parse_ok": True, "parsed_args": {"path": "/etc/passwd", "start_line": 10, "end_line": 30}}]}
assert sc.check_task_correctness("p5_tool_read_t0", p5_bad_path)["correct"] is False

# 17. arm4 vs arm1 pair label + reasoning_mm_char exact index
d17 = make_sample()
d17["arm4_tshead_spec"] = copy.deepcopy(d17["arm3_tshead_nospec"])
d17["arm4_tshead_spec"]["p3_math_t0"]["reasoning_content"] = "oX"
r17 = sc.score_all(d17)["pairs"]["combined_arm4_vs_arm1"]["p3_math_t0"]
assert r17["reasoning_exact"] is False and r17["reasoning_mm_char"] == 1

# 18. p1_ok_t0 & p2_novel_py_t0 REQUIRED_ANSWERS
assert sc.check_task_correctness("p1_ok_t0", {"finish_reason": "stop", "content": "OK."})["correct"] is True
assert sc.check_task_correctness("p1_ok_t0", {"finish_reason": "stop", "content": "NOPE"})["correct"] is False
assert sc.check_task_correctness("p2_novel_py_t0", {"finish_reason": "stop", "content": "def merge_intervals(x): return x"})["correct"] is True
assert sc.check_task_correctness("p2_novel_py_t0", {"finish_reason": "stop", "content": "pass"})["correct"] is False

# 19. max_abs_dlogprob_shared & mean_abs_dp_shared exact checks
d19 = make_sample()
orig_lp = d19["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][0]["top_logprobs"][0]["logprob"]
new_lp = orig_lp - 0.10
d19["arm3_tshead_nospec"]["p6_raw_completion_nprobs"]["probs"][0]["top_logprobs"][0]["logprob"] = new_lp
p6_19 = sc.score_all(d19)["pairs"]["tshead_vs_fullhead_spec_off_arm3_vs_arm1"]["p6_raw_completion_nprobs"]
assert abs(p6_19["max_abs_dlogprob_shared"] - 0.10) < 1e-12
expected_mean_dp = abs(math.exp(orig_lp) - math.exp(new_lp)) / (96 * 10)
assert abs(p6_19["mean_abs_dp_shared"] - expected_mean_dp) < 1e-12

# 20. Negated math answer must fail even if 432 appears
c20 = sc.check_task_correctness("p3_math_t0", {"finish_reason": "stop", "content": "The answer is NOT 432, it is 431."})
assert c20["correct"] is False and "WRONG_ANSWER" in c20["reasons"], c20
c20b = sc.check_task_correctness("p3_math_t0_512", {"finish_reason": "stop", "content": "17*23+41 = 432"})
assert c20b["correct"] is True, c20b

# 21. p1 must reject padded OK strings
assert sc.check_task_correctness("p1_ok_t0", {"finish_reason": "stop", "content": "OK..."})["correct"] is False
assert sc.check_task_correctness("p1_ok_t0", {"finish_reason": "stop", "content": "OK extra"})["correct"] is False
assert sc.check_task_correctness("p1_ok_t0", {"finish_reason": "stop", "content": "OK"})["correct"] is True

# 22. p2 must reject a mention without a real function body
assert sc.check_task_correctness("p2_novel_py_t0", {"finish_reason": "stop", "content": "I would write def merge_intervals later"})["correct"] is False
assert sc.check_task_correctness("p2_novel_py_t0", {"finish_reason": "stop", "content": "def merge_intervals(intervals):\n    pass"})["correct"] is False
assert sc.check_task_correctness(
    "p2_novel_py_t0",
    {"finish_reason": "stop", "content": "```python\ndef merge_intervals(intervals):\n    return intervals\n```"},
)["correct"] is True

print("ALL_22_SCORE_4ARM_V2_MUTATION_TESTS=PASS")
