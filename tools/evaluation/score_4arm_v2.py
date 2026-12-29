"""Repaired probability & task-correctness scorer for UsualKettle 4-arm JSON results.

Separates:
1. Greedy parity (selected token IDs & exact string equality),
2. Sampled distribution fidelity (matched by token id from top_logprobs, exp(logprob), missing => UNAVAILABLE),
3. Task correctness (finish_reason truncation checks, nonempty required content, typed tool-call validation).
"""
import ast, json, math, re, sys
from pathlib import Path

_FINAL_432 = re.compile(
    r"(?i)(?:(?:the\s+)?(?:final\s+)?(?:answer|result)\s*(?:is|=|:)?\s*"
    r"|17\s*\*\s*23\s*\+\s*41\s*=\s*)?432\.?"
)
_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def _p1_ok(content: str, _tcs) -> bool:
    s = content.strip()
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()
    return s == "OK"


def _extract_python(content: str) -> str:
    fences = _CODE_FENCE.findall(content)
    if fences:
        return "\n\n".join(fences)
    return content


def _p2_merge_intervals(content: str, _tcs) -> bool:
    src = _extract_python(content)
    try:
        tree = ast.parse(src)
    except (SyntaxError, RecursionError, ValueError):
        return False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "merge_intervals":
            if not (node.args.args or node.args.posonlyargs):
                return False
            if not node.body:
                return False
            if not any(isinstance(stmt, ast.Return) and stmt.value is not None for stmt in ast.walk(node)):
                return False
            return True
    return False


def _p3_math_432(content: str, _tcs) -> bool:
    return _FINAL_432.fullmatch(content.strip()) is not None


REQUIRED_ANSWERS = {
    "p1_ok_t0": _p1_ok,
    "p2_novel_py_t0": _p2_merge_intervals,
    "p3_math_t0": _p3_math_432,
    "p3_math_t0_512": _p3_math_432,
}

def _safe_arith_eval(expr: str):
    node = ast.parse(expr, mode="eval").body
    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _ev(n.operand)
            return +val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp):
            a, b = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return a / b
        raise ValueError(f"Unsupported AST: {ast.dump(n)}")
    return _ev(node)

def check_task_correctness(pid: str, rec: dict) -> dict:
    if not isinstance(rec, dict):
        return {"applicable": True, "correct": False, "reasons": ["INVALID_RECORD"]}
    if pid == "p6_raw_completion_nprobs":
        toks = rec.get("tokens")
        return {"applicable": False, "correct": isinstance(toks, list) and bool(toks) and all(type(t) is int and t >= 0 for t in toks), "status": "COMPLETION"}
    finish = rec.get("finish_reason")
    content, tcs = rec.get("content"), rec.get("tool_calls")
    content = "" if content is None else content
    tcs = [] if tcs is None else tcs
    if not isinstance(content, str) or not isinstance(tcs, list) or not all(isinstance(t, dict) for t in tcs):
        return {"applicable": True, "correct": False, "reasons": ["INVALID_SHAPE"]}
    truncated = (finish == "length")
    reasons = []
    if truncated:
        reasons.append("TRUNCATED_LENGTH")
    if pid in REQUIRED_ANSWERS:
        if tcs:
            reasons.append("UNEXPECTED_TOOL")
        if finish not in ("stop",):
            reasons.append(f"BAD_FINISH_{finish}")
        if not content.strip():
            reasons.append("EMPTY_CONTENT")
        elif not REQUIRED_ANSWERS[pid](content, tcs):
            reasons.append("WRONG_ANSWER")
    elif pid == "p4_tool_calc_t0":
        if finish not in ("tool_calls", "stop"):
            reasons.append(f"BAD_FINISH_{finish}")
        if len(tcs) != 1:
            reasons.append(f"EXPECTED_1_TOOL_GOT_{len(tcs)}")
        else:
            tc = tcs[0]
            if tc.get("name") != "calculator":
                reasons.append(f"BAD_TOOL_NAME_{tc.get('name')}")
            if tc.get("parse_ok") is not True:
                reasons.append("TOOL_JSON_PARSE_FAIL")
            args = tc.get("parsed_args")
            if not isinstance(args, dict) or set(args) != {"expression"} or not isinstance(args["expression"], str):
                reasons.append("BAD_EXPRESSION_TYPE")
            else:
                try:
                    val = _safe_arith_eval(args["expression"])
                    if val != 60:
                        reasons.append(f"EXPR_EVAL_{val}_NE_60")
                except Exception:
                    reasons.append("EXPR_EVAL_FAIL")
    elif pid == "p5_tool_read_t0":
        if finish not in ("tool_calls", "stop"):
            reasons.append(f"BAD_FINISH_{finish}")
        if len(tcs) != 1:
            reasons.append(f"EXPECTED_1_TOOL_GOT_{len(tcs)}")
        else:
            tc = tcs[0]
            if tc.get("name") != "read_file":
                reasons.append(f"BAD_TOOL_NAME_{tc.get('name')}")
            if tc.get("parse_ok") is not True:
                reasons.append("TOOL_JSON_PARSE_FAIL")
            args = tc.get("parsed_args")
            if not isinstance(args, dict) or set(args) != {"path", "start_line", "end_line"}:
                reasons.append("BAD_ARGS_TYPE")
            else:
                if args.get("path") != "/repo/app.py":
                    reasons.append("BAD_PATH")
                if type(args.get("start_line")) is not int or args.get("start_line") != 10:
                    reasons.append("BAD_START_LINE_OR_TYPE")
                if type(args.get("end_line")) is not int or args.get("end_line") != 30:
                    reasons.append("BAD_END_LINE_OR_TYPE")
    else:
        reasons.append(f"UNKNOWN_PID_{pid}")
    return {
        "applicable": True,
        "scope": "syntax_only" if pid == "p2_novel_py_t0" else "response",
        "finish_reason": finish,
        "truncated": truncated,
        "content_nonempty": bool(content.strip()),
        "correct": len(reasons) == 0,
        "reasons": reasons,
    }

def _extract_top_logprobs(entry: dict):
    """Return list of (id, logprob, prob) from entry['top_logprobs'], or None if missing."""
    if not isinstance(entry, dict):
        return None
    tlp = entry.get("top_logprobs")
    if not isinstance(tlp, list) or len(tlp) == 0:
        return None
    out = []
    seen = set()
    for item in tlp:
        if not isinstance(item, dict) or "id" not in item or "logprob" not in item:
            return None
        tid = item["id"]
        if type(tid) is not int or tid < 0 or tid in seen or type(item["logprob"]) not in (int, float):
            return None
        seen.add(tid)
        try:
            lp = float(item["logprob"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(lp) or lp > 1e-6:
            return None
        out.append((tid, lp, math.exp(lp)))
    return out if math.fsum(row[2] for row in out) <= 1.0001 else None

def score_completion_pair(ref: dict, cand: dict) -> dict:
    rt = ref.get("tokens") or []
    ct = cand.get("tokens") or []
    valid_tokens = all(isinstance(row, list) and row and all(type(t) is int and t >= 0 for t in row)
                       for row in (rt, ct))
    if not valid_tokens:
        return {"selected_tokens_exact": False, "prob_status": "UNAVAILABLE"}
    first_mm = None
    for i in range(min(len(rt), len(ct))):
        if rt[i] != ct[i]:
            first_mm = {"pos": i, "ref": rt[i], "cand": ct[i]}
            break
    if first_mm is None and len(rt) != len(ct):
        p = min(len(rt), len(ct))
        first_mm = {"pos": p, "ref": "EOF" if len(rt) < len(ct) else rt[p], "cand": "EOF" if len(ct) < len(rt) else ct[p]}

    rprobs = ref.get("probs") or []
    cprobs = cand.get("probs") or []
    if not isinstance(rprobs, list) or not isinstance(cprobs, list):
        rprobs, cprobs = [], []
    n_aligned = min(len(rprobs), len(cprobs), len(rt), len(ct))
    if n_aligned == 0:
        return {
            "selected_tokens_exact": first_mm is None,
            "selected_tokens_len": [len(rt), len(ct)],
            "first_mm": first_mm,
            "prob_status": "UNAVAILABLE",
        }

    ranked_matches = 0
    valid_positions = 0
    unavailable_positions = max(len(rt), len(ct), len(rprobs), len(cprobs)) - n_aligned
    set_overlaps = []
    shared_dps = []
    shared_dlps = []
    max_dp = 0.0
    max_dp_pos = None
    max_dlp = 0.0

    for i in range(n_aligned):
        rl = _extract_top_logprobs(rprobs[i])
        cl = _extract_top_logprobs(cprobs[i])
        if rl is None or cl is None:
            unavailable_positions += 1
            continue
        valid_positions += 1
        r_ids = [x[0] for x in rl]
        c_ids = [x[0] for x in cl]
        if len(r_ids) == 10 and r_ids == c_ids:
            ranked_matches += 1
        rmap = {x[0]: (x[1], x[2]) for x in rl}
        cmap = {x[0]: (x[1], x[2]) for x in cl}
        shared = set(rmap) & set(cmap)
        set_overlaps.append(len(shared))
        for tid in shared:
            dlp = abs(rmap[tid][0] - cmap[tid][0])
            dp = abs(rmap[tid][1] - cmap[tid][1])
            shared_dps.append(dp)
            shared_dlps.append(dlp)
            if dp > max_dp:
                max_dp = dp
                max_dp_pos = {"pos": i, "id": tid, "ref_p": rmap[tid][1], "cand_p": cmap[tid][1]}
            if dlp > max_dlp:
                max_dlp = dlp

    if valid_positions == 0:
        return {
            "selected_tokens_exact": first_mm is None,
            "selected_tokens_len": [len(rt), len(ct)],
            "first_mm": first_mm,
            "prob_status": "UNAVAILABLE",
            "unavailable_positions": unavailable_positions,
        }

    return {
        "selected_tokens_exact": first_mm is None,
        "selected_tokens_len": [len(rt), len(ct)],
        "first_mm": first_mm,
        "prob_status": "OK" if unavailable_positions == 0 else "PARTIAL_UNAVAILABLE",
        "valid_positions": valid_positions,
        "unavailable_positions": unavailable_positions,
        "ranked_top10_matches": ranked_matches,
        "top10_set_overlap_mean": sum(set_overlaps) / len(set_overlaps),
        "top10_set_overlap_min": min(set_overlaps),
        "probs_len": [len(rprobs), len(cprobs)],
        "probs_len_match": len(rprobs) == len(cprobs),
        "shared_entry_count": len(shared_dps),
        "max_abs_dp_shared": max_dp if shared_dps else None,
        "max_abs_dp_detail": max_dp_pos,
        "mean_abs_dp_shared": (sum(shared_dps) / len(shared_dps)) if shared_dps else None,
        "max_abs_dlogprob_shared": max_dlp if shared_dlps else None,
    }

def score_chat_pair(ref: dict, cand: dict) -> dict:
    c_eq = (ref.get("content") or "") == (cand.get("content") or "")
    rc_eq = (ref.get("reasoning_content") or "") == (cand.get("reasoning_content") or "")
    rtcs = ref.get("tool_calls") or []
    ctcs = cand.get("tool_calls") or []
    tc_eq = (
        [t.get("name") for t in rtcs] == [t.get("name") for t in ctcs]
        and [json.dumps(t.get("parsed_args"), sort_keys=True) for t in rtcs] == [json.dumps(t.get("parsed_args"), sort_keys=True) for t in ctcs]
        and all(t.get("parse_ok") is True for t in rtcs)
        and all(t.get("parse_ok") is True for t in ctcs)
    )
    return {
        "field_exact": c_eq and rc_eq and tc_eq and ref.get("finish_reason") == cand.get("finish_reason"),
        "content_exact": c_eq,
        "reasoning_exact": rc_eq,
        "tool_calls_exact": tc_eq,
        "reasoning_mm_char": None if rc_eq else next(
            (i for i, (a, b) in enumerate(zip(ref.get("reasoning_content") or "", cand.get("reasoning_content") or "")) if a != b),
            min(len(ref.get("reasoning_content") or ""), len(cand.get("reasoning_content") or "")),
        ),
    }

def score_all(data: dict) -> dict:
    arms = list(data.keys())
    per_arm_correctness = {
        arm: {pid: check_task_correctness(pid, rec) for pid, rec in arm_data.items()}
        for arm, arm_data in data.items()
    }
    pairs = {}
    for label, r_name, c_name in [
        ("spec_on_vs_off_fullhead_arm2_vs_arm1", "arm1_fullhead_nospec", "arm2_fullhead_spec"),
        ("tshead_vs_fullhead_spec_off_arm3_vs_arm1", "arm1_fullhead_nospec", "arm3_tshead_nospec"),
        ("tshead_vs_fullhead_spec_on_arm4_vs_arm2", "arm2_fullhead_spec", "arm4_tshead_spec"),
        ("combined_arm4_vs_arm1", "arm1_fullhead_nospec", "arm4_tshead_spec"),
    ]:
        if r_name in data and c_name in data:
            p_out = {}
            for pid in data[r_name]:
                if pid not in data[c_name]:
                    continue
                if pid == "p6_raw_completion_nprobs":
                    p_out[pid] = score_completion_pair(data[r_name][pid], data[c_name][pid])
                else:
                    p_out[pid] = score_chat_pair(data[r_name][pid], data[c_name][pid])
            pairs[label] = p_out
    expected = {"arm1_fullhead_nospec", "arm2_fullhead_spec", "arm3_tshead_nospec", "arm4_tshead_spec"}
    common = {"p1_ok_t0", "p2_novel_py_t0", "p4_tool_calc_t0", "p5_tool_read_t0", "p6_raw_completion_nprobs"}
    complete = (set(arms) == expected and
                any(all(set(row) == common | {pid} for row in data.values())
                    for pid in ("p3_math_t0", "p3_math_t0_512")))
    return {"arms": arms, "complete_matrix": complete, "correctness": per_arm_correctness, "pairs": pairs}

if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = score_all(json.loads(src.read_text()))
    print(json.dumps(out, indent=2))
