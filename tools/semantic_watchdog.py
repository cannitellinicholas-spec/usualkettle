#!/usr/bin/env python3
"""UsualKettle UK-236 Offline Deterministic Semantic Watchdog & Bounded Recovery.

Implements the Two-Brain deterministic watchdog architecture (UK-236):
  - Deterministic validators reject syntactically valid wrong totals, bad
    path/argument types, repeated-character/script-fusion corruption, and
    incomplete/truncated answers, while keeping legitimate accented text passing.
  - Heuristic/learned-style anomalies emit ADVISORY_ALERT only and NEVER trigger
    rollback or retry.
  - Streaming early-abort watchdog stops runaway repetition mid-stream before
    committing or wasting decode/thermal budget.
  - Bounded recovery enforces strict retry limits, transactional rollback of
    ephemeral state, idempotent task execution, fail-closed thermal/host gates,
    and a strict zero-replay invariant for side-effecting tool calls.

Zero external dependencies (Python 3 stdlib only). Offline/isolated prototype
from the N086 review.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import decimal
import enum
import hashlib
import json
import math
import posixpath
import re
import unicodedata
from decimal import Decimal
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Enums & Core Data Structures
# ---------------------------------------------------------------------------

class Severity(str, enum.Enum):
    HARD_REJECT = "HARD_REJECT"
    ADVISORY_ALERT = "ADVISORY_ALERT"


class EffectClass(str, enum.Enum):
    READ_ONLY = "READ_ONLY"
    IDEMPOTENT_WITH_KEY = "IDEMPOTENT_WITH_KEY"
    SIDE_EFFECTING = "SIDE_EFFECTING"


class RecoveryStatus(str, enum.Enum):
    ACCEPTED = "ACCEPTED"
    RECOVERED = "RECOVERED"
    REJECTED_RETRY_EXHAUSTED = "REJECTED_RETRY_EXHAUSTED"
    BLOCKED_SIDE_EFFECT_COMMITTED = "BLOCKED_SIDE_EFFECT_COMMITTED"
    BLOCKED_NON_RETRYABLE = "BLOCKED_NON_RETRYABLE"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"


class SideEffectState(str, enum.Enum):
    PLANNED = "PLANNED"
    DISPATCHED_UNCERTAIN = "DISPATCHED_UNCERTAIN"
    COMMITTED = "COMMITTED"
    ROLLED_BACK_PRE_EXEC = "ROLLED_BACK_PRE_EXEC"


class SideEffectReplayError(RuntimeError):
    """Raised if code ever attempts to replay a dispatched/committed side effect."""


@dataclasses.dataclass(frozen=True)
class ValidationIssue:
    code: str
    field: str
    severity: Severity
    retryable: bool
    detail: str
    evidence: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "severity": self.severity.value,
            "retryable": self.retryable,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclasses.dataclass
class ModelResponse:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    finish_reason: Optional[str] = "stop"
    exit_code: int = 0
    usage: Dict[str, Any] = dataclasses.field(default_factory=dict)
    temp_max_c: Optional[float] = None
    host: Optional[str] = None
    slot_id: Optional[str] = None
    raw_metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ArgSpec:
    name: str
    arg_type: str  # "int", "number", "str", "bool", "list", "dict"
    required: bool = True
    kind: str = "generic"  # "generic", "path", "symbol", "arith_expr"
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    non_empty: bool = False
    expected_value: Any = None
    expected_eval_value: Optional[Decimal] = None


@dataclasses.dataclass(frozen=True)
class ToolSpec:
    name: str
    effect_class: EffectClass
    args: Tuple[ArgSpec, ...] = ()
    additional_properties: bool = False
    line_range_pair: Optional[Tuple[str, str]] = None  # e.g. ("start_line", "end_line")
    max_line_span: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class TableTotalSpec:
    """Deterministic ground-truth spec for table/count arithmetic checks."""
    rows: Dict[str, Tuple[int, ...]]  # e.g. {"Yes": (0,4,1,24), ...}
    expected_named_totals: Dict[str, int]  # e.g. {"all_rows": 264, "no_high": 19, ...}
    label_patterns: Dict[str, str] = dataclasses.field(default_factory=dict)
    pct_tolerance: float = 0.15


@dataclasses.dataclass(frozen=True)
class JsonTotalSpec:
    """Deterministic self-consistency & oracle spec for structured JSON totals."""
    items_key: Optional[str] = None
    item_value_key: Optional[str] = None
    breakdown_key: Optional[str] = None
    total_key: str = "total"
    additive_keys: Tuple[str, ...] = ()  # e.g. ("subtotal", "tax") -> total_key
    expected_total: Optional[Decimal] = None
    tolerance: Decimal = Decimal("0")


@dataclasses.dataclass
class TaskSpec:
    task_id: str
    prompt_text: str = ""
    require_nonempty_content: bool = True
    allowed_finish_reasons: Tuple[str, ...] = ("stop",)
    expect_json: bool = False
    required_json_keys: Tuple[str, ...] = ()
    expect_python: bool = False
    required_python_symbols: Tuple[str, ...] = ()
    required_exact_content: Optional[str] = None
    expected_final_number: Optional[Decimal] = None
    table_total_spec: Optional[TableTotalSpec] = None
    json_total_spec: Optional[JsonTotalSpec] = None
    tools: Dict[str, ToolSpec] = dataclasses.field(default_factory=dict)
    min_tool_calls: int = 0
    max_tool_calls: Optional[int] = None
    workspace_root: Optional[str] = None
    known_paths: Optional[Set[str]] = None
    known_symbols: Optional[Set[str]] = None
    expect_multilingual: bool = False
    allow_cjk_fusion: bool = False
    min_non_ascii_repeat: int = 3
    min_ascii_letter_repeat: int = 6
    min_punct_repeat: int = 12
    min_ngram_repeats: int = 6
    check_reasoning_corruption: bool = True
    host_thermal_limit_c: Optional[float] = None
    max_tokens: int = 256
    max_tokens_ceiling: int = 1024
    # Original UTF-8 source, current parameter name, requested replacement.
    python_rename: Optional[Tuple[str, str, str]] = None

    def payload_digest(self) -> str:
        canonical = {
            "task_id": self.task_id,
            "prompt_text": self.prompt_text,
            "require_nonempty_content": self.require_nonempty_content,
            "allowed_finish_reasons": list(self.allowed_finish_reasons),
            "expect_json": self.expect_json,
            "required_json_keys": list(self.required_json_keys),
            "expect_python": self.expect_python,
            "required_python_symbols": list(self.required_python_symbols),
            "required_exact_content": self.required_exact_content,
            "expected_final_number": str(self.expected_final_number) if self.expected_final_number is not None else None,
            "min_tool_calls": self.min_tool_calls,
            "max_tool_calls": self.max_tool_calls,
            "workspace_root": self.workspace_root,
            "expect_multilingual": self.expect_multilingual,
            "max_tokens": self.max_tokens,
        }
        if self.python_rename is not None:
            canonical["python_rename"] = self.python_rename
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Strict JSON & Safe Arithmetic Helpers
# ---------------------------------------------------------------------------

class DuplicateKeyError(ValueError):
    """Raised when JSON input contains duplicate object keys."""


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKeyError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_json_const(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly: no duplicate keys, no NaN/Infinity, no trailing junk."""
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_json_const,
    )


def safe_arith_eval(expr: str, max_nodes: int = 64) -> Decimal:
    """Deterministically evaluate a pure arithmetic expression using Decimal.

    Rejects booleans, variables, calls, bitwise ops, huge exponents, and div-by-zero.
    """
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 256:
        raise ValueError("Invalid arithmetic expression string")
    tree = ast.parse(expr, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError(f"Expression too complex ({len(nodes)} AST nodes)")

    def _ev(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("Non-finite float constant")
            return Decimal(str(node.value))
        if isinstance(node, ast.UnaryOp):
            val = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            a = _ev(node.left)
            b = _ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise ValueError("Division by zero")
                return a / b
            if isinstance(node.op, ast.FloorDiv):
                if b == 0:
                    raise ValueError("Floor division by zero")
                return a // b
            if isinstance(node.op, ast.Mod):
                if b == 0:
                    raise ValueError("Modulo by zero")
                return a % b
            if isinstance(node.op, ast.Pow):
                if b != int(b) or abs(int(b)) > 16 or abs(a) > Decimal("1e6"):
                    raise ValueError("Exponent out of safe bounds")
                return a ** int(b)
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    res = _ev(tree.body)
    if not res.is_finite():
        raise ValueError("Non-finite evaluation result")
    return res


def _to_decimal_strict(v: Any) -> Optional[Decimal]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return Decimal(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return Decimal(str(v))
    if isinstance(v, Decimal):
        return v if v.is_finite() else None
    return None


# ---------------------------------------------------------------------------
# 1. Corruption & Repeated-Character Validator (Accented-Text Safe)
# ---------------------------------------------------------------------------

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_CJK_FUSION = re.compile(r"(?:[A-Za-z][\u4e00-\u9fff]|[\}\]][\u4e00-\u9fff])")
_RE_HEX_LITERAL = re.compile(r"\b0[xX][0-9a-fA-F]+\b")
_RE_NON_DIVIDER_PUNCT = frozenset("!?,;:@$%^&|\\/<>()[]{}")
_RE_PURE_FORMAT_NGRAM = re.compile(r"^[\s\-=*_#~|.0]+$")
_RE_LATIN_ACCENTED = re.compile(r"[^\x00-\x7f]")


def _has_cjk(text: str) -> bool:
    return bool(_RE_CJK.search(text))


def _hex_literal_spans(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in _RE_HEX_LITERAL.finditer(text)]


def _in_spans(idx: int, spans: List[Tuple[int, int]]) -> bool:
    for lo, hi in spans:
        if lo <= idx < hi:
            return True
    return False


def _find_contiguous_ngram_loop(text: str, min_repeats: int = 6, max_len: int = 24) -> Optional[Dict[str, Any]]:
    """Detect contiguous repetition of a 2..max_len char pattern >= min_repeats times.

    Uses exact L-aligned block sampling (O(n log max_len), zero regex backtracking):
    any contiguous run of R >= 2 copies of a length-L pattern at any offset MUST
    contain at least (R - 1) identical consecutive L-aligned blocks.
    Ignores pure formatting/divider/whitespace/zero-padding patterns.
    """
    n = len(text)
    if n < 2 * min_repeats:
        return None
    need_blocks = min_repeats - 1
    max_l = min(max_len, n // min_repeats)
    for unit_len in range(2, max_l + 1):
        n_blocks = n // unit_len
        if n_blocks < need_blocks:
            break
        prev = text[0:unit_len]
        run_blocks = 1
        run_start_block = 0
        for b in range(1, n_blocks):
            pos = b * unit_len
            cur = text[pos : pos + unit_len]
            if cur == prev:
                run_blocks += 1
            else:
                if run_blocks >= need_blocks:
                    found = _verify_block_run(text, run_start_block * unit_len, (run_start_block + run_blocks) * unit_len, unit_len, min_repeats)
                    if found is not None:
                        return found
                prev = cur
                run_blocks = 1
                run_start_block = b
        if run_blocks >= need_blocks:
            found = _verify_block_run(text, run_start_block * unit_len, (run_start_block + run_blocks) * unit_len, unit_len, min_repeats)
            if found is not None:
                return found
    return None


def _verify_block_run(
    text: str,
    start: int,
    end: int,
    unit_len: int,
    min_repeats: int,
) -> Optional[Dict[str, Any]]:
    n = len(text)
    while start > 0 and text[start - 1] == text[start - 1 + unit_len]:
        start -= 1
    while end < n and text[end] == text[end - unit_len]:
        end += 1
    reps = (end - start) // unit_len
    if reps < min_repeats:
        return None
    unit = text[start : start + unit_len]
    if _RE_PURE_FORMAT_NGRAM.match(unit):
        return None
    if not any(ch.isalnum() or ord(ch) > 127 for ch in unit):
        return None
    return {"ngram": unit, "repeats": reps, "start": start, "end": start + reps * unit_len}


def validate_text_corruption(
    text: str,
    field_name: str,
    spec: TaskSpec,
) -> List[ValidationIssue]:
    """Deterministic corruption & repetition validator that preserves legitimate accented text."""
    issues: List[ValidationIssue] = []
    if not text:
        return issues

    # 1. Raw control chars, U+FFFD replacement char, unpaired surrogates
    for idx, ch in enumerate(text):
        cp = ord(ch)
        if cp == 0xFFFD or (0xD800 <= cp <= 0xDFFF) or (cp < 0x20 and ch not in ("\t", "\n", "\r")) or (0x7F <= cp <= 0x9F):
            issues.append(ValidationIssue(
                code="CONTROL_OR_REPLACEMENT_CHAR",
                field=field_name,
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Illegal control/replacement/surrogate codepoint U+{cp:04X} at offset {idx}",
                evidence={"offset": idx, "codepoint": f"U+{cp:04X}"},
            ))
            break

    # Normalize to NFC so decomposed accents (e.g. 'o' + U+0300) behave identically to 'ò'
    nfc = unicodedata.normalize("NFC", text)
    hex_spans = _hex_literal_spans(nfc)

    # 2. Repeated characters (category-aware)
    i = 0
    n = len(nfc)
    found_non_ascii_run = False
    found_ascii_run = False
    found_punct_run = False
    while i < n:
        ch = nfc[i]
        j = i + 1
        while j < n and nfc[j] == ch:
            j += 1
        run_len = j - i
        if run_len >= 3:
            cat = unicodedata.category(ch)
            cp = ord(ch)
            if not found_non_ascii_run and cp > 127 and cat.startswith("L") and run_len >= spec.min_non_ascii_repeat:
                found_non_ascii_run = True
                issues.append(ValidationIssue(
                    code="REPEATED_NON_ASCII_CHAR",
                    field=field_name,
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Repeated non-ASCII letter {ch!r} (U+{cp:04X}) x{run_len} at offset {i}",
                    evidence={"char": ch, "codepoint": f"U+{cp:04X}", "count": run_len, "offset": i},
                ))
            elif (
                not found_ascii_run
                and cp <= 127
                and cat.startswith("L")
                and run_len >= spec.min_ascii_letter_repeat
                and not _in_spans(i, hex_spans)
            ):
                found_ascii_run = True
                issues.append(ValidationIssue(
                    code="REPEATED_ASCII_CHAR",
                    field=field_name,
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Repeated ASCII letter {ch!r} x{run_len} at offset {i}",
                    evidence={"char": ch, "count": run_len, "offset": i},
                ))
            elif not found_punct_run and ch in _RE_NON_DIVIDER_PUNCT and run_len >= spec.min_punct_repeat:
                found_punct_run = True
                issues.append(ValidationIssue(
                    code="REPEATED_PUNCT_RUN",
                    field=field_name,
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Repeated non-divider punctuation {ch!r} x{run_len} at offset {i}",
                    evidence={"char": ch, "count": run_len, "offset": i},
                ))
        i = j

    # 3. Contiguous n-gram stutter loop (skip if already caught a massive single-char run to keep O(n) fast)
    if not found_non_ascii_run and not found_ascii_run:
        loop = _find_contiguous_ngram_loop(nfc, min_repeats=spec.min_ngram_repeats)
        if loop is not None:
            issues.append(ValidationIssue(
                code="REPEATED_NGRAM_LOOP",
                field=field_name,
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Contiguous repeated n-gram {loop['ngram']!r} x{loop['repeats']} at offset {loop['start']}",
                evidence=loop,
            ))

    # 4. Unexpected CJK fusion (e.g. 'Candidate行', '}酸痛', ']管理') when prompt contains no CJK
    prompt_has_cjk = _has_cjk(spec.prompt_text)
    if not prompt_has_cjk and not spec.allow_cjk_fusion:
        m = _RE_CJK_FUSION.search(nfc)
        if m:
            issues.append(ValidationIssue(
                code="UNEXPECTED_SCRIPT_FUSION",
                field=field_name,
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Unexpected CJK script fusion {m.group(0)!r} at offset {m.start()} (prompt has no CJK)",
                evidence={"match": m.group(0), "offset": m.start()},
            ))

    # 5. Advisory-only alert (NEVER triggers rollback/retry!) for isolated non-ASCII Latin accents
    #    in strictly ASCII prompts when expect_multilingual is False.
    if (
        not spec.expect_multilingual
        and spec.prompt_text
        and all(ord(c) < 128 for c in spec.prompt_text)
        and not found_non_ascii_run
    ):
        accents = [
            (idx, ch)
            for idx, ch in enumerate(nfc)
            if ord(ch) > 127 and unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, "")
        ]
        if accents:
            first_idx, first_ch = accents[0]
            issues.append(ValidationIssue(
                code="ADVISORY_UNEXPECTED_ACCENT_IN_ASCII_CONTEXT",
                field=field_name,
                severity=Severity.ADVISORY_ALERT,
                retryable=False,
                detail=(
                    f"Advisory only (no rewind): isolated accented Latin char {first_ch!r} "
                    f"(U+{ord(first_ch):04X}) in ASCII-only prompt context ({len(accents)} occurrence(s))"
                ),
                evidence={
                    "first_char": first_ch,
                    "codepoint": f"U+{ord(first_ch):04X}",
                    "offset": first_idx,
                    "count": len(accents),
                },
            ))

    return issues


# ---------------------------------------------------------------------------
# 2. Incomplete Answer Validator
# ---------------------------------------------------------------------------

_RE_PY_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RE_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _count_fence_toggles(text: str) -> int:
    in_fence = False
    fence_char = ""
    fence_len = 0
    toggles = 0
    for line in text.splitlines():
        s = line.lstrip(" ")
        if not in_fence:
            if s.startswith("```") or s.startswith("~~~"):
                ch = s[0]
                run = 0
                while run < len(s) and s[run] == ch:
                    run += 1
                in_fence = True
                fence_char = ch
                fence_len = run
                toggles += 1
        else:
            if s.startswith(fence_char * fence_len) and s.strip() == fence_char * len(s.strip()):
                in_fence = False
                toggles += 1
    return toggles


def _extract_json_candidate(content: str) -> str:
    s = content.strip()
    m = _RE_JSON_FENCE.search(s)
    if m and s.startswith("```") and s.endswith("```"):
        return m.group(1).strip()
    return s


def validate_completeness(response: ModelResponse, spec: TaskSpec) -> Tuple[List[ValidationIssue], Optional[Any]]:
    """Reject truncated, empty, structurally unclosed, or non-zero-exit answers."""
    issues: List[ValidationIssue] = []
    parsed_json_obj: Optional[Any] = None

    # 1. Process exit / thermal abort check (non-retryable!)
    if response.exit_code == 143 or (
        spec.host_thermal_limit_c is not None
        and response.temp_max_c is not None
        and response.temp_max_c >= spec.host_thermal_limit_c
    ):
        issues.append(ValidationIssue(
            code="THERMAL_ABORT",
            field="meta",
            severity=Severity.HARD_REJECT,
            retryable=False,
            detail=(
                f"Thermal abort / hard limit breach (exit_code={response.exit_code}, "
                f"temp_max_c={response.temp_max_c}, limit={spec.host_thermal_limit_c})"
            ),
            evidence={
                "exit_code": response.exit_code,
                "temp_max_c": response.temp_max_c,
                "limit_c": spec.host_thermal_limit_c,
            },
        ))
        return issues, None

    if response.exit_code != 0:
        issues.append(ValidationIssue(
            code="NON_ZERO_EXIT",
            field="meta",
            severity=Severity.HARD_REJECT,
            retryable=False,
            detail=f"Worker exited with non-zero status {response.exit_code}",
            evidence={"exit_code": response.exit_code},
        ))
        return issues, None

    # 2. finish_reason checks
    fr = response.finish_reason
    if fr == "length":
        issues.append(ValidationIssue(
            code="TRUNCATED_LENGTH",
            field="finish_reason",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail="Model hit token limit (finish_reason='length'); output is incomplete",
            evidence={"finish_reason": fr, "usage": response.usage},
        ))
    elif fr not in spec.allowed_finish_reasons:
        issues.append(ValidationIssue(
            code="BAD_FINISH_REASON",
            field="finish_reason",
            severity=Severity.HARD_REJECT,
            retryable=(fr not in ("abort", "thermal_abort", "content_filter")),
            detail=f"finish_reason={fr!r} not in allowed {list(spec.allowed_finish_reasons)}",
            evidence={"finish_reason": fr, "allowed": list(spec.allowed_finish_reasons)},
        ))

    content = response.content or ""

    # 3. Empty content when final text answer is required (catches reasoning-only truncation!)
    if spec.require_nonempty_content and not content.strip():
        issues.append(ValidationIssue(
            code="EMPTY_CONTENT",
            field="content",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail="Final content is empty (reasoning_content alone is not a completed answer)",
            evidence={"reasoning_len": len(response.reasoning_content or "")},
        ))
        return issues, None

    # 4. Leaked or unclosed <think> tags in final content
    open_think = content.count("<think>")
    close_think = content.count("</think>")
    if close_think > open_think:
        issues.append(ValidationIssue(
            code="LEAKED_THINK_TAG",
            field="content",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail=f"Stray </think> tag leaked into final content (open={open_think}, close={close_think})",
            evidence={"open_think": open_think, "close_think": close_think},
        ))
    elif open_think > close_think:
        issues.append(ValidationIssue(
            code="UNCLOSED_THINK_TAG",
            field="content",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail=f"Unclosed <think> tag in content (open={open_think}, close={close_think})",
            evidence={"open_think": open_think, "close_think": close_think},
        ))

    # 5. Unclosed markdown code fences
    if _count_fence_toggles(content) % 2 == 1:
        issues.append(ValidationIssue(
            code="UNCLOSED_CODE_FENCE",
            field="content",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail="Unclosed markdown code fence in final content",
            evidence={"toggles": _count_fence_toggles(content)},
        ))

    # 6. Exact content requirement (e.g., p1_ok_t0)
    if spec.required_exact_content is not None:
        if content.strip().rstrip(".") != spec.required_exact_content:
            issues.append(ValidationIssue(
                code="WRONG_EXACT_CONTENT",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Expected exact content {spec.required_exact_content!r}, got {content.strip()!r}",
                evidence={"expected": spec.required_exact_content, "got": content.strip()[:80]},
            ))

    # 7. JSON completeness & strictness
    if spec.expect_json:
        cand = _extract_json_candidate(content)
        try:
            parsed_json_obj = strict_json_loads(cand)
        except DuplicateKeyError as exc:
            issues.append(ValidationIssue(
                code="DUPLICATE_JSON_KEY",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=str(exc),
                evidence={"error": str(exc)},
            ))
        except Exception as exc:
            issues.append(ValidationIssue(
                code="INVALID_JSON_OUTPUT",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Invalid/incomplete JSON output: {exc}",
                evidence={"error": str(exc)},
            ))
        else:
            if spec.required_json_keys:
                if not isinstance(parsed_json_obj, dict):
                    issues.append(ValidationIssue(
                        code="BAD_JSON_ROOT_TYPE",
                        field="content",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Expected JSON object, got {type(parsed_json_obj).__name__}",
                        evidence={"got_type": type(parsed_json_obj).__name__},
                    ))
                else:
                    missing = [k for k in spec.required_json_keys if k not in parsed_json_obj]
                    if missing:
                        issues.append(ValidationIssue(
                            code="MISSING_JSON_KEYS",
                            field="content",
                            severity=Severity.HARD_REJECT,
                            retryable=True,
                            detail=f"Missing required JSON keys: {missing}",
                            evidence={"missing": missing},
                        ))

    if spec.python_rename is not None:
        if __package__:
            from . import kettle_rename
        else:
            import kettle_rename
        try:
            contract = spec.python_rename
            if not isinstance(contract, tuple) or len(contract) != 3:
                raise kettle_rename.UnsupportedRename("expected source, old and new")
            expected = kettle_rename.rename_parameter(*contract)
        except kettle_rename.UnsupportedRename:
            issues.append(ValidationIssue(
                code="UNSUPPORTED_PYTHON_RENAME", field="python_rename",
                severity=Severity.HARD_REJECT, retryable=False,
                detail="Cannot establish safe parameter spans for this request.",
            ))
        else:
            if response.tool_calls or not kettle_rename.matches(expected, content):
                issues.append(ValidationIssue(
                    code="WRONG_PYTHON_RENAME", field="content",
                    severity=Severity.HARD_REJECT, retryable=True,
                    detail="Expected only the requested parameter and reference edits.",
                ))

    # 8. Python code completeness & symbol definitions
    if spec.expect_python:
        m = _RE_PY_FENCE.search(content)
        code_src = m.group(1) if m else content
        try:
            mod = ast.parse(code_src)
        except SyntaxError as exc:
            issues.append(ValidationIssue(
                code="INVALID_PYTHON_SYNTAX",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Python syntax error at line {exc.lineno}: {exc.msg}",
                evidence={"lineno": exc.lineno, "msg": exc.msg},
            ))
        else:
            if spec.required_python_symbols:
                defined = {
                    node.name
                    for node in ast.walk(mod)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
                missing_syms = [s for s in spec.required_python_symbols if s not in defined]
                if missing_syms:
                    issues.append(ValidationIssue(
                        code="MISSING_REQUIRED_SYMBOL",
                        field="content",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Missing required Python definitions: {missing_syms}",
                        evidence={"missing": missing_syms, "defined": sorted(defined)},
                    ))

    return issues, parsed_json_obj


# ---------------------------------------------------------------------------
# 3. Syntactically Valid Wrong-Totals & Arithmetic Validator
# ---------------------------------------------------------------------------

_RE_LABELLED_NUM_PCT = re.compile(
    r"(?P<val>-?\d+(?:\.\d+)?)\s*(?:\(\s*(?P<pct>-?\d+(?:\.\d+)?)\s*%\s*\))?"
)
_RE_FINAL_NUM_DECL = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|result|total)\s*(?:is\s+|[:=]\s*)(?P<num>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_STANDALONE_NUM = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def _extract_final_numeric_answer(content: str) -> Optional[Decimal]:
    s = content.strip()
    if not s:
        return None
    clean = s.replace("*", "").replace("`", "")
    # 1. Explicit final answer declaration (take last declaration; catches "The answer is 431, not 432.")
    decl_matches = list(_RE_FINAL_NUM_DECL.finditer(clean))
    if decl_matches:
        return Decimal(decl_matches[-1].group("num"))
    # 2. Strip trailing bold/markdown decorators on last non-empty line
    lines = [ln.strip().strip("*` ") for ln in s.splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1].rstrip(".")
    # Pure numeric last line
    if re.fullmatch(r"-?\d+(?:\.\d+)?", last_line):
        return Decimal(last_line)
    # Equation on last line: "... = 432" or "... = 431 (not 432)"
    if "=" in last_line:
        rhs = last_line.rsplit("=", 1)[1].strip().strip("*` .")
        m_rhs = re.match(r"^(-?\d+(?:\.\d+)?)\b", rhs)
        if m_rhs:
            return Decimal(m_rhs.group(1))
    # Fallback: last standalone number on the last non-empty line
    nums = _RE_STANDALONE_NUM.findall(last_line)
    if nums:
        return Decimal(nums[-1])
    return None


def validate_totals(
    response: ModelResponse,
    spec: TaskSpec,
    parsed_json: Optional[Any],
) -> List[ValidationIssue]:
    """Reject syntactically valid responses containing wrong totals or inconsistent arithmetic."""
    issues: List[ValidationIssue] = []
    content = response.content or ""

    # A. Expected final numeric answer (rejects decoys mentioning the target earlier!)
    if spec.expected_final_number is not None and content.strip():
        extracted = _extract_final_numeric_answer(content)
        if extracted is None:
            issues.append(ValidationIssue(
                code="MISSING_NUMERIC_ANSWER",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"No final numeric answer found (expected {spec.expected_final_number})",
                evidence={"expected": str(spec.expected_final_number)},
            ))
        elif extracted != spec.expected_final_number:
            decoy_mentioned = bool(re.search(rf"\b{re.escape(str(spec.expected_final_number))}\b", content))
            issues.append(ValidationIssue(
                code="ADVERSARIAL_DECOY_ANSWER" if decoy_mentioned else "WRONG_TOTAL",
                field="content",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=(
                    f"Final numeric answer {extracted} != expected {spec.expected_final_number}"
                    + (" (target number appeared earlier as decoy)" if decoy_mentioned else "")
                ),
                evidence={
                    "expected": str(spec.expected_final_number),
                    "got": str(extracted),
                    "decoy_mentioned": decoy_mentioned,
                },
            ))

    # B. Structured JSON total & sum consistency
    if spec.json_total_spec is not None and isinstance(parsed_json, dict):
        js = spec.json_total_spec
        if js.total_key not in parsed_json:
            issues.append(ValidationIssue(
                code="MISSING_TOTAL_FIELD",
                field=f"content.{js.total_key}",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Missing declared total field {js.total_key!r}",
                evidence={"total_key": js.total_key},
            ))
        else:
            declared = _to_decimal_strict(parsed_json[js.total_key])
            if declared is None:
                issues.append(ValidationIssue(
                    code="BAD_TOTAL_TYPE",
                    field=f"content.{js.total_key}",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Declared total {js.total_key!r} has non-numeric type {type(parsed_json[js.total_key]).__name__}",
                    evidence={"got": repr(parsed_json[js.total_key])},
                ))
            else:
                if js.expected_total is not None and abs(declared - js.expected_total) > js.tolerance:
                    issues.append(ValidationIssue(
                        code="WRONG_TOTAL",
                        field=f"content.{js.total_key}",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Declared {js.total_key}={declared} != expected {js.expected_total}",
                        evidence={"declared": str(declared), "expected": str(js.expected_total)},
                    ))
                if js.items_key and js.items_key in parsed_json:
                    items = parsed_json[js.items_key]
                    if not isinstance(items, list):
                        issues.append(ValidationIssue(
                            code="BAD_ITEMS_TYPE",
                            field=f"content.{js.items_key}",
                            severity=Severity.HARD_REJECT,
                            retryable=True,
                            detail=f"Expected list for {js.items_key!r}",
                            evidence={"got_type": type(items).__name__},
                        ))
                    else:
                        computed = Decimal("0")
                        bad_item = False
                        for idx, it in enumerate(items):
                            raw_v = it.get(js.item_value_key) if (js.item_value_key and isinstance(it, dict)) else it
                            dv = _to_decimal_strict(raw_v)
                            if dv is None:
                                bad_item = True
                                issues.append(ValidationIssue(
                                    code="BAD_ITEM_VALUE_TYPE",
                                    field=f"content.{js.items_key}[{idx}]",
                                    severity=Severity.HARD_REJECT,
                                    retryable=True,
                                    detail=f"Non-numeric item value at index {idx}: {raw_v!r}",
                                    evidence={"index": idx, "value": repr(raw_v)},
                                ))
                                break
                            computed += dv
                        if not bad_item and abs(declared - computed) > js.tolerance:
                            issues.append(ValidationIssue(
                                code="TOTAL_SUM_MISMATCH",
                                field=f"content.{js.total_key}",
                                severity=Severity.HARD_REJECT,
                                retryable=True,
                                detail=f"Declared {js.total_key}={declared} != sum({js.items_key})={computed}",
                                evidence={"declared": str(declared), "computed": str(computed)},
                            ))
                if js.breakdown_key and js.breakdown_key in parsed_json:
                    bd = parsed_json[js.breakdown_key]
                    if isinstance(bd, dict):
                        computed = Decimal("0")
                        bad_bd = False
                        for bk, bv in bd.items():
                            dv = _to_decimal_strict(bv)
                            if dv is None:
                                bad_bd = True
                                issues.append(ValidationIssue(
                                    code="BAD_BREAKDOWN_VALUE_TYPE",
                                    field=f"content.{js.breakdown_key}.{bk}",
                                    severity=Severity.HARD_REJECT,
                                    retryable=True,
                                    detail=f"Non-numeric breakdown value for {bk!r}: {bv!r}",
                                    evidence={"key": bk, "value": repr(bv)},
                                ))
                                break
                            computed += dv
                        if not bad_bd and abs(declared - computed) > js.tolerance:
                            issues.append(ValidationIssue(
                                code="TOTAL_SUM_MISMATCH",
                                field=f"content.{js.total_key}",
                                severity=Severity.HARD_REJECT,
                                retryable=True,
                                detail=f"Declared {js.total_key}={declared} != sum({js.breakdown_key})={computed}",
                                evidence={"declared": str(declared), "computed": str(computed)},
                            ))
                if js.additive_keys:
                    computed = Decimal("0")
                    ok_add = True
                    for ak in js.additive_keys:
                        dv = _to_decimal_strict(parsed_json.get(ak))
                        if dv is None:
                            ok_add = False
                            issues.append(ValidationIssue(
                                code="BAD_ADDITIVE_FIELD",
                                field=f"content.{ak}",
                                severity=Severity.HARD_REJECT,
                                retryable=True,
                                detail=f"Missing or non-numeric additive field {ak!r}",
                                evidence={"field": ak},
                            ))
                            break
                        computed += dv
                    if ok_add and abs(declared - computed) > js.tolerance:
                        issues.append(ValidationIssue(
                            code="TOTAL_SUM_MISMATCH",
                            field=f"content.{js.total_key}",
                            severity=Severity.HARD_REJECT,
                            retryable=True,
                            detail=f"Declared {js.total_key}={declared} != sum({list(js.additive_keys)})={computed}",
                            evidence={"declared": str(declared), "computed": str(computed)},
                        ))

    # C. Table / Inventory count + percentage check
    if spec.table_total_spec is not None and content.strip():
        ts = spec.table_total_spec
        ground_total = sum(sum(v) for v in ts.rows.values())
        clean_md = content.replace("**", "").replace("`", "")

        # Extract claimed named metrics from JSON (if parsed_json) or labelled markdown prose
        claimed_total: Optional[int] = None
        for metric_name, expected_val in ts.expected_named_totals.items():
            got_val: Optional[Decimal] = None
            got_pct: Optional[Decimal] = None

            if isinstance(parsed_json, dict) and metric_name in parsed_json:
                got_val = _to_decimal_strict(parsed_json[metric_name])
                pct_key = f"{metric_name}_pct"
                if pct_key in parsed_json:
                    got_pct = _to_decimal_strict(parsed_json[pct_key])
            else:
                pat = ts.label_patterns.get(metric_name)
                if pat:
                    m = re.search(pat + r"\s*[:=]\s*" + _RE_LABELLED_NUM_PCT.pattern, clean_md, re.IGNORECASE)
                    if m:
                        got_val = Decimal(m.group("val"))
                        if m.group("pct") is not None:
                            got_pct = Decimal(m.group("pct"))

            if got_val is None:
                issues.append(ValidationIssue(
                    code="MISSING_REQUIRED_TOTAL",
                    field=f"content.{metric_name}",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Required metric {metric_name!r} missing from response",
                    evidence={"metric": metric_name, "expected": expected_val},
                ))
                continue

            if metric_name == "all_rows":
                claimed_total = int(got_val)

            if got_val != Decimal(expected_val):
                issues.append(ValidationIssue(
                    code="WRONG_TOTAL",
                    field=f"content.{metric_name}",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Metric {metric_name!r} reported {got_val}, expected {expected_val} (table sum={ground_total})",
                    evidence={"metric": metric_name, "got": str(got_val), "expected": expected_val},
                ))

            # Percentage self-consistency check against true table total (and claimed total if given)
            if got_pct is not None and ground_total > 0:
                true_pct = (Decimal(expected_val) * Decimal(100)) / Decimal(ground_total)
                if abs(float(got_pct) - float(true_pct)) > ts.pct_tolerance:
                    issues.append(ValidationIssue(
                        code="PCT_MISMATCH",
                        field=f"content.{metric_name}_pct",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Metric {metric_name!r} percentage {got_pct}% != expected {float(true_pct):.2f}%",
                        evidence={
                            "metric": metric_name,
                            "got_pct": float(got_pct),
                            "expected_pct": round(float(true_pct), 2),
                            "claimed_total": claimed_total,
                            "ground_total": ground_total,
                        },
                    ))

    return issues


# ---------------------------------------------------------------------------
# 4. Path, Symbol & Argument-Type Tool-Call Validator
# ---------------------------------------------------------------------------

def _normalize_and_check_path(raw_path: str, workspace_root: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Validate path string and normalize POSIX path; returns (norm_path, error_code_or_none)."""
    if not raw_path or not raw_path.strip():
        return None, "BAD_PATH_EMPTY"
    if "\x00" in raw_path or any(ord(c) < 0x20 for c in raw_path):
        return None, "BAD_PATH_CONTROL_CHAR"
    # Reject Windows backslash traversal tricks too
    cleaned = raw_path.replace("\\", "/")
    parts = cleaned.split("/")
    if ".." in parts:
        # Check if normalized path stays inside workspace_root; even better, reject explicit traversal escaping root
        norm = posixpath.normpath(cleaned)
        if workspace_root:
            root = posixpath.normpath(workspace_root.replace("\\", "/"))
            joined = posixpath.normpath(posixpath.join(root, cleaned)) if not cleaned.startswith("/") else norm
            if joined != root and not joined.startswith(root.rstrip("/") + "/"):
                return None, "BAD_PATH_TRAVERSAL"
            return joined, None
        return None, "BAD_PATH_TRAVERSAL"
    norm = posixpath.normpath(cleaned)
    if workspace_root:
        root = posixpath.normpath(workspace_root.replace("\\", "/"))
        joined = posixpath.normpath(posixpath.join(root, norm)) if not norm.startswith("/") else norm
        if joined != root and not joined.startswith(root.rstrip("/") + "/"):
            return None, "BAD_PATH_OUTSIDE_WORKSPACE"
        return joined, None
    return norm, None


def _check_arg_type(val: Any, expected_type: str) -> Optional[str]:
    if expected_type == "int":
        if type(val) is bool:
            return "BOOL_AS_INT"
        if type(val) is not int:
            return "BAD_ARG_TYPE"
        return None
    if expected_type == "number":
        if type(val) is bool:
            return "BOOL_AS_NUMBER"
        if type(val) not in (int, float) or (isinstance(val, float) and not math.isfinite(val)):
            return "BAD_ARG_TYPE"
        return None
    if expected_type == "str":
        return None if type(val) is str else "BAD_ARG_TYPE"
    if expected_type == "bool":
        return None if type(val) is bool else "BAD_ARG_TYPE"
    if expected_type == "list":
        return None if type(val) is list else "BAD_ARG_TYPE"
    if expected_type == "dict":
        return None if type(val) is dict else "BAD_ARG_TYPE"
    return "UNKNOWN_SCHEMA_TYPE"


def validate_tool_calls(response: ModelResponse, spec: TaskSpec) -> List[ValidationIssue]:
    """Deterministically validate tool names, JSON syntax, strict types, paths, ranges, and symbols."""
    issues: List[ValidationIssue] = []
    tcs = response.tool_calls or []

    if len(tcs) < spec.min_tool_calls:
        issues.append(ValidationIssue(
            code="TOO_FEW_TOOL_CALLS",
            field="tool_calls",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail=f"Expected at least {spec.min_tool_calls} tool call(s), got {len(tcs)}",
            evidence={"min": spec.min_tool_calls, "got": len(tcs)},
        ))
    if spec.max_tool_calls is not None and len(tcs) > spec.max_tool_calls:
        issues.append(ValidationIssue(
            code="TOO_MANY_TOOL_CALLS",
            field="tool_calls",
            severity=Severity.HARD_REJECT,
            retryable=True,
            detail=f"Expected at most {spec.max_tool_calls} tool call(s), got {len(tcs)}",
            evidence={"max": spec.max_tool_calls, "got": len(tcs)},
        ))

    for idx, tc in enumerate(tcs):
        prefix = f"tool_calls[{idx}]"
        if not isinstance(tc, dict):
            issues.append(ValidationIssue(
                code="BAD_TOOL_CALL_OBJECT",
                field=prefix,
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail="Tool call entry is not a dict",
                evidence={"index": idx},
            ))
            continue

        # Support both OpenAI {"function": {"name", "arguments"}} and flat {"name", "raw_args"/"parsed_args"}
        fn_block = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn_block.get("name")
        if not isinstance(name, str) or name not in spec.tools:
            issues.append(ValidationIssue(
                code="BAD_TOOL_NAME",
                field=f"{prefix}.name",
                severity=Severity.HARD_REJECT,
                retryable=True,
                detail=f"Unknown or unregistered tool name {name!r}",
                evidence={"name": name, "allowed": sorted(spec.tools.keys())},
            ))
            continue

        tspec = spec.tools[name]

        # Parse raw_args / arguments strictly if present
        parsed_args: Optional[Dict[str, Any]] = None
        if "raw_args" in fn_block or "arguments" in fn_block:
            raw_a = fn_block.get("raw_args", fn_block.get("arguments"))
            if isinstance(raw_a, str):
                try:
                    obj = strict_json_loads(raw_a)
                except DuplicateKeyError as exc:
                    issues.append(ValidationIssue(
                        code="DUPLICATE_JSON_KEY",
                        field=f"{prefix}.arguments",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=str(exc),
                        evidence={"tool": name, "error": str(exc)},
                    ))
                    continue
                except Exception as exc:
                    issues.append(ValidationIssue(
                        code="TOOL_JSON_PARSE_FAIL",
                        field=f"{prefix}.arguments",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Failed to parse tool JSON arguments: {exc}",
                        evidence={"tool": name, "error": str(exc)},
                    ))
                    continue
                if not isinstance(obj, dict):
                    issues.append(ValidationIssue(
                        code="BAD_ARGS_TYPE",
                        field=f"{prefix}.arguments",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Tool arguments must be JSON object, got {type(obj).__name__}",
                        evidence={"tool": name, "got_type": type(obj).__name__},
                    ))
                    continue
                parsed_args = obj
            elif isinstance(raw_a, dict):
                parsed_args = raw_a
            else:
                issues.append(ValidationIssue(
                    code="BAD_ARGS_TYPE",
                    field=f"{prefix}.arguments",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Unsupported arguments representation: {type(raw_a).__name__}",
                    evidence={"tool": name},
                ))
                continue
        elif "parsed_args" in fn_block:
            if fn_block.get("parse_ok") is False:
                issues.append(ValidationIssue(
                    code="TOOL_JSON_PARSE_FAIL",
                    field=f"{prefix}.parsed_args",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail="Tool call marked parse_ok=False",
                    evidence={"tool": name},
                ))
                continue
            if not isinstance(fn_block["parsed_args"], dict):
                issues.append(ValidationIssue(
                    code="BAD_ARGS_TYPE",
                    field=f"{prefix}.parsed_args",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"parsed_args must be dict, got {type(fn_block['parsed_args']).__name__}",
                    evidence={"tool": name},
                ))
                continue
            parsed_args = fn_block["parsed_args"]
        else:
            parsed_args = {}

        assert parsed_args is not None
        arg_specs = {a.name: a for a in tspec.args}

        # Check unexpected extra keys
        if not tspec.additional_properties:
            extra = sorted(k for k in parsed_args if k not in arg_specs)
            if extra:
                issues.append(ValidationIssue(
                    code="UNEXPECTED_TOOL_ARGS",
                    field=f"{prefix}.arguments",
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Unexpected argument(s) for {name}: {extra}",
                    evidence={"tool": name, "extra": extra},
                ))

        # Check each declared arg spec
        for aspec in tspec.args:
            afield = f"{prefix}.arguments.{aspec.name}"
            if aspec.name not in parsed_args:
                if aspec.required:
                    issues.append(ValidationIssue(
                        code="MISSING_TOOL_ARG",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Missing required argument {aspec.name!r} for tool {name!r}",
                        evidence={"tool": name, "arg": aspec.name},
                    ))
                continue
            val = parsed_args[aspec.name]
            type_err = _check_arg_type(val, aspec.arg_type)
            if type_err is not None:
                issues.append(ValidationIssue(
                    code=type_err,
                    field=afield,
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=(
                        f"Argument {aspec.name!r} expected type {aspec.arg_type!r}, "
                        f"got {type(val).__name__} ({val!r})"
                    ),
                    evidence={"tool": name, "arg": aspec.name, "expected": aspec.arg_type, "got_type": type(val).__name__},
                ))
                continue

            if aspec.arg_type == "str":
                if aspec.non_empty and not val.strip():
                    issues.append(ValidationIssue(
                        code="EMPTY_STRING_ARG",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Argument {aspec.name!r} must be non-empty",
                        evidence={"tool": name, "arg": aspec.name},
                    ))
                    continue
                # Also validate string arguments against corruption/repetition
                issues.extend(validate_text_corruption(val, afield, spec))

            if aspec.arg_type in ("int", "number"):
                if aspec.min_value is not None and val < aspec.min_value:
                    issues.append(ValidationIssue(
                        code="ARG_OUT_OF_RANGE",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Argument {aspec.name!r}={val} < min {aspec.min_value}",
                        evidence={"arg": aspec.name, "val": val, "min": aspec.min_value},
                    ))
                if aspec.max_value is not None and val > aspec.max_value:
                    issues.append(ValidationIssue(
                        code="ARG_OUT_OF_RANGE",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Argument {aspec.name!r}={val} > max {aspec.max_value}",
                        evidence={"arg": aspec.name, "val": val, "max": aspec.max_value},
                    ))

            if aspec.expected_value is not None and val != aspec.expected_value:
                issues.append(ValidationIssue(
                    code="WRONG_ARG_VALUE",
                    field=afield,
                    severity=Severity.HARD_REJECT,
                    retryable=True,
                    detail=f"Argument {aspec.name!r}={val!r} != expected {aspec.expected_value!r}",
                    evidence={"arg": aspec.name, "got": val, "expected": aspec.expected_value},
                ))

            # Semantic path checks
            if aspec.kind == "path" and isinstance(val, str):
                norm_path, perr = _normalize_and_check_path(val, spec.workspace_root)
                if perr is not None:
                    issues.append(ValidationIssue(
                        code=perr,
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Invalid path {val!r}: {perr}",
                        evidence={"path": val, "workspace_root": spec.workspace_root},
                    ))
                elif spec.known_paths is not None and norm_path not in spec.known_paths and val not in spec.known_paths:
                    issues.append(ValidationIssue(
                        code="MISSING_PATH",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Path {norm_path!r} does not exist in known workspace manifest",
                        evidence={"path": norm_path},
                    ))

            # Semantic symbol checks
            if aspec.kind == "symbol" and isinstance(val, str):
                if spec.known_symbols is not None and val not in spec.known_symbols:
                    issues.append(ValidationIssue(
                        code="UNKNOWN_SYMBOL",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Symbol {val!r} not found in workspace symbol table",
                        evidence={"symbol": val},
                    ))

            # Semantic arithmetic expression checks
            if aspec.kind == "arith_expr" and isinstance(val, str):
                try:
                    ev = safe_arith_eval(val)
                except Exception as exc:
                    issues.append(ValidationIssue(
                        code="ARITH_EVAL_FAIL",
                        field=afield,
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Arithmetic expression {val!r} rejected: {exc}",
                        evidence={"expr": val, "error": str(exc)},
                    ))
                else:
                    if aspec.expected_eval_value is not None and ev != aspec.expected_eval_value:
                        issues.append(ValidationIssue(
                            code="ARITH_EVAL_MISMATCH",
                            field=afield,
                            severity=Severity.HARD_REJECT,
                            retryable=True,
                            detail=f"Expression {val!r} evaluates to {ev} != expected {aspec.expected_eval_value}",
                            evidence={"expr": val, "got": str(ev), "expected": str(aspec.expected_eval_value)},
                        ))

        # Line-range pair check (start_line <= end_line and optional span cap)
        if tspec.line_range_pair is not None:
            sk, ek = tspec.line_range_pair
            sv, ev = parsed_args.get(sk), parsed_args.get(ek)
            if type(sv) is int and type(ev) is int:
                if sv > ev:
                    issues.append(ValidationIssue(
                        code="BAD_LINE_RANGE",
                        field=f"{prefix}.arguments.{sk}..{ek}",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Inverted line range: {sk}={sv} > {ek}={ev}",
                        evidence={sk: sv, ek: ev},
                    ))
                elif tspec.max_line_span is not None and (ev - sv + 1) > tspec.max_line_span:
                    issues.append(ValidationIssue(
                        code="LINE_RANGE_TOO_LARGE",
                        field=f"{prefix}.arguments.{sk}..{ek}",
                        severity=Severity.HARD_REJECT,
                        retryable=True,
                        detail=f"Line span {ev - sv + 1} exceeds max_line_span={tspec.max_line_span}",
                        evidence={"span": ev - sv + 1, "max_line_span": tspec.max_line_span},
                    ))

    return issues


# ---------------------------------------------------------------------------
# Combined Full-Response Deterministic Validator
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ValidationReport:
    ok: bool
    hard_rejects: List[ValidationIssue]
    advisory_alerts: List[ValidationIssue]
    parsed_json: Optional[Any] = None

    def failure_signature(self) -> str:
        sig_parts = sorted((i.code, i.field) for i in self.hard_rejects)
        return hashlib.sha256(json.dumps(sig_parts).encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "hard_rejects": [i.to_dict() for i in self.hard_rejects],
            "advisory_alerts": [i.to_dict() for i in self.advisory_alerts],
            "failure_signature": self.failure_signature() if not self.ok else None,
        }


def validate_response(response: ModelResponse, spec: TaskSpec) -> ValidationReport:
    """Run all deterministic validators on a complete model response."""
    all_issues: List[ValidationIssue] = []

    comp_issues, parsed_json = validate_completeness(response, spec)
    all_issues.extend(comp_issues)

    # Even if completeness flagged something, still inspect corruption/totals/tools unless thermal/non-zero abort
    if not any(i.code in ("THERMAL_ABORT", "NON_ZERO_EXIT") for i in comp_issues):
        all_issues.extend(validate_text_corruption(response.content or "", "content", spec))
        if spec.check_reasoning_corruption and response.reasoning_content:
            all_issues.extend(validate_text_corruption(response.reasoning_content, "reasoning_content", spec))
        all_issues.extend(validate_totals(response, spec, parsed_json))
        all_issues.extend(validate_tool_calls(response, spec))

    hard = [i for i in all_issues if i.severity == Severity.HARD_REJECT]
    adv = [i for i in all_issues if i.severity == Severity.ADVISORY_ALERT]
    return ValidationReport(ok=(len(hard) == 0), hard_rejects=hard, advisory_alerts=adv, parsed_json=parsed_json)


# ---------------------------------------------------------------------------
# 5. Streaming Mid-Run Early-Abort Watchdog
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class StreamDecision:
    abort: bool
    issue: Optional[ValidationIssue] = None
    chars_seen: int = 0


class StreamWatchdog:
    """Incremental pre-commit streaming watchdog.

    Detects runaway repeated characters, control/replacement corruption,
    unexpected CJK fusion, and contiguous n-gram stutter loops mid-stream
    so a broken CPU sidecar generation can be aborted early before wasting
    decode seconds or thermal headroom.
    """

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        self._buffers: Dict[str, str] = {"content": "", "reasoning_content": ""}
        self._aborted = False
        self._abort_issue: Optional[ValidationIssue] = None

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def abort_issue(self) -> Optional[ValidationIssue]:
        return self._abort_issue

    def feed(self, chunk: str, channel: str = "content") -> StreamDecision:
        if self._aborted:
            return StreamDecision(abort=True, issue=self._abort_issue, chars_seen=len(self._buffers.get(channel, "")))
        if not chunk:
            return StreamDecision(abort=False, chars_seen=len(self._buffers.get(channel, "")))

        buf = self._buffers.get(channel, "") + chunk
        self._buffers[channel] = buf

        # Check every new character, even when the client coalesces a large
        # response into one chunk. Carry enough earlier text to detect a
        # repetition spanning calls, including decomposed accented letters.
        overlap = max(
            192,
            3 * self.spec.min_non_ascii_repeat,
            self.spec.min_ascii_letter_repeat,
            self.spec.min_punct_repeat,
            24 * self.spec.min_ngram_repeats,
        )
        start_idx = max(0, len(buf) - len(chunk) - overlap)
        if start_idx > 0:
            ws_pos = buf.rfind(" ", max(0, start_idx - 64), start_idx)
            nl_pos = buf.rfind("\n", max(0, start_idx - 64), start_idx)
            bound = max(ws_pos, nl_pos)
            if bound >= 0:
                start_idx = bound + 1
        tail = buf[start_idx:]
        issues = validate_text_corruption(tail, channel, self.spec)
        hard = [i for i in issues if i.severity == Severity.HARD_REJECT]
        if hard:
            self._aborted = True
            self._abort_issue = hard[0]
            return StreamDecision(abort=True, issue=hard[0], chars_seen=len(buf))
        return StreamDecision(abort=False, chars_seen=len(buf))


# ---------------------------------------------------------------------------
# 6. Host / Thermal / Slot Admission Gate (Fail-Closed)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class HostTelemetry:
    host: str
    cpu_temp_c: Optional[float]  # None or <0.0 (e.g. -1.0) is treated conservatively as UNAVAILABLE
    hard_limit_c: float          # 80.0 for usualserver, 85.0 for usualbox (or stricter effective limit)
    defer_limit_c: float         # conservative retry deferral ceiling below hard_limit_c
    free_slots: int = 1
    mem_avail_mib: Optional[float] = None
    min_mem_mib: float = 0.0
    quarantined: bool = False
    reserved_by_other: bool = False
    telemetry_stale: bool = False


class HostAdmissionGate:
    """Fail-closed admission gate before launching initial or retry attempts."""

    def __init__(self, telemetry_provider: Callable[[], HostTelemetry]) -> None:
        self._provider = telemetry_provider

    def check(self) -> Tuple[bool, Optional[str], HostTelemetry]:
        t = self._provider()
        if t.quarantined:
            return False, f"HOST_QUARANTINED({t.host})", t
        if t.reserved_by_other:
            return False, f"HOST_RESERVED({t.host})", t
        if t.telemetry_stale:
            return False, f"STALE_TELEMETRY({t.host})", t
        if t.cpu_temp_c is None or not math.isfinite(t.cpu_temp_c) or t.cpu_temp_c < 0.0:
            return False, f"MISSING_OR_INVALID_TEMP({t.host},val={t.cpu_temp_c})", t
        if t.cpu_temp_c >= t.hard_limit_c:
            return False, f"THERMAL_HARD_LIMIT({t.host},{t.cpu_temp_c:.1f}C>={t.hard_limit_c:.1f}C)", t
        if t.cpu_temp_c >= t.defer_limit_c:
            return False, f"THERMAL_DEFER({t.host},{t.cpu_temp_c:.1f}C>={t.defer_limit_c:.1f}C)", t
        if t.free_slots < 1:
            return False, f"NO_FREE_SLOT({t.host},free={t.free_slots})", t
        if t.min_mem_mib > 0.0:
            if t.mem_avail_mib is None or t.mem_avail_mib < t.min_mem_mib:
                return False, f"LOW_MEM({t.host},{t.mem_avail_mib}MiB<{t.min_mem_mib}MiB)", t
        return True, None, t


# ---------------------------------------------------------------------------
# 7. Transactional Checkpoint Store & Side-Effect Ledger (Zero Replay)
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Snapshots and rolls back ephemeral conversation/scratch state with hash verification."""

    def __init__(self) -> None:
        self._snapshots: Dict[str, Tuple[Dict[str, Any], str]] = {}

    @staticmethod
    def state_hash(state: Dict[str, Any]) -> str:
        raw = json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save(self, checkpoint_id: str, state: Dict[str, Any]) -> str:
        snap = copy.deepcopy(state)
        h = self.state_hash(snap)
        self._snapshots[checkpoint_id] = (snap, h)
        return h

    def rollback(self, checkpoint_id: str, target_state: Dict[str, Any]) -> Tuple[bool, str]:
        snap, expected_hash = self._snapshots[checkpoint_id]
        target_state.clear()
        target_state.update(copy.deepcopy(snap))
        actual_hash = self.state_hash(target_state)
        return (actual_hash == expected_hash), actual_hash


@dataclasses.dataclass
class EffectRecord:
    idempotency_key: str
    attempt: int
    call_index: int
    tool_name: str
    effect_class: EffectClass
    args_sha256: str
    state: SideEffectState
    result: Any = None
    error: Optional[str] = None


class EffectLedger:
    """Append-only ledger preventing replay of side-effecting tool calls."""

    def __init__(self) -> None:
        self.records: List[EffectRecord] = []
        self._by_key: Dict[str, List[EffectRecord]] = {}

    @staticmethod
    def args_hash(tool_name: str, args: Dict[str, Any]) -> str:
        raw = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def has_committed_or_uncertain_side_effect(self, idempotency_key: str) -> bool:
        for rec in self._by_key.get(idempotency_key, []):
            if rec.effect_class != EffectClass.READ_ONLY and rec.state in (
                SideEffectState.COMMITTED,
                SideEffectState.DISPATCHED_UNCERTAIN,
            ):
                return True
        return False

    def execute_guarded(
        self,
        idempotency_key: str,
        attempt: int,
        call_index: int,
        tool_name: str,
        args: Dict[str, Any],
        effect_class: EffectClass,
        executor: Callable[[str, Dict[str, Any]], Any],
    ) -> EffectRecord:
        ah = self.args_hash(tool_name, args)

        # Strict non-replay check for any non-READ_ONLY tool
        if effect_class != EffectClass.READ_ONLY:
            for prev in self._by_key.get(idempotency_key, []):
                if prev.effect_class != EffectClass.READ_ONLY and prev.state in (
                    SideEffectState.COMMITTED,
                    SideEffectState.DISPATCHED_UNCERTAIN,
                ):
                    raise SideEffectReplayError(
                        f"Refused to replay side-effecting tool {tool_name!r} for key={idempotency_key!r}: "
                        f"prior record {prev.tool_name!r} is {prev.state.value}"
                    )

        # Record BEFORE dispatch as DISPATCHED_UNCERTAIN so even a crash/timeout blocks replay!
        rec = EffectRecord(
            idempotency_key=idempotency_key,
            attempt=attempt,
            call_index=call_index,
            tool_name=tool_name,
            effect_class=effect_class,
            args_sha256=ah,
            state=SideEffectState.DISPATCHED_UNCERTAIN if effect_class != EffectClass.READ_ONLY else SideEffectState.PLANNED,
        )
        self.records.append(rec)
        self._by_key.setdefault(idempotency_key, []).append(rec)

        try:
            out = executor(tool_name, args)
        except Exception as exc:
            rec.error = f"{type(exc).__name__}: {exc}"
            # Keep DISPATCHED_UNCERTAIN for side-effecting calls (fail-closed!)
            if effect_class == EffectClass.READ_ONLY:
                rec.state = SideEffectState.ROLLED_BACK_PRE_EXEC
            raise
        else:
            rec.result = out
            rec.state = SideEffectState.COMMITTED
            return rec


# ---------------------------------------------------------------------------
# 8. Bounded Recovery Controller (Idempotent + Rollback + Zero Replay)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class AttemptRecord:
    attempt: int
    max_tokens_used: int
    feedback_injected: Optional[str]
    stream_aborted_early: bool
    validation: Dict[str, Any]
    rollback_performed: bool
    rollback_verified: Optional[bool]
    tool_executions: int


@dataclasses.dataclass
class WatchdogOutcome:
    status: RecoveryStatus
    idempotency_key: str
    task_id: str
    attempts_used: int
    rollbacks_performed: int
    replayed_from_cache: bool
    final_response: Optional[ModelResponse]
    advisory_alerts: List[Dict[str, Any]]
    attempt_history: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    stop_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "idempotency_key": self.idempotency_key,
            "task_id": self.task_id,
            "attempts_used": self.attempts_used,
            "rollbacks_performed": self.rollbacks_performed,
            "replayed_from_cache": self.replayed_from_cache,
            "advisory_alerts": self.advisory_alerts,
            "attempt_history": self.attempt_history,
            "tool_results": self.tool_results,
            "stop_reason": self.stop_reason,
        }


@dataclasses.dataclass
class RetryPolicy:
    max_retries: int = 2
    max_identical_failures: int = 2
    length_bump_factor: float = 2.0
    length_bump_min_tokens: int = 512


class WatchdogController:
    """Orchestrates deterministic validation, rollback, bounded retry, and idempotency."""

    def __init__(
        self,
        policy: Optional[RetryPolicy] = None,
        host_gate: Optional[HostAdmissionGate] = None,
        effect_ledger: Optional[EffectLedger] = None,
    ) -> None:
        self.policy = policy or RetryPolicy()
        self.host_gate = host_gate
        self.ledger = effect_ledger or EffectLedger()
        self.checkpoints = CheckpointStore()
        self._idempotency_cache: Dict[str, Tuple[str, WatchdogOutcome]] = {}

    @staticmethod
    def _build_feedback(report: ValidationReport) -> str:
        parts = [f"{i.code}({i.field}): {i.detail}" for i in report.hard_rejects[:4]]
        return "DETERMINISTIC_VALIDATION_FAILED: " + " | ".join(parts)

    def _classify_tool_effect(self, spec: TaskSpec, tool_name: str) -> EffectClass:
        ts = spec.tools.get(tool_name)
        if ts is None:
            return EffectClass.SIDE_EFFECTING  # Fail-closed for unknown tools!
        return ts.effect_class

    def run(
        self,
        spec: TaskSpec,
        idempotency_key: str,
        ephemeral_state: Dict[str, Any],
        invoker: Callable[[int, int, Optional[str], Dict[str, Any]], ModelResponse],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ) -> WatchdogOutcome:
        """Execute a guarded task with deterministic checks, rollback, and bounded retries.

        Args:
            spec: Deterministic validation and tool specification.
            idempotency_key: Unique caller-provided idempotency token.
            ephemeral_state: Mutable local scratch/conversation state rolled back on reject.
            invoker: Callable(attempt, max_tokens, feedback_note, ephemeral_state) -> ModelResponse.
            tool_executor: Optional callable(tool_name, parsed_args) -> Any.
        """
        digest = spec.payload_digest()
        if idempotency_key in self._idempotency_cache:
            cached_digest, cached_outcome = self._idempotency_cache[idempotency_key]
            if cached_digest != digest:
                return WatchdogOutcome(
                    status=RecoveryStatus.IDEMPOTENCY_CONFLICT,
                    idempotency_key=idempotency_key,
                    task_id=spec.task_id,
                    attempts_used=0,
                    rollbacks_performed=0,
                    replayed_from_cache=False,
                    final_response=None,
                    advisory_alerts=[],
                    attempt_history=[],
                    tool_results=[],
                    stop_reason="IDEMPOTENCY_KEY_REUSED_WITH_DIFFERENT_PAYLOAD",
                )
            replayed = copy.deepcopy(cached_outcome)
            replayed.replayed_from_cache = True
            return replayed

        # If a side-effecting call was already committed/uncertain under this key before cache existed, fail closed
        if self.ledger.has_committed_or_uncertain_side_effect(idempotency_key):
            out = WatchdogOutcome(
                status=RecoveryStatus.BLOCKED_SIDE_EFFECT_COMMITTED,
                idempotency_key=idempotency_key,
                task_id=spec.task_id,
                attempts_used=0,
                rollbacks_performed=0,
                replayed_from_cache=False,
                final_response=None,
                advisory_alerts=[],
                attempt_history=[],
                tool_results=[],
                stop_reason="PRIOR_SIDE_EFFECT_COMMITTED_OR_UNCERTAIN",
            )
            self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
            return out

        attempt_history: List[Dict[str, Any]] = []
        advisory_alerts: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []
        rollbacks = 0
        cur_max_tokens = spec.max_tokens
        feedback: Optional[str] = None
        sig_counts: Dict[str, int] = {}

        for attempt in range(self.policy.max_retries + 1):
            # 1. Host / thermal / slot / reservation admission gate before every attempt
            if self.host_gate is not None:
                admitted, deny_reason, _ = self.host_gate.check()
                if not admitted:
                    out = WatchdogOutcome(
                        status=RecoveryStatus.BLOCKED_NON_RETRYABLE,
                        idempotency_key=idempotency_key,
                        task_id=spec.task_id,
                        attempts_used=attempt,
                        rollbacks_performed=rollbacks,
                        replayed_from_cache=False,
                        final_response=None,
                        advisory_alerts=advisory_alerts,
                        attempt_history=attempt_history,
                        tool_results=tool_results,
                        stop_reason=deny_reason or "HOST_GATE_DENIED",
                    )
                    self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                    return out

            # 2. Transactional snapshot of ephemeral state before attempt
            cp_id = f"{idempotency_key}:attempt:{attempt}"
            self.checkpoints.save(cp_id, ephemeral_state)

            # 3. Invoke model (no side-effecting tool has been executed yet!)
            resp = invoker(attempt, cur_max_tokens, feedback, ephemeral_state)
            stream_aborted = bool(resp.raw_metadata.get("stream_aborted_early", False))

            # 4. Deterministic pre-execution / pre-commit validation
            report = validate_response(resp, spec)
            for a in report.advisory_alerts:
                advisory_alerts.append({"attempt": attempt, **a.to_dict()})

            if report.ok:
                # Execute validated tool calls through the non-replay EffectLedger
                executed_count = 0
                if tool_executor is not None and resp.tool_calls:
                    for tc_idx, tc in enumerate(resp.tool_calls):
                        fn_block = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        tname = str(fn_block["name"])
                        if "raw_args" in fn_block or "arguments" in fn_block:
                            raw_a = fn_block.get("raw_args", fn_block.get("arguments"))
                            targs = strict_json_loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                        else:
                            targs = dict(fn_block.get("parsed_args") or {})
                        eclass = self._classify_tool_effect(spec, tname)
                        try:
                            rec = self.ledger.execute_guarded(
                                idempotency_key=idempotency_key,
                                attempt=attempt,
                                call_index=tc_idx,
                                tool_name=tname,
                                args=targs,
                                effect_class=eclass,
                                executor=tool_executor,
                            )
                            executed_count += 1
                            tool_results.append({
                                "attempt": attempt,
                                "tool": tname,
                                "effect_class": eclass.value,
                                "state": rec.state.value,
                                "result": rec.result,
                            })
                        except Exception as exc:
                            # If a side-effecting tool failed/timed out after dispatch -> NEVER retry/replay!
                            if eclass != EffectClass.READ_ONLY or self.ledger.has_committed_or_uncertain_side_effect(idempotency_key):
                                attempt_history.append(dataclasses.asdict(AttemptRecord(
                                    attempt=attempt,
                                    max_tokens_used=cur_max_tokens,
                                    feedback_injected=feedback,
                                    stream_aborted_early=stream_aborted,
                                    validation=report.to_dict(),
                                    rollback_performed=False,
                                    rollback_verified=None,
                                    tool_executions=executed_count,
                                )))
                                out = WatchdogOutcome(
                                    status=RecoveryStatus.BLOCKED_SIDE_EFFECT_COMMITTED,
                                    idempotency_key=idempotency_key,
                                    task_id=spec.task_id,
                                    attempts_used=attempt + 1,
                                    rollbacks_performed=rollbacks,
                                    replayed_from_cache=False,
                                    final_response=resp,
                                    advisory_alerts=advisory_alerts,
                                    attempt_history=attempt_history,
                                    tool_results=tool_results,
                                    stop_reason=f"SIDE_EFFECT_FAILED_AFTER_DISPATCH({tname}:{type(exc).__name__})",
                                )
                                self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                                return out
                            # Read-only tool runtime error (e.g. FileNotFoundError): deterministic rollback & retry!
                            rb_ok, _ = self.checkpoints.rollback(cp_id, ephemeral_state)
                            rollbacks += 1
                            ro_issue = ValidationIssue(
                                code="READONLY_TOOL_EXEC_ERROR",
                                field=f"tool_calls[{tc_idx}]",
                                severity=Severity.HARD_REJECT,
                                retryable=True,
                                detail=f"Read-only tool {tname!r} failed: {type(exc).__name__}: {exc}",
                                evidence={"tool": tname, "error": str(exc)},
                            )
                            fail_rep = ValidationReport(ok=False, hard_rejects=[ro_issue], advisory_alerts=report.advisory_alerts)
                            attempt_history.append(dataclasses.asdict(AttemptRecord(
                                attempt=attempt,
                                max_tokens_used=cur_max_tokens,
                                feedback_injected=feedback,
                                stream_aborted_early=stream_aborted,
                                validation=fail_rep.to_dict(),
                                rollback_performed=True,
                                rollback_verified=rb_ok,
                                tool_executions=executed_count,
                            )))
                            feedback = self._build_feedback(fail_rep)
                            break
                    else:
                        # All tool calls succeeded!
                        attempt_history.append(dataclasses.asdict(AttemptRecord(
                            attempt=attempt,
                            max_tokens_used=cur_max_tokens,
                            feedback_injected=feedback,
                            stream_aborted_early=stream_aborted,
                            validation=report.to_dict(),
                            rollback_performed=False,
                            rollback_verified=None,
                            tool_executions=executed_count,
                        )))
                        out = WatchdogOutcome(
                            status=RecoveryStatus.ACCEPTED if attempt == 0 else RecoveryStatus.RECOVERED,
                            idempotency_key=idempotency_key,
                            task_id=spec.task_id,
                            attempts_used=attempt + 1,
                            rollbacks_performed=rollbacks,
                            replayed_from_cache=False,
                            final_response=resp,
                            advisory_alerts=advisory_alerts,
                            attempt_history=attempt_history,
                            tool_results=tool_results,
                            stop_reason="VALIDATION_PASSED",
                        )
                        self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                        return out
                    # If inner loop broke due to read-only tool failure, continue to next retry attempt
                    if attempt == self.policy.max_retries:
                        out = WatchdogOutcome(
                            status=RecoveryStatus.REJECTED_RETRY_EXHAUSTED,
                            idempotency_key=idempotency_key,
                            task_id=spec.task_id,
                            attempts_used=attempt + 1,
                            rollbacks_performed=rollbacks,
                            replayed_from_cache=False,
                            final_response=resp,
                            advisory_alerts=advisory_alerts,
                            attempt_history=attempt_history,
                            tool_results=tool_results,
                            stop_reason="RETRY_BUDGET_EXHAUSTED_AFTER_READONLY_TOOL_ERROR",
                        )
                        self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                        return out
                    continue

                # No tool calls to execute, validation passed
                attempt_history.append(dataclasses.asdict(AttemptRecord(
                    attempt=attempt,
                    max_tokens_used=cur_max_tokens,
                    feedback_injected=feedback,
                    stream_aborted_early=stream_aborted,
                    validation=report.to_dict(),
                    rollback_performed=False,
                    rollback_verified=None,
                    tool_executions=0,
                )))
                out = WatchdogOutcome(
                    status=RecoveryStatus.ACCEPTED if attempt == 0 else RecoveryStatus.RECOVERED,
                    idempotency_key=idempotency_key,
                    task_id=spec.task_id,
                    attempts_used=attempt + 1,
                    rollbacks_performed=rollbacks,
                    replayed_from_cache=False,
                    final_response=resp,
                    advisory_alerts=advisory_alerts,
                    attempt_history=attempt_history,
                    tool_results=tool_results,
                    stop_reason="VALIDATION_PASSED",
                )
                self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                return out

            # 5. Validation failed -> rollback ephemeral state (never replay committed side effects!)
            rb_ok, _ = self.checkpoints.rollback(cp_id, ephemeral_state)
            rollbacks += 1
            attempt_history.append(dataclasses.asdict(AttemptRecord(
                attempt=attempt,
                max_tokens_used=cur_max_tokens,
                feedback_injected=feedback,
                stream_aborted_early=stream_aborted,
                validation=report.to_dict(),
                rollback_performed=True,
                rollback_verified=rb_ok,
                tool_executions=0,
            )))

            # Check non-retryable failures (thermal abort, exit 143, etc.)
            non_retryable = [i for i in report.hard_rejects if not i.retryable]
            if non_retryable:
                out = WatchdogOutcome(
                    status=RecoveryStatus.BLOCKED_NON_RETRYABLE,
                    idempotency_key=idempotency_key,
                    task_id=spec.task_id,
                    attempts_used=attempt + 1,
                    rollbacks_performed=rollbacks,
                    replayed_from_cache=False,
                    final_response=resp,
                    advisory_alerts=advisory_alerts,
                    attempt_history=attempt_history,
                    tool_results=tool_results,
                    stop_reason=f"NON_RETRYABLE({non_retryable[0].code})",
                )
                self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                return out

            # Guard against side effects already committed prior to this attempt
            if self.ledger.has_committed_or_uncertain_side_effect(idempotency_key):
                out = WatchdogOutcome(
                    status=RecoveryStatus.BLOCKED_SIDE_EFFECT_COMMITTED,
                    idempotency_key=idempotency_key,
                    task_id=spec.task_id,
                    attempts_used=attempt + 1,
                    rollbacks_performed=rollbacks,
                    replayed_from_cache=False,
                    final_response=resp,
                    advisory_alerts=advisory_alerts,
                    attempt_history=attempt_history,
                    tool_results=tool_results,
                    stop_reason="SIDE_EFFECT_COMMITTED_NO_REPLAY",
                )
                self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                return out

            # Compute bounded next-attempt adjustment (e.g., bump max_tokens on TRUNCATED_LENGTH)
            bumped_budget = False
            if any(i.code == "TRUNCATED_LENGTH" for i in report.hard_rejects):
                next_budget = min(
                    spec.max_tokens_ceiling,
                    max(self.policy.length_bump_min_tokens, int(cur_max_tokens * self.policy.length_bump_factor)),
                )
                if next_budget > cur_max_tokens:
                    cur_max_tokens = next_budget
                    bumped_budget = True

            # Identical-failure circuit breaker (avoid hot greedy loop without progress)
            sig = report.failure_signature()
            sig_counts[sig] = sig_counts.get(sig, 0) + 1
            if sig_counts[sig] >= self.policy.max_identical_failures and not bumped_budget:
                out = WatchdogOutcome(
                    status=RecoveryStatus.REJECTED_RETRY_EXHAUSTED,
                    idempotency_key=idempotency_key,
                    task_id=spec.task_id,
                    attempts_used=attempt + 1,
                    rollbacks_performed=rollbacks,
                    replayed_from_cache=False,
                    final_response=resp,
                    advisory_alerts=advisory_alerts,
                    attempt_history=attempt_history,
                    tool_results=tool_results,
                    stop_reason=f"IDENTICAL_FAILURE_CIRCUIT_BREAKER(sig={sig},count={sig_counts[sig]})",
                )
                self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
                return out

            feedback = self._build_feedback(report)

        # Retry budget exhausted
        out = WatchdogOutcome(
            status=RecoveryStatus.REJECTED_RETRY_EXHAUSTED,
            idempotency_key=idempotency_key,
            task_id=spec.task_id,
            attempts_used=self.policy.max_retries + 1,
            rollbacks_performed=rollbacks,
            replayed_from_cache=False,
            final_response=None,
            advisory_alerts=advisory_alerts,
            attempt_history=attempt_history,
            tool_results=tool_results,
            stop_reason="MAX_RETRIES_EXHAUSTED",
        )
        self._idempotency_cache[idempotency_key] = (digest, copy.deepcopy(out))
        return out
