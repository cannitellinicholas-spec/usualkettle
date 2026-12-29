#!/usr/bin/env python3
"""Tiny GGUF auditor tests for UK-047. No model file, no llama-server."""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from uk047_write_tiny_gguf import write_gguf  # noqa: E402

AUDIT = ROOT / "tools" / "uk047_gguf_ssm_audit.py"
F32 = 0
KQ3S = 144
Q8_0 = 8
N_GDN_LAYERS = 30
EXPECT_GATES = 60


def run_audit(path: Path, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(AUDIT), str(path)]
    if extra:
        cmd.extend(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


def kat_gate_tensors(
    *,
    n_alpha: int = N_GDN_LAYERS,
    n_beta: int = N_GDN_LAYERS,
    skip_alpha: int | None = None,
    skip_beta: int | None = None,
    alpha_type: int = F32,
    beta_type: int = F32,
    extras: list[tuple[str, int, list[int]]] | None = None,
) -> list[tuple[str, int, list[int]]]:
    tensors: list[tuple[str, int, list[int]]] = []
    for i in range(N_GDN_LAYERS):
        if skip_alpha != i and i < n_alpha:
            tensors.append((f"blk.{i}.ssm_alpha.weight", alpha_type, [32, 1]))
        if skip_beta != i and i < n_beta:
            tensors.append((f"blk.{i}.ssm_beta.weight", beta_type, [32, 1]))
    if extras:
        tensors.extend(extras)
    tensors.append(("blk.0.ssm_in.weight", KQ3S, [64, 32]))
    return tensors


def main() -> int:
    fails = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal fails
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        if not cond:
            fails += 1

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        bad = td / "quantized-gates.gguf"
        good = td / "f32-gates.gguf"
        mixed = td / "mixed.gguf"
        empty = td / "no-gates.gguf"

        write_gguf(
            bad,
            [
                ("blk.0.ssm_alpha.weight", KQ3S, [64, 32]),
                ("blk.0.ssm_beta.weight", KQ3S, [64, 32]),
                ("blk.0.ssm_in.weight", KQ3S, [64, 32]),
            ],
        )
        write_gguf(
            good,
            [
                ("blk.0.ssm_alpha.weight", F32, [32, 1]),
                ("blk.0.ssm_beta.weight", F32, [32, 1]),
                ("blk.0.ssm_in.weight", KQ3S, [64, 32]),
            ],
        )
        write_gguf(
            mixed,
            [
                ("blk.0.ssm_alpha.weight", F32, [32, 1]),
                ("blk.0.ssm_beta.weight", Q8_0, [32, 1]),
            ],
        )
        write_gguf(empty, [("blk.0.ssm_in.weight", KQ3S, [64, 32])])

        r_bad = run_audit(bad, ["--expect-gates", "2"])
        check(r_bad.returncode == 2, "quantized TYPE_144 gates fail the auditor")
        check("KQ3S_64" in r_bad.stdout, "auditor names TYPE_144 as KQ3S_64")

        r_good = run_audit(good, ["--expect-gates", "2"])
        check(r_good.returncode == 0, "F32 gates pass the auditor")

        r_mixed = run_audit(mixed)
        check(r_mixed.returncode == 2, "Q8_0 ssm_beta still fails; UK-047 wants F32")

        r_empty = run_audit(empty)
        check(r_empty.returncode == 2, "a file with no SSM gates is not a pass")

        r_count = run_audit(good, ["--expect-gates", "60"])
        check(r_count.returncode == 2, "KAT-Coder expect-gates=60 rejects a 2-gate toy file")

        r_json = run_audit(good, ["--json"])
        check(r_json.returncode == 0 and '"ok": true' in r_json.stdout, "JSON report marks F32 file ok")

        # Header-only checks must be independent of tensor payload size.
        tiny = good.read_bytes()
        kv = struct.pack("<Q", 3) + b"foo" + struct.pack("<IIQ", 9, 8, 2)
        kv += struct.pack("<Q", 3) + b"abc" + struct.pack("<Q", 1) + b"d"
        huge = td / "sparse.gguf"
        huge.write_bytes(tiny[:16] + struct.pack("<Q", 1) + kv + tiny[24:])
        with huge.open("ab") as f:
            f.truncate(1 << 32)
        check(run_audit(huge).returncode == 0, "4 GiB sparse file with string array metadata")
        short = td / "truncated.gguf"
        short.write_bytes(tiny[:34])
        check(run_audit(short).returncode == 1, "truncated directory fails")
        short.write_bytes(tiny[:24] + struct.pack("<Q", 2**63))
        check(run_audit(short).returncode == 1, "oversized tensor name rejected")

        complete = td / "complete-60-f32.gguf"
        write_gguf(complete, kat_gate_tensors())
        r_complete = run_audit(complete, ["--expect-gates", str(EXPECT_GATES)])
        check(
            r_complete.returncode == 0,
            "complete 60-gate F32 set passes --expect-gates 60",
        )
        check("PASS" in r_complete.stdout and "gates=60" in r_complete.stdout, "complete 60-gate report names 60 gates")

        missing_alpha = td / "missing-alpha.gguf"
        write_gguf(missing_alpha, kat_gate_tensors(skip_alpha=7))
        r_miss_a = run_audit(missing_alpha, ["--expect-gates", str(EXPECT_GATES)])
        check(r_miss_a.returncode == 2, "missing one ssm_alpha fails")
        check(
            "missing pair: layer 7 missing ssm_alpha" in r_miss_a.stdout,
            "missing ssm_alpha is reported as a missing pair, not only a count mismatch",
        )

        missing_beta = td / "missing-beta.gguf"
        write_gguf(missing_beta, kat_gate_tensors(skip_beta=11))
        r_miss_b = run_audit(missing_beta, ["--expect-gates", str(EXPECT_GATES)])
        check(r_miss_b.returncode == 2, "missing one ssm_beta fails")
        check(
            "missing pair: layer 11 missing ssm_beta" in r_miss_b.stdout,
            "missing ssm_beta is reported as a missing pair, not only a count mismatch",
        )

        dup_alpha = td / "dup-alpha.gguf"
        write_gguf(
            dup_alpha,
            kat_gate_tensors(
                skip_alpha=29,
                extras=[("blk.0.ssm_alpha.weight", F32, [32, 1])],
            ),
        )
        r_dup_a = run_audit(dup_alpha, ["--expect-gates", str(EXPECT_GATES)])
        check(r_dup_a.returncode == 2, "duplicate ssm_alpha for the same layer fails")
        check(
            "duplicate gate: blk.0.ssm_alpha.weight" in r_dup_a.stdout,
            "duplicate ssm_alpha is reported even when the gate count is still 60",
        )

        dup_beta = td / "dup-beta.gguf"
        write_gguf(
            dup_beta,
            kat_gate_tensors(
                skip_beta=29,
                extras=[("blk.0.ssm_beta.weight", F32, [32, 1])],
            ),
        )
        r_dup_b = run_audit(dup_beta, ["--expect-gates", str(EXPECT_GATES)])
        check(r_dup_b.returncode == 2, "duplicate ssm_beta for the same layer fails")
        check(
            "duplicate gate: blk.0.ssm_beta.weight" in r_dup_b.stdout,
            "duplicate ssm_beta is reported even when the gate count is still 60",
        )

        unbalanced = td / "alpha30-beta29.gguf"
        write_gguf(unbalanced, kat_gate_tensors(n_beta=29))
        r_unbal = run_audit(unbalanced, ["--expect-gates", str(EXPECT_GATES)])
        check(r_unbal.returncode == 2, "30 alpha and 29 beta fails")
        check(
            "missing pair: layer 29 missing ssm_beta" in r_unbal.stdout,
            "30 alpha and 29 beta reports the unpaired layer",
        )

        type144 = td / "type144-complete-pairs.gguf"
        write_gguf(type144, kat_gate_tensors(alpha_type=KQ3S, beta_type=KQ3S))
        r_144 = run_audit(type144, ["--expect-gates", str(EXPECT_GATES)])
        check(r_144.returncode == 2, "TYPE_144 gate fails even if the pair exists")
        check("KQ3S_64" in r_144.stdout, "TYPE_144 complete-pair file is named KQ3S_64")

        q8 = td / "q8-complete-pairs.gguf"
        write_gguf(q8, kat_gate_tensors(alpha_type=Q8_0, beta_type=Q8_0))
        r_q8 = run_audit(q8, ["--expect-gates", str(EXPECT_GATES)])
        check(r_q8.returncode == 2, "Q8_0 gate fails even if the pair exists")

        unexpected = td / "unexpected-gate-name.gguf"
        write_gguf(
            unexpected,
            kat_gate_tensors(extras=[("blk.0.ssm_alpha.bias", F32, [32, 1])]),
        )
        r_unexp = run_audit(unexpected, ["--expect-gates", str(EXPECT_GATES)])
        check(r_unexp.returncode == 2, "extra unexpected gate name fails")
        check(
            "unexpected gate name: blk.0.ssm_alpha.bias" in r_unexp.stdout,
            "extra unexpected gate name is reported",
        )

        unexpected_swap = td / "unexpected-replaces-alpha.gguf"
        write_gguf(
            unexpected_swap,
            kat_gate_tensors(
                skip_alpha=7,
                extras=[("blk.7.ssm_alpha.bias", F32, [32, 1])],
            ),
        )
        r_swap = run_audit(unexpected_swap, ["--expect-gates", str(EXPECT_GATES)])
        check(r_swap.returncode == 2, "unexpected gate name that keeps count 60 still fails")
        check(
            "unexpected gate name: blk.7.ssm_alpha.bias" in r_swap.stdout,
            "count-preserving unexpected gate name is reported",
        )

    if fails:
        print(f"RESULT: {fails} checks failed")
        return 1
    print("RESULT: all checks passed")
    print("Synthetic tensor directories only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
