#!/usr/bin/env python3
"""UK-044 Hessian-weighted rounding on a deterministic synthetic fixture."""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from typing import List, Sequence, Tuple


def fwht64(x: List[float]) -> List[float]:
    y = list(x)
    n = len(y)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(h):
                a, b = y[i + j], y[i + j + h]
                y[i + j] = a + b
                y[i + j + h] = a - b
        h *= 2
    scale = 1.0 / math.sqrt(n)
    return [v * scale for v in y]


def sketch_hessian(rows: Sequence[Sequence[float]], rank: int, seed: int = 1) -> List[List[float]]:
    """Randomized sketch of X^T X for a small activation matrix X (n x k)."""
    n = len(rows)
    k = len(rows[0])
    # Gaussian sketch via Box-Muller from a LCG so the tool stays stdlib-only.
    state = seed & 0xFFFFFFFF

    def rnd() -> float:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        u1 = ((state >> 8) + 1) / 16777216.0
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        u2 = ((state >> 8) + 1) / 16777216.0
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    omega = [[rnd() for _ in range(rank)] for _ in range(n)]
    # Y = X^T Omega  (k x rank)
    y = [[0.0] * rank for _ in range(k)]
    for i in range(n):
        xi = rows[i]
        oi = omega[i]
        for j in range(k):
            xij = xi[j]
            yj = y[j]
            for r in range(rank):
                yj[r] += xij * oi[r]
    # H_sketch = Y Y^T
    h = [[0.0] * k for _ in range(k)]
    for i in range(k):
        yi = y[i]
        for j in range(i, k):
            s = 0.0
            yj = y[j]
            for r in range(rank):
                s += yi[r] * yj[r]
            h[i][j] = h[j][i] = s
    # ridge
    for i in range(k):
        h[i][i] += 1e-4
    return h


def rtn_kq3s_block(w: Sequence[float]) -> Tuple[float, List[int]]:
    amax = max(abs(v) for v in w) if w else 0.0
    d = amax / 3.5 if amax > 0 else 0.0
    q = []
    inv = 1.0 / d if d > 0 else 0.0
    for v in w:
        qi = int(round(v * inv + 3.5)) if d > 0 else 3
        q.append(min(7, max(0, qi)))
    return d, q


def hessian_cost(err: Sequence[float], hblock: Sequence[Sequence[float]]) -> float:
    k = len(err)
    cost = 0.0
    for i in range(k):
        hi = hblock[i]
        ei = err[i]
        for j in range(k):
            cost += ei * hi[j] * err[j]
    return cost


def yaqa_round_block(w: Sequence[float], hblock: Sequence[Sequence[float]]) -> Tuple[float, List[int]]:
    """Greedy Hessian-aware rounding of one 64-weight KQ3S block."""
    d, q = rtn_kq3s_block(w)
    if d <= 0:
        return d, q
    k = len(w)
    q_rtn = list(q)
    err = [w[i] - d * (q[i] - 3.5) for i in range(k)]
    best = hessian_cost(err, hblock)
    for _ in range(3):
        moved = False
        for i in range(k):
            cur_q = q[i]
            local_best_q = cur_q
            local_best = best
            for cand in range(8):
                if cand == cur_q:
                    continue
                trial = list(err)
                trial[i] = w[i] - d * (cand - 3.5)
                cost = hessian_cost(trial, hblock)
                if cost + 1e-12 < local_best:
                    local_best = cost
                    local_best_q = cand
            if local_best_q != cur_q:
                q[i] = local_best_q
                err[i] = w[i] - d * (local_best_q - 3.5)
                best = local_best
                moved = True
        if not moved:
            break
    num = den = 0.0
    for i in range(k):
        qf = q[i] - 3.5
        num += w[i] * qf
        den += qf * qf
    # Keep the RTN scale. If Euclidean reconstruction got worse, fall back.
    mse_rtn = sum((w[i] - d * (q_rtn[i] - 3.5)) ** 2 for i in range(k))
    mse_new = sum((w[i] - d * (q[i] - 3.5)) ** 2 for i in range(k))
    if mse_new > mse_rtn:
        return d, q_rtn
    return d, q


def sqnr(w: Sequence[float], recon: Sequence[float]) -> float:
    num = sum(v * v for v in w)
    den = sum((a - b) ** 2 for a, b in zip(w, recon))
    if den <= 0:
        return 99.0
    return 10.0 * math.log10(num / den) if num > 0 else 0.0


def synth_fixture(seed: int = 7) -> Tuple[List[List[float]], List[float]]:
    state = seed

    def rnd() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return (state / 0x7FFFFFFF) * 2.0 - 1.0

    k = 64
    w = [rnd() * 0.4 for _ in range(k)]
    w[3] = 2.7  # outlier
    acts = [[rnd() for _ in range(k)] for _ in range(32)]
    return acts, w


def main() -> int:
    ap = argparse.ArgumentParser(description="UK-044 YAQA-style rounding (offline, CPU)")
    ap.add_argument("--fixture", action="store_true", help="run the synthetic 64-weight fixture")
    ap.add_argument("--rank", type=int, default=12)
    args = ap.parse_args()
    if not args.fixture:
        ap.error("pass --fixture to run the synthetic experiment")
    acts, w = synth_fixture()
    h = sketch_hessian(acts, rank=args.rank)
    d0, q0 = rtn_kq3s_block(w)
    recon0 = [d0 * (qi - 3.5) for qi in q0]
    d1, q1 = yaqa_round_block(w, h)
    recon1 = [d1 * (qi - 3.5) for qi in q1]
    err0 = [a - b for a, b in zip(w, recon0)]
    err1 = [a - b for a, b in zip(w, recon1)]
    print(f"UK-044 fixture RTN Euclidean SQNR {sqnr(w, recon0):.3f} dB")
    print(f"UK-044 fixture YAQA-sketch Euclidean SQNR {sqnr(w, recon1):.3f} dB")
    print(f"UK-044 fixture RTN Hessian cost {hessian_cost(err0, h):.3f}")
    print(f"UK-044 fixture YAQA-sketch Hessian cost {hessian_cost(err1, h):.3f}")
    print("This is a synthetic fixture, not a KAT-Coder measurement.")
    print("A lower Hessian cost is the rounding objective; Euclidean SQNR can move the other way.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
