#!/usr/bin/env python3
"""UK-082: build a draft-vocabulary shortlist (d2t) from token-frequency counts.

The reconstructed fork already loads a GGUF tensor named `d2t` and scatters
draft logits. This tool outputs only a shortlist for offline evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter


PINNED_DEFAULT = [
    # tool / special ids cannot be known without the tokenizer; callers should
    # pass --pin. These placeholders keep the CLI honest.
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", help="JSON object {token_id: count} or list of ids")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--keep", type=int, default=32768)
    ap.add_argument("--pin", default="", help="comma-separated token ids that must stay")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not 0 < args.keep <= args.vocab:
        ap.error("keep must be between 1 and the vocabulary size")
    counts: Counter[int] = Counter()
    if args.counts:
        raw = json.loads(open(args.counts, encoding="utf-8").read())
        if isinstance(raw, dict):
            counts.update({int(k): int(v) for k, v in raw.items()})
        else:
            counts.update(int(x) for x in raw)
    else:
        # BPE-prefix fallback: keep the first --keep ids, which is what a
        # tokenizer-order shortlist would do without frequency data.
        for i in range(min(args.keep, args.vocab)):
            counts[i] = args.keep - i

    pinned = [int(x) for x in args.pin.split(",") if x.strip()]
    if len(set(pinned)) > args.keep or any(x < 0 or x >= args.vocab for x in pinned):
        ap.error("invalid pinned token or too many pinned tokens")
    chosen = []
    seen = set()
    for tid in pinned:
        if 0 <= tid < args.vocab and tid not in seen:
            chosen.append(tid)
            seen.add(tid)
    for tid, _ in counts.most_common():
        if len(chosen) >= args.keep:
            break
        if 0 <= tid < args.vocab and tid not in seen:
            chosen.append(tid)
            seen.add(tid)
    for tid in range(args.vocab):
        if len(chosen) >= args.keep:
            break
        if tid not in seen:
            chosen.append(tid)
            seen.add(tid)

    out = {
        "idea": "UK-082",
        "n_vocab_full": args.vocab,
        "n_draft_vocab": len(chosen),
        "d2t": chosen,
        "note": "This is a shortlist only. Writing it into a GGUF requires a separate model conversion.",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"wrote {args.out} with {len(chosen)} draft ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
