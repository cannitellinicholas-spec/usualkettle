#!/usr/bin/env python3
"""Offline, single-slot checkpoint cost model for KAT-Coder. Input is JSONL.

Example (synthetic, one committed request per line)
    {"scope":1,"tokens":[10,20,30],"cuts":[2],"generated":[40]}
    {"scope":1,"tokens":[10,20,31],"aux":false}
    {"reset":1}

Use an opaque integer scope per principal, session, model, adapter, template and
state format. Change it on any incompatibility. Token IDs must be consistent
across turns and may be replaced by collision-free opaque integers. Treat raw
IDs as private. Keep traces local. Output contains counts and costs only.
Use 31-bit unsigned IDs, up to 131072 IDs including output, 256 cuts and
8 MiB per line. Optional per-turn output reveals individual prefill lengths.

Supply full prompts. Optional cuts are strictly increasing interior checkpoint
positions in tokens. Prompt end is implicit. Generated IDs extend the live tip
but do not incur prefill. Use reset to invalidate a scope after cancellation or
state loss. Never include uncommitted work. Auxiliary requests normally compete
for the slot. --bypass-aux models separate scratch by charging full prefill.

Both policies thin old positions on the active branch before capacity eviction.
The FIFO baseline uses the spacing rule in llama.cpp 358311e (#34101). LCP
evicts the smallest prefix gain over an available fallback, weighted by branch
count. Ties evict oldest. The pool budget is a modeling constraint. It omits
allocator overhead, live KV, scratch, and model weights. Explicit cuts, a
single pool, and ideal exact-tip reuse simplify actual server behavior. Times
cover only prefill at a supplied rate. No model execution or latency benchmark.
"""

import argparse
from array import array
from contextlib import nullcontext
import json
import sys
from typing import NamedTuple


MIB = 1 << 20
MAX_LINE = 8 * MIB
WORD = array("I").itemsize
# FP32 Gated DeltaNet state and the preceding three convolution inputs.
RECURRENT = 30 * (32 * 128 * 128 + 8192 * 3) * 4


class PublicParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid options. See --help.\n")


def options(argv):
    parser = PublicParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                          allow_abbrev=False)
    parser.add_argument("trace", nargs="?", default="-", help="JSONL file or - for stdin")
    parser.add_argument("--cache-mib", type=int, default=512, help="checkpoint budget (default 512)")
    parser.add_argument("--max-checkpoints", type=int, default=32, help="0 to 256 (default 32)")
    parser.add_argument("--min-step", type=int, default=8192, help="thinning distance (default 8192)")
    parser.add_argument("--mtp", action="store_true", help="include the 11th KV layer")
    parser.add_argument("--k-type", choices=("q4_0", "q8_0"), default="q4_0", help="V stays q4_0")
    parser.add_argument("--partial", action="store_true", help="recurrent only, needs intact live KV")
    parser.add_argument("--bypass-aux", action="store_true", help="keep auxiliary calls off the slot")
    parser.add_argument("--prefill-tps", type=float, help="assumed tokens/s for time projections")
    parser.add_argument("--per-turn", action="store_true", help="include per-request prefill counts")
    args = parser.parse_args(argv)
    if not (0 <= args.cache_mib <= 1 << 20 and 0 <= args.max_checkpoints <= 256
            and 0 <= args.min_step <= 1 << 31):
        parser.error("invalid capacity")
    if args.prefill_tps is not None and not (1e-6 <= args.prefill_tps <= 1e12):
        parser.error("invalid rate")
    return args


def kv_bytes_per_token(mtp, k_type):
    # 2 heads x 256 values, blocks of 32 with a two-byte scale per K and V block.
    return (11 if mtp else 10) * (2 * 256 // 32) * ((34 if k_type == "q8_0" else 18) + 18)


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def valid_id(x):
    return type(x) is int and 0 <= x <= 0x7fffffff


def parse_record(line):
    obj = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(obj, dict):
        raise ValueError
    if set(obj) == {"reset"} and valid_id(obj["reset"]):
        return obj
    if (obj.keys() - {"scope", "tokens", "generated", "cuts", "aux"}
            or not valid_id(obj.get("scope")) or type(obj.get("aux", False)) is not bool):
        raise ValueError
    for field in ("tokens", "generated"):
        ids = obj.get(field, [])
        if not isinstance(ids, list) or not all(map(valid_id, ids)):
            raise ValueError
        obj[field] = array("I", ids).tobytes()
    if len(obj["tokens"]) + len(obj["generated"]) > 131072 * WORD:
        raise ValueError
    size = len(obj["tokens"]) // WORD
    cuts = obj.get("cuts", [])
    if (not size or not isinstance(cuts, list) or len(cuts) > 256
            or any(not valid_id(x) or not 0 < x < size for x in cuts)
            or cuts != sorted(set(cuts))):
        raise ValueError
    obj["cuts"] = cuts + [size]
    return obj


class Checkpoint(NamedTuple):
    scope: int
    prefix: bytes
    turn: int
    cost: int


class Pool:
    def __init__(self, args, lcp):
        self.args = args
        self.lcp = lcp
        self.kv_cost = 0 if args.partial else kv_bytes_per_token(args.mtp, args.k_type)
        self.tip = (None, b"")
        self.pool = []
        self.counts = dict(prefill_tokens=0, tip_hits=0, checkpoint_hits=0, restored_bytes=0,
                           peak_checkpoint_bytes=0, written_bytes=0, evicted=0, thinned=0,
                           oversize=0)
        if args.per_turn:
            self.counts["prefill_by_turn"] = []

    def reset(self, scope):
        if self.tip[0] == scope:
            self.tip = (None, b"")
        self.pool = [c for c in self.pool if c.scope != scope]

    def thin(self, new):
        # Walk newest positions first, protecting the oldest, the current
        # request, the last step, and the newest survivor of each older span.
        branch = sorted((c for c in self.pool if c.scope == new.scope
                         and new.prefix.startswith(c.prefix)), key=lambda c: len(c.prefix))
        step = self.args.min_step * WORD
        end = following = len(new.prefix)
        for c in reversed(branch[1:]):
            pos = len(c.prefix)
            if c.turn == new.turn or pos + step >= end or pos + step <= following:
                following = pos
            else:
                self.pool.remove(c)
                self.counts["thinned"] += 1

    def loss(self, c):
        parent = 0
        branches = set()
        n = len(c.prefix)
        for other in self.pool:
            if c.scope != other.scope or other is c:
                continue
            if c.prefix.startswith(other.prefix):
                parent = max(parent, len(other.prefix))
            elif other.prefix.startswith(c.prefix):
                branches.add(other.prefix[n:n + WORD])
        return (n - parent) * (1 + len(branches))

    def save(self, entry):
        cap = self.args.cache_mib * MIB
        if not self.args.max_checkpoints or not cap:
            return
        if entry.cost > cap:
            self.counts["oversize"] += 1
            return
        self.thin(entry)
        used = sum(c.cost for c in self.pool)
        while len(self.pool) >= self.args.max_checkpoints or used + entry.cost > cap:
            victim = min(self.pool, key=self.loss) if self.lcp else self.pool[0]
            self.pool.remove(victim)
            used -= victim.cost
            self.counts["evicted"] += 1
        self.pool.append(entry)
        self.counts["written_bytes"] += entry.cost
        self.counts["peak_checkpoint_bytes"] = max(self.counts["peak_checkpoint_bytes"],
                                                  used + entry.cost)

    def replay(self, row, turn):
        scope, prompt = row["scope"], row["tokens"]
        bypass = self.args.bypass_aux and row.get("aux", False)
        # A recurrent state cannot be rewound to an arbitrary common prefix.
        reused = 0
        if not bypass:
            owner, tip = self.tip
            if owner == scope and prompt.startswith(tip):
                reused = len(tip)
            hit = None
            for c in self.pool:
                if c.scope == scope and len(c.prefix) > reused and prompt.startswith(c.prefix):
                    reused, hit = len(c.prefix), c
            if hit:
                self.counts["checkpoint_hits"] += 1
                self.counts["restored_bytes"] += hit.cost
            elif reused:
                self.counts["tip_hits"] += 1

        cost = (len(prompt) - reused) // WORD
        self.counts["prefill_tokens"] += cost
        if self.args.per_turn:
            self.counts["prefill_by_turn"].append(cost)
        if bypass:
            return
        if self.args.partial:
            # Only the new prompt's exact shared KV prefix survives overwrites.
            self.pool = [c for c in self.pool if c.scope == scope and prompt.startswith(c.prefix)]
        for pos in row["cuts"]:
            if pos * WORD > reused:
                self.save(Checkpoint(scope, prompt[:pos * WORD], turn, RECURRENT + pos * self.kv_cost))
        self.tip = (scope, prompt + row["generated"])


def replay(stream, args):
    fifo, lcp = Pool(args, False), Pool(args, True)
    turns = total = 0
    while True:
        line = stream.readline(MAX_LINE + 1)
        if not line:
            break
        if len(line) > MAX_LINE:
            raise ValueError
        row = parse_record(line)
        if "reset" in row:
            for pool in (fifo, lcp):
                pool.reset(row["reset"])
            continue
        turns += 1
        total += len(row["tokens"]) // WORD
        for pool in (fifo, lcp):
            pool.replay(row, turns)
    if not turns:
        raise ValueError
    delta = fifo.counts["prefill_tokens"] - lcp.counts["prefill_tokens"]
    config = {k: getattr(args, k) for k in ("cache_mib", "max_checkpoints", "min_step",
                                            "mtp", "k_type", "partial", "bypass_aux",
                                            "prefill_tps", "per_turn")}
    report = dict(model="single_slot_replay_v1", assumptions=config, turns=turns,
                  prompt_tokens=total, recurrent_bytes=RECURRENT, kv_bytes_per_token=lcp.kv_cost,
                  fifo_thinned=fifo.counts, lcp_thinned=lcp.counts, fifo_minus_lcp_tokens=delta)
    if args.prefill_tps is not None:
        for pool in (fifo, lcp):
            pool.counts["projected_prefill_seconds"] = pool.counts["prefill_tokens"] / args.prefill_tps
        report["projected_fifo_minus_lcp_seconds"] = delta / args.prefill_tps
    return report


def main(argv=None):
    args = options(argv)
    try:
        with (nullcontext(sys.stdin.buffer) if args.trace == "-" else open(args.trace, "rb")) as stream:
            report = replay(stream, args)
    except (OSError, ValueError, RecursionError):
        print("Cannot read trace. Check JSONL records and the 8 MiB line limit.", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
