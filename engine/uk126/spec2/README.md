# Speculative variants and first-divergence diagnostics

This second harness extends the frozen single-sequence probe. It times a second vocabulary scan on each emitted token to measure runner-up margins. Compare these timings within a common version of the harness. The original harness omits that scan.

Set `ENGINE_SRC` to the absolute assembled engine path and run from the repository root with the matching shared libraries in `bin`.

```sh
export LD_LIBRARY_PATH="$PWD/bin" SPEC_WORKSPACE="$PWD/engine/uk126/spec2/fixtures"
bash engine/uk126/spec2/build.sh "$ENGINE_SRC" bin
mkdir -p trial2
KETTLE_TWOSTAGE_HEAD=0 engine/uk126/spec2/spec_probe2 "$MODEL" engine/uk126/spec2/edit.tsv trial2/baseOff.jsonl none,mtp,conf3,adaptive,mtp1,conf1,long48,ngram,ngfix,ng33,sam,workspace,hybrid 32 4
python3 -B engine/uk126/spec2/analyze.py trial2
bash engine/uk126/spec2/build_text.sh "$ENGINE_SRC" bin
engine/uk126/spec2/spec_text "$MODEL" trial2/*.jsonl > trial2/text.ndjson
python3 -B engine/uk126/spec2/test_report.py
```

For a complete audit retain hashes of the input files, binary, libraries and model along with the process log, command and CPU affinity. The detokenizer loads just the vocabulary from that same model. It renders special tokens and replaces malformed or truncated UTF-8 for display. Use integer IDs for equality.

| Mode | Draft policy |
|---|---|
| none | Greedy control |
| mtp, mtp1 | Native MTP with configurable default 3 or fixed 1, confidence floor 0 |
| conf3, conf1 | Same policies with confidence floor 0.75. Keep SPEC_MTP_MAX at 3 for conf3 |
| adaptive | Engine acceptance-driven MTP draft length |
| sam | Adaptive prompt suffix proposals with snapped batches |
| workspace | Same as SAM plus the two synthetic Python fixtures, indexed before timing |
| hybrid | SAM first, bounded by the MTP width. Fall back to MTP |
| long48 | SAM match length at least 48, then conf1. Explicit 8 rollback slots at default settings |
| ngram | Direct N=4 M=3 unmodified helper, three rollback slots |
| ngfix | Same helper with UK-096 guard correction under a new symbol |
| ng33 | N=3 M=3 unchanged helper as positive control |

The last prompt is a constructed long-copy case. The workspace fixture deliberately overlaps code prompts, so its reuse is a mechanism test. The `workspace` control records indexing counts on stderr. Check the counts before treating a workspace result as valid. Proposal counts combine all active tiers. Confidence settings apply to the engine's draft candidates.

The generated C++ source includes the stock and corrected helpers and does not depend on a patched shared library. To regenerate in a scratch copy, run `python3 -B engine/uk126/spec2/prepare.py engine` against the unmodified engine source and original frozen probe. The generator rejects incompatible source text.

Each step emits a verified anchor and zero or more accepted proposals. `blocks` includes the anchor. `first_draft` is -1 for an empty proposal. `rival` is the second-highest ID per emitted token and `margin` is its logit distance below the winner, or -1 when unavailable. Narrow reversed pairs suggest a decision close to a tie. They do not prove a numerical cause. Report divergent samples separately.
