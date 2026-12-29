# Single-sequence speculative replay

The CPU replay loads the real model once per process. It uses Kettle’s common speculative implementations, a direct greedy token maximum, and active recurrent rollback. It follows the prefill split in `examples/speculative-simple`. The final prompt token is the first input in the timed decode loop. Prompt timings include prefill of the other tokens and draft catch-up. Reported throughput excludes model load, context setup and tokenization. No HTTP, chat templating, server slot contention or explicit threadpool polling policy is exercised.

At the experiment root, supply the matching engine source, library directory and GGUF. Each output path must be new. Change head settings in separate invocations because the accelerated head reads process-level settings once.

Set `ENGINE_SRC` to the absolute assembled engine path and run from the repository root with the matching shared libraries in `bin`.

```sh
export LD_LIBRARY_PATH="$PWD/bin"
bash engine/uk126/spec/build.sh "$ENGINE_SRC" bin
mkdir -p trial
export KETTLE_TWOSTAGE_HEAD_STATS=1 KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768
export SPEC_SAM_MAX=8 SPEC_MTP_MAX=3
KETTLE_TWOSTAGE_HEAD=0 engine/uk126/spec/spec_probe "$MODEL" engine/uk126/spec/short.tsv trial/baseOff.jsonl none,mtp,sam,hybrid 32 4
KETTLE_TWOSTAGE_HEAD=1 engine/uk126/spec/spec_probe "$MODEL" engine/uk126/spec/short.tsv trial/baseOn.jsonl hybrid,sam,mtp,none 32 4
python3 -B engine/uk126/spec/check.py trial
```

The pilot uses three short prompts and 32 generated tokens per prompt, stopping on EOG. It can detect observed mismatches and throughput changes. It cannot establish universal token equivalence, coding quality or production speed. Compare modes across processes only with identical prompts, model, flags, libraries, CPU affinity and other load. Reverse the order, repeat and report variance before drawing performance conclusions.

A matching mode compares generated token IDs, including EOG. A mismatch reports its first zero-based index. Later IDs can reflect a changed prefix. The checker reports throughput ratios only for fully paired, matching IDs and prompt lengths. `vs_mode_off` checks same-mode parity across profiles. `vs_greedy_same` isolates speculative differences inside a profile. `vs_greedy_off` checks the profile against the head-disabled greedy control. A head flag in a row records the request. Confirm activation using the stderr head statistics for the full process.

The pilot’s main context uses Q4_0 K and V with flash attention. An MTP context uses the model's NextN tensors and F16 K and V unless `SPEC_DRAFT_KV=q4_0`. SAM uses adaptive snapped batch sizing. Hybrid tries SAM first with at most the MTP width, then MTP. The SAM controller caps batches at 8 including the anchor.
