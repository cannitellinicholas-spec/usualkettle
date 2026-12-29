# KAT-Coder verification experiments

Run these probes in an isolated CPU model window with a matching M06 engine. They never open a service or change a GGUF. The earlier engine snapshot has compatible public headers. Each output must be new. Run from the engine/quality directory.

```sh
export LD_LIBRARY_PATH="$LIB" KETTLE_TWOSTAGE_HEAD=0
src="${M06_SRC:?Set M06_SRC to the matching M06 engine checkout}"
bash live/replay/build.sh "$src" "$LD_LIBRARY_PATH"
bash live/replay/test.sh
modes=mtp-control,mtp-window,mtp-cover,mtp-mass,mtp-relax
live/replay/route_probe "$MODEL" trace/spec-live/short.tsv trial.jsonl "$modes" 24 4
python3 -B live/replay/analyze.py trial.jsonl trace/spec-live/short.tsv "$modes" 24
```

For a model without MTP replace each `mtp-` prefix with `sam-`. The unmodified control has the same interception overhead as each experimental arm. The hook filters only GET_ROWS nodes for the selected expert weights. It runs before renormalization and updates temporary selected IDs and probabilities. M06 CPU MUL_MAT_ID supports the -1 sentinel and clears skipped outputs. The first failed trial's hook also matched a reshape alias. The current hook excludes that alias. Coverage requires all 40 router layers on every target verification pass. No prefill or drafter routing is touched.

* UK-092 removes verification-window singletons ranked seventh or eighth.
* UK-129 uses greedy capped-mass union cover, 0.86 retained mass and 0.15 rescue. Every selected expert is available to all tokens where it appeared. This tests the pruning rule without LPT bucket scheduling.
* UK-130 retains the shortest top-4 through top-8 prefix reaching 90% of the original top-eight probability mass.
* UK-094 accepts mismatched non-EOG proposals within 0.25 logits of the winning token. It is explicitly lossy.

The union metric sums distinct expert IDs within each layer and verification step. Its denominator is the unmodified top eight **at that step**. Once an earlier choice changes, later hidden states may differ from the control. No modified verifier is eligible for a lossless speed claim. Even identical token streams on three prompts cannot establish coding quality.
