# Routed expert quality assay

This CPU-only experiment measures how changing selected weight representations affects KAT-Coder predictions. It adds a second GEMV after the original operation, so its wall time has no bearing on production throughput.

The hook observes the synchronized layer 3 down projection before gating and residual addition. It replaces eight experts' outputs only when the router actually selects them. Each replacement uses a decoded candidate matrix and the current graph input in FP32. Slices come from the read-only APEX Q6_K tensor. No model file, production worker or resident model weight is changed.

## Controls and splits

The first eight layer 3 experts by frequency on the four fit prompts, with ties broken by first occurrence, are 199, 149, 113, 218, 201, 88, 93 and 136. Calibration uses only the fit split. The evaluation set has 195 next-token positions across four holdout prompts. Context and KV are reset before each prompt. Early layers remain identical under teacher forcing, so changes to route counts invalidate the comparison.

| Arm | Meaning |
| --- | --- |
| stock | Native fixed model and callback with no replacement |
| fixed | Original KQ3S_64 dequantized to the same FP32 GEMV as the candidates |
| apex | Higher precision source Q6_K through that GEMV |
| numbered arms | Independently encoded, decoded and substituted matrices |

Compare candidate NLL to fixed to isolate representation changes. Compare fixed to stock to inspect the arithmetic effect. A lower loss on this small holdout does not establish general coding quality. Differences in top-1 predictions show where output identity fails. The analyzer reports leave-one-prompt-out ranges to expose dependence on individual prompts. These ranges are descriptive.

## Build and run

From an isolated Linux engine/quality directory, use the same CPU limits, affinity, cooldown, idle checks and restoration guard as the parent experiment. The model and APEX arguments refer to the matched fixed and unmodified KAT files.

```sh
mkdir r08
bash live/codec/more.sh "$ENGINE" "$LIB"
LD_LIBRARY_PATH="$LIB" taskset -c "$CORES" live/codec/codec_more "$MODEL" "$APEX" trace/prompts.tsv r08/codec 4 both
python3 -B live/codec/analyze.py --expect both r08/codec > r08/summary.csv
```

The output directory must exist and the prefix must be unused. The executable accepts all for the first 20 variants, more for the second 29, both for all 49, or a comma-separated subset of explicit arm names. All three controls run first. The smaller standalone build uses build.sh and run.cpp for first-wave checks only.

## Coverage

| IDs | What was implemented |
| --- | --- |
| 001–004 | Scale and minimum with 2-bit or 3-bit codes at the specified block sizes |
| 005, 011, 013–014, 017–018 | Engine reference codecs including the external WHT control on 013 |
| 006, 009, 010, 012 | Signed nonlinear codebooks with maximum or iteratively fitted scales |
| 007, 008, 015 | Bit-packed 32-value subscales. No archived SIMD kernel or row tags |
| 016 | Two native-layout 64-value 3-bit blocks and one 128-value 2-bit block in every 256 values. Accumulation is FP32 |
| 023–028, 032 | Rotated RVQ, 2D VQ, D4, A2 and shared int8 dictionary representations. Independent layouts, no fused lookup |
| 031 | Three or five gated-error-selected Q8 columns restored over a 1.75 bpw D4 bulk matrix |
| 035–037 | Signed rotation, real activation importance, and a snake permutation with weighted ALS. No damped Newton stage |
| 038 | Exact integer dynamic programming on eight expert matrices under a local 2.6875 bpw ceiling |
| 042 | Packed 4-bit signed levels, no SIMD lookup timing |
| 043 | Rank-16 FP16 sidecar from four power iterations per component, folded before projection |
| 044 | Coordinate rounding with eight high-energy, gate-weighted fit directions and diagonal damping |
| 045, 046 | Budgeted precision using projection loss, or its local directional derivative versus frequency. These are local error gradients |
| 127 | Three frequency tiers versus reverse-order allocation |
| 139 | Per-route gate threshold of 1/8. Both high and low representations are resident |

Selected bpw covers the mathematical payload for the affected matrices, including scales, sidecars and stored dictionaries where appropriate. A model container, padding, route maps, FP32 workspace and runtime allocation are separate costs. Allocation records express each matrix's assigned rate in eighths of a bit.

## Validation

Run `python3 -B -m unittest test_analyze` inside the codec directory for the offline checks. The model assay requires both checkpoints.
