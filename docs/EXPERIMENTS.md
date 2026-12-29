# UsualKettle CPU experiments after v2.5

This is an offline research branch. The [released v2.5 source](https://github.com/cannitellinicholas-spec/usualkettle/tree/release/v2.5) is the reference. No production configuration is supplied. The default assembly M06 layers two optional kernels on top of M05. M07 is a separate opt-in scheduling patch. [Build instructions](../engine/README.md) apply to both. The patch manifest pins every modified file. No model weights are included.

## CPU inference and queue follow-up

[Matched CPU benchmarks](../engine/quality/RESULTS.md) cover two Intel hosts, explicit prompt and decode rates, task grading, the smaller draft projection and the M07 queue. [UK-207](../engine/quality/live/calibrated/README.md) includes the original 1.251× projection gain, its failed generalization to fresh routes and independent six-core controls. The [optional queue patch](../engine/quality/live/uk207m07/README.md) changes repacked expert scheduling without changing weights or launch defaults.

## Earlier measured combinations

The earlier model comparisons below use the KAT-Coder CPU runtime with four physical cores on an Intel GFNI and AVX-VNNI host. The main checkpoint has refitted KQ3S_64 experts and F32 recurrent gates. Short tests support development decisions. They do not establish sustained service throughput, task success or behavior under GPU contention.

### Eight-row bit-plane experts · UK-062

The [M05 change](../engine/uk062/README.md) keeps dense and expert bit widths fixed. The packer writes eight rows into the existing allocation. The compute loop reads bit planes directly, gated by ISA checks and an explicit process option. The original layout remains the default.

The same M05 executable ran four times with the two-stage output head on and UK-126 off. Layout order was four, eight, eight, four rows. Mode order was reversed in the second pair. Each process generated three sets of 32 tokens per mode. All 36 generated sequences matched their corresponding v2.5 mode and case. Logit equality was not measured. On synthetic graphs, the layout and fallback suite compared 16,994,304 float outputs over 954 cases with zero bit mismatches. Seven profiles exercised eight-row traffic.

| Decode policy | First pair | Second pair | Pooled change |
|---|---:|---:|---:|
| Greedy | −0.13% | +2.08% | +0.90% |
| Suffix automaton (SAM) | +2.05% | +1.84% | +1.94% |
| Multi-token prediction (MTP) | +2.06% | +6.67% | +4.63% |

The 576 tokens per layout gave 18.10 → 18.49 tokens/s for decode and 14.72 → 15.25 with prefill. Summed load time rose from 34.69 to 38.85 seconds. Including load, the short workload fell from 7.80 to 7.52 tokens/s. The MTP timing varied markedly. Repeat with longer sessions and varied coding tasks before selecting a default.

### N-grams, SAM and MTP · UK-078, 079, 080, 081, 096, 109, 111

On four prompts with the fast head disabled, the original N=4 M=3 guard yielded no proposals and 12.81 tokens/s. The corrected helper yielded 40 accepted of 54 proposals and 17.14 tokens/s. An unmodified N=M=3 control reached 17.89. SAM reached 17.48. All four cases matched greedy in each of these modes. A long-copy prompt deliberately favors reuse. The workspace index registered two files and yielded no further accepted tokens. This comparison used the [second harness](../engine/uk126/spec2/README.md) and explicit recurrent replay slots. The server's automatic slot-sizing patch remains separate.

MTP and hybrid ran faster but matched greedy on only three and two cases, respectively. The [fixed-prefix replay](../engine/uk126/spec2/drift/README.md) reproduced both alternate tokens by changing batch grouping. Changing future token values did not affect earlier logits or the checked post-trim step. Treat greedy preservation and speculative speed as distinct requirements.

### Mixed expert precision · UK-126

A real router trace selected hot experts on 214 positions. Across 195 different held-out positions, the 32 and 64 most frequent experts per layer covered 39.25% and 54.68% of assignments. The hot-64 layout replaced selected KQ3S_64 experts with E8, reducing the nominal selected payload by 8.65%. GGML still reserves the original allocation.

Forced decode rose from 13.00 to 13.48 tokens/s in a single paired trial. Perplexity worsened from 6.68 to 7.06. Two passes over the same positions supplied no independent replication. A separate generation pilot found the wrong expression in 8/8 mixed copy fragments. The first line contained `1 * 1` in place of `x * x`. All 12 fixed-weight fragments preserved the expression. None copied the exact whitespace. The issue also affected the variant protecting the down projection.

**Leave UK-126 disabled.** Treat donor, map and base files as trusted immutable inputs. This experimental loader does not authenticate donor payloads. Use one model load per process. Avoid hot reload, concurrent models or production deployment. The small-file validation helper used in private experiments does not establish full-size donor safety.

## M06 and preserved alternatives

- UK-149 allows shorter tiled Q4_0 attention with `KETTLE_UK149_SHORT_Q4=1`. The target is prefill with 16–63 queries, width 256 and eligible dense KV rows. The numerical results differ. Dispatch matched the intended kernel on 94 synthetic checks. No full-model M06 gain is claimed.
- UK-200 adds `KETTLE_Q3K_PREFETCH=1` for single-token generic Q3_K chunks with at least 64 rows. On an AVX2-only Linux CPU, 144 streaming pairs at 64 rows gave a median 1.042× relative to unpatched. Warm access gave 0.953×. Repacked tensors and KQ3S_64 use different paths.
- [UK-068 staged AVX2 packing](../engine/prototypes/uk068-staged.hpp) is an isolated prototype. The one-pass cancellation idea changed quantized outputs. The staged version retained the tested Q8 bytes on admitted rows. A refused row must be recomputed via the full original path.
- UK-233 speeds up the optional JSON repetition guard while keeping exact comparison. A 2,101-byte input gave a 39.02 µs median and 68.53 µs p95. The 50 µs tail goal remains open.
- UK-264 accepts a complete sequence of text-free planning steps followed by one final answer. Malformed output, ambiguous step order and incorrect answers still fail validation.

For rollback use an unmodified v2.5 build in a new process. Clearing experimental switches at startup disables those opt-in paths. The n-gram and head-basis fixes, receipt validation and streaming guard changes are present in the branch independent of those switches.
