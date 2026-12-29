# KAT-Coder draft and output head probes

Run from the engine/quality directory in a CPU benchmark window. Supply a matching M06 KAT GGUF and engine headers. The head and self probes work independently of the MTP draft probe.

```sh
export LD_LIBRARY_PATH="$LIB" KETTLE_TWOSTAGE_HEAD=0
src="${M06_SRC:?Set M06_SRC to the matching M06 engine checkout}"
bash live/draft/test.sh "$src"
python3 -B live/draft/test_analysis.py
bash live/draft/build.sh "$src" "$LD_LIBRARY_PATH"
bash live/draft/build_self.sh "$src" "$LD_LIBRARY_PATH"
bash live/draft/build_head.sh "$src" "$LD_LIBRARY_PATH"
modes=none,mtp,plain6,d16,d32,q4,adaptive,staged,q4x32,adaptive32,staged32,utility
live/draft/draft_probe "$MTP_MODEL" trace/spec-live/short.tsv draft.jsonl "$modes" 24 4
python3 -B live/draft/analyze.py draft.jsonl trace/spec-live/short.tsv "$modes" 24
live/draft/self_probe "$MODEL" trace/spec-live/short.tsv self.jsonl 16 2 4
python3 -B live/draft/analyze.py self.jsonl trace/spec-live/short.tsv none,top2,top4,top1,top8 16
bash live/draft/head.sh "$MODEL" cases.tsv head 4 4
```

## MTP draft execution

The target always computes its full vocabulary. The draft runs in a separate MTP context using host sampling and a CPU-only M06 projection hook. While evaluating a single draft output, the hook substitutes an experiment-owned GGML matrix in that graph node and restores its original shape and weight pointer before returning the logits. GGUF files and shared model weights remain unchanged. Multirow projections, unexpected dimensions or a separate shared draft head fail closed.

* UK-082 uses actual 16,384 or 32,768-row Q6_K matrices. Projection results are scattered to target token IDs with other logits masked to negative infinity. The shortlist uses the 128 distinct fit tokens from 214 observed next-token IDs, then ID order. Regenerate the ordering with `python3 -B live/draft/fit.py r01/fixed.scores.csv`. This is a tiny fit corpus.
* UK-107 dequantizes source Q6_K rows and requantizes to Q4_0. The full arm uses 286,064,640 bytes. The 32K combination uses 37,748,736 bytes. Setup and additional storage are recorded separately. `plain6` measures an ordinary full Q6_K matrix to distinguish layout effects from quantization. The compact and requantized matrices use standard GGML CPU storage.
* UK-106 tries Kettle SAM before MTP. Count SAM hits and genuine MTP projections separately. SAM hits skip MTP drafting. The common library may still run MTP state updates.
* UK-090 distinguishes the stock adaptive controller from the experimental utility arm. The latter calibrates verification times for widths 1 through 4 when enough tokens remain, then combines the per-position observed success rate and live MTP confidence. The current cost model adjusts measured per-width times using previous adjacent-position expert overlap as an estimate of marginal expert demand. It picks a prefix by expected emitted tokens per second. Drafting still computes the entire block and the timer includes that work. This experiment does not know the future expert union.

Throughput counts generated tokens divided by wall time in the complete decode loop. An additional metric includes prefill. Both exclude model loading and matrix preparation. Token differences are reported at their first zero-based position on matched prompts. None of these microbenchmarks alone demonstrates general coding parity.

## Reduced-expert self-drafting

UK-093 shares a single immutable KAT model between a full target context and an independent draft context. The draft suppresses all except the top 1, 2, 4 or 8 experts after the prompt. It uses a disposable second sequence for speculative positions. The full target verifies all guesses, emits its own greedy tokens and rolls recurrent state back to the accepted prefix. This measures reduced-expert self-drafting without layer skipping.

## Native head measurements

UK-165 captures the final prompt activations and head-disabled logits on KAT. Separate CPU processes apply the original GGUF Q6_K matrix through the GGML CPU backend with acceleration off, acceleration on without clamping and acceleration on with clamping. The script checks native implementation counters. It measures top-1 IDs, top-10 and top-40 set overlap, number of changed logits, cold rows from ID 32,768, mass outside the reference top 40 and total variation distance over both full and separately renormalized top-40 distributions at temperatures 0.7 and 1.0. A new head directory receives the tables and hashes. The temporary raw matrices are removed after comparison.

UK-158 groups all 248,320 rows in blocks of 64, either contiguous or grouped by balanced cosine splits inside 512-row tiles. It bounds candidates with centroid dot products plus maximum block radius times activation norm and computes native exact Q6_K × Q8_K dots on surviving rows. This is a scalar screening experiment on up to eight captured activations. Its timings cannot establish a decoder speedup.
