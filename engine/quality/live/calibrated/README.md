# UK-207 · Calibration by kernel and core type

From `engine/quality`, reproduce the ratios from the included timing samples.

```sh
python3 -B live/calibrated/compare.py live/calibrated/example
```

The example uses 432 profiling samples, 144 held-out product measurements and 924 feed-forward calls. The ratio model on three P and three E cores delivered 1.2513× the product throughput of the fixed 1.98 model. This was a component test. The smallest sample unit is a paired timing repetition. Repeats reuse the same three held-out windows.

## Native harness

Use a dedicated Linux run with the documented P/E topology, M06 shared libraries and **only** the matching 15,696,214,048-byte fixed KAT KQ3S_64 file. The fixture records exact byte offsets, routing IDs and token IDs. File size checks alone cannot identify compatible weights. Confirm the layer-3 and embedding tensor offsets before running. The script replaces the example cost values with medians from this run before evaluating the feed-forward layer.

```sh
bash live/calibrated/run.sh "$LIB" "$MODEL" new-timings
```

The test pins persistent workers to CPU 0, 2, 4, 16, 17 and 18. The first three are P cores. The last three are E cores. The dispatch thread remains unpinned. Every measured round checks CPU placement and task coverage.

Window 0 provides the eight calibration classes. Each class combines one width (2048 or 512), one format (routed KQ3S-64 or shared Q8_0) and one batch size (one or four). Native KQ3S handles B1 through GEMV and B4 through activation repacking and GEMM. The shared B4 task consists of four Q8_0 projections. Every worker performs twelve singletons or four groups per measurement, with two warm-ups and nine recorded measurements. Each of the eight classes gets a separate P and E median, with 27 samples per median.

Three held-out 16-token routing windows use new seeded activations. All arms enqueue the same products in the same order by shortest predicted completion time. No worker steals tasks. Two warm-up rounds and twelve recorded rounds each run the four arms in shuffled order.

| Mode | Predicted P cost | Predicted E cost |
|---|---|---|
| 0 | Batch | Batch |
| 1 | Batch | 1.98 × batch |
| 2 | Batch | Measured class E/P ratio × batch |
| 3 | Measured class P time | Measured class E time |

Scored elapsed time includes assignment and synchronization. Each window verifies all products against independent singletons with relative L2 error at most 1e-5. Scheduled output must then match a serial grouped reference byte for byte. The gate and down projections use independent seeded inputs. Each position is the output of one projection. This trial omits the up projection, SiLU, intermediate data dependency, router and residual updates. It supplies a scheduling result only.

## Integrated feed-forward follow-up

This follow-up loads the model's Q6_K token embeddings for 176 held-out positions and applies the layer-3 post-attention RMSNorm weights. The first 16 positions used to select calibration routes are excluded. Eleven windows of 16 are measured. These are embedding inputs to an isolated FFN. The intermediate hidden states after layer-3 attention were unavailable. Input loading and shared-weight setup are excluded from timing.

Routing mode 0 supplies the recorded layer-3 top-8 identities. Mode 1 recomputes the current top-8 from the embeddings. Both modes evaluate the router and apply normalized softmax over the selected logits. The measured call includes RMS normalization, activation quantization, routing, group construction, scheduling, all gate and up projections, SiLU multiplication, per-occurrence Q8_1 requantization and down projections, plus weighted reduction with the sigmoid-gated shared expert. All data comes from the fixed KAT GGUF, recorded token IDs, recorded routes and the earlier frozen calibration medians.

Dispatch modes 0 to 3 retain their definitions above. For each task mode 2 uses the mean of the gate, up and down E/P ratios. Mode 3 sums the three timing estimates. Mode 4 is a separate dynamic single atomic queue in the same task order. Modes 5 and 6 are six-P-core controls pinned to 0, 2, 4, 6, 8 and 10, equal and dynamic respectively. All workers reassert affinity before each timed interval. No dispatch choice affects math. Six measured repetitions follow two warm-ups per 16-token window and routing policy. Strict gates require a complete 924-row output, correct affinity, all 144 expert outputs per trial, relative L2 ≤ 1e-5 vs singletons, and byte equality with serial grouped execution at every weighted output. Report bounds and timing separately from full token generation.

## Interpretation

At the feed-forward layer, the calibrated ratio reached 1.210× on recorded routes and 0.969× on fresh routes against the same fixed hybrid control. On six P cores, a dynamic queue delivered 1.102× and 1.155× over equal assignment on the very same P cores. The timings use a separate harness. The outputs matched the grouped reference. This does not establish model-level speed or coding quality.
