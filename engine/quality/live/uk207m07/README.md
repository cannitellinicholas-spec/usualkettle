# M07 experimental whole-expert scheduling

This patch changes one file, `ggml/src/ggml-cpu/repack.cpp`, from the M06 engine. The original and candidate SHA256 checksums are in `BASE.sha256` and `AFTER.sha256`. Apply this patch separately. It is disabled by default.

From a clean **isolated M06 copy** with `d` pointing at this directory, apply and verify the single-file diff.

```bash
sha256sum -c "$d/BASE.sha256"
patch -p1 < "$d/uk207.patch"
sha256sum -c "$d/AFTER.sha256"
python3 -B "$d/selfcheck.py" ggml/src/ggml-cpu/repack.cpp
```

Use the same build options and same model as M06. A fresh process with `KETTLE_UK207_QUEUE=1` opts in. Every other setting keeps the original static assignment. Use a P-only taskset on the reference host, for example CPUs 0,2,4,6,8,10 with six decode and six prefill threads. Worker affinity stays under the harness's control. The runtime makes a single scheduling decision across all workers, independent of any worker's current CPU ID. Do not call this a six-P test unless the process affinity actually confines the workers to P cores.

The switch only handles unpacked routing maps for KQ3S_64 repacked 256-expert top-8 projections with K×N = 2048×512 or 512×2048. Both plain and BP layouts retain their existing arithmetic, activation packing, tile widths, group and tail handling and scattering. WHT and UK126 mixed paths bypass this experiment. The queue starts at four or more input positions and at least two active experts per worker. All smaller workloads retain static row slicing. This experiment implements the queue component of UK-207/208. It does not fuse projections and does not add measured P/E weights.

Worker 0 resets GGML's existing chunk counter before the original row-map publication barrier. Every worker constructs an identical list of active expert IDs from the published counts. The current worker claims a ticket using the existing relaxed atomic chunk increment and owns all output lanes for that expert. The mapping has exactly one expert per nonnegative route slot. Slots with ID −1 retain the existing worker-0 zero-fill. No thread writes another worker's output. No new shared scratch, worker pool or graph barrier is introduced. Atomic metrics are accumulated once per worker at the end of a queued operation. The existing BP route counter counts each queued expert only in its owner.


## Checking an A/B pair

Build the patched tree with the M06 toolchain. Run the [CPU harness](../../README.md) with identical settings in two processes, once with the switch off and once with it on. Save stdout data in off.jsonl and on.jsonl. Capture stderr in off.log and on.log. Set KETTLE_UK062_BP=1 for both. Check the first pair with `python3 -B check.py off.jsonl on.jsonl --bp 1` from this directory using the actual paths. This verifies route accounting, draft statistics and emitted tokens. Use an off, on, on, off sequence to expose order effects. The test uses a six-P-core mask, six decode and six prefill threads, the fixed weight file, Q4 KV, the two-stage head and MTP3.

The serialized check verifies 6,272 assignment scenarios. The separate native parity run extends [the bit-plane test](../../../uk062/parity.cpp) to six threads. In the pure test both the reference tensor and the candidate can use the queue. Only the named candidate can use bit-plane packing. The two operands therefore produce equal numbers of queue claims with different layouts when BP is enabled. This graph check alone cannot demonstrate model-level performance.
