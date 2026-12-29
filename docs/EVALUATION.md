# Runtime validation

All scripts below use only Python's standard library. Run from the repository root.
The first five suites exercise fixed local inputs and mocks. They start no services,
change no host policy and submit no inference requests.

```sh
python3 -B tools/evaluation/check.py
```

The intervals, INI and TTL tasks each have a passing reference and a failing starter.
Their tests run in disposable directories. The TTL fixture also checks that the old
assertion about one remaining live key fails after both keys have expired. This
checks the grader itself. Model answer correctness still needs a separate isolated
execution environment.

## Analyze saved results

```sh
python3 -B tools/evaluation/score_4arm_v2.py all_arms.json
python3 -B tools/evaluation/paired.py gpu_dip.json
python3 -B tools/evaluation/sqnr.py tensor_energies.txt
python3 -B tools/evaluation/replay.py two_models.json
```

- **UK-245.** The four-arm scorer compares full and accelerated heads with speculation
  enabled and disabled. It reports matrix coverage, exact selected tokens, chat
  fields, typed arguments, truncation and shared-token probability differences.
  Top-k data can measure differences only on reported tokens. Missing data remain
  unavailable. The merge task checks syntax only. Even an identity function can pass
  this structural check. Run the functional cases separately. The input format is
  illustrated in [the mutation fixture](../tests/evaluation/test_score_4arm_v2.py).
- **UK-243 and UK-246.** The paired analyzer reads complete `run_gpu_dip_v2`
  JSON receipts. It reconstructs GPU throughput as total generated tokens divided
  by shared wall time. Positive dip means slower performance. The calculation is
  `100 * (1 - concurrent / solo)` within each pair. The timing threshold is met
  only when the mean plus the one-sided 95% Student t half-width is strictly below
  1.7%. The test assumes independent pair differences and approximately normal
  sampling error. Preserve the complete planned sequence. Alternate solo-first
  and concurrent-first pairs after a solo warmup. Plan at least 15 pairs and use
  an even count when possible to balance order. Rejected pairs make the complete
  run inconclusive. The analyzer accepts different actual slot counts between
  experiments but requires a fixed count and matched token budgets within one run.
  Its exit status is zero only on a timing pass.
- **UK-023.** Recompute signal-to-quantization-noise ratio by summing signal
  energies and noise energies separately before taking their logarithmic ratio.
  An example row is `SQNR layer0 weights=32 signal=1.25 noise=0.04`. The six
  archived samples reproduce 8.4991 dB over 147,456 values relative to a prior
  KQ3S decode. A BF16 reference would answer a different question.
- **UK-047.** The replay input has `original` and `candidate` objects. Each
  contains `coding_merge_intervals` and `tool_calculator`, each with the original
  chat `request` and `response` objects. Include the same messages, temperature
  zero, top-k one, seed 42 and matching token budgets. Only the model field may
  differ between equivalent requests. Missing captures fail closed. The report
  counts U+00F2 in reasoning and prints lengths and finish reasons without copying
  generated text. Confirm the weight identities and model hashes separately.
  A change in the count alone cannot establish correctness or causality.

### Interpretation

A timing pass is one input to a deployment decision. The legacy receipt records
CPU activity at polling instants. Active polls must reach 95% of concurrent samples
and zero in solo rounds. They cannot prove continuous service occupancy or reveal
every competing client. Keep independent evidence of a reserved window, stable
thermal and memory telemetry, backend drain, coding quality and the exact build
under test. Measure actual overlapping stream time too. Short CPU decode medians
with another model busy only at the start and end are descriptive baselines.
Compare like-for-like tokens, prompt sizes, concurrency and memory profiles.

## Local command changes

- **UK-240 and UK-241.** `kettle_cli.py doctor` scans all numbered core sensors
  and checks the CPU service's default systemd cgroup when visible. On hosts exposing
  Dell SMM it also requires the CPU channel and uses the hotter of the two
  readings. Missing Linux package readings, a reading at the cutoff, or Linux swap use fail the respective
  checks. For per-service memory admission also run `tools/kettle_memory_check.py`
  with the actual unit names. The Python tuning policy reserves E8 for GFNI plus
  AVX-VNNI. It leaves the unverified queue pacer disabled (UK-177).
- CPU tuning no longer starts a GPU generation implicitly. The optional live
  probe requires `--probe-coexist --gpu-url URL --gpu-model ID`. The optional
  `run_trueline_suite.py --with-dualbus` mode additionally requires `--cpu-url`
  and `--cpu-model`. Give explicit HTTP ports and exact IDs. The preflight reads
  model identity and idle slot state. Run live probes only inside a coordinated
  exclusive window with an independent thermal watchdog. Preflight is a snapshot.
- TrueLine requires at least 95% measured overlap for its optional dual-bus check.
  Stream chunks per second and generated tokens per second are distinct metrics.
  The legacy tuning profile and stream report use signed percentage *change*,
  where a negative value means slower performance. The paired analyzer uses
  percentage *dip*, which has the opposite sign. A quick run is a smoke test.
