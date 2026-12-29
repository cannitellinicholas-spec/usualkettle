# UsualKettle 2.0

This release consolidates the five review folders into a reproducible CPU fork, a standalone C++ library, a request router and regression tests. The source release does not change a running service. Older numbers in the project README describe earlier builds.

## Which pieces run

Build the [inference engine](../engine/README.md) on the target hardware. Its patch applies to the pinned llama.cpp source. The standalone library and test suite use the top-level CMake project. Use the [evaluation guide](EVALUATION.md) for coding and coexistence checks.

| Origin | Integration | Remaining limit |
|---|---|---|
| Grok 1 | Task scorer, timing gate, CPU affinity and temperature detection, conservative ISA choice, coding controls | Historical timings cannot qualify the new build |
| Grok 4 | Quantization and concurrency checks, including SQNR reconstruction | No automatic speculative-mode changes |
| Grok 5 | Bounded suffix lookup, restore identity, cache selection, stage ordering, output head, constrained scores, rotation experiment, request limits and supporting offline tools | Optional paths need model-specific parity and coexistence checks |
| Grok 9 | Full-precision recurrent gate policy for conversion, bounded GGUF inspection and thread-local floating-point mode in recurrent work | Existing quantized files retain their original tensor types |
| Grok 10 | Matched capture checks and decisions on the second batch | Missing or unmatched captures give no correctness verdict |

The router budgets 1.7% by default. A real deployment needs a verified host profile and current sensor readings. The guarded response path buffers before sending. An HTTP success alone cannot certify the answer. Pre-execution is restricted to explicitly registered reads with exact argument and source-version matches.

The sidecar helper creates a verified, aligned snapshot of already packed bytes. The rounding fixture, draft shortlist, semantic checker and eight-step GDN reference are standalone tools. No code silently rewrites model weights, installs services, runs a queue or promotes a candidate.

## Local checks

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 -B -m unittest discover -s tests -p 'test_kettle_*.py'
python3 -B tools/evaluation/check.py
```

On both x86 Linux targets the integrated CMake build produced llama-server, llama-bench and llama-quantize. The separate engine fixtures exercise gate preservation, FTZ restoration, restore fingerprints, packer indexing, ordering and masked lookup. Masked lookup uses stubs. Historical deployment results and synthetic checks do not replace a live matched model trial.
