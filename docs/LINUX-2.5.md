# Linux CPU measurements

The largest change came from repacking KQ3S weights at load time. On the i9-13900KF, the same full-model benchmark command took **132.92 s before and 30.84 s after** the layout change. One matched invocation per variant makes this an observed result, with 76.8% less command time. It includes startup, repacking, warmup, timed inference and exit. Cache state and order can affect it. Decode throughput was nearly unchanged.

## Full KAT-Coder weights

Each CPU used its own original GGUF. This compares the installed benchmark executable with isolated release builds. All arms used CPU only, the same four physical cores, polling off, flash attention on and Q4_0 keys and values. Prompt processing used 128 tokens and generation used 32 tokens, with three repetitions of each. The optional two-stage output head and speculative server decoding were off. The GPU server stayed online without a concurrent throughput workload. Results are in tokens per second.

| Processor and format | Executable | Prompt | Decode |
|---|---|---:|---:|
| i9-13900KF · KQ3S_64 | Installed | 138.42 | 13.08 |
| | 2.0 | 140.57 | 13.10 |
| | 2.5 before repacking change | 140.59 | 13.09 |
| | 2.5 final | 139.99 | 13.09 |
| i9-10900 · Q3_K_M | Installed | 61.94 | 14.62 |
| | 2.0 | 62.90 | 14.61 |
| | 2.5 | 62.08 | 14.32 |

- [Raptor Lake data](measurements-v25/raptor-kat.json) uses one block. The older packer took over two minutes per invocation. After the first matched block we stopped the repeat schedule and used the remaining time for the final packer. The timing covers three repetitions within each invocation. A single block does not establish a reproducible speedup.
- [Comet Lake data](measurements-v25/comet-kat.json) uses three rotated blocks. Values are medians of the three means. This run preceded the last KQ3S-only packing change, which does not apply to Q3_K_M. The 2.5 decode median was about 2% below the installed executable. There is no basis for a throughput promotion.
- Peak observed package or CPU temperatures were 71°C for Raptor Lake and 73°C for Comet Lake in these full-weight comparisons. The final packer invocation peaked at 69°C.
- The KQ3S file has 60 quantized recurrent gates. The Q3_K_M file has 60 F32 gates. The quantizer rule affects future conversions. Existing files stayed unchanged. These are speed measurements. They cannot demonstrate coding quality, causality of corruption, GPU coexistence or deployment readiness.

## Controls

The same Qwen3.5 0.8B Q4_0 file on both systems was checked by SHA-256. Each build ran in every position over six balanced blocks. Five repetitions per phase per invocation give 30 prompt and 30 generation samples per binary on each host. The control preceded the KQ3S packer change, which does not apply to Q4_0.

| CPU | Installed decode | 2.0 decode | 2.5 decode | Peak CPU |
|---|---:|---:|---:|---:|
| [i9-13900KF](measurements-v25/raptor-control.json) | 57.71 | 57.63 | 57.64 | 75°C |
| [i9-10900](measurements-v25/comet-control.json) | 54.92 | 54.39 | 54.30 | 72°C |

The subsequent [Raptor Lake](measurements-v25/raptor-sweep.json) and [Comet Lake](measurements-v25/comet-sweep.json) thread sweeps each used six alternating four/six-thread pairs and three repetitions per phase. On this control only, six threads won all six pairs in both phases.

| CPU | Four threads, decode | Six threads, decode | Change | Prompt change |
|---|---:|---:|---:|---:|
| i9-13900KF | 57.63 | 60.43 | +4.86% | +35.24% |
| i9-10900 | 54.77 | 59.85 | +9.27% | +42.81% |

The offline selector rejects missing, reordered and inconsistent timings. A six-thread result on these weights does not authorize changing KAT-Coder thread counts under GPU load.

## Kernel checks

The [four-row GDN experiment](../engine/UK-114.md) passed 192 recurrent state and output comparisons per run. Three independent repetitions of 24 alternating pairs yielded 72 ratios per shape. Under `-O3 -march=native`, the median speed ratios for one and sixteen heads were 1.355× and 1.413× [on Raptor Lake](measurements-v25/raptor-kernel.json), and 1.398× and 1.214× [on Comet Lake](measurements-v25/comet-kernel.json). These are isolated operations. Model-level results above take precedence.

The [SSE2 packing probe](../engine/R4K4.md) checks every input bit position, uniform patterns, deterministic multi-row samples and malformed dimensions. Each Linux host matched 1,092 cases covering 4,492,384 bytes. The packing measurement is separate from the complete command time.

## Reproduction

Use `tools/evaluation/compare_cpu.py --help` and `tools/evaluation/thread_sweep.py --help` with isolated binaries, matching CPU affinity, an externally monitored idle window and sufficient free memory. These scripts do not operate services. The balanced driver defaults to six control blocks. The full-weight run used three requested blocks with three repetitions, with the Raptor exception described above. The published runner additionally computes a model digest and uses a unique scratch output. The full-weight raw records from the run identify model name and size. The three-binary comparison requires isolated library directories next to their executables.
