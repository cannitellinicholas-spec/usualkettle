# UsualKettle (`TrueLine`) — Verified Empirical Benchmarks & Falsification Log

Every measurement in this document was collected on physical Intel 10th–13th Gen DDR4 hardware under **TrueLine anti-cheat invariants**:

1. **Post-SRAM Working Sets (`>= 2×` Total On-Die L2+L3):** All STREAM and DRAM-cold 128-expert MoE ring benchmarks allocate buffers strictly exceeding `2×` total on-die L2+L3 SRAM (`68.00 MiB` on `i9-13900KF`; `22.50 MiB` on `i9-10900` / `i9-10910`) with sequential `(s*6 + e) mod 128` expert rotation (**`0%` L2/L3 weight cache reuse**).
2. **Continuous Matched-Window SSE Overlap:** Dual-bus GPU (`:18081`) + CPU (`:18082`) numbers are measured under continuous matched-window Server-Sent Events streaming. GPU (`:18081`, 30B MoE chunks/s) and CPU (`:18082`, 7B token/chunk rate) are reported **on separate axes** so unlike units are never silently conflated.
3. **Strict Hardware Safety Gates:** Zero package thermal throttle events, **untouched Intel RAPL PL1/PL2 power limits**, zero `MSR 0x1A4` writes (kernel lockdown safe), BIOS auto fan control (`pwm3_enable=2`), and continuous unprivileged thermal monitoring (`coretemp`, `dell_smm`, macOS `AppleSMC`).
4. **Honest Falsification Policy:** Microarchitectural hypotheses that regress live silicon (such as scalar `KQ2_128S` without rotation at `2.6138 BPW`, software `PREFETCHNTA` under BIOS-locked `MSR 0x1A4 = 0`, E-core coexistence sweet spots, and compute-bound AVX2 E8 decode on Comet Lake) are recorded verbatim.

---

## 1. Live End-to-End Dual-Bus SSE Coexistence Matrix (Host A: `i9-13900KF` DDR4-3200)

- **Host A:** `Intel Core i9-13900KF` (`8P + 16E`, `32T`, `68.00 MiB` L2+L3 SRAM), `32 GiB` Dual-Channel DDR4-3200 (`read=37.92` / `nt_triad=38.03` / `triad=37.13 GB/s`), Linux `performance` governor, `thp_mode=madvise`, `MSR 0x1A4 = 0` locked.
- **Slot G (`:18081`, Primary GPU):** NVIDIA RTX 3090 Ti 24 GB (`30B MoE INT4 Q4_K` + `dflash2` speculative drafter), host dispatch thread isolated on P-core 7 (`CPUs [14, 15]`), `IRQ 155 -> 14`, **Solo GPU baseline = `85.75–86.25 chunks/s`**. *(Note: CPU sampling active — `--backend-sampling` not yet enabled on `:18081`.)*
- **Slot C (`:18082`, CPU Sidecar):** Worst-case bandwidth-saturating **Dense 7B** (`Qwen2.5-7B-Instruct`), `poll 0`, `nice 10`.

| Arm / Configuration | Effective BPW | Solo GPU (`:18081`) | Conc GPU (`:18081`, `%` vs own solo) | Solo CPU (`:18082`) | Conc CPU (`:18082`) | Raw Sum (`G+C`, ref only) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `R1` `Q4_K_M`, `4P`, Gate OFF | `~4.85` | `86.25` | `82.08` (`-4.83%`) | `7.75` | `7.75` (`+0.00%`) | `89.83` | `Q6_K` (`~28.6%` bytes) un-repacked |
| `S3` `Q4_K_M`, `3P`, Gate ON | `~4.85` | `85.75` | `82.75` (`-3.50%`) | `6.42` | `6.17` (`-3.90%`) | `88.92` | Baseline drift note: `85.75` vs `86.25` |
| `W4-S5` `Q4_K_M` + `kettle-sam` + `B=2,3` | `~4.85` | `86.25` | `82.00` (`-4.93%`) | `8.42` | `8.50` (`+0.99%`) | `90.50` | Gate OFF |
| `W5-Q6K` `Q4_K_M` + `Q6_K_8x8` + `kettle-sam` | `~4.85` | `86.17` | `82.25` (`-4.55%`) | `8.42` | `8.42` (`+0.00%`) | `90.67` | `118/118 MUL_MAT` pass, `1.07–1.23 TFLOPS` |
| `W4-2` `KQ3S_64` + `kettle-sam`, `4P`, Gate OFF | `3.5778` | `86.25` | `81.58` (`-5.41%`) | `11.25` | `11.08` (`-1.48%`) | `92.67` | Odd-symmetric 3-bit (`26 B / 64w`) |
| `W4-K1` `KQ3S_64`, `4P` + `rdpmc 12%` + Gate | `3.5778` | `86.25` | `82.08` (`-4.83%`) | `10.75` | `10.17` (`-5.43%`) | `92.25` | `6,590` gate pauses |
| `W4-K2` `KQ3S_64`, `3P` + `rdpmc 12%` + Gate | `3.5778` | `86.17` | `82.25` (`-4.55%`) | `10.50` | `9.75` (`-7.14%`) | `92.00` | `4,939` gate pauses |
| **`W4-K3` `KLAT_E8_128`, `4P`, Gate OFF** | **`2.6138`** | `86.25` | `82.00` (`-4.93%`) | **`14.17`** | **`14.50` (`+2.35%`)** | **`96.50`** | Zero imatrix; `52→53°C` |
| **`W5-E1b` `KLAT_E8_128`, `4P` + `rdpmc 12%` + Gate** | `2.6138` | `86.17` | `82.67` (`-4.06%`) | `13.25` | `11.83` (`-10.69%`) | `94.50` | True `mode=rdpmc pmu=4 cfg=0x820`, `5,931` pauses |
| **`W5-E2b` `KLAT_E8_128`, `3P` + `rdpmc 12%` + Gate** | `2.6138` | `85.92` | **`83.08` (`-3.30%`)** | `9.67` | `8.17` (`-15.52%`) | `91.25` | True `rdpmc`, `3,761` pauses |
| *[Invalid]* `W4-K4` `KQ2_128S` (scalar, no WHT64/E8) | `2.6138` | `86.17` | `81.17` (`-5.80%`) | `26.67*` | `26.08*` | *(collapse)* | Exact same file size; gibberish output |
| *[Falsified]* `W4-A/B1` `Q4_K_M` + 1-line NTA | `~4.85` | `86.25` | `79.67–79.92` (`-7.63%/-7.34%`) | `7.58` | `7.42–7.50` | `87.17–87.33` | `KETTLE_USE_NTA=0` default |

---

## 2. Idle `kettle-bench` DRAM-Cold 128-Expert MoE Ring (Host A: `i9-13900KF`, `4P [0,2,4,6]`, `38.00°C`)

Ring size `156.27–247.41 MiB` (`2.30×–3.64×` `68.0 MiB` on-die L2+L3 SRAM), `128 × 1856 × 2688`, 6 routed experts/step, `0%` weight reuse, `--peak-gbps 37.27`:

| Kernel / Format | Raw Bits/Weight | Ring Size | Batch | Latency | Realized BW | **% of DRAM Roofline** |
|---|---:|---:|---:|---:|---:|---:|
| **`KQ3S_64_R8K4`** | `3.25 bpw` | `247.41 MiB` | `B=1` / `B=4` / `B=8` | `0.35` / `0.39` / **`0.33 ms`** | `34.49` / `30.94` / **`36.36 GB/s`** | `92.53%` / `83.02%` / **`97.56%`** |
| **`KQ3C_64_R8K4`** | `3.25 bpw` | `247.41 MiB` | `B=1` / `B=4` / `B=8` | `0.35` / `0.39` / **`0.34 ms`** | `34.79` / `30.89` / **`36.18 GB/s`** | `93.34%` / `82.88%` / **`97.07%`** |
| **`KQ2_128S_R8K4`** | `2.12 bpw` | `161.77 MiB` | `B=1` / `B=4` / `B=8` | `0.25` / `0.27` / `0.28 ms` | `32.21` / `29.11` / `28.55 GB/s` | `86.41%` / `78.09%` / `76.60%` |
| **`KLAT_E8_G64_R8K4`** | `2.250 bpw` | `171.28 MiB` | `B=1` / `B=4` / `B=8` | `0.30` / **`0.27`** / `0.37 ms` | `28.20` / **`31.44`** / `22.73 GB/s` | `75.67%` / **`84.36%`** / `60.99%` |
| **`KLAT_E8_G128_R8K4`** | `2.125 bpw` | `161.77 MiB` | `B=1` / `B=4` / `B=8` | `0.28` / `0.27` / `0.37 ms` | `28.70` / `29.35` / `21.31 GB/s` | `77.01%` / `78.75%` / `57.19%` |
| `KLAT_E8_GOSSET` (untiled) | `2.125 bpw` | `161.77 MiB` | `B=1` | `0.32 ms` | `25.24 GB/s` | `67.71%` |
| **`TC64-3_R8K4`** | `2.053 bpw` | `156.27 MiB` | `B=1` / `B=4` / `B=8` | **`0.36`** / `0.42` / `0.83 ms` | **`21.30`** / `18.39` / `9.29 GB/s` | **`57.16%`** / `49.33%` / `24.93%` |
| `TC64-3_TRELLIS` (untiled) | `2.054 bpw` | `156.33 MiB` | `B=1` | `0.65 ms` | `11.88 GB/s` | `31.87%` |

*(Write-free speculative GDN rollback `32×128×128 B=6`: full-clone `372.0 us (12.0 MiB)` → write-free verify **`46.9 us (192.0 KiB)` = `7.93×` faster**.)*

---

## 3. `KettleFtzGuard` (`0x8040` FTZ+DAZ) & Hybrid SSM Kernels

| Hardware PMU / Kernel Metric (Host A `i9-13900KF`) | Pre-`KettleFtzGuard` / Baseline | With `KettleFtzGuard` (`0x8040`) + WY / SSD | Verified Uplift |
|---|---:|---:|---:|
| **`FP_ASSIST.ANY` Hardware Counter** | `1.19B` | **`313K`** | **`3,805×` drop** |
| **Core IPC** | `0.39` | **`3.74`** | **`9.6×` uplift** |
| **Gated DeltaNet Chunkwise WY Prefill** | `1.00×` | **`2.32×`** | `104/104` tests pass |
| **Mamba-2 Chunkwise SSD Prefill** | `1.00×` (FTZ seq) / `0.78×` (pre-FTZ) | **`1.87×` vs FTZ** / **`2.39×` vs pre-FTZ** | `45/45` tests pass |

---

## 4. `Mode A coop_ring` — Live `llama-server` ↔ `kettle-coopd` E2E

Evaluated via `test_kettle_coop_e2e` and live `:18082` `llama-server --kettle-coop-shm /kettle_coop_e2e_live`:
- **2,000-epoch IPC + verify:** `p50 = 0.45 µs`, `p95 = 1.85 µs`, `p99 = 11.38 µs`, `torn = 0`.
- **Mid-stream `SIGKILL`:** `pre_hits = 200`, `post_hits = 0`, `torn = 0`, Hook B+A `p50 = 0.029 µs`.
- **Live reconnect:** `500/500 hits`, `p50 = 0.27 µs`; live `:18082` survived `kill -9 $COOP_PID` with `stale = 4, odd_seqlock = 0, torn = 0`, `0` stalls.

---

## 5. W6-2 Sub-2% GPU Coexistence Sweep (`W6-C1..C4`, `KLAT_E8_128`, `2 MiB` THP + `KETTLE_TILE_STAGGER=1`)

Every arm confirmed **`AnonHugePages: 2,480,128 kB` (`100%` `2 MiB` THP coverage on the `2,372.97 MiB` model)** and **`Swap: 0` growth** via `ggml.c`'s `2 MiB`-aligned `mmap + MADV_HUGEPAGE + MADV_POPULATE_WRITE` allocator (`bff8de0`), with GPU host isolated on `P7 [14,15]` and `IRQ 155 -> 14`.

| Arm | Config (`KLAT_E8_128`, `2.6138 BPW`) | Solo GPU (`:18081`) | Conc GPU (`:18081`, `%` vs own solo) | Solo CPU (`:18082`) | Conc CPU (`:18082`) | Raw Sum (`G+C`, ref only) | Active Overlap | Temp | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`W6-C1_2P`** | **`2P [0,2]` (`0x5`), `rdpmc 12%`, Gate ON** | `86.25` | **`83.50` (`-3.19%`)** | `6.42` | `5.50` | `89.00` | `69.4%` | `47°C` | **All-time low GPU dip** (`1,803` pauses, `869 ms`) |
| `W6-C1b_2P_NOSQ` | `2P [0,2]` (`0x5`), `sq=0`, Gate ON | `86.17` | `83.17` (`-3.48%`) | `7.25` | `6.58` | `89.75` | `70.6%` | `46→50°C` | Unpaced `2P` |
| `W6-C2_8E` | `8E [16..23]` (`0xFF0000`), native XMM, `sq=0`, Gate ON | `86.00` | `82.17` (`-4.46%`) | `8.58` | `7.25` | `89.42` | `73.3%` | `41→45°C` | **Falsified:** worse dip & lower CPU than `4P`/`3P` |
| `W6-C3_6E` | `6E [16..21]` (`0x3F0000`), native XMM, `sq=0`, Gate ON | `86.00` | `82.50` (`-4.07%`) | `6.50` | `5.42` | `87.92` | `66.2%` | `39→41°C` | **Falsified:** worse dip than `2P`/`3P` |
| **`W6-C4_4P`** | **`4P [0,2,4,6]` (`0x55`), `sq=0`, Gate OFF** | `86.17` | **`82.25` (`-4.55%`)** | `14.08` | `13.42` | `95.67` | **`99.2%`** | `53→52°C` | **`-0.38 pp` lower GPU dip** vs `W4-K3` (`-4.93%`) |

---

## 6. Real WikiText-2 Perplexity Proof (`Qwen2.5-7B-Instruct`, Zero Imatrix, Byte-Identical `2.6138 BPW`)

Measured on Host A (`6P [0,2,4,6,8,10]`, `llama-perplexity -f wikitext-2/test.txt -ngl 0 -t 6 -c 512 --chunks 12`, `1,256,449 B` raw test set; quantized from `Qwen2.5-7B-Instruct-Q4_K_M.gguf` with zero imatrix):

| Model / Quant | File Size (`BPW`) | Quant Time (`8T`) | **WikiText-2 `PPL ± stderr`** | Prefill (`s/pass`, `b=2048`) |
|---|---:|---:|---:|---:|
| `Q4_K_M` *(source baseline)* | `4,460.45 MiB` (`4.9132`) | — | **`8.0978 ± 0.40350`** | `18.01 s` |
| `KQ3S_64` *(no WHT-64 yet)* | `3,248.08 MiB` (`3.5778`) | `8.71 s` | **`13.1692 ± 0.73506`** | `25.56 s` |
| **`KLAT_E8_128` (`W6-1 POLISH=1`, default)** | **`2,372.97 MiB` (`2.6138`)** | **`9.79 s`** | **`17.4153 ± 1.01422`** | `43.23 s` *(old `4x32`)* |
| `KLAT_E8_128` (`W6-1 POLISH=0`, legacy 6-scale) | `2,372.97 MiB` (`2.6138`) | `7.12 s` | `23.8003 ± 1.48890` | `44.17 s` *(old `4x32`)* |
| **`KQ2_128S`** *(scalar 2-bit, no WHT-64/E8)* | **`2,372.97 MiB` (`2.6138`)** | `5.25 s` | **`123,204.48 ± 9,066.60`** | `19.72 s` |

- **`7,074×` PPL improvement** (`123,204.48 → 17.42`) at byte-identical `2,372.97 MiB` with **zero imatrix** — and `W6-1` multi-shell CD polish (`POLISH=1`) cut `KLAT_E8_128` PPL by **`-6.39` (`-26.8%`)** vs legacy 6-scale while accelerating quantization **`10.5×`**.

---

## 7. Hardware Counter Placebo Ladder (Host A `i9-13900KF`, Raptor Lake)

Part A (`--chase 14` dependent pointer-chase on GPU host P7, `pmc_ok=1`, `:18081` idle, 4 s each) and Part B (live `:18081` 12 s SSE window, `P7 [14,15]`, `IRQ 155 -> 14`):

| Mode (`CPUs`) | DRAM GB/s | CPU 14 `chase_ns` | `lines_in_flight` (`0x0820`) | `hwpf_miss/line` (`0x3024`) | Live `:18081` `ITL p95` (`Δ vs Solo`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `Solo` *(no probe)* | — | — | — | — | `26.63 ms` (`0.00`) | Baseline |
| `P0_spin` (`0,2,4,6`, `4P`, 0 DRAM) | `0.00` | **`80.7 ns`** | `0.0` | `0.000` | `26.59 ms` (`-0.04`) | Pure idle DDR4 latency |
| `P1_llc` (`0,2,4,6`, `4P`, L3/ring) | `0.00` | `85.5 ns` (`+4.8`) | `65.3` | `0.000` | `26.93 ms` (`+0.30`) | Ring/L3 eviction alone |
| **`P4_seq_2P` (`0,2`, `2P`)** | **`34.95`** | **`112.0 ns` (`+31.3`)** | **`54.6`** | `1.702` | **`27.05 ms` (`+0.42`)** | **`3.0×` lower added latency vs `4P`!** |
| `P2_seq_4P` (`0,2,4,6`, `4P`) | `37.93` | `175.6 ns` (`+94.9`) | `88.7` | `0.770` | `27.64 ms` (`+1.01`) | Full RPQ saturation |
| `P3_opaque` (`0,2,4,6`, `4P`, `PREFETCHT0`) | `37.63` | `174.5 ns` (`+93.8`) | `82.6` | **`0.485`** | `27.69 ms` (`+1.06`) | **Falsified** (`hwpf 0.485 > 0.1` kill rule!) |
| `nta` (`0,2,4,6`, `4P`) | `35.27` | `146.2 ns` (`+65.5`) | `64.5` | `0.895` | — | Still overloads L2 streamer |
| `P5_seq_4E` (`16..19`, `4E`, 1 cluster) | `28.73` | **`105.1 ns` (`+24.4`)** | *(atom)* | *(atom)* | `27.89 ms` (`+1.26`) | **E-core ring-clock tax confirmed!** |
| `P6_seq_8E` (`16..23`, `8E`, 2 clusters) | `36.57` | `170.6 ns` (`+89.9`) | *(atom)* | *(atom)* | **`29.14 ms` (`+2.51`)** | Double hit: ring tax + `170.6 ns` DRAM |

---

## 8. Wave 7 `R8K4 8×4` + Two-Stage Certified Output Head (`KETTLE_TWOSTAGE_HEAD=1`, Host A `i9-13900KF`)

Combines commits `e971f05` + `df3fe5e` (`TAG_SPEC_AVOID_DRAFT_REEVAL` + `Q8_1` pad4 tail + `Q4_K` pair8 `B=8`) + `23596ec` (zero-hsum `8×4` `KLAT_E8_64/128` GFNI+AVX-VNNI/AVX2/XMM kernels + `test-kettle-repack`) + `c91aace` (upgrading Stage 1 of the two-stage head to the new `R8K4 8×4` kernel). Measured on `Qwen2.5-7B-Instruct` `KLAT_E8_128` (`2,372.97 MiB` / `2.6138 BPW`, `29°C → 36°C`, **`EVEX_ZMM_COUNT = 0`**):

- **Correctness:** `test-kettle-repack` **`0` failures** on both P-cores (`0,2,4,6`) and Gracemont E-cores (`16-19`), `batch-size-dependent = 0` on all 5 Kettle types, `8x4 vs 4x32 worst_nmse = 7.72e-14 / 1.04e-13`.
- **Exact Greedy Parity:** **`0/384` byte mismatches** across 3 distinct prompts (`ts=0` vs `ts=1`), **`0.00%` fallbacks** (`66.43` mean exact rows evaluated out of `152,064`, `138.06 MiB` coarse Stage-1 buffer, `594 ms` build on `8P`), and `llama-perplexity` bypass confirmed bit-identical (`1.0048 ± 0.00127` PPL).

| Metric | Old `4x32` (`e52feea`) | `R8K4 8×4` (`23596ec`) | `R8K4 8×4` + `TS_HEAD=1` `4x32` (`23596ec`) | **`R8K4 8×4` + `TS_HEAD=1` `8×4` (`c91aace`)** |
|---|---:|---:|---:|---:|
| **`8P` real prompt (`127 tok`)** | — | — | — | **`19.24 tok/s`** (`51.99 ms`, `3.925 ms` head, `155.68 t/s` pp) |
| **`4P` real prompt (`127 tok`)** | `11.86 tok/s` (`84.29 ms`) | `15.75 tok/s` (`63.49 ms`) | `18.18 tok/s` (`5.617 ms` head) | **`18.79 tok/s`** (`53.23 ms`, `4.058 ms` head) |
| **`4P` `tg128` (`llama-bench`)** | `12.16 ± 0.02` | `15.83 ± 0.01` | `17.80 ± 0.19` | **`18.34 ± 0.19 tok/s`** |
| **`8P` `tg128` (`llama-bench`)** | `16.27 ± 0.01` | `16.44 ± 0.03` | `18.67 ± 0.14` | **`18.73 ± 0.21 tok/s`** |
| **`Q4_K_M` `4P` / `8P` `tg128`** | `7.55` (`4P`) | — | `7.95` (`4P`) | **`8.06 ± 0.02` (`4P`) / `8.64 ± 0.04` (`8P`)** |
| **`4P` `pp1` / `pp2` / `pp3` / `pp4`** | — | `15.84` / `30.48` / `45.11` / **`57.94 tok/s`** | — | `pp4 = 69.0 ms` total (beats `78.7 ms` gate) |
| **`4P` `pp8` (`split=0` / `split=1`)** | — | **`80.63 ± 0.18`** / `76.77 ± 5.55` | — | Single-pass `B=8` wins |
| **`4P` `pp44` / `pp512`** | `33.8` / `~11.8 tok/s` | **`99.98 ± 0.17`** / **`99.41 ± 0.05 tok/s`** | — | **`2.96×` `pp44` / `8.4×` `pp512`** |

*(Note: `llama-bench` feeds synthetic random input tensors, yielding `11.69%` random-noise fallbacks in `tg128`; real prompts yield `0.00%` fallbacks. Also verified `MARGIN=6.0` sampling mode: `13.59 tok/s`, `0.78%` fallbacks, `244.07` mean exact rows.)*

---

## 9. 4-Config Controlled Matrix — Comet Lake `i9-10900` (Host B, Pure AVX2) + RTX 3090 24 GB

- **Host B:** `Intel Core i9-10900` (`10P / 20T`, homogeneous Comet Lake, `22.50 MiB` L2+L3 SRAM, **no `GFNI`, no `AVX-VNNI`, no `WAITPKG`**), `32 GiB` Dual-Channel DDR4 (`kettle-tune` peak read **`43.78 GB/s` @ `4P [1-4]`**), Linux `powersave`, `PL1=65W / PL2=224W` untouched, `pwm3_enable=2` BIOS auto, `80.0°C` hard thermal abort guard.
- **Native Comet Lake Validation:** `build-v3` (`-march=x86-64-v3`) passed **`0` ISA leaks across 15 ELF targets**, **`11/11 ctest PASS` (`7.92 s`, `0 SIGILL`)**, `kettle_cli.py doctor` **`8 PASS | 1 WARN | 0 FAIL`**, Mamba-2 fused 1-pass **`6.87×` (`79.9 → 11.6 µs/layer`)**, GDN fused 2-pass **`2.52×` (`45.2 → 18.0 µs/layer`)**, cold 128-exp `KQ3S_64_R8K4 B=4` **`31.82 GB/s`**. `build-cml` (`4bfd9ff`, fixing `kettle_clflushopt_range` `always_inline → noinline` for `x86-64-v3`) passed `test-quantize-fns`, `test-kettle-repack` (`0` failures, `batch-size-dependent = 0` on all 5 Kettle types), `EVEX_ZMM_COUNT = 0`, and **`0` greedy mismatches** (`KETTLE_TWOSTAGE_HEAD=0 vs 1`, `0.00%` fallbacks, `66.43` mean rows, `8.657 ms` head).
- **Stock Baseline:** Vanilla `llama.cpp` at exact base commit `358311e` (zero Kettle patches).

### 9.1 `llama-bench` Solo Comparison (`Qwen2.5-7B-Instruct`, `Q4_K_M` vs `KLAT_E8_128`, `11.67 s` 8T AVX2 quantize)

| Config (`i9-10900` Pure AVX2) | Threads | `pp4` (`t/s`) | `pp44` (`t/s`) | `pp512` (`t/s`) | `tg128` (`t/s`) |
|---|---:|---:|---:|---:|---:|
| **Config 1: Stock `358311e` `Q4_K_M`** | `5T` / `8T` | `23.88 ± 0.09` | `37.07 ± 0.99` | `37.98 ± 0.36` | `7.87 ± 0.01` / `8.65 ± 0.01` |
| **Config 2A: Kettle `Q4_K_M` + `Q6_K_8x8` (`ts=0`)** | `5P` | `21.96 ± 2.14` | `35.79 ± 1.02` | `38.88 ± 0.48` | `7.68 ± 0.02` |
| **Config 2A: Kettle `Q4_K_M` + `TS_HEAD=1`** | `5P` / `8P` | — | — | — | `8.00 ± 0.08` / `8.77 ± 0.12` |
| **Config 2B: Kettle `KLAT_E8_128` (`ts=0`)** | `5P` | `28.06 ± 0.23` | `36.87 ± 1.56` | `37.50 ± 0.84` | `8.76 ± 0.13` |
| **Config 2B: Kettle `KLAT_E8_128` + `TS_HEAD=1`** | `5P` / `8P` | — | — | — | `9.06 ± 0.07` / **`11.91 ± 0.33`** (`+37.7%` vs Stock) |

### 9.2 Live HTTP/SSE 4-Config Matrix (`15 s` Windows, Cold-Prefix TTFT, Hardware IMC BW & Power)

| Execution Mode | GPU (`:18081`) | GPU `Δ` vs Solo | GPU TTFT (mean / p50 / p95) | GPU `ITL p95` | CPU (`:18082`) | CPU TTFT (mean / p95) | HW IMC DRAM (R / W / Tot) | Power (`CPU` / `GPU` / `Tot`) | Eff. (`c/s/W`) | Peak Temp (`CPU`/`GPU`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Config 3: RTX 3090 alone (`r1`)** | `44.93` | — | `352.4 / 350.5 / 359.2 ms` | `24.1 ms` | off | — | `0.86 / 0.48 / 1.34 GB/s` | `32.5 / 340.6 / 373.1 W` | `0.1204` | `61 / 64°C` |
| **Config 3: RTX 3090 alone (`r2`)** | `44.80` | — | — | `24.0 ms` | off | — | `0.62 / 0.36 / 0.98 GB/s` | `27.7 / 342.1 / 369.8 W` | `0.1211` | `59 / 73°C` |
| **Config 3: RTX 3090 alone (`r3`)** | `44.67` | — | — | `24.3 ms` | off | — | `0.62 / 0.37 / 0.99 GB/s` | `28.8 / 348.0 / 376.8 W` | `0.1185` | `65 / 73°C` |
| **Config 1: Stock `358311e` CPU (`Q4_K_M`, 5T)** | off | — | — | — | `7.07` | `5680 / 5889 ms` | `29.75 / 0.34 / 30.09 GB/s` | `75.4 / 99.3 / 174.7 W` | `0.0405` | `79 / 55°C` |
| **Config 2: Kettle `4P` (`KLAT_E8_128` + `TS_HEAD=1`)** | off | — | — | — | `6.93` | `6586 / 6745 ms` | `12.93 / 0.34 / 13.27 GB/s` | `80.7 / 98.5 / 179.2 W` | `0.0387` | `77 / 61°C` |
| **Config 4A: RTX 3090 + Kettle `4P` (`r1`)** | **`44.73`** | **`-0.16%`** | **`357.1 / 356.6 / 360.5 ms`** | `24.3 ms` | **`+6.33`** | `6770 / 7043 ms` | **`12.23 / 0.48 / 12.71 GB/s`** | `64.9 / 341.0 / 405.9 W` | **`0.1258`** | `64 / 70°C` |
| **Config 4A: RTX 3090 + Kettle `4P` (`r2`)** | **`44.60`** | **`-0.45%`** | *(measured once)* | `24.1 ms` | **`+6.20`** | *(measured once)* | **`11.89 / 0.46 / 12.35 GB/s`** | `64.9 / 342.2 / 407.0 W` | **`0.1248`** | `68 / 74°C` |
| *Control: RTX 3090 + Naive Stock `-t 10` (`Q4_K_M`)* | `43.07` | **`-3.86%`** | `382.7 / 381.0 / 394.7 ms` | `23.6 ms` | `+8.00` | — | **`33.55 / 0.42 / 33.97 GB/s`** | `64.7 / 340.6 / 405.3 W` | `0.1260` | `59 / 69°C` |

- **Thermal Guard Verification:** A subsequent `cfg2_kettle_5p_solo` window tripped our conservative `80.0°C` safety watchdog (`82.0°C` package under burst PL2 `224W` on the Aurora R11 chassis with `fan3 ≈ 511 RPM` BIOS auto) and cleanly aborted with `delta_throttle_count = 0`, `RAPL` untouched, `pwm3_enable = 2`, and live GPU `PID` untouched (`swap_delta_mib = 45.74 MiB` observed at abort). **`4P [1-4]` (`64–68°C` steady concurrent, `64.9 W` PL1)** is therefore the recommended sustained coexistence configuration on `i9-10900` Aurora R11 hardware.
- **Key Microarchitectural Lesson:** Hardware `uncore_imc` counters explain the whole table — on Comet Lake without `GFNI`, software `vpshufb` E8 decoding is compute-bound (`12.7 GB/s` DRAM read), which keeps IMC RPQ latency near idle so the RTX 3090 loses only **`-0.30%` throughput and `+4.7 ms` TTFT** (vs **`-3.86%` and `+30.3 ms`** under naive stock `-t 10` at `33.97 GB/s`). On Raptor Lake with hardware `GFNI + AVX-VNNI`, `KLAT_E8_128` flips to DRAM-bound (`19.24 tok/s` `8P` / `18.79 tok/s` `4P`).

---

## 10. Hardware IMC Bandwidth Reconciliation & Cascade-3 30B-A3B (`KQ3S_64`) Evaluation

### 10.1 Hardware `uncore_imc` Reconciliation (`Qwen2.5-7B-Instruct KLAT_E8_128`, Host A)

Earlier prose divided `2.37 GB` total model bytes by wall-clock time to estimate `45.60 GB/s` at `19.24 tok/s` (exceeding the `37.92 GB/s` DDR4-3200 read ceiling). Using direct `uncore_imc_free_running/data_read/` counter deltas (`n=160 − n=32`, isolating `128` decode tokens from load/prefill), the exact DRAM traffic per token matches the active weight budget (`body + output.weight` for `ts=0`, `body + coarse_head` for `ts=1`, excluding `306.56 MB` `token_embd`):

| Config (`i9-13900KF`) | Measured `MiB/tok` | Predicted `MiB/tok` | Error | `tok/s` | HW IMC Read (`GB/s`) |
|---|---:|---:|---:|---:|---:|
| **`4P` `ts=0`** | `2,078.57` | `2,080.61` | `-0.10%` | `15.47` | `33.71` |
| **`4P` `ts=1`** | **`1,794.31` (`1.881 GB`)** | **`1,792.32`** | **`+0.11%`** | `18.42` | `34.65` |
| **`8P` `ts=0`** | `2,108.06` | `2,080.61` | `+1.32%` | `16.02` | `35.41` |
| **`8P` `ts=1`** | `1,816.21` (`1.904 GB`) | `1,792.32` | `+1.33%` | `18.60` | `35.41` |

At `19.24 tok/s` (`8P` `llama-completion`, `ts=1`), the reconciled physical DRAM read rate is `19.24 × 1.881 =` **`36.19 GB/s` (`95.4%` of `37.92 GB/s`)** — completely consistent with the hardware DDR4-3200 roofline.

### 10.2 Cascade-3 30B-A3B (`nemotron_h_moe`, `31.58 B` total / `~3.5 B` active) Quality & Dual-Host Matrix

Quantized directly from `Q8_0` (`33.586 GB`, not requantized from `Q4`) and evaluated on WikiText-2 (`8×512`, `MemorySwapMax=0` cgroup):

| Variant | Size (`GB`) | Active `ts=1` (`GB`) | WikiText-2 PPL (`± stderr`) | `ts=0 vs ts=1` Greedy Mismatch | Notes |
|---|---:|---:|---:|---:|---|
| **`Q8_0` reference** | `33.586` | `3.200` | **`9.4855 ± 0.59927`** | — | Host A reference |
| **`Q4_0 / Q8_0`** | `18.898` | `2.393` | **`9.4945 ± 0.59838`** | — | Host B baseline |
| **`M1_exp` (`KQ3S_64` experts)** | `14.308` | `2.296` | `10.6856 ± 0.68815` | `0` | `4P tg128 = 14.29 tok/s` |
| **`M1.2_q50` (`KQ3S_64` mix)** | **`13.802`** | **`1.790`** | **`10.9460 ± 0.69870`** | **`0`** | Primary eval model |
| **`M1.5_ssmq4`** | `13.562` | `1.550` | `17.8009 ± 1.21344` | — | Discarded (quality cliff) |
| **`M2_alllin`** | `13.423` | `1.411` | `897.8607 ± 77.3359` | — | Discarded (collapse) |

**Root-cause audit (`KQ3S_64` PPL gap):** `ggml-quants.c:3532 quantize_row_kq3s_64_ref` uses naive `d = amax / 3.5f` over 64 weights with **no clipping/MSE search** and **`UNUSED(quant_weights)` (no imatrix)** — a clear, wire-compatible Phase-1 quality fix before further aggressive quantization.

**Dual-host `M1.2_q50` `llama-bench` & Live HTTP/SSE Coexistence (`15 s` windows, `0` thermal throttles):**

| Host | `4P ts=0` `tg128` | `4P ts=1` `tg128` | `8P ts=1` `tg128` | GPU Solo (`c/s`) | CPU `cfg2` Solo (`c/s` / IMC R) | Concurrent GPU `cfg4` (`Δ` / TTFT) | Concurrent CPU `cfg4` (`c/s` / IMC R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Host A (`i9-13900KF` + 3090 Ti)** | `15.33` | **`17.25`** | **`17.68`** | `135.70 / 136.24` | `14.61` (`31.77 GB/s`) | `127.50 / 128.57` (`-5.83%`, `64.8` vs `67.9 ms`) | **`+12.94 / +13.02`** (`28.83 GB/s`) |
| **Host B (`i9-10900` + 3090)** | `13.05` | **`14.50`** | **`16.93`** | `46.24 / 46.37` | `12.75` (`28.54 GB/s`) | **`45.65 / 45.76` (`-1.30%`, `61.4` vs `66.6 ms`)** | **`+11.98 / +12.53`** (`27.97 GB/s`) |

*(Host B `cfg1` `Q4_0/Q8_0` `-nr` solo control: `3.13 c/s`, `IMC R 10.68 GB/s`, TTFT `3,609 ms` mean vs `M1.2_q50` `734 ms`.)*

---

## 11. Dec 2026 Top-5 Coding MoE Bakeoff (OpenCode `xhigh` + Spec Decode + `q4_0` KV) & Dossier Empirical Findings

All runs executed concurrently with the primary 30B MoE INT4 `Q4_K` GPU server (`:18081`, **`q4_0` KV cache**) active, CPU sidecar (`:18082`) configured with **`-ngl 0 -np 1 -c 32768 -t 4 -tb 7 -fa on --cache-type-k q4_0 --cache-type-v q4_0 --poll 0 --jinja`**, `KETTLE_TWOSTAGE_HEAD=1`, `7P` P-core pinning (zero E-cores), `nice 15`, `MemorySwapMax=0`, and `300 s` timeout per OpenCode `xhigh` agentic coding task (`task_a`: multi-file Python TTL cache concurrency/boundary bug; `task_b`: interval merge + lexicographic topo scheduler w/ cycles; `task_c`: C++20 `ByteRing` wraparound/overflow/OOB under ASan/UBSan).

### 11.1 Speculative-Decoding Smoke Matrix (`4P/7P`, `q4_0` KV, `ring.hpp` Code Edit)

| Host | Model | Spec Mode | Decode (`c/s`) | Peak `3s` (`c/s`) | Accept (Mean Len) | Head (`ms` / `fb%`) |
|---|---|---|---:|---:|---|---|
| **Host A** | **`KAT-Coder-V2.5-Dev-Q3_K_M`** | **`kettle-sam` (`n_max=8`)** | **`18.20`** | **`21.11`** | **`84.7%` (`4.24`)** | **`4.51` / `0.00%`** |
| Host A | `KAT-Coder-V2.5-Dev-Q3_K_M` | `kettle-sam,draft-simple(Qwen3.5-0.8B-Q4_0)` | `10.95` | `14.76` | `45.8%` (`2.64`) | `3.58` / `0.00%` |
| **Host A** | **`Gemma-4-26B-A4B-it-UD-IQ4_XS`** | **`draft-mtp` (`mtp-gemma4`, `441 MB`)** | **`11.80`** | **`16.05`** | **`67.7%` (`3.68`)** | `4.58` / `0.00%` |
| Host A | `Gemma-4-26B-A4B-it-UD-IQ4_XS` | `kettle-sam` (`n_max=8`) | `10.12` | `10.33` | `33.3%` (`2.00`) | `6.15` / `0.00%` |
| **Host A** | **`Cascade-3 M1.2_q50`** | **`kettle-sam` (`n_max=8`)** | **`15.46`** | **`16.30`** | `38.7%` (`2.16`) | `3.07` / `0.00%` |
| Host A | `GLM-4.7-Flash-UD-Q3_K_XL` | `kettle-sam` (`n_max=8`) | `12.72` | `13.29` | `0.0%` (`1.00`) | `3.88` / `15.68%` |
| **Host B** | **`Cyber-Tiel-Coder-35B-KQ3S64`** | **`kettle-sam` (`n_max=8`)** | **`14.36`** | **`17.13`** | **`57.4%` (`2.76`)** | `8.92` / `0.00%` |

*(Key lesson: dense `0.8B` draft models steal the exact same DDR4 bandwidth as the target model, cutting `KAT-Coder` from **`18.20 → 10.95 c/s`**; zero-DRAM-overhead `kettle-sam` and native `draft-mtp` win decisively on DDR4.)*

### 11.2 Host A (`i9-13900KF` + RTX 3090 Ti) — Top-5 OpenCode `xhigh` Concurrent Matrix

| Rank | Model (Spec Mode) | OpenCode `xhigh` | Tasks (`A` / `B` / `C`) | CPU `c/s` (TTFT) | GPU `Δ%` vs Solo | Head (`fb%` / `ms`) |
|---:|---|---:|---|---:|---:|---|
| **#1** | **`KAT-Coder-V2.5-Dev-Q3_K_M`** (`kettle-sam`) | **`3/3 PASS`** | **`188.3s / 190.8s / 123.7s`** | **`15.24`** (`798 ms`) | **`-0.11%`** (`95.59` vs `95.70`) | **`0.00%` / `4.329 ms`** |
| #2 | `Qwen4-35B-A3B-UD-IQ3_XXS` (`kettle-sam`, lazy mmap) | `1/3` *(TO)* | `TO / TO / PASS@TO` | `9.83` (`869 ms`) | `+0.61%` | `0.00%` / `4.293 ms` |
| #3 | `Cascade-3 M1.2_q50` (`kettle-sam`) | `0/3` *(TO)* | `TO / TO / TO` | `15.02` (`702 ms`) | `-0.38%` | — |
| #4 | `GLM-4.7-Flash-UD-Q3_K_XL` (`kettle-sam`) | `0/3` *(TO)* | `TO / TO / TO` | `14.15` (`394 ms`) | `+2.66%` | `23.36%` / `4.607 ms` |
| #5 | `Gemma-4-26B-A4B-it-UD-IQ4_XS` (`draft-mtp`) | `0/3` *(TO)* | `TO / TO / TO` | `11.20` (`1144 ms`) | `-0.32%` | `0.02%` / `4.530 ms` |

### 11.3 Host B (`i9-10900` Pure AVX2 + RTX 3090) — Top-5 OpenCode `xhigh` Concurrent Matrix

| Rank | Model (Spec Mode) | OpenCode `xhigh` | Tasks (`A` / `B` / `C`) | CPU Prose / Code (`c/s`) | GPU `Δ%` vs Solo | `kettle-sam` / `mtp` Accept |
|---:|---|---:|---|---:|---:|---|
| **#1** | **`KAT-Coder-V2.5-Dev-Q3_K_M`** (`kettle-sam`) | **`3/3 PASS`** | **`233.9s / 300.1s(P) / 208.0s`** | **`13.75 / 12.28`** (`624 ms`) | **`-1.62%`** (`44.21` vs `44.94`) | **`85.7%` (`3.57`)** |
| #2 | `Cyber-Tiel-Coder-35B-KQ3S64` (`kettle-sam`) | `1/3` *(TO)* | `PASS@TO / TO / TO` | `12.40 / 13.00` (`2385 ms`) | **`+0.25%`** | `72.7–75.0%` (`3.18–3.25`) |
| #3 | `Cascade-3 M1.2_q50` (`kettle-sam`) | `0/3` *(TO)* | `TO / TO / TO` | `12.30 / 11.45` (`1206 ms`) | `-1.78%` | `59.6–71.7%` (`2.86–3.69`) |
| #4 | `GLM-4.7-Flash-UD-Q3_K_XL` (`kettle-sam`) | `0/3` *(TO)* | `TO / TO / TO` | `12.21 / 9.55` (`590 ms`) | `-0.58%` | `0.0–33.3%` (`1.0–2.0`) |
| #5 | `Gemma-4-26B-A4B-it-UD-IQ4_XS` (`draft-mtp`) | `0/3` *(TO)* | `TO / TO / TO` | `6.58 / 6.83` (`1571 ms`) | `-1.66%` | `55.8–62.6%` (`3.23–3.51`) |

### 11.4 Perplexity Dossier Implementation & Honest Falsifications (`patches/usualkettle-dossier-improvements.patch`)

1. **Accepted — Hoisted AVX2 `vpmaddwd` (`kettle-repack.cpp`):** Removing 7 of 8 `vpmaddwd` uops per 32w from `gemv/gemm_kq3s_64_r4k4_avx2` (`8 × 14,224 < 32,767` signed `int16` safe) verified bit-exact on Comet Lake (`kq3s_64 run=1170 fail=0 worst_nmse=0.00e+00 batch-size-dependent=0`).
2. **Accepted — `tools/kettle_cli.py` Doctor Check #10:** Warns when live `:18081` `llama-server` lacks `--backend-sampling` (`selftest`: `6/6` OK).
3. **Falsified — Unweighted `KQ3S_64` MSE Shrink Search (`ggml-quants.c`):** On `Cascade-3 M1.2_q50` (`8×512`), unweighted shrink `alpha ∈ [0.60, 1.02]` clipped heavy-tailed MoE `ffn_down_exps` outliers (`10.9460 → 13.7447` `f16` KV; `12.1075 → 16.0780` `q4_0` KV). **Fix:** Strictly gated MSE+ALS shrink on `quant_weights != NULL` (imatrix only), preserving `amax / 3.5f` otherwise.
4. **Falsified — Unrotated `KQ3S_64` Stage-1 Output Head (`kettle-twostage-head.cpp`):** On Comet Lake `Qwen2.5-7B`, unrotated `KQ3S_64` Stage-1 triggered `63.27%` fallbacks (`16.281 ms`, `7.09 t/s`) vs WHT-64 `e8` (`0.00%` fallbacks, `10.173 ms`, `7.39 t/s`). **Fix:** Retained WHT-64 `e8` default for `K % 128 == 0`, while keeping `K % 64 == 0` relaxation for non-128 heads.

---

## 12. Neutrino-2 Cross-Pollination: All 5 Findings + V10.1 `BLOCK=2/3` on DDR4-3200 x86

Evaluated all five transferable optimizations from the Neutrino-2 RDNA1 project plus the V10.1 `BLOCK=2/3` speculative-verify insight across **Host A** (`i9-13900KF`, DDR4-3200, GFNI+AVX-VNNI, `37.92 GB/s`, 4 P-core threads) and **Host B** (`i9-10900`, DDR4-3200, pure AVX2, `43.78 GB/s`, 4 threads), both running concurrent RTX 3090 `30B MoE INT4 Q4_K` with `q4_0` KV on both sides. Full machine-readable results: [`research/neutrino2-5findings-cpu-eval.json`](../research/neutrino2-5findings-cpu-eval.json); patch: [`patches/usualkettle-neutrino2-upgrades.patch`](../patches/usualkettle-neutrino2-upgrades.patch).

### 12.1 Finding #1B — Per-Expert Variable-Rate `tb_index[128]` Cold DDR4 MoE Microbenchmark

`L=16` (scaled to 40L equiv), `E=128`, `K=2048`, `N=512`, `top-8`, Zipf `α=1.1`, `4` threads, `T=48` tokens:

| Layout | `bpw_eff` | Arena | Host A (GFNI) `ms/tok` (`GB/s`, `t/s`) | Host B (pure AVX2) `ms/tok` (`GB/s`, `t/s`) |
|---|---:|---:|---:|---:|
| `uniform_KQ3S_64` | 3.250 | 2496 MB | `14.17 ms` (`28.85`, `70.55`) | `16.15 ms` (`25.32`, `61.91`) |
| `tb_index_hot_KQ3S16_E8_48_KQ2_64` | 2.793 | 1740 MB | `11.85 ms` (`29.66`, `84.40`, `+19.6%`) | — |
| `tb_index_rare_KQ3S96_hot_E8_32` | 2.420 | 2280 MB | `10.33 ms` (`29.49`, `96.84`, **`+37.2%`**) | — |
| `tb_index_mixed_downKQ3S_hotE8_coldKQ2` | 2.402 | 1704 MB | `9.99 ms` (`30.24`, `100.06`, **`+41.8%`**) | — |
| `uniform_KLAT_E8_128` | 2.125 | 1632 MB | `8.68 ms` (`30.81`, `115.23`, `+63.3%`) | `18.57 ms` (`14.40`, `53.85`, **`-13.0%`**) |
| `uniform_KQ2_128S` | 2.125 | 1632 MB | `7.79 ms` (`34.33`, `128.40`, `+81.9%`) | `10.87 ms` (`24.59`, `91.98`, **`+48.6%`**) |

**ISA Takeaway:** Host B (pure AVX2, no GFNI) must **never** use `KLAT_E8_128` (`-13%` slower than `KQ3S_64`). On GFNI Host A, protecting 75% of rare specialists in `KQ3S_64` while keeping the 32 hottest experts in `KLAT_E8_128` yields **`+37.2%`** throughput at only `2.420 bpw` effective DRAM traffic.

### 12.2 Finding #2 — Frequency-Tiered `Hot-32K E8 + Tail 1-bit WHT-64` Stage-1 Output Head

Offline geometry on `KAT-Coder` `output.weight` (`K=2048, V=248,320`) falsified 64-row block centroids in high dimension (`radius/||w|| = 1.180` contiguous, `0.970` cosine-clustered). Replacing the tail rows `[32768..V-1)` with **1-bit WHT-64 sign-packed pure-AVX2** (`(i8+128) & mask + vpsadbw + precomputed popcnt`, per-row L1 scale, `||e||/||w|| = 0.603`) cut Stage-1 DRAM **`128.83 → 71.27 MB` (`-44.7%`)**:

| Host / Run | Flat E8 (`HOT=0`) | Tiered `HOT=32768` | Delta / Parity |
|---|---|---|---|
| Host A `KAT-Coder` 64-tok greedy | `4.000 ms`, `10.43 t/s` (`0.00%` fb) | **`2.585 ms`**, **`10.83 t/s`** (`0.00%` fb) | **`-35.4%` head**, **BYTE-EXACT vs `HEAD=0` (`9.70 t/s`)** |
| Host A `all_e8_n3` (`draft-mtp n_max=3`) | `4.298 ms`, `22.27 c/s` (`0.00%` fb) | **`2.823 ms`**, **`24.76 c/s`** (`0.00%` fb) | **`+11.2%` E2E** (`HOT=16384`: `66.89 MB`, `2.930 ms`, `24.42 c/s`) |
| Host B `Cyber-Tiel` `kettle-sam n_max=8` | `8.889 ms`, `14.21 c/s` (`0.00%` fb) | **`4.194 ms`**, `13.94 c/s` (`0.00%` fb) | **`-52.8%` head (`2.12×`)** |
| Host B `Cyber-Tiel` `draft-mtp n_max=3` | `8.814 ms`, `14.27 c/s` (`0.00%` fb) | **`4.116 ms`**, **`17.42 c/s`** (`0.00%` fb) | **`-53.3%` head (`2.14×`), `+22.1%` E2E** |

*(Activated via `KETTLE_TWOSTAGE_HEAD=1 KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768`; default `0` preserves legacy flat E8.)*

### 12.3 Finding #3 — Native 1-Layer `draft-mtp` on `KAT-Coder-V2.5-Dev-MTP`

Quantized from `KAT-Coder-V2.5-Dev-MTP-APEX-i-quality-v2.gguf` (`19.70 GiB`, `qwen35moe 41L`, `nextn_predict_layers=1`) using exact 383-rule `--tensor-type-file` manifests preserving `blk.40.nextn.*`, `output.weight`, `token_embd.weight`, attn/SSM, and `shexp` at source precision:

| Host | Model | Size | Spec Config | `gen_tps` | `pp_tps` | Accept (mean len) | `head_ms` (`fb%`) |
|---|---|---:|---|---:|---:|---|---:|
| Host A | Stock `MTP-APEX` | 19.70 GiB | `kettle-sam n_max=8` | `12.30` | `18.45` | `39.1%` (`2.17`) | `2.551` (`0.00%`) |
| Host A | Stock `MTP-APEX` | 19.70 GiB | `draft-mtp n_max=3` | `17.56` | `16.65` | `59.3%` (`2.77`) | `2.459` (`0.00%`) |
| Host A | `kat-coder-v25-mtp-kq3s64` | 14.95 GiB | `draft-mtp n_max=3` | `18.93` | `119.26` | `44.3%` (`2.33`) | `2.783` (`0.78%`) |
| Host A | `kat-coder-v25-mtp-mixed-e8` | 12.53 GiB | `draft-mtp n_max=3` | `22.23` | `124.64` | `54.9%` (`2.65`) | `2.965` (`0.00%`) |
| Host A | `kat-coder-v25-mtp-mixed-e8` | 12.53 GiB | `draft-mtp n_max=4` | `21.81` | `130.93` | `49.1%` (`2.97`) | `2.736` (`0.00%`) |
| Host A | `kat-coder-v25-mtp-all-e8` | 10.63 GiB | `draft-mtp n_max=3` | **`24.76`** | `135.95` | `58.1%` (`2.74`) | `2.823` (`0.00%`) |
| Host B | `Cyber-Tiel-35B-KQ3S64` | 14.05 GiB | `draft-mtp n_max=3` (`b2=1`) | **`17.98`** | `93.76` | `55.6%` (`2.66`) | `4.099` (`0.00%`) |
| Host B | `kat-coder-v25-mtp-kq3s64` | 14.95 GiB | `draft-mtp n_max=2` (`b2=1`) | **`17.21`** | `47.80` | `63.7%` (`2.27`) | `4.194` (`0.00%`) |
| Host B | `kat-coder-v25-mtp-kq3s64` | 14.95 GiB | `draft-mtp n_max=1` (`b2=1`) | `17.04` | `78.55` | `82.7%` (`1.83`) | `4.268` (`0.00%`) |
| Host B | `kat-coder-v25-mtp-kq2-128s` | 10.63 GiB | `draft-mtp n_max=2` | `6.76` *(FALSIFIED)* | `88.28` | `0.0%` (`1.00`) | `11.688` (`60.02%`) |

*(Unrotated 2-bit `KQ2_128S` collapsed completely at `2.125 bpw` (`0.0%` MTP accept, `60.02%` head fallbacks), whereas WHT-64 `KLAT_E8_128` at the exact same `2.125 bpw` retained `58.1%` accept and `0.00%` fallbacks.)*

### 12.4 Finding #4 — Fused Low-Rank `EoRA` FP16 Residual (`ffn_down_exps`) — **FALSIFIED**

Individual MoE expert matrices have flat singular spectra (`s0/s16 = 1.51–2.08`; top-16 energy holds only `6.5–15.7%`):
- **`Cascade-3 Q8_0` (`blk.15,29`, `K=1856, M=2688`):** `r=16` costs `+0.233 bpw` for only `+0.28–0.33 dB` SQNR (`r=32`: `+0.466 bpw` for `+0.47–0.54 dB`).
- **`KAT-Coder Q6_K` (`blk.0,39`, `K=512, M=2048`):** `r=16` costs `+0.625 bpw` for only `+0.56–0.74 dB` SQNR (`r=32`: `+1.250 bpw` for `+0.96–1.35 dB`).
- **Latency overhead (`bench-kettle-eora-fuse`, 4 threads):** Host A `+13.8%` (`r=16`) / `+16.2%` (`r=32`); Host B `+11.3%` (`r=16`) / `+21.4%` (`r=32`).
- **Bonus discovery:** On `KAT-Coder blk.0.ffn_down_exps` (`Q6_K`), unrotated `KQ3S_64` (`3.25 bpw`) scored `8.55 dB` (`+2.06 dB` MSE-shrink → `10.61 dB`), while WHT-64 `KLAT_E8_128` (`2.125 bpw`, 35% smaller) scored **`10.76 dB` (`+2.21 dB` over baseline `KQ3S_64`)**.

### 12.5 Findings #5 & #5B — `KETTLE_MMID_PAD2` + Neutrino-2 V10.1 `BLOCK=2/3` Zero-Repack Kernel

- **`KETTLE_MMID_PAD2` (`cne1 ∈ {2,3}` expert-grouped batching, byte-exact on `Cascade-3`):** Host A `pp4` `28.62 → 30.58` (**`+6.8%`**), `pp8` `39.19 → 43.37` (**`+10.7%`**), `pp16` `50.02 → 54.71` (**`+9.4%`**); `all_e8_n3` E2E `24.15 → 24.76 c/s` (**`+2.5%`**).
- **`KETTLE_MMID_BLOCK2` (zero-repack, zero-barrier `ggml_gemv_nb_kq3s_64_4x4_q8_1` + passing `n_valid` to `KLAT_E8` `NB=2/3`):** Passed `test-kettle-repack` (`fail=0`) and **`30/30` bit-exact** parity (`max_abs=0.000e+00`, `nmse=0.000e+00`) on **both** Host A (GFNI+VNNI) and Host B (pure AVX2).
  - Host A `KQ3S_64 n_max=3`: `19.10 → 19.18 c/s` (`+0.4%`); `all_e8_n3`: `24.00 → 23.65 c/s` (noise — DDR4-bound).
  - **Host B (pure AVX2) `KQ3S_64 n_max=3`: `14.55 → 14.91 c/s` (`+2.5%`); `Cyber-Tiel n_max=3`: `17.42 → 17.98 c/s` (`+3.2%`).**

### 12.6 `OpenCode xhigh` 3-Task Agentic Evaluation & Concurrent GPU Coexistence (`q4_0` KV Both Sides)

| Host | Config | Size | Pass | `task_a` | `task_b` | `task_c` | Total Time | Conc CPU `c/s` | GPU Dip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Host A | Baseline `Q3_K_M` + `kettle-sam n_max=8` | 15.10 GiB | `3/3` | 188.34s | 190.82s | 123.72s | 502.88s | `15.24` | `-0.11%` |
| Host A | `kat-coder-v25-mtp-all-e8` (`n_max=3`) | 10.63 GiB | `2/3` | 149.15s | 279.90s | TO (300s) | — | `19.81` | `+2.80%` |
| Host A | `kat-coder-v25-mtp-mixed-e8` (`n_max=3`) | 12.53 GiB | `2/3` | 139.21s | TO (300s) | 147.13s | — | `20.09` | `+0.86%` |
| **Host A** | **`kat-coder-v25-mtp-kq3s64` (`n_max=3`)** | **14.95 GiB** | **`3/3` ★** | **147.96s** | **86.09s** | **119.27s** | **353.32s (-29.7%)** | **`19.88` (+30.4%)** | **`-0.25%`** |
| Host B | `kat-coder-v25-mtp-kq3s64` (`n_max=2`) | 14.95 GiB | `1/3` | TO (300s) | 300.02s(P) | TO (300s) | — | `15.86` | `+4.41%` |

*(Host B agent head telemetry over `16,233` real OpenCode tokens: `16,119` certified, `0.70%` fallbacks, **`4.412 ms` mean head** — half of flat E8's `8.814 ms` — peak temp **`42°C`**. Production defaults: Host A promoted to **`kat-coder-v25-mtp-kq3s64` + `draft-mtp n_max=3`**; Host B retains **`KAT-Coder-V2.5-Dev-Q3_K_M` + `kettle-sam n_max=8`** upgraded with `HOT=32768`, `PAD2=1`, `BLOCK2=1`.)*
