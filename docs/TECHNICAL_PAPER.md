**The plain-English overview:** [UsualKettle](/research/usualkettle) — the same work in plain English. This page is the full technical research manuscript.

**Verity AI Solutions — Science, Engineering & Research & Development Departments**  
Technical research manuscript | 26 December 2026  
*Not submitted or peer-reviewed.*

# UsualKettle: GPU-Coexistent Sub-4-Bit CPU Sidecar Inference on Consumer Intel DDR4 Processors — Roofline Physics, Dual-ISA Kernel Architecture, and Empirical Falsification

## Abstract

Consumer desktop systems running large language model (LLM) inference on a discrete GPU typically leave 10–24 Intel CPU cores and 25–80 GB/s of DDR4/DDR5 DRAM bandwidth idle. Attempting to harvest that idle capacity by launching a standard CPU inference server alongside an active GPU server causes Integrated Memory Controller (IMC) Read Pending Queue (RPQ) saturation, PCIe DMA contention, thread-pool busy-spinning overhead, and—on hybrid Intel architectures—uncore ring-clock down-binning when Gracemont E-cores awaken. We present **UsualKettle** (`kettle` + `TrueLine`), a zero-dependency C++20 GPU-coexistent CPU sidecar runtime, dual-ISA sub-4-bit and hybrid state-space model (SSM) kernel engine, two-stage certified output head, wait-free shared-memory cooperation layer (`Mode A coop_ring`), and hardware roofline auto-tuner.

Across two distinct Intel DDR4 platforms—**Host A** (`i9-13900KF`, 8P+16E, DDR4-3200, `37.92 GB/s` peak read, RTX 3090 Ti 24 GB) and **Host B** (`i9-10900`, 10P pure AVX2, DDR4, `43.78 GB/s` peak read, RTX 3090 24 GB)—we evaluate dense 7B (`Qwen2.5-7B-Instruct`) and hybrid sparse 30B-A3B (`Cascade-3`, `nemotron_h_moe`, `31.58 B` total / `~3.5 B` active) workloads using hardware `perf stat uncore_imc`, RAPL package energy, and `nvidia-smi` telemetry under untouched power limits and BIOS fan control. Using `uncore_imc_free_running` deltas (`Δdata_read/tok = 1,794.31 MiB = 1.881 GB/tok` at `4P ts=1`), we reconcile the headline `19.24 tok/s` dense 7B Raptor Lake rate to **`36.20 GB/s`** (`0.10%` error against the active weight footprint, `95.5%` of `37.92 GB/s` peak—not an unphysical `45.60 GB/s` from multiplying by full file size). In a 4-config controlled dual-bus matrix on Host B, Kettle `4P` (`KLAT_E8_128` + `KETTLE_TWOSTAGE_HEAD=1`) delivers **`+6.33` / `+6.20 chunks/s`** of independent 7B inference with **`-0.16%` / `-0.45%`** GPU throughput loss and **`+4.7 ms`** GPU TTFT penalty (`12.9×` smaller throughput dip and `6.4×` smaller TTFT hit than naive stock `llama.cpp` `-t 10` at `-3.86%` and `+30.3 ms`). On `Cascade-3 30B-A3B` quantized directly from `Q8_0.gguf`, mixed `KQ3S_64` (`M1.2_q50`) achieves `10.9460 ± 0.69870` WikiText-2 PPL (vs. `9.4855` `Q8_0_ref`), `0` greedy mismatches across `ts=0` vs `ts=1`, `17.25` / `17.68 tok/s` solo on Host A (`14.50` / `16.93 tok/s` on Host B), and live concurrent rates of `128.04 c/s` (`-5.83%`) + `+12.98 c/s` on Host A and `45.71 c/s` (`-1.30%`) + `+12.26 c/s` on Host B. Equally important, we report negative results and falsifications verbatim: naive `quantize_row_kq3s_64_ref` scaling without MSE search or imatrix, dense 7B `KLAT_E8_128` PPL degradation (`8.10 → 17.42`, `+115%`) without imatrix, Mamba-2 `ssm_in`/`ssm_out` symmetric 3-bit collapse (`897.86` PPL), compute-bound pure-AVX2 E8 decode on Comet Lake (`12.7 GB/s`), `PREFETCHNTA` regression, the Gracemont E-core ring-clock tax, an `8.0 GiB` swap eviction disclosure on both 30 GiB hosts prior to cgroup v2 `MemorySwapMax=0`, and three unresolved external-review findings in the Wave 7 KV-QJL design.

**Keywords:** CPU LLM inference; GPU coexistence; sub-4-bit quantization; `KLAT_E8_128`; `KQ3S_64`; `R8K4`; Intel DDR4 roofline; `uncore_imc`; GFNI; AVX-VNNI; hybrid Mamba-2 MoE; empirical falsification.

---

## 1. Introduction

Desktop and workstation inference hosts increasingly pair a single 24 GB discrete GPU (e.g., RTX 3090 / 3090 Ti) with a multi-core Intel processor and dual-channel DDR4 memory. When the primary GPU runs an interactive model, the host CPU is largely idle—yet simply launching a second CPU-only `llama.cpp` server creates severe cross-bus interference. Naive servers busy-spin every hardware thread (`--poll 50`), saturate the Integrated Memory Controller (IMC) Read Pending Queue (RPQ) past Little's-Law bandwidth-delay product, wake efficiency cores (E-cores) whose shared voltage/clock domain pulls down the uncore ring frequency on hybrid processors, and compete with GPU host dispatch and PCIe DMA.

**UsualKettle** (`kettle` + `TrueLine`) approaches dual-bus inference as a systems-and-roofline engineering problem rather than a raw FLOPS problem. We ask three empirical questions:

1. **Roofline Reconciliation:** Does sub-4-bit CPU decode actually saturate consumer DDR4 bandwidth, and do headline token rates reconcile against hardware `uncore_imc` read counters rather than naive full-file-size arithmetic?
2. **Coexistence Isolation:** Can repacked sub-4-bit kernels, P-core pinning, two-stage output head evaluation, `rdpmc`-paced waiting, and strict OS controls extract usable concurrent 7B and 30B-A3B CPU sidecar throughput while keeping primary GPU throughput and TTFT degradation minimal?
3. **Failure Boundaries:** Which quantization layouts, prefetch hints, core placements, and architectural assumptions fail under controlled measurement on physical Comet Lake and Raptor Lake silicon?

The public repository is available at [`https://github.com/cannitellinicholas-spec/usualkettle`](https://github.com/cannitellinicholas-spec/usualkettle) (Multi-ISA CI `6/6` green at commit `0c6b977`).

### 1.1 Evidence Status

This manuscript synthesizes direct physical hardware measurements logged in `README.md`, `docs/BENCHMARKS.md`, and `research/cascade3-kq3s64-eval.json` across Host A (`i9-13900KF`, Raptor Lake, RTX 3090 Ti 24 GB) and Host B (`i9-10900`, Comet Lake, RTX 3090 24 GB), alongside design records in `research/wave7-kv-qjl-llama-integration.md`. All numbers are taken directly from those artifacts. These results represent internal engineering evaluation on two consumer desktops, **not** independent external replication or peer review. Where protocols evolved mid-programme (e.g., swap eviction observed before enforcing cgroup v2 `MemorySwapMax=0`, or pre-implementation external review objections to Wave 7 KV-QJL), those limitations are stated directly in the relevant sections and consolidated in Section 5.

---

## 2. Methods & Architecture

UsualKettle consists of a zero-dependency C++20 runtime (`kettle`), an upstream-minimal `llama.cpp` patch (`patches/usualkettle-ggml-intel-hybrid.patch`, base commit `358311e`), and the `TrueLine` hardware characterization CLI (`tools/kettle_cli.py`, `kettle-tune`, `kettle-bench`).

### 2.1 Dual-ISA Kernel Architecture (`GFNI + AVX-VNNI` vs. Pure AVX2 Comet Lake)

All x86 SIMD kernels are compiled into dedicated translation units with internal-linkage (`anonymous namespace`) target-attributed functions and **zero global `-mavxvnni` / `-mgfni` compiler flags**, preventing COMDAT leaks into baseline builds. Runtime dispatch inspects `CPUID.1` (`OSXSAVE`, `AVX`, `FMA`, `F16C`), `XGETBV(0) & 0x6`, `CPUID.7.0` (`AVX2`, `GFNI`), and `CPUID.7.1` (`AVX_VNNI`), with an explicit `KETTLE_FORCE_AVX2=1` override to test pure Comet Lake codegen on Raptor Lake hosts.

- **Raptor Lake / Alder Lake Tier (`avx2,fma,f16c,popcnt,avxvnni,gfni`):** Uses pure VEX `{vex} vpdpbusd` (`_mm256_dpbusd_avx_epi32`, avoiding EVEX encodings; `EVEX_ZMM_COUNT = 0`) and `_mm256_gf2p8affine_epi64_epi8` for fused lattice/parity unpacking.
- **Comet Lake / `-march=x86-64-v3` Tier (`avx2,fma,f16c,popcnt`):** Uses software `vpshufb` unpacking and saturation-free `int16` `_mm256_maddubs_epi16` + `_mm256_add_epi16` accumulation. Verified on Host B with `0` ISA leaks across 15 ELF targets and `11/11 ctest PASS` (`7.92 s`, `0 SIGILL`).
- **`R8K4 8×4` Register-Blocked Layout:** Replaced the legacy `4×32` inner kernel (`e52feea`) in commit `23596ec` with zero-horizontal-sum `8×4` tiled `KLAT_E8_64/128` kernels across `GFNI+AVX-VNNI`, `AVX2`, and `XMM`. Across both P-cores (`0,2,4,6`) and Gracemont E-cores (`16–19`), `test-kettle-repack` reports `0` failures, `batch-size-dependent = 0` on all 5 Kettle types, and `8×4 vs 4×32` worst NMSE of `7.72e-14 / 1.04e-13`.

### 2.2 Sub-4-Bit Formats & `W6-1` O(1) AVX2 Quantizer

UsualKettle defines three primary sub-4-bit block weight formats plus `Q6_K_8x8` x86 repacking (`118/118 MUL_MAT` pass, `1.07–1.23 TFLOPS`):

- **`KQ3S_64` (`3.5778 BPW` model-wide; `3.25 bpw` raw `26 B / 64w`):** Odd-symmetric 3-bit format designed for fast `R8K4` unpack (`97.56%` of cold MoE ring roofline at `B=8`). As detailed in Section 5.1, the current reference quantizer (`ggml-quants.c:3532 quantize_row_kq3s_64_ref`) uses naive `d = amax / 3.5f` over 64 weights with no clipping/MSE search and `UNUSED(quant_weights)` (no imatrix).
- **`KQ2_128S` (`2.6138 BPW` model-wide; `2.12 bpw` raw):** Scalar 2-bit format without Walsh-Hadamard rotation or lattice coding; retained strictly as a same-size negative control (collapses to `123,204.48 ± 9,066.60` PPL without imatrix).
- **`KLAT_E8_128` (`2.6138 BPW` model-wide; `2.125 bpw` raw):** Walsh-Hadamard Transform (`WHT-64`) paired with 8-dimensional Gosset `2*E8` lattice quantization and zero DRAM lookup tables (`2,372.97 MiB` on `Qwen2.5-7B-Instruct`).
- **`W6-1` O(1) AVX2/FMA Quantizer:** Reduced `Qwen2.5-7B` `KLAT_E8_128` quantization time from **`102.94 s → 9.69 s` (`10.6×` speedup)** on Host A (`11.67 s` on Host B pure AVX2). Multi-shell coordinate-descent polish (`KETTLE_E8_POLISH=1`, default) lowers WikiText-2 PPL from `23.8003` (legacy 6-scale `POLISH=0`) to **`17.4153`** (`-6.39`, `-26.8%`).

### 2.3 Two-Stage Certified Output Head (`KETTLE_TWOSTAGE_HEAD=1`)

For large-vocabulary models (`152,064` rows on `Qwen2.5-7B`, `output.weight = 447.07 MiB`), computing the full exact output projection every decode token consumes a substantial fraction of DDR4 bandwidth. Commit `c91aace` upgrades Stage 1 of the two-stage certified output head to the `R8K4 8×4` kernel: a `138.06 MiB` coarse Stage-1 buffer (`594 ms` build on `8P`) bounds candidate logits and evaluates exact Stage-2 rows only where mathematically required (`66.43` mean exact rows evaluated out of `152,064`). This drops active per-token reads on `Qwen2.5-7B` from `2,080.61 MiB` (`ts=0`) to `1,792.32 MiB` (`ts=1`). Across 3 distinct real prompts, greedy parity verification shows **`0/384` byte mismatches** and **`0.00%` fallbacks**; `llama-perplexity` bypass is bit-identical (`1.0048 ± 0.00127` PPL). (On `llama-bench` synthetic random tensors, `tg128` triggers `11.69%` random-noise fallbacks.)

### 2.4 `KettleFtzGuard` (`0x8040`) & Hybrid SSM Kernels

Hybrid architectures (`nemotron_h_moe` / Mamba-2 and Gated DeltaNet) generate subnormal FP32 intermediates inside recurrent decay loops, triggering microcode assists (`FP_ASSIST.ANY`). `KettleFtzGuard` scopes MXCSR `0x8040` (`FTZ+DAZ`) around kernel execution, slashing `FP_ASSIST.ANY` from **`1.19B → 313K` (`3,805×` drop)** and raising core IPC from **`0.39 → 3.74` (`9.6×` uplift)**. Combined with chunkwise matrix formulations:

- **Gated DeltaNet Chunkwise WY Prefill:** **`2.32×`** speedup (`104/104` tests pass); fused 2-pass on Host B **`2.52×`** (`45.2 → 18.0 µs/layer`).
- **Mamba-2 Chunkwise SSD Prefill:** **`1.87×` vs. FTZ sequential / `2.39×` vs. pre-FTZ** (`45/45` tests pass); fused 1-pass on Host B **`6.87×`** (`79.9 → 11.6 µs/layer`).
- **Write-Free Speculative GDN Rollback (`32×128×128 B=6`):** Full-clone `372.0 µs` (`12.0 MiB`) → write-free verify **`46.9 µs` (`192.0 KiB`) = `7.93×` faster**.

### 2.5 Wait-Free SHM Cooperation (`Mode A coop_ring`), `TrueLine`, Serving, and CI Fixes

- **`Mode A coop_ring` (ABI v1, `754,688 B`):** Wait-free POSIX shared-memory ring connecting `llama-server --kettle-coop-shm` to `kettle-coopd` using seqlocks. Verified via `test_kettle_coop_e2e` and live `:18082`: 2,000-epoch IPC+verify achieves **`p50 = 0.45 µs`**, `p95 = 1.85 µs`, `p99 = 11.38 µs`, `torn = 0`. Mid-stream `SIGKILL` yields `pre_hits = 200`, `post_hits = 0`, `torn = 0`, Hook B+A `p50 = 0.029 µs`; live reconnect achieves `500/500 hits` (`p50 = 0.27 µs`) with `stale = 4, odd_seqlock = 0, torn = 0`, `0` stalls.
- **`TrueLine` Auto-Tuner & Serving Stack:** `kettle-tune` probes post-SRAM peak DRAM bandwidth and P/E ratios, emitting TOML host presets consumed by `kettle-serve` (OpenAI-compatible wrapper around `llama-server` enforcing `--poll 0`, P-core pinning, `nice`, and `2 MiB` THP `mmap + MADV_HUGEPAGE + MADV_POPULATE_WRITE`). `tools/kettle_router.py` routes requests across dual-bus endpoints, and the strict router checks the temperature during local CPU requests. The older fan-control script is retired. Background jobs need their own supervision.
- **ASan/UBSan & CI Fixes (Commit `0c6b977`):** Multi-ISA GitHub Actions CI (`6/6` green at `0c6b977`) caught and resolved three defects prior to release: (1) a **`12 B` `R8K4` over-read** in `src/engine/exotic_kernels.cpp`, (2) undefined behavior in `include/kettle/kv_flash_attn.hpp`, and (3) QEMU/thermal flakiness in `tests/test_kettle_coop.cpp` and `.github/workflows/ci.yml`.

---

## 3. Experimental Setup & Anti-Cheat Invariants

Every measurement in this paper obeys five strict invariants enforced by `TrueLine`:

1. **Post-SRAM Working Sets (`>= 2×` Total On-Die L2+L3):** All STREAM and cold 128-expert MoE ring benchmarks allocate buffers strictly exceeding `2×` total on-die SRAM (`68.00 MiB` on Host A `i9-13900KF`; `22.50 MiB` on Host B `i9-10900`) with sequential `(s*6 + e) mod 128` expert rotation (**`0%` L2/L3 weight cache reuse**).
2. **Matched SSE Windows & Separate Axes:** Dual-bus GPU (`:18081`) and CPU (`:18082`) measurements run over continuous matched `15 s` Server-Sent Events windows (`2 s` warmup; `5×` cold-prefix TTFT requests with `cache_prompt: false`). GPU (`30B MoE INT4 Q4_K` `chunks/s`) and CPU (`Qwen2.5-7B` or `Cascade-3` `chunks/s` or `tok/s`) are always reported on **separate axes** so unlike units are never silently conflated.
3. **Hardware-Grounded Telemetry:** DRAM bandwidth is measured directly via `perf stat uncore_imc/{data_reads,data_writes}` (and `uncore_imc_free_running` deltas for token-level reconciliation), package power via hardware RAPL `power/energy-pkg/`, and GPU power via `nvidia-smi power.draw`.
4. **Untouched Platform Controls:** Intel RAPL PL1/PL2 limits (`65W/224W` on Host B), BIOS auto fan control (`pwm3_enable=2`), and kernel-locked `MSR 0x1A4 = 0` are left completely untouched. Continuous unprivileged thermal monitoring (`coretemp`, `dell_smm`) enforces hard abort guards (`78.0–80.0°C`).
5. **Memory & Swap Discipline:** On Host A, Wave 6–7 dense 7B runs verified `AnonHugePages: 2,480,128 kB` (`100%` `2 MiB` THP coverage on the `2,372.97 MiB` model) and `Swap: 0` growth. In the `Cascade-3` 30B-A3B evaluation on both 30 GiB hosts, pre-existing swap eviction of `~8.0 GiB` was detected and is explicitly disclosed in Section 5.7 alongside the subsequent cgroup v2 `MemorySwapMax=0` remediation.

| Platform | CPU Topology | On-Die L2+L3 | Memory & Peak Read BW | Primary GPU (`:18081`) | ISA Features |
|---|---|---:|---:|---|---|
| **Host A** | `i9-13900KF` (`8P + 16E`, `32T`) | `68.00 MiB` | `32 GiB` DDR4-3200 (`37.92 GB/s`) | RTX 3090 Ti 24 GB (`30B MoE INT4 Q4_K`) | `AVX2`, `FMA`, `F16C`, `GFNI`, `AVX-VNNI`, `WAITPKG` |
| **Host B** | `i9-10900` (`10P`, `20T`) | `22.50 MiB` | `32 GiB` DDR4 (`43.78 GB/s` @ `4P [1-4]`) | RTX 3090 24 GB (`30B MoE INT4 Q4_K`) | Pure `AVX2`, `FMA`, `F16C`, `POPCNT` (**no** `GFNI`/`AVX-VNNI`/`WAITPKG`) |

---

## 4. Complete Verified Results

### 4.1 Hardware IMC Bandwidth Reconciliation on Dense 7B (`Qwen2.5-7B KLAT_E8_128`)

A common error in CPU inference reporting is multiplying full model file size by decode `tok/s` to estimate DRAM bandwidth. On `Qwen2.5-7B-Instruct KLAT_E8_128` (`2,494.2 MB` file; `token_embd = 306.56 MB`, `output_weight = 447.07 MB`, body excluding embeddings/head `= 1,734.61 MB`, `coarse_head = 138.06 MiB`), naively multiplying `2,372.97 MiB` by `19.24 tok/s` would imply an unphysical `45.60 GB/s` on DDR4-3200 (`37.92 GB/s` physical peak). Using `uncore_imc_free_running` `Δ(n=160 − n=32)` across 128 decoded tokens on Host A eliminates prefill and constant overheads and reconciles the measured rate directly against active weight bytes:

| Config (`Qwen2.5-7B KLAT_E8_128`) | Theoretical Active (`MiB`) | Measured `Δdata_read/tok` (`MiB` / `GB`) | Reconciled Error | Decode Rate (`tok/s`) | HW IMC Read (`GB/s`) |
|---|---:|---:|---:|---:|---:|
| **`4P ts=0`** *(exact head)* | `2,080.61` | `2,078.57` / `2.180` | `0.10%` | `15.47` | `33.71` |
| **`4P ts=1`** *(two-stage head)* | `1,792.32` | **`1,794.31` / `1.881`** | **`0.11%`** | `18.42` | `34.65` |
| **`8P ts=0`** *(exact head)* | `2,080.61` | `2,108.06` / `2.210` | `1.32%` | `16.02` | `35.41` |
| **`8P ts=1`** *(two-stage head)* | `1,792.32` | `1,816.21` / `1.904` | `1.33%` | `18.60` | `35.41` |

Applying the `4P ts=1` active footprint (`1.881 GB/tok`) to the headline `llama-completion` rate of **`19.24 tok/s`** yields **`36.20 GB/s`** (`36.19 GB/s` rounded from unrounded ratio in JSON)—**`95.5%` of the `37.92 GB/s` DDR4-3200 read peak** and strictly below the hardware ceiling (`0.10%` reconciliation error vs. active footprint, *not* `45.60 GB/s`).

### 4.2 Dense 7B Dual-Host Matrices

#### 4.2.1 Host A (`i9-13900KF`, Raptor Lake, DDR4-3200) — Wave 7 `R8K4 8×4` + `TS_HEAD=1`

| Metric (`Qwen2.5-7B-Instruct` `KLAT_E8_128`, `2,372.97 MiB`) | Old `4×32` (`e52feea`) | `R8K4 8×4` (`23596ec`) | `R8K4 8×4` + `TS_HEAD=1` `4×32` | **`R8K4 8×4` + `TS_HEAD=1` `8×4` (`c91aace`)** |
|---|---:|---:|---:|---:|
| **`8P` real prompt (`127 tok`, `llama-completion`)** | — | — | — | **`19.24 tok/s`** (`51.99 ms`, `3.925 ms` head, `155.68 t/s` pp) |
| **`4P` real prompt (`127 tok`, `llama-completion`)** | `11.86 tok/s` (`84.29 ms`) | `15.75 tok/s` (`63.49 ms`) | `18.18 tok/s` (`5.617 ms` head) | **`18.79 tok/s`** (`53.23 ms`, `4.058 ms` head) |
| **`4P` `tg128` (`llama-bench`)** | `12.16 ± 0.02` | `15.83 ± 0.01` | `17.80 ± 0.19` | **`18.34 ± 0.19 tok/s`** |
| **`8P` `tg128` (`llama-bench`)** | `16.27 ± 0.01` | `16.44 ± 0.03` | `18.67 ± 0.14` | **`18.73 ± 0.21 tok/s`** |
| **`Q4_K_M` `4P` / `8P` `tg128`** | `7.55` (`4P`) | — | `7.95` (`4P`) | **`8.06 ± 0.02` (`4P`) / `8.64 ± 0.04` (`8P`)** |
| **`4P` `pp1` / `pp2` / `pp3` / `pp4`** | — | `15.84` / `30.48` / `45.11` / **`57.94 t/s`** | — | `pp4 = 69.0 ms` total |
| **`4P` `pp8` (`split=0` / `split=1`)** | — | **`80.63 ± 0.18`** / `76.77 ± 5.55` | — | Single-pass `B=8` wins |
| **`4P` `pp44` / `pp512`** | `33.8` / `~11.8 t/s` | **`99.98 ± 0.17`** / **`99.41 ± 0.05 t/s`** | — | **`2.96×` `pp44` / `8.4×` `pp512`** |

#### 4.2.2 Host A Dual-Bus Coexistence (`:18081` RTX 3090 Ti `30B MoE INT4 Q4_K` vs. `:18082` `Qwen2.5-7B`)

With GPU host dispatch isolated on `P7 [14,15]` and `IRQ 155 -> 14` (solo GPU baseline `85.75–86.25 c/s`), key coexistence arms across Wave 4–6 (`KLAT_E8_128`, `2.6138 BPW`, `100%` `2 MiB` THP on W6 arms) are:

| Arm | Config | Solo GPU (`:18081`) | Conc GPU (`:18081`, `Δ%`) | Solo CPU (`:18082`) | Conc CPU (`:18082`) | Active Overlap | Temp | Notes |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`W4-K3`** | `4P`, Gate OFF | `86.25` | `82.00` (`-4.93%`) | **`14.17`** | **`14.50` (`+2.35%`)** | — | `52→53°C` | Highest dense 7B sidecar rate |
| **`W5-E1b`** | `4P`, `rdpmc 12%`, Gate ON | `86.17` | `82.67` (`-4.06%`) | `13.25` | `11.83` (`-10.69%`) | — | — | `5,931` pauses (`cfg=0x820`) |
| **`W5-E2b`** | `3P`, `rdpmc 12%`, Gate ON | `85.92` | `83.08` (`-3.30%`) | `9.67` | `8.17` (`-15.52%`) | — | — | `3,761` pauses |
| **`W6-C1_2P`** | **`2P [0,2]`, `rdpmc 12%`, Gate ON** | `86.25` | **`83.50` (`-3.19%`)** | `6.42` | `5.50` | `69.4%` | `47°C` | **All-time low GPU dip** (`1,803` pauses) |
| **`W6-C1b_2P_NOSQ`** | `2P [0,2]`, `sq=0`, Gate ON | `86.17` | `83.17` (`-3.48%`) | `7.25` | `6.58` | `70.6%` | `46→50°C` | Unpaced `2P` |
| **`W6-C2_8E`** | `8E [16..23]`, `sq=0`, Gate ON | `86.00` | `82.17` (`-4.46%`) | `8.58` | `7.25` | `73.3%` | `41→45°C` | **Falsified:** E-core ring tax |
| **`W6-C3_6E`** | `6E [16..21]`, `sq=0`, Gate ON | `86.00` | `82.50` (`-4.07%`) | `6.50` | `5.42` | `66.2%` | `39→41°C` | **Falsified:** worse than `2P`/`3P` |
| **`W6-C4_4P`** | **`4P [0,2,4,6]`, `sq=0`, Gate OFF** | `86.17` | **`82.25` (`-4.55%`)** | `14.08` | `13.42` | **`99.2%`** | `53→52°C` | **`-0.38 pp` vs `W4-K3`** w/ THP |

*(Reference baseline arms on Host A: `R1` `Q4_K_M` `4P` Gate OFF achieved `82.08 c/s` (`-4.83%`) + `7.75 c/s`; `W5-Q6K` `Q4_K_M + Q6_K_8x8` achieved `82.25 c/s` (`-4.55%`) + `8.42 c/s`; `W4-2` `KQ3S_64` `4P` Gate OFF achieved `81.58 c/s` (`-5.41%`) + `11.08 c/s`.)*

#### 4.2.3 Host B (`i9-10900`, Pure AVX2) — 4-Config Controlled Matrix

Measured over matched `15 s` SSE windows (`2 s` warmup), `5×` cold-prefix TTFT requests (`cache_prompt: false`), hardware `uncore_imc`, RAPL, and `nvidia-smi`, against unmodified stock `llama.cpp` `358311e`. Solo `llama-bench` (`8P tg128`) confirmed Kettle `KLAT_E8_128 + TS_HEAD=1` reaches **`11.91 ± 0.33 tok/s`** vs. stock `Q4_K_M` `8.65 ± 0.01 tok/s` (**`+37.7%`**).

| Execution Mode | GPU `:18081` (`c/s`) | GPU `Δ` vs Solo | GPU TTFT (mean / p95) | CPU `:18082` (`c/s`) | HW IMC DRAM BW | Power (`CPU` / `GPU` / `Tot`) | Eff. (`c/s/W`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Config 3: RTX 3090 alone** *(3 interleaved runs)* | **`44.80`** (`44.67–44.93`) | `0.00%` | **`352.4 / 359.2 ms`** | off | `1.10 GB/s` | `29.7 / 343.6 / 373.2 W` | `0.1200` |
| **Config 1: Stock `358311e` CPU (`Q4_K_M`, 5T)** | off | — | — | `7.07` | `30.09 GB/s` | `75.4 / 99.3 / 174.7 W` | `0.0405` |
| **Config 2: Kettle CPU (`4P`, `KLAT_E8_128` + `TS_HEAD=1`)** | off | — | — | `6.93` | `13.27 GB/s` | `80.7 / 98.5 / 179.2 W` | `0.0387` |
| **Config 4A: RTX 3090 + Kettle `4P` (`r1` / `r2`)** | **`44.73` / `44.60`** | **`-0.16%` / `-0.45%`** | **`357.1 / 360.5 ms`** (`+4.7 ms`) | **`+6.33` / `+6.20`** | **`12.71` / `12.35 GB/s`** | `64.9 / 341.6 / 406.5 W` | **`0.1253`** (`+4.4%`) |
| *Control: RTX 3090 + Naive Stock `358311e` (`Q4_K_M`, `-t 10`)* | `43.07` | **`-3.86%`** | `382.7 / 394.7 ms` (`+30.3 ms`) | `+8.00` | `33.97 GB/s` | `64.7 / 340.6 / 405.3 W` | `0.1260` |

### 4.3 Cascade-3 30B-A3B (`nemotron_h_moe`) Mixed `KQ3S_64` Evaluation

We quantized `Cascade-3 30B-A3B` (`31.58 B` total / `~3.5 B` active) directly from `Q8_0.gguf` into progressively more aggressive mixed `KQ3S_64` recipes and evaluated WikiText-2 perplexity (`8` chunks, `c=512`, `b=512`):

| Recipe | File Size (`GB`) | Active `ts=1` (`GB`) | Repack | WikiText-2 `PPL ± stderr` | Notes |
|---|---:|---:|:---:|---:|---|
| **`Q8_0_ref`** | `33.586` | `3.200` | No | **`9.4855 ± 0.59927`** | Host A reference baseline |
| **`Q4_0/Q8_0`** | `18.898` | `2.393` | No | **`9.4945 ± 0.59838`** | Host B baseline |
| **`M1_exp`** | `14.308` | `2.296` | Yes | **`10.6856 ± 0.68815`** | `0` mismatches (`ts=0 vs 1`); `4P tg128 = 14.29 t/s` |
| **`M1.2_q50`** | `13.802` | `1.790` | Yes | **`10.9460 ± 0.69870`** | **`0` mismatches (`ts=0 vs 1`)**; selected live target |
| **`M1.5_ssmq4`** | `13.562` | `1.550` | Yes | `17.8009 ± 1.21344` | Mamba-2 SSM layer sensitivity |
| **`M2_alllin`** | `13.423` | `1.411` | Yes | `897.8607 ± 77.3359` | **Collapse:** symmetric 3-bit `ssm_in`/`ssm_out` |

On `M1.2_q50` (`12.85 GiB`), solo `llama-bench` and live concurrent `15 s` SSE coexistence results across both hosts are:

| Host & Mode (`M1.2_q50`, `31.58 B / ~3.5 B`) | `4P ts=0` `tg128` | `4P ts=1` `tg128` | `8P ts=1` `tg128` | Solo GPU (`c/s`) | Conc GPU (`c/s`, `Δ%`) | Solo CPU (`c/s`) | Conc CPU (`c/s`) | IMC BW Conc (`GB/s`) | Power Conc (`CPU`/`GPU`/`Tot`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Host A** (`i9-13900KF`, build `23596ec`) | `15.33 ± 0.06` | **`17.25 ± 0.02`** | **`17.68 ± 0.05`** | `135.97` (`135.70 / 136.24`) | **`128.04`** (`127.50 / 128.57`, **`-5.83%`**) | `14.61` | **`+12.98`** (`12.94 / 13.02`) | `30.02` (`28.8 R`) | `92.6 / 356.3 / 448.9 W` |
| **Host B** (`i9-10900`, build `c91aace`) | `13.05 ± 0.45` | **`14.50 ± 0.19`** | **`16.93 ± 0.55`** | `46.31` (`46.24 / 46.37`) | **`45.71`** (`45.65 / 45.76`, **`-1.30%`**) | `12.75` | **`+12.26`** (`11.98 / 12.53`) | `29.26` (`28.0 R`) | `72.7 / 333.5 / 406.2 W` |

*Selected `llama-bench` prefill rates on `M1.2_q50`:* Host A `8P ts=1`: `pp4 = 36.51`, `pp44 = 98.09`, `pp512 = 123.43 t/s`. Host B `8P ts=1`: `pp4 = 36.84`, `pp44 = 69.67`, `pp512 = 65.79 t/s`. On Host B, `Q4_0/Q8_0` non-repacked `4P` solo achieved only `3.13 c/s` (`TTFT mean = 3,609.10 ms`) vs. `M1.2_q50` `12.75 c/s` (`TTFT mean = 734.48 ms`).

### 4.4 Cold 128-Expert MoE Ring, `KettleFtzGuard`, `coop_ring`, and Placebo Ladder

- **Cold 128-Expert MoE Ring (`Host A`, `4P [0,2,4,6]`, `38.00°C`, `156.27–247.41 MiB`, `2.30×–3.64×` SRAM, `0%` reuse, `--peak-gbps 37.27`):** `KQ3S_64_R8K4` at `B=8` achieves **`36.36 GB/s` (`97.56%` of roofline, `0.33 ms`)**; `KQ3C_64_R8K4` `B=8` achieves `36.18 GB/s` (`97.07%`); `KQ2_128S_R8K4` `B=1` achieves `32.21 GB/s` (`86.41%`); `KLAT_E8_G64_R8K4` `B=4` achieves `31.44 GB/s` (`84.36%`). Untiled `TC64-3_TRELLIS` reaches only `11.88 GB/s` (`31.87%`) vs. tiled `TC64-3_R8K4` `B=1` `21.30 GB/s` (`57.16%`). On Host B pure AVX2, cold 128-exp `KQ3S_64_R8K4 B=4` reaches `31.82 GB/s`.
- **`KettleFtzGuard` (`0x8040`):** `FP_ASSIST.ANY` **`1.19B → 313K` (`3,805×` drop)**; Core IPC **`0.39 → 3.74` (`9.6×` uplift)**.
- **`Mode A coop_ring`:** IPC+verify **`p50 = 0.45 µs`** (`p95 = 1.85 µs`, `p99 = 11.38 µs`, `torn = 0`); `SIGKILL` recovery `pre_hits = 200, post_hits = 0, torn = 0`.
- **Hardware Counter Placebo Ladder (`Host A`, dependent pointer-chase on GPU host `P7 [14]`, live `:18081` `12 s` SSE):**

| Probe Mode (`CPUs`) | DRAM (`GB/s`) | CPU 14 `chase_ns` | `lines_in_flight` (`0x0820`) | `hwpf_miss/line` (`0x3024`) | Live `:18081` `ITL p95` (`Δ vs Solo`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `Solo` *(no probe)* | — | — | — | — | `26.63 ms` (`0.00`) | Baseline |
| `P0_spin` (`4P`, 0 DRAM) | `0.00` | **`80.7 ns`** | `0.0` | `0.000` | `26.59 ms` (`-0.04`) | Pure idle DDR4 latency |
| `P1_llc` (`4P`, L3/ring) | `0.00` | `85.5 ns` (`+4.8`) | `65.3` | `0.000` | `26.93 ms` (`+0.30`) | Ring/L3 eviction alone |
| **`P4_seq_2P` (`0,2`, `2P`)** | **`34.95`** | **`112.0 ns` (`+31.3`)** | **`54.6`** | `1.702` | **`27.05 ms` (`+0.42`)** | **`3.0×` lower added latency vs `4P`** |
| `P2_seq_4P` (`0,2,4,6`, `4P`) | `37.93` | `175.6 ns` (`+94.9`) | `88.7` | `0.770` | `27.64 ms` (`+1.01`) | Full RPQ saturation |
| `P3_opaque` (`4P`, `PREFETCHT0`) | `37.63` | `174.5 ns` (`+93.8`) | `82.6` | **`0.485`** | `27.69 ms` (`+1.06`) | **Falsified** (`hwpf 0.485 > 0.1`) |
| `nta` (`4P`) | `35.27` | `146.2 ns` (`+65.5`) | `64.5` | `0.895` | — | Still overloads L2 streamer |
| `P5_seq_4E` (`16..19`, `4E`) | `28.73` | **`105.1 ns` (`+24.4`)** | *(atom)* | *(atom)* | `27.89 ms` (`+1.26`) | **E-core ring-clock tax confirmed** |
| `P6_seq_8E` (`16..23`, `8E`) | `36.57` | `170.6 ns` (`+89.9`) | *(atom)* | *(atom)* | **`29.14 ms` (`+2.51`)** | Ring tax + `170.6 ns` DRAM |

---

## 5. Negative Results, Falsifications & Limitations

Recording falsified hypotheses is central to TrueLine methodology. We document eight concrete negative results and limitations:

1. **Naive `quantize_row_kq3s_64_ref` Quantizer:** In `ggml-quants.c:3532`, `quantize_row_kq3s_64_ref` sets `d = amax / 3.5f` over 64 weights with no clipping/MSE search and `UNUSED(quant_weights)` (ignoring imatrix weights). This limits `KQ3S_64` quality on both dense and MoE models until replaced with MSE-optimal scaling and importance weighting.
2. **Dense 7B `KLAT_E8_128` PPL Without Imatrix:** On `Qwen2.5-7B-Instruct` (`12×512` WikiText-2, zero imatrix), `KLAT_E8_128` (`W6-1 POLISH=1`) degrades PPL from `8.0978 ± 0.40350` (`Q4_K_M`, `4,460.45 MiB`) to **`17.4153 ± 1.01422`** (`+115%`) at `2,372.97 MiB`. While it outperforms byte-identical scalar `KQ2_128S` (`123,204.48 ± 9,066.60`) by **`7,074×`**, `17.42` PPL is not quality-preserving for general dense 7B deployment without imatrix or mixed-precision protection.
3. **Mamba-2 `ssm_in` / `ssm_out` Symmetric 3-Bit Collapse:** Quantizing all linear layers including Mamba-2 `ssm_in`/`ssm_out` to `KQ3S_64` (`M2_alllin`) collapses `Cascade-3` WikiText-2 PPL to **`897.8607 ± 77.3359`** (vs. `9.4855` `Q8_0_ref` and `10.9460` `M1.2_q50`). Even `M1.5_ssmq4` degrades sharply to `17.8009 ± 1.21344`.
4. **Comet Lake Compute-Bound E8 Decode:** Because Host B (`i9-10900`) lacks hardware `GFNI` and `AVX-VNNI`, software `vpshufb` E8 parity decode is compute-bound at **`12.7 GB/s`** IMC read (`12.71 / 12.35 GB/s` concurrent). Ironically, this bottleneck produces the best GPU coexistence numbers (`-0.30%` mean dip, `+4.7 ms` TTFT) simply because it leaves the IMC RPQ largely uncongested.
5. **`PREFETCHNTA` Regression:** Under BIOS-locked `MSR 0x1A4 = 0`, 1-line `PREFETCHNTA` (`W4-A/B1`) regressed concurrent GPU throughput to `79.67–79.92 c/s` (**`-7.63% / -7.34%`**) and CPU throughput to `7.42–7.50 c/s` by bypassing L2 AMP prefetching. Default remains `KETTLE_USE_NTA=0`.
6. **Gracemont E-Core Ring-Clock Tax:** Both live coexistence (`W6-C2_8E`: `-4.46%` GPU dip; `W6-C3_6E`: `-4.07%`) and the placebo ladder (`P5_seq_4E`: `105.1 ns` chase yet `+1.26 ms` GPU `ITL p95`; `P6_seq_8E`: `+2.51 ms`) falsify the hypothesis that E-cores are a free sidecar pool on Raptor Lake. Waking E-cores drops the shared uncore ring clock and increases GPU tail latency.
7. **8.0 GiB Swap Eviction Disclosure (30 GiB Hosts):** During the `Cascade-3` evaluation on both 30 GiB hosts, pre-existing/run-time swap eviction reached **`~8.0 GiB`** (`Host A`: `swap_start = 8,187.25 MiB`, `swap_end = 8,102.61 MiB`; `Host B`: `swap_start = 3,648.91 MiB`, `swap_end = 8,076.27 MiB`), and on Host B a subsequent `cfg2_kettle_5p_solo` window tripped the `80.0°C` watchdog (`82.0°C` package, `swap_delta_mib = 45.74 MiB`, `delta_throttle = 0`). Subsequent deployments enforce cgroup v2 `MemorySwapMax=0` to prevent silent paging.
8. **Wave 7 KV-QJL External Review Findings (Pre-Implementation):** External technical review of `research/wave7-kv-qjl-llama-integration.md` identified three blocking issues before implementation: (a) the **64K cumulative error bound** is overstated—the per-token `tau_log2` tail bound does not guarantee negligible cumulative output drift across 64K-token horizons; (b) for 3 concurrent sequences, the proposed **overlay ring length `768` is non-power-of-two**, breaking bitmask indexing (`& (cap - 1)`) and causing slot collisions; and (c) **generation-tag invalidation** must explicitly cover physical KV cell reuse, `seq_rm`/`seq_cp`/shift operations, and skipped overlay writes so stale FP16 values can never be served.

---

## 6. Reproducibility, Multi-ISA CI & Conclusion

All source code, `TrueLine` CLI tools, benchmarks, raw JSON artifacts, and the upstream-minimal `llama.cpp` patch are publicly released under the MIT License at [`https://github.com/cannitellinicholas-spec/usualkettle`](https://github.com/cannitellinicholas-spec/usualkettle). Multi-ISA GitHub Actions CI passes **`6/6` green at commit `0c6b977`**, including ASan/UBSan verification and `KETTLE_FORCE_AVX2=1` Comet Lake emulation.

UsualKettle demonstrates that harvesting idle desktop DDR4 bandwidth alongside an active 24 GB GPU is viable **only** when measured against physical hardware counters rather than naive assumptions. On Raptor Lake (`GFNI+AVX-VNNI`), `KLAT_E8_128 + R8K4 8×4 + TWOSTAGE_HEAD=1` reaches **`19.24 tok/s` (`36.20 GB/s` = `95.5%` DDR4-3200 peak, reconciled to `0.10%`)** on dense 7B and **`17.25 / 17.68 tok/s`** solo (`128.04 c/s` GPU `-5.83%` + `+12.98 c/s` CPU live) on `Cascade-3 30B-A3B M1.2_q50`. On Comet Lake pure AVX2, Kettle `4P` delivers **`+6.27 c/s` mean** concurrent 7B throughput with only **`-0.30%` mean GPU dip and `+4.7 ms` TTFT**. Remaining research priorities are replacing naive `quantize_row_kq3s_64_ref` with MSE/imatrix-aware scaling, preserving Mamba-2 `ssm_in`/`ssm_out` precision, and resolving the three Wave 7 KV-QJL review defects before merging long-context KV compression.

---

## Appendix A: Claim-Level Provenance & Artifact Paths

| Claim Group | Primary Repository Artifact | Verification Status |
|---|---|---|
| Dual-ISA build, CI `6/6` green, ASan/UBSan fixes | Commit `0c6b977`; `.github/workflows/ci.yml`; `src/engine/exotic_kernels.cpp`; `include/kettle/kv_flash_attn.hpp`; `tests/test_kettle_coop.cpp` | CI-verified (`6/6` green) |
| Dense 7B `uncore_imc` reconciliation (`19.24 t/s` → `36.20 GB/s`) | `research/cascade3-kq3s64-eval.json` (`qwen25_7b_imc_reconciliation`) | Hardware `uncore_imc_free_running` |
| Host A Dense 7B Wave 1–7, `R8K4 8×4`, `TS_HEAD=1`, Placebo Ladder | `README.md`; `docs/BENCHMARKS.md` (§1–§8) | Hardware measured, `0` greedy diff |
| Host B 4-config controlled matrix & Comet Lake validation | `README.md`; `docs/BENCHMARKS.md` (§9) | Hardware `uncore_imc` + RAPL + `nvidia-smi` |
| `Cascade-3 30B-A3B` PPL & dual-host live matrices | `research/cascade3-kq3s64-eval.json` | Hardware measured; `~8.0 GiB` swap disclosed |
| `quantize_row_kq3s_64_ref` limitation | `research/cascade3-kq3s64-eval.json` (`kq3s_64_quantizer_finding`) | Code audit (`ggml-quants.c:3532`) |
| Wave 7 KV-QJL review findings (3 blocking items) | `research/wave7-kv-qjl-llama-integration.md` (*External Review Notes*) | Pre-implementation review |
| `KettleFtzGuard`, WY/SSD, `coop_ring`, cold 128-exp MoE ring | `docs/BENCHMARKS.md` (§2–§4) | Hardware PMU + E2E tests |
