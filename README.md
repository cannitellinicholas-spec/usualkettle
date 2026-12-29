# UsualKettle v2.5 · CPU experiments

[Lab results, controls and limitations](docs/EXPERIMENTS.md) · [Stable v2.5](https://github.com/cannitellinicholas-spec/usualkettle/tree/release/v2.5)

The M06 CPU profile uses the tested native engine. Keep the separate mixed-precision pilot disabled after its failed copy task.

[Simultaneous generation and protection](docs/COEXIST.md) · [M06 service settings](docs/M06-SERVICE.md) · [Exact Python parameter edits](docs/PARAMETER-RENAME.md) · [Runtime architecture](docs/RELEASE-2.5.md) · [Build the engine](engine/README.md) · [Linux comparisons](docs/LINUX-2.5.md) · [264 engineering decisions](docs/AGY-264.md)

Earlier benchmarks below describe their original builds.

[![CI](https://github.com/cannitellinicholas-spec/usualkettle/actions/workflows/ci.yml/badge.svg)](https://github.com/cannitellinicholas-spec/usualkettle/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)
![Zero Dependencies](https://img.shields.io/badge/deps-zero-success.svg)
![Intel 10th-14th Gen](https://img.shields.io/badge/Intel-10th--14th%20Gen%20(Dual--ISA)-0071C5.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**Put the kettle on. Gen while you gen.**  
UsualKettle is a zero-dependency C++20 **GPU-coexistent Intel 10th–14th Gen CPU sidecar inference runtime, dual-ISA sub-4-bit & hybrid SSM kernel engine, two-stage certified output head, wait-free GPU↔CPU SHM cooperation layer, and hardware roofline auto-tuner (`TrueLine`)** — serving a second LLM on your idle DDR4/DDR5 bus (`:18082`) while your primary GPU server (`:18081`) runs on GDDR6X.

Most desktop LLM rigs leave **10–24 Intel cores and 25–80 GB/s of DRAM bandwidth idle** during GPU inference because naive CPU servers spin every thread (`--poll 50`), saturate the Integrated Memory Controller (IMC) Read Pending Queue past Little's-Law BDP, wake Gracemont E-cores that pull the uncore ring clock down, and contend with PCIe DMA. UsualKettle isolates, repacks, and paces the CPU memory bus so you extract real concurrent 7B capacity with minimal GPU penalty.

---

## Key Verified Results

### 1. 4-Config Controlled Matrix — Comet Lake `i9-10900` (Pure AVX2, `43.78 GB/s`) + RTX 3090 24 GB

Measured over matched `15 s` SSE windows (`2 s` warmup), `5×` cold-prefix TTFT requests (`cache_prompt: false`), hardware `perf stat uncore_imc/{data_reads,data_writes}` DRAM bandwidth, hardware RAPL `power/energy-pkg/`, and `nvidia-smi power.draw`. Primary GPU (`:18081`) runs a 30B MoE `Q4_K` server untouched (`PID` & `starttime` verified); CPU sidecar (`:18082`) serves `Qwen2.5-7B-Instruct`. RAPL (`65W/224W`) and BIOS fan auto (`pwm3_enable=2`) untouched; `0` thermal throttles.

| Execution Mode | GPU `:18081` (`chunks/s`) | GPU `Δ` vs Solo | GPU TTFT (mean / p95) | CPU `:18082` (`chunks/s`) | HW IMC DRAM BW | Power (`CPU` / `GPU` / `Tot`) | Eff. (`c/s/W`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Config 3: RTX 3090 alone** *(3 interleaved runs)* | **`44.80`** (`44.67–44.93`) | `0.00%` | **`352.4 / 359.2 ms`** | off | `1.10 GB/s` | `29.7` / `343.6` / `373.2 W` | `0.1200` |
| **Config 1: Stock `llama.cpp` `358311e` CPU (`Q4_K_M`, 5T)** | off | — | — | `7.07` | `30.09 GB/s` | `75.4` / `99.3` / `174.7 W` | `0.0405` |
| **Config 2: Kettle CPU (`4P`, `KLAT_E8_128` + `TS_HEAD=1`)** | off | — | — | `6.93` | `13.27 GB/s` | `80.7` / `98.5` / `179.2 W` | `0.0387` |
| **Config 4A: RTX 3090 + Kettle `4P` (`r1` / `r2`)** | **`44.73` / `44.60`** | **`-0.16%` / `-0.45%`** | **`357.1 / 360.5 ms`** (`+4.7 ms`) | **`+6.33` / `+6.20`** | **`12.71` / `12.35 GB/s`** | `64.9` / `341.6` / **`406.5 W`** | **`0.1253`** (`+4.4%`) |
| *Control: RTX 3090 + Naive Stock `358311e` (`Q4_K_M`, `-t 10`)* | `43.07` | **`-3.86%`** | `382.7 / 394.7 ms` (`+30.3 ms`) | `+8.00` | `33.97 GB/s` | `64.7` / `340.6` / `405.3 W` | `0.1260` |

- **Takeaway:** On `i9-10900` + RTX 3090, Kettle `4P` (`--poll 0`, `nice 15`, `taskset -c 1-4`, `KETTLE_TWOSTAGE_HEAD=1`) extracts **`+6.27 tok/s`** of independent 7B inference for **`+33 W` extra system power**, with **`-0.30%` mean GPU throughput loss** (`12.9×` smaller dip than naive stock `-t 10`) and **`+4.7 ms` GPU TTFT** (`6.4×` smaller TTFT hit than naive stock).
- **Honest ISA note:** Comet Lake lacks hardware `GFNI` and `AVX-VNNI`, so `KLAT_E8_128`'s software `vpshufb` E8 parity decode is compute-bound at `12.7 GB/s` IMC read (`11.91 tok/s` `8P` `tg128` vs Stock `8.65 tok/s` = **`+37.7%`**). On **Raptor Lake** (hardware `GFNI` + `AVX-VNNI`), `KLAT_E8_128` saturates DDR4-3200 cleanly to **`19.24 tok/s`**!

### 2. Wave 7 `R8K4 8×4` + Two-Stage Certified Output Head (`i9-13900KF`, DDR4-3200 `37.92 GB/s`)

| Metric (`Qwen2.5-7B-Instruct` `KLAT_E8_128`, `2,372.97 MiB` / `2.6138 BPW`) | Old `4x32` (`e52feea`) | `R8K4 8×4` (`23596ec`) | **`R8K4 8×4` + `TWOSTAGE_HEAD=1` (`c91aace`)** | Gain |
|---|---:|---:|---:|---:|
| **`8P` real prompt (`127 tok`, `llama-completion`)** | — | — | **`19.24 tok/s`** (`51.99 ms/tok`, `3.925 ms` head) | `155.68 tok/s` prefill |
| **`4P` real prompt (`127 tok`, `llama-completion`)** | `11.86 tok/s` (`84.29 ms`) | `15.75 tok/s` (`63.49 ms`) | **`18.79 tok/s`** (`53.23 ms/tok`, `4.058 ms` head) | **`+58.4%` (`1.58×`)** |
| **`4P` / `8P` `tg128` (`llama-bench`)** | `12.16` / `16.27 tok/s` | `15.83` / `16.44 tok/s` | **`18.34` / `18.73 tok/s`** | **`+50.8%`** / **`+15.1%`** |
| **`4P` `pp4` (`B=4` spec verify) / `pp44` / `pp512`** | `~118 ms` / `33.8` / `11.8 t/s` | **`69.0 ms`** / **`99.98`** / **`99.41 t/s`** | — | **`2.96×` `pp44` / `8.4×` `pp512`** |
| **Greedy parity (`128 tok`, exact `Q6_K` head)** | — | — | **`0` byte diff, `0.00%` fallbacks (`66.43` mean rows)** | **100% Exact** |

### 3. Wave 1–6 Highlights (`i9-13900KF` DDR4-3200 + RTX 3090 Ti 24 GB)

| Milestone / Subsystem | GPU Concurrent (`:18081`, vs `86.25` solo) | CPU Sidecar (`:18082`) | Key Engineering Detail |
|---|---:|---:|---|
| **`KLAT_E8_128` Live Dual-Bus** (`2.6138 BPW`, zero imatrix) | `82.00` (**`-4.93%`**) | **`14.17` solo / `14.50` conc** (`+82.8%` vs R1) | WHT-64 + 8D Gosset `2*E8` (`0` DRAM LUTs); `52→53°C` |
| **`KLAT_E8_128` + `rdpmc 12%` + Gate (`4P` / `3P` / `2P`)** | `82.67` (`-4.06%`) / `83.08` (`-3.30%`) / **`83.50` (`-3.19%`)** | `11.83` / `8.17` / `5.50` | True `rdpmc` (`cfg=0x820`) + `UMWAIT` gate + `100%` `2 MiB` THP |
| **`W6-1` O(1) AVX2/FMA `KLAT_E8` Quantizer** | — | **`102.94 s → 9.69 s` (`10.6×`)** | Multi-shell CD polish (`KETTLE_E8_POLISH=1`), `2,372.97 MiB` |
| **Same-Size Coherence Cliff (`KLAT_E8_128` vs `KQ2_128S`)** | `82.00` vs `81.17` | **`17.42 PPL`** vs **`123,204.48 PPL`** (**`7,074×`**) | WikiText-2 (`12×512`), zero imatrix, identical `2,372.97 MiB` |
| **`Q4_K_M + Q6_K_8x8` x86 Repack** | `82.25` (`-4.55%`) | **`8.42` solo / `8.42` conc** | `118/118 MUL_MAT` pass, `1.07–1.23 TFLOPS` |
| **`kettle-bench` Cold 128-Expert MoE Ring** | — | **`KQ3S_64_R8K4 B=8`: `36.36 GB/s (97.56% roof)`** | `161.8–247.4 MiB` ring (`> 2×` SRAM), `0%` weight reuse |
| **`KettleFtzGuard` (`0x8040` FTZ+DAZ) & Hybrid SSM** | — | GDN WY **`2.32×`**, Mamba-2 SSD **`1.87×`** (`2.39×` pre-FTZ) | `FP_ASSIST.ANY` **`1.19B → 313K` (`3,805×` drop)**, IPC **`0.39 → 3.74`** |
| **`Mode A coop_ring` (Wait-Free SHM, ABI v1 `754,688 B`)** | `0` stalls / `0` torn | IPC+verify **`p50 = 0.45 µs`** (`p95 = 1.85 µs`) | `SIGKILL`-safe (`pre=200, post=0, torn=0`) |
| **`PREFETCHNTA` Honest Falsification** | `-7.54%` / `-7.63%` | `7.58` | Bypassed L2 AMP under locked `MSR 0x1A4=0` → **`KETTLE_USE_NTA=0`** |

Full methodology, raw tables, Comet Lake `kettle-bench`/`kettle-tune` outputs, Cascade-3 30B-A3B `KQ3S_64` + `uncore_imc` reconciliation, and falsification logs: **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

**Papers & write-ups:**
- **[Technical Paper (`docs/TECHNICAL_PAPER.md`)](docs/TECHNICAL_PAPER.md)** — full manuscript with architecture, proofs, dual-host matrices, and negative results ([web version](https://usual.works/research/usualkettle-paper))
- **[Plain-English Guide (`docs/PLAIN_ENGLISH.md`)](docs/PLAIN_ENGLISH.md)** — accessible overview of how UsualKettle works ([web version](https://usual.works/research/usualkettle))

<table>
  <tr>
    <td><img src="docs/charts/roofline_3host.svg" alt="TrueLine 3-Host DDR4 Roofline & Flex-Mode Discovery" width="450"/></td>
    <td><img src="docs/charts/cold_moe_ring.svg" alt="DRAM-Cold 128-Expert MoE Ring & Sub-4-Bit Kernels" width="450"/></td>
  </tr>
  <tr>
    <td><img src="docs/charts/gdn_43_speedups.svg" alt="GATED_DELTA_NET Speedups & Write-Free Speculative Rollback" width="450"/></td>
    <td><img src="docs/charts/dualbus_pareto.svg" alt="Dual-Bus SSE Coexistence Pareto" width="450"/></td>
  </tr>
</table>

---

## Quickstart (Zero External Dependencies)

### 1. Native or Portable Multi-ISA Build (`Linux` & `macOS`)

```bash
# Native host build (auto-enables Linux io_uring if liburing is installed; pread fallback otherwise)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Portable 10th-14th Gen x86_64 fleet build (Comet Lake AVX2 safe + runtime GFNI/AVX-VNNI/WAITPKG dispatch)
cmake -B build-v3 -DCMAKE_BUILD_TYPE=Release \
  -DKETTLE_NATIVE=OFF -DCMAKE_CXX_FLAGS="-march=x86-64-v3"
cmake --build build-v3 -j
KETTLE_FORCE_AVX2=1 ctest --test-dir build-v3 --output-on-failure
```

### 2. TrueLine CLI (`doctor` / `tune` / `top`) & Benchmarks

```bash
python3 tools/kettle_cli.py selftest
python3 tools/kettle_cli.py doctor
./build/kettle-tune --out configs/local-host.toml
./build/kettle-bench --peak-gbps 37.27 --pe-ratio 2.38 --thermal-abort 78.0
```

### 3. Apply `usualkettle-ggml-intel-hybrid.patch` to `llama.cpp`

See **[`patches/README.md`](patches/README.md)** for full details and Comet Lake / Raptor Lake CMake flags.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 358311e
git apply /path/to/usualkettle/patches/usualkettle-ggml-intel-hybrid.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON
cmake --build build -j --target llama-quantize llama-server llama-bench llama-completion test-kettle-repack

./build/bin/llama-quantize --allow-requantize Qwen2.5-7B-Instruct-Q4_K_M.gguf Qwen2.5-7B-KLAT_E8_128.gguf KLAT_E8_128 8
KETTLE_TWOSTAGE_HEAD=1 /path/to/usualkettle/build/kettle-serve \
  --config /path/to/usualkettle/configs/presets/i9-13900kf-ddr4-3200.toml \
  --server-bin ./build/bin/llama-server \
  --model Qwen2.5-7B-KLAT_E8_128.gguf
```

### 4. Running CPU and GPU inference together on Linux

The [resident inference guide](docs/RESIDENT_INFERENCE.md) covers host RAM budgeting, systemd profiles and a read-only check for swap and model file re-reads during simultaneous decoding.

### 5. Testing inference changes

The [inference testing guide](docs/VERIFIED_INFERENCE.md) covers the opt-in router and response guard, exact masked scoring, the KQ3S follow-up patch and the offline prompt replay tool.

## Contributing & License

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Released under the **MIT License** — see [`LICENSE`](LICENSE).
