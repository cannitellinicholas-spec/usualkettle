# UsualKettle `llama.cpp` Engine Patch

[`usualkettle-ggml-intel-hybrid.patch`](usualkettle-ggml-intel-hybrid.patch) is a unified diff against **`llama.cpp` commit `358311e`** (`usualkettle-w4` branch through `c91aace`) adding:

- **Native sub-4-bit & Gosset E8 lattice GGML types (`144..148`):** `KQ3S_64`, `KQ2_64S`, `KQ2_128S`, `KLAT_E8_64`, `KLAT_E8_128` (`2.125 bpw` WHT-64 + 8D Gosset `2*E8`).
- **Fast O(1) AVX2/FMA SoA `KLAT_E8` quantizer (`e52feea`):** `10.5×` faster (`102.9 s → 9.7 s` on 7B / `8T`) with multi-shell coordinate-descent polish (`KETTLE_E8_POLISH=1`, cutting WikiText-2 PPL from `23.80 → 17.42` with zero imatrix).
- **Zero-hsum `R8K4` (`8×4`) `KLAT_E8` kernels (`23596ec`):** GFNI + VEX AVX-VNNI P-core YMM, Gracemont E-core XMM, pure-AVX2 Comet Lake fallback, and scalar reference — `2.96×` faster `pp44`, `8.4×` faster `pp512`, `69.0 ms` `pp4`, and `test-kettle-repack` parity test.
- **`Q6_K_8x8` x86 repacking (`18ed3fb`):** `118/118 MUL_MAT(q6_K)` passing (`1.07–1.23 TFLOPS` on `i9-13900KF`).
- **Two-stage certified output head (`e971f05` + `c91aace`):** Opt-in `KETTLE_TWOSTAGE_HEAD=1` (Stage-1 `R8K4` `8×4` `KLAT_E8_128` coarse scan + exact Stage-2 row verification, `0` greedy mismatches, `0.00%` prompt fallbacks, `3.93 ms` mean head).
- **Hybrid SSM / GDN optimizations (`fa63913`):** `KettleFtzGuard` (`0x8040` FTZ+DAZ; `FP_ASSIST.ANY` `3,805×` drop), Gated DeltaNet chunkwise WY (`2.32×`), Mamba-2 chunkwise SSD (`1.87×` / `2.39×` vs pre-FTZ).
- **GPU-coexistent runtime primitives:** Closed-loop `rdpmc` SQ pacer (`kettle_sq_pacer.h`), `WAITPKG` C0.1 + `SCM_RIGHTS` bimodal PLL CUDA quiet-gate (`kettle-gate.{h,cpp}`), `2 MiB`/`1 GiB` hugepage `ggml_aligned_malloc` (`ggml.c`), `KETTLE_TILE_STAGGER=1`, and opt-in `KETTLE_USE_NTA=0` default.
- **Speculative decoding (`df3fe5e`):** `--spec-type kettle-sam`, `TAG_SPEC_AVOID_DRAFT_REEVAL` (all 9 P0–P2 edge cases fixed), `Q8_1` pad4 tail, `Q4_K` pair8 `B=8`.
- **Wait-free Mode A SHM producer (`98d8dc5`):** Opt-in `--kettle-coop-shm` matching `include/kettle/coop_ring.hpp` (ABI v1, `754,688 B`, `SIGKILL`-safe).

## Apply & Build

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 358311e
git apply /path/to/usualkettle/patches/usualkettle-ggml-intel-hybrid.patch

# Native host (Raptor Lake / Alder Lake with GFNI + AVX-VNNI)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON
cmake --build build -j --target llama-quantize llama-server llama-bench llama-completion test-quantize-fns test-kettle-repack

# Comet Lake / portable x86-64-v3 (no GFNI / no AVX-VNNI / no AVX-512)
cmake -B build-cml -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_CPU_REPACK=ON \
  -DCMAKE_C_FLAGS="-march=x86-64-v3 -Wa,-mbranches-within-32B-boundaries" \
  -DCMAKE_CXX_FLAGS="-march=x86-64-v3 -Wa,-mbranches-within-32B-boundaries"
cmake --build build-cml -j --target llama-quantize llama-server llama-bench llama-completion test-quantize-fns test-kettle-repack
```

## Quick Run (`KLAT_E8_128` + Two-Stage Certified Head)

```bash
./build/bin/llama-quantize --allow-requantize Qwen2.5-7B-Instruct-Q4_K_M.gguf Qwen2.5-7B-KLAT_E8_128.gguf KLAT_E8_128 8
KETTLE_TWOSTAGE_HEAD=1 ./build/bin/llama-completion -m Qwen2.5-7B-KLAT_E8_128.gguf -t 8 --temp 0 -n 128 -p "Explain dual-channel DDR4 bank-group interleaving."
```
