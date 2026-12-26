#pragma once

#include "kettle/kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kettle::exotic {

// ============================================================================
// 1. Fable's Zero-Bloat R8K4 GFNI+AVX-VNNI Tile Formats (3.25 / 2.125 bpw exact)
//    - 8 rows x 4 contiguous K per YMM (zero horizontal adds across entire GEMM!)
//    - 8 live int32 accumulators (eliminates 5-cycle vpdpbusd latency stall!)
//    - B=8 executes as two B=4 sweeps (zero register-move spills!)
//    - Requires M % 8 == 0, K % 64 == 0 (all Cascade-3 dims 2688/1856/3712 pass natively!).
// ============================================================================
enum class TileFormat {
    KQ3S_64,      // 3.250 bpw exact: uniform odd-sym {-7..+7}, 208 B / (8x64)
    KQ3C_64,      // 3.250 bpw exact: companded Laplacian {±5,±21,±41,±57}, +0.81 dB free!
    KQ2_128_SYM   // 2.125 bpw exact (2.1293 @ K=1856 w/ 64-tail): {±9,±31}, 2-uop decode!
};

struct alignas(32) ActTileR8K4 {
    std::vector<int8_t>  xq;   // K4-interleaved: [(k/4)*4*B + 4*t + (k%4)]
    std::vector<float>   xs;   // [n_blk64 * B]
    std::vector<int32_t> xzp;  // [n_blk64 * B] = zp * sum_q
    size_t K = 0;
    size_t B = 0;
};

void pack_act_r8k4(const float* x, size_t B, size_t K, int32_t zp, ActTileR8K4& out);
size_t packed_r8k4_bytes(TileFormat fmt, size_t M, size_t K);
void quantize_pack_r8k4(TileFormat fmt, const float* w_fp32, size_t M, size_t K, uint8_t* dst);
void gemm_r8k4(TileFormat fmt, KernelBackend backend,
               const uint8_t* packed_w, const ActTileR8K4& act,
               float* y, size_t M, size_t K, size_t B,
               HybridPool* pool = nullptr, bool prefill_mode = false);

// ============================================================================
// 2. Carbon 3's Split Heterogeneous R4K4 Dual-Dispatch (KQ3S 3.25 bpw)
//    Shared memory layout [m/4][k/64] feeding:
//      - Raptor Cove P-core: R8B4 256-bit YMM
//      - Gracemont E-core:   R4B2 native 128-bit XMM (0 vpshufb, 0 YMM cracking!)
// ============================================================================
size_t packed_r4k4_bytes(size_t M, size_t K);
void quantize_pack_r4k4(const float* w_fp32, size_t M, size_t K, uint8_t* dst);
void gemm_r4k4_kq3s_pcore_ref(const uint8_t* packed_w, const ActTileR8K4& act, float* y, size_t m0, size_t M, size_t K, size_t B);
void gemm_r4k4_kq3s_ecore_xmm(const uint8_t* packed_w, const ActTileR8K4& act, float* y, size_t m0, size_t M, size_t K, size_t B);

// ============================================================================
// 3. Zero-DRAM-LUT WHT-64 + 8D Gosset Lattice (KLAT_E8_GOSSET, 2.125 bpw G=128)
//    - 65,536 distinct 2*E8 points packed in 2 bytes / 8 weights (0 codebook regs!)
//    - Dual bit-identical decoders: GFNI parity (Raptor Lake) & nibble-parity LUT (Comet Lake)
// ============================================================================
void fwht64_fp32_avx2(const float* in, const float* signs_scaled, float* out);
void fwht64_int16_avx2(const int8_t* in, const int8_t* signs_pm1, int16_t* out);

size_t packed_e8_bytes(size_t M, size_t K);
void quantize_pack_e8_wht64(const float* w_fp32, const float* signs64, size_t M, size_t K, uint8_t* dst);
void dequant_e8_row_scalar(const uint8_t* row_src, size_t K, float* out_w);
void decode_e8_32w_scalar(const uint8_t* e8_8bytes, uint8_t* out32);
void decode_e8_32w_avx2_cometlake(const uint8_t* e8_8bytes, uint8_t* out32);
void decode_e8_32w_gfni(const uint8_t* e8_8bytes, uint8_t* out32);
void gemv_e8_wht64(KernelBackend backend, const uint8_t* packed_w, const int8_t* x_q8_rot,
                   float x_scale, const int32_t* x_sumq128, float* y, size_t M, size_t K,
                   HybridPool* pool = nullptr);

// ============================================================================
// 4. Astra's TC64-3 Register-Only Trellis Codec (2.052-2.056 bpw, 0 data-LUT loads)
//    edge = ((prev << 2) | sym) & 1023; z = (405*edge) & 1023; j = (z ^ (z>>4) ^ (z>>6)) & 15;
// ============================================================================
size_t packed_tc64_row_bytes(size_t K);
size_t packed_tc64_bytes(size_t M, size_t K);
void quantize_pack_tc64_wht64(const float* w_fp32, const float* signs64, size_t M, size_t K, uint8_t* dst);
void unpack_tc64_block_scalar(const uint8_t* p16, int8_t* out64);
void unpack_tc64_block_avx2(const uint8_t* p16, int8_t* out64);
void gemv_tc64_wht64(KernelBackend backend, const uint8_t* packed_w, const int16_t* x_wht16,
                     float x_scale, float* y, size_t M, size_t K,
                     HybridPool* pool = nullptr);


// ============================================================================
// 5. Wave 4 R8K4 8-Row-Tiled Micro-Kernels (KLAT_E8_GOSSET_R8K4 & TC64-3_R8K4)
//    - Zero inner-loop hsums, zero YMM spills, zero int8->int16 widening
//    - Uses DDR4 cyclic strip skew S=29 across worker_idx (0 B overhead)
//    - B=1,2,4,8 (B=8 executes as two L1-hot B=4 sweeps); M % 8 == 0, K % 64 == 0
// ============================================================================
void pack_act_r8k4_wht64(const float* x, const float* signs64, size_t B, size_t K, ActTileR8K4& out);

// KLAT_E8_GOSSET_R8K4: G=128 (2.125 bpw, 2.1293 @ K=1856) or G=64 (2.250 bpw)
size_t packed_e8_r8k4_bytes(size_t M, size_t K, size_t G = 128);
void quantize_pack_e8_r8k4_wht64(const float* w_fp32, const float* signs64,
                                 size_t M, size_t K, uint8_t* dst, size_t G = 128);
void dequant_e8_r8k4_scalar(const uint8_t* packed_w, size_t M, size_t K,
                            float* out_w_rot, size_t G = 128);
void gemm_e8_r8k4(KernelBackend backend, const uint8_t* packed_w, const ActTileR8K4& act,
                  float* y, size_t M, size_t K, size_t B, size_t G = 128,
                  HybridPool* pool = nullptr, bool prefill_mode = false);

// TC64-3_R8K4: 2.0528 bpw @ K=2688, 2.0555 bpw @ K=1856, 2.0512 bpw @ K=3712
size_t packed_tc64_r8k4_bytes(size_t M, size_t K);
void quantize_pack_tc64_r8k4_wht64(const float* w_fp32, const float* signs64,
                                   size_t M, size_t K, uint8_t* dst);
void dequant_tc64_r8k4_scalar(const uint8_t* packed_w, size_t M, size_t K, float* out_w_rot);
void gemm_tc64_r8k4(KernelBackend backend, const uint8_t* packed_w, const ActTileR8K4& act,
                    float* y, size_t M, size_t K, size_t B,
                    HybridPool* pool = nullptr, bool prefill_mode = false);

} // namespace kettle::exotic
