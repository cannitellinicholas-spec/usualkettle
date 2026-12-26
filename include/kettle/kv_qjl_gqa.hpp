#pragma once
#include "kettle/kv_flash_attn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle {

// ============================================================================
// W6-5: Sub-2-Bit Effective WHT-128 + 1-Bit Orthogonal QJL KV-Cache
//       & GQA Register-Blocked CPU FlashAttention (1:7, 1:8, 1:16)
//
// Formats (self-contained at QK = 128, compatible with d = 128 & d = 256):
//   - KvKeyKq2Qjl128Block : 54 B / 128 dims (3.375 bpw) -> WHT-128 2-bit asym
//                           LS-optimal K + 1-bit orthogonal WHT-QJL residual
//   - KvKeyKq1Qjl128Block : 38 B / 128 dims (2.375 bpw) -> WHT-128 1-bit asym
//                           K + 1-bit orthogonal WHT-QJL residual (TurboQuant-2b)
//   - KvValKq2Block128    : 36 B / 128 dims (2.250 bpw) -> WHT-128 2-bit asym
//                           LS-optimal V (zero LUTs, pure affine d*q + m)
// ============================================================================

inline constexpr uint32_t kQjlBlockDim = 128;

// Three balanced (64 +1, 64 -1), low-coherence (max |H_128 * s| = 24) Rademacher diagonals
// for R_K = H_128 D_K / sqrt(128), R_V = H_128 D_V / sqrt(128), S = H_128 D_QJL / sqrt(128).
alignas(32) inline constexpr float kWht128SignK[128] = {
    -1.f,-1.f, 1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,
    -1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f,
     1.f, 1.f, 1.f, 1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f,
    -1.f,-1.f,-1.f, 1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f,-1.f,
     1.f,-1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f,-1.f,-1.f,
     1.f,-1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f,
    -1.f,-1.f,-1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f,
     1.f, 1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f, 1.f
};

alignas(32) inline constexpr float kWht128SignV[128] = {
    -1.f,-1.f, 1.f,-1.f, 1.f, 1.f,-1.f, 1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f,
    -1.f, 1.f,-1.f,-1.f, 1.f,-1.f,-1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f,
     1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f,-1.f, 1.f,-1.f,-1.f,-1.f,
     1.f, 1.f, 1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f,
    -1.f,-1.f, 1.f,-1.f, 1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f,
    -1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f,-1.f,-1.f,-1.f,-1.f, 1.f,
     1.f,-1.f, 1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f,-1.f, 1.f, 1.f, 1.f,-1.f,-1.f, 1.f,
     1.f,-1.f, 1.f,-1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f
};

alignas(32) inline constexpr float kWht128SignQjl[128] = {
    -1.f, 1.f,-1.f, 1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f, 1.f,-1.f,-1.f,
     1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f, 1.f,-1.f, 1.f, 1.f,
     1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f,-1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f,-1.f,
    -1.f, 1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f, 1.f,-1.f,-1.f, 1.f, 1.f, 1.f, 1.f,-1.f,
     1.f,-1.f, 1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f,
    -1.f,-1.f,-1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f, 1.f,-1.f, 1.f, 1.f,-1.f, 1.f, 1.f,
    -1.f, 1.f, 1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f,-1.f,-1.f, 1.f,-1.f,-1.f,-1.f,
     1.f,-1.f,-1.f, 1.f, 1.f,-1.f, 1.f,-1.f, 1.f, 1.f,-1.f,-1.f,-1.f,-1.f, 1.f,-1.f
};

// 54 B / 128 dims (3.375 bpw): WHT-128 rotated 2-bit asym K + 1-bit orth WHT-QJL residual
struct KvKeyKq2Qjl128Block {
    uint16_t d_fp16;       // 2-bit asymmetric LS-optimal step Delta_k
    uint16_t m_fp16;       // 2-bit asymmetric LS-optimal min  m_k
    uint16_t alpha_fp16;   // Unbiased orth-QJL residual scale: ||r_k||_2^2 / ||S r_k||_1
    uint8_t  qs[32];       // 4 x 8B sub-blocks (32 dims each): byte r holds {r, r+8, r+16, r+24}
    uint8_t  qjl_bits[16]; // 128 bits LSB-first: bit i == 1 iff (S @ r_k)[i] >= 0
};
static_assert(sizeof(KvKeyKq2Qjl128Block) == 54, "KvKeyKq2Qjl128Block must be 54 bytes");

// 38 B / 128 dims (2.375 bpw): WHT-128 rotated 1-bit asym K + 1-bit orth WHT-QJL residual
struct KvKeyKq1Qjl128Block {
    uint16_t d_fp16;       // 1-bit asymmetric step (m1 - m0)
    uint16_t m_fp16;       // 1-bit asymmetric lower centroid m0
    uint16_t alpha_fp16;   // Unbiased orth-QJL residual scale: ||r_k||_2^2 / ||S r_k||_1
    uint8_t  k1_bits[16];  // 128 bits LSB-first: 1-bit primary quantizer codes in {0, 1}
    uint8_t  qjl_bits[16]; // 128 bits LSB-first: 1-bit QJL residual sign(S @ r_k)
};
static_assert(sizeof(KvKeyKq1Qjl128Block) == 38, "KvKeyKq1Qjl128Block must be 38 bytes");

// 36 B / 128 dims (2.250 bpw): WHT-128 rotated 2-bit asym V (zero LUTs, pure affine d*q + m)
struct KvValKq2Block128 {
    uint16_t d_fp16;       // 2-bit asymmetric LS-optimal step Delta_v
    uint16_t m_fp16;       // 2-bit asymmetric LS-optimal min  m_v
    uint8_t  qs[32];       // 4 x 8B sub-blocks (32 dims each): byte r holds {r, r+8, r+16, r+24}
};
static_assert(sizeof(KvValKq2Block128) == 36, "KvValKq2Block128 must be 36 bytes");

enum class KvQjlKeyFmt : uint8_t { KQ2_QJL128 = 0, KQ1_QJL128 = 1 };
enum class QjlScaleMode : uint8_t { UnbiasedL2L1 = 0, UnbiasedPiL2 = 1, MmseL1 = 2 };
enum class QjlDotMode : uint8_t { Auto = 0, GfniVnni = 1, Avx2Int8 = 2, Avx2BitSlicePopcnt = 3, ScalarPopcnt64 = 4 };

// L1d-resident pre-rotated & pre-quantized 128-dim query block for one GQA query head.
// Scales already embed log2(e) / sqrt(head_dim). Holds BOTH 8-bit u_q (GFNI+VNNI / AVX2)
// AND 5-bit two's-complement bit-sliced u_q (AVX2 nibble-POPCNT / hardware POPCNT64).
struct alignas(64) KvQjlQueryBlock128 {
    alignas(32) int8_t   q_rot_s8[128];   // symmetric int8(R_K q)
    alignas(32) int8_t   u_qjl_s8[128];   // symmetric int8(S R_K q)
    alignas(16) uint64_t u_planes[5][2];  // 5 signed bitplanes of q5(S R_K q) in [-15..+15]
    float   scale_k;                      // sc(q_rot) * log2(e) / sqrt(d_h)
    float   scale_u;                      // sc(u_qjl) * log2(e) / sqrt(d_h)
    float   scale_u5;                     // sc(u_5b)  * log2(e) / sqrt(d_h)
    int32_t sum_q;                        // sum(q_rot_s8[0..127]) for asymmetric m_k term
    int32_t sum_u;                        // sum(u_qjl_s8[0..127]) for z = 2*b - 1 correction
    int32_t sum_u5;                       // sum(u_5b[0..127])     for z = 2*b - 1 correction
    uint32_t pad[6];
};
static_assert(sizeof(KvQjlQueryBlock128) == 384, "KvQjlQueryBlock128 must be 6 cache lines (384 B)");

// Decoupled SoA paged KV head for WHT+QJL compressed arenas (128 or 256 head_dim).
struct KvQjlPagedHead {
    uint32_t        head_dim;       // 128 or 256 (multiple of 128)
    uint32_t        n_hot_pages;    // [0 .. n_hot_pages) L2/L3-pinned Hot tier
    uint32_t        n_total_pages;  // [n_hot_pages .. n_total_pages) ColdDram tier
    const uint8_t*  k_arena;        // contiguous [n_total_pages * 64 * k_tok_stride]
    const uint8_t*  v_arena;        // separate SoA arena for 0-fetch Cold-V skipping
    KvPageMeta*     meta;           // [n_total_pages]
    uint32_t        k_tok_stride;   // (d/128) * (54 for KQ2_QJL128 | 38 for KQ1_QJL128)
    uint32_t        v_tok_stride;   // (d/128) * 36 (KvValKq2Block128)
    KvQjlKeyFmt     k_fmt;
};

// ============================================================================
// 1. Portable + AVX2 WHT-128 Orthogonal Rotation Helpers
// ============================================================================

inline void fwht128_scalar(float* x, const float* pre_sign, const float* post_sign) {
    if (pre_sign) {
        for (int i = 0; i < 128; ++i) x[i] *= pre_sign[i];
    }
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) {
        float v = x[i] * kInvSqrt128;
        if (post_sign) v *= post_sign[i];
        x[i] = v;
    }
}

inline void fwht128_fast(float* x, const float* pre_sign, const float* post_sign) {
#if !defined(KETTLE_QJL_FORCE_SCALAR) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    fwht_inplace_avx2(x, 128, pre_sign, post_sign);
#else
    fwht128_scalar(x, pre_sign, post_sign);
#endif
}

// ============================================================================
// 2. WHT-128 Asymmetric 2-Bit LS-Optimal + 1-Bit Orthogonal QJL Quantizers
// ============================================================================

namespace detail {

inline void pack_kq2_128_planar(const uint8_t q[128], uint8_t dst[32]) {
    std::memset(dst, 0, 32);
    for (int sub = 0; sub < 4; ++sub) {
        for (int j = 0; j < 4; ++j) {
            for (int r = 0; r < 8; ++r) {
                const uint8_t code = static_cast<uint8_t>(q[sub * 32 + j * 8 + r] & 3u);
                dst[sub * 8 + r] |= static_cast<uint8_t>(code << (2 * j));
            }
        }
    }
}

inline void pack_1bit_128(const float v[128], uint8_t bits[16]) {
    std::memset(bits, 0, 16);
    for (int i = 0; i < 128; ++i) {
        if (v[i] >= 0.0f) {
            bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        }
    }
}

// Variance-optimal clipped 2-bit asymmetric affine quantizer with 2-step exact LS refinement.
// Produces q[i] in {0,1,2,3} with ZERO LUTs, zero-mean residual, and <x_hat, r> = 0.
inline void fit_kq2_asym_ls_128(const float x[128], uint8_t q_out[128],
                                float& d_out, float& m_out, float x_hat[128]) {
    double sum = 0.0;
    for (int i = 0; i < 128; ++i) sum += static_cast<double>(x[i]);
    const double mu = sum * (1.0 / 128.0);
    double var = 0.0;
    for (int i = 0; i < 128; ++i) {
        const double diff = static_cast<double>(x[i]) - mu;
        var += diff * diff;
    }
    const double sd = std::sqrt(var * (1.0 / 128.0));
    if (sd < 1e-12) {
        std::memset(q_out, 0, 128);
        d_out = 0.0f;
        m_out = fp16_to_fp32(fp32_to_fp16(static_cast<float>(mu)));
        for (int i = 0; i < 128; ++i) x_hat[i] = m_out;
        return;
    }

    double delta = 0.9957 * sd;
    double m = mu - 1.5 * delta;
    for (int iter = 0; iter < 2; ++iter) {
        const double inv = 1.0 / std::max(delta, 1e-12);
        double sq = 0.0, sq2 = 0.0, sxq = 0.0;
        for (int i = 0; i < 128; ++i) {
            const int qi = std::clamp(static_cast<int>(std::lrint((static_cast<double>(x[i]) - m) * inv)), 0, 3);
            q_out[i] = static_cast<uint8_t>(qi);
            const double qf = static_cast<double>(qi);
            sq  += qf;
            sq2 += qf * qf;
            sxq += static_cast<double>(x[i]) * qf;
        }
        const double denom = 128.0 * sq2 - sq * sq;
        if (denom > 1e-9) {
            delta = std::max((128.0 * sxq - sq * sum) / denom, 1e-12);
            m = (sum - delta * sq) * (1.0 / 128.0);
        }
    }
    // Snap to exact FP16 decoded scale/min so residual r_k reflects ACTUAL dequantized values.
    const uint16_t d_h = fp32_to_fp16(static_cast<float>(delta));
    const uint16_t m_h = fp32_to_fp16(static_cast<float>(m));
    d_out = fp16_to_fp32(d_h);
    m_out = fp16_to_fp32(m_h);
    const float inv_dec = (d_out > 1e-12f) ? (1.0f / d_out) : 0.0f;
    for (int i = 0; i < 128; ++i) {
        const int qi = std::clamp(static_cast<int>(std::lrintf((x[i] - m_out) * inv_dec)), 0, 3);
        q_out[i] = static_cast<uint8_t>(qi);
        x_hat[i] = m_out + d_out * static_cast<float>(qi);
    }
}

inline float compute_qjl_alpha(const float r[128], const float sr[128], QjlScaleMode mode) {
    double r_norm2 = 0.0;
    double sr_l1   = 0.0;
    for (int i = 0; i < 128; ++i) {
        r_norm2 += static_cast<double>(r[i]) * static_cast<double>(r[i]);
        sr_l1   += std::fabs(static_cast<double>(sr[i]));
    }
    if (r_norm2 < 1e-24 || sr_l1 < 1e-12) return 0.0f;
    if (mode == QjlScaleMode::UnbiasedL2L1) {
        return static_cast<float>(r_norm2 / sr_l1);
    }
    if (mode == QjlScaleMode::UnbiasedPiL2) {
        constexpr double kSqrtPiOver256 = 0.11077836568159503;
        return static_cast<float>(kSqrtPiOver256 * std::sqrt(r_norm2));
    }
    return static_cast<float>(sr_l1 * (1.0 / 128.0));
}

} // namespace detail

inline void quantize_key_kq2_qjl_128(
    const float*         k_src128,
    const float*         mu_128,
    const float*         sign_k,
    const float*         sign_qjl,
    KvKeyKq2Qjl128Block& dst,
    QjlScaleMode         scale_mode = QjlScaleMode::UnbiasedL2L1)
{
    alignas(32) float k_rot[128];
    for (int i = 0; i < 128; ++i) {
        k_rot[i] = mu_128 ? (k_src128[i] - mu_128[i]) : k_src128[i];
    }
    fwht128_fast(k_rot, sign_k ? sign_k : kWht128SignK, nullptr);

    uint8_t q[128];
    alignas(32) float k_hat[128];
    float d_dec = 0.0f, m_dec = 0.0f;
    detail::fit_kq2_asym_ls_128(k_rot, q, d_dec, m_dec, k_hat);

    dst.d_fp16 = fp32_to_fp16(d_dec);
    dst.m_fp16 = fp32_to_fp16(m_dec);
    detail::pack_kq2_128_planar(q, dst.qs);

    alignas(32) float r[128];
    alignas(32) float sr[128];
    for (int i = 0; i < 128; ++i) {
        r[i]  = k_rot[i] - k_hat[i];
        sr[i] = r[i];
    }
    fwht128_fast(sr, sign_qjl ? sign_qjl : kWht128SignQjl, nullptr);
    dst.alpha_fp16 = fp32_to_fp16(detail::compute_qjl_alpha(r, sr, scale_mode));
    detail::pack_1bit_128(sr, dst.qjl_bits);
}

inline void quantize_key_kq1_qjl_128(
    const float*         k_src128,
    const float*         mu_128,
    const float*         sign_k,
    const float*         sign_qjl,
    KvKeyKq1Qjl128Block& dst,
    QjlScaleMode         scale_mode = QjlScaleMode::UnbiasedL2L1)
{
    alignas(32) float k_rot[128];
    for (int i = 0; i < 128; ++i) {
        k_rot[i] = mu_128 ? (k_src128[i] - mu_128[i]) : k_src128[i];
    }
    fwht128_fast(k_rot, sign_k ? sign_k : kWht128SignK, nullptr);

    double sum = 0.0;
    for (int i = 0; i < 128; ++i) sum += static_cast<double>(k_rot[i]);
    const float mu = static_cast<float>(sum * (1.0 / 128.0));

    double s0 = 0.0, s1 = 0.0;
    int c0 = 0, c1 = 0;
    std::memset(dst.k1_bits, 0, 16);
    for (int i = 0; i < 128; ++i) {
        if (k_rot[i] >= mu) {
            dst.k1_bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
            s1 += static_cast<double>(k_rot[i]);
            ++c1;
        } else {
            s0 += static_cast<double>(k_rot[i]);
            ++c0;
        }
    }
    const float m0 = (c0 > 0) ? static_cast<float>(s0 / c0) : mu;
    const float m1 = (c1 > 0) ? static_cast<float>(s1 / c1) : mu;
    dst.d_fp16 = fp32_to_fp16(m1 - m0);
    dst.m_fp16 = fp32_to_fp16(m0);
    const float d_dec = fp16_to_fp32(dst.d_fp16);
    const float m_dec = fp16_to_fp32(dst.m_fp16);

    alignas(32) float r[128];
    alignas(32) float sr[128];
    for (int i = 0; i < 128; ++i) {
        const float b = static_cast<float>((dst.k1_bits[i >> 3] >> (i & 7)) & 1u);
        r[i]  = k_rot[i] - (m_dec + d_dec * b);
        sr[i] = r[i];
    }
    fwht128_fast(sr, sign_qjl ? sign_qjl : kWht128SignQjl, nullptr);
    dst.alpha_fp16 = fp32_to_fp16(detail::compute_qjl_alpha(r, sr, scale_mode));
    detail::pack_1bit_128(sr, dst.qjl_bits);
}

inline void quantize_val_kq2_128(
    const float*      v_src128,
    const float*      sign_v,
    KvValKq2Block128& dst)
{
    alignas(32) float v_rot[128];
    std::memcpy(v_rot, v_src128, 128 * sizeof(float));
    fwht128_fast(v_rot, sign_v ? sign_v : kWht128SignV, nullptr);

    uint8_t q[128];
    alignas(32) float v_hat[128];
    float d_dec = 0.0f, m_dec = 0.0f;
    detail::fit_kq2_asym_ls_128(v_rot, q, d_dec, m_dec, v_hat);
    dst.d_fp16 = fp32_to_fp16(d_dec);
    dst.m_fp16 = fp32_to_fp16(m_dec);
    detail::pack_kq2_128_planar(q, dst.qs);
}

inline void prepare_qjl_queries(
    const float*        q_fp32,
    uint32_t            head_dim,
    int                 G,
    float               attn_scale,
    const float*        sign_k,
    const float*        sign_qjl,
    KvQjlQueryBlock128* out_q)
{
    const uint32_t nblk = head_dim / 128;
    const float log2_scale = attn_scale * 1.4426950408889634f;
    const float* sk = sign_k ? sign_k : kWht128SignK;
    const float* sq = sign_qjl ? sign_qjl : kWht128SignQjl;

    alignas(32) float q_rot[128];
    alignas(32) float u_qjl[128];

    for (int g = 0; g < G; ++g) {
        for (uint32_t b = 0; b < nblk; ++b) {
            KvQjlQueryBlock128& qb = out_q[static_cast<size_t>(g) * nblk + b];
            std::memcpy(q_rot, q_fp32 + static_cast<size_t>(g) * head_dim + b * 128, 128 * sizeof(float));
            fwht128_fast(q_rot, sk, nullptr);
            std::memcpy(u_qjl, q_rot, 128 * sizeof(float));
            fwht128_fast(u_qjl, sq, nullptr);

            float amax_k = 0.0f, amax_u = 0.0f;
            for (int i = 0; i < 128; ++i) {
                amax_k = std::max(amax_k, std::fabs(q_rot[i]));
                amax_u = std::max(amax_u, std::fabs(u_qjl[i]));
            }
            const float sc_k  = (amax_k > 0.0f) ? (amax_k / 127.0f) : 0.0f;
            const float sc_u  = (amax_u > 0.0f) ? (amax_u / 127.0f) : 0.0f;
            const float sc_u5 = (amax_u > 0.0f) ? (amax_u / 15.0f)  : 0.0f;
            const float inv_k  = (sc_k  > 0.0f) ? (1.0f / sc_k)  : 0.0f;
            const float inv_u  = (sc_u  > 0.0f) ? (1.0f / sc_u)  : 0.0f;
            const float inv_u5 = (sc_u5 > 0.0f) ? (1.0f / sc_u5) : 0.0f;

            qb.scale_k  = sc_k  * log2_scale;
            qb.scale_u  = sc_u  * log2_scale;
            qb.scale_u5 = sc_u5 * log2_scale;
            qb.sum_q  = 0;
            qb.sum_u  = 0;
            qb.sum_u5 = 0;
            std::memset(qb.u_planes, 0, sizeof(qb.u_planes));

            for (int i = 0; i < 128; ++i) {
                const int qk = std::clamp(static_cast<int>(std::lrintf(q_rot[i] * inv_k)), -127, 127);
                const int qu = std::clamp(static_cast<int>(std::lrintf(u_qjl[i] * inv_u)), -127, 127);
                const int q5 = std::clamp(static_cast<int>(std::lrintf(u_qjl[i] * inv_u5)), -15, 15);
                qb.q_rot_s8[i] = static_cast<int8_t>(qk);
                qb.u_qjl_s8[i] = static_cast<int8_t>(qu);
                qb.sum_q  += qk;
                qb.sum_u  += qu;
                qb.sum_u5 += q5;

                // 5-bit two's-complement bit-slicing: q5 = b0 + 2*b1 + 4*b2 + 8*b3 - 16*b4
                const uint32_t bits5 = static_cast<uint32_t>(q5) & 0x1Fu;
                const int word = i >> 6;
                const uint64_t mask = 1ULL << (i & 63);
                for (int p = 0; p < 5; ++p) {
                    if ((bits5 >> p) & 1u) qb.u_planes[p][word] |= mask;
                }
            }
        }
    }
}

// ============================================================================
// 3. SIMD Unpack + QJL 1-Bit Dot Primitives (GFNI+VNNI, AVX2+POPCNT, Scalar)
// ============================================================================

inline __attribute__((always_inline)) int32_t qjl_dot_128_popcnt64(
    const KvQjlQueryBlock128& qb,
    const uint8_t             qjl_bits16[16])
{
    uint64_t b0 = 0, b1 = 0;
    std::memcpy(&b0, qjl_bits16 + 0, 8);
    std::memcpy(&b1, qjl_bits16 + 8, 8);
    int32_t dot_b = 0;
    dot_b += static_cast<int32_t>(__builtin_popcountll(qb.u_planes[0][0] & b0) + __builtin_popcountll(qb.u_planes[0][1] & b1));
    dot_b += static_cast<int32_t>(__builtin_popcountll(qb.u_planes[1][0] & b0) + __builtin_popcountll(qb.u_planes[1][1] & b1)) << 1;
    dot_b += static_cast<int32_t>(__builtin_popcountll(qb.u_planes[2][0] & b0) + __builtin_popcountll(qb.u_planes[2][1] & b1)) << 2;
    dot_b += static_cast<int32_t>(__builtin_popcountll(qb.u_planes[3][0] & b0) + __builtin_popcountll(qb.u_planes[3][1] & b1)) << 3;
    dot_b -= static_cast<int32_t>(__builtin_popcountll(qb.u_planes[4][0] & b0) + __builtin_popcountll(qb.u_planes[4][1] & b1)) << 4;
    return (dot_b << 1) - qb.sum_u5;
}

#if !defined(KETTLE_QJL_FORCE_SCALAR) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

// 3-uop zero-LUT unpack of 32 x 2-bit unsigned codes -> uint8 in {0, 1, 2, 3}.
inline __attribute__((always_inline)) __m256i unpack_kq2_32_u8(const uint8_t* qs8) {
    int64_t raw64 = 0;
    std::memcpy(&raw64, qs8, 8);
    const __m256i v_lo  = _mm256_set1_epi64x(raw64);
    const __m256i sh_lo = _mm256_setr_epi64x(0, 2, 4, 6);
    return _mm256_and_si256(_mm256_srlv_epi64(v_lo, sh_lo), _mm256_set1_epi8(0x03));
}

// Dual-ISA 1-bit -> {0, 1} byte expansion (32 bits -> 32 uint8 lanes).
// Raptor Lake: single GFNI vgf2p8affineqb (byte 7 maps to output bit 0!).
// Comet Lake : 4-op AVX2 shuffle + bitmask + cmpeq + mask(1).
inline __attribute__((always_inline)) __m256i unpack_1bit_32_u8(const uint8_t* bits4) {
    int32_t w32 = 0;
    std::memcpy(&w32, bits4, 4);
#if defined(__GFNI__)
    const __m256i z = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(w32));
    const __m256i A = _mm256_slli_epi64(z, 56);
    return _mm256_gf2p8affine_epi64_epi8(
        _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)), A, 0);
#else
    const __m256i b = _mm256_set1_epi32(w32);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i hit = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, shuf), bmask), bmask);
    return _mm256_and_si256(hit, _mm256_set1_epi8(0x01));
#endif
}

// Vectorized AVX2 nibble-POPCNT for 2 GQA heads simultaneously across 5 signed bitplanes.
inline __attribute__((always_inline)) void qjl_dot_128_2heads_avx2_popcnt(
    const KvQjlQueryBlock128& q0,
    const KvQjlQueryBlock128& q1,
    const uint8_t             qjl_bits16[16],
    int32_t&                  out_z0,
    int32_t&                  out_z1)
{
    const __m256i b_rep = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qjl_bits16)));
    const __m256i lut = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    auto plane_sad = [&](int p) -> __m256i {
        const __m128i p0 = _mm_load_si128(reinterpret_cast<const __m128i*>(q0.u_planes[p]));
        const __m128i p1 = _mm_load_si128(reinterpret_cast<const __m128i*>(q1.u_planes[p]));
        const __m256i v  = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1), b_rep);
        const __m256i lo = _mm256_and_si256(v, m0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
        const __m256i c8 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        return _mm256_sad_epu8(c8, zero);
    };

    __m256i acc = plane_sad(0);
    acc = _mm256_add_epi64(acc, _mm256_slli_epi64(plane_sad(1), 1));
    acc = _mm256_add_epi64(acc, _mm256_slli_epi64(plane_sad(2), 2));
    acc = _mm256_add_epi64(acc, _mm256_slli_epi64(plane_sad(3), 3));
    acc = _mm256_sub_epi64(acc, _mm256_slli_epi64(plane_sad(4), 4));

    const __m128i l0 = _mm256_castsi256_si128(acc);
    const __m128i l1 = _mm256_extracti128_si256(acc, 1);
    const int32_t d0 = _mm_cvtsi128_si32(_mm_add_epi64(l0, _mm_srli_si128(l0, 8)));
    const int32_t d1 = _mm_cvtsi128_si32(_mm_add_epi64(l1, _mm_srli_si128(l1, 8)));
    out_z0 = (d0 << 1) - q0.sum_u5;
    out_z1 = (d1 << 1) - q1.sum_u5;
}

// ============================================================================
// 4. Register-Blocked GQA (1:7 & 1:8) Q*K^T Block Scorer (0 Spills on RPL!)
//    Each compressed K block (54 B or 38 B) is loaded & unpacked EXACTLY ONCE
//    and reused across all G_BLK <= 8 query heads live in YMM registers!
// ============================================================================

template <int G_BLK, KvQjlKeyFmt KFMT, QjlDotMode QMODE = QjlDotMode::Auto>
inline __attribute__((noinline)) void score_key_block128_gqa_avx2(
    const uint8_t*            k_blk_ptr,
    const KvQjlQueryBlock128* q_base,
    uint32_t                  nblk,
    uint32_t                  blk_idx,
    float* __restrict__       dot)
{
    static_assert(G_BLK >= 1 && G_BLK <= 8, "Register-blocked G_BLK must be in [1..8]");

    float dk = 0.0f, mk = 0.0f, alpha_k = 0.0f;
    const uint8_t* qjl_bits = nullptr;

    // --- Phase 1A: Primary 2-bit (or 1-bit) Asymmetric K Dot across ALL G_BLK heads ---
    // VNNI: 7-8 int32 accumulators via {vex} vpdpbusd.
    // Comet Lake AVX2: 7-8 int16 accumulators via vpmaddubsw (max 4*2*3*127 = 3,048 << 32,767).
    __m256i acc_k[G_BLK];
    for (int g = 0; g < G_BLK; ++g) acc_k[g] = _mm256_setzero_si256();

    if constexpr (KFMT == KvQjlKeyFmt::KQ2_QJL128) {
        const auto& kb = *reinterpret_cast<const KvKeyKq2Qjl128Block*>(k_blk_ptr);
        dk = fp16_to_f32_hw(kb.d_fp16);
        mk = fp16_to_f32_hw(kb.m_fp16);
        alpha_k = fp16_to_f32_hw(kb.alpha_fp16);
        qjl_bits = kb.qjl_bits;

        for (int sub = 0; sub < 4; ++sub) {
            const __m256i ku = unpack_kq2_32_u8(kb.qs + sub * 8);
            for (int g = 0; g < G_BLK; ++g) {
                const __m256i qv = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(q_base[static_cast<size_t>(g) * nblk + blk_idx].q_rot_s8 + sub * 32));
#if defined(__AVXVNNI__)
                acc_k[g] = _mm256_dpbusd_avx_epi32(acc_k[g], ku, qv);
#else
                acc_k[g] = _mm256_add_epi16(acc_k[g], _mm256_maddubs_epi16(ku, qv));
#endif
            }
        }
    } else {
        const auto& kb = *reinterpret_cast<const KvKeyKq1Qjl128Block*>(k_blk_ptr);
        dk = fp16_to_f32_hw(kb.d_fp16);
        mk = fp16_to_f32_hw(kb.m_fp16);
        alpha_k = fp16_to_f32_hw(kb.alpha_fp16);
        qjl_bits = kb.qjl_bits;

        for (int sub = 0; sub < 4; ++sub) {
            const __m256i ku = unpack_1bit_32_u8(kb.k1_bits + sub * 4);
            for (int g = 0; g < G_BLK; ++g) {
                const __m256i qv = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(q_base[static_cast<size_t>(g) * nblk + blk_idx].q_rot_s8 + sub * 32));
#if defined(__AVXVNNI__)
                acc_k[g] = _mm256_dpbusd_avx_epi32(acc_k[g], ku, qv);
#else
                acc_k[g] = _mm256_add_epi16(acc_k[g], _mm256_maddubs_epi16(ku, qv));
#endif
            }
        }
    }

#if !defined(__AVXVNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < G_BLK; ++g) acc_k[g] = _mm256_madd_epi16(acc_k[g], ones16);
#endif
    for (int g = 0; g < G_BLK; ++g) {
        const KvQjlQueryBlock128& qb = q_base[static_cast<size_t>(g) * nblk + blk_idx];
        dot[g] += qb.scale_k * (dk * static_cast<float>(hsum_epi32_avx2(acc_k[g])) +
                                mk * static_cast<float>(qb.sum_q));
    }

    // --- Phase 1B: 1-Bit Unbiased Orthogonal QJL Residual Dot across ALL G_BLK heads ---
    if (alpha_k == 0.0f) return;

    if constexpr (QMODE == QjlDotMode::ScalarPopcnt64) {
        for (int g = 0; g < G_BLK; ++g) {
            const KvQjlQueryBlock128& qb = q_base[static_cast<size_t>(g) * nblk + blk_idx];
            dot[g] += qb.scale_u5 * alpha_k * static_cast<float>(qjl_dot_128_popcnt64(qb, qjl_bits));
        }
    } else if constexpr (QMODE == QjlDotMode::Avx2BitSlicePopcnt) {
        int g = 0;
        for (; g + 1 < G_BLK; g += 2) {
            const KvQjlQueryBlock128& q0 = q_base[static_cast<size_t>(g) * nblk + blk_idx];
            const KvQjlQueryBlock128& q1 = q_base[static_cast<size_t>(g + 1) * nblk + blk_idx];
            int32_t dz0 = 0, dz1 = 0;
            qjl_dot_128_2heads_avx2_popcnt(q0, q1, qjl_bits, dz0, dz1);
            dot[g]     += q0.scale_u5 * alpha_k * static_cast<float>(dz0);
            dot[g + 1] += q1.scale_u5 * alpha_k * static_cast<float>(dz1);
        }
        if (g < G_BLK) {
            const KvQjlQueryBlock128& qb = q_base[static_cast<size_t>(g) * nblk + blk_idx];
            dot[g] += qb.scale_u5 * alpha_k * static_cast<float>(qjl_dot_128_popcnt64(qb, qjl_bits));
        }
    } else {
        __m256i acc_u[G_BLK];
        for (int g = 0; g < G_BLK; ++g) acc_u[g] = _mm256_setzero_si256();
        for (int sub = 0; sub < 4; ++sub) {
            const __m256i bu = unpack_1bit_32_u8(qjl_bits + sub * 4);
            for (int g = 0; g < G_BLK; ++g) {
                const __m256i uv = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(q_base[static_cast<size_t>(g) * nblk + blk_idx].u_qjl_s8 + sub * 32));
#if defined(__AVXVNNI__)
                acc_u[g] = _mm256_dpbusd_avx_epi32(acc_u[g], bu, uv);
#else
                acc_u[g] = _mm256_add_epi16(acc_u[g], _mm256_maddubs_epi16(bu, uv));
#endif
            }
        }
#if !defined(__AVXVNNI__)
        const __m256i ones16_u = _mm256_set1_epi16(1);
        for (int g = 0; g < G_BLK; ++g) acc_u[g] = _mm256_madd_epi16(acc_u[g], ones16_u);
#endif
        for (int g = 0; g < G_BLK; ++g) {
            const KvQjlQueryBlock128& qb = q_base[static_cast<size_t>(g) * nblk + blk_idx];
            const int32_t dz = (hsum_epi32_avx2(acc_u[g]) << 1) - qb.sum_u;
            dot[g] += qb.scale_u * alpha_k * static_cast<float>(dz);
        }
    }
}

// Register-blocked P @ V update for ONE token across ALL G_BLK (7 or 8) query heads.
// Loads each 36 B KvValKq2Block128 EXACTLY ONCE and streams 32-dim chunks in 4 live YMMs.
template <int G_BLK>
inline __attribute__((always_inline)) void accum_val_kq2_128_gqa_avx2(
    const KvValKq2Block128& vb,
    uint32_t                dim_off,
    const float             probs_t[G_BLK],
    SplitKvPartial*         partials,
    float                   tok_skip_eps)
{
    const __m256 vd = _mm256_set1_ps(fp16_to_f32_hw(vb.d_fp16));
    const __m256 vm = _mm256_set1_ps(fp16_to_f32_hw(vb.m_fp16));

    for (int sub = 0; sub < 4; ++sub) {
        const __m256i u8  = unpack_kq2_32_u8(vb.qs + sub * 8);
        const __m128i lo  = _mm256_castsi256_si128(u8);
        const __m128i hi  = _mm256_extracti128_si256(u8, 1);
        const __m256  vf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vm);
        const __m256  vf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vm);
        const __m256  vf2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vm);
        const __m256  vf3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vm);

        const uint32_t o = dim_off + static_cast<uint32_t>(sub * 32);
        for (int g = 0; g < G_BLK; ++g) {
            const float pg = probs_t[g];
            if (pg < tok_skip_eps) continue;
            const __m256 vp = _mm256_set1_ps(pg);
            float* dst = partials[g].out + o;
            _mm256_store_ps(dst +  0, _mm256_fmadd_ps(vp, vf0, _mm256_load_ps(dst +  0)));
            _mm256_store_ps(dst +  8, _mm256_fmadd_ps(vp, vf1, _mm256_load_ps(dst +  8)));
            _mm256_store_ps(dst + 16, _mm256_fmadd_ps(vp, vf2, _mm256_load_ps(dst + 16)));
            _mm256_store_ps(dst + 24, _mm256_fmadd_ps(vp, vf3, _mm256_load_ps(dst + 24)));
        }
    }
}

// ============================================================================
// 5. Core GQA Register-Blocked Online-Softmax Paged Decode Kernel (G = 7 / 8)
// ============================================================================

template <int G_BLK, KvQjlKeyFmt KFMT, QjlDotMode QMODE = QjlDotMode::Auto>
void flash_attn_qjl_gqa_pages_avx2(
    const KvQjlPagedHead&     kv,
    const KvQjlQueryBlock128* q_blocks,
    const float*              m_ref_hot,
    const uint16_t*           mask_fp16,
    uint32_t                  page_begin,
    uint32_t                  page_end,
    uint32_t                  decode_step,
    SplitKvPartial*           partials,
    float                     v_skip_tau_log2 = 22.0f)
{
    const uint32_t d = kv.head_dim;
    const uint32_t nblk = d / 128;
    const size_t k_blk_bytes = (KFMT == KvQjlKeyFmt::KQ2_QJL128)
                                   ? sizeof(KvKeyKq2Qjl128Block)
                                   : sizeof(KvKeyKq1Qjl128Block);
    constexpr float kH2oDecay   = 0.995f;
    constexpr float kTokSkipEps = 1e-6f;
    constexpr float kLog2E      = 1.4426950408889634f;

    alignas(32) float scores[G_BLK][kKvPageTokens];
    alignas(32) float probs[G_BLK][kKvPageTokens];

    for (uint32_t pid = page_begin; pid < page_end; ++pid) {
        KvPageMeta& meta = kv.meta[pid];
        const uint32_t ntok = meta.valid_tokens;
        if (ntok == 0) continue;
        const bool is_cold = (meta.tier == KvPageTier::ColdDram);

        // Little's-Law prefetch: 2 pages ahead (~6.9 KiB K @ d=128 -> ~200 ns >> 85 ns DDR4)
        if (pid + 2 < page_end) {
            const uint8_t* k_pf = kv.k_arena + static_cast<size_t>(pid + 2) * kKvPageTokens * kv.k_tok_stride;
            const size_t k_bytes = static_cast<size_t>(kKvPageTokens) * kv.k_tok_stride;
            for (size_t o = 0; o < k_bytes; o += 64) {
                if (is_cold) _mm_prefetch(reinterpret_cast<const char*>(k_pf + o), _MM_HINT_NTA);
                else         _mm_prefetch(reinterpret_cast<const char*>(k_pf + o), _MM_HINT_T0);
            }
        }

        const uint8_t* k_page = kv.k_arena + static_cast<size_t>(pid) * kKvPageTokens * kv.k_tok_stride;
        const uint16_t* m_page = mask_fp16 ? (mask_fp16 + static_cast<size_t>(pid) * kKvPageTokens) : nullptr;

        // ==================== PASS 1: GQA Register-Blocked Q*K^T ====================
        float m_tile[G_BLK];
        for (int g = 0; g < G_BLK; ++g) m_tile[g] = -std::numeric_limits<float>::infinity();

        for (uint32_t t = 0; t < ntok; ++t) {
            float m_bias = 0.0f;
            if (m_page) {
                const float mv = fp16_to_f32_hw(m_page[t]);
                if (!std::isfinite(mv) && mv < 0.0f) {
                    for (int g = 0; g < G_BLK; ++g) scores[g][t] = -1e30f;
                    continue;
                }
                m_bias = mv * kLog2E;
            }

            alignas(32) float dot[G_BLK];
            for (int g = 0; g < G_BLK; ++g) dot[g] = m_bias;

            const uint8_t* k_tok = k_page + static_cast<size_t>(t) * kv.k_tok_stride;
            for (uint32_t b = 0; b < nblk; ++b) {
                score_key_block128_gqa_avx2<G_BLK, KFMT, QMODE>(
                    k_tok + static_cast<size_t>(b) * k_blk_bytes, q_blocks, nblk, b, dot);
            }
            for (int g = 0; g < G_BLK; ++g) {
                scores[g][t] = dot[g];
                if (dot[g] > m_tile[g]) m_tile[g] = dot[g];
            }
        }
        for (int g = 0; g < G_BLK; ++g) {
            for (uint32_t t = ntok; t < kKvPageTokens; ++t) scores[g][t] = -1e30f;
        }

        // ============== COLD-V LOSSLESS SKIP GATE (0 B V DRAM, 0 V dTLB!) ==============
        if (is_cold && m_ref_hot != nullptr) {
            bool any_active = false;
            for (int g = 0; g < G_BLK; ++g) {
                if (m_tile[g] >= std::max(partials[g].max_log2, m_ref_hot[g]) - v_skip_tau_log2) {
                    any_active = true;
                    break;
                }
            }
            if (!any_active) {
                meta.h2o_score *= kH2oDecay;
                continue;
            }
        }

        const uint8_t* v_page = kv.v_arena + static_cast<size_t>(pid) * kKvPageTokens * kv.v_tok_stride;
        if (is_cold) {
            const size_t v_bytes = static_cast<size_t>(ntok) * kv.v_tok_stride;
            for (size_t o = 0; o < v_bytes; o += 64) {
                _mm_prefetch(reinterpret_cast<const char*>(v_page + o), _MM_HINT_NTA);
            }
        }

        // ============== PASS 2: Online Softmax (fast_exp2_avx2) + Register-Blocked P@V ==============
        float page_mass_sum = 0.0f;
        for (int g = 0; g < G_BLK; ++g) {
            SplitKvPartial& pt = partials[g];
            const float m_old = pt.max_log2;
            const float m_new = std::max(m_old, m_tile[g]);
            if (!std::isfinite(m_new)) {
                for (uint32_t t = 0; t < kKvPageTokens; ++t) probs[g][t] = 0.0f;
                continue;
            }
            const float alpha = (pt.sum_exp2 > 0.0f) ? fast_exp2_scalar(m_old - m_new) : 0.0f;
            if (pt.sum_exp2 > 0.0f && alpha != 1.0f) {
                const __m256 va = _mm256_set1_ps(alpha);
                for (uint32_t i = 0; i < d; i += 8) {
                    _mm256_store_ps(pt.out + i, _mm256_mul_ps(_mm256_load_ps(pt.out + i), va));
                }
            }
            const __m256 vm = _mm256_set1_ps(m_new);
            __m256 vl = _mm256_setzero_ps();
            for (uint32_t t = 0; t < kKvPageTokens; t += 8) {
                __m256 p = fast_exp2_avx2(_mm256_sub_ps(_mm256_load_ps(&scores[g][t]), vm));
                _mm256_store_ps(&probs[g][t], p);
                vl = _mm256_add_ps(vl, p);
            }
            const float tile_l = hsum_ps_avx2(vl);
            pt.max_log2 = m_new;
            pt.sum_exp2 = pt.sum_exp2 * alpha + tile_l;
            if (pt.sum_exp2 > 0.0f) page_mass_sum += tile_l / pt.sum_exp2;
        }

        meta.h2o_score = meta.h2o_score * kH2oDecay + page_mass_sum;
        if (page_mass_sum > 0.02f) meta.last_hit_step = decode_step;

        for (uint32_t t = 0; t < ntok; ++t) {
            float probs_t[G_BLK];
            float p_max_t = 0.0f;
            for (int g = 0; g < G_BLK; ++g) {
                probs_t[g] = probs[g][t];
                if (probs_t[g] > p_max_t) p_max_t = probs_t[g];
            }
            if (p_max_t < kTokSkipEps) continue;

            const auto* vb = reinterpret_cast<const KvValKq2Block128*>(
                v_page + static_cast<size_t>(t) * kv.v_tok_stride);
            for (uint32_t b = 0; b < nblk; ++b) {
                accum_val_kq2_128_gqa_avx2<G_BLK>(vb[b], b * 128, probs_t, partials, kTokSkipEps);
            }
        }
    }
}

template <KvQjlKeyFmt KFMT, QjlDotMode QMODE = QjlDotMode::Auto>
inline void dispatch_qjl_gqa_pages_avx2(
    const KvQjlPagedHead&     kv,
    const KvQjlQueryBlock128* q_blocks,
    const float*              m_ref_hot,
    const uint16_t*           mask_fp16,
    int                       G,
    uint32_t                  page_begin,
    uint32_t                  page_end,
    uint32_t                  decode_step,
    SplitKvPartial*           partials,
    float                     v_skip_tau_log2 = 22.0f)
{
    const uint32_t nblk = kv.head_dim / 128;
    switch (G) {
        case 7:
            flash_attn_qjl_gqa_pages_avx2<7, KFMT, QMODE>(kv, q_blocks, m_ref_hot, mask_fp16, page_begin, page_end, decode_step, partials, v_skip_tau_log2);
            return;
        case 8:
            flash_attn_qjl_gqa_pages_avx2<8, KFMT, QMODE>(kv, q_blocks, m_ref_hot, mask_fp16, page_begin, page_end, decode_step, partials, v_skip_tau_log2);
            return;
        case 4:
            flash_attn_qjl_gqa_pages_avx2<4, KFMT, QMODE>(kv, q_blocks, m_ref_hot, mask_fp16, page_begin, page_end, decode_step, partials, v_skip_tau_log2);
            return;
        case 1:
            flash_attn_qjl_gqa_pages_avx2<1, KFMT, QMODE>(kv, q_blocks, m_ref_hot, mask_fp16, page_begin, page_end, decode_step, partials, v_skip_tau_log2);
            return;
        default:
            for (int g0 = 0; g0 < G; ) {
                const int rem = G - g0;
                const KvQjlQueryBlock128* qb = q_blocks + static_cast<size_t>(g0) * nblk;
                const float* mr = m_ref_hot ? (m_ref_hot + g0) : nullptr;
                SplitKvPartial* pt = partials + g0;
                if (rem >= 8) {
                    flash_attn_qjl_gqa_pages_avx2<8, KFMT, QMODE>(kv, qb, mr, mask_fp16, page_begin, page_end, decode_step, pt, v_skip_tau_log2);
                    g0 += 8;
                } else if (rem == 7) {
                    flash_attn_qjl_gqa_pages_avx2<7, KFMT, QMODE>(kv, qb, mr, mask_fp16, page_begin, page_end, decode_step, pt, v_skip_tau_log2);
                    g0 += 7;
                } else if (rem >= 4) {
                    flash_attn_qjl_gqa_pages_avx2<4, KFMT, QMODE>(kv, qb, mr, mask_fp16, page_begin, page_end, decode_step, pt, v_skip_tau_log2);
                    g0 += 4;
                } else if (rem >= 2) {
                    flash_attn_qjl_gqa_pages_avx2<2, KFMT, QMODE>(kv, qb, mr, mask_fp16, page_begin, page_end, decode_step, pt, v_skip_tau_log2);
                    g0 += 2;
                } else {
                    flash_attn_qjl_gqa_pages_avx2<1, KFMT, QMODE>(kv, qb, mr, mask_fp16, page_begin, page_end, decode_step, pt, v_skip_tau_log2);
                    g0 += 1;
                }
            }
            return;
    }
}

// ============================================================================
// 6. Multi-Core Split-KV Orchestrator (Phase 0 Hot -> Phase 1 Cold -> Phase 2 LSE + IWHT-128)
// ============================================================================

template <QjlDotMode QMODE = QjlDotMode::Auto>
inline void flash_attn_qjl_gqa_splitkv_avx2(
    HybridPool&               pool,
    const KvQjlPagedHead&     kv,
    const KvQjlQueryBlock128* q_blocks,
    const uint16_t*           mask_fp16,
    const float*              sign_v,
    int                       G,
    uint32_t                  decode_step,
    float*                    out_final,
    float                     v_skip_tau_log2 = 22.0f)
{
    constexpr int kMaxWorkers = 8;
    const int W = std::min(kMaxWorkers, std::max(1, static_cast<int>(pool.decode_workers())));
    const uint32_t d = kv.head_dim;
    const uint32_t nblk = d / 128;

    auto run_range = [&](const float* m_ref, uint32_t pb, uint32_t pe, SplitKvPartial* pt) {
        if (kv.k_fmt == KvQjlKeyFmt::KQ2_QJL128) {
            dispatch_qjl_gqa_pages_avx2<KvQjlKeyFmt::KQ2_QJL128, QMODE>(
                kv, q_blocks, m_ref, mask_fp16, G, pb, pe, decode_step, pt, v_skip_tau_log2);
        } else {
            dispatch_qjl_gqa_pages_avx2<KvQjlKeyFmt::KQ1_QJL128, QMODE>(
                kv, q_blocks, m_ref, mask_fp16, G, pb, pe, decode_step, pt, v_skip_tau_log2);
        }
    };

    alignas(64) SplitKvPartial hot_partials[16];
    float m_hot[16];
    for (int g = 0; g < G; ++g) {
        hot_partials[g].max_log2 = -std::numeric_limits<float>::infinity();
        hot_partials[g].sum_exp2 = 0.0f;
        std::memset(hot_partials[g].out, 0, sizeof(float) * d);
    }
    if (kv.n_hot_pages > 0) {
        run_range(nullptr, 0, kv.n_hot_pages, hot_partials);
    }
    for (int g = 0; g < G; ++g) m_hot[g] = hot_partials[g].max_log2;

    const uint32_t n_cold = kv.n_total_pages - kv.n_hot_pages;
    std::vector<SplitKvPartial> all_partials(static_cast<size_t>(W + 1) * static_cast<size_t>(G));
    for (int g = 0; g < G; ++g) all_partials[static_cast<size_t>(g)] = hot_partials[g];
    for (int w = 1; w <= W; ++w) {
        for (int g = 0; g < G; ++g) {
            auto& pt = all_partials[static_cast<size_t>(w * G + g)];
            pt.max_log2 = -std::numeric_limits<float>::infinity();
            pt.sum_exp2 = 0.0f;
            std::memset(pt.out, 0, sizeof(float) * d);
        }
    }
    if (n_cold > 0) {
        const float* m_ref = (kv.n_hot_pages > 0) ? m_hot : nullptr;
        pool.dispatch_decode(n_cold, 1, [&](size_t begin, size_t end, int worker_idx) {
            const int slot = 1 + (worker_idx % W);
            SplitKvPartial* wp = &all_partials[static_cast<size_t>(slot * G)];
            run_range(m_ref,
                      kv.n_hot_pages + static_cast<uint32_t>(begin),
                      kv.n_hot_pages + static_cast<uint32_t>(end),
                      wp);
        });
    }

    const int total_slots = W + 1;
    const float* sv = sign_v ? sign_v : kWht128SignV;
    for (int g = 0; g < G; ++g) {
        float m_star = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < total_slots; ++s) {
            m_star = std::max(m_star, all_partials[static_cast<size_t>(s * G + g)].max_log2);
        }
        float* dst = out_final + static_cast<size_t>(g) * d;
        for (uint32_t i = 0; i < d; i += 8) _mm256_storeu_ps(dst + i, _mm256_setzero_ps());
        float l_star = 0.0f;
        for (int s = 0; s < total_slots; ++s) {
            const SplitKvPartial& pt = all_partials[static_cast<size_t>(s * G + g)];
            if (pt.sum_exp2 <= 0.0f) continue;
            const float beta = fast_exp2_scalar(pt.max_log2 - m_star);
            l_star += beta * pt.sum_exp2;
            const __m256 vb = _mm256_set1_ps(beta);
            for (uint32_t i = 0; i < d; i += 8) {
                _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vb, _mm256_load_ps(pt.out + i), _mm256_loadu_ps(dst + i)));
            }
        }
        const __m256 inv_l = _mm256_set1_ps(l_star > 0.0f ? (1.0f / l_star) : 0.0f);
        for (uint32_t i = 0; i < d; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_load_ps(dst + i), inv_l));
        }
        for (uint32_t b = 0; b < nblk; ++b) {
            fwht128_fast(dst + b * 128, nullptr, sv);
        }
    }
}

#endif // !KETTLE_QJL_FORCE_SCALAR && __x86_64__ && __AVX2__ && __FMA__

// ============================================================================
// 7. Portable Scalar Reference Kernel (Cross-ISA Bit-Exact Verification)
// ============================================================================

inline void flash_attn_qjl_gqa_decode_scalar(
    const KvQjlPagedHead&     kv,
    const KvQjlQueryBlock128* q_blocks,
    const float*              sign_v,
    int                       G,
    float*                    out_final,
    bool                      use_bitsliced_u5 = false)
{
    const uint32_t d = kv.head_dim;
    const uint32_t nblk = d / 128;
    const float* sv = sign_v ? sign_v : kWht128SignV;

    std::vector<SplitKvPartial> partials(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g) {
        partials[g].max_log2 = -std::numeric_limits<float>::infinity();
        partials[g].sum_exp2 = 0.0f;
        std::memset(partials[g].out, 0, sizeof(float) * d);
    }

    for (uint32_t pid = 0; pid < kv.n_total_pages; ++pid) {
        const uint32_t ntok = kv.meta[pid].valid_tokens;
        if (ntok == 0) continue;
        const uint8_t* k_page = kv.k_arena + static_cast<size_t>(pid) * kKvPageTokens * kv.k_tok_stride;
        const uint8_t* v_page = kv.v_arena + static_cast<size_t>(pid) * kKvPageTokens * kv.v_tok_stride;

        for (uint32_t t = 0; t < ntok; ++t) {
            const uint8_t* k_tok = k_page + static_cast<size_t>(t) * kv.k_tok_stride;
            const auto* vb = reinterpret_cast<const KvValKq2Block128*>(v_page + static_cast<size_t>(t) * kv.v_tok_stride);

            float v_deq[256];
            for (uint32_t b = 0; b < nblk; ++b) {
                const float dv = fp16_to_fp32(vb[b].d_fp16);
                const float mv = fp16_to_fp32(vb[b].m_fp16);
                for (int sub = 0; sub < 4; ++sub) {
                    for (int j = 0; j < 4; ++j) {
                        for (int r = 0; r < 8; ++r) {
                            const int qv = (vb[b].qs[sub * 8 + r] >> (2 * j)) & 3;
                            v_deq[b * 128 + sub * 32 + j * 8 + r] = mv + dv * static_cast<float>(qv);
                        }
                    }
                }
            }

            for (int g = 0; g < G; ++g) {
                float score = 0.0f;
                for (uint32_t b = 0; b < nblk; ++b) {
                    const KvQjlQueryBlock128& qb = q_blocks[static_cast<size_t>(g) * nblk + b];
                    int32_t dot_k = 0;
                    float dk = 0.0f, mk = 0.0f, alpha_k = 0.0f;
                    const uint8_t* qjl_bits = nullptr;
                    if (kv.k_fmt == KvQjlKeyFmt::KQ2_QJL128) {
                        const auto& kb = reinterpret_cast<const KvKeyKq2Qjl128Block*>(k_tok)[b];
                        dk = fp16_to_fp32(kb.d_fp16);
                        mk = fp16_to_fp32(kb.m_fp16);
                        alpha_k = fp16_to_fp32(kb.alpha_fp16);
                        qjl_bits = kb.qjl_bits;
                        for (int sub = 0; sub < 4; ++sub) {
                            for (int j = 0; j < 4; ++j) {
                                for (int r = 0; r < 8; ++r) {
                                    const int idx = sub * 32 + j * 8 + r;
                                    const int qk = (kb.qs[sub * 8 + r] >> (2 * j)) & 3;
                                    dot_k += qk * static_cast<int32_t>(qb.q_rot_s8[idx]);
                                }
                            }
                        }
                    } else {
                        const auto& kb = reinterpret_cast<const KvKeyKq1Qjl128Block*>(k_tok)[b];
                        dk = fp16_to_fp32(kb.d_fp16);
                        mk = fp16_to_fp32(kb.m_fp16);
                        alpha_k = fp16_to_fp32(kb.alpha_fp16);
                        qjl_bits = kb.qjl_bits;
                        for (int i = 0; i < 128; ++i) {
                            const int qk = (kb.k1_bits[i >> 3] >> (i & 7)) & 1;
                            dot_k += qk * static_cast<int32_t>(qb.q_rot_s8[i]);
                        }
                    }
                    score += qb.scale_k * (dk * static_cast<float>(dot_k) + mk * static_cast<float>(qb.sum_q));
                    if (alpha_k != 0.0f) {
                        if (use_bitsliced_u5) {
                            score += qb.scale_u5 * alpha_k * static_cast<float>(qjl_dot_128_popcnt64(qb, qjl_bits));
                        } else {
                            int32_t dot_b = 0;
                            for (int i = 0; i < 128; ++i) {
                                const int bit = (qjl_bits[i >> 3] >> (i & 7)) & 1;
                                dot_b += bit * static_cast<int32_t>(qb.u_qjl_s8[i]);
                            }
                            score += qb.scale_u * alpha_k * static_cast<float>((dot_b << 1) - qb.sum_u);
                        }
                    }
                }

                SplitKvPartial& pt = partials[g];
                const float m_new = std::max(pt.max_log2, score);
                const float a_old = (pt.sum_exp2 > 0.0f) ? fast_exp2_scalar(pt.max_log2 - m_new) : 0.0f;
                const float p_cur = fast_exp2_scalar(score - m_new);
                for (uint32_t i = 0; i < d; ++i) {
                    pt.out[i] = pt.out[i] * a_old + p_cur * v_deq[i];
                }
                pt.max_log2 = m_new;
                pt.sum_exp2 = pt.sum_exp2 * a_old + p_cur;
            }
        }
    }

    for (int g = 0; g < G; ++g) {
        const float inv_l = (partials[g].sum_exp2 > 0.0f) ? (1.0f / partials[g].sum_exp2) : 0.0f;
        float* dst = out_final + static_cast<size_t>(g) * d;
        for (uint32_t i = 0; i < d; ++i) dst[i] = partials[g].out[i] * inv_l;
        for (uint32_t b = 0; b < nblk; ++b) fwht128_scalar(dst + b * 128, nullptr, sv);
    }
}

} // namespace kettle
