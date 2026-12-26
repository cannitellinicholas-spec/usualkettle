#pragma once

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kettle::wave4 {

static constexpr uint64_t kBitSel64 = 0x8040201008040201ULL;

// Rotated/whitened G=64 activation block (qs in [-127, +127], never -128 -> exact vpabsb/vpsignb).
struct alignas(32) ActBlockQ8_64 {
    int8_t  qs[64];
    float   scale;
    int32_t sum_q;
    int32_t _pad[6];
};
static_assert(sizeof(ActBlockQ8_64) == 96);

// Tensor-wide Column Bitmap descriptor for 0.5%-1.0% Sparse Outlier-Column Split (ColBitmap-R8-Q8).
struct ColSplitBitmapQ8 {
    const uint64_t* col_mask;       // [K / 64] bitmask (336 B @ K=2688 = 0.0005 bpw)
    const int8_t*   w_out_r8k4;     // [(M/8) * (K_out/4) * 32] int8 R8K4 tiles
    const uint16_t* w_out_sc_fp16;  // [(M/8) * 8] per-row FP16 outlier weight scales
    const int32_t*  w_out_row_sum;  // [(M/8) * 8] precomputed 128 * sum_k w_out[m, k]
    size_t          K_out;          // multiple of 4 (e.g. 16 = 0.595% @ K=2688; 28 = 1.04%)
};

// Once-per-token L1d-hot activation split: extracts salient columns into u8 [0..254] (q + 128)
// for direct vpdpbusd against signed w_out_r8k4, and zeros salient columns in x_clean[B x K]!
inline void prepare_act_colsplit_u8(const float* x_in, float* x_clean,
                                    const uint64_t* col_mask, size_t B, size_t K, size_t K_out,
                                    uint8_t* x_out_u8, float* x_out_sc) {
    std::memcpy(x_clean, x_in, B * K * sizeof(float));
    if (K_out == 0 || !col_mask) return;
    for (size_t b = 0; b < B; ++b) {
        float* xb = x_clean + b * K;
        float amax = 0.0f;
        float tmp[128]; // supports K_out <= 128 in L1d stack
        size_t idx = 0;
        for (size_t w = 0; w < K / 64; ++w) {
            uint64_t mask = col_mask[w];
            while (mask) {
                const unsigned bit = static_cast<unsigned>(__builtin_ctzll(mask));
                const size_t col = w * 64 + bit;
                const float v = xb[col];
                tmp[idx++] = v;
                amax = std::max(amax, std::fabs(v));
                xb[col] = 0.0f; // Dual-Zeroing Theorem: prevents spike smearing in bulk WHT-64 / ActQ8!
                mask &= (mask - 1ULL);
            }
        }
        const float sc = amax / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        x_out_sc[b] = sc;
        for (size_t c = 0; c < K_out; ++c) {
            const int q = std::clamp(static_cast<int>(std::lrintf(tmp[c] * inv)), -127, 127);
            // K4-interleaved across B=4 tokens: [(c/4)*4*B + 4*b + (c%4)]
            x_out_u8[(c / 4) * (4 * B) + 4 * b + (c % 4)] = static_cast<uint8_t>(q + 128);
        }
    }
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m128i hsum4_i32_avx2(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(v0, v1), _mm256_hadd_epi32(v2, v3));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// ============================================================================
// 1. KT3_80_R8K4: 5-Trit-Per-Byte R8K4 Tile Kernel (1.60 bpw payload, ~1.66-1.71 bpw)
//    Single-constant M1=21846 vpmulhuw cascade + ((q_k + q_{k+1}) & 3) mod-4 identity!
//    8-accumulator dual-phase VNNI pipeline (0 latency stall, 0/0 YMM stack spills).
// ============================================================================
__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
static inline __m256i kt3_mac_vnni(__m256i acc, __m256i w, const int8_t* xp) {
    int32_t xv = 0; std::memcpy(&xv, xp, 4);
    return _mm256_dpbusd_avx_epi32(acc, w, _mm256_set1_epi32(xv));
}

__attribute__((noinline, target("avx2,fma,f16c,avxvnni,gfni")))
inline void gemm_kt3_r8k4_b4_rpl(const uint8_t* __restrict p,
                                 const uint16_t* __restrict row_anchor_fp16,
                                 const uint8_t* __restrict sub_scales_u8,
                                 const int8_t* __restrict xq,
                                 const float* __restrict xs,
                                 const int32_t* __restrict xsum,
                                 const int8_t* __restrict w_out_r8k4,
                                 const uint16_t* __restrict w_out_sc_fp16,
                                 const uint8_t* __restrict x_out_u8,
                                 const float* __restrict x_out_sc,
                                 const int32_t* __restrict w_out_row_sum,
                                 size_t n_blk80, size_t n_out_k4,
                                 float* __restrict y, size_t M) {
    __m256 accf0 = _mm256_setzero_ps(), accf1 = accf0, accf2 = accf0, accf3 = accf0;
    // Phase 0 (before bulk tile): Fused L1d-hot Sparse Outlier-Column R8K4 Q8 dot
    if (n_out_k4 > 0) {
        const __m256 wosc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_out_sc_fp16)));
        const __m256i wsum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_out_row_sum));
        __m256i oa0 = _mm256_setzero_si256(), oa1 = oa0, oa2 = oa0, oa3 = oa0;
        for (size_t s = 0; s < n_out_k4; ++s) {
            const __m256i ws8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_out_r8k4 + s * 32));
            const uint8_t* xop = x_out_u8 + s * 16;
            int32_t u0, u1, u2, u3;
            std::memcpy(&u0, xop + 0, 4); std::memcpy(&u1, xop + 4, 4);
            std::memcpy(&u2, xop + 8, 4); std::memcpy(&u3, xop + 12, 4);
            oa0 = _mm256_dpbusd_avx_epi32(oa0, _mm256_set1_epi32(u0), ws8);
            oa1 = _mm256_dpbusd_avx_epi32(oa1, _mm256_set1_epi32(u1), ws8);
            oa2 = _mm256_dpbusd_avx_epi32(oa2, _mm256_set1_epi32(u2), ws8);
            oa3 = _mm256_dpbusd_avx_epi32(oa3, _mm256_set1_epi32(u3), ws8);
        }
        accf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(oa0, wsum)), _mm256_mul_ps(wosc, _mm256_set1_ps(x_out_sc[0])));
        accf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(oa1, wsum)), _mm256_mul_ps(wosc, _mm256_set1_ps(x_out_sc[1])));
        accf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(oa2, wsum)), _mm256_mul_ps(wosc, _mm256_set1_ps(x_out_sc[2])));
        accf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(oa3, wsum)), _mm256_mul_ps(wosc, _mm256_set1_ps(x_out_sc[3])));
    }
    _mm256_storeu_ps(y + 0 * M, accf0); _mm256_storeu_ps(y + 1 * M, accf1);
    _mm256_storeu_ps(y + 2 * M, accf2); _mm256_storeu_ps(y + 3 * M, accf3);

    // Phase 1: 5-trit bulk R8K4 sweep (4 x 32B bundles = 20 steps = 80 K-columns per block)
    for (size_t b = 0; b < n_blk80; ++b) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const __m256i m1  = _mm256_set1_epi16(21846);
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const int8_t* xp = xq + b * 80 * 4;

        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g, p += 32, xp += 80) {
            __m256i ev = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)));
            __m256i od = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
            __m256i qc = _mm256_packus_epi16(ev, od);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            __m256i qn = _mm256_packus_epi16(ev, od);
            __m256i w  = _mm256_and_si256(_mm256_add_epi8(qc, qn), m03);
            a0 = kt3_mac_vnni(a0, w, xp +  0); a1 = kt3_mac_vnni(a1, w, xp +  4);
            a2 = kt3_mac_vnni(a2, w, xp +  8); a3 = kt3_mac_vnni(a3, w, xp + 12);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qc = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qn, qc), m03);
            a4 = kt3_mac_vnni(a4, w, xp + 16); a5 = kt3_mac_vnni(a5, w, xp + 20);
            a6 = kt3_mac_vnni(a6, w, xp + 24); a7 = kt3_mac_vnni(a7, w, xp + 28);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qn = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qc, qn), m03);
            a0 = kt3_mac_vnni(a0, w, xp + 32); a1 = kt3_mac_vnni(a1, w, xp + 36);
            a2 = kt3_mac_vnni(a2, w, xp + 40); a3 = kt3_mac_vnni(a3, w, xp + 44);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qc = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qn, qc), m03);
            a4 = kt3_mac_vnni(a4, w, xp + 48); a5 = kt3_mac_vnni(a5, w, xp + 52);
            a6 = kt3_mac_vnni(a6, w, xp + 56); a7 = kt3_mac_vnni(a7, w, xp + 60);

            a0 = kt3_mac_vnni(a0, qc, xp + 64); a1 = kt3_mac_vnni(a1, qc, xp + 68);
            a2 = kt3_mac_vnni(a2, qc, xp + 72); a3 = kt3_mac_vnni(a3, qc, xp + 76);
        }
        a0 = _mm256_add_epi32(a0, a4); a1 = _mm256_add_epi32(a1, a5);
        a2 = _mm256_add_epi32(a2, a6); a3 = _mm256_add_epi32(a3, a7);
        const __m256 anchor = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_anchor_fp16))), _mm256_set1_ps(1.0f / 255.0f));
        const __m256 wsc = _mm256_mul_ps(anchor, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sub_scales_u8 + b * 8)))));
        const float* xsb = xs + b * 4;
        const int32_t* zpb = xsum + b * 4; // ZP = 1
        _mm256_storeu_ps(y + 0 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, _mm256_set1_epi32(zpb[0]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[0])), _mm256_loadu_ps(y + 0 * M)));
        _mm256_storeu_ps(y + 1 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1, _mm256_set1_epi32(zpb[1]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[1])), _mm256_loadu_ps(y + 1 * M)));
        _mm256_storeu_ps(y + 2 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a2, _mm256_set1_epi32(zpb[2]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[2])), _mm256_loadu_ps(y + 2 * M)));
        _mm256_storeu_ps(y + 3 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a3, _mm256_set1_epi32(zpb[3]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[3])), _mm256_loadu_ps(y + 3 * M)));
    }
}

// Comet Lake Pure-AVX2 Fallback: 20-step int16 vpaddw accumulation (max 20 * 508 = 10,160 <= 32,767!)
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i kt3_mac16_cml(__m256i acc16, __m256i w, const int8_t* xp) {
    int32_t xv = 0; std::memcpy(&xv, xp, 4);
    return _mm256_add_epi16(acc16, _mm256_maddubs_epi16(w, _mm256_set1_epi32(xv)));
}

__attribute__((noinline, target("avx2,fma,f16c")))
inline void gemm_kt3_r8k4_b4_cml(const uint8_t* __restrict p,
                                 const uint16_t* __restrict row_anchor_fp16,
                                 const uint8_t* __restrict sub_scales_u8,
                                 const int8_t* __restrict xq,
                                 const float* __restrict xs,
                                 const int32_t* __restrict xsum,
                                 size_t n_blk80, float* __restrict y, size_t M) {
    const __m256 z = _mm256_setzero_ps();
    _mm256_storeu_ps(y + 0 * M, z); _mm256_storeu_ps(y + 1 * M, z);
    _mm256_storeu_ps(y + 2 * M, z); _mm256_storeu_ps(y + 3 * M, z);
    for (size_t b = 0; b < n_blk80; ++b) {
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        const __m256i m1  = _mm256_set1_epi16(21846);
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const int8_t* xp = xq + b * 80 * 4;

        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g, p += 32, xp += 80) {
            __m256i ev = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)));
            __m256i od = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
            __m256i qc = _mm256_packus_epi16(ev, od);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            __m256i qn = _mm256_packus_epi16(ev, od);
            __m256i w  = _mm256_and_si256(_mm256_add_epi8(qc, qn), m03);
            s0 = kt3_mac16_cml(s0, w, xp +  0); s1 = kt3_mac16_cml(s1, w, xp +  4);
            s2 = kt3_mac16_cml(s2, w, xp +  8); s3 = kt3_mac16_cml(s3, w, xp + 12);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qc = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qn, qc), m03);
            s0 = kt3_mac16_cml(s0, w, xp + 16); s1 = kt3_mac16_cml(s1, w, xp + 20);
            s2 = kt3_mac16_cml(s2, w, xp + 24); s3 = kt3_mac16_cml(s3, w, xp + 28);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qn = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qc, qn), m03);
            s0 = kt3_mac16_cml(s0, w, xp + 32); s1 = kt3_mac16_cml(s1, w, xp + 36);
            s2 = kt3_mac16_cml(s2, w, xp + 40); s3 = kt3_mac16_cml(s3, w, xp + 44);

            ev = _mm256_mulhi_epu16(ev, m1); od = _mm256_mulhi_epu16(od, m1);
            qc = _mm256_packus_epi16(ev, od);
            w  = _mm256_and_si256(_mm256_add_epi8(qn, qc), m03);
            s0 = kt3_mac16_cml(s0, w, xp + 48); s1 = kt3_mac16_cml(s1, w, xp + 52);
            s2 = kt3_mac16_cml(s2, w, xp + 56); s3 = kt3_mac16_cml(s3, w, xp + 60);

            s0 = kt3_mac16_cml(s0, qc, xp + 64); s1 = kt3_mac16_cml(s1, qc, xp + 68);
            s2 = kt3_mac16_cml(s2, qc, xp + 72); s3 = kt3_mac16_cml(s3, qc, xp + 76);
        }
        const __m256i one16 = _mm256_set1_epi16(1);
        const __m256i a0 = _mm256_madd_epi16(s0, one16), a1 = _mm256_madd_epi16(s1, one16);
        const __m256i a2 = _mm256_madd_epi16(s2, one16), a3 = _mm256_madd_epi16(s3, one16);
        const __m256 anchor = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_anchor_fp16))), _mm256_set1_ps(1.0f / 255.0f));
        const __m256 wsc = _mm256_mul_ps(anchor, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sub_scales_u8 + b * 8)))));
        const float* xsb = xs + b * 4;
        const int32_t* zpb = xsum + b * 4;
        _mm256_storeu_ps(y + 0 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, _mm256_set1_epi32(zpb[0]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[0])), _mm256_loadu_ps(y + 0 * M)));
        _mm256_storeu_ps(y + 1 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1, _mm256_set1_epi32(zpb[1]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[1])), _mm256_loadu_ps(y + 1 * M)));
        _mm256_storeu_ps(y + 2 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a2, _mm256_set1_epi32(zpb[2]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[2])), _mm256_loadu_ps(y + 2 * M)));
        _mm256_storeu_ps(y + 3 * M, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a3, _mm256_set1_epi32(zpb[3]))), _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[3])), _mm256_loadu_ps(y + 3 * M)));
    }
}

// ============================================================================
// 2. KLAT_D4_175: Zero-LUT 7-Bit Parity D4 (14 B/64w = 1.750 bpw payload, 0 CB regs)
//    lo_3 = lo_0 ^ lo_1 ^ lo_2 -> u_i in {0,2,4,6}, ZP = 3 (true level in {-3,-1,+1,+3})
// ============================================================================
__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
static inline void decode64_klat_d4_rpl(const uint8_t* p14, __m256i& w_lo, __m256i& w_hi) {
    const __m128i raw   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p14));
    const __m128i par   = _mm_xor_si128(raw, _mm_xor_si128(_mm_bsrli_si128(raw, 1), _mm_bsrli_si128(raw, 2)));
    const __m128i p_ins = _mm_shuffle_epi8(par, _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0, 7));
    const __m128i full  = _mm_or_si128(_mm_and_si128(raw, _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0, 0)), p_ins);
    const __m256i b256  = _mm256_broadcastsi128_si256(full);
    const __m256i ctl0  = _mm256_setr_epi8(-1,-1,-1,-1,-1, 3, 0,-1, -1,-1,-1,-1,-1, 4, 1,-1, -1,-1,-1,-1,-1, 5, 2,-1, -1,-1,-1,-1,-1, 6,14,-1);
    const __m256i ctl1  = _mm256_setr_epi8(-1,-1,-1,-1,-1,10, 7,-1, -1,-1,-1,-1,-1,11, 8,-1, -1,-1,-1,-1,-1,12, 9,-1, -1,-1,-1,-1,-1,13,15,-1);
    const __m256i bsel  = _mm256_set1_epi64x(static_cast<long long>(kBitSel64));
    w_lo = _mm256_gf2p8affine_epi64_epi8(bsel, _mm256_shuffle_epi8(b256, ctl0), 0x00);
    w_hi = _mm256_gf2p8affine_epi64_epi8(bsel, _mm256_shuffle_epi8(b256, ctl1), 0x00);
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i expand_4b_cml(uint32_t b32, uint8_t val) {
    const __m256i shuf = _mm256_set_epi8(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2, 1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    const __m256i bm   = _mm256_set1_epi64x(static_cast<long long>(kBitSel64));
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(b32)), shuf), bm), bm),
                            _mm256_set1_epi8(static_cast<char>(val)));
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline void decode64_klat_d4_cml(const uint8_t* p14, __m256i& w_lo, __m256i& w_hi) {
    const uint32_t lo_a = uint32_t(p14[0]) | (uint32_t(p14[1])<<8) | (uint32_t(p14[2])<<16) | (uint32_t(p14[0]^p14[1]^p14[2])<<24);
    uint32_t hi_a = 0; std::memcpy(&hi_a, p14 + 3, 4);
    const uint32_t lo_b = uint32_t(p14[7]) | (uint32_t(p14[8])<<8) | (uint32_t(p14[9])<<16) | (uint32_t(p14[7]^p14[8]^p14[9])<<24);
    uint32_t hi_b = 0; std::memcpy(&hi_b, p14 + 10, 4);
    w_lo = _mm256_or_si256(expand_4b_cml(lo_a, 0x02), expand_4b_cml(hi_a, 0x04));
    w_hi = _mm256_or_si256(expand_4b_cml(lo_b, 0x02), expand_4b_cml(hi_b, 0x04));
}

__attribute__((noinline, target("avx2,fma,f16c,avxvnni,gfni")))
inline void gemm_klat_d4_b4_rpl(const uint16_t* __restrict row_rms, const uint8_t* __restrict scales_4b,
                                const uint8_t* __restrict payload14, const ActBlockQ8_64* __restrict x,
                                float* __restrict y, size_t m0, size_t m1, size_t M, size_t K) {
    const size_t G = K / 64, scs = (G + 1) >> 1;
    const ActBlockQ8_64 *xb0 = x, *xb1 = x + G, *xb2 = x + 2*G, *xb3 = x + 3*G;
    for (size_t m = m0; m < m1; ++m) {
        const float r0 = _cvtsh_ss(row_rms[m]) * (1.0f / 15.0f);
        const uint8_t *sc = scales_4b + m * scs, *pw = payload14 + m * G * 14;
        __m128 accf = _mm_setzero_ps();
        for (size_t g = 0; g < G; ++g) {
            __m256i wl, wh; decode64_klat_d4_rpl(pw + g * 14, wl, wh);
            __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs))), wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs+32)));
            __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs))), wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs+32)));
            __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs))), wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs+32)));
            __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs))), wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs+32)));
            const uint8_t q4 = (g & 1u) ? (sc[g >> 1] >> 4) : (sc[g >> 1] & 0x0Fu);
            const __m128i zpv = _mm_mullo_epi32(_mm_set1_epi32(3), _mm_setr_epi32(xb0[g].sum_q, xb1[g].sum_q, xb2[g].sum_q, xb3[g].sum_q));
            accf = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_i32_avx2(a0,a1,a2,a3), zpv)),
                                _mm_mul_ps(_mm_set1_ps(static_cast<float>(q4)), _mm_setr_ps(xb0[g].scale, xb1[g].scale, xb2[g].scale, xb3[g].scale)), accf);
        }
        alignas(16) float out4[4]; _mm_store_ps(out4, _mm_mul_ps(accf, _mm_set1_ps(r0)));
        y[0*M+m]=out4[0]; y[1*M+m]=out4[1]; y[2*M+m]=out4[2]; y[3*M+m]=out4[3];
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
inline void gemm_klat_d4_b4_cml(const uint16_t* __restrict row_rms, const uint8_t* __restrict scales_4b,
                                const uint8_t* __restrict payload14, const ActBlockQ8_64* __restrict x,
                                float* __restrict y, size_t m0, size_t m1, size_t M, size_t K) {
    const size_t G = K / 64, scs = (G + 1) >> 1;
    const __m256i one16 = _mm256_set1_epi16(1);
    const ActBlockQ8_64 *xb0 = x, *xb1 = x + G, *xb2 = x + 2*G, *xb3 = x + 3*G;
    for (size_t m = m0; m < m1; ++m) {
        const float r0 = _cvtsh_ss(row_rms[m]) * (1.0f / 15.0f);
        const uint8_t *sc = scales_4b + m * scs, *pw = payload14 + m * G * 14;
        __m128 accf = _mm_setzero_ps();
        for (size_t g = 0; g < G; ++g) {
            __m256i wl, wh; decode64_klat_d4_cml(pw + g * 14, wl, wh);
            // Max int16 lane = 2 * 2 * 6 * 127 = 3,048 << 32,767 (0 saturation!)
            __m256i a0 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs))), _mm256_maddubs_epi16(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs+32)))), one16);
            __m256i a1 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs))), _mm256_maddubs_epi16(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs+32)))), one16);
            __m256i a2 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs))), _mm256_maddubs_epi16(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs+32)))), one16);
            __m256i a3 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs))), _mm256_maddubs_epi16(wh, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs+32)))), one16);
            const uint8_t q4 = (g & 1u) ? (sc[g >> 1] >> 4) : (sc[g >> 1] & 0x0Fu);
            const __m128i zpv = _mm_mullo_epi32(_mm_set1_epi32(3), _mm_setr_epi32(xb0[g].sum_q, xb1[g].sum_q, xb2[g].sum_q, xb3[g].sum_q));
            accf = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_i32_avx2(a0,a1,a2,a3), zpv)),
                                _mm_mul_ps(_mm_set1_ps(static_cast<float>(q4)), _mm_setr_ps(xb0[g].scale, xb1[g].scale, xb2[g].scale, xb3[g].scale)), accf);
        }
        alignas(16) float out4[4]; _mm_store_ps(out4, _mm_mul_ps(accf, _mm_set1_ps(r0)));
        y[0*M+m]=out4[0]; y[1*M+m]=out4[1]; y[2*M+m]=out4[2]; y[3*M+m]=out4[3];
    }
}

// ============================================================================
// 3. TC64-2: 1.58-Bit Base-3 81-State Trellis (13 B/64w = 1.625 bpw payload, M_h = 515)
//    100% Register-Only 5x13 -> 2x32 vpshufb transpose (0 stack buffers, 0 spills!)
// ============================================================================
alignas(32) static constexpr int8_t kTc2ShufW0[5][32] = {
    { 0,-1,-1,-1,-1,  1,-1,-1,-1,-1,  2,-1,-1,-1,-1,  3,   -1,-1,-1,-1,  4,-1,-1,-1,-1,  5,-1,-1,-1,-1,  6,-1},
    {-1, 0,-1,-1,-1, -1, 1,-1,-1,-1, -1, 2,-1,-1,-1, -1,    3,-1,-1,-1, -1, 4,-1,-1,-1, -1, 5,-1,-1,-1, -1, 6},
    {-1,-1, 0,-1,-1, -1,-1, 1,-1,-1, -1,-1, 2,-1,-1, -1,   -1, 3,-1,-1, -1,-1, 4,-1,-1, -1,-1, 5,-1,-1, -1,-1},
    {-1,-1,-1, 0,-1, -1,-1,-1, 1,-1, -1,-1,-1, 2,-1, -1,   -1,-1, 3,-1, -1,-1,-1, 4,-1, -1,-1,-1, 5,-1, -1,-1},
    {-1,-1,-1,-1, 0, -1,-1,-1,-1, 1, -1,-1,-1,-1, 2, -1,   -1,-1,-1, 3, -1,-1,-1,-1, 4, -1,-1,-1,-1, 5, -1,-1}
};
alignas(32) static constexpr int8_t kTc2ShufW1[5][32] = {
    {-1,-1,-1, 7,-1, -1,-1,-1, 8,-1, -1,-1,-1, 9,-1, -1,   -1,-1,10,-1, -1,-1,-1,11,-1, -1,-1,-1,12,-1, -1,-1},
    {-1,-1,-1,-1, 7, -1,-1,-1,-1, 8, -1,-1,-1,-1, 9, -1,   -1,-1,-1,10, -1,-1,-1,-1,11, -1,-1,-1,-1,12, -1,-1},
    { 6,-1,-1,-1,-1,  7,-1,-1,-1,-1,  8,-1,-1,-1,-1,  9,   -1,-1,-1,-1, 10,-1,-1,-1,-1, 11,-1,-1,-1,-1, 12,-1},
    {-1, 6,-1,-1,-1, -1, 7,-1,-1,-1, -1, 8,-1,-1,-1, -1,    9,-1,-1,-1, -1,10,-1,-1,-1, -1,11,-1,-1,-1, -1,12},
    {-1,-1, 6,-1,-1, -1,-1, 7,-1,-1, -1,-1, 8,-1,-1, -1,   -1, 9,-1,-1, -1,-1,10,-1,-1, -1,-1,11,-1,-1, -1,-1}
};

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i tc2_hash16_bcast(__m256i e, __m128i lut) {
    const __m256i z = _mm256_and_si256(_mm256_mullo_epi16(e, _mm256_set1_epi16(515)), _mm256_set1_epi16(1023));
    const __m256i j = _mm256_and_si256(_mm256_xor_si256(z, _mm256_xor_si256(_mm256_srli_epi16(z, 4), _mm256_srli_epi16(z, 6))), _mm256_set1_epi16(15));
    return _mm256_broadcastsi128_si256(_mm_shuffle_epi8(lut, _mm_packus_epi16(_mm256_castsi256_si128(j), _mm256_extracti128_si256(j, 1))));
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline void tc64_2_unpack64_lut(const uint8_t* p13, __m128i lut, __m256i& w0, __m256i& w1) {
    const __m128i b   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p13));
    __m256i cq        = _mm256_cvtepu8_epi16(b);
    __m256i pq        = _mm256_cvtepu8_epi16(_mm_bslli_si128(b, 1));
    const __m256i prv = pq;
    const __m256i m1  = _mm256_set1_epi16(21846);

    const __m256i d4 = tc2_hash16_bcast(cq, lut);
    w0 = _mm256_shuffle_epi8(d4, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW0[4])));
    w1 = _mm256_shuffle_epi8(d4, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW1[4])));

    cq = _mm256_mulhi_epu16(cq, m1); pq = _mm256_mulhi_epu16(pq, m1);
    const __m256i d3 = tc2_hash16_bcast(_mm256_add_epi16(cq, _mm256_mullo_epi16(_mm256_sub_epi16(prv, _mm256_mullo_epi16(pq, _mm256_set1_epi16(3))), _mm256_set1_epi16(81))), lut);
    w0 = _mm256_or_si256(w0, _mm256_shuffle_epi8(d3, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW0[3]))));
    w1 = _mm256_or_si256(w1, _mm256_shuffle_epi8(d3, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW1[3]))));

    cq = _mm256_mulhi_epu16(cq, m1); pq = _mm256_mulhi_epu16(pq, m1);
    const __m256i d2 = tc2_hash16_bcast(_mm256_add_epi16(cq, _mm256_mullo_epi16(_mm256_sub_epi16(prv, _mm256_mullo_epi16(pq, _mm256_set1_epi16(9))), _mm256_set1_epi16(27))), lut);
    w0 = _mm256_or_si256(w0, _mm256_shuffle_epi8(d2, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW0[2]))));
    w1 = _mm256_or_si256(w1, _mm256_shuffle_epi8(d2, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW1[2]))));

    cq = _mm256_mulhi_epu16(cq, m1); pq = _mm256_mulhi_epu16(pq, m1);
    const __m256i d1 = tc2_hash16_bcast(_mm256_add_epi16(cq, _mm256_mullo_epi16(_mm256_sub_epi16(prv, _mm256_mullo_epi16(pq, _mm256_set1_epi16(27))), _mm256_set1_epi16(9))), lut);
    w0 = _mm256_or_si256(w0, _mm256_shuffle_epi8(d1, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW0[1]))));
    w1 = _mm256_or_si256(w1, _mm256_shuffle_epi8(d1, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW1[1]))));

    cq = _mm256_mulhi_epu16(cq, m1); pq = _mm256_mulhi_epu16(pq, m1);
    const __m256i d0 = tc2_hash16_bcast(_mm256_add_epi16(cq, _mm256_mullo_epi16(_mm256_sub_epi16(prv, _mm256_mullo_epi16(pq, _mm256_set1_epi16(81))), _mm256_set1_epi16(3))), lut);
    w0 = _mm256_or_si256(w0, _mm256_shuffle_epi8(d0, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW0[0]))));
    w1 = _mm256_or_si256(w1, _mm256_shuffle_epi8(d0, _mm256_load_si256(reinterpret_cast<const __m256i*>(kTc2ShufW1[0]))));
}

static inline int tc64_2_scale_mult(const uint8_t* sc, size_t G, size_t g) {
    const size_t bit = 3 * g, i = bit >> 3, len = (3 * G + 7) >> 3;
    int z = sc[i]; if (i + 1 < len) z |= static_cast<int>(sc[i + 1]) << 8;
    return static_cast<int>((0x100b080706050403ULL >> (8 * ((z >> (bit & 7u)) & 7))) & 0xFFu);
}

__attribute__((noinline, target("avx2,fma,f16c,avxvnni,gfni")))
inline void gemm_tc64_2_b4_rpl(const uint16_t* __restrict row_rms, const uint8_t* __restrict scales_3b,
                               const uint8_t* __restrict payload13, const ActBlockQ8_64* __restrict x,
                               float* __restrict y, size_t m0, size_t m1, size_t M, size_t K) {
    const size_t G = K / 64, scs = (3 * G + 7) >> 3;
    const __m128i lut = _mm_setr_epi8(0,21,35,47,57,66,75,83, 91,99,108,117,127,
                                      static_cast<char>(139), static_cast<char>(153), static_cast<char>(174));
    const ActBlockQ8_64 *xb0 = x, *xb1 = x + G, *xb2 = x + 2*G, *xb3 = x + 3*G;
    for (size_t m = m0; m < m1; ++m) {
        const float r0 = _cvtsh_ss(row_rms[m]) * (1.0f / 256.0f);
        const uint8_t *sc = scales_3b + m * scs, *pw = payload13 + m * G * 13;
        __m128 accf = _mm_setzero_ps();
        for (size_t g = 0; g < G; ++g) {
            __m256i w0, w1; tc64_2_unpack64_lut(pw + g * 13, lut, w0, w1);
            __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs))), w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs+32)));
            __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs))), w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs+32)));
            __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs))), w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs+32)));
            __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs))), w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs+32)));
            const __m128i zpv = _mm_mullo_epi32(_mm_set1_epi32(87), _mm_setr_epi32(xb0[g].sum_q, xb1[g].sum_q, xb2[g].sum_q, xb3[g].sum_q));
            accf = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_i32_avx2(a0,a1,a2,a3), zpv)),
                                _mm_mul_ps(_mm_set1_ps(static_cast<float>(tc64_2_scale_mult(sc, G, g))), _mm_setr_ps(xb0[g].scale, xb1[g].scale, xb2[g].scale, xb3[g].scale)), accf);
        }
        alignas(16) float out4[4]; _mm_store_ps(out4, _mm_mul_ps(accf, _mm_set1_ps(r0)));
        y[0*M+m]=out4[0]; y[1*M+m]=out4[1]; y[2*M+m]=out4[2]; y[3*M+m]=out4[3];
    }
}

__attribute__((noinline, target("avx2,fma,f16c")))
inline void gemm_tc64_2_b4_cml(const uint16_t* __restrict row_rms, const uint8_t* __restrict scales_3b,
                               const uint8_t* __restrict payload13, const ActBlockQ8_64* __restrict x,
                               float* __restrict y, size_t m0, size_t m1, size_t M, size_t K) {
    const size_t G = K / 64, scs = (3 * G + 7) >> 3;
    const __m128i lut = _mm_setr_epi8(-87,-66,-52,-40,-30,-21,-12,-4, 4,12,21,30,40,52,66,87);
    const __m256i one16 = _mm256_set1_epi16(1);
    const ActBlockQ8_64 *xb0 = x, *xb1 = x + G, *xb2 = x + 2*G, *xb3 = x + 3*G;
    for (size_t m = m0; m < m1; ++m) {
        const float r0 = _cvtsh_ss(row_rms[m]) * (1.0f / 256.0f);
        const uint8_t *sc = scales_3b + m * scs, *pw = payload13 + m * G * 13;
        __m128 accf = _mm_setzero_ps();
        for (size_t g = 0; g < G; ++g) {
            __m256i w0, w1; tc64_2_unpack64_lut(pw + g * 13, lut, w0, w1);
            // Max int16 lane = 2 * 87 * 127 = 22,098 <= 32,767 (0 saturation!)
            const __m256i aw0 = _mm256_abs_epi8(w0), aw1 = _mm256_abs_epi8(w1);
            __m256i a0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs)), w0)), one16),
                                          _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb0[g].qs+32)), w1)), one16));
            __m256i a1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs)), w0)), one16),
                                          _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb1[g].qs+32)), w1)), one16));
            __m256i a2 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs)), w0)), one16),
                                          _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb2[g].qs+32)), w1)), one16));
            __m256i a3 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs)), w0)), one16),
                                          _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xb3[g].qs+32)), w1)), one16));
            accf = _mm_fmadd_ps(_mm_cvtepi32_ps(hsum4_i32_avx2(a0,a1,a2,a3)),
                                _mm_mul_ps(_mm_set1_ps(static_cast<float>(tc64_2_scale_mult(sc, G, g))), _mm_setr_ps(xb0[g].scale, xb1[g].scale, xb2[g].scale, xb3[g].scale)), accf);
        }
        alignas(16) float out4[4]; _mm_store_ps(out4, _mm_mul_ps(accf, _mm_set1_ps(r0)));
        y[0*M+m]=out4[0]; y[1*M+m]=out4[1]; y[2*M+m]=out4[2]; y[3*M+m]=out4[3];
    }
}

} // namespace kettle::wave4
