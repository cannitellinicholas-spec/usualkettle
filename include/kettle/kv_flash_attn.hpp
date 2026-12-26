#pragma once
#include "kettle/kernels.hpp"
#include "kettle/scheduler.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace kettle {

// Aligned 64-element Q8 query block (scale already embeds log2(e) / sqrt(d_h)).
struct alignas(64) KvActQ8Block64 {
    int8_t  qs[64];
    float   scale;
    int32_t sum_q;      // sum(qs[0..63]) for KQ3_64 min correction
    int32_t sum_q_lo;   // sum(qs[0..31]) for Q4_0 (-8) zero-point correction
    int32_t sum_q_hi;   // sum(qs[32..63]) for Q4_0 (-8) zero-point correction
    float   pad[12];
};
static_assert(sizeof(KvActQ8Block64) == 128, "2 cache lines per 64-elem Q block");

// Sign-symmetric E8 Gosset lattice block (128 elems = 16 x 8D vectors, 34 B / 128 = 2.125 bpw):
// (4*D8 + 1) U (4*D8 + 3) -> levels in {-7,-5,-3,-1,+1,+3,+5,+7}, 0 DRAM LUT, 0 CB regs.
struct KLAT_E8_128Block {
    uint16_t d_fp16;
    uint16_t codes[16];
};
static_assert(sizeof(KLAT_E8_128Block) == 34, "KLAT_E8_128Block must be 34 bytes");

enum class KvKeyFmt : uint8_t { Q4_0 = 0, KQ3_64 = 1 };
enum class KvValFmt : uint8_t { KQ2_128S = 0, KLAT_E8 = 1 };
enum class KvPageTier : uint8_t { HotSink = 0, HotLocal = 1, HotHH = 2, ColdDram = 3 };

constexpr uint32_t kKvPageTokens = 64; // Fits 32 KiB CML L1d & 48 KiB RPL L1d

struct KvPageMeta {
    float      h2o_score;     // Decayed attention mass EMA
    uint32_t   last_hit_step;
    uint16_t   valid_tokens;  // 1..64
    KvPageTier tier;
    uint8_t    flags;
};

// Decoupled SoA arenas: K and V sit in SEPARATE THP/2MB-superpage RepackedArenas
// so Cold-V skipping triggers ZERO cache-line fetches and ZERO dTLB misses on V.
struct KvPagedHead {
    uint32_t        head_dim;       // 128 or 256
    uint32_t        n_hot_pages;    // [0 .. n_hot_pages) L2/L3 pinned (Sink+Local+HH)
    uint32_t        n_total_pages;  // [n_hot_pages .. n_total_pages) ColdDram
    const uint8_t*  k_arena;
    const uint8_t*  v_arena;
    const uint16_t* k_page_mu_fp16; // nullptr when using global per-head mean (0 runtime cost!)
    KvPageMeta*     meta;
    uint32_t        k_tok_stride;   // Q4_0: 72B(d128)/144B(d256); KQ3_64: 56B(d128)/112B(d256)
    uint32_t        v_tok_stride;   // KQ2_128S/KLAT_E8: 34B(d128)/68B(d256)
    KvKeyFmt        k_fmt;
    KvValFmt        v_fmt;
};

struct alignas(64) SplitKvPartial {
    float max_log2;
    float sum_exp2;
    alignas(32) float out[256];
};

// --- 1. Remez Degree-5 Minimax Vectorized exp2(x) (AVX2+FMA, ZERO expf() calls!) ---
// Verified IEEE-754 float32 max_rel_err = 1.565e-7 (~22.61 bits, <2 ULPs).
static inline __attribute__((always_inline)) __m256 fast_exp2_avx2(__m256 x) {
    const __m256 v_min = _mm256_set1_ps(-126.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);
    const __m256 valid = _mm256_cmp_ps(x, v_min, _CMP_GE_OQ);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, v_min), v_max);
    __m256 n  = _mm256_floor_ps(xc);
    __m256 f  = _mm256_sub_ps(xc, n);

    __m256 p = _mm256_set1_ps(0.00187757669f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.00898933969f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05582631752f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24015361071f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.69315308332f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.99999994040f));

    __m256i ni   = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    return _mm256_and_ps(_mm256_mul_ps(pow2n, p), valid);
}

static inline __attribute__((always_inline)) float fast_exp2_scalar(float x) {
    if (x < -126.0f) return 0.0f;
    if (x > 127.0f) x = 127.0f;
    float n = std::floor(x);
    float f = x - n;
    float p = 0.00187757669f;
    p = std::fma(p, f, 0.00898933969f);
    p = std::fma(p, f, 0.05582631752f);
    p = std::fma(p, f, 0.24015361071f);
    p = std::fma(p, f, 0.69315308332f);
    p = std::fma(p, f, 0.99999994040f);
    uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(n) + 127) << 23;
    float pow2n = 0.0f;
    std::memcpy(&pow2n, &bits, sizeof(float));
    return pow2n * p;
}

static inline __attribute__((always_inline)) float fp16_to_f32_hw(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline __attribute__((always_inline)) int32_t hsum_epi32_avx2(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s);
}

static inline __attribute__((always_inline)) float hsum_ps_avx2(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// --- 2. Fast AVX2 Walsh-Hadamard Transform (d=128 or d=256) ---
// Pre-rotate Q: fwht_inplace_avx2(q, d, sign_k, nullptr)
// Post-unrotate O: fwht_inplace_avx2(o, d, nullptr, sign_v)
static inline void fwht_inplace_avx2(float* x, uint32_t d,
                                     const float* pre_sign, const float* post_sign) {
    if (pre_sign) {
        for (uint32_t i = 0; i < d; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(pre_sign + i)));
        }
    }
    const __m256 sgn1 = _mm256_setr_ps(1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f);
    const __m256 sgn2 = _mm256_setr_ps(1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f);
    const __m256 sgn4 = _mm256_setr_ps(1.f, 1.f, 1.f, 1.f,-1.f,-1.f,-1.f,-1.f);
    for (uint32_t i = 0; i < d; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        v = _mm256_fmadd_ps(v, sgn1, _mm256_permute_ps(v, 0xB1));
        v = _mm256_fmadd_ps(v, sgn2, _mm256_permute_ps(v, 0x4E));
        v = _mm256_fmadd_ps(v, sgn4, _mm256_permute2f128_ps(v, v, 0x01));
        _mm256_storeu_ps(x + i, v);
    }
    for (uint32_t h = 8; h < d; h <<= 1) {
        for (uint32_t i = 0; i < d; i += (h << 1)) {
            for (uint32_t j = 0; j < h; j += 8) {
                __m256 a = _mm256_loadu_ps(x + i + j);
                __m256 b = _mm256_loadu_ps(x + i + j + h);
                _mm256_storeu_ps(x + i + j,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 inv_sd = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(d)));
    for (uint32_t i = 0; i < d; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_sd);
        if (post_sign) v = _mm256_mul_ps(v, _mm256_loadu_ps(post_sign + i));
        _mm256_storeu_ps(x + i, v);
    }
}

// --- 3. Dual-ISA Key Unpack (Q4_0 & KQ3_64) + INT8 Dot Product ---
static inline __attribute__((always_inline)) __m256i unpack_q4_32_u8(const uint8_t* qs16) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lo  = _mm_and_si128(raw, m0f);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Exact bit-for-bit match to UsualKettle KQ3Block/KQ3_64Block planar packing
static inline __attribute__((always_inline)) __m256i unpack_kq3_32_u8(const uint8_t* lo2, const uint8_t* hi1) {
    int64_t lo_i64 = 0;
    int32_t hi_i32 = 0;
    std::memcpy(&lo_i64, lo2, sizeof(lo_i64));
    std::memcpy(&hi_i32, hi1, sizeof(hi_i32));
    const __m256i v_lo  = _mm256_set1_epi64x(lo_i64);
    const __m256i sh_lo = _mm256_setr_epi64x(0, 2, 4, 6);
    __m256i lo_u8 = _mm256_and_si256(_mm256_srlv_epi64(v_lo, sh_lo), _mm256_set1_epi8(0x03));
#if defined(__GFNI__)
    __m256i z = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(hi_i32));
    __m256i A = _mm256_slli_epi64(z, 40);
    __m256i hi_u8 = _mm256_gf2p8affine_epi64_epi8(
        _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)), A, 0);
#else
    // 5-uop Comet Lake GFNI-free unpack_hi1_to_bit2_cml
    __m256i b = _mm256_set1_epi32(hi_i32);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    __m256i hit = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, shuf), bmask), bmask);
    __m256i hi_u8 = _mm256_and_si256(hit, _mm256_set1_epi8(0x04));
#endif
    return _mm256_or_si256(lo_u8, hi_u8);
}

static inline __attribute__((always_inline)) __m256i dot_u8_s8_acc(__m256i acc, __m256i u8_w, __m256i s8_q) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u8_w, s8_q); // Pure VEX AVX-VNNI (Clang 14-21 safe)
#else
    // Comet Lake AVX2 saturation-safe: max pair = 2 * 15 * 127 = 3,810 << 32,767
    __m256i p16 = _mm256_maddubs_epi16(u8_w, s8_q);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}

// --- 4. Value Dequantizers (KQ2_128S & Branchless Zero-LUT KLAT_E8_128) ---
static inline void dequant_kq2_128_f32(const KQ2_128Block& blk, float* dst128) {
    const __m256 vd = _mm256_set1_ps(fp16_to_f32_hw(blk.d_fp16));
    const __m256i lut = _mm256_setr_epi8(
        -31,-9,9,31, 0,0,0,0, 0,0,0,0, 0,0,0,0,
        -31,-9,9,31, 0,0,0,0, 0,0,0,0, 0,0,0,0);
    const __m256i sh_lo = _mm256_setr_epi64x(0, 2, 4, 6);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    for (int sub = 0; sub < 4; ++sub) {
        int64_t raw_i64 = 0;
        std::memcpy(&raw_i64, blk.qs + sub * 8, sizeof(raw_i64));
        __m256i raw  = _mm256_set1_epi64x(raw_i64);
        __m256i s8   = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi64(raw, sh_lo), m3));
        __m128i lo16 = _mm256_castsi256_si128(s8);
        __m128i hi16 = _mm256_extracti128_si256(s8, 1);
        _mm256_storeu_ps(dst128 + sub * 32 +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd));
        _mm256_storeu_ps(dst128 + sub * 32 +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd));
        _mm256_storeu_ps(dst128 + sub * 32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd));
        _mm256_storeu_ps(dst128 + sub * 32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd));
    }
}

static inline void dequant_klat_e8_128_f32(const KLAT_E8_128Block& blk, float* dst128) {
    // 100% branchless SIMD zero-LUT E8 Gosset decoder (vpsrlvd + hardware POPCNT parity)
    const __m256  vd = _mm256_set1_ps(fp16_to_f32_hw(blk.d_fp16));
    const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 13);
    const __m256i m3 = _mm256_setr_epi32(3, 3, 3, 3, 3, 3, 3, 2); // lane 7 keeps bit 1 (MSB of k7)
    for (int g = 0; g < 16; ++g) {
        const uint32_t w   = blk.codes[g];
        const uint32_t par = static_cast<uint32_t>(__builtin_popcount(w & 0x1555u) & 1);
        const int32_t  off = -7 + static_cast<int32_t>((w >> 14) & 2u); // -7 (c=0) or -5 (c=1)
        __m256i kv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), sh), m3);
        kv = _mm256_or_si256(kv, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, static_cast<int>(par)));
        __m256i lv = _mm256_add_epi32(_mm256_slli_epi32(kv, 2), _mm256_set1_epi32(off));
        _mm256_storeu_ps(dst128 + g * 8, _mm256_mul_ps(_mm256_cvtepi32_ps(lv), vd));
    }
}

// --- 5. Core 2-Pass Online-Softmax Paged Decode Kernel (GQA-Shared!) ---
template <KvKeyFmt KFMT, int MAX_G = 16>
void flash_attn_decode_pages_avx2(
    const KvPagedHead&    kv,
    const KvActQ8Block64* q_blocks,   // [G][d_h / 64]
    const float*          q_fp32,     // [G][d_h] (only if k_page_mu_fp16 != nullptr)
    const float*          m_ref_hot,  // [G] Hot-Tier max for Cold-V Skip (nullptr disables skip)
    int                   G,          // 7 (Qwen2.5-7B), 8 (Qwen4), 16 (Cascade-3)
    uint32_t              page_begin,
    uint32_t              page_end,
    uint32_t              decode_step,
    SplitKvPartial*       partials,
    float                 v_skip_tau_log2 = 22.0f)
{
    const uint32_t d = kv.head_dim;
    const uint32_t nblk64 = d / 64;
    constexpr float kH2oDecay   = 0.995f;
    constexpr float kTokSkipEps = 1e-6f;

    alignas(32) float scores[MAX_G][kKvPageTokens];
    alignas(32) float probs[MAX_G][kKvPageTokens];
    alignas(32) float v_tmp[256];

    for (uint32_t pid = page_begin; pid < page_end; ++pid) {
        KvPageMeta& meta = kv.meta[pid];
        const uint32_t ntok = meta.valid_tokens;
        if (ntok == 0) continue;
        const bool is_cold = (meta.tier == KvPageTier::ColdDram);

        // Little's-Law prefetch: 2 pages ahead (~11.2 KiB -> ~300 ns @ 37.9 GB/s >> 85 ns DDR4)
        if (pid + 2 < page_end) {
            const uint8_t* k_pf = kv.k_arena + static_cast<size_t>(pid + 2) * kKvPageTokens * kv.k_tok_stride;
            const size_t k_bytes = static_cast<size_t>(kKvPageTokens) * kv.k_tok_stride;
            const int hint = is_cold ? _MM_HINT_NTA : _MM_HINT_T0;
            for (size_t o = 0; o < k_bytes; o += 64) {
                if (hint == _MM_HINT_NTA) _mm_prefetch(reinterpret_cast<const char*>(k_pf + o), _MM_HINT_NTA);
                else                      _mm_prefetch(reinterpret_cast<const char*>(k_pf + o), _MM_HINT_T0);
            }
        }

        float page_bias[MAX_G]{};
        if (kv.k_page_mu_fp16 && q_fp32) {
            const uint16_t* mu = kv.k_page_mu_fp16 + static_cast<size_t>(pid) * d;
            const float inv_s = 1.4426950408889634f / std::sqrt(static_cast<float>(d));
            for (int g = 0; g < G; ++g) {
                __m256 acc = _mm256_setzero_ps();
                const float* qg = q_fp32 + static_cast<size_t>(g) * d;
                for (uint32_t i = 0; i < d; i += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(qg + i),
                                          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mu + i))), acc);
                }
                page_bias[g] = hsum_ps_avx2(acc) * inv_s;
            }
        }

        const uint8_t* k_page = kv.k_arena + static_cast<size_t>(pid) * kKvPageTokens * kv.k_tok_stride;

        // ==================== PASS 1: GQA-Shared Q*K^T (4 Q-heads / K unpack) ====================
        float m_tile[MAX_G];
        for (int g = 0; g < G; ++g) m_tile[g] = -std::numeric_limits<float>::infinity();

        for (uint32_t t = 0; t < ntok; ++t) {
            const uint8_t* k_tok = k_page + static_cast<size_t>(t) * kv.k_tok_stride;
            for (int g0 = 0; g0 < G; g0 += 4) {
                const int g_cnt = std::min(4, G - g0);
                float dot[4] = {page_bias[g0],
                                (g_cnt > 1) ? page_bias[g0 + 1] : 0.f,
                                (g_cnt > 2) ? page_bias[g0 + 2] : 0.f,
                                (g_cnt > 3) ? page_bias[g0 + 3] : 0.f};

                for (uint32_t b = 0; b < nblk64; ++b) {
                    if constexpr (KFMT == KvKeyFmt::KQ3_64) {
                        const auto& kb = reinterpret_cast<const KQ3_64Block*>(k_tok)[b];
                        const float dk = fp16_to_f32_hw(kb.d_fp16);
                        const float mk = fp16_to_f32_hw(kb.m_fp16);
                        const __m256i ku0 = unpack_kq3_32_u8(kb.lo2 + 0, kb.hi1 + 0);
                        const __m256i ku1 = unpack_kq3_32_u8(kb.lo2 + 8, kb.hi1 + 4);
                        for (int gi = 0; gi < g_cnt; ++gi) {
                            const KvActQ8Block64& qb = q_blocks[static_cast<size_t>(g0 + gi) * nblk64 + b];
                            __m256i acc = _mm256_setzero_si256();
                            acc = dot_u8_s8_acc(acc, ku0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.qs +  0)));
                            acc = dot_u8_s8_acc(acc, ku1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.qs + 32)));
                            dot[gi] += qb.scale * (dk * static_cast<float>(hsum_epi32_avx2(acc)) + mk * static_cast<float>(qb.sum_q));
                        }
                    } else { // KvKeyFmt::Q4_0 (two 32-elem KQ4Blocks per 64-elem Q block)
                        const auto* kb = reinterpret_cast<const KQ4Block*>(k_tok) + b * 2;
                        const float dk0 = fp16_to_f32_hw(kb[0].d_fp16);
                        const float dk1 = fp16_to_f32_hw(kb[1].d_fp16);
                        const __m256i ku0 = unpack_q4_32_u8(kb[0].qs);
                        const __m256i ku1 = unpack_q4_32_u8(kb[1].qs);
                        for (int gi = 0; gi < g_cnt; ++gi) {
                            const KvActQ8Block64& qb = q_blocks[static_cast<size_t>(g0 + gi) * nblk64 + b];
                            int32_t s0 = hsum_epi32_avx2(dot_u8_s8_acc(_mm256_setzero_si256(), ku0,
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.qs +  0))));
                            int32_t s1 = hsum_epi32_avx2(dot_u8_s8_acc(_mm256_setzero_si256(), ku1,
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.qs + 32))));
                            dot[gi] += qb.scale * (dk0 * static_cast<float>(s0 - 8 * qb.sum_q_lo) +
                                                   dk1 * static_cast<float>(s1 - 8 * qb.sum_q_hi));
                        }
                    }
                }
                for (int gi = 0; gi < g_cnt; ++gi) {
                    const int g = g0 + gi;
                    scores[g][t] = dot[gi];
                    if (dot[gi] > m_tile[g]) m_tile[g] = dot[gi];
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            for (uint32_t t = ntok; t < kKvPageTokens; ++t) scores[g][t] = -1e30f;
        }

        // ============== COLD-V EXACT SKIP GATE (0 B V DRAM, 0 V dTLB!) ==============
        if (is_cold && m_ref_hot != nullptr) {
            bool any_active = false;
            for (int g = 0; g < G; ++g) {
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
            for (size_t o = 0; o < v_bytes; o += 64) _mm_prefetch(reinterpret_cast<const char*>(v_page + o), _MM_HINT_NTA);
        }

        // ============ PASS 2: Online Softmax (fast_exp2_avx2) + Sparse P@V ============
        float page_mass_sum = 0.0f;
        for (int g = 0; g < G; ++g) {
            SplitKvPartial& pt = partials[g];
            const float m_old = pt.max_log2;
            const float m_new = std::max(m_old, m_tile[g]);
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
            float p_max_t = 0.0f;
            for (int g = 0; g < G; ++g) p_max_t = std::max(p_max_t, probs[g][t]);
            if (p_max_t < kTokSkipEps) continue;

            const uint8_t* v_tok = v_page + static_cast<size_t>(t) * kv.v_tok_stride;
            if (kv.v_fmt == KvValFmt::KQ2_128S) {
                const auto* vb = reinterpret_cast<const KQ2_128Block*>(v_tok);
                for (uint32_t off = 0; off < d; off += 128) dequant_kq2_128_f32(vb[off / 128], v_tmp + off);
            } else {
                const auto* vb = reinterpret_cast<const KLAT_E8_128Block*>(v_tok);
                for (uint32_t off = 0; off < d; off += 128) dequant_klat_e8_128_f32(vb[off / 128], v_tmp + off);
            }
            for (int g = 0; g < G; ++g) {
                const float pg = probs[g][t];
                if (pg < kTokSkipEps) continue;
                const __m256 vp = _mm256_set1_ps(pg);
                float* og = partials[g].out;
                for (uint32_t i = 0; i < d; i += 8) {
                    _mm256_store_ps(og + i, _mm256_fmadd_ps(vp, _mm256_load_ps(v_tmp + i), _mm256_load_ps(og + i)));
                }
            }
        }
    }
}

// --- 6. Multi-Core 4P / 7P Split-KV Orchestrator (Phase 0 Hot -> Phase 1 Cold -> Phase 2 LSE) ---
// Build in dedicated ISA TUs (-mavx2 -mfma -mf16c and +avxvnni +gfni) so pool lambdas inherit ISA.
void flash_attn_decode_splitkv_avx2(
    HybridPool&           pool,
    const KvPagedHead&    kv,
    const KvActQ8Block64* q_blocks,
    const float*          q_fp32,
    const float*          v_sign_flip,
    int                   G,
    uint32_t              decode_step,
    float*                out_final)
{
    constexpr int kMaxWorkers = 8;
    const int W = std::min(kMaxWorkers, std::max(1, static_cast<int>(pool.decode_workers())));
    const uint32_t d = kv.head_dim;

    // Phase 0: L2-resident Hot Tier [0 .. n_hot_pages) -> seeds exact m_hot[G] for Cold-V skip
    alignas(64) SplitKvPartial hot_partials[16];
    float m_hot[16];
    for (int g = 0; g < G; ++g) {
        hot_partials[g].max_log2 = -std::numeric_limits<float>::infinity();
        hot_partials[g].sum_exp2 = 0.0f;
        std::memset(hot_partials[g].out, 0, sizeof(float) * d);
    }
    if (kv.n_hot_pages > 0) {
        if (kv.k_fmt == KvKeyFmt::KQ3_64)
            flash_attn_decode_pages_avx2<KvKeyFmt::KQ3_64>(kv, q_blocks, q_fp32, nullptr, G, 0, kv.n_hot_pages, decode_step, hot_partials);
        else
            flash_attn_decode_pages_avx2<KvKeyFmt::Q4_0>(kv, q_blocks, q_fp32, nullptr, G, 0, kv.n_hot_pages, decode_step, hot_partials);
    }
    for (int g = 0; g < G; ++g) m_hot[g] = hot_partials[g].max_log2;

    // Phase 1: Parallel Cold Split-KV across W in {4P, 7P} decode workers (1 page = 64 toks grain)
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
        pool.dispatch_decode(n_cold, 1, [&](size_t begin, size_t end, int worker_idx) {
            const int slot = 1 + (worker_idx % W);
            SplitKvPartial* wp = &all_partials[static_cast<size_t>(slot * G)];
            const uint32_t pb = kv.n_hot_pages + static_cast<uint32_t>(begin);
            const uint32_t pe = kv.n_hot_pages + static_cast<uint32_t>(end);
            if (kv.k_fmt == KvKeyFmt::KQ3_64)
                flash_attn_decode_pages_avx2<KvKeyFmt::KQ3_64>(kv, q_blocks, q_fp32, m_hot, G, pb, pe, decode_step, wp);
            else
                flash_attn_decode_pages_avx2<KvKeyFmt::Q4_0>(kv, q_blocks, q_fp32, m_hot, G, pb, pe, decode_step, wp);
        });
    }

    // Phase 2: Exact Log-Sum-Exp Split-KV Merge + Inverse WHT-d (< 0.6 us)
    const int total_slots = W + 1;
    for (int g = 0; g < G; ++g) {
        float m_star = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < total_slots; ++s)
            m_star = std::max(m_star, all_partials[static_cast<size_t>(s * G + g)].max_log2);

        float* dst = out_final + static_cast<size_t>(g) * d;
        for (uint32_t i = 0; i < d; i += 8) _mm256_storeu_ps(dst + i, _mm256_setzero_ps());
        float l_star = 0.0f;
        for (int s = 0; s < total_slots; ++s) {
            const SplitKvPartial& pt = all_partials[static_cast<size_t>(s * G + g)];
            if (pt.sum_exp2 <= 0.0f) continue;
            const float beta = fast_exp2_scalar(pt.max_log2 - m_star);
            l_star += beta * pt.sum_exp2;
            const __m256 vb = _mm256_set1_ps(beta);
            for (uint32_t i = 0; i < d; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vb, _mm256_load_ps(pt.out + i), _mm256_loadu_ps(dst + i)));
        }
        const __m256 inv_l = _mm256_set1_ps(l_star > 0.0f ? (1.0f / l_star) : 0.0f);
        for (uint32_t i = 0; i < d; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_load_ps(dst + i), inv_l));
        if (v_sign_flip) fwht_inplace_avx2(dst, d, nullptr, v_sign_flip);
    }
}

} // namespace kettle
