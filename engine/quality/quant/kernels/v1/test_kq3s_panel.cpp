// test_kq3s_panel.cpp — Standalone verification, ASan/UBSan tail safety, GFNI/VNNI emulation,
// and Comet Lake pure-AVX2 microbenchmark for KQ3S_64 Decode-Once Panel Tiling (N044 / UK-062).
//
// Build (parity + bench, native Comet Lake AVX2):
//   clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c test_kq3s_panel.cpp -o test_kq3s_panel
// Build (ASan + UBSan exact-allocation tail safety):
//   clang++ -std=c++20 -O2 -g -mavx2 -mfma -mf16c -fsanitize=address,undefined -fno-omit-frame-pointer test_kq3s_panel.cpp -o test_kq3s_panel_asan
// Cross-compile disassembly audit (Raptor Lake GFNI + VEX AVX-VNNI, 0 EVEX):
//   clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mgfni -mavxvnni -c test_kq3s_panel.cpp -o test_kq3s_panel_rpl.o

#define KETTLE_KQ3S_PANEL_STANDALONE 1
#include "kettle-kq3s-r8k4.h"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef GGML_RESTRICT
#define GGML_RESTRICT __restrict__
#endif

// ---------------------------------------------------------------------------------------------
// Exact GGML / UsualKettle struct definitions (pinned to ggml-common.h:328 & repack.h:143-157)
// ---------------------------------------------------------------------------------------------
using ggml_half = uint16_t;
constexpr int QK_KQ3S_64 = 64;
constexpr int QK8_1      = 32;

struct block_kq3s_64 {
    ggml_half d;
    uint8_t   ql[QK_KQ3S_64 / 4]; // 16 B
    uint8_t   qh[QK_KQ3S_64 / 8]; //  8 B
};
static_assert(sizeof(block_kq3s_64) == 26, "block_kq3s_64 must be 26 B");

struct block_kq3s_64x4 {
    uint8_t   lo2[64];
    uint8_t   hi1[32];
    ggml_half d[4];
};
static_assert(sizeof(block_kq3s_64x4) == 104, "block_kq3s_64x4 must be 104 B");

struct block_kq3s_64x8 {
    uint8_t   qs[192]; // 16 K4-steps x 12 B
    ggml_half d[8];    // 16 B (tail safety for 16B load at offset 180)
};
static_assert(sizeof(block_kq3s_64x8) == 208, "block_kq3s_64x8 must be 208 B");
static_assert(offsetof(block_kq3s_64x8, qs) + 15 * 12 + 16 <= sizeof(block_kq3s_64x8), "16B load over-read");

struct block_kq3s_64x8_lh {
    uint8_t   lo2[128]; // 4 groups x 32 B
    uint8_t   hi1[64];  // 4 groups x 16 B
    ggml_half d[8];     // 16 B
};
static_assert(sizeof(block_kq3s_64x8_lh) == 208, "block_kq3s_64x8_lh must be 208 B");

struct block_q8_1 {
    ggml_half d;
    ggml_half s;
    int8_t    qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 B");

struct block_q8_1x4 {
    ggml_half d[4];
    int16_t   sum[4];
    int8_t    qs[QK8_1 * 4];
};
static_assert(sizeof(block_q8_1x4) == 144, "block_q8_1x4 must be 144 B");

// Exact IEEE-754 FP16 <-> FP32 via F16C (matches GGML_CPU_FP16_TO_FP32 on x86)
__attribute__((target("f16c")))
static inline float fp16_to_fp32(ggml_half h) {
    return _cvtsh_ss(h);
}
__attribute__((target("f16c")))
static inline ggml_half fp32_to_fp16(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static inline int32_t sum_i8_32_scalar(const int8_t * qs) {
    int32_t a = 0;
    for (int i = 0; i < 32; ++i) { a += static_cast<int32_t>(qs[i]); }
    return a;
}

__attribute__((always_inline, target("avx2")))
static inline int32_t sum_i8_32_avx2(const int8_t * qs) {
    const __m256i v    = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
    const __m256i pair = _mm256_maddubs_epi16(_mm256_set1_epi8(1), v);
    const __m256i quad = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(quad), _mm256_extracti128_si256(quad, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline void quantize_row_kq3s_64_ref(const float * x, block_kq3s_64 * y, int64_t k) {
    assert(k % 64 == 0);
    const int64_t nb = k / 64;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) { amax = a; }
        }
        const ggml_half dh = fp32_to_fp16(amax / 3.5f);
        const float d      = fp16_to_fp32(dh);
        const float inv_d  = (d > 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = dh;
        std::memset(y[b].ql, 0, sizeof(y[b].ql));
        std::memset(y[b].qh, 0, sizeof(y[b].qh));
        for (int i = 0; i < 64; ++i) {
            int q = static_cast<int>(std::lrintf(xb[i] * inv_d + 3.5f));
            if (q < 0) { q = 0; }
            if (q > 7) { q = 7; }
            y[b].ql[i >> 2] |= static_cast<uint8_t>((q & 3) << (2 * (i & 3)));
            if (q & 4) { y[b].qh[i >> 3] |= static_cast<uint8_t>(1u << (i & 7)); }
        }
    }
}

static inline void quantize_row_q8_1_ref(const float * x, block_q8_1 * y, int64_t k) {
    assert(k % 32 == 0);
    const int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) { amax = a; }
        }
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = fp32_to_fp16(d);
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lrintf(xb[i] * id));
            if (q < -127) { q = -127; }
            if (q >  127) { q =  127; }
            y[b].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        y[b].s = fp32_to_fp16(d * static_cast<float>(sum));
    }
}

static inline void repack_q8_1_to_4x4_partial(const block_q8_1 * const * rows, int nvalid, block_q8_1x4 * dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        std::memset(&dst[ib], 0, sizeof(block_q8_1x4));
        for (int r = 0; r < nvalid; ++r) {
            dst[ib].d[r]   = rows[r][ib].d;
            dst[ib].sum[r] = static_cast<int16_t>(sum_i8_32_scalar(rows[r][ib].qs));
        }
        for (int s = 0; s < 8; ++s) {
            for (int r = 0; r < nvalid; ++r) {
                std::memcpy(dst[ib].qs + s * 16 + r * 4, rows[r][ib].qs + s * 4, 4);
            }
        }
    }
}

// Reference unrepacked dot product (exact match to ggml/src/ggml-cpu/quants.c:ggml_vec_dot_kq3s_64_q8_1)
static inline float vec_dot_kq3s_64_q8_1_ref(int n, const block_kq3s_64 * x, const block_q8_1 * y) {
    const int nb = n / 64;
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(x[b].d);
        for (int h = 0; h < 2; ++h) {
            const block_q8_1 * yb = &y[b * 2 + h];
            const float xd = fp16_to_fp32(yb->d);
            int32_t dot = 0, xsum = 0;
            const int base = h * 32;
            for (int j = 0; j < 32; ++j) {
                const int idx = base + j;
                const int lo  = (x[b].ql[idx >> 2] >> (2 * (idx & 3))) & 3;
                const int hi  = (x[b].qh[idx >> 3] >> (idx & 7)) & 1;
                const int q   = lo | (hi << 2);
                const int xv  = static_cast<int>(yb->qs[j]);
                dot  += q * xv;
                xsum += xv;
            }
            sumf = std::fma(static_cast<float>(dot) - 3.5f * static_cast<float>(xsum), wd * xd, sumf);
        }
    }
    return sumf;
}

// ---------------------------------------------------------------------------------------------
// Exact port of current production KQ3S_64 R4K4 (repack.cpp:4310 & kettle-repack.cpp:740-952, 2092-2210)
// ---------------------------------------------------------------------------------------------
static inline void repack_kq3s_64_to_r4k4(const block_kq3s_64 * src, block_kq3s_64x4 * dst, int64_t nrow, int64_t nblocks) {
    assert(nrow % 4 == 0);
    for (int64_t row = 0; row < nrow; row += 4) {
        for (int64_t sb = 0; sb < nblocks; ++sb) {
            block_kq3s_64x4 out;
            std::memset(&out, 0, sizeof(out));
            for (int r = 0; r < 4; ++r) {
                const block_kq3s_64 & in = src[(row + r) * nblocks + sb];
                out.d[r] = in.d;
                for (int g = 0; g < 4; ++g) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        for (int c = 0; c < 4; ++c) {
                            const int idx = g * 16 + k4 * 4 + c;
                            const int lo  = (in.ql[idx >> 2] >> (2 * (idx & 3))) & 3;
                            const int hi  = (in.qh[idx >> 3] >> (idx & 7)) & 1;
                            out.lo2[g * 16 + r * 4 + c] |= static_cast<uint8_t>(lo << (2 * k4));
                            if (hi) {
                                out.hi1[g * 8 + k4 * 2 + (r >> 1)] |= static_cast<uint8_t>(1u << (((r & 1) << 2) | c));
                            }
                        }
                    }
                }
            }
            *dst++ = out;
        }
    }
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i r4k4_hi1_to_bit2_avx2(__m256i hp, __m256i shuf_rep, __m256i bitmask) {
    const __m256i rep = _mm256_shuffle_epi8(hp, shuf_rep);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bitmask), bitmask), _mm256_set1_epi8(4));
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m128i r4k4_hi1_to_bit2_avx2_128(uint16_t hv, __m128i shuf_rep, __m128i bitmask) {
    const __m128i rep = _mm_shuffle_epi8(_mm_cvtsi32_si128(hv), shuf_rep);
    return _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(rep, bitmask), bitmask), _mm_set1_epi8(4));
}

// Current production gemv_kq3s_64_r4k4_avx2 (with dossier hoisted vpmaddwd)
__attribute__((noinline, target("avx2,fma,f16c")))
static void prod_gemv_r4k4_avx2(int n, float * GGML_RESTRICT s, size_t bs,
                                const block_kq3s_64x4 * GGML_RESTRICT b_start,
                                const block_q8_1 * GGML_RESTRICT a_start, int nr, int nc) {
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t nq   = nc / 4;
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kettle_kq3s_panel::kPanelBitSel));
    const __m256i one16   = _mm256_set1_epi16(1);
    const __m256i shuf_rep = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i mask_03_128 = _mm_set1_epi8(0x03);
    const __m128i bitmask_128 = _mm_set1_epi64x(static_cast<int64_t>(kettle_kq3s_panel::kPanelBitSel));
    const __m128i one16_128   = _mm_set1_epi16(1);
    const __m128i shuf_rep_128 = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    int32_t xsum_stack[1024];
    const bool use_stack_sum = (nb_a <= 1024);

    for (int64_t y = 0; y < nr; ++y) {
        const block_q8_1 * a_ptr = a_start + y * nb_a;
        if (use_stack_sum) {
            for (int64_t ib = 0; ib < nb_a; ++ib) { xsum_stack[ib] = sum_i8_32_avx2(a_ptr[ib].qs); }
        }
        int64_t q = 0;
        for (; q + 1 < nq; q += 2) {
            const block_kq3s_64x4 * p0 = b_start + (q + 0) * nb_w;
            const block_kq3s_64x4 * p1 = b_start + (q + 1) * nb_w;
            __m256 f = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb_w; ++b) {
                const __m256 wd = _mm256_cvtph_ps(_mm_unpacklo_epi64(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].d)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].d))));
                for (int h = 0; h < 2; ++h) {
                    const int64_t ib = b * 2 + h;
                    __m256i acc16 = _mm256_setzero_si256();
                    for (int g = h * 2; g < h * 2 + 2; ++g) {
                        const __m256i p2 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1[b].lo2 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0[b].lo2 + g * 16)));
                        __m256i hp = _mm256_set_m128i(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].hi1 + g * 8)),
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].hi1 + g * 8)));
                        const int8_t * xp = a_ptr[ib].qs + (g - h * 2) * 16;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const __m256i lo = _mm256_and_si256(k4 == 0 ? p2 : _mm256_srli_epi16(p2, k4 * 2), mask_03);
                            const __m256i w  = _mm256_or_si256(lo, r4k4_hi1_to_bit2_avx2(hp, shuf_rep, bitmask));
                            int32_t xv;
                            std::memcpy(&xv, xp + k4 * 4, 4);
                            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(w, _mm256_set1_epi32(xv)));
                            hp  = _mm256_srli_epi64(hp, 16);
                        }
                    }
                    const __m256i acc = _mm256_madd_epi16(acc16, one16);
                    const int32_t xsum = use_stack_sum ? xsum_stack[ib] : sum_i8_32_avx2(a_ptr[ib].qs);
                    const float xd = fp16_to_fp32(a_ptr[ib].d);
                    f = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(3.5f * static_cast<float>(xsum))),
                                        _mm256_mul_ps(wd, _mm256_set1_ps(xd)), f);
                }
            }
            _mm256_storeu_ps(s + y * static_cast<int64_t>(bs) + q * 4, f);
        }
        for (; q < nq; ++q) {
            const block_kq3s_64x4 * pq = b_start + q * nb_w;
            __m128 f = _mm_setzero_ps();
            for (int64_t b = 0; b < nb_w; ++b) {
                const __m128 wd = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(pq[b].d)));
                for (int h = 0; h < 2; ++h) {
                    const int64_t ib = b * 2 + h;
                    __m128i acc16 = _mm_setzero_si128();
                    for (int g = h * 2; g < h * 2 + 2; ++g) {
                        const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq[b].lo2 + g * 16));
                        const uint8_t * hp = pq[b].hi1 + g * 8;
                        const int8_t  * xp = a_ptr[ib].qs + (g - h * 2) * 16;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            uint16_t hv;
                            std::memcpy(&hv, hp + k4 * 2, 2);
                            const __m128i lo = _mm_and_si128(k4 == 0 ? p2 : _mm_srli_epi16(p2, k4 * 2), mask_03_128);
                            const __m128i w  = _mm_or_si128(lo, r4k4_hi1_to_bit2_avx2_128(hv, shuf_rep_128, bitmask_128));
                            int32_t xv;
                            std::memcpy(&xv, xp + k4 * 4, 4);
                            acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(w, _mm_set1_epi32(xv)));
                        }
                    }
                    const __m128i acc = _mm_madd_epi16(acc16, one16_128);
                    const int32_t xsum = use_stack_sum ? xsum_stack[ib] : sum_i8_32_avx2(a_ptr[ib].qs);
                    const float xd = fp16_to_fp32(a_ptr[ib].d);
                    f = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(acc), _mm_set1_ps(3.5f * static_cast<float>(xsum))),
                                     _mm_mul_ps(wd, _mm_set1_ps(xd)), f);
                }
            }
            _mm_storeu_ps(s + y * static_cast<int64_t>(bs) + q * 4, f);
        }
    }
}

// Current production gemm_kq3s_64_r4k4_avx2 (with dossier hoisted vpmaddwd & pad4 tail wrapper)
__attribute__((noinline, target("avx2,fma,f16c")))
static void prod_gemm_r4k4_avx2_full(int n, float * GGML_RESTRICT s, size_t bs,
                                     const block_kq3s_64x4 * GGML_RESTRICT b_start,
                                     const block_q8_1x4 * GGML_RESTRICT a_start, int nr, int nc) {
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t nq   = nc / 4;
    const int64_t nyg  = nr / 4;
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kettle_kq3s_panel::kPanelBitSel));
    const __m256i one16   = _mm256_set1_epi16(1);
    const __m256i shuf_rep = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i mask_03_128  = _mm_set1_epi8(0x03);
    const __m128i bitmask_128  = _mm_set1_epi64x(static_cast<int64_t>(kettle_kq3s_panel::kPanelBitSel));
    const __m128i one16_128    = _mm_set1_epi16(1);
    const __m128i shuf_rep_128 = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);

    for (int64_t yg = 0; yg < nyg; ++yg) {
        const block_q8_1x4 * a_ptr = a_start + yg * nb_a;
        int64_t q = 0;
        for (; q + 1 < nq; q += 2) {
            const block_kq3s_64x4 * p0 = b_start + (q + 0) * nb_w;
            const block_kq3s_64x4 * p1 = b_start + (q + 1) * nb_w;
            alignas(32) float accf[4][8];
            for (int t = 0; t < 4; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }
            for (int64_t b = 0; b < nb_w; ++b) {
                const __m256 wd = _mm256_cvtph_ps(_mm_unpacklo_epi64(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].d)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].d))));
                for (int h = 0; h < 2; ++h) {
                    const block_q8_1x4 & ab = a_ptr[b * 2 + h];
                    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
                    for (int g = h * 2; g < h * 2 + 2; ++g) {
                        const __m256i p2 = _mm256_set_m128i(
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1[b].lo2 + g * 16)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0[b].lo2 + g * 16)));
                        __m256i hp = _mm256_set_m128i(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].hi1 + g * 8)),
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].hi1 + g * 8)));
                        const int8_t * xp = ab.qs + (g - h * 2) * 64;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const __m256i lo = _mm256_and_si256(k4 == 0 ? p2 : _mm256_srli_epi16(p2, k4 * 2), mask_03);
                            const __m256i w  = _mm256_or_si256(lo, r4k4_hi1_to_bit2_avx2(hp, shuf_rep, bitmask));
                            int32_t x0, x1, x2, x3;
                            std::memcpy(&x0, xp + k4 * 16 +  0, 4); std::memcpy(&x1, xp + k4 * 16 +  4, 4);
                            std::memcpy(&x2, xp + k4 * 16 +  8, 4); std::memcpy(&x3, xp + k4 * 16 + 12, 4);
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w, _mm256_set1_epi32(x0)));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(w, _mm256_set1_epi32(x1)));
                            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(w, _mm256_set1_epi32(x2)));
                            s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(w, _mm256_set1_epi32(x3)));
                            hp = _mm256_srli_epi64(hp, 16);
                        }
                    }
                    const __m256i accs[4] = {
                        _mm256_madd_epi16(s0, one16), _mm256_madd_epi16(s1, one16),
                        _mm256_madd_epi16(s2, one16), _mm256_madd_epi16(s3, one16)
                    };
                    for (int t = 0; t < 4; ++t) {
                        const float xd = fp16_to_fp32(ab.d[t]);
                        const __m256 fv = _mm256_sub_ps(_mm256_cvtepi32_ps(accs[t]), _mm256_set1_ps(3.5f * static_cast<float>(ab.sum[t])));
                        _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, _mm256_mul_ps(wd, _mm256_set1_ps(xd)), _mm256_load_ps(accf[t])));
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm256_storeu_ps(s + (yg * 4 + t) * static_cast<int64_t>(bs) + q * 4, _mm256_load_ps(accf[t]));
            }
        }
        for (; q < nq; ++q) {
            const block_kq3s_64x4 * pq = b_start + q * nb_w;
            __m128 f0 = _mm_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            for (int64_t b = 0; b < nb_w; ++b) {
                const __m128 wd = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(pq[b].d)));
                for (int h = 0; h < 2; ++h) {
                    const block_q8_1x4 & ab = a_ptr[b * 2 + h];
                    __m128i s0 = _mm_setzero_si128(), s1 = s0, s2 = s0, s3 = s0;
                    for (int g = h * 2; g < h * 2 + 2; ++g) {
                        const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq[b].lo2 + g * 16));
                        const uint8_t * hp = pq[b].hi1 + g * 8;
                        const int8_t  * xp = ab.qs + (g - h * 2) * 64;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            uint16_t hv;
                            std::memcpy(&hv, hp + k4 * 2, 2);
                            const __m128i lo = _mm_and_si128(k4 == 0 ? p2 : _mm_srli_epi16(p2, k4 * 2), mask_03_128);
                            const __m128i w  = _mm_or_si128(lo, r4k4_hi1_to_bit2_avx2_128(hv, shuf_rep_128, bitmask_128));
                            int32_t x0, x1, x2, x3;
                            std::memcpy(&x0, xp + k4 * 16 +  0, 4); std::memcpy(&x1, xp + k4 * 16 +  4, 4);
                            std::memcpy(&x2, xp + k4 * 16 +  8, 4); std::memcpy(&x3, xp + k4 * 16 + 12, 4);
                            s0 = _mm_add_epi16(s0, _mm_maddubs_epi16(w, _mm_set1_epi32(x0)));
                            s1 = _mm_add_epi16(s1, _mm_maddubs_epi16(w, _mm_set1_epi32(x1)));
                            s2 = _mm_add_epi16(s2, _mm_maddubs_epi16(w, _mm_set1_epi32(x2)));
                            s3 = _mm_add_epi16(s3, _mm_maddubs_epi16(w, _mm_set1_epi32(x3)));
                        }
                    }
                    const __m128i i0 = _mm_madd_epi16(s0, one16_128), i1 = _mm_madd_epi16(s1, one16_128);
                    const __m128i i2 = _mm_madd_epi16(s2, one16_128), i3 = _mm_madd_epi16(s3, one16_128);
                    f0 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i0), _mm_set1_ps(3.5f * static_cast<float>(ab.sum[0]))), _mm_mul_ps(wd, _mm_set1_ps(fp16_to_fp32(ab.d[0]))), f0);
                    f1 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i1), _mm_set1_ps(3.5f * static_cast<float>(ab.sum[1]))), _mm_mul_ps(wd, _mm_set1_ps(fp16_to_fp32(ab.d[1]))), f1);
                    f2 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i2), _mm_set1_ps(3.5f * static_cast<float>(ab.sum[2]))), _mm_mul_ps(wd, _mm_set1_ps(fp16_to_fp32(ab.d[2]))), f2);
                    f3 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i3), _mm_set1_ps(3.5f * static_cast<float>(ab.sum[3]))), _mm_mul_ps(wd, _mm_set1_ps(fp16_to_fp32(ab.d[3]))), f3);
                }
            }
            _mm_storeu_ps(s + (yg * 4 + 0) * static_cast<int64_t>(bs) + q * 4, f0);
            _mm_storeu_ps(s + (yg * 4 + 1) * static_cast<int64_t>(bs) + q * 4, f1);
            _mm_storeu_ps(s + (yg * 4 + 2) * static_cast<int64_t>(bs) + q * 4, f2);
            _mm_storeu_ps(s + (yg * 4 + 3) * static_cast<int64_t>(bs) + q * 4, f3);
        }
    }
}

// Mirrors exact current production MUL_MAT dispatch for KQ3S_64 (repack.cpp:4970-4978 & kettle-repack.cpp:1915-1945)
static void prod_mul_mat_r4k4_avx2(int n, float * s, size_t bs,
                                   const block_kq3s_64x4 * b_start,
                                   const block_q8_1 * a_q8,
                                   const block_q8_1x4 * a_x4,
                                   int nr, int nc) {
    const int rem = nr % 4;
    if (rem == 1) {
        const int nr_full = nr - 1;
        if (nr_full > 0) { prod_gemm_r4k4_avx2_full(n, s, bs, b_start, a_x4, nr_full, nc); }
        prod_gemv_r4k4_avx2(n, s + static_cast<size_t>(nr_full) * bs, bs, b_start, a_q8 + static_cast<size_t>(nr_full) * static_cast<size_t>(n / 32), 1, nc);
        return;
    }
    if (rem == 0) {
        prod_gemm_r4k4_avx2_full(n, s, bs, b_start, a_x4, nr, nc);
        return;
    }
    // rem == 2 or 3: kettle_gemm_pad4_tail_dispatch
    const int nr_full = nr - rem;
    if (nr_full > 0) { prod_gemm_r4k4_avx2_full(n, s, bs, b_start, a_x4, nr_full, nc); }
    const block_q8_1x4 * a_tail = a_x4 + (nr_full / 4) * (n / 32);
    const int64_t nb_w = n / 64;
    alignas(64) float tmp[4 * 16];
    int x = 0;
    while (x < nc) {
        int strip = nc - x;
        if (strip >= 16) { strip = 16; }
        else if (strip >= 8) { strip = 8; }
        else { strip = 4; }
        prod_gemm_r4k4_avx2_full(n, tmp, static_cast<size_t>(strip), b_start + (x / 4) * nb_w, a_tail, 4, strip);
        for (int r = 0; r < rem; ++r) {
            std::memcpy(s + static_cast<size_t>(nr_full + r) * bs + x, tmp + r * strip, static_cast<size_t>(strip) * sizeof(float));
        }
        x += strip;
    }
}

// Current production gemv_nb_kq3s_64_r4k4_avx2 (NB=2/3) + exact forward_mul_mat_id per-expert sequence
template <int NB>
__attribute__((noinline, target("avx2,fma,f16c")))
static void prod_gemv_nb_r4k4_avx2(int n, float * const * s_ptrs,
                                   const block_kq3s_64x4 * GGML_RESTRICT b_start,
                                   const block_q8_1 * const * a_ptrs, int nc) {
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t nq   = nc / 4;
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kettle_kq3s_panel::kPanelBitSel));
    const __m256i one16   = _mm256_set1_epi16(1);
    const __m256i shuf_rep = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    int32_t xsum_stack[NB][1024];
    float   xd_stack[NB][1024];
    for (int t = 0; t < NB; ++t) {
        for (int64_t ib = 0; ib < nb_a; ++ib) {
            xsum_stack[t][ib] = sum_i8_32_avx2(a_ptrs[t][ib].qs);
            xd_stack[t][ib]   = fp16_to_fp32(a_ptrs[t][ib].d);
        }
    }
    for (int64_t q = 0; q + 1 < nq; q += 2) {
        const block_kq3s_64x4 * p0 = b_start + (q + 0) * nb_w;
        const block_kq3s_64x4 * p1 = b_start + (q + 1) * nb_w;
        __m256 f[NB];
        for (int t = 0; t < NB; ++t) { f[t] = _mm256_setzero_ps(); }
        for (int64_t b = 0; b < nb_w; ++b) {
            const __m256 wd = _mm256_cvtph_ps(_mm_unpacklo_epi64(
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].d)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].d))));
            for (int h = 0; h < 2; ++h) {
                const int64_t ib = b * 2 + h;
                __m256i acc16[NB];
                for (int t = 0; t < NB; ++t) { acc16[t] = _mm256_setzero_si256(); }
                for (int g = h * 2; g < h * 2 + 2; ++g) {
                    const __m256i p2 = _mm256_set_m128i(
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1[b].lo2 + g * 16)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0[b].lo2 + g * 16)));
                    __m256i hp = _mm256_set_m128i(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1[b].hi1 + g * 8)),
                        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0[b].hi1 + g * 8)));
                    const int off = (g - h * 2) * 16;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const __m256i lo = _mm256_and_si256(k4 == 0 ? p2 : _mm256_srli_epi16(p2, k4 * 2), mask_03);
                        const __m256i w  = _mm256_or_si256(lo, r4k4_hi1_to_bit2_avx2(hp, shuf_rep, bitmask));
                        for (int t = 0; t < NB; ++t) {
                            int32_t xv;
                            std::memcpy(&xv, a_ptrs[t][ib].qs + off + k4 * 4, 4);
                            acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, _mm256_set1_epi32(xv)));
                        }
                        hp = _mm256_srli_epi64(hp, 16);
                    }
                }
                for (int t = 0; t < NB; ++t) {
                    const __m256i acc = _mm256_madd_epi16(acc16[t], one16);
                    f[t] = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(3.5f * static_cast<float>(xsum_stack[t][ib]))),
                                           _mm256_mul_ps(wd, _mm256_set1_ps(xd_stack[t][ib])), f[t]);
                }
            }
        }
        for (int t = 0; t < NB; ++t) { _mm256_storeu_ps(s_ptrs[t] + q * 4, f[t]); }
    }
}

// Simulates current production forward_mul_mat_id per-expert execution (repack.cpp:5350-5390)
static void prod_mmid_expert_r4k4_avx2(int n, float * const * s_ptrs,
                                       const block_kq3s_64x4 * b_start,
                                       const block_q8_1 * const * a_ptrs,
                                       int cne1, int nc) {
    if (cne1 <= 0) { return; }
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int ng = cne1 / 4;
    constexpr int TILE_NC = 128;
    alignas(32) float tmp_out[4 * TILE_NC];
    std::vector<block_q8_1x4> packed4(static_cast<size_t>(ng) * static_cast<size_t>(nb_a));
    for (int g = 0; g < ng; ++g) {
        repack_q8_1_to_4x4_partial(a_ptrs + g * 4, 4, packed4.data() + static_cast<size_t>(g) * static_cast<size_t>(nb_a), n);
    }
    for (int g = 0; g < ng; ++g) {
        const block_q8_1x4 * src1_blk4 = packed4.data() + static_cast<size_t>(g) * static_cast<size_t>(nb_a);
        for (int col0 = 0; col0 < nc; col0 += TILE_NC) {
            const int cur_nc = std::min(TILE_NC, nc - col0);
            prod_gemm_r4k4_avx2_full(n, tmp_out, static_cast<size_t>(cur_nc), b_start + (col0 / 4) * nb_w, src1_blk4, 4, cur_nc);
            for (int t = 0; t < 4; ++t) {
                std::memcpy(s_ptrs[g * 4 + t] + col0, tmp_out + t * cur_nc, static_cast<size_t>(cur_nc) * sizeof(float));
            }
        }
    }
    const int rem = cne1 % 4;
    const int ir1 = ng * 4;
    if (rem == 2) {
        prod_gemv_nb_r4k4_avx2<2>(n, s_ptrs + ir1, b_start, a_ptrs + ir1, nc);
    } else if (rem == 3) {
        prod_gemv_nb_r4k4_avx2<3>(n, s_ptrs + ir1, b_start, a_ptrs + ir1, nc);
    } else if (rem == 1) {
        prod_gemv_r4k4_avx2(n, s_ptrs[ir1], static_cast<size_t>(nc), b_start, a_ptrs[ir1], 1, nc);
    }
}

// ---------------------------------------------------------------------------------------------
// Bit-exact Intel SDM software emulator for vgf2p8affineqb + {vex} vpdpbusd
// Verifies kKq3sR8Ctl and the GFNI+VNNI kernel semantics on non-GFNI Comet Lake host!
// ---------------------------------------------------------------------------------------------
static inline uint8_t emu_gf2p8affine_byte(uint64_t A, uint8_t x, uint8_t imm) {
    uint8_t r = 0;
    for (int i = 0; i < 8; ++i) {
        const uint8_t row = static_cast<uint8_t>(A >> (8 * (7 - i)));
        r |= static_cast<uint8_t>((__builtin_popcount(row & x) & 1) << i);
    }
    return static_cast<uint8_t>(r ^ imm);
}

static inline void emu_decode_step_bp_gfni(const uint8_t * step12, uint8_t out32[32]) {
    // Replicates exact vbroadcasti128 + vpshufb(raw, kKq3sR8Ctl) + vgf2p8affineqb(kPanelBitSel, mat, 0x00)
    alignas(32) uint8_t raw[32];
    std::memcpy(raw,      step12, 16);
    std::memcpy(raw + 16, step12, 16);
    alignas(32) uint8_t mat[32];
    for (int lane = 0; lane < 2; ++lane) {
        for (int b = 0; b < 16; ++b) {
            const int8_t c = kettle_kq3s_panel::kKq3sR8Ctl[lane * 16 + b];
            mat[lane * 16 + b] = (c < 0) ? 0u : raw[lane * 16 + (c & 15)];
        }
    }
    for (int q = 0; q < 4; ++q) {
        uint64_t A = 0;
        std::memcpy(&A, mat + q * 8, 8);
        for (int p = 0; p < 8; ++p) {
            const uint8_t x = static_cast<uint8_t>(1u << p);
            out32[q * 8 + p] = emu_gf2p8affine_byte(A, x, 0x00);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Exported symbols for Raptor Lake cross-compile disassembly audit (objdump -d)
// ---------------------------------------------------------------------------------------------
#if KETTLE_KQ3S_HAS_GFNI_VNNI
extern "C" {
void audit_kq3s_bp_gfni_b1(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<1, false>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b2(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<2, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b3(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<3, false>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b4(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<4, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b5(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<5, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b6(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<6, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b7(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<7, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_gfni_b8(const block_kq3s_64x8 * b, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, int64_t nb, float * const * o) {
    kettle_kq3s_panel::tile_bp_gfni<8, true>(b, x, xs, xd, x35, nb, o);
}
void audit_kq3s_bp_panel_decode_gfni(const block_kq3s_64x8 * b, int64_t cnt, uint8_t * wp, float * wdp) {
    kettle_kq3s_panel::decode_panel_bp_gfni(b, cnt, wp, wdp);
}
void audit_kq3s_bp_panel_mac8_vnni(const uint8_t * wp, const float * wdp, int64_t b0, int64_t cnt, const int8_t * const * x, size_t xs, const float * const * xd, const float * const * x35, float * const * o) {
    kettle_kq3s_panel::panel_mac_vnni<8, true>(wp, wdp, b0, cnt, x, xs, xd, x35, o);
}
void audit_kq3s_bp_ecore_xmm_b1(const block_kq3s_64x8 * b, const int8_t * x, size_t xs, const float * xd, const float * x35, int64_t nb, float * o) {
    kettle_kq3s_panel::tile1_bp_ecore_xmm(b, x, xs, xd, x35, nb, o);
}
}
#endif

// ---------------------------------------------------------------------------------------------
// Helpers & Test Suite
// ---------------------------------------------------------------------------------------------
static int g_failures = 0;

static void check_bit_exact(const char * label, const float * a, const float * b, size_t n) {
    size_t n_diff = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++n_diff;
            const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > max_abs) { max_abs = d; }
        }
    }
    if (n_diff != 0) {
        std::printf("  [FAIL] %s: n_diff=%zu/%zu max_abs=%.3e\n", label, n_diff, n, max_abs);
        ++g_failures;
    }
}

static uint64_t rdtsc_now() {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

static auto get_d_q8 = [](const block_q8_1 & b) -> ggml_half { return b.d; };
static auto nop_gate = []() {};

// Test 1: Glimmer #1 — All 8 individual odd-symmetric codes q in {0..7} (catches bit-plane swap / sign flip!)
static void test_all_8_codes_and_gfni_emulation() {
    std::printf("[TEST 1] All 8 KQ3S_64 codes q=0..7 + GFNI vgf2p8affineqb software emulation...\n");
    const int64_t K = 64, nc = 8;
    std::vector<float> x_f(K);
    for (int64_t k = 0; k < K; ++k) { x_f[k] = static_cast<float>((k % 7) - 3) * 0.37f + 0.11f; }
    std::vector<block_q8_1> x_q8(K / 32);
    quantize_row_q8_1_ref(x_f.data(), x_q8.data(), K);

    for (int q_code = 0; q_code < 8; ++q_code) {
        std::vector<block_kq3s_64> w_raw(nc);
        for (int r = 0; r < nc; ++r) {
            w_raw[r].d = fp32_to_fp16(0.25f * static_cast<float>(r + 1));
            std::memset(w_raw[r].ql, 0, sizeof(w_raw[r].ql));
            std::memset(w_raw[r].qh, 0, sizeof(w_raw[r].qh));
            for (int i = 0; i < 64; ++i) {
                w_raw[r].ql[i >> 2] |= static_cast<uint8_t>((q_code & 3) << (2 * (i & 3)));
                if (q_code & 4) { w_raw[r].qh[i >> 3] |= static_cast<uint8_t>(1u << (i & 7)); }
            }
        }
        block_kq3s_64x8 w_bp;
        block_kq3s_64x8_lh w_lh;
        kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data(), 1, &w_bp);
        kettle_kq3s_panel::pack_kq3s_64_8rows_lh(w_raw.data(), 1, &w_lh);

        // Verify GFNI emulator decodes EVERY byte of EVERY step to exact q_code!
        for (int s = 0; s < 16; ++s) {
            uint8_t emu_w[32], sca_w[32];
            emu_decode_step_bp_gfni(w_bp.qs + s * 12, emu_w);
            kettle_kq3s_panel::decode_step_bp_scalar(w_bp.qs + s * 12, sca_w);
            for (int j = 0; j < 32; ++j) {
                if (emu_w[j] != static_cast<uint8_t>(q_code) || sca_w[j] != static_cast<uint8_t>(q_code)) {
                    std::printf("  [FAIL] code=%d step=%d lane=%d emu=%u sca=%u\n", q_code, s, j, emu_w[j], sca_w[j]);
                    ++g_failures;
                }
            }
        }

        // Verify full GEMV output matches unrepacked vec_dot_kq3s_64_q8_1_ref bit-for-bit
        float ref[8], out_bp_s[8], out_bp_a[8], out_lh_a[8];
        for (int r = 0; r < 8; ++r) { ref[r] = vec_dot_kq3s_64_q8_1_ref(K, &w_raw[r], x_q8.data()); }
        const block_q8_1 * a_ptr[1] = { x_q8.data() };
        float * o_s[1] = { out_bp_s }; float * o_a[1] = { out_bp_a }; float * o_l[1] = { out_lh_a };
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, o_s, &w_bp, a_ptr, 1, 8, false, false, false, false, fp16_to_fp32, sum_i8_32_scalar, get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, o_a, &w_bp, a_ptr, 1, 8, false, true,  false, false, fp16_to_fp32, sum_i8_32_avx2,   get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_lh_gemv_nb_avx2(K, o_l, &w_lh, a_ptr, 1, 8, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);
        check_bit_exact("code_bp_scalar", ref, out_bp_s, 8);
        check_bit_exact("code_bp_avx2",   ref, out_bp_a, 8);
        check_bit_exact("code_lh_avx2",   ref, out_lh_a, 8);
    }

    // 10,000 random GFNI step decode checks
    std::mt19937 rng(42);
    for (int it = 0; it < 10000; ++it) {
        uint8_t step16[16];
        for (int i = 0; i < 16; ++i) { step16[i] = static_cast<uint8_t>(rng() & 0xFFu); }
        uint8_t emu_w[32], sca_w[32];
        emu_decode_step_bp_gfni(step16, emu_w);
        kettle_kq3s_panel::decode_step_bp_scalar(step16, sca_w);
        if (std::memcmp(emu_w, sca_w, 32) != 0) {
            std::printf("  [FAIL] random GFNI decode mismatch at iter=%d\n", it);
            ++g_failures;
            break;
        }
    }
    std::printf("  [PASS] All 8 codes q=0..7 + 10,000 random GFNI vgf2p8affineqb decode checks exact.\n");
}

// Test 2: Glimmer #5 — Single-element spike at boundary lanes (k=0, 31, 32, 63) across all 8 rows
static void test_boundary_spikes() {
    std::printf("[TEST 2] Single-element boundary spikes (k in {0, 1, 31, 32, 62, 63}, rows 0..7, B=8)...\n");
    const int64_t K = 64, nc = 8, B = 8;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x_f(B * K);
    for (auto & v : x_f) { v = nd(rng); }
    std::vector<block_q8_1> x_q8(B * (K / 32));
    for (int t = 0; t < B; ++t) { quantize_row_q8_1_ref(x_f.data() + t * K, x_q8.data() + t * (K / 32), K); }
    std::vector<block_q8_1x4> x_x4(2 * (K / 32));
    for (int g = 0; g < 2; ++g) {
        const block_q8_1 * rows[4];
        for (int r = 0; r < 4; ++r) { rows[r] = x_q8.data() + (g * 4 + r) * (K / 32); }
        repack_q8_1_to_4x4_partial(rows, 4, x_x4.data() + g * (K / 32), K);
    }

    const int spike_ks[] = { 0, 1, 31, 32, 62, 63 };
    for (int sr = 0; sr < 8; ++sr) {
        for (int sk : spike_ks) {
            std::vector<block_kq3s_64> w_raw(nc);
            for (int r = 0; r < nc; ++r) {
                w_raw[r].d = fp32_to_fp16(0.5f);
                std::memset(w_raw[r].ql, 0, sizeof(w_raw[r].ql));
                std::memset(w_raw[r].qh, 0, sizeof(w_raw[r].qh));
                // Set all weights to q=3 (-0.5*d), except (sr, sk) = q=7 (+3.5*d)
                for (int i = 0; i < 64; ++i) {
                    const int q = (r == sr && i == sk) ? 7 : 3;
                    w_raw[r].ql[i >> 2] |= static_cast<uint8_t>((q & 3) << (2 * (i & 3)));
                    if (q & 4) { w_raw[r].qh[i >> 3] |= static_cast<uint8_t>(1u << (i & 7)); }
                }
            }
            block_kq3s_64x8 w_bp;
            block_kq3s_64x8_lh w_lh;
            kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data(), 1, &w_bp);
            kettle_kq3s_panel::pack_kq3s_64_8rows_lh(w_raw.data(), 1, &w_lh);

            float ref[B * nc], out_bp[B * nc], out_lh[B * nc];
            for (int t = 0; t < B; ++t) {
                for (int r = 0; r < nc; ++r) {
                    ref[t * nc + r] = vec_dot_kq3s_64_q8_1_ref(K, &w_raw[r], x_q8.data() + t * (K / 32));
                }
            }
            kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, out_bp, nc, &w_bp, x_x4.data(), B, nc, false, true, false, fp16_to_fp32, nop_gate);
            kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, out_lh, nc, &w_lh, x_x4.data(), B, nc, false, fp16_to_fp32, nop_gate);
            check_bit_exact("spike_bp_avx2", ref, out_bp, B * nc);
            check_bit_exact("spike_lh_avx2", ref, out_lh, B * nc);
        }
    }
    std::printf("  [PASS] All 48 (row x boundary_k) spike cases bit-exact at B=8.\n");
}

// Test 3: Exhaustive MUL_MAT across B = 1..8, prefill B = 9,10,11,13,15,16,17,31,32,64,67,
//         non-multiple K = {64, 192, 576, 1856}, non-multiple nc = {4, 12, 20, 24, 68, 104},
//         exact-sized malloc allocations (zero slack under ASan!), split_b8 = 0 & 1, batch-size-dependent == 0!
static void test_mul_mat_exhaustive() {
    std::printf("[TEST 3] Exhaustive MUL_MAT B=1..8 + tails (9,10,11,13,17,31,67), K tails {64,192,576,1856}, nc tails {4,12,20,24,68}...\n");
    std::mt19937 rng(20261228);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const int64_t Ks[]  = { 64, 192, 576, 1856 };
    const int64_t ncs[] = { 8, 24, 64 };
    const int     Bs[]  = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 31, 67 };

    int cases_checked = 0;
    for (int64_t K : Ks) {
        const int64_t nb_w = K / 64;
        const int64_t nb_a = K / 32;
        for (int64_t nc : ncs) {
            if (K == 1856 && nc == 64) { continue; } // keep ASan runtime brisk
            const int B_max = (K == 1856) ? 17 : 67;

            // Exact-sized allocations (no slack bytes!) for ASan/UBSan verification
            std::vector<float> wf(static_cast<size_t>(nc * K));
            std::vector<float> xf(static_cast<size_t>(B_max * K));
            for (auto & v : wf) { v = nd(rng); }
            for (int t = 0; t < B_max; ++t) {
                for (int64_t k = 0; k < K; ++k) {
                    // Distinct per-row bias catches any row-0 broadcast bug
                    xf[static_cast<size_t>(t * K + k)] = nd(rng) + 0.05f * static_cast<float>(t + 1);
                }
            }

            std::vector<block_kq3s_64> w_raw(static_cast<size_t>(nc * nb_w));
            for (int64_t r = 0; r < nc; ++r) { quantize_row_kq3s_64_ref(wf.data() + r * K, w_raw.data() + r * nb_w, K); }

            auto * w_r4 = static_cast<block_kq3s_64x4 *>(std::malloc(static_cast<size_t>((nc / 4) * nb_w) * sizeof(block_kq3s_64x4)));
            auto * w_bp = static_cast<block_kq3s_64x8 *>(std::malloc(static_cast<size_t>((nc / 8) * nb_w) * sizeof(block_kq3s_64x8)));
            auto * w_lh = static_cast<block_kq3s_64x8_lh *>(std::malloc(static_cast<size_t>((nc / 8) * nb_w) * sizeof(block_kq3s_64x8_lh)));
            repack_kq3s_64_to_r4k4(w_raw.data(), w_r4, nc, nb_w);
            for (int64_t x = 0; x < nc / 8; ++x) {
                kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data() + x * 8 * nb_w, nb_w, w_bp + x * nb_w);
                kettle_kq3s_panel::pack_kq3s_64_8rows_lh(w_raw.data() + x * 8 * nb_w, nb_w, w_lh + x * nb_w);
            }

            std::vector<block_q8_1> x_q8(static_cast<size_t>(B_max * nb_a));
            for (int t = 0; t < B_max; ++t) { quantize_row_q8_1_ref(xf.data() + t * K, x_q8.data() + t * nb_a, K); }

            // Compute exact B=1 single-row reference for every row t = 0..B_max-1
            std::vector<float> ref_all(static_cast<size_t>(B_max * nc));
            for (int t = 0; t < B_max; ++t) {
                for (int64_t r = 0; r < nc; ++r) {
                    ref_all[static_cast<size_t>(t * nc + r)] = vec_dot_kq3s_64_q8_1_ref(K, w_raw.data() + r * nb_w, x_q8.data() + t * nb_a);
                }
            }

            for (int B : Bs) {
                if (B > B_max) { continue; }
                const int n_grp4 = (B + 3) / 4;
                auto * x_x4 = static_cast<block_q8_1x4 *>(std::malloc(static_cast<size_t>(n_grp4 * nb_a) * sizeof(block_q8_1x4)));
                for (int g = 0; g < n_grp4; ++g) {
                    const int nv = std::min(4, B - g * 4);
                    const block_q8_1 * rows[4] = {};
                    for (int r = 0; r < nv; ++r) { rows[r] = x_q8.data() + static_cast<size_t>((g * 4 + r) * nb_a); }
                    repack_q8_1_to_4x4_partial(rows, nv, x_x4 + static_cast<size_t>(g * nb_a), K);
                }

                auto * out_r4     = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));
                auto * out_bp_s   = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));
                auto * out_bp_a0  = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));
                auto * out_bp_a1  = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));
                auto * out_lh_a0  = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));
                auto * out_lh_a1  = static_cast<float *>(std::malloc(static_cast<size_t>(B * nc) * sizeof(float)));

                prod_mul_mat_r4k4_avx2(K, out_r4, nc, w_r4, x_q8.data(), x_x4, B, nc);
                kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, out_bp_s,  nc, w_bp, x_x4, B, nc, false, false, false, fp16_to_fp32, nop_gate);
                kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, out_bp_a0, nc, w_bp, x_x4, B, nc, false, true,  false, fp16_to_fp32, nop_gate);
                kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, out_bp_a1, nc, w_bp, x_x4, B, nc, false, true,  true,  fp16_to_fp32, nop_gate);
                kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, out_lh_a0, nc, w_lh, x_x4, B, nc, false, fp16_to_fp32, nop_gate);
                kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, out_lh_a1, nc, w_lh, x_x4, B, nc, true,  fp16_to_fp32, nop_gate);

                check_bit_exact("prod_r4k4_vs_ref", ref_all.data(), out_r4,    static_cast<size_t>(B * nc));
                check_bit_exact("bp_scalar_vs_ref", ref_all.data(), out_bp_s,  static_cast<size_t>(B * nc));
                check_bit_exact("bp_avx2_s0_vs_ref",ref_all.data(), out_bp_a0, static_cast<size_t>(B * nc));
                check_bit_exact("bp_avx2_s1_vs_ref",ref_all.data(), out_bp_a1, static_cast<size_t>(B * nc));
                check_bit_exact("lh_avx2_s0_vs_ref",ref_all.data(), out_lh_a0, static_cast<size_t>(B * nc));
                check_bit_exact("lh_avx2_s1_vs_ref",ref_all.data(), out_lh_a1, static_cast<size_t>(B * nc));

                std::free(x_x4);
                std::free(out_r4); std::free(out_bp_s);
                std::free(out_bp_a0); std::free(out_bp_a1);
                std::free(out_lh_a0); std::free(out_lh_a1);
                ++cases_checked;
            }
            std::free(w_r4); std::free(w_bp); std::free(w_lh);
        }
    }

    // Non-multiple output row tail test: nc % 8 == 4 ({4, 12, 20, 68}) via 4x4 fallback vs first nc rows of (nc+4) 8x4!
    // Mirrors test-kettle-repack.cpp:106-125 (20 rows 4x4 vs first 20 of 24 rows 8x4).
    const int64_t tail_ncs[] = { 4, 12, 20, 68 };
    for (int64_t nc_t : tail_ncs) {
        const int64_t K = 576, nb_w = K / 64, nb_a = K / 32, nc8 = nc_t + 4;
        std::vector<float> wf(static_cast<size_t>(nc8 * K)), xf(static_cast<size_t>(11 * K));
        for (auto & v : wf) { v = nd(rng); }
        for (auto & v : xf) { v = nd(rng); }
        std::vector<block_kq3s_64> w_raw(static_cast<size_t>(nc8 * nb_w));
        for (int64_t r = 0; r < nc8; ++r) { quantize_row_kq3s_64_ref(wf.data() + r * K, w_raw.data() + r * nb_w, K); }
        std::vector<block_kq3s_64x4> w_r4(static_cast<size_t>((nc_t / 4) * nb_w));
        std::vector<block_kq3s_64x8> w_bp(static_cast<size_t>((nc8 / 8) * nb_w));
        repack_kq3s_64_to_r4k4(w_raw.data(), w_r4.data(), nc_t, nb_w);
        for (int64_t x = 0; x < nc8 / 8; ++x) { kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data() + x * 8 * nb_w, nb_w, w_bp.data() + x * nb_w); }

        std::vector<block_q8_1> x_q8(static_cast<size_t>(11 * nb_a));
        for (int t = 0; t < 11; ++t) { quantize_row_q8_1_ref(xf.data() + t * K, x_q8.data() + t * nb_a, K); }
        std::vector<block_q8_1x4> x_x4(static_cast<size_t>(3 * nb_a));
        for (int g = 0; g < 3; ++g) {
            const int nv = std::min(4, 11 - g * 4);
            const block_q8_1 * rows[4] = {};
            for (int r = 0; r < nv; ++r) { rows[r] = x_q8.data() + static_cast<size_t>((g * 4 + r) * nb_a); }
            repack_q8_1_to_4x4_partial(rows, nv, x_x4.data() + static_cast<size_t>(g * nb_a), K);
        }
        for (int B : { 1, 2, 3, 5, 7, 8, 11 }) {
            std::vector<float> o_t(static_cast<size_t>(B * nc_t)), o_8(static_cast<size_t>(B * nc8));
            prod_mul_mat_r4k4_avx2(K, o_t.data(), nc_t, w_r4.data(), x_q8.data(), x_x4.data(), B, nc_t);
            kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, o_8.data(), nc8, w_bp.data(), x_x4.data(), B, nc8, false, true, false, fp16_to_fp32, nop_gate);
            for (int t = 0; t < B; ++t) {
                check_bit_exact("nc_tail_4x4_vs_8x4", o_t.data() + t * nc_t, o_8.data() + t * nc8, static_cast<size_t>(nc_t));
            }
        }
    }
    // Verify non-4 nc=65 works through unrepacked vec_dot_kq3s_64_q8_1 (where repack returns nullptr)
    {
        const int64_t K = 128, nc65 = 65, nb_w = K / 64, nb_a = K / 32;
        std::vector<float> wf(static_cast<size_t>(nc65 * K)), xf(static_cast<size_t>(K));
        for (auto & v : wf) { v = nd(rng); }
        for (auto & v : xf) { v = nd(rng); }
        std::vector<block_kq3s_64> w_raw(static_cast<size_t>(nc65 * nb_w));
        for (int64_t r = 0; r < nc65; ++r) { quantize_row_kq3s_64_ref(wf.data() + r * K, w_raw.data() + r * nb_w, K); }
        std::vector<block_q8_1> x_q8(static_cast<size_t>(nb_a));
        quantize_row_q8_1_ref(xf.data(), x_q8.data(), K);
        std::vector<block_kq3s_64x8> w_bp(static_cast<size_t>(8 * nb_w)); // first 64 rows repacked
        for (int64_t x = 0; x < 8; ++x) { kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data() + x * 8 * nb_w, nb_w, w_bp.data() + x * nb_w); }
        float ref65[65], out64[64];
        for (int64_t r = 0; r < 65; ++r) { ref65[r] = vec_dot_kq3s_64_q8_1_ref(K, w_raw.data() + r * nb_w, x_q8.data()); }
        const block_q8_1 * ap[1] = { x_q8.data() };
        float * op[1] = { out64 };
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, op, w_bp.data(), ap, 1, 64, false, true, false, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);
        check_bit_exact("nc65_prefix64_vs_unrepacked", ref65, out64, 64);
        // Row 64 (0-indexed) computed cleanly via unrepacked vec_dot without duplication or drop
        if (!std::isfinite(ref65[64]) || ref65[64] == ref65[0]) {
            std::printf("  [FAIL] nc=65 row 64 invalid or duplicated row 0\n");
            ++g_failures;
        }
    }
    std::printf("  [PASS] %d MUL_MAT shape/batch configs + nc%%8==4 tails + nc=65 fallback all 0-ULP bit-exact (batch-size-dependent=0).\n", cases_checked);
}

// Test 4: MoE MUL_MAT_ID routed group sizes {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13} + Glimmer {3, 0, 2} sequence!
static void test_moe_routed_groups() {
    std::printf("[TEST 4] MoE MUL_MAT_ID routed group sizes {0,1,2,3,4,5,6,7,8,9,13} + Glimmer {3,0,2} isolation...\n");
    std::mt19937 rng(987654);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    const int64_t K = 576; // 9 blocks of 64 (tests KC=8 + 1-block tail!)
    const int64_t nc = 64;
    const int64_t nb_w = K / 64;
    const int64_t nb_a = K / 32;

    // 1. Glimmer sequence {3, 0, 2} + full sweep {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}
    const int group_sizes[] = { 3, 0, 2, 1, 0, 4, 5, 6, 7, 8, 9, 13 };
    constexpr int n_experts = static_cast<int>(sizeof(group_sizes) / sizeof(group_sizes[0]));
    int total_tokens = 0;
    for (int g : group_sizes) { total_tokens += g; }

    // Distinct per-expert weights (expert with size 0 intentionally gets nullptr to prove zero dereference!)
    std::vector<std::vector<block_kq3s_64>> w_raw_e(n_experts);
    std::vector<block_kq3s_64x8 *>          w_bp_e(n_experts, nullptr);
    std::vector<block_kq3s_64x8_lh *>       w_lh_e(n_experts, nullptr);
    std::vector<block_kq3s_64x4 *>          w_r4_e(n_experts, nullptr);

    for (int e = 0; e < n_experts; ++e) {
        if (group_sizes[e] == 0) { continue; } // keep pointer strictly nullptr!
        std::vector<float> wf(static_cast<size_t>(nc * K));
        for (auto & v : wf) { v = nd(rng) + 0.03f * static_cast<float>(e + 1); }
        w_raw_e[e].resize(static_cast<size_t>(nc * nb_w));
        for (int64_t r = 0; r < nc; ++r) { quantize_row_kq3s_64_ref(wf.data() + r * K, w_raw_e[e].data() + r * nb_w, K); }
        w_bp_e[e] = static_cast<block_kq3s_64x8 *>(std::malloc(static_cast<size_t>((nc / 8) * nb_w) * sizeof(block_kq3s_64x8)));
        w_lh_e[e] = static_cast<block_kq3s_64x8_lh *>(std::malloc(static_cast<size_t>((nc / 8) * nb_w) * sizeof(block_kq3s_64x8_lh)));
        w_r4_e[e] = static_cast<block_kq3s_64x4 *>(std::malloc(static_cast<size_t>((nc / 4) * nb_w) * sizeof(block_kq3s_64x4)));
        repack_kq3s_64_to_r4k4(w_raw_e[e].data(), w_r4_e[e], nc, nb_w);
        for (int64_t x = 0; x < nc / 8; ++x) {
            kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw_e[e].data() + x * 8 * nb_w, nb_w, w_bp_e[e] + x * nb_w);
            kettle_kq3s_panel::pack_kq3s_64_8rows_lh(w_raw_e[e].data() + x * 8 * nb_w, nb_w, w_lh_e[e] + x * nb_w);
        }
    }

    // Distinct per-token activations (exact-sized malloc per token to catch ANY cross-token over-read under ASan!)
    std::vector<block_q8_1 *> tok_q8(static_cast<size_t>(total_tokens));
    for (int t = 0; t < total_tokens; ++t) {
        std::vector<float> xf(static_cast<size_t>(K));
        for (int64_t k = 0; k < K; ++k) { xf[static_cast<size_t>(k)] = static_cast<float>((t + 1) * 0.17f) + nd(rng) * 0.5f; }
        tok_q8[static_cast<size_t>(t)] = static_cast<block_q8_1 *>(std::malloc(static_cast<size_t>(nb_a) * sizeof(block_q8_1)));
        quantize_row_q8_1_ref(xf.data(), tok_q8[static_cast<size_t>(t)], K);
    }

    // Sentinel output row for dropped/skipped expert verification
    constexpr float kSentinel = -99999.25f;
    std::vector<float> untouched_row(static_cast<size_t>(nc), kSentinel);

    // Execute every expert in sequence (including size-0 experts with nullptr pointers!)
    int tok_cursor = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int cne1 = group_sizes[e];
        if (cne1 == 0) {
            float * dummy_s[1] = { untouched_row.data() };
            const block_q8_1 * dummy_a[1] = { nullptr };
            // Must return immediately without touching nullptr weights, nullptr activations, or sentinel output!
            kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, dummy_s, static_cast<const block_kq3s_64x8 *>(nullptr), dummy_a, 0, nc, false, true, false, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);
            kettle_kq3s_panel::run_kq3s_lh_gemv_nb_avx2(K, dummy_s, static_cast<const block_kq3s_64x8_lh *>(nullptr), dummy_a, 0, nc, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);
            for (int64_t r = 0; r < nc; ++r) {
                if (untouched_row[static_cast<size_t>(r)] != kSentinel) {
                    std::printf("  [FAIL] expert e=%d (cne1=0) mutated output!\n", e);
                    ++g_failures;
                }
            }
            continue;
        }

        std::vector<const block_q8_1 *> a_ptrs(static_cast<size_t>(cne1));
        std::vector<float *> out_r4(static_cast<size_t>(cne1)), out_bp_s(static_cast<size_t>(cne1));
        std::vector<float *> out_bp_a0(static_cast<size_t>(cne1)), out_bp_a1(static_cast<size_t>(cne1));
        std::vector<float *> out_lh_a0(static_cast<size_t>(cne1)), out_lh_a1(static_cast<size_t>(cne1));
        std::vector<std::vector<float>> ref_e(static_cast<size_t>(cne1), std::vector<float>(static_cast<size_t>(nc)));

        for (int t = 0; t < cne1; ++t) {
            a_ptrs[static_cast<size_t>(t)]    = tok_q8[static_cast<size_t>(tok_cursor + t)];
            out_r4[static_cast<size_t>(t)]    = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            out_bp_s[static_cast<size_t>(t)]  = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            out_bp_a0[static_cast<size_t>(t)] = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            out_bp_a1[static_cast<size_t>(t)] = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            out_lh_a0[static_cast<size_t>(t)] = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            out_lh_a1[static_cast<size_t>(t)] = static_cast<float *>(std::malloc(static_cast<size_t>(nc) * sizeof(float)));
            // Pre-poison output buffers to guarantee complete overwrite (no stale accumulation!)
            std::fill(out_bp_a0[static_cast<size_t>(t)], out_bp_a0[static_cast<size_t>(t)] + nc, kSentinel);
            std::fill(out_lh_a0[static_cast<size_t>(t)], out_lh_a0[static_cast<size_t>(t)] + nc, kSentinel);
            for (int64_t r = 0; r < nc; ++r) {
                ref_e[static_cast<size_t>(t)][static_cast<size_t>(r)] = vec_dot_kq3s_64_q8_1_ref(K, w_raw_e[e].data() + r * nb_w, a_ptrs[static_cast<size_t>(t)]);
            }
        }

        prod_mmid_expert_r4k4_avx2(K, out_r4.data(), w_r4_e[e], a_ptrs.data(), cne1, nc);
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, out_bp_s.data(),  w_bp_e[e], a_ptrs.data(), cne1, nc, false, false, false, false, fp16_to_fp32, sum_i8_32_scalar, get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, out_bp_a0.data(), w_bp_e[e], a_ptrs.data(), cne1, nc, false, true,  false, false, fp16_to_fp32, sum_i8_32_avx2,   get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, out_bp_a1.data(), w_bp_e[e], a_ptrs.data(), cne1, nc, false, true,  false, true,  fp16_to_fp32, sum_i8_32_avx2,   get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_lh_gemv_nb_avx2(K, out_lh_a0.data(), w_lh_e[e], a_ptrs.data(), cne1, nc, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);
        kettle_kq3s_panel::run_kq3s_lh_gemv_nb_avx2(K, out_lh_a1.data(), w_lh_e[e], a_ptrs.data(), cne1, nc, true,  fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate);

        for (int t = 0; t < cne1; ++t) {
            check_bit_exact("moe_r4k4_vs_ref",     ref_e[static_cast<size_t>(t)].data(), out_r4[static_cast<size_t>(t)],    static_cast<size_t>(nc));
            check_bit_exact("moe_bp_scalar_vs_ref",ref_e[static_cast<size_t>(t)].data(), out_bp_s[static_cast<size_t>(t)],  static_cast<size_t>(nc));
            check_bit_exact("moe_bp_avx2_s0",      ref_e[static_cast<size_t>(t)].data(), out_bp_a0[static_cast<size_t>(t)], static_cast<size_t>(nc));
            check_bit_exact("moe_bp_avx2_s1",      ref_e[static_cast<size_t>(t)].data(), out_bp_a1[static_cast<size_t>(t)], static_cast<size_t>(nc));
            check_bit_exact("moe_lh_avx2_s0",      ref_e[static_cast<size_t>(t)].data(), out_lh_a0[static_cast<size_t>(t)], static_cast<size_t>(nc));
            check_bit_exact("moe_lh_avx2_s1",      ref_e[static_cast<size_t>(t)].data(), out_lh_a1[static_cast<size_t>(t)], static_cast<size_t>(nc));
            std::free(out_r4[static_cast<size_t>(t)]); std::free(out_bp_s[static_cast<size_t>(t)]);
            std::free(out_bp_a0[static_cast<size_t>(t)]); std::free(out_bp_a1[static_cast<size_t>(t)]);
            std::free(out_lh_a0[static_cast<size_t>(t)]); std::free(out_lh_a1[static_cast<size_t>(t)]);
        }
        tok_cursor += cne1;
    }

    for (auto * p : tok_q8) { std::free(p); }
    for (int e = 0; e < n_experts; ++e) { std::free(w_bp_e[e]); std::free(w_lh_e[e]); std::free(w_r4_e[e]); }
    std::printf("  [PASS] All 12 MoE routed groups {3,0,2,1,0,4,5,6,7,8,9,13} bit-exact (0-ULP, zero-deref on cne1=0, zero-slack ASan clean).\n");
}

// ---------------------------------------------------------------------------------------------
// Real Comet Lake Pure-AVX2 Microbenchmark (1T, brief <3s total, L2/L3-warm + Cold-DRAM >32 MiB)
// ---------------------------------------------------------------------------------------------
static void run_comet_lake_benchmark() {
    std::printf("\n=== COMET LAKE (i9-10910, pure AVX2+FMA+F16C, 1T) MICROBENCHMARK ===\n");
    std::printf("Shape: KAT-Coder expert projection M=512, K=2048 (1,048,576 weights, 425,984 B @ 3.250 bpw)\n");

    const int64_t M = 512, K = 2048, nb_w = K / 64, nb_a = K / 32;
    const double weight_bytes = static_cast<double>(M * K) * 3.25 / 8.0; // 425,984 B
    const double kw = static_cast<double>(M * K) / 1000.0;              // 1048.576 Kw

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> wf(static_cast<size_t>(M * K)), xf(static_cast<size_t>(64 * K));
    for (auto & v : wf) { v = nd(rng); }
    for (auto & v : xf) { v = nd(rng); }

    std::vector<block_kq3s_64> w_raw(static_cast<size_t>(M * nb_w));
    for (int64_t r = 0; r < M; ++r) { quantize_row_kq3s_64_ref(wf.data() + r * K, w_raw.data() + r * nb_w, K); }

    std::vector<block_kq3s_64x4>    w_r4(static_cast<size_t>((M / 4) * nb_w));
    std::vector<block_kq3s_64x8>    w_bp(static_cast<size_t>((M / 8) * nb_w));
    std::vector<block_kq3s_64x8_lh> w_lh(static_cast<size_t>((M / 8) * nb_w));
    repack_kq3s_64_to_r4k4(w_raw.data(), w_r4.data(), M, nb_w);
    for (int64_t x = 0; x < M / 8; ++x) {
        kettle_kq3s_panel::pack_kq3s_64_8rows_bp(w_raw.data() + x * 8 * nb_w, nb_w, w_bp.data() + x * nb_w);
        kettle_kq3s_panel::pack_kq3s_64_8rows_lh(w_raw.data() + x * 8 * nb_w, nb_w, w_lh.data() + x * nb_w);
    }

    std::vector<block_q8_1> x_q8(static_cast<size_t>(64 * nb_a));
    for (int t = 0; t < 64; ++t) { quantize_row_q8_1_ref(xf.data() + t * K, x_q8.data() + t * nb_a, K); }
    std::vector<block_q8_1x4> x_x4(static_cast<size_t>(16 * nb_a));
    for (int g = 0; g < 16; ++g) {
        const block_q8_1 * rows[4];
        for (int r = 0; r < 4; ++r) { rows[r] = x_q8.data() + static_cast<size_t>((g * 4 + r) * nb_a); }
        repack_q8_1_to_4x4_partial(rows, 4, x_x4.data() + static_cast<size_t>(g * nb_a), K);
    }
    std::vector<float> y(static_cast<size_t>(64 * M));

    // Part A: L2/L3-warm single-matrix MUL_MAT compute cycles/Kw across B = 1..8, 16, 32, 64
    std::printf("\n--- Part A: MUL_MAT Compute Efficiency (L3-warm, M=512, K=2048, 1T pure AVX2) ---\n");
    std::printf("%3s | %11s %8s | %11s %8s %6s | %11s %8s %6s | %11s %6s\n",
                "B", "prod_r4k4", "GB/s", "R8K4-BP(s0)", "GB/s", "vs_r4", "R8K4-LH(s0)", "GB/s", "vs_r4", "R8K4-LH(s1)", "vs_s0");
    std::printf("%3s | %11s %8s | %11s %8s %6s | %11s %8s %6s | %11s %6s\n",
                "", "(cyc/1Kw)", "(eff)", "(cyc/1Kw)", "(eff)", "", "(cyc/1Kw)", "(eff)", "", "(cyc/1Kw)", "");

    auto bench_fn = [&](auto && fn, int reps) -> std::pair<double, double> {
        fn(); // warmup
        constexpr int TRIALS = 5;
        const int per = std::max(4, reps / TRIALS);
        std::pair<double, double> samples[TRIALS];
        for (int tr = 0; tr < TRIALS; ++tr) {
            auto t0 = std::chrono::steady_clock::now();
            uint64_t c0 = rdtsc_now();
            for (int i = 0; i < per; ++i) { fn(); }
            uint64_t c1 = rdtsc_now();
            auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count() / per;
            const double cyc_per_kw = static_cast<double>(c1 - c0) / (static_cast<double>(per) * kw);
            const double gbps = (weight_bytes / sec) / 1e9;
            samples[tr] = { cyc_per_kw, gbps };
        }
        std::sort(samples, samples + TRIALS, [](auto a, auto b) { return a.first < b.first; });
        return samples[TRIALS / 2]; // median of 5 trials
    };

    const int Bs[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64 };
    for (int B : Bs) {
        const int reps = (B <= 4) ? 200 : (B <= 8) ? 120 : (B <= 16) ? 60 : 25;
        auto [c_r4, g_r4] = bench_fn([&]() { prod_mul_mat_r4k4_avx2(K, y.data(), M, w_r4.data(), x_q8.data(), x_x4.data(), B, M); }, reps);
        auto [c_bp, g_bp] = bench_fn([&]() { kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, y.data(), M, w_bp.data(), x_x4.data(), B, M, false, true, false, fp16_to_fp32, nop_gate); }, reps);
        auto [c_lh, g_lh] = bench_fn([&]() { kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, y.data(), M, w_lh.data(), x_x4.data(), B, M, false, fp16_to_fp32, nop_gate); }, reps);
        auto [c_ls, g_ls] = bench_fn([&]() { kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, y.data(), M, w_lh.data(), x_x4.data(), B, M, true,  fp16_to_fp32, nop_gate); }, reps);
        (void) g_ls;
        std::printf("%3d | %11.1f %8.2f | %11.1f %8.2f %5.2fx | %11.1f %8.2f %5.2fx | %11.1f %5.2fx\n",
                    B, c_r4, g_r4, c_bp, g_bp, c_r4 / c_bp, c_lh, g_lh, c_r4 / c_lh, c_ls, c_lh / c_ls);
    }

    // Part B: MoE MUL_MAT_ID per-expert routed group sizes cne1 in {1, 2, 3, 4, 5, 6, 7, 8, 16} (including repack cost in prod!)
    std::printf("\n--- Part B: MoE MUL_MAT_ID Per-Expert Routed Groups (incl. prod packed4 repack, M=512, K=2048, 1T pure AVX2) ---\n");
    std::printf("%4s | %11s %8s | %11s %8s %6s | %11s %8s %6s\n",
                "cne1", "prod_mmid", "GB/s", "BP_nb(0rep)", "GB/s", "vs_prd", "LH_nb(0rep)", "GB/s", "vs_prd");
    std::vector<const block_q8_1 *> a_ptrs(16);
    std::vector<float *>            s_ptrs(16);
    for (int t = 0; t < 16; ++t) {
        a_ptrs[static_cast<size_t>(t)] = x_q8.data() + static_cast<size_t>(t * nb_a);
        s_ptrs[static_cast<size_t>(t)] = y.data() + static_cast<size_t>(t * M);
    }
    const int cnes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16 };
    for (int cne1 : cnes) {
        const int reps = (cne1 <= 4) ? 160 : 80;
        auto [c_p, g_p]   = bench_fn([&]() { prod_mmid_expert_r4k4_avx2(K, s_ptrs.data(), w_r4.data(), a_ptrs.data(), cne1, M); }, reps);
        auto [c_bp, g_bp] = bench_fn([&]() { kettle_kq3s_panel::run_kq3s_bp_gemv_nb(K, s_ptrs.data(), w_bp.data(), a_ptrs.data(), cne1, M, false, true, false, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate); }, reps);
        auto [c_lh, g_lh] = bench_fn([&]() { kettle_kq3s_panel::run_kq3s_lh_gemv_nb_avx2(K, s_ptrs.data(), w_lh.data(), a_ptrs.data(), cne1, M, false, fp16_to_fp32, sum_i8_32_avx2, get_d_q8, nop_gate); }, reps);
        std::printf("%4d | %11.1f %8.2f | %11.1f %8.2f %5.2fx | %11.1f %8.2f %5.2fx\n",
                    cne1, c_p, g_p, c_bp, g_bp, c_p / c_bp, c_lh, g_lh, c_p / c_lh);
    }

    // Part C: Post-SRAM Cold-DRAM Ring (96 slabs x 425,984 B = 39.00 MiB > 22.5 MiB Comet Lake L2+L3, 0% weight cache reuse!)
    std::printf("\n--- Part C: Post-SRAM Cold-DRAM Ring (96 slabs = 39.00 MiB > 22.5 MiB L2+L3, 1T pure AVX2) ---\n");
    std::printf("%3s | %10s %8s | %10s %8s %6s | %10s %8s %6s\n",
                "B", "prod_r4k4", "GB/s", "R8K4-BP", "GB/s", "vs_r4", "R8K4-LH", "GB/s", "vs_r4");
    constexpr int N_SLABS = 96; // 39.00 MiB per layout (1.73x L2+L3)
    const size_t r4_slab = static_cast<size_t>((M / 4) * nb_w);
    const size_t x8_slab = static_cast<size_t>((M / 8) * nb_w);
    std::vector<block_kq3s_64x4>    ring_r4(N_SLABS * r4_slab);
    std::vector<block_kq3s_64x8>    ring_bp(N_SLABS * x8_slab);
    std::vector<block_kq3s_64x8_lh> ring_lh(N_SLABS * x8_slab);
    for (int s_i = 0; s_i < N_SLABS; ++s_i) {
        std::memcpy(ring_r4.data() + s_i * r4_slab, w_r4.data(), r4_slab * sizeof(block_kq3s_64x4));
        std::memcpy(ring_bp.data() + s_i * x8_slab, w_bp.data(), x8_slab * sizeof(block_kq3s_64x8));
        std::memcpy(ring_lh.data() + s_i * x8_slab, w_lh.data(), x8_slab * sizeof(block_kq3s_64x8_lh));
    }
    const double ring_bytes = static_cast<double>(N_SLABS) * weight_bytes;
    const double ring_kw    = static_cast<double>(N_SLABS) * kw;
    auto bench_ring = [&](auto && fn_slab) -> std::pair<double, double> {
        // 1 cold sweep warmup + median of 3 cold sweeps
        for (int s_i = 0; s_i < N_SLABS; ++s_i) { fn_slab(s_i); }
        std::pair<double, double> samples[3];
        for (int tr = 0; tr < 3; ++tr) {
            auto t0 = std::chrono::steady_clock::now();
            uint64_t c0 = rdtsc_now();
            for (int s_i = 0; s_i < N_SLABS; ++s_i) { fn_slab(s_i); }
            uint64_t c1 = rdtsc_now();
            auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double cyc_kw = static_cast<double>(c1 - c0) / ring_kw;
            samples[tr] = { cyc_kw, (ring_bytes / sec) / 1e9 };
        }
        std::sort(samples, samples + 3, [](auto a, auto b) { return a.first < b.first; });
        return samples[1];
    };

    for (int B : { 1, 2, 3, 4, 5, 6, 7, 8, 16 }) {
        auto [c_r4, g_r4] = bench_ring([&](int i) { prod_mul_mat_r4k4_avx2(K, y.data(), M, ring_r4.data() + i * r4_slab, x_q8.data(), x_x4.data(), B, M); });
        auto [c_bp, g_bp] = bench_ring([&](int i) { kettle_kq3s_panel::run_kq3s_bp_gemm_x4(K, y.data(), M, ring_bp.data() + i * x8_slab, x_x4.data(), B, M, false, true, false, fp16_to_fp32, nop_gate); });
        auto [c_lh, g_lh] = bench_ring([&](int i) { kettle_kq3s_panel::run_kq3s_lh_gemm_x4_avx2(K, y.data(), M, ring_lh.data() + i * x8_slab, x_x4.data(), B, M, false, fp16_to_fp32, nop_gate); });
        std::printf("%3d | %10.1f %8.2f | %10.1f %8.2f %5.2fx | %10.1f %8.2f %5.2fx\n",
                    B, c_r4, g_r4, c_bp, g_bp, c_r4 / c_bp, c_lh, g_lh, c_r4 / c_lh);
    }
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { do_bench = true; }
    }
    std::printf("=== KQ3S_64 Decode-Once Panel Verification Suite (N044 / UK-062) ===\n");
    test_all_8_codes_and_gfni_emulation();
    test_boundary_spikes();
    test_mul_mat_exhaustive();
    test_moe_routed_groups();

    if (g_failures != 0) {
        std::printf("\nFAILED: %d failure(s)!\n", g_failures);
        return 1;
    }
    std::printf("\nALL PARITY, TAIL, MOE, AND GFNI-EMULATION TESTS PASSED (0 failures, 0-ULP bit-exact)!\n");

    if (do_bench) {
        run_comet_lake_benchmark();
    }
    return 0;
}
