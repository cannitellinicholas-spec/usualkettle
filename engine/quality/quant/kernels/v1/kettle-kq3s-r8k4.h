// kettle-kq3s-r8k4.h — KQ3S_64 Decode-Once Panel Tiling Micro-Kernels (UK-062 / UK-049 / UK-050)
//
// Standalone experiment. No automatic GEMM dispatch.
//
// Format specification (pinned verbatim from ggml-common.h:328 & ggml-quants.c:3532):
//   - Wire type: GGML_TYPE_KQ3S_64 = 144, QK_KQ3S_64 = 64, sizeof(block_kq3s_64) = 26 B (exact 3.250 bpw).
//   - Odd-symmetric zero-free levels: w = d * (q - 3.5f) for q in {0, 1, 2, 3, 4, 5, 6, 7},
//     i.e. {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5} * d (zero is NOT representable).
//   - Wire format on disk (block_kq3s_64) is UNCHANGED; repacking happens in RAM at tensor load.
//
// Two RAM-repacked 8-row (208 B == 8 * 26 B, exact 3.250 bpw) layouts:
//   1. R8K4-BP (block_kq3s_64x8, 3-bit-plane, primary for the GFNI target GFNI + AVX-VNNI):
//        qs[192] = 16 K4-steps x 12 B = [plane0[4], plane1[4], plane2[4]]
//          plane_b[j] bit p stores bit b of weight (row = 2*j + (p >> 2), k = s*4 + (p & 3)),
//          for j in 0..3, p in 0..7.
//        d[8]    = 16 B FP16 row scales, placed AFTER qs[192] so 16-byte loads at qs + s*12
//          (max byte offset 15*12 + 16 = 196 <= 208) NEVER over-read past sizeof(block_kq3s_64x8).
//        GFNI decode: 3 vector uops / 32 weights (vbroadcasti128 + vpshufb + vgf2p8affineqb -> q in [0..7]).
//   2. R8K4-LH (block_kq3s_64x8_lh, contiguous lo2+hi1, Comet Lake pure-AVX2 friendly):
//        lo2[128] = 4 groups g=0..3 x 32 B: byte [g*32 + r*4 + c] packs k4=0..3 low 2 bits.
//        hi1[64]  = 4 groups g=0..3 x 16 B: byte [g*16 + k4*4 + (r>>1)] bit (((r&1)<<2)|c).
//        d[8]     = 16 B FP16 row scales.
//        Pure-AVX2 decode: only 1 vpshufb / 32 weights (vs 3 vpshufb in R8K4-BP), avoiding p5 bottleneck
//        on single-shuffle-port Skylake/Comet Lake at B=1..4 while keeping single contiguous 208 B stream.
//
// Tiling regimes (PR #30991 / PR #27402 decode-once pattern adapted to KQ3S_64):
//   - B = 1:      8-phase GFNI / hoisted-int16 AVX2 single-pass GEMV (0 hsums, 0 latency stall).
//   - B = 2..8:   Register-resident decode-once tiles for EVERY exact NB in {2,3,4,5,6,7,8}:
//                 1 weight read, 1 weight decode per 32w, 0 zero-padded rows, 0 spills.
//                 Optional KETTLE_KQ3S_B8_SPLIT=1 executes B=5..8 as tile<4> + tile<B-4> over L1 strip.
//   - B > 8:      L1-resident decode-once panel (KB = 8 blocks = 512 K -> 4 KiB decoded u8 panel + 256 B scales)
//                 decoded ONCE and reused across all B tokens in 8-token micro-tiles + exact tail (B % 8).
//   - MUL_MAT_ID: Direct pointer-list entry point (const block_q8_1 * const * a_ptrs) handling ANY routed
//                 group size cne1 in {0, 1, 2, 3, 4, 5, 6, 7, 8, 9+} with ZERO block_q8_1x4 repack and
//                 ZERO second threadpool barrier!
//
// Bit-exactness invariant (matches test-kettle-repack.cpp:98):
//   Every token t in any batch B >= 1 accumulates blocks in identical ascending (b, h) order with
//   exact int32 per-32K dot products and FP32 FMA: fma(float(dot) - 3.5f*float(xsum), wd * xd, accf),
//   guaranteeing batch-size-dependent == 0 (memcmp == 0 vs B=1) across scalar, AVX2, and GFNI+VNNI.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifndef GGML_RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define GGML_RESTRICT __restrict__
#else
#define GGML_RESTRICT
#endif
#endif

#ifndef KETTLE_KQ3S_PANEL_STANDALONE
// When included inside ggml/src/ggml-cpu/arch/x86/kettle-repack.cpp inside its anonymous namespace,
// block_kq3s_64, block_kq3s_64x8, block_kq3s_64x8_lh, block_q8_1, block_q8_1x4, QK_KQ3S_64, QK8_1,
// kBitSel, kettle_isa(), kettle_running_on_ecore(), kettle_gpu_gate_poll_fast(),
// kettle_stagger_offset(), GGML_CPU_FP16_TO_FP32, and sum_i8_32_{scalar,avx2} are already in scope.
#endif

namespace kettle_kq3s_panel {

constexpr int64_t kKq3sAuxMaxBlk  = 1024; // K <= 32768 stays on stack (zero heap alloc)
constexpr int64_t kKq3sPanelKB    = 8;    // 8 x 64 K = 512 K -> 4,096 B decoded u8 panel + 256 B f32 scales (L1d hot)
constexpr uint64_t kPanelBitSel   = 0x8040201008040201ULL;

// Runtime toggle for B=5..8 split (UK-050): 0 = single-pass decode-once (default), 1 = two B<=4 sweeps over L1 strip.
static inline bool kq3s_b8_split_enabled() {
#ifdef KETTLE_KQ3S_B8_SPLIT_OVERRIDE
    return KETTLE_KQ3S_B8_SPLIT_OVERRIDE != 0;
#else
    static int s_split = -1;
    int v = __atomic_load_n(&s_split, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        const char * e = std::getenv("KETTLE_KQ3S_B8_SPLIT");
        v = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        __atomic_store_n(&s_split, v, __ATOMIC_RELAXED);
    }
    return v != 0;
#endif
}

// Runtime toggle for enabling KQ3S_64 decode-once 8x4 panels (OFF by default).
static inline bool kq3s_panel_enabled() {
    static int s_en = -1;
    int v = __atomic_load_n(&s_en, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        const char * e = std::getenv("KETTLE_KQ3S_PANEL");
        v = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        __atomic_store_n(&s_en, v, __ATOMIC_RELAXED);
    }
    return v != 0;
}

static inline uint32_t kq3s_load4(const int8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// ---------------------------------------------------------------------------------------------
// Repackers: block_kq3s_64 (8 contiguous rows) -> block_kq3s_64x8 (R8K4-BP) or block_kq3s_64x8_lh (R8K4-LH)
// ---------------------------------------------------------------------------------------------
template <typename BlockSrc, typename BlockDstBP>
static inline void pack_kq3s_64_8rows_bp(const BlockSrc * src_8rows, int64_t nblocks, BlockDstBP * dst) {
    static_assert(sizeof(BlockDstBP) == 8 * sizeof(BlockSrc), "R8K4-BP size mismatch");
    for (int64_t sb = 0; sb < nblocks; ++sb) {
        BlockDstBP out;
        std::memset(&out, 0, sizeof(out));
        for (int r = 0; r < 8; ++r) {
            const BlockSrc & in = src_8rows[static_cast<size_t>(r) * static_cast<size_t>(nblocks) + static_cast<size_t>(sb)];
            out.d[r] = in.d;
            const int j      = r >> 1;      // qword index 0..3
            const int r_half = (r & 1) << 2; // 0 for even row, 4 for odd row within qword
            for (int s = 0; s < 16; ++s) {
                uint8_t * step_p = out.qs + s * 12;
                for (int c = 0; c < 4; ++c) {
                    const int idx = s * 4 + c;
                    const int lo  = (in.ql[idx >> 2] >> (2 * (idx & 3))) & 3;
                    const int hi  = (in.qh[idx >> 3] >> (idx & 7)) & 1;
                    const int bit_pos = r_half | c; // bit 0..7 in plane_b[j] -> byte 8*j + bit_pos = 4*r + c
                    if (lo & 1) { step_p[0 + j] |= static_cast<uint8_t>(1u << bit_pos); }
                    if (lo & 2) { step_p[4 + j] |= static_cast<uint8_t>(1u << bit_pos); }
                    if (hi)     { step_p[8 + j] |= static_cast<uint8_t>(1u << bit_pos); }
                }
            }
        }
        dst[sb] = out;
    }
}

template <typename BlockSrc, typename BlockDstLH>
static inline void pack_kq3s_64_8rows_lh(const BlockSrc * src_8rows, int64_t nblocks, BlockDstLH * dst) {
    static_assert(sizeof(BlockDstLH) == 8 * sizeof(BlockSrc), "R8K4-LH size mismatch");
    for (int64_t sb = 0; sb < nblocks; ++sb) {
        BlockDstLH out;
        std::memset(&out, 0, sizeof(out));
        for (int r = 0; r < 8; ++r) {
            const BlockSrc & in = src_8rows[static_cast<size_t>(r) * static_cast<size_t>(nblocks) + static_cast<size_t>(sb)];
            out.d[r] = in.d;
            for (int g = 0; g < 4; ++g) {
                for (int k4 = 0; k4 < 4; ++k4) {
                    for (int c = 0; c < 4; ++c) {
                        const int idx = g * 16 + k4 * 4 + c;
                        const int lo  = (in.ql[idx >> 2] >> (2 * (idx & 3))) & 3;
                        const int hi  = (in.qh[idx >> 3] >> (idx & 7)) & 1;
                        out.lo2[g * 32 + r * 4 + c] |= static_cast<uint8_t>(lo << (2 * k4));
                        if (hi) {
                            out.hi1[g * 16 + k4 * 4 + (r >> 1)] |= static_cast<uint8_t>(1u << (((r & 1) << 2) | c));
                        }
                    }
                }
            }
        }
        dst[sb] = out;
    }
}

// ---------------------------------------------------------------------------------------------
// Activation descriptor & precomputed aux (xd = fp16->fp32 scale, x35 = 3.5f * exact sum_i8)
// Supports both block_q8_1x4 (MUL_MAT: contiguous 4-row groups) and block_q8_1*[] (MUL_MAT_ID).
// ---------------------------------------------------------------------------------------------
struct Kq3sActAux {
    const float * xd;  // [nb_a] per token
    const float * x35; // [nb_a] per token: 3.5f * static_cast<float>(sum_i8_32)
};

// ---------------------------------------------------------------------------------------------
// Scalar reference decoders (exact q in {0..7} per [row 0..7][k4 0..3])
// ---------------------------------------------------------------------------------------------
static inline void decode_step_bp_scalar(const uint8_t * step12, uint8_t w[32]) {
    for (int j = 0; j < 4; ++j) {
        const uint8_t p0 = step12[0 + j];
        const uint8_t p1 = step12[4 + j];
        const uint8_t p2 = step12[8 + j];
        for (int p = 0; p < 8; ++p) {
            const uint8_t q = static_cast<uint8_t>(((p0 >> p) & 1u) | (((p1 >> p) & 1u) << 1) | (((p2 >> p) & 1u) << 2));
            w[j * 8 + p] = q;
        }
    }
}

template <typename BlockLH>
static inline void decode_step_lh_scalar(const BlockLH & blk, int g, int k4, uint8_t w[32]) {
    const uint8_t * lo_g = blk.lo2 + g * 32;
    const uint8_t * hi_k = blk.hi1 + g * 16 + k4 * 4;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 4; ++c) {
            const int lo = (lo_g[r * 4 + c] >> (2 * k4)) & 3;
            const int hi = (hi_k[r >> 1] >> (((r & 1) << 2) | c)) & 1;
            w[r * 4 + c] = static_cast<uint8_t>(lo | (hi << 2));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Scalar decode-once tile for R8K4-BP (NB in 1..8) — bit-identical operation order to vector tiles
// ---------------------------------------------------------------------------------------------
template <int NB, bool FROM_X4, typename BlockBP, typename Fp16Fn>
static void tile_bp_scalar(
        const BlockBP * b_ptr,
        const int8_t * const * x_ptrs, // FROM_X4 ? [2] (each block_q8_1x4::qs base) : [NB] (each block_q8_1::qs base)
        size_t xblk_stride,
        const float * const * xd_ptrs, // [NB] pointers to [nb_a] float scales
        const float * const * x35_ptrs,// [NB] pointers to [nb_a] float (3.5f * sum)
        int64_t nb_w,
        float * const * out_ptrs,      // [NB] pointers to output[0..7]
        Fp16Fn fp16_to_fp32) {
    float accf[NB][8] = {};
    for (int64_t b = 0; b < nb_w; ++b) {
        float wd[8];
        for (int r = 0; r < 8; ++r) { wd[r] = fp16_to_fp32(b_ptr[b].d[r]); }
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            int32_t dot[NB][8] = {};
            for (int s = 0; s < 8; ++s) {
                uint8_t w[32];
                decode_step_bp_scalar(b_ptr[b].qs + (h * 8 + s) * 12, w);
                for (int t = 0; t < NB; ++t) {
                    const int8_t * xp = FROM_X4
                        ? (x_ptrs[t >> 2] + static_cast<size_t>(ib) * xblk_stride + s * 16 + (t & 3) * 4)
                        : (x_ptrs[t]      + static_cast<size_t>(ib) * xblk_stride + s * 4);
                    for (int r = 0; r < 8; ++r) {
                        dot[t][r] += static_cast<int32_t>(w[r * 4 + 0]) * static_cast<int32_t>(xp[0])
                                   + static_cast<int32_t>(w[r * 4 + 1]) * static_cast<int32_t>(xp[1])
                                   + static_cast<int32_t>(w[r * 4 + 2]) * static_cast<int32_t>(xp[2])
                                   + static_cast<int32_t>(w[r * 4 + 3]) * static_cast<int32_t>(xp[3]);
                    }
                }
            }
            for (int t = 0; t < NB; ++t) {
                const float xd  = xd_ptrs[t][ib];
                const float x35 = x35_ptrs[t][ib];
                for (int r = 0; r < 8; ++r) {
                    accf[t][r] = std::fma(static_cast<float>(dot[t][r]) - x35, wd[r] * xd, accf[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < NB; ++t) {
        std::memcpy(out_ptrs[t], accf[t], 8 * sizeof(float));
    }
}

#if defined(__x86_64__) || defined(_M_X64)

// ---------------------------------------------------------------------------------------------
// Pure-AVX2 (Comet Lake / Skylake) Decoders + Decode-Once Tiles + Decode-Once L1 Panel
// ---------------------------------------------------------------------------------------------

// Static 32-byte-aligned lookup tables so AVX2/GFNI folds them as memory operands instead of pinning YMMs.
alignas(32) constexpr int8_t kBpShuf0[32] = {
     0, 0, 0, 0, 0, 0, 0, 0,   1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,   3, 3, 3, 3, 3, 3, 3, 3};
alignas(32) constexpr int8_t kBpShuf1[32] = {
     4, 4, 4, 4, 4, 4, 4, 4,   5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,   7, 7, 7, 7, 7, 7, 7, 7};
alignas(32) constexpr int8_t kBpShuf2[32] = {
     8, 8, 8, 8, 8, 8, 8, 8,   9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10,  11,11,11,11,11,11,11,11};
alignas(32) constexpr int8_t kLhMask03[32] = {
    3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3};
alignas(32) constexpr int8_t kLhFour[32] = {
    4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4};
alignas(32) constexpr int16_t kOne16[16] = {
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1};

// Keep FP32 outer accumulators in L1 stack across the inner K4 loop for NB >= 4 so LLVM SROA does not
// hoard NB YMM registers across the hot MAC loop and spill int16/int32 accumulators on 16-YMM CPUs.
#if defined(__GNUC__) || defined(__clang__)
#define KQ3S_PIN_ACCF_MEM(arr) asm volatile("" : "+m"(arr))
#else
#define KQ3S_PIN_ACCF_MEM(arr) ((void) 0)
#endif

// R8K4-BP pure-AVX2 decoder (3 vpshufb, exact q in {0..7}, zero overflow in int16 across 8 steps)
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i decode_step_bp_avx2(const uint8_t * step12, __m256i bitmask) {
    // 16B load is strictly in-bounds (d[8] sits at bytes 192..207; max step12 offset 180 + 16 = 196 <= 208).
    const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(step12)));
    const __m256i s0  = _mm256_load_si256(reinterpret_cast<const __m256i *>(kBpShuf0));
    const __m256i s1  = _mm256_load_si256(reinterpret_cast<const __m256i *>(kBpShuf1));
    const __m256i s2  = _mm256_load_si256(reinterpret_cast<const __m256i *>(kBpShuf2));
    const __m256i m0  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(raw, s0), bitmask), bitmask);
    const __m256i m1  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(raw, s1), bitmask), bitmask);
    const __m256i m2  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(raw, s2), bitmask), bitmask);
    // m_b is -1 (0xFF) if bit b == 1 else 0; neg = -4*b2 - 2*b1 - b0 -> 0 - neg = q in {0..7}
    const __m256i m21 = _mm256_add_epi8(_mm256_add_epi8(m2, m2), m1);
    const __m256i neg = _mm256_add_epi8(_mm256_add_epi8(m21, m21), m0);
    return _mm256_sub_epi8(_mm256_setzero_si256(), neg);
}

// R8K4-LH pure-AVX2 hi1 decoder (ONLY 1 vpshufb / 32 weights! Comet Lake p5-friendly)
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i decode_hi1_lh_avx2(const uint8_t * hi4, __m256i bitmask) {
    int32_t hv;
    std::memcpy(&hv, hi4, 4);
    const __m256i rep = _mm256_shuffle_epi8(_mm256_set1_epi32(hv),
                                            _mm256_load_si256(reinterpret_cast<const __m256i *>(kBpShuf0)));
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bitmask), bitmask),
                            _mm256_load_si256(reinterpret_cast<const __m256i *>(kLhFour)));
}

// R8K4-BP register-resident decode-once tile for NB in 1..8 (AVX2, hoisted int16 over 32-K block: max 14,224 < 32,767)
template <int NB, bool FROM_X4, typename BlockBP>
__attribute__((noinline, target("avx2,fma,f16c")))
static void tile_bp_avx2(
        const BlockBP * GGML_RESTRICT b_ptr,
        const int8_t * const * x_ptrs,
        size_t xblk_stride,
        const float * const * xd_ptrs,
        const float * const * x35_ptrs,
        int64_t nb_w,
        float * const * out_ptrs) {
    static_assert(NB >= 1 && NB <= 8, "NB");
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }

    for (int64_t b = 0; b < nb_w; ++b) {
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
            __m256i acc16[NB];
            for (int t = 0; t < NB; ++t) { acc16[t] = _mm256_setzero_si256(); }

            const uint8_t * qs_h = b_ptr[b].qs + h * 8 * 12;
            const int8_t * x0 = FROM_X4 ? (x_ptrs[0] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
            const int8_t * x1 = (FROM_X4 && NB > 4) ? (x_ptrs[1] + static_cast<size_t>(ib) * xblk_stride) : nullptr;

#if defined(__clang__)
            if constexpr (NB >= 3) {
#pragma clang loop unroll(disable)
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = decode_step_bp_avx2(qs_h + s * 12, bitmask);
#pragma clang loop unroll(full)
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                    }
                }
            } else
#endif
            {
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = decode_step_bp_avx2(qs_h + s * 12, bitmask);
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                    }
                }
            }
            const __m256  wd    = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[b].d)));
            const __m256i one16 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kOne16));
            for (int t = 0; t < NB; ++t) {
                const __m256i dot = _mm256_madd_epi16(acc16[t], one16);
                const __m256  fv  = _mm256_sub_ps(_mm256_cvtepi32_ps(dot), _mm256_broadcast_ss(x35_ptrs[t] + ib));
                const __m256  sc  = _mm256_mul_ps(wd, _mm256_broadcast_ss(xd_ptrs[t] + ib));
                _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
            }
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
        }
    }
    for (int t = 0; t < NB; ++t) {
        _mm256_storeu_ps(out_ptrs[t], _mm256_load_ps(accf[t]));
    }
}

// R8K4-LH register-resident decode-once tile for NB in 1..8 (Comet Lake pure-AVX2, 1 vpshufb / 32w)
template <int NB, bool FROM_X4, typename BlockLH>
__attribute__((noinline, target("avx2,fma,f16c")))
static void tile_lh_avx2(
        const BlockLH * GGML_RESTRICT b_ptr,
        const int8_t * const * x_ptrs,
        size_t xblk_stride,
        const float * const * xd_ptrs,
        const float * const * x35_ptrs,
        int64_t nb_w,
        float * const * out_ptrs) {
    static_assert(NB >= 1 && NB <= 8, "NB");
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }

    for (int64_t b = 0; b < nb_w; ++b) {
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
            __m256i acc16[NB];
            for (int t = 0; t < NB; ++t) { acc16[t] = _mm256_setzero_si256(); }

            const int8_t * x0 = FROM_X4 ? (x_ptrs[0] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
            const int8_t * x1 = (FROM_X4 && NB > 4) ? (x_ptrs[1] + static_cast<size_t>(ib) * xblk_stride) : nullptr;

#if defined(__clang__)
            if constexpr (NB >= 3) {
#pragma clang loop unroll(disable)
                for (int g = h * 2; g < h * 2 + 2; ++g) {
                    const uint8_t * lo_g = b_ptr[b].lo2 + g * 32;
                    const uint8_t * hi_g = b_ptr[b].hi1 + g * 16;
                    const int s_base = (g - h * 2) * 4;
                    __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lo_g));
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const __m256i lo = _mm256_and_si256(p2, _mm256_load_si256(reinterpret_cast<const __m256i *>(kLhMask03)));
                        if (k4 < 3) { p2 = _mm256_srli_epi16(p2, 2); }
                        const __m256i w  = _mm256_or_si256(lo, decode_hi1_lh_avx2(hi_g + k4 * 4, bitmask));
                        const int s = s_base + k4;
#pragma clang loop unroll(full)
                        for (int t = 0; t < NB; ++t) {
                            const int8_t * xp = FROM_X4
                                ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                                : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                            const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                            acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                        }
                    }
                }
            } else
#endif
            {
                for (int g = h * 2; g < h * 2 + 2; ++g) {
                    const uint8_t * lo_g = b_ptr[b].lo2 + g * 32;
                    const uint8_t * hi_g = b_ptr[b].hi1 + g * 16;
                    const int s_base = (g - h * 2) * 4;
                    __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lo_g));
                    const __m256i m3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kLhMask03));
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const __m256i lo = _mm256_and_si256(p2, m3);
                        if (k4 < 3) { p2 = _mm256_srli_epi16(p2, 2); }
                        const __m256i w  = _mm256_or_si256(lo, decode_hi1_lh_avx2(hi_g + k4 * 4, bitmask));
                        const int s = s_base + k4;
                        for (int t = 0; t < NB; ++t) {
                            const int8_t * xp = FROM_X4
                                ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                                : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                            const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                            acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                        }
                    }
                }
            }
            const __m256  wd    = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[b].d)));
            const __m256i one16 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kOne16));
            for (int t = 0; t < NB; ++t) {
                const __m256i dot = _mm256_madd_epi16(acc16[t], one16);
                const __m256  fv  = _mm256_sub_ps(_mm256_cvtepi32_ps(dot), _mm256_broadcast_ss(x35_ptrs[t] + ib));
                const __m256  sc  = _mm256_mul_ps(wd, _mm256_broadcast_ss(xd_ptrs[t] + ib));
                _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
            }
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
        }
    }
    for (int t = 0; t < NB; ++t) {
        _mm256_storeu_ps(out_ptrs[t], _mm256_load_ps(accf[t]));
    }
}

// Decoded L1-panel MAC micro-kernel for pure AVX2 (ZERO decode, ZERO vpshufb, ZERO inner spills!)
// w_panel holds b_cnt * 16 decoded 32-byte vectors (u8 q in {0..7}); wd_panel holds b_cnt * 8 FP32 scales.
template <int NB, bool FROM_X4>
__attribute__((noinline, target("avx2,fma,f16c")))
static void panel_mac_avx2(
        const uint8_t * GGML_RESTRICT w_panel,
        const float   * GGML_RESTRICT wd_panel,
        int64_t b0, int64_t b_cnt,
        const int8_t * const * x_ptrs,
        size_t xblk_stride,
        const float * const * xd_ptrs,
        const float * const * x35_ptrs,
        float * const * out_ptrs) {
    static_assert(NB >= 1 && NB <= 8, "NB");
    alignas(32) float accf[NB][8];
    if (b0 == 0) {
        for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }
    } else {
        for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_loadu_ps(out_ptrs[t])); }
    }

    for (int64_t bi = 0; bi < b_cnt; ++bi) {
        const int64_t b = b0 + bi;
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
            __m256i acc16[NB];
            for (int t = 0; t < NB; ++t) { acc16[t] = _mm256_setzero_si256(); }
            const uint8_t * wp = w_panel + (bi * 16 + h * 8) * 32;
            const int8_t * x0 = FROM_X4 ? (x_ptrs[0] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
            const int8_t * x1 = (FROM_X4 && NB > 4) ? (x_ptrs[1] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
#if defined(__clang__)
            if constexpr (NB >= 4) {
#pragma clang loop unroll(disable)
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp + s * 32));
#pragma clang loop unroll(full)
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                    }
                }
            } else
#endif
            {
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp + s * 32));
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        acc16[t] = _mm256_add_epi16(acc16[t], _mm256_maddubs_epi16(w, xv));
                    }
                }
            }
            const __m256  wd    = _mm256_load_ps(wd_panel + bi * 8);
            const __m256i one16 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kOne16));
            for (int t = 0; t < NB; ++t) {
                const __m256i dot = _mm256_madd_epi16(acc16[t], one16);
                const __m256  fv  = _mm256_sub_ps(_mm256_cvtepi32_ps(dot), _mm256_broadcast_ss(x35_ptrs[t] + ib));
                const __m256  sc  = _mm256_mul_ps(wd, _mm256_broadcast_ss(xd_ptrs[t] + ib));
                _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
            }
            if constexpr (NB >= 4) { KQ3S_PIN_ACCF_MEM(accf); }
        }
    }
    for (int t = 0; t < NB; ++t) {
        _mm256_storeu_ps(out_ptrs[t], _mm256_load_ps(accf[t]));
    }
}

template <typename BlockBP>
__attribute__((noinline, target("avx2,fma,f16c")))
static void decode_panel_bp_avx2(const BlockBP * GGML_RESTRICT b_ptr, int64_t b_cnt,
                                 uint8_t * GGML_RESTRICT w_panel, float * GGML_RESTRICT wd_panel) {
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));
    for (int64_t bi = 0; bi < b_cnt; ++bi) {
        _mm256_store_ps(wd_panel + bi * 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[bi].d))));
        for (int s = 0; s < 16; ++s) {
            const __m256i w = decode_step_bp_avx2(b_ptr[bi].qs + s * 12, bitmask);
            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel + (bi * 16 + s) * 32), w);
        }
    }
}

template <typename BlockLH>
__attribute__((noinline, target("avx2,fma,f16c")))
static void decode_panel_lh_avx2(const BlockLH * GGML_RESTRICT b_ptr, int64_t b_cnt,
                                 uint8_t * GGML_RESTRICT w_panel, float * GGML_RESTRICT wd_panel) {
    const __m256i mask_03 = _mm256_load_si256(reinterpret_cast<const __m256i *>(kLhMask03));
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));
    for (int64_t bi = 0; bi < b_cnt; ++bi) {
        _mm256_store_ps(wd_panel + bi * 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[bi].d))));
        for (int g = 0; g < 4; ++g) {
            const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b_ptr[bi].lo2 + g * 32));
            const uint8_t * hi_g = b_ptr[bi].hi1 + g * 16;
            for (int k4 = 0; k4 < 4; ++k4) {
                const __m256i lo = _mm256_and_si256(k4 == 0 ? p2 : _mm256_srli_epi16(p2, k4 * 2), mask_03);
                const __m256i w  = _mm256_or_si256(lo, decode_hi1_lh_avx2(hi_g + k4 * 4, bitmask));
                _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel + (bi * 16 + g * 4 + k4) * 32), w);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GFNI + VEX AVX-VNNI (Raptor Lake) — 3-uop decode, 0 EVEX, 0 inner spills
// ---------------------------------------------------------------------------------------------
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 12)
#define KETTLE_KQ3S_HAS_GFNI_VNNI 1
#else
#define KETTLE_KQ3S_HAS_GFNI_VNNI 0
#endif

#if KETTLE_KQ3S_HAS_GFNI_VNNI
#define KETTLE_KQ3S_GFNI_TGT "avx2,fma,f16c,avxvnni,gfni"

// Shuffle control placing [plane2, plane1, plane0] into GFNI matrix rows [5, 6, 7] (output bits [2, 1, 0]).
// Kept as a 32-byte-aligned memory constant so vpshufb consumes it as a memory operand (saves 1 YMM!).
alignas(32) constexpr int8_t kKq3sR8Ctl[32] = {
    -1,-1,-1,-1,-1,  8, 4, 0,   -1,-1,-1,-1,-1,  9, 5, 1,
    -1,-1,-1,-1,-1, 10, 6, 2,   -1,-1,-1,-1,-1, 11, 7, 3
};

// 3 vector uops / 32 weights: vbroadcasti128 (load) + vpshufb (p15, mem ctl) + vgf2p8affineqb (p01).
// Emits u8 q in {0, 1, 2, 3, 4, 5, 6, 7} directly (true level = q - 3.5f).
__attribute__((always_inline, target(KETTLE_KQ3S_GFNI_TGT)))
static inline __m256i decode_step_bp_gfni(const uint8_t * step12, __m256i bitsel) {
    const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(step12)));
    const __m256i mat = _mm256_shuffle_epi8(raw, _mm256_load_si256(reinterpret_cast<const __m256i *>(kKq3sR8Ctl)));
    return _mm256_gf2p8affine_epi64_epi8(bitsel, mat, 0x00);
}

// Register-resident decode-once tile for NB in {1..8} on Raptor Cove (VEX AVX-VNNI + GFNI, 16 YMMs):
//   NB=1: 8 phases (8 acc)   | NB=2: 4 phases (8 acc)   | NB=3: 2 phases (6 acc)
//   NB=4: 2 phases (8 acc)   | NB=5..8: 1 phase (5..8 acc; max 11 YMMs live in inner loop -> 0 spills!)
template <int NB, bool FROM_X4, typename BlockBP>
__attribute__((noinline, target(KETTLE_KQ3S_GFNI_TGT)))
static void tile_bp_gfni(
        const BlockBP * GGML_RESTRICT b_ptr,
        const int8_t * const * x_ptrs,
        size_t xblk_stride,
        const float * const * xd_ptrs,
        const float * const * x35_ptrs,
        int64_t nb_w,
        float * const * out_ptrs) {
    static_assert(NB >= 1 && NB <= 8, "NB");
    constexpr int PH = (NB == 1) ? 8 : (NB == 2) ? 4 : (NB <= 4) ? 2 : 1;
    constexpr int NA = NB * PH;
    const __m256i bitsel = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }

    for (int64_t b = 0; b < nb_w; ++b) {
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            if constexpr (NB >= 3) { KQ3S_PIN_ACCF_MEM(accf); }
            __m256i a[NA];
            for (int i = 0; i < NA; ++i) { a[i] = _mm256_setzero_si256(); }

            const uint8_t * qs_h = b_ptr[b].qs + h * 8 * 12;
            const int8_t * x0 = FROM_X4 ? (x_ptrs[0] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
            const int8_t * x1 = (FROM_X4 && NB > 4) ? (x_ptrs[1] + static_cast<size_t>(ib) * xblk_stride) : nullptr;

            if constexpr (PH == 1) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = decode_step_bp_gfni(qs_h + s * 12, bitsel);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[t] = _mm256_dpbusd_avx_epi32(a[t], w, xv);
                    }
                }
            } else if constexpr (PH == 2) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (int s = 0; s < 8; s += 2) {
                    const __m256i w0 = decode_step_bp_gfni(qs_h + (s + 0) * 12, bitsel);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + (s + 0) * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + (s + 0) * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[t] = _mm256_dpbusd_avx_epi32(a[t], w0, xv);
                    }
                    const __m256i w1 = decode_step_bp_gfni(qs_h + (s + 1) * 12, bitsel);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + (s + 1) * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + (s + 1) * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[NB + t] = _mm256_dpbusd_avx_epi32(a[NB + t], w1, xv);
                    }
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = decode_step_bp_gfni(qs_h + s * 12, bitsel);
                    const int ph = s & (PH - 1);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[ph * NB + t] = _mm256_dpbusd_avx_epi32(a[ph * NB + t], w, xv);
                    }
                }
            }

            const __m256 wd = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[b].d)));
            for (int t = 0; t < NB; ++t) {
                __m256i dot = a[t];
                if constexpr (PH == 2) {
                    dot = _mm256_add_epi32(a[t], a[NB + t]);
                } else if constexpr (PH == 4) {
                    dot = _mm256_add_epi32(_mm256_add_epi32(a[t], a[NB + t]),
                                           _mm256_add_epi32(a[2 * NB + t], a[3 * NB + t]));
                } else if constexpr (PH == 8) {
                    dot = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(a[0], a[1]), _mm256_add_epi32(a[2], a[3])),
                        _mm256_add_epi32(_mm256_add_epi32(a[4], a[5]), _mm256_add_epi32(a[6], a[7])));
                }
                const __m256 fv = _mm256_sub_ps(_mm256_cvtepi32_ps(dot), _mm256_broadcast_ss(x35_ptrs[t] + ib));
                const __m256 sc = _mm256_mul_ps(wd, _mm256_broadcast_ss(xd_ptrs[t] + ib));
                _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
            }
            if constexpr (NB >= 3) { KQ3S_PIN_ACCF_MEM(accf); }
        }
    }
    for (int t = 0; t < NB; ++t) {
        _mm256_storeu_ps(out_ptrs[t], _mm256_load_ps(accf[t]));
    }
}

// Decoded L1-panel decode + MAC for GFNI + VEX AVX-VNNI (B > 8 prefill & large MoE groups)
template <typename BlockBP>
__attribute__((noinline, target(KETTLE_KQ3S_GFNI_TGT)))
static void decode_panel_bp_gfni(const BlockBP * GGML_RESTRICT b_ptr, int64_t b_cnt,
                                 uint8_t * GGML_RESTRICT w_panel, float * GGML_RESTRICT wd_panel) {
    const __m256i bitsel = _mm256_set1_epi64x(static_cast<int64_t>(kPanelBitSel));
    for (int64_t bi = 0; bi < b_cnt; ++bi) {
        _mm256_store_ps(wd_panel + bi * 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[bi].d))));
        for (int s = 0; s < 16; ++s) {
            const __m256i w = decode_step_bp_gfni(b_ptr[bi].qs + s * 12, bitsel);
            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel + (bi * 16 + s) * 32), w);
        }
    }
}

template <int NB, bool FROM_X4>
__attribute__((noinline, target(KETTLE_KQ3S_GFNI_TGT)))
static void panel_mac_vnni(
        const uint8_t * GGML_RESTRICT w_panel,
        const float   * GGML_RESTRICT wd_panel,
        int64_t b0, int64_t b_cnt,
        const int8_t * const * x_ptrs,
        size_t xblk_stride,
        const float * const * xd_ptrs,
        const float * const * x35_ptrs,
        float * const * out_ptrs) {
    static_assert(NB >= 1 && NB <= 8, "NB");
    constexpr int PH = (NB == 1) ? 8 : (NB == 2) ? 4 : (NB <= 4) ? 2 : 1;
    constexpr int NA = NB * PH;

    alignas(32) float accf[NB][8];
    if (b0 == 0) {
        for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_setzero_ps()); }
    } else {
        for (int t = 0; t < NB; ++t) { _mm256_store_ps(accf[t], _mm256_loadu_ps(out_ptrs[t])); }
    }

    for (int64_t bi = 0; bi < b_cnt; ++bi) {
        const int64_t b = b0 + bi;
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            if constexpr (NB >= 3) { KQ3S_PIN_ACCF_MEM(accf); }
            __m256i a[NA];
            for (int i = 0; i < NA; ++i) { a[i] = _mm256_setzero_si256(); }

            const uint8_t * wp = w_panel + (bi * 16 + h * 8) * 32;
            const int8_t * x0 = FROM_X4 ? (x_ptrs[0] + static_cast<size_t>(ib) * xblk_stride) : nullptr;
            const int8_t * x1 = (FROM_X4 && NB > 4) ? (x_ptrs[1] + static_cast<size_t>(ib) * xblk_stride) : nullptr;

            if constexpr (PH == 1) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp + s * 32));
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[t] = _mm256_dpbusd_avx_epi32(a[t], w, xv);
                    }
                }
            } else {
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                for (int s = 0; s < 8; ++s) {
                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(wp + s * 32));
                    const int ph = s & (PH - 1);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                    for (int t = 0; t < NB; ++t) {
                        const int8_t * xp = FROM_X4
                            ? ((t < 4 ? x0 : x1) + s * 16 + (t & 3) * 4)
                            : (x_ptrs[t] + static_cast<size_t>(ib) * xblk_stride + s * 4);
                        const __m256i xv = _mm256_set1_epi32(static_cast<int32_t>(kq3s_load4(xp)));
                        a[ph * NB + t] = _mm256_dpbusd_avx_epi32(a[ph * NB + t], w, xv);
                    }
                }
            }
            const __m256 wd = _mm256_load_ps(wd_panel + bi * 8);
            for (int t = 0; t < NB; ++t) {
                __m256i dot = a[t];
                if constexpr (PH == 2) {
                    dot = _mm256_add_epi32(a[t], a[NB + t]);
                } else if constexpr (PH == 4) {
                    dot = _mm256_add_epi32(_mm256_add_epi32(a[t], a[NB + t]),
                                           _mm256_add_epi32(a[2 * NB + t], a[3 * NB + t]));
                } else if constexpr (PH == 8) {
                    dot = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(a[0], a[1]), _mm256_add_epi32(a[2], a[3])),
                        _mm256_add_epi32(_mm256_add_epi32(a[4], a[5]), _mm256_add_epi32(a[6], a[7])));
                }
                const __m256 fv = _mm256_sub_ps(_mm256_cvtepi32_ps(dot), _mm256_broadcast_ss(x35_ptrs[t] + ib));
                const __m256 sc = _mm256_mul_ps(wd, _mm256_broadcast_ss(xd_ptrs[t] + ib));
                _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
            }
            if constexpr (NB >= 3) { KQ3S_PIN_ACCF_MEM(accf); }
        }
    }
    for (int t = 0; t < NB; ++t) {
        _mm256_storeu_ps(out_ptrs[t], _mm256_load_ps(accf[t]));
    }
}

// Gracemont E-core native 128-bit XMM B=1 tile (0 YMM cracking on Atom cores)
template <typename BlockBP>
__attribute__((noinline, target(KETTLE_KQ3S_GFNI_TGT)))
static void tile1_bp_ecore_xmm(
        const BlockBP * GGML_RESTRICT b_ptr,
        const int8_t * GGML_RESTRICT x_base,
        size_t xblk_stride,
        const float * GGML_RESTRICT xd,
        const float * GGML_RESTRICT x35,
        int64_t nb_w,
        float * GGML_RESTRICT out) {
    const __m128i bitsel = _mm_set1_epi64x(static_cast<int64_t>(kPanelBitSel));
    const __m128i ctl_lo = _mm_load_si128(reinterpret_cast<const __m128i *>(kKq3sR8Ctl +  0));
    const __m128i ctl_hi = _mm_load_si128(reinterpret_cast<const __m128i *>(kKq3sR8Ctl + 16));
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (int64_t b = 0; b < nb_w; ++b) {
        const __m256 wd = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b_ptr[b].d)));
        const __m128 wd0 = _mm256_castps256_ps128(wd);
        const __m128 wd1 = _mm256_extractf128_ps(wd, 1);
        for (int h = 0; h < 2; ++h) {
            const int64_t ib = b * 2 + h;
            __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
            __m128i b0 = _mm_setzero_si128(), b1 = _mm_setzero_si128();
            const uint8_t * qs_h = b_ptr[b].qs + h * 8 * 12;
            const int8_t  * xb   = x_base + static_cast<size_t>(ib) * xblk_stride;
            for (int s = 0; s < 8; s += 2) {
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs_h + (s + 0) * 12));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs_h + (s + 1) * 12));
                const __m128i xv0 = _mm_set1_epi32(static_cast<int32_t>(kq3s_load4(xb + (s + 0) * 4)));
                const __m128i xv1 = _mm_set1_epi32(static_cast<int32_t>(kq3s_load4(xb + (s + 1) * 4)));
                a0 = _mm_dpbusd_avx_epi32(a0, _mm_gf2p8affine_epi64_epi8(bitsel, _mm_shuffle_epi8(r0, ctl_lo), 0), xv0);
                a1 = _mm_dpbusd_avx_epi32(a1, _mm_gf2p8affine_epi64_epi8(bitsel, _mm_shuffle_epi8(r0, ctl_hi), 0), xv0);
                b0 = _mm_dpbusd_avx_epi32(b0, _mm_gf2p8affine_epi64_epi8(bitsel, _mm_shuffle_epi8(r1, ctl_lo), 0), xv1);
                b1 = _mm_dpbusd_avx_epi32(b1, _mm_gf2p8affine_epi64_epi8(bitsel, _mm_shuffle_epi8(r1, ctl_hi), 0), xv1);
            }
            const __m128 vxd  = _mm_set1_ps(xd[ib]);
            const __m128 vx35 = _mm_set1_ps(x35[ib]);
            acc0 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(_mm_add_epi32(a0, b0)), vx35), _mm_mul_ps(wd0, vxd), acc0);
            acc1 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(_mm_add_epi32(a1, b1)), vx35), _mm_mul_ps(wd1, vxd), acc1);
        }
    }
    _mm_storeu_ps(out + 0, acc0);
    _mm_storeu_ps(out + 4, acc1);
}
#endif // KETTLE_KQ3S_HAS_GFNI_VNNI

// ---------------------------------------------------------------------------------------------
// Dispatch tables for NB = 1..8 (both direct tile and L1-panel MAC)
// ---------------------------------------------------------------------------------------------
template <typename BlockT>
using TileFn = void (*)(const BlockT *, const int8_t * const *, size_t, const float * const *, const float * const *, int64_t, float * const *);

using PanelMacFn = void (*)(const uint8_t *, const float *, int64_t, int64_t, const int8_t * const *, size_t, const float * const *, const float * const *, float * const *);

template <bool FROM_X4, typename BlockBP>
static inline TileFn<BlockBP> pick_tile_bp(int nb, bool use_gfni, bool use_avx2) {
#define KQ3S_ROW(FN) { FN<1,FROM_X4,BlockBP>, FN<2,FROM_X4,BlockBP>, FN<3,FROM_X4,BlockBP>, FN<4,FROM_X4,BlockBP>, \
                       FN<5,FROM_X4,BlockBP>, FN<6,FROM_X4,BlockBP>, FN<7,FROM_X4,BlockBP>, FN<8,FROM_X4,BlockBP> }
#if KETTLE_KQ3S_HAS_GFNI_VNNI
    static const TileFn<BlockBP> gfni_tbl[8] = KQ3S_ROW(tile_bp_gfni);
    if (use_gfni) { return gfni_tbl[nb - 1]; }
#else
    (void) use_gfni;
#endif
    static const TileFn<BlockBP> avx2_tbl[8] = KQ3S_ROW(tile_bp_avx2);
    if (use_avx2) { return avx2_tbl[nb - 1]; }
#undef KQ3S_ROW
    return nullptr;
}

template <bool FROM_X4, typename BlockLH>
static inline TileFn<BlockLH> pick_tile_lh_avx2(int nb) {
#define KQ3S_ROW(FN) { FN<1,FROM_X4,BlockLH>, FN<2,FROM_X4,BlockLH>, FN<3,FROM_X4,BlockLH>, FN<4,FROM_X4,BlockLH>, \
                       FN<5,FROM_X4,BlockLH>, FN<6,FROM_X4,BlockLH>, FN<7,FROM_X4,BlockLH>, FN<8,FROM_X4,BlockLH> }
    static const TileFn<BlockLH> tbl[8] = KQ3S_ROW(tile_lh_avx2);
#undef KQ3S_ROW
    return tbl[nb - 1];
}

template <bool FROM_X4>
static inline PanelMacFn pick_panel_mac(int nb, bool use_gfni) {
#define KQ3S_PROW(FN) { FN<1,FROM_X4>, FN<2,FROM_X4>, FN<3,FROM_X4>, FN<4,FROM_X4>, \
                        FN<5,FROM_X4>, FN<6,FROM_X4>, FN<7,FROM_X4>, FN<8,FROM_X4> }
#if KETTLE_KQ3S_HAS_GFNI_VNNI
    static const PanelMacFn vnni_tbl[8] = KQ3S_PROW(panel_mac_vnni);
    if (use_gfni) { return vnni_tbl[nb - 1]; }
#else
    (void) use_gfni;
#endif
    static const PanelMacFn avx2_tbl[8] = KQ3S_PROW(panel_mac_avx2);
#undef KQ3S_PROW
    return avx2_tbl[nb - 1];
}

// ---------------------------------------------------------------------------------------------
// High-Level Drivers:
//   1. run_kq3s_bp_gemm_x4:   MUL_MAT (B >= 1, block_q8_1x4 activations, nc % 8 == 0)
//   2. run_kq3s_bp_gemv_nb:   MUL_MAT_ID & B=1 GEMV (direct block_q8_1*[] pointers, ANY nb >= 0!)
//   3. run_kq3s_lh_gemm_x4 / run_kq3s_lh_gemv_nb: Comet Lake pure-AVX2 R8K4-LH twin
// ---------------------------------------------------------------------------------------------
template <typename BlockBP, typename BlockQ8x4, typename Fp16Fn, typename GateFn>
static void run_kq3s_bp_gemm_x4(
        int n, float * GGML_RESTRICT s, size_t bs,
        const BlockBP * GGML_RESTRICT b_start,
        const BlockQ8x4 * GGML_RESTRICT a_start,
        int nr, int nc,
        bool use_gfni, bool use_avx2, bool split_b8,
        Fp16Fn fp16_to_fp32, GateFn gate_poll) {
    if (nr <= 0 || nc <= 0) { return; }
    assert(n % 64 == 0 && nc % 8 == 0);
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t n8   = nc / 8;

    // Precompute xd[nr][nb_a] and x35[nr][nb_a] ONCE for all rows in this call
    std::vector<float> xd_buf(static_cast<size_t>(nr) * static_cast<size_t>(nb_a));
    std::vector<float> x35_buf(static_cast<size_t>(nr) * static_cast<size_t>(nb_a));
    for (int y = 0; y < nr; ++y) {
        const BlockQ8x4 * ag = a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a);
        const int r4 = y & 3;
        float * xd_row  = xd_buf.data()  + static_cast<size_t>(y) * static_cast<size_t>(nb_a);
        float * x35_row = x35_buf.data() + static_cast<size_t>(y) * static_cast<size_t>(nb_a);
        for (int64_t ib = 0; ib < nb_a; ++ib) {
            xd_row[ib]  = fp16_to_fp32(ag[ib].d[r4]);
            x35_row[ib] = 3.5f * static_cast<float>(ag[ib].sum[r4]);
        }
    }

    // Regime A: B = 1..8 -> Register-resident decode-once (1 weight read, 1 decode, 0 scratchpad)
    if (nr <= 8) {
        const bool do_split = split_b8 && (nr > 4);
        const int8_t * x_ptrs[2] = { a_start->qs, nr > 4 ? (a_start + nb_a)->qs : nullptr };
        const float * xd_ptrs[8];
        const float * x35_ptrs[8];
        for (int t = 0; t < nr; ++t) {
            xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
            x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        }

        if (use_gfni || use_avx2) {
            const auto fn_lo = pick_tile_bp<true, BlockBP>(do_split ? 4 : nr, use_gfni, use_avx2);
            const auto fn_hi = do_split ? pick_tile_bp<true, BlockBP>(nr - 4, use_gfni, use_avx2) : nullptr;
            const int8_t * x_hi[2] = { x_ptrs[1], nullptr };
            for (int64_t x = 0; x < n8; ++x) {
                gate_poll();
                const BlockBP * strip = b_start + x * nb_w;
                float * out_ptrs[8];
                for (int t = 0; t < nr; ++t) { out_ptrs[t] = s + static_cast<size_t>(t) * bs + x * 8; }
                fn_lo(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs);
                if (do_split) {
                    fn_hi(strip, x_hi, sizeof(BlockQ8x4), xd_ptrs + 4, x35_ptrs + 4, nb_w, out_ptrs + 4);
                }
            }
        } else {
            for (int64_t x = 0; x < n8; ++x) {
                gate_poll();
                const BlockBP * strip = b_start + x * nb_w;
                float * out_ptrs[8];
                for (int t = 0; t < nr; ++t) { out_ptrs[t] = s + static_cast<size_t>(t) * bs + x * 8; }
                switch (nr) {
                    case 1: tile_bp_scalar<1, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 2: tile_bp_scalar<2, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 3: tile_bp_scalar<3, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 4: tile_bp_scalar<4, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 5: tile_bp_scalar<5, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 6: tile_bp_scalar<6, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 7: tile_bp_scalar<7, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 8: tile_bp_scalar<8, true>(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                }
            }
        }
        return;
    }

    // Regime B: B > 8 (Prefill) -> Decode-once L1 panel (KB = 8 blocks = 512 K = 4 KiB u8 buffer)
    // Every weight block is read ONCE from DRAM/L3 and decoded ONCE across ALL nr tokens!
    if (use_gfni || use_avx2) {
        alignas(64) uint8_t w_panel[kKq3sPanelKB * 16 * 32];
        alignas(64) float   wd_panel[kKq3sPanelKB * 8];
        const auto mac8 = pick_panel_mac<true>(8, use_gfni);
        const int  rem  = nr % 8;
        const auto macR = rem ? pick_panel_mac<true>(rem, use_gfni) : nullptr;
        for (int64_t x = 0; x < n8; ++x) {
            gate_poll();
            const BlockBP * strip = b_start + x * nb_w;
            for (int64_t b0 = 0; b0 < nb_w; b0 += kKq3sPanelKB) {
                const int64_t b_cnt = std::min<int64_t>(kKq3sPanelKB, nb_w - b0);
#if KETTLE_KQ3S_HAS_GFNI_VNNI
                if (use_gfni) { decode_panel_bp_gfni(strip + b0, b_cnt, w_panel, wd_panel); }
                else
#endif
                { decode_panel_bp_avx2(strip + b0, b_cnt, w_panel, wd_panel); }

                int y = 0;
                for (; y + 8 <= nr; y += 8) {
                    const int8_t * x_ptrs[2] = {
                        (a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a))->qs,
                        (a_start + static_cast<size_t>(y / 4 + 1) * static_cast<size_t>(nb_a))->qs
                    };
                    const float * xd_ptrs[8];
                    const float * x35_ptrs[8];
                    float * out_ptrs[8];
                    for (int t = 0; t < 8; ++t) {
                        xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        out_ptrs[t] = s + static_cast<size_t>(y + t) * bs + x * 8;
                    }
                    mac8(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, out_ptrs);
                }
                if (rem > 0) {
                    const int8_t * x_ptrs[2] = {
                        (a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a))->qs,
                        rem > 4 ? (a_start + static_cast<size_t>(y / 4 + 1) * static_cast<size_t>(nb_a))->qs : nullptr
                    };
                    const float * xd_ptrs[8];
                    const float * x35_ptrs[8];
                    float * out_ptrs[8];
                    for (int t = 0; t < rem; ++t) {
                        xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        out_ptrs[t] = s + static_cast<size_t>(y + t) * bs + x * 8;
                    }
                    macR(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, out_ptrs);
                }
            }
        }
    } else {
        for (int y = 0; y < nr; y += 8) {
            const int nb = std::min(8, nr - y);
            const int8_t * x_ptrs[2] = {
                (a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a))->qs,
                nb > 4 ? (a_start + static_cast<size_t>(y / 4 + 1) * static_cast<size_t>(nb_a))->qs : nullptr
            };
            const float * xd_ptrs[8];
            const float * x35_ptrs[8];
            for (int t = 0; t < nb; ++t) {
                xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
            }
            for (int64_t x = 0; x < n8; ++x) {
                float * out_ptrs[8];
                for (int t = 0; t < nb; ++t) { out_ptrs[t] = s + static_cast<size_t>(y + t) * bs + x * 8; }
                switch (nb) {
                    case 1: tile_bp_scalar<1, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 2: tile_bp_scalar<2, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 3: tile_bp_scalar<3, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 4: tile_bp_scalar<4, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 5: tile_bp_scalar<5, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 6: tile_bp_scalar<6, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 7: tile_bp_scalar<7, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 8: tile_bp_scalar<8, true>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                }
            }
        }
    }
}

// Direct pointer-list driver for MUL_MAT_ID (ANY routed group size nb >= 0, ZERO repack, ZERO barrier) and B=1 GEMV.
template <typename BlockBP, typename BlockQ8, typename Fp16Fn, typename SumFn, typename GetDFn, typename GateFn>
static void run_kq3s_bp_gemv_nb(
        int n, float * const * s_ptrs,
        const BlockBP * GGML_RESTRICT b_start,
        const BlockQ8 * const * a_ptrs,
        int nb, int nc,
        bool use_gfni, bool use_avx2, bool on_ecore, bool split_b8,
        Fp16Fn fp16_to_fp32, SumFn sum32_fn, GetDFn get_d_fn, GateFn gate_poll) {
    // Group size 0: strictly skip expert without dereferencing b_start, a_ptrs, or s_ptrs!
    if (nb <= 0 || nc <= 0) { return; }
    assert(n % 64 == 0 && nc % 8 == 0);
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t n8   = nc / 8;

    // Stack-fast aux for small nb <= 8 & nb_a <= 1024; heap fallback for larger prefill groups
    alignas(64) float stack_xd[8 * kKq3sAuxMaxBlk];
    alignas(64) float stack_x35[8 * kKq3sAuxMaxBlk];
    std::vector<float> heap_xd, heap_x35;
    float * xd_all  = stack_xd;
    float * x35_all = stack_x35;
    if (nb > 8 || nb_a > kKq3sAuxMaxBlk) {
        heap_xd.resize(static_cast<size_t>(nb) * static_cast<size_t>(nb_a));
        heap_x35.resize(static_cast<size_t>(nb) * static_cast<size_t>(nb_a));
        xd_all  = heap_xd.data();
        x35_all = heap_x35.data();
    }
    for (int t = 0; t < nb; ++t) {
        float * xd_row  = xd_all  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        float * x35_row = x35_all + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        for (int64_t ib = 0; ib < nb_a; ++ib) {
            xd_row[ib]  = fp16_to_fp32(get_d_fn(a_ptrs[t][ib]));
            x35_row[ib] = 3.5f * static_cast<float>(sum32_fn(a_ptrs[t][ib].qs));
        }
    }

    if (nb <= 8) {
        const bool do_split = split_b8 && (nb > 4);
        const int8_t * x_ptrs[8];
        const float  * xd_ptrs[8];
        const float  * x35_ptrs[8];
        for (int t = 0; t < nb; ++t) {
            x_ptrs[t]   = a_ptrs[t]->qs;
            xd_ptrs[t]  = xd_all  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
            x35_ptrs[t] = x35_all + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        }

#if KETTLE_KQ3S_HAS_GFNI_VNNI
        if (nb == 1 && use_gfni && on_ecore) {
            for (int64_t x = 0; x < n8; ++x) {
                gate_poll();
                tile1_bp_ecore_xmm(b_start + x * nb_w, x_ptrs[0], sizeof(BlockQ8), xd_ptrs[0], x35_ptrs[0], nb_w, s_ptrs[0] + x * 8);
            }
            return;
        }
#else
        (void) on_ecore;
#endif
        if (use_gfni || use_avx2) {
            const auto fn_lo = pick_tile_bp<false, BlockBP>(do_split ? 4 : nb, use_gfni, use_avx2);
            const auto fn_hi = do_split ? pick_tile_bp<false, BlockBP>(nb - 4, use_gfni, use_avx2) : nullptr;
            for (int64_t x = 0; x < n8; ++x) {
                gate_poll();
                const BlockBP * strip = b_start + x * nb_w;
                float * out_ptrs[8];
                for (int t = 0; t < nb; ++t) { out_ptrs[t] = s_ptrs[t] + x * 8; }
                fn_lo(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs);
                if (do_split) {
                    fn_hi(strip, x_ptrs + 4, sizeof(BlockQ8), xd_ptrs + 4, x35_ptrs + 4, nb_w, out_ptrs + 4);
                }
            }
        } else {
            for (int64_t x = 0; x < n8; ++x) {
                gate_poll();
                const BlockBP * strip = b_start + x * nb_w;
                float * out_ptrs[8];
                for (int t = 0; t < nb; ++t) { out_ptrs[t] = s_ptrs[t] + x * 8; }
                switch (nb) {
                    case 1: tile_bp_scalar<1, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 2: tile_bp_scalar<2, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 3: tile_bp_scalar<3, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 4: tile_bp_scalar<4, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 5: tile_bp_scalar<5, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 6: tile_bp_scalar<6, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 7: tile_bp_scalar<7, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 8: tile_bp_scalar<8, false>(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                }
            }
        }
        return;
    }

    // Large routed MoE group (nb > 8, e.g. prefill): decode-once L1 panel directly over a_ptrs[0..nb-1]!
    if (use_gfni || use_avx2) {
        alignas(64) uint8_t w_panel[kKq3sPanelKB * 16 * 32];
        alignas(64) float   wd_panel[kKq3sPanelKB * 8];
        const auto mac8 = pick_panel_mac<false>(8, use_gfni);
        const int  rem  = nb % 8;
        const auto macR = rem ? pick_panel_mac<false>(rem, use_gfni) : nullptr;
        for (int64_t x = 0; x < n8; ++x) {
            gate_poll();
            const BlockBP * strip = b_start + x * nb_w;
            for (int64_t b0 = 0; b0 < nb_w; b0 += kKq3sPanelKB) {
                const int64_t b_cnt = std::min<int64_t>(kKq3sPanelKB, nb_w - b0);
#if KETTLE_KQ3S_HAS_GFNI_VNNI
                if (use_gfni) { decode_panel_bp_gfni(strip + b0, b_cnt, w_panel, wd_panel); }
                else
#endif
                { decode_panel_bp_avx2(strip + b0, b_cnt, w_panel, wd_panel); }

                int y = 0;
                for (; y + 8 <= nb; y += 8) {
                    const int8_t * x_ptrs[8];
                    const float  * xd_ptrs[8];
                    const float  * x35_ptrs[8];
                    float        * out_ptrs[8];
                    for (int t = 0; t < 8; ++t) {
                        x_ptrs[t]   = a_ptrs[y + t]->qs;
                        xd_ptrs[t]  = xd_all  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        x35_ptrs[t] = x35_all + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        out_ptrs[t] = s_ptrs[y + t] + x * 8;
                    }
                    mac8(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, out_ptrs);
                }
                if (rem > 0) {
                    const int8_t * x_ptrs[8];
                    const float  * xd_ptrs[8];
                    const float  * x35_ptrs[8];
                    float        * out_ptrs[8];
                    for (int t = 0; t < rem; ++t) {
                        x_ptrs[t]   = a_ptrs[y + t]->qs;
                        xd_ptrs[t]  = xd_all  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        x35_ptrs[t] = x35_all + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                        out_ptrs[t] = s_ptrs[y + t] + x * 8;
                    }
                    macR(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, out_ptrs);
                }
            }
        }
    } else {
        for (int y = 0; y < nb; y += 8) {
            const int cur = std::min(8, nb - y);
            const int8_t * x_ptrs[8];
            const float  * xd_ptrs[8];
            const float  * x35_ptrs[8];
            for (int t = 0; t < cur; ++t) {
                x_ptrs[t]   = a_ptrs[y + t]->qs;
                xd_ptrs[t]  = xd_all  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                x35_ptrs[t] = x35_all + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
            }
            for (int64_t x = 0; x < n8; ++x) {
                float * out_ptrs[8];
                for (int t = 0; t < cur; ++t) { out_ptrs[t] = s_ptrs[y + t] + x * 8; }
                switch (cur) {
                    case 1: tile_bp_scalar<1, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 2: tile_bp_scalar<2, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 3: tile_bp_scalar<3, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 4: tile_bp_scalar<4, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 5: tile_bp_scalar<5, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 6: tile_bp_scalar<6, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 7: tile_bp_scalar<7, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                    case 8: tile_bp_scalar<8, false>(b_start + x * nb_w, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs, fp16_to_fp32); break;
                }
            }
        }
    }
}

// Comet Lake pure-AVX2 R8K4-LH driver (1 vpshufb / 32w at B=1..8, L1 decode-once panel at B>8)
template <typename BlockLH, typename BlockQ8x4, typename Fp16Fn, typename GateFn>
static void run_kq3s_lh_gemm_x4_avx2(
        int n, float * GGML_RESTRICT s, size_t bs,
        const BlockLH * GGML_RESTRICT b_start,
        const BlockQ8x4 * GGML_RESTRICT a_start,
        int nr, int nc, bool split_b8,
        Fp16Fn fp16_to_fp32, GateFn gate_poll) {
    if (nr <= 0 || nc <= 0) { return; }
    assert(n % 64 == 0 && nc % 8 == 0);
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t n8   = nc / 8;

    std::vector<float> xd_buf(static_cast<size_t>(nr) * static_cast<size_t>(nb_a));
    std::vector<float> x35_buf(static_cast<size_t>(nr) * static_cast<size_t>(nb_a));
    for (int y = 0; y < nr; ++y) {
        const BlockQ8x4 * ag = a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a);
        const int r4 = y & 3;
        float * xd_row  = xd_buf.data()  + static_cast<size_t>(y) * static_cast<size_t>(nb_a);
        float * x35_row = x35_buf.data() + static_cast<size_t>(y) * static_cast<size_t>(nb_a);
        for (int64_t ib = 0; ib < nb_a; ++ib) {
            xd_row[ib]  = fp16_to_fp32(ag[ib].d[r4]);
            x35_row[ib] = 3.5f * static_cast<float>(ag[ib].sum[r4]);
        }
    }

    if (nr <= 8) {
        const bool do_split = split_b8 && (nr > 4);
        const int8_t * x_ptrs[2] = { a_start->qs, nr > 4 ? (a_start + nb_a)->qs : nullptr };
        const int8_t * x_hi[2]   = { x_ptrs[1], nullptr };
        const float * xd_ptrs[8];
        const float * x35_ptrs[8];
        for (int t = 0; t < nr; ++t) {
            xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
            x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        }
        const auto fn_lo = pick_tile_lh_avx2<true, BlockLH>(do_split ? 4 : nr);
        const auto fn_hi = do_split ? pick_tile_lh_avx2<true, BlockLH>(nr - 4) : nullptr;
        for (int64_t x = 0; x < n8; ++x) {
            gate_poll();
            const BlockLH * strip = b_start + x * nb_w;
            float * out_ptrs[8];
            for (int t = 0; t < nr; ++t) { out_ptrs[t] = s + static_cast<size_t>(t) * bs + x * 8; }
            fn_lo(strip, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, nb_w, out_ptrs);
            if (do_split) {
                fn_hi(strip, x_hi, sizeof(BlockQ8x4), xd_ptrs + 4, x35_ptrs + 4, nb_w, out_ptrs + 4);
            }
        }
        return;
    }

    alignas(64) uint8_t w_panel[kKq3sPanelKB * 16 * 32];
    alignas(64) float   wd_panel[kKq3sPanelKB * 8];
    const auto mac8 = pick_panel_mac<true>(8, false);
    const int  rem  = nr % 8;
    const auto macR = rem ? pick_panel_mac<true>(rem, false) : nullptr;
    for (int64_t x = 0; x < n8; ++x) {
        gate_poll();
        const BlockLH * strip = b_start + x * nb_w;
        for (int64_t b0 = 0; b0 < nb_w; b0 += kKq3sPanelKB) {
            const int64_t b_cnt = std::min<int64_t>(kKq3sPanelKB, nb_w - b0);
            decode_panel_lh_avx2(strip + b0, b_cnt, w_panel, wd_panel);
            int y = 0;
            for (; y + 8 <= nr; y += 8) {
                const int8_t * x_ptrs[2] = {
                    (a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a))->qs,
                    (a_start + static_cast<size_t>(y / 4 + 1) * static_cast<size_t>(nb_a))->qs
                };
                const float * xd_ptrs[8];
                const float * x35_ptrs[8];
                float * out_ptrs[8];
                for (int t = 0; t < 8; ++t) {
                    xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    out_ptrs[t] = s + static_cast<size_t>(y + t) * bs + x * 8;
                }
                mac8(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, out_ptrs);
            }
            if (rem > 0) {
                const int8_t * x_ptrs[2] = {
                    (a_start + static_cast<size_t>(y / 4) * static_cast<size_t>(nb_a))->qs,
                    rem > 4 ? (a_start + static_cast<size_t>(y / 4 + 1) * static_cast<size_t>(nb_a))->qs : nullptr
                };
                const float * xd_ptrs[8];
                const float * x35_ptrs[8];
                float * out_ptrs[8];
                for (int t = 0; t < rem; ++t) {
                    xd_ptrs[t]  = xd_buf.data()  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    x35_ptrs[t] = x35_buf.data() + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    out_ptrs[t] = s + static_cast<size_t>(y + t) * bs + x * 8;
                }
                macR(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8x4), xd_ptrs, x35_ptrs, out_ptrs);
            }
        }
    }
}

template <typename BlockLH, typename BlockQ8, typename Fp16Fn, typename SumFn, typename GetDFn, typename GateFn>
static void run_kq3s_lh_gemv_nb_avx2(
        int n, float * const * s_ptrs,
        const BlockLH * GGML_RESTRICT b_start,
        const BlockQ8 * const * a_ptrs,
        int nb, int nc, bool split_b8,
        Fp16Fn fp16_to_fp32, SumFn sum32_fn, GetDFn get_d_fn, GateFn gate_poll) {
    if (nb <= 0 || nc <= 0) { return; }
    assert(n % 64 == 0 && nc % 8 == 0);
    const int64_t nb_w = n / 64;
    const int64_t nb_a = n / 32;
    const int64_t n8   = nc / 8;

    alignas(64) float stack_xd[8 * kKq3sAuxMaxBlk];
    alignas(64) float stack_x35[8 * kKq3sAuxMaxBlk];
    std::vector<float> heap_xd, heap_x35;
    float * xd_all  = stack_xd;
    float * x35_all = stack_x35;
    if (nb > 8 || nb_a > kKq3sAuxMaxBlk) {
        heap_xd.resize(static_cast<size_t>(nb) * static_cast<size_t>(nb_a));
        heap_x35.resize(static_cast<size_t>(nb) * static_cast<size_t>(nb_a));
        xd_all  = heap_xd.data();
        x35_all = heap_x35.data();
    }
    for (int t = 0; t < nb; ++t) {
        float * xd_row  = xd_all  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        float * x35_row = x35_all + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        for (int64_t ib = 0; ib < nb_a; ++ib) {
            xd_row[ib]  = fp16_to_fp32(get_d_fn(a_ptrs[t][ib]));
            x35_row[ib] = 3.5f * static_cast<float>(sum32_fn(a_ptrs[t][ib].qs));
        }
    }

    if (nb <= 8) {
        const bool do_split = split_b8 && (nb > 4);
        const int8_t * x_ptrs[8];
        const float  * xd_ptrs[8];
        const float  * x35_ptrs[8];
        for (int t = 0; t < nb; ++t) {
            x_ptrs[t]   = a_ptrs[t]->qs;
            xd_ptrs[t]  = xd_all  + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
            x35_ptrs[t] = x35_all + static_cast<size_t>(t) * static_cast<size_t>(nb_a);
        }
        const auto fn_lo = pick_tile_lh_avx2<false, BlockLH>(do_split ? 4 : nb);
        const auto fn_hi = do_split ? pick_tile_lh_avx2<false, BlockLH>(nb - 4) : nullptr;
        for (int64_t x = 0; x < n8; ++x) {
            gate_poll();
            const BlockLH * strip = b_start + x * nb_w;
            float * out_ptrs[8];
            for (int t = 0; t < nb; ++t) { out_ptrs[t] = s_ptrs[t] + x * 8; }
            fn_lo(strip, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, nb_w, out_ptrs);
            if (do_split) {
                fn_hi(strip, x_ptrs + 4, sizeof(BlockQ8), xd_ptrs + 4, x35_ptrs + 4, nb_w, out_ptrs + 4);
            }
        }
        return;
    }

    alignas(64) uint8_t w_panel[kKq3sPanelKB * 16 * 32];
    alignas(64) float   wd_panel[kKq3sPanelKB * 8];
    const auto mac8 = pick_panel_mac<false>(8, false);
    const int  rem  = nb % 8;
    const auto macR = rem ? pick_panel_mac<false>(rem, false) : nullptr;
    for (int64_t x = 0; x < n8; ++x) {
        gate_poll();
        const BlockLH * strip = b_start + x * nb_w;
        for (int64_t b0 = 0; b0 < nb_w; b0 += kKq3sPanelKB) {
            const int64_t b_cnt = std::min<int64_t>(kKq3sPanelKB, nb_w - b0);
            decode_panel_lh_avx2(strip + b0, b_cnt, w_panel, wd_panel);
            int y = 0;
            for (; y + 8 <= nb; y += 8) {
                const int8_t * x_ptrs[8];
                const float  * xd_ptrs[8];
                const float  * x35_ptrs[8];
                float        * out_ptrs[8];
                for (int t = 0; t < 8; ++t) {
                    x_ptrs[t]   = a_ptrs[y + t]->qs;
                    xd_ptrs[t]  = xd_all  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    x35_ptrs[t] = x35_all + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    out_ptrs[t] = s_ptrs[y + t] + x * 8;
                }
                mac8(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, out_ptrs);
            }
            if (rem > 0) {
                const int8_t * x_ptrs[8];
                const float  * xd_ptrs[8];
                const float  * x35_ptrs[8];
                float        * out_ptrs[8];
                for (int t = 0; t < rem; ++t) {
                    x_ptrs[t]   = a_ptrs[y + t]->qs;
                    xd_ptrs[t]  = xd_all  + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    x35_ptrs[t] = x35_all + static_cast<size_t>(y + t) * static_cast<size_t>(nb_a);
                    out_ptrs[t] = s_ptrs[y + t] + x * 8;
                }
                macR(w_panel, wd_panel, b0, b_cnt, x_ptrs, sizeof(BlockQ8), xd_ptrs, x35_ptrs, out_ptrs);
            }
        }
    }
}

#endif // defined(__x86_64__) || defined(_M_X64)

} // namespace kettle_kq3s_panel
