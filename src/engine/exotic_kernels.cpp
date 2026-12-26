#include "kettle/exotic_kernels.hpp"
#include "kettle/scheduler.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle::exotic {
namespace {

// ============================================================================
// Shared level tables & format parameters
// ============================================================================
constexpr int8_t  kKq3cLevel[8]    = {5, -57, 41, -21, 21, -41, 57, -5};
constexpr uint8_t kKq3cU8[8]       = {69, 7, 105, 43, 85, 23, 121, 59}; // level + 64
constexpr uint8_t kKq2U8[4]        = {1, 23, 41, 63};                    // level + 32
constexpr int8_t  kKq2Level[4]     = {-31, -9, 9, 31};
constexpr int8_t  kTc64Lv[16]      = {-87, -66, -52, -40, -30, -21, -12, -4, 4, 12, 21, 30, 40, 52, 66, 87};
constexpr int     kTc64Mult[8]     = {3, 4, 5, 6, 7, 8, 11, 16};

inline size_t tile_step(TileFormat fmt) {
    return (fmt == TileFormat::KQ2_128_SYM) ? 8 : 12;
}
inline size_t tile_group_k(TileFormat fmt) {
    return (fmt == TileFormat::KQ2_128_SYM) ? 128 : 64;
}
inline int32_t tile_zp(TileFormat fmt) {
    switch (fmt) {
        case TileFormat::KQ3S_64:     return 7;
        case TileFormat::KQ3C_64:     return 64;
        case TileFormat::KQ2_128_SYM: return 32;
    }
    return 7;
}
inline size_t r8k4_single_tile_bytes(size_t K, size_t G, size_t step) {
    const size_t nfull = K / G;
    const size_t tail  = (K % G) ? 1 : 0;
    return (nfull + tail) * 16 + (K / 4) * step;
}

inline uint8_t encode_tc64_idx(uint32_t edge) {
    const uint32_t z = (edge * 405u) & 1023u;
    return static_cast<uint8_t>((z ^ (z >> 4) ^ (z >> 6)) & 15u);
}

inline void decode_kq3_u8_scalar(TileFormat fmt, const uint8_t* p, uint8_t out_u8[32]) {
    if (fmt == TileFormat::KQ2_128_SYM) {
        for (int j = 0; j < 4; ++j) {
            for (int r = 0; r < 8; ++r) {
                const uint8_t code = static_cast<uint8_t>((p[r] >> (2 * j)) & 3u);
                out_u8[8 * j + r] = kKq2U8[code];
            }
        }
        return;
    }
    for (int j = 0; j < 4; ++j) {
        const uint8_t pl0 = p[j];
        const uint8_t pl1 = p[4 + j];
        const uint8_t pl2 = p[8 + j];
        for (int r = 0; r < 8; ++r) {
            const uint8_t c = static_cast<uint8_t>(((pl0 >> r) & 1u) | (((pl1 >> r) & 1u) << 1) | (((pl2 >> r) & 1u) << 2));
            out_u8[8 * j + r] = (fmt == TileFormat::KQ3S_64) ? static_cast<uint8_t>(2 * c) : kKq3cU8[c];
        }
    }
}

// ============================================================================
// Scalar reference R8K4
// ============================================================================
void gemm_r8k4_scalar_rows(TileFormat fmt,
                           const uint8_t* packed_w,
                           const ActTileR8K4& act,
                           float* y,
                           size_t m_begin,
                           size_t m_end,
                           size_t M,
                           size_t K,
                           size_t B) {
    const size_t G     = tile_group_k(fmt);
    const size_t step  = tile_step(fmt);
    const size_t tb    = r8k4_single_tile_bytes(K, G, step);
    const size_t nblk64 = K / 64;
    const int32_t zp   = tile_zp(fmt);

    for (size_t m = m_begin; m < m_end; m += 8) {
        const uint8_t* p = packed_w + (m / 8) * tb;
        std::vector<float> accf(B * 8, 0.0f);
        float wsc[8]{};
        size_t left = 0;

        for (size_t b = 0; b < nblk64; ++b) {
            if (left == 0) {
                for (int r = 0; r < 8; ++r) {
                    uint16_t h;
                    std::memcpy(&h, p + r * 2, 2);
                    wsc[r] = fp16_to_fp32(h);
                }
                p += 16;
                left = ((K - b * 64) >= G) ? (G / 64) : 1;
            }
            --left;

            std::vector<int32_t> acci(B * 8, 0);
            const int8_t* xp = act.xq.data() + b * 64 * B;
            for (int s = 0; s < 16; ++s, p += step, xp += 4 * B) {
                uint8_t w_u8[32];
                decode_kq3_u8_scalar(fmt, p, w_u8);
                for (size_t t = 0; t < B; ++t) {
                    const int8_t* xt = xp + 4 * t;
                    for (int r = 0; r < 8; ++r) {
                        int32_t d = 0;
                        for (int c = 0; c < 4; ++c) {
                            d += static_cast<int32_t>(w_u8[r * 4 + c]) * static_cast<int32_t>(xt[c]);
                        }
                        acci[t * 8 + r] += d;
                    }
                }
            }
            const float*   xsb = act.xs.data()  + b * B;
            const int32_t* zpb = act.xzp.data() + b * B;
            for (size_t t = 0; t < B; ++t) {
                const int32_t zp_t = zp * zpb[t];
                const float xst = xsb[t];
                for (int r = 0; r < 8; ++r) {
                    accf[t * 8 + r] += static_cast<float>(acci[t * 8 + r] - zp_t) * (wsc[r] * xst);
                }
            }
        }

        for (size_t t = 0; t < B; ++t) {
            for (int r = 0; r < 8; ++r) {
                y[t * M + m + r] = accf[t * 8 + r];
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)

constexpr uint64_t kBitSel = 0x8040201008040201ULL;

constexpr uint64_t gf_matrix_c(const uint8_t rows[8]) {
    uint64_t A = 0;
    for (int i = 0; i < 8; ++i) A |= static_cast<uint64_t>(rows[i]) << (8 * (7 - i));
    return A;
}

constexpr uint64_t kq2_matrix_u(int j) {
    uint8_t rows[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint8_t b0 = static_cast<uint8_t>(1u << (2 * j));
    const uint8_t b1 = static_cast<uint8_t>(2u << (2 * j));
    for (int i = 0; i < 8; ++i) {
        rows[i] = static_cast<uint8_t>(((22 >> i) & 1 ? b0 : 0) | ((40 >> i) & 1 ? b1 : 0));
    }
    return gf_matrix_c(rows);
}

// ============================================================================
// R8K4 AVX2 (Comet Lake / pure-AVX2) implementation
// ============================================================================
__attribute__((always_inline, target("avx2,fma,f16c")))
inline __m256i load12_broadcast_avx2(const uint8_t* p) {
    const __m128i lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    int32_t hi = 0;
    std::memcpy(&hi, p + 8, 4);
    return _mm256_broadcastsi128_si256(_mm_insert_epi32(lo, hi, 2));
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i decode_r8k4_kq3s_avx2(const uint8_t* p, __m256i shuf_b) {
    // Expand 3 bit-planes [p0..p3][p4..p7][p8..p11] -> 32 u8 in {0,2,..,14}
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i raw = load12_broadcast_avx2(p);
    const __m256i r0 = _mm256_shuffle_epi8(raw, shuf_b);
    const __m256i r1 = _mm256_shuffle_epi8(raw, _mm256_add_epi8(shuf_b, _mm256_set1_epi8(4)));
    const __m256i r2 = _mm256_shuffle_epi8(raw, _mm256_add_epi8(shuf_b, _mm256_set1_epi8(8)));
    const __m256i b0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r0, bitmask), bitmask), _mm256_set1_epi8(2));
    const __m256i b1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r1, bitmask), bitmask), _mm256_set1_epi8(4));
    const __m256i b2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r2, bitmask), bitmask), _mm256_set1_epi8(8));
    return _mm256_or_si256(_mm256_or_si256(b0, b1), b2);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i decode_r8k4_kq3c_avx2(const uint8_t* p, __m256i shuf_b, __m256i lut_c) {
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i raw = load12_broadcast_avx2(p);
    const __m256i r0 = _mm256_shuffle_epi8(raw, shuf_b);
    const __m256i r1 = _mm256_shuffle_epi8(raw, _mm256_add_epi8(shuf_b, _mm256_set1_epi8(4)));
    const __m256i r2 = _mm256_shuffle_epi8(raw, _mm256_add_epi8(shuf_b, _mm256_set1_epi8(8)));
    const __m256i b0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r0, bitmask), bitmask), _mm256_set1_epi8(1));
    const __m256i b1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r1, bitmask), bitmask), _mm256_set1_epi8(2));
    const __m256i b2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(r2, bitmask), bitmask), _mm256_set1_epi8(4));
    const __m256i idx = _mm256_or_si256(_mm256_or_si256(b0, b1), b2);
    return _mm256_shuffle_epi8(lut_c, idx);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i decode_r8k4_kq2_avx2(const uint8_t* p, __m256i shuf_q, __m256i shift_q, __m256i lut2) {
    const __m256i raw = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    const __m256i bytes = _mm256_shuffle_epi8(raw, shuf_q);
    const __m256i shifted = _mm256_srlv_epi32(bytes, shift_q);
    return _mm256_shuffle_epi8(lut2, _mm256_and_si256(shifted, _mm256_set1_epi8(0x03)));
}

template <int NB>
__attribute__((target("avx2,fma,f16c")))
void r8k4_tile_avx2(TileFormat fmt, const uint8_t* p, size_t K, size_t G, size_t step,
                    int32_t zp, const int8_t* xq, const float* xs, const int32_t* xzp,
                    float* y, size_t ystride) {
    const __m256i shuf_b = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i lut_c = _mm256_setr_epi8(
        69,7,105,43,85,23,121,59, 0,0,0,0,0,0,0,0,
        69,7,105,43,85,23,121,59, 0,0,0,0,0,0,0,0);
    const __m256i shuf_q = _mm256_setr_epi8(
        0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7,
        0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7);
    const __m256i shift_q = _mm256_set_epi32(6, 6, 4, 4, 2, 2, 0, 0);
    const __m256i lut2 = _mm256_setr_epi8(
        1,23,41,63, 0,0,0,0, 0,0,0,0, 0,0,0,0,
        1,23,41,63, 0,0,0,0, 0,0,0,0, 0,0,0,0);
    const __m256i one16 = _mm256_set1_epi16(1);

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t nblk64 = K / 64;
    __m256 wsc = _mm256_setzero_ps();
    size_t left = 0;

    for (size_t b = 0; b < nblk64; ++b) {
        if (left == 0) {
            wsc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            p += 16;
            left = ((K - b * 64) >= G) ? (G / 64) : 1;
        }
        --left;
        __m256i acc[NB];
        for (int t = 0; t < NB; ++t) acc[t] = _mm256_setzero_si256();
        const int8_t* xp = xq + b * 64 * NB;
        for (int s = 0; s < 16; ++s, p += step, xp += 4 * NB) {
            __m256i w;
            if (fmt == TileFormat::KQ3S_64) w = decode_r8k4_kq3s_avx2(p, shuf_b);
            else if (fmt == TileFormat::KQ3C_64) w = decode_r8k4_kq3c_avx2(p, shuf_b, lut_c);
            else w = decode_r8k4_kq2_avx2(p, shuf_q, shift_q, lut2);
            for (int t = 0; t < NB; ++t) {
                int32_t xv_i;
                std::memcpy(&xv_i, xp + 4 * t, 4);
                const __m256i xv = _mm256_set1_epi32(xv_i);
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), one16));
            }
        }
        const float* xsb = xs + b * NB;
        const int32_t* zpb = xzp + b * NB;
        for (int t = 0; t < NB; ++t) {
            const __m256i zpv = _mm256_set1_epi32(zp * zpb[t]);
            const __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[t], zpv));
            const __m256 sc = _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[t]));
            _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
}

__attribute__((target("avx2,fma,f16c")))
void gemm_r8k4_avx2_rows(TileFormat fmt, const uint8_t* packed_w,
                         const int8_t* xqA, const float* xsA, const int32_t* zpA,
                         const int8_t* xqB, const float* xsB, const int32_t* zpB,
                         float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B) {
    const size_t G    = tile_group_k(fmt);
    const size_t step = tile_step(fmt);
    const size_t tb   = r8k4_single_tile_bytes(K, G, step);
    const int32_t zp  = tile_zp(fmt);
    for (size_t m = m_begin; m < m_end; m += 8) {
        const uint8_t* p = packed_w + (m / 8) * tb;
        if (B == 1)      r8k4_tile_avx2<1>(fmt, p, K, G, step, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 2) r8k4_tile_avx2<2>(fmt, p, K, G, step, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 4) r8k4_tile_avx2<4>(fmt, p, K, G, step, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 8) {
            r8k4_tile_avx2<4>(fmt, p, K, G, step, zp, xqA, xsA, zpA, y + m, M);
            r8k4_tile_avx2<4>(fmt, p, K, G, step, zp, xqB, xsB, zpB, y + 4 * M + m, M);
        }
    }
}

#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
// ============================================================================
// R8K4 GFNI + AVX-VNNI (Fable's kettle_next.hpp tile engine)
// ============================================================================
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i kq3_shufctl_u_map(const int8_t src[8]) {
    alignas(32) int8_t c[32];
    for (int lane = 0; lane < 2; ++lane) {
        for (int qq = 0; qq < 2; ++qq) {
            const int j = lane * 2 + qq;
            for (int i = 0; i < 8; ++i) {
                c[lane * 16 + qq * 8 + (7 - i)] = (src[i] < 0)
                    ? static_cast<int8_t>(0x80)
                    : static_cast<int8_t>(4 * src[i] + j);
            }
        }
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(c));
}

__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i load12_broadcast_gfni(const uint8_t* p) {
    const __m128i lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    int32_t hi = 0;
    std::memcpy(&hi, p + 8, 4);
    return _mm256_broadcastsi128_si256(_mm_insert_epi32(lo, hi, 2));
}

struct DecKQ3S {
    static constexpr size_t STEP = 12;
    __m256i ctl, sel;
    __attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
    DecKQ3S() {
        const int8_t m[8] = {-1, 0, 1, 2, -1, -1, -1, -1};
        ctl = kq3_shufctl_u_map(m);
        sel = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    }
    __attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
    static __m256i dec(const DecKQ3S& d, const uint8_t* p) {
        const __m256i raw = load12_broadcast_gfni(p);
        return _mm256_gf2p8affine_epi64_epi8(d.sel, _mm256_shuffle_epi8(raw, d.ctl), 0x00);
    }
};

struct DecKQ3C {
    static constexpr size_t STEP = 12;
    __m256i ctl, sel;
    __attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
    DecKQ3C() {
        const int8_t m[8] = {-1, 0, 1, 1, 2, 1, 0, -1};
        ctl = kq3_shufctl_u_map(m);
        sel = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    }
    __attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
    static __m256i dec(const DecKQ3C& d, const uint8_t* p) {
        const __m256i raw = load12_broadcast_gfni(p);
        return _mm256_gf2p8affine_epi64_epi8(d.sel, _mm256_shuffle_epi8(raw, d.ctl), 0x45);
    }
};

struct DecKQ2S {
    static constexpr size_t STEP = 8;
    __m256i mat;
    __attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
    DecKQ2S() {
        mat = _mm256_set_epi64x(
            static_cast<int64_t>(kq2_matrix_u(3)),
            static_cast<int64_t>(kq2_matrix_u(2)),
            static_cast<int64_t>(kq2_matrix_u(1)),
            static_cast<int64_t>(kq2_matrix_u(0)));
    }
    __attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
    static __m256i dec(const DecKQ2S& d, const uint8_t* p) {
        int64_t q;
        std::memcpy(&q, p, 8);
        return _mm256_gf2p8affine_epi64_epi8(_mm256_set1_epi64x(q), d.mat, 0x01);
    }
};

__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i r8k4_mac(__m256i acc, __m256i w, const int8_t* xp) {
    int32_t xv;
    std::memcpy(&xv, xp, 4);
    return _mm256_dpbusd_avx_epi32(acc, w, _mm256_set1_epi32(xv));
}

inline bool r8k4_use_nta() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("KETTLE_USE_NTA");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

inline size_t r8k4_nta_lead_bytes() noexcept {
    static const size_t lead = []() -> size_t {
        const char* s = std::getenv("KETTLE_NTA_LEAD_BYTES");
        size_t v = s ? static_cast<size_t>(std::strtoull(s, nullptr, 10)) : 768u;
        return std::clamp<size_t>(v, 256u, 1152u) & ~size_t(63u);
    }();
    return lead;
}

__attribute__((always_inline))
inline void r8k4_nta_step1(const char*& pf_cur, const char* pf_end,
                           const uint8_t* cur_p, size_t lead_bytes) noexcept {
    const char* target = reinterpret_cast<const char*>(cur_p) + lead_bytes;
    const char* lim    = (target < pf_end) ? target : pf_end;
    if (pf_cur < lim) {
        _mm_prefetch(pf_cur, _MM_HINT_NTA);
        pf_cur += 64;
    }
}

template <class DEC, int NB>
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline const uint8_t* r8k4_tile_gfni(const DEC& D, const uint8_t* p, const uint8_t* slab_end, size_t K, size_t G, int32_t zp,
                                     const int8_t* xq, const float* xs, const int32_t* xzp,
                                     float* y, size_t ystride) {
    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t nblk64 = K / 64;
    __m256 wsc = _mm256_setzero_ps();
    size_t left = 0;

    // Rolling 64B-aligned 1-line NTA cursor active ONLY for single-use B=1 streaming
    const bool   do_nta = (NB == 1) && r8k4_use_nta();
    const size_t lead   = do_nta ? r8k4_nta_lead_bytes() : 0u;
    const char*  pf_end = reinterpret_cast<const char*>(slab_end);
    const char*  pf_cur = do_nta
        ? reinterpret_cast<const char*>((reinterpret_cast<uintptr_t>(p) + lead) & ~uintptr_t(63u))
        : pf_end;

    for (size_t b = 0; b < nblk64; ++b) {
        if (left == 0) {
            wsc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            p += 16;
            left = ((K - b * 64) >= G) ? (G / 64) : 1;
        }
        --left;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int8_t* xp = xq + b * 64 * NB;

        if constexpr (NB == 4) {
            for (int s = 0; s < 16; s += 2, p += 2 * DEC::STEP, xp += 32) {
                {
                    const __m256i w = DEC::dec(D, p);
                    a0 = r8k4_mac(a0, w, xp + 0);  a1 = r8k4_mac(a1, w, xp + 4);
                    a2 = r8k4_mac(a2, w, xp + 8);  a3 = r8k4_mac(a3, w, xp + 12);
                }
                {
                    const __m256i w = DEC::dec(D, p + DEC::STEP);
                    a4 = r8k4_mac(a4, w, xp + 16); a5 = r8k4_mac(a5, w, xp + 20);
                    a6 = r8k4_mac(a6, w, xp + 24); a7 = r8k4_mac(a7, w, xp + 28);
                }
            }
        } else if constexpr (NB == 2) {
            for (int s = 0; s < 16; s += 4, p += 4 * DEC::STEP, xp += 32) {
                { const __m256i w = DEC::dec(D, p);               a0 = r8k4_mac(a0, w, xp + 0);  a1 = r8k4_mac(a1, w, xp + 4); }
                { const __m256i w = DEC::dec(D, p + DEC::STEP);   a2 = r8k4_mac(a2, w, xp + 8);  a3 = r8k4_mac(a3, w, xp + 12); }
                { const __m256i w = DEC::dec(D, p + 2*DEC::STEP); a4 = r8k4_mac(a4, w, xp + 16); a5 = r8k4_mac(a5, w, xp + 20); }
                { const __m256i w = DEC::dec(D, p + 3*DEC::STEP); a6 = r8k4_mac(a6, w, xp + 24); a7 = r8k4_mac(a7, w, xp + 28); }
            }
        } else {
            for (int s = 0; s < 16; s += 8, p += 8 * DEC::STEP, xp += 32) {
                { const __m256i w = DEC::dec(D, p);               a0 = r8k4_mac(a0, w, xp + 0); }
                { const __m256i w = DEC::dec(D, p + DEC::STEP);   a1 = r8k4_mac(a1, w, xp + 4); }
                { const __m256i w = DEC::dec(D, p + 2*DEC::STEP); a2 = r8k4_mac(a2, w, xp + 8); }
                { const __m256i w = DEC::dec(D, p + 3*DEC::STEP); a3 = r8k4_mac(a3, w, xp + 12); }
                if (do_nta) r8k4_nta_step1(pf_cur, pf_end, p + 4 * DEC::STEP, lead);
                { const __m256i w = DEC::dec(D, p + 4*DEC::STEP); a4 = r8k4_mac(a4, w, xp + 16); }
                { const __m256i w = DEC::dec(D, p + 5*DEC::STEP); a5 = r8k4_mac(a5, w, xp + 20); }
                { const __m256i w = DEC::dec(D, p + 6*DEC::STEP); a6 = r8k4_mac(a6, w, xp + 24); }
                { const __m256i w = DEC::dec(D, p + 7*DEC::STEP); a7 = r8k4_mac(a7, w, xp + 28); }
                if (do_nta) r8k4_nta_step1(pf_cur, pf_end, p + 8 * DEC::STEP, lead);
            }
        }

        const float* xsb = xs + b * NB;
        const int32_t* zpb = xzp + b * NB;
        auto flush_one = [&](int t, __m256i av) {
            const __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(av, _mm256_set1_epi32(zp * zpb[t])));
            const __m256 sc = _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[t]));
            _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
        };
        if constexpr (NB == 4) {
            flush_one(0, _mm256_add_epi32(a0, a4));
            flush_one(1, _mm256_add_epi32(a1, a5));
            flush_one(2, _mm256_add_epi32(a2, a6));
            flush_one(3, _mm256_add_epi32(a3, a7));
        } else if constexpr (NB == 2) {
            flush_one(0, _mm256_add_epi32(_mm256_add_epi32(a0, a2), _mm256_add_epi32(a4, a6)));
            flush_one(1, _mm256_add_epi32(_mm256_add_epi32(a1, a3), _mm256_add_epi32(a5, a7)));
        } else {
            flush_one(0, _mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3)),
                _mm256_add_epi32(_mm256_add_epi32(a4, a5), _mm256_add_epi32(a6, a7))));
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
    return p;
}

template <class DEC>
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_r8k4_gfni_rows_impl(const uint8_t* packed_w, size_t G, int32_t zp,
                              const int8_t* xqA, const float* xsA, const int32_t* zpA,
                              const int8_t* xqB, const float* xsB, const int32_t* zpB,
                              float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B) {
    const DEC D;
    const size_t tb = r8k4_single_tile_bytes(K, G, DEC::STEP);
    const uint8_t* slab_end = packed_w + (m_end / 8) * tb;
    for (size_t m = m_begin; m < m_end; m += 8) {
        const uint8_t* p = packed_w + (m / 8) * tb;
        if (B == 1)      r8k4_tile_gfni<DEC, 1>(D, p, slab_end, K, G, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 2) r8k4_tile_gfni<DEC, 2>(D, p, slab_end, K, G, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 4) r8k4_tile_gfni<DEC, 4>(D, p, slab_end, K, G, zp, xqA, xsA, zpA, y + m, M);
        else if (B == 8) {
            r8k4_tile_gfni<DEC, 4>(D, p, slab_end, K, G, zp, xqA, xsA, zpA, y + m, M);
            r8k4_tile_gfni<DEC, 4>(D, p, slab_end, K, G, zp, xqB, xsB, zpB, y + 4 * M + m, M);
        }
    }
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_r8k4_gfni_rows(TileFormat fmt, const uint8_t* packed_w,
                         const int8_t* xqA, const float* xsA, const int32_t* zpA,
                         const int8_t* xqB, const float* xsB, const int32_t* zpB,
                         float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B) {
    if (fmt == TileFormat::KQ3S_64) {
        gemm_r8k4_gfni_rows_impl<DecKQ3S>(packed_w, 64, 7, xqA, xsA, zpA, xqB, xsB, zpB, y, m_begin, m_end, M, K, B);
    } else if (fmt == TileFormat::KQ3C_64) {
        gemm_r8k4_gfni_rows_impl<DecKQ3C>(packed_w, 64, 64, xqA, xsA, zpA, xqB, xsB, zpB, y, m_begin, m_end, M, K, B);
    } else {
        gemm_r8k4_gfni_rows_impl<DecKQ2S>(packed_w, 128, 32, xqA, xsA, zpA, xqB, xsB, zpB, y, m_begin, m_end, M, K, B);
    }
}

// ============================================================================
// Split Heterogeneous R4K4 Micro-Kernels (KQ3S_64 shared layout)
// ============================================================================
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_ecore_r4b2_kq3_xmm_impl(const uint8_t* w_lo2, const uint8_t* w_hi1, const uint16_t* w_d,
                                  const int8_t* x_tok0, const int8_t* x_tok1,
                                  const float* xs0, const float* xs1,
                                  const int32_t* xz0, const int32_t* xz1,
                                  float* y0, float* y1, size_t K) {
    const __m128i mask_03 = _mm_set1_epi8(0x03);
    const __m128i X_id128 = _mm_set1_epi64x(static_cast<int64_t>(kBitSel));
    __m128 f0 = _mm_setzero_ps(), f1 = _mm_setzero_ps();
    const size_t n_sb = K / 64;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        __m128i i0 = _mm_setzero_si128(), i1 = _mm_setzero_si128();
        if (sb + 3 < n_sb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_lo2 + (sb + 3) * 64), _MM_HINT_T0);
        }
        for (int g = 0; g < 4; ++g) {
            const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_lo2 + (sb * 4 + g) * 16));
            const uint8_t* hp = w_hi1 + (sb * 4 + g) * 8;
            const size_t ko = sb * 64 + g * 16;

            for (int k4 = 0; k4 < 4; ++k4) {
                uint16_t hv;
                std::memcpy(&hv, hp + k4 * 2, 2);
                const __m128i lo = _mm_and_si128(
                    k4 == 0 ? p2 : _mm_srli_epi16(p2, k4 * 2), mask_03);
                const __m128i hi = _mm_gf2p8affine_epi64_epi8(
                    X_id128, _mm_slli_epi64(_mm_cvtepu8_epi64(_mm_cvtsi32_si128(hv)), 40), 0);
                const __m128i w = _mm_or_si128(lo, hi);
                int32_t xv0, xv1;
                std::memcpy(&xv0, x_tok0 + ko + k4 * 4, 4);
                std::memcpy(&xv1, x_tok1 + ko + k4 * 4, 4);
                i0 = _mm_dpbusd_avx_epi32(i0, w, _mm_set1_epi32(xv0));
                i1 = _mm_dpbusd_avx_epi32(i1, w, _mm_set1_epi32(xv1));
            }
        }
        const __m128 wd = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_d + sb * 4)));
        f0 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i0), _mm_set1_ps(3.5f * static_cast<float>(xz0[sb]))),
                          _mm_mul_ps(wd, _mm_set1_ps(xs0[sb])), f0);
        f1 = _mm_fmadd_ps(_mm_sub_ps(_mm_cvtepi32_ps(i1), _mm_set1_ps(3.5f * static_cast<float>(xz1[sb]))),
                          _mm_mul_ps(wd, _mm_set1_ps(xs1[sb])), f1);
    }
    _mm_storeu_ps(y0, f0);
    _mm_storeu_ps(y1, f1);
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_pcore_r8b4_kq3_ymm_impl(const uint8_t* w_lo2_m0, const uint8_t* w_lo2_m4,
                                  const uint8_t* w_hi1_m0, const uint8_t* w_hi1_m4,
                                  const uint16_t* w_d_m0,  const uint16_t* w_d_m4,
                                  const int8_t* x_b4, const float* xs_b4, const int32_t* xz_b4,
                                  float* y_b4_8, size_t M, size_t K) {
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i X_id256 = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i shuf_h0 = _mm256_setr_epi8(
        -1,-1,-1,-1,-1, 0,-1,-1, -1,-1,-1,-1,-1, 1,-1,-1,
        -1,-1,-1,-1,-1, 0,-1,-1, -1,-1,-1,-1,-1, 1,-1,-1);
    __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
    const size_t n_sb = K / 64;

    for (size_t sb = 0; sb < n_sb; ++sb) {
        __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
        if (sb + 8 < n_sb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_lo2_m0 + (sb + 8) * 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_lo2_m4 + (sb + 8) * 64), _MM_HINT_T0);
        }
        for (int g = 0; g < 4; ++g) {
            const __m256i p2 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_lo2_m4 + (sb * 4 + g) * 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_lo2_m0 + (sb * 4 + g) * 16)));
            __m256i hp = _mm256_set_m128i(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_hi1_m4 + (sb * 4 + g) * 8)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_hi1_m0 + (sb * 4 + g) * 8)));
            const int8_t* xp = x_b4 + (sb * 16 + g * 4) * 16;

            for (int k4 = 0; k4 < 4; ++k4) {
                const __m256i lo = _mm256_and_si256(k4 == 0 ? p2 : _mm256_srli_epi16(p2, k4 * 2), mask_03);
                const __m256i hi = _mm256_gf2p8affine_epi64_epi8(X_id256, _mm256_shuffle_epi8(hp, shuf_h0), 0);
                const __m256i w = _mm256_or_si256(lo, hi);
                i0 = r8k4_mac(i0, w, xp + k4 * 16 + 0);
                i1 = r8k4_mac(i1, w, xp + k4 * 16 + 4);
                i2 = r8k4_mac(i2, w, xp + k4 * 16 + 8);
                i3 = r8k4_mac(i3, w, xp + k4 * 16 + 12);
                hp = _mm256_srli_epi64(hp, 16);
            }
        }
        const __m256 wd = _mm256_cvtph_ps(_mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_d_m0 + sb * 4)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_d_m4 + sb * 4))));
        const float* xs = xs_b4 + sb * 4;
        const int32_t* xz = xz_b4 + sb * 4;
        f0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(3.5f * static_cast<float>(xz[0]))), _mm256_mul_ps(wd, _mm256_set1_ps(xs[0])), f0);
        f1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(3.5f * static_cast<float>(xz[1]))), _mm256_mul_ps(wd, _mm256_set1_ps(xs[1])), f1);
        f2 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(i2), _mm256_set1_ps(3.5f * static_cast<float>(xz[2]))), _mm256_mul_ps(wd, _mm256_set1_ps(xs[2])), f2);
        f3 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(i3), _mm256_set1_ps(3.5f * static_cast<float>(xz[3]))), _mm256_mul_ps(wd, _mm256_set1_ps(xs[3])), f3);
    }
    _mm256_storeu_ps(y_b4_8 + 0 * M, f0);
    _mm256_storeu_ps(y_b4_8 + 1 * M, f1);
    _mm256_storeu_ps(y_b4_8 + 2 * M, f2);
    _mm256_storeu_ps(y_b4_8 + 3 * M, f3);
}

// ============================================================================
// Gosset E8 GFNI decoder
// ============================================================================
__attribute__((target("avx2,gfni")))
inline __m256i decode_e8_32w_gfni_vec(const uint8_t* e8_8bytes) {
    const __m256i X1_id    = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i X2_par   = _mm256_set1_epi64x(static_cast<int64_t>(0x7F40201008040201ULL));
    const __m256i shuf_p1  = _mm256_setr_epi8(
        -1,-1,-1,-1,-1, 1,-1,-1,  -1,-1,-1,-1,-1, 3,-1,-1,
        -1,-1,-1,-1,-1, 5,-1,-1,  -1,-1,-1,-1,-1, 7,-1,-1);
    const __m256i shuf_rp0 = _mm256_setr_epi8(
         0,0,0,0,0,0,0,0,  2,2,2,2,2,2,2,2,  4,4,4,4,4,4,4,4,  6,6,6,6,6,6,6,6);
    int64_t q;
    std::memcpy(&q, e8_8bytes, 8);
    const __m256i raw     = _mm256_set1_epi64x(q);
    const __m256i A1      = _mm256_shuffle_epi8(raw, shuf_p1);
    const __m256i rep_wp0 = _mm256_shuffle_epi8(raw, shuf_rp0);
    const __m256i y_bit2  = _mm256_gf2p8affine_epi64_epi8(X1_id, A1, 0);
    const __m256i y_bit1  = _mm256_and_si256(_mm256_gf2p8affine_epi64_epi8(X2_par, rep_wp0, 0), _mm256_set1_epi8(0x02));
    const __m256i offset  = _mm256_blendv_epi8(_mm256_set1_epi16(0x0002), _mm256_set1_epi8(0x01), rep_wp0);
    return _mm256_add_epi8(_mm256_or_si256(y_bit2, y_bit1), offset);
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemv_e8_gfni_rows(const uint8_t* packed_w, const int8_t* x_q8_rot,
                       float x_scale, const int32_t* x_sumq128,
                       float* y, size_t m_begin, size_t m_end, size_t K) {
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    const size_t rb = n_full * 34 + (has_tail ? 18 : 0);
    for (size_t m = m_begin; m < m_end; ++m) {
        const uint8_t* row = packed_w + m * rb;
        float sum = 0.0f;
        for (size_t b = 0; b < n_full; ++b) {
            uint16_t dh;
            std::memcpy(&dh, row + b * 34, 2);
            const float wd = _cvtsh_ss(dh);
            const uint8_t* p = row + b * 34 + 2;
            __m256i acc = _mm256_setzero_si256();
            for (int h = 0; h < 4; ++h) {
                const __m256i w = decode_e8_32w_gfni_vec(p + h * 8);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8_rot + b * 128 + h * 32));
                acc = _mm256_dpbusd_avx_epi32(acc, w, x);
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            sum += wd * static_cast<float>(_mm_cvtsi128_si32(s) - 4 * x_sumq128[b]);
        }
        if (has_tail) {
            const uint8_t* tp = row + n_full * 34;
            uint16_t dh;
            std::memcpy(&dh, tp, 2);
            const float wd = _cvtsh_ss(dh);
            __m256i acc = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const __m256i w = decode_e8_32w_gfni_vec(tp + 2 + h * 8);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8_rot + n_full * 128 + h * 32));
                acc = _mm256_dpbusd_avx_epi32(acc, w, x);
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            sum += wd * static_cast<float>(_mm_cvtsi128_si32(s) - 4 * x_sumq128[n_full]);
        }
        y[m] = sum * x_scale;
    }
}
#endif // KETTLE_HAS_GFNI_VNNI_INTRINSIC

// ============================================================================
// WHT-64 & Gosset E8 Comet Lake AVX2
// ============================================================================
__attribute__((always_inline, target("avx2")))
inline __m256i fwht_intra_ymm_epi16(__m256i a, __m256i shuf_swap16) {
    __m256i sw = _mm256_permute2x128_si256(a, a, 0x01);
    a = _mm256_blend_epi32(_mm256_add_epi16(a, sw), _mm256_sub_epi16(sw, a), 0xF0);
    sw = _mm256_shuffle_epi32(a, 0x4E);
    a = _mm256_blend_epi32(_mm256_add_epi16(a, sw), _mm256_sub_epi16(sw, a), 0xCC);
    sw = _mm256_shuffle_epi32(a, 0xB1);
    a = _mm256_blend_epi32(_mm256_add_epi16(a, sw), _mm256_sub_epi16(sw, a), 0xAA);
    sw = _mm256_shuffle_epi8(a, shuf_swap16);
    return _mm256_blend_epi16(_mm256_add_epi16(a, sw), _mm256_sub_epi16(sw, a), 0xAA);
}

__attribute__((always_inline, target("avx2")))
inline __m256 fwht_intra_ymm_ps(__m256 a) {
    __m256 sw = _mm256_permute2f128_ps(a, a, 0x01);
    a = _mm256_blend_ps(_mm256_add_ps(a, sw), _mm256_sub_ps(sw, a), 0xF0);
    sw = _mm256_permute_ps(a, 0x4E);
    a = _mm256_blend_ps(_mm256_add_ps(a, sw), _mm256_sub_ps(sw, a), 0xCC);
    sw = _mm256_permute_ps(a, 0xB1);
    return _mm256_blend_ps(_mm256_add_ps(a, sw), _mm256_sub_ps(sw, a), 0xAA);
}

__attribute__((target("avx2")))
inline __m256i decode_e8_32w_cometlake_vec(const uint8_t* e8_8bytes) {
    const __m256i bit_masks = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i par_lut16 = _mm256_setr_epi8(
        0,2,2,0, 2,0,0,2, 2,0,0,2, 0,2,2,0,  0,2,2,0, 2,0,0,2, 2,0,0,2, 0,2,2,0);
    const __m256i shuf_rp1  = _mm256_setr_epi8(
        1,1,1,1,1,1,1,1,  3,3,3,3,3,3,3,3,  5,5,5,5,5,5,5,5,  7,7,7,7,7,7,7,7);
    const __m256i shuf_rp0  = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0,  2,2,2,2,2,2,2,2,  4,4,4,4,4,4,4,4,  6,6,6,6,6,6,6,6);
    int64_t q;
    std::memcpy(&q, e8_8bytes, 8);
    const __m256i raw     = _mm256_set1_epi64x(q);
    const __m256i rep_wp1 = _mm256_shuffle_epi8(raw, shuf_rp1);
    const __m256i rep_wp0 = _mm256_shuffle_epi8(raw, shuf_rp0);
    const __m256i y_bit2  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep_wp1, bit_masks), bit_masks), _mm256_set1_epi8(0x04));
    const __m256i y_b1_06 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep_wp0, bit_masks), bit_masks), _mm256_set1_epi8(0x02));
    const __m256i wp0_7b  = _mm256_and_si256(rep_wp0, _mm256_set1_epi8(0x7F));
    const __m256i par_7   = _mm256_xor_si256(
        _mm256_shuffle_epi8(par_lut16, _mm256_and_si256(wp0_7b, _mm256_set1_epi8(0x0F))),
        _mm256_shuffle_epi8(par_lut16, _mm256_and_si256(_mm256_srli_epi16(wp0_7b, 4), _mm256_set1_epi8(0x07))));
    const __m256i y_bit1  = _mm256_blendv_epi8(y_b1_06, par_7, _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL)));
    const __m256i offset  = _mm256_blendv_epi8(_mm256_set1_epi16(0x0002), _mm256_set1_epi8(0x01), rep_wp0);
    return _mm256_add_epi8(_mm256_or_si256(y_bit2, y_bit1), offset);
}

__attribute__((target("avx2,fma,f16c")))
void gemv_e8_avx2_rows(const uint8_t* packed_w, const int8_t* x_q8_rot,
                       float x_scale, const int32_t* x_sumq128,
                       float* y, size_t m_begin, size_t m_end, size_t K) {
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    const size_t rb = n_full * 34 + (has_tail ? 18 : 0);
    const __m256i one16 = _mm256_set1_epi16(1);
    for (size_t m = m_begin; m < m_end; ++m) {
        const uint8_t* row = packed_w + m * rb;
        float sum = 0.0f;
        for (size_t b = 0; b < n_full; ++b) {
            uint16_t dh;
            std::memcpy(&dh, row + b * 34, 2);
            const float wd = _cvtsh_ss(dh);
            const uint8_t* p = row + b * 34 + 2;
            __m256i acc = _mm256_setzero_si256();
            for (int h = 0; h < 4; ++h) {
                const __m256i w = decode_e8_32w_cometlake_vec(p + h * 8);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8_rot + b * 128 + h * 32));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), one16));
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            sum += wd * static_cast<float>(_mm_cvtsi128_si32(s) - 4 * x_sumq128[b]);
        }
        if (has_tail) {
            const uint8_t* tp = row + n_full * 34;
            uint16_t dh;
            std::memcpy(&dh, tp, 2);
            const float wd = _cvtsh_ss(dh);
            __m256i acc = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const __m256i w = decode_e8_32w_cometlake_vec(tp + 2 + h * 8);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8_rot + n_full * 128 + h * 32));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), one16));
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            sum += wd * static_cast<float>(_mm_cvtsi128_si32(s) - 4 * x_sumq128[n_full]);
        }
        y[m] = sum * x_scale;
    }
}

// ============================================================================
// Astra's TC64-3 AVX2 decoder + dot64
// ============================================================================
__attribute__((always_inline, target("avx2")))
inline __m128i tc64_decode16_avx2(__m256i e) {
    const __m256i z = _mm256_and_si256(_mm256_mullo_epi16(e, _mm256_set1_epi16(405)), _mm256_set1_epi16(1023));
    const __m256i j = _mm256_and_si256(
        _mm256_xor_si256(z, _mm256_xor_si256(_mm256_srli_epi16(z, 4), _mm256_srli_epi16(z, 6))),
        _mm256_set1_epi16(15));
    int64_t a, b;
    std::memcpy(&a, kTc64Lv, 8);
    std::memcpy(&b, kTc64Lv + 8, 8);
    const __m128i lut = _mm_set_epi64x(b, a);
    return _mm_shuffle_epi8(lut, _mm_packus_epi16(_mm256_castsi256_si128(j), _mm256_extracti128_si256(j, 1)));
}

__attribute__((target("avx2")))
void unpack_tc64_block_avx2_impl(const uint8_t* p16, int8_t* out64) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    __m256i w = _mm256_cvtepu8_epi16(b);
    w = _mm256_or_si256(w, _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_slli_si128(b, 1)), 8));
    const __m128i a = tc64_decode16_avx2(_mm256_srli_epi16(w, 6));
    const __m128i c = tc64_decode16_avx2(_mm256_srli_epi16(w, 4));
    const __m128i d = tc64_decode16_avx2(_mm256_srli_epi16(w, 2));
    const __m128i e = tc64_decode16_avx2(w);
    const __m128i l = _mm_unpacklo_epi8(a, c);
    const __m128i h = _mm_unpackhi_epi8(a, c);
    const __m128i u = _mm_unpacklo_epi8(d, e);
    const __m128i v = _mm_unpackhi_epi8(d, e);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 +  0), _mm_unpacklo_epi16(l, u));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 16), _mm_unpackhi_epi16(l, u));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 32), _mm_unpacklo_epi16(h, v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out64 + 48), _mm_unpackhi_epi16(h, v));
}

__attribute__((target("avx2")))
void gemv_tc64_avx2_rows(const uint8_t* packed_w, const int16_t* x_wht16,
                         float x_scale, float* y, size_t m_begin, size_t m_end, size_t K) {
    const size_t G  = K / 64;
    const size_t sb = (3 * G + 7) / 8;
    const size_t rb = 2 + G * 16 + sb;
    for (size_t m = m_begin; m < m_end; ++m) {
        const uint8_t* row = packed_w + m * rb;
        uint16_t rms_h;
        std::memcpy(&rms_h, row, 2);
        const float row_rms = fp16_to_fp32(rms_h);
        const uint8_t* data   = row + 2;
        const uint8_t* scales = data + G * 16;
        int64_t total = 0;
        alignas(32) int8_t w[64];
        for (size_t g = 0; g < G; ++g) {
            const size_t i = (3 * g) / 8;
            uint32_t z = scales[i];
            if (i + 1 < sb) z |= static_cast<uint32_t>(scales[i + 1]) << 8;
            const uint32_t code = (z >> ((3 * g) % 8)) & 7u;
            const int32_t mult = kTc64Mult[code];
            unpack_tc64_block_avx2_impl(data + 16 * g, w);
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 64; k += 16) {
                const __m256i wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k)));
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_wht16 + g * 64 + k));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv, xv));
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            total += static_cast<int64_t>(mult) * static_cast<int64_t>(_mm_cvtsi128_si32(s));
        }
        y[m] = static_cast<float>(static_cast<double>(total) * static_cast<double>(row_rms) * static_cast<double>(x_scale) / 2048.0);
    }
}

#endif // __x86_64__

// ============================================================================
// Scalar WHT-64 + Gosset E8 encoder/decoder + TC64-3 encoder/decoder
// ============================================================================
template <class T>
void fwht64_scalar(T* x) {
    for (int h = 1; h < 64; h *= 2) {
        for (int i = 0; i < 64; ++i) {
            if (!(i & h)) {
                T a = x[i], b = x[i + h];
                x[i] = static_cast<T>(a + b);
                x[i + h] = static_cast<T>(a - b);
            }
        }
    }
}

// Encode 8D vector against fixed coset c in {0,1} and scale d using O(8) Wagner parity repair.
double encode_e8_vec8_coset(const float v[8], float d, int c, uint8_t& out_p0, uint8_t& out_p1) {
    const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int k_best[8]{}, k_alt[8]{};
    float pen[8]{};
    double err = 0.0;
    int parity = 0;

    for (int j = 0; j < 8; ++j) {
        const int off = c ? 1 : ((j & 1) ? 0 : 2);
        const float t = v[j] * inv_d;
        int best_k = 0;
        float best_e = std::numeric_limits<float>::max();
        for (int k = 0; k < 4; ++k) {
            const float z = static_cast<float>(off + 2 * k - 4);
            const float e = (t - z) * (t - z);
            if (e < best_e) { best_e = e; best_k = k; }
        }
        // Best alternative with flipped LSB (k & 1)
        const int want_lsb = (best_k & 1) ^ 1;
        int alt_k = want_lsb;
        float alt_e = std::numeric_limits<float>::max();
        for (int k = 0; k < 4; ++k) {
            if ((k & 1) != want_lsb) continue;
            const float z = static_cast<float>(off + 2 * k - 4);
            const float e = (t - z) * (t - z);
            if (e < alt_e) { alt_e = e; alt_k = k; }
        }
        k_best[j] = best_k;
        k_alt[j]  = alt_k;
        pen[j]    = alt_e - best_e;
        parity   ^= (best_k & 1);
        err      += static_cast<double>(best_e);
    }
    if (parity) {
        int jm = 0;
        for (int j = 1; j < 8; ++j) {
            if (pen[j] < pen[jm]) jm = j;
        }
        err += static_cast<double>(pen[jm]);
        k_best[jm] = k_alt[jm];
    }
    uint8_t p0 = static_cast<uint8_t>(c ? 0x80u : 0x00u);
    uint8_t p1 = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < 7 && (k_best[j] & 1)) p0 |= static_cast<uint8_t>(1u << j);
        if (k_best[j] & 2) p1 |= static_cast<uint8_t>(1u << j);
    }
    out_p0 = p0;
    out_p1 = p1;
    return err * static_cast<double>(d) * static_cast<double>(d);
}

void encode_e8_block(const float* x, size_t n_w, uint8_t* dst) {
    // n_w is 128 or 64
    double ss = 0.0;
    for (size_t i = 0; i < n_w; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float rms = static_cast<float>(std::sqrt(ss / static_cast<double>(n_w)));
    static constexpr float kMults[6] = {0.38f, 0.50f, 0.62f, 0.76f, 0.92f, 1.15f};
    double best_err = std::numeric_limits<double>::max();
    uint16_t best_d = 0;
    std::array<uint8_t, 32> best_codes{};
    const size_t n_vec = n_w / 8;

    for (float mult : kMults) {
        const uint16_t dh = fp32_to_fp16(std::max(rms * mult, 1e-6f));
        const float d = fp16_to_fp32(dh);
        double err = 0.0;
        std::array<uint8_t, 32> codes{};
        for (size_t v = 0; v < n_vec; ++v) {
            uint8_t p0_0 = 0, p1_0 = 0, p0_1 = 0, p1_1 = 0;
            const double e0 = encode_e8_vec8_coset(x + v * 8, d, 0, p0_0, p1_0);
            const double e1 = encode_e8_vec8_coset(x + v * 8, d, 1, p0_1, p1_1);
            if (e0 <= e1) {
                err += e0; codes[v * 2 + 0] = p0_0; codes[v * 2 + 1] = p1_0;
            } else {
                err += e1; codes[v * 2 + 0] = p0_1; codes[v * 2 + 1] = p1_1;
            }
        }
        if (err < best_err) {
            best_err = err;
            best_d = dh;
            best_codes = codes;
        }
    }
    std::memcpy(dst, &best_d, 2);
    std::memcpy(dst + 2, best_codes.data(), n_vec * 2);
}

// TC64-3 Viterbi encoder (256 states, 1024 edges per step)
double encode_tc64_block(const float* x, float s, uint8_t* dst16) {
    float cost[256], next[256], book[1024];
    uint8_t back[64][256];
    for (int i = 0; i < 1024; ++i) book[i] = static_cast<float>(kTc64Lv[encode_tc64_idx(static_cast<uint32_t>(i))]) * s / 32.0f;
    std::fill_n(cost, 256, 1e30f);
    cost[0] = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float xi = x[i];
        for (int j = 0; j < 256; ++j) {
            float best = 1e30f;
            int arg = 0;
            for (int k = 0; k < 4; ++k) {
                const int e = j + 256 * k;
                const float d = xi - book[e];
                const float v = cost[e >> 2] + d * d;
                if (v < best) { best = v; arg = e >> 2; }
            }
            next[j] = best;
            back[i][j] = static_cast<uint8_t>(arg);
        }
        std::copy_n(next, 256, cost);
    }
    int j = static_cast<int>(std::min_element(cost, cost + 256) - cost);
    uint8_t packed[16]{};
    for (int i = 63; i >= 0; --i) {
        packed[i / 4] |= static_cast<uint8_t>((j & 3) << (6 - 2 * (i % 4)));
        j = back[i][j];
    }
    std::memcpy(dst16, packed, 16);
    uint32_t e = 0;
    double mse = 0.0;
    for (int i = 0; i < 64; ++i) {
        e = ((e << 2) | ((packed[i / 4] >> (6 - 2 * (i % 4))) & 3u)) & 1023u;
        const double d = static_cast<double>(x[i]) - static_cast<double>(book[e]);
        mse += d * d;
    }
    return mse;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

void pack_act_r8k4(const float* x, size_t B, size_t K, int32_t /*zp*/, ActTileR8K4& out) {
    assert(K % 64 == 0);
    const size_t nblk64 = K / 64;
    out.K = K;
    out.B = B;
    out.xq.assign(B * K, 0);
    out.xs.assign(nblk64 * B, 0.0f);
    out.xzp.assign(nblk64 * B, 0);
    for (size_t b = 0; b < nblk64; ++b) {
        for (size_t t = 0; t < B; ++t) {
            const float* xt = x + t * K + b * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(xt[i]));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int32_t sum_q = 0;
            int8_t* dst_base = out.xq.data() + b * 64 * B;
            for (int i = 0; i < 64; ++i) {
                const int q = std::clamp(static_cast<int>(std::lrintf(xt[i] * inv)), -127, 127);
                sum_q += q;
                const size_t s = static_cast<size_t>(i / 4);
                const size_t c = static_cast<size_t>(i % 4);
                dst_base[s * 4 * B + 4 * t + c] = static_cast<int8_t>(q);
            }
            out.xs[b * B + t]  = sc;
            out.xzp[b * B + t] = sum_q; // caller multiplies by format zp!
        }
    }
}

size_t packed_r8k4_bytes(TileFormat fmt, size_t M, size_t K) {
    assert(M % 8 == 0 && K % 64 == 0);
    return (M / 8) * r8k4_single_tile_bytes(K, tile_group_k(fmt), tile_step(fmt));
}

void quantize_pack_r8k4(TileFormat fmt, const float* w_fp32, size_t M, size_t K, uint8_t* dst) {
    assert(M % 8 == 0 && K % 64 == 0);
    const size_t G     = tile_group_k(fmt);
    const size_t step  = tile_step(fmt);
    const size_t nblk64 = K / 64;
    uint8_t* p = dst;

    for (size_t m = 0; m < M; m += 8) {
        for (size_t b = 0; b < nblk64; ) {
            const size_t cur_g = ((K - b * 64) >= G) ? G : 64;
            const size_t cur_n64 = cur_g / 64;
            float d[8]{}, inv_d[8]{};
            for (int r = 0; r < 8; ++r) {
                const float* wr = w_fp32 + (m + r) * K + b * 64;
                float amax = 0.0f;
                for (size_t k = 0; k < cur_g; ++k) amax = std::max(amax, std::fabs(wr[k]));
                const float max_lv = (fmt == TileFormat::KQ3S_64) ? 7.0f
                                   : (fmt == TileFormat::KQ3C_64) ? 57.0f : 31.0f;
                const uint16_t dh = fp32_to_fp16(amax / max_lv);
                std::memcpy(p + r * 2, &dh, 2);
                d[r] = fp16_to_fp32(dh);
                inv_d[r] = (d[r] > 0.0f) ? (1.0f / d[r]) : 0.0f;
            }
            p += 16;

            for (size_t s = 0; s < cur_g / 4; ++s) {
                std::memset(p, 0, step);
                for (int r = 0; r < 8; ++r) {
                    const float* wr = w_fp32 + (m + r) * K + b * 64 + s * 4;
                    for (int j = 0; j < 4; ++j) {
                        const float v = wr[j];
                        if (fmt == TileFormat::KQ3S_64) {
                            const int c = std::clamp(static_cast<int>(std::lrintf((v * inv_d[r] + 7.0f) * 0.5f)), 0, 7);
                            p[j]     |= static_cast<uint8_t>((c & 1) << r);
                            p[4 + j] |= static_cast<uint8_t>(((c >> 1) & 1) << r);
                            p[8 + j] |= static_cast<uint8_t>(((c >> 2) & 1) << r);
                        } else if (fmt == TileFormat::KQ3C_64) {
                            int best_c = 0;
                            float best_e = std::numeric_limits<float>::max();
                            for (int c = 0; c < 8; ++c) {
                                const float diff = v - d[r] * static_cast<float>(kKq3cLevel[c]);
                                if (diff * diff < best_e) { best_e = diff * diff; best_c = c; }
                            }
                            p[j]     |= static_cast<uint8_t>((best_c & 1) << r);
                            p[4 + j] |= static_cast<uint8_t>(((best_c >> 1) & 1) << r);
                            p[8 + j] |= static_cast<uint8_t>(((best_c >> 2) & 1) << r);
                        } else {
                            int best_c = 0;
                            float best_e = std::numeric_limits<float>::max();
                            for (int c = 0; c < 4; ++c) {
                                const float diff = v - d[r] * static_cast<float>(kKq2Level[c]);
                                if (diff * diff < best_e) { best_e = diff * diff; best_c = c; }
                            }
                            p[r] |= static_cast<uint8_t>(best_c << (2 * j));
                        }
                    }
                }
                p += step;
            }
            b += cur_n64;
        }
    }
}

void gemm_r8k4(TileFormat fmt, KernelBackend backend,
               const uint8_t* packed_w, const ActTileR8K4& act,
               float* y, size_t M, size_t K, size_t B,
               HybridPool* pool, bool prefill_mode) {
    assert(M % 8 == 0 && K % 64 == 0);
    const KernelBackend chosen = resolve_kernel_backend(backend);

    // Slice B=8 into two contiguous B=4 sweeps once before parallel dispatch.
    std::vector<int8_t> xqA, xqB;
    std::vector<float> xsA, xsB;
    std::vector<int32_t> zpA, zpB;
    const int8_t* pxqA = act.xq.data();
    const float*  pxsA = act.xs.data();
    const int32_t* pzpA = act.xzp.data();
    const int8_t* pxqB = nullptr;
    const float*  pxsB = nullptr;
    const int32_t* pzpB = nullptr;

    if (B == 8) {
        const size_t nblk64 = K / 64;
        xqA.resize(4 * K); xqB.resize(4 * K);
        xsA.resize(4 * nblk64); xsB.resize(4 * nblk64);
        zpA.resize(4 * nblk64); zpB.resize(4 * nblk64);
        for (size_t b = 0; b < nblk64; ++b) {
            for (int s = 0; s < 16; ++s) {
                std::memcpy(xqA.data() + b * 256 + s * 16, act.xq.data() + b * 512 + s * 32, 16);
                std::memcpy(xqB.data() + b * 256 + s * 16, act.xq.data() + b * 512 + s * 32 + 16, 16);
            }
            std::memcpy(xsA.data() + b * 4, act.xs.data() + b * 8, 4 * sizeof(float));
            std::memcpy(xsB.data() + b * 4, act.xs.data() + b * 8 + 4, 4 * sizeof(float));
            std::memcpy(zpA.data() + b * 4, act.xzp.data() + b * 8, 4 * sizeof(int32_t));
            std::memcpy(zpB.data() + b * 4, act.xzp.data() + b * 8 + 4, 4 * sizeof(int32_t));
        }
        pxqA = xqA.data(); pxsA = xsA.data(); pzpA = zpA.data();
        pxqB = xqB.data(); pxsB = xsB.data(); pzpB = zpB.data();
    }

    auto run_range = [&](size_t mb, size_t me, int worker_idx) {
#if defined(__x86_64__) || defined(_M_X64)
        // Zero-byte DDR4 bank-group cyclic strip-start skew (S = 29 tiles)
        // breaks lockstep Channel/BG/Bank collisions across 4P/6P workers.
        const size_t n_tiles = (me > mb) ? ((me - mb) / 8) : 0;
        if (n_tiles > 1 && pool != nullptr) {
            const size_t skew = (static_cast<size_t>(std::max(0, worker_idx)) * 29u) % n_tiles;
            const size_t mid = mb + skew * 8;
            auto run_sub = [&](size_t s0, size_t s1) {
                if (s0 >= s1) return;
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
                if (chosen == KernelBackend::GfniVnni && (B == 1 || B == 2 || B == 4 || B == 8)) {
                    gemm_r8k4_gfni_rows(fmt, packed_w, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, s0, s1, M, K, B);
                    return;
                }
#endif
                if (chosen == KernelBackend::Avx2Fma && (B == 1 || B == 2 || B == 4 || B == 8)) {
                    gemm_r8k4_avx2_rows(fmt, packed_w, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, s0, s1, M, K, B);
                    return;
                }
                gemm_r8k4_scalar_rows(fmt, packed_w, act, y, s0, s1, M, K, B);
            };
            run_sub(mid, me);
            run_sub(mb, mid);
            return;
        }
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        if (chosen == KernelBackend::GfniVnni && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_r8k4_gfni_rows(fmt, packed_w, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, mb, me, M, K, B);
            return;
        }
#endif
        if (chosen == KernelBackend::Avx2Fma && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_r8k4_avx2_rows(fmt, packed_w, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, mb, me, M, K, B);
            return;
        }
#else
        (void)worker_idx;
#endif
        gemm_r8k4_scalar_rows(fmt, packed_w, act, y, mb, me, M, K, B);
    };

    if (!pool) {
        run_range(0, M, 0);
    } else if (prefill_mode) {
        pool->dispatch_prefill(M, 8, run_range);
    } else {
        pool->dispatch_decode(M, 8, run_range);
    }
}

// ============================================================================
// Split Heterogeneous R4K4 (KQ3S_64 shared layout: 208 B per 8x64 => 104 B per 4x64)
// Per quad mq = m/4: [n_sb * 64B lo2][n_sb * 32B hi1][n_sb * 8B fp16 d]
// ============================================================================
size_t packed_r4k4_bytes(size_t M, size_t K) {
    assert(M % 4 == 0 && K % 64 == 0);
    return (M / 4) * (K / 64) * (64 + 32 + 8);
}

void quantize_pack_r4k4(const float* w_fp32, size_t M, size_t K, uint8_t* dst) {
    assert(M % 4 == 0 && K % 64 == 0);
    const size_t n_sb = K / 64;
    const size_t quad_bytes = n_sb * 104;
    for (size_t mq = 0; mq < M / 4; ++mq) {
        uint8_t* w_lo2 = dst + mq * quad_bytes;
        uint8_t* w_hi1 = w_lo2 + n_sb * 64;
        auto*    w_d   = reinterpret_cast<uint16_t*>(w_hi1 + n_sb * 32);
        std::memset(w_lo2, 0, n_sb * 96);

        for (size_t sb = 0; sb < n_sb; ++sb) {
            float d[4]{}, inv_d[4]{};
            for (int r = 0; r < 4; ++r) {
                const float* wr = w_fp32 + (mq * 4 + r) * K + sb * 64;
                float amax = 0.0f;
                for (int k = 0; k < 64; ++k) amax = std::max(amax, std::fabs(wr[k]));
                const uint16_t dh = fp32_to_fp16(amax / 3.5f);
                w_d[sb * 4 + r] = dh;
                d[r] = fp16_to_fp32(dh);
                inv_d[r] = (d[r] > 0.0f) ? (1.0f / d[r]) : 0.0f;
            }
            for (int g = 0; g < 4; ++g) {
                uint8_t* p2 = w_lo2 + (sb * 4 + g) * 16;
                uint8_t* hp = w_hi1 + (sb * 4 + g) * 8;
                for (int k4 = 0; k4 < 4; ++k4) {
                    for (int r = 0; r < 4; ++r) {
                        const float* wr = w_fp32 + (mq * 4 + r) * K + sb * 64 + g * 16 + k4 * 4;
                        for (int c = 0; c < 4; ++c) {
                            const int q = std::clamp(static_cast<int>(std::lrintf(wr[c] * inv_d[r] + 3.5f)), 0, 7);
                            p2[r * 4 + c] |= static_cast<uint8_t>((q & 3) << (2 * k4));
                            if (q & 4) {
                                const int qh = r / 2;
                                const int bit = (r % 2) * 4 + c;
                                hp[k4 * 2 + qh] |= static_cast<uint8_t>(1u << bit);
                            }
                        }
                    }
                }
            }
        }
    }
}

void gemm_r4k4_kq3s_pcore_ref(const uint8_t* packed_w, const ActTileR8K4& act, float* y,
                              size_t m0, size_t M, size_t K, size_t B) {
    const size_t n_sb = K / 64;
    const size_t qb   = n_sb * 104;
#if (defined(__x86_64__) || defined(_M_X64)) && KETTLE_HAS_GFNI_VNNI_INTRINSIC
    if (B == 4 && (m0 % 8 == 0) && m0 + 8 <= M && resolve_kernel_backend(KernelBackend::Auto) == KernelBackend::GfniVnni) {
        const uint8_t* q0 = packed_w + (m0 / 4) * qb;
        const uint8_t* q1 = q0 + qb;
        gemm_pcore_r8b4_kq3_ymm_impl(
            q0, q1,
            q0 + n_sb * 64, q1 + n_sb * 64,
            reinterpret_cast<const uint16_t*>(q0 + n_sb * 96),
            reinterpret_cast<const uint16_t*>(q1 + n_sb * 96),
            act.xq.data(), act.xs.data(), act.xzp.data(), y + m0, M, K);
        return;
    }
#endif
    // Scalar reference for any B / platform
    const uint8_t* q = packed_w + (m0 / 4) * qb;
    const size_t n_rows = std::min<size_t>(8, M - m0);
    for (size_t rr = 0; rr < n_rows; rr += 4) {
        const uint8_t* w_lo2 = q + (rr / 4) * qb;
        const uint8_t* w_hi1 = w_lo2 + n_sb * 64;
        const auto*    w_d   = reinterpret_cast<const uint16_t*>(w_hi1 + n_sb * 32);
        for (size_t t = 0; t < B; ++t) {
            float acc[4]{};
            for (size_t sb = 0; sb < n_sb; ++sb) {
                int32_t dot[4]{};
                for (int g = 0; g < 4; ++g) {
                    const uint8_t* p2 = w_lo2 + (sb * 4 + g) * 16;
                    const uint8_t* hp = w_hi1 + (sb * 4 + g) * 8;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int8_t* xp = act.xq.data() + (sb * 16 + g * 4 + k4) * 4 * B + 4 * t;
                        for (int r = 0; r < 4; ++r) {
                            const int qh = r / 2;
                            for (int c = 0; c < 4; ++c) {
                                const int lo = (p2[r * 4 + c] >> (2 * k4)) & 3;
                                const int hi = (hp[k4 * 2 + qh] >> ((r % 2) * 4 + c)) & 1;
                                dot[r] += (lo | (hi << 2)) * static_cast<int32_t>(xp[c]);
                            }
                        }
                    }
                }
                const float xs = act.xs[sb * B + t];
                const float xz = 3.5f * static_cast<float>(act.xzp[sb * B + t]);
                for (int r = 0; r < 4; ++r) {
                    acc[r] += (static_cast<float>(dot[r]) - xz) * fp16_to_fp32(w_d[sb * 4 + r]) * xs;
                }
            }
            for (int r = 0; r < 4; ++r) y[t * M + m0 + rr + r] = acc[r];
        }
    }
}

void gemm_r4k4_kq3s_ecore_xmm(const uint8_t* packed_w, const ActTileR8K4& act, float* y,
                              size_t m0, size_t M, size_t K, size_t B) {
    assert(B >= 2);
    const size_t n_sb = K / 64;
    const size_t qb   = n_sb * 104;
    const uint8_t* w_lo2 = packed_w + (m0 / 4) * qb;
    const uint8_t* w_hi1 = w_lo2 + n_sb * 64;
    const auto*    w_d   = reinterpret_cast<const uint16_t*>(w_hi1 + n_sb * 32);

#if (defined(__x86_64__) || defined(_M_X64)) && KETTLE_HAS_GFNI_VNNI_INTRINSIC
    if (resolve_kernel_backend(KernelBackend::Auto) == KernelBackend::GfniVnni) {
        // De-interleave token 0 & 1 from K4 layout into linear [K] once per call.
        std::vector<int8_t> x0(K), x1(K);
        std::vector<float>  xs0(n_sb), xs1(n_sb);
        std::vector<int32_t> xz0(n_sb), xz1(n_sb);
        for (size_t sb = 0; sb < n_sb; ++sb) {
            xs0[sb] = act.xs[sb * B + 0]; xs1[sb] = act.xs[sb * B + 1];
            xz0[sb] = act.xzp[sb * B + 0]; xz1[sb] = act.xzp[sb * B + 1];
            for (int s = 0; s < 16; ++s) {
                std::memcpy(x0.data() + sb * 64 + s * 4, act.xq.data() + (sb * 16 + s) * 4 * B + 0, 4);
                std::memcpy(x1.data() + sb * 64 + s * 4, act.xq.data() + (sb * 16 + s) * 4 * B + 4, 4);
            }
        }
        gemm_ecore_r4b2_kq3_xmm_impl(w_lo2, w_hi1, w_d, x0.data(), x1.data(),
                                     xs0.data(), xs1.data(), xz0.data(), xz1.data(),
                                     y + m0, y + M + m0, K);
        return;
    }
#endif
    // Scalar fallback for 4 rows x 2 tokens
    for (size_t t = 0; t < 2; ++t) {
        float acc[4]{};
        for (size_t sb = 0; sb < n_sb; ++sb) {
            int32_t dot[4]{};
            for (int g = 0; g < 4; ++g) {
                const uint8_t* p2 = w_lo2 + (sb * 4 + g) * 16;
                const uint8_t* hp = w_hi1 + (sb * 4 + g) * 8;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int8_t* xp = act.xq.data() + (sb * 16 + g * 4 + k4) * 4 * B + 4 * t;
                    for (int r = 0; r < 4; ++r) {
                        const int qh = r / 2;
                        for (int c = 0; c < 4; ++c) {
                            const int lo = (p2[r * 4 + c] >> (2 * k4)) & 3;
                            const int hi = (hp[k4 * 2 + qh] >> ((r % 2) * 4 + c)) & 1;
                            dot[r] += (lo | (hi << 2)) * static_cast<int32_t>(xp[c]);
                        }
                    }
                }
            }
            const float xs = act.xs[sb * B + t];
            const float xz = 3.5f * static_cast<float>(act.xzp[sb * B + t]);
            for (int r = 0; r < 4; ++r) {
                acc[r] += (static_cast<float>(dot[r]) - xz) * fp16_to_fp32(w_d[sb * 4 + r]) * xs;
            }
        }
        for (int r = 0; r < 4; ++r) y[t * M + m0 + r] = acc[r];
    }
}

// ============================================================================
// WHT-64 + KLAT_E8_GOSSET
// ============================================================================
void fwht64_fp32_avx2(const float* in, const float* signs_scaled, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (resolve_kernel_backend(KernelBackend::Auto) != KernelBackend::Scalar) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(in +  0), _mm256_loadu_ps(signs_scaled +  0));
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(in +  8), _mm256_loadu_ps(signs_scaled +  8));
        __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(in + 16), _mm256_loadu_ps(signs_scaled + 16));
        __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(in + 24), _mm256_loadu_ps(signs_scaled + 24));
        __m256 v4 = _mm256_mul_ps(_mm256_loadu_ps(in + 32), _mm256_loadu_ps(signs_scaled + 32));
        __m256 v5 = _mm256_mul_ps(_mm256_loadu_ps(in + 40), _mm256_loadu_ps(signs_scaled + 40));
        __m256 v6 = _mm256_mul_ps(_mm256_loadu_ps(in + 48), _mm256_loadu_ps(signs_scaled + 48));
        __m256 v7 = _mm256_mul_ps(_mm256_loadu_ps(in + 56), _mm256_loadu_ps(signs_scaled + 56));
        __m256 t;
        t = _mm256_add_ps(v0, v4); v4 = _mm256_sub_ps(v0, v4); v0 = t;
        t = _mm256_add_ps(v1, v5); v5 = _mm256_sub_ps(v1, v5); v1 = t;
        t = _mm256_add_ps(v2, v6); v6 = _mm256_sub_ps(v2, v6); v2 = t;
        t = _mm256_add_ps(v3, v7); v7 = _mm256_sub_ps(v3, v7); v3 = t;
        t = _mm256_add_ps(v0, v2); v2 = _mm256_sub_ps(v0, v2); v0 = t;
        t = _mm256_add_ps(v1, v3); v3 = _mm256_sub_ps(v1, v3); v1 = t;
        t = _mm256_add_ps(v4, v6); v6 = _mm256_sub_ps(v4, v6); v4 = t;
        t = _mm256_add_ps(v5, v7); v7 = _mm256_sub_ps(v5, v7); v5 = t;
        t = _mm256_add_ps(v0, v1); v1 = _mm256_sub_ps(v0, v1); v0 = t;
        t = _mm256_add_ps(v2, v3); v3 = _mm256_sub_ps(v2, v3); v2 = t;
        t = _mm256_add_ps(v4, v5); v5 = _mm256_sub_ps(v4, v5); v4 = t;
        t = _mm256_add_ps(v6, v7); v7 = _mm256_sub_ps(v6, v7); v6 = t;
        _mm256_storeu_ps(out +  0, fwht_intra_ymm_ps(v0));
        _mm256_storeu_ps(out +  8, fwht_intra_ymm_ps(v1));
        _mm256_storeu_ps(out + 16, fwht_intra_ymm_ps(v2));
        _mm256_storeu_ps(out + 24, fwht_intra_ymm_ps(v3));
        _mm256_storeu_ps(out + 32, fwht_intra_ymm_ps(v4));
        _mm256_storeu_ps(out + 40, fwht_intra_ymm_ps(v5));
        _mm256_storeu_ps(out + 48, fwht_intra_ymm_ps(v6));
        _mm256_storeu_ps(out + 56, fwht_intra_ymm_ps(v7));
        return;
    }
#endif
    for (int i = 0; i < 64; ++i) out[i] = in[i] * signs_scaled[i];
    fwht64_scalar(out);
}

void fwht64_int16_avx2(const int8_t* in, const int8_t* signs_pm1, int16_t* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (resolve_kernel_backend(KernelBackend::Auto) != KernelBackend::Scalar) {
        const __m256i x01 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in +  0)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(signs_pm1 +  0)));
        const __m256i x23 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 32)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(signs_pm1 + 32)));
        __m256i v0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x01));
        __m256i v1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x01, 1));
        __m256i v2 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x23));
        __m256i v3 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x23, 1));
        __m256i t;
        t = _mm256_add_epi16(v0, v2); v2 = _mm256_sub_epi16(v0, v2); v0 = t;
        t = _mm256_add_epi16(v1, v3); v3 = _mm256_sub_epi16(v1, v3); v1 = t;
        t = _mm256_add_epi16(v0, v1); v1 = _mm256_sub_epi16(v0, v1); v0 = t;
        t = _mm256_add_epi16(v2, v3); v3 = _mm256_sub_epi16(v2, v3); v2 = t;
        const __m256i shuf_swap16 = _mm256_setr_epi8(
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13,
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out +  0), fwht_intra_ymm_epi16(v0, shuf_swap16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), fwht_intra_ymm_epi16(v1, shuf_swap16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32), fwht_intra_ymm_epi16(v2, shuf_swap16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 48), fwht_intra_ymm_epi16(v3, shuf_swap16));
        return;
    }
#endif
    for (int i = 0; i < 64; ++i) out[i] = static_cast<int16_t>(static_cast<int>(in[i]) * static_cast<int>(signs_pm1[i]));
    fwht64_scalar(out);
}

size_t packed_e8_bytes(size_t M, size_t K) {
    assert(K % 64 == 0);
    return M * ((K / 128) * 34 + ((K % 128 == 64) ? 18 : 0));
}

void quantize_pack_e8_wht64(const float* w_fp32, const float* signs64, size_t M, size_t K, uint8_t* dst) {
    assert(K % 64 == 0);
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    const size_t rb = n_full * 34 + (has_tail ? 18 : 0);
    float s_scaled[64];
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs64[i] * 0.125f;
    std::vector<float> rot(K);

    for (size_t m = 0; m < M; ++m) {
        const float* wr = w_fp32 + m * K;
        for (size_t k = 0; k < K; k += 64) {
            fwht64_fp32_avx2(wr + k, s_scaled, rot.data() + k);
        }
        uint8_t* out_row = dst + m * rb;
        for (size_t b = 0; b < n_full; ++b) {
            encode_e8_block(rot.data() + b * 128, 128, out_row + b * 34);
        }
        if (has_tail) {
            encode_e8_block(rot.data() + n_full * 128, 64, out_row + n_full * 34);
        }
    }
}

void decode_e8_32w_scalar(const uint8_t* e8_8bytes, uint8_t* out32) {
    for (int q = 0; q < 4; ++q) {
        const uint8_t p0 = e8_8bytes[q * 2 + 0];
        const uint8_t p1 = e8_8bytes[q * 2 + 1];
        const int c = (p0 >> 7) & 1;
        const int b70 = __builtin_popcount(static_cast<unsigned>(p0 & 0x7Fu)) & 1;
        for (int j = 0; j < 8; ++j) {
            const int b0 = (j < 7) ? ((p0 >> j) & 1) : b70;
            const int b1 = (p1 >> j) & 1;
            const int off = c ? 1 : ((j & 1) ? 0 : 2);
            out32[q * 8 + j] = static_cast<uint8_t>(4 * b1 + 2 * b0 + off);
        }
    }
}

void decode_e8_32w_avx2_cometlake(const uint8_t* e8_8bytes, uint8_t* out32) {
#if defined(__x86_64__) || defined(_M_X64)
    if (resolve_kernel_backend(KernelBackend::Auto) != KernelBackend::Scalar) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32), decode_e8_32w_cometlake_vec(e8_8bytes));
        return;
    }
#endif
    decode_e8_32w_scalar(e8_8bytes, out32);
}

void decode_e8_32w_gfni(const uint8_t* e8_8bytes, uint8_t* out32) {
#if (defined(__x86_64__) || defined(_M_X64)) && KETTLE_HAS_GFNI_VNNI_INTRINSIC
    if (resolve_kernel_backend(KernelBackend::Auto) == KernelBackend::GfniVnni) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32), decode_e8_32w_gfni_vec(e8_8bytes));
        return;
    }
#endif
    decode_e8_32w_scalar(e8_8bytes, out32);
}

void dequant_e8_row_scalar(const uint8_t* row_src, size_t K, float* out_w) {
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    uint8_t u32[32];
    for (size_t b = 0; b < n_full; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row_src + b * 34, 2);
        const float wd = fp16_to_fp32(dh);
        const uint8_t* p = row_src + b * 34 + 2;
        for (int h = 0; h < 4; ++h) {
            decode_e8_32w_scalar(p + h * 8, u32);
            for (int i = 0; i < 32; ++i) out_w[b * 128 + h * 32 + i] = wd * static_cast<float>(static_cast<int>(u32[i]) - 4);
        }
    }
    if (has_tail) {
        const uint8_t* tp = row_src + n_full * 34;
        uint16_t dh;
        std::memcpy(&dh, tp, 2);
        const float wd = fp16_to_fp32(dh);
        for (int h = 0; h < 2; ++h) {
            decode_e8_32w_scalar(tp + 2 + h * 8, u32);
            for (int i = 0; i < 32; ++i) out_w[n_full * 128 + h * 32 + i] = wd * static_cast<float>(static_cast<int>(u32[i]) - 4);
        }
    }
}

void gemv_e8_wht64(KernelBackend backend, const uint8_t* packed_w, const int8_t* x_q8_rot,
                   float x_scale, const int32_t* x_sumq128, float* y, size_t M, size_t K,
                   HybridPool* pool) {
    assert(K % 64 == 0);
    const KernelBackend chosen = resolve_kernel_backend(backend);
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    const size_t rb = n_full * 34 + (has_tail ? 18 : 0);

    auto run_range = [&](size_t mb, size_t me, int) {
#if defined(__x86_64__) || defined(_M_X64)
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        if (chosen == KernelBackend::GfniVnni) {
            gemv_e8_gfni_rows(packed_w, x_q8_rot, x_scale, x_sumq128, y, mb, me, K);
            return;
        }
#endif
        if (chosen == KernelBackend::Avx2Fma) {
            gemv_e8_avx2_rows(packed_w, x_q8_rot, x_scale, x_sumq128, y, mb, me, K);
            return;
        }
#endif
        uint8_t u32[32];
        for (size_t m = mb; m < me; ++m) {
            const uint8_t* row = packed_w + m * rb;
            float sum = 0.0f;
            for (size_t b = 0; b < n_full; ++b) {
                uint16_t dh;
                std::memcpy(&dh, row + b * 34, 2);
                const float wd = fp16_to_fp32(dh);
                int32_t dot = 0;
                for (int h = 0; h < 4; ++h) {
                    decode_e8_32w_scalar(row + b * 34 + 2 + h * 8, u32);
                    for (int i = 0; i < 32; ++i) dot += static_cast<int32_t>(u32[i]) * static_cast<int32_t>(x_q8_rot[b * 128 + h * 32 + i]);
                }
                sum += wd * static_cast<float>(dot - 4 * x_sumq128[b]);
            }
            if (has_tail) {
                const uint8_t* tp = row + n_full * 34;
                uint16_t dh;
                std::memcpy(&dh, tp, 2);
                const float wd = fp16_to_fp32(dh);
                int32_t dot = 0;
                for (int h = 0; h < 2; ++h) {
                    decode_e8_32w_scalar(tp + 2 + h * 8, u32);
                    for (int i = 0; i < 32; ++i) dot += static_cast<int32_t>(u32[i]) * static_cast<int32_t>(x_q8_rot[n_full * 128 + h * 32 + i]);
                }
                sum += wd * static_cast<float>(dot - 4 * x_sumq128[n_full]);
            }
            y[m] = sum * x_scale;
        }
    };

    if (!pool) run_range(0, M, 0);
    else pool->dispatch_decode(M, 4, run_range);
}

// ============================================================================
// Astra's TC64-3 Register-Only Trellis Codec
// ============================================================================
size_t packed_tc64_row_bytes(size_t K) {
    assert(K % 64 == 0);
    const size_t G = K / 64;
    return 2 + G * 16 + (3 * G + 7) / 8;
}

size_t packed_tc64_bytes(size_t M, size_t K) {
    return M * packed_tc64_row_bytes(K);
}

void unpack_tc64_block_scalar(const uint8_t* p16, int8_t* out64) {
    uint32_t edge = 0;
    for (int i = 0; i < 64; ++i) {
        edge = ((edge << 2) | ((p16[i / 4] >> (6 - 2 * (i % 4))) & 3u)) & 1023u;
        out64[i] = kTc64Lv[encode_tc64_idx(edge)];
    }
}

void unpack_tc64_block_avx2(const uint8_t* p16, int8_t* out64) {
#if defined(__x86_64__) || defined(_M_X64)
    if (resolve_kernel_backend(KernelBackend::Auto) != KernelBackend::Scalar) {
        unpack_tc64_block_avx2_impl(p16, out64);
        return;
    }
#endif
    unpack_tc64_block_scalar(p16, out64);
}

void quantize_pack_tc64_wht64(const float* w_fp32, const float* signs64, size_t M, size_t K, uint8_t* dst) {
    assert(K % 64 == 0);
    const size_t G = K / 64;
    const size_t sb = (3 * G + 7) / 8;
    const size_t rb = 2 + G * 16 + sb;
    float s_scaled[64];
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs64[i] * 0.125f;
    std::vector<float> rot(K);

    for (size_t m = 0; m < M; ++m) {
        const float* wr = w_fp32 + m * K;
        double ss = 0.0;
        for (size_t k = 0; k < K; k += 64) {
            fwht64_fp32_avx2(wr + k, s_scaled, rot.data() + k);
        }
        for (size_t k = 0; k < K; ++k) ss += static_cast<double>(rot[k]) * static_cast<double>(rot[k]);
        const uint16_t rms_h = fp32_to_fp16(static_cast<float>(std::sqrt(ss / static_cast<double>(K))));
        const float base = fp16_to_fp32(rms_h);

        uint8_t* row = dst + m * rb;
        std::memcpy(row, &rms_h, 2);
        uint8_t* data = row + 2;
        uint8_t* scales = data + G * 16;
        std::memset(scales, 0, sb);

        for (size_t g = 0; g < G; ++g) {
            double best = 1e40;
            int best_c = 0;
            uint8_t best_blk[16]{};
            for (int c = 0; c < 8; ++c) {
                uint8_t cand[16]{};
                const double err = encode_tc64_block(rot.data() + g * 64, base * (static_cast<float>(kTc64Mult[c]) / 8.0f), cand);
                if (err < best) { best = err; best_c = c; std::memcpy(best_blk, cand, 16); }
            }
            std::memcpy(data + g * 16, best_blk, 16);
            for (int j = 0; j < 3; ++j) {
                scales[(3 * g + j) / 8] |= static_cast<uint8_t>(((best_c >> j) & 1) << ((3 * g + j) % 8));
            }
        }
    }
}

void gemv_tc64_wht64(KernelBackend backend, const uint8_t* packed_w, const int16_t* x_wht16,
                     float x_scale, float* y, size_t M, size_t K,
                     HybridPool* pool) {
    assert(K % 64 == 0);
    const KernelBackend chosen = resolve_kernel_backend(backend);
    const size_t G  = K / 64;
    const size_t sb = (3 * G + 7) / 8;
    const size_t rb = 2 + G * 16 + sb;

    auto run_range = [&](size_t mb, size_t me, int) {
#if defined(__x86_64__) || defined(_M_X64)
        if (chosen == KernelBackend::Avx2Fma || chosen == KernelBackend::GfniVnni) {
            gemv_tc64_avx2_rows(packed_w, x_wht16, x_scale, y, mb, me, K);
            return;
        }
#endif
        int8_t w[64];
        for (size_t m = mb; m < me; ++m) {
            const uint8_t* row = packed_w + m * rb;
            uint16_t rms_h;
            std::memcpy(&rms_h, row, 2);
            const float row_rms = fp16_to_fp32(rms_h);
            const uint8_t* data = row + 2;
            const uint8_t* scales = data + G * 16;
            int64_t total = 0;
            for (size_t g = 0; g < G; ++g) {
                const size_t i = (3 * g) / 8;
                uint32_t z = scales[i];
                if (i + 1 < sb) z |= static_cast<uint32_t>(scales[i + 1]) << 8;
                const uint32_t code = (z >> ((3 * g) % 8)) & 7u;
                const int32_t mult = kTc64Mult[code];
                unpack_tc64_block_scalar(data + 16 * g, w);
                int32_t d = 0;
                for (int k = 0; k < 64; ++k) d += static_cast<int32_t>(w[k]) * static_cast<int32_t>(x_wht16[g * 64 + k]);
                total += static_cast<int64_t>(mult) * static_cast<int64_t>(d);
            }
            y[m] = static_cast<float>(static_cast<double>(total) * static_cast<double>(row_rms) * static_cast<double>(x_scale) / 2048.0);
        }
    };

    if (!pool) run_range(0, M, 0);
    else pool->dispatch_decode(M, 4, run_range);
}

// === Wave 4 R8K4 E8 & TC64-3 Additions (W4-6) ===
// ---- Place inside existing anonymous namespace in src/engine/exotic_kernels.cpp ----

constexpr size_t  kStripSkewS       = 29;
constexpr uint8_t kE8RowOrder[8]    = {0, 1, 4, 5, 2, 3, 6, 7};

inline size_t e8_r8k4_tile_bytes(size_t K, size_t G) {
    const size_t nfull = K / G;
    const size_t tail  = (K % G) ? 1 : 0;
    return (nfull + tail) * 16 + (K / 8) * 16;
}

inline size_t tc64_r8k4_tile_bytes(size_t K) {
    return 16 + (K / 64) * 131;
}

inline void decode_e8_r8k4_step16_scalar(const uint8_t* p, uint8_t w_k03[32], uint8_t w_k47[32]) {
    uint8_t p0_r[8], p1_r[8];
    for (int i = 0; i < 8; ++i) p0_r[kE8RowOrder[i]]     = p[i];
    for (int i = 0; i < 4; ++i) p1_r[kE8RowOrder[4 + i]] = p[8 + i];
    for (int i = 0; i < 4; ++i) p1_r[kE8RowOrder[i]]     = p[12 + i];
    for (int r = 0; r < 8; ++r) {
        const uint8_t p0 = p0_r[r];
        const uint8_t p1 = p1_r[r];
        const int c   = (p0 >> 7) & 1;
        const int b70 = __builtin_popcount(static_cast<unsigned>(p0 & 0x7Fu)) & 1;
        for (int j = 0; j < 8; ++j) {
            const int b0  = (j < 7) ? ((p0 >> j) & 1) : b70;
            const int b1  = (p1 >> j) & 1;
            const int off = c ? 1 : ((j & 1) ? 0 : 2);
            const uint8_t u = static_cast<uint8_t>(4 * b1 + 2 * b0 + off);
            if (j < 4) w_k03[r * 4 + j]       = u;
            else       w_k47[r * 4 + (j - 4)] = u;
        }
    }
}

void gemm_e8_r8k4_scalar_rows(const uint8_t* packed_w, const ActTileR8K4& act,
                              float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                              size_t G, int worker_idx) {
    const size_t tb     = e8_r8k4_tile_bytes(K, G);
    const size_t nblk64 = K / 64;
    const size_t s_beg  = m_begin / 8;
    const size_t n_w    = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew   = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;
        std::vector<float> accf(B * 8, 0.0f);
        float wsc[8]{};
        size_t left = 0;

        for (size_t b = 0; b < nblk64; ++b) {
            if (left == 0) {
                for (int r = 0; r < 8; ++r) {
                    uint16_t h;
                    std::memcpy(&h, p + r * 2, 2);
                    wsc[r] = fp16_to_fp32(h);
                }
                p += 16;
                left = ((K - b * 64) >= G) ? (G / 64) : 1;
            }
            --left;

            std::vector<int32_t> acci(B * 8, 0);
            const int8_t* xp = act.xq.data() + b * 64 * B;
            for (int s = 0; s < 8; ++s, p += 16, xp += 8 * B) {
                uint8_t w0[32], w1[32];
                decode_e8_r8k4_step16_scalar(p, w0, w1);
                for (size_t t = 0; t < B; ++t) {
                    const int8_t* xt0 = xp + 4 * t;
                    const int8_t* xt1 = xp + 4 * B + 4 * t;
                    for (int r = 0; r < 8; ++r) {
                        int32_t d = 0;
                        for (int c = 0; c < 4; ++c) {
                            d += static_cast<int32_t>(w0[r * 4 + c]) * static_cast<int32_t>(xt0[c]);
                            d += static_cast<int32_t>(w1[r * 4 + c]) * static_cast<int32_t>(xt1[c]);
                        }
                        acci[t * 8 + r] += d;
                    }
                }
            }
            const float*   xsb = act.xs.data()  + b * B;
            const int32_t* zpb = act.xzp.data() + b * B;
            for (size_t t = 0; t < B; ++t) {
                const int32_t zp_t = 4 * zpb[t];
                const float   xst  = xsb[t];
                for (int r = 0; r < 8; ++r) {
                    accf[t * 8 + r] += static_cast<float>(acci[t * 8 + r] - zp_t) * (wsc[r] * xst);
                }
            }
        }
        for (size_t t = 0; t < B; ++t) {
            for (int r = 0; r < 8; ++r) y[t * M + m + r] = accf[t * 8 + r];
        }
    }
}

void gemm_tc64_r8k4_scalar_rows(const uint8_t* packed_w, const ActTileR8K4& act,
                                float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                                int worker_idx) {
    const size_t tb    = tc64_r8k4_tile_bytes(K);
    const size_t G     = K / 64;
    const size_t s_beg = m_begin / 8;
    const size_t n_w   = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew  = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;

        float row_rms[8]{};
        for (int r = 0; r < 8; ++r) {
            uint16_t h;
            std::memcpy(&h, p + r * 2, 2);
            row_rms[r] = fp16_to_fp32(h) * (1.0f / 256.0f);
        }
        p += 16;

        std::vector<float> accf(B * 8, 0.0f);
        for (size_t g = 0; g < G; ++g) {
            const uint32_t sc24 = static_cast<uint32_t>(p[0])
                                | (static_cast<uint32_t>(p[1]) << 8)
                                | (static_cast<uint32_t>(p[2]) << 16);
            p += 3;
            float wsc[8]{};
            for (int r = 0; r < 8; ++r) {
                wsc[r] = row_rms[r] * static_cast<float>(kTc64Mult[(sc24 >> (3 * r)) & 7u]);
            }

            uint32_t edge[8]{};
            std::vector<int32_t> acci(B * 8, 0);
            const int8_t* xp = act.xq.data() + g * 64 * B;
            for (int s = 0; s < 16; ++s, p += 8, xp += 4 * B) {
                int8_t w_s8[8][4];
                for (int r = 0; r < 8; ++r) {
                    const uint8_t cur = p[r];
                    for (int c = 0; c < 4; ++c) {
                        edge[r] = ((edge[r] << 2) | ((cur >> (6 - 2 * c)) & 3u)) & 1023u;
                        w_s8[r][c] = kTc64Lv[encode_tc64_idx(edge[r])];
                    }
                }
                for (size_t t = 0; t < B; ++t) {
                    const int8_t* xt = xp + 4 * t;
                    for (int r = 0; r < 8; ++r) {
                        int32_t d = 0;
                        for (int c = 0; c < 4; ++c) {
                            d += static_cast<int32_t>(w_s8[r][c]) * static_cast<int32_t>(xt[c]);
                        }
                        acci[t * 8 + r] += d;
                    }
                }
            }
            const float* xsb = act.xs.data() + g * B;
            for (size_t t = 0; t < B; ++t) {
                const float xst = xsb[t];
                for (int r = 0; r < 8; ++r) {
                    accf[t * 8 + r] += static_cast<float>(acci[t * 8 + r]) * (wsc[r] * xst);
                }
            }
        }
        for (size_t t = 0; t < B; ++t) {
            for (int r = 0; r < 8; ++r) y[t * M + m + r] = accf[t * 8 + r];
        }
    }
}

void slice_act_b8(const ActTileR8K4& act, size_t K,
                  std::vector<int8_t>& xqA, std::vector<int8_t>& xqB,
                  std::vector<float>& xsA, std::vector<float>& xsB,
                  std::vector<int32_t>& zpA, std::vector<int32_t>& zpB) {
    const size_t nblk64 = K / 64;
    xqA.resize(4 * K);      xqB.resize(4 * K);
    xsA.resize(4 * nblk64); xsB.resize(4 * nblk64);
    zpA.resize(4 * nblk64); zpB.resize(4 * nblk64);
    for (size_t b = 0; b < nblk64; ++b) {
        for (int s = 0; s < 16; ++s) {
            std::memcpy(xqA.data() + b * 256 + s * 16, act.xq.data() + b * 512 + s * 32,      16);
            std::memcpy(xqB.data() + b * 256 + s * 16, act.xq.data() + b * 512 + s * 32 + 16, 16);
        }
        std::memcpy(xsA.data() + b * 4, act.xs.data()  + b * 8,     4 * sizeof(float));
        std::memcpy(xsB.data() + b * 4, act.xs.data()  + b * 8 + 4, 4 * sizeof(float));
        std::memcpy(zpA.data() + b * 4, act.xzp.data() + b * 8,     4 * sizeof(int32_t));
        std::memcpy(zpB.data() + b * 4, act.xzp.data() + b * 8 + 4, 4 * sizeof(int32_t));
    }
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((always_inline, target("avx2,fma,f16c")))
inline void r8k4_flush_one_avx2(float* accf_t, __m256i av, int32_t zp_mul_sumq, __m256 wsc, float xst) {
    const __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(av, _mm256_set1_epi32(zp_mul_sumq)));
    const __m256 sc = _mm256_mul_ps(wsc, _mm256_set1_ps(xst));
    _mm256_store_ps(accf_t, _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf_t)));
}

// ============================================================================
// KLAT_E8_GOSSET_R8K4 — Comet Lake Pure-AVX2 (0 inner spills, 16-slice int16)
// ============================================================================
__attribute__((always_inline, target("avx2,fma,f16c")))
inline void decode_e8_r8k4_step16_avx2(const uint8_t* p,
                                       __m256i bitsel, __m256i shuf_0123, __m256i shuf_4567,
                                       __m128i par_lut7, __m256i even_1,
                                       __m256i& w_k03, __m256i& w_k47) {
    const __m128i p0_q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 0));
    const __m128i p1_q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8));
    const __m128i z128 = _mm_setzero_si128();
    const __m128i cneg = _mm_cmpgt_epi8(z128, p0_q); // 0xFF (-1) if c=1, else 0x00
    const __m128i p0_7 = _mm_and_si128(p0_q, _mm_set1_epi8(0x7F));
    const __m128i fold = _mm_and_si128(_mm_xor_si128(p0_7, _mm_srli_epi16(p0_7, 4)), _mm_set1_epi8(0x0F));
    const __m128i q0_q = _mm_or_si128(p0_7, _mm_shuffle_epi8(par_lut7, fold));

    const __m256i q0_y = _mm256_broadcastsi128_si256(q0_q);
    const __m256i p1_y = _mm256_broadcastsi128_si256(p1_q);
    const __m256i cn_y = _mm256_broadcastsi128_si256(cneg);
    const __m256i z256 = _mm256_setzero_si256();

    // Two's-complement bit-combine: 0 - (2*(2*m1 + m0) + cneg) == 4*b1 + 2*b0 + c (0 v2/v4/v1 regs!)
    const __m256i m0A = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(q0_y, shuf_0123), bitsel), bitsel);
    const __m256i m1A = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p1_y, shuf_4567), bitsel), bitsel);
    const __m256i nA  = _mm256_add_epi8(_mm256_add_epi8(m1A, m1A), m0A);
    const __m256i b_A = _mm256_sub_epi8(z256, _mm256_add_epi8(_mm256_add_epi8(nA, nA), _mm256_shuffle_epi8(cn_y, shuf_0123)));

    const __m256i m0B = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(q0_y, shuf_4567), bitsel), bitsel);
    const __m256i m1B = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p1_y, shuf_0123), bitsel), bitsel);
    const __m256i nB  = _mm256_add_epi8(_mm256_add_epi8(m1B, m1B), m0B);
    const __m256i b_B = _mm256_sub_epi8(z256, _mm256_add_epi8(_mm256_add_epi8(nB, nB), _mm256_shuffle_epi8(cn_y, shuf_4567)));

    const __m256i k03 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(b_A), _mm256_castsi256_ps(b_B), 0x88));
    const __m256i k47 = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(b_A), _mm256_castsi256_ps(b_B), 0xDD));
    const __m256i e0  = _mm256_andnot_si256(k03, even_1);
    w_k03             = _mm256_add_epi8(k03, _mm256_add_epi8(e0, e0));
    const __m256i e1  = _mm256_andnot_si256(k47, even_1);
    w_k47             = _mm256_add_epi8(k47, _mm256_add_epi8(e1, e1));
}

template <int NB>
__attribute__((noinline, target("avx2,fma,f16c")))
void e8_r8k4_tile_avx2(const uint8_t* p, size_t K, size_t G,
                       const int8_t* xq, const float* xs, const int32_t* xzp,
                       float* y, size_t ystride) {
    const __m256i bitsel    = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    const __m256i shuf_0123 = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i shuf_4567 = _mm256_setr_epi8(
        4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5, 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7);
    const __m128i par_lut7  = _mm_setr_epi8(
        0,-128,-128,0, -128,0,0,-128, -128,0,0,-128, 0,-128,-128,0);
    const __m256i even_1    = _mm256_set1_epi16(0x0001);
    const __m256i ones16    = _mm256_set1_epi16(1);

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t nblk64 = K / 64;
    __m256 wsc = _mm256_setzero_ps();
    size_t left = 0;

    for (size_t b = 0; b < nblk64; ++b) {
        if (left == 0) {
            wsc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            p += 16;
            left = ((K - b * 64) >= G) ? (G / 64) : 1;
        }
        --left;
        if (r8k4_use_nta() && b + 2 < nblk64) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p + 320), _MM_HINT_NTA);
        }
        // Saturation-free 16-slice int16 accumulation: 16 * (2 * 8 * 127) = 32,512 <= 32,767!
        __m256i acc16[NB];
        for (int t = 0; t < NB; ++t) acc16[t] = _mm256_setzero_si256();
        const int8_t* xp = xq + b * 64 * NB;
        for (int s = 0; s < 8; ++s, p += 16, xp += 8 * NB) {
            __m256i w0, w1;
            decode_e8_r8k4_step16_avx2(p, bitsel, shuf_0123, shuf_4567, par_lut7, even_1, w0, w1);
            for (int t = 0; t < NB; ++t) {
                int32_t xv0, xv1;
                std::memcpy(&xv0, xp + 4 * t, 4);
                std::memcpy(&xv1, xp + 4 * NB + 4 * t, 4);
                const __m256i p0 = _mm256_maddubs_epi16(w0, _mm256_set1_epi32(xv0));
                const __m256i p1 = _mm256_maddubs_epi16(w1, _mm256_set1_epi32(xv1));
                acc16[t] = _mm256_add_epi16(acc16[t], _mm256_add_epi16(p0, p1));
            }
        }
        const float*   xsb = xs  + b * NB;
        const int32_t* zpb = xzp + b * NB;
        for (int t = 0; t < NB; ++t) {
            r8k4_flush_one_avx2(accf[t], _mm256_madd_epi16(acc16[t], ones16), 4 * zpb[t], wsc, xsb[t]);
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
}

__attribute__((target("avx2,fma,f16c")))
void gemm_e8_r8k4_avx2_rows(const uint8_t* packed_w, size_t G,
                            const int8_t* xqA, const float* xsA, const int32_t* zpA,
                            const int8_t* xqB, const float* xsB, const int32_t* zpB,
                            float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                            int worker_idx) {
    const size_t tb    = e8_r8k4_tile_bytes(K, G);
    const size_t s_beg = m_begin / 8;
    const size_t n_w   = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew  = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;
        if (B == 1)      e8_r8k4_tile_avx2<1>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 2) e8_r8k4_tile_avx2<2>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 4) e8_r8k4_tile_avx2<4>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 8) {
            e8_r8k4_tile_avx2<4>(p, K, G, xqA, xsA, zpA, y + m, M);
            e8_r8k4_tile_avx2<4>(p, K, G, xqB, xsB, zpB, y + 4 * M + m, M);
        }
    }
}

// ============================================================================
// TC64-3_R8K4 — Shared AVX2 Step Decoder & Comet Lake Pure-AVX2 Kernel
// ============================================================================
__attribute__((always_inline, target("avx2,fma,f16c")))
inline __m256i decode_tc64_r8k4_step8(const uint8_t* p8, __m128i& prev_q,
                                      __m256i c405, __m256i c15,
                                      __m256i shuf_r8k4, __m256i lut_vec) {
    const __m128i cur_q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i w16   = _mm_unpacklo_epi8(cur_q, prev_q);
    prev_q = cur_q;
    const __m256i w_lh  = _mm256_permute4x64_epi64(_mm256_castsi128_si256(w16), 0x50);

    // Omitting (& 1023) is bit-exact: bits [3:0] of u^(u>>4)^(u>>6) only read u[9:0]!
    const __m256i e02 = _mm256_blend_epi32(_mm256_srli_epi16(w_lh, 6), _mm256_srli_epi16(w_lh, 2), 0xCC);
    const __m256i u02 = _mm256_mullo_epi16(e02, c405);
    __m256i t02       = _mm256_srli_epi16(u02, 4);
    __m256i j02       = _mm256_xor_si256(u02, t02);
    t02               = _mm256_srli_epi16(t02, 2);
    j02               = _mm256_and_si256(_mm256_xor_si256(j02, t02), c15);

    const __m256i e13 = _mm256_blend_epi32(_mm256_srli_epi16(w_lh, 4), w_lh, 0xCC);
    const __m256i u13 = _mm256_mullo_epi16(e13, c405);
    __m256i t13       = _mm256_srli_epi16(u13, 4);
    __m256i j13       = _mm256_xor_si256(u13, t13);
    t13               = _mm256_srli_epi16(t13, 2);
    j13               = _mm256_and_si256(_mm256_xor_si256(j13, t13), c15);

    const __m256i idx_raw  = _mm256_packus_epi16(j02, j13);
    const __m256i idx_r8k4 = _mm256_shuffle_epi8(idx_raw, shuf_r8k4);
    return _mm256_shuffle_epi8(lut_vec, idx_r8k4);
}

__attribute__((always_inline, target("avx2,fma,f16c")))
inline __m256 decode_tc64_sc24(const uint8_t* p3, __m256 mult_tab) {
    uint32_t sc24 = 0;
    std::memcpy(&sc24, p3, 4); // Always in-bounds: 128 B trellis stream immediately follows
    const __m256i sh  = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int32_t>(sc24)), sh),
                                         _mm256_set1_epi32(7));
    return _mm256_permutevar8x32_ps(mult_tab, idx);
}

template <int NB>
__attribute__((noinline, target("avx2,fma,f16c")))
void tc64_r8k4_tile_avx2(const uint8_t* p, size_t K,
                         const int8_t* xq, const float* xs,
                         float* y, size_t ystride) {
    const __m256i c405      = _mm256_set1_epi16(405);
    const __m256i c15       = _mm256_set1_epi16(15);
    const __m256i shuf_r8k4 = _mm256_setr_epi8(
        0,8,4,12, 1,9,5,13, 2,10,6,14, 3,11,7,15,
        0,8,4,12, 1,9,5,13, 2,10,6,14, 3,11,7,15);
    const __m256i lut_s8    = _mm256_setr_epi8(
        -87,-66,-52,-40,-30,-21,-12,-4, 4,12,21,30,40,52,66,87,
        -87,-66,-52,-40,-30,-21,-12,-4, 4,12,21,30,40,52,66,87);
    const __m256i ones16    = _mm256_set1_epi16(1);
    const __m256  mult_tab  = _mm256_setr_ps(3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 11.f, 16.f);

    const __m256 row_rms = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                                         _mm256_set1_ps(1.0f / 256.0f));
    p += 16;

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t G = K / 64;

    for (size_t g = 0; g < G; ++g) {
        if (r8k4_use_nta() && g + 2 < G) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 262), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p + 326), _MM_HINT_NTA);
        }
        const __m256 wsc = _mm256_mul_ps(row_rms, decode_tc64_sc24(p, mult_tab));
        p += 3;
        __m128i prev_q = _mm_setzero_si128();
        __m256i acc[NB];
        for (int t = 0; t < NB; ++t) acc[t] = _mm256_setzero_si256();
        const int8_t* xp = xq + g * 64 * NB;

        for (int s = 0; s < 16; ++s, p += 8, xp += 4 * NB) {
            const __m256i w_s8  = decode_tc64_r8k4_step8(p, prev_q, c405, c15, shuf_r8k4, lut_s8);
            const __m256i abs_w = _mm256_abs_epi8(w_s8); // computed ONCE per step, reused across NB!
            for (int t = 0; t < NB; ++t) {
                int32_t xv_i;
                std::memcpy(&xv_i, xp + 4 * t, 4);
                const __m256i sgn_x = _mm256_sign_epi8(_mm256_set1_epi32(xv_i), w_s8);
                // Saturation-free: 2 * 87 * 127 = 22,098 <= 32,767; zero ZP subtraction!
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, sgn_x), ones16));
            }
        }
        const float* xsb = xs + g * NB;
        for (int t = 0; t < NB; ++t) {
            const __m256 fv = _mm256_cvtepi32_ps(acc[t]);
            const __m256 sc = _mm256_mul_ps(wsc, _mm256_set1_ps(xsb[t]));
            _mm256_store_ps(accf[t], _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf[t])));
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
}

__attribute__((target("avx2,fma,f16c")))
void gemm_tc64_r8k4_avx2_rows(const uint8_t* packed_w,
                              const int8_t* xqA, const float* xsA,
                              const int8_t* xqB, const float* xsB,
                              float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                              int worker_idx) {
    const size_t tb    = tc64_r8k4_tile_bytes(K);
    const size_t s_beg = m_begin / 8;
    const size_t n_w   = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew  = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;
        if (B == 1)      tc64_r8k4_tile_avx2<1>(p, K, xqA, xsA, y + m, M);
        else if (B == 2) tc64_r8k4_tile_avx2<2>(p, K, xqA, xsA, y + m, M);
        else if (B == 4) tc64_r8k4_tile_avx2<4>(p, K, xqA, xsA, y + m, M);
        else if (B == 8) {
            tc64_r8k4_tile_avx2<4>(p, K, xqA, xsA, y + m, M);
            tc64_r8k4_tile_avx2<4>(p, K, xqB, xsB, y + 4 * M + m, M);
        }
    }
}

#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
// ============================================================================
// Raptor Lake (GFNI + VEX AVX-VNNI) Tile Kernels — 0 inner-loop YMM spills!
// ============================================================================
constexpr uint64_t kE8MatParW4   = 0x010204081020407FULL;
constexpr uint64_t kE8MatCosetW4 = 0x8080808080808080ULL;

alignas(32) constexpr int64_t kE8MatPcVec[4] = {
    static_cast<int64_t>(kE8MatParW4), static_cast<int64_t>(kE8MatCosetW4),
    static_cast<int64_t>(kE8MatParW4), static_cast<int64_t>(kE8MatCosetW4)
};
alignas(32) constexpr int8_t kE8CtlLo[32] = {
    -1,-1,-1,-1,-1,  4, 0,  8,   -1,-1,-1,-1,-1,  5, 1,  9,
    -1,-1,-1,-1,-1,  6, 2, 10,   -1,-1,-1,-1,-1,  7, 3, 11
};
alignas(32) constexpr int8_t kE8CtlHi[32] = {
    -1,-1,-1,-1,-1,  0, 4, 12,   -1,-1,-1,-1,-1,  1, 5, 13,
    -1,-1,-1,-1,-1,  2, 6, 14,   -1,-1,-1,-1,-1,  3, 7, 15
};
alignas(32) constexpr uint16_t kEven1Vec[16] = {
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1
};

__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i r8k4_mac_vnni(__m256i acc, __m256i w, const int8_t* xp) {
    int32_t xv;
    std::memcpy(&xv, xp, 4);
    return _mm256_dpbusd_avx_epi32(acc, w, _mm256_set1_epi32(xv));
}

__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
inline void r8k4_flush_one_vnni(float* accf_t, __m256i av, int32_t zp_mul_sumq, __m256 wsc, float xst) {
    const __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(av, _mm256_set1_epi32(zp_mul_sumq)));
    const __m256 sc = _mm256_mul_ps(wsc, _mm256_set1_ps(xst));
    _mm256_store_ps(accf_t, _mm256_fmadd_ps(fv, sc, _mm256_load_ps(accf_t)));
}

__attribute__((always_inline, target("avx2,fma,f16c,avxvnni,gfni")))
inline void decode_e8_r8k4_step16_gfni(const uint8_t* p, __m256i bitsel,
                                       __m256i& w_k03, __m256i& w_k47) {
    int64_t q0_raw, q1_raw;
    std::memcpy(&q0_raw, p + 0, 8);
    std::memcpy(&q1_raw, p + 8, 8);
    const __m256i p0_y  = _mm256_set1_epi64x(q0_raw);
    const __m256i p1_y  = _mm256_set1_epi64x(q1_raw);
    const __m256i m_pc  = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE8MatPcVec));
    const __m256i ctl_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE8CtlLo));
    const __m256i ctl_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE8CtlHi));
    const __m256i even1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kEven1Vec));
    const __m256i pc_y  = _mm256_gf2p8affine_epi64_epi8(p0_y, m_pc, 0x00);
    const __m256i pl_lo = _mm256_blend_epi32(pc_y, p1_y, 0x22);
    const __m256i pl_hi = _mm256_blend_epi32(pc_y, p1_y, 0x11);
    const __m256i b_A   = _mm256_gf2p8affine_epi64_epi8(bitsel, _mm256_shuffle_epi8(pl_lo, ctl_l), 0x00);
    const __m256i b_B   = _mm256_gf2p8affine_epi64_epi8(bitsel, _mm256_shuffle_epi8(pl_hi, ctl_h), 0x00);
    const __m256i k03   = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(b_A), _mm256_castsi256_ps(b_B), 0x88));
    const __m256i k47   = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(b_A), _mm256_castsi256_ps(b_B), 0xDD));
    const __m256i e0    = _mm256_andnot_si256(k03, even1);
    w_k03               = _mm256_add_epi8(k03, _mm256_add_epi8(e0, e0));
    const __m256i e1    = _mm256_andnot_si256(k47, even1);
    w_k47               = _mm256_add_epi8(k47, _mm256_add_epi8(e1, e1));
}

template <int NB>
__attribute__((noinline, target("avx2,fma,f16c,avxvnni,gfni")))
void e8_r8k4_tile_gfni(const uint8_t* p, size_t K, size_t G,
                       const int8_t* xq, const float* xs, const int32_t* xzp,
                       float* y, size_t ystride) {
    const __m256i bitsel = _mm256_set1_epi64x(static_cast<int64_t>(kBitSel));
    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t nblk64 = K / 64;
    __m256 wsc = _mm256_setzero_ps();
    size_t left = 0;

    for (size_t b = 0; b < nblk64; ++b) {
        if (left == 0) {
            wsc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            p += 16;
            left = ((K - b * 64) >= G) ? (G / 64) : 1;
        }
        --left;
        if (r8k4_use_nta() && b + 2 < nblk64) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p + 320), _MM_HINT_NTA);
        }
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        const int8_t* xp = xq + b * 64 * NB;

        if constexpr (NB == 4) {
            for (int s = 0; s < 8; ++s, p += 16, xp += 32) {
                __m256i w0, w1;
                decode_e8_r8k4_step16_gfni(p, bitsel, w0, w1);
                a0 = r8k4_mac_vnni(a0, w0, xp +  0); a1 = r8k4_mac_vnni(a1, w0, xp +  4);
                a2 = r8k4_mac_vnni(a2, w0, xp +  8); a3 = r8k4_mac_vnni(a3, w0, xp + 12);
                a0 = r8k4_mac_vnni(a0, w1, xp + 16); a1 = r8k4_mac_vnni(a1, w1, xp + 20);
                a2 = r8k4_mac_vnni(a2, w1, xp + 24); a3 = r8k4_mac_vnni(a3, w1, xp + 28);
            }
        } else if constexpr (NB == 2) {
            for (int s = 0; s < 8; ++s, p += 16, xp += 16) {
                __m256i w0, w1;
                decode_e8_r8k4_step16_gfni(p, bitsel, w0, w1);
                a0 = r8k4_mac_vnni(a0, w0, xp + 0); a1 = r8k4_mac_vnni(a1, w0, xp + 4);
                a2 = r8k4_mac_vnni(a2, w1, xp + 8); a3 = r8k4_mac_vnni(a3, w1, xp + 12);
            }
        } else {
            for (int s = 0; s < 8; s += 2, p += 32, xp += 16) {
                __m256i w0, w1;
                decode_e8_r8k4_step16_gfni(p +  0, bitsel, w0, w1);
                a0 = r8k4_mac_vnni(a0, w0, xp +  0); a1 = r8k4_mac_vnni(a1, w1, xp +  4);
                decode_e8_r8k4_step16_gfni(p + 16, bitsel, w0, w1);
                a2 = r8k4_mac_vnni(a2, w0, xp +  8); a3 = r8k4_mac_vnni(a3, w1, xp + 12);
            }
        }

        const float*   xsb = xs  + b * NB;
        const int32_t* zpb = xzp + b * NB;
        if constexpr (NB == 4) {
            r8k4_flush_one_vnni(accf[0], a0, 4 * zpb[0], wsc, xsb[0]);
            r8k4_flush_one_vnni(accf[1], a1, 4 * zpb[1], wsc, xsb[1]);
            r8k4_flush_one_vnni(accf[2], a2, 4 * zpb[2], wsc, xsb[2]);
            r8k4_flush_one_vnni(accf[3], a3, 4 * zpb[3], wsc, xsb[3]);
        } else if constexpr (NB == 2) {
            r8k4_flush_one_vnni(accf[0], _mm256_add_epi32(a0, a2), 4 * zpb[0], wsc, xsb[0]);
            r8k4_flush_one_vnni(accf[1], _mm256_add_epi32(a1, a3), 4 * zpb[1], wsc, xsb[1]);
        } else {
            r8k4_flush_one_vnni(accf[0], _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3)), 4 * zpb[0], wsc, xsb[0]);
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_e8_r8k4_gfni_rows(const uint8_t* packed_w, size_t G,
                            const int8_t* xqA, const float* xsA, const int32_t* zpA,
                            const int8_t* xqB, const float* xsB, const int32_t* zpB,
                            float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                            int worker_idx) {
    const size_t tb    = e8_r8k4_tile_bytes(K, G);
    const size_t s_beg = m_begin / 8;
    const size_t n_w   = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew  = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;
        if (B == 1)      e8_r8k4_tile_gfni<1>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 2) e8_r8k4_tile_gfni<2>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 4) e8_r8k4_tile_gfni<4>(p, K, G, xqA, xsA, zpA, y + m, M);
        else if (B == 8) {
            e8_r8k4_tile_gfni<4>(p, K, G, xqA, xsA, zpA, y + m, M);
            e8_r8k4_tile_gfni<4>(p, K, G, xqB, xsB, zpB, y + 4 * M + m, M);
        }
    }
}

template <int NB>
__attribute__((noinline, target("avx2,fma,f16c,avxvnni,gfni")))
void tc64_r8k4_tile_vnni(const uint8_t* p, size_t K,
                         const int8_t* xq, const float* xs, const int32_t* xzp,
                         float* y, size_t ystride) {
    const __m256i c405      = _mm256_set1_epi16(405);
    const __m256i c15       = _mm256_set1_epi16(15);
    const __m256i shuf_r8k4 = _mm256_setr_epi8(
        0,8,4,12, 1,9,5,13, 2,10,6,14, 3,11,7,15,
        0,8,4,12, 1,9,5,13, 2,10,6,14, 3,11,7,15);
    const __m256i lut_u8    = _mm256_setr_epi8(
        0,21,35,47,57,66,75,83, 91,99,108,117,127,
        static_cast<char>(139), static_cast<char>(153), static_cast<char>(174),
        0,21,35,47,57,66,75,83, 91,99,108,117,127,
        static_cast<char>(139), static_cast<char>(153), static_cast<char>(174));
    const __m256 mult_tab   = _mm256_setr_ps(3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 11.f, 16.f);

    const __m256 row_rms = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                                         _mm256_set1_ps(1.0f / 256.0f));
    p += 16;

    alignas(32) float accf[NB][8];
    for (int t = 0; t < NB; ++t) _mm256_store_ps(accf[t], _mm256_setzero_ps());
    const size_t G = K / 64;

    for (size_t g = 0; g < G; ++g) {
        if (r8k4_use_nta() && g + 2 < G) {
            _mm_prefetch(reinterpret_cast<const char*>(p + 262), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(p + 326), _MM_HINT_NTA);
        }
        const __m256 wsc = _mm256_mul_ps(row_rms, decode_tc64_sc24(p, mult_tab));
        p += 3;

        __m128i prev_q = _mm_setzero_si128();
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        const int8_t* xp = xq + g * 64 * NB;

        if constexpr (NB == 4) {
            for (int s = 0; s < 16; ++s, p += 8, xp += 16) {
                const __m256i w = decode_tc64_r8k4_step8(p, prev_q, c405, c15, shuf_r8k4, lut_u8);
                a0 = r8k4_mac_vnni(a0, w, xp + 0);  a1 = r8k4_mac_vnni(a1, w, xp + 4);
                a2 = r8k4_mac_vnni(a2, w, xp + 8);  a3 = r8k4_mac_vnni(a3, w, xp + 12);
            }
        } else if constexpr (NB == 2) {
            for (int s = 0; s < 16; s += 2, p += 16, xp += 16) {
                { const __m256i w = decode_tc64_r8k4_step8(p + 0, prev_q, c405, c15, shuf_r8k4, lut_u8);
                  a0 = r8k4_mac_vnni(a0, w, xp + 0); a1 = r8k4_mac_vnni(a1, w, xp + 4); }
                { const __m256i w = decode_tc64_r8k4_step8(p + 8, prev_q, c405, c15, shuf_r8k4, lut_u8);
                  a2 = r8k4_mac_vnni(a2, w, xp + 8); a3 = r8k4_mac_vnni(a3, w, xp + 12); }
            }
        } else {
            for (int s = 0; s < 16; s += 4, p += 32, xp += 16) {
                { const __m256i w = decode_tc64_r8k4_step8(p +  0, prev_q, c405, c15, shuf_r8k4, lut_u8); a0 = r8k4_mac_vnni(a0, w, xp +  0); }
                { const __m256i w = decode_tc64_r8k4_step8(p +  8, prev_q, c405, c15, shuf_r8k4, lut_u8); a1 = r8k4_mac_vnni(a1, w, xp +  4); }
                { const __m256i w = decode_tc64_r8k4_step8(p + 16, prev_q, c405, c15, shuf_r8k4, lut_u8); a2 = r8k4_mac_vnni(a2, w, xp +  8); }
                { const __m256i w = decode_tc64_r8k4_step8(p + 24, prev_q, c405, c15, shuf_r8k4, lut_u8); a3 = r8k4_mac_vnni(a3, w, xp + 12); }
            }
        }

        const float*   xsb = xs  + g * NB;
        const int32_t* zpb = xzp + g * NB;
        if constexpr (NB == 4) {
            r8k4_flush_one_vnni(accf[0], a0, 87 * zpb[0], wsc, xsb[0]);
            r8k4_flush_one_vnni(accf[1], a1, 87 * zpb[1], wsc, xsb[1]);
            r8k4_flush_one_vnni(accf[2], a2, 87 * zpb[2], wsc, xsb[2]);
            r8k4_flush_one_vnni(accf[3], a3, 87 * zpb[3], wsc, xsb[3]);
        } else if constexpr (NB == 2) {
            r8k4_flush_one_vnni(accf[0], _mm256_add_epi32(a0, a2), 87 * zpb[0], wsc, xsb[0]);
            r8k4_flush_one_vnni(accf[1], _mm256_add_epi32(a1, a3), 87 * zpb[1], wsc, xsb[1]);
        } else {
            r8k4_flush_one_vnni(accf[0], _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3)), 87 * zpb[0], wsc, xsb[0]);
        }
    }
    for (int t = 0; t < NB; ++t) _mm256_storeu_ps(y + t * ystride, _mm256_load_ps(accf[t]));
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void gemm_tc64_r8k4_vnni_rows(const uint8_t* packed_w,
                              const int8_t* xqA, const float* xsA, const int32_t* zpA,
                              const int8_t* xqB, const float* xsB, const int32_t* zpB,
                              float* y, size_t m_begin, size_t m_end, size_t M, size_t K, size_t B,
                              int worker_idx) {
    const size_t tb    = tc64_r8k4_tile_bytes(K);
    const size_t s_beg = m_begin / 8;
    const size_t n_w   = (m_end - m_begin) / 8;
    if (n_w == 0) return;
    const size_t skew  = (static_cast<size_t>(worker_idx) * kStripSkewS) % n_w;

    for (size_t it = 0; it < n_w; ++it) {
        const size_t idx   = it + skew;
        const size_t strip = s_beg + ((idx < n_w) ? idx : (idx - n_w));
        const size_t m     = strip * 8;
        const uint8_t* p   = packed_w + strip * tb;
        if (B == 1)      tc64_r8k4_tile_vnni<1>(p, K, xqA, xsA, zpA, y + m, M);
        else if (B == 2) tc64_r8k4_tile_vnni<2>(p, K, xqA, xsA, zpA, y + m, M);
        else if (B == 4) tc64_r8k4_tile_vnni<4>(p, K, xqA, xsA, zpA, y + m, M);
        else if (B == 8) {
            tc64_r8k4_tile_vnni<4>(p, K, xqA, xsA, zpA, y + m, M);
            tc64_r8k4_tile_vnni<4>(p, K, xqB, xsB, zpB, y + 4 * M + m, M);
        }
    }
}
#endif // KETTLE_HAS_GFNI_VNNI_INTRINSIC
#endif // __x86_64__

// ---- Public Wave 4 API Implementations (append inside namespace kettle::exotic) ----

void pack_act_r8k4_wht64(const float* x, const float* signs64, size_t B, size_t K, ActTileR8K4& out) {
    assert(K % 64 == 0);
    const size_t nblk64 = K / 64;
    float s_scaled[64];
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs64[i] * 0.125f;
    out.K = K;
    out.B = B;
    out.xq.assign(B * K, 0);
    out.xs.assign(nblk64 * B, 0.0f);
    out.xzp.assign(nblk64 * B, 0);
    alignas(32) float tmp[64];
    for (size_t b = 0; b < nblk64; ++b) {
        for (size_t t = 0; t < B; ++t) {
            fwht64_fp32_avx2(x + t * K + b * 64, s_scaled, tmp);
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(tmp[i]));
            const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int32_t sum_q = 0;
            int8_t* dst_base = out.xq.data() + b * 64 * B;
            for (int i = 0; i < 64; ++i) {
                const int q = std::clamp(static_cast<int>(std::lrintf(tmp[i] * inv)), -127, 127);
                sum_q += q;
                dst_base[(static_cast<size_t>(i / 4)) * 4 * B + 4 * t + static_cast<size_t>(i % 4)] = static_cast<int8_t>(q);
            }
            out.xs[b * B + t]  = sc;
            out.xzp[b * B + t] = sum_q;
        }
    }
}

size_t packed_e8_r8k4_bytes(size_t M, size_t K, size_t G) {
    assert(M % 8 == 0 && K % 64 == 0 && (G == 64 || G == 128));
    return (M / 8) * e8_r8k4_tile_bytes(K, G);
}

void quantize_pack_e8_r8k4_wht64(const float* w_fp32, const float* signs64,
                                 size_t M, size_t K, uint8_t* dst, size_t G) {
    assert(M % 8 == 0 && K % 64 == 0 && (G == 64 || G == 128));
    const size_t nblk64 = K / 64;
    float s_scaled[64];
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs64[i] * 0.125f;
    std::vector<float> rot(8 * K);
    uint8_t* p = dst;

    for (size_t m = 0; m < M; m += 8) {
        for (int r = 0; r < 8; ++r) {
            const float* wr = w_fp32 + (m + r) * K;
            for (size_t k = 0; k < K; k += 64) {
                fwht64_fp32_avx2(wr + k, s_scaled, rot.data() + r * K + k);
            }
        }
        for (size_t b = 0; b < nblk64; ) {
            const size_t cur_g  = ((K - b * 64) >= G) ? G : 64;
            const size_t n_vec8 = cur_g / 8;
            uint8_t row_blk[8][34]{};
            for (int r = 0; r < 8; ++r) {
                encode_e8_block(rot.data() + r * K + b * 64, cur_g, row_blk[r]);
                std::memcpy(p + r * 2, row_blk[r], 2); // fp16 row scales in natural row order 0..7
            }
            p += 16;
            for (size_t v = 0; v < n_vec8; ++v, p += 16) {
                for (int i = 0; i < 8; ++i) p[i]      = row_blk[kE8RowOrder[i]][2 + 2 * v + 0];
                for (int i = 0; i < 4; ++i) p[8 + i]  = row_blk[kE8RowOrder[4 + i]][2 + 2 * v + 1];
                for (int i = 0; i < 4; ++i) p[12 + i] = row_blk[kE8RowOrder[i]][2 + 2 * v + 1];
            }
            b += cur_g / 64;
        }
    }
}

void dequant_e8_r8k4_scalar(const uint8_t* packed_w, size_t M, size_t K, float* out_w_rot, size_t G) {
    assert(M % 8 == 0 && K % 64 == 0 && (G == 64 || G == 128));
    const size_t tb     = e8_r8k4_tile_bytes(K, G);
    const size_t nblk64 = K / 64;
    for (size_t m = 0; m < M; m += 8) {
        const uint8_t* p = packed_w + (m / 8) * tb;
        float wsc[8]{};
        size_t left = 0;
        for (size_t b = 0; b < nblk64; ++b) {
            if (left == 0) {
                for (int r = 0; r < 8; ++r) {
                    uint16_t h;
                    std::memcpy(&h, p + r * 2, 2);
                    wsc[r] = fp16_to_fp32(h);
                }
                p += 16;
                left = ((K - b * 64) >= G) ? (G / 64) : 1;
            }
            --left;
            for (int s = 0; s < 8; ++s, p += 16) {
                uint8_t w0[32], w1[32];
                decode_e8_r8k4_step16_scalar(p, w0, w1);
                for (int r = 0; r < 8; ++r) {
                    float* dst_r = out_w_rot + (m + r) * K + b * 64 + s * 8;
                    for (int c = 0; c < 4; ++c) {
                        dst_r[c]     = wsc[r] * static_cast<float>(static_cast<int>(w0[r * 4 + c]) - 4);
                        dst_r[c + 4] = wsc[r] * static_cast<float>(static_cast<int>(w1[r * 4 + c]) - 4);
                    }
                }
            }
        }
    }
}

void gemm_e8_r8k4(KernelBackend backend, const uint8_t* packed_w, const ActTileR8K4& act,
                  float* y, size_t M, size_t K, size_t B, size_t G,
                  HybridPool* pool, bool prefill_mode) {
    assert(M % 8 == 0 && K % 64 == 0 && (G == 64 || G == 128));
    const KernelBackend chosen = resolve_kernel_backend(backend);

    std::vector<int8_t> xqA, xqB;
    std::vector<float>  xsA, xsB;
    std::vector<int32_t> zpA, zpB;
    const int8_t*  pxqA = act.xq.data();
    const float*   pxsA = act.xs.data();
    const int32_t* pzpA = act.xzp.data();
    const int8_t*  pxqB = nullptr;
    const float*   pxsB = nullptr;
    const int32_t* pzpB = nullptr;
    if (B == 8) {
        slice_act_b8(act, K, xqA, xqB, xsA, xsB, zpA, zpB);
        pxqA = xqA.data(); pxsA = xsA.data(); pzpA = zpA.data();
        pxqB = xqB.data(); pxsB = xsB.data(); pzpB = zpB.data();
    }

    auto run_range = [&](size_t mb, size_t me, int worker_idx) {
#if defined(__x86_64__) || defined(_M_X64)
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        if (chosen == KernelBackend::GfniVnni && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_e8_r8k4_gfni_rows(packed_w, G, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, mb, me, M, K, B, worker_idx);
            return;
        }
#endif
        if (chosen == KernelBackend::Avx2Fma && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_e8_r8k4_avx2_rows(packed_w, G, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, mb, me, M, K, B, worker_idx);
            return;
        }
#endif
        gemm_e8_r8k4_scalar_rows(packed_w, act, y, mb, me, M, K, B, G, worker_idx);
    };

    if (!pool)             run_range(0, M, 0);
    else if (prefill_mode) pool->dispatch_prefill(M, 8, run_range);
    else                   pool->dispatch_decode(M, 8, run_range);
}

size_t packed_tc64_r8k4_bytes(size_t M, size_t K) {
    assert(M % 8 == 0 && K % 64 == 0);
    return (M / 8) * tc64_r8k4_tile_bytes(K);
}

void quantize_pack_tc64_r8k4_wht64(const float* w_fp32, const float* signs64,
                                   size_t M, size_t K, uint8_t* dst) {
    assert(M % 8 == 0 && K % 64 == 0);
    const size_t G = K / 64;
    float s_scaled[64];
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs64[i] * 0.125f;
    std::vector<float> rot(8 * K);
    uint8_t* p = dst;

    for (size_t m = 0; m < M; m += 8) {
        float base[8]{};
        for (int r = 0; r < 8; ++r) {
            const float* wr = w_fp32 + (m + r) * K;
            double ss = 0.0;
            for (size_t k = 0; k < K; k += 64) {
                fwht64_fp32_avx2(wr + k, s_scaled, rot.data() + r * K + k);
            }
            for (size_t k = 0; k < K; ++k) {
                const double v = static_cast<double>(rot[r * K + k]);
                ss += v * v;
            }
            const uint16_t rms_h = fp32_to_fp16(static_cast<float>(std::sqrt(ss / static_cast<double>(K))));
            std::memcpy(p + r * 2, &rms_h, 2);
            base[r] = fp16_to_fp32(rms_h);
        }
        p += 16;

        for (size_t g = 0; g < G; ++g) {
            uint32_t sc24 = 0;
            uint8_t best_blk[8][16]{};
            for (int r = 0; r < 8; ++r) {
                double best_err = 1e40;
                int best_c = 0;
                for (int c = 0; c < 8; ++c) {
                    uint8_t cand[16]{};
                    const double err = encode_tc64_block(
                        rot.data() + r * K + g * 64,
                        base[r] * (static_cast<float>(kTc64Mult[c]) / 8.0f), cand);
                    if (err < best_err) {
                        best_err = err;
                        best_c = c;
                        std::memcpy(best_blk[r], cand, 16);
                    }
                }
                sc24 |= (static_cast<uint32_t>(best_c) << (3 * r));
            }
            p[0] = static_cast<uint8_t>(sc24 & 0xFFu);
            p[1] = static_cast<uint8_t>((sc24 >> 8) & 0xFFu);
            p[2] = static_cast<uint8_t>((sc24 >> 16) & 0xFFu);
            p += 3;
            for (int s = 0; s < 16; ++s, p += 8) {
                for (int r = 0; r < 8; ++r) p[r] = best_blk[r][s];
            }
        }
    }
}

void dequant_tc64_r8k4_scalar(const uint8_t* packed_w, size_t M, size_t K, float* out_w_rot) {
    assert(M % 8 == 0 && K % 64 == 0);
    const size_t tb = tc64_r8k4_tile_bytes(K);
    const size_t G  = K / 64;
    for (size_t m = 0; m < M; m += 8) {
        const uint8_t* p = packed_w + (m / 8) * tb;
        float row_rms[8]{};
        for (int r = 0; r < 8; ++r) {
            uint16_t h;
            std::memcpy(&h, p + r * 2, 2);
            row_rms[r] = fp16_to_fp32(h) * (1.0f / 256.0f);
        }
        p += 16;
        for (size_t g = 0; g < G; ++g) {
            const uint32_t sc24 = static_cast<uint32_t>(p[0])
                                | (static_cast<uint32_t>(p[1]) << 8)
                                | (static_cast<uint32_t>(p[2]) << 16);
            p += 3;
            float wsc[8]{};
            for (int r = 0; r < 8; ++r) {
                wsc[r] = row_rms[r] * static_cast<float>(kTc64Mult[(sc24 >> (3 * r)) & 7u]);
            }
            uint32_t edge[8]{};
            for (int s = 0; s < 16; ++s, p += 8) {
                for (int r = 0; r < 8; ++r) {
                    const uint8_t cur = p[r];
                    for (int c = 0; c < 4; ++c) {
                        edge[r] = ((edge[r] << 2) | ((cur >> (6 - 2 * c)) & 3u)) & 1023u;
                        out_w_rot[(m + r) * K + g * 64 + s * 4 + c] =
                            wsc[r] * static_cast<float>(kTc64Lv[encode_tc64_idx(edge[r])]);
                    }
                }
            }
        }
    }
}

void gemm_tc64_r8k4(KernelBackend backend, const uint8_t* packed_w, const ActTileR8K4& act,
                    float* y, size_t M, size_t K, size_t B,
                    HybridPool* pool, bool prefill_mode) {
    assert(M % 8 == 0 && K % 64 == 0);
    const KernelBackend chosen = resolve_kernel_backend(backend);

    std::vector<int8_t> xqA, xqB;
    std::vector<float>  xsA, xsB;
    std::vector<int32_t> zpA, zpB;
    const int8_t*  pxqA = act.xq.data();
    const float*   pxsA = act.xs.data();
    const int32_t* pzpA = act.xzp.data();
    const int8_t*  pxqB = nullptr;
    const float*   pxsB = nullptr;
    const int32_t* pzpB = nullptr;
    if (B == 8) {
        slice_act_b8(act, K, xqA, xqB, xsA, xsB, zpA, zpB);
        pxqA = xqA.data(); pxsA = xsA.data(); pzpA = zpA.data();
        pxqB = xqB.data(); pxsB = xsB.data(); pzpB = zpB.data();
    }

    auto run_range = [&](size_t mb, size_t me, int worker_idx) {
#if defined(__x86_64__) || defined(_M_X64)
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        if (chosen == KernelBackend::GfniVnni && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_tc64_r8k4_vnni_rows(packed_w, pxqA, pxsA, pzpA, pxqB, pxsB, pzpB, y, mb, me, M, K, B, worker_idx);
            return;
        }
#endif
        if (chosen == KernelBackend::Avx2Fma && (B == 1 || B == 2 || B == 4 || B == 8)) {
            gemm_tc64_r8k4_avx2_rows(packed_w, pxqA, pxsA, pxqB, pxsB, y, mb, me, M, K, B, worker_idx);
            return;
        }
#endif
        gemm_tc64_r8k4_scalar_rows(packed_w, act, y, mb, me, M, K, B, worker_idx);
    };

    if (!pool)             run_range(0, M, 0);
    else if (prefill_mode) pool->dispatch_prefill(M, 8, run_range);
    else                   pool->dispatch_decode(M, 8, run_range);
}


} // namespace kettle::exotic
