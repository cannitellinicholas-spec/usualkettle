#include "kettle/kernels.hpp"
#include "kettle/hardware.hpp"
#include "kettle/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#elif defined(__APPLE__)
#include <mach/vm_statistics.h>
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle {

// --- RepackedArena ---

RepackedArena::~RepackedArena() {
    release();
}

RepackedArena::RepackedArena(RepackedArena&& other) noexcept
    : data_(other.data_), bytes_(other.bytes_), mmap_backed_(other.mmap_backed_), hugepages_(other.hugepages_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.mmap_backed_ = false;
    other.hugepages_ = false;
}

RepackedArena& RepackedArena::operator=(RepackedArena&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        bytes_ = other.bytes_;
        mmap_backed_ = other.mmap_backed_;
        hugepages_ = other.hugepages_;
        other.data_ = nullptr;
        other.bytes_ = 0;
        other.mmap_backed_ = false;
        other.hugepages_ = false;
    }
    return *this;
}

void RepackedArena::release() {
    if (!data_) return;
#if defined(__linux__) || defined(__APPLE__)
    if (mmap_backed_) {
        munmap(data_, bytes_);
        data_ = nullptr;
        bytes_ = 0;
        mmap_backed_ = false;
        hugepages_ = false;
        return;
    }
#endif
    std::free(data_);
    data_ = nullptr;
    bytes_ = 0;
    mmap_backed_ = false;
    hugepages_ = false;
}

bool RepackedArena::allocate(size_t bytes, bool use_hugepages) {
    release();
    if (bytes == 0) return true;
    const size_t rounded = ((bytes + 63) / 64) * 64;
#if defined(__linux__)
    void* p = mmap(nullptr, rounded, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
        madvise(p, rounded, use_hugepages ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        data_ = static_cast<uint8_t*>(p);
        bytes_ = rounded;
        mmap_backed_ = true;
        hugepages_ = use_hugepages;
        return true;
    }
#elif defined(__APPLE__) && defined(__x86_64__)
    if (use_hugepages && rounded >= 2ULL * 1024ULL * 1024ULL) {
        constexpr size_t k2MiB = 2ULL * 1024ULL * 1024ULL;
        const size_t rounded_2m = ((rounded + k2MiB - 1) / k2MiB) * k2MiB;
        void* p = ::mmap(nullptr, rounded_2m, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANON, VM_FLAGS_SUPERPAGE_SIZE_2MB, 0);
        if (p != MAP_FAILED) {
            data_ = static_cast<uint8_t*>(p);
            bytes_ = rounded_2m;
            mmap_backed_ = true;
            hugepages_ = true;
            return true;
        }
        // Fragmentation-safe fallback: contiguous VA reservation + opportunistic 2 MiB slabs.
        void* base = ::mmap(nullptr, rounded_2m, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (base != MAP_FAILED) {
            auto* cur = static_cast<uint8_t*>(base);
            size_t sp_bytes = 0;
            for (size_t off = 0; off < rounded_2m; off += k2MiB) {
                void* sp = ::mmap(cur + off, k2MiB, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANON | MAP_FIXED, VM_FLAGS_SUPERPAGE_SIZE_2MB, 0);
                if (sp != MAP_FAILED) {
                    sp_bytes += k2MiB;
                } else {
                    (void)::mmap(cur + off, k2MiB, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
                    break;
                }
            }
            data_ = cur;
            bytes_ = rounded_2m;
            mmap_backed_ = true;
            hugepages_ = (sp_bytes > 0);
            return true;
        }
    }
#else
    (void)use_hugepages;
#endif
    void* p2 = std::aligned_alloc(64, rounded);
    if (!p2) return false;
    data_ = static_cast<uint8_t*>(p2);
    bytes_ = rounded;
    mmap_backed_ = false;
    hugepages_ = false;
    return true;
}

// --- Portable IEEE-754 half conversion ---

uint16_t fp32_to_fp16(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) != 0 ? 1u : 0u;
        uint32_t hmant = mant >> shift;
        if (round_bit && (sticky || (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7bffu); // clamp to max finite half
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = (mant & 0xfffu) != 0 ? 1u : 0u;
    uint32_t hmant = mant >> 13;
    if (round_bit && (sticky || (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x400u) {
            hmant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// --- Metadata helpers ---

const char* kernel_backend_name(KernelBackend backend) {
    switch (backend) {
        case KernelBackend::Auto: return "auto";
        case KernelBackend::Scalar: return "scalar";
        case KernelBackend::Avx2Fma: return "avx2-fma";
        case KernelBackend::GfniVnni: return "gfni-vnni";
    }
    return "unknown";
}

const char* quant_format_name(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::KQ4_R4: return "KQ4_R4";
        case QuantFormat::KQ3_GFNI: return "KQ3_GFNI";
        case QuantFormat::KQ2_GFNI: return "KQ2_GFNI";
        case QuantFormat::KQ3_64_GFNI: return "KQ3_64";
        case QuantFormat::KQ2_128_SYM: return "KQ2_128S";
        case QuantFormat::KVQ4D_RVQ_S512: return "KVQ4D";
    }
    return "unknown";
}

double quant_format_bpw(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::KQ4_R4: return static_cast<double>(sizeof(KQ4Block)) * 8.0 / 32.0;          // 4.50
        case QuantFormat::KQ3_GFNI: return static_cast<double>(sizeof(KQ3Block)) * 8.0 / 32.0;        // 4.00
        case QuantFormat::KQ2_GFNI: return static_cast<double>(sizeof(KQ2Block)) * 8.0 / 32.0;        // 3.00
        case QuantFormat::KQ3_64_GFNI: return static_cast<double>(sizeof(KQ3_64Block)) * 8.0 / 64.0;  // 3.50
        case QuantFormat::KQ2_128_SYM: return static_cast<double>(sizeof(KQ2_128Block)) * 8.0 / 128.0;// 2.125
        case QuantFormat::KVQ4D_RVQ_S512: return static_cast<double>(sizeof(KVQ4DBlock)) * 8.0 / 64.0;// 2.50
    }
    return 0.0;
}

namespace {

// Fixed non-linear symmetric 2-bit alphabet: unsigned {1, 23, 41, 63} == signed {-31, -9, +9, +31} + 32
alignas(16) constexpr uint8_t kKq2SymLut[16] = {
    1, 23, 41, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};
constexpr int8_t kKq2SymSigned[4] = {-31, -9, 9, 31};

// Fixed register-resident 4D RVQ codebooks (ZERO DRAM LUT traffic!).
// Base code b = kCoarse4D[c][ic] + kRes4D[c][ir] stays strictly in [1..126] so:
//   - sign flip is exact XOR 0x7F (127 - b)
//   - signed odd value is 2*(b ^ mask7f) - 127 in [-125..+125]
//   - _mm256_maddubs_epi16 max pair sum = 2 * 126 * 127 = 32004 <= 32767 (zero saturation!)
alignas(16) constexpr uint8_t kCoarse4D[4][16] = {
    { 76,  76,  76,  76,  92,  92,  92,  92,  64,  64, 106,  64,  84,  84,  48,  48},
    { 76,  76,  52,  52,  82,  82,  46,  46,  98,  30,  64,  64,  76,  52,  84,  84},
    { 76,  52,  76,  52,  64,  46,  82,  64,  82,  82,  64, 106,  48,  84,  76,  52},
    { 76,  52,  52,  76,  46,  82,  64,  82,  46,  82,  64,  64,  84,  76,  52,  76}
};
alignas(16) constexpr int8_t kRes4D[4][16] = {
    {  0,  12, -12,   0,   0,   0,   0,   6,  -6,   6,  -6,   8,  -8,   8,  -8,   0},
    {  0,   0,   0,  12, -12,   0,   0,   6,   6,  -6,  -6,   8,   8,  -8,  -8,   4},
    {  0,   0,   0,   0,   0,  12, -12,   6,  -6,  -6,   6,  -8,   8,  -8,   8,  -4},
    {  0,   0,   0,   0,   0,   0,   0,  -6,   6,   6,  -6,  -8,  -8,   8,   8,  10}
};

inline size_t row_bytes_kq2_128_sym(size_t K) {
    const size_t n_full = K / 128;
    const bool has_tail = (K % 128) == 64;
    return n_full * sizeof(KQ2_128Block) + (has_tail ? sizeof(KQ2_64Tail) : 0);
}

inline uint8_t quantize_kq2_sym_code(float scaled) {
    if (scaled < -20.0f) return 0;
    if (scaled < 0.0f) return 1;
    if (scaled < 20.0f) return 2;
    return 3;
}

inline void quantize_kq2_sym_chunk(const float* src, size_t n_weights, uint16_t& d_fp16, uint8_t* qs_out) {
    float amax = 0.0f;
    for (size_t i = 0; i < n_weights; ++i) amax = std::max(amax, std::fabs(src[i]));
    float d = amax / 31.0f;
    d_fp16 = fp32_to_fp16(d);
    float d_eff = fp16_to_fp32(d_fp16);
    float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

    // One least-squares refinement pass for better SQNR on Gaussian/Laplace weights.
    uint8_t codes[128];
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n_weights; ++i) {
        uint8_t c = quantize_kq2_sym_code(src[i] * inv);
        codes[i] = c;
        double q = static_cast<double>(kKq2SymSigned[c]);
        num += static_cast<double>(src[i]) * q;
        den += q * q;
    }
    if (den > 0.0) {
        float d_ls = static_cast<float>(std::max(0.0, num / den));
        d_fp16 = fp32_to_fp16(d_ls);
        d_eff = fp16_to_fp32(d_fp16);
        inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        for (size_t i = 0; i < n_weights; ++i) codes[i] = quantize_kq2_sym_code(src[i] * inv);
    }

    const size_t n_halves = n_weights / 32;
    for (size_t h = 0; h < n_halves; ++h) {
        const uint8_t* q = codes + h * 32;
        uint8_t* dst = qs_out + h * 8;
        for (int i = 0; i < 8; ++i) {
            dst[i] = static_cast<uint8_t>(
                (q[i] & 3u) | ((q[i + 8] & 3u) << 2) |
                ((q[i + 16] & 3u) << 4) | ((q[i + 24] & 3u) << 6));
        }
    }
}

inline void quantize_kvq4d_block(const float* src, KVQ4DBlock& out) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(src[i]));
    float d = amax / 115.0f;
    out.d_fp16 = fp32_to_fp16(d);
    float d_eff = fp16_to_fp32(out.d_fp16);
    float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

    auto search_best = [&](float inv_s, uint16_t& signs_out, uint8_t ic_out[16], uint8_t ir_out[16]) {
        signs_out = 0;
        for (int half = 0; half < 2; ++half) {
            const float* hs = src + half * 32;
            for (int v = 0; v < 8; ++v) {
                const int gv = half * 8 + v;
                // Coordinate-planar layout inside each 32-weight half: (v, v+8, v+16, v+24).
                const float t0 = hs[v]      * inv_s;
                const float t1 = hs[v + 8]  * inv_s;
                const float t2 = hs[v + 16] * inv_s;
                const float t3 = hs[v + 24] * inv_s;

                float best_err = 1e30f;
                int best_s = 0, best_ic = 0, best_ir = 0;
                for (int s = 0; s < 2; ++s) {
                    const float sign_mul = s ? -1.0f : 1.0f;
                    const float u0 = t0 * sign_mul;
                    const float u1 = t1 * sign_mul;
                    const float u2 = t2 * sign_mul;
                    const float u3 = t3 * sign_mul;
                    int c_best = 0;
                    float c_err = 1e30f;
                    for (int ic = 0; ic < 16; ++ic) {
                        const float d0 = u0 - (2.0f * kCoarse4D[0][ic] - 127.0f);
                        const float d1 = u1 - (2.0f * kCoarse4D[1][ic] - 127.0f);
                        const float d2 = u2 - (2.0f * kCoarse4D[2][ic] - 127.0f);
                        const float d3 = u3 - (2.0f * kCoarse4D[3][ic] - 127.0f);
                        const float e = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        if (e < c_err) { c_err = e; c_best = ic; }
                    }
                    const float ru0 = u0 - (2.0f * kCoarse4D[0][c_best] - 127.0f);
                    const float ru1 = u1 - (2.0f * kCoarse4D[1][c_best] - 127.0f);
                    const float ru2 = u2 - (2.0f * kCoarse4D[2][c_best] - 127.0f);
                    const float ru3 = u3 - (2.0f * kCoarse4D[3][c_best] - 127.0f);
                    int r_best = 0;
                    float r_err = 1e30f;
                    for (int ir = 0; ir < 16; ++ir) {
                        const float d0 = ru0 - 2.0f * kRes4D[0][ir];
                        const float d1 = ru1 - 2.0f * kRes4D[1][ir];
                        const float d2 = ru2 - 2.0f * kRes4D[2][ir];
                        const float d3 = ru3 - 2.0f * kRes4D[3][ir];
                        const float e = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        if (e < r_err) { r_err = e; r_best = ir; }
                    }
                    if (r_err < best_err) {
                        best_err = r_err;
                        best_s = s;
                        best_ic = c_best;
                        best_ir = r_best;
                    }
                }
                if (best_s) signs_out |= static_cast<uint16_t>(1u << gv);
                ic_out[gv] = static_cast<uint8_t>(best_ic);
                ir_out[gv] = static_cast<uint8_t>(best_ir);
            }
        }
    };

    uint16_t signs = 0;
    uint8_t ic[16]{}, ir[16]{};
    search_best(inv, signs, ic, ir);

    // One LS refinement pass on scale d.
    double num = 0.0, den = 0.0;
    for (int half = 0; half < 2; ++half) {
        const float* hs = src + half * 32;
        for (int v = 0; v < 8; ++v) {
            const int gv = half * 8 + v;
            const int mask = ((signs >> gv) & 1u) ? 0x7F : 0x00;
            for (int c = 0; c < 4; ++c) {
                const int b = static_cast<int>(kCoarse4D[c][ic[gv]]) + static_cast<int>(kRes4D[c][ir[gv]]);
                const double q = static_cast<double>(2 * (b ^ mask) - 127);
                num += static_cast<double>(hs[c * 8 + v]) * q;
                den += q * q;
            }
        }
    }
    if (den > 0.0) {
        out.d_fp16 = fp32_to_fp16(static_cast<float>(std::max(0.0, num / den)));
        d_eff = fp16_to_fp32(out.d_fp16);
        inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        search_best(inv, signs, ic, ir);
    }

    out.signs = signs;
    for (int i = 0; i < 8; ++i) {
        out.idx_coarse[i] = static_cast<uint8_t>((ic[i] & 0x0fu) | ((ic[i + 8] & 0x0fu) << 4));
        out.idx_res[i]    = static_cast<uint8_t>((ir[i] & 0x0fu) | ((ir[i + 8] & 0x0fu) << 4));
    }
}

} // namespace

bool kernel_backend_supported(KernelBackend backend) {
    if (backend == KernelBackend::Scalar || backend == KernelBackend::Auto) return true;
#if defined(__x86_64__) || defined(_M_X64)
    static const IsaFlags isa = probe_hardware(false).isa;
    if (backend == KernelBackend::Avx2Fma) {
        return isa.avx2 && isa.fma && isa.f16c;
    }
    if (backend == KernelBackend::GfniVnni) {
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        return isa.avx2 && isa.fma && isa.f16c && isa.avx_vnni && isa.gfni;
#else
        return false;
#endif
    }
#endif
    return false;
}

KernelBackend resolve_kernel_backend(KernelBackend req) {
    if (req != KernelBackend::Auto) return kernel_backend_supported(req) ? req : KernelBackend::Scalar;
    if (kernel_backend_supported(KernelBackend::GfniVnni)) return KernelBackend::GfniVnni;
    if (kernel_backend_supported(KernelBackend::Avx2Fma)) return KernelBackend::Avx2Fma;
    return KernelBackend::Scalar;
}

// --- Quantization / Packing ---

void quantize_act_q8(const float* x, size_t B, size_t K, ActBlockQ8* out) {
    const size_t n_blocks = K / 32;
    for (size_t b = 0; b < B; ++b) {
        const float* xb = x + b * K;
        ActBlockQ8* ob = out + b * n_blocks;
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const float* src = xb + blk * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float a = std::fabs(src[i]);
                if (a > amax) amax = a;
            }
            float scale = amax / 127.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            int32_t sum_q = 0;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(src[i] * inv));
                q = std::clamp(q, -127, 127);
                ob[blk].qs[i] = static_cast<int8_t>(q);
                sum_q += q;
            }
            ob[blk].scale = scale;
            ob[blk].sum_q = sum_q;
        }
    }
}

size_t packed_weight_bytes(QuantFormat fmt, size_t M, size_t K) {
    switch (fmt) {
        case QuantFormat::KQ4_R4: return M * (K / 32) * sizeof(KQ4Block);
        case QuantFormat::KQ3_GFNI: return M * (K / 32) * sizeof(KQ3Block);
        case QuantFormat::KQ2_GFNI: return M * (K / 32) * sizeof(KQ2Block);
        case QuantFormat::KQ3_64_GFNI: return M * (K / 64) * sizeof(KQ3_64Block);
        case QuantFormat::KQ2_128_SYM: return M * row_bytes_kq2_128_sym(K);
        case QuantFormat::KVQ4D_RVQ_S512: return M * (K / 64) * sizeof(KVQ4DBlock);
    }
    return 0;
}

void quantize_pack_weights(QuantFormat fmt, const float* w_fp32, size_t M, size_t K, uint8_t* dst) {
    if (fmt == QuantFormat::KQ3_64_GFNI) {
        const size_t n_blocks_k = K / 64;
        for (size_t m = 0; m < M; ++m) {
            const float* row = w_fp32 + m * K;
            for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                const float* src = row + blk * 64;
                auto* out = reinterpret_cast<KQ3_64Block*>(dst) + (m * n_blocks_k + blk);
                float wmin = src[0], wmax = src[0];
                for (int i = 1; i < 64; ++i) {
                    wmin = std::min(wmin, src[i]);
                    wmax = std::max(wmax, src[i]);
                }
                float d = (wmax - wmin) / 7.0f;
                out->d_fp16 = fp32_to_fp16(d);
                out->m_fp16 = fp32_to_fp16(wmin);
                float d_eff = fp16_to_fp32(out->d_fp16);
                float m_eff = fp16_to_fp32(out->m_fp16);
                float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                for (int h = 0; h < 2; ++h) {
                    uint8_t q[32];
                    for (int i = 0; i < 32; ++i) {
                        int v = static_cast<int>(std::lrintf((src[h * 32 + i] - m_eff) * inv));
                        q[i] = static_cast<uint8_t>(std::clamp(v, 0, 7));
                    }
                    for (int i = 0; i < 8; ++i) {
                        out->lo2[h * 8 + i] = static_cast<uint8_t>(
                            (q[i] & 3u) | ((q[i + 8] & 3u) << 2) |
                            ((q[i + 16] & 3u) << 4) | ((q[i + 24] & 3u) << 6));
                    }
                    for (int lane = 0; lane < 4; ++lane) {
                        uint8_t b = 0;
                        for (int k = 0; k < 8; ++k) {
                            b |= static_cast<uint8_t>(((q[lane * 8 + k] >> 2) & 1u) << k);
                        }
                        out->hi1[h * 4 + lane] = b;
                    }
                }
            }
        }
        return;
    }
    if (fmt == QuantFormat::KQ2_128_SYM) {
        const size_t n_full = K / 128;
        const bool has_tail = (K % 128) == 64;
        const size_t rbytes = row_bytes_kq2_128_sym(K);
        for (size_t m = 0; m < M; ++m) {
            const float* row = w_fp32 + m * K;
            uint8_t* rdst = dst + m * rbytes;
            for (size_t blk = 0; blk < n_full; ++blk) {
                auto* out = reinterpret_cast<KQ2_128Block*>(rdst) + blk;
                quantize_kq2_sym_chunk(row + blk * 128, 128, out->d_fp16, out->qs);
            }
            if (has_tail) {
                auto* tail = reinterpret_cast<KQ2_64Tail*>(rdst + n_full * sizeof(KQ2_128Block));
                quantize_kq2_sym_chunk(row + n_full * 128, 64, tail->d_fp16, tail->qs);
            }
        }
        return;
    }
    if (fmt == QuantFormat::KVQ4D_RVQ_S512) {
        const size_t n_blocks_k = K / 64;
        for (size_t m = 0; m < M; ++m) {
            const float* row = w_fp32 + m * K;
            for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                auto* out = reinterpret_cast<KVQ4DBlock*>(dst) + (m * n_blocks_k + blk);
                quantize_kvq4d_block(row + blk * 64, *out);
            }
        }
        return;
    }

    const size_t n_blocks_k = K / 32;
    for (size_t m = 0; m < M; ++m) {
        const float* row = w_fp32 + m * K;
        for (size_t blk = 0; blk < n_blocks_k; ++blk) {
            const float* src = row + blk * 32;
            const size_t idx = m * n_blocks_k + blk;
            if (fmt == QuantFormat::KQ4_R4) {
                auto* out = reinterpret_cast<KQ4Block*>(dst) + idx;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
                float d = amax / 7.5f;
                out->d_fp16 = fp32_to_fp16(d);
                float d_eff = fp16_to_fp32(out->d_fp16);
                float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                uint8_t q[32];
                for (int i = 0; i < 32; ++i) {
                    int v = static_cast<int>(std::lrintf(src[i] * inv)) + 8;
                    q[i] = static_cast<uint8_t>(std::clamp(v, 0, 15));
                }
                for (int i = 0; i < 16; ++i) {
                    out->qs[i] = static_cast<uint8_t>((q[i] & 0x0fu) | ((q[i + 16] & 0x0fu) << 4));
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                auto* out = reinterpret_cast<KQ3Block*>(dst) + idx;
                float wmin = src[0], wmax = src[0];
                for (int i = 1; i < 32; ++i) {
                    wmin = std::min(wmin, src[i]);
                    wmax = std::max(wmax, src[i]);
                }
                float d = (wmax - wmin) / 7.0f;
                out->d_fp16 = fp32_to_fp16(d);
                out->m_fp16 = fp32_to_fp16(wmin);
                float d_eff = fp16_to_fp32(out->d_fp16);
                float m_eff = fp16_to_fp32(out->m_fp16);
                float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                uint8_t q[32];
                for (int i = 0; i < 32; ++i) {
                    int v = static_cast<int>(std::lrintf((src[i] - m_eff) * inv));
                    q[i] = static_cast<uint8_t>(std::clamp(v, 0, 7));
                }
                for (int i = 0; i < 8; ++i) {
                    out->lo2[i] = static_cast<uint8_t>(
                        (q[i] & 3u) | ((q[i + 8] & 3u) << 2) |
                        ((q[i + 16] & 3u) << 4) | ((q[i + 24] & 3u) << 6));
                }
                for (int lane = 0; lane < 4; ++lane) {
                    uint8_t b = 0;
                    for (int k = 0; k < 8; ++k) {
                        b |= static_cast<uint8_t>(((q[lane * 8 + k] >> 2) & 1u) << k);
                    }
                    out->hi1[lane] = b;
                }
            } else {
                auto* out = reinterpret_cast<KQ2Block*>(dst) + idx;
                float wmin = src[0], wmax = src[0];
                for (int i = 1; i < 32; ++i) {
                    wmin = std::min(wmin, src[i]);
                    wmax = std::max(wmax, src[i]);
                }
                float d = (wmax - wmin) / 3.0f;
                out->d_fp16 = fp32_to_fp16(d);
                out->m_fp16 = fp32_to_fp16(wmin);
                float d_eff = fp16_to_fp32(out->d_fp16);
                float m_eff = fp16_to_fp32(out->m_fp16);
                float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                uint8_t q[32];
                for (int i = 0; i < 32; ++i) {
                    int v = static_cast<int>(std::lrintf((src[i] - m_eff) * inv));
                    q[i] = static_cast<uint8_t>(std::clamp(v, 0, 3));
                }
                for (int i = 0; i < 8; ++i) {
                    out->qs[i] = static_cast<uint8_t>(
                        (q[i] & 3u) | ((q[i + 8] & 3u) << 2) |
                        ((q[i + 16] & 3u) << 4) | ((q[i + 24] & 3u) << 6));
                }
            }
        }
    }
}

KernelErrorMetrics compare_outputs(const float* ref, const float* got, size_t n) {
    KernelErrorMetrics m;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(ref[i] - got[i]);
        if (diff > m.max_abs) m.max_abs = diff;
        err2 += static_cast<double>(diff) * diff;
        ref2 += static_cast<double>(ref[i]) * ref[i];
    }
    m.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return m;
}

// --- Scalar Reference Kernels ---

namespace {

inline float dot_block_kq4_scalar(const KQ4Block& wb, const ActBlockQ8& xb) {
    int32_t acc = 0;
    for (int i = 0; i < 16; ++i) {
        int32_t w_lo = wb.qs[i] & 0x0fu;
        int32_t w_hi = (wb.qs[i] >> 4) & 0x0fu;
        acc += w_lo * xb.qs[i] + w_hi * xb.qs[i + 16];
    }
    float d = fp16_to_fp32(wb.d_fp16);
    return d * xb.scale * static_cast<float>(acc - 8 * xb.sum_q);
}

inline float dot_block_kq3_scalar(const KQ3Block& wb, const ActBlockQ8& xb) {
    int32_t acc = 0;
    for (int lane = 0; lane < 4; ++lane) {
        uint8_t hi_byte = wb.hi1[lane];
        int shift = lane * 2;
        for (int k = 0; k < 8; ++k) {
            int32_t lo = (wb.lo2[k] >> shift) & 3;
            int32_t hi = ((hi_byte >> k) & 1) << 2;
            acc += (lo | hi) * xb.qs[lane * 8 + k];
        }
    }
    float d = fp16_to_fp32(wb.d_fp16);
    float m = fp16_to_fp32(wb.m_fp16);
    return xb.scale * (d * static_cast<float>(acc) + m * static_cast<float>(xb.sum_q));
}

inline float dot_block_kq2_scalar(const KQ2Block& wb, const ActBlockQ8& xb) {
    int32_t acc = 0;
    for (int lane = 0; lane < 4; ++lane) {
        int shift = lane * 2;
        for (int k = 0; k < 8; ++k) {
            int32_t w = (wb.qs[k] >> shift) & 3;
            acc += w * xb.qs[lane * 8 + k];
        }
    }
    float d = fp16_to_fp32(wb.d_fp16);
    float m = fp16_to_fp32(wb.m_fp16);
    return xb.scale * (d * static_cast<float>(acc) + m * static_cast<float>(xb.sum_q));
}

inline float dot_half_kq3_scalar(const uint8_t* lo2, const uint8_t* hi1, const ActBlockQ8& xb, float d, float m) {
    int32_t acc = 0;
    for (int lane = 0; lane < 4; ++lane) {
        uint8_t hi_byte = hi1[lane];
        int shift = lane * 2;
        for (int k = 0; k < 8; ++k) {
            int32_t lo = (lo2[k] >> shift) & 3;
            int32_t hi = ((hi_byte >> k) & 1) << 2;
            acc += (lo | hi) * xb.qs[lane * 8 + k];
        }
    }
    return xb.scale * (d * static_cast<float>(acc) + m * static_cast<float>(xb.sum_q));
}

inline float dot_half_kq2_sym_scalar(const uint8_t* qs, const ActBlockQ8& xb, float d) {
    int32_t acc = 0;
    for (int lane = 0; lane < 4; ++lane) {
        int shift = lane * 2;
        for (int k = 0; k < 8; ++k) {
            int32_t c = (qs[k] >> shift) & 3;
            int32_t w = static_cast<int32_t>(kKq2SymLut[c]);
            acc += w * xb.qs[lane * 8 + k];
        }
    }
    return xb.scale * d * static_cast<float>(acc - 32 * xb.sum_q);
}

inline float dot_half_kvq4d_scalar(const KVQ4DBlock& wb, int half, const ActBlockQ8& xb, float d) {
    int32_t acc = 0;
    for (int v = 0; v < 8; ++v) {
        const int gv = half * 8 + v;
        const int ic = (half == 0) ? (wb.idx_coarse[v] & 0x0fu) : ((wb.idx_coarse[v] >> 4) & 0x0fu);
        const int ir = (half == 0) ? (wb.idx_res[v] & 0x0fu)    : ((wb.idx_res[v] >> 4) & 0x0fu);
        const int mask = ((wb.signs >> gv) & 1u) ? 0x7F : 0x00;
        for (int c = 0; c < 4; ++c) {
            const int b = static_cast<int>(kCoarse4D[c][ic]) + static_cast<int>(kRes4D[c][ir]);
            const int w_u8 = b ^ mask;
            acc += w_u8 * xb.qs[c * 8 + v];
        }
    }
    return xb.scale * d * static_cast<float>(2 * acc - 127 * xb.sum_q);
}

void compute_rows_scalar(QuantFormat fmt,
                         const uint8_t* packed_w,
                         const ActBlockQ8* x_q8,
                         float* y,
                         size_t m_begin,
                         size_t m_end,
                         size_t M,
                         size_t K,
                         size_t B) {
    const size_t n_blocks_k = K / 32;
    for (size_t b = 0; b < B; ++b) {
        const ActBlockQ8* xb = x_q8 + b * n_blocks_k;
        float* yb = y + b * M;
        for (size_t m = m_begin; m < m_end; ++m) {
            float sum = 0.0f;
            if (fmt == QuantFormat::KQ4_R4) {
                const auto* wrow = reinterpret_cast<const KQ4Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) sum += dot_block_kq4_scalar(wrow[blk], xb[blk]);
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ3Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) sum += dot_block_kq3_scalar(wrow[blk], xb[blk]);
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ2Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) sum += dot_block_kq2_scalar(wrow[blk], xb[blk]);
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KQ3_64Block*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float d = fp16_to_fp32(wrow[blk].d_fp16);
                    const float mn = fp16_to_fp32(wrow[blk].m_fp16);
                    sum += dot_half_kq3_scalar(wrow[blk].lo2,     wrow[blk].hi1,     xb[blk * 2 + 0], d, mn);
                    sum += dot_half_kq3_scalar(wrow[blk].lo2 + 8, wrow[blk].hi1 + 4, xb[blk * 2 + 1], d, mn);
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const uint8_t* wrow = packed_w + m * row_bytes_kq2_128_sym(K);
                for (size_t blk = 0; blk < n_full; ++blk) {
                    const auto& wb = reinterpret_cast<const KQ2_128Block*>(wrow)[blk];
                    const float d = fp16_to_fp32(wb.d_fp16);
                    for (int h = 0; h < 4; ++h) sum += dot_half_kq2_sym_scalar(wb.qs + h * 8, xb[blk * 4 + h], d);
                }
                if (has_tail) {
                    const auto& tb = *reinterpret_cast<const KQ2_64Tail*>(wrow + n_full * sizeof(KQ2_128Block));
                    const float d = fp16_to_fp32(tb.d_fp16);
                    sum += dot_half_kq2_sym_scalar(tb.qs,     xb[n_full * 4 + 0], d);
                    sum += dot_half_kq2_sym_scalar(tb.qs + 8, xb[n_full * 4 + 1], d);
                }
            } else {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KVQ4DBlock*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float d = fp16_to_fp32(wrow[blk].d_fp16);
                    sum += dot_half_kvq4d_scalar(wrow[blk], 0, xb[blk * 2 + 0], d);
                    sum += dot_half_kvq4d_scalar(wrow[blk], 1, xb[blk * 2 + 1], d);
                }
            }
            yb[m] = sum;
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2,fma,f16c")))
inline int32_t hsum_i32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline float f16_to_f32_fast(uint16_t h) {
    return _cvtsh_ss(h);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_kq4_avx2(const uint8_t* qs) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(raw, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    return _mm256_set_m128i(hi, lo);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_lo2_avx2(const uint8_t* lo2) {
    // Replicate the 8 bytes into all four 64-bit lanes and shift each lane right by {0, 2, 4, 6}.
    __m256i rep = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo2)));
    const __m256i shifts = _mm256_set_epi64x(6, 4, 2, 0);
    // Note: shift on uint64_t shifts across byte boundaries, so mask 0x03 per byte MUST follow.
    __m256i shifted = _mm256_srlv_epi64(rep, shifts);
    return _mm256_and_si256(shifted, _mm256_set1_epi8(0x03));
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_hi1_to_bit2_avx2(const uint8_t* hi1) {
    // 5-uop GFNI-free unpack (Comet Lake optimal): vpbroadcastd + in-lane vpshufb + mask/cmp/and.
    int32_t raw32 = 0;
    std::memcpy(&raw32, hi1, 4);
    const __m256i bcast = _mm256_set1_epi32(raw32);
    const __m256i shuf = _mm256_set_epi8(
        3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2,
        1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    const __m256i rep = _mm256_shuffle_epi8(bcast, shuf);
    const __m256i bit_masks = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit_masks), bit_masks);
    return _mm256_and_si256(nz, _mm256_set1_epi8(0x04));
}

inline bool use_nta_prefetch() {
    static const bool enabled = (std::getenv("KETTLE_NO_NTA") == nullptr);
    return enabled;
}

__attribute__((target("avx2,fma,f16c")))
inline void prefetch_4rows_nta(const void* r0, const void* r1, const void* r2, const void* r3, size_t off_bytes) {
    _mm_prefetch(static_cast<const char*>(r0) + off_bytes, _MM_HINT_NTA);
    _mm_prefetch(static_cast<const char*>(r1) + off_bytes, _MM_HINT_NTA);
    _mm_prefetch(static_cast<const char*>(r2) + off_bytes, _MM_HINT_NTA);
    _mm_prefetch(static_cast<const char*>(r3) + off_bytes, _MM_HINT_NTA);
}

__attribute__((target("avx2,fma,f16c")))
inline int32_t dot_u8s8_avx2(__m256i w_u8, __m256i x_s8, __m256i ones16) {
    __m256i prod16 = _mm256_maddubs_epi16(w_u8, x_s8);
    __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
    return hsum_i32_avx2(prod32);
}

// 4-row-wide horizontal sum: reduces four 8xint32 YMM vectors into one __m128i = [s0, s1, s2, s3].
__attribute__((target("avx2,fma,f16c")))
inline __m128i hsum4_i32_avx2(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    __m256i s01 = _mm256_hadd_epi32(v0, v1);
    __m256i s23 = _mm256_hadd_epi32(v2, v3);
    __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i dot_u8s8_avx2_vec(__m256i w_u8, __m256i x_s8, __m256i ones16) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, x_s8), ones16);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_kq2_sym_avx2(const uint8_t* qs) {
    const __m256i c = unpack_lo2_avx2(qs);
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kKq2SymLut));
    const __m256i lut256 = _mm256_set_m128i(lut128, lut128);
    return _mm256_shuffle_epi8(lut256, c);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_kvq4d_half_base_avx2(const uint8_t* idx_c8, const uint8_t* idx_r8, int half) {
    __m128i ic_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_c8));
    __m128i ir_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx_r8));
    if (half != 0) {
        ic_raw = _mm_srli_epi16(ic_raw, 4);
        ir_raw = _mm_srli_epi16(ir_raw, 4);
    }
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    ic_raw = _mm_and_si128(ic_raw, mask0f);
    ir_raw = _mm_and_si128(ir_raw, mask0f);
    const __m256i ic_dup = _mm256_set_m128i(ic_raw, ic_raw);
    const __m256i ir_dup = _mm256_set_m128i(ir_raw, ir_raw);

    const __m256i lc01 = _mm256_set_m128i(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCoarse4D[1])),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCoarse4D[0])));
    const __m256i lc23 = _mm256_set_m128i(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCoarse4D[3])),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCoarse4D[2])));
    const __m256i c01 = _mm256_shuffle_epi8(lc01, ic_dup);
    const __m256i c23 = _mm256_shuffle_epi8(lc23, ic_dup);
    const __m256i coarse = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(c01, c23), _MM_SHUFFLE(3, 1, 2, 0));

    const __m256i lr01 = _mm256_set_m128i(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRes4D[1])),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRes4D[0])));
    const __m256i lr23 = _mm256_set_m128i(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRes4D[3])),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRes4D[2])));
    const __m256i r01 = _mm256_shuffle_epi8(lr01, ir_dup);
    const __m256i r23 = _mm256_shuffle_epi8(lr23, ir_dup);
    const __m256i res = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(r01, r23), _MM_SHUFFLE(3, 1, 2, 0));

    return _mm256_add_epi8(coarse, res);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_kvq4d_sign_mask_avx2(uint8_t s8) {
    const __m256i b = _mm256_set1_epi64x(static_cast<int64_t>(0x0101010101010101ULL * s8));
    const __m256i bit_masks = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(b, bit_masks), bit_masks);
    return _mm256_and_si256(nz, _mm256_set1_epi8(0x7f));
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i unpack_kvq4d_half_avx2(const KVQ4DBlock& wb, int half) {
    const uint8_t s8 = static_cast<uint8_t>((wb.signs >> (half * 8)) & 0xffu);
    return _mm256_xor_si256(unpack_kvq4d_half_base_avx2(wb.idx_coarse, wb.idx_res, half),
                            unpack_kvq4d_sign_mask_avx2(s8));
}

__attribute__((target("avx2,fma,f16c")))
void compute_rows_avx2(QuantFormat fmt,
                       const uint8_t* packed_w,
                       const ActBlockQ8* x_q8,
                       float* y,
                       size_t m_begin,
                       size_t m_end,
                       size_t M,
                       size_t K,
                       size_t B) {
    const size_t n_blocks_k = K / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (B == 1) {
        size_t m = m_begin;
        for (; m + 4 <= m_end; m += 4) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (fmt == QuantFormat::KQ4_R4) {
                const auto* w0 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 3) * n_blocks_k;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    if (do_nta && (blk & 3u) == 0 && (blk + 43 < n_blocks_k)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const int32_t zp = 8 * x_q8[blk].sum_q;
                    s0 += xs * f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(unpack_kq4_avx2(w0[blk].qs), xv, ones16) - zp);
                    s1 += xs * f16_to_f32_fast(w1[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(unpack_kq4_avx2(w1[blk].qs), xv, ones16) - zp);
                    s2 += xs * f16_to_f32_fast(w2[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(unpack_kq4_avx2(w2[blk].qs), xv, ones16) - zp);
                    s3 += xs * f16_to_f32_fast(w3[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(unpack_kq4_avx2(w3[blk].qs), xv, ones16) - zp);
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 3) * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const float xsum = static_cast<float>(x_q8[blk].sum_q);
                    __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2), unpack_hi1_to_bit2_avx2(w0[blk].hi1));
                    __m256i q1 = _mm256_or_si256(unpack_lo2_avx2(w1[blk].lo2), unpack_hi1_to_bit2_avx2(w1[blk].hi1));
                    __m256i q2 = _mm256_or_si256(unpack_lo2_avx2(w2[blk].lo2), unpack_hi1_to_bit2_avx2(w2[blk].hi1));
                    __m256i q3 = _mm256_or_si256(unpack_lo2_avx2(w3[blk].lo2), unpack_hi1_to_bit2_avx2(w3[blk].hi1));
                    s0 += xs * (f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(q0, xv, ones16)) + f16_to_f32_fast(w0[blk].m_fp16) * xsum);
                    s1 += xs * (f16_to_f32_fast(w1[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(q1, xv, ones16)) + f16_to_f32_fast(w1[blk].m_fp16) * xsum);
                    s2 += xs * (f16_to_f32_fast(w2[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(q2, xv, ones16)) + f16_to_f32_fast(w2[blk].m_fp16) * xsum);
                    s3 += xs * (f16_to_f32_fast(w3[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(q3, xv, ones16)) + f16_to_f32_fast(w3[blk].m_fp16) * xsum);
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 3) * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const float xsum = static_cast<float>(x_q8[blk].sum_q);
                    const __m128i d4 = hsum4_i32_avx2(
                        dot_u8s8_avx2_vec(unpack_lo2_avx2(w0[blk].qs), xv, ones16),
                        dot_u8s8_avx2_vec(unpack_lo2_avx2(w1[blk].qs), xv, ones16),
                        dot_u8s8_avx2_vec(unpack_lo2_avx2(w2[blk].qs), xv, ones16),
                        dot_u8s8_avx2_vec(unpack_lo2_avx2(w3[blk].qs), xv, ones16));
                    alignas(16) int32_t dv[4];
                    _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                    s0 += xs * (f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dv[0]) + f16_to_f32_fast(w0[blk].m_fp16) * xsum);
                    s1 += xs * (f16_to_f32_fast(w1[blk].d_fp16) * static_cast<float>(dv[1]) + f16_to_f32_fast(w1[blk].m_fp16) * xsum);
                    s2 += xs * (f16_to_f32_fast(w2[blk].d_fp16) * static_cast<float>(dv[2]) + f16_to_f32_fast(w2[blk].m_fp16) * xsum);
                    s3 += xs * (f16_to_f32_fast(w3[blk].d_fp16) * static_cast<float>(dv[3]) + f16_to_f32_fast(w3[blk].m_fp16) * xsum);
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 0) * n64;
                const auto* w1 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 1) * n64;
                const auto* w2 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 2) * n64;
                const auto* w3 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 3) * n64;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n64; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 28 < n64)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w0[blk].hi1 + h * 4));
                        const __m256i q1 = _mm256_or_si256(unpack_lo2_avx2(w1[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w1[blk].hi1 + h * 4));
                        const __m256i q2 = _mm256_or_si256(unpack_lo2_avx2(w2[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w2[blk].hi1 + h * 4));
                        const __m256i q3 = _mm256_or_si256(unpack_lo2_avx2(w3[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w3[blk].hi1 + h * 4));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_avx2_vec(q0, xv, ones16), dot_u8s8_avx2_vec(q1, xv, ones16),
                            dot_u8s8_avx2_vec(q2, xv, ones16), dot_u8s8_avx2_vec(q3, xv, ones16));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const float xs = xb.scale;
                        const float xsum = static_cast<float>(xb.sum_q);
                        s0 += xs * (f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dv[0]) + f16_to_f32_fast(w0[blk].m_fp16) * xsum);
                        s1 += xs * (f16_to_f32_fast(w1[blk].d_fp16) * static_cast<float>(dv[1]) + f16_to_f32_fast(w1[blk].m_fp16) * xsum);
                        s2 += xs * (f16_to_f32_fast(w2[blk].d_fp16) * static_cast<float>(dv[2]) + f16_to_f32_fast(w2[blk].m_fp16) * xsum);
                        s3 += xs * (f16_to_f32_fast(w3[blk].d_fp16) * static_cast<float>(dv[3]) + f16_to_f32_fast(w3[blk].m_fp16) * xsum);
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const size_t rb = row_bytes_kq2_128_sym(K);
                const uint8_t* r0 = packed_w + (m + 0) * rb;
                const uint8_t* r1 = packed_w + (m + 1) * rb;
                const uint8_t* r2 = packed_w + (m + 2) * rb;
                const uint8_t* r3 = packed_w + (m + 3) * rb;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n_full; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 23 < n_full)) {
                        prefetch_4rows_nta(r0 + blk * sizeof(KQ2_128Block), r1 + blk * sizeof(KQ2_128Block),
                                           r2 + blk * sizeof(KQ2_128Block), r3 + blk * sizeof(KQ2_128Block), 768);
                    }
                    const auto& w0 = reinterpret_cast<const KQ2_128Block*>(r0)[blk];
                    const auto& w1 = reinterpret_cast<const KQ2_128Block*>(r1)[blk];
                    const auto& w2 = reinterpret_cast<const KQ2_128Block*>(r2)[blk];
                    const auto& w3 = reinterpret_cast<const KQ2_128Block*>(r3)[blk];
                    const float wd0 = f16_to_f32_fast(w0.d_fp16), wd1 = f16_to_f32_fast(w1.d_fp16);
                    const float wd2 = f16_to_f32_fast(w2.d_fp16), wd3 = f16_to_f32_fast(w3.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const auto& xb = x_q8[blk * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w0.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w1.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w2.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w3.qs + h * 8), xv, ones16));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 32 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(dv[3] - zp);
                    }
                }
                if (has_tail) {
                    const size_t off = n_full * sizeof(KQ2_128Block);
                    const auto& w0 = *reinterpret_cast<const KQ2_64Tail*>(r0 + off);
                    const auto& w1 = *reinterpret_cast<const KQ2_64Tail*>(r1 + off);
                    const auto& w2 = *reinterpret_cast<const KQ2_64Tail*>(r2 + off);
                    const auto& w3 = *reinterpret_cast<const KQ2_64Tail*>(r3 + off);
                    const float wd0 = f16_to_f32_fast(w0.d_fp16), wd1 = f16_to_f32_fast(w1.d_fp16);
                    const float wd2 = f16_to_f32_fast(w2.d_fp16), wd3 = f16_to_f32_fast(w3.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[n_full * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w0.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w1.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w2.qs + h * 8), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kq2_sym_avx2(w3.qs + h * 8), xv, ones16));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 32 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(dv[3] - zp);
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 0) * n64;
                const auto* w1 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 1) * n64;
                const auto* w2 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 2) * n64;
                const auto* w3 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 3) * n64;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n64; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 39 < n64)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    const float wd0 = f16_to_f32_fast(w0[blk].d_fp16), wd1 = f16_to_f32_fast(w1[blk].d_fp16);
                    const float wd2 = f16_to_f32_fast(w2[blk].d_fp16), wd3 = f16_to_f32_fast(w3[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_avx2_vec(unpack_kvq4d_half_avx2(w0[blk], h), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kvq4d_half_avx2(w1[blk], h), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kvq4d_half_avx2(w2[blk], h), xv, ones16),
                            dot_u8s8_avx2_vec(unpack_kvq4d_half_avx2(w3[blk], h), xv, ones16));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 127 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(2 * dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(2 * dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(2 * dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(2 * dv[3] - zp);
                    }
                }
            }
            y[m + 0] = s0;
            y[m + 1] = s1;
            y[m + 2] = s2;
            y[m + 3] = s3;
        }
        for (; m < m_end; ++m) {
            float s = 0.0f;
            if (fmt == QuantFormat::KQ4_R4) {
                const auto* w0 = reinterpret_cast<const KQ4Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    s += x_q8[blk].scale * f16_to_f32_fast(w0[blk].d_fp16) *
                         static_cast<float>(dot_u8s8_avx2(unpack_kq4_avx2(w0[blk].qs), xv, ones16) - 8 * x_q8[blk].sum_q);
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ3Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2), unpack_hi1_to_bit2_avx2(w0[blk].hi1));
                    s += x_q8[blk].scale * (f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(q0, xv, ones16)) +
                                            f16_to_f32_fast(w0[blk].m_fp16) * static_cast<float>(x_q8[blk].sum_q));
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ2Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    s += x_q8[blk].scale * (f16_to_f32_fast(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_avx2(unpack_lo2_avx2(w0[blk].qs), xv, ones16)) +
                                            f16_to_f32_fast(w0[blk].m_fp16) * static_cast<float>(x_q8[blk].sum_q));
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KQ3_64Block*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = f16_to_f32_fast(w0[blk].d_fp16), wm = f16_to_f32_fast(w0[blk].m_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w0[blk].hi1 + h * 4));
                        s += xb.scale * (wd * static_cast<float>(dot_u8s8_avx2(q0, xv, ones16)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const uint8_t* r0 = packed_w + m * row_bytes_kq2_128_sym(K);
                for (size_t blk = 0; blk < n_full; ++blk) {
                    const auto& w0 = reinterpret_cast<const KQ2_128Block*>(r0)[blk];
                    const float wd = f16_to_f32_fast(w0.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const auto& xb = x_q8[blk * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(dot_u8s8_avx2(unpack_kq2_sym_avx2(w0.qs + h * 8), xv, ones16) - 32 * xb.sum_q);
                    }
                }
                if (has_tail) {
                    const auto& tb = *reinterpret_cast<const KQ2_64Tail*>(r0 + n_full * sizeof(KQ2_128Block));
                    const float wd = f16_to_f32_fast(tb.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[n_full * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(dot_u8s8_avx2(unpack_kq2_sym_avx2(tb.qs + h * 8), xv, ones16) - 32 * xb.sum_q);
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = f16_to_f32_fast(w0[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(2 * dot_u8s8_avx2(unpack_kvq4d_half_avx2(w0[blk], h), xv, ones16) - 127 * xb.sum_q);
                    }
                }
            }
            y[m] = s;
        }
        return;
    }

    // Multi-token GEMM (unpack weight ONCE, reuse across all B tokens!)
    for (size_t m = m_begin; m < m_end; ++m) {
        alignas(32) float acc[16]{};
        for (size_t b0 = 0; b0 < B; b0 += 16) {
            const size_t nb = std::min<size_t>(16, B - b0);
            for (size_t j = 0; j < nb; ++j) acc[j] = 0.0f;

            if (fmt == QuantFormat::KQ4_R4) {
                const auto* wrow = reinterpret_cast<const KQ4Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = unpack_kq4_avx2(wrow[blk].qs);
                    const float wd = f16_to_f32_fast(wrow[blk].d_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16) - 8 * xb.sum_q);
                    }
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ3Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = _mm256_or_si256(unpack_lo2_avx2(wrow[blk].lo2), unpack_hi1_to_bit2_avx2(wrow[blk].hi1));
                    const float wd = f16_to_f32_fast(wrow[blk].d_fp16);
                    const float wm = f16_to_f32_fast(wrow[blk].m_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ2Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = unpack_lo2_avx2(wrow[blk].qs);
                    const float wd = f16_to_f32_fast(wrow[blk].d_fp16);
                    const float wm = f16_to_f32_fast(wrow[blk].m_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KQ3_64Block*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = f16_to_f32_fast(wrow[blk].d_fp16);
                    const float wm = f16_to_f32_fast(wrow[blk].m_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = _mm256_or_si256(unpack_lo2_avx2(wrow[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(wrow[blk].hi1 + h * 4));
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 2 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16)) + wm * static_cast<float>(xb.sum_q));
                        }
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const uint8_t* wrow = packed_w + m * row_bytes_kq2_128_sym(K);
                for (size_t blk = 0; blk < n_full; ++blk) {
                    const auto& wb = reinterpret_cast<const KQ2_128Block*>(wrow)[blk];
                    const float wd = f16_to_f32_fast(wb.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const __m256i wv = unpack_kq2_sym_avx2(wb.qs + h * 8);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 4 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16) - 32 * xb.sum_q);
                        }
                    }
                }
                if (has_tail) {
                    const auto& tb = *reinterpret_cast<const KQ2_64Tail*>(wrow + n_full * sizeof(KQ2_128Block));
                    const float wd = f16_to_f32_fast(tb.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = unpack_kq2_sym_avx2(tb.qs + h * 8);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + n_full * 4 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_avx2(wv, xv, ones16) - 32 * xb.sum_q);
                        }
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KVQ4DBlock*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = f16_to_f32_fast(wrow[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = unpack_kvq4d_half_avx2(wrow[blk], h);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 2 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(2 * dot_u8s8_avx2(wv, xv, ones16) - 127 * xb.sum_q);
                        }
                    }
                }
            }
            for (size_t j = 0; j < nb; ++j) y[(b0 + j) * M + m] = acc[j];
        }
    }
}

#if KETTLE_HAS_GFNI_VNNI_INTRINSIC

// Expand 32 bits (4 bytes: hi1[0..3]) into 32 bytes in {0x00, 0x04} using a single GFNI affine op.
//
// In Intel's GF(2) affine transform vgf2p8affineqb(x, A, imm8):
//   For each 8-byte (64-bit) lane, output byte i (0..7) is matrix-vector product A_lane * x[i] XOR imm8.
//   Setting x[i] = (1 << i) in each 64-bit lane (0x8040201008040201), and setting row bit 2 (mask 0x04)
//   of the 8x8 matrix A_lane (i.e. byte index 5 of A_lane, since bit 2 of output corresponds to byte 5:
//   Intel row ordering is byte 7 = bit 0, byte 6 = bit 1, byte 5 = bit 2!) to hi1[lane]
//   yields: output[lane*8 + i] = ((hi1[lane] >> i) & 1) ? 0x04 : 0x00!
[[maybe_unused]] __attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i unpack_hi1_to_bit2_gfni(const uint8_t* hi1) {
    uint32_t h32 = 0;
    std::memcpy(&h32, hi1, 4);
    const __m256i x = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i A = _mm256_set_epi64x(
        static_cast<int64_t>(static_cast<uint64_t>((h32 >> 24) & 0xffu) << 40),
        static_cast<int64_t>(static_cast<uint64_t>((h32 >> 16) & 0xffu) << 40),
        static_cast<int64_t>(static_cast<uint64_t>((h32 >> 8) & 0xffu) << 40),
        static_cast<int64_t>(static_cast<uint64_t>(h32 & 0xffu) << 40));
    return _mm256_gf2p8affine_epi64_epi8(x, A, 0);
}

// Expand 2-bit codes [0..3] into non-linear symmetric alphabet {1, 23, 41, 63} via single GFNI affine op.
// Bit 0 = 1 (imm8=0x01); bits 1,2,4 = c0 (row=0x01); bits 3,5 = c1 (row=0x02); bits 6,7 = 0.
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i unpack_kq2_sym_gfni(const uint8_t* qs) {
    const __m256i c = unpack_lo2_avx2(qs);
    const __m256i A = _mm256_set1_epi64x(static_cast<int64_t>(0x0001010201020000ULL));
    return _mm256_gf2p8affine_epi64_epi8(c, A, 0x01);
}

// Expand 8 sign bits into 32 bytes in {0x00, 0x7F} (replicated across all 4 coordinate lanes) via single GFNI op.
__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i unpack_kvq4d_sign_mask_gfni(uint8_t s8) {
    const __m256i x = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i A = _mm256_set1_epi64x(static_cast<int64_t>(0x0101010101010100ULL * s8));
    return _mm256_gf2p8affine_epi64_epi8(x, A, 0);
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i unpack_kvq4d_half_gfni(const KVQ4DBlock& wb, int half) {
    const uint8_t s8 = static_cast<uint8_t>((wb.signs >> (half * 8)) & 0xffu);
    return _mm256_xor_si256(unpack_kvq4d_half_base_avx2(wb.idx_coarse, wb.idx_res, half),
                            unpack_kvq4d_sign_mask_gfni(s8));
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline __m256i dot_u8s8_vnni_vec(__m256i w_u8, __m256i x_s8) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_u8, x_s8);
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
inline int32_t dot_u8s8_vnni(__m256i w_u8, __m256i x_s8) {
    return hsum_i32_avx2(dot_u8s8_vnni_vec(w_u8, x_s8));
}

__attribute__((target("avx2,fma,f16c,avxvnni,gfni")))
void compute_rows_gfni_vnni(QuantFormat fmt,
                            const uint8_t* packed_w,
                            const ActBlockQ8* x_q8,
                            float* y,
                            size_t m_begin,
                            size_t m_end,
                            size_t M,
                            size_t K,
                            size_t B) {
    const size_t n_blocks_k = K / 32;

    if (B == 1) {
        size_t m = m_begin;
        for (; m + 4 <= m_end; m += 4) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (fmt == QuantFormat::KQ4_R4) {
                const auto* w0 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ4Block*>(packed_w) + (m + 3) * n_blocks_k;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    if (do_nta && (blk & 3u) == 0 && (blk + 43 < n_blocks_k)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const int32_t zp = 8 * x_q8[blk].sum_q;
                    s0 += xs * _cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(unpack_kq4_avx2(w0[blk].qs), xv) - zp);
                    s1 += xs * _cvtsh_ss(w1[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(unpack_kq4_avx2(w1[blk].qs), xv) - zp);
                    s2 += xs * _cvtsh_ss(w2[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(unpack_kq4_avx2(w2[blk].qs), xv) - zp);
                    s3 += xs * _cvtsh_ss(w3[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(unpack_kq4_avx2(w3[blk].qs), xv) - zp);
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ3Block*>(packed_w) + (m + 3) * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const float xsum = static_cast<float>(x_q8[blk].sum_q);
                    __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2), unpack_hi1_to_bit2_avx2(w0[blk].hi1));
                    __m256i q1 = _mm256_or_si256(unpack_lo2_avx2(w1[blk].lo2), unpack_hi1_to_bit2_avx2(w1[blk].hi1));
                    __m256i q2 = _mm256_or_si256(unpack_lo2_avx2(w2[blk].lo2), unpack_hi1_to_bit2_avx2(w2[blk].hi1));
                    __m256i q3 = _mm256_or_si256(unpack_lo2_avx2(w3[blk].lo2), unpack_hi1_to_bit2_avx2(w3[blk].hi1));
                    s0 += xs * (_cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(q0, xv)) + _cvtsh_ss(w0[blk].m_fp16) * xsum);
                    s1 += xs * (_cvtsh_ss(w1[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(q1, xv)) + _cvtsh_ss(w1[blk].m_fp16) * xsum);
                    s2 += xs * (_cvtsh_ss(w2[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(q2, xv)) + _cvtsh_ss(w2[blk].m_fp16) * xsum);
                    s3 += xs * (_cvtsh_ss(w3[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(q3, xv)) + _cvtsh_ss(w3[blk].m_fp16) * xsum);
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 0) * n_blocks_k;
                const auto* w1 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 1) * n_blocks_k;
                const auto* w2 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 2) * n_blocks_k;
                const auto* w3 = reinterpret_cast<const KQ2Block*>(packed_w) + (m + 3) * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    const float xs = x_q8[blk].scale;
                    const float xsum = static_cast<float>(x_q8[blk].sum_q);
                    const __m128i d4 = hsum4_i32_avx2(
                        dot_u8s8_vnni_vec(unpack_lo2_avx2(w0[blk].qs), xv),
                        dot_u8s8_vnni_vec(unpack_lo2_avx2(w1[blk].qs), xv),
                        dot_u8s8_vnni_vec(unpack_lo2_avx2(w2[blk].qs), xv),
                        dot_u8s8_vnni_vec(unpack_lo2_avx2(w3[blk].qs), xv));
                    alignas(16) int32_t dv[4];
                    _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                    s0 += xs * (_cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dv[0]) + _cvtsh_ss(w0[blk].m_fp16) * xsum);
                    s1 += xs * (_cvtsh_ss(w1[blk].d_fp16) * static_cast<float>(dv[1]) + _cvtsh_ss(w1[blk].m_fp16) * xsum);
                    s2 += xs * (_cvtsh_ss(w2[blk].d_fp16) * static_cast<float>(dv[2]) + _cvtsh_ss(w2[blk].m_fp16) * xsum);
                    s3 += xs * (_cvtsh_ss(w3[blk].d_fp16) * static_cast<float>(dv[3]) + _cvtsh_ss(w3[blk].m_fp16) * xsum);
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 0) * n64;
                const auto* w1 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 1) * n64;
                const auto* w2 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 2) * n64;
                const auto* w3 = reinterpret_cast<const KQ3_64Block*>(packed_w) + (m + 3) * n64;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n64; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 28 < n64)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w0[blk].hi1 + h * 4));
                        const __m256i q1 = _mm256_or_si256(unpack_lo2_avx2(w1[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w1[blk].hi1 + h * 4));
                        const __m256i q2 = _mm256_or_si256(unpack_lo2_avx2(w2[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w2[blk].hi1 + h * 4));
                        const __m256i q3 = _mm256_or_si256(unpack_lo2_avx2(w3[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w3[blk].hi1 + h * 4));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_vnni_vec(q0, xv), dot_u8s8_vnni_vec(q1, xv),
                            dot_u8s8_vnni_vec(q2, xv), dot_u8s8_vnni_vec(q3, xv));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const float xs = xb.scale;
                        const float xsum = static_cast<float>(xb.sum_q);
                        s0 += xs * (_cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dv[0]) + _cvtsh_ss(w0[blk].m_fp16) * xsum);
                        s1 += xs * (_cvtsh_ss(w1[blk].d_fp16) * static_cast<float>(dv[1]) + _cvtsh_ss(w1[blk].m_fp16) * xsum);
                        s2 += xs * (_cvtsh_ss(w2[blk].d_fp16) * static_cast<float>(dv[2]) + _cvtsh_ss(w2[blk].m_fp16) * xsum);
                        s3 += xs * (_cvtsh_ss(w3[blk].d_fp16) * static_cast<float>(dv[3]) + _cvtsh_ss(w3[blk].m_fp16) * xsum);
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const size_t rb = row_bytes_kq2_128_sym(K);
                const uint8_t* r0 = packed_w + (m + 0) * rb;
                const uint8_t* r1 = packed_w + (m + 1) * rb;
                const uint8_t* r2 = packed_w + (m + 2) * rb;
                const uint8_t* r3 = packed_w + (m + 3) * rb;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n_full; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 23 < n_full)) {
                        prefetch_4rows_nta(r0 + blk * sizeof(KQ2_128Block), r1 + blk * sizeof(KQ2_128Block),
                                           r2 + blk * sizeof(KQ2_128Block), r3 + blk * sizeof(KQ2_128Block), 768);
                    }
                    const auto& w0 = reinterpret_cast<const KQ2_128Block*>(r0)[blk];
                    const auto& w1 = reinterpret_cast<const KQ2_128Block*>(r1)[blk];
                    const auto& w2 = reinterpret_cast<const KQ2_128Block*>(r2)[blk];
                    const auto& w3 = reinterpret_cast<const KQ2_128Block*>(r3)[blk];
                    const float wd0 = _cvtsh_ss(w0.d_fp16), wd1 = _cvtsh_ss(w1.d_fp16);
                    const float wd2 = _cvtsh_ss(w2.d_fp16), wd3 = _cvtsh_ss(w3.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const auto& xb = x_q8[blk * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w0.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w1.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w2.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w3.qs + h * 8), xv));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 32 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(dv[3] - zp);
                    }
                }
                if (has_tail) {
                    const size_t off = n_full * sizeof(KQ2_128Block);
                    const auto& w0 = *reinterpret_cast<const KQ2_64Tail*>(r0 + off);
                    const auto& w1 = *reinterpret_cast<const KQ2_64Tail*>(r1 + off);
                    const auto& w2 = *reinterpret_cast<const KQ2_64Tail*>(r2 + off);
                    const auto& w3 = *reinterpret_cast<const KQ2_64Tail*>(r3 + off);
                    const float wd0 = _cvtsh_ss(w0.d_fp16), wd1 = _cvtsh_ss(w1.d_fp16);
                    const float wd2 = _cvtsh_ss(w2.d_fp16), wd3 = _cvtsh_ss(w3.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[n_full * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w0.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w1.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w2.qs + h * 8), xv),
                            dot_u8s8_vnni_vec(unpack_kq2_sym_gfni(w3.qs + h * 8), xv));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 32 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(dv[3] - zp);
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 0) * n64;
                const auto* w1 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 1) * n64;
                const auto* w2 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 2) * n64;
                const auto* w3 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + (m + 3) * n64;
                const bool do_nta = use_nta_prefetch();
                for (size_t blk = 0; blk < n64; ++blk) {
                    if (do_nta && (blk & 1u) == 0 && (blk + 39 < n64)) {
                        prefetch_4rows_nta(w0 + blk, w1 + blk, w2 + blk, w3 + blk, 768);
                    }
                    const float wd0 = _cvtsh_ss(w0[blk].d_fp16), wd1 = _cvtsh_ss(w1[blk].d_fp16);
                    const float wd2 = _cvtsh_ss(w2[blk].d_fp16), wd3 = _cvtsh_ss(w3[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m128i d4 = hsum4_i32_avx2(
                            dot_u8s8_vnni_vec(unpack_kvq4d_half_gfni(w0[blk], h), xv),
                            dot_u8s8_vnni_vec(unpack_kvq4d_half_gfni(w1[blk], h), xv),
                            dot_u8s8_vnni_vec(unpack_kvq4d_half_gfni(w2[blk], h), xv),
                            dot_u8s8_vnni_vec(unpack_kvq4d_half_gfni(w3[blk], h), xv));
                        alignas(16) int32_t dv[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(dv), d4);
                        const int32_t zp = 127 * xb.sum_q;
                        const float xs = xb.scale;
                        s0 += xs * wd0 * static_cast<float>(2 * dv[0] - zp);
                        s1 += xs * wd1 * static_cast<float>(2 * dv[1] - zp);
                        s2 += xs * wd2 * static_cast<float>(2 * dv[2] - zp);
                        s3 += xs * wd3 * static_cast<float>(2 * dv[3] - zp);
                    }
                }
            }
            y[m + 0] = s0;
            y[m + 1] = s1;
            y[m + 2] = s2;
            y[m + 3] = s3;
        }
        for (; m < m_end; ++m) {
            float s = 0.0f;
            if (fmt == QuantFormat::KQ4_R4) {
                const auto* w0 = reinterpret_cast<const KQ4Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    s += x_q8[blk].scale * _cvtsh_ss(w0[blk].d_fp16) *
                         static_cast<float>(dot_u8s8_vnni(unpack_kq4_avx2(w0[blk].qs), xv) - 8 * x_q8[blk].sum_q);
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ3Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2), unpack_hi1_to_bit2_avx2(w0[blk].hi1));
                    s += x_q8[blk].scale * (_cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(q0, xv)) +
                                            _cvtsh_ss(w0[blk].m_fp16) * static_cast<float>(x_q8[blk].sum_q));
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* w0 = reinterpret_cast<const KQ2Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[blk].qs));
                    s += x_q8[blk].scale * (_cvtsh_ss(w0[blk].d_fp16) * static_cast<float>(dot_u8s8_vnni(unpack_lo2_avx2(w0[blk].qs), xv)) +
                                            _cvtsh_ss(w0[blk].m_fp16) * static_cast<float>(x_q8[blk].sum_q));
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KQ3_64Block*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = _cvtsh_ss(w0[blk].d_fp16), wm = _cvtsh_ss(w0[blk].m_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        const __m256i q0 = _mm256_or_si256(unpack_lo2_avx2(w0[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(w0[blk].hi1 + h * 4));
                        s += xb.scale * (wd * static_cast<float>(dot_u8s8_vnni(q0, xv)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const uint8_t* r0 = packed_w + m * row_bytes_kq2_128_sym(K);
                for (size_t blk = 0; blk < n_full; ++blk) {
                    const auto& w0 = reinterpret_cast<const KQ2_128Block*>(r0)[blk];
                    const float wd = _cvtsh_ss(w0.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const auto& xb = x_q8[blk * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(dot_u8s8_vnni(unpack_kq2_sym_gfni(w0.qs + h * 8), xv) - 32 * xb.sum_q);
                    }
                }
                if (has_tail) {
                    const auto& tb = *reinterpret_cast<const KQ2_64Tail*>(r0 + n_full * sizeof(KQ2_128Block));
                    const float wd = _cvtsh_ss(tb.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[n_full * 4 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(dot_u8s8_vnni(unpack_kq2_sym_gfni(tb.qs + h * 8), xv) - 32 * xb.sum_q);
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* w0 = reinterpret_cast<const KVQ4DBlock*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = _cvtsh_ss(w0[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const auto& xb = x_q8[blk * 2 + h];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        s += xb.scale * wd * static_cast<float>(2 * dot_u8s8_vnni(unpack_kvq4d_half_gfni(w0[blk], h), xv) - 127 * xb.sum_q);
                    }
                }
            }
            y[m] = s;
        }
        return;
    }

    // Multi-token GEMM (unpack weight ONCE with GFNI, feed B tokens into AVX-VNNI vpdpbusd!)
    for (size_t m = m_begin; m < m_end; ++m) {
        alignas(32) float acc[16]{};
        for (size_t b0 = 0; b0 < B; b0 += 16) {
            const size_t nb = std::min<size_t>(16, B - b0);
            for (size_t j = 0; j < nb; ++j) acc[j] = 0.0f;

            if (fmt == QuantFormat::KQ4_R4) {
                const auto* wrow = reinterpret_cast<const KQ4Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = unpack_kq4_avx2(wrow[blk].qs);
                    const float wd = _cvtsh_ss(wrow[blk].d_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_vnni(wv, xv) - 8 * xb.sum_q);
                    }
                }
            } else if (fmt == QuantFormat::KQ3_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ3Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = _mm256_or_si256(unpack_lo2_avx2(wrow[blk].lo2), unpack_hi1_to_bit2_avx2(wrow[blk].hi1));
                    const float wd = _cvtsh_ss(wrow[blk].d_fp16);
                    const float wm = _cvtsh_ss(wrow[blk].m_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_vnni(wv, xv)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ2_GFNI) {
                const auto* wrow = reinterpret_cast<const KQ2Block*>(packed_w) + m * n_blocks_k;
                for (size_t blk = 0; blk < n_blocks_k; ++blk) {
                    const __m256i wv = unpack_lo2_avx2(wrow[blk].qs);
                    const float wd = _cvtsh_ss(wrow[blk].d_fp16);
                    const float wm = _cvtsh_ss(wrow[blk].m_fp16);
                    for (size_t j = 0; j < nb; ++j) {
                        const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                        acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_vnni(wv, xv)) + wm * static_cast<float>(xb.sum_q));
                    }
                }
            } else if (fmt == QuantFormat::KQ3_64_GFNI) {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KQ3_64Block*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = _cvtsh_ss(wrow[blk].d_fp16);
                    const float wm = _cvtsh_ss(wrow[blk].m_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = _mm256_or_si256(unpack_lo2_avx2(wrow[blk].lo2 + h * 8), unpack_hi1_to_bit2_avx2(wrow[blk].hi1 + h * 4));
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 2 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * (wd * static_cast<float>(dot_u8s8_vnni(wv, xv)) + wm * static_cast<float>(xb.sum_q));
                        }
                    }
                }
            } else if (fmt == QuantFormat::KQ2_128_SYM) {
                const size_t n_full = K / 128;
                const bool has_tail = (K % 128) == 64;
                const uint8_t* wrow = packed_w + m * row_bytes_kq2_128_sym(K);
                for (size_t blk = 0; blk < n_full; ++blk) {
                    const auto& wb = reinterpret_cast<const KQ2_128Block*>(wrow)[blk];
                    const float wd = _cvtsh_ss(wb.d_fp16);
                    for (int h = 0; h < 4; ++h) {
                        const __m256i wv = unpack_kq2_sym_gfni(wb.qs + h * 8);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 4 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_vnni(wv, xv) - 32 * xb.sum_q);
                        }
                    }
                }
                if (has_tail) {
                    const auto& tb = *reinterpret_cast<const KQ2_64Tail*>(wrow + n_full * sizeof(KQ2_128Block));
                    const float wd = _cvtsh_ss(tb.d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = unpack_kq2_sym_gfni(tb.qs + h * 8);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + n_full * 4 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(dot_u8s8_vnni(wv, xv) - 32 * xb.sum_q);
                        }
                    }
                }
            } else {
                const size_t n64 = K / 64;
                const auto* wrow = reinterpret_cast<const KVQ4DBlock*>(packed_w) + m * n64;
                for (size_t blk = 0; blk < n64; ++blk) {
                    const float wd = _cvtsh_ss(wrow[blk].d_fp16);
                    for (int h = 0; h < 2; ++h) {
                        const __m256i wv = unpack_kvq4d_half_gfni(wrow[blk], h);
                        for (size_t j = 0; j < nb; ++j) {
                            const auto& xb = x_q8[(b0 + j) * n_blocks_k + blk * 2 + h];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                            acc[j] += xb.scale * wd * static_cast<float>(2 * dot_u8s8_vnni(wv, xv) - 127 * xb.sum_q);
                        }
                    }
                }
            }
            for (size_t j = 0; j < nb; ++j) y[(b0 + j) * M + m] = acc[j];
        }
    }
}

#endif // KETTLE_HAS_GFNI_VNNI_INTRINSIC
#endif // __x86_64__

} // namespace

void gemm_sub4(QuantFormat fmt,
               KernelBackend backend,
               const uint8_t* packed_w,
               const ActBlockQ8* x_q8,
               float* y,
               size_t M,
               size_t K,
               size_t B,
               HybridPool* pool,
               bool prefill_mode) {
    const KernelBackend chosen = resolve_kernel_backend(backend);

    auto run_range = [=](size_t mb, size_t me, int) {
#if defined(__x86_64__) || defined(_M_X64)
#if KETTLE_HAS_GFNI_VNNI_INTRINSIC
        if (chosen == KernelBackend::GfniVnni) {
            compute_rows_gfni_vnni(fmt, packed_w, x_q8, y, mb, me, M, K, B);
            return;
        }
#endif
        if (chosen == KernelBackend::Avx2Fma) {
            compute_rows_avx2(fmt, packed_w, x_q8, y, mb, me, M, K, B);
            return;
        }
#endif
        compute_rows_scalar(fmt, packed_w, x_q8, y, mb, me, M, K, B);
    };

    if (!pool) {
        run_range(0, M, 0);
    } else if (prefill_mode) {
        pool->dispatch_prefill(M, 4, run_range);
    } else {
        pool->dispatch_decode(M, 4, run_range);
    }
}

} // namespace kettle
