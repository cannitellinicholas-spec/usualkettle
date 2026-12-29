#include "kettle/ssm_kernels.hpp"
#include "kettle/kernels.hpp"
#include "kettle/scheduler.hpp"

#include <algorithm>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle {
namespace {

#if defined(__x86_64__) || defined(_M_X64)
// Same MXCSR RAII as ops.cpp KettleFtzGuard. MXCSR is per-thread, so this must
// be constructed inside each worker callback, not only on the dispatching thread.
struct KettleFtzGuard {
    unsigned int saved_mxcsr;
    KettleFtzGuard() noexcept : saved_mxcsr(_mm_getcsr()) {
        _mm_setcsr(saved_mxcsr | 0x8040u); // FTZ (bit 15) + DAZ (bit 6)
    }
    ~KettleFtzGuard() noexcept {
        _mm_setcsr(saved_mxcsr);
    }
};
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
inline float hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline void mamba2_head_fused_fp32_avx2(size_t head_dim,
                                        size_t d_state,
                                        float* s_h,
                                        const float* x_h,
                                        const float* B_g,
                                        const float* C_g,
                                        float dt_h,
                                        float dec_h,
                                        float D_h,
                                        float* y_h) {
    const __m256 v_dec = _mm256_set1_ps(dec_h);
    for (size_t p = 0; p < head_dim; ++p) {
        const float xp = x_h[p];
        const __m256 v_dtx = _mm256_set1_ps(dt_h * xp);
        float* s_row = s_h + p * d_state;
        __m256 acc = _mm256_setzero_ps();
        size_t n = 0;
        for (; n + 8 <= d_state; n += 8) {
            __m256 s = _mm256_loadu_ps(s_row + n);
            __m256 bv = _mm256_loadu_ps(B_g + n);
            __m256 cv = _mm256_loadu_ps(C_g + n);
            s = _mm256_fmadd_ps(v_dec, s, _mm256_mul_ps(v_dtx, bv));
            _mm256_storeu_ps(s_row + n, s);
            acc = _mm256_fmadd_ps(s, cv, acc);
        }
        float sum = hsum_f32_avx2(acc);
        for (; n < d_state; ++n) {
            float sn = dec_h * s_row[n] + (dt_h * xp) * B_g[n];
            s_row[n] = sn;
            sum += sn * C_g[n];
        }
        y_h[p] = sum + D_h * xp;
    }
}

__attribute__((target("avx2,fma,f16c")))
inline void mamba2_head_fused_fp16_avx2(size_t head_dim,
                                        size_t d_state,
                                        uint16_t* s_h,
                                        const float* x_h,
                                        const float* B_g,
                                        const float* C_g,
                                        float dt_h,
                                        float dec_h,
                                        float D_h,
                                        float* y_h) {
    const __m256 v_dec = _mm256_set1_ps(dec_h);
    for (size_t p = 0; p < head_dim; ++p) {
        const float xp = x_h[p];
        const __m256 v_dtx = _mm256_set1_ps(dt_h * xp);
        uint16_t* s_row = s_h + p * d_state;
        __m256 acc = _mm256_setzero_ps();
        size_t n = 0;
        for (; n + 8 <= d_state; n += 8) {
            __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + n));
            __m256 s = _mm256_cvtph_ps(sh);
            __m256 bv = _mm256_loadu_ps(B_g + n);
            __m256 cv = _mm256_loadu_ps(C_g + n);
            s = _mm256_fmadd_ps(v_dec, s, _mm256_mul_ps(v_dtx, bv));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(s_row + n), _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
            acc = _mm256_fmadd_ps(s, cv, acc);
        }
        float sum = hsum_f32_avx2(acc);
        for (; n < d_state; ++n) {
            float sn = dec_h * fp16_to_fp32(s_row[n]) + (dt_h * xp) * B_g[n];
            s_row[n] = fp32_to_fp16(sn);
            sum += sn * C_g[n];
        }
        y_h[p] = sum + D_h * xp;
    }
}

__attribute__((target("avx2,fma,f16c")))
inline void deltanet_head_fused_fp32_avx2(size_t head_dim,
                                          size_t d_state,
                                          float* s_h,
                                          const float* q_h,
                                          const float* k_h,
                                          const float* v_h,
                                          float alpha_h,
                                          float beta_h,
                                          float* o_h) {
    alignas(32) float v_pred[256];
    alignas(32) float delta[256];
    std::vector<float> heap_tmp;
    float* vp = v_pred;
    float* dl = delta;
    if (head_dim > 256) {
        heap_tmp.resize(head_dim * 2, 0.0f);
        vp = heap_tmp.data();
        dl = vp + head_dim;
    } else {
        std::fill(vp, vp + head_dim, 0.0f);
    }

    // Pass 1 (L2-resident): compute v_pred = (alpha * S)^T k without writing S back!
    for (size_t kk = 0; kk < d_state; ++kk) {
        const __m256 vak = _mm256_set1_ps(alpha_h * k_h[kk]);
        const float* s_row = s_h + kk * head_dim;
        size_t vv = 0;
        for (; vv + 8 <= head_dim; vv += 8) {
            __m256 p = _mm256_loadu_ps(vp + vv);
            __m256 s = _mm256_loadu_ps(s_row + vv);
            _mm256_storeu_ps(vp + vv, _mm256_fmadd_ps(s, vak, p));
        }
        for (; vv < head_dim; ++vv) vp[vv] += s_row[vv] * (alpha_h * k_h[kk]);
    }

    for (size_t vv = 0; vv < head_dim; ++vv) {
        dl[vv] = beta_h * (v_h[vv] - vp[vv]);
        o_h[vv] = 0.0f;
    }

    // Pass 2 (fused decay + rank-1 delta update + readout o = S_new^T q in ONE sweep!)
    const __m256 v_alpha = _mm256_set1_ps(alpha_h);
    for (size_t kk = 0; kk < d_state; ++kk) {
        const __m256 v_k = _mm256_set1_ps(k_h[kk]);
        const __m256 v_q = _mm256_set1_ps(q_h[kk]);
        float* s_row = s_h + kk * head_dim;
        size_t vv = 0;
        for (; vv + 8 <= head_dim; vv += 8) {
            __m256 s = _mm256_loadu_ps(s_row + vv);
            __m256 dv = _mm256_loadu_ps(dl + vv);
            __m256 s_new = _mm256_fmadd_ps(v_alpha, s, _mm256_mul_ps(v_k, dv));
            _mm256_storeu_ps(s_row + vv, s_new);
            __m256 ov = _mm256_loadu_ps(o_h + vv);
            _mm256_storeu_ps(o_h + vv, _mm256_fmadd_ps(s_new, v_q, ov));
        }
        for (; vv < head_dim; ++vv) {
            float sn = alpha_h * s_row[vv] + k_h[kk] * dl[vv];
            s_row[vv] = sn;
            o_h[vv] += sn * q_h[kk];
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
inline void deltanet_head_fused_fp16_avx2(size_t head_dim,
                                          size_t d_state,
                                          uint16_t* s_h,
                                          const float* q_h,
                                          const float* k_h,
                                          const float* v_h,
                                          float alpha_h,
                                          float beta_h,
                                          float* o_h) {
    alignas(32) float v_pred[256];
    alignas(32) float delta[256];
    std::vector<float> heap_tmp;
    float* vp = v_pred;
    float* dl = delta;
    if (head_dim > 256) {
        heap_tmp.resize(head_dim * 2, 0.0f);
        vp = heap_tmp.data();
        dl = vp + head_dim;
    } else {
        std::fill(vp, vp + head_dim, 0.0f);
    }

    // Pass 1 (32 KiB FP16 state fits inside Raptor Cove 48 KiB L1d!)
    for (size_t kk = 0; kk < d_state; ++kk) {
        const __m256 vak = _mm256_set1_ps(alpha_h * k_h[kk]);
        const uint16_t* s_row = s_h + kk * head_dim;
        size_t vv = 0;
        for (; vv + 8 <= head_dim; vv += 8) {
            __m256 p = _mm256_loadu_ps(vp + vv);
            __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + vv)));
            _mm256_storeu_ps(vp + vv, _mm256_fmadd_ps(s, vak, p));
        }
        for (; vv < head_dim; ++vv) vp[vv] += fp16_to_fp32(s_row[vv]) * (alpha_h * k_h[kk]);
    }

    for (size_t vv = 0; vv < head_dim; ++vv) {
        dl[vv] = beta_h * (v_h[vv] - vp[vv]);
        o_h[vv] = 0.0f;
    }

    // Pass 2 (fused decay + delta update + readout, FP32 math -> FP16 store)
    const __m256 v_alpha = _mm256_set1_ps(alpha_h);
    for (size_t kk = 0; kk < d_state; ++kk) {
        const __m256 v_k = _mm256_set1_ps(k_h[kk]);
        const __m256 v_q = _mm256_set1_ps(q_h[kk]);
        uint16_t* s_row = s_h + kk * head_dim;
        size_t vv = 0;
        for (; vv + 8 <= head_dim; vv += 8) {
            __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + vv)));
            __m256 dv = _mm256_loadu_ps(dl + vv);
            __m256 s_new = _mm256_fmadd_ps(v_alpha, s, _mm256_mul_ps(v_k, dv));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(s_row + vv), _mm256_cvtps_ph(s_new, _MM_FROUND_TO_NEAREST_INT));
            __m256 ov = _mm256_loadu_ps(o_h + vv);
            _mm256_storeu_ps(o_h + vv, _mm256_fmadd_ps(s_new, v_q, ov));
        }
        for (; vv < head_dim; ++vv) {
            float sn = alpha_h * fp16_to_fp32(s_row[vv]) + k_h[kk] * dl[vv];
            s_row[vv] = fp32_to_fp16(sn);
            o_h[vv] += sn * q_h[kk];
        }
    }
}
#endif

} // namespace

// --- Mamba-2 ---

void mamba2_step_unfused_ref(const Mamba2Shape& sh,
                             float* state_fp32,
                             float* scratch_fp32,
                             const float* x,
                             const float* B,
                             const float* C,
                             const float* dt,
                             const float* decay,
                             const float* D,
                             float* y,
                             HybridPool* pool) {
    const size_t heads_per_group = sh.n_heads / sh.n_groups;
    const size_t h_stride = sh.head_dim * sh.d_state;
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        for (size_t h = hb; h < he; ++h) {
            const size_t g = h / heads_per_group;
            float* s_h = state_fp32 + h * h_stride;
            float* sc_h = scratch_fp32 + h * h_stride;
            const float* x_h = x + h * sh.head_dim;
            const float* B_g = B + g * sh.d_state;
            const float* C_g = C + g * sh.d_state;
            const float dec_h = decay[h];
            const float dt_h = dt[h];
            float* y_h = y + h * sh.head_dim;

            // Pass 1: decay state -> scratch
            for (size_t i = 0; i < h_stride; ++i) sc_h[i] = dec_h * s_h[i];
            // Pass 2: rank-1 update scratch -> state
            for (size_t p = 0; p < sh.head_dim; ++p) {
                float dtx = dt_h * x_h[p];
                for (size_t n = 0; n < sh.d_state; ++n) {
                    s_h[p * sh.d_state + n] = sc_h[p * sh.d_state + n] + dtx * B_g[n];
                }
            }
            // Pass 3: readout state @ C + D*x
            for (size_t p = 0; p < sh.head_dim; ++p) {
                float sum = 0.0f;
                for (size_t n = 0; n < sh.d_state; ++n) sum += s_h[p * sh.d_state + n] * C_g[n];
                y_h[p] = sum + D[h] * x_h[p];
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

void mamba2_step_fused_fp32(const Mamba2Shape& sh,
                            float* state_fp32,
                            const float* x,
                            const float* B,
                            const float* C,
                            const float* dt,
                            const float* decay,
                            const float* D,
                            float* y,
                            HybridPool* pool) {
    const size_t heads_per_group = sh.n_heads / sh.n_groups;
    const size_t h_stride = sh.head_dim * sh.d_state;
    const bool use_avx2 = kernel_backend_supported(KernelBackend::Avx2Fma);
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        for (size_t h = hb; h < he; ++h) {
            const size_t g = h / heads_per_group;
            float* s_h = state_fp32 + h * h_stride;
            const float* x_h = x + h * sh.head_dim;
            const float* B_g = B + g * sh.d_state;
            const float* C_g = C + g * sh.d_state;
            float* y_h = y + h * sh.head_dim;
#if defined(__x86_64__) || defined(_M_X64)
            if (use_avx2) {
                mamba2_head_fused_fp32_avx2(sh.head_dim, sh.d_state, s_h, x_h, B_g, C_g, dt[h], decay[h], D[h], y_h);
                continue;
            }
#endif
            (void)use_avx2;
            for (size_t p = 0; p < sh.head_dim; ++p) {
                float dtx = dt[h] * x_h[p];
                float sum = 0.0f;
                for (size_t n = 0; n < sh.d_state; ++n) {
                    float sn = decay[h] * s_h[p * sh.d_state + n] + dtx * B_g[n];
                    s_h[p * sh.d_state + n] = sn;
                    sum += sn * C_g[n];
                }
                y_h[p] = sum + D[h] * x_h[p];
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

void mamba2_step_fused_fp16_state(const Mamba2Shape& sh,
                                  uint16_t* state_fp16,
                                  const float* x,
                                  const float* B,
                                  const float* C,
                                  const float* dt,
                                  const float* decay,
                                  const float* D,
                                  float* y,
                                  HybridPool* pool) {
    const size_t heads_per_group = sh.n_heads / sh.n_groups;
    const size_t h_stride = sh.head_dim * sh.d_state;
    const bool use_avx2 = kernel_backend_supported(KernelBackend::Avx2Fma);
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        for (size_t h = hb; h < he; ++h) {
            const size_t g = h / heads_per_group;
            uint16_t* s_h = state_fp16 + h * h_stride;
            const float* x_h = x + h * sh.head_dim;
            const float* B_g = B + g * sh.d_state;
            const float* C_g = C + g * sh.d_state;
            float* y_h = y + h * sh.head_dim;
#if defined(__x86_64__) || defined(_M_X64)
            if (use_avx2) {
                mamba2_head_fused_fp16_avx2(sh.head_dim, sh.d_state, s_h, x_h, B_g, C_g, dt[h], decay[h], D[h], y_h);
                continue;
            }
#endif
            (void)use_avx2;
            for (size_t p = 0; p < sh.head_dim; ++p) {
                float dtx = dt[h] * x_h[p];
                float sum = 0.0f;
                for (size_t n = 0; n < sh.d_state; ++n) {
                    float sn = decay[h] * fp16_to_fp32(s_h[p * sh.d_state + n]) + dtx * B_g[n];
                    s_h[p * sh.d_state + n] = fp32_to_fp16(sn);
                    sum += sn * C_g[n];
                }
                y_h[p] = sum + D[h] * x_h[p];
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

// --- Gated DeltaNet ---

void deltanet_step_unfused_ref(const DeltaNetShape& sh,
                               float* state_fp32,
                               float* scratch_fp32,
                               const float* q,
                               const float* k,
                               const float* v,
                               const float* alpha,
                               const float* beta,
                               float* out,
                               HybridPool* pool) {
    const size_t h_stride = sh.d_state * sh.head_dim;
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        std::vector<float> vp(sh.head_dim, 0.0f);
        std::vector<float> dl(sh.head_dim, 0.0f);
        for (size_t h = hb; h < he; ++h) {
            float* s_h = state_fp32 + h * h_stride;
            float* sc_h = scratch_fp32 + h * h_stride;
            const float* q_h = q + h * sh.d_state;
            const float* k_h = k + h * sh.d_state;
            const float* v_h = v + h * sh.head_dim;
            float* o_h = out + h * sh.head_dim;

            // Pass 1: decay state -> scratch
            for (size_t i = 0; i < h_stride; ++i) sc_h[i] = alpha[h] * s_h[i];
            // Pass 2: v_pred = scratch^T k
            std::fill(vp.begin(), vp.end(), 0.0f);
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                for (size_t vv = 0; vv < sh.head_dim; ++vv) vp[vv] += sc_h[kk * sh.head_dim + vv] * k_h[kk];
            }
            for (size_t vv = 0; vv < sh.head_dim; ++vv) dl[vv] = beta[h] * (v_h[vv] - vp[vv]);
            // Pass 3: rank-1 update scratch -> state
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                for (size_t vv = 0; vv < sh.head_dim; ++vv) {
                    s_h[kk * sh.head_dim + vv] = sc_h[kk * sh.head_dim + vv] + k_h[kk] * dl[vv];
                }
            }
            // Pass 4: readout out = state^T q
            std::fill(o_h, o_h + sh.head_dim, 0.0f);
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                for (size_t vv = 0; vv < sh.head_dim; ++vv) o_h[vv] += s_h[kk * sh.head_dim + vv] * q_h[kk];
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

void deltanet_step_fused_fp32(const DeltaNetShape& sh,
                              float* state_fp32,
                              const float* q,
                              const float* k,
                              const float* v,
                              const float* alpha,
                              const float* beta,
                              float* out,
                              HybridPool* pool) {
    const size_t h_stride = sh.d_state * sh.head_dim;
    const bool use_avx2 = kernel_backend_supported(KernelBackend::Avx2Fma);
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        std::vector<float> vp, dl;
        for (size_t h = hb; h < he; ++h) {
            float* s_h = state_fp32 + h * h_stride;
            const float* q_h = q + h * sh.d_state;
            const float* k_h = k + h * sh.d_state;
            const float* v_h = v + h * sh.head_dim;
            float* o_h = out + h * sh.head_dim;
#if defined(__x86_64__) || defined(_M_X64)
            if (use_avx2) {
                deltanet_head_fused_fp32_avx2(sh.head_dim, sh.d_state, s_h, q_h, k_h, v_h, alpha[h], beta[h], o_h);
                continue;
            }
#endif
            (void)use_avx2;
            vp.assign(sh.head_dim, 0.0f);
            dl.resize(sh.head_dim);
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                float ak = alpha[h] * k_h[kk];
                for (size_t vv = 0; vv < sh.head_dim; ++vv) vp[vv] += s_h[kk * sh.head_dim + vv] * ak;
            }
            for (size_t vv = 0; vv < sh.head_dim; ++vv) {
                dl[vv] = beta[h] * (v_h[vv] - vp[vv]);
                o_h[vv] = 0.0f;
            }
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                for (size_t vv = 0; vv < sh.head_dim; ++vv) {
                    float sn = alpha[h] * s_h[kk * sh.head_dim + vv] + k_h[kk] * dl[vv];
                    s_h[kk * sh.head_dim + vv] = sn;
                    o_h[vv] += sn * q_h[kk];
                }
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

void deltanet_step_fused_fp16_state(const DeltaNetShape& sh,
                                    uint16_t* state_fp16,
                                    const float* q,
                                    const float* k,
                                    const float* v,
                                    const float* alpha,
                                    const float* beta,
                                    float* out,
                                    HybridPool* pool) {
    const size_t h_stride = sh.d_state * sh.head_dim;
    const bool use_avx2 = kernel_backend_supported(KernelBackend::Avx2Fma);
    auto run_h = [&](size_t hb, size_t he, int) {
#if defined(__x86_64__) || defined(_M_X64)
        const KettleFtzGuard ftz_guard;
#endif
        std::vector<float> vp, dl;
        for (size_t h = hb; h < he; ++h) {
            uint16_t* s_h = state_fp16 + h * h_stride;
            const float* q_h = q + h * sh.d_state;
            const float* k_h = k + h * sh.d_state;
            const float* v_h = v + h * sh.head_dim;
            float* o_h = out + h * sh.head_dim;
#if defined(__x86_64__) || defined(_M_X64)
            if (use_avx2) {
                deltanet_head_fused_fp16_avx2(sh.head_dim, sh.d_state, s_h, q_h, k_h, v_h, alpha[h], beta[h], o_h);
                continue;
            }
#endif
            (void)use_avx2;
            vp.assign(sh.head_dim, 0.0f);
            dl.resize(sh.head_dim);
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                float ak = alpha[h] * k_h[kk];
                for (size_t vv = 0; vv < sh.head_dim; ++vv) vp[vv] += fp16_to_fp32(s_h[kk * sh.head_dim + vv]) * ak;
            }
            for (size_t vv = 0; vv < sh.head_dim; ++vv) {
                dl[vv] = beta[h] * (v_h[vv] - vp[vv]);
                o_h[vv] = 0.0f;
            }
            for (size_t kk = 0; kk < sh.d_state; ++kk) {
                for (size_t vv = 0; vv < sh.head_dim; ++vv) {
                    float sn = alpha[h] * fp16_to_fp32(s_h[kk * sh.head_dim + vv]) + k_h[kk] * dl[vv];
                    s_h[kk * sh.head_dim + vv] = fp32_to_fp16(sn);
                    o_h[vv] += sn * q_h[kk];
                }
            }
        }
    };
    if (pool) pool->dispatch_decode(sh.n_heads, 1, run_h);
    else run_h(0, sh.n_heads, 0);
}

} // namespace kettle
