// Isolated matched UK-114 test. Compile with -O3 -std=c++17 -fno-fast-math -ffp-contract=off -mavx2 -mfma
#include <immintrin.h>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <chrono>
#include <random>
#define KETTLE_RESTRICT __restrict__
static inline float kettle_hsum_ps_avx2(__m256 v) {
    __m128 l = _mm256_castps256_ps128(v);
    __m128 h = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(l, h);
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(s);
}

static inline float kettle_dot_f32_avx2(const float * KETTLE_RESTRICT a, const float * KETTLE_RESTRICT b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float sum = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void kettle_gdn_step_row_fused_range(
        int64_t S_v,
        int64_t j0,
        int64_t j1,
        float * KETTLE_RESTRICT s_out,
        const float * KETTLE_RESTRICT k_d,
        const float * KETTLE_RESTRICT v_d,
        const float * KETTLE_RESTRICT q_d,
        const float * KETTLE_RESTRICT decay_vec, // nullptr when !kda
        float decay_scalar,
        float beta_val,
        float scale,
        float * KETTLE_RESTRICT attn_data) {     // nullptr for pending-token replay
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (!decay_vec) {
        const __m256 v_dec = _mm256_set1_ps(decay_scalar);
        int64_t j = j0;
        for (; j + 1 < j1; j += 2) {
            float * r0 = s_out + j * S_v;
            float * r1 = r0 + S_v;
            __m256 k0_0 = _mm256_setzero_ps(), k0_1 = k0_0, k0_2 = k0_0, k0_3 = k0_0;
            __m256 k1_0 = k0_0, k1_1 = k0_0, k1_2 = k0_0, k1_3 = k0_0;
            int64_t i = 0;
            for (; i + 32 <= S_v; i += 32) {
                const __m256 kv0 = _mm256_loadu_ps(k_d + i);
                const __m256 kv1 = _mm256_loadu_ps(k_d + i + 8);
                const __m256 kv2 = _mm256_loadu_ps(k_d + i + 16);
                const __m256 kv3 = _mm256_loadu_ps(k_d + i + 24);
                k0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i),      kv0, k0_0);
                k1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i),      kv0, k1_0);
                k0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 8),  kv1, k0_1);
                k1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 8),  kv1, k1_1);
                k0_2 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 16), kv2, k0_2);
                k1_2 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 16), kv2, k1_2);
                k0_3 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 24), kv3, k0_3);
                k1_3 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 24), kv3, k1_3);
            }
            for (; i + 8 <= S_v; i += 8) {
                const __m256 kv = _mm256_loadu_ps(k_d + i);
                k0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), kv, k0_0);
                k1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), kv, k1_0);
            }
            float dot0 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(k0_0, k0_1), _mm256_add_ps(k0_2, k0_3)));
            float dot1 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(k1_0, k1_1), _mm256_add_ps(k1_2, k1_3)));
            for (; i < S_v; ++i) {
                dot0 += r0[i] * k_d[i];
                dot1 += r1[i] * k_d[i];
            }
            const float d0 = (v_d[j]     - dot0 * decay_scalar) * beta_val;
            const float d1 = (v_d[j + 1] - dot1 * decay_scalar) * beta_val;
            const __m256 vd0 = _mm256_set1_ps(d0);
            const __m256 vd1 = _mm256_set1_ps(d1);

            if (attn_data) {
                __m256 q0_0 = _mm256_setzero_ps(), q0_1 = q0_0, q0_2 = q0_0, q0_3 = q0_0;
                __m256 q1_0 = q0_0, q1_1 = q0_0, q1_2 = q0_0, q1_3 = q0_0;
                i = 0;
                for (; i + 32 <= S_v; i += 32) {
                    const __m256 kv0 = _mm256_loadu_ps(k_d + i),      qv0 = _mm256_loadu_ps(q_d + i);
                    const __m256 kv1 = _mm256_loadu_ps(k_d + i + 8),  qv1 = _mm256_loadu_ps(q_d + i + 8);
                    const __m256 kv2 = _mm256_loadu_ps(k_d + i + 16), qv2 = _mm256_loadu_ps(q_d + i + 16);
                    const __m256 kv3 = _mm256_loadu_ps(k_d + i + 24), qv3 = _mm256_loadu_ps(q_d + i + 24);
                    __m256 s0_0 = _mm256_fmadd_ps(kv0, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i),      v_dec));
                    __m256 s1_0 = _mm256_fmadd_ps(kv0, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i),      v_dec));
                    __m256 s0_1 = _mm256_fmadd_ps(kv1, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 8),  v_dec));
                    __m256 s1_1 = _mm256_fmadd_ps(kv1, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 8),  v_dec));
                    __m256 s0_2 = _mm256_fmadd_ps(kv2, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 16), v_dec));
                    __m256 s1_2 = _mm256_fmadd_ps(kv2, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 16), v_dec));
                    __m256 s0_3 = _mm256_fmadd_ps(kv3, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 24), v_dec));
                    __m256 s1_3 = _mm256_fmadd_ps(kv3, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 24), v_dec));
                    _mm256_storeu_ps(r0 + i,      s0_0); _mm256_storeu_ps(r1 + i,      s1_0);
                    _mm256_storeu_ps(r0 + i + 8,  s0_1); _mm256_storeu_ps(r1 + i + 8,  s1_1);
                    _mm256_storeu_ps(r0 + i + 16, s0_2); _mm256_storeu_ps(r1 + i + 16, s1_2);
                    _mm256_storeu_ps(r0 + i + 24, s0_3); _mm256_storeu_ps(r1 + i + 24, s1_3);
                    q0_0 = _mm256_fmadd_ps(s0_0, qv0, q0_0); q1_0 = _mm256_fmadd_ps(s1_0, qv0, q1_0);
                    q0_1 = _mm256_fmadd_ps(s0_1, qv1, q0_1); q1_1 = _mm256_fmadd_ps(s1_1, qv1, q1_1);
                    q0_2 = _mm256_fmadd_ps(s0_2, qv2, q0_2); q1_2 = _mm256_fmadd_ps(s1_2, qv2, q1_2);
                    q0_3 = _mm256_fmadd_ps(s0_3, qv3, q0_3); q1_3 = _mm256_fmadd_ps(s1_3, qv3, q1_3);
                }
                for (; i + 8 <= S_v; i += 8) {
                    const __m256 kv = _mm256_loadu_ps(k_d + i), qv = _mm256_loadu_ps(q_d + i);
                    __m256 s0 = _mm256_fmadd_ps(kv, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i), v_dec));
                    __m256 s1 = _mm256_fmadd_ps(kv, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i), v_dec));
                    _mm256_storeu_ps(r0 + i, s0); _mm256_storeu_ps(r1 + i, s1);
                    q0_0 = _mm256_fmadd_ps(s0, qv, q0_0); q1_0 = _mm256_fmadd_ps(s1, qv, q1_0);
                }
                float qdot0 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(q0_0, q0_1), _mm256_add_ps(q0_2, q0_3)));
                float qdot1 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(q1_0, q1_1), _mm256_add_ps(q1_2, q1_3)));
                for (; i < S_v; ++i) {
                    float s0 = r0[i] * decay_scalar + k_d[i] * d0; r0[i] = s0; qdot0 += s0 * q_d[i];
                    float s1 = r1[i] * decay_scalar + k_d[i] * d1; r1[i] = s1; qdot1 += s1 * q_d[i];
                }
                attn_data[j]     = qdot0 * scale;
                attn_data[j + 1] = qdot1 * scale;
            } else {
                i = 0;
                for (; i + 32 <= S_v; i += 32) {
                    const __m256 kv0 = _mm256_loadu_ps(k_d + i),      kv1 = _mm256_loadu_ps(k_d + i + 8);
                    const __m256 kv2 = _mm256_loadu_ps(k_d + i + 16), kv3 = _mm256_loadu_ps(k_d + i + 24);
                    _mm256_storeu_ps(r0 + i,      _mm256_fmadd_ps(kv0, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i),      v_dec)));
                    _mm256_storeu_ps(r1 + i,      _mm256_fmadd_ps(kv0, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i),      v_dec)));
                    _mm256_storeu_ps(r0 + i + 8,  _mm256_fmadd_ps(kv1, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 8),  v_dec)));
                    _mm256_storeu_ps(r1 + i + 8,  _mm256_fmadd_ps(kv1, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 8),  v_dec)));
                    _mm256_storeu_ps(r0 + i + 16, _mm256_fmadd_ps(kv2, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 16), v_dec)));
                    _mm256_storeu_ps(r1 + i + 16, _mm256_fmadd_ps(kv2, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 16), v_dec)));
                    _mm256_storeu_ps(r0 + i + 24, _mm256_fmadd_ps(kv3, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 24), v_dec)));
                    _mm256_storeu_ps(r1 + i + 24, _mm256_fmadd_ps(kv3, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 24), v_dec)));
                }
                for (; i + 8 <= S_v; i += 8) {
                    const __m256 kv = _mm256_loadu_ps(k_d + i);
                    _mm256_storeu_ps(r0 + i, _mm256_fmadd_ps(kv, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i), v_dec)));
                    _mm256_storeu_ps(r1 + i, _mm256_fmadd_ps(kv, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i), v_dec)));
                }
                for (; i < S_v; ++i) {
                    r0[i] = r0[i] * decay_scalar + k_d[i] * d0;
                    r1[i] = r1[i] * decay_scalar + k_d[i] * d1;
                }
            }
        }
        for (; j < j1; ++j) {
            float * row = s_out + j * S_v;
            float dot_k = kettle_dot_f32_avx2(row, k_d, S_v);
            const float d_j = (v_d[j] - dot_k * decay_scalar) * beta_val;
            const __m256 v_dj = _mm256_set1_ps(d_j);
            if (attn_data) {
                __m256 q0 = _mm256_setzero_ps(), q1 = q0, q2 = q0, q3 = q0;
                int64_t i = 0;
                for (; i + 32 <= S_v; i += 32) {
                    __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i),      v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i),      v_dec));
                    __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i + 8),  v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i + 8),  v_dec));
                    __m256 s2 = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i + 16), v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i + 16), v_dec));
                    __m256 s3 = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i + 24), v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i + 24), v_dec));
                    _mm256_storeu_ps(row + i, s0); _mm256_storeu_ps(row + i + 8, s1);
                    _mm256_storeu_ps(row + i + 16, s2); _mm256_storeu_ps(row + i + 24, s3);
                    q0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q_d + i),      q0);
                    q1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(q_d + i + 8),  q1);
                    q2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(q_d + i + 16), q2);
                    q3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(q_d + i + 24), q3);
                }
                for (; i + 8 <= S_v; i += 8) {
                    __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i), v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i), v_dec));
                    _mm256_storeu_ps(row + i, s0);
                    q0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q_d + i), q0);
                }
                float dot_q = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3)));
                for (; i < S_v; ++i) {
                    float sn = row[i] * decay_scalar + k_d[i] * d_j; row[i] = sn; dot_q += sn * q_d[i];
                }
                attn_data[j] = dot_q * scale;
            } else {
                int64_t i = 0;
                for (; i + 8 <= S_v; i += 8) {
                    _mm256_storeu_ps(row + i, _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i), v_dj, _mm256_mul_ps(_mm256_loadu_ps(row + i), v_dec)));
                }
                for (; i < S_v; ++i) row[i] = row[i] * decay_scalar + k_d[i] * d_j;
            }
        }
        return;
    } else {
        alignas(32) float k_dec_buf[512];
        const bool use_kdec = (S_v <= 512);
        if (use_kdec) {
            int64_t i = 0;
            for (; i + 8 <= S_v; i += 8) {
                _mm256_store_ps(k_dec_buf + i, _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i), _mm256_loadu_ps(k_d + i)));
            }
            for (; i < S_v; ++i) k_dec_buf[i] = decay_vec[i] * k_d[i];
        }
        int64_t j = j0;
        for (; j + 1 < j1; j += 2) {
            float * r0 = s_out + j * S_v;
            float * r1 = r0 + S_v;
            __m256 k0_0 = _mm256_setzero_ps(), k0_1 = k0_0, k0_2 = k0_0, k0_3 = k0_0;
            __m256 k1_0 = k0_0, k1_1 = k0_0, k1_2 = k0_0, k1_3 = k0_0;
            int64_t i = 0;
            for (; i + 32 <= S_v; i += 32) {
                __m256 kv0, kv1, kv2, kv3;
                if (use_kdec) {
                    kv0 = _mm256_load_ps(k_dec_buf + i);      kv1 = _mm256_load_ps(k_dec_buf + i + 8);
                    kv2 = _mm256_load_ps(k_dec_buf + i + 16); kv3 = _mm256_load_ps(k_dec_buf + i + 24);
                } else {
                    kv0 = _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i),      _mm256_loadu_ps(k_d + i));
                    kv1 = _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i + 8),  _mm256_loadu_ps(k_d + i + 8));
                    kv2 = _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i + 16), _mm256_loadu_ps(k_d + i + 16));
                    kv3 = _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i + 24), _mm256_loadu_ps(k_d + i + 24));
                }
                k0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i),      kv0, k0_0); k1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i),      kv0, k1_0);
                k0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 8),  kv1, k0_1); k1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 8),  kv1, k1_1);
                k0_2 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 16), kv2, k0_2); k1_2 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 16), kv2, k1_2);
                k0_3 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 24), kv3, k0_3); k1_3 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 24), kv3, k1_3);
            }
            for (; i + 8 <= S_v; i += 8) {
                __m256 kv = use_kdec ? _mm256_load_ps(k_dec_buf + i) : _mm256_mul_ps(_mm256_loadu_ps(decay_vec + i), _mm256_loadu_ps(k_d + i));
                k0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), kv, k0_0);
                k1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), kv, k1_0);
            }
            float dot0 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(k0_0, k0_1), _mm256_add_ps(k0_2, k0_3)));
            float dot1 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(k1_0, k1_1), _mm256_add_ps(k1_2, k1_3)));
            for (; i < S_v; ++i) {
                float kv = use_kdec ? k_dec_buf[i] : (decay_vec[i] * k_d[i]);
                dot0 += r0[i] * kv; dot1 += r1[i] * kv;
            }
            const float d0 = (v_d[j]     - dot0) * beta_val;
            const float d1 = (v_d[j + 1] - dot1) * beta_val;
            const __m256 vd0 = _mm256_set1_ps(d0);
            const __m256 vd1 = _mm256_set1_ps(d1);

            if (attn_data) {
                __m256 q0_0 = _mm256_setzero_ps(), q0_1 = q0_0, q0_2 = q0_0, q0_3 = q0_0;
                __m256 q1_0 = q0_0, q1_1 = q0_0, q1_2 = q0_0, q1_3 = q0_0;
                i = 0;
                for (; i + 32 <= S_v; i += 32) {
                    const __m256 kv0 = _mm256_loadu_ps(k_d + i),      dv0 = _mm256_loadu_ps(decay_vec + i),      qv0 = _mm256_loadu_ps(q_d + i);
                    const __m256 kv1 = _mm256_loadu_ps(k_d + i + 8),  dv1 = _mm256_loadu_ps(decay_vec + i + 8),  qv1 = _mm256_loadu_ps(q_d + i + 8);
                    const __m256 kv2 = _mm256_loadu_ps(k_d + i + 16), dv2 = _mm256_loadu_ps(decay_vec + i + 16), qv2 = _mm256_loadu_ps(q_d + i + 16);
                    const __m256 kv3 = _mm256_loadu_ps(k_d + i + 24), dv3 = _mm256_loadu_ps(decay_vec + i + 24), qv3 = _mm256_loadu_ps(q_d + i + 24);
                    __m256 s0_0 = _mm256_fmadd_ps(kv0, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i),      dv0));
                    __m256 s1_0 = _mm256_fmadd_ps(kv0, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i),      dv0));
                    __m256 s0_1 = _mm256_fmadd_ps(kv1, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 8),  dv1));
                    __m256 s1_1 = _mm256_fmadd_ps(kv1, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 8),  dv1));
                    __m256 s0_2 = _mm256_fmadd_ps(kv2, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 16), dv2));
                    __m256 s1_2 = _mm256_fmadd_ps(kv2, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 16), dv2));
                    __m256 s0_3 = _mm256_fmadd_ps(kv3, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i + 24), dv3));
                    __m256 s1_3 = _mm256_fmadd_ps(kv3, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i + 24), dv3));
                    _mm256_storeu_ps(r0 + i,      s0_0); _mm256_storeu_ps(r1 + i,      s1_0);
                    _mm256_storeu_ps(r0 + i + 8,  s0_1); _mm256_storeu_ps(r1 + i + 8,  s1_1);
                    _mm256_storeu_ps(r0 + i + 16, s0_2); _mm256_storeu_ps(r1 + i + 16, s1_2);
                    _mm256_storeu_ps(r0 + i + 24, s0_3); _mm256_storeu_ps(r1 + i + 24, s1_3);
                    q0_0 = _mm256_fmadd_ps(s0_0, qv0, q0_0); q1_0 = _mm256_fmadd_ps(s1_0, qv0, q1_0);
                    q0_1 = _mm256_fmadd_ps(s0_1, qv1, q0_1); q1_1 = _mm256_fmadd_ps(s1_1, qv1, q1_1);
                    q0_2 = _mm256_fmadd_ps(s0_2, qv2, q0_2); q1_2 = _mm256_fmadd_ps(s1_2, qv2, q1_2);
                    q0_3 = _mm256_fmadd_ps(s0_3, qv3, q0_3); q1_3 = _mm256_fmadd_ps(s1_3, qv3, q1_3);
                }
                for (; i + 8 <= S_v; i += 8) {
                    const __m256 kv = _mm256_loadu_ps(k_d + i), dv = _mm256_loadu_ps(decay_vec + i), qv = _mm256_loadu_ps(q_d + i);
                    __m256 s0 = _mm256_fmadd_ps(kv, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i), dv));
                    __m256 s1 = _mm256_fmadd_ps(kv, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i), dv));
                    _mm256_storeu_ps(r0 + i, s0); _mm256_storeu_ps(r1 + i, s1);
                    q0_0 = _mm256_fmadd_ps(s0, qv, q0_0); q1_0 = _mm256_fmadd_ps(s1, qv, q1_0);
                }
                float qdot0 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(q0_0, q0_1), _mm256_add_ps(q0_2, q0_3)));
                float qdot1 = kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(q1_0, q1_1), _mm256_add_ps(q1_2, q1_3)));
                for (; i < S_v; ++i) {
                    float s0 = r0[i] * decay_vec[i] + k_d[i] * d0; r0[i] = s0; qdot0 += s0 * q_d[i];
                    float s1 = r1[i] * decay_vec[i] + k_d[i] * d1; r1[i] = s1; qdot1 += s1 * q_d[i];
                }
                attn_data[j]     = qdot0 * scale;
                attn_data[j + 1] = qdot1 * scale;
            } else {
                for (i = 0; i + 8 <= S_v; i += 8) {
                    const __m256 kv = _mm256_loadu_ps(k_d + i), dv = _mm256_loadu_ps(decay_vec + i);
                    _mm256_storeu_ps(r0 + i, _mm256_fmadd_ps(kv, vd0, _mm256_mul_ps(_mm256_loadu_ps(r0 + i), dv)));
                    _mm256_storeu_ps(r1 + i, _mm256_fmadd_ps(kv, vd1, _mm256_mul_ps(_mm256_loadu_ps(r1 + i), dv)));
                }
                for (; i < S_v; ++i) {
                    r0[i] = r0[i] * decay_vec[i] + k_d[i] * d0;
                    r1[i] = r1[i] * decay_vec[i] + k_d[i] * d1;
                }
            }
        }
        for (; j < j1; ++j) {
            float * row = s_out + j * S_v;
            float dot_k = 0.0f;
            for (int64_t i = 0; i < S_v; ++i) dot_k += row[i] * (use_kdec ? k_dec_buf[i] : (decay_vec[i] * k_d[i]));
            const float d_j = (v_d[j] - dot_k) * beta_val;
            float dot_q = 0.0f;
            for (int64_t i = 0; i < S_v; ++i) {
                float sn = row[i] * decay_vec[i] + k_d[i] * d_j;
                row[i] = sn;
                if (attn_data) dot_q += sn * q_d[i];
            }
            if (attn_data) attn_data[j] = dot_q * scale;
        }
        return;
    }
#else
    for (int64_t j = j0; j < j1; ++j) {
        float * row = s_out + j * S_v;
        float dot_k = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            dot_k += row[i] * (decay_vec ? decay_vec[i] : decay_scalar) * k_d[i];
        }
        const float d_j = (v_d[j] - dot_k) * beta_val;
        float dot_q = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            float sn = row[i] * (decay_vec ? decay_vec[i] : decay_scalar) + k_d[i] * d_j;
            row[i] = sn;
            if (attn_data) dot_q += sn * q_d[i];
        }
        if (attn_data) attn_data[j] = dot_q * scale;
    }
#endif
}
// UK-114 fixed width GDN. Keep the original 4-accumulator reduction
// and the original eager state update on every row.
static inline float kettle_strip4_dot128(const float * KETTLE_RESTRICT r,
                                         const float * KETTLE_RESTRICT k) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int t = 0; t != 128; t += 32) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(r+t),    _mm256_loadu_ps(k+t),    a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(r+t+8),  _mm256_loadu_ps(k+t+8),  b);
        c = _mm256_fmadd_ps(_mm256_loadu_ps(r+t+16), _mm256_loadu_ps(k+t+16), c);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(r+t+24), _mm256_loadu_ps(k+t+24), d);
    }
    return kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(a,b), _mm256_add_ps(c,d)));
}

static inline float kettle_strip4_update128(float * KETTLE_RESTRICT r,
                                             const float * KETTLE_RESTRICT k,
                                             const float * KETTLE_RESTRICT q,
                                             __m256 decay, float delta) {
    const __m256 d = _mm256_set1_ps(delta);
    __m256 v[4] = {};
    for (int t = 0; t != 128; t += 32) {
        for (int u = 0; u != 4; ++u) {
            int i = t + 8*u;
            const __m256 row = _mm256_fmadd_ps(_mm256_loadu_ps(k+i), d, _mm256_mul_ps(_mm256_loadu_ps(r+i), decay));
            _mm256_storeu_ps(r+i, row);
            v[u] = _mm256_fmadd_ps(row, _mm256_loadu_ps(q+i), v[u]);
        }
    }
    return kettle_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(v[0],v[1]), _mm256_add_ps(v[2],v[3])));
}

static inline void kettle_strip4_128(int64_t lo, int64_t hi, float * KETTLE_RESTRICT state,
                                       const float * KETTLE_RESTRICT k, const float * KETTLE_RESTRICT v,
                                       const float * KETTLE_RESTRICT q, float decay, float beta, float scale,
                                       float * KETTLE_RESTRICT out) {
    const __m256 decay8 = _mm256_set1_ps(decay);
    for (int64_t j=lo; j<hi; j+=4) {
        float * base = state + j * 128;
        const float d0 = (v[j]   - kettle_strip4_dot128(base,     k) * decay) * beta;
        const float d1 = (v[j+1] - kettle_strip4_dot128(base+128, k) * decay) * beta;
        const float d2 = (v[j+2] - kettle_strip4_dot128(base+256, k) * decay) * beta;
        const float d3 = (v[j+3] - kettle_strip4_dot128(base+384, k) * decay) * beta;
        out[j]   = kettle_strip4_update128(base,     k, q, decay8, d0) * scale;
        out[j+1] = kettle_strip4_update128(base+128, k, q, decay8, d1) * scale;
        out[j+2] = kettle_strip4_update128(base+256, k, q, decay8, d2) * scale;
        out[j+3] = kettle_strip4_update128(base+384, k, q, decay8, d3) * scale;
    }
}
using F = std::vector<float>;
using clock_type = std::chrono::steady_clock;
constexpr int S=128;
struct Input { float k[S], q[S], v[S], decay, beta, scale; };
static std::mt19937 gen(17051);
float randf() { return static_cast<float>(int(gen() % 2049)-1024) / 1024.f; }
static Input make() {
    Input a{};
    for (int i=0;i<S;++i) {
        a.k[i]=randf()*.1f; a.q[i]=randf()*.1f; a.v[i]=randf();
    }
    a.decay=.94f+randf()*.059f; a.beta=.5f+randf()*.45f; a.scale=1/std::sqrt(float(S));
    return a;
}
using Fn=void(*)(int,int,int,float*,const Input&,float*);
__attribute__((noinline)) void baseline(int width,int lo,int hi,float* state,const Input& a,float* out) {
    kettle_gdn_step_row_fused_range(width,lo,hi,state,a.k,a.v,a.q,nullptr,a.decay,a.beta,a.scale,out);
}
__attribute__((noinline)) void candidate(int width,int lo,int hi,float* state,const Input& a,float* out) {
    if (width==128 && (hi-lo)%4==0) kettle_strip4_128(lo,hi,state,a.k,a.v,a.q,a.decay,a.beta,a.scale,out);
    else kettle_gdn_step_row_fused_range(width,lo,hi,state,a.k,a.v,a.q,nullptr,a.decay,a.beta,a.scale,out);
}
double max_abs=0;
int comparisons=0;
bool verify(int lo,int hi) {
    F m(S*S), x(S,42.0f), y(x);
    for (auto &v:m) v=randf()*.3f;
    F n(m);
    std::vector<double> ref(m.begin(),m.end());
    for (int t=0;t<32;++t) {
        Input a=make();
        baseline(S,lo,hi,m.data(),a,x.data());
        candidate(S,lo,hi,n.data(),a,y.data());
        if (std::memcmp(m.data(),n.data(),m.size()*4)||std::memcmp(x.data(),y.data(),S*4)) return false;
        ++comparisons;
        for (int j=lo;j<hi;++j) {
            double* row=ref.data()+j*S;
            double rk=0, rq=0;
            for (int i=0;i<S;++i) rk+=row[i]*a.k[i];
            double diff=(double(a.v[j])-rk*a.decay)*a.beta;
            for (int i=0;i<S;++i) {
                row[i]=row[i]*a.decay+diff*a.k[i];
                rq+=row[i]*a.q[i];
                max_abs=std::max(max_abs,std::abs(row[i]-n[j*S+i]));
            }
            max_abs=std::max(max_abs,std::abs(y[j]-rq*a.scale));
        }
    }
    return max_abs<2e-6;
}
double med(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return (x[(x.size()-1)/2]+x[x.size()/2])/2;
}
static volatile float guard = 0;
bool bench(int heads) {
    constexpr int pairs=24;
    const int calls=1024;
    F initial(heads*S*S);
    for (auto &x:initial) x=randf()*.15f;
    F state(initial), out(heads*S);
    std::vector<Input> tokens(calls);
    for(auto& a:tokens) a=make();
    auto run=[&](Fn fn) {
        state=initial;
        auto start=clock_type::now();
        for(int t=0;t<calls;++t){
            int h=t%heads;
            fn(S,0,S,state.data()+h*S*S,tokens[t],out.data()+h*S);
        }
        auto end=clock_type::now();
        guard=guard+out[1]+state[0];
        return std::chrono::duration<double,std::nano>(end-start).count()/calls;
    };
    std::vector<double> a,b,ratios;
    run(baseline);run(candidate);
    int wins=0;
    for(int p=0;p<pairs;++p){
        double x,y;
        if(p&1) {y=run(candidate);x=run(baseline);} else {x=run(baseline);y=run(candidate);}
        a.push_back(x);b.push_back(y);ratios.push_back(x/y);
        wins+=x>y;
    }
    std::printf("{\"heads\":%d,\"pairs\":%d,\"calls_per_arm\":%d,\"base_ns\":%.3f,\"strip4_ns\":%.3f,\"median_speedup\":%.6f,\"wins\":%d,\"ratios\":[",heads,pairs,calls,med(a),med(b),med(ratios),wins);
    for(int p=0;p<pairs;++p) std::printf("%s%.5f",p?",":"",ratios[p]);
    std::puts("]}");
    return std::isfinite(guard);
}
int main() {
    for (auto bounds : {std::pair<int,int>{0,128},{4,60},{1,121},{0,126},{3,10},{0,4}})
        if(!verify(bounds.first,bounds.second)) {std::fprintf(stderr,"numerical failure after %d comparisons\n",comparisons);return 2;}
    std::printf("{\"bit_exact_steps\":%d,\"max_fp64_abs\":%.9g}\n",comparisons,max_abs);
    return bench(1) && bench(16) ? 0 : 3;
}
