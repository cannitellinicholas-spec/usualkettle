// Extracted from patched ggml/src/ggml-cpu/ops.cpp for the UK-112 standalone test.
// Not a serving binary. Compile with -mavx2 -mfma.

#if defined(__GNUC__) || defined(__clang__)
#define KETTLE_RESTRICT __restrict__
#define KETTLE_NOINLINE __attribute__((noinline))
#else
#define KETTLE_RESTRICT
#define KETTLE_NOINLINE
#endif

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
struct KettleFtzGuard {
    unsigned int saved_mxcsr;
    KettleFtzGuard() noexcept : saved_mxcsr(_mm_getcsr()) {
        _mm_setcsr(saved_mxcsr | 0x8040u); // FTZ (bit 15) + DAZ (bit 6): kills FP_ASSIST subnormal traps
    }
    ~KettleFtzGuard() noexcept {
        _mm_setcsr(saved_mxcsr);
    }
};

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

static inline void kettle_transpose8x8_ps(
        __m256 r0, __m256 r1, __m256 r2, __m256 r3,
        __m256 r4, __m256 r5, __m256 r6, __m256 r7,
        float * KETTLE_RESTRICT dst, int64_t dst_stride) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_store_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

template <int LANE>
static inline __m256 kettle_bcast_lane_ps(__m256 v) {
    static_assert(LANE >= 0 && LANE < 8);
    if constexpr (LANE == 0) {
        return _mm256_broadcastss_ps(_mm256_castps256_ps128(v));
    } else if constexpr (LANE < 4) {
        return _mm256_broadcastss_ps(_mm_permute_ps(_mm256_castps256_ps128(v), _MM_SHUFFLE(LANE, LANE, LANE, LANE)));
    } else if constexpr (LANE == 4) {
        return _mm256_broadcastss_ps(_mm256_extractf128_ps(v, 1));
    } else {
        constexpr int L = LANE - 4;
        return _mm256_broadcastss_ps(_mm_permute_ps(_mm256_extractf128_ps(v, 1), _MM_SHUFFLE(L, L, L, L)));
    }
}
#endif

// ============================================================================
// UsualKettle v3: Mamba-2 Chunkwise SSD (C=16/32/64) + 4-Row Fused Decode/Tail
// Handles arbitrary nr/nc, K>1 snapshots, off=1 unaligned views, xbc_graph,
// xbc_overlap, seq_major, and hybrid P+E dynamic work-stealing (Mamba-1 untouched).
// ============================================================================

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
// 4-row-paired single-pass Mamba-2 step for decode (nt=1..15) and SSD tail / K>1 snapshots.
// Loads B_g and C_g ONCE per 4 rows (4x fewer B/C loads), 8 independent FMA chains, batched 4-row hsum.
// Allows s_in_h != s_out_h on nt==1 (zero memcpy) or s_in_h == s_out_h in-place.
static inline void kettle_mamba2_step_4row_avx2(
        int64_t nc,
        int64_t p0,
        int64_t p1,
        const float * s_in_h,
        float * s_out_h,
        const float * KETTLE_RESTRICT x_h,
        const float * KETTLE_RESTRICT B_g,
        const float * KETTLE_RESTRICT C_g,
        float dt_sp,
        float dA,
        float * KETTLE_RESTRICT y_h) {
    const __m256 v_dA = _mm256_set1_ps(dA);
    int64_t p = p0;
    for (; p + 4 <= p1; p += 4) {
        const float * si0 = s_in_h  + (p + 0) * nc, * si1 = si0 + nc, * si2 = si1 + nc, * si3 = si2 + nc;
        float       * so0 = s_out_h + (p + 0) * nc, * so1 = so0 + nc, * so2 = so1 + nc, * so3 = so2 + nc;
        const __m256 xd0 = _mm256_set1_ps(x_h[p + 0] * dt_sp);
        const __m256 xd1 = _mm256_set1_ps(x_h[p + 1] * dt_sp);
        const __m256 xd2 = _mm256_set1_ps(x_h[p + 2] * dt_sp);
        const __m256 xd3 = _mm256_set1_ps(x_h[p + 3] * dt_sp);

        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        __m256 a20 = a00, a21 = a00;
        __m256 a30 = a00, a31 = a00;

        int64_t n = 0;
        for (; n + 16 <= nc; n += 16) {
            const __m256 b0 = _mm256_loadu_ps(B_g + n),     b1 = _mm256_loadu_ps(B_g + n + 8);
            const __m256 c0 = _mm256_loadu_ps(C_g + n),     c1 = _mm256_loadu_ps(C_g + n + 8);
            __m256 s00 = _mm256_fmadd_ps(_mm256_loadu_ps(si0 + n),     v_dA, _mm256_mul_ps(b0, xd0));
            __m256 s01 = _mm256_fmadd_ps(_mm256_loadu_ps(si0 + n + 8), v_dA, _mm256_mul_ps(b1, xd0));
            __m256 s10 = _mm256_fmadd_ps(_mm256_loadu_ps(si1 + n),     v_dA, _mm256_mul_ps(b0, xd1));
            __m256 s11 = _mm256_fmadd_ps(_mm256_loadu_ps(si1 + n + 8), v_dA, _mm256_mul_ps(b1, xd1));
            __m256 s20 = _mm256_fmadd_ps(_mm256_loadu_ps(si2 + n),     v_dA, _mm256_mul_ps(b0, xd2));
            __m256 s21 = _mm256_fmadd_ps(_mm256_loadu_ps(si2 + n + 8), v_dA, _mm256_mul_ps(b1, xd2));
            __m256 s30 = _mm256_fmadd_ps(_mm256_loadu_ps(si3 + n),     v_dA, _mm256_mul_ps(b0, xd3));
            __m256 s31 = _mm256_fmadd_ps(_mm256_loadu_ps(si3 + n + 8), v_dA, _mm256_mul_ps(b1, xd3));
            _mm256_storeu_ps(so0 + n, s00); _mm256_storeu_ps(so0 + n + 8, s01);
            _mm256_storeu_ps(so1 + n, s10); _mm256_storeu_ps(so1 + n + 8, s11);
            _mm256_storeu_ps(so2 + n, s20); _mm256_storeu_ps(so2 + n + 8, s21);
            _mm256_storeu_ps(so3 + n, s30); _mm256_storeu_ps(so3 + n + 8, s31);
            a00 = _mm256_fmadd_ps(s00, c0, a00); a01 = _mm256_fmadd_ps(s01, c1, a01);
            a10 = _mm256_fmadd_ps(s10, c0, a10); a11 = _mm256_fmadd_ps(s11, c1, a11);
            a20 = _mm256_fmadd_ps(s20, c0, a20); a21 = _mm256_fmadd_ps(s21, c1, a21);
            a30 = _mm256_fmadd_ps(s30, c0, a30); a31 = _mm256_fmadd_ps(s31, c1, a31);
        }
        for (; n + 8 <= nc; n += 8) {
            const __m256 b0 = _mm256_loadu_ps(B_g + n), c0 = _mm256_loadu_ps(C_g + n);
            __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(si0 + n), v_dA, _mm256_mul_ps(b0, xd0));
            __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(si1 + n), v_dA, _mm256_mul_ps(b0, xd1));
            __m256 s2 = _mm256_fmadd_ps(_mm256_loadu_ps(si2 + n), v_dA, _mm256_mul_ps(b0, xd2));
            __m256 s3 = _mm256_fmadd_ps(_mm256_loadu_ps(si3 + n), v_dA, _mm256_mul_ps(b0, xd3));
            _mm256_storeu_ps(so0 + n, s0); _mm256_storeu_ps(so1 + n, s1);
            _mm256_storeu_ps(so2 + n, s2); _mm256_storeu_ps(so3 + n, s3);
            a00 = _mm256_fmadd_ps(s0, c0, a00); a10 = _mm256_fmadd_ps(s1, c0, a10);
            a20 = _mm256_fmadd_ps(s2, c0, a20); a30 = _mm256_fmadd_ps(s3, c0, a30);
        }

        // Batched 4-row reduction via _MM_TRANSPOSE4_PS (no vhaddps — fast on E-cores too).
        const __m256 v0 = _mm256_add_ps(a00, a01), v1 = _mm256_add_ps(a10, a11);
        const __m256 v2 = _mm256_add_ps(a20, a21), v3 = _mm256_add_ps(a30, a31);
        __m128 q0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
        __m128 q1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
        __m128 q2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
        __m128 q3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
        _MM_TRANSPOSE4_PS(q0, q1, q2, q3);
        __m128 sum4 = _mm_add_ps(_mm_add_ps(q0, q1), _mm_add_ps(q2, q3));
        alignas(16) float ys[4];
        _mm_store_ps(ys, sum4);

        for (; n < nc; ++n) {
            const float bv = B_g[n], cv = C_g[n];
            float r0 = si0[n] * dA + bv * (x_h[p + 0] * dt_sp); so0[n] = r0; ys[0] += r0 * cv;
            float r1 = si1[n] * dA + bv * (x_h[p + 1] * dt_sp); so1[n] = r1; ys[1] += r1 * cv;
            float r2 = si2[n] * dA + bv * (x_h[p + 2] * dt_sp); so2[n] = r2; ys[2] += r2 * cv;
            float r3 = si3[n] * dA + bv * (x_h[p + 3] * dt_sp); so3[n] = r3; ys[3] += r3 * cv;
        }
        y_h[p + 0] = ys[0]; y_h[p + 1] = ys[1]; y_h[p + 2] = ys[2]; y_h[p + 3] = ys[3];
    }
    for (; p < p1; ++p) {
        const float * si = s_in_h + p * nc;
        float       * so = s_out_h + p * nc;
        const float x_dt = x_h[p] * dt_sp;
        const __m256 v_xd = _mm256_set1_ps(x_dt);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        int64_t n = 0;
        for (; n + 16 <= nc; n += 16) {
            __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(si + n),     v_dA, _mm256_mul_ps(_mm256_loadu_ps(B_g + n),     v_xd));
            __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(si + n + 8), v_dA, _mm256_mul_ps(_mm256_loadu_ps(B_g + n + 8), v_xd));
            _mm256_storeu_ps(so + n, s0); _mm256_storeu_ps(so + n + 8, s1);
            a0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(C_g + n),     a0);
            a1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(C_g + n + 8), a1);
        }
        for (; n + 8 <= nc; n += 8) {
            __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(si + n), v_dA, _mm256_mul_ps(_mm256_loadu_ps(B_g + n), v_xd));
            _mm256_storeu_ps(so + n, s0);
            a0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(C_g + n), a0);
        }
        float sum = kettle_hsum_ps_avx2(_mm256_add_ps(a0, a1));
        for (; n < nc; ++n) {
            float sn = si[n] * dA + B_g[n] * x_dt;
            so[n] = sn;
            sum += sn * C_g[n];
        }
        y_h[p] = sum;
    }
}
#endif // __AVX2__ && __FMA__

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
