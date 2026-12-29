// UK-112 standalone FTZ guard + decode-kernel correctness test.
// Tiny, single-thread, no model. Does not measure production KAT-Coder speed.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "uk112_extracted_kernels.hpp"

static int g_fails = 0;

static void check(bool cond, const char * msg) {
    if (cond) {
        std::printf("[PASS] %s\n", msg);
    } else {
        std::printf("[FAIL] %s\n", msg);
        ++g_fails;
    }
}

static unsigned csr() { return _mm_getcsr(); }

static bool bitexact(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void fill_normal(std::vector<float> & v, float base) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = base + 0.001f * static_cast<float>(static_cast<int>(i % 17) - 8);
    }
}

int main() {
#if !(defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__))
    std::printf("SKIP: this test requires x86_64 AVX2+FMA\n");
    return 0;
#else
    const unsigned saved = csr();
    std::printf("MXCSR at start: 0x%04x\n", saved);

    // Force a known IEEE baseline with FTZ and DAZ clear.
    const unsigned ieee = saved & ~0x8040u;
    _mm_setcsr(ieee);
    check((csr() & 0x8040u) == 0, "baseline MXCSR has FTZ and DAZ clear");

    {
        const KettleFtzGuard guard;
        const unsigned now = csr();
        std::printf("MXCSR inside guard: 0x%04x\n", now);
        check((now & 0x8000u) != 0, "guard sets FTZ (MXCSR bit 15)");
        check((now & 0x0040u) != 0, "guard sets DAZ (MXCSR bit 6)");
        check((now & 0x8040u) == 0x8040u, "guard sets MXCSR mask 0x8040");
        {
            const KettleFtzGuard nested;
            check((csr() & 0x8040u) == 0x8040u, "nested guard keeps FTZ+DAZ");
        }
        check((csr() & 0x8040u) == 0x8040u, "nested restore keeps outer FTZ+DAZ");
    }
    check(csr() == ieee, "guard restores MXCSR on scope exit");

    // --- GDN decode step, normal-range state ---
    const int64_t S_v = 128;
    std::vector<float> s0(static_cast<size_t>(S_v * S_v));
    std::vector<float> k(static_cast<size_t>(S_v));
    std::vector<float> v(static_cast<size_t>(S_v));
    std::vector<float> q(static_cast<size_t>(S_v));
    fill_normal(s0, 0.10f);
    fill_normal(k, 0.05f);
    fill_normal(v, 0.07f);
    fill_normal(q, 0.03f);
    const float decay = 0.90f;
    const float beta = 0.50f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));

    std::vector<float> s_ieee = s0, s_ftz = s0;
    std::vector<float> y_ieee(static_cast<size_t>(S_v), 0.0f);
    std::vector<float> y_ftz(static_cast<size_t>(S_v), 0.0f);

    _mm_setcsr(ieee);
    kettle_gdn_step_row_fused_range(S_v, 0, S_v, s_ieee.data(), k.data(), v.data(), q.data(),
                                    nullptr, decay, beta, scale, y_ieee.data());

    {
        const KettleFtzGuard guard;
        kettle_gdn_step_row_fused_range(S_v, 0, S_v, s_ftz.data(), k.data(), v.data(), q.data(),
                                        nullptr, decay, beta, scale, y_ftz.data());
    }
    // Kernels may raise sticky IEEE exception flags in MXCSR bits 0-5.
    // The guard must restore FTZ/DAZ and the other control bits.
    std::printf("MXCSR after GDN step: 0x%04x\n", csr());
    check((csr() & ~0x3fu) == (ieee & ~0x3fu), "MXCSR control bits restored after guarded GDN decode step");
    check((csr() & 0x8040u) == 0, "FTZ+DAZ clear after guarded GDN decode step");
    check(bitexact(s_ieee, s_ftz), "GDN decode state bit-exact FTZ on vs off (normal-range)");
    check(bitexact(y_ieee, y_ftz), "GDN decode output bit-exact FTZ on vs off (normal-range)");

    // Pending-replay style: attn_data == nullptr
    s_ieee = s0;
    s_ftz = s0;
    _mm_setcsr(ieee);
    kettle_gdn_step_row_fused_range(S_v, 0, S_v, s_ieee.data(), k.data(), v.data(), nullptr,
                                    nullptr, decay, beta, 1.0f, nullptr);
    {
        const KettleFtzGuard guard;
        kettle_gdn_step_row_fused_range(S_v, 0, S_v, s_ftz.data(), k.data(), v.data(), nullptr,
                                        nullptr, decay, beta, 1.0f, nullptr);
    }
    check(bitexact(s_ieee, s_ftz), "GDN pending-replay state bit-exact FTZ on vs off (normal-range)");

    // --- Mamba-2 4-row decode step, normal-range state ---
    const int64_t nc = 128;
    const int64_t nr = 64;
    std::vector<float> ms0(static_cast<size_t>(nr * nc));
    std::vector<float> x(static_cast<size_t>(nr));
    std::vector<float> B(static_cast<size_t>(nc));
    std::vector<float> C(static_cast<size_t>(nc));
    fill_normal(ms0, 0.10f);
    fill_normal(x, 0.04f);
    fill_normal(B, 0.06f);
    fill_normal(C, 0.02f);
    const float dt_sp = 0.20f;
    const float dA = 0.85f;

    std::vector<float> ms_ieee(static_cast<size_t>(nr * nc), 0.0f);
    std::vector<float> ms_ftz(static_cast<size_t>(nr * nc), 0.0f);
    std::vector<float> my_ieee(static_cast<size_t>(nr), 0.0f);
    std::vector<float> my_ftz(static_cast<size_t>(nr), 0.0f);

    _mm_setcsr(ieee);
    kettle_mamba2_step_4row_avx2(nc, 0, nr, ms0.data(), ms_ieee.data(), x.data(), B.data(), C.data(),
                                 dt_sp, dA, my_ieee.data());
    {
        const KettleFtzGuard guard;
        kettle_mamba2_step_4row_avx2(nc, 0, nr, ms0.data(), ms_ftz.data(), x.data(), B.data(), C.data(),
                                     dt_sp, dA, my_ftz.data());
    }
    std::printf("MXCSR after Mamba-2 step: 0x%04x\n", csr());
    check((csr() & ~0x3fu) == (ieee & ~0x3fu), "MXCSR control bits restored after guarded Mamba-2 decode step");
    check((csr() & 0x8040u) == 0, "FTZ+DAZ clear after guarded Mamba-2 decode step");
    check(bitexact(ms_ieee, ms_ftz), "Mamba-2 decode state bit-exact FTZ on vs off (normal-range)");
    check(bitexact(my_ieee, my_ftz), "Mamba-2 decode output bit-exact FTZ on vs off (normal-range)");

    _mm_setcsr(saved);
    check(csr() == saved, "process MXCSR restored to start-of-test value");

    if (g_fails) {
        std::printf("RESULT: %d FAIL\n", g_fails);
        return 1;
    }
    std::printf("RESULT: all checks passed\n");
    std::printf("NOTE: this is not a KAT-Coder measurement and not a denormal speedup claim.\n");
    return 0;
#endif
}
