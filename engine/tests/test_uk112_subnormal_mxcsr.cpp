// UK-112 isolated tests: subnormal decode inputs and per-thread MXCSR restore.
// Tiny, no model. Not a sidecar measurement and not a KAT-Coder speedup claim.
// Does not implement or test speculative/GDN replay.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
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

static float f32_from_bits(uint32_t bits) {
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

static uint32_t bits_from_f32(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static bool is_subnormal_f32(float v) {
    const uint32_t bits = bits_from_f32(v);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    return exp == 0 && frac != 0;
}

static bool all_finite(const std::vector<float> & v, int * n_nonfinite, int * n_subnormal, int * n_zero) {
    int nf = 0, ns = 0, nz = 0;
    for (float x : v) {
        if (!std::isfinite(x)) ++nf;
        else if (x == 0.0f) ++nz;
        else if (is_subnormal_f32(x)) ++ns;
    }
    if (n_nonfinite) *n_nonfinite = nf;
    if (n_subnormal) *n_subnormal = ns;
    if (n_zero) *n_zero = nz;
    return nf == 0;
}

static bool bitexact(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static int count_mismatch(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return -1;
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (bits_from_f32(a[i]) != bits_from_f32(b[i])) ++n;
    }
    return n;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void fill_subnormal(std::vector<float> & v, uint32_t base_bits) {
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t bits = base_bits + static_cast<uint32_t>(i % 17);
        // Keep the value inside the positive subnormal range.
        if ((bits & 0x7f800000u) != 0) bits = base_bits;
        if ((bits & 0x7fffffu) == 0) bits = base_bits | 1u;
        if (i & 1u) bits |= 0x80000000u;
        v[i] = f32_from_bits(bits);
    }
}

static void fill_tiny_1e40(std::vector<float> & v) {
    // 1e-40f is below FLT_MIN (~1.175e-38) and is a subnormal.
    const float tiny = 1.0e-40f;
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (i & 1u) ? -tiny : tiny;
    }
}

struct FiniteReport {
    int state_nonfinite = 0;
    int out_nonfinite = 0;
    int state_subnormal = 0;
    int out_subnormal = 0;
    int state_zero = 0;
    int out_zero = 0;
};

static FiniteReport inspect(const std::vector<float> & state, const std::vector<float> & out) {
    FiniteReport r;
    all_finite(state, &r.state_nonfinite, &r.state_subnormal, &r.state_zero);
    all_finite(out, &r.out_nonfinite, &r.out_subnormal, &r.out_zero);
    return r;
}

static void print_finite(const char * tag, const FiniteReport & r, size_t nstate, size_t nout) {
    std::printf(
        "OBS %s finite: state_nonfinite=%d/%zu out_nonfinite=%d/%zu "
        "state_subnormal=%d state_zero=%d out_subnormal=%d out_zero=%d\n",
        tag, r.state_nonfinite, nstate, r.out_nonfinite, nout,
        r.state_subnormal, r.state_zero, r.out_subnormal, r.out_zero);
}

static void run_gdn(
        unsigned ieee,
        bool use_ftz,
        std::vector<float> & s,
        const std::vector<float> & k,
        const std::vector<float> & v,
        const std::vector<float> & q,
        float decay, float beta, float scale,
        std::vector<float> & y) {
    const int64_t S_v = static_cast<int64_t>(k.size());
    _mm_setcsr(ieee);
    if (use_ftz) {
        const KettleFtzGuard guard;
        kettle_gdn_step_row_fused_range(S_v, 0, S_v, s.data(), k.data(), v.data(), q.data(),
                                        nullptr, decay, beta, scale, y.data());
    } else {
        kettle_gdn_step_row_fused_range(S_v, 0, S_v, s.data(), k.data(), v.data(), q.data(),
                                        nullptr, decay, beta, scale, y.data());
    }
}

static void run_mamba2(
        unsigned ieee,
        bool use_ftz,
        const std::vector<float> & s_in,
        std::vector<float> & s_out,
        const std::vector<float> & x,
        const std::vector<float> & B,
        const std::vector<float> & C,
        float dt_sp, float dA,
        std::vector<float> & y) {
    const int64_t nc = static_cast<int64_t>(B.size());
    const int64_t nr = static_cast<int64_t>(x.size());
    _mm_setcsr(ieee);
    if (use_ftz) {
        const KettleFtzGuard guard;
        kettle_mamba2_step_4row_avx2(nc, 0, nr, s_in.data(), s_out.data(), x.data(), B.data(), C.data(),
                                     dt_sp, dA, y.data());
    } else {
        kettle_mamba2_step_4row_avx2(nc, 0, nr, s_in.data(), s_out.data(), x.data(), B.data(), C.data(),
                                     dt_sp, dA, y.data());
    }
}

static void observe_pair(const char * kernel, const char * case_name,
                         const std::vector<float> & s_ieee, const std::vector<float> & y_ieee,
                         const std::vector<float> & s_ftz, const std::vector<float> & y_ftz) {
    const FiniteReport ieee_r = inspect(s_ieee, y_ieee);
    const FiniteReport ftz_r = inspect(s_ftz, y_ftz);
    char tag[128];
    std::snprintf(tag, sizeof(tag), "%s %s FTZ-off", kernel, case_name);
    print_finite(tag, ieee_r, s_ieee.size(), y_ieee.size());
    std::snprintf(tag, sizeof(tag), "%s %s FTZ-on", kernel, case_name);
    print_finite(tag, ftz_r, s_ftz.size(), y_ftz.size());

    const bool ieee_finite = ieee_r.state_nonfinite == 0 && ieee_r.out_nonfinite == 0;
    const bool ftz_finite = ftz_r.state_nonfinite == 0 && ftz_r.out_nonfinite == 0;
    std::snprintf(tag, sizeof(tag), "%s %s outputs stay finite FTZ off", kernel, case_name);
    check(ieee_finite, tag);
    std::snprintf(tag, sizeof(tag), "%s %s outputs stay finite FTZ on", kernel, case_name);
    check(ftz_finite, tag);

    const bool state_exact = bitexact(s_ieee, s_ftz);
    const bool out_exact = bitexact(y_ieee, y_ftz);
    const int state_mis = count_mismatch(s_ieee, s_ftz);
    const int out_mis = count_mismatch(y_ieee, y_ftz);
    std::printf(
        "OBS %s %s FTZ numeric change: state_bitexact=%s state_mismatch=%d/%zu "
        "out_bitexact=%s out_mismatch=%d/%zu max_abs_state=%g max_abs_out=%g\n",
        kernel, case_name,
        state_exact ? "yes" : "no", state_mis, s_ieee.size(),
        out_exact ? "yes" : "no", out_mis, y_ieee.size(),
        max_abs_diff(s_ieee, s_ftz), max_abs_diff(y_ieee, y_ftz));
    std::printf(
        "OBS %s %s FTZ changes numeric result: %s\n",
        kernel, case_name, (state_exact && out_exact) ? "no" : "yes");
}

int main() {
#if !(defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__))
    std::printf("SKIP: this test requires x86_64 AVX2+FMA\n");
    return 0;
#else
    const unsigned saved = csr();
    std::printf("UK-112 subnormal + per-thread MXCSR tests\n");
    std::printf("MXCSR at start: 0x%04x\n", saved);
    std::printf("NOTE: isolated iMac extract, no model, not a sidecar measurement.\n");
    std::printf("NOTE: timings omitted; host CPU_Speed_Limit was reduced and Neutrino-2 may be running.\n");

    const unsigned ieee = saved & ~0x8040u;
    _mm_setcsr(ieee);
    check((csr() & 0x8040u) == 0, "baseline MXCSR has FTZ and DAZ clear");

    const float sample_1e40 = 1.0e-40f;
    const float sample_denorm = std::numeric_limits<float>::denorm_min();
    std::printf("OBS 1e-40 bits=0x%08x subnormal=%s\n",
                bits_from_f32(sample_1e40), is_subnormal_f32(sample_1e40) ? "yes" : "no");
    std::printf("OBS denorm_min bits=0x%08x subnormal=%s\n",
                bits_from_f32(sample_denorm), is_subnormal_f32(sample_denorm) ? "yes" : "no");
    check(is_subnormal_f32(sample_1e40), "1e-40f is a subnormal input");
    check(is_subnormal_f32(sample_denorm), "denorm_min is a subnormal input");

    // --- GDN decode, subnormal / tiny inputs ---
    const int64_t S_v = 128;
    std::vector<float> k(static_cast<size_t>(S_v));
    std::vector<float> v(static_cast<size_t>(S_v));
    std::vector<float> q(static_cast<size_t>(S_v));
    std::vector<float> s0(static_cast<size_t>(S_v * S_v));
    const float decay = 0.90f;
    const float beta = 0.50f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));

    auto run_gdn_case = [&](const char * case_name, bool tiny_all) {
        if (tiny_all) {
            fill_tiny_1e40(s0);
            fill_tiny_1e40(k);
            fill_tiny_1e40(v);
            fill_tiny_1e40(q);
        } else {
            fill_subnormal(s0, 0x00000020u);
            fill_tiny_1e40(k);
            fill_tiny_1e40(v);
            fill_tiny_1e40(q);
        }
        std::vector<float> s_ieee = s0, s_ftz = s0;
        std::vector<float> y_ieee(static_cast<size_t>(S_v), 0.0f);
        std::vector<float> y_ftz(static_cast<size_t>(S_v), 0.0f);
        run_gdn(ieee, false, s_ieee, k, v, q, decay, beta, scale, y_ieee);
        run_gdn(ieee, true, s_ftz, k, v, q, decay, beta, scale, y_ftz);
        std::printf("MXCSR after guarded GDN %s: 0x%04x\n", case_name, csr());
        char msg[128];
        std::snprintf(msg, sizeof(msg), "FTZ+DAZ clear after guarded GDN decode (%s)", case_name);
        check((csr() & 0x8040u) == 0, msg);
        std::snprintf(msg, sizeof(msg), "MXCSR control bits restored after guarded GDN decode (%s)", case_name);
        check((csr() & ~0x3fu) == (ieee & ~0x3fu), msg);
        observe_pair("GDN", case_name, s_ieee, y_ieee, s_ftz, y_ftz);
    };

    run_gdn_case("subnormal-state", false);
    run_gdn_case("all-tiny-1e-40", true);

    // --- Mamba-2 decode, subnormal / tiny inputs ---
    const int64_t nc = 128;
    const int64_t nr = 64;
    std::vector<float> ms0(static_cast<size_t>(nr * nc));
    std::vector<float> x(static_cast<size_t>(nr));
    std::vector<float> B(static_cast<size_t>(nc));
    std::vector<float> C(static_cast<size_t>(nc));
    const float dt_sp = 0.20f;
    const float dA = 0.85f;

    auto run_mamba_case = [&](const char * case_name, bool tiny_all) {
        if (tiny_all) {
            fill_tiny_1e40(ms0);
            fill_tiny_1e40(x);
            fill_tiny_1e40(B);
            fill_tiny_1e40(C);
        } else {
            fill_subnormal(ms0, 0x00000020u);
            fill_tiny_1e40(x);
            fill_tiny_1e40(B);
            fill_tiny_1e40(C);
        }
        std::vector<float> ms_ieee(static_cast<size_t>(nr * nc), 0.0f);
        std::vector<float> ms_ftz(static_cast<size_t>(nr * nc), 0.0f);
        std::vector<float> my_ieee(static_cast<size_t>(nr), 0.0f);
        std::vector<float> my_ftz(static_cast<size_t>(nr), 0.0f);
        run_mamba2(ieee, false, ms0, ms_ieee, x, B, C, dt_sp, dA, my_ieee);
        run_mamba2(ieee, true, ms0, ms_ftz, x, B, C, dt_sp, dA, my_ftz);
        std::printf("MXCSR after guarded Mamba-2 %s: 0x%04x\n", case_name, csr());
        char msg[128];
        std::snprintf(msg, sizeof(msg), "FTZ+DAZ clear after guarded Mamba-2 decode (%s)", case_name);
        check((csr() & 0x8040u) == 0, msg);
        std::snprintf(msg, sizeof(msg), "MXCSR control bits restored after guarded Mamba-2 decode (%s)", case_name);
        check((csr() & ~0x3fu) == (ieee & ~0x3fu), msg);
        observe_pair("Mamba-2", case_name, ms_ieee, my_ieee, ms_ftz, my_ftz);
    };

    run_mamba_case("subnormal-state", false);
    run_mamba_case("all-tiny-1e-40", true);

    // --- Per-thread MXCSR: leak, independent restore, nested, worker decode ---
    std::atomic<int> phase{0};
    std::atomic<unsigned> b_csr_while_a_guarded{0xffffffffu};
    std::atomic<unsigned> a_csr_inside{0};
    std::atomic<unsigned> a_csr_after{0};
    std::atomic<unsigned> b_csr_after{0};
    std::atomic<unsigned> a_saved{0};
    std::atomic<unsigned> b_saved{0};
    std::atomic<int> a_nested_ok{0};
    std::atomic<int> worker_decode_ftz_clear{0};
    std::atomic<unsigned> worker_csr_after_gdn{0};
    std::atomic<unsigned> worker_csr_after_mamba{0};
    std::atomic<int> worker_gdn_finite{0};
    std::atomic<int> worker_mamba_finite{0};

    const unsigned a_baseline = ieee | 0x8040u; // thread A starts with FTZ+DAZ already set
    const unsigned b_baseline = ieee;           // thread B starts with FTZ+DAZ clear

    std::thread thread_a([&]() {
        _mm_setcsr(a_baseline);
        a_saved.store(csr());
        {
            const KettleFtzGuard outer;
            a_csr_inside.store(csr());
            {
                const KettleFtzGuard nested;
                if ((csr() & 0x8040u) == 0x8040u) a_nested_ok.store(1);
            }
            if ((csr() & 0x8040u) != 0x8040u) a_nested_ok.store(0);
            phase.store(1); // A is inside the outer guard
            while (phase.load() < 2) {
                std::this_thread::yield();
            }
        }
        a_csr_after.store(csr());
        phase.store(3);
    });

    std::thread thread_b([&]() {
        _mm_setcsr(b_baseline);
        b_saved.store(csr());
        while (phase.load() < 1) {
            std::this_thread::yield();
        }
        b_csr_while_a_guarded.store(csr());
        phase.store(2); // B sampled while A still holds FTZ
        while (phase.load() < 3) {
            std::this_thread::yield();
        }
        {
            const KettleFtzGuard guard;
            // Independent set/restore on B after A has already restored.
        }
        b_csr_after.store(csr());
        phase.store(4);
    });

    thread_a.join();
    thread_b.join();

    std::printf("OBS thread A saved MXCSR: 0x%04x inside: 0x%04x after: 0x%04x\n",
                a_saved.load(), a_csr_inside.load(), a_csr_after.load());
    std::printf("OBS thread B saved MXCSR: 0x%04x while A guarded: 0x%04x after: 0x%04x\n",
                b_saved.load(), b_csr_while_a_guarded.load(), b_csr_after.load());

    check((a_saved.load() & 0x8040u) == 0x8040u, "thread A baseline has FTZ+DAZ set");
    check((b_saved.load() & 0x8040u) == 0, "thread B baseline has FTZ+DAZ clear");
    check((a_csr_inside.load() & 0x8040u) == 0x8040u, "thread A guard sets FTZ+DAZ");
    check(a_nested_ok.load() == 1, "nested guards on thread A keep FTZ+DAZ");
    check((b_csr_while_a_guarded.load() & 0x8040u) == 0,
          "thread A enabling FTZ does not leak into thread B");
    check(a_csr_after.load() == a_saved.load(), "thread A restores its own saved MXCSR");
    check(b_csr_after.load() == b_saved.load(), "thread B restores its own saved MXCSR");
    check((csr() & 0x8040u) == 0, "main thread FTZ+DAZ still clear after worker guards");

    std::thread worker([&]() {
        _mm_setcsr(ieee);
        fill_subnormal(s0, 0x00000020u);
        fill_tiny_1e40(k);
        fill_tiny_1e40(v);
        fill_tiny_1e40(q);
        std::vector<float> s = s0;
        std::vector<float> y(static_cast<size_t>(S_v), 0.0f);
        {
            const KettleFtzGuard guard;
            kettle_gdn_step_row_fused_range(S_v, 0, S_v, s.data(), k.data(), v.data(), q.data(),
                                            nullptr, decay, beta, scale, y.data());
        }
        worker_csr_after_gdn.store(csr());
        int nf_s = 0, nf_y = 0;
        const bool finite = all_finite(s, &nf_s, nullptr, nullptr) && all_finite(y, &nf_y, nullptr, nullptr);
        worker_gdn_finite.store(finite ? 1 : 0);

        fill_subnormal(ms0, 0x00000020u);
        fill_tiny_1e40(x);
        fill_tiny_1e40(B);
        fill_tiny_1e40(C);
        std::vector<float> ms(static_cast<size_t>(nr * nc), 0.0f);
        std::vector<float> my(static_cast<size_t>(nr), 0.0f);
        {
            const KettleFtzGuard guard;
            kettle_mamba2_step_4row_avx2(nc, 0, nr, ms0.data(), ms.data(), x.data(), B.data(), C.data(),
                                         dt_sp, dA, my.data());
        }
        worker_csr_after_mamba.store(csr());
        nf_s = 0;
        nf_y = 0;
        const bool finite_m = all_finite(ms, &nf_s, nullptr, nullptr) && all_finite(my, &nf_y, nullptr, nullptr);
        worker_mamba_finite.store(finite_m ? 1 : 0);
        if ((worker_csr_after_gdn.load() & 0x8040u) == 0 &&
            (worker_csr_after_mamba.load() & 0x8040u) == 0) {
            worker_decode_ftz_clear.store(1);
        }
    });
    worker.join();

    std::printf("OBS worker MXCSR after guarded GDN decode: 0x%04x\n", worker_csr_after_gdn.load());
    std::printf("OBS worker MXCSR after guarded Mamba-2 decode: 0x%04x\n", worker_csr_after_mamba.load());
    check(worker_gdn_finite.load() == 1, "worker GDN subnormal decode outputs stay finite");
    check(worker_mamba_finite.load() == 1, "worker Mamba-2 subnormal decode outputs stay finite");
    check((worker_csr_after_gdn.load() & 0x8040u) == 0,
          "worker thread FTZ+DAZ clear after guarded GDN decode");
    check((worker_csr_after_mamba.load() & 0x8040u) == 0,
          "worker thread FTZ+DAZ clear after guarded Mamba-2 decode");
    check(worker_decode_ftz_clear.load() == 1,
          "after a guarded decode step on a worker thread, FTZ+DAZ bits are clear");
    check((worker_csr_after_gdn.load() & ~0x3fu) == (ieee & ~0x3fu),
          "worker MXCSR control bits restored after guarded GDN decode");
    check((worker_csr_after_mamba.load() & ~0x3fu) == (ieee & ~0x3fu),
          "worker MXCSR control bits restored after guarded Mamba-2 decode");

    _mm_setcsr(saved);
    check(csr() == saved, "process MXCSR restored to start-of-test value");

    if (g_fails) {
        std::printf("RESULT: %d FAIL\n", g_fails);
        return 1;
    }
    std::printf("RESULT: all checks passed\n");
    std::printf("NOTE: subnormal FTZ-on vs FTZ-off numeric differences are observations, not a speedup claim.\n");
    std::printf("NOTE: this is not a KAT-Coder measurement and not a denormal speedup claim.\n");
    return 0;
#endif
}
