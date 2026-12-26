#include "kettle/exotic_kernels.hpp"
#include "kettle/hardware.hpp"
#include "kettle/kernels.hpp"
#include "kettle/scheduler.hpp"
#include "kettle/spec_engine.hpp"
#include "kettle/ssm_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void fill_random(std::vector<float>& v, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = dist(rng);
}

bool check_thermal(double abort_c, const char* stage) {
    double t = kettle::read_current_package_temp_c();
    if (t >= 0.0 && t >= abort_c) {
        std::cerr << "\n[THERMAL ABORT] CPU package temp " << t << " C >= " << abort_c
                  << " C during " << stage << ". Stopping immediately.\n";
        return false;
    }
    return true;
}

void run_correctness_gate() {
    constexpr size_t M = 64;
    constexpr size_t K = 2688; // exact Cascade-3 hidden size (multiple of 32, NOT 256!)
    constexpr size_t B = 4;

    std::vector<float> w(M * K), x(B * K);
    fill_random(w, 101, 0.5f);
    fill_random(x, 202, 1.0f);

    std::vector<kettle::ActBlockQ8> x_q8(B * (K / 32));
    kettle::quantize_act_q8(x.data(), B, K, x_q8.data());

    for (auto fmt : {kettle::QuantFormat::KQ4_R4, kettle::QuantFormat::KQ3_GFNI, kettle::QuantFormat::KQ2_GFNI,
                     kettle::QuantFormat::KQ3_64_GFNI, kettle::QuantFormat::KQ2_128_SYM, kettle::QuantFormat::KVQ4D_RVQ_S512}) {
        kettle::RepackedArena arena;
        arena.allocate(kettle::packed_weight_bytes(fmt, M, K), false);
        kettle::quantize_pack_weights(fmt, w.data(), M, K, arena.data());

        std::vector<float> y_ref(B * M), y_got(B * M);
        kettle::gemm_sub4(fmt, kettle::KernelBackend::Scalar, arena.data(), x_q8.data(), y_ref.data(), M, K, B);

        for (auto be : {kettle::KernelBackend::Avx2Fma, kettle::KernelBackend::GfniVnni}) {
            if (!kettle::kernel_backend_supported(be)) continue;
            kettle::gemm_sub4(fmt, be, arena.data(), x_q8.data(), y_got.data(), M, K, B);
            auto err = kettle::compare_outputs(y_ref.data(), y_got.data(), B * M);
            if (err.rel_l2 > 1e-4) {
                std::cerr << "FAIL correctness: " << kettle::quant_format_name(fmt)
                          << " " << kettle::kernel_backend_name(be)
                          << " max_abs=" << err.max_abs << " rel_l2=" << err.rel_l2 << "\n";
                std::exit(1);
            }
        }
    }
    std::cout << "[OK] Sub-4-bit kernel correctness gate passed (all 6 formats @ K=2688, B=4)\n";
}

void bench_hybrid_scheduler(kettle::HybridPool& pool, const kettle::HardwareProfile& hw) {
    if (!hw.is_hybrid) {
        std::cout << "\n=== 1. Hybrid Scheduler Shootout (skipped: non-hybrid CPU) ===\n";
        return;
    }
    std::cout << "\n=== 1. Hybrid Asymmetric Prefill Scheduler Shootout (1.98x P:E weighted vs uniform) ===\n";
    constexpr size_t N = 2200;
    constexpr int reps = 5;
    std::vector<float> sinks(N, 0.0f);

    auto kernel = [&](size_t b, size_t e, int) {
        for (size_t i = b; i < e; ++i) {
            float a0 = 1.001f + static_cast<float>(i & 7) * 0.0001f;
            float a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
            for (int k = 0; k < 20000; ++k) {
                a0 = a0 * 0.99999f + 0.00001f;
                a1 = a1 * 0.99998f + 0.00002f;
                a2 = a2 * 0.99997f + 0.00003f;
                a3 = a3 * 0.99996f + 0.00004f;
            }
            sinks[i] = a0 + a1 + a2 + a3;
        }
    };

    auto measure = [&](const char* label, int mode) -> double {
        // warmup
        if (mode == 0) pool.dispatch_prefill_p_only(N, 4, kernel);
        else if (mode == 1) pool.dispatch_prefill_uniform(N, 4, kernel);
        else pool.dispatch_prefill(N, 4, kernel);

        double best_ms = 1e9;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            if (mode == 0) pool.dispatch_prefill_p_only(N, 4, kernel);
            else if (mode == 1) pool.dispatch_prefill_uniform(N, 4, kernel);
            else pool.dispatch_prefill(N, 4, kernel);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (ms < best_ms) best_ms = ms;
        }
        std::cout << "  " << std::left << std::setw(30) << label
                  << std::right << std::setw(8) << std::fixed << std::setprecision(2) << best_ms << " ms\n";
        return best_ms;
    };

    double ms_p = measure("8P only", 0);
    double ms_unif = measure("8P+14E (uniform)", 1);
    double ms_asym = measure("8P+14E (asymmetric 1.98x)", 2);
    std::cout << "  -> Asymmetric speedup: " << std::setprecision(2)
              << (ms_unif / ms_asym) << "x vs uniform, "
              << (ms_p / ms_asym) << "x vs 8P-only\n";
}

void bench_sub4_suite(kettle::HybridPool& pool_6p,
                      double peak_dram_gbps,
                      double thermal_abort_c) {
    std::cout << "\n=== 2. Sub-4-Bit Kernel Shootout (GFNI+AVX-VNNI vs AVX2+FMA) ===\n";
    std::cout << "    Shapes: Cascade-3 MoE (6 experts x 1856x2688, non-256!) & Dense (4096x4096)\n";

    std::vector<kettle::KernelBackend> backends;
    if (kettle::kernel_backend_supported(kettle::KernelBackend::Avx2Fma))
        backends.push_back(kettle::KernelBackend::Avx2Fma);
    if (kettle::kernel_backend_supported(kettle::KernelBackend::GfniVnni))
        backends.push_back(kettle::KernelBackend::GfniVnni);
    if (backends.empty()) backends.push_back(kettle::KernelBackend::Scalar);

    struct BenchShape {
        const char* name;
        size_t M;
        size_t K;
        size_t n_mats; // e.g., 6 active experts
        size_t B;
        bool prefill;
        int reps;
    };

    const std::vector<BenchShape> shapes = {
        {"Cascade3-6Exp B=1 (6P)",   1856, 2688, 6, 1, false, 12},
        {"Cascade3-6Exp B=4 (asym)", 1856, 2688, 6, 4, true,  10},
        {"Dense-4096    B=1 (6P)",   4096, 4096, 1, 1, false, 15},
        {"Dense-4096    B=8 (asym)", 4096, 4096, 1, 8, true,  10},
    };

    for (const auto& sh : shapes) {
        if (!check_thermal(thermal_abort_c, sh.name)) return;
        std::cout << "\n  [" << sh.name << "]\n";
        std::vector<float> x(sh.B * sh.K);
        fill_random(x, 777, 1.0f);
        std::vector<kettle::ActBlockQ8> x_q8(sh.B * (sh.K / 32));
        kettle::quantize_act_q8(x.data(), sh.B, sh.K, x_q8.data());
        std::vector<float> y(sh.B * sh.M);

        std::vector<float> w(sh.M * sh.K);
        fill_random(w, 888, 0.5f);

        for (auto fmt : {kettle::QuantFormat::KQ4_R4, kettle::QuantFormat::KQ3_GFNI, kettle::QuantFormat::KQ2_GFNI,
                         kettle::QuantFormat::KQ3_64_GFNI, kettle::QuantFormat::KQ2_128_SYM, kettle::QuantFormat::KVQ4D_RVQ_S512}) {
            const size_t w_bytes = kettle::packed_weight_bytes(fmt, sh.M, sh.K);
            kettle::RepackedArena arena;
            arena.allocate(w_bytes * sh.n_mats, true);
            for (size_t e = 0; e < sh.n_mats; ++e) {
                kettle::quantize_pack_weights(fmt, w.data(), sh.M, sh.K, arena.data() + e * w_bytes);
            }

            kettle::HybridPool& pool = pool_6p;

            for (auto be : backends) {
                // warmup
                for (size_t e = 0; e < sh.n_mats; ++e) {
                    kettle::gemm_sub4(fmt, be, arena.data() + e * w_bytes, x_q8.data(), y.data(),
                                      sh.M, sh.K, sh.B, &pool, sh.prefill);
                }

                double best_ms = 1e9;
                for (int r = 0; r < sh.reps; ++r) {
                    auto t0 = Clock::now();
                    for (size_t e = 0; e < sh.n_mats; ++e) {
                        kettle::gemm_sub4(fmt, be, arena.data() + e * w_bytes, x_q8.data(), y.data(),
                                          sh.M, sh.K, sh.B, &pool, sh.prefill);
                    }
                    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    if (ms < best_ms) best_ms = ms;
                }

                const double total_bytes = static_cast<double>(w_bytes * sh.n_mats);
                const double gbps = (total_bytes / (best_ms * 1e-3)) / 1e9;
                const double ops = 2.0 * static_cast<double>(sh.B) * static_cast<double>(sh.M) *
                                   static_cast<double>(sh.K) * static_cast<double>(sh.n_mats);
                const double gops = (ops / (best_ms * 1e-3)) / 1e9;
                const double pct_roof = (peak_dram_gbps > 0.0) ? (gbps / peak_dram_gbps * 100.0) : 0.0;

                std::cout << "    " << std::left << std::setw(10) << kettle::quant_format_name(fmt)
                          << std::setw(11) << kettle::kernel_backend_name(be)
                          << std::right << std::fixed << std::setprecision(2)
                          << std::setw(7) << best_ms << " ms"
                          << std::setw(8) << gbps << " GB/s ("
                          << std::setw(5) << pct_roof << "% roof)"
                          << std::setw(8) << gops << " GOPS\n";
            }
        }
    }
}

void bench_cold_moe_ring(kettle::HybridPool& pool_6p,
                         double peak_dram_gbps,
                         double thermal_abort_c) {
    std::cout << "\n=== 2B. DRAM-Cold 128-Expert MoE Ring (128 x 1856 x 2688, zero SRAM reuse!) ===\n";
    constexpr size_t M = 1856;
    constexpr size_t K = 2688;
    constexpr size_t n_experts = 128;
    constexpr size_t active_per_step = 6;
    constexpr size_t steps = 20;

    std::vector<kettle::KernelBackend> backends;
    if (kettle::kernel_backend_supported(kettle::KernelBackend::Avx2Fma))
        backends.push_back(kettle::KernelBackend::Avx2Fma);
    if (kettle::kernel_backend_supported(kettle::KernelBackend::GfniVnni))
        backends.push_back(kettle::KernelBackend::GfniVnni);
    if (backends.empty()) backends.push_back(kettle::KernelBackend::Scalar);

    std::vector<float> x(K);
    fill_random(x, 314, 1.0f);
    std::vector<kettle::ActBlockQ8> x_q8(K / 32);
    kettle::quantize_act_q8(x.data(), 1, K, x_q8.data());
    std::vector<float> y(M);

    std::vector<float> w(M * K);
    fill_random(w, 271, 0.5f);

    for (auto fmt : {kettle::QuantFormat::KQ4_R4, kettle::QuantFormat::KQ3_64_GFNI,
                     kettle::QuantFormat::KVQ4D_RVQ_S512, kettle::QuantFormat::KQ2_128_SYM}) {
        if (!check_thermal(thermal_abort_c, kettle::quant_format_name(fmt))) return;
        const size_t w_bytes = kettle::packed_weight_bytes(fmt, M, K);
        const size_t ring_bytes = w_bytes * n_experts;
        kettle::RepackedArena arena;
        if (!arena.allocate(ring_bytes, true)) {
            std::cout << "  [skip " << kettle::quant_format_name(fmt) << ": alloc failed]\n";
            continue;
        }
        kettle::quantize_pack_weights(fmt, w.data(), M, K, arena.data());
        for (size_t e = 1; e < n_experts; ++e) {
            std::memcpy(arena.data() + e * w_bytes, arena.data(), w_bytes);
        }

        const double ring_mib = static_cast<double>(ring_bytes) / (1024.0 * 1024.0);
        for (auto be : backends) {
            for (size_t e = 0; e < active_per_step; ++e) {
                kettle::gemm_sub4(fmt, be, arena.data() + e * w_bytes, x_q8.data(), y.data(), M, K, 1, &pool_6p, false);
            }
            auto t0 = Clock::now();
            for (size_t s = 0; s < steps; ++s) {
                for (size_t e = 0; e < active_per_step; ++e) {
                    const size_t slot = (s * active_per_step + e) % n_experts;
                    kettle::gemm_sub4(fmt, be, arena.data() + slot * w_bytes, x_q8.data(), y.data(), M, K, 1, &pool_6p, false);
                }
            }
            const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            const double step_ms = total_ms / static_cast<double>(steps);
            const double step_bytes = static_cast<double>(w_bytes * active_per_step);
            const double gbps = (step_bytes / (step_ms * 1e-3)) / 1e9;
            const double pct_roof = (peak_dram_gbps > 0.0) ? (gbps / peak_dram_gbps * 100.0) : 0.0;
            const double est_tps = (step_ms > 0.0) ? (1000.0 / (step_ms * 28.0 * 3.0)) : 0.0;

            std::cout << "  " << std::left << std::setw(9) << kettle::quant_format_name(fmt)
                      << std::setw(10) << kettle::kernel_backend_name(be)
                      << std::right << std::fixed << std::setprecision(2)
                      << " ring=" << std::setw(6) << ring_mib << " MiB"
                      << "  " << std::setw(5) << step_ms << " ms/step"
                      << "  " << std::setw(6) << gbps << " GB/s ("
                      << std::setw(5) << pct_roof << "% roof)"
                      << "  est_28L=" << std::setw(5) << est_tps << " t/s\n";
        }
    }
}

void bench_ssm_suite(kettle::HybridPool& pool_6p, double thermal_abort_c) {
    std::cout << "\n=== 3. Hybrid Mamba-2 & Gated DeltaNet 1-Pass Fused Recurrence Shootout ===\n";

    // Mamba-2 (Cascade-3: 64 heads x 64 dim x 128 state, 8 groups -> 32 KiB FP32 / 16 KiB FP16 per head!)
    {
        kettle::Mamba2Shape sh;
        const size_t s_elems = sh.n_heads * sh.head_dim * sh.d_state;
        std::vector<float> state_u(s_elems), scratch(s_elems), state_f32(s_elems);
        std::vector<uint16_t> state_f16(s_elems);
        std::vector<float> x(sh.n_heads * sh.head_dim), B(sh.n_groups * sh.d_state), C(sh.n_groups * sh.d_state);
        std::vector<float> dt(sh.n_heads, 0.05f), dec(sh.n_heads, 0.95f), D(sh.n_heads, 0.1f), y(sh.n_heads * sh.head_dim);
        fill_random(state_u, 11, 0.1f);
        state_f32 = state_u;
        for (size_t i = 0; i < s_elems; ++i) state_f16[i] = kettle::fp32_to_fp16(state_u[i]);
        fill_random(x, 12, 0.5f);
        fill_random(B, 13, 0.2f);
        fill_random(C, 14, 0.2f);

        constexpr int iters = 80;
        auto time_fn = [&](auto fn) -> double {
            fn();
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) fn();
            return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / iters;
        };

        double us_ref = time_fn([&]() { kettle::mamba2_step_unfused_ref(sh, state_u.data(), scratch.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y.data(), &pool_6p); });
        double us_f32 = time_fn([&]() { kettle::mamba2_step_fused_fp32(sh, state_f32.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y.data(), &pool_6p); });
        double us_f16 = time_fn([&]() { kettle::mamba2_step_fused_fp16_state(sh, state_f16.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y.data(), &pool_6p); });

        double state_mb_f32 = static_cast<double>(s_elems * 4) / (1024.0 * 1024.0);
        double state_mb_f16 = static_cast<double>(s_elems * 2) / (1024.0 * 1024.0);
        std::cout << std::fixed << std::setprecision(1)
                  << "  Mamba-2 (Cascade-3: 64x64x128, " << state_mb_f32 << " MiB FP32 / " << state_mb_f16 << " MiB FP16 state):\n"
                  << "    Unfused 3-pass FP32 : " << std::setw(7) << us_ref << " us/layer\n"
                  << "    Fused 1-pass FP32   : " << std::setw(7) << us_f32 << " us/layer (" << std::setprecision(2) << (us_ref / us_f32) << "x faster)\n"
                  << std::setprecision(1)
                  << "    Fused 1-pass FP16-st: " << std::setw(7) << us_f16 << " us/layer (" << std::setprecision(2) << (us_ref / us_f16) << "x faster)\n";
    }

    if (!check_thermal(thermal_abort_c, "Mamba-2")) return;

    // Gated DeltaNet (Qwen4-35B-A3B: 32 heads x 128 dim x 128 state -> 64 KiB FP32 / 32 KiB FP16 per head!)
    {
        kettle::DeltaNetShape sh;
        const size_t s_elems = sh.n_heads * sh.d_state * sh.head_dim;
        std::vector<float> state_u(s_elems), scratch(s_elems), state_f32(s_elems);
        std::vector<uint16_t> state_f16(s_elems);
        std::vector<float> q(sh.n_heads * sh.d_state), k(sh.n_heads * sh.d_state), v(sh.n_heads * sh.head_dim);
        std::vector<float> alpha(sh.n_heads, 0.96f), beta(sh.n_heads, 0.15f), out(sh.n_heads * sh.head_dim);
        fill_random(state_u, 21, 0.1f);
        state_f32 = state_u;
        for (size_t i = 0; i < s_elems; ++i) state_f16[i] = kettle::fp32_to_fp16(state_u[i]);
        fill_random(q, 22, 0.2f);
        fill_random(k, 23, 0.2f);
        fill_random(v, 24, 0.5f);

        constexpr int iters = 80;
        auto time_fn = [&](auto fn) -> double {
            fn();
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) fn();
            return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / iters;
        };

        double us_ref = time_fn([&]() { kettle::deltanet_step_unfused_ref(sh, state_u.data(), scratch.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), out.data(), &pool_6p); });
        double us_f32 = time_fn([&]() { kettle::deltanet_step_fused_fp32(sh, state_f32.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), out.data(), &pool_6p); });
        double us_f16 = time_fn([&]() { kettle::deltanet_step_fused_fp16_state(sh, state_f16.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), out.data(), &pool_6p); });

        double state_mb_f32 = static_cast<double>(s_elems * 4) / (1024.0 * 1024.0);
        double state_mb_f16 = static_cast<double>(s_elems * 2) / (1024.0 * 1024.0);
        std::cout << std::fixed << std::setprecision(1)
                  << "  Gated DeltaNet (Qwen4-35B-A3B: 32x128x128, " << state_mb_f32 << " MiB FP32 / " << state_mb_f16 << " MiB FP16 state):\n"
                  << "    Unfused 4-pass FP32 : " << std::setw(7) << us_ref << " us/layer\n"
                  << "    Fused 2-pass FP32   : " << std::setw(7) << us_f32 << " us/layer (" << std::setprecision(2) << (us_ref / us_f32) << "x faster)\n"
                  << std::setprecision(1)
                  << "    Fused 2-pass FP16-st: " << std::setw(7) << us_f16 << " us/layer (" << std::setprecision(2) << (us_ref / us_f16) << "x faster)\n";
    }
}

void bench_spec_and_moe_suite(kettle::HybridPool& pool_6p, double peak_dram_gbps, double thermal_abort_c) {
    if (!check_thermal(thermal_abort_c, "spec-suite")) return;
    std::cout << "\n=== 4. Write-Free GDN Speculative Rollback & Cold Expert-Union MoE Suite ===\n";

    // 4A. Write-free deferred-commit GDN (32 heads x 128 x 128, FP16 state) vs full-state cloning
    {
        constexpr size_t H = 32, D = 128;
        constexpr size_t s_elems = H * D * D;
        std::vector<float> s_base(s_elems), s_clone(s_elems);
        std::vector<uint16_t> s_f16(s_elems);
        fill_random(s_base, 51, 0.1f);
        for (size_t i = 0; i < s_elems; ++i) s_f16[i] = kettle::fp32_to_fp16(s_base[i]);
        std::vector<kettle::spec::GdnHeadFactorRing> rings(H);

        for (size_t B : {size_t{4}, size_t{6}}) {
            std::vector<float> q(H * B * D), k(H * B * D), v(H * B * D), la(B, -0.05f), beta(B, 0.2f), out(H * B * D);
            fill_random(q, 52, 0.2f);
            fill_random(k, 53, 0.08f);
            fill_random(v, 54, 0.5f);
            kettle::spec::SpecTreeTopology tree;
            tree.B = B;
            tree.parent = {-1, 0, 1, 2, 3, 4, 5, 6};

            constexpr int iters = 40;
            // Naive full-state clone (B copies of 2.0 MiB FP32 state per layer)
            volatile float clone_sink = 0.0f;
            auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) {
                for (size_t b = 0; b < B; ++b) {
                    std::memcpy(s_clone.data(), s_base.data(), s_elems * sizeof(float));
                    clone_sink += s_clone[(it + b) & 1023];
                }
            }
            (void)clone_sink;
            const double clone_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / iters;

            // Write-free dual-form verify (round 1 read-only + round 2 fused commit+verify)
            const uint8_t acc[2] = {0, 1};
            auto t1 = Clock::now();
            for (int it = 0; it < iters; ++it) {
                pool_6p.dispatch_decode(H, 1, [&](size_t hb, size_t he, int) {
                    for (size_t h = hb; h < he; ++h) {
                        kettle::spec::gdn_tree_commit_and_verify_head(
                            s_f16.data() + h * D * D, rings[h], tree,
                            q.data() + h * B * D, k.data() + h * B * D, v.data() + h * B * D,
                            la.data(), beta.data(), out.data() + h * B * D);
                        kettle::spec::gdn_stage_accepted_path(rings[h], acc);
                    }
                });
            }
            const double wf_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count() / iters;
            const double clone_mb = static_cast<double>(B * s_elems * 4) / (1024.0 * 1024.0);
            const double ring_kb = static_cast<double>(B * 2 * D * 4 * H) / 1024.0;
            std::cout << std::fixed << std::setprecision(1)
                      << "  GDN 32x128x128 B=" << B
                      << ": full-clone=" << clone_us << " us (" << clone_mb << " MiB)"
                      << " | write-free verify=" << wf_us << " us (" << ring_kb << " KiB rollback!)\n";
        }
    }

    // 4B. Cold 128-expert union T(B)/T(1) benchmark (KQ2_128_SYM, 161.8 MiB > 68 MiB SRAM)
    {
        constexpr size_t M = 1856, K = 2688, E = 128, steps = 12;
        const auto fmt = kettle::QuantFormat::KQ2_128_SYM;
        const auto be = kettle::resolve_kernel_backend(kettle::KernelBackend::Auto);
        const size_t w_bytes = kettle::packed_weight_bytes(fmt, M, K);
        kettle::RepackedArena arena;
        if (!arena.allocate(w_bytes * E, true)) return;
        std::vector<float> w(M * K);
        fill_random(w, 61, 0.5f);
        kettle::quantize_pack_weights(fmt, w.data(), M, K, arena.data());
        for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * w_bytes, arena.data(), w_bytes);

        std::vector<float> x(6 * K);
        fill_random(x, 62, 1.0f);
        std::vector<kettle::ActBlockQ8> x_q8(6 * (K / 32));
        kettle::quantize_act_q8(x.data(), 6, K, x_q8.data());
        std::vector<float> y(6 * M);

        auto time_expert_set = [&](size_t B, size_t n_unique) -> double {
            auto t0 = Clock::now();
            for (size_t s = 0; s < steps; ++s) {
                for (size_t e = 0; e < n_unique; ++e) {
                    const size_t slot = (s * n_unique + e) % E;
                    kettle::gemm_sub4(fmt, be, arena.data() + slot * w_bytes, x_q8.data(), y.data(), M, K, B, &pool_6p, B >= 4);
                }
            }
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
        };

        const double t1 = time_expert_set(1, 6);
        // Expected distinct experts at B=4 from Astra/Carbon-2 analytical tables (128E, K=6)
        const double t4_unif = time_expert_set(4, 22);
        const double t4_corr = time_expert_set(4, 14);
        const double t4_subm = time_expert_set(4, 8);
        std::cout << std::fixed << std::setprecision(2)
                  << "  Cold 128-Expert Union (" << kettle::quant_format_name(fmt) << "/" << kettle::kernel_backend_name(be)
                  << ", roof=" << peak_dram_gbps << " GB/s):\n"
                  << "    B=1 (6 exp)             : " << t1 << " ms (1.00x)\n"
                  << "    B=4 uniform (22 exp)    : " << t4_unif << " ms (" << (t4_unif / t1) << "x T1)\n"
                  << "    B=4 correlated (14 exp) : " << t4_corr << " ms (" << (t4_corr / t1) << "x T1)\n"
                  << "    B=4 submodular (8 exp)  : " << t4_subm << " ms (" << (t4_subm / t1) << "x T1)\n";
    }
}

void bench_exotic_suite(kettle::HybridPool& pool_6p, double peak_dram_gbps, double thermal_abort_c) {
    if (!check_thermal(thermal_abort_c, "exotic-suite")) return;
    std::cout << "\n=== 5. Wave 2B Exotic Kernels (R8K4 Tiles, Gosset 2*E8, TC64-3 Trellis) ===\n";

    constexpr size_t M = 1856, K = 2688, E = 128, steps = 12;
    const auto be = kettle::resolve_kernel_backend(kettle::KernelBackend::Auto);
    std::vector<float> w(M * K);
    fill_random(w, 701, 0.5f);
    std::vector<float> x8(8 * K);
    fill_random(x8, 702, 1.0f);
    std::vector<float> y(8 * M);

    // 5A. R8K4 cold 128-expert ring & B=1/2/4/8 throughput
    const struct {
        kettle::exotic::TileFormat fmt;
        const char* name;
        double bpw;
    } r8_cases[] = {
        {kettle::exotic::TileFormat::KQ3S_64,     "KQ3S_64_R8K4", 3.250},
        {kettle::exotic::TileFormat::KQ3C_64,     "KQ3C_64_R8K4", 3.250},
        {kettle::exotic::TileFormat::KQ2_128_SYM, "KQ2_128S_R8K4", 2.125},
    };
    for (const auto& c : r8_cases) {
        const size_t wb = kettle::exotic::packed_r8k4_bytes(c.fmt, M, K);
        // Coprime prime-line bank-color pad (+0x2540 = 149 x 64 B) eliminates 2M hugepage aliasing across experts.
        const size_t slot_stride = ((wb + 63u) & ~size_t{63u}) + 0x2540u;
        kettle::RepackedArena arena;
        if (!arena.allocate(slot_stride * E, true)) continue;
        kettle::exotic::quantize_pack_r8k4(c.fmt, w.data(), M, K, arena.data());
        for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * slot_stride, arena.data(), wb);

        const double total_mb = static_cast<double>(wb * E) / (1024.0 * 1024.0);
        const double active_mb_per_step = static_cast<double>(wb * 6) / (1024.0 * 1024.0);
        for (size_t B : {size_t{1}, size_t{4}, size_t{8}}) {
            kettle::exotic::ActTileR8K4 act;
            kettle::exotic::pack_act_r8k4(x8.data(), B, K, 0, act);
            // Warmup 1 pass
            kettle::exotic::gemm_r8k4(c.fmt, be, arena.data(), act, y.data(), M, K, B, &pool_6p, B >= 4);
            auto t0 = Clock::now();
            for (size_t s = 0; s < steps; ++s) {
                for (size_t e = 0; e < 6; ++e) {
                    const size_t slot = (s * 6 + e) % E;
                    kettle::exotic::gemm_r8k4(c.fmt, be, arena.data() + slot * slot_stride, act, y.data(), M, K, B, &pool_6p, B >= 4);
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
            const double gbps = (active_mb_per_step * 1024.0 * 1024.0 / 1e9) / (ms / 1000.0);
            const double roof_pct = (peak_dram_gbps > 0.0) ? (100.0 * gbps / peak_dram_gbps) : 0.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(14) << c.name << std::right
                      << " B=" << B << " (" << c.bpw << " bpw, ring=" << total_mb << " MiB): "
                      << std::setw(5) << ms << " ms | " << std::setw(5) << gbps << " GB/s ("
                      << std::setw(4) << roof_pct << "% roof)\n";
        }
    }

    // 5B. KLAT_E8_GOSSET cold ring (zero-DRAM-LUT 2*E8, 2.125 bpw)
    {
        std::mt19937 rng(703);
        std::vector<float> signs(64), s_scaled(64);
        for (int i = 0; i < 64; ++i) {
            signs[i] = (rng() & 1u) ? 1.0f : -1.0f;
            s_scaled[i] = signs[i] * 0.125f;
        }
        const size_t wb = kettle::exotic::packed_e8_bytes(M, K);
        kettle::RepackedArena arena;
        if (arena.allocate(wb * E, true)) {
            // Quantize 128-row sample and tile to avoid huge encode time during bench
            constexpr size_t SAMPLE_M = 128;
            std::vector<uint8_t> sample(kettle::exotic::packed_e8_bytes(SAMPLE_M, K));
            kettle::exotic::quantize_pack_e8_wht64(w.data(), signs.data(), SAMPLE_M, K, sample.data());
            for (size_t m = 0; m < M; m += SAMPLE_M) {
                std::memcpy(arena.data() + (m / SAMPLE_M) * sample.size(), sample.data(),
                            std::min(sample.size(), wb - (m / SAMPLE_M) * sample.size()));
            }
            for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * wb, arena.data(), wb);

            std::vector<float> xr(K);
            for (size_t k = 0; k < K; k += 64) kettle::exotic::fwht64_fp32_avx2(x8.data() + k, s_scaled.data(), xr.data() + k);
            std::vector<int8_t> xq(K);
            std::vector<int32_t> xsum((K + 127) / 128, 0);
            for (size_t k = 0; k < K; ++k) {
                xq[k] = static_cast<int8_t>((k * 13) % 251 - 125);
                xsum[k / 128] += xq[k];
            }
            auto t0 = Clock::now();
            for (size_t s = 0; s < steps; ++s) {
                for (size_t e = 0; e < 6; ++e) {
                    const size_t slot = (s * 6 + e) % E;
                    kettle::exotic::gemv_e8_wht64(be, arena.data() + slot * wb, xq.data(), 0.01f, xsum.data(), y.data(), M, K, &pool_6p);
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
            const double gbps = (static_cast<double>(wb * 6) / 1e9) / (ms / 1000.0);
            const double roof_pct = (peak_dram_gbps > 0.0) ? (100.0 * gbps / peak_dram_gbps) : 0.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "  KLAT_E8_GOSSET B=1 (2.125 bpw, ring=" << (static_cast<double>(wb * E) / (1024.0 * 1024.0))
                      << " MiB): " << std::setw(5) << ms << " ms | " << std::setw(5) << gbps << " GB/s ("
                      << std::setw(4) << roof_pct << "% roof)\n";
        }
    }

    // 5C. TC64-3 register-only trellis cold ring (2.054 bpw @ K=2688)
    {
        std::mt19937 rng(704);
        std::vector<float> signs(64);
        std::vector<int8_t> signs_i8(64);
        for (int i = 0; i < 64; ++i) {
            signs[i] = (rng() & 1u) ? 1.0f : -1.0f;
            signs_i8[i] = static_cast<int8_t>(signs[i]);
        }
        const size_t wb = kettle::exotic::packed_tc64_bytes(M, K);
        kettle::RepackedArena arena;
        if (arena.allocate(wb * E, true)) {
            constexpr size_t SAMPLE_M = 8;
            std::vector<uint8_t> sample(kettle::exotic::packed_tc64_bytes(SAMPLE_M, K));
            kettle::exotic::quantize_pack_tc64_wht64(w.data(), signs.data(), SAMPLE_M, K, sample.data());
            for (size_t m = 0; m < M; m += SAMPLE_M) {
                std::memcpy(arena.data() + (m / SAMPLE_M) * sample.size(), sample.data(),
                            std::min(sample.size(), wb - (m / SAMPLE_M) * sample.size()));
            }
            for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * wb, arena.data(), wb);

            std::vector<int8_t> xq(K);
            std::vector<int16_t> xw(K);
            for (size_t k = 0; k < K; ++k) xq[k] = static_cast<int8_t>((k * 17) % 251 - 125);
            for (size_t k = 0; k < K; k += 64) kettle::exotic::fwht64_int16_avx2(xq.data() + k, signs_i8.data(), xw.data() + k);

            auto t0 = Clock::now();
            for (size_t s = 0; s < steps; ++s) {
                for (size_t e = 0; e < 6; ++e) {
                    const size_t slot = (s * 6 + e) % E;
                    kettle::exotic::gemv_tc64_wht64(be, arena.data() + slot * wb, xw.data(), 0.01f, y.data(), M, K, &pool_6p);
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
            const double gbps = (static_cast<double>(wb * 6) / 1e9) / (ms / 1000.0);
            const double roof_pct = (peak_dram_gbps > 0.0) ? (100.0 * gbps / peak_dram_gbps) : 0.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "  TC64-3_TRELLIS B=1 (2.054 bpw, ring=" << (static_cast<double>(wb * E) / (1024.0 * 1024.0))
                      << " MiB): " << std::setw(5) << ms << " ms | " << std::setw(5) << gbps << " GB/s ("
                      << std::setw(4) << roof_pct << "% roof)\n";
        }
    }

// 5D. Wave 4 KLAT_E8_GOSSET_R8K4 cold 128-expert ring (G=128 2.125 bpw & G=64 2.250 bpw, B=1,4,8)
    {
        std::mt19937 rng(705);
        std::vector<float> signs(64);
        for (int i = 0; i < 64; ++i) signs[i] = (rng() & 1u) ? 1.0f : -1.0f;

        for (size_t G : {size_t{128}, size_t{64}}) {
            const size_t wb = kettle::exotic::packed_e8_r8k4_bytes(M, K, G);
            kettle::RepackedArena arena;
            if (!arena.allocate(wb * E, true)) continue;
            constexpr size_t SAMPLE_M = 64;
            std::vector<uint8_t> sample(kettle::exotic::packed_e8_r8k4_bytes(SAMPLE_M, K, G));
            kettle::exotic::quantize_pack_e8_r8k4_wht64(w.data(), signs.data(), SAMPLE_M, K, sample.data(), G);
            for (size_t m = 0; m < M; m += SAMPLE_M) {
                std::memcpy(arena.data() + (m / SAMPLE_M) * sample.size(), sample.data(),
                            std::min(sample.size(), wb - (m / SAMPLE_M) * sample.size()));
            }
            for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * wb, arena.data(), wb);

            const double bpw      = static_cast<double>(wb * 8) / static_cast<double>(M * K);
            const double ring_mib = static_cast<double>(wb * E) / (1024.0 * 1024.0);
            for (size_t B : {size_t{1}, size_t{4}, size_t{8}}) {
                kettle::exotic::ActTileR8K4 act;
                kettle::exotic::pack_act_r8k4_wht64(x8.data(), signs.data(), B, K, act);
                kettle::exotic::gemm_e8_r8k4(be, arena.data(), act, y.data(), M, K, B, G, &pool_6p, B >= 4);
                auto t0 = Clock::now();
                for (size_t s = 0; s < steps; ++s) {
                    for (size_t e = 0; e < 6; ++e) {
                        const size_t slot = (s * 6 + e) % E;
                        kettle::exotic::gemm_e8_r8k4(be, arena.data() + slot * wb, act, y.data(), M, K, B, G, &pool_6p, B >= 4);
                    }
                }
                const double ms       = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
                const double gbps     = (static_cast<double>(wb * 6) / 1e9) / (ms / 1000.0);
                const double roof_pct = (peak_dram_gbps > 0.0) ? (100.0 * gbps / peak_dram_gbps) : 0.0;
                std::cout << std::fixed << std::setprecision(2)
                          << "  KLAT_E8_G" << G << "_R8K4 B=" << B
                          << " (" << std::setprecision(3) << bpw << " bpw, ring=" << std::setprecision(2) << ring_mib << " MiB): "
                          << std::setw(5) << ms << " ms | " << std::setw(5) << gbps << " GB/s ("
                          << std::setw(5) << roof_pct << "% roof)\n";
            }
        }
    }

    // 5E. Wave 4 TC64-3_R8K4 cold 128-expert ring (2.053 bpw @ K=2688, B=1,4,8)
    {
        std::mt19937 rng(706);
        std::vector<float> signs(64);
        for (int i = 0; i < 64; ++i) signs[i] = (rng() & 1u) ? 1.0f : -1.0f;

        const size_t wb = kettle::exotic::packed_tc64_r8k4_bytes(M, K);
        kettle::RepackedArena arena;
        if (arena.allocate(wb * E, true)) {
            constexpr size_t SAMPLE_M = 8;
            std::vector<uint8_t> sample(kettle::exotic::packed_tc64_r8k4_bytes(SAMPLE_M, K));
            kettle::exotic::quantize_pack_tc64_r8k4_wht64(w.data(), signs.data(), SAMPLE_M, K, sample.data());
            for (size_t m = 0; m < M; m += SAMPLE_M) {
                std::memcpy(arena.data() + (m / SAMPLE_M) * sample.size(), sample.data(),
                            std::min(sample.size(), wb - (m / SAMPLE_M) * sample.size()));
            }
            for (size_t e = 1; e < E; ++e) std::memcpy(arena.data() + e * wb, arena.data(), wb);

            const double bpw      = static_cast<double>(wb * 8) / static_cast<double>(M * K);
            const double ring_mib = static_cast<double>(wb * E) / (1024.0 * 1024.0);
            for (size_t B : {size_t{1}, size_t{4}, size_t{8}}) {
                kettle::exotic::ActTileR8K4 act;
                kettle::exotic::pack_act_r8k4_wht64(x8.data(), signs.data(), B, K, act);
                kettle::exotic::gemm_tc64_r8k4(be, arena.data(), act, y.data(), M, K, B, &pool_6p, B >= 4);
                auto t0 = Clock::now();
                for (size_t s = 0; s < steps; ++s) {
                    for (size_t e = 0; e < 6; ++e) {
                        const size_t slot = (s * 6 + e) % E;
                        kettle::exotic::gemm_tc64_r8k4(be, arena.data() + slot * wb, act, y.data(), M, K, B, &pool_6p, B >= 4);
                    }
                }
                const double ms       = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(steps);
                const double gbps     = (static_cast<double>(wb * 6) / 1e9) / (ms / 1000.0);
                const double roof_pct = (peak_dram_gbps > 0.0) ? (100.0 * gbps / peak_dram_gbps) : 0.0;
                std::cout << std::fixed << std::setprecision(2)
                          << "  TC64-3_R8K4    B=" << B
                          << " (" << std::setprecision(3) << bpw << " bpw, ring=" << std::setprecision(2) << ring_mib << " MiB): "
                          << std::setw(5) << ms << " ms | " << std::setw(5) << gbps << " GB/s ("
                          << std::setw(5) << roof_pct << "% roof)\n";
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    double peak_dram_gbps = 37.27;
    double thermal_abort_c = 82.0;
    double pe_ratio = 1.98;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--peak-gbps" && i + 1 < argc) peak_dram_gbps = std::stod(argv[++i]);
        else if (a == "--thermal-abort" && i + 1 < argc) thermal_abort_c = std::stod(argv[++i]);
        else if (a == "--pe-ratio" && i + 1 < argc) pe_ratio = std::stod(argv[++i]);
    }

    auto hw = kettle::probe_hardware(true);
    std::cout << "=== UsualKettle Stage 2A Engine Benchmark ===\n"
              << "Host: " << hw.hostname << " | CPU: " << hw.cpu_model << "\n"
              << "Tier: " << hw.isa.recommended_kernel_tier()
              << " | WAITPKG: " << (hw.isa.waitpkg ? "yes" : "no")
              << " | Reserved CPUs: [" << kettle::HardwareProfile::format_cpu_list(hw.coexist.reserved_housekeeping_cpus) << "]\n"
              << "Start pkg temp: " << kettle::read_current_package_temp_c() << " C (abort limit " << thermal_abort_c << " C)\n";

    if (!check_thermal(thermal_abort_c, "pre-flight")) return 2;

    run_correctness_gate();

    auto p_cores = hw.physical_p_cores(true);
    auto all_cores = hw.all_physical_cores(true);

    kettle::SchedulerConfig cfg6;
    cfg6.decode_cpus.assign(p_cores.begin(), p_cores.begin() + std::min<size_t>(6, p_cores.size()));
    cfg6.prefill_cpus = all_cores;
    cfg6.p_core_ids = p_cores;
    cfg6.pe_ratio = pe_ratio;
    cfg6.use_waitpkg = hw.isa.waitpkg;

    {
        kettle::HybridPool pool_6p(cfg6);
        bench_hybrid_scheduler(pool_6p, hw);
        bench_sub4_suite(pool_6p, peak_dram_gbps, thermal_abort_c);
        bench_cold_moe_ring(pool_6p, peak_dram_gbps, thermal_abort_c);
        bench_ssm_suite(pool_6p, thermal_abort_c);
        bench_spec_and_moe_suite(pool_6p, peak_dram_gbps, thermal_abort_c);
        bench_exotic_suite(pool_6p, peak_dram_gbps, thermal_abort_c);
    }

    std::cout << "\nEnd pkg temp: " << kettle::read_current_package_temp_c() << " C\n";
    return 0;
}
