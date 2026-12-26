#include "kettle/kernels.hpp"
#include "kettle/scheduler.hpp"
#include "kettle/ssm_kernels.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "TEST FAILED at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
#define KETTLE_CHECK(expr) check((expr), #expr, __LINE__)

void fill_random(std::vector<float>& v, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = dist(rng);
}

void test_weighted_partitioning() {
    std::vector<int> p_ids = {0, 2, 4, 6, 8, 10, 12, 14};
    std::vector<int> all_ids = {0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
    constexpr size_t total = 1856;
    constexpr size_t grain = 4;

    auto ranges = kettle::partition_weighted_ranges(total, grain, all_ids, p_ids, 1.98, true);
    KETTLE_CHECK(ranges.size() == all_ids.size());
    KETTLE_CHECK(ranges.front().begin == 0);
    KETTLE_CHECK(ranges.back().end == total);

    size_t p_sum = 0, e_sum = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (i > 0) KETTLE_CHECK(ranges[i].begin == ranges[i - 1].end);
        size_t len = ranges[i].end - ranges[i].begin;
        if (ranges[i].is_pcore) p_sum += len;
        else e_sum += len;
    }
    KETTLE_CHECK(p_sum + e_sum == total);
    double avg_p = static_cast<double>(p_sum) / 8.0;
    double avg_e = static_cast<double>(e_sum) / 14.0;
    double ratio = avg_p / avg_e;
    KETTLE_CHECK(ratio > 1.75 && ratio < 2.25);
}

void test_sub4_kernels_accuracy() {
    static_assert(sizeof(kettle::ActBlockQ8) == 40, "ActBlockQ8 must be tightly packed to 40 bytes");
    static_assert(sizeof(kettle::KQ3_64Block) == 28, "KQ3_64Block must be 28 bytes");
    static_assert(sizeof(kettle::KQ2_128Block) == 34, "KQ2_128Block must be 34 bytes");
    static_assert(sizeof(kettle::KQ2_64Tail) == 18, "KQ2_64Tail must be 18 bytes");
    static_assert(sizeof(kettle::KVQ4DBlock) == 20, "KVQ4DBlock must be 20 bytes");

    // Non-256-multiple Cascade-3 shapes: K=2688 (21x128) and K=1856 (14x128 + 64 tail!)
    constexpr size_t M = 64;
    for (size_t K : {size_t{2688}, size_t{1856}}) {
        std::vector<float> w(M * K);
        fill_random(w, static_cast<uint32_t>(42 + K), 0.7f);

        for (size_t B : {size_t{1}, size_t{4}, size_t{8}}) {
            std::vector<float> x(B * K);
            fill_random(x, static_cast<uint32_t>(100 + B + K), 1.2f);
            std::vector<kettle::ActBlockQ8> x_q8(B * (K / 32));
            kettle::quantize_act_q8(x.data(), B, K, x_q8.data());

            // FP32 ground-truth reference to verify formats actually reconstruct weights accurately.
            std::vector<float> y_fp32(B * M, 0.0f);
            for (size_t b = 0; b < B; ++b) {
                for (size_t m = 0; m < M; ++m) {
                    float acc = 0.0f;
                    for (size_t k = 0; k < K; ++k) acc += x[b * K + k] * w[m * K + k];
                    y_fp32[b * M + m] = acc;
                }
            }

            for (auto fmt : {kettle::QuantFormat::KQ4_R4, kettle::QuantFormat::KQ3_GFNI, kettle::QuantFormat::KQ2_GFNI,
                             kettle::QuantFormat::KQ3_64_GFNI, kettle::QuantFormat::KQ2_128_SYM, kettle::QuantFormat::KVQ4D_RVQ_S512}) {
                kettle::RepackedArena arena;
                KETTLE_CHECK(arena.allocate(kettle::packed_weight_bytes(fmt, M, K), false));
                kettle::quantize_pack_weights(fmt, w.data(), M, K, arena.data());

                std::vector<float> y_ref(B * M), y_got(B * M);
                kettle::gemm_sub4(fmt, kettle::KernelBackend::Scalar, arena.data(), x_q8.data(), y_ref.data(), M, K, B);

                // Reconstruction sanity check against FP32 dot products.
                auto fp_err = kettle::compare_outputs(y_fp32.data(), y_ref.data(), B * M);
                KETTLE_CHECK(fp_err.rel_l2 < 0.70);

                for (auto be : {kettle::KernelBackend::Avx2Fma, kettle::KernelBackend::GfniVnni}) {
                    if (!kettle::kernel_backend_supported(be)) continue;
                    kettle::gemm_sub4(fmt, be, arena.data(), x_q8.data(), y_got.data(), M, K, B);
                    auto err = kettle::compare_outputs(y_ref.data(), y_got.data(), B * M);
                    if (err.rel_l2 >= 1e-4) {
                        std::cerr << "FAIL " << kettle::quant_format_name(fmt)
                                  << " " << kettle::kernel_backend_name(be)
                                  << " K=" << K << " B=" << B
                                  << " rel_l2=" << err.rel_l2 << " max_abs=" << err.max_abs << "\n";
                    }
                    KETTLE_CHECK(err.rel_l2 < 1e-4);
                }
            }
        }
    }
}

void test_mamba2_fused_accuracy() {
    kettle::Mamba2Shape sh{8, 32, 64, 2};
    const size_t s_elems = sh.n_heads * sh.head_dim * sh.d_state;
    std::vector<float> s0(s_elems), s_ref(s_elems), scratch(s_elems), s_f32(s_elems);
    std::vector<uint16_t> s_f16(s_elems);
    std::vector<float> x(sh.n_heads * sh.head_dim), B(sh.n_groups * sh.d_state), C(sh.n_groups * sh.d_state);
    std::vector<float> dt(sh.n_heads, 0.05f), dec(sh.n_heads, 0.94f), D(sh.n_heads, 0.2f);
    std::vector<float> y_ref(x.size()), y_f32(x.size()), y_f16(x.size());

    fill_random(s0, 1, 0.2f);
    s_ref = s0;
    s_f32 = s0;
    for (size_t i = 0; i < s_elems; ++i) s_f16[i] = kettle::fp32_to_fp16(s0[i]);
    fill_random(x, 2, 0.6f);
    fill_random(B, 3, 0.3f);
    fill_random(C, 4, 0.3f);

    kettle::mamba2_step_unfused_ref(sh, s_ref.data(), scratch.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y_ref.data());
    kettle::mamba2_step_fused_fp32(sh, s_f32.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y_f32.data());
    kettle::mamba2_step_fused_fp16_state(sh, s_f16.data(), x.data(), B.data(), C.data(), dt.data(), dec.data(), D.data(), y_f16.data());

    KETTLE_CHECK(kettle::compare_outputs(y_ref.data(), y_f32.data(), y_ref.size()).max_abs < 1e-5f);
    KETTLE_CHECK(kettle::compare_outputs(s_ref.data(), s_f32.data(), s_ref.size()).max_abs < 1e-5f);
    KETTLE_CHECK(kettle::compare_outputs(y_ref.data(), y_f16.data(), y_ref.size()).max_abs < 5e-3f);
}

void test_deltanet_fused_accuracy() {
    kettle::DeltaNetShape sh{4, 64, 64};
    const size_t s_elems = sh.n_heads * sh.d_state * sh.head_dim;
    std::vector<float> s0(s_elems), s_ref(s_elems), scratch(s_elems), s_f32(s_elems);
    std::vector<uint16_t> s_f16(s_elems);
    std::vector<float> q(sh.n_heads * sh.d_state), k(sh.n_heads * sh.d_state), v(sh.n_heads * sh.head_dim);
    std::vector<float> alpha(sh.n_heads, 0.95f), beta(sh.n_heads, 0.2f);
    std::vector<float> o_ref(v.size()), o_f32(v.size()), o_f16(v.size());

    fill_random(s0, 11, 0.2f);
    s_ref = s0;
    s_f32 = s0;
    for (size_t i = 0; i < s_elems; ++i) s_f16[i] = kettle::fp32_to_fp16(s0[i]);
    fill_random(q, 12, 0.3f);
    fill_random(k, 13, 0.3f);
    fill_random(v, 14, 0.6f);

    kettle::deltanet_step_unfused_ref(sh, s_ref.data(), scratch.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), o_ref.data());
    kettle::deltanet_step_fused_fp32(sh, s_f32.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), o_f32.data());
    kettle::deltanet_step_fused_fp16_state(sh, s_f16.data(), q.data(), k.data(), v.data(), alpha.data(), beta.data(), o_f16.data());

    KETTLE_CHECK(kettle::compare_outputs(o_ref.data(), o_f32.data(), o_ref.size()).max_abs < 1e-5f);
    KETTLE_CHECK(kettle::compare_outputs(s_ref.data(), s_f32.data(), s_ref.size()).max_abs < 1e-5f);
    KETTLE_CHECK(kettle::compare_outputs(o_ref.data(), o_f16.data(), o_ref.size()).max_abs < 5e-3f);
}

void test_fp16_roundtrip() {
    for (float x : {0.0f, -0.0f, 1.0f, -3.5f, 0.0001f, 42.25f}) {
        float rt = kettle::fp16_to_fp32(kettle::fp32_to_fp16(x));
        KETTLE_CHECK(std::fabs(rt - x) <= std::fabs(x) * 1e-3f + 1e-6f);
    }
}

} // namespace

int main() {
    test_fp16_roundtrip();
    test_weighted_partitioning();
    test_sub4_kernels_accuracy();
    test_mamba2_fused_accuracy();
    test_deltanet_fused_accuracy();
    std::cout << "ALL 5 KETTLE-ENGINE TESTS PASSED\n";
    return 0;
}
