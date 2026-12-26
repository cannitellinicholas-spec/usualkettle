#include "kettle/gpu_quiet_gate.hpp"
#include "kettle/imc_pacer.hpp"
#include "kettle/spec_engine.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <vector>

namespace {

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "TEST FAILED at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
#define KETTLE_CHECK(expr) check((expr), #expr, __LINE__)

void ref_gdn_step(std::vector<float>& S, const float* q, const float* k, const float* v,
                  float log_alpha, float beta, float* out) {
    constexpr size_t D = 128;
    const float alpha = std::exp(log_alpha);
    for (size_t j = 0; j < D; ++j) {
        float dot_k = 0.0f;
        for (size_t i = 0; i < D; ++i) {
            S[j * D + i] *= alpha;
            dot_k += S[j * D + i] * k[i];
        }
        const float dj = (v[j] - dot_k) * beta;
        float dot_q = 0.0f;
        for (size_t i = 0; i < D; ++i) {
            S[j * D + i] += k[i] * dj;
            dot_q += S[j * D + i] * q[i];
        }
        out[j] = dot_q;
    }
}

void test_online_suffix_automaton() {
    auto sam = std::make_unique<kettle::spec::OnlineSuffixAutomaton>();
    const std::vector<uint32_t> pattern = {10, 20, 30, 40, 50, 60, 70};
    for (uint32_t t : pattern) sam->append_committed(t);
    for (uint32_t t : {99u, 88u, 10u, 20u, 30u}) sam->append_committed(t);
    KETTLE_CHECK(sam->match_len() >= 3);

    uint32_t draft[4]{};
    const size_t n = sam->propose_chain(draft, 4, 3, 0.4f);
    KETTLE_CHECK(n >= 3);
    KETTLE_CHECK(draft[0] == 40 && draft[1] == 50 && draft[2] == 60);
}

void test_gdn_tree_dual_and_deferred_commit() {
    constexpr size_t D = 128;
    constexpr size_t B = 6;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    std::vector<float> s0_f32(D * D);
    std::vector<uint16_t> s0_f16(D * D);
    for (size_t i = 0; i < D * D; ++i) {
        s0_f32[i] = dist(rng);
        s0_f16[i] = kettle::fp32_to_fp16(s0_f32[i]);
        // Reference starts from exact FP16-decoded initial state.
        s0_f32[i] = kettle::fp16_to_fp32(s0_f16[i]);
    }

    // Branching 6-node tree: 0 <- {1, 2}, 1 <- {3, 4}, 2 <- {5}
    kettle::spec::SpecTreeTopology tree;
    tree.B = B;
    tree.parent = {-1, 0, 0, 1, 1, 2, -1, -1};

    auto make_inputs = [&](std::vector<float>& q, std::vector<float>& k, std::vector<float>& v,
                           std::vector<float>& loga, std::vector<float>& beta,
                           float alpha_val) {
        q.resize(B * D);
        k.resize(B * D);
        v.resize(B * D);
        loga.assign(B, std::log(alpha_val));
        beta.assign(B, 0.25f);
        for (size_t u = 0; u < B; ++u) {
            float knorm = 0.0f;
            for (size_t i = 0; i < D; ++i) {
                q[u * D + i] = dist(rng);
                k[u * D + i] = dist(rng);
                v[u * D + i] = dist(rng);
                knorm += k[u * D + i] * k[u * D + i];
            }
            knorm = std::sqrt(knorm) + 1e-6f;
            for (size_t i = 0; i < D; ++i) k[u * D + i] /= knorm;
        }
    };

    // Test both slow-decay (0.9999, tests lazy c_h!) and sharp-decay (0.01, tests no 1/alpha blowup!).
    for (float alpha_val : {0.9999f, 0.01f, 0.92f}) {
        std::vector<uint16_t> s_test = s0_f16;
        std::vector<float> s_ref_root = s0_f32;
        kettle::spec::GdnHeadFactorRing ring;

        // Round 1
        std::vector<float> q1, k1, v1, la1, b1, out1(B * D), out1_ref(B * D);
        make_inputs(q1, k1, v1, la1, b1, alpha_val);
        kettle::spec::gdn_tree_commit_and_verify_head(
            s_test.data(), ring, tree, q1.data(), k1.data(), v1.data(), la1.data(), b1.data(), out1.data());

        // Verify state s_test was NOT mutated on round 1!
        KETTLE_CHECK(s_test == s0_f16);

        // Ground-truth cloning for round 1
        std::vector<std::vector<float>> states1(B);
        for (size_t u = 0; u < B; ++u) {
            states1[u] = (tree.parent[u] < 0) ? s_ref_root : states1[static_cast<size_t>(tree.parent[u])];
            ref_gdn_step(states1[u], &q1[u * D], &k1[u * D], &v1[u * D], la1[u], b1[u], &out1_ref[u * D]);
        }
        auto err1 = kettle::compare_outputs(out1_ref.data(), out1.data(), B * D);
        KETTLE_CHECK(err1.max_abs < 1e-4f);

        // Stage accepted path [0, 1, 3] and run Round 2 (fused deferred commit + verify!).
        const uint8_t acc[3] = {0, 1, 3};
        kettle::spec::gdn_stage_accepted_path(ring, acc);

        std::vector<float> q2, k2, v2, la2, b2, out2(B * D), out2_ref(B * D);
        make_inputs(q2, k2, v2, la2, b2, alpha_val);
        kettle::spec::gdn_tree_commit_and_verify_head(
            s_test.data(), ring, tree, q2.data(), k2.data(), v2.data(), la2.data(), b2.data(), out2.data());

        std::vector<std::vector<float>> states2(B);
        for (size_t u = 0; u < B; ++u) {
            states2[u] = (tree.parent[u] < 0) ? states1[3] : states2[static_cast<size_t>(tree.parent[u])];
            ref_gdn_step(states2[u], &q2[u * D], &k2[u * D], &v2[u * D], la2[u], b2[u], &out2_ref[u * D]);
        }
        auto err2 = kettle::compare_outputs(out2_ref.data(), out2.data(), B * D);
        // FP16 state commit happens once between Round 1 and Round 2, so tolerance reflects FP16 precision.
        KETTLE_CHECK(err2.max_abs < 5e-3f);
    }
}

void test_submodular_moe_coalescer() {
    constexpr size_t E = 128;
    constexpr size_t B = 6;
    constexpr size_t K = 6;
    std::mt19937 rng(99);

    // Correlated routing around hot experts [0..11] with Zipf weights.
    uint16_t ids[B * K]{};
    float wts[B * K]{};
    for (size_t b = 0; b < B; ++b) {
        std::set<uint16_t> used;
        for (size_t j = 0; j < K; ++j) {
            uint16_t e = static_cast<uint16_t>((j < 2) ? (rng() % 5) : (rng() % 40));
            while (!used.insert(e).second) e = static_cast<uint16_t>((e + 1) % E);
            ids[b * K + j] = e;
            wts[b * K + j] = 1.0f / static_cast<float>(j + 1);
        }
    }

    std::set<uint16_t> full_union(ids, ids + B * K);
    kettle::spec::MoeCsrSchedule sched_opt{}, sched_lossless{};
    kettle::spec::build_submodular_moe_csr(E, B, K, ids, wts, 0.80f, 2, false, sched_opt);
    kettle::spec::build_submodular_moe_csr(E, B, K, ids, wts, 0.80f, 2, true, sched_lossless);

    KETTLE_CHECK(sched_lossless.n_unique == full_union.size());
    KETTLE_CHECK(sched_opt.n_unique <= sched_lossless.n_unique);

    // Verify kept weights per token sum to 1.0!
    float tok_sums[B]{};
    for (uint16_t idx = 0; idx < sched_opt.n_unique; ++idx) {
        for (uint16_t p = sched_opt.row_ptr[idx]; p < sched_opt.row_ptr[idx + 1]; ++p) {
            tok_sums[sched_opt.entries[p].tok] += sched_opt.entries[p].weight;
        }
    }
    for (size_t b = 0; b < B; ++b) {
        KETTLE_CHECK(std::fabs(tok_sums[b] - 1.0f) < 1e-5f);
    }
}

void test_coexistence_primitives() {
    kettle::ImcBdpPacer pacer;
    pacer.configure(4, 30.0);
    KETTLE_CHECK(pacer.enabled());
    KETTLE_CHECK(pacer.cycles_per_2kib() > 0);

    kettle::KettleGpuGateShm shm{};
    kettle::GpuQuietGateConsumer consumer;
    consumer.attach_local(&shm);
    KETTLE_CHECK(consumer.active());
    shm.quiet_deadline_tsc.store(0, std::memory_order_release);
    consumer.poll_and_wait(); // Must return immediately.
}

} // namespace

int main() {
    test_online_suffix_automaton();
    test_gdn_tree_dual_and_deferred_commit();
    test_submodular_moe_coalescer();
    test_coexistence_primitives();
    std::cout << "ALL 4 KETTLE-SPEC TESTS PASSED\n";
    return 0;
}
