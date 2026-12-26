#pragma once

#include "kettle/kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle::spec {

// ============================================================================
// 1. Tier-0 L2-Resident Online Suffix Automaton (~1.13 MiB, zero heap allocs)
//    Tracks exact longest-suffix matches across the last 16K committed tokens.
//    Uses inline degree-1 fast path (~80% states) + flat overflow linked list.
// ============================================================================
struct alignas(16) SamState {
    uint32_t inline_tok  = 0xFFFFFFFFu;
    uint16_t inline_next = 0;
    uint16_t len         = 0;
    uint16_t link        = 0;
    uint16_t last_pos    = 0;
    uint16_t freq        = 0;
    uint16_t out_deg     = 0;
};
static_assert(sizeof(SamState) == 16, "SamState must be 16 bytes");

struct SamOverflowEdge {
    uint32_t tok  = 0;
    uint16_t dst  = 0;
    uint16_t next = 0; // 0 = end of list (1-indexed into pool)
};
static_assert(sizeof(SamOverflowEdge) == 8, "SamOverflowEdge must be 8 bytes");

class alignas(64) OnlineSuffixAutomaton {
public:
    static constexpr uint32_t kMaxTokens = 16384;
    static constexpr uint32_t kMaxStates = 2 * kMaxTokens; // 512 KiB
    static constexpr uint32_t kMaxOverflowEdges = 65535;   // 512 KiB

    OnlineSuffixAutomaton() { reset(); }

    void reset() noexcept {
        std::memset(overflow_head_, 0, sizeof(overflow_head_));
        n_tokens_ = 0;
        n_states_ = 1;
        n_overflow_ = 1; // 1-indexed (0 = null)
        last_state_ = 0;
        match_state_ = 0;
        match_len_ = 0;
        match_endpos_ = 0;
        states_[0] = SamState{};
    }

    size_t token_count() const noexcept { return n_tokens_; }
    size_t match_len() const noexcept { return match_len_; }

    void append_committed(uint32_t tok) noexcept {
        if (n_tokens_ >= kMaxTokens || n_states_ + 2 >= kMaxStates || n_overflow_ + 16 >= kMaxOverflowEdges) [[unlikely]] {
            rebuild_tail_half();
        }
        const uint16_t pos = static_cast<uint16_t>(n_tokens_++);
        ring_[pos] = tok;

        // Advance active-suffix query pointer BEFORE extending so we match historical continuations.
        uint16_t ms = match_state_;
        uint16_t ml = match_len_;
        while (ms != 0 && find_edge(ms, tok) == 0) {
            ms = states_[ms].link;
            ml = states_[ms].len;
        }
        uint16_t nxt = find_edge(ms, tok);
        if (nxt != 0) {
            ms = nxt;
            ++ml;
            match_endpos_ = states_[ms].last_pos;
        } else {
            ms = 0;
            ml = 0;
            match_endpos_ = 0;
        }
        match_state_ = ms;
        match_len_ = ml;

        // Standard O(1)-amortized SAM extension.
        const uint16_t cur = static_cast<uint16_t>(n_states_++);
        states_[cur] = SamState{};
        states_[cur].len = static_cast<uint16_t>(states_[last_state_].len + 1);
        states_[cur].last_pos = pos;
        states_[cur].freq = 1;
        overflow_head_[cur] = 0;

        int32_t p = static_cast<int32_t>(last_state_);
        while (p >= 0 && find_edge(static_cast<uint16_t>(p), tok) == 0) {
            set_edge(static_cast<uint16_t>(p), tok, cur);
            p = (p == 0) ? -1 : static_cast<int32_t>(states_[p].link);
        }
        if (p < 0) {
            states_[cur].link = 0;
        } else {
            const uint16_t q = find_edge(static_cast<uint16_t>(p), tok);
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                const uint16_t clone = static_cast<uint16_t>(n_states_++);
                states_[clone] = states_[q];
                states_[clone].len = static_cast<uint16_t>(states_[p].len + 1);
                overflow_head_[clone] = 0;
                copy_overflow_edges(q, clone);
                while (p >= 0 && find_edge(static_cast<uint16_t>(p), tok) == q) {
                    redirect_edge(static_cast<uint16_t>(p), tok, clone);
                    p = (p == 0) ? -1 : static_cast<int32_t>(states_[p].link);
                }
                states_[q].link = clone;
                states_[cur].link = clone;
            }
        }
        last_state_ = cur;
        // Propagate recent endpos up to 8 suffix links for fast fresh continuations.
        uint16_t u = states_[cur].link;
        for (int hop = 0; hop < 8 && u != 0; ++hop) {
            states_[u].last_pos = pos;
            if (states_[u].freq < 65535u) ++states_[u].freq;
            u = states_[u].link;
        }
    }

    // Propose up to max_k continuation tokens from the longest matching historical suffix.
    size_t propose_chain(uint32_t* out_draft, size_t max_k, size_t min_match = 3, float min_conf = 0.50f) const noexcept {
        if (match_len_ < min_match || match_state_ == 0) return 0;
        const SamState& st = states_[match_state_];
        if (st.out_deg == 0) return 0;
        const float conf = (st.out_deg == 1) ? 0.92f : (1.0f / static_cast<float>(st.out_deg));
        if (conf < min_conf) return 0;
        const size_t start = static_cast<size_t>(match_endpos_) + 1;
        if (start >= n_tokens_) return 0;
        const size_t avail = std::min(max_k, n_tokens_ - start);
        for (size_t k = 0; k < avail; ++k) out_draft[k] = ring_[start + k];
        return avail;
    }

private:
    uint16_t find_edge(uint16_t s, uint32_t tok) const noexcept {
        const auto& st = states_[s];
        if (st.out_deg == 0) return 0;
        if (st.inline_tok == tok) return st.inline_next;
        uint16_t idx = overflow_head_[s];
        while (idx != 0) {
            if (overflow_[idx].tok == tok) return overflow_[idx].dst;
            idx = overflow_[idx].next;
        }
        return 0;
    }

    void set_edge(uint16_t s, uint32_t tok, uint16_t dst) noexcept {
        auto& st = states_[s];
        if (st.out_deg == 0) {
            st.inline_tok = tok;
            st.inline_next = dst;
            st.out_deg = 1;
            return;
        }
        if (n_overflow_ >= kMaxOverflowEdges) return;
        const uint16_t idx = static_cast<uint16_t>(n_overflow_++);
        overflow_[idx] = {tok, dst, overflow_head_[s]};
        overflow_head_[s] = idx;
        if (st.out_deg < 65535u) ++st.out_deg;
    }

    void redirect_edge(uint16_t s, uint32_t tok, uint16_t new_dst) noexcept {
        auto& st = states_[s];
        if (st.inline_tok == tok) {
            st.inline_next = new_dst;
            return;
        }
        uint16_t idx = overflow_head_[s];
        while (idx != 0) {
            if (overflow_[idx].tok == tok) {
                overflow_[idx].dst = new_dst;
                return;
            }
            idx = overflow_[idx].next;
        }
    }

    void copy_overflow_edges(uint16_t src, uint16_t clone) noexcept {
        uint16_t idx = overflow_head_[src];
        while (idx != 0 && n_overflow_ < kMaxOverflowEdges) {
            const uint16_t nidx = static_cast<uint16_t>(n_overflow_++);
            overflow_[nidx] = {overflow_[idx].tok, overflow_[idx].dst, overflow_head_[clone]};
            overflow_head_[clone] = nidx;
            idx = overflow_[idx].next;
        }
    }

    void rebuild_tail_half() noexcept {
        const uint32_t keep = n_tokens_ / 2;
        const uint32_t start = n_tokens_ - keep;
        uint32_t saved[kMaxTokens / 2];
        const uint32_t copy_n = std::min(keep, static_cast<uint32_t>(kMaxTokens / 2));
        for (uint32_t i = 0; i < copy_n; ++i) saved[i] = ring_[start + i];
        reset();
        for (uint32_t i = 0; i < copy_n; ++i) append_committed(saved[i]);
    }

    SamState states_[kMaxStates];
    uint16_t overflow_head_[kMaxStates];
    SamOverflowEdge overflow_[kMaxOverflowEdges];
    uint32_t ring_[kMaxTokens];
    uint32_t n_tokens_ = 0;
    uint32_t n_states_ = 1;
    uint32_t n_overflow_ = 1;
    uint16_t last_state_ = 0;
    uint16_t match_state_ = 0;
    uint16_t match_len_ = 0;
    uint16_t match_endpos_ = 0;
};

// ============================================================================
// 2. Write-Free Tree-Causal Gated DeltaNet Dual-Form + Fused Deferred Commit
//    Zero state clones, zero 1/alpha division, FP16 state + lazy FP32 decay c_h.
// ============================================================================
struct SpecTreeTopology {
    static constexpr size_t kMaxB = 8;
    size_t B = 1;
    std::array<int8_t, kMaxB> parent{-1, 0, 1, 2, 3, 4, 5, 6}; // Topological: parent[u] < u
};

struct alignas(64) GdnHeadFactorRing {
    static constexpr size_t kMaxB = 8;
    static constexpr size_t kDk   = 128;
    static constexpr size_t kDv   = 128;

    float   c_h       = 1.0f;
    uint8_t m_pending = 0;
    float   G_commit  = 0.0f;
    alignas(32) float k_pend[kMaxB][kDk]{};
    alignas(32) float delta_pend[kMaxB][kDv]{};

    float G_tree[kMaxB]{};
    alignas(32) float k_cur[kMaxB][kDk]{};
    alignas(32) float delta_cur[kMaxB][kDv]{};
};

inline void gdn_tree_commit_and_verify_head(
    uint16_t* __restrict__ s0_fp16,
    GdnHeadFactorRing& __restrict__ ring,
    const SpecTreeTopology& tree,
    const float* __restrict__ q_tree,
    const float* __restrict__ k_tree,
    const float* __restrict__ v_tree,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta,
    float* __restrict__ out_tree) noexcept {
    constexpr size_t D = 128;
    const size_t B = tree.B;

    const bool do_write = (ring.m_pending > 0);
    float fold_scale = 1.0f;
    float commit_ch = ring.c_h;
    if (do_write) {
        commit_ch = ring.c_h * std::exp(ring.G_commit);
        if (commit_ch < 0.0625f) {
            fold_scale = commit_ch;
            commit_ch = 1.0f;
        }
        ring.c_h = commit_ch;
    }
    const float inv_ch = (commit_ch > 1e-30f) ? (1.0f / commit_ch) : 0.0f;

    alignas(32) float pk[SpecTreeTopology::kMaxB][D]{};
    alignas(32) float pq[SpecTreeTopology::kMaxB][D]{};

#if defined(__x86_64__) || defined(_M_X64)
    if (B <= 6) {
        const __m256 v_fold = _mm256_set1_ps(fold_scale);
        auto hsum256 = [](__m256 v) noexcept -> float {
            __m128 l = _mm256_castps256_ps128(v);
            __m128 h = _mm256_extractf128_ps(v, 1);
            __m128 s = _mm_add_ps(l, h);
            s = _mm_add_ps(s, _mm_movehdup_ps(s));
            return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
        };
        for (size_t v = 0; v < D; ++v) {
            uint16_t* s_row = s0_fp16 + v * D;
            __m256 acc_k[6]{}, acc_q[6]{};
            for (size_t i = 0; i < D; i += 8) {
                __m256 sv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(s_row + i))), v_fold);
                for (uint8_t r = 0; r < ring.m_pending; ++r) {
                    const __m256 b_del = _mm256_set1_ps(ring.delta_pend[r][v] * inv_ch);
                    sv = _mm256_fmadd_ps(_mm256_load_ps(&ring.k_pend[r][i]), b_del, sv);
                }
                if (do_write) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(s_row + i),
                                     _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                }
                for (size_t u = 0; u < B; ++u) {
                    acc_k[u] = _mm256_fmadd_ps(sv, _mm256_loadu_ps(k_tree + u * D + i), acc_k[u]);
                    acc_q[u] = _mm256_fmadd_ps(sv, _mm256_loadu_ps(q_tree + u * D + i), acc_q[u]);
                }
            }
            for (size_t u = 0; u < B; ++u) {
                pk[u][v] = commit_ch * hsum256(acc_k[u]);
                pq[u][v] = commit_ch * hsum256(acc_q[u]);
            }
        }
    } else
#endif
    {
        for (size_t v = 0; v < D; ++v) {
            uint16_t* s_row = s0_fp16 + v * D;
            float ak[SpecTreeTopology::kMaxB]{};
            float aq[SpecTreeTopology::kMaxB]{};
            for (size_t i = 0; i < D; ++i) {
                float sv = fp16_to_fp32(s_row[i]) * fold_scale;
                for (uint8_t r = 0; r < ring.m_pending; ++r) {
                    sv += ring.k_pend[r][i] * (ring.delta_pend[r][v] * inv_ch);
                }
                if (do_write) s_row[i] = fp32_to_fp16(sv);
                for (size_t u = 0; u < B; ++u) {
                    ak[u] += sv * k_tree[u * D + i];
                    aq[u] += sv * q_tree[u * D + i];
                }
            }
            for (size_t u = 0; u < B; ++u) {
                pk[u][v] = commit_ch * ak[u];
                pq[u][v] = commit_ch * aq[u];
            }
        }
    }
    ring.m_pending = 0;

    // Tree-causal L1d triangular solve (S_0 untouched).
    for (size_t u = 0; u < B; ++u) {
        const int8_t par = tree.parent[u];
        ring.G_tree[u] = log_alpha[u] + ((par >= 0) ? ring.G_tree[par] : 0.0f);
        std::memcpy(ring.k_cur[u], k_tree + u * D, D * sizeof(float));

        const float eGu = std::exp(ring.G_tree[u]);
        alignas(32) float vp[D];
        for (size_t v = 0; v < D; ++v) vp[v] = eGu * pk[u][v];

        for (int8_t a = par; a >= 0; a = tree.parent[a]) {
            const float gamma = std::exp(ring.G_tree[u] - ring.G_tree[a]);
            float dot_kk = 0.0f;
            for (size_t i = 0; i < D; ++i) dot_kk += ring.k_cur[a][i] * ring.k_cur[u][i];
            const float coeff = gamma * dot_kk;
            for (size_t v = 0; v < D; ++v) vp[v] += coeff * ring.delta_cur[a][v];
        }
        for (size_t v = 0; v < D; ++v) {
            ring.delta_cur[u][v] = beta[u] * (v_tree[u * D + v] - vp[v]);
            out_tree[u * D + v] = eGu * pq[u][v];
        }
        for (int8_t a = static_cast<int8_t>(u); a >= 0; a = tree.parent[a]) {
            const float gamma = std::exp(ring.G_tree[u] - ring.G_tree[a]);
            float dot_kq = 0.0f;
            for (size_t i = 0; i < D; ++i) dot_kq += ring.k_cur[a][i] * q_tree[u * D + i];
            const float coeff = gamma * dot_kq;
            for (size_t v = 0; v < D; ++v) out_tree[u * D + v] += coeff * ring.delta_cur[a][v];
        }
    }
}

inline void gdn_stage_accepted_path(GdnHeadFactorRing& ring, std::span<const uint8_t> accepted_nodes) noexcept {
    if (accepted_nodes.empty()) {
        ring.m_pending = 0;
        ring.G_commit = 0.0f;
        return;
    }
    const uint8_t last_u = accepted_nodes.back();
    ring.m_pending = static_cast<uint8_t>(accepted_nodes.size());
    ring.G_commit = ring.G_tree[last_u];
    for (size_t r = 0; r < accepted_nodes.size(); ++r) {
        const uint8_t u = accepted_nodes[r];
        const float gamma = std::exp(ring.G_tree[last_u] - ring.G_tree[u]);
        for (size_t i = 0; i < GdnHeadFactorRing::kDk; ++i) {
            ring.k_pend[r][i] = gamma * ring.k_cur[u][i];
        }
        std::memcpy(ring.delta_pend[r], ring.delta_cur[u], GdnHeadFactorRing::kDv * sizeof(float));
    }
}

// ============================================================================
// 3. Submodular Batch-Union MoE Coalescer + LPT Stack-Resident CSR (< 1.6 KiB)
// ============================================================================
struct MoeCsrSchedule {
    static constexpr size_t kMaxExperts = 256;
    static constexpr size_t kMaxB       = 8;
    static constexpr size_t kMaxK       = 8;

    struct TokenSlot { uint8_t tok; uint8_t slot; float weight; };

    uint16_t  n_unique = 0;
    uint16_t  sorted_experts[kMaxExperts]{};
    uint16_t  row_ptr[kMaxExperts + 1]{};
    TokenSlot entries[kMaxB * kMaxK]{};
};

inline void build_submodular_moe_csr(
    size_t n_experts, size_t B, size_t K_act,
    const uint16_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float tau_mass, size_t k_min, bool strict_lossless,
    MoeCsrSchedule& __restrict__ out) noexcept {
    uint64_t active_bits[4]{};
    auto is_open = [&](uint16_t e) { return (active_bits[e >> 6] >> (e & 63)) & 1ULL; };
    auto set_open = [&](uint16_t e) { active_bits[e >> 6] |= (1ULL << (e & 63)); };

    float p_norm[MoeCsrSchedule::kMaxB][MoeCsrSchedule::kMaxK]{};
    float cur_mass[MoeCsrSchedule::kMaxB]{};
    uint8_t cur_cnt[MoeCsrSchedule::kMaxB]{};

    for (size_t b = 0; b < B; ++b) {
        float inv_sum = 0.0f;
        for (size_t j = 0; j < K_act; ++j) inv_sum += top_weights[b * K_act + j];
        inv_sum = (inv_sum > 0.0f) ? (1.0f / inv_sum) : 0.0f;
        for (size_t j = 0; j < K_act; ++j) {
            p_norm[b][j] = top_weights[b * K_act + j] * inv_sum;
            if (strict_lossless || j == 0) set_open(top_ids[b * K_act + j]);
        }
    }

    if (!strict_lossless) {
        auto recompute = [&]() {
            bool all_sat = true;
            for (size_t b = 0; b < B; ++b) {
                float m = 0.0f;
                uint8_t c = 0;
                for (size_t j = 0; j < K_act; ++j) {
                    if (is_open(top_ids[b * K_act + j])) {
                        m += p_norm[b][j];
                        ++c;
                    }
                }
                cur_mass[b] = m;
                cur_cnt[b] = c;
                if (c < k_min || m < tau_mass) all_sat = false;
            }
            return all_sat;
        };
        while (!recompute()) {
            float gain[MoeCsrSchedule::kMaxExperts]{};
            uint16_t best_e = 0;
            float best_g = -1.0f;
            for (size_t b = 0; b < B; ++b) {
                const float mult = (cur_cnt[b] < k_min || cur_mass[b] < tau_mass) ? 1.0f : 0.15f;
                for (size_t j = 0; j < K_act; ++j) {
                    const uint16_t e = top_ids[b * K_act + j];
                    if (!is_open(e)) {
                        gain[e] += mult * p_norm[b][j];
                        if (gain[e] > best_g) {
                            best_g = gain[e];
                            best_e = e;
                        }
                    }
                }
            }
            if (best_g <= 0.0f) break;
            set_open(best_e);
        }
    }

    uint8_t counts[MoeCsrSchedule::kMaxExperts]{};
    float renorm[MoeCsrSchedule::kMaxB]{};
    for (size_t b = 0; b < B; ++b) {
        float kept_sum = 0.0f;
        for (size_t j = 0; j < K_act; ++j) {
            const uint16_t e = top_ids[b * K_act + j];
            if (is_open(e)) {
                ++counts[e];
                kept_sum += top_weights[b * K_act + j];
            }
        }
        renorm[b] = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
    }

    out.n_unique = 0;
    for (int bucket = static_cast<int>(B); bucket >= 1; --bucket) {
        for (size_t e = 0; e < n_experts; ++e) {
            if (counts[e] == static_cast<uint8_t>(bucket)) {
                out.sorted_experts[out.n_unique++] = static_cast<uint16_t>(e);
            }
        }
    }
    uint16_t inv_pos[MoeCsrSchedule::kMaxExperts]{};
    out.row_ptr[0] = 0;
    for (uint16_t idx = 0; idx < out.n_unique; ++idx) {
        const uint16_t e = out.sorted_experts[idx];
        inv_pos[e] = out.row_ptr[idx];
        out.row_ptr[idx + 1] = static_cast<uint16_t>(out.row_ptr[idx] + counts[e]);
    }
    for (size_t b = 0; b < B; ++b) {
        for (size_t j = 0; j < K_act; ++j) {
            const uint16_t e = top_ids[b * K_act + j];
            if (is_open(e)) {
                out.entries[inv_pos[e]++] = {
                    static_cast<uint8_t>(b),
                    static_cast<uint8_t>(j),
                    top_weights[b * K_act + j] * renorm[b]
                };
            }
        }
    }
}

} // namespace kettle::spec
