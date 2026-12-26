#include "kettle/kv_qjl_gqa.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * b[i];
        na  += double(a[i]) * a[i];
        nb  += double(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? float(dot / std::sqrt(na * nb)) : 0.0f;
}

template <int G, kettle::KvQjlKeyFmt KFMT>
static int run_gqa_case(const char* label) {
    constexpr uint32_t D = 128;
    constexpr uint32_t N_HOT = 1;
    constexpr uint32_t N_COLD = 3;
    constexpr uint32_t N_PAGES = N_HOT + N_COLD;
    constexpr uint32_t N_TOK = N_PAGES * kettle::kKvPageTokens;
    const size_t k_stride = (KFMT == kettle::KvQjlKeyFmt::KQ2_QJL128)
        ? sizeof(kettle::KvKeyKq2Qjl128Block)
        : sizeof(kettle::KvKeyKq1Qjl128Block);
    const size_t v_stride = sizeof(kettle::KvValKq2Block128);

    std::mt19937 rng(KFMT == kettle::KvQjlKeyFmt::KQ2_QJL128 ? 101 : 202);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> K_fp(size_t(N_TOK) * D), V_fp(size_t(N_TOK) * D), Q_fp(static_cast<size_t>(G) * D);
    for (auto& x : K_fp) x = nd(rng);
    for (auto& x : V_fp) x = nd(rng);
    for (auto& x : Q_fp) x = nd(rng);

    // Plant a shared peaked target in hot page 0 aligned to the mean of all G query heads
    // so every head in the GQA group attends strongly to token 5 (triggering Cold-V skip on cold pages).
    for (uint32_t i = 0; i < D; ++i) {
        float mean_q = 0.0f;
        for (int g = 0; g < G; ++g) mean_q += Q_fp[size_t(g) * D + i];
        K_fp[size_t(5) * D + i] = (mean_q / std::sqrt(float(G))) * 6.0f;
    }

    std::vector<uint8_t> k_arena(size_t(N_TOK) * k_stride, 0);
    std::vector<uint8_t> v_arena(size_t(N_TOK) * v_stride, 0);
    std::vector<kettle::KvPageMeta> meta(N_PAGES);
    for (uint32_t p = 0; p < N_PAGES; ++p) {
        meta[p] = {};
        meta[p].valid_tokens = kettle::kKvPageTokens;
        meta[p].tier = (p < N_HOT) ? kettle::KvPageTier::HotSink : kettle::KvPageTier::ColdDram;
    }

    for (uint32_t t = 0; t < N_TOK; ++t) {
        if constexpr (KFMT == kettle::KvQjlKeyFmt::KQ2_QJL128) {
            auto* dst = reinterpret_cast<kettle::KvKeyKq2Qjl128Block*>(k_arena.data() + size_t(t) * k_stride);
            kettle::quantize_key_kq2_qjl_128(K_fp.data() + size_t(t) * D, nullptr, nullptr, nullptr, *dst);
        } else {
            auto* dst = reinterpret_cast<kettle::KvKeyKq1Qjl128Block*>(k_arena.data() + size_t(t) * k_stride);
            kettle::quantize_key_kq1_qjl_128(K_fp.data() + size_t(t) * D, nullptr, nullptr, nullptr, *dst);
        }
        auto* vdst = reinterpret_cast<kettle::KvValKq2Block128*>(v_arena.data() + size_t(t) * v_stride);
        kettle::quantize_val_kq2_128(V_fp.data() + size_t(t) * D, nullptr, *vdst);
    }

    kettle::KvQjlPagedHead kv{};
    kv.head_dim = D;
    kv.n_hot_pages = N_HOT;
    kv.n_total_pages = N_PAGES;
    kv.k_arena = k_arena.data();
    kv.v_arena = v_arena.data();
    kv.meta = meta.data();
    kv.k_tok_stride = uint32_t(k_stride);
    kv.v_tok_stride = uint32_t(v_stride);
    kv.k_fmt = KFMT;

    const float attn_scale = 1.0f / std::sqrt(float(D));
    std::vector<kettle::KvQjlQueryBlock128> q_blocks(G);
    kettle::prepare_qjl_queries(Q_fp.data(), D, G, attn_scale, nullptr, nullptr, q_blocks.data());

    // Exact FP32 reference attention
    std::vector<float> ref_out(static_cast<size_t>(G) * D, 0.0f);
    for (int g = 0; g < G; ++g) {
        std::vector<float> s(N_TOK);
        float mx = -1e30f;
        for (uint32_t t = 0; t < N_TOK; ++t) {
            float d = 0.0f;
            for (uint32_t i = 0; i < D; ++i) d += Q_fp[size_t(g) * D + i] * K_fp[size_t(t) * D + i];
            s[t] = d * attn_scale;
            if (s[t] > mx) mx = s[t];
        }
        float sum = 0.0f;
        for (uint32_t t = 0; t < N_TOK; ++t) { s[t] = std::exp(s[t] - mx); sum += s[t]; }
        for (uint32_t t = 0; t < N_TOK; ++t) {
            const float w = s[t] / sum;
            for (uint32_t i = 0; i < D; ++i) ref_out[size_t(g) * D + i] += w * V_fp[size_t(t) * D + i];
        }
    }

    // Scalar reference path
    std::vector<float> scalar_out(static_cast<size_t>(G) * D, 0.0f);
    kettle::flash_attn_qjl_gqa_decode_scalar(kv, q_blocks.data(), nullptr, G, scalar_out.data(), false);
    float min_cos_sc = 1.0f;
    for (int g = 0; g < G; ++g) {
        const float c = cosine_sim(ref_out.data() + size_t(g) * D, scalar_out.data() + size_t(g) * D, D);
        if (!std::isfinite(c) || c < min_cos_sc) min_cos_sc = c;
    }

#if !defined(KETTLE_QJL_FORCE_SCALAR) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    // AVX2 GQA register-blocked path with Phase 0 Hot -> Phase 1 Cold-V skip
    std::vector<kettle::SplitKvPartial> partials(G);
    for (int g = 0; g < G; ++g) {
        partials[g].max_log2 = -std::numeric_limits<float>::infinity();
        partials[g].sum_exp2 = 0.0f;
        std::memset(partials[g].out, 0, sizeof(float) * D);
    }
    kettle::flash_attn_qjl_gqa_pages_avx2<G, KFMT>(kv, q_blocks.data(), nullptr, nullptr, 0, N_HOT, 1, partials.data());
    float m_hot[G];
    for (int g = 0; g < G; ++g) m_hot[g] = partials[g].max_log2;

    kettle::flash_attn_qjl_gqa_pages_avx2<G, KFMT>(kv, q_blocks.data(), m_hot, nullptr, N_HOT, N_PAGES, 1, partials.data(), 22.0f);

    // Confirm cold pages were genuinely skipped (h2o_score stays 0.0f!)
    int cold_skipped = 0;
    for (uint32_t p = N_HOT; p < N_PAGES; ++p) {
        if (meta[p].last_hit_step == 0) ++cold_skipped;
    }

    std::vector<float> avx_out(static_cast<size_t>(G) * D, 0.0f);
    for (int g = 0; g < G; ++g) {
        const float inv = (partials[g].sum_exp2 > 0.0f) ? (1.0f / partials[g].sum_exp2) : 0.0f;
        for (uint32_t i = 0; i < D; ++i) avx_out[size_t(g) * D + i] = partials[g].out[i] * inv;
        kettle::fwht128_fast(avx_out.data() + size_t(g) * D, nullptr, kettle::kWht128SignV);
    }
    float min_cos_avx = 1.0f;
    float min_cos_match = 1.0f;
    for (int g = 0; g < G; ++g) {
        const float c = cosine_sim(ref_out.data() + size_t(g) * D, avx_out.data() + size_t(g) * D, D);
        const float cm = cosine_sim(scalar_out.data() + size_t(g) * D, avx_out.data() + size_t(g) * D, D);
        if (!std::isfinite(c) || c < min_cos_avx) min_cos_avx = c;
        if (!std::isfinite(cm) || cm < min_cos_match) min_cos_match = cm;
    }
    std::printf("[KV-QJL] %-20s min_cos(sc,ref)=%.5f min_cos(avx,ref)=%.5f min_cos(avx,sc)=%.6f cold_skipped=%d/%u\n",
                label, min_cos_sc, min_cos_avx, min_cos_match, cold_skipped, N_COLD);
    if (min_cos_sc < 0.90f || min_cos_avx < 0.90f || min_cos_match < 0.9999f || cold_skipped == 0) return 1;
#else
    std::printf("[KV-QJL] %-20s min_cos(sc,ref)=%.5f (scalar-only)\n", label, min_cos_sc);
    if (min_cos_sc < 0.90f) return 1;
#endif
    return 0;
}

int main() {
    static_assert(sizeof(kettle::KvKeyKq2Qjl128Block) == 54, "54 B KQ2+QJL128");
    static_assert(sizeof(kettle::KvKeyKq1Qjl128Block) == 38, "38 B KQ1+QJL128");
    static_assert(sizeof(kettle::KvValKq2Block128) == 36, "36 B V_KQ2");
    static_assert(sizeof(kettle::KvQjlQueryBlock128) == 384, "384 B QueryBlock128");

    int rc = 0;
    rc |= run_gqa_case<7, kettle::KvQjlKeyFmt::KQ2_QJL128>("Qwen2.5 G=7 KQ2+QJL");
    rc |= run_gqa_case<8, kettle::KvQjlKeyFmt::KQ1_QJL128>("Cascade3 G=8 KQ1+QJL");
    return rc;
}
