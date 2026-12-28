#include "kettle/twostage_head.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string_view>
#include <cstdio>
#include <random>
#include <vector>

namespace {

// Independent reference for finite legal rows. Apply a dense vocabulary mask,
// then scan the entire head. No sorting, row budget or shortcut.
int dense_oracle(const std::vector<int>& allowed, const std::vector<float>& logits) {
    std::vector<bool> legal(logits.size());
    for (int id : allowed) legal.at(id) = true;
    int best = -1;
    for (int i = 0; i < int(logits.size()); ++i) {
        if (legal[i] && (best < 0 || logits[i] > logits[best])) best = i;
    }
    return best;
}

bool matches_dense(const std::vector<int>& allowed, const std::vector<float>& logits) {
    const int winner = dense_oracle(allowed, logits);
    std::vector<int> expected(logits.size()), calls(logits.size());
    for (int id : allowed) expected[id] = 1;
    const int count = std::accumulate(expected.begin(), expected.end(), 0);
    const auto callback = kettle::masked_argmax(allowed, logits.size(), [&](int id) {
        ++calls.at(id);
        return logits.at(id);
    });
    for (auto pick : {callback, kettle::masked_argmax(allowed, logits)}) {
        if (!pick.certified || pick.token != winner || pick.rows_read != count ||
            std::bit_cast<uint32_t>(pick.logit) != std::bit_cast<uint32_t>(logits[winner])) return false;
    }
    return calls == expected;
}

bool rejected(const std::vector<int>& ids, const std::vector<float>& logits,
              int budget = 256, int reads = 0) {
    int calls = 0;
    auto callback = kettle::masked_argmax(ids, logits.size(), [&](int id) {
        ++calls;
        return logits.at(id);
    }, budget);
    for (auto pick : {callback, kettle::masked_argmax(ids, logits, budget)}) {
        if (pick.certified || pick.token != -1 || pick.logit != -INFINITY || pick.rows_read != reads)
            return false;
    }
    return calls == reads;
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return false; } } while (0)

bool test_masked_head() {
    const std::vector<float> small = {1, 2, 3};
    CHECK(rejected({}, small));
    CHECK(rejected({0}, {}));
    for (int id : {-1, 3, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        CHECK(rejected({0, 1, id}, small));
    for (int budget : {-1, 0, 1, 257}) CHECK(rejected({2, 1}, small, budget));
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        CHECK(rejected({1, 0, 2}, {1, bad, 2}, 256, 2));
        CHECK(rejected({0}, {bad}, 256, 1));
        CHECK(matches_dense({1}, {bad, std::numeric_limits<float>::lowest()}));
    }
    CHECK(matches_dense({2, 1, 2, 1}, {1, -0.f, +0.f}));
    std::vector<float> wide(248320, 0.f);
    wide.back() = 1;
    CHECK(matches_dense({152064, 248319, 1}, wide));

    std::vector<float> scores(257, 0.f);
    std::vector<int> ids(257);
    std::iota(ids.rbegin(), ids.rend(), 0);
    CHECK(rejected(ids, scores));
    ids.pop_back();
    ids.push_back(256);  // 257 entries, only 256 unique
    CHECK(matches_dense(ids, scores));
    ids.erase(ids.begin() + 1);
    CHECK(matches_dense(ids, scores));

    // A certified global shortlist can still leave every legal row unscored.
    // Here the two remaining coarse scores reverse the exact legal ranking.
    std::vector<float> coarse(400), error(400);
    std::fill_n(coarse.begin(), 80, 15.f);
    coarse[338] = 1;
    auto exact = coarse, partial = coarse;
    exact[337] = 2;
    exact[338] = 0.25f;
    error[337] = 2;
    error[338] = 0.75f;
    std::vector<int> scratch;
    auto global = kettle::two_stage_argmax(coarse, error, 1, 1, [&](int id) {
        return partial.at(id) = exact.at(id);
    }, scratch, 1, 64, 64);
    CHECK(global.certified && global.rows_read == 64 && global.token >= 0 && global.token < 80);
    CHECK(dense_oracle({337, 338}, partial) == 338);
    CHECK(dense_oracle({337, 338}, exact) == 337);
    CHECK(matches_dense({337, 338}, exact));

    // A final softcap makes a pre-masked illegal -inf finite again.
    const auto cap = [](float x) { return 30.f * std::tanh(x / 30.f); };
    const std::vector<float> capped = {cap(-INFINITY), cap(-300)};
    CHECK(std::isfinite(capped[0]) && dense_oracle({0, 1}, capped) == 0);
    CHECK(matches_dense({1}, capped));

    std::mt19937 random(166);
    for (int trial = 0; trial < 512; ++trial) {
        scores.resize(1 + random() % 512);
        for (float& score : scores) score = float(random() % 13) - 6;
        ids.resize(1 + random() % 256);
        for (int& id : ids) id = int(random() % scores.size());
        CHECK(matches_dense(ids, scores));
    }
    std::puts("masked_argmax: bounds, counterexamples and 512 dense comparisons passed");
    return true;
}

#undef CHECK
} // namespace

int main(int argc, char** argv) {
    if (!test_masked_head()) return 1;
    if (argc == 2 && std::string_view(argv[1]) == "--masked-only") return 0;

    // 1. Two-stage z-sigma certified argmax (Opus 5.6 Max)
    const int V = 20000, K = 512, T = 400;
    std::mt19937 r(1);
    std::normal_distribution<float> g;
    std::vector<float> W(size_t(V) * K), C(W.size()), en(V), co(V);
    std::vector<int> idx;
    for (int v = 0; v < V; ++v) {
        double s = 0, e = 0;
        float* w = &W[size_t(v) * K];
        for (int k = 0; k < K; ++k) { w[k] = g(r); s += double(w[k]) * w[k]; }
        const float m = float(std::sqrt(s / K));
        for (int k = 0; k < K; ++k) {
            const float c = std::copysign(std::fabs(w[k]) > 0.9816f * m ? 1.5104f * m : 0.4528f * m, w[k]);
            C[size_t(v) * K + k] = c;
            e += double(w[k] - c) * (w[k] - c);
        }
        en[v] = float(std::sqrt(e));
    }
    auto dot = [&](const std::vector<float>& M, int v, const float* h) {
        float s = 0;
        for (int k = 0; k < K; ++k) s += M[size_t(v) * K + k] * h[k];
        return s;
    };
    int wrong = 0, cert = 0;
    double rows = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> h(K);
        const int j = int(r() % V);
        double n = 0;
        const float a = 0.15f + 0.3f * float(t) / T;
        for (int k = 0; k < K; ++k) { h[k] = a * W[size_t(j) * K + k] + g(r); n += double(h[k]) * h[k]; }
        int top = 0;
        float bl = -1e30f;
        for (int v = 0; v < V; ++v) {
            const float l = dot(W, v, h.data());
            if (l > bl) { bl = l; top = v; }
            co[v] = dot(C, v, h.data());
        }
        const auto p = kettle::two_stage_argmax(co, en, float(std::sqrt(n)), K,
                                                [&](int v) { return dot(W, v, h.data()); }, idx);
        wrong += p.certified && p.token != top;
        cert += p.certified;
        rows += p.rows_read;
    }
    std::printf("two-stage head: %d trials, certified %d, certified-but-wrong %d, mean exact rows %.0f of %d\n",
                T, cert, wrong, rows / T, V);
    if (wrong != 0 || cert != T) return 1;

    // 2. Grammar-masked direct exact argmax shortcut (skips Stage 1 completely)
    const std::vector<int> allowed = {17, 42, 1337, 9999};
    const std::vector<float> dummy_h(K, 0.25f);
    int best_allowed = allowed[0];
    float best_l = -1e30f;
    for (int a : allowed) {
        const float l = dot(W, a, dummy_h.data());
        if (l > best_l) { best_l = l; best_allowed = a; }
    }
    const auto mp = kettle::masked_argmax(allowed, V, [&](int v) { return dot(W, v, dummy_h.data()); });
    if (!mp.certified || mp.token != best_allowed || mp.rows_read != int(allowed.size())) {
        std::fprintf(stderr, "masked_argmax failed: cert=%d tok=%d want=%d rows=%d\n",
                     mp.certified, mp.token, best_allowed, mp.rows_read);
        return 1;
    }
    std::printf("masked_argmax: OK (rows=%d, token=%d)\n", mp.rows_read, mp.token);
    return 0;
}
