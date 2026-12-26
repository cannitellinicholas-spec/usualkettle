#include "kettle/twostage_head.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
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
    const auto mp = kettle::masked_argmax(allowed, [&](int v) { return dot(W, v, dummy_h.data()); });
    if (!mp.certified || mp.token != best_allowed || mp.rows_read != int(allowed.size())) {
        std::fprintf(stderr, "masked_argmax failed: cert=%d tok=%d want=%d rows=%d\n",
                     mp.certified, mp.token, best_allowed, mp.rows_read);
        return 1;
    }
    std::printf("masked_argmax: OK (rows=%d, token=%d)\n", mp.rows_read, mp.token);
    return 0;
}
