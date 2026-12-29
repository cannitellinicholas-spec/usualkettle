#include "../src/kernels/gdn_fused.cpp"

#include <cmath>
#include <cstdio>
#include <vector>

static float silu(float x) { return x / (1.0f + std::exp(-x)); }

int main() {
    const int hk = 4, hv = 4, ck = 2;
    std::vector<float> q_in = {0.2f, -0.1f, 0.4f, 0.0f};
    std::vector<float> k_in = {0.1f, 0.3f, -0.2f, 0.5f};
    std::vector<float> v_in = {0.7f, -0.4f, 0.2f, 0.1f};
    std::vector<float> conv_w = {0.25f, 0.75f};
    std::vector<float> hq(hk * ck, 0.f), hkhist(hk * ck, 0.f), hvhist(hv * ck, 0.f);
    std::vector<float> state(hv * hk, 0.f);
    std::vector<float> z = {0.5f, -0.3f, 0.2f, 0.8f};
    std::vector<float> rms_w = {1.f, 1.f, 1.f, 1.f};
    std::vector<float> out(hv, 0.f);

    std::vector<float> hq2 = hq, hk2 = hkhist, hv2 = hvhist;
    std::vector<float> state2 = state;
    for (int step = 0; step < 8; ++step) {
    kettle::gdn::fused_step(
        q_in.data(), k_in.data(), v_in.data(), conv_w.data(), ck,
        hq.data(), hkhist.data(), hvhist.data(), hk, hv,
        state.data(), 0.9f, 0.4f, z.data(), rms_w.data(), 1e-5f, out.data());

    // Unfused reference with the same order.
    auto conv = [&](std::vector<float> & hist, const std::vector<float> & in) {
        std::vector<float> y(in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            y[i] = conv_w[1] * in[i] + conv_w[0] * hist[i * ck + 1];
            hist[i * ck + 0] = hist[i * ck + 1];
            hist[i * ck + 1] = in[i];
            y[i] = silu(y[i]);
        }
        return y;
    };

    auto q = conv(hq2, q_in);
    auto k = conv(hk2, k_in);
    auto v = conv(hv2, v_in);
    auto l2 = [](std::vector<float> & x) {
        double ss = 0;
        for (float a : x) ss += double(a) * a;
        float inv = 1.f / std::sqrt(float(ss) + 1e-6f);
        for (float & a : x) a *= inv;
    };
    l2(q);
    l2(k);
    std::vector<float> o(hv, 0.f);
    for (int r = 0; r < hv; ++r) {
        double predicted = 0;
        for (int c = 0; c < hk; ++c)
            predicted += .9 * state2[r * hk + c] * k[c];
        float acc = 0;
        for (int c = 0; c < hk; ++c) {
            float s = 0.9f * state2[r * hk + c] + 0.4f * (v[r] - predicted) * k[c];
            state2[r * hk + c] = s;
            acc += s * q[c];
        }
        o[r] = acc;
    }
    double ss = 0;
    for (float a : o) ss += double(a) * a;
    float inv = 1.f / std::sqrt(float(ss / hv) + 1e-5f);
    double err = 0;
    for (int i = 0; i < hv; ++i) {
        float ref = o[i] * inv * rms_w[i] * silu(z[i]);
        err += std::fabs(ref - out[i]);
        if (std::fabs(state[i] - state2[i]) > 1e-5f) {
            std::fprintf(stderr, "state mismatch\n");
            return 1;
        }
    }
    if (err > 1e-5) {
        std::fprintf(stderr, "fused vs unfused L1 %g\n", err);
        return 1;
    }

    for (int j = 0; j < hk * hv; ++j) {
        if (!std::isfinite(state[j]) || std::fabs(state[j] - state2[j]) > 1e-5f) return 2;
    }
    if (!std::isfinite(err)) return 3;
    k_in[step % hk] -= .09f;
    v_in[step % hv] += .12f;
    }
    std::puts("UK-121 recurrent GDN, eight reference steps passed");
}
