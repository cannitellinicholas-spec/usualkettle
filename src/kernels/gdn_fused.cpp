// UK-121: fused GDN front-end in the required order
//   conv1d -> SiLU -> Q/K L2-norm -> gated-delta step -> gated RMSNorm
// Standalone reference used by tests/test_kettle_gdn.cpp. The production graph
// still emits separate nodes; this file is the fused kernel, not a live hook.

#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <vector>

namespace kettle::gdn {

static float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static void l2_norm(float * x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const float inv = 1.0f / std::sqrt(float(ss) + eps);
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

// Depthwise conv1d, kernel width K, one channel.
static void conv1d_channel(const float * hist, int hist_n, const float * ker, int k, float x_t, float & y) {
    y = ker[k - 1] * x_t;
    for (int i = 1; i < k; ++i) {
        const int idx = hist_n - i;
        const float v = (idx >= 0) ? hist[idx] : 0.0f;
        y += ker[k - 1 - i] * v;
    }
}

void fused_step(
        const float * q_in, const float * k_in, const float * v_in,
        const float * conv_w, int conv_k,
        float * conv_hist_q, float * conv_hist_k, float * conv_hist_v,
        int head_k, int head_v,
        float * state, // [head_v, head_k]
        float gate, float beta,
        const float * z, const float * rms_w, float rms_eps,
        float * out) {
    if (conv_k <= 0 || head_k <= 0 || head_v <= 0 || !(rms_eps > 0)) throw std::invalid_argument("invalid GDN dimensions or epsilon");
    std::vector<float> q(head_k), k(head_k), v(head_v);
    for (int i = 0; i < head_k; ++i) {
        float cq = 0.f, ck = 0.f;
        conv1d_channel(conv_hist_q + i * conv_k, conv_k, conv_w, conv_k, q_in[i], cq);
        conv1d_channel(conv_hist_k + i * conv_k, conv_k, conv_w, conv_k, k_in[i], ck);
        q[i] = silu(cq);
        k[i] = silu(ck);
        // shift history
        for (int t = 0; t < conv_k - 1; ++t) {
            conv_hist_q[i * conv_k + t] = conv_hist_q[i * conv_k + t + 1];
            conv_hist_k[i * conv_k + t] = conv_hist_k[i * conv_k + t + 1];
        }
        conv_hist_q[i * conv_k + conv_k - 1] = q_in[i];
        conv_hist_k[i * conv_k + conv_k - 1] = k_in[i];
    }
    for (int i = 0; i < head_v; ++i) {
        float cv = 0.f;
        conv1d_channel(conv_hist_v + i * conv_k, conv_k, conv_w, conv_k, v_in[i], cv);
        v[i] = silu(cv);
        for (int t = 0; t < conv_k - 1; ++t) {
            conv_hist_v[i * conv_k + t] = conv_hist_v[i * conv_k + t + 1];
        }
        conv_hist_v[i * conv_k + conv_k - 1] = v_in[i];
    }

    l2_norm(q.data(), head_k, 1e-6f);
    l2_norm(k.data(), head_k, 1e-6f);

    // Scalar decay is supplied already exponentiated. Correct the residual before updating each row.
    std::vector<float> o(head_v, 0.f);
    for (int r = 0; r < head_v; ++r) {
        float prediction = 0.f;
        for (int c = 0; c < head_k; ++c) prediction += state[r * head_k + c] * k[c];
        const float delta = (v[r] - gate * prediction) * beta;
        float acc = 0.f;
        for (int c = 0; c < head_k; ++c) {
            float s = state[r * head_k + c];
            s = gate * s + delta * k[c];
            state[r * head_k + c] = s;
            acc += s * q[c];
        }
        o[r] = acc;
    }

    // gated RMSNorm: rms(o) * rms_w * silu(z)
    double ss = 0.0;
    for (int i = 0; i < head_v; ++i) {
        ss += double(o[i]) * double(o[i]);
    }
    const float inv = 1.0f / std::sqrt(float(ss / head_v) + rms_eps);
    for (int i = 0; i < head_v; ++i) {
        out[i] = o[i] * inv * rms_w[i] * silu(z[i]);
    }
}

} // namespace kettle::gdn
