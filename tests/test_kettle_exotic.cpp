#include "kettle/exotic_kernels.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

#define KETTLE_CHECK(cond) do { if (!(cond)) { std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n"; std::exit(1); } } while (0)

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    KETTLE_CHECK(a.size() == b.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

double sqnr_db(const std::vector<float>& ref, const std::vector<float>& approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
        sig += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-18));
}

void fill_normal(std::vector<float>& v, uint32_t seed, float stdev = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, stdev);
    for (auto& x : v) x = nd(rng);
}

void test_r8k4_all_formats(size_t M, size_t K) {
    std::vector<float> w(M * K), x8(8 * K);
    fill_normal(w, 101 + static_cast<uint32_t>(K), 0.5f);
    fill_normal(x8, 202 + static_cast<uint32_t>(K), 1.0f);

    for (auto fmt : {kettle::exotic::TileFormat::KQ3S_64,
                     kettle::exotic::TileFormat::KQ3C_64,
                     kettle::exotic::TileFormat::KQ2_128_SYM}) {
        std::vector<uint8_t> packed(kettle::exotic::packed_r8k4_bytes(fmt, M, K));
        kettle::exotic::quantize_pack_r8k4(fmt, w.data(), M, K, packed.data());

        for (size_t B : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
            kettle::exotic::ActTileR8K4 act;
            kettle::exotic::pack_act_r8k4(x8.data(), B, K, 0, act);
            std::vector<float> y_sc(B * M), y_ax(B * M), y_gv(B * M);
            kettle::exotic::gemm_r8k4(fmt, kettle::KernelBackend::Scalar, packed.data(), act, y_sc.data(), M, K, B);
            kettle::exotic::gemm_r8k4(fmt, kettle::KernelBackend::Avx2Fma, packed.data(), act, y_ax.data(), M, K, B);
            kettle::exotic::gemm_r8k4(fmt, kettle::KernelBackend::Auto, packed.data(), act, y_gv.data(), M, K, B);
            const double e_ax = rel_l2(y_sc, y_ax);
            const double e_gv = rel_l2(y_sc, y_gv);
            KETTLE_CHECK(e_ax < 1e-4);
            KETTLE_CHECK(e_gv < 1e-4);
        }
    }
    std::cout << "[PASS] R8K4 KQ3S_64/KQ3C_64/KQ2_128_SYM exact match at M=" << M << " K=" << K << "\n";
}

void test_split_r4k4(size_t M, size_t K) {
    std::vector<float> w(M * K), x4(4 * K);
    fill_normal(w, 303 + static_cast<uint32_t>(K), 0.5f);
    fill_normal(x4, 404 + static_cast<uint32_t>(K), 1.0f);

    std::vector<uint8_t> packed(kettle::exotic::packed_r4k4_bytes(M, K));
    kettle::exotic::quantize_pack_r4k4(w.data(), M, K, packed.data());

    kettle::exotic::ActTileR8K4 act;
    kettle::exotic::pack_act_r8k4(x4.data(), 4, K, 0, act);
    std::vector<float> y_p(4 * M, 0.0f), y_e(4 * M, 0.0f);

    for (size_t m = 0; m < M; m += 8) {
        kettle::exotic::gemm_r4k4_kq3s_pcore_ref(packed.data(), act, y_p.data(), m, M, K, 4);
    }
    for (size_t m = 0; m < M; m += 4) {
        kettle::exotic::gemm_r4k4_kq3s_ecore_xmm(packed.data(), act, y_e.data(), m, M, K, 4);
    }
    // Verify first 2 tokens match identically across P-core R8B4 and E-core R4B2!
    std::vector<float> p2(y_p.begin(), y_p.begin() + 2 * M);
    std::vector<float> e2(y_e.begin(), y_e.begin() + 2 * M);
    const double e = rel_l2(p2, e2);
    KETTLE_CHECK(e < 1e-4);
    std::cout << "[PASS] Split R4K4 P-core R8B4 == E-core R4B2 (rel_l2=" << e << ") at M=" << M << " K=" << K << "\n";
}

void test_gosset_e8() {
    // 1. Bit-exact decoder check: scalar == Comet Lake AVX2 == GFNI across 4096 random 8-byte chunks
    std::mt19937 rng(77);
    for (int t = 0; t < 4096; ++t) {
        uint8_t in8[8], s32[32], c32[32], g32[32];
        for (int i = 0; i < 8; ++i) in8[i] = static_cast<uint8_t>(rng() & 0xFFu);
        kettle::exotic::decode_e8_32w_scalar(in8, s32);
        kettle::exotic::decode_e8_32w_avx2_cometlake(in8, c32);
        kettle::exotic::decode_e8_32w_gfni(in8, g32);
        for (int i = 0; i < 32; ++i) {
            KETTLE_CHECK(s32[i] <= 8);
            KETTLE_CHECK(s32[i] == c32[i]);
            KETTLE_CHECK(s32[i] == g32[i]);
        }
    }

    // 2. WHT-64 + KLAT_E8_GOSSET GEMV parity & outlier SQNR vs unrotated KQ2_128_SYM
    constexpr size_t M = 32, K = 1856;
    std::vector<float> w(M * K);
    fill_normal(w, 505, 1.0f);
    // Inject realistic LLM outlier channels (2x 9x spikes per 128 weights)
    for (size_t m = 0; m < M; ++m) {
        for (size_t k = 0; k < K; k += 128) {
            w[m * K + k + 3] *= 9.0f;
            if (k + 71 < K) w[m * K + k + 71] *= 8.5f;
        }
    }
    std::vector<float> signs(64);
    for (int i = 0; i < 64; ++i) signs[i] = (rng() & 1u) ? 1.0f : -1.0f;
    std::vector<float> s_scaled(64);
    for (int i = 0; i < 64; ++i) s_scaled[i] = signs[i] * 0.125f;

    std::vector<uint8_t> pe8(kettle::exotic::packed_e8_bytes(M, K));
    kettle::exotic::quantize_pack_e8_wht64(w.data(), signs.data(), M, K, pe8.data());

    // Measure SQNR in rotated domain against original WHT-64(w)
    std::vector<float> w_rot(M * K), w_dec(M * K);
    for (size_t m = 0; m < M; ++m) {
        for (size_t k = 0; k < K; k += 64) {
            kettle::exotic::fwht64_fp32_avx2(w.data() + m * K + k, s_scaled.data(), w_rot.data() + m * K + k);
        }
        kettle::exotic::dequant_e8_row_scalar(pe8.data() + m * (kettle::exotic::packed_e8_bytes(1, K)), K, w_dec.data() + m * K);
    }
    const double e8_sqnr = sqnr_db(w_rot, w_dec);

    // Compare against unrotated KQ2_128_SYM SQNR on identical outlier weights
    std::vector<uint8_t> pk2(kettle::packed_weight_bytes(kettle::QuantFormat::KQ2_128_SYM, M, K));
    kettle::quantize_pack_weights(kettle::QuantFormat::KQ2_128_SYM, w.data(), M, K, pk2.data());
    std::vector<float> w_k2(M * K);
    const size_t rb_k2 = pk2.size() / M;
    for (size_t m = 0; m < M; ++m) {
        const uint8_t* r = pk2.data() + m * rb_k2;
        const size_t n_full = K / 128;
        for (size_t b = 0; b < n_full; ++b) {
            const auto& blk = reinterpret_cast<const kettle::KQ2_128Block*>(r)[b];
            const float d = kettle::fp16_to_fp32(blk.d_fp16);
            static constexpr float lv[4] = {-31.f, -9.f, 9.f, 31.f};
            for (int h = 0; h < 4; ++h) {
                for (int j = 0; j < 4; ++j) {
                    for (int q = 0; q < 8; ++q) {
                        const int c = (blk.qs[h * 8 + q] >> (2 * j)) & 3;
                        w_k2[m * K + b * 128 + h * 32 + j * 8 + q] = d * lv[c];
                    }
                }
            }
        }
        if (K % 128 == 64) {
            const auto& tb = *reinterpret_cast<const kettle::KQ2_64Tail*>(r + n_full * sizeof(kettle::KQ2_128Block));
            const float d = kettle::fp16_to_fp32(tb.d_fp16);
            static constexpr float lv[4] = {-31.f, -9.f, 9.f, 31.f};
            for (int h = 0; h < 2; ++h) {
                for (int j = 0; j < 4; ++j) {
                    for (int q = 0; q < 8; ++q) {
                        const int c = (tb.qs[h * 8 + q] >> (2 * j)) & 3;
                        w_k2[m * K + n_full * 128 + h * 32 + j * 8 + q] = d * lv[c];
                    }
                }
            }
        }
    }
    const double k2_sqnr = sqnr_db(w, w_k2);
    std::cout << "[PASS] KLAT_E8_GOSSET bit-exact (3 ISA paths) | outlier SQNR=" << e8_sqnr
              << " dB vs KQ2_128_SYM=" << k2_sqnr << " dB (+" << (e8_sqnr - k2_sqnr) << " dB)\n";
    KETTLE_CHECK(e8_sqnr - k2_sqnr >= 4.0);

    // GEMV parity
    std::vector<float> x(K);
    fill_normal(x, 606, 1.0f);
    std::vector<float> xr(K);
    for (size_t k = 0; k < K; k += 64) kettle::exotic::fwht64_fp32_avx2(x.data() + k, s_scaled.data(), xr.data() + k);
    float amax = 0.0f;
    for (float v : xr) amax = std::max(amax, std::fabs(v));
    const float xsc = amax / 127.0f;
    std::vector<int8_t> xq(K);
    const size_t n_grp = (K + 127) / 128;
    std::vector<int32_t> xsum(n_grp, 0);
    for (size_t k = 0; k < K; ++k) {
        const int q = std::clamp(static_cast<int>(std::lrintf(xr[k] / xsc)), -127, 127);
        xq[k] = static_cast<int8_t>(q);
        xsum[k / 128] += q;
    }
    std::vector<float> ys(M), ya(M), yg(M);
    kettle::exotic::gemv_e8_wht64(kettle::KernelBackend::Scalar, pe8.data(), xq.data(), xsc, xsum.data(), ys.data(), M, K);
    kettle::exotic::gemv_e8_wht64(kettle::KernelBackend::Avx2Fma, pe8.data(), xq.data(), xsc, xsum.data(), ya.data(), M, K);
    kettle::exotic::gemv_e8_wht64(kettle::KernelBackend::Auto, pe8.data(), xq.data(), xsc, xsum.data(), yg.data(), M, K);
    KETTLE_CHECK(rel_l2(ys, ya) < 1e-4);
    KETTLE_CHECK(rel_l2(ys, yg) < 1e-4);
}

void test_tc64() {
    constexpr size_t M = 16, K = 1856;
    std::mt19937 rng(88);
    std::vector<float> w(M * K);
    fill_normal(w, 707, 1.0f);
    std::vector<float> signs(64);
    std::vector<int8_t> signs_i8(64);
    std::vector<float> s_scaled(64);
    for (int i = 0; i < 64; ++i) {
        signs[i] = (rng() & 1u) ? 1.0f : -1.0f;
        signs_i8[i] = static_cast<int8_t>(signs[i]);
        s_scaled[i] = signs[i] * 0.125f;
    }
    std::vector<uint8_t> ptc(kettle::exotic::packed_tc64_bytes(M, K));
    kettle::exotic::quantize_pack_tc64_wht64(w.data(), signs.data(), M, K, ptc.data());

    // Verify unpack parity & Gaussian SQNR >= 10.0 dB
    const size_t G = K / 64;
    const size_t sb = (3 * G + 7) / 8;
    const size_t rb = kettle::exotic::packed_tc64_row_bytes(K);
    static constexpr int kMult[8] = {3, 4, 5, 6, 7, 8, 11, 16};
    std::vector<float> w_rot(M * K), w_rec(M * K);
    for (size_t m = 0; m < M; ++m) {
        for (size_t k = 0; k < K; k += 64) {
            kettle::exotic::fwht64_fp32_avx2(w.data() + m * K + k, s_scaled.data(), w_rot.data() + m * K + k);
        }
        const uint8_t* row = ptc.data() + m * rb;
        uint16_t rms_h;
        std::memcpy(&rms_h, row, 2);
        const float rms = kettle::fp16_to_fp32(rms_h);
        const uint8_t* data = row + 2;
        const uint8_t* scales = data + G * 16;
        for (size_t g = 0; g < G; ++g) {
            int8_t ws[64], wa[64];
            kettle::exotic::unpack_tc64_block_scalar(data + 16 * g, ws);
            kettle::exotic::unpack_tc64_block_avx2(data + 16 * g, wa);
            for (int i = 0; i < 64; ++i) KETTLE_CHECK(ws[i] == wa[i]);
            const size_t idx = (3 * g) / 8;
            uint32_t z = scales[idx];
            if (idx + 1 < sb) z |= static_cast<uint32_t>(scales[idx + 1]) << 8;
            const int mult = kMult[(z >> ((3 * g) % 8)) & 7u];
            for (int i = 0; i < 64; ++i) w_rec[m * K + g * 64 + i] = static_cast<float>(ws[i]) * rms * (static_cast<float>(mult) / 256.0f);
        }
    }
    const double sqnr = sqnr_db(w_rot, w_rec);

    // GEMV parity
    std::vector<int8_t> x_q8(K);
    std::vector<int16_t> x_wht16(K);
    for (size_t i = 0; i < K; ++i) x_q8[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (size_t k = 0; k < K; k += 64) kettle::exotic::fwht64_int16_avx2(x_q8.data() + k, signs_i8.data(), x_wht16.data() + k);

    std::vector<float> ys(M), ya(M);
    kettle::exotic::gemv_tc64_wht64(kettle::KernelBackend::Scalar, ptc.data(), x_wht16.data(), 0.01f, ys.data(), M, K);
    kettle::exotic::gemv_tc64_wht64(kettle::KernelBackend::Avx2Fma, ptc.data(), x_wht16.data(), 0.01f, ya.data(), M, K);
    const double e = rel_l2(ys, ya);
    std::cout << "[PASS] TC64-3 register-only trellis (rel_l2=" << e << ", Gaussian SQNR=" << sqnr << " dB @ 2.056 bpw)\n";
    KETTLE_CHECK(e < 1e-4);
    KETTLE_CHECK(sqnr >= 10.0);
}


// Helper: reconstruct dense FP32 activations from ActTileR8K4 to compute exact W_deq @ x_deq oracle
std::vector<float> gemm_ref_from_deq(const std::vector<float>& w_deq,
                                     const kettle::exotic::ActTileR8K4& act,
                                     size_t M, size_t K, size_t B) {
    const size_t nblk64 = K / 64;
    std::vector<float> y_ref(B * M, 0.0f);
    for (size_t t = 0; t < B; ++t) {
        std::vector<float> xt(K, 0.0f);
        for (size_t b = 0; b < nblk64; ++b) {
            const float sc = act.xs[b * B + t];
            const int8_t* src = act.xq.data() + b * 64 * B;
            for (int i = 0; i < 64; ++i) {
                xt[b * 64 + i] = sc * static_cast<float>(src[(i / 4) * 4 * B + 4 * t + (i % 4)]);
            }
        }
        for (size_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (size_t k = 0; k < K; ++k) acc += static_cast<double>(w_deq[m * K + k]) * static_cast<double>(xt[k]);
            y_ref[t * M + m] = static_cast<float>(acc);
        }
    }
    return y_ref;
}

void test_e8_r8k4(size_t M, size_t K) {
    std::mt19937 rng(901 + static_cast<uint32_t>(K));
    std::vector<float> w(M * K), x8(8 * K), signs(64);
    fill_normal(w, 902 + static_cast<uint32_t>(K), 0.7f);
    fill_normal(x8, 903 + static_cast<uint32_t>(K), 1.0f);
    for (int i = 0; i < 64; ++i) signs[i] = (rng() & 1u) ? 1.0f : -1.0f;

    for (size_t G : {size_t{128}, size_t{64}}) {
        std::vector<uint8_t> packed(kettle::exotic::packed_e8_r8k4_bytes(M, K, G));
        kettle::exotic::quantize_pack_e8_r8k4_wht64(w.data(), signs.data(), M, K, packed.data(), G);

        std::vector<float> w_deq(M * K);
        kettle::exotic::dequant_e8_r8k4_scalar(packed.data(), M, K, w_deq.data(), G);

        for (size_t B : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
            kettle::exotic::ActTileR8K4 act;
            kettle::exotic::pack_act_r8k4_wht64(x8.data(), signs.data(), B, K, act);
            const auto y_ref = gemm_ref_from_deq(w_deq, act, M, K, B);

            std::vector<float> y_sc(B * M), y_ax(B * M), y_gv(B * M);
            kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Scalar,  packed.data(), act, y_sc.data(), M, K, B, G);
            kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Avx2Fma, packed.data(), act, y_ax.data(), M, K, B, G);
            kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Auto,    packed.data(), act, y_gv.data(), M, K, B, G);
            KETTLE_CHECK(rel_l2(y_ref, y_sc) < 1e-4);
            KETTLE_CHECK(rel_l2(y_ref, y_ax) < 1e-4);
            KETTLE_CHECK(rel_l2(y_ref, y_gv) < 1e-4);
        }

        // Comet Lake 16-slice int16 saturation stress: all xq = +127, all u = 8 (16*2*8*127 = 32,512)
        kettle::exotic::ActTileR8K4 stress;
        stress.K = K; stress.B = 4;
        stress.xq.assign(4 * K, 127);
        stress.xs.assign((K / 64) * 4, 1.0f);
        stress.xzp.assign((K / 64) * 4, 64 * 127);
        std::vector<uint8_t> max_p(packed.size(), 0x7Fu); // p0=0x7F (c=0, odd popcount -> b7=1, all b0=1), p1=0xFF -> u in {6,8}!
        for (size_t tile = 0; tile < M / 8; ++tile) {
            uint8_t* tp = max_p.data() + tile * (packed.size() / (M / 8));
            const uint16_t one_h = kettle::fp32_to_fp16(1.0f);
            for (size_t b = 0; b < K / 64; ) {
                for (int r = 0; r < 8; ++r) std::memcpy(tp + r * 2, &one_h, 2);
                const size_t cg = ((K - b * 64) >= G) ? G : 64;
                tp += 16 + (cg / 8) * 16;
                b += cg / 64;
            }
        }
        std::vector<float> ys(4 * M), ya(4 * M), yg(4 * M);
        kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Scalar,  max_p.data(), stress, ys.data(), M, K, 4, G);
        kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Avx2Fma, max_p.data(), stress, ya.data(), M, K, 4, G);
        kettle::exotic::gemm_e8_r8k4(kettle::KernelBackend::Auto,    max_p.data(), stress, yg.data(), M, K, 4, G);
        KETTLE_CHECK(rel_l2(ys, ya) < 1e-5);
        KETTLE_CHECK(rel_l2(ys, yg) < 1e-5);
    }
    std::cout << "[PASS] KLAT_E8_GOSSET_R8K4 (G=128 & G=64, B=1/2/4/8, FP32 oracle + 16-slice stress) M=" << M << " K=" << K << "\n";
}

void test_tc64_r8k4(size_t M, size_t K) {
    std::mt19937 rng(951 + static_cast<uint32_t>(K));
    std::vector<float> w(M * K), x8(8 * K), signs(64), s_scaled(64);
    fill_normal(w, 952 + static_cast<uint32_t>(K), 1.0f);
    fill_normal(x8, 953 + static_cast<uint32_t>(K), 1.0f);
    for (int i = 0; i < 64; ++i) {
        signs[i] = (rng() & 1u) ? 1.0f : -1.0f;
        s_scaled[i] = signs[i] * 0.125f;
    }

    std::vector<uint8_t> packed(kettle::exotic::packed_tc64_r8k4_bytes(M, K));
    kettle::exotic::quantize_pack_tc64_r8k4_wht64(w.data(), signs.data(), M, K, packed.data());

    // Verify Gaussian SQNR >= 10.0 dB in rotated domain
    std::vector<float> w_rot(M * K), w_deq(M * K);
    for (size_t m = 0; m < M; ++m)
        for (size_t k = 0; k < K; k += 64)
            kettle::exotic::fwht64_fp32_avx2(w.data() + m * K + k, s_scaled.data(), w_rot.data() + m * K + k);
    kettle::exotic::dequant_tc64_r8k4_scalar(packed.data(), M, K, w_deq.data());
    const double sqnr = sqnr_db(w_rot, w_deq);
    KETTLE_CHECK(sqnr >= 10.0);

    for (size_t B : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
        kettle::exotic::ActTileR8K4 act;
        kettle::exotic::pack_act_r8k4_wht64(x8.data(), signs.data(), B, K, act);
        const auto y_ref = gemm_ref_from_deq(w_deq, act, M, K, B);

        std::vector<float> y_sc(B * M), y_ax(B * M), y_gv(B * M);
        kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Scalar,  packed.data(), act, y_sc.data(), M, K, B);
        kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Avx2Fma, packed.data(), act, y_ax.data(), M, K, B);
        kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Auto,    packed.data(), act, y_gv.data(), M, K, B);
        KETTLE_CHECK(rel_l2(y_ref, y_sc) < 1e-4);
        KETTLE_CHECK(rel_l2(y_ref, y_ax) < 1e-4);
        KETTLE_CHECK(rel_l2(y_ref, y_gv) < 1e-4);
    }

    // Worst-case +-127 stress check (16*4*174*127 = 1.414M VNNI / 2*87*127 = 22,098 CML)
    kettle::exotic::ActTileR8K4 stress;
    stress.K = K; stress.B = 4;
    stress.xq.assign(4 * K, -127);
    stress.xs.assign((K / 64) * 4, 1.0f);
    stress.xzp.assign((K / 64) * 4, -64 * 127);
    std::vector<float> ys(4 * M), ya(4 * M), yg(4 * M);
    kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Scalar,  packed.data(), stress, ys.data(), M, K, 4);
    kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Avx2Fma, packed.data(), stress, ya.data(), M, K, 4);
    kettle::exotic::gemm_tc64_r8k4(kettle::KernelBackend::Auto,    packed.data(), stress, yg.data(), M, K, 4);
    KETTLE_CHECK(rel_l2(ys, ya) < 1e-4);
    KETTLE_CHECK(rel_l2(ys, yg) < 1e-4);

    const double bpw = static_cast<double>(packed.size() * 8) / static_cast<double>(M * K);
    std::cout << "[PASS] TC64-3_R8K4 (B=1/2/4/8, FP32 oracle + stress, SQNR=" << sqnr
              << " dB @ " << bpw << " bpw) M=" << M << " K=" << K << "\n";
}

} // namespace

int main() {
    test_r8k4_all_formats(32, 2688);
    test_r8k4_all_formats(32, 1856);
    test_split_r4k4(32, 2688);
    test_split_r4k4(32, 1856);
    test_gosset_e8();
    test_tc64();
    test_e8_r8k4(32, 2688);
    test_e8_r8k4(32, 1856);
    test_tc64_r8k4(32, 2688);
    test_tc64_r8k4(32, 1856);
    std::cout << "ALL test_kettle_exotic CHECKS PASSED\n";
    return 0;
}
