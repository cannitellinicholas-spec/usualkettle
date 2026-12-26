#include "kettle/kv_flash_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#define KETTLE_CHECK(cond) do { if (!(cond)) { std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n"; std::exit(1); } } while (0)

namespace {

void pack_kq3_64_token(const float* src, size_t d, uint8_t* dst) {
    const size_t nblk = d / 64;
    for (size_t b = 0; b < nblk; ++b) {
        auto& blk = reinterpret_cast<kettle::KQ3_64Block*>(dst)[b];
        float mn = src[b * 64], mx = src[b * 64];
        for (int i = 1; i < 64; ++i) {
            mn = std::min(mn, src[b * 64 + i]);
            mx = std::max(mx, src[b * 64 + i]);
        }
        const float scale = (mx - mn) / 7.0f;
        blk.d_fp16 = kettle::fp32_to_fp16(scale);
        blk.m_fp16 = kettle::fp32_to_fp16(mn);
        const float d_dec = kettle::fp16_to_fp32(blk.d_fp16);
        const float m_dec = kettle::fp16_to_fp32(blk.m_fp16);
        const float inv = (d_dec > 0.0f) ? (1.0f / d_dec) : 0.0f;
        std::memset(blk.lo2, 0, sizeof(blk.lo2));
        std::memset(blk.hi1, 0, sizeof(blk.hi1));
        for (int h = 0; h < 2; ++h) {
            for (int i = 0; i < 32; ++i) {
                const int q = std::clamp(static_cast<int>(std::lrintf((src[b * 64 + h * 32 + i] - m_dec) * inv)), 0, 7);
                const int j = i / 8, r = i % 8;
                blk.lo2[h * 8 + r] |= static_cast<uint8_t>((q & 3) << (2 * j));
                if (q & 4) blk.hi1[h * 4 + j] |= static_cast<uint8_t>(1u << r);
            }
        }
    }
}

void dequant_kq3_64_token(const uint8_t* src, size_t d, float* dst) {
    const size_t nblk = d / 64;
    for (size_t b = 0; b < nblk; ++b) {
        const auto& blk = reinterpret_cast<const kettle::KQ3_64Block*>(src)[b];
        const float sc = kettle::fp16_to_fp32(blk.d_fp16);
        const float mn = kettle::fp16_to_fp32(blk.m_fp16);
        for (int h = 0; h < 2; ++h) {
            for (int j = 0; j < 4; ++j) {
                for (int r = 0; r < 8; ++r) {
                    const int lo = (blk.lo2[h * 8 + r] >> (2 * j)) & 3;
                    const int hi = (blk.hi1[h * 4 + j] >> r) & 1;
                    dst[b * 64 + h * 32 + j * 8 + r] = sc * static_cast<float>(lo | (hi << 2)) + mn;
                }
            }
        }
    }
}

void pack_klat_e8_128_token(const float* src, size_t d, uint8_t* dst) {
    const size_t nblk = d / 128;
    for (size_t b = 0; b < nblk; ++b) {
        auto& blk = reinterpret_cast<kettle::KLAT_E8_128Block*>(dst)[b];
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(src[b * 128 + i]));
        const float sc = amax / 7.0f;
        blk.d_fp16 = kettle::fp32_to_fp16(sc);
        const float d_dec = kettle::fp16_to_fp32(blk.d_fp16);
        const float inv = (d_dec > 0.0f) ? (1.0f / d_dec) : 0.0f;
        for (int g = 0; g < 16; ++g) {
                        uint16_t best_w = 0;
            float best_err = std::numeric_limits<float>::max();
            for (int c = 0; c < 2; ++c) {
                const int off = -7 + 2 * c;
                int k[8]{}, alt[8]{};
                float pen[8]{};
                int par = 0;
                float err = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float t = src[b * 128 + g * 8 + i] * inv;
                    const float kf = (t - static_cast<float>(off)) * 0.25f;
                    const int kb = std::clamp(static_cast<int>(std::lrintf(kf)), 0, 3);
                    const int ka = (kb == 0) ? 1 : (kb == 3) ? 2 : ((kf >= static_cast<float>(kb)) ? kb + 1 : kb - 1);
                    const float eb = std::pow(t - static_cast<float>(4 * kb + off), 2.0f);
                    const float ea = std::pow(t - static_cast<float>(4 * ka + off), 2.0f);
                    k[i] = kb; alt[i] = ka; pen[i] = ea - eb; err += eb;
                    par ^= (kb & 1);
                }
                if (par) {
                    int jm = 0;
                    for (int i = 1; i < 8; ++i) if (pen[i] < pen[jm]) jm = i;
                    k[jm] = alt[jm];
                    err += pen[jm];
                }
                if (err < best_err) {
                    best_err = err;
                                        uint16_t w = static_cast<uint16_t>(c << 15);
                    for (int i = 0; i < 7; ++i) w |= static_cast<uint16_t>(k[i] << (2 * i));
                    w |= static_cast<uint16_t>(((k[7] >> 1) & 1) << 14);
                    best_w = w;
                }
            }
            blk.codes[g] = best_w;
        }
    }
}

void test_fast_exp2() {
    double max_rel = 0.0;
    for (int i = -12500; i <= 0; ++i) {
        const float x = static_cast<float>(i) * 0.01f;
        const float ref = std::exp2(x);
        const float got = kettle::fast_exp2_scalar(x);
        const double rel = std::fabs(static_cast<double>(got - ref)) / std::max<double>(ref, 1e-38);
        max_rel = std::max(max_rel, rel);
    }
    KETTLE_CHECK(max_rel < 5e-7);
    KETTLE_CHECK(kettle::fast_exp2_scalar(-130.0f) == 0.0f);
    std::cout << "[PASS] fast_exp2 minimax max_rel_err=" << max_rel << "\n";
}

void test_splitkv_paged_attn() {
#if defined(__x86_64__) || defined(_M_X64)
    if (kettle::resolve_kernel_backend(kettle::KernelBackend::Auto) == kettle::KernelBackend::Scalar) {
        std::cout << "[SKIP] AVX2 unavailable for KV FlashAttn SIMD check\n";
        return;
    }
    constexpr uint32_t d = 128, n_pages = 4, n_hot = 1, G = 4;
    const size_t n_tok = n_pages * kettle::kKvPageTokens;
    const size_t k_stride = (d / 64) * sizeof(kettle::KQ3_64Block);
    const size_t v_stride = (d / 128) * sizeof(kettle::KLAT_E8_128Block);

    std::mt19937 rng(909);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> k_fp(n_tok * d), v_fp(n_tok * d), q_fp(G * d);
    for (auto& x : k_fp) x = nd(rng);
    for (auto& x : v_fp) x = nd(rng);
    for (auto& x : q_fp) x = nd(rng);

    std::vector<uint8_t> k_arena(n_tok * k_stride), v_arena(n_tok * v_stride);
    std::vector<float> k_deq(n_tok * d), v_deq(n_tok * d);
    for (size_t t = 0; t < n_tok; ++t) {
        pack_kq3_64_token(k_fp.data() + t * d, d, k_arena.data() + t * k_stride);
        dequant_kq3_64_token(k_arena.data() + t * k_stride, d, k_deq.data() + t * d);
        pack_klat_e8_128_token(v_fp.data() + t * d, d, v_arena.data() + t * v_stride);
        for (uint32_t off = 0; off < d; off += 128) {
            kettle::dequant_klat_e8_128_f32(
                reinterpret_cast<const kettle::KLAT_E8_128Block*>(v_arena.data() + t * v_stride)[off / 128],
                v_deq.data() + t * d + off);
        }
    }

    std::vector<kettle::KvPageMeta> meta(n_pages);
    for (uint32_t p = 0; p < n_pages; ++p) {
        meta[p] = {0.0f, 0, kettle::kKvPageTokens,
                   (p < n_hot) ? kettle::KvPageTier::HotSink : kettle::KvPageTier::ColdDram, 0};
    }

    // Quantize Q (scale embeds log2(e)/sqrt(d))
    const float inv_s = 1.4426950408889634f / std::sqrt(static_cast<float>(d));
    std::vector<kettle::KvActQ8Block64> q_blk(G * (d / 64));
    std::vector<float> q_deq(G * d);
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t b = 0; b < d / 64; ++b) {
            auto& qb = q_blk[g * (d / 64) + b];
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(q_fp[g * d + b * 64 + i]));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            qb.scale = sc * inv_s;
            qb.sum_q = 0; qb.sum_q_lo = 0; qb.sum_q_hi = 0;
            for (int i = 0; i < 64; ++i) {
                const int q = (sc > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(q_fp[g * d + b * 64 + i] / sc)), -127, 127) : 0;
                qb.qs[i] = static_cast<int8_t>(q);
                qb.sum_q += q;
                if (i < 32) qb.sum_q_lo += q; else qb.sum_q_hi += q;
                q_deq[g * d + b * 64 + i] = static_cast<float>(q) * qb.scale;
            }
        }
    }

    // Reference exact softmax over dequantized K/V & Q
    std::vector<float> ref_out(G * d, 0.0f);
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<float> sc(n_tok, 0.0f);
        float mx = -1e30f;
        for (size_t t = 0; t < n_tok; ++t) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < d; ++i) dot += q_deq[g * d + i] * k_deq[t * d + i];
            sc[t] = dot; mx = std::max(mx, dot);
        }
        float sum = 0.0f;
        for (size_t t = 0; t < n_tok; ++t) { sc[t] = std::exp2(sc[t] - mx); sum += sc[t]; }
        for (size_t t = 0; t < n_tok; ++t) {
            const float p = sc[t] / sum;
            for (uint32_t i = 0; i < d; ++i) ref_out[g * d + i] += p * v_deq[t * d + i];
        }
    }

    kettle::KvPagedHead kv{};
    kv.head_dim = d;
    kv.n_hot_pages = n_hot;
    kv.n_total_pages = n_pages;
    kv.k_arena = k_arena.data();
    kv.v_arena = v_arena.data();
    kv.meta = meta.data();
    kv.k_tok_stride = static_cast<uint32_t>(k_stride);
    kv.v_tok_stride = static_cast<uint32_t>(v_stride);
    kv.k_fmt = kettle::KvKeyFmt::KQ3_64;
    kv.v_fmt = kettle::KvValFmt::KLAT_E8;

    kettle::SchedulerConfig cfg;
    cfg.decode_cpus = {0, 1};
    cfg.prefill_cpus = {0, 1};
    kettle::HybridPool pool(cfg);
    std::vector<float> got_out(G * d, 0.0f);
    kettle::flash_attn_decode_splitkv_avx2(pool, kv, q_blk.data(), nullptr, nullptr, G, 1, got_out.data());

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        const double diff = static_cast<double>(ref_out[i] - got_out[i]);
        num += diff * diff;
        den += static_cast<double>(ref_out[i]) * static_cast<double>(ref_out[i]);
    }
    const double rel = std::sqrt(num / std::max(den, 1e-18));
    std::cout << "[PASS] Split-KV Rot KQ3_64/KLAT_E8 FlashAttn rel_l2=" << rel << "\n";
    KETTLE_CHECK(rel < 1e-3);
#endif
}

} // namespace

int main() {
    test_fast_exp2();
    test_splitkv_paged_attn();
    std::cout << "ALL test_kettle_kv_attn CHECKS PASSED\n";
    return 0;
}
