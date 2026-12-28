// Generated includes come from the public engine patches via test_kettle_head_patch.py.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

// Supply the small part of the ggml API used by the scalar repacker.
using ggml_half = uint16_t;
#define GGML_ASSERT(x) do { if (!(x)) std::abort(); } while (0)
#define GGML_TYPE_KQ3S_64 144
#define GGML_RESTRICT
#define GGML_UNUSED(x) (void)(x)
struct ggml_tensor {
    int type;
    int64_t ne[2];
    void * data;
};
static int64_t ggml_nrows(const ggml_tensor * t) { return t->ne[1]; }
#include "canonical.inc"

constexpr int64_t nb_w = 2;
using Input = block_kq3s_64[4 * nb_w];
using Output = block_kq3s_64x4[nb_w];

// Include both versions of the actual cache-build loop, with its original variable names.
static void pack_head(const Input & src, Output & dst, bool fixed) {
    const block_kq3s_64 * q3_row[] = {src, src + nb_w, src + 2 * nb_w, src + 3 * nb_w};
    struct Entry { void * coarse_buf; } cache{dst};
    Entry * entry = &cache;
    const int64_t g = 0;
    if (fixed) {
#include "after.inc"
    } else {
#include "before.inc"
    }
}

struct Counts {
    int before = 0;
    int after = 0;

    void compare(const Input & src) {
        Output expected{}, original{}, corrected{};
        ggml_tensor tensor{GGML_TYPE_KQ3S_64, {64 * nb_w, 4}, expected};
        GGML_ASSERT(repack_kq3s_64_to_r4k4(&tensor, src, sizeof(src)) == 0);
        pack_head(src, original, false);
        pack_head(src, corrected, true);
        before += std::memcmp(original, expected, sizeof(expected)) != 0;
        after += std::memcmp(corrected, expected, sizeof(expected)) != 0;
    }
};

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    Counts impulses, random;
    for (int lane = 0; lane < 256; ++lane) {
        Input src{};
        const int row = lane / 64;
        const int k = lane % 64;
        // A single 7 exercises both bit planes. Only the 4x4 diagonals survive transpose.
        auto & block = src[row * nb_w];
        block.ql[k / 4] = 3u << (2 * (k % 4));
        block.qh[k / 8] = 1u << (k % 8);
        impulses.compare(src);
    }
    std::mt19937 rng(163);
    for (int trial = 0; trial < 1000; ++trial) {
        Input src{};
        for (auto & block : src) {
            block.d = static_cast<uint16_t>(rng());
            for (auto & x : block.ql) x = static_cast<uint8_t>(rng());
            for (auto & x : block.qh) x = static_cast<uint8_t>(rng());
        }
        random.compare(src);
    }
    std::printf("%s mismatches before/after, 256 impulses %d/%d, 1000 random inputs %d/%d\n",
                argv[1], impulses.before, impulses.after, random.before, random.after);
    return impulses.before == 192 && impulses.after == 0 &&
           random.before == 1000 && random.after == 0 ? 0 : 1;
}
