// UK-166: per-call grammar mask, disabled by default, checked after shape/threads.
#include "ggml.h"
#include "ggml-cpu-impl.h"
#include "kettle-twostage-head.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern "C" int kettle_twostage_head_test_mask_consults(void);
extern "C" void kettle_twostage_head_test_reset_mask_consults(void);

namespace {

constexpr int kK = 512;
constexpr int kV = 32768;
constexpr float kSentinel = 123.0f;

struct HeadBuf {
    std::vector<float> w;
    std::vector<float> h;
    std::vector<float> out;
    ggml_tensor src0{};
    ggml_tensor src1{};
    ggml_tensor dst{};
    ggml_compute_params params{};
};

static void fill_tensor(ggml_tensor & t, ggml_type type, int64_t n0, int64_t n1, void * data, const char * name) {
    std::memset(&t, 0, sizeof(t));
    t.type = type;
    t.ne[0] = n0;
    t.ne[1] = n1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = sizeof(float) * static_cast<size_t>(n0);
    t.nb[2] = t.nb[1] * static_cast<size_t>(n1);
    t.nb[3] = t.nb[2];
    t.data = data;
    if (name != nullptr) {
        std::snprintf(t.name, sizeof(t.name), "%s", name);
    }
}

static HeadBuf make_head() {
    HeadBuf b;
    b.w.assign(static_cast<size_t>(kV) * static_cast<size_t>(kK), 0.0f);
    b.h.assign(static_cast<size_t>(kK), 0.0f);
    b.out.assign(static_cast<size_t>(kV), kSentinel);
    b.h[0] = 1.0f;
    for (int r = 0; r < kV; ++r) {
        b.w[static_cast<size_t>(r) * static_cast<size_t>(kK)] = static_cast<float>(r + 1);
    }
    fill_tensor(b.src0, GGML_TYPE_F32, kK, kV, b.w.data(), "output.weight");
    fill_tensor(b.src1, GGML_TYPE_F32, kK, 1, b.h.data(), "head_act");
    fill_tensor(b.dst, GGML_TYPE_F32, kV, 1, b.out.data(), "head_out");
    b.dst.src[0] = &b.src0;
    b.dst.src[1] = &b.src1;
    b.params.ith = 0;
    b.params.nth = 1;
    b.params.threadpool = nullptr;
    return b;
}

static bool all_sentinel(const std::vector<float> & out) {
    for (float v : out) {
        if (v != kSentinel) {
            return false;
        }
    }
    return true;
}

static int fail(const char * msg) {
    std::fprintf(stderr, "UK-166 mask test failed: %s\n", msg);
    return 1;
}

static int run_disabled() {
    HeadBuf b = make_head();
    const int32_t ids[] = {3, 7};
    kettle_twostage_head_test_reset_mask_consults();
    const bool ok = kettle_twostage_head_mul_mat_masked(&b.params, &b.dst, ids, 2);
    if (kettle_twostage_head_test_mask_consults() != 0) {
        return fail("disabled path consulted the mask");
    }
    if (ok) {
        // Two-stage may run when HEAD=1 and MASKED is off. The mask must not
        // rewrite illegal rows to -inf.
        if (std::isinf(b.out[0]) && b.out[0] < 0.0f) {
            return fail("disabled path applied the mask");
        }
    } else if (!all_sentinel(b.out)) {
        return fail("disabled path wrote logits");
    }
    std::printf("UK-166 disabled path ignored the mask\n");
    return 0;
}

static int run_enabled() {
    HeadBuf b = make_head();
    const int32_t ids_a[] = {3, 5};
    kettle_twostage_head_test_reset_mask_consults();
    if (!kettle_twostage_head_mul_mat_masked(&b.params, &b.dst, ids_a, 2)) {
        return fail("enabled path rejected a valid masked call");
    }
    if (kettle_twostage_head_test_mask_consults() != 1) {
        return fail("enabled path did not consult the call mask");
    }
    if (!(std::isinf(b.out[0]) && b.out[0] < 0.0f)) {
        return fail("enabled path left an illegal row unmasked");
    }
    if (b.out[3] != 4.0f || b.out[5] != 6.0f) {
        return fail("enabled path scored the wrong legal rows");
    }

    // Bad shape must fail before the mask is read, even if ids are invalid.
    HeadBuf bad = make_head();
    bad.dst.ne[0] = kV - 1;
    const int32_t bad_ids[] = {-1, 999999};
    kettle_twostage_head_test_reset_mask_consults();
    if (kettle_twostage_head_mul_mat_masked(&bad.params, &bad.dst, bad_ids, 2)) {
        return fail("bad shape was accepted");
    }
    if (kettle_twostage_head_test_mask_consults() != 0) {
        return fail("bad shape consulted the mask");
    }
    if (!all_sentinel(bad.out)) {
        return fail("bad shape wrote logits");
    }

    // Bad thread count must also fail before the mask is read.
    HeadBuf bad_th = make_head();
    bad_th.params.nth = 0;
    kettle_twostage_head_test_reset_mask_consults();
    if (kettle_twostage_head_mul_mat_masked(&bad_th.params, &bad_th.dst, bad_ids, 2)) {
        return fail("bad thread count was accepted");
    }
    if (kettle_twostage_head_test_mask_consults() != 0) {
        return fail("bad thread count consulted the mask");
    }

    // Two calls must not share mask state.
    HeadBuf c1 = make_head();
    HeadBuf c2 = make_head();
    const int32_t ids_1[] = {3};
    const int32_t ids_2[] = {8};
    kettle_twostage_head_test_reset_mask_consults();
    if (!kettle_twostage_head_mul_mat_masked(&c1.params, &c1.dst, ids_1, 1)) {
        return fail("first isolated call failed");
    }
    if (!kettle_twostage_head_mul_mat_masked(&c2.params, &c2.dst, ids_2, 1)) {
        return fail("second isolated call failed");
    }
    if (c1.out[3] != 4.0f || !(std::isinf(c1.out[8]) && c1.out[8] < 0.0f)) {
        return fail("first call used the wrong mask");
    }
    if (c2.out[8] != 9.0f || !(std::isinf(c2.out[3]) && c2.out[3] < 0.0f)) {
        return fail("second call inherited the first call mask");
    }

    // Unmasked entry point must ignore a mask that a previous call used.
    HeadBuf plain = make_head();
    kettle_twostage_head_test_reset_mask_consults();
    (void) kettle_twostage_head_mul_mat(&plain.params, &plain.dst);
    if (kettle_twostage_head_test_mask_consults() != 0) {
        return fail("unmasked call consulted a mask");
    }
    if (std::isinf(plain.out[0]) && plain.out[0] < 0.0f && plain.out[3] == 4.0f) {
        return fail("unmasked call reused a previous mask");
    }

    std::printf("UK-166 enabled path applied the mask only after checks\n");
    std::printf("UK-166 bad shape did not consult the mask\n");
    std::printf("UK-166 two calls did not share mask state\n");
    return 0;
}

static int spawn_case(const char * self, const char * case_name, bool masked) {
    const pid_t pid = fork();
    if (pid < 0) {
        return fail("fork failed");
    }
    if (pid == 0) {
        setenv("KETTLE_TWOSTAGE_HEAD", "1", 1);
        if (masked) {
            setenv("KETTLE_TWOSTAGE_HEAD_MASKED", "1", 1);
        } else {
            unsetenv("KETTLE_TWOSTAGE_HEAD_MASKED");
        }
        execl(self, self, case_name, static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status)) {
        return fail("child did not exit");
    }
    return WEXITSTATUS(status);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "disabled") == 0) {
        return run_disabled();
    }
    if (argc >= 2 && std::strcmp(argv[1], "enabled") == 0) {
        return run_enabled();
    }

    // Config is read once per process, so disabled and enabled run as children.
    if (spawn_case(argv[0], "disabled", false) != 0) {
        return 1;
    }
    if (spawn_case(argv[0], "enabled", true) != 0) {
        return 1;
    }

    // Also prove the fully-off default: HEAD unset, mask present, no consult.
    const pid_t pid = fork();
    if (pid < 0) {
        return fail("fork failed");
    }
    if (pid == 0) {
        unsetenv("KETTLE_TWOSTAGE_HEAD");
        unsetenv("KETTLE_TWOSTAGE_HEAD_MASKED");
        execl(argv[0], argv[0], "disabled", static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return fail("default-off child failed");
    }

    std::printf("UK-166 mask test passed\n");
    return 0;
}
