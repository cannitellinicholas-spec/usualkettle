// UK-047 policy test. Compile standalone; does not load a model.
#include "../tools/uk047_ssm_quant_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int g_fails = 0;

static void check(bool cond, const char * msg) {
    if (cond) {
        std::printf("[PASS] %s\n", msg);
    } else {
        std::printf("[FAIL] %s\n", msg);
        ++g_fails;
    }
}

int main() {
    const std::string alpha = "blk.0.ssm_alpha.weight";
    const std::string beta  = "blk.29.ssm_beta.weight";
    const std::string conv  = "blk.0.ssm_conv1d.weight";
    const std::string in_w  = "blk.0.ssm_in.weight";
    const std::string exp_w = "blk.0.ffn_down_exps.weight";

    // Reconstructed llama-quant.cpp (unpatched) still allows 2D SSM gates.
    check(uk047_allows_quantization_after_weight_check(alpha, false),
          "unpatched policy still quantizes blk.0.ssm_alpha.weight");
    check(uk047_allows_quantization_after_weight_check(beta, false),
          "unpatched policy still quantizes blk.29.ssm_beta.weight");

    // Patched policy must refuse those gates and leave other tensors alone.
    check(!uk047_allows_quantization_after_weight_check(alpha, true),
          "patched policy refuses ssm_alpha");
    check(!uk047_allows_quantization_after_weight_check(beta, true),
          "patched policy refuses ssm_beta");
    check(!uk047_allows_quantization_after_weight_check(conv, true),
          "ssm_conv1d remains unquantized");
    check(uk047_allows_quantization_after_weight_check(in_w, true),
          "ssm_in.weight remains eligible");
    check(uk047_allows_quantization_after_weight_check(exp_w, true),
          "routed expert weights remain eligible");

    check(!uk047_kettle_moe_forces_f32(alpha, false),
          "unpatched Kettle MoE path does not force F32");
    check(uk047_kettle_moe_forces_f32(alpha, true),
          "patched Kettle MoE path forces F32 for ssm_alpha");
    check(uk047_kettle_moe_forces_f32(beta, true),
          "patched Kettle MoE path forces F32 for ssm_beta");
    check(!uk047_kettle_moe_forces_f32(in_w, true),
          "patched Kettle MoE path does not force F32 for ssm_in");

    if (g_fails) {
        std::printf("RESULT: %d checks failed\n", g_fails);
        return 1;
    }
    std::printf("RESULT: all checks passed\n");
    std::printf("NOTE: this is a name-policy test, not a KAT-Coder requant or quality measurement.\n");
    return 0;
}
