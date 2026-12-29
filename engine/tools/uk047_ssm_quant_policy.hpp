// UK-047 name policy extracted from llama-quant.cpp tensor_allows_quantization.
// This is the discriminating check: a 2D *.ssm_alpha.weight / *.ssm_beta.weight
// must not be eligible for quantization. Other SSM matrices stay eligible.
#pragma once

#include <cstring>
#include <string>

inline bool uk047_name_is_ssm_gate(const std::string & name) {
    return name.find("ssm_alpha") != std::string::npos ||
           name.find("ssm_beta")  != std::string::npos;
}

// Mirrors the relevant slice of tensor_allows_quantization for a weight tensor
// that already passed the n_dims>=2 and "*.weight" checks.
inline bool uk047_allows_quantization_after_weight_check(const std::string & name, bool patched) {
    bool quantize = true;
    quantize &= name.find("ssm_conv1d") == std::string::npos;
    if (patched) {
        quantize &= name.find("ssm_alpha") == std::string::npos;
        quantize &= name.find("ssm_beta")  == std::string::npos;
    }
    return quantize;
}

inline bool uk047_kettle_moe_forces_f32(const std::string & name, bool patched) {
    return patched && uk047_name_is_ssm_gate(name);
}
