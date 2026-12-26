#pragma once

#include <cstddef>
#include <cstdint>

namespace kettle {

class HybridPool;

// Exact nemotron_h_moe (Cascade-3 30B-A3B) default geometry:
//   n_heads=64, head_dim=64, d_state=128, n_groups=8, conv_k=4
// Per-head state: 64 * 128 * 4B = 32 KiB FP32 (fits in 48 KiB Raptor Cove L1d!)
//                 64 * 128 * 2B = 16 KiB FP16
struct Mamba2Shape {
    size_t n_heads = 64;
    size_t head_dim = 64;
    size_t d_state = 128;
    size_t n_groups = 8;
};

// Exact qwen4exp (Qwen4-35B-A3B) Gated DeltaNet geometry:
//   n_heads=32, head_dim=128, d_state=128
// Per-head state: 128 * 128 * 4B = 64 KiB FP32 (fits in 2 MiB Raptor Cove L2!)
//                 128 * 128 * 2B = 32 KiB FP16 (fits in 48 KiB Raptor Cove L1d!)
struct DeltaNetShape {
    size_t n_heads = 32;
    size_t head_dim = 128;
    size_t d_state = 128;
};

// Mamba-2 single-token recurrence step:
//   S[h, p, n] = decay[h] * S[h, p, n] + dt[h] * x[h, p] * B[g, n]
//   y[h, p]    = sum_n(S[h, p, n] * C[g, n]) + D[h] * x[h, p]
// where g = h / (n_heads / n_groups).
void mamba2_step_unfused_ref(const Mamba2Shape& sh,
                             float* state_fp32,     // [n_heads * head_dim * d_state]
                             float* scratch_fp32,   // [n_heads * head_dim * d_state] simulates multi-pass DRAM traffic
                             const float* x,        // [n_heads * head_dim]
                             const float* B,        // [n_groups * d_state]
                             const float* C,        // [n_groups * d_state]
                             const float* dt,       // [n_heads]
                             const float* decay,    // [n_heads] = exp(dt * A)
                             const float* D,        // [n_heads]
                             float* y,              // [n_heads * head_dim]
                             HybridPool* pool = nullptr);

void mamba2_step_fused_fp32(const Mamba2Shape& sh,
                            float* state_fp32,
                            const float* x,
                            const float* B,
                            const float* C,
                            const float* dt,
                            const float* decay,
                            const float* D,
                            float* y,
                            HybridPool* pool = nullptr);

void mamba2_step_fused_fp16_state(const Mamba2Shape& sh,
                                  uint16_t* state_fp16,
                                  const float* x,
                                  const float* B,
                                  const float* C,
                                  const float* dt,
                                  const float* decay,
                                  const float* D,
                                  float* y,
                                  HybridPool* pool = nullptr);

// Gated DeltaNet single-token recurrence step (state S[h, k, v]):
//   S_dec[k, v] = alpha[h] * S[k, v]
//   v_pred[v]   = sum_k(S_dec[k, v] * k_vec[k])
//   delta[v]    = beta[h] * (v_vec[v] - v_pred[v])
//   S_new[k, v] = S_dec[k, v] + k_vec[k] * delta[v]
//   o[v]        = sum_k(S_new[k, v] * q_vec[k])
// Stored as S[h, d_state(k), head_dim(v)] so v is contiguous for SIMD FMA.
void deltanet_step_unfused_ref(const DeltaNetShape& sh,
                               float* state_fp32,    // [n_heads * d_state * head_dim]
                               float* scratch_fp32,  // [n_heads * d_state * head_dim]
                               const float* q,       // [n_heads * d_state]
                               const float* k,       // [n_heads * d_state]
                               const float* v,       // [n_heads * head_dim]
                               const float* alpha,   // [n_heads]
                               const float* beta,    // [n_heads]
                               float* out,           // [n_heads * head_dim]
                               HybridPool* pool = nullptr);

void deltanet_step_fused_fp32(const DeltaNetShape& sh,
                              float* state_fp32,
                              const float* q,
                              const float* k,
                              const float* v,
                              const float* alpha,
                              const float* beta,
                              float* out,
                              HybridPool* pool = nullptr);

void deltanet_step_fused_fp16_state(const DeltaNetShape& sh,
                                    uint16_t* state_fp16,
                                    const float* q,
                                    const float* k,
                                    const float* v,
                                    const float* alpha,
                                    const float* beta,
                                    float* out,
                                    HybridPool* pool = nullptr);

} // namespace kettle
