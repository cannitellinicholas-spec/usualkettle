#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace kettle {

class HybridPool;

enum class KernelBackend {
    Auto,
    Scalar,
    Avx2Fma,
    GfniVnni
};

enum class QuantFormat {
    KQ4_R4,        // 4-bit unsigned [0..15], 18 B / 32 w = 4.50 bpw
    KQ3_GFNI,      // 3-bit unsigned [0..7],  16 B / 32 w = 4.00 bpw (incl. d+m fp16)
    KQ2_GFNI,      // 2-bit unsigned [0..3],  12 B / 32 w = 3.00 bpw (incl. d+m fp16)
    KQ3_64_GFNI,   // 3-bit unsigned [0..7],  28 B / 64 w = 3.50 bpw (incl. d+m fp16)
    KQ2_128_SYM,   // 2-bit sym {1,23,41,63}, 34 B / 128 w = 2.125 bpw (+18 B / 64 w tail)
    KVQ4D_RVQ_S512 // 4D RVQ zero-DRAM-LUT,  20 B / 64 w = 2.50 bpw (XOR 0x7F sign flip)
};

// 64-byte aligned, MADV_HUGEPAGE-backed arena on Linux (aligned_alloc fallback elsewhere).
class RepackedArena {
public:
    RepackedArena() = default;
    ~RepackedArena();

    RepackedArena(const RepackedArena&) = delete;
    RepackedArena& operator=(const RepackedArena&) = delete;
    RepackedArena(RepackedArena&& other) noexcept;
    RepackedArena& operator=(RepackedArena&& other) noexcept;

    bool allocate(size_t bytes, bool use_hugepages = true);
    void release();

    uint8_t* data() { return data_; }
    const uint8_t* data() const { return data_; }
    size_t size() const { return bytes_; }
    bool hugepages_requested() const { return hugepages_; }

private:
    uint8_t* data_ = nullptr;
    size_t bytes_ = 0;
    bool mmap_backed_ = false;
    bool hugepages_ = false;
};

// Quantized activation block (32 elements, signed int8 symmetric) with precomputed sum(q)
// for fast zero-point/min correction against unsigned sub-4-bit weights.
// Tightly packed to 40 bytes (no alignas(32) bloat -> saves 37.5% activation footprint).
struct ActBlockQ8 {
    int8_t qs[32]{};
    float scale = 0.0f;
    int32_t sum_q = 0;
};
static_assert(sizeof(ActBlockQ8) == 40, "ActBlockQ8 must be 40 bytes");

// 32-weight block formats (K must be a multiple of 32).
struct KQ4Block {
    uint16_t d_fp16;     // scale
    uint8_t qs[16];      // 32 x 4-bit unsigned nibbles (lo = 0..15, hi = 16..31)
};
static_assert(sizeof(KQ4Block) == 18, "KQ4Block must be 18 bytes");

struct KQ3Block {
    uint16_t d_fp16;     // scale
    uint16_t m_fp16;     // min
    uint8_t lo2[8];      // 32 x 2-bit low plane (4 weights/byte)
    uint8_t hi1[4];      // 32 x 1-bit high plane (8 weights/byte) -> GFNI expands to 0 or 4
};
static_assert(sizeof(KQ3Block) == 16, "KQ3Block must be 16 bytes");

struct KQ2Block {
    uint16_t d_fp16;     // scale
    uint16_t m_fp16;     // min
    uint8_t qs[8];       // 32 x 2-bit unsigned codes (4 weights/byte)
};
static_assert(sizeof(KQ2Block) == 12, "KQ2Block must be 12 bytes");

// 64-weight block format (K must be a multiple of 64): 28 B / 64 w = 3.50 bpw.
struct KQ3_64Block {
    uint16_t d_fp16;     // shared scale across 64 weights
    uint16_t m_fp16;     // shared min across 64 weights
    uint8_t lo2[16];     // two 32-weight 2-bit low planes
    uint8_t hi1[8];      // two 32-weight 1-bit high planes
};
static_assert(sizeof(KQ3_64Block) == 28, "KQ3_64Block must be 28 bytes");

// 128-weight symmetric non-linear 2-bit format ({1, 23, 41, 63}, signed {-31,-9,+9,+31}):
// 34 B / 128 w = 2.125 bpw; exact 64-weight tail (18 B) handles K % 128 == 64 (e.g. Cascade-3 K=1856).
struct KQ2_128Block {
    uint16_t d_fp16;     // scale
    uint8_t qs[32];      // four 32-weight 2-bit planes
};
static_assert(sizeof(KQ2_128Block) == 34, "KQ2_128Block must be 34 bytes");

struct KQ2_64Tail {
    uint16_t d_fp16;     // scale
    uint8_t qs[16];      // two 32-weight 2-bit planes
};
static_assert(sizeof(KQ2_64Tail) == 18, "KQ2_64Tail must be 18 bytes");

// 64-weight coordinate-planar 4D Residual Vector Quantization (zero DRAM LUT traffic):
// 16 x 4D vectors / block, 20 B / 64 w = 2.50 bpw. Sign flip uses XOR 0x7F over b in [1..126].
struct KVQ4DBlock {
    uint16_t d_fp16;         // scale
    uint16_t signs;          // 1 sign bit per 4D vector (16 bits)
    uint8_t idx_coarse[8];   // 16 x 4-bit coarse codebook indices
    uint8_t idx_res[8];      // 16 x 4-bit residual codebook indices
};
static_assert(sizeof(KVQ4DBlock) == 20, "KVQ4DBlock must be 20 bytes");

// FP16 conversion helpers (portable IEEE-754 half).
uint16_t fp32_to_fp16(float x);
float fp16_to_fp32(uint16_t h);

// Pack activations into Q8 blocks (batch B x K).
void quantize_act_q8(const float* x, size_t B, size_t K, ActBlockQ8* out);

// Quantize & repack dense float weights [M x K] into arena.
size_t packed_weight_bytes(QuantFormat fmt, size_t M, size_t K);
void quantize_pack_weights(QuantFormat fmt, const float* w_fp32, size_t M, size_t K, uint8_t* dst);

// Reference FP32-dequantized output check helper (returns max abs error and rel L2 error).
struct KernelErrorMetrics {
    float max_abs = 0.0f;
    double rel_l2 = 0.0;
};
KernelErrorMetrics compare_outputs(const float* ref, const float* got, size_t n);

// Check runtime CPU support for a requested backend.
bool kernel_backend_supported(KernelBackend backend);
KernelBackend resolve_kernel_backend(KernelBackend req);
const char* kernel_backend_name(KernelBackend backend);
const char* quant_format_name(QuantFormat fmt);
double quant_format_bpw(QuantFormat fmt);

// Matrix-vector / small-batch GEMM: y[B x M] = x_q8[B x K] * W[M x K]^T
// B must be >= 1; optimized specializations for B=1, B=4, B=8.
void gemm_sub4(QuantFormat fmt,
               KernelBackend backend,
               const uint8_t* packed_w,
               const ActBlockQ8* x_q8,
               float* y,
               size_t M,
               size_t K,
               size_t B,
               HybridPool* pool = nullptr,
               bool prefill_mode = false);

} // namespace kettle
