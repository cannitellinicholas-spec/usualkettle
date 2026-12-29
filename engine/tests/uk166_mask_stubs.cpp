// Minimal ggml stand-ins so tests/test_uk166_mask.cpp can link
// kettle-twostage-head.cpp without a full ggml/llama build.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "repack.h"

#include <cstdlib>
#include <cstring>

static void stub_vec_dot_f32(int n, float * GGML_RESTRICT s, size_t, const void * GGML_RESTRICT x, size_t,
                             const void * GGML_RESTRICT y, size_t, int) {
    const float * a = static_cast<const float *>(x);
    const float * b = static_cast<const float *>(y);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    *s = sum;
}

extern "C" {

size_t ggml_type_size(enum ggml_type type) {
    return type == GGML_TYPE_F32 ? sizeof(float) : 0;
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    return ggml_type_size(type) * static_cast<size_t>(ne);
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return 0;
    }
    size_t n = ggml_row_size(tensor->type, tensor->ne[0]);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        n *= static_cast<size_t>(tensor->ne[i] > 0 ? tensor->ne[i] : 1);
    }
    return n;
}

bool ggml_is_contiguous(const struct ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return false;
    }
    size_t expected = ggml_type_size(tensor->type);
    if (tensor->nb[0] != expected) {
        return false;
    }
    expected = ggml_row_size(tensor->type, tensor->ne[0]);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] > 1 && tensor->nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(tensor->ne[i] > 0 ? tensor->ne[i] : 1);
    }
    return true;
}

const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type) {
    static ggml_type_traits f32{};
    f32.type_name = "f32";
    f32.blck_size = 1;
    f32.type_size = sizeof(float);
    f32.is_quantized = false;
    f32.to_float = nullptr;
    f32.from_float_ref = nullptr;
    return type == GGML_TYPE_F32 ? &f32 : nullptr;
}

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    static ggml_type_traits_cpu f32{};
    f32.from_float = nullptr;
    f32.vec_dot = stub_vec_dot_f32;
    f32.vec_dot_type = GGML_TYPE_F32;
    f32.nrows = 1;
    return type == GGML_TYPE_F32 ? &f32 : nullptr;
}

void ggml_barrier(struct ggml_threadpool *) {}

void * ggml_aligned_malloc(size_t size) {
    void * p = nullptr;
    if (posix_memalign(&p, 64, size == 0 ? 64 : size) != 0) {
        return nullptr;
    }
    return p;
}

void ggml_aligned_free(void * ptr, size_t) {
    free(ptr);
}

void quantize_row_klat_e8_128_ref(const float *, block_klat_e8_128 *, int64_t) {}
void dequantize_row_klat_e8_128(const block_klat_e8_128 *, float * y, int64_t k) {
    if (y != nullptr && k > 0) {
        std::memset(y, 0, static_cast<size_t>(k) * sizeof(float));
    }
}
void quantize_row_kq3s_64_ref(const float *, block_kq3s_64 *, int64_t) {}
void dequantize_row_kq3s_64(const block_kq3s_64 *, float * y, int64_t k) {
    if (y != nullptr && k > 0) {
        std::memset(y, 0, static_cast<size_t>(k) * sizeof(float));
    }
}
void quantize_row_kq2_64s_ref(const float *, block_kq2_64s *, int64_t) {}
void dequantize_row_kq2_64s(const block_kq2_64s *, float * y, int64_t k) {
    if (y != nullptr && k > 0) {
        std::memset(y, 0, static_cast<size_t>(k) * sizeof(float));
    }
}

void kettle_quantize_row_q8_1_wht64(const float *, void *, int64_t) {}

void ggml_gemv_kq2_64s_8x4_q8_1(int, float * s, size_t, const void *, const void *, int, int nc) {
    if (s != nullptr && nc > 0) {
        std::memset(s, 0, static_cast<size_t>(nc) * sizeof(float));
    }
}
void ggml_gemv_kq3s_64_4x4_q8_1(int, float * s, size_t, const void *, const void *, int, int nc) {
    if (s != nullptr && nc > 0) {
        std::memset(s, 0, static_cast<size_t>(nc) * sizeof(float));
    }
}
void ggml_gemv_klat_e8_128_8x4_q8_1(int, float * s, size_t, const void *, const void *, int, int nc) {
    if (s != nullptr && nc > 0) {
        std::memset(s, 0, static_cast<size_t>(nc) * sizeof(float));
    }
}
void ggml_gemv_klat_e8_128_4x32_q8_1(int, float * s, size_t, const void *, const void *, int, int nc) {
    if (s != nullptr && nc > 0) {
        std::memset(s, 0, static_cast<size_t>(nc) * sizeof(float));
    }
}

} // extern "C"

// The GCC build emits ggml's inline assertions even in the standalone fixture.
#include <cstdlib>
extern "C" void ggml_abort(const char *, int, const char *, ...) {
    std::abort();
}
