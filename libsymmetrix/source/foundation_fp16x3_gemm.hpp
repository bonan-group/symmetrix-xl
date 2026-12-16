#pragma once

#if defined(__has_include)
#if __has_include(<Kokkos_Macros.hpp>)
#include <Kokkos_Macros.hpp>
#endif
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace symmetrix::foundation_fp16x3 {

// One row-major whole-product GEMM descriptor: C[m,n] = A[m,k] * op(W),
// where the input `a` is (m,k) with lda=k and the weights `b` are (k,n) with
// ldb=n for plain weights or (n,k) with ldb=k for transposed weights.
struct Product {
    int m = 0;
    int n = 0;
    int k = 0;
    const float* a = nullptr;
    int lda = 0;
    const float* b = nullptr;
    int ldb = 0;
    float* c = nullptr;
    int ldc = 0;
};

struct Stats {
    std::atomic<unsigned long long> served{0};
    std::atomic<unsigned long long> fallback_shape{0};
    std::atomic<unsigned long long> fallback_range{0};
    std::atomic<unsigned long long> fallback_platform{0};
};

inline Stats& stats()
{
    static Stats value;
    return value;
}

// The knob is the only opt-in surface: `1`/`true`/`on` enables the fused
// path, `0`/`false`/`off` or an empty/unset value disables it.
inline bool enabled()
{
    const char* raw = std::getenv("SYMMETRIX_STAGED_FUSED_FP16_GEMM");
    if (raw == nullptr || *raw == '\0')
        return false;
    const std::string_view value(raw);
    if (value == "1" || value == "true" || value == "on")
        return true;
    if (value == "0" || value == "false" || value == "off")
        return false;
    throw std::invalid_argument(
        "SYMMETRIX_STAGED_FUSED_FP16_GEMM must be '1', 'true', 'on', "
        "'0', 'false', or 'off'.");
}

inline std::string_view mode_name()
{
    return "fp16x3";
}

#if defined(KOKKOS_ENABLE_CUDA)
// Whether the loaded CUDA device is an sm_80 device that admits the fused
// kernel's shared-memory request.
bool device_supported();
// Throw the named refusal when the current build or device cannot serve the
// fused path.
void require_supported();
#else
// The fused kernel translation unit is CUDA-only. Host and HIP builds compile
// the host-side policy in this header and refuse the knob by name instead.
inline void require_supported()
{
#if defined(KOKKOS_ENABLE_HIP)
    throw std::runtime_error(
        "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
        "requires a CUDA sm_80 build; this HIP build does not compile the "
        "fused kernel; refusing.");
#else
    throw std::runtime_error(
        "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
        "requires a CUDA sm_80 build; this host build does not compile the "
        "fused kernel; refusing.");
#endif
}
#endif

// Model weight constants are checked once at model load, host-side, only when
// the knob is enabled. The predicate is the raw-bit form of
// `!isfinite(x) || fabs(x) >= 65504`, so fast-math cannot fold it away.
inline void check_weight_values(
    const float* values, const std::size_t count, const char* table)
{
    if (!enabled())
        return;
    require_supported();
    constexpr std::uint32_t fp16_max_finite_bits = 0x477fe000u;
    for (std::size_t index = 0; index < count; ++index) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, values + index, sizeof(bits));
        if ((bits & 0x7fffffffu) >= fp16_max_finite_bits)
            throw std::invalid_argument(
                "SYMMETRIX_STAGED_FUSED_FP16_GEMM: weight table '"
                + std::string(table)
                + "' contains a non-finite value or |value| >= 65504; "
                  "refusing model load.");
    }
}

template <typename Value>
inline void check_weight_values(
    const std::vector<Value>& values, const char* table)
{
    if constexpr (std::is_same_v<Value, float>)
        check_weight_values(
            values.empty() ? nullptr : values.data(), values.size(), table);
    else {
        (void)values;
        (void)table;
    }
}

#if defined(KOKKOS_ENABLE_CUDA)
// Launch one product on `stream` into `product.c`. Returns false when the
// descriptor's shape or alignment is not served by the fused kernel (the
// caller keeps the FP32 cuBLAS fallback); a platform refusal throws by name.
// `range_status` receives product_code when any served operand element is
// non-finite or has |x| >= 65504.
bool launch(
    const Product& product, bool transpose_weights, cudaStream_t stream,
    int* range_status, int product_code);
// Stream-ordered re-zero of the range-guard status word.
void reset_status(int* range_status, cudaStream_t stream);
#endif

} // namespace symmetrix::foundation_fp16x3
