#pragma once

// The shared MH-1 GEMM descriptor ABI: the FP32 artifact's `Mh1GemmDesc`
// constant (14 int32 fields and the path weight) read by the native
// module loader, the cuBLAS/rocBLAS phase executor, and the Python
// device walk. Byte-compatible with upstream Symmetrix v0.3.x's
// padded-slab `GemmDesc` contract: every operand is a node-strided
// workspace slab addressed by prefix/width/within offsets.

#include <cstdint>

namespace symmetrix::execution {

inline constexpr std::int32_t mh1_phase_kind_cublas = 2;
inline constexpr std::int32_t mh1_phase_kind_cublas_epilogue = 3;

// The FP32 artifact's `Mh1GemmDesc`: 14 int32 fields and the path weight.
struct Mh1CublasDescriptor {
    std::int32_t a_prefix;
    std::int32_t a_width;
    std::int32_t a_within;
    std::int32_t c_prefix;
    std::int32_t c_width;
    std::int32_t c_within;
    std::int32_t rows_per_node;
    std::int32_t k;
    std::int32_t n;
    std::int32_t b_off;
    std::int32_t accumulate;
    std::int32_t bias_off;
    std::int32_t finalize;
    std::int32_t add_skip;
    float path_weight;
};
static_assert(sizeof(Mh1CublasDescriptor) == 60);

} // namespace symmetrix::execution
