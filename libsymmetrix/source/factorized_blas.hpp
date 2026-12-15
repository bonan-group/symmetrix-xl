#pragma once

#include <cstdint>
#include <type_traits>

enum class FactorizedBlasTranspose : std::uint8_t {
    none,
    transpose,
};

enum class FactorizedBlasScalar : std::uint8_t {
    float32,
    float64,
};

enum class FactorizedCudaSmallGemmDecision : std::uint8_t {
    admitted,
    backend_unavailable,
    not_cuda_fp32,
    non_strided_batch,
    unsupported_shape,
};

struct FactorizedCudaSmallGemmAdmission {
    FactorizedCudaSmallGemmDecision decision =
        FactorizedCudaSmallGemmDecision::unsupported_shape;
    const char* reason = "unsupported shape";

    constexpr bool admitted() const noexcept
    {
        return decision == FactorizedCudaSmallGemmDecision::admitted;
    }
};

struct FactorizedStridedBatchedGemmDescriptor {
    FactorizedBlasTranspose transpose_a = FactorizedBlasTranspose::none;
    FactorizedBlasTranspose transpose_b = FactorizedBlasTranspose::none;
    FactorizedBlasScalar scalar = FactorizedBlasScalar::float32;
    std::int32_t m = 0;
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::int32_t leading_a = 0;
    std::int32_t leading_b = 0;
    std::int32_t leading_c = 0;
    std::int64_t stride_a = 0;
    std::int64_t stride_b = 0;
    std::int64_t stride_c = 0;
    std::int32_t batch_count = 0;
    double alpha = 1.0;
    double beta = 0.0;
};

// This is deliberately a bounded contract for the first CUDA FP32 batch path.
// The CUDA launcher adds a device-target check before selecting the kernel.
constexpr FactorizedCudaSmallGemmAdmission
admit_cuda_fp32_small_gemm(
    const FactorizedStridedBatchedGemmDescriptor& descriptor)
{
    if (descriptor.scalar != FactorizedBlasScalar::float32)
        return {FactorizedCudaSmallGemmDecision::not_cuda_fp32,
                "CUDA small GEMM requires FP32"};
    if (descriptor.batch_count <= 1
        || descriptor.stride_a <= 0 || descriptor.stride_b <= 0
        || descriptor.stride_c <= 0)
        return {FactorizedCudaSmallGemmDecision::non_strided_batch,
                "CUDA small GEMM requires a contiguous strided batch"};
    if (descriptor.m <= 0 || descriptor.n <= 0 || descriptor.k <= 0
        || descriptor.m > 256 || descriptor.n > 128 || descriptor.k > 128
        || descriptor.batch_count > 256)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA small GEMM shape is outside the bounded tile family"};
    const auto work = static_cast<std::int64_t>(descriptor.m)
        *descriptor.n*descriptor.k;
    if (work > 8LL*1024*1024)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA small GEMM work exceeds the bounded tile footprint"};
    const auto min_leading_a = descriptor.transpose_a == FactorizedBlasTranspose::none
        ? descriptor.m : descriptor.k;
    const auto min_leading_b = descriptor.transpose_b == FactorizedBlasTranspose::none
        ? descriptor.k : descriptor.n;
    if (descriptor.leading_a < min_leading_a
        || descriptor.leading_b < min_leading_b
        || descriptor.leading_c < descriptor.m)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA small GEMM leading dimension is invalid"};
    const auto footprint_a = descriptor.transpose_a == FactorizedBlasTranspose::none
        ? static_cast<std::int64_t>(descriptor.leading_a)*descriptor.k
        : static_cast<std::int64_t>(descriptor.leading_a)*descriptor.m;
    const auto footprint_b = descriptor.transpose_b == FactorizedBlasTranspose::none
        ? static_cast<std::int64_t>(descriptor.leading_b)*descriptor.n
        : static_cast<std::int64_t>(descriptor.leading_b)*descriptor.k;
    const auto footprint_c = static_cast<std::int64_t>(descriptor.leading_c)
        *descriptor.n;
    if (descriptor.stride_a < footprint_a || descriptor.stride_b < footprint_b
        || descriptor.stride_c < footprint_c)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA small GEMM stride is smaller than its matrix footprint"};
    return {FactorizedCudaSmallGemmDecision::admitted,
            "CUDA FP32 tiled SIMT small GEMM"};
}

// The direct OMAT0 A1 forward path reuses one weight matrix for a small node
// batch.  This is a separate measured contract: the ordinary strided-batch
// admission above deliberately continues to reject zero strides.
constexpr FactorizedCudaSmallGemmAdmission
admit_cuda_fp32_shared_weight_small_gemm(
    const FactorizedStridedBatchedGemmDescriptor& descriptor)
{
    if (descriptor.scalar != FactorizedBlasScalar::float32)
        return {FactorizedCudaSmallGemmDecision::not_cuda_fp32,
                "CUDA shared-weight small GEMM requires FP32"};
    if (descriptor.transpose_a != FactorizedBlasTranspose::none
        || descriptor.transpose_b != FactorizedBlasTranspose::none
        || descriptor.alpha != 1.0 || descriptor.beta != 0.0)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA shared-weight small GEMM requires NN alpha=1 beta=0"};
    if (descriptor.m != 128 || descriptor.batch_count != 4
        || descriptor.stride_a != 0 || descriptor.stride_b <= 0
        || descriptor.stride_c <= 0)
        return {FactorizedCudaSmallGemmDecision::non_strided_batch,
                "CUDA shared-weight small GEMM requires the measured batch-4 layout"};
    const bool measured_shape =
        (descriptor.n == 3 && descriptor.k == 384)
        || (descriptor.n == 5 && descriptor.k == 384)
        || (descriptor.n == 7 && descriptor.k == 256);
    if (!measured_shape)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA shared-weight small GEMM shape is not measured"};
    if (descriptor.leading_a < descriptor.m
        || descriptor.leading_b < descriptor.k
        || descriptor.leading_c < descriptor.m)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA shared-weight small GEMM leading dimension is invalid"};
    const auto footprint_b = static_cast<std::int64_t>(descriptor.leading_b)
        *descriptor.n;
    const auto footprint_c = static_cast<std::int64_t>(descriptor.leading_c)
        *descriptor.n;
    if (descriptor.stride_b < footprint_b || descriptor.stride_c < footprint_c)
        return {FactorizedCudaSmallGemmDecision::unsupported_shape,
                "CUDA shared-weight small GEMM stride is smaller than its footprint"};
    return {FactorizedCudaSmallGemmDecision::admitted,
            "CUDA FP32 measured shared-weight small GEMM"};
}

template<typename Precision>
constexpr FactorizedBlasScalar factorized_blas_scalar =
    std::is_same_v<Precision,float>
        ? FactorizedBlasScalar::float32 : FactorizedBlasScalar::float64;

// The MH-0 second-interaction contraction, expressed for the column-major BLAS
// API from the row-major operands the M1/A1 views carry.  The row-major problem
//     C(m x n) = A(m x k) * B(k x n)
// is computed as its transpose
//     C^T(n x m) = B^T(n x k) * A^T(k x m),
// so the caller passes the operands in the order (B, A, C) and each leading
// dimension is the row stride of the row-major operand it describes.  A stride
// of zero on the first operand is the shared-weight broadcast: one weight
// matrix serves every node in the batch.
template<typename Precision>
constexpr FactorizedStridedBatchedGemmDescriptor
make_mh0_second_interaction_gemm_descriptor(
    const std::int32_t batch,
    const std::int32_t rows,
    const std::int32_t inner,
    const std::int32_t columns,
    const std::int64_t stride_a,
    const std::int64_t stride_b,
    const std::int64_t stride_c)
{
    static_assert(
        std::is_same_v<Precision,float> || std::is_same_v<Precision,double>);
    return {
        FactorizedBlasTranspose::none,
        FactorizedBlasTranspose::none,
        factorized_blas_scalar<Precision>,
        columns,
        rows,
        inner,
        columns,
        inner,
        columns,
        stride_b,
        stride_a,
        stride_c,
        batch,
        1.0,
        0.0,
    };
}

template<typename Precision>
constexpr FactorizedStridedBatchedGemmDescriptor
make_execution_reverse_gemm_descriptor(
    const std::int32_t batch,
    const std::int32_t degree,
    const std::int32_t embedding,
    const std::int32_t columns,
    const std::int32_t state_columns,
    const std::int32_t coupling_columns)
{
    static_assert(
        std::is_same_v<Precision,float> || std::is_same_v<Precision,double>);
    return {
        FactorizedBlasTranspose::none,
        FactorizedBlasTranspose::none,
        factorized_blas_scalar<Precision>,
        columns,
        degree,
        embedding,
        state_columns,
        embedding,
        coupling_columns,
        static_cast<std::int64_t>(embedding)*state_columns,
        static_cast<std::int64_t>(degree)*embedding,
        static_cast<std::int64_t>(degree)*coupling_columns,
        batch,
        1.0,
        0.0,
    };
}

template<typename Precision>
constexpr FactorizedStridedBatchedGemmDescriptor
make_execution_forward_gemm_descriptor(
    const std::int32_t batch,
    const std::int32_t degree,
    const std::int32_t embedding,
    const std::int32_t columns,
    const std::int32_t maximum_columns)
{
    static_assert(
        std::is_same_v<Precision,float> || std::is_same_v<Precision,double>);
    return {
        FactorizedBlasTranspose::none,
        FactorizedBlasTranspose::transpose,
        factorized_blas_scalar<Precision>,
        columns,
        embedding,
        degree,
        maximum_columns,
        embedding,
        maximum_columns,
        static_cast<std::int64_t>(degree)*maximum_columns,
        static_cast<std::int64_t>(degree)*embedding,
        static_cast<std::int64_t>(embedding)*maximum_columns,
        batch,
        1.0,
        0.0,
    };
}

static_assert(std::is_standard_layout_v<FactorizedStridedBatchedGemmDescriptor>);
static_assert(std::is_trivially_copyable_v<FactorizedStridedBatchedGemmDescriptor>);
