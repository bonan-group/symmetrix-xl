// Native device test for the fused 3xFP16 whole-product GEMM dispatcher.
//
// Compiled and run by symmetrix/test/test_foundation_fp16x3_gemm.py. It
// drives the production dispatcher directly on an sm_80 device, compares every
// served shape family against cuBLAS FP32 on the same operands, and exercises
// the in-kernel range guard. Exit code 77 means no sm_80 device was present.

#include "foundation_fp16x3_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using symmetrix::foundation_fp16x3::Product;
using symmetrix::foundation_fp16x3::launch;
using symmetrix::foundation_fp16x3::reset_status;

namespace {

void cuda_check(cudaError_t error, const char* what)
{
    if (error != cudaSuccess)
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(error));
}

void cublas_check(cublasStatus_t status, const char* what)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed");
}

struct CaseResult {
    std::string name;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel = 0.0;
};

void reference_gemm(
    cublasHandle_t handle, const Product& product, bool transpose_weights,
    float* reference)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // The route product is row-major C[m,n] = A[m,k] * op(W). cuBLAS is
    // column-major, so compute its transpose C^T[n,m]. For plain weights the
    // stored W(k,n) is already W^T(n,k) column-major; for transposed weights
    // the stored W(n,k) row-major is W^T(k,n) column-major and op=T yields W.
    const cublasOperation_t weight_op =
        transpose_weights ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublas_check(cublasSgemm(handle, weight_op, CUBLAS_OP_N,
        product.n, product.m, product.k, &alpha,
        product.b, product.ldb, product.a, product.lda, &beta,
        reference, product.ldc), "cublasSgemm");
}

CaseResult run_case(
    cublasHandle_t handle, const char* name, int m, int n, int k,
    bool transpose_weights, int ldc, unsigned seed)
{
    const int lda = k;
    const int ldb = transpose_weights ? k : n;
    const std::size_t a_count = static_cast<std::size_t>(m) * lda;
    const std::size_t b_count = transpose_weights
        ? static_cast<std::size_t>(n) * ldb
        : static_cast<std::size_t>(k) * ldb;
    const std::size_t c_count = static_cast<std::size_t>(m) * ldc;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> distribution(-2.0f, 2.0f);
    std::vector<float> host_a(a_count), host_b(b_count);
    for (float& value : host_a) value = distribution(rng);
    for (float& value : host_b) value = distribution(rng);

    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    float *device_ref = nullptr;
    cuda_check(cudaMalloc(&device_a, a_count * sizeof(float)), "A alloc");
    cuda_check(cudaMalloc(&device_b, b_count * sizeof(float)), "B alloc");
    cuda_check(cudaMalloc(&device_c, c_count * sizeof(float)), "C alloc");
    cuda_check(cudaMalloc(&device_ref, c_count * sizeof(float)), "ref alloc");
    cuda_check(cudaMemcpy(device_a, host_a.data(),
        a_count * sizeof(float), cudaMemcpyHostToDevice), "A copy");
    cuda_check(cudaMemcpy(device_b, host_b.data(),
        b_count * sizeof(float), cudaMemcpyHostToDevice), "B copy");
    cuda_check(cudaMemset(device_c, 0, c_count * sizeof(float)), "C zero");
    cuda_check(cudaMemset(device_ref, 0, c_count * sizeof(float)), "ref zero");

    int* status = nullptr;
    cuda_check(cudaMalloc(&status, sizeof(int)), "status alloc");
    cuda_check(cudaMemset(status, 0, sizeof(int)), "status zero");

    const Product product{
        m, n, k, device_a, lda, device_b, ldb, device_c, ldc};
    if (!launch(product, transpose_weights, nullptr, status, 1))
        throw std::runtime_error(
            std::string("dispatcher declined served case ") + name);
    reference_gemm(handle, product, transpose_weights, device_ref);
    cuda_check(cudaDeviceSynchronize(), "case synchronize");

    int host_status = 0;
    cuda_check(cudaMemcpy(&host_status, status, sizeof(int),
        cudaMemcpyDeviceToHost), "status copy");
    if (host_status != 0)
        throw std::runtime_error(
            std::string("unexpected range violation in case ") + name);

    std::vector<float> host_c(c_count), host_ref(c_count);
    cuda_check(cudaMemcpy(host_c.data(), device_c,
        c_count * sizeof(float), cudaMemcpyDeviceToHost), "C copy");
    cuda_check(cudaMemcpy(host_ref.data(), device_ref,
        c_count * sizeof(float), cudaMemcpyDeviceToHost), "ref copy");

    CaseResult result{name, 0.0, 0.0, 0.0};
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const std::size_t index =
                static_cast<std::size_t>(row) * ldc + col;
            const double fused = host_c[index];
            const double ref = host_ref[index];
            if (!std::isfinite(fused))
                throw std::runtime_error(
                    std::string("non-finite fused output in case ") + name);
            const double diff = std::fabs(fused - ref);
            if (diff > result.max_abs) result.max_abs = diff;
            if (std::fabs(ref) > result.max_ref) result.max_ref = std::fabs(ref);
        }
    }
    result.rel = result.max_ref > 0.0
        ? result.max_abs / result.max_ref : result.max_abs;
    // The three-product split keeps FP32-class accuracy: the measured
    // per-product maxima on real operands are <= 5.5e-6 absolute. A uniform
    // [-2,2] operands case at k <= 128 stays within 1e-5 relative.
    const double tolerance = 2.0e-5 * std::max(1.0, result.max_ref);
    if (result.max_abs > tolerance)
        throw std::runtime_error(
            std::string("case ") + name + " differs from cuBLAS FP32: max_abs="
            + std::to_string(result.max_abs) + " max_ref="
            + std::to_string(result.max_ref) + " rel="
            + std::to_string(result.rel));

    cuda_check(cudaFree(device_a), "A free");
    cuda_check(cudaFree(device_b), "B free");
    cuda_check(cudaFree(device_c), "C free");
    cuda_check(cudaFree(device_ref), "ref free");
    cuda_check(cudaFree(status), "status free");
    return result;
}

int run_range_case(
    cublasHandle_t handle, const char* name, int m, int n, int k,
    bool transpose_weights, int ldc, float fault, bool fault_weights,
    int expected_code, bool expect_served)
{
    const int lda = k;
    const int ldb = transpose_weights ? k : n;
    const std::size_t a_count = static_cast<std::size_t>(m) * lda;
    const std::size_t b_count = transpose_weights
        ? static_cast<std::size_t>(n) * ldb
        : static_cast<std::size_t>(k) * ldb;
    const std::size_t c_count = static_cast<std::size_t>(m) * ldc;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> host_a(a_count), host_b(b_count);
    for (float& value : host_a) value = distribution(rng);
    for (float& value : host_b) value = distribution(rng);
    std::vector<float>* target = fault_weights ? &host_b : &host_a;
    const std::size_t original_index = 7 % target->size();
    const float original = (*target)[original_index];
    (*target)[original_index] = fault;

    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    int* status = nullptr;
    cuda_check(cudaMalloc(&device_a, a_count * sizeof(float)), "A alloc");
    cuda_check(cudaMalloc(&device_b, b_count * sizeof(float)), "B alloc");
    cuda_check(cudaMalloc(&device_c, c_count * sizeof(float)), "C alloc");
    cuda_check(cudaMalloc(&status, sizeof(int)), "status alloc");
    cuda_check(cudaMemcpy(device_a, host_a.data(),
        a_count * sizeof(float), cudaMemcpyHostToDevice), "A copy");
    cuda_check(cudaMemcpy(device_b, host_b.data(),
        b_count * sizeof(float), cudaMemcpyHostToDevice), "B copy");
    cuda_check(cudaMemset(device_c, 0, c_count * sizeof(float)), "C zero");
    cuda_check(cudaMemset(status, 0, sizeof(int)), "status zero");

    const Product product{
        m, n, k, device_a, lda, device_b, ldb, device_c, ldc};
    if (!launch(product, transpose_weights, nullptr, status, expected_code))
        throw std::runtime_error(std::string("range case declined: ") + name);
    cuda_check(cudaDeviceSynchronize(), "range synchronize");

    int host_status = 0;
    cuda_check(cudaMemcpy(&host_status, status, sizeof(int),
        cudaMemcpyDeviceToHost), "status copy");
    if (!expect_served && host_status != expected_code)
        throw std::runtime_error(
            std::string("range case ") + name + " recorded status "
            + std::to_string(host_status) + ", expected "
            + std::to_string(expected_code));
    if (expect_served && host_status != 0)
        throw std::runtime_error(
            std::string("range case ") + name + " unexpectedly recorded "
            + std::to_string(host_status));

    if (expect_served) {
        std::vector<float> host_c(c_count), host_ref(c_count);
        cuda_check(cudaMemcpy(host_c.data(), device_c,
            c_count * sizeof(float), cudaMemcpyDeviceToHost), "C copy");
        float* device_ref = nullptr;
        cuda_check(cudaMalloc(&device_ref, c_count * sizeof(float)),
            "ref alloc");
        cuda_check(cudaMemset(device_ref, 0, c_count * sizeof(float)),
            "ref zero");
        reference_gemm(handle, product, transpose_weights, device_ref);
        cuda_check(cudaMemcpy(host_ref.data(), device_ref,
            c_count * sizeof(float), cudaMemcpyDeviceToHost), "ref copy");
        cuda_check(cudaFree(device_ref), "ref free");
        for (int row = 0; row < m; ++row)
            for (int col = 0; col < n; ++col) {
                const std::size_t index =
                    static_cast<std::size_t>(row) * ldc + col;
                if (!std::isfinite(host_c[index]))
                    throw std::runtime_error(
                        std::string("range case ") + name
                        + " produced a non-finite output");
                const double ref = host_ref[index];
                if (std::fabs(host_c[index] - ref)
                        > 2.0e-5 * std::max(1.0, std::fabs(ref)))
                    throw std::runtime_error(
                        std::string("range case ") + name
                        + " differs from cuBLAS FP32");
            }
    }

    // Re-zero through the production reset helper and verify the next call
    // runs on the same status word.
    reset_status(status, nullptr);
    cuda_check(cudaDeviceSynchronize(), "reset synchronize");
    (*target)[original_index] = original;
    cuda_check(cudaMemcpy(device_a, host_a.data(),
        a_count * sizeof(float), cudaMemcpyHostToDevice), "A restore");
    cuda_check(cudaMemcpy(device_b, host_b.data(),
        b_count * sizeof(float), cudaMemcpyHostToDevice), "B restore");
    if (!launch(product, transpose_weights, nullptr, status, expected_code))
        throw std::runtime_error(
            std::string("recovery call declined: ") + name);
    cuda_check(cudaDeviceSynchronize(), "recovery synchronize");
    cuda_check(cudaMemcpy(&host_status, status, sizeof(int),
        cudaMemcpyDeviceToHost), "recovery status copy");
    if (host_status != 0)
        throw std::runtime_error(
            std::string("recovery call after ") + name + " recorded status "
            + std::to_string(host_status));

    cuda_check(cudaFree(device_a), "A free");
    cuda_check(cudaFree(device_b), "B free");
    cuda_check(cudaFree(device_c), "C free");
    cuda_check(cudaFree(status), "status free");
    return 0;
}

} // namespace

int main()
{
    int visible_devices = 0;
    const cudaError_t count_error = cudaGetDeviceCount(&visible_devices);
    if (count_error != cudaSuccess || visible_devices <= 0) {
        std::fprintf(stderr, "no CUDA device present (%s)\n",
            cudaGetErrorString(count_error));
        return 77;
    }
    int major = 0, minor = 0;
    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, 0), "cc major");
    cuda_check(cudaDeviceGetAttribute(
        &minor, cudaDevAttrComputeCapabilityMinor, 0), "cc minor");
    if (major != 8 || minor != 0) {
        std::fprintf(stderr,
            "no sm_80 device present (visible device 0 is sm_%d%d)\n",
            major, minor);
        return 77;
    }
    if (!symmetrix::foundation_fp16x3::device_supported()) {
        std::fprintf(stderr, "sm_80 device did not report kernel support\n");
        return 1;
    }
    symmetrix::foundation_fp16x3::require_supported();

    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }

    try {
        // Served shape families: plain and transposed weights, exact and
        // non-exact k chunks, tiled and partial output extents, packed and
        // padded output strides.
        const CaseResult cases[] = {
            run_case(handle, "plain_exact", 64, 128, 64, false, 128, 11),
            run_case(handle, "plain_partial", 33, 64, 36, false, 66, 12),
            run_case(handle, "plain_small", 17, 8, 4, false, 8, 13),
            run_case(handle, "transposed_exact", 64, 128, 64, true, 130, 14),
            run_case(handle, "transposed_partial", 33, 62, 36, true, 62, 15),
            run_case(handle, "transposed_small", 17, 6, 4, true, 6, 16),
        };
        for (const CaseResult& result : cases) {
            std::printf(
                "case=%s max_abs=%.9g max_ref=%.9g rel=%.9g\n",
                result.name.c_str(), result.max_abs, result.max_ref,
                result.rel);
        }

        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        // Range guard on every read site: input (As), plain weights (Atnr)
        // and transposed weights (Atn).
        run_range_case(handle, "input_overflow_plain", 33, 64, 36,
            false, 64, 70000.0f, false, 7, false);
        run_range_case(handle, "input_plus_inf_plain", 33, 64, 36,
            false, 64, inf, false, 7, false);
        run_range_case(handle, "input_nan_plain", 33, 64, 36,
            false, 64, nan, false, 7, false);
        run_range_case(handle, "input_exact_65504_plain", 33, 64, 36,
            false, 64, 65504.0f, false, 7, false);
        run_range_case(handle, "input_65503_served_plain", 33, 64, 36,
            false, 64, 65503.0f, false, 7, true);
        run_range_case(handle, "weights_overflow_plain", 33, 64, 36,
            false, 64, 70000.0f, true, 7, false);
        run_range_case(handle, "input_overflow_transposed", 33, 62, 36,
            true, 62, 70000.0f, false, 7, false);
        run_range_case(handle, "weights_overflow_transposed", 33, 62, 36,
            true, 62, 70000.0f, true, 7, false);
        run_range_case(handle, "weights_plus_inf_transposed", 33, 62, 36,
            true, 62, inf, true, 7, false);
        run_range_case(handle, "weights_nan_plain", 33, 64, 36,
            false, 64, nan, true, 7, false);
        run_range_case(handle, "weights_exact_65504_plain", 33, 64, 36,
            false, 64, 65504.0f, true, 7, false);
        run_range_case(handle, "weights_65503_served_transposed", 33, 62, 36,
            true, 62, 65503.0f, true, 7, true);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        cublasDestroy(handle);
        return 1;
    }
    cublasDestroy(handle);
    std::printf("all foundation fp16x3 gemm checks passed\n");
    return 0;
}
