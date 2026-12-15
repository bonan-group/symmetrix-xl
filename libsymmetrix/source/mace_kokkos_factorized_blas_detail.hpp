#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

// TODO: remove some of these headers?
#include "KokkosBatched_Util.hpp"
#include "KokkosBlas.hpp"
#include "KokkosBatched_Gemm_Decl.hpp"
#include "KokkosBlas_tpl_spec.hpp"
#if defined(KOKKOS_ENABLE_HIP) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <rocblas/rocblas.h>
#endif
#if defined(KOKKOS_ENABLE_CUDA) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
#include <cuda_runtime_api.h>
#endif
#include "nlohmann/json.hpp"
#include "sphericart.hpp"
#include "sphericart_cuda.hpp"
#include "spherical_harmonic_device.hpp"

#include "tools_kokkos.hpp"
#include "mace_kokkos.hpp"
#include "device_backend.hpp"
#include "mace_device_backend.hpp"
#include "factorized_blas.hpp"

struct FactorizedBlasContext {
    std::size_t launch_count = 0;
    std::size_t stream_bind_count = 0;
    // Controls owns the evaluator-side policy.  The CUDA small-GEMM path is
    // never selected for the established direct implementation by default.
    bool direct_foundation_enabled = false;
    // Counts are explicit: planned descriptors are candidates for a future
    // backend, custom launches are actual kernel launches, and fallback
    // descriptors/calls are work executed by cuBLAS.
    std::size_t cuda_small_gemm_planned_descriptor_count = 0;
    std::size_t cuda_small_gemm_custom_launch_count = 0;
    std::size_t cuda_small_gemm_cublas_fallback_descriptor_count = 0;
    std::size_t cuda_small_gemm_cublas_fallback_call_count = 0;
    const char* last_cuda_small_gemm_backend = "unselected";

    void record_launch() noexcept { launch_count += 1; }
    void record_stream_binding() noexcept { stream_bind_count += 1; }
#if defined(KOKKOS_ENABLE_CUDA) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
    template<typename Precision>
    struct BatchedPointerArrays {
        std::vector<const Precision*> a;
        std::vector<const Precision*> b;
        std::vector<Precision*> c;
        const Precision** device_a = nullptr;
        const Precision** device_b = nullptr;
        Precision** device_c = nullptr;
        std::size_t device_capacity = 0;

        void release_device()
        {
            static_cast<void>(cudaFree(device_a));
            static_cast<void>(cudaFree(device_b));
            static_cast<void>(cudaFree(device_c));
            device_a = nullptr;
            device_b = nullptr;
            device_c = nullptr;
            device_capacity = 0;
        }
    };

    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    int cuda_small_gemm_target_device = -1;
    bool cuda_small_gemm_target_checked = false;
    bool cuda_small_gemm_target_qualified = false;
    BatchedPointerArrays<float> float_pointer_arrays;
    BatchedPointerArrays<double> double_pointer_arrays;

    ~FactorizedBlasContext()
    {
        float_pointer_arrays.release_device();
        double_pointer_arrays.release_device();
        if (handle != nullptr)
            cublasDestroy(handle);
    }

    void ensure_bound(cudaStream_t requested_stream)
    {
        if (handle != nullptr) {
            if (stream != requested_stream)
                throw std::runtime_error(
                    "Execution R1 execution stream changed after cuBLAS preparation.");
            return;
        }
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasCreate(&handle));
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
            cublasSetStream(handle, requested_stream));
        stream = requested_stream;
        record_stream_binding();
    }

    template<typename Precision>
    BatchedPointerArrays<Precision>& batched_pointer_arrays()
    {
        if constexpr (std::is_same_v<Precision,float>)
            return float_pointer_arrays;
        else
            return double_pointer_arrays;
    }

    template<typename Precision>
    void prepare_batched_pointer_arrays(
        const Precision* a,
        const std::int64_t stride_a,
        const Precision* b,
        const std::int64_t stride_b,
        Precision* c,
        const std::int64_t stride_c,
        const std::int32_t batch_count)
    {
        auto& pointers = batched_pointer_arrays<Precision>();
        const auto count = static_cast<std::size_t>(batch_count);
        pointers.a.resize(count);
        pointers.b.resize(count);
        pointers.c.resize(count);
        for (std::size_t i=0; i<count; ++i) {
            const auto index = static_cast<std::int64_t>(i);
            pointers.a[i] = a + static_cast<std::ptrdiff_t>(index*stride_a);
            pointers.b[i] = b + static_cast<std::ptrdiff_t>(index*stride_b);
            pointers.c[i] = c + static_cast<std::ptrdiff_t>(index*stride_c);
        }
        if (pointers.device_capacity < count) {
            if (stream != nullptr && cudaStreamSynchronize(stream) != cudaSuccess)
                throw std::runtime_error(
                    "CUDA synchronization failed before resizing cuBLAS pointer arrays.");
            pointers.release_device();
            const auto bytes = count*sizeof(const Precision*);
            const auto output_bytes = count*sizeof(Precision*);
            if (cudaMalloc(
                    reinterpret_cast<void**>(&pointers.device_a), bytes)
                    != cudaSuccess
                || cudaMalloc(
                    reinterpret_cast<void**>(&pointers.device_b), bytes)
                    != cudaSuccess
                || cudaMalloc(
                    reinterpret_cast<void**>(&pointers.device_c), output_bytes)
                    != cudaSuccess) {
                pointers.release_device();
                throw std::runtime_error(
                    "CUDA allocation failed for cuBLAS pointer arrays.");
            }
            pointers.device_capacity = count;
        }
        if (cudaMemcpyAsync(
                pointers.device_a, pointers.a.data(),
                count*sizeof(const Precision*), cudaMemcpyHostToDevice, stream)
                != cudaSuccess
            || cudaMemcpyAsync(
                pointers.device_b, pointers.b.data(),
                count*sizeof(const Precision*), cudaMemcpyHostToDevice, stream)
                != cudaSuccess
            || cudaMemcpyAsync(
                pointers.device_c, pointers.c.data(),
                count*sizeof(Precision*), cudaMemcpyHostToDevice, stream)
                != cudaSuccess)
            throw std::runtime_error(
                "CUDA upload failed for cuBLAS pointer arrays.");
    }
#endif
#if defined(KOKKOS_ENABLE_HIP) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
    rocblas_handle hip_handle = nullptr;
    hipStream_t hip_stream = nullptr;
    int hip_device = -1;

    ~FactorizedBlasContext()
    {
        if (hip_handle != nullptr) {
            int previous = -1;
            static_cast<void>(hipGetDevice(&previous));
            if (hip_device >= 0)
                static_cast<void>(hipSetDevice(hip_device));
            static_cast<void>(rocblas_destroy_handle(hip_handle));
            if (previous >= 0 && previous != hip_device)
                static_cast<void>(hipSetDevice(previous));
        }
    }

    void ensure_bound(hipStream_t requested_stream, int requested_device)
    {
        if (hip_handle != nullptr) {
            if (hip_stream != requested_stream || hip_device != requested_device)
                throw std::runtime_error(
                    "Execution R1 HIP execution stream or device changed after rocBLAS preparation.");
            return;
        }
        symmetrix::execution::HipDeviceGuard device_guard(requested_device);
        if (rocblas_create_handle(&hip_handle) != rocblas_status_success)
            throw std::runtime_error("Could not create and bind the Execution rocBLAS handle.");
        hip_device = requested_device;
        if (rocblas_set_stream(hip_handle, requested_stream)
            != rocblas_status_success) {
            static_cast<void>(rocblas_destroy_handle(hip_handle));
            hip_handle = nullptr;
            hip_device = -1;
            throw std::runtime_error(
                "Could not create and bind the Execution rocBLAS handle.");
        }
        hip_stream = requested_stream;
        record_stream_binding();
    }
#endif
};

#if defined(KOKKOS_ENABLE_CUDA) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
inline cublasOperation_t execution_cublas_operation(
    const FactorizedBlasTranspose transpose)
{
    return transpose == FactorizedBlasTranspose::none ? CUBLAS_OP_N : CUBLAS_OP_T;
}

inline bool execution_cublas_sync_check_enabled()
{
    const char* synchronize = std::getenv("SYMMETRIX_CUBLAS_SYNC_CHECK");
    return synchronize != nullptr
        && (synchronize[0] == '1' || synchronize[0] == 't'
            || synchronize[0] == 'T' || synchronize[0] == 'y'
            || synchronize[0] == 'Y');
}

inline void check_execution_cuda_stream(
    const cudaStream_t stream,
    const char* operation,
    const bool before_call = true)
{
    const bool synchronize_stream = execution_cublas_sync_check_enabled();
    if (!before_call && !synchronize_stream)
        return;
    const cudaError_t status = synchronize_stream
        ? cudaStreamSynchronize(stream) : cudaPeekAtLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(
            std::string(operation)+" encountered a CUDA stream error "
            +(before_call ? "before" : "after")+" cuBLAS: "
            +cudaGetErrorString(status));
}

inline bool execution_cuda_small_gemm_target_qualified(
    FactorizedBlasContext& blas)
{
    int device = -1;
    const auto get_device_status = cudaGetDevice(&device);
    if (get_device_status != cudaSuccess)
        throw std::runtime_error(
            "Could not query the CUDA device for the small GEMM backend: "
            +std::string(cudaGetErrorString(get_device_status)));
    if (blas.cuda_small_gemm_target_checked
        && blas.cuda_small_gemm_target_device == device)
        return blas.cuda_small_gemm_target_qualified;

    int major = 0;
    int minor = 0;
    const auto major_status = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device);
    const auto minor_status = cudaDeviceGetAttribute(
        &minor, cudaDevAttrComputeCapabilityMinor, device);
    if (major_status != cudaSuccess || minor_status != cudaSuccess)
        throw std::runtime_error(
            "Could not query CUDA compute capability for the small GEMM "
            "backend.");
    blas.cuda_small_gemm_target_device = device;
    blas.cuda_small_gemm_target_checked = true;
    // This initial admission is intentionally narrower than instruction
    // compatibility: only the profiled RTX 5090 target is qualified.  Other
    // CUDA devices retain the cuBLAS fallback until separately benchmarked.
    blas.cuda_small_gemm_target_qualified = major == 12 && minor == 0;
    return blas.cuda_small_gemm_target_qualified;
}

static __global__ void execution_cuda_small_gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    const int m,
    const int n,
    const int k,
    const int leading_a,
    const int leading_b,
    const int leading_c,
    const long long stride_a,
    const long long stride_b,
    const long long stride_c,
    const int batch_count,
    const float alpha,
    const float beta,
    const bool transpose_a,
    const bool transpose_b,
    const int tiles_n)
{
    constexpr int tile = 16;
    __shared__ float tile_a[tile][tile];
    __shared__ float tile_b[tile][tile];

    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= batch_count)
        return;
    const int tile_id = static_cast<int>(blockIdx.x);
    const int tile_row = tile_id/tiles_n;
    const int tile_column = tile_id%tiles_n;
    const int row = tile_row*tile+static_cast<int>(threadIdx.y);
    const int column = tile_column*tile+static_cast<int>(threadIdx.x);
    const long long a_base = static_cast<long long>(batch)*stride_a;
    const long long b_base = static_cast<long long>(batch)*stride_b;
    const long long c_base = static_cast<long long>(batch)*stride_c;
    float accumulator_00 = 0.0f;
    float accumulator_10 = 0.0f;

    for (int k_begin=0; k_begin<k; k_begin+=tile) {
        for (int row_offset=0; row_offset<tile; row_offset+=8) {
            const int a_row = tile_row*tile
                +static_cast<int>(threadIdx.y)+row_offset;
            const int a_column = k_begin+static_cast<int>(threadIdx.x);
            if (a_row<m && a_column<k) {
                const long long offset = transpose_a
                    ? static_cast<long long>(a_column)
                        +static_cast<long long>(leading_a)*a_row
                    : static_cast<long long>(a_row)
                        +static_cast<long long>(leading_a)*a_column;
                tile_a[static_cast<int>(threadIdx.y)+row_offset]
                    [threadIdx.x] = a[a_base+offset];
            } else {
                tile_a[static_cast<int>(threadIdx.y)+row_offset]
                    [threadIdx.x] = 0.0f;
            }

            const int b_row = k_begin+static_cast<int>(threadIdx.y)+row_offset;
            if (b_row<k && column<n) {
                const long long offset = transpose_b
                    ? static_cast<long long>(column)
                        +static_cast<long long>(leading_b)*b_row
                    : static_cast<long long>(b_row)
                        +static_cast<long long>(leading_b)*column;
                tile_b[static_cast<int>(threadIdx.y)+row_offset]
                    [threadIdx.x] = b[b_base+offset];
            } else {
                tile_b[static_cast<int>(threadIdx.y)+row_offset]
                    [threadIdx.x] = 0.0f;
            }
        }
        __syncthreads();

        const int valid_k = k-k_begin < tile ? k-k_begin : tile;
        for (int q=0; q<valid_k; ++q)
        {
            const float b0 = tile_b[q][threadIdx.x];
            accumulator_00 += tile_a[threadIdx.y][q]*b0;
            accumulator_10 += tile_a[static_cast<int>(threadIdx.y)+8][q]*b0;
        }
        __syncthreads();
    }

    const int row_0 = row;
    const int row_1 = row+8;
    if (row_0<m && column<n) {
        const long long offset = c_base
            +static_cast<long long>(row_0)
                +static_cast<long long>(leading_c)*column;
        c[offset] = beta == 0.0f
            ? alpha*accumulator_00 : alpha*accumulator_00+beta*c[offset];
    }
    if (row_1<m && column<n) {
        const long long offset = c_base
            +static_cast<long long>(row_1)
                +static_cast<long long>(leading_c)*column;
        c[offset] = beta == 0.0f
            ? alpha*accumulator_10 : alpha*accumulator_10+beta*c[offset];
    }
}

inline void launch_execution_cuda_small_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::Cuda& execution_space,
    const FactorizedStridedBatchedGemmDescriptor& descriptor,
    const float* a,
    const float* b,
    float* c,
    const char* operation)
{
    constexpr int tile = 16;
    const int tiles_m = (descriptor.m+tile-1)/tile;
    const int tiles_n = (descriptor.n+tile-1)/tile;
    const auto total_tiles = tiles_m*tiles_n;
    check_execution_cuda_stream(execution_space.cuda_stream(), operation);
    execution_cuda_small_gemm_kernel<<<
        dim3(static_cast<unsigned>(total_tiles),
             static_cast<unsigned>(descriptor.batch_count), 1),
        dim3(tile, tile/2, 1), 0, execution_space.cuda_stream()>>>(
        a, b, c, descriptor.m, descriptor.n, descriptor.k,
        descriptor.leading_a, descriptor.leading_b, descriptor.leading_c,
        static_cast<long long>(descriptor.stride_a),
        static_cast<long long>(descriptor.stride_b),
        static_cast<long long>(descriptor.stride_c), descriptor.batch_count,
        static_cast<float>(descriptor.alpha),
        static_cast<float>(descriptor.beta),
        descriptor.transpose_a == FactorizedBlasTranspose::transpose,
        descriptor.transpose_b == FactorizedBlasTranspose::transpose,
        tiles_n);
    check_execution_cuda_stream(execution_space.cuda_stream(), operation, false);
    ++blas.cuda_small_gemm_custom_launch_count;
    blas.last_cuda_small_gemm_backend = "custom";
}

template<typename Precision>
void launch_execution_strided_batched_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::Cuda& execution_space,
    const FactorizedStridedBatchedGemmDescriptor& descriptor,
    const Precision* a,
    const Precision* b,
    Precision* c,
    const char* operation)
{
    blas.ensure_bound(execution_space.cuda_stream());
    blas.record_launch();
    const auto regular_admission = admit_cuda_fp32_small_gemm(descriptor);
    const auto shared_weight_admission =
        admit_cuda_fp32_shared_weight_small_gemm(descriptor);
    const auto admission = regular_admission.admitted()
        ? regular_admission : shared_weight_admission;
    if constexpr (std::is_same_v<Precision,float>) {
        if (blas.direct_foundation_enabled && admission.admitted()
            && execution_cuda_small_gemm_target_qualified(blas)) {
            blas.cuda_small_gemm_planned_descriptor_count +=
                static_cast<std::size_t>(descriptor.batch_count);
            launch_execution_cuda_small_gemm(
                blas, execution_space, descriptor, a, b, c, operation);
            return;
        }
    }
    if (blas.direct_foundation_enabled && admission.admitted())
        blas.cuda_small_gemm_planned_descriptor_count +=
            static_cast<std::size_t>(descriptor.batch_count);
    blas.cuda_small_gemm_cublas_fallback_descriptor_count +=
        static_cast<std::size_t>(std::max(descriptor.batch_count, 0));
    ++blas.cuda_small_gemm_cublas_fallback_call_count;
    blas.last_cuda_small_gemm_backend = "cublas-fallback";
    const Precision alpha = static_cast<Precision>(descriptor.alpha);
    const Precision beta = static_cast<Precision>(descriptor.beta);
    const auto operation_a = execution_cublas_operation(descriptor.transpose_a);
    const auto operation_b = execution_cublas_operation(descriptor.transpose_b);
    // A single batch matrix is the plain GEMM: the strided entry point is only
    // needed when a stride selects among batch matrices, and the flattened A1
    // route calls this with one packed operand per hidden degree.  The strides
    // are ignored for a single matrix, so the two entry points compute the same
    // product from the same leading dimensions.
    if (descriptor.batch_count == 1) {
        if constexpr (std::is_same_v<Precision,float>) {
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSgemm(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a,
                b, descriptor.leading_b,
                &beta, c, descriptor.leading_c));
        } else {
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDgemm(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a,
                b, descriptor.leading_b,
                &beta, c, descriptor.leading_c));
        }
        return;
    }
    if (descriptor.batch_count > 1
        && (descriptor.stride_a == 0 || descriptor.stride_b == 0
            || descriptor.stride_c == 0)) {
        blas.prepare_batched_pointer_arrays(
            a, descriptor.stride_a, b, descriptor.stride_b, c,
            descriptor.stride_c, descriptor.batch_count);
        auto& pointers = blas.batched_pointer_arrays<Precision>();
        check_execution_cuda_stream(
            execution_space.cuda_stream(), operation);
        const auto a_array = pointers.device_a;
        const auto b_array = pointers.device_b;
        auto c_array = pointers.device_c;
        if constexpr (std::is_same_v<Precision,float>) {
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSgemmBatched(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a_array, descriptor.leading_a,
                b_array, descriptor.leading_b,
                &beta, c_array, descriptor.leading_c,
                descriptor.batch_count));
        } else {
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDgemmBatched(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a_array, descriptor.leading_a,
                b_array, descriptor.leading_b,
                &beta, c_array, descriptor.leading_c,
                descriptor.batch_count));
        }
        check_execution_cuda_stream(
            execution_space.cuda_stream(), operation, false);
        return;
    }
    check_execution_cuda_stream(
        execution_space.cuda_stream(), operation);
    if constexpr (std::is_same_v<Precision,float>) {
        if (descriptor.batch_count == 1)
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSgemm(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a, b, descriptor.leading_b,
                &beta, c, descriptor.leading_c));
        else
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSgemmStridedBatched(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a, descriptor.stride_a,
                b, descriptor.leading_b, descriptor.stride_b,
                &beta, c, descriptor.leading_c, descriptor.stride_c,
                descriptor.batch_count));
    } else {
        if (descriptor.batch_count == 1)
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDgemm(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a, b, descriptor.leading_b,
                &beta, c, descriptor.leading_c));
        else
            KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDgemmStridedBatched(
                blas.handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a, descriptor.stride_a,
                b, descriptor.leading_b, descriptor.stride_b,
                &beta, c, descriptor.leading_c, descriptor.stride_c,
                descriptor.batch_count));
    }
    check_execution_cuda_stream(
        execution_space.cuda_stream(), operation, false);
}

// Kokkos stores the A1 matrices in row-major LayoutRight views, whereas the
// cuBLAS and rocBLAS APIs consume column-major matrices.  Transposing the
// product on the BLAS side lets us retain the existing storage without packing
// each node:
//   C_row = A_row * B_row  =>  C_col^T = B_row^T * A_row^T.
// The shared launcher consumes column-major descriptors and owns custom-kernel
// admission plus the cuBLAS fallback, so this helper only performs the layout
// reversal and preserves the existing row-major storage.
template<typename Precision>
void launch_execution_row_major_strided_batched_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::Cuda& execution_space,
    const Precision* a_row,
    const Precision* b_row,
    Precision* c_row,
    const std::int32_t rows,
    const std::int32_t inner,
    const std::int32_t columns,
    const std::int64_t stride_a,
    const std::int64_t stride_b,
    const std::int64_t stride_c,
    const std::int32_t batch_count,
    const char* operation)
{
    if (rows <= 0 || inner <= 0 || columns <= 0 || batch_count <= 0)
        return;
    // C^T (columns x rows) = B^T (columns x inner) * A^T (inner x rows).
    const FactorizedStridedBatchedGemmDescriptor descriptor{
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
        batch_count,
        1.0,
        0.0,
    };
    launch_execution_strided_batched_gemm(
        blas, execution_space, descriptor,
        b_row, a_row, c_row, operation);
}

template <typename Precision, typename StateView>
void execution_strided_batched_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::Cuda& execution_space,
    Kokkos::View<Precision**,Kokkos::LayoutRight> radial,
    StateView state,
    Kokkos::View<Precision**,Kokkos::LayoutRight> coupling,
    int batch,
    int degree,
    int embedding,
    int columns,
    int state_columns,
    int coupling_columns)
{
    const auto descriptor = make_execution_reverse_gemm_descriptor<Precision>(
        batch, degree, embedding, columns, state_columns, coupling_columns);
    launch_execution_strided_batched_gemm(
        blas, execution_space, descriptor,
        state.data(), radial.data(), coupling.data(),
        "Execution strided batched GEMM");
}

template <typename Precision, typename AggregateView>
void execution_strided_batched_forward_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::Cuda& execution_space,
    Kokkos::View<Precision**,Kokkos::LayoutRight> radial,
    Kokkos::View<Precision**,Kokkos::LayoutRight> coupling,
    AggregateView aggregate,
    int batch,
    int degree,
    int embedding,
    int columns,
    int maximum_columns)
{
    const auto descriptor = make_execution_forward_gemm_descriptor<Precision>(
        batch, degree, embedding, columns, maximum_columns);
    launch_execution_strided_batched_gemm(
        blas, execution_space, descriptor,
        coupling.data(), radial.data(), aggregate.data(),
        "Execution forward strided batched GEMM");
}

#endif

#if defined(KOKKOS_ENABLE_HIP) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
inline void check_execution_rocblas(rocblas_status status, const char* operation)
{
    if (status != rocblas_status_success)
        throw std::runtime_error(
            std::string(operation)+" failed with rocBLAS status "
            +std::to_string(static_cast<int>(status)));
}

template<typename Precision>
void launch_execution_row_major_strided_batched_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::HIP& execution_space,
    const Precision* a_row,
    const Precision* b_row,
    Precision* c_row,
    const std::int32_t rows,
    const std::int32_t inner,
    const std::int32_t columns,
    const std::int64_t stride_a,
    const std::int64_t stride_b,
    const std::int64_t stride_c,
    const std::int32_t batch_count,
    const char* operation)
{
    if (rows <= 0 || inner <= 0 || columns <= 0 || batch_count <= 0)
        return;
    blas.ensure_bound(execution_space.hip_stream(), execution_space.hip_device());
    blas.record_launch();
    const Precision alpha = Precision(1);
    const Precision beta = Precision(0);
    // C^T (columns x rows) = B^T (columns x inner) * A^T (inner x rows).
    const auto status = [&] {
        if constexpr (std::is_same_v<Precision,float>)
            return rocblas_sgemm_strided_batched(
                blas.hip_handle, rocblas_operation_none, rocblas_operation_none,
                columns, rows, inner, &alpha,
                b_row, columns, static_cast<rocblas_stride>(stride_b),
                a_row, inner, static_cast<rocblas_stride>(stride_a),
                &beta, c_row, columns, static_cast<rocblas_stride>(stride_c),
                batch_count);
        else
            return rocblas_dgemm_strided_batched(
                blas.hip_handle, rocblas_operation_none, rocblas_operation_none,
                columns, rows, inner, &alpha,
                b_row, columns, static_cast<rocblas_stride>(stride_b),
                a_row, inner, static_cast<rocblas_stride>(stride_a),
                &beta, c_row, columns, static_cast<rocblas_stride>(stride_c),
                batch_count);
    }();
    check_execution_rocblas(status, operation);
}

inline rocblas_operation execution_rocblas_operation(
    const FactorizedBlasTranspose transpose)
{
    return transpose == FactorizedBlasTranspose::none
        ? rocblas_operation_none : rocblas_operation_transpose;
}

template<typename Precision>
void launch_execution_strided_batched_gemm(
    FactorizedBlasContext& blas,
    const Kokkos::HIP& execution_space,
    const FactorizedStridedBatchedGemmDescriptor& descriptor,
    const Precision* a,
    const Precision* b,
    Precision* c,
    const char* operation)
{
    blas.ensure_bound(execution_space.hip_stream(), execution_space.hip_device());
    blas.record_launch();
    const Precision alpha = static_cast<Precision>(descriptor.alpha);
    const Precision beta = static_cast<Precision>(descriptor.beta);
    const auto operation_a = execution_rocblas_operation(descriptor.transpose_a);
    const auto operation_b = execution_rocblas_operation(descriptor.transpose_b);
    const auto status = [&] {
        if constexpr (std::is_same_v<Precision,float>)
            return rocblas_sgemm_strided_batched(
                blas.hip_handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a,
                static_cast<rocblas_stride>(descriptor.stride_a),
                b, descriptor.leading_b,
                static_cast<rocblas_stride>(descriptor.stride_b),
                &beta, c, descriptor.leading_c,
                static_cast<rocblas_stride>(descriptor.stride_c),
                descriptor.batch_count);
        else
            return rocblas_dgemm_strided_batched(
                blas.hip_handle, operation_a, operation_b,
                descriptor.m, descriptor.n, descriptor.k, &alpha,
                a, descriptor.leading_a,
                static_cast<rocblas_stride>(descriptor.stride_a),
                b, descriptor.leading_b,
                static_cast<rocblas_stride>(descriptor.stride_b),
                &beta, c, descriptor.leading_c,
                static_cast<rocblas_stride>(descriptor.stride_c),
                descriptor.batch_count);
    }();
    check_execution_rocblas(status, operation);
}

template <typename Precision, typename StateView>
void execution_strided_batched_gemm(
    FactorizedBlasContext& blas, const Kokkos::HIP& execution_space,
    Kokkos::View<Precision**,Kokkos::LayoutRight> radial, StateView state,
    Kokkos::View<Precision**,Kokkos::LayoutRight> coupling, int batch,
    int degree, int embedding, int columns, int state_columns,
    int coupling_columns)
{
    const auto descriptor = make_execution_reverse_gemm_descriptor<Precision>(
        batch, degree, embedding, columns, state_columns, coupling_columns);
    launch_execution_strided_batched_gemm(
        blas, execution_space, descriptor,
        state.data(), radial.data(), coupling.data(),
        "Execution strided batched GEMM");
}

template <typename Precision, typename AggregateView>
void execution_strided_batched_forward_gemm(
    FactorizedBlasContext& blas, const Kokkos::HIP& execution_space,
    Kokkos::View<Precision**,Kokkos::LayoutRight> radial,
    Kokkos::View<Precision**,Kokkos::LayoutRight> coupling,
    AggregateView aggregate, int batch, int degree, int embedding, int columns,
    int maximum_columns)
{
    const auto descriptor = make_execution_forward_gemm_descriptor<Precision>(
        batch, degree, embedding, columns, maximum_columns);
    launch_execution_strided_batched_gemm(
        blas, execution_space, descriptor,
        coupling.data(), radial.data(), aggregate.data(),
        "Execution forward strided batched GEMM");
}
#endif

inline bool execution_a1_blas_enabled()
{
    // Keep the historical environment name as a compatibility alias for both
    // CUDA/cuBLAS and HIP/rocBLAS builds.
    const char* value = std::getenv("SYMMETRIX_A1_CUBLAS");
    if (value == nullptr || value[0] == '\0')
        return true;
    const std::string_view requested(value);
    return requested == "1" || requested == "true" || requested == "on";
}

inline bool execution_a1_flatten_enabled()
{
    const char* value = std::getenv("SYMMETRIX_A1_FLATTEN");
    if (value == nullptr || value[0] == '\0')
        return true;
    const std::string_view requested(value);
    return requested == "1" || requested == "true" || requested == "on";
}
