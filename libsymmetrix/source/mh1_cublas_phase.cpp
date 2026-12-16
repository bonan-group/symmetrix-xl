#include "mh1_cublas_phase.hpp"

#include "mh1_pipeline_abi.h"

#include <Kokkos_Macros.hpp>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
#define SYMMETRIX_MH1_CUBLAS 1
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SYMMETRIX_MH1_CUBLAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

#if defined(KOKKOS_ENABLE_HIP) && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#ifndef SYMMETRIX_MH1_ROCBLAS
#define SYMMETRIX_MH1_ROCBLAS 1
#endif
#include "mace_device_backend.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#endif

namespace symmetrix::execution {
namespace {

[[noreturn]] void refuse(std::string_view phase, const std::string& problem)
{
    throw std::invalid_argument(
        "MH1 cuBLAS phase '" + std::string(phase) + "' " + problem);
}

[[noreturn]] void unavailable(std::string_view phase)
{
#if defined(KOKKOS_ENABLE_HIP)
    const char* requirement = "requires a HIP build linked with rocBLAS";
#else
    const char* requirement = "requires a CUDA build linked with cuBLAS";
#endif
    throw std::runtime_error(
        "MH1 cuBLAS phase '" + std::string(phase) + "' " + requirement);
}

std::string_view armed_base(std::string_view suffix)
{
    const std::size_t wave = suffix.find("_wave");
    return wave == std::string_view::npos ? suffix : suffix.substr(0, wave);
}

struct ArmedPhase {
    std::string_view suffix;
    std::int32_t kind;
    std::array<std::int32_t, 3> bind;
    // Forward linear_2 is kind 3 when a wave finalizes its l=0 bias and kind 2
    // for a bias-free wave.
    bool bias_optional = false;
};

#define SYMMETRIX_MH1_FORWARD_BIND(a, c, b) \
    std::array<std::int32_t, 3>{ \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramForwardArgsV1, a)), \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramForwardArgsV1, c)), \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramForwardArgsV1, b))}
#define SYMMETRIX_MH1_REVERSE_BIND(a, c, b) \
    std::array<std::int32_t, 3>{ \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramReverseArgsV1, a)), \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramReverseArgsV1, c)), \
        static_cast<std::int32_t>(offsetof(SymmetrixMh1NodeProgramReverseArgsV1, b))}

// The closed armed set (master plan M1.2): the renderer emits exactly these
// kinds and operand fields; anything else in an artifact is forged.
const ArmedPhase forward_armed[] = {
    {"linear_1_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_FORWARD_BIND(messages, pre_gate, linear_parameters)},
    // Layer 1's residual GEMM opens its own row (beta 0, no epilogue) and the
    // register gate adds it last, so its C operand is `residual_output`;
    // layer 0 renders no residual GEMM phase.
    {"linear_res_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_FORWARD_BIND(up, residual_output, linear_parameters)},
    {"linear_2_gemm", mh1_phase_kind_cublas_epilogue,
        SYMMETRIX_MH1_FORWARD_BIND(gated, interaction_output, linear_parameters),
        true},
};
const ArmedPhase reverse_armed[] = {
    {"linear_2_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_REVERSE_BIND(
            interaction_adjoint, gated_adjoint, prepared_reverse_weights)},
    {"linear_res_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_REVERSE_BIND(
            pre_gate_adjoint, up_adjoint, prepared_reverse_weights)},
    {"linear_1_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_REVERSE_BIND(
            pre_gate_adjoint, message_adjoint, prepared_reverse_weights)},
    {"linear_up_gemm", mh1_phase_kind_cublas,
        SYMMETRIX_MH1_REVERSE_BIND(
            up_adjoint, up_input_adjoint, prepared_reverse_weights)},
};

#undef SYMMETRIX_MH1_FORWARD_BIND
#undef SYMMETRIX_MH1_REVERSE_BIND

#if defined(SYMMETRIX_MH1_CUBLAS)
[[noreturn]] void cublas_failure(
    std::string_view phase, const char* operation, cublasStatus_t status)
{
    throw std::runtime_error(
        "MH1 cuBLAS phase '" + std::string(phase) + "' " + operation
        + " failed: " + cublasGetStatusName(status));
}
#endif

#if defined(SYMMETRIX_MH1_ROCBLAS)
[[noreturn]] void rocblas_failure(
    std::string_view phase, const char* operation, rocblas_status status)
{
    throw std::runtime_error(
        "MH1 rocBLAS phase '" + std::string(phase) + "' " + operation
        + " failed with rocBLAS status "
        + std::to_string(static_cast<int>(status)));
}
#endif

} // namespace

std::vector<Mh1CublasDescriptor> mh1_cublas_descriptors(
    std::span<const std::byte> bytes, const std::int32_t kind,
    const std::string_view phase)
{
    if (bytes.empty() || bytes.size() % sizeof(Mh1CublasDescriptor) != 0)
        refuse(phase, "descriptor bytes are not whole FP32 descriptors");
    std::vector<Mh1CublasDescriptor> descriptors(
        bytes.size() / sizeof(Mh1CublasDescriptor));
    std::memcpy(descriptors.data(), bytes.data(), bytes.size());
    validate_mh1_cublas_descriptors(descriptors, kind, phase);
    return descriptors;
}

void validate_mh1_cublas_descriptors(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const std::int32_t kind, const std::string_view phase)
{
    if (kind != mh1_phase_kind_cublas && kind != mh1_phase_kind_cublas_epilogue)
        refuse(phase, "kind " + std::to_string(kind) + " is not a cuBLAS phase kind");
    if (descriptors.empty())
        refuse(phase, "has no descriptor");
    bool any_finalize = false;
    for (std::size_t index = 0; index < descriptors.size(); ++index) {
        const Mh1CublasDescriptor& d = descriptors[index];
        const std::string at = "descriptor " + std::to_string(index) + " ";
        if (d.accumulate != 0 && d.accumulate != 1)
            refuse(phase, at + "accumulate is not 0 or 1");
        if (d.add_skip != 0)
            refuse(phase, at + "requests an add_skip epilogue");
        if (d.finalize != 0 && d.finalize != 1)
            refuse(phase, at + "finalize is not 0 or 1");
        if (kind == mh1_phase_kind_cublas && d.finalize != 0)
            refuse(phase, at + "requests a finalize epilogue on kind 2");
        if (d.finalize != 0 && d.bias_off < 0)
            refuse(phase, at + "finalizes without a bias offset");
        if (d.k <= 0)
            refuse(phase, at + "k is not positive");
        if (d.n <= 0)
            refuse(phase, at + "n is not positive");
        if (d.rows_per_node <= 0)
            refuse(phase, at + "rows_per_node is not positive");
        if (d.a_prefix < 0 || d.a_within < 0
            || static_cast<std::int64_t>(d.a_within) + d.k > d.a_width)
            refuse(phase, at + "A columns exceed a_width");
        if (d.c_prefix < 0 || d.c_within < 0
            || static_cast<std::int64_t>(d.c_within) + d.n > d.c_width)
            refuse(phase, at + "C columns exceed c_width");
        if (d.b_off < 0)
            refuse(phase, at + "b_off is negative");
        any_finalize = any_finalize || d.finalize != 0;
    }
    if (kind == mh1_phase_kind_cublas_epilogue && !any_finalize)
        refuse(phase, "is kind 3 but no descriptor finalizes a bias");
}

void admit_mh1_cublas_phase(
    const bool reverse, const std::string_view suffix, const std::int32_t kind,
    const std::array<std::int32_t, 3>& bind, const std::size_t scalar_size,
    const std::span<const Mh1CublasDescriptor> descriptors)
{
    const std::string_view base = armed_base(suffix);
    const ArmedPhase* armed = nullptr;
    for (const ArmedPhase& candidate :
         reverse ? std::span<const ArmedPhase>(reverse_armed)
                 : std::span<const ArmedPhase>(forward_armed))
        if (candidate.suffix == base)
            armed = &candidate;
    if (armed == nullptr)
        refuse(suffix, std::string("is not an armed ")
            + (reverse ? "reverse" : "forward") + " GEMM phase");
    if (scalar_size != sizeof(float))
        refuse(suffix, "requires an FP32 artifact");
    if (kind != armed->kind
        && !(armed->bias_optional && kind == mh1_phase_kind_cublas))
        refuse(suffix, "declares kind " + std::to_string(kind)
            + ", the armed kind is " + std::to_string(armed->kind));
    if (bind != armed->bind)
        refuse(suffix, "bind table does not name the armed A, C and B fields");
    validate_mh1_cublas_descriptors(descriptors, kind, suffix);
}

bool mh1_cublas_available() noexcept
{
#if defined(SYMMETRIX_MH1_CUBLAS) || defined(SYMMETRIX_MH1_ROCBLAS)
    return true;
#else
    return false;
#endif
}

struct Mh1CublasPhaseExecutor::Impl {
#if defined(SYMMETRIX_MH1_CUBLAS)
    cublasHandle_t handle = nullptr;
#endif
#if defined(SYMMETRIX_MH1_ROCBLAS)
    rocblas_handle hip_handle = nullptr;
    hipStream_t hip_stream = nullptr;
    int hip_device = -1;
    // The upstream sub-threshold dispatch policy, frozen per executor:
    // the environment override is read once at construction, the default
    // formula scales with the first bound device's multiprocessor count.
    std::optional<long long> threshold_override;
    long long multiprocessor_count = -1;
    int threshold_device = -1;
    Mh1BatchedGemmDispatch last_dispatch {};
#endif

    ~Impl() { release(); }

    void release() noexcept
    {
#if defined(SYMMETRIX_MH1_CUBLAS)
        if (handle != nullptr)
            cublasDestroy(handle);
        handle = nullptr;
#endif
#if defined(SYMMETRIX_MH1_ROCBLAS)
        if (hip_handle != nullptr) {
            int previous = -1;
            static_cast<void>(hipGetDevice(&previous));
            if (hip_device >= 0)
                static_cast<void>(hipSetDevice(hip_device));
            static_cast<void>(rocblas_destroy_handle(hip_handle));
            if (previous >= 0 && previous != hip_device)
                static_cast<void>(hipSetDevice(previous));
        }
        hip_handle = nullptr;
        hip_stream = nullptr;
        hip_device = -1;
#endif
    }

#if defined(SYMMETRIX_MH1_ROCBLAS)
    void ensure_bound(hipStream_t requested_stream, int requested_device,
        std::string_view phase)
    {
        if (hip_handle != nullptr) {
            if (hip_stream != requested_stream || hip_device != requested_device)
                throw std::runtime_error(
                    "MH1 rocBLAS phase '" + std::string(phase)
                    + "' execution stream or device changed after rocBLAS preparation");
            const rocblas_status status =
                rocblas_set_stream(hip_handle, requested_stream);
            if (status != rocblas_status_success)
                rocblas_failure(phase, "rocblas_set_stream", status);
            return;
        }
        symmetrix::execution::HipDeviceGuard device_guard(requested_device);
        rocblas_status status = rocblas_create_handle(&hip_handle);
        if (status != rocblas_status_success) {
            hip_handle = nullptr;
            rocblas_failure(phase, "rocblas_create_handle", status);
        }
        hip_device = requested_device;
        status = rocblas_set_stream(hip_handle, requested_stream);
        if (status != rocblas_status_success) {
            static_cast<void>(rocblas_destroy_handle(hip_handle));
            hip_handle = nullptr;
            hip_device = -1;
            rocblas_failure(phase, "rocblas_set_stream", status);
        }
        hip_stream = requested_stream;
    }

    // The effective threshold of one call: the frozen environment override,
    // or the upstream default formula on the multiprocessor count of the
    // first device that needed it (cached per device; the stream/device
    // change refusal above keeps the cache single-valued).
    long long effective_threshold(
        const std::span<const Mh1CublasDescriptor> descriptors,
        const int requested_device, const std::string_view phase)
    {
        if (threshold_override.has_value())
            return *threshold_override;
        if (threshold_device != requested_device
            || multiprocessor_count < 0) {
            int count = 0;
            DeviceBackendTraits<Kokkos::HIP>::check_status(
                static_cast<std::int32_t>(hipDeviceGetAttribute(&count,
                    hipDeviceAttributeMultiprocessorCount, requested_device)),
                "Querying the MH1 HIP multiprocessor count");
            multiprocessor_count = count;
            threshold_device = requested_device;
        }
        return mh1_batched_gemm_default_threshold(
            descriptors, multiprocessor_count);
    }

    // The upstream sub-threshold dispatch of one executor call: record the
    // decision, and when the tile count is at or below the threshold run
    // the whole call as batched custom-kernel launches (one per <= 32
    // descriptors). Returns true when the kernel arm ran; false leaves the
    // call to the unchanged rocBLAS loop. There is no third path: a launch
    // failure throws by name, it never degrades to the library.
    bool dispatch_batched_gemm(
        const std::span<const Mh1CublasDescriptor> descriptors,
        const float* a, float* c, const float* b, const std::int64_t nodes,
        void* stream, const bool transposed, const std::string_view phase)
    {
        Mh1BatchedGemmDispatch dispatch {};
        dispatch.tiles = mh1_batched_gemm_tiles(descriptors, nodes);
        dispatch.threshold = effective_threshold(descriptors, hip_device, phase);
        dispatch.all_n64 = mh1_batched_gemm_all_n64(descriptors);
        dispatch.kernel_arm = dispatch.tiles <= dispatch.threshold;
        if (dispatch.kernel_arm) {
            std::vector<Mh1BatchedGemmEntry> entries;
            entries.reserve(descriptors.size());
            for (const Mh1CublasDescriptor& d : descriptors) {
                if (nodes * d.rows_per_node > INT_MAX)
                    refuse(phase,
                        "row count exceeds the 32-bit batched-GEMM extent");
                entries.push_back(mh1_batched_gemm_entry(
                    d, a, c, b, nodes, transposed));
            }
            if (!mh1_batched_gemm_regions_disjoint(
                    descriptors, a, c, b, nodes))
                refuse(phase,
                    "batched-GEMM descriptors overlap the same slab; the "
                    "kernel arm requires the wave's disjoint regions");
            bool all_vectorized = true;
            for (std::size_t offset = 0; offset < entries.size();
                 offset += mh1_batched_gemm_capacity) {
                const std::size_t length = std::min<std::size_t>(
                    mh1_batched_gemm_capacity, entries.size() - offset);
                const std::span<const Mh1BatchedGemmEntry> chunk(
                    entries.data() + offset, length);
                const bool vectorized = mh1_batched_gemm_vectorizable(chunk);
                long long chunk_tiles = 0;
                for (const Mh1BatchedGemmEntry& entry : chunk)
                    chunk_tiles +=
                        (entry.m + mh1_batched_gemm_rows - 1)
                            / mh1_batched_gemm_rows
                        * ((entry.n + mh1_batched_gemm_columns - 1)
                            / mh1_batched_gemm_columns);
                launch_mh1_batched_gemm(stream, chunk, vectorized, transposed,
                    chunk_tiles, phase);
                ++dispatch.kernel_launches;
                all_vectorized = all_vectorized && vectorized;
            }
            dispatch.vectorized = all_vectorized;
        }
        last_dispatch = dispatch;
        return dispatch.kernel_arm;
    }
#endif
};

Mh1CublasPhaseExecutor::Mh1CublasPhaseExecutor()
    : impl_(std::make_unique<Impl>())
{
#if defined(SYMMETRIX_MH1_ROCBLAS)
    impl_->threshold_override =
        mh1_batched_gemm_threshold_override("construction");
#endif
}

Mh1CublasPhaseExecutor::~Mh1CublasPhaseExecutor() = default;

void Mh1CublasPhaseExecutor::reset() noexcept
{
    impl_->release();
}

void Mh1CublasPhaseExecutor::run(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const std::int32_t kind, const std::string_view phase, const float* a,
    float* c, const float* b, const std::int64_t nodes, void* stream)
{
    validate_mh1_cublas_descriptors(descriptors, kind, phase);
    if (nodes < 0)
        refuse(phase, "node count is negative");
    if (nodes == 0)
        return;
    if (a == nullptr || c == nullptr || b == nullptr)
        refuse(phase, "operand pointer is null");
#if defined(SYMMETRIX_MH1_CUBLAS)
    if (impl_->handle == nullptr) {
        const cublasStatus_t status = cublasCreate(&impl_->handle);
        if (status != CUBLAS_STATUS_SUCCESS) {
            impl_->handle = nullptr;
            cublas_failure(phase, "cublasCreate", status);
        }
    }
    cublasStatus_t status =
        cublasSetStream(impl_->handle, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS)
        cublas_failure(phase, "cublasSetStream", status);
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    const std::string range(phase);
    nvtxRangePushA(range.c_str());
#endif
    for (const Mh1CublasDescriptor& d : descriptors) {
        // Row-major C[M, n] = A[M, k] * B[k, n] is column-major
        // C^T = B^T * A^T, so B is cuBLAS's left operand.
        const std::int64_t rows = nodes * d.rows_per_node;
        if (rows > INT_MAX) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            refuse(phase, "row count exceeds the 32-bit cuBLAS extent");
        }
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        status = cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, d.n,
            static_cast<int>(rows), d.k, &alpha, b + d.b_off, d.n,
            a + nodes * d.a_prefix + d.a_within, d.a_width, &beta,
            c + nodes * d.c_prefix + d.c_within, d.c_width);
        if (status != CUBLAS_STATUS_SUCCESS) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            cublas_failure(phase, "cublasSgemm", status);
        }
    }
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    nvtxRangePop();
#endif
#elif defined(SYMMETRIX_MH1_ROCBLAS)
    int device = -1;
    DeviceBackendTraits<Kokkos::HIP>::check_status(
        static_cast<std::int32_t>(hipGetDevice(&device)),
        "Querying the MH1 HIP device");
    impl_->ensure_bound(static_cast<hipStream_t>(stream), device, phase);
    if (impl_->dispatch_batched_gemm(descriptors, a, c, b, nodes, stream,
            /*transposed=*/false, phase))
        return;
    for (const Mh1CublasDescriptor& d : descriptors) {
        const std::int64_t rows = nodes * d.rows_per_node;
        if (rows > INT_MAX)
            refuse(phase, "row count exceeds the 32-bit rocBLAS extent");
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        const rocblas_status status = rocblas_sgemm(impl_->hip_handle,
            rocblas_operation_none, rocblas_operation_none, d.n,
            static_cast<int>(rows), d.k, &alpha, b + d.b_off, d.n,
            a + nodes * d.a_prefix + d.a_within, d.a_width, &beta,
            c + nodes * d.c_prefix + d.c_within, d.c_width);
        if (status != rocblas_status_success)
            rocblas_failure(phase, "rocblas_sgemm", status);
    }
#else
    (void)stream;
    unavailable(phase);
#endif
}

void Mh1CublasPhaseExecutor::run_tile(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const std::int32_t kind, const std::string_view phase, const float* a,
    float* c, const float* b, const std::int64_t rows,
    const std::int64_t a_nodes, const std::int64_t a_first,
    const std::int64_t c_nodes, const std::int64_t c_first, void* stream)
{
    validate_mh1_cublas_descriptors(descriptors, kind, phase);
    if (rows < 0 || a_nodes < 0 || a_first < 0 || c_nodes < 0 || c_first < 0)
        refuse(phase, "tiled node count is negative");
    if (rows > 0
        && (a_first + rows > a_nodes || c_first + rows > c_nodes))
        refuse(phase, "tiled row span overruns its resident tensor");
    if (rows == 0)
        return;
    if (a == nullptr || c == nullptr || b == nullptr)
        refuse(phase, "operand pointer is null");
#if defined(SYMMETRIX_MH1_CUBLAS)
    if (impl_->handle == nullptr) {
        const cublasStatus_t status = cublasCreate(&impl_->handle);
        if (status != CUBLAS_STATUS_SUCCESS) {
            impl_->handle = nullptr;
            cublas_failure(phase, "cublasCreate", status);
        }
    }
    cublasStatus_t status =
        cublasSetStream(impl_->handle, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS)
        cublas_failure(phase, "cublasSetStream", status);
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    const std::string range(phase);
    nvtxRangePushA(range.c_str());
#endif
    for (const Mh1CublasDescriptor& d : descriptors) {
        const std::int64_t gemm_rows = rows * d.rows_per_node;
        if (gemm_rows > INT_MAX) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            refuse(phase, "row count exceeds the 32-bit cuBLAS extent");
        }
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        // The row offset is `first` nodes of `rows_per_node` rows each, so the
        // operand base moves by `first * rows_per_node * width` while the
        // prefix stays the resident node count.
        status = cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, d.n,
            static_cast<int>(gemm_rows), d.k, &alpha, b + d.b_off, d.n,
            a + a_nodes * d.a_prefix
                + a_first * d.rows_per_node * d.a_width + d.a_within,
            d.a_width, &beta,
            c + c_nodes * d.c_prefix
                + c_first * d.rows_per_node * d.c_width + d.c_within,
            d.c_width);
        if (status != CUBLAS_STATUS_SUCCESS) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            cublas_failure(phase, "cublasSgemm", status);
        }
    }
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    nvtxRangePop();
#endif
#elif defined(SYMMETRIX_MH1_ROCBLAS)
    int device = -1;
    DeviceBackendTraits<Kokkos::HIP>::check_status(
        static_cast<std::int32_t>(hipGetDevice(&device)),
        "Querying the MH1 HIP device");
    impl_->ensure_bound(static_cast<hipStream_t>(stream), device, phase);
    // The sub-threshold batched arm's region model is the untiled full-range
    // contract; the tiled route runs the unchanged library loop.
    for (const Mh1CublasDescriptor& d : descriptors) {
        const std::int64_t gemm_rows = rows * d.rows_per_node;
        if (gemm_rows > INT_MAX)
            refuse(phase, "row count exceeds the 32-bit rocBLAS extent");
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        const rocblas_status status = rocblas_sgemm(impl_->hip_handle,
            rocblas_operation_none, rocblas_operation_none, d.n,
            static_cast<int>(gemm_rows), d.k, &alpha, b + d.b_off, d.n,
            a + a_nodes * d.a_prefix
                + a_first * d.rows_per_node * d.a_width + d.a_within,
            d.a_width, &beta,
            c + c_nodes * d.c_prefix
                + c_first * d.rows_per_node * d.c_width + d.c_within,
            d.c_width);
        if (status != rocblas_status_success)
            rocblas_failure(phase, "rocblas_sgemm", status);
    }
#else
    (void)stream;
    (void)a_nodes;
    (void)a_first;
    (void)c_nodes;
    (void)c_first;
    unavailable(phase);
#endif
}

void Mh1CublasPhaseExecutor::run_transpose(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const std::int32_t kind, const std::string_view phase, const float* a,
    float* c, const float* b, const std::int64_t nodes, void* stream)
{
    validate_mh1_cublas_descriptors(descriptors, kind, phase);
    if (nodes < 0)
        refuse(phase, "node count is negative");
    if (nodes == 0)
        return;
    if (a == nullptr || c == nullptr || b == nullptr)
        refuse(phase, "operand pointer is null");
#if defined(SYMMETRIX_MH1_CUBLAS)
    if (impl_->handle == nullptr) {
        const cublasStatus_t status = cublasCreate(&impl_->handle);
        if (status != CUBLAS_STATUS_SUCCESS) {
            impl_->handle = nullptr;
            cublas_failure(phase, "cublasCreate", status);
        }
    }
    cublasStatus_t status =
        cublasSetStream(impl_->handle, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS)
        cublas_failure(phase, "cublasSetStream", status);
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    const std::string range(phase);
    nvtxRangePushA(range.c_str());
#endif
    for (const Mh1CublasDescriptor& d : descriptors) {
        // Row-major C[rows, n] = A[rows, k] * B[n, k]^T, B stored row-major.
        // Column-major C^T[n, rows] = B[n, k] * A^T[k, rows]: B is the
        // forward projection's Q (row-major n x k, column-major k x n), so
        // it is the transposed left operand; the input slab is the untransposed
        // right operand.
        const std::int64_t rows = nodes * d.rows_per_node;
        if (rows > INT_MAX) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            refuse(phase, "row count exceeds the 32-bit cuBLAS extent");
        }
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        // m = n (C columns), rows (C rows), k (A columns / B rows).
        status = cublasSgemm(impl_->handle, CUBLAS_OP_T, CUBLAS_OP_N, d.n,
            static_cast<int>(rows), d.k, &alpha,
            b + d.b_off, static_cast<int>(d.k),
            a + nodes * d.a_prefix + d.a_within, d.a_width, &beta,
            c + nodes * d.c_prefix + d.c_within, d.c_width);
        if (status != CUBLAS_STATUS_SUCCESS) {
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
            nvtxRangePop();
#endif
            cublas_failure(phase, "cublasSgemm", status);
        }
    }
#if defined(SYMMETRIX_MH1_CUBLAS_NVTX)
    nvtxRangePop();
#endif
#elif defined(SYMMETRIX_MH1_ROCBLAS)
    int device = -1;
    DeviceBackendTraits<Kokkos::HIP>::check_status(
        static_cast<std::int32_t>(hipGetDevice(&device)),
        "Querying the MH1 HIP device");
    impl_->ensure_bound(static_cast<hipStream_t>(stream), device, phase);
    if (impl_->dispatch_batched_gemm(descriptors, a, c, b, nodes, stream,
            /*transposed=*/true, phase))
        return;
    for (const Mh1CublasDescriptor& d : descriptors) {
        const std::int64_t rows = nodes * d.rows_per_node;
        if (rows > INT_MAX)
            refuse(phase, "row count exceeds the 32-bit rocBLAS extent");
        const float alpha = d.path_weight;
        const float beta = d.accumulate != 0 ? 1.0f : 0.0f;
        const rocblas_status status = rocblas_sgemm(impl_->hip_handle,
            rocblas_operation_transpose, rocblas_operation_none, d.n,
            static_cast<int>(rows), d.k, &alpha,
            b + d.b_off, static_cast<int>(d.k),
            a + nodes * d.a_prefix + d.a_within, d.a_width, &beta,
            c + nodes * d.c_prefix + d.c_within, d.c_width);
        if (status != rocblas_status_success)
            rocblas_failure(phase, "rocblas_sgemm", status);
    }
#else
    (void)stream;
    unavailable(phase);
#endif
}

Mh1BatchedGemmDispatch Mh1CublasPhaseExecutor::last_dispatch() const noexcept
{
#if defined(SYMMETRIX_MH1_ROCBLAS)
    return impl_->last_dispatch;
#else
    return {};
#endif
}

} // namespace symmetrix::execution
