#include "mace_kokkos.hpp"
#include "foundation_pipeline_layout.hpp"
#include "foundation_pipeline_packet.hpp"
#include "foundation_stage_access.hpp"
#include "foundation_pipeline_runtime.hpp"
#include "foundation_pipeline_cursor.hpp"
#include "jit_stage_source_identity.hpp"
#include "jit_mh0_stage_registry.hpp"
#include "kernel_launch_profile.hpp"
#include "mace_h1_field_kernels.hpp"
#include "foundation_fp16x3_gemm.hpp"

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "KokkosBlas.hpp"
#include "host_blocked_gemm.hpp"
#include "mace_kokkos_edge_geometry_shift.hpp"
#include "host_dense_kernels.hpp"
#include "nlohmann/json.hpp"

namespace {

// Both additive H1 paths feed the readout before linear_up. The
// single-layer contract has no split basis or second interaction.
bool foundation_pipeline_h1_shape(
    const bool single_layer, const bool field_coupling,
    const bool residual, const bool pre_linear_up)
{
    if (single_layer)
        return !field_coupling && !pre_linear_up;
    return !(field_coupling && residual)
        && (field_coupling || residual) == pre_linear_up;
}

std::size_t checked_product(std::initializer_list<std::size_t> values)
{
    std::size_t result = 1;
    for (const auto value : values) {
        if (value != 0 && result > std::numeric_limits<std::size_t>::max()/value)
            throw std::length_error("Foundation pipeline workspace size overflow.");
        result *= value;
    }
    return result;
}

std::size_t checked_sum(std::initializer_list<std::size_t> values)
{
    std::size_t result = 0;
    for (const auto value : values) {
        if (result > std::numeric_limits<std::size_t>::max()-value)
            throw std::length_error("Foundation pipeline workspace size overflow.");
        result += value;
    }
    return result;
}

// A minimal nonzero level-1 (global-memory) team-scratch request. Kokkos'
// device team-scratch pool treats a zero-byte request as "no pool yet" and
// allocates (cudaMalloc on CUDA, abandoning the prior zero-byte block) on
// EVERY launch that asks for zero; a nonzero request sizes the pool once,
// and the pool never shrinks, so every later launch — including launches
// elsewhere that ask for zero — reuses it without allocating.
constexpr std::size_t foundation_team_scratch_seed_bytes = 16;

// Smallest double squared distance whose correctly rounded sqrt is not below
// the cutoff. The count kernel's admission test `squared < threshold` is
// therefore bit-identical to `sqrt(squared) < cutoff` for every positive
// finite double (IEEE sqrt is monotonic and correctly rounded; device
// compilation keeps -prec-sqrt=1), while avoiding a double sqrt per candidate.
double foundation_cutoff_admission_threshold(const double cutoff)
{
    double threshold = cutoff * cutoff;
    if (std::sqrt(threshold) >= cutoff) {
        for (;;) {
            const double lower = std::nextafter(
                threshold, -std::numeric_limits<double>::infinity());
            if (!(lower > 0.0) || std::sqrt(lower) < cutoff)
                break;
            threshold = lower;
        }
    } else {
        for (;;) {
            threshold = std::nextafter(
                threshold, std::numeric_limits<double>::infinity());
            if (std::sqrt(threshold) >= cutoff)
                break;
        }
    }
    return threshold;
}

float foundation_cutoff_admission_threshold_f32(const float cutoff)
{
    float threshold = cutoff * cutoff;
    if (std::sqrt(threshold) >= cutoff) {
        for (;;) {
            const float lower = std::nextafterf(
                threshold, -std::numeric_limits<float>::infinity());
            if (!(lower > 0.0f) || std::sqrt(lower) < cutoff)
                break;
            threshold = lower;
        }
    } else {
        for (;;) {
            threshold = std::nextafterf(
                threshold, std::numeric_limits<float>::infinity());
            if (std::sqrt(threshold) >= cutoff)
                break;
        }
    }
    return threshold;
}

// The staged route is templated on Precision exactly as the whole-module
// evaluator is. Every staged admission and loader reads this one policy
// instead of carrying an FP32-only refusal; a scalar outside it is refused by
// name before any body is reused.
template <typename Precision>
constexpr bool foundation_pipeline_precision_admitted()
{
    return std::is_same_v<Precision,float> || std::is_same_v<Precision,double>;
}

constexpr const char* foundation_pipeline_precision_policy =
    "the staged precision policy (float32 or float64)";

// The scalar pair a loaded stage module must declare: one spelling shared by
// the bundle loader, the single-stage loader and the swap loader.
template <typename Precision>
constexpr std::uint32_t foundation_pipeline_scalar_kind()
{
    return std::is_same_v<Precision,float>
        ? SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT32_V1
        : SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT64_V1;
}

enum class FoundationGemmPolicy {
    WholeProduct,
    WorkerCblas,
    KokkosTile,
    BlockedRows
};

template <typename Scalar>
struct FoundationGemmProduct {
    int m = 0;
    int n = 0;
    int k = 0;
    const Scalar* a = nullptr;
    int lda = 0;
    const Scalar* b = nullptr;
    int ldb = 0;
    Scalar* c = nullptr;
    int ldc = 0;
};

template <typename Scalar>
using FoundationGemmMatrix =
    Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;

template <typename InputView, typename WeightView, typename OutputView>
FoundationGemmProduct<typename InputView::value_type>
make_foundation_gemm_product(
    const InputView& input, const WeightView& weights,
    const OutputView& output)
{
    return {
        static_cast<int>(input.extent(0)),
        static_cast<int>(output.extent(1)),
        static_cast<int>(input.extent(1)),
        input.data(),
        static_cast<int>(input.stride(0)),
        weights.data(),
        static_cast<int>(weights.stride(0)),
        output.data(),
        static_cast<int>(output.stride(0))
    };
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
constexpr int foundation_gemm_batch_capacity = 32;
constexpr int foundation_gemm_batch_rows = 64;
constexpr int foundation_gemm_batch_columns = 32;
constexpr int foundation_gemm_batch_threads =
    foundation_gemm_batch_rows*foundation_gemm_batch_columns/16;

template <typename Scalar>
struct FoundationGemmBatchEntry {
    FoundationGemmProduct<Scalar> product;
    int tile0 = 0;
};

template <typename Scalar>
struct FoundationGemmBatch {
    int n = 0;
    FoundationGemmBatchEntry<Scalar> g[foundation_gemm_batch_capacity];
};

// The batched device kernel is a float32 instrument (float4 loads, one tile
// vocabulary); `launch_foundation_batched_gemm` admits only Scalar=float.
template <typename Scalar>
__global__ void __launch_bounds__(foundation_gemm_batch_threads)
symmetrix_foundation_batched_gemm(FoundationGemmBatch<Scalar> batch)
{
    constexpr int BM = foundation_gemm_batch_rows;
    constexpr int BN = foundation_gemm_batch_columns;
    constexpr int NT = foundation_gemm_batch_threads;
    constexpr int TX = BN/4;
    constexpr int LA = BM*4/NT;
    constexpr int LB = BN*4/NT;
    __shared__ __align__(16) float As[2][16][BM+4];
    __shared__ __align__(16) float Bs[2][16][BN];
    int gi = 0;
    while (gi+1 < batch.n && batch.g[gi+1].tile0 <= static_cast<int>(blockIdx.x))
        ++gi;
    const FoundationGemmProduct<Scalar> d = batch.g[gi].product;
    const int tile = blockIdx.x-batch.g[gi].tile0;
    const int m0 = tile/(d.n/BN)*BM;
    const int n0 = tile%(d.n/BN)*BN;
    const int tx = threadIdx.x%TX;
    const int ty = threadIdx.x/TX;
    float4 ra[LA], rb[LB];
    const auto fetch = [&] (const int k0) {
        for (int i=0; i<LA; ++i) {
            const int c = threadIdx.x+i*NT;
            const int r = m0+c/4;
            ra[i] = r < d.m
                ? *reinterpret_cast<const float4*>(
                    d.a+static_cast<std::size_t>(r)*d.lda+k0+c%4*4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (int i=0; i<LB; ++i) {
            const int c = threadIdx.x+i*NT;
            rb[i] = *reinterpret_cast<const float4*>(
                d.b+static_cast<std::size_t>(k0+c/TX)*d.ldb+n0+c%TX*4);
        }
    };
    float acc[4][4] = {};
    fetch(0);
    for (int k0=0; k0<d.k; k0+=16) {
        const int s = k0/16%2;
        for (int i=0; i<LA; ++i) {
            const int c = threadIdx.x+i*NT;
            const int r = c/4;
            const int k = c%4*4;
            As[s][k][r] = ra[i].x;
            As[s][k+1][r] = ra[i].y;
            As[s][k+2][r] = ra[i].z;
            As[s][k+3][r] = ra[i].w;
        }
        for (int i=0; i<LB; ++i) {
            const int c = threadIdx.x+i*NT;
            *reinterpret_cast<float4*>(&Bs[s][c/TX][c%TX*4]) = rb[i];
        }
        __syncthreads();
        if (k0+16 < d.k)
            fetch(k0+16);
        for (int k=0; k<16; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&As[s][k][4*ty]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[s][k][4*tx]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
            for (int i=0; i<4; ++i)
                for (int j=0; j<4; ++j)
                    acc[i][j] += av[i]*bv[j];
        }
    }
    for (int i=0; i<4; ++i) {
        const int r = m0+4*ty+i;
        if (r < d.m)
            *reinterpret_cast<float4*>(
                d.c+static_cast<std::size_t>(r)*d.ldc+n0+4*tx)
                = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}
#endif

template <typename ExecutionSpace, typename Scalar>
bool launch_foundation_batched_gemm(
    const ExecutionSpace& execution_space,
    const std::span<const FoundationGemmProduct<Scalar>> products)
{
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>
            && std::is_same_v<Scalar,float>) {
        if (products.empty() || products.size() > foundation_gemm_batch_capacity)
            return false;
        long tiles = 0;
        bool n64 = true;
        for (const auto& product : products) {
            const bool aligned =
                product.m > 0 && product.n > 0 && product.k > 0
                && product.n%32 == 0 && product.k%16 == 0
                && product.lda%4 == 0 && product.ldb%4 == 0 && product.ldc%4 == 0
                && reinterpret_cast<std::uintptr_t>(product.a)%16 == 0
                && reinterpret_cast<std::uintptr_t>(product.b)%16 == 0
                && reinterpret_cast<std::uintptr_t>(product.c)%16 == 0;
            if (!aligned)
                return false;
            tiles += static_cast<long>(
                (product.m+foundation_gemm_batch_rows-1)
                /foundation_gemm_batch_rows)
                *(product.n/foundation_gemm_batch_columns);
            n64 = n64 && product.n%64 == 0;
        }
        // Measured crossover on an RTX 5090: the batched kernel sustains
        // 39-49 TFLOP/s up to ~8500 tiles, where the 12-product R0 reverse
        // projection (7536 tiles, n=192) beats the transposed-free cuBLAS
        // fallback by 1.7x. Above that the fallback wins, so the admission
        // stays a tile count rather than a shape test.
        const long threshold = (n64 ? 50L : 80L)
            *execution_space.cuda_device_prop().multiProcessorCount;
        if (tiles > threshold
                || tiles > std::numeric_limits<unsigned>::max())
            return false;
        FoundationGemmBatch<Scalar> batch{};
        int tile0 = 0;
        for (const auto& product : products) {
            batch.g[batch.n].product = product;
            batch.g[batch.n].tile0 = tile0;
            ++batch.n;
            tile0 += ((product.m+foundation_gemm_batch_rows-1)
                /foundation_gemm_batch_rows)
                *(product.n/foundation_gemm_batch_columns);
        }
        symmetrix_foundation_batched_gemm<Scalar><<<
            static_cast<unsigned>(tiles), foundation_gemm_batch_threads, 0,
            execution_space.cuda_stream()>>>(batch);
        const cudaError_t launch_status = cudaGetLastError();
        if (launch_status != cudaSuccess)
            throw std::runtime_error(
                "Foundation pipeline batched GEMM CUDA launch failed: "
                +std::string(cudaGetErrorString(launch_status)));
        return true;
    }
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>
            && std::is_same_v<Scalar,float>) {
        if (products.empty() || products.size() > foundation_gemm_batch_capacity)
            return false;
        long tiles = 0;
        bool n64 = true;
        for (const auto& product : products) {
            const bool aligned =
                product.m > 0 && product.n > 0 && product.k > 0
                && product.n%32 == 0 && product.k%16 == 0
                && product.lda%4 == 0 && product.ldb%4 == 0 && product.ldc%4 == 0
                && reinterpret_cast<std::uintptr_t>(product.a)%16 == 0
                && reinterpret_cast<std::uintptr_t>(product.b)%16 == 0
                && reinterpret_cast<std::uintptr_t>(product.c)%16 == 0;
            if (!aligned)
                return false;
            tiles += static_cast<long>(
                (product.m+foundation_gemm_batch_rows-1)
                /foundation_gemm_batch_rows)
                *(product.n/foundation_gemm_batch_columns);
            n64 = n64 && product.n%64 == 0;
        }
        const long threshold = (n64 ? 50L : 80L)
            *execution_space.hip_device_prop().multiProcessorCount;
        if (tiles > threshold
                || tiles > std::numeric_limits<unsigned>::max())
            return false;
        FoundationGemmBatch<Scalar> batch{};
        int tile0 = 0;
        for (const auto& product : products) {
            batch.g[batch.n].product = product;
            batch.g[batch.n].tile0 = tile0;
            ++batch.n;
            tile0 += ((product.m+foundation_gemm_batch_rows-1)
                /foundation_gemm_batch_rows)
                *(product.n/foundation_gemm_batch_columns);
        }
        symmetrix_foundation_batched_gemm<Scalar><<<
            static_cast<unsigned>(tiles), foundation_gemm_batch_threads, 0,
            execution_space.hip_stream()>>>(batch);
        const hipError_t launch_status = hipGetLastError();
        if (launch_status != hipSuccess)
            throw std::runtime_error(
                "Foundation pipeline batched GEMM HIP launch failed: "
                +std::string(hipGetErrorString(launch_status)));
        return true;
    }
#endif
    (void)execution_space;
    (void)products;
    return false;
}

// The route's policy without the blocked kernel: one worker keeps the whole
// product, more workers use worker BLAS when the runtime admits it and the
// Kokkos tiles otherwise. A device space keeps the whole product.
template <typename ExecutionSpace>
FoundationGemmPolicy select_foundation_gemm_policy(
    const ExecutionSpace& execution_space)
{
    if constexpr (!std::is_same_v<
            typename ExecutionSpace::memory_space, Kokkos::HostSpace>) {
        return FoundationGemmPolicy::WholeProduct;
    } else {
        if (execution_space.concurrency() <= 1)
            return FoundationGemmPolicy::WholeProduct;
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas())
            return FoundationGemmPolicy::WorkerCblas;
        return FoundationGemmPolicy::KokkosTile;
    }
}

// The policy the staged walk selects: the blocked kernel first when its
// worker rule asks for it, the route's policy otherwise.
template <typename ExecutionSpace>
FoundationGemmPolicy select_blocked_foundation_gemm_policy(
    const ExecutionSpace& execution_space)
{
    if constexpr (!std::is_same_v<
            typename ExecutionSpace::memory_space, Kokkos::HostSpace>) {
        return FoundationGemmPolicy::WholeProduct;
    } else {
        if (symmetrix::host_blocked_gemm_selected(
                execution_space.concurrency()))
            return FoundationGemmPolicy::BlockedRows;
        return select_foundation_gemm_policy(execution_space);
    }
}

// The staged walk's policy for one precision. The blocked kernel computes in
// single precision only, so a double route keeps the route's own policy.
template <typename Precision, typename ExecutionSpace>
FoundationGemmPolicy select_staged_foundation_gemm_policy(
    const ExecutionSpace& execution_space)
{
    if constexpr (std::is_same_v<Precision, float>)
        return select_blocked_foundation_gemm_policy(execution_space);
    else
        return select_foundation_gemm_policy(execution_space);
}

// The policy a product the blocked kernel declines takes: the route's policy
// without the kernel. A device space never selects the blocked kernel and
// keeps its own policy.
template <typename ExecutionSpace>
FoundationGemmPolicy select_declined_foundation_gemm_policy(
    const FoundationGemmPolicy policy, const ExecutionSpace& execution_space)
{
    if constexpr (!std::is_same_v<
            typename ExecutionSpace::memory_space, Kokkos::HostSpace>) {
        return policy;
    } else {
        return policy == FoundationGemmPolicy::BlockedRows
            ? select_foundation_gemm_policy(execution_space)
            : policy;
    }
}


template <typename ExecutionSpace, typename Scalar>
void launch_foundation_whole_gemm(
    const ExecutionSpace& execution_space, const bool transpose_weights,
    const std::span<const FoundationGemmProduct<Scalar>> products,
    int* range_status = nullptr, std::size_t* product_counter = nullptr)
{
    const auto fallback = [&] (const FoundationGemmProduct<Scalar>& product) {
        FoundationGemmMatrix<Scalar> input(
            const_cast<Scalar*>(product.a), product.m, product.k);
        FoundationGemmMatrix<Scalar> weights(
            const_cast<Scalar*>(product.b),
            transpose_weights ? product.n : product.k,
            transpose_weights ? product.k : product.n);
        FoundationGemmMatrix<Scalar> output(product.c, product.m, product.n);
        KokkosBlas::gemm(execution_space, "N", transpose_weights ? "T" : "N",
            Scalar(1), input, weights, Scalar(0), output);
    };
#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOS_ARCH_AMPERE80)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>
            && std::is_same_v<Scalar, float>) {
        if (symmetrix::foundation_fp16x3::enabled()
                && range_status != nullptr && product_counter != nullptr) {
            const cudaStream_t stream = execution_space.cuda_stream();
            for (const auto& product : products) {
                const int product_index =
                    static_cast<int>((*product_counter)++);
                const symmetrix::foundation_fp16x3::Product descriptor{
                    product.m, product.n, product.k,
                    product.a, product.lda,
                    product.b, product.ldb,
                    product.c, product.ldc};
                if (symmetrix::foundation_fp16x3::launch(
                        descriptor, transpose_weights, stream,
                        range_status, product_index + 1))
                    continue;
                fallback(product);
            }
            return;
        }
    }
#endif
    (void)range_status;
    (void)product_counter;
    for (const auto& product : products)
        fallback(product);
}

template <typename ExecutionSpace, typename Scalar>
void launch_foundation_worker_cblas(
    const ExecutionSpace& execution_space, const bool transpose_weights,
    const std::vector<FoundationGemmProduct<Scalar>>& products,
    std::vector<FoundationGemmProduct<Scalar>>& blocks)
{
    constexpr int block_rows = 64;
    blocks.clear();
    for (const auto& product : products) {
        for (int begin=0; begin<product.m; begin+=block_rows) {
            const int count = product.m-begin < block_rows
                ? product.m-begin : block_rows;
            blocks.push_back(product);
            FoundationGemmProduct<Scalar>& block = blocks.back();
            block.m = count;
            block.a += static_cast<std::size_t>(begin)
                *static_cast<std::size_t>(product.lda);
            block.c += static_cast<std::size_t>(begin)
                *static_cast<std::size_t>(product.ldc);
        }
    }
    if (blocks.empty())
        return;
    const FoundationGemmProduct<Scalar>* tasks = blocks.data();
    Kokkos::parallel_for(
        "Foundation pipeline worker CBLAS",
        Kokkos::RangePolicy<ExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space, 0, blocks.size()),
        [transpose_weights, tasks] (const std::size_t index) {
            const FoundationGemmProduct<Scalar>& product = tasks[index];
            symmetrix_blas_gemm<Scalar>(
                CblasRowMajor, CblasNoTrans,
                transpose_weights ? CblasTrans : CblasNoTrans,
                product.m, product.n, product.k, Scalar(1),
                product.a, product.lda, product.b, product.ldb,
                Scalar(0), product.c, product.ldc);
        });
}

// The blocked kernel reads every product in place with the leading dimensions
// as given and assigns every output element once. It serves plain weights
// only: a transposed product reads the weights with stride, which measured an
// order of magnitude slower than BLAS. It also declines non-positive extents
// and leading dimensions below the packed extent, which the route never
// emits. A declined product keeps the policy the route would have selected
// without the blocked kernel. The kernel computes in single precision only,
// so only a float route selects it.
inline bool foundation_blocked_gemm_serves(
    const FoundationGemmProduct<float>& product,
    const bool transpose_weights)
{
    return !transpose_weights
        && product.m > 0 && product.n > 0 && product.k > 0
        && product.a != nullptr && product.b != nullptr && product.c != nullptr
        && product.lda >= product.k && product.ldc >= product.n
        && product.ldb >= product.n;
}

// Row-blocked host GEMM. The work items are row blocks of 8 rows, so every
// output element has exactly one writer and the result is independent of the
// worker count; the column panels inside a block run sequentially in one
// worker. The host launch completes before the caller reuses the block list.
template <typename ExecutionSpace>
void launch_foundation_blocked_gemm(
    const char* label, const ExecutionSpace& execution_space,
    const bool transpose_weights,
    const std::vector<FoundationGemmProduct<float>>& products,
    std::vector<FoundationGemmProduct<float>>& row_blocks)
{
    constexpr int block_rows = symmetrix::kBlockedGemmRows;
    row_blocks.clear();
    for (const auto& product : products) {
        if (!foundation_blocked_gemm_serves(product, transpose_weights))
            continue;
        for (int begin=0; begin<product.m; begin+=block_rows) {
            const int count = product.m-begin < block_rows
                ? product.m-begin : block_rows;
            row_blocks.push_back(product);
            FoundationGemmProduct<float>& block = row_blocks.back();
            block.m = count;
            block.a += static_cast<std::size_t>(begin)
                *static_cast<std::size_t>(product.lda);
            block.c += static_cast<std::size_t>(begin)
                *static_cast<std::size_t>(product.ldc);
        }
    }
    if (row_blocks.empty())
        return;
    const FoundationGemmProduct<float>* tasks = row_blocks.data();
    Kokkos::parallel_for(
        label,
        Kokkos::RangePolicy<ExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space, 0, row_blocks.size()),
        [tasks] (const std::size_t index) {
            const FoundationGemmProduct<float>& product = tasks[index];
            symmetrix::host_blocked_gemm_row_block(
                product.a, static_cast<std::size_t>(product.lda),
                product.b, static_cast<std::size_t>(product.ldb),
                product.c, static_cast<std::size_t>(product.ldc),
                product.m, product.n, product.k);
        });
}

template <typename ExecutionSpace, typename Scalar>
void launch_foundation_tile_gemm(
    const char* label, const ExecutionSpace& execution_space,
    const std::vector<FoundationGemmProduct<Scalar>>& products,
    std::vector<FoundationGemmProduct<Scalar>>& tile_products,
    std::vector<Scalar>& tile_weights,
    std::vector<std::size_t>& offsets)
{
    constexpr int row_tile = 6;
    constexpr int column_tile = 16;
    std::vector<std::size_t> weight_offsets;
    offsets.clear();
    offsets.push_back(0);
    weight_offsets.push_back(0);
    for (const auto& product : products) {
        const std::size_t row_tiles = (
            static_cast<std::size_t>(product.m)+row_tile-1)/row_tile;
        const std::size_t column_tiles =
            (static_cast<std::size_t>(product.n)+column_tile-1)/column_tile;
        offsets.push_back(offsets.back()
            +checked_product({row_tiles, column_tiles}));
        weight_offsets.push_back(weight_offsets.back()
            +checked_product({static_cast<std::size_t>(product.k),
                column_tiles*static_cast<std::size_t>(column_tile)}));
    }
    const std::size_t work_count = offsets.back();
    if (work_count == 0)
        return;
    tile_weights.clear();
    tile_weights.reserve(weight_offsets.back());
    tile_products.clear();
    tile_products.reserve(products.size());
    for (std::size_t index=0; index<products.size(); ++index) {
        const FoundationGemmProduct<Scalar>& product = products[index];
        FoundationGemmProduct<Scalar> tiled = product;
        const std::size_t destination_offset = tile_weights.size();
        const std::size_t column_tiles =
            (static_cast<std::size_t>(product.n)+column_tile-1)/column_tile;
        for (std::size_t column_tile_index=0;
                column_tile_index<column_tiles; ++column_tile_index) {
            const std::size_t column_begin =
                column_tile_index*column_tile;
            const bool full_panel = column_begin+column_tile
                <= static_cast<std::size_t>(product.n);
            for (int inner=0; inner<product.k; ++inner) {
                const Scalar* source = product.b
                    +static_cast<std::size_t>(inner)
                        *static_cast<std::size_t>(product.ldb)
                    +column_begin;
                if (full_panel) {
                    tile_weights.insert(tile_weights.end(),
                        source, source+column_tile);
                } else {
                    for (int column=0; column<column_tile; ++column)
                        tile_weights.push_back(
                            column_begin+static_cast<std::size_t>(column)
                                < static_cast<std::size_t>(product.n)
                                ? source[column] : Scalar(0));
                }
            }
        }
        tiled.b = tile_weights.data()+destination_offset;
        tiled.ldb = column_tile;
        tile_products.push_back(tiled);
    }
    const FoundationGemmProduct<Scalar>* product_data = tile_products.data();
    const std::size_t* offset_data = offsets.data();
    const std::size_t product_count = tile_products.size();
    Kokkos::parallel_for(
        label,
        Kokkos::RangePolicy<ExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space, 0, work_count),
        KOKKOS_LAMBDA (const std::size_t work) {
            std::size_t product_index = 0;
            while (product_index+1 < product_count
                    && work >= offset_data[product_index+1])
                ++product_index;
            const FoundationGemmProduct<Scalar>& product =
                product_data[product_index];
            const std::size_t row_tiles = (
                static_cast<std::size_t>(product.m)+row_tile-1)/row_tile;
            const std::size_t column_tiles =
                (static_cast<std::size_t>(product.n)+column_tile-1
            )/column_tile;
            const std::size_t local_tile =
                work-offset_data[product_index];
            const std::size_t row_tile_index = local_tile/column_tiles;
            const std::size_t column_tile_index =
                local_tile%column_tiles;
            const std::size_t row_begin = row_tile_index*row_tile;
            const std::size_t column_begin =
                column_tile_index*column_tile;
            const int rows_left = static_cast<int>(
                static_cast<std::size_t>(product.m)-row_begin);
            const int active_rows = rows_left < row_tile
                ? rows_left : row_tile;
            const int columns_left = static_cast<int>(
                static_cast<std::size_t>(product.n)-column_begin);
            const int active_columns = columns_left < column_tile
                ? columns_left : column_tile;
            const Scalar* input_rows[row_tile] = {};
            for (int row=0; row<row_tile; ++row) {
                const std::size_t row_index = row_begin
                    +static_cast<std::size_t>(row);
                input_rows[row] = product.a
                    +(row_index < static_cast<std::size_t>(product.m)
                          ? row_index
                          : static_cast<std::size_t>(product.m-1))
                        *static_cast<std::size_t>(product.lda);
            }
            const Scalar* weights = product.b
                +column_tile_index*static_cast<std::size_t>(product.k)
                    *column_tile;
            Scalar values[row_tile][column_tile] = {};
            for (int inner=0; inner<product.k; ++inner) {
                for (int row=0; row<row_tile; ++row) {
                    const Scalar input_value = input_rows[row][inner];
#if defined(_OPENMP)
#pragma omp simd
#endif
                    for (int column=0; column<column_tile; ++column)
                        values[row][column] += input_value
                            *weights[static_cast<std::size_t>(inner)
                                *column_tile+column];
                }
            }
            for (int row=0; row<active_rows; ++row) {
                Scalar* output_row = product.c
                    +(row_begin+static_cast<std::size_t>(row))
                        *static_cast<std::size_t>(product.ldc)
                    +column_begin;
                for (int column=0; column<active_columns; ++column)
                    output_row[column] = values[row][column];
            }
        });
}

template <typename ExecutionSpace, typename Scalar>
void launch_foundation_gemm(
    const char* label, const FoundationGemmPolicy policy,
    const ExecutionSpace& execution_space, const bool transpose_weights,
    const std::vector<FoundationGemmProduct<Scalar>>& products,
    std::vector<FoundationGemmProduct<Scalar>>& cblas_blocks,
    std::vector<FoundationGemmProduct<Scalar>>& tile_products,
    std::vector<Scalar>& tile_weights,
    std::vector<std::size_t>& tile_offsets,
    const FoundationGemmPolicy declined_policy = FoundationGemmPolicy::BlockedRows,
    std::vector<FoundationGemmProduct<Scalar>>* declined_products = nullptr)
{
    if constexpr (!std::is_same_v<
            typename ExecutionSpace::memory_space, Kokkos::HostSpace>) {
        (void)label;
        (void)policy;
        (void)declined_policy;
        (void)cblas_blocks;
        (void)declined_products;
        (void)tile_products;
        (void)tile_weights;
        (void)tile_offsets;
        launch_foundation_whole_gemm(
            execution_space, transpose_weights,
            std::span<const FoundationGemmProduct<Scalar>>(products));
        return;
    } else {
        switch (policy) {
        case FoundationGemmPolicy::WholeProduct:
            launch_foundation_whole_gemm(
                execution_space, transpose_weights,
                std::span<const FoundationGemmProduct<Scalar>>(products));
            break;
        case FoundationGemmPolicy::WorkerCblas:
            launch_foundation_worker_cblas(
                execution_space, transpose_weights, products, cblas_blocks);
            break;
        case FoundationGemmPolicy::KokkosTile:
            launch_foundation_tile_gemm(
                label, execution_space, products, tile_products,
                tile_weights, tile_offsets);
            break;
        case FoundationGemmPolicy::BlockedRows: {
            if constexpr (!std::is_same_v<Scalar, float>) {
                // The kernel computes in single precision only, so no double
                // route selects this policy.
                throw std::logic_error(
                    "The blocked host GEMM kernel serves single precision only.");
            } else {
                std::vector<FoundationGemmProduct<Scalar>> local_declined;
                std::vector<FoundationGemmProduct<Scalar>>& declined =
                    declined_products != nullptr
                        ? *declined_products : local_declined;
                launch_foundation_blocked_gemm(
                    label, execution_space, transpose_weights, products,
                    cblas_blocks);
                // Declined products keep the route without the blocked kernel
                // at this worker count, launched directly rather than through
                // this switch. The policy and the product list are resolved
                // once per evaluation by the caller.
                declined.clear();
                for (const auto& product : products)
                    if (!foundation_blocked_gemm_serves(
                            product, transpose_weights))
                        declined.push_back(product);
                if (declined.empty())
                    break;
                // The walk passes the policy a declined product takes. The
                // defaulted `BlockedRows` sentinel is not a declined policy,
                // so a launch that leaves it defaulted takes the tile route.
                switch (declined_policy) {
                case FoundationGemmPolicy::WholeProduct:
                    launch_foundation_whole_gemm(
                        execution_space, transpose_weights,
                        std::span<const FoundationGemmProduct<Scalar>>(
                            declined));
                    break;
                case FoundationGemmPolicy::WorkerCblas:
                    launch_foundation_worker_cblas(
                        execution_space, transpose_weights, declined,
                        cblas_blocks);
                    break;
                default:
                    launch_foundation_tile_gemm(
                        label, execution_space, declined, tile_products,
                        tile_weights, tile_offsets);
                    break;
                }
                break;
            }
        }
        }
    }
}

struct FoundationReuseBinding {
    int first_writer_slot;
    bool after_slot;
    const char* adjoint;
    const char* primal;
    const char* first_writer;
};

constexpr std::array<FoundationReuseBinding,6> two_layer_reuse_bindings{{
    {7, true, "phi0_adj", "phi0", "gemm_r0_reverse"},
    {7, false, "a0_adj", "a0", "m0_reverse"},
    {5, false, "a1_adj", "a1", "m1_reverse"},
    {5, true, "phi1_adj", "phi1", "gemm_a1_reverse"},
    {4, true, "h1_adj", "m0", "reverse_begin"},
    {6, true, "m0_adj", "h1", "gemm_h1_reverse"},
}};
constexpr std::array<FoundationReuseBinding,3> single_layer_reuse_bindings{{
    {7, true, "phi0_adj", "phi0", "gemm_r0_reverse"},
    {7, false, "a0_adj", "a0", "m0_reverse"},
    {4, true, "m0_adj", "m0", "gemm_h1_reverse"},
}};
constexpr std::array<FoundationReuseBinding,6> field_reuse_bindings{{
    {7, true, "phi0_adj", "phi0", "gemm_r0_reverse"},
    {7, false, "a0_adj", "a0", "m0_reverse"},
    {5, false, "a1_adj", "a1", "m1_reverse"},
    {5, true, "phi1_adj", "phi1", "gemm_a1_reverse"},
    {4, true, "h1_adj", "m0", "reverse_begin"},
    {6, true, "m0_adj", "h1", "gemm_h1_product_reverse"},
}};

std::span<const FoundationReuseBinding> foundation_reuse_bindings(
    const bool single_layer, const bool field_coupling)
{
    if (single_layer)
        return single_layer_reuse_bindings;
    if (field_coupling)
        return field_reuse_bindings;
    return two_layer_reuse_bindings;
}

// Bound adjoint slab floats per node under the active reuse route: the
// binding tables above decide which adjoints alias a primal, and this
// arithmetic is what the workspace estimator and the report's reclaimed
// byte count subtract. Single-layer binds phi0_adj/a0_adj/m0_adj; the
// two-layer and MACEField routes also bind a1_adj, phi1_adj and the
// m0/h1 pair. Field-coupled extra slabs stay distinct, so they never
// appear here.
std::size_t foundation_reuse_bound_node_floats(
    const FoundationStageTopology& topology,
    const std::size_t active_types, const std::size_t phi_components,
    const std::size_t hidden_components, const bool single_layer)
{
    const std::size_t phi0 = checked_product({
        static_cast<std::size_t>(topology.edge_harmonics),
        active_types,
        static_cast<std::size_t>(topology.r0_basis)});
    const std::size_t a0 = checked_product({
        static_cast<std::size_t>(topology.edge_harmonics),
        static_cast<std::size_t>(topology.channels)});
    const std::size_t m0 = checked_product({hidden_components,
        static_cast<std::size_t>(topology.channels)});
    const std::size_t phi1 = checked_product({phi_components,
        static_cast<std::size_t>(topology.channels)});
    if (single_layer)
        return checked_sum({phi0, a0, m0});
    return checked_sum({phi0, checked_product({2u, a0}),
        checked_product({2u, m0}), phi1});
}

std::size_t pipeline_workspace_bytes(
    const FoundationStageTopology& topology,
    const std::size_t nodes, const std::size_t active_types,
    const std::size_t phi_components, const std::size_t hidden_components,
    const std::size_t field_paths, const std::size_t field_components,
    const bool field_coupling, const bool split_h1,
    const bool single_layer, const bool reuse,
    const std::size_t scalar_size)
{
    const std::size_t phi0 = checked_product(
        {nodes, static_cast<std::size_t>(topology.edge_harmonics),
         active_types, static_cast<std::size_t>(topology.r0_basis)});
    const std::size_t a0 = checked_product(
        {nodes, static_cast<std::size_t>(topology.edge_harmonics),
         static_cast<std::size_t>(topology.channels)});
    const std::size_t m0 = checked_product({nodes, hidden_components, static_cast<std::size_t>(topology.channels)});
    const std::size_t phi1 = checked_product(
        {nodes, phi_components, static_cast<std::size_t>(topology.channels)});
    const std::size_t scalar = checked_product({nodes, static_cast<std::size_t>(topology.channels)});
    // The single-layer order has no R1/A1/M1 leg, so the a1, a1_adj, m1 and
    // m1_adj views are never read: the workspace ensure leaves them empty
    // and their terms drop out of the float sum (4*a0 is a0+a0_adj+a1+
    // a1_adj, 3*scalar is m1+m1_adj+m0_scalar_adj). The two-layer order
    // reads every one of them and keeps the full terms.
    const std::size_t a_slabs = single_layer ? 2u : 4u;
    const std::size_t scalar_slabs = single_layer ? 1u : 3u;
    std::size_t floats = checked_sum({
        checked_product({2u, phi0}), checked_product({a_slabs, a0}),
        checked_product({4u, m0}), checked_product({2u, phi1}),
        checked_product({scalar_slabs, scalar}),
        // Split H1 uses S1 and S1_adj. Field composition additionally
        // needs S0 and S0_adj. The GEMM-structured field
        // legs add one forward Z_p and one reverse angular-mix temp per
        // compiled path, each holding capacity_nodes*(2*L_max+1)*channels.
        split_h1 ? checked_product({2u, m0}) : std::size_t(0),
        field_coupling ? checked_product({2u, m0}) : std::size_t(0),
        field_coupling ? checked_product({2u, field_paths, field_components,
            nodes,
            static_cast<std::size_t>(topology.channels)})
            : std::size_t(0)});
    if (reuse) {
        // Adjoint reuse rebinds the bound adjoints onto dead forward slabs,
        // so their separate storage is not part of the estimate. The bound
        // set is a subset of the counted slabs by construction, so the
        // subtraction cannot underflow.
        floats -= checked_product({nodes, foundation_reuse_bound_node_floats(
            topology, active_types, phi_components, hidden_components, single_layer)});
    }
    return checked_sum({checked_product({floats, scalar_size}),
        checked_product({4u, nodes, scalar_size}),
        // Per-path field-adjoint partial slots ([num_paths, 3] doubles) the
        // staged field reduce writes before the final fixed-range sum.
        field_coupling ? checked_product({field_paths, 3u, sizeof(double)})
            : std::size_t(0)});
}

// Final fixed-range sum of the per-path field-adjoint partials into the three
// field components. Every path slot holds one deterministic path reduction, so
// the join order is fixed by the Kokkos reduction tree; final() assigns (not
// accumulates) the global field adjoint, matching the legacy kernel contract.
struct FieldAdjointPartialSumReducer {
    using value_type = double[];

    static constexpr unsigned value_count = 3;

    Kokkos::View<const double*> path_partial;
    Kokkos::View<double*> electric_field_adj;

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::size_t path, double local[]) const {
        for (int component=0; component<3; ++component)
            local[component] += path_partial(
                static_cast<std::size_t>(path)*3
                +static_cast<std::size_t>(component));
    }

    KOKKOS_INLINE_FUNCTION
    void init(double update[]) const {
        for (int component=0; component<3; ++component)
            update[component] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(double dst[], const double src[]) const {
        for (int component=0; component<3; ++component)
            dst[component] += src[component];
    }

    KOKKOS_INLINE_FUNCTION
    void final(double update[]) const {
        for (int component=0; component<3; ++component)
            electric_field_adj(component) = update[component];
    }
};

// Exact device bytes of the per-evaluation foundation-active compact edge
// stream at the given candidate capacity: receiver/species offsets, the
// transient producer count scratch, four compact identity arrays, packed
// geometry plus R0/R1 spline metadata, and the float directed edge forces.
// Per candidate edge this is 64 B: 20 B of int identity and adapter arrays,
// 16 B of packed geometry, 8 B of R0 and 8 B of R1 spline metadata, and
// 12 B of directed forces.
std::size_t foundation_active_stream_bytes(
    const std::size_t nodes, const std::size_t edges,
    const std::size_t active_types, const std::size_t scalar_size)
{
    const std::size_t stride = active_types+1;
    return checked_sum({
        checked_product({nodes+1, sizeof(int)}),
        checked_product({2u, nodes, stride, sizeof(int)}),
        checked_product({edges, 4u*sizeof(int)}),
        // packed-edge receiver adapter metadata (one int per compact edge)
        checked_product({edges, sizeof(int)}),
        checked_product({edges,
            4u*scalar_size+scalar_size+sizeof(int)}),
        // R1 spline coordinate plus interval (the R0 pair rides the term
        // above): both interactions evaluate their own spline lookup.
        checked_product({edges, scalar_size+sizeof(int)}),
        checked_product({edges, 3u, scalar_size})});
}

// Exact device bytes of the deterministic staged route's own allocations,
// each counted exactly when the loaded selection allocates it: the
// source-row index's two int views (nodes+1 row offsets plus one slot per
// compact edge), and the ordered stress fold's per-block partials (nine
// folded slot sums, one double each, per foundation_stress_block_threads-
// thread block over the node rows, one 32-lane warp per row). A selection
// that allocates none of them adds zero.
std::size_t foundation_deterministic_route_bytes(
    const std::size_t nodes, const std::size_t edges,
    const bool source_row_index, const bool stress_partials)
{
    std::size_t bytes = 0;
    if (source_row_index)
        bytes = checked_sum({
            checked_product({nodes+1, sizeof(int)}),
            checked_product({edges, sizeof(int)})});
    if (stress_partials) {
        const std::size_t stress_threads = 32*nodes;
        const std::size_t blocks = (stress_threads
            +static_cast<std::size_t>(foundation_stress_block_threads)-1)
            /static_cast<std::size_t>(foundation_stress_block_threads);
        bytes = checked_sum({bytes,
            checked_product({9u, blocks, sizeof(double)})});
    }
    return bytes;
}

template <typename View>
void upload_vector(View& destination, const std::vector<typename View::value_type>& source)
{
    if (source.empty()) {
        destination = View();
        return;
    }
    destination = View(Kokkos::view_alloc("foundation pipeline table", Kokkos::WithoutInitializing), source.size());
    auto host = Kokkos::create_mirror_view(destination);
    std::copy(source.begin(), source.end(), host.data());
    Kokkos::deep_copy(destination, host);
}

template <typename View>
void upload_vector(View& destination, const std::vector<int>& source)
{
    if (source.empty()) {
        destination = View();
        return;
    }
    destination = View(Kokkos::view_alloc("foundation pipeline index table", Kokkos::WithoutInitializing), source.size());
    auto host = Kokkos::create_mirror_view(destination);
    std::copy(source.begin(), source.end(), host.data());
    Kokkos::deep_copy(destination, host);
}

template <typename Precision>
void append_cubic_coefficients(
    std::vector<Precision>& destination,
    const std::vector<double>& values,
    const std::vector<double>& derivatives,
    const int output_width,
    const double h,
    const bool coefficients_contiguous = false)
{
    if (output_width <= 0
        || values.size() != derivatives.size()
        || values.size() % static_cast<std::size_t>(output_width) != 0)
        throw std::invalid_argument("Foundation radial spline table has invalid extents.");
    const int knots = static_cast<int>(values.size()/output_width);
    const int intervals = knots-1;
    if (intervals <= 0)
        throw std::invalid_argument("Foundation radial spline table has too few knots.");
    const auto emit = [&](const int interval, const int coefficient, const int output) {
        const std::size_t index =
            static_cast<std::size_t>(interval)*output_width+output;
        const std::size_t next =
            static_cast<std::size_t>(interval+1)*output_width+output;
        double value = 0.0;
        if (coefficient == 0)
            value = values[index];
        else if (coefficient == 1)
            value = derivatives[index];
        else if (coefficient == 2)
            value = (-3.0*values[index]-2.0*h*derivatives[index]
                +3.0*values[next]-h*derivatives[next])/(h*h);
        else
            value = (2.0*values[index]+h*derivatives[index]
                -2.0*values[next]+h*derivatives[next])/(h*h*h);
        if (!std::isfinite(value))
            throw std::invalid_argument("Foundation radial coefficients are non-finite.");
        destination.push_back(static_cast<Precision>(value));
    };
    if (coefficients_contiguous) {
        // [interval][output][4]: the four cubic coefficients of one output
        // are contiguous, so a lane reads one 16-byte vector per path.
        for (int interval=0; interval<intervals; ++interval)
            for (int output=0; output<output_width; ++output)
                for (int coefficient=0; coefficient<4; ++coefficient)
                    emit(interval, coefficient, output);
    } else {
        // [interval][4][output]: coefficient-major, the R0 table layout.
        for (int interval=0; interval<intervals; ++interval)
            for (int coefficient=0; coefficient<4; ++coefficient)
                for (int output=0; output<output_width; ++output)
                    emit(interval, coefficient, output);
    }
}

std::vector<double> transpose_spline_rows(
    const std::vector<std::vector<double>>& rows,
    const int output_width)
{
    if (output_width <= 0 || static_cast<int>(rows.size()) != output_width
        || rows.empty())
        throw std::invalid_argument("Foundation radial spline width is invalid.");
    const std::size_t knots = rows.front().size();
    if (knots < 2)
        throw std::invalid_argument("Foundation radial spline has too few knots.");
    std::vector<double> result;
    result.reserve(knots*static_cast<std::size_t>(output_width));
        for (std::size_t knot=0; knot<knots; ++knot)
            for (int output=0; output<output_width; ++output) {
                if (rows[output].size() != knots
                    || !std::isfinite(rows[output][knot]))
                    throw std::invalid_argument(
                        "Foundation radial spline rows are inconsistent.");
                result.push_back(rows[output][knot]);
            }
    return result;
}

// The staged gradient folds' fixed chunk length: one work item sums at
// most this many consecutive compact edges of one coefficient cell into
// one partial, and one work item per cell combines the cell's chunk
// partials in ascending slot order, so no atomicAdd reaches a
// coefficient table or a partials table and a replay stays repeatable.
constexpr int foundation_pipeline_gradient_fold_chunk_edges = 16;

void build_gradient_chunk_lists(
    const std::vector<int>& cell_offsets,
    std::vector<int>* chunk_begins,
    std::vector<int>* chunk_ends,
    std::vector<int>* cell_chunk_offsets)
{
    // cell_offsets holds cell_count+1 slot offsets into the fold's compact
    // edge list. Each cell's non-empty chunks of
    // foundation_pipeline_gradient_fold_chunk_edges consecutive slots are
    // listed in ascending slot order; chunk_begins and chunk_ends hold
    // each chunk's half-open slot range and cell_chunk_offsets the
    // cell_count+1 chunk-item offsets. A cell with no edges has no chunk
    // and the combine still writes its zero entry.
    const std::size_t cell_count = cell_offsets.size()-1;
    chunk_begins->clear();
    chunk_ends->clear();
    cell_chunk_offsets->assign(cell_count+1, 0);
    for (std::size_t cell=0; cell<cell_count; ++cell) {
        const int begin = cell_offsets[cell];
        const int end = cell_offsets[cell+1];
        for (int slot=begin; slot<end;
            slot+=foundation_pipeline_gradient_fold_chunk_edges) {
            chunk_begins->push_back(slot);
            chunk_ends->push_back(std::min(
                end,
                slot+foundation_pipeline_gradient_fold_chunk_edges));
        }
        (*cell_chunk_offsets)[cell+1]
            = static_cast<int>(chunk_begins->size());
    }
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// One 32-lane warp owns one receiver row of the compact foundation edge
// stream; a 128-thread block carries four rows.
constexpr int foundation_pipeline_force_block_threads = 128;

__device__ __forceinline__ double foundation_pipeline_forces_warp_sum(
    double value)
{
#if defined(KOKKOS_ENABLE_HIP)
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor(value, offset, 32);
#else
    constexpr unsigned mask = ~0u;
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor_sync(mask, value, offset);
#endif
    return value;
}

// k_forces-shaped direct-foundation finalizer. Per compact edge the A0/A1
// density derivative scales (the XL dot*inverse^2 convention, no separate
// interval scaling because the producer pre-cast local coordinates) are
// combined into one packed-direction compact-force update; the updated edge
// force is scattered to its source atom with FP64 atomics while each lane
// accumulates a double partial, and the full 32-lane group sum becomes one
// receiver subtraction issued by lane 0. The row guard and density gate are
// uniform within each group; HIP uses an explicit 32-lane shuffle width
// on its 64-lane wavefronts. Rows without edges contribute an
// exactly zero receiver correction.
template <typename Precision>
__global__ void foundation_pipeline_forces_kernel(
    const int* __restrict__ row_to_node,
    const int* __restrict__ receiver_feature_indices,
    const int* __restrict__ receiver_offsets,
    const int* __restrict__ neigh_indices,
    const int* __restrict__ pair_types,
    const Precision* __restrict__ geometry,
    const int* __restrict__ r0_spline_intervals,
    const Precision* __restrict__ r0_spline_coordinates,
    const int* __restrict__ r1_spline_intervals,
    const Precision* __restrict__ r1_spline_coordinates,
    const RadialFunctionSetKokkos<double> spline0,
    const RadialFunctionSetKokkos<double> spline1,
    const Precision* __restrict__ density_dot0,
    const Precision* __restrict__ density_dot1,
    const Precision* __restrict__ inverse_density0,
    const Precision* __restrict__ inverse_density1,
    Precision* __restrict__ compact_forces,
    double* __restrict__ atom_forces,
    const bool a0_scaled,
    const bool a1_scaled,
    const double* __restrict__ edge_weights,
    const int num_rows)
{
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= num_rows) return;
    const int node = row_to_node[row];
    const Precision density_scale0 = a0_scaled ? density_dot0[node] : Precision(0);
    const Precision density_scale1 = a1_scaled ? density_dot1[node] : Precision(0);
    const Precision inverse_scale0 = a0_scaled
        ? inverse_density0[node]*inverse_density0[node] : Precision(0);
    const Precision inverse_scale1 = a1_scaled
        ? inverse_density1[node]*inverse_density1[node] : Precision(0);
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    const int begin = receiver_offsets[row];
    const int end = receiver_offsets[row+1];
    for (int edge=begin+lane; edge<end; edge+=32) {
        if (density_scale0 != Precision(0) || density_scale1 != Precision(0)) {
            Precision scale = Precision(0);
            if (a0_scaled) {
                const auto point0 =
                    spline0.cached_evaluation_point(
                        r0_spline_intervals[edge],
                        static_cast<double>(r0_spline_coordinates[edge]));
                Precision value = Precision(0);
                Precision derivative = Precision(0);
                if constexpr (std::is_same_v<Precision,float>)
                    spline0.evaluate_function_float(
                        pair_types[edge], point0, 0, value, derivative);
                else
                    spline0.evaluate_function(
                        pair_types[edge], point0, 0, value, derivative);
                scale += density_scale0*inverse_scale0*derivative;
            }
            if (a1_scaled) {
                const auto point1 =
                    spline1.cached_evaluation_point(
                        r1_spline_intervals[edge],
                        static_cast<double>(r1_spline_coordinates[edge]));
                Precision value = Precision(0);
                Precision derivative = Precision(0);
                if constexpr (std::is_same_v<Precision,float>)
                    spline1.evaluate_function_float(
                        pair_types[edge], point1, 0, value, derivative);
                else
                    spline1.evaluate_function(
                        pair_types[edge], point1, 0, value, derivative);
                scale += density_scale1*inverse_scale1*derivative;
            }
            // The alchemical edge weight scales the density term, as
            // whole-module reverse_A0_scaled and reverse_A1_scaled do.
            if (edge_weights != nullptr)
                scale *= static_cast<Precision>(edge_weights[edge]);
            compact_forces[3*edge] += scale*geometry[4*edge];
            compact_forces[3*edge+1] += scale*geometry[4*edge+1];
            compact_forces[3*edge+2] += scale*geometry[4*edge+2];
        }
        const int source = neigh_indices[edge];
        const double force[3] = {
            static_cast<double>(compact_forces[3*edge]),
            static_cast<double>(compact_forces[3*edge+1]),
            static_cast<double>(compact_forces[3*edge+2])};
        atomicAdd(atom_forces+3*source, force[0]);
        atomicAdd(atom_forces+3*source+1, force[1]);
        atomicAdd(atom_forces+3*source+2, force[2]);
        fx += force[0];
        fy += force[1];
        fz += force[2];
    }
    fx = foundation_pipeline_forces_warp_sum(fx);
    fy = foundation_pipeline_forces_warp_sum(fy);
    fz = foundation_pipeline_forces_warp_sum(fz);
    if (lane == 0) {
        // A row owns a receiver index; its force row is that receiver's
        // feature node, which differs once receivers are a subset.
        const int receiver = receiver_feature_indices[node];
        atomicAdd(atom_forces+3*receiver, -fx);
        atomicAdd(atom_forces+3*receiver+1, -fy);
        atomicAdd(atom_forces+3*receiver+2, -fz);
    }
}

#if defined(KOKKOS_ENABLE_HIP)
__device__ __forceinline__ float foundation_fast_f64_to_f32(const double d)
{
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    const unsigned long long u =
        static_cast<unsigned long long>(__double_as_longlong(d));
    const unsigned int sign = static_cast<unsigned int>(u >> 32) & 0x80000000u;
    const unsigned int exp = static_cast<unsigned int>((u >> 52) & 0x7ffu);
    const unsigned long long frac = u & 0x000fffffffffffffull;
    unsigned int out;
    if (exp == 0x7ffu) {
        out = sign | 0x7f800000u
            | (frac ? (0x00400000u | static_cast<unsigned int>(frac >> 29)) : 0u);
    } else if (exp > 1150u) {
        out = sign | 0x7f800000u;
    } else if (exp >= 897u) {
        const unsigned int f_exp = exp - 896u;
        const unsigned int f_mant = static_cast<unsigned int>(frac >> 29);
        const unsigned long long rem = frac & 0x1fffffffull;
        constexpr unsigned long long half = 0x10000000ull;
        unsigned int mag = (f_exp << 23) | f_mant;
        if (rem > half || (rem == half && (f_mant & 1u)))
            mag += 1u;
        out = sign | mag;
    } else if (exp >= 872u) {
        const unsigned long long sig = (1ull << 52) | frac;
        const unsigned int shift = 897u - exp + 29u;
        unsigned int f_mant = static_cast<unsigned int>(sig >> shift);
        const unsigned long long mask = (1ull << shift) - 1ull;
        const unsigned long long rem = sig & mask;
        const unsigned long long half = 1ull << (shift - 1u);
        if (rem > half || (rem == half && (f_mant & 1u)))
            f_mant += 1u;
        out = sign | f_mant;
    } else {
        out = sign;
    }
    return __uint_as_float(out);
#else
    return static_cast<float>(d);
#endif
}

__device__ __forceinline__ double foundation_fast_f32_to_f64(const float f)
{
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    const unsigned int u = __float_as_uint(f);
    const unsigned long long sign =
        static_cast<unsigned long long>(u >> 31) << 63;
    const unsigned int exp = (u >> 23) & 0xffu;
    const unsigned int frac = u & 0x7fffffu;
    unsigned long long out;
    if (exp == 0xffu) {
        out = sign | (0x7ffull << 52)
            | (frac ? ((1ull << 51)
                | (static_cast<unsigned long long>(frac) << 29)) : 0ull);
    } else if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            const int lz = __clz(frac) - 8;
            const unsigned long long d_exp =
                static_cast<unsigned long long>(897 - lz);
            const unsigned long long d_frac =
                static_cast<unsigned long long>((frac << lz) & 0x7fffffu) << 29;
            out = sign | (d_exp << 52) | d_frac;
        }
    } else {
        out = sign | (static_cast<unsigned long long>(exp + 896u) << 52)
            | (static_cast<unsigned long long>(frac) << 29);
    }
    return __longlong_as_double(static_cast<long long>(out));
#else
    return static_cast<double>(f);
#endif
}

__global__ void __launch_bounds__(256)
foundation_convert_f64_to_f32_kernel(
    const double* __restrict__ src,
    float* __restrict__ dst,
    const std::size_t count)
{
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (idx < count)
        dst[idx] = foundation_fast_f64_to_f32(src[idx]);
}

__global__ void __launch_bounds__(256)
foundation_convert_f32_to_f64_kernel(
    const float* __restrict__ src,
    double* __restrict__ dst,
    const std::size_t count)
{
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (idx < count)
        dst[idx] = foundation_fast_f32_to_f64(src[idx]);
}

__global__ void __launch_bounds__(256)
foundation_pack_density_spline_f32_kernel(
    const double* __restrict__ src,
    float* __restrict__ dst,
    const int pair_count,
    const int interval_count,
    const int func_count)
{
    const int total = pair_count * interval_count;
    const int idx = static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    if (idx >= total)
        return;
    const std::size_t base = static_cast<std::size_t>(idx) * 4u
        * static_cast<std::size_t>(func_count);
    dst[idx*4 + 0] = foundation_fast_f64_to_f32(src[base + 0u * func_count]);
    dst[idx*4 + 1] = foundation_fast_f64_to_f32(src[base + 1u * func_count]);
    dst[idx*4 + 2] = foundation_fast_f64_to_f32(src[base + 2u * func_count]);
    dst[idx*4 + 3] = foundation_fast_f64_to_f32(src[base + 3u * func_count]);
}

__device__ __forceinline__ void foundation_eval_density_spline_f32(
    const float* __restrict__ coeffs,
    const int interval_count,
    const int pair,
    const int interval,
    const float x,
    float& value,
    float& derivative)
{
    if (interval < 0) {
        value = 0.0f;
        derivative = 0.0f;
        return;
    }
    const float4 c = *reinterpret_cast<const float4*>(
        coeffs + (static_cast<std::size_t>(pair) * interval_count + interval) * 4u);
    value = c.x + x*(c.y + x*(c.z + x*c.w));
    derivative = c.y + x*(2.0f*c.z + 3.0f*x*c.w);
}

__device__ __forceinline__ float foundation_pipeline_forces_warp_sum_f32(
    float value)
{
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor(value, offset, 32);
    return value;
}

__device__ __forceinline__ void foundation_atomic_add3_f32_pipelined(
    float* dst, const float v0, const float v1, const float v2)
{
    unsigned int* u = reinterpret_cast<unsigned int*>(dst);
    unsigned int o0 =
        __hip_atomic_load(u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int o1 =
        __hip_atomic_load(u + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int o2 =
        __hip_atomic_load(u + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int r0 =
        atomicCAS(u, o0, __float_as_uint(__uint_as_float(o0) + v0));
    unsigned int r1 =
        atomicCAS(u + 1, o1, __float_as_uint(__uint_as_float(o1) + v1));
    unsigned int r2 =
        atomicCAS(u + 2, o2, __float_as_uint(__uint_as_float(o2) + v2));
    if (__builtin_expect((r0 ^ o0) | (r1 ^ o1) | (r2 ^ o2), 0)) {
        while (r0 != o0) {
            o0 = r0;
            r0 = atomicCAS(u, o0, __float_as_uint(__uint_as_float(o0) + v0));
        }
        while (r1 != o1) {
            o1 = r1;
            r1 = atomicCAS(
                u + 1, o1, __float_as_uint(__uint_as_float(o1) + v1));
        }
        while (r2 != o2) {
            o2 = r2;
            r2 = atomicCAS(
                u + 2, o2, __float_as_uint(__uint_as_float(o2) + v2));
        }
    }
}

template <bool PipelinedCas = false>
__global__ void __launch_bounds__(foundation_pipeline_force_block_threads)
foundation_pipeline_forces_f32_kernel(
    const int* __restrict__ row_to_node,
    const int* __restrict__ receiver_feature_indices,
    const int* __restrict__ receiver_offsets,
    const int* __restrict__ neigh_indices,
    const int* __restrict__ pair_types,
    const float* __restrict__ geometry,
    const int* __restrict__ r0_spline_intervals,
    const float* __restrict__ r0_spline_coordinates,
    const int* __restrict__ r1_spline_intervals,
    const float* __restrict__ r1_spline_coordinates,
    const float* __restrict__ density0_coeffs,
    const int density0_intervals,
    const float* __restrict__ density1_coeffs,
    const int density1_intervals,
    const float* __restrict__ density_dot0,
    const float* __restrict__ density_dot1,
    const float* __restrict__ inverse_density0,
    const float* __restrict__ inverse_density1,
    float* __restrict__ compact_forces,
    float* __restrict__ atom_forces_f32,
    const bool a0_scaled,
    const bool a1_scaled,
    const int num_rows)
{
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= num_rows) return;
    const int node = row_to_node[row];
    const float density_scale0 = a0_scaled ? density_dot0[node] : 0.0f;
    const float density_scale1 = a1_scaled ? density_dot1[node] : 0.0f;
    const float inverse_scale0 = a0_scaled
        ? inverse_density0[node]*inverse_density0[node] : 0.0f;
    const float inverse_scale1 = a1_scaled
        ? inverse_density1[node]*inverse_density1[node] : 0.0f;
    const bool apply_density =
        density_scale0 != 0.0f || density_scale1 != 0.0f;
    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;
    const int begin = receiver_offsets[row];
    const int end = receiver_offsets[row+1];
    for (int edge=begin+lane; edge<end; edge+=32) {
        float cf0 = compact_forces[3*edge];
        float cf1 = compact_forces[3*edge+1];
        float cf2 = compact_forces[3*edge+2];
        if (apply_density) {
            const int pair = pair_types[edge];
            float scale = 0.0f;
            if (a0_scaled) {
                float value = 0.0f;
                float derivative = 0.0f;
                foundation_eval_density_spline_f32(
                    density0_coeffs, density0_intervals, pair,
                    r0_spline_intervals[edge], r0_spline_coordinates[edge],
                    value, derivative);
                scale += density_scale0*inverse_scale0*derivative;
            }
            if (a1_scaled) {
                float value = 0.0f;
                float derivative = 0.0f;
                foundation_eval_density_spline_f32(
                    density1_coeffs, density1_intervals, pair,
                    r1_spline_intervals[edge], r1_spline_coordinates[edge],
                    value, derivative);
                scale += density_scale1*inverse_scale1*derivative;
            }
            const float4 g = *reinterpret_cast<const float4*>(geometry + 4*edge);
            cf0 += scale*g.x;
            cf1 += scale*g.y;
            cf2 += scale*g.z;
            compact_forces[3*edge] = cf0;
            compact_forces[3*edge+1] = cf1;
            compact_forces[3*edge+2] = cf2;
        }
        const int source = neigh_indices[edge];
        if constexpr (PipelinedCas) {
            foundation_atomic_add3_f32_pipelined(
                atom_forces_f32 + 3*source, cf0, cf1, cf2);
        } else {
            atomicAdd(atom_forces_f32 + 3*source, cf0);
            atomicAdd(atom_forces_f32 + 3*source + 1, cf1);
            atomicAdd(atom_forces_f32 + 3*source + 2, cf2);
        }
        fx += cf0;
        fy += cf1;
        fz += cf2;
    }
    fx = foundation_pipeline_forces_warp_sum_f32(fx);
    fy = foundation_pipeline_forces_warp_sum_f32(fy);
    fz = foundation_pipeline_forces_warp_sum_f32(fz);
    if (lane == 0) {
        const int receiver = receiver_feature_indices[node];
        if constexpr (PipelinedCas) {
            foundation_atomic_add3_f32_pipelined(
                atom_forces_f32 + 3*receiver, -fx, -fy, -fz);
        } else {
            atomicAdd(atom_forces_f32 + 3*receiver, -fx);
            atomicAdd(atom_forces_f32 + 3*receiver + 1, -fy);
            atomicAdd(atom_forces_f32 + 3*receiver + 2, -fz);
        }
    }
}
#endif

// Opt-in ordered companions of the kernel above, selected at the finalize
// transition when the loaded bundle carries a deterministic reverse-stage
// variant (the owner's decision of 2026-12-09 keeps the deterministic route
// opt-in, so the default variants keep the kernel above and its launch
// unchanged). The ordered finalize is two stream-ordered launches: the
// correction kernel below applies the density corrections exactly as the
// kernel above does — each compact edge corrected exactly once by its
// receiver row's warp — and the ordered accumulate that follows reads the
// corrected compact forces only after that launch completed, so no
// ordering between warps of one launch is ever needed; the accumulate
// never reads a value a concurrent warp might still be writing.
template <typename Precision>
__global__ void foundation_pipeline_forces_correction_kernel(
    const int* __restrict__ row_to_node,
    const int* __restrict__ receiver_offsets,
    const int* __restrict__ pair_types,
    const Precision* __restrict__ geometry,
    const int* __restrict__ r0_spline_intervals,
    const Precision* __restrict__ r0_spline_coordinates,
    const int* __restrict__ r1_spline_intervals,
    const Precision* __restrict__ r1_spline_coordinates,
    const RadialFunctionSetKokkos<double> spline0,
    const RadialFunctionSetKokkos<double> spline1,
    const Precision* __restrict__ density_dot0,
    const Precision* __restrict__ density_dot1,
    const Precision* __restrict__ inverse_density0,
    const Precision* __restrict__ inverse_density1,
    Precision* __restrict__ compact_forces,
    const bool a0_scaled,
    const bool a1_scaled,
    const double* __restrict__ edge_weights,
    const int num_rows)
{
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= num_rows) return;
    const int node = row_to_node[row];
    const Precision density_scale0 = a0_scaled ? density_dot0[node] : Precision(0);
    const Precision density_scale1 = a1_scaled ? density_dot1[node] : Precision(0);
    const Precision inverse_scale0 = a0_scaled
        ? inverse_density0[node]*inverse_density0[node] : Precision(0);
    const Precision inverse_scale1 = a1_scaled
        ? inverse_density1[node]*inverse_density1[node] : Precision(0);
    const int begin = receiver_offsets[row];
    const int end = receiver_offsets[row+1];
    for (int edge=begin+lane; edge<end; edge+=32) {
        if (density_scale0 != Precision(0) || density_scale1 != Precision(0)) {
            Precision scale = Precision(0);
            if (a0_scaled) {
                const auto point0 =
                    spline0.cached_evaluation_point(
                        r0_spline_intervals[edge],
                        static_cast<double>(r0_spline_coordinates[edge]));
                Precision value = Precision(0);
                Precision derivative = Precision(0);
                if constexpr (std::is_same_v<Precision,float>)
                    spline0.evaluate_function_float(
                        pair_types[edge], point0, 0, value, derivative);
                else
                    spline0.evaluate_function(
                        pair_types[edge], point0, 0, value, derivative);
                scale += density_scale0*inverse_scale0*derivative;
            }
            if (a1_scaled) {
                const auto point1 =
                    spline1.cached_evaluation_point(
                        r1_spline_intervals[edge],
                        static_cast<double>(r1_spline_coordinates[edge]));
                Precision value = Precision(0);
                Precision derivative = Precision(0);
                if constexpr (std::is_same_v<Precision,float>)
                    spline1.evaluate_function_float(
                        pair_types[edge], point1, 0, value, derivative);
                else
                    spline1.evaluate_function(
                        pair_types[edge], point1, 0, value, derivative);
                scale += density_scale1*inverse_scale1*derivative;
            }
            // The alchemical edge weight scales the density term, as
            // whole-module reverse_A0_scaled and reverse_A1_scaled do.
            if (edge_weights != nullptr)
                scale *= static_cast<Precision>(edge_weights[edge]);
            compact_forces[3*edge] += scale*geometry[4*edge];
            compact_forces[3*edge+1] += scale*geometry[4*edge+1];
            compact_forces[3*edge+2] += scale*geometry[4*edge+2];
        }
    }
}

// The ordered accumulate: one 32-lane warp owns one atom_forces feature
// row and produces all three of its elements once. A feature that owns a
// receiver row (node_to_row >= 0) sums its row's incoming compact edges
// (+F(e); the evaluator's source-row index lists them in ascending edge
// order) and its row's outgoing edges (-F(e); receiver_offsets); a ghost
// feature owns no receiver row and is not listed by the source-row index,
// so its warp walks the whole compact stream in ascending edge order and
// keeps the edges it sources. Lanes stride each segment — a fixed
// per-lane edge order — and the warp tree above combines the partials in
// a fixed lane order, the same structure the kernel above already uses
// for a row's receiver reaction; lane 0 then stores the row once.
template <typename Precision>
__global__ void foundation_pipeline_forces_ordered_kernel(
    const int* __restrict__ node_to_row,
    const int* __restrict__ receiver_offsets,
    const int* __restrict__ neigh_indices,
    const int* __restrict__ source_row_offsets,
    const int* __restrict__ source_row_edges,
    const Precision* __restrict__ compact_forces,
    double* __restrict__ atom_forces,
    const int num_rows,
    const int num_features)
{
    const int feature = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (feature >= num_features) return;
    const int row = node_to_row[feature];
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    if (row >= 0) {
        const int in_begin = source_row_offsets[row];
        const int in_end = source_row_offsets[row+1];
        for (int slot=in_begin+lane; slot<in_end; slot+=32) {
            const int edge = source_row_edges[slot];
            fx += static_cast<double>(compact_forces[3*edge]);
            fy += static_cast<double>(compact_forces[3*edge+1]);
            fz += static_cast<double>(compact_forces[3*edge+2]);
        }
        const int out_begin = receiver_offsets[row];
        const int out_end = receiver_offsets[row+1];
        for (int edge=out_begin+lane; edge<out_end; edge+=32) {
            fx -= static_cast<double>(compact_forces[3*edge]);
            fy -= static_cast<double>(compact_forces[3*edge+1]);
            fz -= static_cast<double>(compact_forces[3*edge+2]);
        }
    } else {
        // A ghost feature is a source only: today's kernel scatters its
        // edges from the receiver rows' warps, and the ordered path keeps
        // every term by letting the feature's own warp collect them.
        const int edges = receiver_offsets[num_rows];
        for (int edge=lane; edge<edges; edge+=32) {
            if (neigh_indices[edge] == feature) {
                fx += static_cast<double>(compact_forces[3*edge]);
                fy += static_cast<double>(compact_forces[3*edge+1]);
                fz += static_cast<double>(compact_forces[3*edge+2]);
            }
        }
    }
    fx = foundation_pipeline_forces_warp_sum(fx);
    fy = foundation_pipeline_forces_warp_sum(fy);
    fz = foundation_pipeline_forces_warp_sum(fz);
    if (lane == 0) {
        atom_forces[3*feature] = fx;
        atom_forces[3*feature+1] = fy;
        atom_forces[3*feature+2] = fz;
    }
}

// Warp-per-node active edge rebuild: one 32-lane warp owns one receiver row
// and a 128-thread block carries four rows. Node-invariant geometry (cell,
// node displacement, reference node position) is loaded once per warp outside
// the lane-strided candidate loop; candidate classification keeps the exact
// double-precision sqrt/cutoff decision.
constexpr int foundation_pipeline_edge_block_threads = 128;
constexpr int foundation_pipeline_edge_warps_per_block = 4;
constexpr int foundation_pipeline_edge_warp_lanes = 32;

enum class FoundationEdgeGeometryMode {
    Segmented,
    Shift,
    Fractional,
    Plain,
    Explicit
};

template <typename Precision>
struct FoundationActiveEdgeParams {
    const int* row_to_node = nullptr;
    const int* node_to_row = nullptr;
    const int* node_types = nullptr;
    const int* first_neigh = nullptr;
    const int* neigh_count = nullptr;
    const int* neigh_indices = nullptr;
    const int* neigh_types = nullptr;
    const int* type_to_active = nullptr;
    const double* reference_xyz = nullptr;
    const double* reference_positions = nullptr;
    const int* edge_shifts = nullptr;
    const double* displacements = nullptr;
    const double* cell = nullptr;
    const double* batch_positions = nullptr;
    const int* batch_shifts = nullptr;
    const std::int64_t* batch_offsets = nullptr;
    const double* batch_cells = nullptr;
    const double* explicit_xyz = nullptr;
    const double* explicit_r = nullptr;
    int* invalid = nullptr;
    std::size_t batch_graph_count = 0;
    bool positions_mode = false;
    bool segmented_geometry = false;
    bool shift_geometry = false;
    bool fractional_geometry = false;
    double cutoff = 0.0;
    double cutoff_squared = 0.0;
    double spline_min = 0.0;
    double r0_spline_h = 0.0;
    double r1_spline_h = 0.0;
    double r0_inv_h = 0.0;
    double r1_inv_h = 0.0;
    int r0_spline_interval_count = 0;
    int r1_spline_interval_count = 0;
    int active_count = 0;
    int num_nodes = 0;
    int window_begin = 0;
    int window_count = 0;
    int window_edge_base = 0;
    int* counts = nullptr;
    const int* neighbor_offsets = nullptr;
    int* compact_indices = nullptr;
    int* compact_rows = nullptr;
    int* packed_receivers = nullptr;
    int* compact_pairs = nullptr;
    int* compact_originals = nullptr;
    Precision* geometry = nullptr;
    int* r0_intervals = nullptr;
    Precision* r0_coordinates = nullptr;
    int* r1_intervals = nullptr;
    Precision* r1_coordinates = nullptr;
    double* compact_edge_weights = nullptr;
    const double* alchemical_edges = nullptr;
    bool gather_edge_weights = false;
    Precision* inverse_density0 = nullptr;
    Precision* inverse_density1 = nullptr;
    RadialFunctionSetKokkos<double> spline0;
    RadialFunctionSetKokkos<double> spline1;
    bool density0_enabled = false;
    bool density1_enabled = false;
    bool use_f32_edge_path = false;
    const float* reference_xyz_f32 = nullptr;
    const float* displacements_f32 = nullptr;
    const float* cell_f32 = nullptr;
    float cutoff_f32 = 0.0f;
    float cutoff_squared_f32 = 0.0f;
    float spline_min_f32 = 0.0f;
    float r0_spline_h_f32 = 0.0f;
    float r1_spline_h_f32 = 0.0f;
    float r0_inv_h_f32 = 0.0f;
    float r1_inv_h_f32 = 0.0f;
    const float* density0_coeffs_f32 = nullptr;
    int density0_intervals = 0;
    const float* density1_coeffs_f32 = nullptr;
    int density1_intervals = 0;
};

__device__ __forceinline__ void foundation_pipeline_edge_warp_sync()
{
#if defined(KOKKOS_ENABLE_HIP)
    __threadfence_block();
#else
    __syncwarp();
#endif
}

// Returns a 32-bit mask local to this warp's 32-lane group. HIP wave64
// executes two 32-lane groups; CUDA's warp is the group.
__device__ __forceinline__ unsigned foundation_pipeline_edge_warp_match(
    const int key)
{
#if defined(KOKKOS_ENABLE_HIP) && (defined(SYMMETRIX_DTK_HIP) || defined(__gfx928__) || defined(__gfx936__) || !defined(__HIP_DEVICE_COMPILE__))
    // DTK lacks __match_any_sync. The entire 32-lane group participates,
    // including inactive edges with key -1, so each lane can inspect its peers.
    unsigned peers = 0;
    for (int lane = 0; lane < 32; ++lane)
        if (__shfl(key, lane, 32) == key)
            peers |= 1u << lane;
    return peers;
#elif defined(KOKKOS_ENABLE_HIP)
    // The upper half of a wave64 has its match mask in the high bits.
    const unsigned base = __lane_id() & ~31u;
    const unsigned long long group = 0xffffffffull << base;
    const unsigned long long peers = __match_any_sync(group, key);
    return static_cast<unsigned>((peers >> base) & 0xffffffffull);
#else
    return __match_any_sync(0xffffffffu, key);
#endif
}

template <typename T>
__device__ __forceinline__ T foundation_pipeline_edge_warp_sum(T value)
{
#if defined(KOKKOS_ENABLE_HIP)
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor(value, offset, 32);
#else
    constexpr unsigned mask = ~0u;
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor_sync(mask, value, offset);
#endif
    return value;
}

template <typename Precision, FoundationEdgeGeometryMode Mode>
__global__ void __launch_bounds__(foundation_pipeline_edge_block_threads)
foundation_pipeline_active_count_kernel(
    const FoundationActiveEdgeParams<Precision> p)
{
    extern __shared__ int shared[];
    const int global_thread =
        static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    const int row = global_thread >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    if (row >= p.num_nodes)
        return;
    int* tallies = shared + warp_in_block*p.active_count;
    for (int slot = lane; slot < p.active_count; slot += 32)
        tallies[slot] = 0;
    foundation_pipeline_edge_warp_sync();
    const int node = p.row_to_node[row];
    const int begin = p.first_neigh[node];
    const int end = begin + p.neigh_count[node];
    std::size_t segment = 0;
    if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
        if (begin < end) {
            std::size_t lower = 0;
            std::size_t upper = p.batch_graph_count;
            while (lower+1 < upper) {
                const std::size_t middle = (lower+upper)/2;
                if (static_cast<std::int64_t>(begin)
                    < p.batch_offsets[middle])
                    upper = middle;
                else
                    lower = middle;
            }
            segment = lower;
        }
    }
    double cell0 = 0.0, cell1 = 0.0, cell2 = 0.0;
    double cell3 = 0.0, cell4 = 0.0, cell5 = 0.0;
    double cell6 = 0.0, cell7 = 0.0, cell8 = 0.0;
    double node_x = 0.0, node_y = 0.0, node_z = 0.0;
    double node_dx = 0.0, node_dy = 0.0, node_dz = 0.0;
    if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
        node_x = p.batch_positions[3*node];
        node_y = p.batch_positions[3*node+1];
        node_z = p.batch_positions[3*node+2];
        const double* cells = p.batch_cells + 9*segment;
        cell0 = cells[0]; cell1 = cells[1]; cell2 = cells[2];
        cell3 = cells[3]; cell4 = cells[4]; cell5 = cells[5];
        cell6 = cells[6]; cell7 = cells[7]; cell8 = cells[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Shift) {
        node_x = p.reference_positions[3*node];
        node_y = p.reference_positions[3*node+1];
        node_z = p.reference_positions[3*node+2];
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
        cell0 = p.cell[0]; cell1 = p.cell[1]; cell2 = p.cell[2];
        cell3 = p.cell[3]; cell4 = p.cell[4]; cell5 = p.cell[5];
        cell6 = p.cell[6]; cell7 = p.cell[7]; cell8 = p.cell[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
        cell0 = p.cell[0]; cell1 = p.cell[1]; cell2 = p.cell[2];
        cell3 = p.cell[3]; cell4 = p.cell[4]; cell5 = p.cell[5];
        cell6 = p.cell[6]; cell7 = p.cell[7]; cell8 = p.cell[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Plain) {
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
    }
    for (int edge = begin+lane; edge < end; edge += 32) {
        const int source = p.neigh_indices[edge];
        bool admitted = false;
        if constexpr (Mode == FoundationEdgeGeometryMode::Explicit) {
            const double radius = p.explicit_r[edge];
            const bool usable =
                Kokkos::isfinite(radius) && radius > 0.0;
            admitted = usable && radius < p.cutoff;
        } else {
            double dx, dy, dz;
            if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
                const double sx =
                    static_cast<double>(p.batch_shifts[3*edge]);
                const double sy =
                    static_cast<double>(p.batch_shifts[3*edge+1]);
                const double sz =
                    static_cast<double>(p.batch_shifts[3*edge+2]);
                dx = p.batch_positions[3*source] - node_x
                    + sx*cell0 + sy*cell3 + sz*cell6;
                dy = p.batch_positions[3*source+1] - node_y
                    + sx*cell1 + sy*cell4 + sz*cell7;
                dz = p.batch_positions[3*source+2] - node_z
                    + sx*cell2 + sy*cell5 + sz*cell8;
            } else if constexpr (Mode == FoundationEdgeGeometryMode::Shift) {
                const double sx =
                    static_cast<double>(p.edge_shifts[3*edge]);
                const double sy =
                    static_cast<double>(p.edge_shifts[3*edge+1]);
                const double sz =
                    static_cast<double>(p.edge_shifts[3*edge+2]);
                dx = p.reference_positions[3*source] - node_x
                    + sx*cell0 + sy*cell3 + sz*cell6
                    + p.displacements[3*source] - node_dx;
                dy = p.reference_positions[3*source+1] - node_y
                    + sx*cell1 + sy*cell4 + sz*cell7
                    + p.displacements[3*source+1] - node_dy;
                dz = p.reference_positions[3*source+2] - node_z
                    + sx*cell2 + sy*cell5 + sz*cell8
                    + p.displacements[3*source+2] - node_dz;
            } else if constexpr (
                Mode == FoundationEdgeGeometryMode::Fractional) {
                const double rx = p.reference_xyz[3*edge];
                const double ry = p.reference_xyz[3*edge+1];
                const double rz = p.reference_xyz[3*edge+2];
                const double sx = p.displacements[3*source];
                const double sy = p.displacements[3*source+1];
                const double sz = p.displacements[3*source+2];
                dx = rx*cell0 + ry*cell3 + rz*cell6 + sx - node_dx;
                dy = rx*cell1 + ry*cell4 + rz*cell7 + sy - node_dy;
                dz = rx*cell2 + ry*cell5 + rz*cell8 + sz - node_dz;
            } else {
                dx = p.reference_xyz[3*edge]
                    + p.displacements[3*source] - node_dx;
                dy = p.reference_xyz[3*edge+1]
                    + p.displacements[3*source+1] - node_dy;
                dz = p.reference_xyz[3*edge+2]
                    + p.displacements[3*source+2] - node_dz;
            }
            const double squared = dx*dx + dy*dy + dz*dz;
            if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
                if (p.invalid != nullptr)
                    atomicAdd(p.invalid, 1);
            } else {
                admitted = squared < p.cutoff_squared;
            }
        }
        if (!admitted)
            continue;
        const int species = p.type_to_active[p.neigh_types[edge]];
        atomicAdd(&tallies[species], 1);
    }
    foundation_pipeline_edge_warp_sync();
    const int stride = p.active_count+1;
    for (int slot = lane; slot < stride; slot += 32)
        p.counts[row*stride+slot] =
            slot < p.active_count ? tallies[slot] : 0;
}

template <typename Precision, FoundationEdgeGeometryMode Mode>
__global__ void __launch_bounds__(foundation_pipeline_edge_block_threads)
foundation_pipeline_active_fill_kernel(
    const FoundationActiveEdgeParams<Precision> p)
{
    extern __shared__ int shared[];
    const int global_thread =
        static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    const int local_row = global_thread >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    if (local_row >= p.window_count)
        return;
    const int row = p.window_begin + local_row;
    const int stride = p.active_count+1;
    int* cursors = shared + warp_in_block*p.active_count;
    for (int species = lane; species < p.active_count; species += 32)
        cursors[species] =
            p.neighbor_offsets[row*stride+species] - p.window_edge_base;
    foundation_pipeline_edge_warp_sync();
    const int node = p.row_to_node[row];
    const int receiver_type = p.type_to_active[p.node_types[node]];
    const int begin = p.first_neigh[node];
    const int end = begin + p.neigh_count[node];
    std::size_t segment = 0;
    if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
        if (begin < end) {
            std::size_t lower = 0;
            std::size_t upper = p.batch_graph_count;
            while (lower+1 < upper) {
                const std::size_t middle = (lower+upper)/2;
                if (static_cast<std::int64_t>(begin)
                    < p.batch_offsets[middle])
                    upper = middle;
                else
                    lower = middle;
            }
            segment = lower;
        }
    }
    double cell0 = 0.0, cell1 = 0.0, cell2 = 0.0;
    double cell3 = 0.0, cell4 = 0.0, cell5 = 0.0;
    double cell6 = 0.0, cell7 = 0.0, cell8 = 0.0;
    double node_x = 0.0, node_y = 0.0, node_z = 0.0;
    double node_dx = 0.0, node_dy = 0.0, node_dz = 0.0;
    if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
        node_x = p.batch_positions[3*node];
        node_y = p.batch_positions[3*node+1];
        node_z = p.batch_positions[3*node+2];
        const double* cells = p.batch_cells + 9*segment;
        cell0 = cells[0]; cell1 = cells[1]; cell2 = cells[2];
        cell3 = cells[3]; cell4 = cells[4]; cell5 = cells[5];
        cell6 = cells[6]; cell7 = cells[7]; cell8 = cells[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Shift) {
        node_x = p.reference_positions[3*node];
        node_y = p.reference_positions[3*node+1];
        node_z = p.reference_positions[3*node+2];
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
        cell0 = p.cell[0]; cell1 = p.cell[1]; cell2 = p.cell[2];
        cell3 = p.cell[3]; cell4 = p.cell[4]; cell5 = p.cell[5];
        cell6 = p.cell[6]; cell7 = p.cell[7]; cell8 = p.cell[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
        cell0 = p.cell[0]; cell1 = p.cell[1]; cell2 = p.cell[2];
        cell3 = p.cell[3]; cell4 = p.cell[4]; cell5 = p.cell[5];
        cell6 = p.cell[6]; cell7 = p.cell[7]; cell8 = p.cell[8];
    } else if constexpr (Mode == FoundationEdgeGeometryMode::Plain) {
        node_dx = p.displacements[3*node];
        node_dy = p.displacements[3*node+1];
        node_dz = p.displacements[3*node+2];
    }
    Precision partial0 = Precision(0);
    Precision partial1 = Precision(0);
    for (int chunk_begin = begin; chunk_begin < end;
         chunk_begin += foundation_pipeline_edge_warp_lanes) {
        const int edge = chunk_begin+lane;
        int source = -1;
        int species = -1;
        double dx = 0.0, dy = 0.0, dz = 0.0;
        double radius = 0.0;
        if (edge < end) {
            source = p.neigh_indices[edge];
            bool usable = true;
            if constexpr (Mode == FoundationEdgeGeometryMode::Explicit) {
                radius = p.explicit_r[edge];
                if (!Kokkos::isfinite(radius) || !(radius > 0.0)) {
                    usable = false;
                } else {
                    dx = p.explicit_xyz[3*edge];
                    dy = p.explicit_xyz[3*edge+1];
                    dz = p.explicit_xyz[3*edge+2];
                }
            } else {
                if constexpr (Mode == FoundationEdgeGeometryMode::Segmented) {
                    const double sx =
                        static_cast<double>(p.batch_shifts[3*edge]);
                    const double sy =
                        static_cast<double>(p.batch_shifts[3*edge+1]);
                    const double sz =
                        static_cast<double>(p.batch_shifts[3*edge+2]);
                    dx = p.batch_positions[3*source] - node_x
                        + sx*cell0 + sy*cell3 + sz*cell6;
                    dy = p.batch_positions[3*source+1] - node_y
                        + sx*cell1 + sy*cell4 + sz*cell7;
                    dz = p.batch_positions[3*source+2] - node_z
                        + sx*cell2 + sy*cell5 + sz*cell8;
                } else if constexpr (
                    Mode == FoundationEdgeGeometryMode::Shift) {
                    const double sx =
                        static_cast<double>(p.edge_shifts[3*edge]);
                    const double sy =
                        static_cast<double>(p.edge_shifts[3*edge+1]);
                    const double sz =
                        static_cast<double>(p.edge_shifts[3*edge+2]);
                    dx = p.reference_positions[3*source] - node_x
                        + sx*cell0 + sy*cell3 + sz*cell6
                        + p.displacements[3*source] - node_dx;
                    dy = p.reference_positions[3*source+1] - node_y
                        + sx*cell1 + sy*cell4 + sz*cell7
                        + p.displacements[3*source+1] - node_dy;
                    dz = p.reference_positions[3*source+2] - node_z
                        + sx*cell2 + sy*cell5 + sz*cell8
                        + p.displacements[3*source+2] - node_dz;
                } else if constexpr (
                    Mode == FoundationEdgeGeometryMode::Fractional) {
                    const double rx = p.reference_xyz[3*edge];
                    const double ry = p.reference_xyz[3*edge+1];
                    const double rz = p.reference_xyz[3*edge+2];
                    const double sx = p.displacements[3*source];
                    const double sy = p.displacements[3*source+1];
                    const double sz = p.displacements[3*source+2];
                    dx = rx*cell0 + ry*cell3 + rz*cell6 + sx - node_dx;
                    dy = rx*cell1 + ry*cell4 + rz*cell7 + sy - node_dy;
                    dz = rx*cell2 + ry*cell5 + rz*cell8 + sz - node_dz;
                } else {
                    dx = p.reference_xyz[3*edge]
                        + p.displacements[3*source] - node_dx;
                    dy = p.reference_xyz[3*edge+1]
                        + p.displacements[3*source+1] - node_dy;
                    dz = p.reference_xyz[3*edge+2]
                        + p.displacements[3*source+2] - node_dz;
                }
                double squared = dx*dx;
                squared += dy*dy;
                squared += dz*dz;
                if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
                    usable = false;
                } else {
                    radius = Kokkos::sqrt(squared);
                }
            }
            if (usable && radius < p.cutoff)
                species = p.type_to_active[p.neigh_types[edge]];
        }
        const unsigned peers = foundation_pipeline_edge_warp_match(species);
        if (species >= 0) {
            const int rank = __popc(peers & ((1u << lane) - 1u));
            const int compact = cursors[species] + rank;
            p.compact_indices[compact] = source;
            p.compact_rows[compact] = p.node_to_row[source];
            p.packed_receivers[compact] = row;
            const int lo = receiver_type < species
                ? receiver_type : species;
            const int hi = receiver_type < species
                ? species : receiver_type;
            const int pair = lo*(2*p.active_count-lo-1)/2+hi;
            p.compact_pairs[compact] = pair;
            p.compact_originals[compact] = edge;
            if (p.gather_edge_weights)
                p.compact_edge_weights[compact] = p.alchemical_edges[edge];
            const double inv_radius = 1.0 / radius;
            p.geometry[4*compact] =
                static_cast<Precision>(dx*inv_radius);
            p.geometry[4*compact+1] =
                static_cast<Precision>(dy*inv_radius);
            p.geometry[4*compact+2] =
                static_cast<Precision>(dz*inv_radius);
            p.geometry[4*compact+3] = static_cast<Precision>(radius);
            int interval0 = static_cast<int>(Kokkos::floor(
                (radius-p.spline_min)*p.r0_inv_h));
            double local0 = radius-p.spline_min-p.r0_spline_h*interval0;
            if (interval0 < 0) {
                interval0 = 0;
                local0 = 0.0;
            } else if (interval0 >= p.r0_spline_interval_count) {
                interval0 = p.r0_spline_interval_count-1;
                local0 = p.r0_spline_h;
            }
            p.r0_intervals[compact] = interval0;
            p.r0_coordinates[compact] = static_cast<Precision>(local0);
            int interval1 = static_cast<int>(Kokkos::floor(
                (radius-p.spline_min)*p.r1_inv_h));
            double local1 = radius-p.spline_min-p.r1_spline_h*interval1;
            if (interval1 < 0) {
                interval1 = 0;
                local1 = 0.0;
            } else if (interval1 >= p.r1_spline_interval_count) {
                interval1 = p.r1_spline_interval_count-1;
                local1 = p.r1_spline_h;
            }
            p.r1_intervals[compact] = interval1;
            p.r1_coordinates[compact] = static_cast<Precision>(local1);
            if (p.density0_enabled || p.density1_enabled) {
                if (p.density0_enabled) {
                    const auto point =
                        p.spline0.cached_evaluation_point(
                            interval0, static_cast<double>(
                                p.r0_coordinates[compact]));
                    Precision value = Precision(0);
                    Precision derivative = Precision(0);
                    if constexpr (std::is_same_v<Precision,float>)
                        p.spline0.evaluate_function_float(
                            pair, point, 0, value, derivative);
                    else
                        p.spline0.evaluate_function(
                            pair, point, 0, value, derivative);
                    partial0 += p.gather_edge_weights
                        ? static_cast<Precision>(
                            p.compact_edge_weights[compact]*value)
                        : value;
                }
                if (p.density1_enabled) {
                    const auto point =
                        p.spline1.cached_evaluation_point(
                            interval1, static_cast<double>(
                                p.r1_coordinates[compact]));
                    Precision value = Precision(0);
                    Precision derivative = Precision(0);
                    if constexpr (std::is_same_v<Precision,float>)
                        p.spline1.evaluate_function_float(
                            pair, point, 0, value, derivative);
                    else
                        p.spline1.evaluate_function(
                            pair, point, 0, value, derivative);
                    partial1 += p.gather_edge_weights
                        ? static_cast<Precision>(
                            p.compact_edge_weights[compact]*value)
                        : value;
                }
            }
        }
        foundation_pipeline_edge_warp_sync();
        if (species >= 0
            && (__ffs(static_cast<int>(peers))-1) == lane)
            cursors[species] += __popc(peers);
        foundation_pipeline_edge_warp_sync();
    }
    partial0 = foundation_pipeline_edge_warp_sum(partial0);
    partial1 = foundation_pipeline_edge_warp_sum(partial1);
    if (lane == 0) {
        Precision scale0 = Precision(1) + partial0;
        Precision scale1 = Precision(1) + partial1;
        p.inverse_density0[node] = Precision(1) / scale0;
        p.inverse_density1[node] = Precision(1) / scale1;
    }
}

#if defined(KOKKOS_ENABLE_HIP)
__device__ __forceinline__ float foundation_pipeline_wave64_sum_f32(float value)
{
    value += __shfl_xor(value, 32, 64);
    value += __shfl_xor(value, 16, 64);
    value += __shfl_xor(value, 8, 64);
    value += __shfl_xor(value, 4, 64);
    value += __shfl_xor(value, 2, 64);
    value += __shfl_xor(value, 1, 64);
    return value;
}

template <FoundationEdgeGeometryMode Mode>
__global__ void __launch_bounds__(foundation_pipeline_edge_block_threads)
foundation_pipeline_active_count_f32_kernel(
    const FoundationActiveEdgeParams<float> p)
{
    extern __shared__ int shared[];
    const int global_thread =
        static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    const int row = global_thread >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int wave_in_block = static_cast<int>(threadIdx.x) >> 6;
    if (row >= p.num_nodes)
        return;
    const bool use_reg = p.active_count <= 64;
    int my_tally = 0;
    int* tallies = shared + wave_in_block*p.active_count;
    if (!use_reg) {
        for (int slot = lane; slot < p.active_count; slot += 64)
            tallies[slot] = 0;
    }
    const int node = p.row_to_node[row];
    const int begin = p.first_neigh[node];
    const int end = begin + p.neigh_count[node];
    const float node_dx = p.displacements_f32[3*node];
    const float node_dy = p.displacements_f32[3*node+1];
    const float node_dz = p.displacements_f32[3*node+2];
    float cell0 = 0.0f, cell1 = 0.0f, cell2 = 0.0f;
    float cell3 = 0.0f, cell4 = 0.0f, cell5 = 0.0f;
    float cell6 = 0.0f, cell7 = 0.0f, cell8 = 0.0f;
    if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
        cell0 = p.cell_f32[0]; cell1 = p.cell_f32[1]; cell2 = p.cell_f32[2];
        cell3 = p.cell_f32[3]; cell4 = p.cell_f32[4]; cell5 = p.cell_f32[5];
        cell6 = p.cell_f32[6]; cell7 = p.cell_f32[7]; cell8 = p.cell_f32[8];
    }
    for (int tile = begin; tile < end; tile += 64) {
        const int edge = tile + lane;
        int species = -1;
        if (edge < end) {
            const int source = p.neigh_indices[edge];
            float dx, dy, dz;
            if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
                const float rx = p.reference_xyz_f32[3*edge];
                const float ry = p.reference_xyz_f32[3*edge+1];
                const float rz = p.reference_xyz_f32[3*edge+2];
                const float sx = p.displacements_f32[3*source];
                const float sy = p.displacements_f32[3*source+1];
                const float sz = p.displacements_f32[3*source+2];
                dx = rx*cell0 + ry*cell3 + rz*cell6 + sx - node_dx;
                dy = rx*cell1 + ry*cell4 + rz*cell7 + sy - node_dy;
                dz = rx*cell2 + ry*cell5 + rz*cell8 + sz - node_dz;
            } else {
                dx = p.reference_xyz_f32[3*edge]
                    + p.displacements_f32[3*source] - node_dx;
                dy = p.reference_xyz_f32[3*edge+1]
                    + p.displacements_f32[3*source+1] - node_dy;
                dz = p.reference_xyz_f32[3*edge+2]
                    + p.displacements_f32[3*source+2] - node_dz;
            }
            const float squared = dx*dx + dy*dy + dz*dz;
            if (!isfinite(squared) || !(squared > 0.0f)) {
                if (p.invalid != nullptr)
                    atomicAdd(p.invalid, 1);
            } else if (squared < p.cutoff_squared_f32) {
                species = p.type_to_active[p.neigh_types[edge]];
            }
        }
        if (use_reg) {
            for (int s = 0; s < p.active_count; ++s) {
                const unsigned long long m = __ballot(species == s);
                if (lane == s)
                    my_tally += __popcll(m);
            }
        } else if (species >= 0) {
            atomicAdd(&tallies[species], 1);
        }
    }
    const int stride = p.active_count + 1;
    if (use_reg) {
        for (int slot = lane; slot < stride; slot += 64)
            p.counts[row*stride+slot] =
                slot < p.active_count ? my_tally : 0;
    } else {
        for (int slot = lane; slot < stride; slot += 64)
            p.counts[row*stride+slot] =
                slot < p.active_count ? tallies[slot] : 0;
    }
}

template <FoundationEdgeGeometryMode Mode>
__global__ void __launch_bounds__(foundation_pipeline_edge_block_threads)
foundation_pipeline_active_fill_f32_kernel(
    const FoundationActiveEdgeParams<float> p)
{
    extern __shared__ int shared[];
    const int global_thread =
        static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    const int local_row = global_thread >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int wave_in_block = static_cast<int>(threadIdx.x) >> 6;
    if (local_row >= p.window_count)
        return;
    const int row = p.window_begin + local_row;
    const int stride = p.active_count + 1;
    const bool use_reg = p.active_count <= 8;
    int cur_reg[8];
    int* cursors = shared + wave_in_block*p.active_count;
    if (use_reg) {
        for (int s = 0; s < p.active_count; ++s)
            cur_reg[s] =
                p.neighbor_offsets[row*stride+s] - p.window_edge_base;
    } else {
        for (int s = lane; s < p.active_count; s += 64)
            cursors[s] =
                p.neighbor_offsets[row*stride+s] - p.window_edge_base;
    }
    const int node = p.row_to_node[row];
    const int receiver_type = p.type_to_active[p.node_types[node]];
    const int begin = p.first_neigh[node];
    const int end = begin + p.neigh_count[node];
    const float node_dx = p.displacements_f32[3*node];
    const float node_dy = p.displacements_f32[3*node+1];
    const float node_dz = p.displacements_f32[3*node+2];
    float cell0 = 0.0f, cell1 = 0.0f, cell2 = 0.0f;
    float cell3 = 0.0f, cell4 = 0.0f, cell5 = 0.0f;
    float cell6 = 0.0f, cell7 = 0.0f, cell8 = 0.0f;
    if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
        cell0 = p.cell_f32[0]; cell1 = p.cell_f32[1]; cell2 = p.cell_f32[2];
        cell3 = p.cell_f32[3]; cell4 = p.cell_f32[4]; cell5 = p.cell_f32[5];
        cell6 = p.cell_f32[6]; cell7 = p.cell_f32[7]; cell8 = p.cell_f32[8];
    }
    const unsigned long long lane_mask = (1ull << lane) - 1ull;
    float partial0 = 0.0f;
    float partial1 = 0.0f;
    for (int tile = begin; tile < end; tile += 64) {
        const int edge = tile + lane;
        int species = -1;
        int source = 0;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        float squared = 0.0f;
        if (edge < end) {
            source = p.neigh_indices[edge];
            if constexpr (Mode == FoundationEdgeGeometryMode::Fractional) {
                const float rx = p.reference_xyz_f32[3*edge];
                const float ry = p.reference_xyz_f32[3*edge+1];
                const float rz = p.reference_xyz_f32[3*edge+2];
                const float sx = p.displacements_f32[3*source];
                const float sy = p.displacements_f32[3*source+1];
                const float sz = p.displacements_f32[3*source+2];
                dx = rx*cell0 + ry*cell3 + rz*cell6 + sx - node_dx;
                dy = rx*cell1 + ry*cell4 + rz*cell7 + sy - node_dy;
                dz = rx*cell2 + ry*cell5 + rz*cell8 + sz - node_dz;
            } else {
                dx = p.reference_xyz_f32[3*edge]
                    + p.displacements_f32[3*source] - node_dx;
                dy = p.reference_xyz_f32[3*edge+1]
                    + p.displacements_f32[3*source+1] - node_dy;
                dz = p.reference_xyz_f32[3*edge+2]
                    + p.displacements_f32[3*source+2] - node_dz;
            }
            squared = dx*dx + dy*dy + dz*dz;
            if (isfinite(squared) && squared > 0.0f
                    && squared < p.cutoff_squared_f32)
                species = p.type_to_active[p.neigh_types[edge]];
        }
        int compact = -1;
        if (use_reg) {
            for (int s = 0; s < p.active_count; ++s) {
                const unsigned long long m = __ballot(species == s);
                if (species == s)
                    compact = cur_reg[s] + __popcll(m & lane_mask);
                cur_reg[s] += __popcll(m);
            }
        } else {
            for (int s = 0; s < p.active_count; ++s) {
                const unsigned long long m = __ballot(species == s);
                if (m != 0ull) {
                    const int base_c = cursors[s];
                    if (species == s)
                        compact = base_c + __popcll(m & lane_mask);
                    if (lane == 0)
                        cursors[s] = base_c + __popcll(m);
                }
            }
        }
        if (species >= 0) {
            p.compact_indices[compact] = source;
            p.compact_rows[compact] = p.node_to_row[source];
            p.packed_receivers[compact] = row;
            const int lo = receiver_type < species ? receiver_type : species;
            const int hi = receiver_type < species ? species : receiver_type;
            const int pair = lo*(2*p.active_count-lo-1)/2 + hi;
            p.compact_pairs[compact] = pair;
            p.compact_originals[compact] = edge;
            const float radius = sqrtf(squared);
            const float inv_radius = 1.0f / radius;
            *reinterpret_cast<float4*>(p.geometry + 4*compact) =
                make_float4(dx*inv_radius, dy*inv_radius, dz*inv_radius, radius);
            int interval0 = static_cast<int>(floorf(
                (radius - p.spline_min_f32)*p.r0_inv_h_f32));
            float local0 = radius - p.spline_min_f32
                - p.r0_spline_h_f32*static_cast<float>(interval0);
            if (interval0 < 0) {
                interval0 = 0;
                local0 = 0.0f;
            } else if (interval0 >= p.r0_spline_interval_count) {
                interval0 = p.r0_spline_interval_count - 1;
                local0 = p.r0_spline_h_f32;
            }
            p.r0_intervals[compact] = interval0;
            p.r0_coordinates[compact] = local0;
            int interval1 = static_cast<int>(floorf(
                (radius - p.spline_min_f32)*p.r1_inv_h_f32));
            float local1 = radius - p.spline_min_f32
                - p.r1_spline_h_f32*static_cast<float>(interval1);
            if (interval1 < 0) {
                interval1 = 0;
                local1 = 0.0f;
            } else if (interval1 >= p.r1_spline_interval_count) {
                interval1 = p.r1_spline_interval_count - 1;
                local1 = p.r1_spline_h_f32;
            }
            p.r1_intervals[compact] = interval1;
            p.r1_coordinates[compact] = local1;
            if (p.density0_enabled) {
                float value = 0.0f, derivative = 0.0f;
                foundation_eval_density_spline_f32(
                    p.density0_coeffs_f32, p.density0_intervals,
                    pair, interval0, local0, value, derivative);
                partial0 += value;
            }
            if (p.density1_enabled) {
                float value = 0.0f, derivative = 0.0f;
                foundation_eval_density_spline_f32(
                    p.density1_coeffs_f32, p.density1_intervals,
                    pair, interval1, local1, value, derivative);
                partial1 += value;
            }
        }
    }
    partial0 = foundation_pipeline_wave64_sum_f32(partial0);
    partial1 = foundation_pipeline_wave64_sum_f32(partial1);
    if (lane == 0) {
        p.inverse_density0[node] = 1.0f / (1.0f + partial0);
        p.inverse_density1[node] = 1.0f / (1.0f + partial1);
    }
}
#endif

template <typename Precision, FoundationEdgeGeometryMode Mode,
          typename ExecutionSpace>
void launch_foundation_pipeline_active_count(
    const ExecutionSpace& space,
    const FoundationActiveEdgeParams<Precision>& params)
{
    const unsigned grid = static_cast<unsigned>(
        (params.num_nodes + foundation_pipeline_edge_warps_per_block - 1)
        / foundation_pipeline_edge_warps_per_block);
    const std::size_t shared_bytes =
        static_cast<std::size_t>(foundation_pipeline_edge_warps_per_block)
        * static_cast<std::size_t>(params.active_count) * sizeof(int);
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::Cuda>) {
        foundation_pipeline_active_count_kernel<Precision, Mode><<<
            grid, foundation_pipeline_edge_block_threads, shared_bytes,
            space.cuda_stream()>>>(params);
        const cudaError_t status = cudaPeekAtLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(
                "Foundation pipeline active count kernel launch failed: "
                + std::string(cudaGetErrorString(status)));
    }
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::HIP>) {
        if constexpr (std::is_same_v<Precision, float>
                && (Mode == FoundationEdgeGeometryMode::Fractional
                    || Mode == FoundationEdgeGeometryMode::Plain)) {
            if (params.use_f32_edge_path) {
                constexpr int wave64_per_block =
                    foundation_pipeline_edge_block_threads / 64;
                const unsigned grid_w64 = static_cast<unsigned>(
                    (params.num_nodes + wave64_per_block - 1)
                    / wave64_per_block);
                const std::size_t shared_w64 = params.active_count > 64
                    ? static_cast<std::size_t>(wave64_per_block)
                        * static_cast<std::size_t>(params.active_count)
                        * sizeof(int)
                    : 0u;
                foundation_pipeline_active_count_f32_kernel<Mode><<<
                    grid_w64, foundation_pipeline_edge_block_threads, shared_w64,
                    space.hip_stream()>>>(params);
            } else {
                foundation_pipeline_active_count_kernel<Precision, Mode><<<
                    grid, foundation_pipeline_edge_block_threads, shared_bytes,
                    space.hip_stream()>>>(params);
            }
        } else {
            foundation_pipeline_active_count_kernel<Precision, Mode><<<
                grid, foundation_pipeline_edge_block_threads, shared_bytes,
                space.hip_stream()>>>(params);
        }
        const hipError_t status = hipPeekAtLastError();
        if (status != hipSuccess)
            throw std::runtime_error(
                "Foundation pipeline active count kernel HIP launch failed: "
                + std::string(hipGetErrorString(status)));
    }
#endif
}

template <typename Precision, FoundationEdgeGeometryMode Mode,
          typename ExecutionSpace>
void launch_foundation_pipeline_active_fill(
    const ExecutionSpace& space,
    const FoundationActiveEdgeParams<Precision>& params)
{
    if (params.window_count <= 0)
        return;
    const unsigned grid = static_cast<unsigned>(
        (params.window_count + foundation_pipeline_edge_warps_per_block - 1)
        / foundation_pipeline_edge_warps_per_block);
    const std::size_t shared_bytes =
        static_cast<std::size_t>(foundation_pipeline_edge_warps_per_block)
        * static_cast<std::size_t>(params.active_count) * sizeof(int);
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::Cuda>) {
        foundation_pipeline_active_fill_kernel<Precision, Mode><<<
            grid, foundation_pipeline_edge_block_threads, shared_bytes,
            space.cuda_stream()>>>(params);
        const cudaError_t status = cudaPeekAtLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(
                "Foundation pipeline active fill kernel launch failed: "
                + std::string(cudaGetErrorString(status)));
    }
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::HIP>) {
        if constexpr (std::is_same_v<Precision, float>
                && (Mode == FoundationEdgeGeometryMode::Fractional
                    || Mode == FoundationEdgeGeometryMode::Plain)) {
            if (params.use_f32_edge_path) {
                constexpr int wave64_per_block =
                    foundation_pipeline_edge_block_threads / 64;
                const unsigned grid_w64 = static_cast<unsigned>(
                    (params.window_count + wave64_per_block - 1)
                    / wave64_per_block);
                const std::size_t shared_w64 = params.active_count > 8
                    ? static_cast<std::size_t>(wave64_per_block)
                        * static_cast<std::size_t>(params.active_count)
                        * sizeof(int)
                    : 0u;
                foundation_pipeline_active_fill_f32_kernel<Mode><<<
                    grid_w64, foundation_pipeline_edge_block_threads, shared_w64,
                    space.hip_stream()>>>(params);
            } else {
                foundation_pipeline_active_fill_kernel<Precision, Mode><<<
                    grid, foundation_pipeline_edge_block_threads, shared_bytes,
                    space.hip_stream()>>>(params);
            }
        } else {
            foundation_pipeline_active_fill_kernel<Precision, Mode><<<
                grid, foundation_pipeline_edge_block_threads, shared_bytes,
                space.hip_stream()>>>(params);
        }
        const hipError_t status = hipPeekAtLastError();
        if (status != hipSuccess)
            throw std::runtime_error(
                "Foundation pipeline active fill kernel HIP launch failed: "
                + std::string(hipGetErrorString(status)));
    }
#endif
}

template <typename Precision, typename ExecutionSpace>
void dispatch_foundation_pipeline_active_count(
    const ExecutionSpace& space,
    const FoundationActiveEdgeParams<Precision>& params)
{
    if (!params.positions_mode)
        launch_foundation_pipeline_active_count<
            Precision, FoundationEdgeGeometryMode::Explicit>(space, params);
    else if (params.segmented_geometry)
        launch_foundation_pipeline_active_count<
            Precision, FoundationEdgeGeometryMode::Segmented>(space, params);
    else if (params.shift_geometry)
        launch_foundation_pipeline_active_count<
            Precision, FoundationEdgeGeometryMode::Shift>(space, params);
    else if (params.fractional_geometry)
        launch_foundation_pipeline_active_count<
            Precision, FoundationEdgeGeometryMode::Fractional>(space, params);
    else
        launch_foundation_pipeline_active_count<
            Precision, FoundationEdgeGeometryMode::Plain>(space, params);
}

template <typename Precision, typename ExecutionSpace>
void dispatch_foundation_pipeline_active_fill(
    const ExecutionSpace& space,
    const FoundationActiveEdgeParams<Precision>& params)
{
    if (params.window_count <= 0)
        return;
    if (!params.positions_mode)
        launch_foundation_pipeline_active_fill<
            Precision, FoundationEdgeGeometryMode::Explicit>(space, params);
    else if (params.segmented_geometry)
        launch_foundation_pipeline_active_fill<
            Precision, FoundationEdgeGeometryMode::Segmented>(space, params);
    else if (params.shift_geometry)
        launch_foundation_pipeline_active_fill<
            Precision, FoundationEdgeGeometryMode::Shift>(space, params);
    else if (params.fractional_geometry)
        launch_foundation_pipeline_active_fill<
            Precision, FoundationEdgeGeometryMode::Fractional>(space, params);
    else
        launch_foundation_pipeline_active_fill<
            Precision, FoundationEdgeGeometryMode::Plain>(space, params);
}

// Kokkos' Cuda/HIP team-scratch pool treats a zero-byte request as "no pool
// yet" and allocates on a launch that asks for zero. Seeding a nonzero
// level-1 request once at workspace preparation sizes the pool for the
// process so later zero-scratch TeamPolicy launches never allocate.
template <typename ExecutionSpace>
void seed_foundation_pipeline_team_scratch_pool(const ExecutionSpace& space)
{
    const auto seed = [&] {
        static bool seeded = false;
        if (seeded)
            return;
        using policy_type = Kokkos::TeamPolicy<ExecutionSpace>;
        using member_type = typename policy_type::member_type;
        auto policy = policy_type(space, 1, 1);
        policy.set_scratch_size(
            1, Kokkos::PerTeam(foundation_team_scratch_seed_bytes));
        Kokkos::parallel_for(
            "Foundation pipeline team scratch pool seed",
            policy,
            KOKKOS_LAMBDA (const member_type&) {});
        seeded = true;
    };
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::Cuda>)
        seed();
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<
            std::remove_cvref_t<ExecutionSpace>, Kokkos::HIP>)
        seed();
#endif
}
#endif

} // namespace

template <typename Precision>
void MACEKokkos<Precision>::refresh_foundation_pipeline_active_tables(
    const std::vector<std::vector<std::vector<double>>>& r1_values,
    const std::vector<std::vector<std::vector<double>>>& r1_derivatives)
{
    // CUDA bundles refresh through the direct pipeline policy; host-loaded
    // stage modules refresh without it, because they never redirect the
    // evaluator's execution path.
    const bool tables_eligible =
        (direct_foundation_pipeline_enabled && foundation_pipeline_ready())
        || std::any_of(foundation_pipeline_modules.begin(),
            foundation_pipeline_modules.end(),
            [] (const auto& module) { return module != nullptr; });
    if (!tables_eligible || active_types.empty()
        || foundation_pipeline_active_types_host == active_types)
        return;
    factorized_execution_space.fence(
        "Refresh foundation pipeline active species");
    const RadialTableSetKey cache_key{RadialTableSetKind::foundation, active_types};
    auto cached = radial_table_set_cache.find(cache_key);
    if (!cached) {
        const std::size_t active_count = active_types.size();
        const std::size_t pair_count = checked_product(
            {active_count, active_count+1})/2;
        const int r0_intervals =
            compact_radial_model->num_spline_points("R0")-1;
        const bool single_layer = num_interactions == 1;
        const int r1_intervals = single_layer
            ? 0 : compact_radial_model->num_spline_points("R1")-1;
        if (!single_layer && !compact_radial_model->has_R1())
            throw std::invalid_argument(
                "Foundation pipeline requires compact projected R1 tables.");

        std::vector<Precision> r0_coefficients;
        std::vector<Precision> r1_coefficients;
        r0_coefficients.reserve(checked_product({pair_count,
            static_cast<std::size_t>(r0_intervals), 4u, static_cast<std::size_t>(foundation_stage_topology.r0_basis)}));
        r1_coefficients.reserve(checked_product({pair_count,
            static_cast<std::size_t>(r1_intervals), 4u, static_cast<std::size_t>(foundation_stage_topology.r1_outputs)}));
        const bool reuse_r1 = !r1_values.empty() || !r1_derivatives.empty();
        if (reuse_r1 && (r1_values.size() != pair_count || r1_derivatives.size() != pair_count))
            throw std::invalid_argument("Foundation R1 species-pair counts disagree.");
        std::vector<double> projection;
        std::size_t pair = 0;
        for (std::size_t lo=0; lo<active_count; ++lo)
            for (std::size_t hi=lo; hi<active_count; ++hi, ++pair) {
                const auto r0 = compact_radial_model->cached_factorized_r0(
                    active_types[lo], active_types[hi]);
                if (r0->embedding_width != foundation_stage_topology.r0_basis
                    || r0->penultimate.values.size() != foundation_stage_topology.r0_basis)
                    throw std::invalid_argument(
                        "Foundation radial tables have unsupported projected widths.");
                append_cubic_coefficients(r0_coefficients,
                    transpose_spline_rows(r0->penultimate.values, foundation_stage_topology.r0_basis),
                    transpose_spline_rows(
                        r0->penultimate.derivatives, foundation_stage_topology.r0_basis),
                    foundation_stage_topology.r0_basis,
                    compact_radial_model->spline_h("R0"));
                // The final R0 layer is a model weight shared by all species pairs.
                if (pair == 0) {
                    if (r0->output_width != foundation_stage_topology.edge_orders
                            *foundation_stage_topology.channels)
                        throw std::invalid_argument(
                            "Foundation R0 projection requires (edge l_max + 1) * "
                            "num_channels outputs.");
                    projection = r0->final_projection;
                }
                if (!single_layer) {
                    // When a module is attached after active types were prepared,
                    // the temporary host data from prepare_active_types is gone.
                    std::shared_ptr<const CompactRadialPairTables> fallback;
                    if (!reuse_r1)
                        fallback = compact_radial_model->cached_projected_pair(
                            active_types[lo], active_types[hi]);
                    const auto& values = reuse_r1
                        ? r1_values[pair] : fallback->R1.values;
                    const auto& derivatives = reuse_r1
                        ? r1_derivatives[pair] : fallback->R1.derivatives;
                    if (values.size() != foundation_stage_topology.r1_outputs)
                        throw std::invalid_argument(
                            "Foundation radial tables have unsupported projected widths.");
                    append_cubic_coefficients(r1_coefficients,
                        transpose_spline_rows(values, foundation_stage_topology.r1_outputs),
                        transpose_spline_rows(
                            derivatives, foundation_stage_topology.r1_outputs),
                        foundation_stage_topology.r1_outputs,
                        compact_radial_model->spline_h("R1"),
                        /*coefficients_contiguous=*/true);
                }
            }

        const std::size_t q_per_receiver = checked_product({
            static_cast<std::size_t>(foundation_stage_topology.edge_orders), active_count,
            static_cast<std::size_t>(foundation_stage_topology.r0_basis), static_cast<std::size_t>(foundation_stage_topology.channels)});
        const std::size_t q_elements =
            checked_product({active_count, q_per_receiver});
        std::vector<Precision> q(q_elements, Precision(0));
        std::vector<Precision> q_trans(q_elements, Precision(0));
        const std::size_t channels = foundation_stage_topology.channels;
        const std::size_t basis_width = foundation_stage_topology.r0_basis;
        std::vector<double> row(channels);
        for (std::size_t receiver=0; receiver<active_count; ++receiver)
            for (std::size_t neighbor=0; neighbor<active_count; ++neighbor) {
                const auto& a0 = A0_weights_host[active_types[receiver]];
                const auto* h0 = H0_weights_host.data()+active_types[neighbor]*channels;
                for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
                    const auto base = receiver*q_per_receiver
                        + l*active_count*basis_width*channels;
                    for (std::size_t basis=0; basis<basis_width; ++basis) {
                        std::fill(row.begin(), row.end(), 0.0);
                        for (std::size_t input=0; input<channels; ++input) {
                            const double weight = projection[(l*channels+input)*basis_width+basis];
                            const auto* weights = a0[l].data()+input*channels;
                            for (std::size_t out=0; out<channels; ++out)
                                row[out] += weights[out]*h0[input]*weight;
                        }
                        for (std::size_t out=0; out<channels; ++out) {
                            const auto value = static_cast<Precision>(row[out]);
                            q[base+(neighbor*basis_width+basis)*channels+out] = value;
                            q_trans[base+(out*active_count+neighbor)*basis_width+basis] = value;
                        }
                    }
                }
            }

        symmetrix::foundation_fp16x3::check_weight_values(
            q, "foundation_pipeline_q");
        symmetrix::foundation_fp16x3::check_weight_values(
            q_trans, "foundation_pipeline_q_trans");
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<Precision, float>) {
            const auto& hip_prop = Kokkos::HIP().hip_device_prop();
            const auto hip_caps =
                symmetrix::execution::hip_target_capabilities(
                    normalize_hip_agent_target(hip_prop.gcnArchName).base_isa,
                    hip_prop.warpSize);
            const bool r1_shape_valid =
                !single_layer
                && !r1_coefficients.empty()
                && foundation_stage_topology.channels > 0
                && foundation_stage_topology.r1_outputs > 0
                && (foundation_stage_topology.r1_outputs
                    % foundation_stage_topology.channels) == 0;
            const std::size_t r1_ch = r1_shape_valid
                ? static_cast<std::size_t>(foundation_stage_topology.channels)
                : 0u;
            const std::size_t r1_paths = r1_shape_valid
                ? static_cast<std::size_t>(foundation_stage_topology.r1_outputs)
                    / r1_ch
                : 0u;
            const bool pack_r1_bp8 =
                r1_shape_valid && hip_caps.should_pack_r1_bp8(r1_ch, r1_paths);
            if (pack_r1_bp8) {
                const std::size_t scale_bytes =
                    ((r1_paths * 16u + 63u) / 64u) * 64u;
                const std::size_t scale_floats = scale_bytes / sizeof(float);
                const std::size_t data_floats = r1_paths * r1_ch * 2u;
                const std::size_t block_floats = scale_floats + data_floats;
                const std::size_t n_blocks =
                    pair_count * static_cast<std::size_t>(r1_intervals);
                std::vector<float> packed_r1(n_blocks * block_floats, 0.0f);
                constexpr double kQMax0 = 1048575.0; // 21-bit signed
                constexpr double kQMax1 = 1048575.0; // 21-bit signed
                constexpr double kQMax2 = 4095.0;    // 13-bit signed
                constexpr double kQMax3 = 255.0;     // 9-bit signed
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const float* src_blk =
                        r1_coefficients.data() + b * r1_paths * r1_ch * 4u;
                    float* dst_blk = packed_r1.data() + b * block_floats;
                    std::uint32_t* dst_q = reinterpret_cast<std::uint32_t*>(
                        dst_blk + scale_floats);
                    for (std::size_t p = 0; p < r1_paths; ++p) {
                        const float* sp = src_blk + p * r1_ch * 4u;
                        double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
                        for (std::size_t c = 0; c < r1_ch; ++c) {
                            const double v0 = std::abs(static_cast<double>(sp[c * 4u + 0u]));
                            const double v1 = std::abs(static_cast<double>(sp[c * 4u + 1u]));
                            const double v2 = std::abs(static_cast<double>(sp[c * 4u + 2u]));
                            const double v3 = std::abs(static_cast<double>(sp[c * 4u + 3u]));
                            if (v0 > m0) m0 = v0;
                            if (v1 > m1) m1 = v1;
                            if (v2 > m2) m2 = v2;
                            if (v3 > m3) m3 = v3;
                        }
                        const float s0 = m0 > 0.0 ? static_cast<float>(m0 / kQMax0) : 0.0f;
                        const float s1 = m1 > 0.0 ? static_cast<float>(m1 / kQMax1) : 0.0f;
                        const float s2 = m2 > 0.0 ? static_cast<float>(m2 / kQMax2) : 0.0f;
                        const float s3 = m3 > 0.0 ? static_cast<float>(m3 / kQMax3) : 0.0f;
                        dst_blk[p * 4u + 0u] = s0;
                        dst_blk[p * 4u + 1u] = s1;
                        dst_blk[p * 4u + 2u] = s2;
                        dst_blk[p * 4u + 3u] = s3;
                        const double inv0 = s0 > 0.0f ? 1.0 / static_cast<double>(s0) : 0.0;
                        const double inv1 = s1 > 0.0f ? 1.0 / static_cast<double>(s1) : 0.0;
                        const double inv2 = s2 > 0.0f ? 1.0 / static_cast<double>(s2) : 0.0;
                        const double inv3 = s3 > 0.0f ? 1.0 / static_cast<double>(s3) : 0.0;
                        auto quant = [] (double val, double inv_s, long long lim) -> std::int32_t {
                            if (inv_s == 0.0) return 0;
                            long long q = std::llround(val * inv_s);
                            if (q > lim) q = lim;
                            if (q < -lim) q = -lim;
                            return static_cast<std::int32_t>(q);
                        };
                        std::uint32_t* qp = dst_q + p * r1_ch * 2u;
                        for (std::size_t c = 0; c < r1_ch; ++c) {
                            const std::int32_t q0 = quant(sp[c * 4u + 0u], inv0, 1048575LL);
                            const std::int32_t q1 = quant(sp[c * 4u + 1u], inv1, 1048575LL);
                            const std::int32_t q2 = quant(sp[c * 4u + 2u], inv2, 4095LL);
                            const std::int32_t q3 = quant(sp[c * 4u + 3u], inv3, 255LL);
                            const std::uint32_t q2_u = static_cast<std::uint32_t>(q2);
                            qp[c * 2u + 0u] =
                                (static_cast<std::uint32_t>(q0) << 11)
                                | ((q2_u >> 2) & 0x7FFu);
                            qp[c * 2u + 1u] =
                                ((q2_u & 0x3u) << 30)
                                | ((static_cast<std::uint32_t>(q1) & 0x1FFFFFu) << 9)
                                | (static_cast<std::uint32_t>(q3) & 0x1FFu);
                        }
                    }
                }
                r1_coefficients.swap(packed_r1);
            }
        }
#endif
        FoundationRadialTableSet table;
        upload_vector(table.r0, r0_coefficients);
        upload_vector(table.r1, r1_coefficients);
        upload_vector(table.q, q);
        upload_vector(table.q_trans, q_trans);
        const auto bytes = table.bytes();
        cached = radial_table_set_cache.insert(cache_key,
            RadialTableSet(std::move(table)), bytes);
    }
    const auto& table = std::get<FoundationRadialTableSet>(*cached);
    foundation_pipeline_r0_basis_coefficients = table.r0;
    foundation_pipeline_r1_coefficients = table.r1;
    foundation_pipeline_q = table.q;
    foundation_pipeline_q_trans = table.q_trans;
    foundation_pipeline_active_types_host = active_types;
    foundation_pipeline_table_generation += 1;
    foundation_pipeline_phi0 = {};
    foundation_pipeline_a0 = {};
    foundation_pipeline_m0 = {};
    foundation_pipeline_h1 = {};
    foundation_pipeline_phi1 = {};
    foundation_pipeline_a1 = {};
    foundation_pipeline_m1 = {};
    foundation_pipeline_phi0_adj = {};
    foundation_pipeline_a0_adj = {};
    foundation_pipeline_m0_adj = {};
    foundation_pipeline_h1_adj = {};
    foundation_pipeline_phi1_adj = {};
    foundation_pipeline_a1_adj = {};
    foundation_pipeline_m1_adj = {};
    foundation_pipeline_m0_scalar_adj = {};
    foundation_pipeline_m0_scalar_adj_carry = {};
    foundation_pipeline_h1_pre_field = {};
    foundation_pipeline_h1_pre_linear_up = {};
    foundation_pipeline_h1_pre_adj = {};
    foundation_pipeline_h1_pre_product_adj = {};
    foundation_pipeline_field_z = {};
    foundation_pipeline_field_adj_z = {};
    foundation_pipeline_field_adjoint_partial = {};
    foundation_pipeline_density_dot0 = {};
    foundation_pipeline_density_dot1 = {};
    foundation_pipeline_inverse_density0 = {};
    foundation_pipeline_inverse_density1 = {};
    foundation_pipeline_receiver_offsets = {};
    foundation_pipeline_neighbor_offsets = {};
    foundation_pipeline_active_neigh_indices = {};
    foundation_pipeline_source_rows = {};
    foundation_pipeline_packed_edge_receivers = {};
    foundation_pipeline_pair_types = {};
    foundation_pipeline_original_edges = {};
    foundation_pipeline_geometry = {};
    foundation_pipeline_r0_spline_intervals = {};
    foundation_pipeline_r0_spline_coordinates = {};
    foundation_pipeline_r1_spline_intervals = {};
    foundation_pipeline_r1_spline_coordinates = {};
    foundation_pipeline_edge_weights = {};
    foundation_pipeline_node_weights = {};
    foundation_pipeline_directed_forces = {};
    foundation_pipeline_active_counts = {};
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_workspace_capacity_nodes = 0;
    foundation_pipeline_workspace_capacity_edges = 0;
    foundation_pipeline_workspace_bytes = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::set_direct_foundation_pipeline(const bool enabled)
{
    if (enabled && !supports_foundation_pipeline())
        throw std::invalid_argument(
            "Foundation pipeline evaluation does not support this MACE model family.");
    if (enabled == direct_foundation_pipeline_enabled)
        return;
    const bool policy_is_fixed = factorized_prepared_graph_generation != 0
        || factorized_schedule_build_count != 0
        || jit_host_plugin_ready()
        || jit_device_plugin_ready()
        || m0_device_module_ready()
        || m0_host_plugin_ready()
        || r0_device_module_ready()
        || foundation_pipeline_module_ready;
    if (policy_is_fixed)
        throw std::logic_error(
            "direct_foundation_pipeline cannot change after artifact loading "
            "or prepared graph construction.");
    if (!enabled) {
        direct_foundation_pipeline_enabled = false;
        // Restore the qualified defaults so a later admission re-derives
        // from its own model instead of inheriting this one's topology.
        foundation_stage_topology = FoundationStageTopology{};
        return;
    }
    if (!direct_foundation_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline requires direct_foundation=True.");
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        throw std::invalid_argument(
            "direct_foundation_pipeline requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
#if defined(KOKKOS_ENABLE_HIP)
        const std::string target = normalize_hip_agent_target(
            factorized_execution_space.hip_device_prop().gcnArchName).base_isa;
        if (!symmetrix::stageidentity::is_gfx_target(target))
            throw std::invalid_argument(
                "direct_foundation_pipeline requires a valid HIP gfx target.");
#else
        // Host builds load host-compiled stage modules (dlopen) through the
        // same request/admission path. CUDA and HIP builds follow the loaded
        // device: the bundle loader below derives the device's own target
        // and refuses every request that disagrees with it by name, so the
        // policy switch itself pins no architecture.
#endif
    }
    if (foundation_pipeline_payload_json.empty())
        throw std::invalid_argument(
            "direct_foundation_pipeline requires a foundation_pipeline payload.");
    const bool single_layer = num_interactions == 1 && single_layer_readout;
    const bool interaction_shape = single_layer
        ? compact_radial_model && !compact_radial_model->has_R1()
        : num_interactions == 2 && !single_layer_readout
            && compact_radial_model && compact_radial_model->has_R1();
    const bool l_max_hidden_ok =
        has_field_coupling ? (L_max == 1 || L_max == 2) : (L_max >= 0 && L_max <= 2);
    if (!interaction_shape
        || l_max < 0 || l_max > 3
        || !l_max_hidden_ok
        || !foundation_pipeline_h1_shape(
            single_layer, has_field_coupling, first_interaction_residual,
            h1_affine_pre_linear_up())
        || !compact_radial_model)
        throw std::invalid_argument(
            num_interactions == 1
                ? "Single-layer direct_foundation_pipeline requires field-free "
                  "MACE with edge l_max in 0..3, L_max in 0..2, compact R0, "
                  "no R1, and no pre_linear_up basis."
                : "direct_foundation_pipeline requires a two-interaction MACE "
                  "with edge l_max in 0..3, L_max in 0..2 (or 1..2 with field "
                  "coupling), compact R0/R1, and the pre_linear_up H1 basis "
                  "exactly for field coupling or a first-layer residual "
                  "(mutually exclusive).");
    if (num_channels <= 0 || num_channels > 256 || num_channels % 32 != 0)
        throw std::invalid_argument(
            "Foundation pipeline channels must be a positive multiple of 32 up to 256.");
    // Declared topology becomes model-derived at admission: channels are the
    // supported second-shape delta, the basis/output widths follow the
    // model's projected radial tables, and the edge harmonics follow the
    // declared edge l_max, and the readout hidden width follows the model's
    // second readout MLP layer.
    // Every gate, workspace, packet, and table derivation in this file
    // reads this table.
    // Derive locally and commit only after every admission gate passes: a
    // failed admission must leave the qualified-default table in place so
    // foundation_pipeline_report()/pipeline_workspace_bytes() readers never
    // observe a derived table from a rejected model (the disable path above
    // keeps the same reset invariant).
    FoundationStageTopology topology{};
    topology.channels = num_channels;
    topology.r0_basis =
        compact_radial_model->materialize_factorized_r0(0, 0).embedding_width;
    topology.r1_outputs = single_layer ? 0 : static_cast<int>(
        compact_radial_model->materialize_projected_pair(0, 0).R1.values.size());
    topology.edge_orders = l_max + 1;
    topology.edge_harmonics = topology.edge_orders*topology.edge_orders;
    // The two-layer R1 stage consumes the layer-0 hidden irreps: the
    // extractor writes the model's hidden L_max as the R1 contract's
    // source_harmonics.l_max (extract_mace_data.py), and the registry and
    // stage-bundle-prepare side derive (l + 1)^2 from that contract
    // (jit_mh0_stage_registry.cpp derive_topology), so admission must
    // commit the same value; the 4 default only coincides with the
    // qualified L_max=1 shapes. Single-layer stages have no R1 consumer
    // and keep the qualified default.
    if (!single_layer)
        topology.source_harmonics = (L_max + 1)*(L_max + 1);
    // The scalar readout hidden width is model-derived from the second MLP
    // layer (the loader already matched it to readout_2_hidden_size).
    const std::size_t readout_hidden = foundation_readout_mlp_weights_2.size();
    if (readout_hidden < 1
        || readout_hidden
            > static_cast<std::size_t>(symmetrix::mh0::kReadoutHiddenMax)
        || foundation_readout_mlp_weights_1.size()
            != readout_hidden*static_cast<std::size_t>(topology.channels))
        throw std::invalid_argument(
            "direct_foundation_pipeline requires a scalar readout hidden "
            "width in 1.." + std::to_string(symmetrix::mh0::kReadoutHiddenMax)
            + " with readout_2_weights_1 of hidden * num_channels entries and "
              "readout_2_weights_2 of hidden entries; got readout_2_weights_1 "
            + std::to_string(foundation_readout_mlp_weights_1.size())
            + " and readout_2_weights_2 "
            + std::to_string(readout_hidden) + ".");
    topology.readout_hidden = static_cast<int>(readout_hidden);
    foundation_stage_topology = topology;
    direct_foundation_pipeline_enabled = true;
    if (tile_v4_plan_active)
        foundation_pipeline_plan_id = "foundation-pipeline-v4-tiled";
}

template <typename Precision>
void MACEKokkos<Precision>::materialize_foundation_pipeline_model_tables()
{
    const auto payload = nlohmann::json::parse(foundation_pipeline_payload_json);
    const auto& stages = payload.at("stages");
    const auto& m0 = stages.at("M0");
    const auto& m1 = stages.at("M1");
    const int species_count = static_cast<int>(atomic_numbers_host.size());

        const auto flatten_stage_weights = [&] (const nlohmann::json& stage) {
            std::vector<Precision> result;
            for (const auto& species : stage.at("weights"))
                for (const auto& basis : species)
                    for (const auto value : basis)
                        result.push_back(value.get<Precision>());
            return result;
        };
        upload_vector(foundation_pipeline_m0_weights, flatten_stage_weights(m0));
        upload_vector(foundation_pipeline_m1_weights, flatten_stage_weights(m1));

        const auto scalar_readout = h1_affine_v4()
            ? readout_1_weights_for_M0 : readout_1_weights;
        const auto scalar_readout_host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), scalar_readout);
        const auto h1_host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), H1_weights);
        std::vector<Precision> readout_m0(
            static_cast<std::size_t>(species_count)*foundation_stage_topology.channels, Precision(0));
        for (int species=0; species<species_count; ++species)
            for (int channel=0; channel<foundation_stage_topology.channels; ++channel) {
                double value = 0.0;
                if (h1_affine_v4())
                    value = static_cast<double>(scalar_readout_host(channel));
                else
                    for (int output=0; output<foundation_stage_topology.channels; ++output)
                        value += static_cast<double>(h1_host(0, channel, output))
                            *static_cast<double>(scalar_readout_host(output));
                readout_m0[static_cast<std::size_t>(species)*foundation_stage_topology.channels+channel] =
                    static_cast<Precision>(value);
            }
        upload_vector(foundation_pipeline_readout_m0, readout_m0);
        // Single declared source for the readout hidden width: the topology
        // table, derived at admission from the model's second readout layer.
        const int readout_hidden = foundation_stage_topology.readout_hidden;
        if (foundation_readout_mlp_weights_1.size()
                != static_cast<std::size_t>(foundation_stage_topology.channels*readout_hidden)
            || foundation_readout_mlp_weights_2.size()
                != static_cast<std::size_t>(readout_hidden)
            || foundation_readout_h2_m1_weights.size()
                != static_cast<std::size_t>(foundation_stage_topology.channels*foundation_stage_topology.channels))
            throw std::invalid_argument(
                "Foundation readout table extents do not match the derived "
                "readout hidden width " + std::to_string(readout_hidden)
                + ": readout_2_weights_1 has "
                + std::to_string(foundation_readout_mlp_weights_1.size())
                + " entries (hidden * num_channels), readout_2_weights_2 has "
                + std::to_string(foundation_readout_mlp_weights_2.size())
                + " (hidden), H2_weights_for_M1 has "
                + std::to_string(foundation_readout_h2_m1_weights.size())
                + " (num_channels * num_channels).");
        std::vector<Precision> readout_m1(
            static_cast<std::size_t>(readout_hidden)*foundation_stage_topology.channels, Precision(0));
        for (int hidden=0; hidden<readout_hidden; ++hidden)
            for (int channel=0; channel<foundation_stage_topology.channels; ++channel)
            {
                double value = 0.0;
                for (int source=0; source<foundation_stage_topology.channels; ++source)
                    value += foundation_readout_mlp_weights_1[
                            static_cast<std::size_t>(hidden)*foundation_stage_topology.channels+source]
                        * foundation_readout_h2_m1_weights[
                            static_cast<std::size_t>(channel)*foundation_stage_topology.channels+source];
                readout_m1[static_cast<std::size_t>(hidden)*foundation_stage_topology.channels+channel]
                    = static_cast<Precision>(value);
            }
        upload_vector(foundation_pipeline_readout_m1, readout_m1);
        const bool m0_skip = h1_affine_v4();
        const auto skip_weights = m0_skip ? H2_weights_for_M0 : H2_weights_for_H1;
        const auto skip_host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), skip_weights);
        std::vector<Precision> readout_hidden_m0(
            checked_product({static_cast<std::size_t>(species_count),
                static_cast<std::size_t>(readout_hidden),
                static_cast<std::size_t>(foundation_stage_topology.channels)}), Precision(0));
        for (int species=0; species<species_count; ++species)
            for (int hidden=0; hidden<readout_hidden; ++hidden)
                for (int source=0; source<foundation_stage_topology.channels; ++source) {
                    double value = 0.0;
                    for (int channel=0; channel<foundation_stage_topology.channels; ++channel) {
                        double skip = 0.0;
                        if (m0_skip) {
                            skip = skip_host(species,
                                static_cast<std::size_t>(source)
                                    *foundation_stage_topology.channels+channel);
                        } else {
                            for (int intermediate=0;
                                 intermediate<foundation_stage_topology.channels; ++intermediate)
                                skip += static_cast<double>(skip_host(
                                    species, static_cast<std::size_t>(intermediate)
                                        *foundation_stage_topology.channels+channel))
                                    *static_cast<double>(h1_host(
                                        0, source, intermediate));
                        }
                        value += foundation_readout_mlp_weights_1[
                            static_cast<std::size_t>(hidden)*foundation_stage_topology.channels+channel]
                            *skip;
                    }
                    readout_hidden_m0[
                        (static_cast<std::size_t>(species)*readout_hidden+hidden)
                            *foundation_stage_topology.channels+source] = static_cast<Precision>(value);
                }
        upload_vector(foundation_pipeline_readout_hidden_m0, readout_hidden_m0);
        upload_vector(
            foundation_pipeline_readout_linear,
            std::vector<double>(
                static_cast<std::size_t>(species_count)*foundation_stage_topology.channels, 0.0));
        upload_vector(
            foundation_pipeline_readout_bias,
            std::vector<double>(readout_hidden, 0.0));
        upload_vector(
            foundation_pipeline_readout_last,
            foundation_readout_mlp_weights_2);
        if (foundation_pipeline_readout_hidden_m0.extent(0)
                != static_cast<std::size_t>(atomic_numbers_host.size())
                    *static_cast<std::size_t>(foundation_stage_topology.readout_hidden)
                    *static_cast<std::size_t>(foundation_stage_topology.channels)
            || foundation_pipeline_readout_bias.extent(0)
                != static_cast<std::size_t>(foundation_stage_topology.readout_hidden)
            || foundation_pipeline_readout_last.extent(0)
                != static_cast<std::size_t>(foundation_stage_topology.readout_hidden))
            throw std::invalid_argument(
                "Foundation pipeline readout tables do not match the derived "
                "readout hidden width "
                + std::to_string(foundation_stage_topology.readout_hidden)
                + ": readout_hidden_m0 has "
                + std::to_string(foundation_pipeline_readout_hidden_m0.extent(0))
                + " entries, readout_bias "
                + std::to_string(foundation_pipeline_readout_bias.extent(0))
                + ", readout_last "
                + std::to_string(foundation_pipeline_readout_last.extent(0))
                + ".");
        foundation_pipeline_atomic_energies = atomic_energies;

        if (num_interactions == 1) {
            foundation_pipeline_phi_components_per_node = 0;
            upload_vector(foundation_pipeline_phi_offsets, std::vector<int>(4, 0));
            upload_vector(foundation_pipeline_phi_paths, std::vector<int>(4, 0));
            upload_vector(foundation_pipeline_r1_term_offsets, std::vector<int>{});
            upload_vector(foundation_pipeline_r1_term_lm1, std::vector<int>{});
            upload_vector(foundation_pipeline_r1_term_lm2, std::vector<int>{});
            upload_vector(foundation_pipeline_r1_term_path, std::vector<int>{});
            upload_vector(
                foundation_pipeline_r1_term_coefficients, std::vector<Precision>{});
            return;
        }
        const auto h_phi1_lm1 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Phi1_lm1);
        const auto h_phi1_lm2 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Phi1_lm2);
        const auto h_phi1_path = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Phi1_lel1l2);
        const auto h_phi1_coeff = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Phi1_clebsch_gordan);
        const auto h_path_offsets = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Phi1_path_row_offsets);
        std::vector<int> phi_offsets(4, 0);
        std::vector<int> phi_paths(4, 0);
        for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
            phi_paths[l] = static_cast<int>(A1_weights(l).extent(0))
                /foundation_stage_topology.channels;
            if (l > 0)
                phi_offsets[l] = phi_offsets[l-1]
                    +(2*(l-1)+1)*phi_paths[l-1];
        }
        foundation_pipeline_phi_components_per_node = 0;
        for (int l=0; l<foundation_stage_topology.edge_orders; ++l)
            foundation_pipeline_phi_components_per_node +=
                static_cast<std::size_t>(2*l+1)*phi_paths[l];
        std::vector<int> r1_term_offsets(
            h_path_offsets.data(), h_path_offsets.data()+h_path_offsets.size());
        std::vector<int> r1_term_lm1(
            h_phi1_lm1.data(), h_phi1_lm1.data()+h_phi1_lm1.size());
        std::vector<int> r1_term_lm2(
            h_phi1_lm2.data(), h_phi1_lm2.data()+h_phi1_lm2.size());
        std::vector<int> r1_term_path(
            h_phi1_path.data(), h_phi1_path.data()+h_phi1_path.size());
        std::vector<Precision> r1_term_coefficients(h_phi1_coeff.size());
        for (std::size_t i=0; i<h_phi1_coeff.size(); ++i)
            r1_term_coefficients[i] = static_cast<Precision>(h_phi1_coeff(i));
        upload_vector(foundation_pipeline_phi_offsets, phi_offsets);
        upload_vector(foundation_pipeline_phi_paths, phi_paths);
        upload_vector(foundation_pipeline_r1_term_offsets, r1_term_offsets);
        upload_vector(foundation_pipeline_r1_term_lm1, r1_term_lm1);
        upload_vector(foundation_pipeline_r1_term_lm2, r1_term_lm2);
        upload_vector(foundation_pipeline_r1_term_path, r1_term_path);
        upload_vector(foundation_pipeline_r1_term_coefficients, r1_term_coefficients);
}

template <typename Precision>
void MACEKokkos<Precision>::load_foundation_pipeline_bundle_impl(
    const std::vector<symmetrix::execution::FoundationStageModuleRequest>& requests)
{
    if (!supports_foundation_pipeline())
        throw std::invalid_argument(
            "Foundation pipeline evaluation does not support this MACE model family.");
    if (!direct_foundation_pipeline_enabled)
        throw std::logic_error(
            "Foundation pipeline module loading requires the direct pipeline policy.");
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        throw std::invalid_argument(
            "Foundation pipeline modules require "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
#if !defined(KOKKOS_ENABLE_CUDA)
        // Host builds load the same nine-stage bundle through dlopen host
        // modules; the request/admission contract below is target-neutral.
#endif
        // The policy setter commits `direct_foundation_pipeline_enabled` and
        // the topology derived from the model before the registry admission
        // that runs here. Roll both back on any rejection so the evaluator
        // cannot keep routing into a staged path that has no live bundle; a
        // later evaluation then runs the whole model.
        struct PolicyRollbackOnFailure {
            MACEKokkos<Precision>& evaluator;
            bool committed = false;
            ~PolicyRollbackOnFailure() {
                if (committed)
                    return;
                evaluator.direct_foundation_pipeline_enabled = false;
                evaluator.foundation_stage_topology = FoundationStageTopology{};
            }
        } policy_rollback{*this};
        const nlohmann::json payload =
            nlohmann::json::parse(foundation_pipeline_payload_json);
        if (payload.value("version", 0) != 1
            || payload.value("channels", 0) != foundation_stage_topology.channels
            // A payload without readout_hidden predates the carrier; the
            // model-derived table stays authoritative. A declared value
            // must equal it, exactly as channels must.
            || payload.value("readout_hidden", foundation_stage_topology.readout_hidden)
                != foundation_stage_topology.readout_hidden
            || payload.value("correlation", 0) != m0_correlation
            || payload.value("atomic_numbers", std::vector<int>{})
                != atomic_numbers_host)
            throw std::invalid_argument(
                "Foundation pipeline payload does not match the loaded model.");
        const auto& stages = payload.at("stages");
        const auto& m0 = stages.at("M0");
        const auto& m1 = stages.at("M1");
        if (m0.at("input_components").get<int>()
                != foundation_stage_topology.edge_harmonics
            || m0.at("output_components").get<int>() != num_LM
            || m1.at("input_components").get<int>()
                != (num_interactions == 1 ? num_LM
                                          : foundation_stage_topology.edge_harmonics)
            || m1.at("output_components").get<int>() != 1)
            throw std::invalid_argument(
                "Foundation pipeline payload has unsupported M0/M1 dimensions.");
        const int species_count = static_cast<int>(atomic_numbers_host.size());
        if (payload.value("fingerprint", std::string()).empty()
            || species_count <= 0 || (num_interactions != 1 && num_interactions != 2)
            || num_channels != foundation_stage_topology.channels
            || !compact_radial_model
            || (num_interactions == 2 && !compact_radial_model->has_R1()))
            throw std::invalid_argument(
                "Foundation pipeline model identity or radial networks are invalid.");
        const auto r0_probe = compact_radial_model->materialize_factorized_r0(0, 0);
        if (r0_probe.embedding_width != foundation_stage_topology.r0_basis
            || r0_probe.output_width != foundation_stage_topology.edge_orders
                    *foundation_stage_topology.channels)
            throw std::invalid_argument(
                "Foundation pipeline requires compact R0 hidden width "
                + std::to_string(foundation_stage_topology.r0_basis)
                + " (the model-derived width, at most "
                + std::to_string(symmetrix::mh0::kR0BasisMax)
                + ") and projected width (edge l_max + 1) * num_channels.");
        if (num_interactions == 2) {
            const auto r1_probe = compact_radial_model->materialize_projected_pair(0, 0);
            if (r1_probe.R1.values.size() != foundation_stage_topology.r1_outputs)
                throw std::invalid_argument(
                    "Foundation pipeline requires projected R1 tables of the "
                    "model's declared projected pair width.");
        }
        if (H0_weights_host.size()
                != static_cast<std::size_t>(species_count)*foundation_stage_topology.channels
            || A0_weights_host.size() != static_cast<std::size_t>(species_count))
            throw std::invalid_argument(
                "Foundation pipeline model weights do not match species dimensions.");
        for (const auto& species_weights : A0_weights_host)
            if (species_weights.size()
                    != static_cast<std::size_t>(
                        foundation_stage_topology.edge_orders)
                || std::any_of(species_weights.begin(), species_weights.end(),
                    [this] (const auto& row) {
                        return row.size()
                            != static_cast<std::size_t>(foundation_stage_topology.channels)
                                *foundation_stage_topology.channels;
                    }))
                throw std::invalid_argument(
                    "Foundation pipeline A0 weights require (edge l_max + 1) "
                    "CxC rows per species.");
        const auto validate_stage = [&] (
                const nlohmann::json& stage, const int inputs,
                const int outputs, const char* name) {
            const int value_count = stage.at("value_count").get<int>();
            const auto& products = stage.at("products");
            const auto& coefficients = stage.at("coefficients");
            const auto& basis = stage.at("basis");
            const auto& weights = stage.at("weights");
            if (value_count < inputs || !products.is_array()
                || !coefficients.is_array() || products.size() != coefficients.size()
                || products.size() > static_cast<std::size_t>(
                    std::numeric_limits<int>::max())
                || !basis.is_array() || basis.empty()
                || !weights.is_array()
                || weights.size() != static_cast<std::size_t>(species_count))
                throw std::invalid_argument(
                    std::string("Foundation pipeline ")+name+" stage has invalid extents.");
            std::vector<bool> covered(static_cast<std::size_t>(outputs), false);
            for (const auto& entry : basis) {
                if (!entry.is_array() || entry.size() != 3
                    || !entry[0].is_number_integer()
                    || !entry[1].is_number_integer()
                    || !entry[2].is_number_integer())
                    throw std::invalid_argument(
                        std::string("Foundation pipeline ")+name+" basis entry is malformed.");
                const int output_start = entry[0].get<int>();
                const int value_start = entry[1].get<int>();
                const int width = entry[2].get<int>();
                if (width <= 0 || output_start < 0
                    || output_start > outputs-width || value_start < 0
                    || value_start > value_count-width)
                    throw std::invalid_argument(
                        std::string("Foundation pipeline ")+name+" basis range is invalid.");
                for (int component=output_start; component<output_start+width; ++component)
                    covered[static_cast<std::size_t>(component)] = true;
            }
            if (std::find(covered.begin(), covered.end(), false) != covered.end())
                throw std::invalid_argument(
                    std::string("Foundation pipeline ")+name+" basis misses an output.");
            int previous_destination = inputs;
            for (std::size_t index=0; index<products.size(); ++index) {
                const auto& product = products[index];
                const auto& coefficient = coefficients[index];
                if (!product.is_array() || product.size() != 3
                    || !product[0].is_number_integer()
                    || !product[1].is_number_integer()
                    || !product[2].is_number_integer()
                    || !coefficient.is_number()
                    || !std::isfinite(coefficient.get<double>())
                    || !std::isfinite(static_cast<Precision>(coefficient.get<double>())))
                    throw std::invalid_argument(
                        std::string("Foundation pipeline ")+name+" product is malformed.");
                const int destination = product[0].get<int>();
                const int left = product[1].get<int>();
                const int right = product[2].get<int>();
                if (destination < inputs || destination >= value_count
                    || destination < previous_destination
                    || left < 0 || left >= destination
                    || right < 0 || right >= destination)
                    throw std::invalid_argument(
                        std::string("Foundation pipeline ")+name+" product topology is invalid.");
                previous_destination = destination;
            }
            for (const auto& species_weights : weights) {
                if (!species_weights.is_array() || species_weights.size() != basis.size())
                    throw std::invalid_argument(
                        std::string("Foundation pipeline ")+name+" weights have invalid basis rows.");
                for (const auto& row : species_weights) {
                    if (!row.is_array() || row.size() != foundation_stage_topology.channels)
                        throw std::invalid_argument(
                            std::string("Foundation pipeline ")+name+" weights have invalid channels.");
                    for (const auto& weight : row)
                        if (!weight.is_number()
                            || !std::isfinite(weight.get<double>())
                            || !std::isfinite(static_cast<Precision>(weight.get<double>())))
                            throw std::invalid_argument(
                                std::string("Foundation pipeline ")+name+" weight is invalid.");
                }
            }
            return static_cast<int>(products.size());
        };
        validate_stage(m0, foundation_stage_topology.edge_harmonics, num_LM,
            "M0");
        validate_stage(m1,
            num_interactions == 1 ? num_LM
                                  : foundation_stage_topology.edge_harmonics,
            1, "M1");
#if defined(KOKKOS_ENABLE_CUDA)
        // The staged target is the loaded device's own compute capability.
        // Every stage request below must match it exactly, so a request
        // prepared for another architecture is refused at the target check
        // instead of being loaded here.
        const auto& device = factorized_execution_space.cuda_device_prop();
        const std::string target = "sm_"
            +std::to_string(10*device.major+device.minor);
#elif defined(KOKKOS_ENABLE_HIP)
        const auto& device = factorized_execution_space.hip_device_prop();
        const std::string target =
            normalize_hip_agent_target(device.gcnArchName).base_isa;
        if (!symmetrix::stageidentity::is_gfx_target(target))
            throw std::invalid_argument(
                "Foundation pipeline requires a valid HIP gfx target.");
#else
        const std::string target = "host";
#endif
        // Build-embedded native source identity: qualified CUDA loading must
        // know the exact native content hash it is validating against.
#ifndef SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "unknown"
#endif
        static constexpr const char* single_stage_names[] = {
            "r0_forward", "m0_forward", "readout", "m0_reverse", "r0_reverse"};
        static constexpr const char* dual_stage_names[] = {
            "r0_forward", "m0_forward", "r1_forward", "m1_forward",
            "readout", "m1_reverse", "r1_reverse", "m0_reverse", "r0_reverse"};
        const bool single_layer = num_interactions == 1;
        const char* const* stage_names = single_layer
            ? single_stage_names : dual_stage_names;
        const std::size_t expected_stage_count = single_layer
            ? std::size(single_stage_names) : std::size(dual_stage_names);
        if (requests.size() != expected_stage_count)
            throw std::invalid_argument(
                single_layer
                    ? "Single-layer foundation pipeline requires exactly five stages."
                    : "Foundation pipeline requires exactly nine stages.");
        const auto valid_digest = [] (const std::string& value) {
            return value.size() == 64 && std::all_of(value.begin(), value.end(),
                [] (unsigned char c) { return std::isxdigit(c) != 0; });
        };
        // Bundle admission: every request normalizes to one uniform closed
        // profile before any module is loaded; mixed-profile bundles fail.
        std::string_view bundle_profile;
        for (std::size_t i=0; i<requests.size(); ++i) {
            const auto& request = requests[i];
            if (request.stage != stage_names[i] || request.path.empty()
                || request.artifact_id.empty() || request.variant.empty()
                || request.layout != "angular-slabs-v1" || request.target.empty()
                || !valid_digest(request.stage_fingerprint)
                || !valid_digest(request.cache_key)
                || !valid_digest(request.cubin_sha256)
                || !valid_digest(request.model_sha256)
                || !valid_digest(request.access_sha256)
                || !valid_digest(request.model_file_sha256)
                || request.native_source_content_sha256.empty()
                || request.access.empty())
                throw std::invalid_argument(
                    "Foundation stage request identity or ordering is invalid.");
            if (request.target != target)
                throw std::invalid_argument(
                    "Foundation stage request target does not match the CUDA device.");
            if (request.model_file_sha256 != model_file_sha256)
                throw std::invalid_argument(
                    "Foundation stage request model file identity does not match the loaded model.");
            if (!request.stage_key.empty()) {
                if (!valid_digest(request.stage_key))
                    throw std::invalid_argument(
                        "Foundation stage request source key is invalid.");
                if (request.cache_key != request.stage_key)
                    throw std::invalid_argument(
                        "Foundation stage request cache key does not match "
                        "its source key.");
                const std::filesystem::path entry_path =
                    std::filesystem::path(request.path).parent_path();
                // An installed package entry carries artifact + per-stage
                // manifest only; its recorded source identity is trusted
                // release provenance and the loader verifies location,
                // manifest structure, and artifact bytes. Every other entry
                // retains its generated source and is re-identified here.
                nlohmann::json manifest;
                if (request.source_free) {
                    const auto installed =
                        symmetrix::stageidentity::validate_installed_entry(
                            entry_path, request.stage_key, request.target);
                    if (installed.identity.stage_key != request.stage_key)
                        throw std::invalid_argument(
                            "Foundation stage request source key does not match "
                            "the installed stage entry.");
                    manifest = installed.manifest;
                } else {
                    const auto local =
                        symmetrix::stageidentity::validate_local_entry(
                            entry_path, request.stage_key, request.target);
                    if (local.identity.stage_key != request.stage_key)
                        throw std::invalid_argument(
                            "Foundation stage request source key does not match "
                            "the stage-cache entry.");
                    manifest = local.manifest;
                }
                const auto& provenance = manifest.at("provenance");
                if (provenance.contains("access_sha256")
                    && provenance.at("access_sha256").get<std::string>()
                        != request.access_sha256)
                    throw std::invalid_argument(
                        "Foundation stage request access digest does not match "
                        "the stage-cache entry.");
                if (provenance.contains("access")
                    && provenance.at("access").get<std::string>() != request.access)
                    throw std::invalid_argument(
                        "Foundation stage request access declaration does not "
                        "match the stage-cache entry.");
            }
        }
        if (std::string(SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256) == "unknown")
            throw std::invalid_argument(
                "Foundation stage bundle loading requires the native source content hash.");
        for (const auto& request : requests)
            if (request.native_source_content_sha256
                    != SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256)
                throw std::invalid_argument(
                    "Foundation stage request native identity does not match this build.");
        for (std::size_t i=0; i<requests.size(); ++i) {
            const auto request_profile =
                symmetrix::execution::normalize_foundation_stage_profile(
                    requests[i].profile);
            if (i == 0)
                bundle_profile = request_profile;
            else if (request_profile != bundle_profile)
                throw std::invalid_argument(
                    "Foundation stage bundle mixes profile declarations; one "
                    "uniform profile is required.");
        }
        // One canonical access declaration per stage; its hash must match the
        // carried content, and bundle-level identity must agree on every stage.
        for (const auto& request : requests) {
            if (symmetrix::foundation_pipeline::foundation_sha256_hex(request.access)
                    != request.access_sha256)
                throw std::invalid_argument(
                    "Foundation stage access hash does not match its content.");
            (void)symmetrix::foundation_pipeline::parse_stage_access(
                nlohmann::json::parse(request.access));
            if (request.model_sha256 != requests.front().model_sha256
                || request.native_source_content_sha256
                    != requests.front().native_source_content_sha256) {
                throw std::invalid_argument(
                    "Foundation stage bundle model or native identity is inconsistent.");
            }
        }
        std::array<std::unique_ptr<symmetrix::execution::OperatorModule>,9> loaded;
        nlohmann::json manifest = {
            {"layout", num_interactions == 1
            ? "angular-slabs-single-layer-v1" : "angular-slabs-v1"}, {"stages", nlohmann::json::object()}};
        for (std::size_t i=0; i<requests.size(); ++i) {
            const auto& request = requests[i];
            nlohmann::json topology;
            if (request.stage.starts_with("m")) {
                const bool is_m0 = request.stage.starts_with("m0");
                topology = {{"kind", "m_node_channel"},
                    {"channels", foundation_stage_topology.channels},
                    {"input_components", (is_m0 ? m0 : m1).at("input_components")},
                    // The coupling-tree size is payload-derived: the
                    // synthetic fixture carries 18, real correlation-3
                    // exports carry M0 88 / M1 44 (species-set-invariant).
                    {"value_count", (is_m0 ? m0 : m1).at("value_count")},
                    {"output_components", (is_m0 ? m0 : m1).at("output_components")}};
            } else if (request.stage.starts_with("r0")) {
                topology = {{"kind", "r0_row_species_basis"},
                    {"basis_width", foundation_stage_topology.r0_basis},
                    {"harmonics", foundation_stage_topology.edge_harmonics}};
            } else if (request.stage.starts_with("r1")) {
                topology = {{"kind", "r1_receiver_channel"},
                    {"channels", foundation_stage_topology.channels},
                    {"edge_harmonics", foundation_stage_topology.edge_harmonics},
                    {"source_harmonics",
                        foundation_stage_topology.source_harmonics}};
            } else {
                topology = {{"kind", "readout_node_channel"},
                    {"channels", foundation_stage_topology.channels},
                    {"hidden", foundation_stage_topology.readout_hidden}};
            }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            const std::string entry_point =
                "symmetrix_foundation_"+request.stage;
            const int max_threads = device.maxThreadsPerBlock;
#else
            const std::string entry_point =
                "symmetrix_foundation_stage_launch_v1";
            const int max_threads = 1024;
#endif
            symmetrix::execution::OperatorModuleExpectation expectation;
            expectation.kind = SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
            expectation.artifact_id = request.artifact_id;
            expectation.structure_fingerprint = request.stage_fingerprint;
            expectation.target = target;
            expectation.scalar_kind = foundation_pipeline_scalar_kind<Precision>();
            expectation.scalar_size = sizeof(Precision);
            expectation.max_threads_per_block = max_threads;
            expectation.stage = request.stage;
            expectation.expected_entry_point = entry_point;
            expectation.cache_key = request.cache_key;
            expectation.stage_key = request.stage_key;
            expectation.source_free = request.source_free;
            expectation.cubin_sha256 = request.cubin_sha256;
            expectation.expected_topology = topology.dump();
            expectation.expected_access = request.access;
            expectation.sequence_version = num_interactions == 1
                ? "angular-slabs-single-layer-v1" : "angular-slabs-v1";
            const std::size_t stage_id =
                symmetrix::foundation_pipeline::foundation_stage_index(request.stage);
            expectation.stage_index = static_cast<std::int32_t>(stage_id);
            expectation.profile = bundle_profile;
            loaded[stage_id] = std::make_unique<symmetrix::execution::OperatorModule>(
                symmetrix::execution::OperatorModule::load(request.path, expectation));
            auto descriptor = nlohmann::json::parse(
                loaded[stage_id]->foundation_stage_descriptor());
            manifest["stages"][request.stage] = {
                {"variant", descriptor.at("variant")},
                {"artifact_id", request.artifact_id},
                {"stage_fingerprint", request.stage_fingerprint},
                {"cache_key", request.cache_key},
                {"cubin_sha256", request.cubin_sha256},
                {"path", request.path},
                {"target", request.target},
                {"access", nlohmann::json::parse(request.access)},
                {"access_sha256", request.access_sha256},
                {"launch", descriptor.at("launch")}};
            if (bundle_profile
                == symmetrix::execution::foundation_stage_profile_v3)
                manifest["stages"][request.stage]["profile"] =
                    std::string(bundle_profile);
        }
        manifest["target"] = requests.front().target;
        manifest["model_sha256"] = requests.front().model_sha256;
        manifest["native_source_content_sha256"] =
            requests.front().native_source_content_sha256;
        if (bundle_profile == symmetrix::execution::foundation_stage_profile_v3)
            manifest["profile"] = std::string(bundle_profile);

        if (use_foundation_adjoint_reuse()) {
            for (const auto& [stage, record] : manifest["stages"].items()) {
                validate_foundation_reuse_access(stage,
                    record.at("access").dump(),
                    record.at("launch").value("alias_class", "disjoint"));
            }
        }
        materialize_foundation_pipeline_model_tables();
        foundation_pipeline_modules = std::move(loaded);
        foundation_pipeline_bundle_manifest = manifest.dump();
        // Committed only with the fully loaded bundle so a failed reload
        // never leaves module readiness inconsistent with the live modules.
        foundation_pipeline_module_ready = true;
        foundation_pipeline_table_generation += 1;
        refresh_foundation_pipeline_active_tables();
        foundation_pipeline_last_rejection_reason.clear();
        policy_rollback.committed = true;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::load_foundation_pipeline_bundle(
    const std::vector<symmetrix::execution::FoundationStageModuleRequest>& requests)
{
    // The admission body rolls the staged policy back while the refusal is
    // in flight; a destructor cannot read it, so record the text afterwards.
    // A caller that swallows the failure and falls back to the whole module
    // then still reads it through foundation_pipeline_report().
    try {
        load_foundation_pipeline_bundle_impl(requests);
    } catch (const std::exception& error) {
        foundation_pipeline_last_rejection_reason = error.what();
        throw;
    } catch (...) {
        foundation_pipeline_last_rejection_reason =
            "Foundation pipeline bundle load failed with an unrecognized error.";
        throw;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::load_foundation_stage_module(
    const symmetrix::execution::FoundationStageModuleRequest& request)
{
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        (void)request;
        throw std::invalid_argument(
            "Foundation stage host modules require "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        (void)request;
        throw std::invalid_argument(
            "Foundation stage host module loading requires a host build.");
#else
        const std::size_t stage_id =
            symmetrix::foundation_pipeline::foundation_stage_index(request.stage);
        const bool single_stage_admitted = request.stage == "r0_forward"
            || request.stage == "m0_forward" || request.stage == "readout"
            || request.stage == "m0_reverse" || request.stage == "r0_reverse";
        if (num_interactions == 1 && !single_stage_admitted)
            throw std::invalid_argument(
                "Single-layer foundation pipeline does not admit R1/M1 interaction stages.");
        if (request.path.empty() || request.artifact_id.empty()
            || request.variant.empty() || request.stage.empty()
            || request.layout != "angular-slabs-v1" || request.target != "host")
            throw std::invalid_argument(
                "Foundation stage host request identity is invalid.");
        const auto valid_digest = [] (const std::string& value) {
            return value.size() == 64 && std::all_of(value.begin(), value.end(),
                [] (unsigned char c) { return std::isxdigit(c) != 0; });
        };
        if (!valid_digest(request.stage_fingerprint)
            || !valid_digest(request.cache_key)
            || !valid_digest(request.cubin_sha256)
            || !valid_digest(request.model_sha256)
            || !valid_digest(request.access_sha256)
            || !valid_digest(request.model_file_sha256)
            || request.native_source_content_sha256.empty()
            || request.access.empty())
            throw std::invalid_argument(
                "Foundation stage host request digests are invalid.");
        if (request.model_file_sha256 != model_file_sha256)
            throw std::invalid_argument(
                "Foundation stage request model file identity does not match "
                "the loaded model.");
        if (!request.stage_key.empty()) {
            if (!valid_digest(request.stage_key))
                throw std::invalid_argument(
                    "Foundation stage host source key is invalid.");
            if (request.cache_key != request.stage_key)
                throw std::invalid_argument(
                    "Foundation stage host cache key does not match its "
                    "source key.");
            const std::filesystem::path entry_path =
                std::filesystem::path(request.path).parent_path();
            const auto local = symmetrix::stageidentity::validate_local_entry(
                entry_path, request.stage_key, request.target);
            const auto& provenance = local.manifest.at("provenance");
            if (provenance.contains("access_sha256")
                && provenance.at("access_sha256").get<std::string>()
                    != request.access_sha256)
                throw std::invalid_argument(
                    "Foundation stage host access digest does not match the "
                    "stage-cache entry.");
            if (provenance.contains("access")
                && provenance.at("access").get<std::string>() != request.access)
                throw std::invalid_argument(
                    "Foundation stage host access declaration does not match "
                    "the stage-cache entry.");
        }
#ifndef SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "unknown"
#endif
        if (std::string(SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256) == "unknown")
            throw std::invalid_argument(
                "Foundation stage loading requires the native source content hash.");
        if (request.native_source_content_sha256
                != SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256)
            throw std::invalid_argument(
                "Foundation stage request native identity does not match this build.");
        symmetrix::execution::normalize_foundation_stage_profile(request.profile);
        if (symmetrix::foundation_pipeline::foundation_sha256_hex(request.access)
                != request.access_sha256)
            throw std::invalid_argument(
                "Foundation stage access hash does not match its content.");
        (void)symmetrix::foundation_pipeline::parse_stage_access(
            nlohmann::json::parse(request.access));
        // The m-stage coupling-tree size is payload-derived, not a fixture
        // literal: real correlation-3 exports carry M0 88 / M1 44 while the
        // synthetic fixture carries 18.  Every other expected entry is
        // ABI-fixed (16 inputs, 4/1 outputs) or model-derived (channels).
        const auto payload = nlohmann::json::parse(foundation_pipeline_payload_json);
        if (payload.value("version", 0) != 1 || !payload.contains("stages"))
            throw std::invalid_argument(
                "Foundation stage host loading requires a pipeline payload.");
        nlohmann::json topology;
        if (request.stage.starts_with("m")) {
            const bool is_m0 = request.stage.starts_with("m0");
            topology = {{"kind", "m_node_channel"},
                {"channels", foundation_stage_topology.channels},
                {"input_components", payload.at("stages")
                    .at(is_m0 ? "M0" : "M1").at("input_components")},
                {"value_count", payload.at("stages")
                    .at(is_m0 ? "M0" : "M1").at("value_count")},
                {"output_components", payload.at("stages")
                    .at(is_m0 ? "M0" : "M1").at("output_components")}};
        } else if (request.stage.starts_with("r0")) {
            topology = {{"kind", "r0_row_species_basis"},
                {"basis_width", foundation_stage_topology.r0_basis},
                {"harmonics", foundation_stage_topology.edge_harmonics}};
        } else if (request.stage.starts_with("r1")) {
            topology = {{"kind", "r1_receiver_channel"},
                {"channels", foundation_stage_topology.channels},
                {"edge_harmonics", foundation_stage_topology.edge_harmonics},
                {"source_harmonics", foundation_stage_topology.source_harmonics}};
        } else {
            topology = {{"kind", "readout_node_channel"},
                {"channels", foundation_stage_topology.channels},
                {"hidden", foundation_stage_topology.readout_hidden}};
        }
        symmetrix::execution::OperatorModuleExpectation expectation;
        expectation.kind = SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
        expectation.artifact_id = request.artifact_id;
        expectation.structure_fingerprint = request.stage_fingerprint;
        expectation.target = request.target;
        expectation.scalar_kind = foundation_pipeline_scalar_kind<Precision>();
        expectation.scalar_size = sizeof(Precision);
        expectation.max_threads_per_block = 1024;
        expectation.stage = request.stage;
        expectation.expected_entry_point =
            "symmetrix_foundation_stage_launch_v1";
        expectation.cache_key = request.cache_key;
        expectation.stage_key = request.stage_key;
        expectation.source_free = request.source_free;
        expectation.cubin_sha256 = request.cubin_sha256;
        expectation.expected_topology = topology.dump();
        expectation.expected_access = request.access;
        expectation.sequence_version = num_interactions == 1
            ? "angular-slabs-single-layer-v1" : "angular-slabs-v1";
        expectation.stage_index = static_cast<std::int32_t>(stage_id);
        // Load before mutating any evaluator state: a failed load (bad
        // artifact, identity mismatch, dlopen error) must leave the installed
        // module untouched.
        auto module = std::make_unique<symmetrix::execution::OperatorModule>(
            symmetrix::execution::OperatorModule::load(request.path, expectation));
        if (use_foundation_adjoint_reuse()) {
            const auto descriptor = nlohmann::json::parse(
                module->foundation_stage_descriptor());
            const auto& declared_access = descriptor.at("access");
            validate_foundation_reuse_access(request.stage,
                declared_access.is_string()
                    ? declared_access.get<std::string>() : declared_access.dump(),
                descriptor.at("launch").value("alias_class", "disjoint"));
        }
        foundation_pipeline_modules[stage_id] = std::move(module);
        foundation_pipeline_module_ready = true;
        materialize_foundation_pipeline_model_tables();
        foundation_pipeline_table_generation += 1;
        // Mirror the bundle loader: when the evaluator already prepared its
        // active species the re-preparation early-returns, so the fixed
        // tables must be materialized at load time; otherwise the next
        // prepare_active_types call refreshes them (module_ready is set).
        if (!active_types.empty())
            refresh_foundation_pipeline_active_tables();
#endif
    }
}

template <typename Precision>
bool MACEKokkos<Precision>::direct_foundation_pipeline_requested() const
{
    return direct_foundation_pipeline_enabled;
}

namespace symmetrix::foundation_pipeline {

template <typename Precision>
std::unique_ptr<symmetrix::execution::OperatorModule>
load_foundation_pipeline_stage_candidate(
    MACEKokkos<Precision>& evaluator,
    const FoundationPipelineStageSwapRequest& request)
{
    if (request.stage.empty() || request.path.empty()
        || request.artifact_id.empty() || request.variant.empty()
        || request.stage_fingerprint.size() != 64 || request.cache_key.size() != 64
        || request.cubin_sha256.size() != 64 || request.target.empty()
        || request.access.empty() || request.access_sha256.size() != 64
        || request.model_file_sha256.size() != 64
        || request.native_source_content_sha256.empty())
        throw std::invalid_argument(
            "Foundation stage swap request identity is invalid.");
    if (request.artifact_id != request.stage + ":" + request.variant)
        throw std::invalid_argument(
            "Foundation stage swap request artifact id does not match its stage "
            "and variant.");
    if (request.model_file_sha256 != evaluator.model_file_sha256)
        throw std::invalid_argument(
            "Foundation stage swap request model file identity does not match "
            "the loaded model.");
#ifndef SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "unknown"
#endif
    if (std::string(SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256) == "unknown"
        || request.native_source_content_sha256
            != SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256)
        throw std::invalid_argument(
            "Foundation stage swap request native identity does not match this "
            "build.");
    static constexpr const char* single_stage_names[] = {
        "r0_forward", "m0_forward", "readout", "m0_reverse", "r0_reverse"};
    static constexpr const char* dual_stage_names[] = {
        "r0_forward", "m0_forward", "r1_forward", "m1_forward",
        "readout", "m1_reverse", "r1_reverse", "m0_reverse", "r0_reverse"};
    const bool single_layer = evaluator.num_interactions == 1;
    const char* const* stage_names =
        single_layer ? single_stage_names : dual_stage_names;
    const std::size_t stage_count =
        single_layer ? std::size(single_stage_names) : std::size(dual_stage_names);
    if (std::find(stage_names, stage_names + stage_count, request.stage)
        == stage_names + stage_count)
        throw std::invalid_argument("stage '" + request.stage
            + "' is not an admitted " + (single_layer ? "single-layer" : "two-layer")
            + " Foundation artifact.");
    const std::size_t stage_id =
        foundation_stage_index(request.stage);
# if defined(KOKKOS_ENABLE_CUDA)
    const auto& device = evaluator.factorized_execution_space.cuda_device_prop();
    const std::string target =
        "sm_" + std::to_string(10*device.major + device.minor);
    const int max_threads = device.maxThreadsPerBlock;
    const std::string entry_point =
        "symmetrix_foundation_" + request.stage;
# elif defined(KOKKOS_ENABLE_HIP)
    const auto& device = evaluator.factorized_execution_space.hip_device_prop();
    const std::string target =
        normalize_hip_agent_target(device.gcnArchName).base_isa;
    const int max_threads = device.maxThreadsPerBlock;
    const std::string entry_point =
        "symmetrix_foundation_" + request.stage;
# else
    const std::string target = "host";
    const int max_threads = 1024;
    const std::string entry_point =
        "symmetrix_foundation_stage_launch_v1";
# endif
    if (request.target != target)
        throw std::invalid_argument("Foundation stage swap request target '"
            + request.target + "' does not match the loaded backend target '"
            + target + "'.");
    if (foundation_sha256_hex(request.access) != request.access_sha256)
        throw std::invalid_argument(
            "Foundation stage swap request access hash does not match its "
            "content.");
    const auto payload =
        nlohmann::json::parse(evaluator.foundation_pipeline_payload_json);
    if (!payload.is_object() || !payload.contains("stages"))
        throw std::invalid_argument(
            "Foundation stage swap requires a pipeline payload.");
    nlohmann::json topology;
    if (request.stage.starts_with("m")) {
        const bool is_m0 = request.stage.starts_with("m0");
        const auto& stage = payload.at("stages").at(is_m0 ? "M0" : "M1");
        topology = {{"kind", "m_node_channel"},
            {"channels", evaluator.foundation_stage_topology.channels},
            {"input_components", stage.at("input_components")},
            {"value_count", stage.at("value_count")},
            {"output_components", stage.at("output_components")}};
    } else if (request.stage.starts_with("r0")) {
        topology = {{"kind", "r0_row_species_basis"},
            {"basis_width", evaluator.foundation_stage_topology.r0_basis},
            {"harmonics", evaluator.foundation_stage_topology.edge_harmonics}};
    } else if (request.stage.starts_with("r1")) {
        topology = {{"kind", "r1_receiver_channel"},
            {"channels", evaluator.foundation_stage_topology.channels},
            {"edge_harmonics", evaluator.foundation_stage_topology.edge_harmonics},
            {"source_harmonics", evaluator.foundation_stage_topology.source_harmonics}};
    } else {
        topology = {{"kind", "readout_node_channel"},
            {"channels", evaluator.foundation_stage_topology.channels},
            {"hidden", evaluator.foundation_stage_topology.readout_hidden}};
    }
    const std::string topology_text = topology.dump();
    const std::string sequence_version = single_layer
        ? "angular-slabs-single-layer-v1" : "angular-slabs-v1";
    const std::string_view profile =
        symmetrix::execution::normalize_foundation_stage_profile(
            request.profile);
    symmetrix::execution::OperatorModuleExpectation expectation;
    expectation.kind = SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
    expectation.artifact_id = request.artifact_id;
    expectation.structure_fingerprint = request.stage_fingerprint;
    expectation.target = request.target;
    expectation.scalar_kind = foundation_pipeline_scalar_kind<Precision>();
    expectation.scalar_size = sizeof(Precision);
    expectation.max_threads_per_block = max_threads;
    expectation.stage = request.stage;
    expectation.expected_entry_point = entry_point;
    expectation.cache_key = request.cache_key;
    expectation.source_free = request.source_free;
    expectation.cubin_sha256 = request.cubin_sha256;
    expectation.expected_topology = topology_text;
    expectation.expected_access = request.access;
    expectation.sequence_version = sequence_version;
    expectation.stage_index = static_cast<std::int32_t>(stage_id);
    expectation.profile = profile;
    // Load only: the caller commits after the consumption, capability, and
    // provenance checks all pass.
    return std::make_unique<symmetrix::execution::OperatorModule>(
        symmetrix::execution::OperatorModule::load(request.path, expectation));
}

} // namespace symmetrix::foundation_pipeline

template <typename Precision>
bool MACEKokkos<Precision>::foundation_pipeline_ready() const
{
    if (!foundation_pipeline_module_ready)
        return false;
    if (num_interactions == 1) {
        static constexpr std::size_t active_slots[] = {0, 1, 4, 7, 8};
        return std::all_of(
            std::begin(active_slots), std::end(active_slots), [&] (const std::size_t slot) {
                const auto& module = foundation_pipeline_modules[slot];
                return module != nullptr && static_cast<bool>(*module);
            });
    }
    return std::all_of(foundation_pipeline_modules.begin(),
        foundation_pipeline_modules.end(), [] (const auto& module) {
            return module != nullptr && static_cast<bool>(*module);
        });
}

template <typename Precision>
std::map<std::string, std::string>
MACEKokkos<Precision>::foundation_pipeline_report() const
{
    // Slab estimates are keyed on the prepared node rows. A distributed
    // two-layer graph expands every local feature to a receiver row, so the
    // per-node slabs (h1 included) grow by the ghost fraction.
    const std::size_t logical_nodes = execution_prepared_node_types.extent(0);
    const std::size_t logical_feature_nodes = static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes, 0));
    // The frozen adaptive-angular dispatch decision of the loaded R1 stages
    // (identical across the pair; the first adaptive module answers). The
    // single-layer route loads no R1 stage and reports "none".
    std::int32_t angular_threshold = -1;
    bool angular_from_environment = false;
    std::int64_t angular_last_nodes = 0;
    std::int64_t angular_last_grid_y = 0;
    for (const auto& module : foundation_pipeline_modules) {
        if (!module || !*module)
            continue;
        const std::int32_t candidate = module->foundation_group_threshold();
        if (candidate < 0)
            continue;
        angular_threshold = candidate;
        angular_from_environment =
            module->foundation_group_threshold_from_environment();
        angular_last_nodes = module->foundation_last_launch_nodes();
        angular_last_grid_y = module->foundation_last_launch_grid_y();
        break;
    }
    std::map<std::string, std::string> report = {
        {"requested", direct_foundation_pipeline_enabled ? "true" : "false"},
        {"ready", foundation_pipeline_ready() ? "true" : "false"},
        {"plan", foundation_pipeline_plan_id},
        {"layout", num_interactions == 1
            ? "angular-slabs-single-layer-v1" : "angular-slabs-v1"},
        {"launch", "descriptor-driven stage grids, threads, shared memory, and aliases"},
        {"bundle_manifest", foundation_pipeline_bundle_manifest},
        {"active_types", std::to_string(num_active_types)},
        {"r0_basis_width", std::to_string(foundation_stage_topology.r0_basis)},
        {"readout_hidden", std::to_string(foundation_stage_topology.readout_hidden)},
        {"angular_group_threshold", angular_threshold < 0
             ? std::string("none") : std::to_string(angular_threshold)},
        {"angular_group_threshold_source", angular_threshold < 0
             ? std::string("none")
             : std::string(angular_from_environment
                 ? "environment" : "descriptor")},
        {"angular_group_last_nodes", std::to_string(angular_last_nodes)},
        {"angular_group_last_grid_y", std::to_string(angular_last_grid_y)},
        {"logical_nodes", std::to_string(logical_nodes)},
        // Receivers are a subset of the feature nodes on a distributed
        // (ghost-feature) graph; every other case is the single-rank shape.
        {"distributed_shape", !foundation_pipeline_ghost_feature_graph()
             ? std::string("none")
             : num_interactions == 1
                 ? std::string("single_layer_ghost_features")
                 : std::string("two_layer_ghost_features")},
        {"capacity_nodes", std::to_string(foundation_pipeline_workspace_capacity_nodes)},
        {"logical_workspace_bytes", std::to_string(checked_sum({
            pipeline_workspace_bytes(foundation_stage_topology, logical_nodes,
                static_cast<std::size_t>(std::max(num_active_types, 0)),
                foundation_pipeline_phi_components_per_node,
                static_cast<std::size_t>(num_LM),
                static_cast<std::size_t>(std::max(num_field_paths, 0)),
                static_cast<std::size_t>(2*L_max+1),
                has_field_coupling, h1_affine_pre_linear_up(), num_interactions == 1,
                use_foundation_adjoint_reuse(), sizeof(Precision)),
            foundation_active_stream_bytes(logical_nodes,
                execution_prepared_neigh_indices.extent(0),
                static_cast<std::size_t>(std::max(num_active_types, 0)),
                sizeof(Precision)),
            checked_product({std::max(logical_feature_nodes, logical_nodes)
                - logical_nodes, sizeof(int)}),
            checked_product({2u, logical_nodes, sizeof(int)})}))},
        {"workspace_bytes", std::to_string(foundation_pipeline_workspace_bytes)},
        {"state_policy", mh0_state_policy_name()},
        {"reused_state_bytes", std::to_string(
            use_foundation_adjoint_reuse()
                ? checked_product({logical_nodes,
                      foundation_reuse_bound_node_floats(
                          foundation_stage_topology,
                          static_cast<std::size_t>(
                              std::max(num_active_types, 0)),
                          foundation_pipeline_phi_components_per_node,
                          static_cast<std::size_t>(num_LM),
                          num_interactions == 1),
                      sizeof(Precision)})
                : std::size_t(0))},
        {"fixed_table_bytes", std::to_string(foundation_pipeline_fixed_table_bytes())},
        {"workspace_edges", std::to_string(foundation_pipeline_workspace_capacity_edges)},
        {"workspace_rows_high_water", std::to_string(
            foundation_pipeline_workspace_rows_high_water)},
        {"workspace_edges_high_water", std::to_string(
            foundation_pipeline_workspace_edges_high_water)},
        {"launch_count", std::to_string(foundation_pipeline_launch_count)},
        {"stage_launch_count", std::to_string(foundation_pipeline_stage_launch_count)},
        {"table_generation", std::to_string(foundation_pipeline_table_generation)},
        {"active_stream_builds", std::to_string(foundation_pipeline_active_stream_builds)},
        {"active_geometry_epoch", std::to_string(foundation_pipeline_active_epoch)},
        {"active_completed_epoch", std::to_string(foundation_pipeline_active_completed_epoch)},
        {"active_stream_generation", std::to_string(foundation_pipeline_active_stream_generation)},
        {"active_stream_valid", foundation_pipeline_active_stream_valid ? "true" : "false"},
        {"weights_active", alchemical_weights_active() ? "true" : "false"},
        {"rejection_reason", foundation_pipeline_last_rejection_reason},
    };
    if (foundation_pipeline_tiled_plan_active) {
        const std::size_t receivers = static_cast<std::size_t>(
            foundation_pipeline_row_group_offsets.empty()
                ? 0 : foundation_pipeline_row_group_offsets.back());
        report["workspace_nodes"] = std::to_string(std::min(receivers,
            foundation_pipeline_tile_row_capacity > 0
                ? foundation_pipeline_tile_row_capacity
                : static_cast<std::size_t>(
                    std::max(single_layer_workspace_receiver_limit, 1))));
        report["workspace_estimate_bytes"] = std::to_string(
            foundation_pipeline_workspace_estimate_tiled(
                static_cast<int>(receivers)));
        report["measured_workspace_bytes"] = std::to_string(
            foundation_pipeline_tiled_measured_workspace_bytes());
    }
    if (tile_v4_plan_active || tile_v4_last_tile_count > 0) {
        report["tile_v4_tile_count"] = std::to_string(tile_v4_last_tile_count);
        report["tile_v4_tile_atoms"] = std::to_string(tile_v4_last_tile_atoms);
        report["tile_v4_max_tile_owned"] = std::to_string(tile_v4_last_max_tile_owned);
        report["tile_v4_max_tile_active_nodes"] = std::to_string(
            tile_v4_last_max_tile_active_nodes);
        report["tile_v4_max_tile_feature_nodes"] = std::to_string(
            tile_v4_last_max_tile_feature_nodes);
        report["tile_v4_max_tile_edges"] = std::to_string(tile_v4_last_max_tile_edges);
        report["tile_v4_workspace_peak_bytes"] = std::to_string(
            tile_v4_last_workspace_peak_bytes);
        report["tile_v4_persistent_bytes"] = std::to_string(
            tile_v4_last_persistent_bytes);
    }
    if (symmetrix::foundation_fp16x3::enabled()) {
        const auto& fused = symmetrix::foundation_fp16x3::stats();
        report["fused_fp16_gemm_mode"] =
            std::string(symmetrix::foundation_fp16x3::mode_name());
        report["fused_fp16_gemm_served"] = std::to_string(fused.served.load(std::memory_order_relaxed));
        report["fused_fp16_gemm_fallback_shape"] =
            std::to_string(fused.fallback_shape.load(std::memory_order_relaxed));
        report["fused_fp16_gemm_fallback_range"] =
            std::to_string(fused.fallback_range.load(std::memory_order_relaxed));
        report["fused_fp16_gemm_fallback_platform"] =
            std::to_string(fused.fallback_platform.load(std::memory_order_relaxed));
    }
    for (const auto& [slot, key] : {
            std::pair{0, "r0_forward_schedule"},
            std::pair{2, "r1_forward_schedule"},
            std::pair{6, "r1_reverse_schedule"},
            std::pair{8, "r0_reverse_schedule"}}) {
        const auto& module = foundation_pipeline_modules[slot];
        if (module) {
            auto schedule = module->foundation_stage_schedule_report();
            if (!schedule.empty())
                report[key] = std::move(schedule);
        }
    }
    return report;
}

template <typename Precision>
void MACEKokkos<Precision>::check_foundation_fused_gemm_status()
{
#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOS_ARCH_AMPERE80)
    if constexpr (std::is_same_v<Precision, float>) {
        if (!symmetrix::foundation_fp16x3::enabled())
            return;
        if (foundation_fused_gemm_status_host.extent(0) == 0)
            return;
        const int encoded = foundation_fused_gemm_status_host(0);
        if (encoded == 0)
            return;
        foundation_fused_gemm_status_host(0) = 0;
        if (foundation_fused_gemm_status.extent(0) != 0) {
            const auto execution_space = factorized_execution_space;
            if constexpr (std::is_same_v<
                    std::remove_cvref_t<decltype(execution_space)>,
                    Kokkos::Cuda>) {
                symmetrix::foundation_fp16x3::reset_status(
                    foundation_fused_gemm_status.data(),
                    execution_space.cuda_stream());
            }
        }
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 GEMM operand "
            "out of range (non-finite or |x| >= 65504) in product index "
            + std::to_string(encoded - 1) + "; refusing result.");
    }
#endif
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::foundation_pipeline_workspace_estimate(
    const int num_nodes, const std::size_t num_edges,
    const int num_feature_nodes) const
{
    if (num_nodes < 0)
        throw std::invalid_argument("Foundation pipeline node count is negative.");
    if (num_nodes > 0 && (num_active_types <= 0
            || (num_interactions == 2
                && foundation_pipeline_phi_components_per_node == 0)))
        throw std::logic_error(
            "Foundation pipeline workspace planning requires active species and R1 topology.");
    // A field-free two-layer graph is planned at its feature count: the
    // prepared graph makes every local feature a receiver row, so the
    // per-node slabs (h1 included) carry the ghost fraction. A single-layer
    // ghost graph keeps every staged slab receiver-owned and plans on the
    // receivers.
    const std::size_t planned_nodes =
        num_interactions == 2 && !single_layer_readout
            ? static_cast<std::size_t>(
                std::max(num_nodes, num_feature_nodes))
            : static_cast<std::size_t>(num_nodes);
    const std::size_t nodes = std::max(
        foundation_pipeline_workspace_capacity_nodes, planned_nodes);
    const std::size_t row_to_node = std::max(
        planned_nodes, foundation_pipeline_row_to_node.extent(0));
    // The inverse map is indexed by feature node. The candidate graph's
    // feature count is a parameter because the member still describes the
    // previously prepared graph when a plan is sized.
    const std::size_t node_to_row = std::max(
        static_cast<std::size_t>(std::max(num_feature_nodes, 0)),
        foundation_pipeline_node_to_row.extent(0));
    const std::size_t map_bytes = checked_sum({
        checked_product({row_to_node, sizeof(int)}),
        checked_product({node_to_row, sizeof(int)})});
    const std::size_t capacity_edges = std::max(
        foundation_pipeline_workspace_capacity_edges, num_edges);
    // The deterministic staged route's own allocations, counted exactly
    // when the loaded selection allocates them: the source-row index's
    // two views (the ordered finalize and the deterministic r1_reverse
    // body both read them) under any deterministic variant, and the
    // ordered stress fold's per-block partials on the CUDA execution
    // space (the fold's own selection). With the switch off nothing is
    // added and the estimate keeps its value.
    const bool stress_partials =
#if defined(KOKKOS_ENABLE_CUDA)
        std::is_same_v<decltype(factorized_execution_space), Kokkos::Cuda>
        && foundation_pipeline_deterministic_variant_loaded();
#else
        false;
#endif
    return checked_sum({pipeline_workspace_bytes(foundation_stage_topology, nodes,
        static_cast<std::size_t>(std::max(num_active_types, 0)),
        foundation_pipeline_phi_components_per_node,
        static_cast<std::size_t>(num_LM),
        static_cast<std::size_t>(std::max(num_field_paths, 0)),
        static_cast<std::size_t>(2*L_max+1),
        has_field_coupling, h1_affine_pre_linear_up(), num_interactions == 1,
        use_foundation_adjoint_reuse(), sizeof(Precision)),
        foundation_active_stream_bytes(nodes,
            capacity_edges,
            static_cast<std::size_t>(std::max(num_active_types, 0)),
            sizeof(Precision)),
        // The staged cursor's per-edge explicit geometry staging (3
        // doubles of direction plus 1 double of radius per edge) rides
        // the stream's edge extent, so the estimate counts it beside the
        // stream the cursor uploads it for.
        checked_product({std::max(
            foundation_pipeline_workspace_capacity_edges, num_edges),
            4u, sizeof(double)}),
        map_bytes,
        foundation_deterministic_route_bytes(nodes, capacity_edges,
            foundation_pipeline_deterministic_variant_loaded(),
            stress_partials)});
}


template <typename Precision>
std::size_t MACEKokkos<Precision>::
    foundation_pipeline_workspace_estimate_tiled(
        const int num_receivers) const
{
    if (num_receivers < 0)
        throw std::invalid_argument(
            "Foundation pipeline receiver count is negative.");
    if (num_receivers > 0 && (num_active_types <= 0
            || (num_interactions == 2
                && foundation_pipeline_phi_components_per_node == 0)))
        throw std::logic_error(
            "Foundation pipeline workspace planning requires active "
            "species and R1 topology.");
    // The tiled plan's row slabs are the tile: every tile's rows are
    // produced and consumed inside one pass, so the float slab term is
    // planned at the tile size (the evaluator's receiver limit, which the
    // walk refuses to differ from) and the density-dot / inverse-density
    // views, which stay node-indexed, keep the graph's receiver count.
    // The per-edge views of the compact active stream ride the largest
    // tile the carving published. The walk refuses adjoint reuse, so the
    // adjoint slabs are always counted as distinct.
    const std::size_t receivers = static_cast<std::size_t>(num_receivers);
    const std::size_t row_capacity = std::min(receivers,
        foundation_pipeline_tile_row_capacity > 0
            ? foundation_pipeline_tile_row_capacity
            : static_cast<std::size_t>(
                std::max(single_layer_workspace_receiver_limit, 1)));
    const std::size_t nodes = std::max(
        foundation_pipeline_workspace_capacity_nodes, receivers);
    // The tiled plan's per-edge terms ride the tile, not the graph: the
    // carving publishes the largest tile's edge count and the stream's
    // per-edge views are allocated to it. Before any carving the capacity
    // still describes the whole-graph workspace the plan was admitted on.
    const std::size_t edges = std::max(
        foundation_pipeline_workspace_capacity_edges,
        foundation_pipeline_tile_edge_capacity);
    const std::size_t row_to_node = std::max(
        static_cast<std::size_t>(num_receivers),
        foundation_pipeline_row_to_node.extent(0));
    const std::size_t node_to_row = std::max(
        static_cast<std::size_t>(
            std::max(execution_prepared_num_feature_nodes, 0)),
        foundation_pipeline_node_to_row.extent(0));
    return foundation_pipeline_workspace_estimate_tiled_terms(
        receivers, nodes, row_capacity, edges, row_to_node, node_to_row,
        alchemical_weights_active());
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::
    foundation_pipeline_workspace_estimate_tiled(
        const int num_receivers, const int num_feature_nodes,
        const std::size_t slab_rows, const std::size_t tile_edge_bound) const
{
    if (num_receivers < 0)
        throw std::invalid_argument(
            "Foundation pipeline receiver count is negative.");
    if (num_receivers > 0 && (num_active_types <= 0
            || (num_interactions == 2
                && foundation_pipeline_phi_components_per_node == 0)))
        throw std::logic_error(
            "Foundation pipeline workspace planning requires active "
            "species and R1 topology.");
    // A candidate graph's plan reads only the extents the caller names: its
    // row maps are the candidate's counts, its stream rows are the
    // receivers, and no alchemical weights are bound before its graph
    // exists. The slab is the walk's own row tile and the edge bound is
    // the caller's bound on any tile's listed edges.
    const std::size_t receivers = static_cast<std::size_t>(num_receivers);
    return foundation_pipeline_workspace_estimate_tiled_terms(
        receivers, receivers, slab_rows, tile_edge_bound, receivers,
        static_cast<std::size_t>(std::max(num_feature_nodes, 0)),
        alchemical_weights_active());
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::
    foundation_pipeline_workspace_estimate_tiled_terms(
        const std::size_t receivers, const std::size_t nodes,
        const std::size_t row_capacity, const std::size_t edges,
        const std::size_t row_to_node, const std::size_t node_to_row,
        const bool alchemical_weights_bound) const
{
    if (row_capacity > receivers)
        throw std::invalid_argument(
            "Foundation pipeline tiled planning requires a row slab "
            "inside the receiver rows.");
    const std::size_t map_bytes = checked_sum({
        checked_product({row_to_node, sizeof(int)}),
        checked_product({node_to_row, sizeof(int)})});
    return checked_sum({
        pipeline_workspace_bytes(foundation_stage_topology, row_capacity,
            static_cast<std::size_t>(std::max(num_active_types, 0)),
            foundation_pipeline_phi_components_per_node,
            static_cast<std::size_t>(num_LM),
            static_cast<std::size_t>(std::max(num_field_paths, 0)),
            static_cast<std::size_t>(2*L_max+1),
            has_field_coupling, h1_affine_pre_linear_up(), num_interactions == 1,
            false, sizeof(Precision)),
        // The four node-indexed scalar rows (density dots and inverse
        // densities) are graph-sized even while the slabs are the tile;
        // pipeline_workspace_bytes counted them at the slab extent.
        checked_product({4u, receivers - row_capacity, sizeof(Precision)}),
        // A two-layer plan keeps h1 and h1_adj whole-graph (the design's
        // D2): the second interaction reads h1 and accumulates h1_adj at
        // the graph's source rows, so those two slabs count at the graph's
        // receiver count while pipeline_workspace_bytes counted them at
        // the slab extent beside m0 and m0_adj.
        num_interactions == 2
            ? checked_product({2u, receivers - row_capacity,
                static_cast<std::size_t>(std::max(num_LM, 0)),
                static_cast<std::size_t>(
                    foundation_stage_topology.channels),
                sizeof(Precision)})
            : std::size_t(0),
        // The two-layer walk's m0_scalar_adj carry: the readout's skip
        // seed is written per tile in phase B and read per tile in phase
        // C, so one graph-sized scalar row per receiver bridges the
        // phases beside the tile-sized slab itself.
        num_interactions == 2
            ? checked_product({receivers,
                static_cast<std::size_t>(
                    foundation_stage_topology.channels),
                sizeof(Precision)})
            : std::size_t(0),
        foundation_active_stream_bytes(nodes, edges,
            static_cast<std::size_t>(std::max(num_active_types, 0)),
            sizeof(Precision)),
        // The cursor's per-edge explicit geometry staging (3 doubles of
        // direction plus 1 double of radius per edge) rides the same
        // extent, and the alchemical edge and node weights join while they
        // are bound (tile-sized edge weights and graph-sized node weights).
        checked_product({edges, 4u, sizeof(double)}),
        alchemical_weights_bound
            ? checked_product({edges, sizeof(double)}) : std::size_t(0),
        alchemical_weights_bound
            ? checked_product({receivers, sizeof(double)}) : std::size_t(0),
        map_bytes});
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::
    foundation_pipeline_tiled_graph_bytes(
        const std::size_t num_receivers, const std::size_t num_edges,
        const bool positions_geometry) const
{
    // The prepared graph's arrays at the candidate's counts, read off the
    // two preparation paths: per node the prepared node types, the receiver
    // degrees and the receiver offsets; per edge the source indices, the
    // neighbour types and the edge receivers; and, for a device-built
    // graph, the shift codes and the reference positions with their
    // displacements. The compact-stream index views belong to the walk's
    // workspace and are counted at the tile edge bound there.
    return checked_sum({
        checked_product({num_receivers, 3u, sizeof(int)}),
        checked_product({num_edges, 3u, sizeof(int)}),
        positions_geometry
            ? checked_product({num_edges, 3u, sizeof(int)})
            : std::size_t(0),
        positions_geometry
            ? checked_product({num_receivers, 6u, sizeof(double)})
            : std::size_t(0)});
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::
    foundation_pipeline_tiled_measured_workspace_bytes() const
{
    // The instrumentation whole-module's tiled plan report uses: the
    // allocated extents of the workspace views, not a formula. The row
    // slabs are the tile the walk's allocation shrank to; the
    // node-indexed offsets and density rows keep the graph's extent; every
    // per-edge view of the compact active stream is allocated at the
    // largest tile the carving published, the alchemical edge weights join
    // while they are bound, and the cursor's xyz/radii staging adds 4
    // doubles per edge.
    const auto precision_bytes = [] (const auto& view) {
        return checked_product({view.extent(0), sizeof(Precision)});
    };
    const auto int_bytes = [] (const auto& view) {
        return checked_product({view.extent(0), sizeof(int)});
    };
    const auto double_bytes = [] (const auto& view) {
        return checked_product({view.extent(0), sizeof(double)});
    };
    const std::size_t row_bytes = checked_sum({
        precision_bytes(foundation_pipeline_phi0),
        precision_bytes(foundation_pipeline_a0),
        precision_bytes(foundation_pipeline_m0),
        precision_bytes(foundation_pipeline_h1),
        precision_bytes(foundation_pipeline_phi1),
        precision_bytes(foundation_pipeline_a1),
        precision_bytes(foundation_pipeline_m1),
        precision_bytes(foundation_pipeline_phi0_adj),
        precision_bytes(foundation_pipeline_a0_adj),
        precision_bytes(foundation_pipeline_m0_adj),
        precision_bytes(foundation_pipeline_h1_adj),
        precision_bytes(foundation_pipeline_phi1_adj),
        precision_bytes(foundation_pipeline_a1_adj),
        precision_bytes(foundation_pipeline_m1_adj),
        precision_bytes(foundation_pipeline_m0_scalar_adj),
        precision_bytes(foundation_pipeline_m0_scalar_adj_carry),
        precision_bytes(foundation_pipeline_density_dot0),
        precision_bytes(foundation_pipeline_density_dot1),
        precision_bytes(foundation_pipeline_inverse_density0),
        precision_bytes(foundation_pipeline_inverse_density1),
        int_bytes(foundation_pipeline_receiver_offsets),
        int_bytes(foundation_pipeline_neighbor_offsets),
        int_bytes(foundation_pipeline_active_counts),
        int_bytes(foundation_pipeline_row_to_node),
        int_bytes(foundation_pipeline_node_to_row),
        double_bytes(foundation_pipeline_node_weights)});
    const std::size_t edge_bytes = checked_sum({
        int_bytes(foundation_pipeline_active_neigh_indices),
        int_bytes(foundation_pipeline_source_rows),
        int_bytes(foundation_pipeline_packed_edge_receivers),
        int_bytes(foundation_pipeline_pair_types),
        int_bytes(foundation_pipeline_original_edges),
        precision_bytes(foundation_pipeline_geometry),
        int_bytes(foundation_pipeline_r0_spline_intervals),
        precision_bytes(foundation_pipeline_r0_spline_coordinates),
        int_bytes(foundation_pipeline_r1_spline_intervals),
        precision_bytes(foundation_pipeline_r1_spline_coordinates),
        precision_bytes(foundation_pipeline_directed_forces),
        double_bytes(foundation_pipeline_edge_weights)});
    // The cursor's per-edge explicit geometry staging (3 doubles of
    // direction plus 1 double of radius per edge): the cursor contract
    // takes it at the stream's edge extent, so the accounted peak counts
    // it beside the stream it uploads for.
    const std::size_t edge_extent =
        foundation_pipeline_active_neigh_indices.extent(0);
    const std::size_t staging_bytes = checked_product(
        {edge_extent, 4u, sizeof(double)});
    return checked_sum({row_bytes, edge_bytes, staging_bytes});
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_foundation_pipeline_graph_state()
{
    if (!direct_foundation_pipeline_enabled)
        return;
    if (!foundation_tile_v4_active)
        tile_v4_workspace_owned = false;
    // A graph rebuild invalidates a pending tile window: its rows and
    // edges named the previous graph's extents.
    foundation_pipeline_tile_row_begin = 0;
    foundation_pipeline_tile_row_count = -1;
    foundation_pipeline_tile_edge_begin = 0;
    foundation_pipeline_tile_edge_count = -1;
    // The published tile bounds name that same graph: a stale capacity
    // would clamp the next workspace ensure to the old tile and leave the
    // node-indexed views at the old graph's extents while the whole-graph
    // count, scan and density fill write the new graph's nodes.
    foundation_pipeline_tile_row_capacity = 0;
    foundation_pipeline_tile_edge_capacity = 0;
#ifdef KOKKOS_ENABLE_HIP
    foundation_interior_rows = 0;
#endif
    const auto& receivers = execution_prepared_receiver_feature_indices_host;
    const auto& types = execution_prepared_node_types_host;
    if (receivers.size() != types.size())
        throw std::invalid_argument(
            "Foundation pipeline requires a complete prepared receiver permutation.");
    // Every prepared node is a receiver row. On a distributed graph the
    // leading local ids are owned and the rest are ghost receiver rows that
    // own no edge; the row map still covers every row.
    if (execution_prepared_num_feature_nodes < static_cast<int>(receivers.size()))
        throw std::invalid_argument(
            "Foundation pipeline requires at least one prepared feature node per receiver row.");
    const std::size_t feature_nodes = static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes, 0));
    if (receivers.empty()) {
        foundation_pipeline_row_group_offsets = {0};
        foundation_pipeline_row_group_types.clear();
        foundation_pipeline_row_to_node = {};
        foundation_pipeline_node_to_row = {};
        foundation_pipeline_graph_generation = factorized_prepared_graph_generation;
        foundation_pipeline_active_stream_valid = false;
        return;
    }
    const int owned_receivers = std::clamp(
        execution_prepared_owned_receivers,
        0, static_cast<int>(receivers.size()));
    std::vector<int> order(receivers.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&] (const int left, const int right) {
        const bool left_ghost = left >= owned_receivers;
        const bool right_ghost = right >= owned_receivers;
        if (left_ghost != right_ghost)
            return !left_ghost;
        return types[static_cast<std::size_t>(left)]
            < types[static_cast<std::size_t>(right)];
    });
#ifdef KOKKOS_ENABLE_HIP
    if (foundation_partition_halo && owned_receivers > 0
        && owned_receivers < static_cast<int>(order.size())) {
        // Classify the entire Verlet list, including inactive skin edges.
        // No new remote dependency can appear before the next rebuild.
        const auto& sources = execution_prepared_neigh_indices_host;
        const auto& counts = execution_prepared_num_neigh_host;
        std::vector<unsigned char> interior(owned_receivers, 1);
        if (sources.empty() && execution_prepared_neigh_indices.extent(0)) {
            // Device-built domains only need a per-row flag for the GEMM order.
            const auto first = streamed_first_neigh;
            const auto degrees = execution_prepared_num_neigh;
            const auto neighbors = execution_prepared_neigh_indices;
            Kokkos::View<unsigned char*> flags("Interior receivers", owned_receivers);
            Kokkos::parallel_for("Classify device halo",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, owned_receivers),
                KOKKOS_LAMBDA (int i) {
                    const int end = first(i) + degrees(i);
                    int edge = first(i);
                    while (edge < end && neighbors(edge) < owned_receivers) ++edge;
                    flags(i) = edge == end;
                });
            Kokkos::deep_copy(factorized_execution_space,
                Kokkos::View<unsigned char*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                    interior.data(), interior.size()), flags);
            factorized_execution_space.fence("Read halo classification");
        } else {
            std::size_t offset = 0;
            for (int i = 0; i < owned_receivers; ++i) {
                const auto end = offset + static_cast<std::size_t>(counts.at(i));
                if (end > sources.size())
                    throw std::logic_error("Incomplete R1 halo candidate list");
                for (auto edge = offset; edge < end; ++edge) {
                    if (sources[edge] >= owned_receivers) {
                        interior[i] = 0;
                        break;
                    }
                }
                offset = end;
            }
        }
        // Preserve species runs inside each window. The group builder
        // below emits the matching R0 GEMMs for both sets of rows.
        const auto cut = std::stable_partition(
            order.begin(), order.begin()+owned_receivers,
            [&](int i) { return interior[i] != 0; });
        foundation_interior_rows = static_cast<int>(cut-order.begin());
    }
#endif
    if (foundation_pipeline_row_to_node.extent(0) < order.size())
        foundation_pipeline_row_to_node = Kokkos::View<int*>(
            Kokkos::view_alloc("foundation pipeline row permutation",
                Kokkos::WithoutInitializing), order.size());
    if (foundation_pipeline_node_to_row.extent(0) < feature_nodes)
        foundation_pipeline_node_to_row = Kokkos::View<int*>(
            Kokkos::view_alloc("foundation pipeline inverse permutation",
                Kokkos::WithoutInitializing), feature_nodes);
    auto row_host = Kokkos::create_mirror_view(foundation_pipeline_row_to_node);
    auto inverse_host = Kokkos::create_mirror_view(foundation_pipeline_node_to_row);
    // A ghost feature node keeps -1: it owns no receiver row.
    for (std::size_t node=0; node<inverse_host.extent(0); ++node)
        inverse_host(node) = -1;
    foundation_pipeline_row_group_offsets.clear();
    foundation_pipeline_row_group_types.clear();
    foundation_pipeline_row_group_offsets.push_back(0);
    for (std::size_t row=0; row<order.size(); ++row) {
        const int receiver = order[row];
        row_host(row) = receiver;
        inverse_host(receivers[static_cast<std::size_t>(receiver)]) =
            static_cast<int>(row);
        const bool owned_boundary =
            (row == static_cast<std::size_t>(owned_receivers)) && row != 0;
        if (row == 0 || owned_boundary
                || types[static_cast<std::size_t>(receiver)]
                    != foundation_pipeline_row_group_types.back()) {
            foundation_pipeline_row_group_types.push_back(
                types[static_cast<std::size_t>(receiver)]);
            if (row != 0)
                foundation_pipeline_row_group_offsets.push_back(
                    static_cast<int>(row));
        }
    }
    foundation_pipeline_row_group_offsets.push_back(
        static_cast<int>(order.size()));
    Kokkos::deep_copy(factorized_execution_space,
        foundation_pipeline_row_to_node, row_host);
    Kokkos::deep_copy(factorized_execution_space,
        foundation_pipeline_node_to_row, inverse_host);
    refresh_foundation_pipeline_active_tables();
    foundation_pipeline_graph_generation = factorized_prepared_graph_generation;
    foundation_pipeline_active_stream_valid = false;
}

template <typename Precision>
void MACEKokkos<Precision>::set_foundation_pipeline_tile_window(
    const std::int64_t row_begin, const std::int64_t row_count,
    const std::int64_t edge_begin, const std::int64_t edge_count)
{
    foundation_pipeline_tile_row_begin = row_begin;
    foundation_pipeline_tile_row_count = row_count;
    foundation_pipeline_tile_edge_begin = edge_begin;
    foundation_pipeline_tile_edge_count = edge_count;
    // A declared window is not a carving: the tile-offsets mirror holds a
    // carve's slice, never this window's, so it must not survive the
    // declaration (the producer serves the graph's own offsets instead).
    // The clear also removes the stale-slice hazard: a mirror a previous
    // carve or probe left behind can no longer decide a window's fate.
    foundation_pipeline_tile_offsets_host.clear();
    // The tile capacities are the same carve's state: a window declared
    // right after a tiled walk would otherwise inherit the walk's row and
    // edge bounds (the fill would rebase by the window's edge_begin and
    // the launch packets would publish the window as the slab), so the
    // declaration clears both and the window is served on the graph's own
    // slabs again. The walk's own lambdas bypass the setter, and the carve
    // republishes the capacities before the walk's fills, so neither walk
    // route loses its bounds.
    foundation_pipeline_tile_row_capacity = 0;
    foundation_pipeline_tile_edge_capacity = 0;
}

template <typename Precision>
FoundationPipelineTileWindow
MACEKokkos<Precision>::foundation_pipeline_tile_window(
    const std::int64_t row_begin, const std::int64_t row_count,
    const std::int64_t edge_begin, const std::int64_t edge_count,
    const bool attach_receiver_offsets)
{
    validate_foundation_pipeline_active_stream(
        factorized_prepared_graph_generation, false);
    if (foundation_pipeline_graph_generation
            != factorized_prepared_graph_generation)
        throw std::logic_error("Foundation pipeline row permutation is stale.");
    if (foundation_pipeline_row_group_offsets.empty())
        throw std::logic_error(
            "Foundation pipeline tile window requires a prepared row map.");
    const std::int64_t nodes =
        foundation_pipeline_row_group_offsets.back();
    auto offsets_host = Kokkos::create_mirror_view(
        Kokkos::HostSpace(), foundation_pipeline_receiver_offsets);
    Kokkos::deep_copy(factorized_execution_space, offsets_host,
        foundation_pipeline_receiver_offsets);
    factorized_execution_space.fence(
        "Foundation tile window receiver offsets");
    symmetrix::foundation_pipeline::FoundationPipelinePacketStorage storage;
    storage.nodes = nodes;
    storage.active_compact_edges = static_cast<std::int64_t>(
        offsets_host(static_cast<std::size_t>(nodes)));
    storage.window_row_begin = row_begin;
    storage.window_row_count = row_count;
    storage.window_edge_begin = edge_begin;
    storage.window_edge_count = edge_count;
    std::vector<std::int32_t> offsets(
        offsets_host.data(), offsets_host.data()+nodes+1);
    // A mirrorless producer leaves the storage member null, so the packet
    // build refuses a declared window by name; the resolved window keeps
    // the full offsets copy either way.
    if (attach_receiver_offsets)
        storage.window_receiver_offsets_host = offsets.data();
    // A launch packet that declares a window is validated against the
    // evaluator's tile offsets, which the tiled walk's carving publishes as
    // the window's own slice of this array (indexed from the window's first
    // row). A window declared over an uncarved graph publishes the same
    // shape here, so a declared test window reaches the same launch as a
    // walk's.
    if (attach_receiver_offsets && row_begin >= 0 && row_count > 0
            && row_begin+row_count <= nodes) {
        const auto begin = offsets.begin()+row_begin;
        foundation_pipeline_tile_offsets_host.assign(
            begin, begin+row_count+1);
    }
    const auto packet = symmetrix::foundation_pipeline::build_foundation_pipeline_packet(
        storage, foundation_pipeline_read_only_tables());
    FoundationPipelineTileWindow result;
    result.nodes = nodes;
    result.active_edges = storage.active_compact_edges;
    result.row_begin = packet.row_begin;
    result.row_count = packet.row_count;
    result.edge_begin = packet.edge_begin;
    result.edge_count = packet.edge_count;
    result.receiver_offsets = std::move(offsets);
    return result;
}

template <typename Precision>
std::vector<FoundationPipelineTile>
MACEKokkos<Precision>::foundation_pipeline_tiles(
    const std::int64_t tile_rows)
{
    validate_foundation_pipeline_active_stream(
        factorized_prepared_graph_generation, false);
    if (foundation_pipeline_graph_generation
            != factorized_prepared_graph_generation)
        throw std::logic_error("Foundation pipeline row permutation is stale.");
    if (foundation_pipeline_row_group_offsets.empty())
        throw std::logic_error(
            "Foundation pipeline tiles require a prepared row map.");
    if (tile_rows <= 0)
        throw std::invalid_argument(
            "Foundation pipeline tile_rows must be positive.");
    const std::int64_t nodes =
        foundation_pipeline_row_group_offsets.back();
    std::vector<FoundationPipelineTile> tiles;
    if (nodes == 0)
        return tiles;
    auto offsets_host = Kokkos::create_mirror_view(
        Kokkos::HostSpace(), foundation_pipeline_receiver_offsets);
    auto rows_host = Kokkos::create_mirror_view(
        Kokkos::HostSpace(), foundation_pipeline_row_to_node);
    Kokkos::deep_copy(factorized_execution_space, offsets_host,
        foundation_pipeline_receiver_offsets);
    Kokkos::deep_copy(factorized_execution_space, rows_host,
        foundation_pipeline_row_to_node);
    factorized_execution_space.fence("Foundation pipeline tile views");
    const std::size_t feature_nodes = static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes, 0));
    for (std::int64_t row_begin=0; row_begin<nodes; row_begin+=tile_rows) {
        const std::int64_t row_count = std::min(
            tile_rows, nodes-row_begin);
        FoundationPipelineTile tile;
        tile.row_begin = row_begin;
        tile.row_count = row_count;
        tile.edge_begin =
            offsets_host(static_cast<std::size_t>(row_begin));
        tile.edge_count = offsets_host(
                static_cast<std::size_t>(row_begin+row_count))
            -tile.edge_begin;
        tile.node_to_row.assign(feature_nodes, -1);
        for (std::int64_t row=row_begin; row<row_begin+row_count; ++row)
            tile.node_to_row[static_cast<std::size_t>(
                rows_host(static_cast<std::size_t>(row)))] =
                static_cast<std::int32_t>(row);
        tile.receiver_offsets.assign(
            offsets_host.data()+static_cast<std::size_t>(row_begin),
            offsets_host.data()
                +static_cast<std::size_t>(row_begin+row_count)+1);
        tiles.push_back(std::move(tile));
    }
    return tiles;
}

template <typename Precision>
void MACEKokkos<Precision>::begin_foundation_pipeline_tiled_folds()
{
    // The once-only prefix: the tiled walk zeroes its two reduction outputs
    // before the first tile, and every tile's fold accumulates into them.
    foundation_pipeline_tiled_walk_folds = true;
    const std::size_t feature_rows = 3*static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes,
            static_cast<int>(execution_prepared_node_types.extent(0))));
    if (atom_forces.extent(0) != feature_rows)
        Kokkos::realloc(atom_forces, feature_rows);
    Kokkos::deep_copy(factorized_execution_space, atom_forces, 0.0);
    if (stress_tensor.extent(0) != 9)
        Kokkos::realloc(stress_tensor, 9);
    Kokkos::deep_copy(factorized_execution_space, stress_tensor, 0.0);
}

template <typename Precision>
void MACEKokkos<Precision>::fold_foundation_pipeline_tile(
    const std::int64_t row_begin, const std::int64_t row_count,
    const std::int64_t edge_begin, const std::int64_t edge_count,
    const double volume, const FoundationPipelineTiledFold part)
{
    // One tile's fold: the density coordinate reverse, the atom-force
    // scatter and the stress virial, all restricted to the window. Every
    // per-edge view is indexed by the tile-local edge (the window's global
    // edge base is `edge_begin`), and both outputs were zeroed once.
    const std::uint64_t generation = factorized_prepared_graph_generation;
    validate_foundation_pipeline_active_stream(generation, false);
    const int rows_begin = static_cast<int>(row_begin);
    const int rows = static_cast<int>(row_count);
    const int edge_base = static_cast<int>(edge_begin);
    (void)edge_count;
    const auto execution_space = factorized_execution_space;
    // The fold's part selects the density-reverse arms: `all` runs both
    // arms the admission enables (the single-layer walk's one fold after
    // the tile's whole pass), while the two-layer walk's phase folds run
    // one arm each -- the other layer's arm is folded by its own phase,
    // after this tile's scatter has read what this phase accumulated.
    const bool fold_a0 = part == FoundationPipelineTiledFold::all
        ? A0_scaled
        : part == FoundationPipelineTiledFold::density_a0 && A0_scaled;
    const bool fold_a1 = part == FoundationPipelineTiledFold::all
        ? A1_scaled
        : part == FoundationPipelineTiledFold::density_a1 && A1_scaled;
    if (fold_a0 || fold_a1) {
        const auto row_to_node = foundation_pipeline_row_to_node;
        const auto receiver_offsets = foundation_pipeline_receiver_offsets;
        const auto pair_types = foundation_pipeline_pair_types;
        const auto geometry = foundation_pipeline_geometry;
        const auto compact_forces = foundation_pipeline_directed_forces;
        const auto r0_intervals = foundation_pipeline_r0_spline_intervals;
        const auto r0_coordinates = foundation_pipeline_r0_spline_coordinates;
        const auto r1_intervals = foundation_pipeline_r1_spline_intervals;
        const auto r1_coordinates = foundation_pipeline_r1_spline_coordinates;
        const auto spline0 = A0_splines;
        const auto spline1 = A1_splines;
        const auto dot0 = foundation_pipeline_density_dot0;
        const auto dot1 = foundation_pipeline_density_dot1;
        const auto inverse0 = foundation_pipeline_inverse_density0;
        const auto inverse1 = foundation_pipeline_inverse_density1;
        const auto scale_edge_weights = foundation_pipeline_edge_weights;
        const bool scale_weighted = alchemical_weights_active();
        using execution_space_type =
            std::remove_cv_t<decltype(execution_space)>;
        using density_team_policy = Kokkos::TeamPolicy<execution_space_type>;
        using density_member_type = typename density_team_policy::member_type;
        const int density_team_size =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            std::min<int>(64, execution_space.concurrency());
#else
            1;
#endif
        Kokkos::parallel_for(
            "Foundation pipeline tile density coordinate reverse",
            density_team_policy(
                execution_space, rows, density_team_size),
            KOKKOS_LAMBDA (const density_member_type& team) {
                const int row = rows_begin + team.league_rank();
                const int node = row_to_node(row);
                Precision inverse_scale0 = Precision(0);
                Precision density_scale0 = Precision(0);
                Precision inverse_scale1 = Precision(0);
                Precision density_scale1 = Precision(0);
                if (fold_a0) {
                    const Precision inverse = inverse0(node);
                    inverse_scale0 = inverse*inverse;
                    density_scale0 = dot0(node);
                }
                if (fold_a1) {
                    const Precision inverse = inverse1(node);
                    inverse_scale1 = inverse*inverse;
                    density_scale1 = dot1(node);
                }
                const int begin = receiver_offsets(row)-edge_base;
                const int end = receiver_offsets(row+1)-edge_base;
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, end-begin),
                    [=] (const int offset) {
                        const int edge = begin+offset;
                        // Hoisted so the extended device lambda captures
                        // the view before either constexpr-if branch is
                        // discarded (nvcc rejects a first capture there).
                        const int pair = pair_types(edge);
                        if (fold_a0) {
                            const auto point0 =
                                spline0.cached_evaluation_point(
                                    r0_intervals(edge),
                                    static_cast<double>(r0_coordinates(edge)));
                            Precision value = Precision(0);
                            Precision derivative = Precision(0);
                            if constexpr (std::is_same_v<Precision,float>)
                                spline0.evaluate_function_float(
                                    pair, point0, 0,
                                    value, derivative);
                            else
                                spline0.evaluate_function(
                                    pair, point0, 0,
                                    value, derivative);
                            const Precision scale =
                                density_scale0*inverse_scale0*derivative
                                *(scale_weighted
                                    ? static_cast<Precision>(
                                        scale_edge_weights(edge))
                                    : Precision(1));
                            compact_forces(3*edge) += scale*geometry(4*edge);
                            compact_forces(3*edge+1) +=
                                scale*geometry(4*edge+1);
                            compact_forces(3*edge+2) +=
                                scale*geometry(4*edge+2);
                        }
                        if (fold_a1) {
                            const auto point1 =
                                spline1.cached_evaluation_point(
                                    r1_intervals(edge),
                                    static_cast<double>(r1_coordinates(edge)));
                            Precision value = Precision(0);
                            Precision derivative = Precision(0);
                            if constexpr (std::is_same_v<Precision,float>)
                                spline1.evaluate_function_float(
                                    pair, point1, 0,
                                    value, derivative);
                            else
                                spline1.evaluate_function(
                                    pair, point1, 0,
                                    value, derivative);
                            const Precision scale =
                                density_scale1*inverse_scale1*derivative
                                *(scale_weighted
                                    ? static_cast<Precision>(
                                        scale_edge_weights(edge))
                                    : Precision(1));
                            compact_forces(3*edge) += scale*geometry(4*edge);
                            compact_forces(3*edge+1) +=
                                scale*geometry(4*edge+1);
                            compact_forces(3*edge+2) +=
                                scale*geometry(4*edge+2);
                        }
                    });
            });
    }
    reduce_foundation_pipeline_atom_forces_window(
        generation, rows_begin, rows, edge_base, false);
    reduce_foundation_pipeline_stress_window(
        volume, generation, rows_begin, rows, edge_base, false);
}

template <typename Precision>
void MACEKokkos<Precision>::publish_tiled_foundation_pipeline_workspace(
    const std::size_t slab_rows, const std::size_t graph_rows)
{
    // The row slabs are the tile: every tile's rows are produced and
    // consumed inside its own pass, so the workspace holds one tile's rows
    // and the rendered bodies and GEMM transitions stride them by the
    // packet's row window. The node-indexed views (offsets, density dots,
    // inverse densities, row maps) stay at the graph; the walk refuses
    // adjoint reuse, so every adjoint keeps its own slab.
    if (slab_rows != foundation_pipeline_workspace_capacity_nodes) {
        const std::size_t active = static_cast<std::size_t>(
            std::max(num_active_types, 0));
        const std::size_t channels = static_cast<std::size_t>(
            foundation_stage_topology.channels);
        const std::size_t edge_harmonics = static_cast<std::size_t>(
            foundation_stage_topology.edge_harmonics);
        const std::size_t hidden = static_cast<std::size_t>(
            std::max(num_LM, 0));
        const std::size_t r0_basis = static_cast<std::size_t>(
            foundation_stage_topology.r0_basis);
        const std::size_t phi0_slab = checked_product(
            {slab_rows, edge_harmonics, active, r0_basis});
        const std::size_t a0_slab = checked_product(
            {slab_rows, edge_harmonics, channels});
        const std::size_t m0_slab = checked_product(
            {slab_rows, hidden, channels});
        const std::size_t phi1_slab = checked_product({slab_rows,
            foundation_pipeline_phi_components_per_node, channels});
        const std::size_t scalar_slab = checked_product(
            {slab_rows, channels});
        // A two-layer plan keeps h1 and h1_adj whole-graph (the design's
        // D2): its second interaction reads h1 and adds into h1_adj at the
        // graph's source rows, so the walk's realloc leaves those two slabs
        // at the graph's node count -- re-derived when a rebuilt graph
        // changed it (the cursor's workspace ensure grows them there) -- and
        // takes a1, m1 and their adjoints at the tile. The single-layer
        // plan's H1 legs keep addressing the tile-sized slab exactly as
        // before.
        const bool graph_h1_slabs = num_interactions != 1;
        const std::size_t graph_h1_slab = checked_product(
            {graph_rows, hidden, channels});
        foundation_pipeline_phi0 = Kokkos::View<Precision*>(
            "foundation phi0", phi0_slab);
        foundation_pipeline_a0 = Kokkos::View<Precision*>(
            "foundation a0", a0_slab);
        foundation_pipeline_m0 = Kokkos::View<Precision*>(
            "foundation m0", m0_slab);
        if (graph_h1_slabs) {
            if (foundation_pipeline_h1.extent(0) != graph_h1_slab)
                foundation_pipeline_h1 = Kokkos::View<Precision*>(
                    "foundation h1", graph_h1_slab);
            foundation_pipeline_a1 = Kokkos::View<Precision*>(
                "foundation a1", a0_slab);
            foundation_pipeline_m1 = Kokkos::View<Precision*>(
                "foundation m1", scalar_slab);
        } else {
            foundation_pipeline_h1 = Kokkos::View<Precision*>(
                "foundation h1", m0_slab);
        }
        foundation_pipeline_phi1 = Kokkos::View<Precision*>(
            "foundation phi1", phi1_slab);
        foundation_pipeline_phi0_adj = Kokkos::View<Precision*>(
            "foundation phi0 adj", phi0_slab);
        foundation_pipeline_a0_adj = Kokkos::View<Precision*>(
            "foundation a0 adj", a0_slab);
        foundation_pipeline_m0_adj = Kokkos::View<Precision*>(
            "foundation m0 adj", m0_slab);
        if (graph_h1_slabs) {
            if (foundation_pipeline_h1_adj.extent(0) != graph_h1_slab)
                foundation_pipeline_h1_adj = Kokkos::View<Precision*>(
                    "foundation h1 adj", graph_h1_slab);
            foundation_pipeline_a1_adj = Kokkos::View<Precision*>(
                "foundation a1 adj", a0_slab);
            foundation_pipeline_m1_adj = Kokkos::View<Precision*>(
                "foundation m1 adj", scalar_slab);
        } else {
            foundation_pipeline_h1_adj = Kokkos::View<Precision*>(
                "foundation h1 adj", m0_slab);
        }
        foundation_pipeline_phi1_adj = Kokkos::View<Precision*>(
            "foundation phi1 adj", phi1_slab);
        foundation_pipeline_m0_scalar_adj = Kokkos::View<Precision*>(
            "foundation m0 scalar adj", scalar_slab);
        foundation_pipeline_workspace_capacity_nodes = slab_rows;
        foundation_pipeline_workspace_bytes =
            foundation_pipeline_workspace_estimate_tiled(
                static_cast<int>(graph_rows));
    }
    // The readout's skip seed crosses the phase B/C boundary, so the walk
    // keeps one scalar row per graph receiver -- every phase-B tile writes
    // its rows before any phase-C tile reads them, and a tile-sized slab
    // would hold only the last tile's. The extent follows the graph, not
    // the tile: a rebuilt graph that still fits the tile capacity skips the
    // slab realloc above, so the carry is re-derived here exactly the way
    // the cursor's ensure re-derives the whole-graph h1 slabs. The
    // single-layer walk has no phase split and allocates nothing.
    if (num_interactions != 1) {
        const std::size_t carry_elements = checked_product(
            {graph_rows,
             static_cast<std::size_t>(
                 foundation_stage_topology.channels)});
        if (foundation_pipeline_m0_scalar_adj_carry.extent(0)
            != carry_elements)
            foundation_pipeline_m0_scalar_adj_carry =
                Kokkos::View<Precision*>(
                    "foundation m0 scalar adj carry", carry_elements);
    }
}

template <typename Precision>
void MACEKokkos<Precision>::enter_foundation_pipeline_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile)
{
    foundation_pipeline_tile_row_begin = tile.row_begin;
    foundation_pipeline_tile_row_count = tile.row_count;
    foundation_pipeline_tile_edge_begin = tile.edge_begin;
    foundation_pipeline_tile_edge_count = tile.edge_count;
    // The packet build validates a declared window against the tile's own
    // offsets; the carving already holds them.
    foundation_pipeline_tile_offsets_host = tile.receiver_offsets;
    prepare_foundation_pipeline_active_stream(
        cursor.num_nodes_, cursor.xyz_, cursor.radii_,
        cursor.positions_geometry_, tile.row_begin, tile.row_count);
    cursor.expected_active_epoch_ = foundation_pipeline_active_epoch;
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_tile_transitions(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile,
    std::initializer_list<std::string_view> transitions)
{
    // The window and stream are set for the tile, the cursor's expected
    // epoch follows the fill, and each named transition runs through
    // execute_foundation_pipeline_impl's own mark/record path (never
    // select_candidate), so a transition a later phase re-runs is a repeat
    // launch, not a candidate.
    enter_foundation_pipeline_tile(cursor, tile);
    const std::vector<std::string>& checkpoints = cursor.checkpoints();
    const Kokkos::View<const double*> no_field;
    for (const std::string_view named : transitions) {
        const auto found = std::find_if(
            checkpoints.begin(), checkpoints.end(),
            [named] (const std::string& candidate) {
                return std::string_view(candidate) == named;
            });
        if (found == checkpoints.end())
            throw std::logic_error(
                "Foundation tiled walk transition is not on the route: "
                +std::string(named));
        cursor.position_ = static_cast<std::size_t>(
            found-checkpoints.begin());
        cursor.transition_consumed_ = false;
        execute_foundation_pipeline_impl(
            cursor.num_nodes_, no_field, &cursor);
        // Every transition a tile issues is one launch of the tile's rows;
        // the finalize adds its own once-only launch.
        ++foundation_pipeline_launch_count;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_zbl_tile(
    const FoundationPipelineTile& tile)
{
    // The tile's ZBL: the same kernel over the tile's rows, on views
    // rebased to the tile's first edge.
    const int rows = static_cast<int>(tile.row_count);
    const int first_edge = static_cast<int>(tile.edge_begin);
    const int tile_edges = static_cast<int>(tile.edge_count);
    Kokkos::View<int*> tile_offsets(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "foundation tile receiver offsets"),
        static_cast<std::size_t>(rows)+1);
    const Kokkos::View<const int*, Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged> host_offsets(
            tile.receiver_offsets.data(),
            static_cast<std::size_t>(rows)+1);
    Kokkos::deep_copy(factorized_execution_space, tile_offsets,
        host_offsets);
    Kokkos::parallel_for(
        "Foundation pipeline tile offset rebase",
        Kokkos::RangePolicy<
            std::remove_cv_t<decltype(factorized_execution_space)>>(
            factorized_execution_space, 0, rows+1),
        KOKKOS_LAMBDA (const int row) {
            tile_offsets(row) -= first_edge;
        });
    if (alchemical_weights_active()) {
        zbl.template compute_ZBL_foundation_weighted<Precision>(
            factorized_execution_space, rows,
            Kokkos::subview(foundation_pipeline_row_to_node,
                Kokkos::make_pair(
                    static_cast<std::size_t>(tile.row_begin),
                    static_cast<std::size_t>(
                        tile.row_begin+tile.row_count))),
            execution_prepared_node_types,
            execution_prepared_feature_types,
            atomic_numbers,
            tile_offsets,
            Kokkos::subview(foundation_pipeline_active_neigh_indices,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(tile_edges))),
            Kokkos::subview(foundation_pipeline_geometry,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(4*tile_edges))),
            Kokkos::subview(foundation_pipeline_edge_weights,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(tile_edges))),
            Kokkos::subview(foundation_pipeline_node_weights,
                Kokkos::make_pair(
                    static_cast<std::size_t>(tile.row_begin),
                    static_cast<std::size_t>(
                        tile.row_begin+tile.row_count))),
            Kokkos::subview(foundation_pipeline_directed_forces,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(3*tile_edges))),
            node_energies, has_zbl);
    } else {
        zbl.template compute_ZBL_foundation<Precision>(
            factorized_execution_space, rows,
            Kokkos::subview(foundation_pipeline_row_to_node,
                Kokkos::make_pair(
                    static_cast<std::size_t>(tile.row_begin),
                    static_cast<std::size_t>(
                        tile.row_begin+tile.row_count))),
            execution_prepared_node_types,
            execution_prepared_feature_types, atomic_numbers,
            tile_offsets,
            // The stream's per-edge views hold this tile's edges from zero: the
            // tile's slice is the whole allocation, and the rebased offsets
            // above index it.
            Kokkos::subview(foundation_pipeline_active_neigh_indices,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(tile_edges))),
            Kokkos::subview(foundation_pipeline_geometry,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(4*tile_edges))),
            Kokkos::subview(foundation_pipeline_directed_forces,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(3*tile_edges))),
            node_energies, has_zbl);
    }
}

template <typename Precision>
void MACEKokkos<Precision>::zero_foundation_pipeline_tile_forces(
    const FoundationPipelineTile& tile)
{
    // Each phase's fold scatters the directed forces its own pass
    // accumulated, so the two-layer walk's phases B and C zero the tile's
    // slice of the buffer before their transitions write it (the stream
    // fill never touches it, so the zero survives the fill the transitions
    // perform); phase A needs no zero, because the tile's ZBL assigns every
    // edge.
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::subview(
            foundation_pipeline_directed_forces,
            Kokkos::make_pair(
                std::size_t(0),
                3*static_cast<std::size_t>(tile.edge_count))),
        Precision(0));
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_prefix_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile, bool& zbl_consumed,
    const double volume)
{
    // Phase A: the stream and ZBL run before the transitions (the ZBL reads
    // the tile's stream rows and assigns the tile's directed forces and
    // node energies), then the first layer's forward stages leave the
    // tile's rows of the whole-graph h1.
    enter_foundation_pipeline_tile(cursor, tile);
    run_foundation_pipeline_zbl_tile(tile);
    if (!zbl_consumed) {
        cursor.position_ = 1;
        cursor.finish_transition("zbl");
        zbl_consumed = true;
    }
    run_foundation_pipeline_tile_transitions(cursor, tile, {"r0_forward",
        "gemm_r0_forward", "m0_forward", "gemm_h1_forward"});
    fold_foundation_pipeline_tile(
        tile.row_begin, tile.row_count, tile.edge_begin,
        tile.edge_count, volume, FoundationPipelineTiledFold::forces);
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_middle_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile, const double volume)
{
    // Phase B: the tile's m0 is recomputed, the second layer runs forward
    // and reverse, and its reverse adds into the whole-graph h1_adj.
    zero_foundation_pipeline_tile_forces(tile);
    run_foundation_pipeline_tile_transitions(cursor, tile, {"r0_forward",
        "gemm_r0_forward", "m0_forward", "r1_forward",
        "gemm_a1_forward", "m1_forward", "readout", "m1_reverse",
        "gemm_a1_reverse", "r1_reverse"});
    // The readout wrote this tile's skip seed into the tile-sized
    // m0_scalar_adj; the next tile's readout overwrites those rows, and
    // phase C's m0_reverse reads them only after the last phase-B tile, so
    // the carry keeps this tile's rows for its own phase-C reverse. Both
    // slices are contiguous -- the tile's slab rows from zero, the carry's
    // rows at the tile's global row begin.
    const std::size_t channels = static_cast<std::size_t>(
        foundation_stage_topology.channels);
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::subview(
            foundation_pipeline_m0_scalar_adj_carry,
            Kokkos::make_pair(
                static_cast<std::size_t>(tile.row_begin)*channels,
                static_cast<std::size_t>(
                    tile.row_begin+tile.row_count)*channels)),
        Kokkos::subview(
            foundation_pipeline_m0_scalar_adj,
            Kokkos::make_pair(
                std::size_t(0),
                static_cast<std::size_t>(tile.row_count)*channels)));
    fold_foundation_pipeline_tile(
        tile.row_begin, tile.row_count, tile.edge_begin,
        tile.edge_count, volume, FoundationPipelineTiledFold::density_a1);
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_suffix_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile, const double volume)
{
    // Phase C runs the first layer's reverse from the complete h1_adj. Its
    // provenance table: every slab each reverse transition reads, the
    // transition that wrote it in the three-phase schedule, and what this
    // phase does so the tile sees its own value. The contract cell in
    // test_staged_tiled_walk.py renders every reverse variant and pins the
    // primal set this recompute covers.
    //
    // gemm_h1_reverse reads h1_adj -- a graph-sized adjoint every phase-B
    //   tile's r1_reverse added into (zeroed once before phase B's first
    //   tile): complete behind the boundary fence, no recompute.
    // m0_reverse reads a0 -- a tile-sized primal gemm_r0_forward wrote per
    //   tile in phases A and B, so at this phase's start it holds the last
    //   tile's rows: recomputed here for this tile (r0_forward rebuilds the
    //   tile's phi0, gemm_r0_forward its a0).
    // m0_reverse reads m0_adj -- a tile-sized adjoint gemm_h1_reverse
    //   writes for this tile inside this phase -- and m0_scalar_adj -- the
    //   readout's skip seed, tile-sized, which phase B's readout wrote per
    //   tile and the carry saved: restored here. It also reads
    //   inverse_density0 (node-indexed; this tile's stream fill assigned
    //   it) and the read-only M0 weight table.
    // gemm_r0_reverse reads a0_adj -- a tile-sized adjoint m0_reverse
    //   writes for this tile inside this phase -- and the read-only
    //   transposed q table.
    // r0_reverse reads phi0_adj -- a tile-sized adjoint gemm_r0_reverse
    //   writes for this tile inside this phase -- plus the tile's stream
    //   geometry and splines and the read-only R0 tables.
    //
    // No phase-C transition reads m0, phi0, h1, phi1, a1 or m1, so the
    // recompute is r0_forward and gemm_r0_forward alone (the launch pins:
    // 12*tiles stage launches, 20*tiles + 1 launches).
    zero_foundation_pipeline_tile_forces(tile);
    // The tile's own readout skip seed, saved in phase B, restored before
    // the transitions because m0_reverse adds it to its m0_adj seed:
    // nothing in the list below writes m0_scalar_adj, so the restore can
    // precede them all.
    const std::size_t channels = static_cast<std::size_t>(
        foundation_stage_topology.channels);
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::subview(
            foundation_pipeline_m0_scalar_adj,
            Kokkos::make_pair(
                std::size_t(0),
                static_cast<std::size_t>(tile.row_count)*channels)),
        Kokkos::subview(
            foundation_pipeline_m0_scalar_adj_carry,
            Kokkos::make_pair(
                static_cast<std::size_t>(tile.row_begin)*channels,
                static_cast<std::size_t>(
                    tile.row_begin+tile.row_count)*channels)));
    run_foundation_pipeline_tile_transitions(cursor, tile, {"r0_forward",
        "gemm_r0_forward", "gemm_h1_reverse", "m0_reverse",
        "gemm_r0_reverse", "r0_reverse"});
    fold_foundation_pipeline_tile(
        tile.row_begin, tile.row_count, tile.edge_begin,
        tile.edge_count, volume, FoundationPipelineTiledFold::density_a0);
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_h1_boundary()
{
    // Every tile's gemm_h1_forward must complete before any tile's
    // r1_forward reads h1 at its source rows: the first named fence, in the
    // whole-module dual-layer form. The second layer accumulates into the
    // whole-graph h1_adj, so it is zeroed once here before phase B's first
    // tile (the reverse_begin body as a bare statement; the untiled route
    // keeps the cursor transition).
    factorized_execution_space.fence("Dual-layer tiled walk H1 boundary");
    factorized_stage_fence_count += 1;
    Kokkos::deep_copy(factorized_execution_space,
        foundation_pipeline_h1_adj, Precision(0));
}

template <typename Precision>
void MACEKokkos<Precision>::run_foundation_pipeline_h1_adjoint_boundary()
{
    // Every tile's r1_reverse must complete before any tile's
    // gemm_h1_reverse reads the whole-graph h1_adj: the second named fence.
    factorized_execution_space.fence(
        "Dual-layer tiled walk H1 adjoint boundary");
    factorized_stage_fence_count += 1;
}

template <typename Precision>
void MACEKokkos<Precision>::run_tiled_foundation_pipeline_evaluation(
    const Kokkos::View<const double*> xyz,
    const Kokkos::View<const double*> radii, const std::int64_t tile_rows,
    const double volume)
{
    using symmetrix::foundation_pipeline::FoundationPipelineCursor;
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        throw std::logic_error(
            "Foundation pipeline execution requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
        // Two families: one- and two-layer field-free standard MACE with no
        // LES section (alchemical weights are admitted on two-layer standard
        // MACE only). The refusal is by name and precedes every walk
        // structure; the refused model's untiled routes are unchanged.
        if ((num_interactions != 1 && num_interactions != 2)
            || has_field_coupling || first_interaction_residual || has_les_section
            || (alchemical_weights_active()
                && (num_interactions != 2 || single_layer_readout)))
            throw std::invalid_argument(
                "the staged tiled walk serves one- and two-layer field-free "
                "standard MACE only");
        // The finalize's parameter-gradient fold walks whole-graph neighbor
        // offsets and indexes the per-edge mirrors at global edge indices,
        // while a tiled walk leaves those views at the last tile's slice;
        // gradients are an evaluator-wide setting, so refuse them by name.
        if (execution_parameter_gradients_enabled)
            throw std::invalid_argument(
                "the staged tiled walk refuses execution parameter "
                "gradients");
        // Adjoint reuse rebinds adjoint slabs onto primal storage between
        // layers; a walk whose rows advance one tile at a time cannot keep
        // that contract, so the walk requires the retained slabs.
        if (use_foundation_adjoint_reuse())
            throw std::invalid_argument(
                "the staged tiled walk refuses adjoint reuse; pin the MH-0 "
                "state policy to 'full-retention-v1'");
        if (!std::isfinite(volume) || !(volume > 0.0))
            throw std::invalid_argument(
                "the staged tiled walk requires a positive finite stress "
                "volume");
        // The plan's tile size is the evaluator's receiver limit -- the
        // size the route's request passes and the accounting runs -- so a
        // foreign tile_rows would describe a tiling nothing accounted.
        if (tile_rows
            != static_cast<std::int64_t>(
                single_layer_workspace_receiver_limit))
            throw std::invalid_argument(
                "the staged tiled walk requires tile_rows equal to the "
                "evaluator's single_layer_workspace_receiver_limit");
        // The plan's row tile is known before its workspace exists: the
        // walk's tile size is the evaluator's receiver limit (refused above
        // if it differs), so the row slabs are the smaller of it and the
        // graph's rows. Publishing it here makes the cursor's first
        // allocation the tile instead of the graph the carving would then
        // shrink. The compact stream's bound stays unpublished until the
        // carving has produced it (the stream build's empty window then
        // requests no per-edge storage at all), so the first allocation
        // never takes a graph-extent per-edge view either.
        if (foundation_pipeline_row_group_offsets.empty())
            throw std::logic_error(
                "the staged tiled walk requires a prepared row map");
        const std::size_t graph_rows = static_cast<std::size_t>(
            foundation_pipeline_row_group_offsets.back());
        const std::size_t slab_rows = std::min<std::size_t>(
            static_cast<std::size_t>(tile_rows), graph_rows);
        const std::size_t previous_row_capacity =
            foundation_pipeline_tile_row_capacity;
        const std::size_t previous_edge_capacity =
            foundation_pipeline_tile_edge_capacity;
        foundation_pipeline_tile_row_capacity = slab_rows;
        foundation_pipeline_tile_edge_capacity = 0;
        // A refusal before the carving publishes its own bounds leaves the
        // evaluator exactly as it was: the published tile is the walk's own
        // state until the carve has re-derived it.
        struct TileCapacityGuard {
            MACEKokkos& evaluator;
            std::size_t row_capacity;
            std::size_t edge_capacity;
            bool committed;
            ~TileCapacityGuard() {
                if (committed)
                    return;
                evaluator.foundation_pipeline_tile_row_capacity =
                    row_capacity;
                evaluator.foundation_pipeline_tile_edge_capacity =
                    edge_capacity;
                // The carve marker must not outlive the carve either: a
                // throw inside the stream build would leave it set, and a
                // later untiled full-window build would take the
                // tile-walk branch with the capacities just restored.
                evaluator.foundation_pipeline_tile_carving = false;
            }
        } capacity_guard{
            *this, previous_row_capacity, previous_edge_capacity, false};
        FoundationPipelineCursor<Precision> cursor(*this, xyz, radii, {});
        // The stream's count, scan and receiver-offset kernels are
        // whole-graph and run once: the empty window below produces them
        // (and allocates no per-edge storage), the carving reads them on
        // the host, and each tile's fill reuses them.
        cursor.begin_evaluation();
        foundation_pipeline_tile_carving = true;
        prepare_foundation_pipeline_active_stream(
            cursor.num_nodes_, cursor.xyz_, cursor.radii_,
            cursor.positions_geometry_, 0, 0);
        foundation_pipeline_tile_carving = false;
        cursor.expected_active_epoch_ = foundation_pipeline_active_epoch;
        validate_foundation_pipeline_active_stream(
            factorized_prepared_graph_generation, false);
        if (foundation_pipeline_graph_generation
                != factorized_prepared_graph_generation)
            throw std::logic_error(
                "Foundation pipeline row permutation is stale.");
        const std::vector<FoundationPipelineTile> tiles =
            foundation_pipeline_tiles(tile_rows);
        if (tiles.empty())
            throw std::invalid_argument(
                "the staged tiled walk requires a nonempty prepared graph");
        // The carving publishes the stream's bound: the largest tile's
        // edge count, which the per-edge views are allocated to and the
        // report names as workspace_edges. It is the stream's sole
        // publisher: nothing sizes a per-edge view before it.
        foundation_pipeline_tile_edge_capacity = 0;
        for (const FoundationPipelineTile& tile : tiles) {
            foundation_pipeline_tile_edge_capacity = std::max(
                foundation_pipeline_tile_edge_capacity,
                static_cast<std::size_t>(tile.edge_count));
        }
        shrink_foundation_pipeline_edge_stream(
            foundation_pipeline_tile_edge_capacity);
        // The row slabs are the tile too: every tile's rows are produced
        // and consumed inside its own pass, so the workspace holds one
        // tile's rows and the rendered bodies and GEMM transitions stride
        // them by the packet's row window. The node-indexed views
        // (offsets, density dots, inverse densities, row maps) stay at the
        // graph; the walk refuses adjoint reuse, so every adjoint keeps
        // its own slab.
        foundation_pipeline_tile_row_capacity = slab_rows;
        capacity_guard.committed = true;
        publish_tiled_foundation_pipeline_workspace(slab_rows, graph_rows);
        // The once-only prefix: both reduction outputs are zeroed here and
        // every tile's fold accumulates into them.
        begin_foundation_pipeline_tiled_folds();
        // The walk writes each tile's window into the evaluator's window
        // members (the packet build of every cursor step re-reads them,
        // and the finalize consumes the window); a failure must not leave
        // a window set for a later evaluation.
        struct TileWindowGuard {
            MACEKokkos& evaluator;
            ~TileWindowGuard() {
                evaluator.foundation_pipeline_tile_row_begin = 0;
                evaluator.foundation_pipeline_tile_row_count = -1;
                evaluator.foundation_pipeline_tile_edge_begin = 0;
                evaluator.foundation_pipeline_tile_edge_count = -1;
                evaluator.foundation_pipeline_tile_offsets_host.clear();
                evaluator.foundation_pipeline_tile_carving = false;
                evaluator.foundation_pipeline_tiled_walk_folds = false;
            }
        } window_guard{*this};
        const auto set_full_window = [this] {
            foundation_pipeline_tile_row_begin = 0;
            foundation_pipeline_tile_row_count = -1;
            foundation_pipeline_tile_edge_begin = 0;
            foundation_pipeline_tile_edge_count = -1;
            foundation_pipeline_tile_offsets_host.clear();
        };
        // One pass per tile: the tile's edge stream is produced for its own
        // rows, its ZBL runs on those edges, its five rendered stages and
        // four layer transitions run on its rows, and its forces and stress
        // fold into the once-zeroed buffers. The finalize after the last
        // tile keeps only the evaluation's once-only bookkeeping.
        const std::vector<std::string>& checkpoints = cursor.checkpoints();
        const Kokkos::View<const double*> no_field;
        bool zbl_consumed = false;
        if (num_interactions == 1) {
            for (const FoundationPipelineTile& tile : tiles) {
                enter_foundation_pipeline_tile(cursor, tile);
                run_foundation_pipeline_zbl_tile(tile);
                if (!zbl_consumed) {
                    cursor.position_ = 1;
                    cursor.finish_transition("zbl");
                    zbl_consumed = true;
                }
                for (std::size_t index = 2; index+1 < checkpoints.size();
                     ++index) {
                    // The implementation runs exactly the transition at the
                    // cursor's position and then advances past it, so each
                    // tile's launch of a transition re-pins the position
                    // that transition owns (the driver is the cursor's
                    // friend); the consumed flag mirrors what step()
                    // clears per entry.
                    cursor.position_ = index;
                    cursor.transition_consumed_ = false;
                    execute_foundation_pipeline_impl(
                        cursor.num_nodes_, no_field, &cursor);
                    // Every transition a tile issues is one launch of the
                    // tile's rows: five stages and four GEMM transitions.
                    // The finalize below adds its own once-only launch.
                    ++foundation_pipeline_launch_count;
                }
                fold_foundation_pipeline_tile(
                    tile.row_begin, tile.row_count, tile.edge_begin,
                    tile.edge_count, volume,
                    FoundationPipelineTiledFold::all);
            }
        } else {
            // Three passes over the tiles (shape A of the design note):
            // phase A runs ZBL and the first layer's forward stages and
            // leaves each tile's rows of the whole-graph h1; phase B
            // recomputes the tile's m0, runs the second layer forward and
            // reverse, and adds into the whole-graph h1_adj; phase C runs
            // the first layer's reverse from the complete h1_adj. Forces
            // and stress fold once per phase.
            // The three phase passes are the same ones the tiled
            // three-phase protocol runs between its entries, so the
            // one-call walk and the protocol cannot drift.
            for (const FoundationPipelineTile& tile : tiles)
                run_foundation_pipeline_prefix_tile(
                    cursor, tile, zbl_consumed, volume);
            run_foundation_pipeline_h1_boundary();
            for (const FoundationPipelineTile& tile : tiles)
                run_foundation_pipeline_middle_tile(cursor, tile, volume);
            run_foundation_pipeline_h1_adjoint_boundary();
            for (const FoundationPipelineTile& tile : tiles)
                run_foundation_pipeline_suffix_tile(cursor, tile, volume);
        }
        set_full_window();
        cursor.position_ = checkpoints.size()-1;
        cursor.transition_consumed_ = false;
        execute_foundation_pipeline_impl(
            cursor.num_nodes_, no_field, &cursor);
        if (!cursor.finished())
            throw std::logic_error(
                "the staged tiled walk stopped before finalization at "
                +cursor.position());
    }
}

template <typename Precision>
symmetrix::foundation_pipeline::FoundationPipelineReducedResult
MACEKokkos<Precision>::compute_tiled_foundation_pipeline_evaluation(
    const std::vector<double>& xyz, const std::vector<double>& radii,
    const std::int64_t tile_rows, const double volume)
{
    using symmetrix::foundation_pipeline::FoundationPipelineReducedResult;
    // Host staging is this entry's whole job: the empty vectors stay empty
    // views, so a positions-geometry graph keeps its zero-extent contract.
    Kokkos::View<double*> xyz_view;
    Kokkos::View<double*> radii_view;
    upload_vector(xyz_view, xyz);
    upload_vector(radii_view, radii);
    run_tiled_foundation_pipeline_evaluation(xyz_view, radii_view,
        tile_rows, volume);
    factorized_execution_space.fence("Foundation tiled walk results");
    const auto copy = [] (const auto& view) {
        const auto host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), view);
        return std::vector<double>(
            host.data(), host.data()+host.extent(0));
    };
    FoundationPipelineReducedResult result;
    result.node_energies = copy(node_energies);
    result.atom_forces = copy(atom_forces);
    result.stress = copy(stress_tensor);
    return result;
}

template <typename Precision>
template <typename Visitor>
void MACEKokkos<Precision>::visit_foundation_reuse_pairs(Visitor&& visit)
{
    // The per-route bound pairs realized over the member views. Both the
    // workspace allocator and the policy view preparation walk this one
    // table, so the allocator never materializes a slab the rebind would
    // replace, and every bound adjoint has a pair here to rebind onto.
    visit(foundation_pipeline_phi0_adj, foundation_pipeline_phi0,
        "foundation phi0 adj");
    visit(foundation_pipeline_a0_adj, foundation_pipeline_a0,
        "foundation a0 adj");
    if (num_interactions == 1) {
        visit(foundation_pipeline_m0_adj, foundation_pipeline_m0,
            "foundation m0 adj");
        return;
    }
    visit(foundation_pipeline_a1_adj, foundation_pipeline_a1,
        "foundation a1 adj");
    visit(foundation_pipeline_phi1_adj, foundation_pipeline_phi1,
        "foundation phi1 adj");
    visit(foundation_pipeline_h1_adj, foundation_pipeline_m0,
        "foundation h1 adj");
    visit(foundation_pipeline_m0_adj, foundation_pipeline_h1,
        "foundation m0 adj");
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_foundation_state_policy_views()
{
    const bool reuse = use_foundation_adjoint_reuse();
    visit_foundation_reuse_pairs(
        [this, reuse] (auto& adjoint, const auto& primal, const char* label) {
            if (reuse) {
                adjoint = primal;
                return;
            }
            if (primal.data() != nullptr && adjoint.data() == primal.data()) {
                using View = std::decay_t<decltype(adjoint)>;
                adjoint = View(
                    Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing),
                    primal.extent(0));
            }
        });
}

template <typename Precision>
void MACEKokkos<Precision>::validate_foundation_reuse_access(
    const std::string& stage, const std::string& access,
    const std::string& alias_class) const
{
    const auto table = symmetrix::foundation_pipeline::parse_stage_access(
        nlohmann::json::parse(access));
    const int slot = static_cast<int>(
        symmetrix::foundation_pipeline::foundation_stage_index(stage));
    const auto touches = [&table] (const char* field) {
        const auto found = table.find(field);
        return found != table.end() && found->second.kind != "unused";
    };
    for (const auto& binding : foundation_reuse_bindings(
             num_interactions == 1, has_field_coupling)) {
        const bool touches_adjoint = touches(binding.adjoint);
        const bool touches_primal = touches(binding.primal);
        const bool precedes = binding.after_slot
            ? slot <= binding.first_writer_slot
            : slot < binding.first_writer_slot;
        const bool follows = slot > binding.first_writer_slot;
        const bool same_slot = !binding.after_slot
            && slot == binding.first_writer_slot;
        const auto first_writer = [&] {
            return std::string(binding.after_slot ? "after slot " : "slot ")
                +std::to_string(binding.first_writer_slot)+" ("
                +binding.first_writer+")";
        };
        const auto refuse = [&] (const char* field, const auto& writer) {
            throw std::invalid_argument(
                "Foundation adjoint reuse access gate refuses stage '"+stage
                +"' field '"+field+"' for pair '"
                +binding.adjoint+"->"+binding.primal
                +"' whose first writer is "+writer+".");
        };
        if (touches_adjoint && precedes)
            refuse(binding.adjoint, first_writer());
        if (touches_primal && follows)
            refuse(binding.primal, first_writer());
        if (touches_primal && same_slot) {
            const auto aliases = [&table] (const char* field,
                                           const char* expected) {
                const auto found = table.find(field);
                return found != table.end()
                    && std::find(found->second.aliases.begin(),
                        found->second.aliases.end(), expected)
                        != found->second.aliases.end();
            };
            if (alias_class != "exact_or_disjoint"
                || !aliases(binding.primal, binding.adjoint)
                || !aliases(binding.adjoint, binding.primal))
                refuse(binding.primal, first_writer());
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::validate_foundation_reuse_access() const
{
    if (foundation_pipeline_bundle_manifest.empty())
        return;
    const auto manifest = nlohmann::json::parse(
        foundation_pipeline_bundle_manifest);
    for (const auto& [stage, record] : manifest.at("stages").items()) {
        validate_foundation_reuse_access(stage, record.at("access").dump(),
            record.at("launch").value("alias_class", "disjoint"));
    }
}

template <typename Precision>
bool MACEKokkos<Precision>::foundation_pipeline_requires_distributed_entries() const
{
    return direct_foundation_pipeline_enabled
        && num_interactions == 2 && !single_layer_readout && !has_field_coupling
        && execution_prepared_owned_receivers
            < static_cast<int>(execution_prepared_node_types.extent(0));
}

template <typename Precision>
void MACEKokkos<Precision>::refuse_single_cursor_on_two_layer_ghost_graph() const
{
    if (foundation_pipeline_requires_distributed_entries()
        && !foundation_distributed_begin_active)
        throw std::invalid_argument(
            "Two-layer staged execution with ghost features requires the "
            "distributed entries.");
}

template <typename Precision>
void MACEKokkos<Precision>::ensure_foundation_pipeline_workspace(
    const int num_nodes, const int num_edges)
{
    if (num_nodes < 0 || num_edges < 0)
        throw std::invalid_argument("Foundation pipeline graph extents are invalid.");
    if (!foundation_tile_v4_active)
        tile_v4_workspace_owned = false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    seed_foundation_pipeline_team_scratch_pool(factorized_execution_space);
#endif
    // The tiled walk's row slabs are the tile: a caller that asks
    // for the graph's node count (the cursor contract passes the prepared
    // graph's count) must not grow the slabs back past the tile. The walk
    // publishes the tile before its cursor exists, so its first allocation
    // is already the tile's; the views a tile cannot cover -- the compact
    // stream's offsets, the density rows, the row maps, and the two-layer
    // plan's whole-graph h1/h1_adj -- are sized by the graph below.
    const bool tiled_rows = foundation_pipeline_tile_row_capacity > 0;
    // The tiled walk's per-edge storage is the largest tile, whose bound
    // the carving publishes only after the whole-graph count and scan have
    // run over the existing node-indexed views. Until it is published a
    // tiled caller requests no per-edge storage at all: the cursor
    // constructor's graph-extent request would otherwise allocate every
    // per-edge view at the graph before the carving shrinks it.
    const bool tiled_edges_pending =
        tiled_rows && foundation_pipeline_tile_edge_capacity == 0;
    const int requested_edges = foundation_pipeline_tile_edge_capacity > 0
        ? static_cast<int>(std::min<std::size_t>(
            static_cast<std::size_t>(num_edges),
            foundation_pipeline_tile_edge_capacity))
        : tiled_edges_pending ? 0 : num_edges;
    const int requested_nodes = tiled_rows
        ? static_cast<int>(std::min<std::size_t>(
            static_cast<std::size_t>(num_nodes),
            foundation_pipeline_tile_row_capacity))
        : num_nodes;
    // The row-slab extent this call wants: the tile under a tiled plan,
    // and the grown workspace every other route asks for.
    const std::size_t row_nodes = tiled_rows
        ? static_cast<std::size_t>(requested_nodes)
        : std::max<std::size_t>(foundation_pipeline_workspace_capacity_nodes,
            static_cast<std::size_t>(requested_nodes));
    // The graph extent the node-indexed views keep. A tiled caller names
    // its prepared graph; every other route grows the whole workspace, so
    // its graph extent is the grown row extent.
    const std::size_t graph_nodes = tiled_rows
        ? static_cast<std::size_t>(num_nodes) : row_nodes;
    // h1 and h1_adj of a two-layer plan are whole-graph: the second
    // interaction reads h1 at the graph's source rows and accumulates
    // h1_adj there, so those two slabs keep the graph's extent while every
    // other row slab is the tile.
    const std::size_t h1_rows = num_interactions == 2
        ? std::max<std::size_t>(row_nodes, graph_nodes) : row_nodes;
    refuse_single_cursor_on_two_layer_ghost_graph();
    const std::size_t species_stride =
        static_cast<std::size_t>(std::max(num_active_types, 0))+1;
    const std::size_t feature_nodes = std::max(graph_nodes,
        static_cast<std::size_t>(std::max(execution_prepared_num_feature_nodes, 0)));
    const std::size_t h1_elements = checked_product({h1_rows,
        static_cast<std::size_t>(std::max(num_LM, 0)),
        static_cast<std::size_t>(foundation_stage_topology.channels)});
    if (foundation_pipeline_workspace_capacity_nodes >= row_nodes
        && foundation_pipeline_workspace_capacity_edges
            >= static_cast<std::size_t>(requested_edges)
        && foundation_pipeline_packed_edge_receivers.extent(0)
            >= static_cast<std::size_t>(requested_edges)
        && foundation_pipeline_h1.extent(0) >= h1_elements
        // A tiled plan keeps the row slabs inside its tile while the graph
        // views follow the graph: a rebuilt graph that still fits the tile
        // must still regrow the offsets, density rows and row maps here.
        && (!tiled_rows
            || (foundation_pipeline_receiver_offsets.extent(0) >= graph_nodes+1
                && foundation_pipeline_neighbor_offsets.extent(0)
                    >= graph_nodes*species_stride
                && foundation_pipeline_active_counts.extent(0)
                    >= graph_nodes*species_stride
                && foundation_pipeline_density_dot0.extent(0) >= graph_nodes
                && foundation_pipeline_density_dot1.extent(0) >= graph_nodes
                && foundation_pipeline_inverse_density0.extent(0) >= graph_nodes
                && foundation_pipeline_inverse_density1.extent(0) >= graph_nodes
                && foundation_pipeline_row_to_node.extent(0) >= graph_nodes
                && foundation_pipeline_node_to_row.extent(0) >= feature_nodes))) {
        prepare_foundation_state_policy_views();
        // A larger inverse row map is the one allocation that can grow on
        // this path, so the stored estimate is refreshed here as well.
        foundation_pipeline_workspace_bytes =
            tiled_rows
            ? foundation_pipeline_workspace_estimate_tiled(
                foundation_pipeline_row_group_offsets.empty()
                    ? 0
                    : foundation_pipeline_row_group_offsets.back())
            : foundation_pipeline_workspace_estimate(
                requested_nodes, requested_edges,
                execution_prepared_num_feature_nodes);
        return;
    }
    // The row slabs this branch sizes are the evidence the tiled plan's
    // first allocation is the tile: the high-water report key keeps the
    // largest row count any allocation has used since construction.
    foundation_pipeline_workspace_rows_high_water = std::max(
        foundation_pipeline_workspace_rows_high_water, row_nodes);
    const std::size_t edges = std::max<std::size_t>(
        foundation_pipeline_workspace_capacity_edges,
        static_cast<std::size_t>(requested_edges));
    // Recorded here and in the carving's shrink: every path that gives the
    // compact stream's views their extent updates the high water.
    foundation_pipeline_workspace_edges_high_water = std::max(
        foundation_pipeline_workspace_edges_high_water, edges);
    if (num_interactions == 2 && foundation_pipeline_phi_components_per_node == 0)
        throw std::logic_error("Foundation R1 topology has not been uploaded.");
    const std::size_t r0_phi = checked_product({row_nodes,
        static_cast<std::size_t>(foundation_stage_topology.edge_harmonics),
        static_cast<std::size_t>(num_active_types), static_cast<std::size_t>(foundation_stage_topology.r0_basis)});
    const std::size_t a0_slab = checked_product(
        {row_nodes, static_cast<std::size_t>(foundation_stage_topology.edge_harmonics),
         static_cast<std::size_t>(foundation_stage_topology.channels)});
    const std::size_t m0_slab = checked_product({row_nodes, static_cast<std::size_t>(num_LM), static_cast<std::size_t>(foundation_stage_topology.channels)});
    const std::size_t h1_slab = checked_product({h1_rows,
        static_cast<std::size_t>(std::max(num_LM, 0)),
        static_cast<std::size_t>(foundation_stage_topology.channels)});
    const std::size_t phi1_slab = checked_product({row_nodes,
        foundation_pipeline_phi_components_per_node, static_cast<std::size_t>(foundation_stage_topology.channels)});
    const std::size_t a1_slab = checked_product(
        {row_nodes, static_cast<std::size_t>(foundation_stage_topology.edge_harmonics),
         static_cast<std::size_t>(foundation_stage_topology.channels)});
    const std::size_t scalar_slab = checked_product({row_nodes, static_cast<std::size_t>(foundation_stage_topology.channels)});
    foundation_pipeline_phi0 = Kokkos::View<Precision*>("foundation phi0", r0_phi);
    foundation_pipeline_a0 = Kokkos::View<Precision*>("foundation a0", a0_slab);
    foundation_pipeline_m0 = Kokkos::View<Precision*>("foundation m0", m0_slab);
    foundation_pipeline_h1 = Kokkos::View<Precision*>("foundation h1", h1_slab);
    foundation_pipeline_phi1 = Kokkos::View<Precision*>("foundation phi1", phi1_slab);
    // The R1/A1/M1 leg exists only for two interactions. A one-interaction
    // order reaches none of a1, a1_adj, m1 and m1_adj, so those views stay
    // declared and empty and their storage leaves the workspace.
    if (num_interactions == 2) {
        foundation_pipeline_a1 = Kokkos::View<Precision*>("foundation a1", a1_slab);
        foundation_pipeline_m1 = Kokkos::View<Precision*>("foundation m1", scalar_slab);
    }
    // Bound adjoints come from the same per-route pair table the rebind
    // walks. Under reuse their separate slabs are never materialized at
    // all: default-initializing them would zero-fill and touch the whole
    // retained layout, so the first preparation would transiently hold it
    // and peak memory would lose the reuse saving. The views stay empty
    // until prepare_foundation_state_policy_views parks them on their
    // primals at the end of this function. Retention allocates exactly the
    // slabs it always did, one per bound adjoint at the primal's extent.
    const bool reuse = use_foundation_adjoint_reuse();
    // The two-layer pair table binds h1_adj to m0 and m0_adj to h1 (the
    // alias partners under reuse). Under retention a tiled plan splits those
    // primals -- h1 whole-graph, m0 the tile -- so the pair pass must not
    // materialize either crossed slab: the explicit branch below is their
    // sole allocator, and no graph-extent adjoint is ever allocated on the
    // first tiled allocation.
    visit_foundation_reuse_pairs(
        [this, reuse] (auto& adjoint, const auto& primal, const char* label) {
            if (reuse) {
                adjoint = Kokkos::View<Precision*>();
                return;
            }
            if (num_interactions == 2
                && (&adjoint == &foundation_pipeline_h1_adj
                    || &adjoint == &foundation_pipeline_m0_adj))
                return;
            // Kokkos 5.2 rejects a `const char*` label: its label-first
            // constructor requires a type convertible to std::string that
            // is not a pointer.
            adjoint = Kokkos::View<Precision*>(std::string(label), primal.extent(0));
        });
    if (num_interactions == 1) {
        // Single-layer binds only phi0_adj/a0_adj/m0_adj. h1_adj stays
        // distinct there -- the fused readout reads h1 and overwrites
        // h1_adj in one launch -- so it keeps its own slab under every
        // policy, exactly as the retained layout always did; phi1_adj
        // stays an allocated-but-unused legacy slab (its extent is zero
        // for the single-layer topology), and a1_adj joins the other
        // unread R1/A1/M1 views as declared and empty.
        foundation_pipeline_h1_adj = Kokkos::View<Precision*>(
            "foundation h1 adj", m0_slab);
        foundation_pipeline_phi1_adj = Kokkos::View<Precision*>(
            "foundation phi1 adj", phi1_slab);
    } else if (!reuse) {
        // The two-layer pair table binds h1_adj to m0's slot and m0_adj to
        // h1's -- the alias partners under adjoint reuse. Under retention
        // each adjoint holds its own primal's extent, and a tiled plan
        // splits the two primals (h1 whole-graph, m0 the tile), so the
        // pair pass's crossed extents are re-derived here exactly as the
        // walk's realloc block does.
        foundation_pipeline_h1_adj = Kokkos::View<Precision*>(
            "foundation h1 adj", h1_slab);
        foundation_pipeline_m0_adj = Kokkos::View<Precision*>(
            "foundation m0 adj", m0_slab);
    }
    if (num_interactions == 2)
        foundation_pipeline_m1_adj = Kokkos::View<Precision*>("foundation m1 adj", scalar_slab);
    foundation_pipeline_m0_scalar_adj = Kokkos::View<Precision*>(
        "foundation m0 scalar adj", scalar_slab);
    if (h1_affine_pre_linear_up()) {
        foundation_pipeline_h1_pre_linear_up = Kokkos::View<Precision*>(
            "foundation h1 pre linear up", m0_slab);
        foundation_pipeline_h1_pre_adj = Kokkos::View<Precision*>(
            "foundation h1 pre adj", m0_slab);
    }
    if (has_field_coupling) {
        foundation_pipeline_h1_pre_field = Kokkos::View<Precision*>(
            "foundation h1 pre field", m0_slab);
        foundation_pipeline_h1_pre_product_adj = Kokkos::View<Precision*>(
            "foundation h1 pre product adj", m0_slab);
        // One forward Z_p and one reverse angular-mix temp per compiled path.
        // Every path owns the widest slab (2*L_max+1 components) so the buffer
        // size does not depend on the path order; a path's logical rows are
        // num_nodes*(2*l_in+1) contiguous rows inside its region.
        const std::size_t field_paths =
            static_cast<std::size_t>(std::max(num_field_paths, 0));
        const std::size_t field_path_stride = checked_product({row_nodes,
            static_cast<std::size_t>(2*L_max+1),
            static_cast<std::size_t>(foundation_stage_topology.channels)});
        foundation_pipeline_field_z = Kokkos::View<Precision*>(
            "foundation field z",
            checked_product({field_paths, field_path_stride}));
        foundation_pipeline_field_adj_z = Kokkos::View<Precision*>(
            "foundation field adj z",
            checked_product({field_paths, field_path_stride}));
        foundation_pipeline_field_adjoint_partial = Kokkos::View<double*>(
            "foundation field adjoint partial",
            checked_product({field_paths, 3u}));
    }
    foundation_pipeline_density_dot0 = Kokkos::View<Precision*>(
        "foundation density dot0", graph_nodes);
    foundation_pipeline_density_dot1 = Kokkos::View<Precision*>(
        "foundation density dot1", graph_nodes);
    foundation_pipeline_inverse_density0 = Kokkos::View<Precision*>(
        "foundation inverse density0", graph_nodes);
    foundation_pipeline_inverse_density1 = Kokkos::View<Precision*>(
        "foundation inverse density1", graph_nodes);
    if (num_active_types <= 0)
        throw std::logic_error(
            "Foundation active species have not been prepared.");
    foundation_pipeline_receiver_offsets = Kokkos::View<int*>(
        "foundation receiver offsets", graph_nodes+1);
    foundation_pipeline_neighbor_offsets = Kokkos::View<int*>(
        "foundation neighbor offsets", graph_nodes*species_stride);
    // Growing the workspace reallocates both offset mirrors; a later build
    // must rebuild them instead of reusing the previous generation's
    // (zeroed) allocation.
    foundation_pipeline_stream_offsets_generation = 0;
    foundation_pipeline_graph_offsets_host.clear();
    foundation_pipeline_active_neigh_indices = Kokkos::View<int*>(
        "foundation active neigh indices", edges);
    foundation_pipeline_source_rows = Kokkos::View<int*>(
        "foundation source rows", edges);
    // The source-row index is allocated only when a deterministic reverse
    // variant is loaded: the ordered finalize and the deterministic
    // r1_reverse body both read it, so a session without the selection
    // keeps both views empty and its estimate unchanged.
    if (foundation_pipeline_deterministic_variant_loaded()) {
        foundation_pipeline_source_row_offsets = Kokkos::View<int*>(
            "foundation source row offsets", graph_nodes+1);
        foundation_pipeline_source_row_edges = Kokkos::View<int*>(
            "foundation source row edges", edges);
    }
    foundation_pipeline_packed_edge_receivers = Kokkos::View<int*>(
        "foundation packed edge receivers", edges);
    foundation_pipeline_pair_types = Kokkos::View<int*>(
        "foundation pair types", edges);
    foundation_pipeline_original_edges = Kokkos::View<int*>(
        "foundation original edges", edges);
    foundation_pipeline_geometry = Kokkos::View<Precision*>(
        "foundation geometry", 4*edges);
    foundation_pipeline_r0_spline_intervals = Kokkos::View<int*>(
        "foundation R0 spline intervals", edges);
    foundation_pipeline_r0_spline_coordinates = Kokkos::View<Precision*>(
        "foundation R0 spline coordinates", edges);
    foundation_pipeline_r1_spline_intervals = Kokkos::View<int*>(
        "foundation R1 spline intervals", edges);
    foundation_pipeline_r1_spline_coordinates = Kokkos::View<Precision*>(
        "foundation R1 spline coordinates", edges);
    foundation_pipeline_directed_forces = Kokkos::View<Precision*>(
        "foundation directed forces", 3*edges);
    foundation_pipeline_active_counts = Kokkos::View<int*>(
        "foundation active counts", graph_nodes*species_stride);
    foundation_pipeline_active_stream_valid = false;
    bool restore_row_maps = false;
    if (foundation_pipeline_row_to_node.extent(0) < graph_nodes) {
        foundation_pipeline_row_to_node = Kokkos::View<int*>(
            "foundation row to node", graph_nodes);
        restore_row_maps = true;
    }
    // The inverse map is indexed by feature node; the direct map and every
    // slab stay receiver-owned.
    if (foundation_pipeline_node_to_row.extent(0) < feature_nodes) {
        foundation_pipeline_node_to_row = Kokkos::View<int*>(
            "foundation node to row", feature_nodes);
        restore_row_maps = true;
    }
    foundation_pipeline_workspace_capacity_nodes = row_nodes;
    foundation_pipeline_workspace_capacity_edges = edges;
    if (restore_row_maps) {
        // The rebuild re-derives the row map of the same graph: the tile
        // bounds a tiled caller published name that graph's rows, so they
        // survive this call and keep the allocation at the tile.
        const std::size_t tile_row_capacity =
            foundation_pipeline_tile_row_capacity;
        const std::size_t tile_edge_capacity =
            foundation_pipeline_tile_edge_capacity;
        prepare_foundation_pipeline_graph_state();
        foundation_pipeline_tile_row_capacity = tile_row_capacity;
        foundation_pipeline_tile_edge_capacity = tile_edge_capacity;
    }
    if (tiled_rows) {
        // The first allocation is the tile's: every row slab must have the
        // extent this branch sized it at, so a crossed pair (the two-layer
        // table binds h1_adj to m0 and m0_adj to h1) or a stale slab cannot
        // come back silently.
        const auto require = [this] (
            const char* view, const auto& slab, const std::size_t expected) {
            if (slab.extent(0) != expected)
                throw std::logic_error(
                    "Foundation tiled workspace slab '"+std::string(view)
                    +"' has extent "+std::to_string(slab.extent(0))
                    +" but the tile sizes it at "+std::to_string(expected));
        };
        require("phi0", foundation_pipeline_phi0, r0_phi);
        require("a0", foundation_pipeline_a0, a0_slab);
        require("m0", foundation_pipeline_m0, m0_slab);
        require("h1", foundation_pipeline_h1, h1_slab);
        require("phi1", foundation_pipeline_phi1, phi1_slab);
        require("h1_adj", foundation_pipeline_h1_adj,
            num_interactions == 2 ? h1_slab : m0_slab);
        require("phi1_adj", foundation_pipeline_phi1_adj, phi1_slab);
        require("m0_scalar_adj", foundation_pipeline_m0_scalar_adj, scalar_slab);
        if (!reuse) {
            require("phi0_adj", foundation_pipeline_phi0_adj, r0_phi);
            require("a0_adj", foundation_pipeline_a0_adj, a0_slab);
            require("m0_adj", foundation_pipeline_m0_adj, m0_slab);
        }
        if (num_interactions == 2) {
            require("a1", foundation_pipeline_a1, a1_slab);
            require("m1", foundation_pipeline_m1, scalar_slab);
            if (!reuse) {
                require("a1_adj", foundation_pipeline_a1_adj, a1_slab);
                require("m1_adj", foundation_pipeline_m1_adj, scalar_slab);
            }
        }
    }
    prepare_foundation_state_policy_views();
    foundation_pipeline_workspace_bytes = tiled_rows
        ? foundation_pipeline_workspace_estimate_tiled(
            foundation_pipeline_row_group_offsets.empty()
                ? 0
                : foundation_pipeline_row_group_offsets.back())
        : foundation_pipeline_workspace_estimate(
            static_cast<int>(row_nodes), edges,
            execution_prepared_num_feature_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::shrink_foundation_pipeline_edge_stream(
    const std::size_t capacity)
{
    // The row slabs and node-indexed offsets are untouched (L3 sizes those
    // by the tile); only the compact stream's per-edge views move to the
    // tile capacity the carving published, which is recorded as the
    // per-edge high water beside the allocation branch's.
    foundation_pipeline_workspace_edges_high_water = std::max(
        foundation_pipeline_workspace_edges_high_water, capacity);
    foundation_pipeline_active_neigh_indices = Kokkos::View<int*>(
        "foundation active neigh indices", capacity);
    foundation_pipeline_source_rows = Kokkos::View<int*>(
        "foundation source rows", capacity);
    foundation_pipeline_packed_edge_receivers = Kokkos::View<int*>(
        "foundation packed edge receivers", capacity);
    foundation_pipeline_pair_types = Kokkos::View<int*>(
        "foundation pair types", capacity);
    foundation_pipeline_original_edges = Kokkos::View<int*>(
        "foundation original edges", capacity);
    foundation_pipeline_geometry = Kokkos::View<Precision*>(
        "foundation geometry", 4*capacity);
    foundation_pipeline_r0_spline_intervals = Kokkos::View<int*>(
        "foundation R0 spline intervals", capacity);
    foundation_pipeline_r0_spline_coordinates = Kokkos::View<Precision*>(
        "foundation R0 spline coordinates", capacity);
    foundation_pipeline_r1_spline_intervals = Kokkos::View<int*>(
        "foundation R1 spline intervals", capacity);
    foundation_pipeline_r1_spline_coordinates = Kokkos::View<Precision*>(
        "foundation R1 spline coordinates", capacity);
    foundation_pipeline_directed_forces = Kokkos::View<Precision*>(
        "foundation directed forces", 3*capacity);
    if (foundation_pipeline_deterministic_variant_loaded())
        foundation_pipeline_source_row_edges = Kokkos::View<int*>(
            "foundation source row edges", capacity);
    if (alchemical_weights_active()) {
        foundation_pipeline_edge_weights = capacity > 0
            ? Kokkos::View<double*>("foundation edge weights", capacity)
            : Kokkos::View<double*>();
    } else {
        foundation_pipeline_edge_weights = {};
        foundation_pipeline_node_weights = {};
    }
    foundation_pipeline_workspace_capacity_edges = capacity;
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_workspace_bytes =
        foundation_pipeline_tiled_plan_active
        ? foundation_pipeline_workspace_estimate_tiled(
            foundation_pipeline_row_group_offsets.empty()
                ? 0
                : foundation_pipeline_row_group_offsets.back())
        : foundation_pipeline_workspace_estimate(
            static_cast<int>(foundation_pipeline_workspace_capacity_nodes),
            capacity, execution_prepared_num_feature_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::validate_foundation_pipeline_active_stream(
    const std::uint64_t graph_generation, const bool require_completed) const
{
    if (!foundation_pipeline_active_stream_valid)
        throw std::invalid_argument(
            "Foundation pipeline compact edge stream has not been built.");
    if (graph_generation != 0
        && graph_generation != foundation_pipeline_active_stream_generation)
        throw std::invalid_argument(
            "Foundation pipeline compact edge stream is stale for the "
            "requested graph token.");
    if (require_completed
        && foundation_pipeline_active_completed_epoch
            != foundation_pipeline_active_epoch)
        throw std::invalid_argument(
            "Foundation pipeline compact edge stream predates the "
            "requested completed evaluation.");
}

template <typename Precision>
bool MACEKokkos<Precision>::prepared_positions_are_finite(
    const std::span<const double> positions) const
{
    // Defined in this unit because the build exempts it from
    // `-ffast-math`, whose `-ffinite-math-only` half folds value-based
    // finiteness tests in the factorized-lifecycle unit to constants.
    return std::all_of(
        positions.begin(), positions.end(),
        [] (const double value) { return std::isfinite(value); });
}

template <typename Precision>
int MACEKokkos<Precision>::count_non_finite_prepared_positions(
    const Kokkos::View<const double*> positions,
    const int position_count) const
{
    if (position_count <= 0)
        return 0;
    int non_finite_positions = 0;
    Kokkos::parallel_reduce(
        "MACEKokkos::prepared_positions_finiteness",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, position_count),
        KOKKOS_LAMBDA (const int index, int& count) {
            if (!Kokkos::isfinite(positions(index)))
                count += 1;
        }, non_finite_positions);
    return non_finite_positions;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_foundation_pipeline_active_stream(
    const int num_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const bool positions_geometry,
    const std::int64_t row_begin,
    const std::int64_t row_count)
{
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        (void)num_nodes;
        (void)xyz;
        (void)r;
        (void)positions_geometry;
        (void)row_begin;
        (void)row_count;
        throw std::logic_error(
            "Foundation pipeline active stream requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
#if !defined(KOKKOS_ENABLE_CUDA)
        // Host builds prepare the same active stream through the OpenMP
        // execution space; the body below is backend-neutral Kokkos.
#endif
        if (foundation_pipeline_stream_failure_injected)
            throw std::invalid_argument(
                "Foundation pipeline active stream failure injected for "
                "testing.");
        if (num_nodes < 0)
            throw std::invalid_argument("Foundation pipeline node count is negative.");
        if (foundation_pipeline_graph_generation
                != factorized_prepared_graph_generation
            || factorized_prepared_graph_generation == 0)
            throw std::logic_error("Foundation pipeline row permutation is stale.");
        if (row_begin < 0 || row_count < -1
            || (row_count >= 0 && row_count > num_nodes-row_begin))
            throw std::invalid_argument(
                "Foundation pipeline stream window is outside the graph.");
        const int active_count = num_active_types;
        if (active_count <= 0)
            throw std::logic_error("Foundation active species are not prepared.");
        const int num_edges =
            static_cast<int>(execution_prepared_neigh_indices.extent(0));
        const int window_begin = static_cast<int>(row_begin);
        const int window_count = row_count < 0
            ? num_nodes-window_begin : static_cast<int>(row_count);
        const bool windowed = window_count != num_nodes;
        // A full-window build that no tiled walk is driving is the untiled
        // route: its stream is graph-sized again, so a capacity a previous
        // tiled walk published must not bound it.
        if (!windowed && !foundation_pipeline_tiled_walk_folds
            && !foundation_pipeline_tile_carving) {
            foundation_pipeline_tile_edge_capacity = 0;
            foundation_pipeline_tile_row_capacity = 0;
        }
        // The fill's cursor base is the slab edge origin (ABI 8), the same
        // discriminator the launch packets publish: the tiled walk's fills
        // rebase their cursors by the tile's first edge so the per-edge
        // stream is tile-local, and every other route — the untiled route
        // and a declared window over the graph's own stream — keeps global
        // positions (the stage bodies localize by the same origin, so a
        // declared window must not rebase the whole-graph fill).
        const bool tile_slabs = foundation_pipeline_tile_row_count > 0
            && foundation_pipeline_tile_row_capacity > 0;
        const int window_edge_base = tile_slabs
            ? static_cast<int>(foundation_pipeline_tile_edge_begin) : 0;
        // The tiled walk's workspace is the tile, not the graph: the
        // carving publishes the largest tile's edge count before the first
        // fill, and the empty call the carving needs allocates no per-edge
        // storage at all. Every other route keeps the whole-graph capacity.
        const bool tile_walk = foundation_pipeline_tile_carving
            || foundation_pipeline_tile_edge_capacity > 0;
        const int edge_capacity = tile_walk
            ? (window_count == 0
                ? 0
                : static_cast<int>(foundation_pipeline_tile_edge_capacity))
            : num_edges;
        ensure_foundation_pipeline_workspace(
            num_nodes, std::max(0, edge_capacity));
        const int window_edges =
            foundation_pipeline_tile_edge_count >= 0
                ? static_cast<int>(foundation_pipeline_tile_edge_count)
                : static_cast<int>(foundation_pipeline_active_compact_edges);
        // Only a tiled walk's per-tile fills reuse the offsets produced by the
        // carving at the start of this evaluation; every untiled evaluation
        // and every carving pass must re-classify active edges (`r < r_cut`)
        // for the current geometry even when the candidate topology is reused.
        const bool reuse_offsets = foundation_pipeline_tiled_walk_folds
            && window_count > 0
            && foundation_pipeline_stream_offsets_generation
                == factorized_prepared_graph_generation;
        // Alchemical weights join the compact stream only while active; the
        // setter publishes both arrays together, so a mismatch here is a
        // stale coefficient set and must not read as the unweighted model.
        const bool weighted = alchemical_weights_active();
        if (weighted) {
            if (alchemical_node_weights.extent(0)
                    != static_cast<std::size_t>(num_nodes)
                || alchemical_edge_weights.extent(0)
                    != static_cast<std::size_t>(num_edges))
                throw std::invalid_argument(
                    "Alchemical coefficient extents must match the prepared "
                    "nodes and edges.");
            const std::size_t weight_edge_capacity =
                static_cast<std::size_t>(std::max(0, edge_capacity));
            if (foundation_pipeline_edge_weights.extent(0)
                    != weight_edge_capacity)
                foundation_pipeline_edge_weights = weight_edge_capacity > 0
                    ? Kokkos::View<double*>(
                        "foundation edge weights", weight_edge_capacity)
                    : Kokkos::View<double*>();
            if (foundation_pipeline_node_weights.extent(0)
                    != static_cast<std::size_t>(num_nodes))
                foundation_pipeline_node_weights = Kokkos::View<double*>(
                    "foundation node weights",
                    static_cast<std::size_t>(num_nodes));
        } else {
            if (foundation_pipeline_edge_weights.extent(0) != 0)
                foundation_pipeline_edge_weights = {};
            if (foundation_pipeline_node_weights.extent(0) != 0)
                foundation_pipeline_node_weights = {};
        }
        const auto execution_space = factorized_execution_space;
        const bool positions_mode = positions_geometry;
        if (!positions_geometry
            && (xyz.extent(0) < 3*static_cast<std::size_t>(num_edges)
                || r.extent(0) < static_cast<std::size_t>(num_edges)))
            throw std::invalid_argument(
                "Foundation pipeline explicit geometry does not match the "
                "candidate graph.");

        const auto row_to_node = foundation_pipeline_row_to_node;
        const auto node_to_row = foundation_pipeline_node_to_row;
        const auto node_types = execution_prepared_node_types;
        const auto first_neigh = streamed_first_neigh;
        const auto neigh_count = execution_prepared_num_neigh;
        const auto neigh_indices = execution_prepared_neigh_indices;
        const auto neigh_types = execution_prepared_neigh_types;
        const auto active_map = type_to_active;
        const auto reference_xyz = execution_prepared_reference_xyz;
        const auto reference_positions = execution_prepared_reference_positions;
        const auto edge_shifts = execution_prepared_edge_shifts;
        const auto displacements = execution_prepared_displacements;
        const auto cell = execution_prepared_cell;
        const auto invalid = execution_prepared_geometry_invalid;
        const bool fractional_geometry = factorized_prepared_geometry_fractional;
        const bool shift_geometry = factorized_prepared_geometry_uses_shifts;
        const bool segmented_geometry = factorized_prepared_geometry_segmented;
        const auto batch_positions = execution_prepared_positions;
        const auto batch_shifts = execution_prepared_batch_edge_shifts;
        const auto batch_offsets = execution_prepared_batch_edge_offsets;
        const auto batch_cells = execution_prepared_batch_cells;
        const std::size_t batch_graph_count =
            segmented_geometry && batch_offsets.extent(0) >= 2
                ? batch_offsets.extent(0)-1 : 0;
        if (positions_mode && segmented_geometry
            && (batch_graph_count == 0
                || batch_positions.extent(0)
                    < 3*static_cast<std::size_t>(num_nodes)
                || batch_shifts.extent(0)
                    < 3*static_cast<std::size_t>(num_edges)
                || batch_cells.extent(0) != 9*batch_graph_count))
            throw std::invalid_argument(
                "Foundation pipeline segmented geometry state is inconsistent.");
        const double cutoff = r_cut;
        const double spline_min = compact_radial_model->spline_min();
        const double r0_spline_h = compact_radial_model->spline_h("R0");
        const int r0_spline_interval_count =
            compact_radial_model->num_spline_points("R0")-1;
        const double r1_spline_h = compact_radial_model->spline_h("R1");
        const int r1_spline_interval_count =
            compact_radial_model->num_spline_points("R1")-1;

        const auto counts = foundation_pipeline_active_counts;
        const auto receiver_offsets = foundation_pipeline_receiver_offsets;
        const auto neighbor_offsets = foundation_pipeline_neighbor_offsets;
        const auto compact_indices = foundation_pipeline_active_neigh_indices;
        const auto compact_rows = foundation_pipeline_source_rows;
        const auto packed_receivers = foundation_pipeline_packed_edge_receivers;
        const auto compact_pairs = foundation_pipeline_pair_types;
        const auto compact_originals = foundation_pipeline_original_edges;
        const auto geometry = foundation_pipeline_geometry;
        const auto r0_intervals = foundation_pipeline_r0_spline_intervals;
        const auto r0_coordinates = foundation_pipeline_r0_spline_coordinates;
        const auto r1_intervals = foundation_pipeline_r1_spline_intervals;
        const auto r1_coordinates = foundation_pipeline_r1_spline_coordinates;
        const auto compact_edge_weights = foundation_pipeline_edge_weights;
        const auto alchemical_edges = alchemical_edge_weights;
        const bool gather_edge_weights = weighted;

        const auto publish_epoch = [&] {
            foundation_pipeline_active_stream_builds += 1;
            foundation_pipeline_active_epoch = static_cast<std::uint64_t>(
                foundation_pipeline_active_stream_builds);
            foundation_pipeline_active_stream_generation =
                factorized_prepared_graph_generation;
            foundation_pipeline_active_stream_valid = true;
        };
        if (num_nodes == 0) {
            Kokkos::deep_copy(execution_space, receiver_offsets, 0);
            Kokkos::deep_copy(
                execution_space, foundation_pipeline_source_row_offsets, 0);
            foundation_pipeline_stream_offsets_epoch += 1;
            publish_epoch();
            return;
        }

        // 1. Count admitted edges per (pipeline row, source active species).
        // Strict foundation cutoff classification runs in double on the same
        // geometry the prepared-position entry uses: fractional/reference
        // edge displacement plus wrapped per-atom displacements. The
        // explicit xyz/r entry supplies caller double displacement and
        // radius directly as transient producer input. One cooperative team
        // per receiver row walks candidates lane-strided and tallies each
        // admitted candidate with an exact integer atomic add into its
        // (row, species) counter, preserving the flattened (row, species)
        // layout and its terminal sentinel slot; the tally never depends on
        // thread scheduling, so the team carries no scratch, barrier, or
        // reduction. Each geometry path is the direct three-component
        // unroll of the component x lattice loops it replaces with the same
        // left-to-right double additions in the same order (adding zero is
        // exact, so the loop's zero-initialized accumulators match), making
        // the classification bit-identical to the loop form.
        using execution_space_type =
            std::remove_cv_t<decltype(execution_space)>;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
        using active_team_policy = Kokkos::TeamPolicy<execution_space_type>;
        using active_member_type = typename active_team_policy::member_type;
        using active_scratch_space =
            typename execution_space_type::scratch_memory_space;
        const int active_team_size = 1;
        auto count_policy = active_team_policy(
            execution_space, num_nodes, active_team_size);
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        FoundationActiveEdgeParams<Precision> edge_params{};
        edge_params.row_to_node = row_to_node.data();
        edge_params.node_to_row = node_to_row.data();
        edge_params.node_types = node_types.data();
        edge_params.first_neigh = first_neigh.data();
        edge_params.neigh_count = neigh_count.data();
        edge_params.neigh_indices = neigh_indices.data();
        edge_params.neigh_types = neigh_types.data();
        edge_params.type_to_active = active_map.data();
        edge_params.reference_xyz = reference_xyz.data();
        edge_params.reference_positions = reference_positions.data();
        edge_params.edge_shifts = edge_shifts.data();
        edge_params.displacements = displacements.data();
        edge_params.cell = cell.data();
        edge_params.batch_positions = batch_positions.data();
        edge_params.batch_shifts = batch_shifts.data();
        edge_params.batch_offsets = batch_offsets.data();
        edge_params.batch_cells = batch_cells.data();
        edge_params.explicit_xyz = xyz.data();
        edge_params.explicit_r = r.data();
        edge_params.invalid =
            invalid.extent(0) > 0 ? invalid.data() : nullptr;
        edge_params.batch_graph_count = batch_graph_count;
        edge_params.positions_mode = positions_mode;
        edge_params.segmented_geometry = segmented_geometry;
        edge_params.shift_geometry = shift_geometry;
        edge_params.fractional_geometry = fractional_geometry;
        edge_params.cutoff = cutoff;
        edge_params.cutoff_squared =
            foundation_cutoff_admission_threshold(cutoff);
        edge_params.spline_min = spline_min;
        edge_params.r0_spline_h = r0_spline_h;
        edge_params.r1_spline_h = r1_spline_h;
        edge_params.r0_inv_h = 1.0 / r0_spline_h;
        edge_params.r1_inv_h = 1.0 / r1_spline_h;
        edge_params.r0_spline_interval_count = r0_spline_interval_count;
        edge_params.r1_spline_interval_count = r1_spline_interval_count;
        edge_params.active_count = active_count;
        edge_params.num_nodes = num_nodes;
        edge_params.counts = counts.data();
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<execution_space_type, Kokkos::HIP>
                && std::is_same_v<Precision, float>) {
            const auto& hip_prop = execution_space.hip_device_prop();
            const auto hip_caps =
                symmetrix::execution::hip_target_capabilities(
                    normalize_hip_agent_target(hip_prop.gcnArchName).base_isa,
                    hip_prop.warpSize);
            const bool wave64_f32_edge_eligible =
                positions_mode && !segmented_geometry && !shift_geometry
                && !weighted
                && hip_caps.prefer_wave64_f32_edges;
            if (wave64_f32_edge_eligible) {
                const auto stream = execution_space.hip_stream();
                const std::size_t ref_count = reference_xyz.extent(0);
                if (foundation_pipeline_reference_xyz_f32_generation
                        != factorized_prepared_graph_generation
                    || foundation_pipeline_reference_xyz_f32.extent(0)
                        != ref_count) {
                    if (foundation_pipeline_reference_xyz_f32.extent(0)
                            != ref_count)
                        Kokkos::realloc(
                            foundation_pipeline_reference_xyz_f32, ref_count);
                    if (ref_count > 0) {
                        const unsigned cvt_blocks = static_cast<unsigned>(
                            (ref_count + 255u) / 256u);
                        foundation_convert_f64_to_f32_kernel<<<
                            cvt_blocks, 256u, 0, stream>>>(
                            reference_xyz.data(),
                            foundation_pipeline_reference_xyz_f32.data(),
                            ref_count);
                    }
                    foundation_pipeline_reference_xyz_f32_generation =
                        factorized_prepared_graph_generation;
                }
                const std::size_t disp_count = displacements.extent(0);
                const bool need_disp_update = !reuse_offsets
                    || foundation_pipeline_displacements_f32.extent(0)
                        != disp_count;
                if (need_disp_update) {
                    if (foundation_pipeline_displacements_f32.extent(0)
                            != disp_count)
                        Kokkos::realloc(
                            foundation_pipeline_displacements_f32, disp_count);
                    if (disp_count > 0) {
                        const unsigned cvt_blocks = static_cast<unsigned>(
                            (disp_count + 255u) / 256u);
                        foundation_convert_f64_to_f32_kernel<<<
                            cvt_blocks, 256u, 0, stream>>>(
                            displacements.data(),
                            foundation_pipeline_displacements_f32.data(),
                            disp_count);
                    }
                }
                if (fractional_geometry) {
                    const std::size_t cell_count = cell.extent(0);
                    const bool need_cell_update = !reuse_offsets
                        || foundation_pipeline_cell_f32.extent(0) != cell_count;
                    if (need_cell_update) {
                        if (foundation_pipeline_cell_f32.extent(0) != cell_count)
                            Kokkos::realloc(
                                foundation_pipeline_cell_f32, cell_count);
                        if (cell_count > 0)
                            foundation_convert_f64_to_f32_kernel<<<
                                1u, 256u, 0, stream>>>(
                                cell.data(),
                                foundation_pipeline_cell_f32.data(),
                                cell_count);
                    }
                    edge_params.cell_f32 = foundation_pipeline_cell_f32.data();
                }
                edge_params.use_f32_edge_path = true;
                edge_params.reference_xyz_f32 =
                    foundation_pipeline_reference_xyz_f32.data();
                edge_params.displacements_f32 =
                    foundation_pipeline_displacements_f32.data();
                edge_params.cutoff_f32 = static_cast<float>(cutoff);
                edge_params.cutoff_squared_f32 =
                    foundation_cutoff_admission_threshold_f32(
                        edge_params.cutoff_f32);
                edge_params.spline_min_f32 = static_cast<float>(spline_min);
                edge_params.r0_spline_h_f32 = static_cast<float>(r0_spline_h);
                edge_params.r1_spline_h_f32 = static_cast<float>(r1_spline_h);
                edge_params.r0_inv_h_f32 =
                    static_cast<float>(1.0 / r0_spline_h);
                edge_params.r1_inv_h_f32 =
                    static_cast<float>(1.0 / r1_spline_h);
            }
        }
#endif
#endif
        // The count, scan and receiver-offset kernels are whole-graph and
        // run once: the tiled walk's empty first call produces them, the
        // carving reads them on the host, and every later tile's fill
        // reuses them.
        if (!reuse_offsets) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        dispatch_foundation_pipeline_active_count(execution_space, edge_params);
#else
        // The counters are exact integers: the used prefix is zeroed on the
        // execution stream, then every admitted candidate adds one to its
        // own slot. The sentinel slot of each row's stride is never
        // incremented and rows without admitted candidates stay zero.
        Kokkos::deep_copy(
            execution_space,
            Kokkos::subview(
                counts,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(num_nodes)
                        *static_cast<std::size_t>(active_count+1))),
            0);
        Kokkos::parallel_for(
            "Foundation pipeline active count",
            count_policy,
            KOKKOS_LAMBDA (const active_member_type& team) {
                const int stride = active_count+1;
                const int row = team.league_rank();
                const int node = row_to_node(row);
                const int begin = first_neigh(node);
                const int end = begin+neigh_count(node);
                std::size_t segment = 0;
                if (positions_mode && segmented_geometry && begin < end) {
                    std::size_t lower = 0;
                    std::size_t upper = batch_graph_count;
                    while (lower+1 < upper) {
                        const std::size_t middle = (lower+upper)/2;
                        if (static_cast<std::int64_t>(begin)
                            < batch_offsets(middle))
                            upper = middle;
                        else
                            lower = middle;
                    }
                    segment = lower;
                }
                Kokkos::parallel_for(
                    Kokkos::TeamThreadRange(team, end-begin),
                    [=] (const int offset) {
                        const int edge = begin+offset;
                        const int source = neigh_indices(edge);
                        double radius = 0.0;
                        bool usable = true;
                        if (positions_mode) {
                            double squared = 0.0;
                            if (segmented_geometry) {
                                const double sx = batch_shifts(3*edge);
                                const double sy = batch_shifts(3*edge+1);
                                const double sz = batch_shifts(3*edge+2);
                                const double dx =
                                    batch_positions(3*source)
                                    -batch_positions(3*node)
                                    +sx*batch_cells(9*segment)
                                    +sy*batch_cells(9*segment+3)
                                    +sz*batch_cells(9*segment+6);
                                const double dy =
                                    batch_positions(3*source+1)
                                    -batch_positions(3*node+1)
                                    +sx*batch_cells(9*segment+1)
                                    +sy*batch_cells(9*segment+4)
                                    +sz*batch_cells(9*segment+7);
                                const double dz =
                                    batch_positions(3*source+2)
                                    -batch_positions(3*node+2)
                                    +sx*batch_cells(9*segment+2)
                                    +sy*batch_cells(9*segment+5)
                                    +sz*batch_cells(9*segment+8);
                                squared = dx*dx;
                                squared += dy*dy;
                                squared += dz*dz;
                            } else if (shift_geometry) {
                                const double sx = edge_shifts(3*edge);
                                const double sy = edge_shifts(3*edge+1);
                                const double sz = edge_shifts(3*edge+2);
                                const double dx =
                                    reference_positions(3*source)
                                    -reference_positions(3*node)
                                    +sx*cell(0)+sy*cell(3)+sz*cell(6)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                const double dy =
                                    reference_positions(3*source+1)
                                    -reference_positions(3*node+1)
                                    +sx*cell(1)+sy*cell(4)+sz*cell(7)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                const double dz =
                                    reference_positions(3*source+2)
                                    -reference_positions(3*node+2)
                                    +sx*cell(2)+sy*cell(5)+sz*cell(8)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                                squared = dx*dx;
                                squared += dy*dy;
                                squared += dz*dz;
                            } else if (fractional_geometry) {
                                const double dx =
                                    reference_xyz(3*edge)*cell(0)
                                    +reference_xyz(3*edge+1)*cell(3)
                                    +reference_xyz(3*edge+2)*cell(6)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                const double dy =
                                    reference_xyz(3*edge)*cell(1)
                                    +reference_xyz(3*edge+1)*cell(4)
                                    +reference_xyz(3*edge+2)*cell(7)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                const double dz =
                                    reference_xyz(3*edge)*cell(2)
                                    +reference_xyz(3*edge+1)*cell(5)
                                    +reference_xyz(3*edge+2)*cell(8)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                                squared = dx*dx;
                                squared += dy*dy;
                                squared += dz*dz;
                            } else {
                                const double dx =
                                    reference_xyz(3*edge)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                const double dy =
                                    reference_xyz(3*edge+1)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                const double dz =
                                    reference_xyz(3*edge+2)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                                squared = dx*dx;
                                squared += dy*dy;
                                squared += dz*dz;
                            }
                            if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
                                usable = false;
                                if (invalid.extent(0) > 0)
                                    Kokkos::atomic_add(&invalid(0), 1);
                            } else {
                                radius = Kokkos::sqrt(squared);
                            }
                        } else {
                            radius = r(edge);
                            if (!Kokkos::isfinite(radius) || !(radius > 0.0))
                                usable = false;
                        }
                        if (!usable || !(radius < cutoff))
                            return;
                        Kokkos::atomic_add(
                            &counts(row*stride
                                +active_map(neigh_types(edge))),
                            1);
                    });
            });
#endif
        // 2. Exclusive scan to absolute compact-edge offsets, receiver rows
        // major and source active species within each row.
        Kokkos::parallel_scan(
            "Foundation pipeline active offsets",
            Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                execution_space, 0, num_nodes*(active_count+1)),
            KOKKOS_LAMBDA (const int index, int& update, const bool final) {
                if (final)
                    neighbor_offsets(index) = update;
                update += counts(index);
            });
        Kokkos::parallel_for(
            "Foundation pipeline receiver offsets",
            Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                execution_space, 0, num_nodes+1),
            KOKKOS_LAMBDA (const int row) {
                const int stride = active_count+1;
                receiver_offsets(row) = row < num_nodes
                    ? neighbor_offsets(row*stride)
                    : neighbor_offsets(num_nodes*stride-1)
                        +counts(num_nodes*stride-1);
            });
        // Publish the active edge count once: every launch packet reads it
        // instead of mirroring receiver_offsets to the host per call.
        // For skin-free tile-v4 tiles, every candidate edge already satisfied
        // strict 0 < r < r_cut, so the exact active edge count equals num_edges
        // without a device-to-host copy or stream fence.
        if (foundation_tile_v4_active && !positions_mode
            && !foundation_tile_v4_tile_has_skin) {
            foundation_pipeline_active_compact_edges =
                static_cast<std::int64_t>(num_edges);
            foundation_pipeline_stream_offsets_generation =
                factorized_prepared_graph_generation;
            foundation_pipeline_stream_offsets_epoch += 1;
        } else {
            if (tile_v4_active_edge_count_host.extent(0) == 0)
                tile_v4_active_edge_count_host =
                    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>(
                        "Foundation compact edge count host", 1);
            Kokkos::deep_copy(execution_space,
                Kokkos::subview(tile_v4_active_edge_count_host, 0),
                Kokkos::subview(receiver_offsets, num_nodes));
            execution_space.fence("Foundation pipeline compact edge count");
            foundation_pipeline_active_compact_edges =
                static_cast<std::int64_t>(tile_v4_active_edge_count_host(0));
            foundation_pipeline_stream_offsets_generation =
                factorized_prepared_graph_generation;
            foundation_pipeline_stream_offsets_epoch += 1;
        }
        }
        // 3. Fill compact records in one cooperative traversal per receiver
        // row: candidate double geometry and strict cutoff classification
        // run exactly once per candidate (not once per species), and a
        // deterministic per-chunk species ranking places records at
        // cursors seeded by the existing scan, preserving ascending
        // original candidate order and every packet field for arbitrary
        // receiver degree through chunked iteration. This pass also owns
        // both forward inverse densities: admitted-edge spline values
        // accumulate into per-lane partials that reduce in fixed lane
        // order, and every row's inverse is assigned (one for empty rows
        // and disabled splines). Spline metadata derives from the
        // pre-cast double radius used for cutoff classification, and the
        // density evaluation consumes the packed float local coordinate
        // exactly like the reverse pass.
        const auto fill_density0 = A0_splines;
        const auto fill_density1 = A1_splines;
        const auto fill_inverse0 = foundation_pipeline_inverse_density0;
        const auto fill_inverse1 = foundation_pipeline_inverse_density1;
        const bool fill_density0_enabled = A0_scaled;
        const bool fill_density1_enabled = A1_scaled;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        edge_params.neighbor_offsets = neighbor_offsets.data();
        edge_params.compact_indices = compact_indices.data();
        edge_params.compact_rows = compact_rows.data();
        edge_params.packed_receivers = packed_receivers.data();
        edge_params.compact_pairs = compact_pairs.data();
        edge_params.compact_originals = compact_originals.data();
        edge_params.geometry = geometry.data();
        edge_params.r0_intervals = r0_intervals.data();
        edge_params.r0_coordinates = r0_coordinates.data();
        edge_params.r1_intervals = r1_intervals.data();
        edge_params.r1_coordinates = r1_coordinates.data();
        edge_params.compact_edge_weights = compact_edge_weights.data();
        edge_params.alchemical_edges = alchemical_edges.data();
        edge_params.gather_edge_weights = gather_edge_weights;
        edge_params.inverse_density0 = fill_inverse0.data();
        edge_params.inverse_density1 = fill_inverse1.data();
        edge_params.spline0 = fill_density0;
        edge_params.spline1 = fill_density1;
        edge_params.density0_enabled = fill_density0_enabled;
        edge_params.density1_enabled = fill_density1_enabled;
        edge_params.window_begin = window_begin;
        edge_params.window_count = window_count;
        edge_params.window_edge_base = window_edge_base;
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<execution_space_type, Kokkos::HIP>
                && std::is_same_v<Precision, float>) {
            if (edge_params.use_f32_edge_path) {
                const auto stream = execution_space.hip_stream();
                auto ensure_density_f32 = [&] (
                        const RadialFunctionSetKokkos<double>& sp,
                        Kokkos::View<float*>& cache,
                        const double*& src_key,
                        int& intervals_out) {
                    const int pairs = sp.edge_type_count();
                    const int intervals = sp.interval_count();
                    const int funcs = sp.function_count();
                    const double* ptr = sp.coefficient_data();
                    if (pairs <= 0 || intervals <= 0 || funcs <= 0
                            || ptr == nullptr) {
                        intervals_out = 0;
                        return;
                    }
                    const std::size_t needed =
                        static_cast<std::size_t>(pairs)*intervals*4u;
                    if (src_key != ptr || cache.extent(0) != needed
                            || intervals_out != intervals) {
                        if (cache.extent(0) != needed)
                            Kokkos::realloc(cache, needed);
                        const unsigned blk = static_cast<unsigned>(
                            (static_cast<std::size_t>(pairs)*intervals + 255u)
                            / 256u);
                        foundation_pack_density_spline_f32_kernel<<<
                            blk, 256u, 0, stream>>>(
                            ptr, cache.data(), pairs, intervals, funcs);
                        src_key = ptr;
                        intervals_out = intervals;
                    }
                };
                if (fill_density0_enabled) {
                    ensure_density_f32(
                        fill_density0,
                        foundation_pipeline_a0_density_coeffs_f32,
                        foundation_pipeline_a0_density_coeffs_source,
                        foundation_pipeline_a0_density_intervals_f32);
                    edge_params.density0_coeffs_f32 =
                        foundation_pipeline_a0_density_coeffs_f32.data();
                    edge_params.density0_intervals =
                        foundation_pipeline_a0_density_intervals_f32;
                }
                if (fill_density1_enabled) {
                    ensure_density_f32(
                        fill_density1,
                        foundation_pipeline_a1_density_coeffs_f32,
                        foundation_pipeline_a1_density_coeffs_source,
                        foundation_pipeline_a1_density_intervals_f32);
                    edge_params.density1_coeffs_f32 =
                        foundation_pipeline_a1_density_coeffs_f32.data();
                    edge_params.density1_intervals =
                        foundation_pipeline_a1_density_intervals_f32;
                }
            }
        }
#endif
        dispatch_foundation_pipeline_active_fill(execution_space, edge_params);
#else
        // Two lane-sized density-partial regions per team, plus the integer
        // lane codes, per-lane ranks and per-species cursors; the partial
        // region is counted in the scratch view's int elements.
        constexpr std::size_t scalar_ints = sizeof(Precision)/sizeof(int);
        const std::size_t density_partial_ints =
            2*static_cast<std::size_t>(active_team_size)*scalar_ints;
        const std::size_t fill_lane_codes =
            2*static_cast<std::size_t>(active_team_size)
            +2*static_cast<std::size_t>(active_count+1);
        const auto fill_scratch_bytes =
            admitted_team_scratch_bytes<execution_space_type>(
                "Foundation pipeline active fill",
                {density_partial_ints+fill_lane_codes, sizeof(int)});
        auto fill_policy = active_team_policy(
            execution_space, window_count, active_team_size);
        fill_policy.set_scratch_size(
            0, Kokkos::PerTeam(fill_scratch_bytes));
        Kokkos::parallel_for(
            "Foundation pipeline active fill",
            fill_policy,
            KOKKOS_LAMBDA (const active_member_type& team) {
                const int stride = active_count+1;
                const int row = window_begin + team.league_rank();
                const int node = row_to_node(row);
                const int receiver_type = active_map(node_types(node));
                const int begin = first_neigh(node);
                const int end = begin+neigh_count(node);
                std::size_t segment = 0;
                if (positions_mode && segmented_geometry && begin < end) {
                    std::size_t lower = 0;
                    std::size_t upper = batch_graph_count;
                    while (lower+1 < upper) {
                        const std::size_t middle = (lower+upper)/2;
                        if (static_cast<std::int64_t>(begin)
                            < batch_offsets(middle))
                            upper = middle;
                        else
                            lower = middle;
                    }
                    segment = lower;
                }
                const int lane = team.team_rank();
                const int lanes = team.team_size();
                Kokkos::View<int*, active_scratch_space,
                    Kokkos::MemoryUnmanaged> scratch(
                        team.team_scratch(0),
                        density_partial_ints+(2*lanes+2*stride));
                // The scalar density partials occupy the first two lane-sized
                // regions; integer lane codes follow at their offset, and the
                // per-lane ranks behind them.
                Precision* const density_partials =
                    reinterpret_cast<Precision*>(scratch.data());
                const auto lane_codes = Kokkos::subview(
                    scratch,
                    Kokkos::make_pair(density_partial_ints,
                        density_partial_ints+lanes+2*stride));
                const auto lane_ranks = Kokkos::subview(
                    scratch,
                    Kokkos::make_pair(density_partial_ints+lanes+2*stride,
                        density_partial_ints+2*lanes+2*stride));
                if (lane == 0)
                    for (int species=0; species<active_count; ++species)
                        lane_codes(lanes+stride+species) =
                            neighbor_offsets(row*stride+species)
                            -window_edge_base;
                team.team_barrier();
                Precision partial0 = Precision(0);
                Precision partial1 = Precision(0);
                for (int chunk_begin=begin; chunk_begin<end;
                     chunk_begin+=lanes) {
                    const int edge = chunk_begin+lane;
                    int source = -1;
                    int species = -1;
                    double vector[3] = {0.0, 0.0, 0.0};
                    double radius = 0.0;
                    if (edge < end) {
                        source = neigh_indices(edge);
                        bool usable = true;
                        if (positions_mode) {
                            // Direct three-component unrolls of the
                            // component x lattice loops with the same
                            // left-to-right double additions in the same
                            // order (adding zero is exact, so the loops'
                            // zero-initialized accumulators match): the
                            // displacement vector, its squared norm, and
                            // therefore the cutoff classification and the
                            // packed geometry are bit-identical to the loop
                            // form.
                            double squared = 0.0;
                            if (segmented_geometry) {
                                const double sx = batch_shifts(3*edge);
                                const double sy = batch_shifts(3*edge+1);
                                const double sz = batch_shifts(3*edge+2);
                                vector[0] =
                                    batch_positions(3*source)
                                    -batch_positions(3*node)
                                    +sx*batch_cells(9*segment)
                                    +sy*batch_cells(9*segment+3)
                                    +sz*batch_cells(9*segment+6);
                                vector[1] =
                                    batch_positions(3*source+1)
                                    -batch_positions(3*node+1)
                                    +sx*batch_cells(9*segment+1)
                                    +sy*batch_cells(9*segment+4)
                                    +sz*batch_cells(9*segment+7);
                                vector[2] =
                                    batch_positions(3*source+2)
                                    -batch_positions(3*node+2)
                                    +sx*batch_cells(9*segment+2)
                                    +sy*batch_cells(9*segment+5)
                                    +sz*batch_cells(9*segment+8);
                            } else if (shift_geometry) {
                                const double sx = edge_shifts(3*edge);
                                const double sy = edge_shifts(3*edge+1);
                                const double sz = edge_shifts(3*edge+2);
                                vector[0] =
                                    reference_positions(3*source)
                                    -reference_positions(3*node)
                                    +sx*cell(0)+sy*cell(3)+sz*cell(6)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                vector[1] =
                                    reference_positions(3*source+1)
                                    -reference_positions(3*node+1)
                                    +sx*cell(1)+sy*cell(4)+sz*cell(7)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                vector[2] =
                                    reference_positions(3*source+2)
                                    -reference_positions(3*node+2)
                                    +sx*cell(2)+sy*cell(5)+sz*cell(8)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                            } else if (fractional_geometry) {
                                vector[0] =
                                    reference_xyz(3*edge)*cell(0)
                                    +reference_xyz(3*edge+1)*cell(3)
                                    +reference_xyz(3*edge+2)*cell(6)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                vector[1] =
                                    reference_xyz(3*edge)*cell(1)
                                    +reference_xyz(3*edge+1)*cell(4)
                                    +reference_xyz(3*edge+2)*cell(7)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                vector[2] =
                                    reference_xyz(3*edge)*cell(2)
                                    +reference_xyz(3*edge+1)*cell(5)
                                    +reference_xyz(3*edge+2)*cell(8)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                            } else {
                                vector[0] =
                                    reference_xyz(3*edge)
                                    +displacements(3*source)
                                    -displacements(3*node);
                                vector[1] =
                                    reference_xyz(3*edge+1)
                                    +displacements(3*source+1)
                                    -displacements(3*node+1);
                                vector[2] =
                                    reference_xyz(3*edge+2)
                                    +displacements(3*source+2)
                                    -displacements(3*node+2);
                            }
                            squared = vector[0]*vector[0];
                            squared += vector[1]*vector[1];
                            squared += vector[2]*vector[2];
                            if (!Kokkos::isfinite(squared)
                                || !(squared > 0.0)) {
                                usable = false;
                            } else {
                                radius = Kokkos::sqrt(squared);
                            }
                        } else {
                            radius = r(edge);
                            if (!Kokkos::isfinite(radius)
                                || !(radius > 0.0)) {
                                usable = false;
                            } else {
                                for (int component=0; component<3;
                                     ++component)
                                    vector[component] =
                                        xyz(3*edge+component);
                            }
                        }
                        if (usable && radius < cutoff)
                            species = active_map(neigh_types(edge));
                    }
                    lane_codes(lane) = species;
                    team.team_barrier();
                    // Per-chunk species counts and each lane's rank among
                    // lower lanes of the same species are exact integers:
                    // one serial pass in ascending lane order produces every
                    // lane's rank and the chunk's per-species totals in a
                    // single walk — the same integers the per-species tallies
                    // and per-lane scans computed, without a quadratic scan
                    // per lane or a team-collective region per chunk.
                    if (lane == 0) {
                        for (int species_slot=0; species_slot<active_count;
                             ++species_slot)
                            lane_codes(lanes+species_slot) = 0;
                        for (int member=0; member<lanes; ++member) {
                            const int code = lane_codes(member);
                            if (code < 0)
                                continue;
                            lane_ranks(member) = lane_codes(lanes+code);
                            lane_codes(lanes+code) += 1;
                        }
                    }
                    team.team_barrier();
                    if (species >= 0) {
                        const int compact =
                            lane_codes(lanes+stride+species)
                            +lane_ranks(lane);
                        compact_indices(compact) = source;
                        compact_rows(compact) = node_to_row(source);
                        // The compact cursor is seeded from receiver_offsets;
                        // publish the same row explicitly so a future packed
                        // reverse stage can consume receiver-contiguous edges
                        // without reconstructing identity from incidental
                        // ordering.  The source/original edge fields remain
                        // the authoritative directed-edge identity.
                        packed_receivers(compact) = row;
                        const int lo = receiver_type < species
                            ? receiver_type : species;
                        const int hi = receiver_type < species
                            ? species : receiver_type;
                        compact_pairs(compact) =
                            lo*(2*active_count-lo-1)/2+hi;
                        compact_originals(compact) = edge;
                        if (gather_edge_weights)
                            compact_edge_weights(compact) = alchemical_edges(edge);
                        for (int component=0; component<3; ++component)
                            geometry(4*compact+component) =
                                static_cast<Precision>(vector[component]/radius);
                        geometry(4*compact+3) = static_cast<Precision>(radius);
                        int interval0 = static_cast<int>(Kokkos::floor(
                            (radius-spline_min)/r0_spline_h));
                        double local0 =
                            radius-spline_min-r0_spline_h*interval0;
                        if (interval0 < 0) {
                            interval0 = 0;
                            local0 = 0.0;
                        } else if (interval0 >= r0_spline_interval_count) {
                            interval0 = r0_spline_interval_count-1;
                            local0 = r0_spline_h;
                        }
                        r0_intervals(compact) = interval0;
                        r0_coordinates(compact) = static_cast<Precision>(local0);

                        int interval1 = static_cast<int>(Kokkos::floor(
                            (radius-spline_min)/r1_spline_h));
                        double local1 =
                            radius-spline_min-r1_spline_h*interval1;
                        if (interval1 < 0) {
                            interval1 = 0;
                            local1 = 0.0;
                        } else if (interval1 >= r1_spline_interval_count) {
                            interval1 = r1_spline_interval_count-1;
                            local1 = r1_spline_h;
                        }
                        r1_intervals(compact) = interval1;
                        r1_coordinates(compact) = static_cast<Precision>(local1);

                        if (fill_density0_enabled
                            || fill_density1_enabled) {
                            // Evaluate the packed float coordinate with the
                            // upstream FP32 Horner order; radius and knot
                            // selection above remain FP64.
                            const int pair =
                                lo*(2*active_count-lo-1)/2+hi;
                            if (fill_density0_enabled) {
                                const auto point =
                                    fill_density0.cached_evaluation_point(
                                        interval0, static_cast<double>(
                                            r0_coordinates(compact)));
                                Precision value = Precision(0);
                                Precision derivative = Precision(0);
                                if constexpr (std::is_same_v<Precision,float>)
                                    fill_density0.evaluate_function_float(
                                        pair, point, 0, value, derivative);
                                else
                                    fill_density0.evaluate_function(
                                        pair, point, 0, value, derivative);
                                // Alchemical edge weights scale each
                                // source's contribution, as whole-module
                                // compute_A0_scaled does; a weight of one
                                // reproduces the unweighted product exactly.
                                partial0 += gather_edge_weights
                                    ? static_cast<Precision>(
                                        compact_edge_weights(compact)*value)
                                    : value;
                            }
                            if (fill_density1_enabled) {
                                const auto point =
                                    fill_density1.cached_evaluation_point(
                                        interval1, static_cast<double>(
                                            r1_coordinates(compact)));
                                Precision value = Precision(0);
                                Precision derivative = Precision(0);
                                if constexpr (std::is_same_v<Precision,float>)
                                    fill_density1.evaluate_function_float(
                                        pair, point, 0, value, derivative);
                                else
                                    fill_density1.evaluate_function(
                                        pair, point, 0, value, derivative);
                                partial1 += gather_edge_weights
                                    ? static_cast<Precision>(
                                        compact_edge_weights(compact)*value)
                                    : value;
                            }
                        }
                    }
                    team.team_barrier();
                    if (lane == 0)
                        for (int species_slot=0; species_slot<active_count;
                             ++species_slot)
                            lane_codes(lanes+stride+species_slot) +=
                                lane_codes(lanes+species_slot);
                    team.team_barrier();
                }
                density_partials[2*lane] = partial0;
                density_partials[2*lane+1] = partial1;
                team.team_barrier();
                if (lane == 0) {
                    // Fixed lane-order scalar reduction; sums start at one so
                    // empty rows and disabled splines produce inverse one.
                    Precision scale0 = Precision(1);
                    Precision scale1 = Precision(1);
                    for (int member=0; member<lanes; ++member) {
                        scale0 += density_partials[2*member];
                        scale1 += density_partials[2*member+1];
                    }
                    fill_inverse0(node) = Precision(1)/scale0;
                    fill_inverse1(node) = Precision(1)/scale1;
                }
            });
#endif
        if (weighted && !reuse_offsets) {
            // Node weights are indexed by node; the packet hands stages the
            // pipeline-row order through row_to_node. Populate all rows once
            // when offsets are built (untiled fill or tiled carving) so global
            // node weights stay valid across every tile pass.
            const auto compact_node_weights = foundation_pipeline_node_weights;
            const auto alchemical_nodes = alchemical_node_weights;
            Kokkos::parallel_for(
                "Foundation pipeline node weights",
                Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, num_nodes),
                KOKKOS_LAMBDA (const int row) {
                    compact_node_weights(row) = alchemical_nodes(row_to_node(row));
                });
        }
        // 4. Source-row index over the compact stream for the
        // deterministic route, built only when a deterministic reverse
        // variant is loaded (the same loaded-artifact selection the
        // finalize and the ordered stress fold read; without it nothing
        // is allocated and both views stay empty): count per source row,
        // scan to exclusive row offsets, then scatter each edge into its
        // row's segment and sort the segment. Counting and the scatter are
        // exact (integer atomics; every edge lands in its own row's segment
        // exactly once), and a row's segment holds distinct edge indices
        // whose ascending order is unique, so the index never depends on
        // thread scheduling. The same schedule-independent shape backs the
        // periodic direct source schedule.
        //
        // The index covers every row its offsets view describes: the
        // workspace retains the row capacity of larger graphs, so the scan
        // runs over the whole view and every row past this graph's
        // receiver count stays empty. An edge whose source owns no row
        // (node_to_row == -1, a ghost feature of a partial-receiver
        // graph) is not a row-owned incoming edge: it is not listed, it
        // leaves no range behind, and no count, scan, scatter or sort
        // touches a slot outside the view.
        if (foundation_pipeline_deterministic_variant_loaded()
            && window_count > 0) {
            const auto source_row_offsets = foundation_pipeline_source_row_offsets;
            const auto source_row_edges = foundation_pipeline_source_row_edges;
            const int stream_edges = windowed
                ? window_edges
                : static_cast<int>(foundation_pipeline_active_compact_edges);
            const int index_rows =
                static_cast<int>(source_row_offsets.extent(0))-1;
            Kokkos::deep_copy(execution_space, source_row_offsets, 0);
            Kokkos::parallel_for(
                "Foundation pipeline source row count",
                Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, stream_edges),
                KOKKOS_LAMBDA (const int edge) {
                    if (edge < stream_edges
                        && compact_rows(edge) >= 0)
                        Kokkos::atomic_fetch_add(
                            &source_row_offsets(compact_rows(edge)+1), 1);
                });
            Kokkos::parallel_scan(
                "Foundation pipeline source row offsets",
                Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, index_rows+1),
                KOKKOS_LAMBDA (const int row, int& update, const bool final) {
                    update += source_row_offsets(row);
                    if (final)
                        source_row_offsets(row) = update;
                });
            // The cursors are a grow-only member like the offsets they
            // mirror: reallocating them per call would issue a device
            // allocation (cudaMalloc/cudaFree) in the deterministic route's
            // steady state, so the view keeps the largest row capacity ever
            // served and each call copies the prefix it needs.
            if (foundation_pipeline_source_row_cursors.extent(0)
                    < source_row_offsets.extent(0))
                foundation_pipeline_source_row_cursors
                    = Kokkos::View<int*>(
                        Kokkos::view_alloc(
                            Kokkos::WithoutInitializing,
                            "Foundation pipeline source row cursors"),
                        source_row_offsets.extent(0));
            const auto source_row_cursors = Kokkos::subview(
                foundation_pipeline_source_row_cursors,
                Kokkos::make_pair(
                    std::size_t(0), source_row_offsets.extent(0)));
            Kokkos::deep_copy(
                execution_space, source_row_cursors, source_row_offsets);
            Kokkos::parallel_for(
                "Foundation pipeline scatter source row edges",
                Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, stream_edges),
                KOKKOS_LAMBDA (const int edge) {
                    if (edge < stream_edges
                        && compact_rows(edge) >= 0) {
                        const int offset = Kokkos::atomic_fetch_add(
                            &source_row_cursors(compact_rows(edge)), 1);
                        source_row_edges(offset) = edge;
                    }
                });
            Kokkos::parallel_for(
                "Foundation pipeline sort source row edges",
                Kokkos::RangePolicy<std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, num_nodes),
                KOKKOS_LAMBDA (const int row) {
                    const int begin = source_row_offsets(row);
                    const int end = source_row_offsets(row+1);
                    for (int index=begin+1; index<end; ++index) {
                        const int edge = source_row_edges(index);
                        int insertion = index;
                        while (insertion > begin
                            && source_row_edges(insertion-1) > edge) {
                            source_row_edges(insertion) =
                                source_row_edges(insertion-1);
                            --insertion;
                        }
                        source_row_edges(insertion) = edge;
                    }
                });
        }
        publish_epoch();
    }
}

template <typename Precision>
bool MACEKokkos<Precision>::foundation_pipeline_admitted(
    const int num_nodes, const int num_edges,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r) const
{
    if (!foundation_pipeline_ready() || !direct_foundation_pipeline_enabled)
        return false;
    if constexpr (!foundation_pipeline_precision_admitted<Precision>())
        return false;
    if (num_nodes < 0 || num_edges < 0 || num_active_types <= 0
        || num_active_types != static_cast<int>(active_types.size()))
        return false;
    const std::size_t nodes = static_cast<std::size_t>(num_nodes);
    const std::size_t edges = static_cast<std::size_t>(num_edges);
    const std::size_t expected_q = checked_product({
        static_cast<std::size_t>(num_active_types),
        static_cast<std::size_t>(foundation_stage_topology.edge_orders),
        static_cast<std::size_t>(num_active_types), static_cast<std::size_t>(foundation_stage_topology.r0_basis),
        static_cast<std::size_t>(foundation_stage_topology.channels)});
    if (num_channels != foundation_stage_topology.channels
        || (l_max+1)*(l_max+1) != foundation_stage_topology.edge_harmonics
        || (has_field_coupling ? (L_max != 1 && L_max != 2) : (L_max < 0 || L_max > 2))
        || !foundation_pipeline_h1_shape(
            num_interactions == 1, has_field_coupling,
            first_interaction_residual, h1_affine_pre_linear_up())
        || single_layer_tiled_plan_active || dual_layer_tiled_plan_active
        || phi1_policy != Phi1Policy::retained
        || harmonic_storage_policy != HarmonicStoragePolicy::retained
        || use_y_only_direct_harmonics()
        || (h1_affine_pre_linear_up()
            && (H1_product_weights.extent(0) != static_cast<std::size_t>(L_max+1)
                || H1_product_weights_trans.extent(0) != static_cast<std::size_t>(L_max+1)
                || H1_linear_up_weights.extent(0) != static_cast<std::size_t>(L_max+1)
                || H1_linear_up_weights_trans.extent(0) != static_cast<std::size_t>(L_max+1)))
        || factorized_prepared_geometry_uses_shifts
        || (std::is_same_v<Precision,float>
            && edge_geometry_policy != EdgeGeometryPolicy::unit_f32_radius_f64)
        || factorized_prepared_graph_generation == 0
        || !compact_radial_model
        || active_types.empty()
        || num_active_types != static_cast<int>(active_types.size())
        || execution_prepared_receiver_feature_indices.extent(0) != nodes
        || execution_prepared_receiver_feature_indices_host.size() != nodes
        || execution_prepared_node_types.extent(0) != nodes
        || execution_prepared_node_types_host.size() != nodes
        || execution_prepared_feature_types.extent(0)
            != static_cast<std::size_t>(std::max(execution_prepared_num_feature_nodes, 0))
        || execution_prepared_feature_types_host.size()
            != static_cast<std::size_t>(std::max(execution_prepared_num_feature_nodes, 0))
        || (execution_prepared_num_feature_nodes != num_nodes
            && !single_layer_readout)
        || foundation_pipeline_graph_generation
            != factorized_prepared_graph_generation
        || foundation_pipeline_modules[0] == nullptr
        || foundation_pipeline_q.extent(0) != expected_q
        || foundation_pipeline_q_trans.extent(0) != expected_q
        || node_types.extent(0) != nodes
        || num_neigh.extent(0) != nodes
        || streamed_first_neigh.extent(0) != nodes
        || execution_prepared_num_neigh.extent(0) != nodes
        || node_energies.extent(0) < nodes
        || (num_edges > 0 && (
            neigh_indices.extent(0) != edges
            || neigh_types.extent(0) != edges
            || execution_edge_receivers.extent(0) != edges)))
        return false;
    const bool positions_geometry =
        foundation_pipeline_positions_geometry_generation != 0
        && foundation_pipeline_positions_geometry_generation
            == factorized_prepared_graph_generation;
    if (positions_geometry) {
        if (factorized_prepared_geometry_segmented) {
            const std::size_t offset_count =
                execution_prepared_batch_edge_offsets.extent(0);
            if (offset_count < 2
                || execution_prepared_positions.extent(0) < 3*nodes
                || execution_prepared_batch_edge_shifts.extent(0) < 3*edges
                || execution_prepared_batch_cells.extent(0)
                    != 9*(offset_count-1))
                return false;
        } else if (execution_prepared_reference_xyz.extent(0) < 3*edges
            || execution_prepared_displacements.extent(0) < 3*nodes
            || execution_prepared_cell.extent(0) != 9
            || execution_prepared_inverse_cell.extent(0) != 9
            || execution_prepared_pbc.extent(0) < 3) {
            return false;
        }
    }
    // The producer packs interaction-specific spline metadata; each density
    // spline must consume its matching grid (exact doubles from the load).
    const int r0_grid_intervals =
        compact_radial_model->num_spline_points("R0")-1;
    const double r0_grid_h = compact_radial_model->spline_h("R0");
    const int r1_grid_intervals = num_interactions == 1
        ? 0 : compact_radial_model->num_spline_points("R1")-1;
    const double r1_grid_h = num_interactions == 1
        ? 0.0 : compact_radial_model->spline_h("R1");
    const double grid_min = compact_radial_model->spline_min();
    if ((A0_scaled
            && (A0_splines.spline_h() != r0_grid_h
                || A0_splines.spline_x0() != grid_min
                || A0_splines.interval_count() != r0_grid_intervals))
        || (A1_scaled
            && (A1_splines.spline_h() != r1_grid_h
                || A1_splines.spline_x0() != grid_min
                || A1_splines.interval_count() != r1_grid_intervals)))
        return false;
    return foundation_pipeline_r0_basis_coefficients.extent(0) != 0
        && (num_interactions == 1
            || (foundation_pipeline_r1_coefficients.extent(0) != 0
                && foundation_pipeline_phi_components_per_node != 0));
}

template <typename Precision>
symmetrix::foundation_pipeline::FoundationPipelineTopology
MACEKokkos<Precision>::foundation_pipeline_cursor_topology() const
{
    return {foundation_stage_topology.channels, foundation_stage_topology.r0_basis,
        foundation_stage_topology.edge_harmonics,
        foundation_stage_topology.source_harmonics,
        foundation_stage_topology.readout_hidden, foundation_stage_topology.r1_outputs};
}

template <typename Precision>
void MACEKokkos<Precision>::execute_foundation_pipeline(
    const int num_nodes, Kokkos::View<const double*> electric_field)
{
    if (num_nodes == 0)
        return;
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        throw std::logic_error(
            "Foundation pipeline execution requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
        symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision> cursor(
            *this, {}, {}, electric_field, true);
        cursor.run_all();
    }
}

template <typename Precision>
void MACEKokkos<Precision>::execute_foundation_pipeline_impl(
    const int num_nodes,
    Kokkos::View<const double*> electric_field,
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>* cursor)
{
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        throw std::logic_error(
            "Foundation pipeline execution requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
        if (cursor == nullptr)
            throw std::logic_error(
                "Foundation pipeline implementation requires a native cursor.");
        // A field-coupled model must never fall through the field-free legs,
        // and the staged route supports only the graph-level field the whole
        // model path reduces (per-node fields have no staged reduction).
        if (has_field_coupling) {
            if (electric_field.size() != 3)
                throw std::invalid_argument(
                    "Foundation pipeline field evaluation requires a graph-level "
                    "electric_field with shape (3,); a per-node electric field "
                    "is not supported on the staged route.");
            if (foundation_pipeline_h1_pre_field.extent(0) == 0)
                throw std::logic_error(
                    "Foundation pipeline field buffers are not allocated.");
        } else if (electric_field.size() != 0) {
            throw std::invalid_argument(
                "Foundation pipeline field evaluation requires a field-coupled "
                "model.");
        }

#if !defined(KOKKOS_ENABLE_CUDA)
        // Host execution runs the same packet/module launches through the
        // OpenMP execution space with a null stream.
#endif
        // Finalization locals shared by both configurations: the legacy
        // Kokkos density reverse below still compiles on non-CUDA builds,
        // where it remains the fallback behind the compact atom-force
        // reduce.
        const auto execution_space = factorized_execution_space;
#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOS_ARCH_AMPERE80)
        if constexpr (std::is_same_v<Precision, float>) {
            if (symmetrix::foundation_fp16x3::enabled()
                    && foundation_fused_gemm_status.extent(0) == 0) {
                symmetrix::foundation_fp16x3::require_supported();
                foundation_fused_gemm_status =
                    Kokkos::View<int*>(
                        "Foundation fused FP16 GEMM status", 1);
                Kokkos::deep_copy(execution_space,
                    foundation_fused_gemm_status, 0);
                foundation_fused_gemm_status_host =
                    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>(
                        "Foundation fused FP16 GEMM host status", 1);
                foundation_fused_gemm_status_host(0) = 0;
            }
        }
#else
        if (symmetrix::foundation_fp16x3::enabled())
            symmetrix::foundation_fp16x3::require_supported();
#endif
        if (num_nodes == 0)
            return;
        validate_foundation_pipeline_active_stream(
            factorized_prepared_graph_generation, false);
        if (foundation_pipeline_graph_generation
                != factorized_prepared_graph_generation)
            throw std::logic_error("Foundation pipeline row permutation is stale.");
        const int num_edges =
            static_cast<int>(execution_prepared_neigh_indices.extent(0));
        std::array<std::size_t, 4> phi_paths{};
        if (num_interactions == 2)
            for (int l=0; l<foundation_stage_topology.edge_orders; ++l)
                phi_paths[l] = A1_weights(l).extent(0)/foundation_stage_topology.channels;
        using namespace symmetrix::foundation_pipeline;
        // The tiled walk runs the layer transitions inside one tile's
        // window: every single-layer GEMM owns the tile's rows of slabs
        // that are themselves allocated at the tile, so the descriptors
        // stride by the tile's row count. Every other launch — the full
        // regular route and a declared window over the whole-graph slabs —
        // strides by the node count, while the emitters keep the window's
        // rows for their intersection.
        const bool tile_slabs = foundation_pipeline_tile_row_count > 0
            && foundation_pipeline_tile_row_capacity > 0;
        const int slab_rows = tile_slabs
            ? static_cast<int>(foundation_pipeline_tile_row_count)
            : num_nodes;
        const int slab_row_begin = tile_slabs
            ? static_cast<int>(foundation_pipeline_tile_row_begin) : 0;
        const std::size_t slab_capacity = std::max<std::size_t>(
            foundation_pipeline_workspace_capacity_nodes,
            static_cast<std::size_t>(slab_rows));
        const auto angular_layout = AngularSlabDescriptor::make(
            slab_rows, slab_capacity, 3,
            foundation_stage_topology.channels);
        const auto phi0_layout = Phi0BasisDescriptor::make(
            slab_rows, slab_capacity, 3,
            num_active_types, foundation_stage_topology.r0_basis);
        const auto phi1_layout = Phi1SlabDescriptor::make(
            slab_rows, slab_capacity, 3,
            foundation_stage_topology.channels, phi_paths);
        // A two-layer route keeps h1 and h1_adj whole-graph (the design's
        // D2): its second interaction reads h1 and adds into h1_adj at the
        // graph's source rows, so those two slabs stride the graph while
        // every other row slab is the tile's. The single-layer plan keeps
        // its H1 slab at the tile — its tiled walk reallocates h1/h1_adj at
        // the tile's rows — so its H1 legs keep addressing that slab exactly
        // as before.
        const auto h1_layout = AngularSlabDescriptor::make(
            num_interactions == 2
                ? static_cast<std::size_t>(num_nodes)
                : static_cast<std::size_t>(slab_rows),
            std::max<std::size_t>(
                foundation_pipeline_workspace_capacity_nodes,
                static_cast<std::size_t>(
                    num_interactions == 2 ? num_nodes : slab_rows)),
            3, foundation_stage_topology.channels);
        // Forward density ownership lives in the fused ZBL initialization
        // pass (one owner assigns both inverse densities, every compact
        // force slot, and every node energy before the module runs); the
        // inverse-density views must already be published for the M
        // forward stages below.

        // The emitters keep the window's rows for their intersection and
        // index the slabs from the slab's first row (the tile's first row
        // under the walk; the graph's first row everywhere else).
        // On an untiled distributed graph, ghost rows sit after owned rows
        // (`[execution_prepared_owned_receivers, num_nodes)`) and own no edges;
        // restrict node-level GEMMs and stages to owned rows while keeping
        // whole-graph `h1` / `h1_adj` slabs addressable for ghost sources.
        const bool windowed_rows = foundation_pipeline_tile_row_count > 0;
        const bool distributed_owned_only = !windowed_rows
            && execution_prepared_owned_receivers > 0
            && execution_prepared_owned_receivers < num_nodes;
        const int gemm_row_begin = windowed_rows
            ? static_cast<int>(foundation_pipeline_tile_row_begin) : 0;
        const int gemm_row_end = windowed_rows
            ? gemm_row_begin
                + static_cast<int>(foundation_pipeline_tile_row_count)
            : (distributed_owned_only
                ? execution_prepared_owned_receivers
                : num_nodes);
        const int gemm_slab_base = slab_row_begin;
        using Matrix = FoundationGemmMatrix<Precision>;
        const auto active_receiver_index = [&] (const int global_type) {
            const auto found = std::lower_bound(
                active_types.begin(), active_types.end(), global_type);
            if (found == active_types.end() || *found != global_type)
                throw std::logic_error(
                    "Foundation receiver type is absent from the active species table.");
            return static_cast<std::size_t>(found-active_types.begin());
        };
        // The walk's policy: the blocked kernel first where it serves the
        // walk's precision (the kernel computes in single precision only), the
        // route's policy otherwise.
        const FoundationGemmPolicy gemm_policy =
            select_staged_foundation_gemm_policy<Precision>(execution_space);
        // The policy a product the blocked kernel declines takes, resolved
        // once per evaluation rather than per launch. The A1 reverse launch is
        // transposed and is always declined, so it emits the weight table this
        // policy reads.
        const FoundationGemmPolicy declined_gemm_policy =
            select_declined_foundation_gemm_policy(
                gemm_policy, execution_space);
        // HIP: the A1 projections join the whole-product GEMM batch. The
        // batched kernel serves plain [k, n] weight tables only, so the
        // reverse leg emits the pre-transposed table (the table the host
        // KokkosTile arm already reads). CUDA keeps its per-product BLAS
        // calls and the "T" reading of the forward table, so its results
        // stay bit-identical; a CPU build compiles the host policy table.
#if defined(KOKKOS_ENABLE_HIP)
        constexpr bool a1_gemm_batched = true;
#else
        constexpr bool a1_gemm_batched = false;
#endif
        std::vector<FoundationGemmProduct<Precision>> gemm_products;
        std::vector<FoundationGemmProduct<Precision>> gemm_cblas_blocks;
        std::vector<FoundationGemmProduct<Precision>> gemm_unserved;
        std::vector<FoundationGemmProduct<Precision>> gemm_tile_products;
        std::vector<Precision> gemm_tile_weights;
        std::vector<std::size_t> gemm_tile_offsets;
        std::size_t foundation_fused_product_counter = 0;
        const auto run_foundation_gemm = [&] (
            const char* label, const bool transpose_weights,
            auto&& append_products,
            const bool batch_whole_products = false) {
            const auto append_whole_products = [&] {
#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOS_ARCH_AMPERE80)
                if constexpr (std::is_same_v<Precision, float>) {
                    if (symmetrix::foundation_fp16x3::enabled()
                            && foundation_fused_gemm_status.extent(0) != 0) {
                        std::vector<FoundationGemmProduct<Precision>>
                            collected;
                        append_products([&] (
                            const Matrix& input, const Matrix& weights,
                            const Matrix& output) {
                            collected.push_back(
                                make_foundation_gemm_product(
                                    input, weights, output));
                        });
                        launch_foundation_whole_gemm(execution_space,
                            transpose_weights,
                            std::span<const FoundationGemmProduct<Precision>>(
                                collected),
                            foundation_fused_gemm_status.data(),
                            &foundation_fused_product_counter);
                        return;
                    }
                }
#endif
                append_products([&] (
                    const Matrix& input, const Matrix& weights,
                    const Matrix& output) {
                    KokkosBlas::gemm(execution_space, "N",
                        transpose_weights ? "T" : "N", Precision(1), input,
                        weights, Precision(0), output);
                });
            };
            if (gemm_policy == FoundationGemmPolicy::WholeProduct) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if (batch_whole_products) {
                    std::array<FoundationGemmProduct<Precision>,
                        foundation_gemm_batch_capacity> products;
                    std::size_t product_count = 0;
                    append_products([&] (
                        const Matrix& input, const Matrix& weights,
                        const Matrix& output) {
                        if (product_count < products.size())
                            products[product_count] =
                                make_foundation_gemm_product(
                                    input, weights, output);
                        ++product_count;
                    });
                    if (product_count <= products.size()) {
                        const std::span<const FoundationGemmProduct<Precision>>
                            descriptors(products.data(), product_count);
                        if (launch_foundation_batched_gemm(
                                execution_space, descriptors))
                            return;
                        launch_foundation_whole_gemm(
                            execution_space, transpose_weights, descriptors,
                            foundation_fused_gemm_status.data(),
                            &foundation_fused_product_counter);
                        return;
                    }
                }
#endif
                append_whole_products();
                return;
            }
            gemm_products.clear();
            append_products([&] (
                const Matrix& input, const Matrix& weights,
                const Matrix& output) {
                gemm_products.push_back(make_foundation_gemm_product(
                    input, weights, output));
            });
            launch_foundation_gemm(
                label, gemm_policy, execution_space, transpose_weights,
                gemm_products, gemm_cblas_blocks, gemm_tile_products,
                gemm_tile_weights, gemm_tile_offsets, declined_gemm_policy,
                &gemm_unserved);
        };
        const auto gemm_r0_forward = [&] {
            run_foundation_gemm(
                "Foundation pipeline R0 forward GEMM", false,
                [&] (auto&& emit) {
                    for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
                        const int components = 2*l+1;
                        const std::size_t phi_width =
                            static_cast<std::size_t>(num_active_types)
                                *foundation_stage_topology.r0_basis;
                        for (std::size_t group=0; group+1
                                <foundation_pipeline_row_group_offsets.size();
                             ++group) {
                            // The row block is the tile's intersection
                            // with the receiver group, never the group: a
                            // tile whose rows straddle a type boundary
                            // emits only its own rows of each group.
                            const int row_begin = std::max(
                                foundation_pipeline_row_group_offsets[group],
                                gemm_row_begin);
                            const int row_end = std::min(
                                foundation_pipeline_row_group_offsets[group+1],
                                gemm_row_end);
                            if (row_end <= row_begin)
                                continue;
                            const int type =
                                foundation_pipeline_row_group_types[group];
                            Matrix input(foundation_pipeline_phi0.data()
                                +phi0_layout.offset(l, row_begin-gemm_slab_base, 0, 0, 0),
                                static_cast<std::size_t>(row_end-row_begin)
                                    *components,
                                phi_width);
                            Matrix output(foundation_pipeline_a0.data()
                                +angular_layout.offset(l, row_begin-gemm_slab_base, 0, 0),
                                static_cast<std::size_t>(row_end-row_begin)
                                    *components,
                                foundation_stage_topology.channels);
                            const std::size_t q_offset =
                                active_receiver_index(type)
                                    *foundation_stage_topology.edge_orders
                                    *phi_width*foundation_stage_topology.channels
                                +static_cast<std::size_t>(l)
                                    *phi_width*foundation_stage_topology.channels;
                            Matrix weights(foundation_pipeline_q.data()+q_offset,
                                phi_width, foundation_stage_topology.channels);
                            emit(input, weights, output);
                        }
                    }
                }, true);
        };
        const auto gemm_r0_reverse = [&] {
            // Zero-beta overwrite: the R0 reverse projection assigns every
            // logical phi0-adjoint slab element, so no explicit clear runs.
            run_foundation_gemm(
                "Foundation pipeline R0 reverse GEMM", false,
                [&] (auto&& emit) {
                    for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
                        const int components = 2*l+1;
                        const std::size_t phi_width =
                            static_cast<std::size_t>(num_active_types)
                                *foundation_stage_topology.r0_basis;
                        for (std::size_t group=0; group+1
                                <foundation_pipeline_row_group_offsets.size();
                             ++group) {
                            // The tile's intersection with the group, as in
                            // the forward leg: the reverse projection
                            // overwrites exactly the tile's rows.
                            const int row_begin = std::max(
                                foundation_pipeline_row_group_offsets[group],
                                gemm_row_begin);
                            const int row_end = std::min(
                                foundation_pipeline_row_group_offsets[group+1],
                                gemm_row_end);
                            if (row_end <= row_begin)
                                continue;
                            const int type =
                                foundation_pipeline_row_group_types[group];
                            Matrix input(foundation_pipeline_a0_adj.data()
                                +angular_layout.offset(l, row_begin-gemm_slab_base, 0, 0),
                                static_cast<std::size_t>(row_end-row_begin)
                                    *components,
                                foundation_stage_topology.channels);
                            Matrix output(foundation_pipeline_phi0_adj.data()
                                +phi0_layout.offset(l, row_begin-gemm_slab_base, 0, 0, 0),
                                static_cast<std::size_t>(row_end-row_begin)
                                    *components,
                                phi_width);
                            const std::size_t q_offset =
                                active_receiver_index(type)
                                    *foundation_stage_topology.edge_orders
                                    *phi_width*foundation_stage_topology.channels
                                +static_cast<std::size_t>(l)
                                    *phi_width*foundation_stage_topology.channels;
                            // Always emit the (channels, phi_width)
                            // transposed table with non-transposing
                            // semantics: K-by-N row-major is the layout the
                            // batched whole-product kernel reads and the
                            // tiled path expects, so all three policies share
                            // one emission.
                            Matrix weights(
                                foundation_pipeline_q_trans.data()+q_offset,
                                foundation_stage_topology.channels, phi_width);
                            emit(input, weights, output);
                        }
                    }
                }, true);
        };
        const auto gemm_h1_forward = [&] {
            run_foundation_gemm(
                "Foundation pipeline H1 forward GEMM", false,
                [&] (auto&& emit) {
                    for (int l=0; l<=L_max; ++l) {
                        const int components = 2*l+1;
                        // The tile's rows of the m0 slab run contiguously
                        // from the tile's first row (rows are [node][m]);
                        // the h1 output is the same rows of the graph-sized
                        // slab, so it starts at the tile's global row and
                        // strides the graph.
                        Matrix input(foundation_pipeline_m0.data()
                            +angular_layout.offset(
                                l, gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(gemm_row_end-gemm_row_begin)
                                *components,
                            foundation_stage_topology.channels);
                        Matrix output(foundation_pipeline_h1.data()
                            +(num_interactions == 2 ? h1_layout : angular_layout)
                                .offset(l, num_interactions == 2
                                    ? gemm_row_begin
                                    : gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(gemm_row_end-gemm_row_begin)
                                *components,
                            foundation_stage_topology.channels);
                        Matrix weights(H1_weights.data()
                            +static_cast<std::size_t>(l)*foundation_stage_topology.channels
                                *foundation_stage_topology.channels,
                            foundation_stage_topology.channels, foundation_stage_topology.channels);
                        emit(input, weights, output);
                    }
                }, true);
        };
        const auto gemm_h1_reverse = [&] {
            run_foundation_gemm(
                "Foundation pipeline H1 reverse GEMM", false,
                [&] (auto&& emit) {
                    for (int l=0; l<=L_max; ++l) {
                        const int components = 2*l+1;
                        // The adjoint input is the graph-sized h1_adj at the
                        // tile's global rows; the m0_adj output is the
                        // tile's own slab as in the forward leg.
                        Matrix input(foundation_pipeline_h1_adj.data()
                            +(num_interactions == 2 ? h1_layout : angular_layout)
                                .offset(l, num_interactions == 2
                                    ? gemm_row_begin
                                    : gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(gemm_row_end-gemm_row_begin)
                                *components,
                            foundation_stage_topology.channels);
                        Matrix output(foundation_pipeline_m0_adj.data()
                            +angular_layout.offset(
                                l, gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(gemm_row_end-gemm_row_begin)
                                *components,
                            foundation_stage_topology.channels);
                        Matrix weights(H1_weights_trans.data()
                            +static_cast<std::size_t>(l)*foundation_stage_topology.channels
                                *foundation_stage_topology.channels,
                            foundation_stage_topology.channels, foundation_stage_topology.channels);
                        emit(input, weights, output);
                    }
                }, true);
        };
        // MACEField staged H1 legs. The field-free route above fuses C = P*U
        // into one per-slab GEMM; a field model needs the split
        // S0 = M0*P_l, S1 = S0 + field, S2 = S1*U_l because its readout input
        // is P*M0 + field, which no map on M0 alone can represent.
        const auto field_coupling_tables = [&] {
            return symmetrix::mace_h1::FieldCouplingTables<Precision>{
                .field_entry_input_lm = field_entry_input_lm,
                .field_entry_component = field_entry_component,
                .field_entry_output_lm = field_entry_output_lm,
                .field_entry_path = field_entry_path,
                .field_component_entry_offsets = field_component_entry_offsets,
                .field_component_entries = field_component_entries,
                .field_entry_coefficient = field_entry_coefficient,
                .num_field_angular_entries = num_field_angular_entries};
        };
        const auto field_path_tables = [&] {
            return symmetrix::mace_h1::FieldPathTables<Precision>{
                .field_path_matrix = field_path_matrix,
                .field_path_up_matrix = field_path_up_matrix,
                .num_field_paths = num_field_paths};
        };
        const auto h1_slab_index = [&] (Precision* base) {
            return symmetrix::mace_h1::H1SlabIndex<Precision>{
                base, angular_layout};
        };
        const auto run_h1_slab_gemm = [&] (
                const char* label, Precision* input, Precision* weights,
                Precision* output) {
            run_foundation_gemm(
                label, false,
                [&] (auto&& emit) {
                    const std::size_t channels =
                        static_cast<std::size_t>(
                            foundation_stage_topology.channels);
                    for (int l=0; l<=L_max; ++l) {
                        const int components = 2*l+1;
                        const std::size_t rows =
                            static_cast<std::size_t>(num_nodes)*components;
                        Matrix slab_input(
                            input+angular_layout.slab_offset(l), rows,
                            channels);
                        Matrix slab_output(
                            output+angular_layout.slab_offset(l), rows,
                            channels);
                        Matrix slab_weights(
                            weights+static_cast<std::size_t>(l)*channels*channels,
                            channels, channels);
                        emit(slab_input, slab_weights, slab_output);
                    }
                }, true);
        };
        const auto gemm_h1_product_forward = [&] {
            run_h1_slab_gemm(
                "Foundation pipeline H1 product forward GEMM",
                foundation_pipeline_m0.data(), H1_product_weights.data(),
                has_field_coupling ? foundation_pipeline_h1_pre_field.data()
                                   : foundation_pipeline_h1_pre_linear_up.data());
        };
        const auto add_h1_residual = [&] {
            const auto target = h1_slab_index(
                single_layer_readout ? foundation_pipeline_h1.data()
                                     : foundation_pipeline_h1_pre_linear_up.data());
            const auto residual = single_layer_readout
                ? H1_first_residual_fused_weights : H1_first_residual_weights;
            const auto types = execution_prepared_node_types;
            const auto permutation = foundation_pipeline_row_to_node;
            const int channels = num_channels;
            const int components = num_LM;
            Kokkos::parallel_for(
                "Foundation pipeline H1 first residual",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*components*channels),
                KOKKOS_LAMBDA (const std::size_t index) {
                    const int channel = index%channels;
                    const int lm = (index/channels)%components;
                    const int row = index/channels/components;
                    target(row, lm, channel) +=
                        residual(types(permutation(row)), lm, channel);
                });
        };
        const auto compute_h1_field = [&] {
            const std::size_t channels = static_cast<std::size_t>(
                foundation_stage_topology.channels);
            const std::size_t path_stride =
                static_cast<std::size_t>(
                    foundation_pipeline_workspace_capacity_nodes)
                *static_cast<std::size_t>(2*L_max+1)*channels;
            // The field addition is additive on the pre-field product: start
            // the target slab from S0 = M0*P_l, then add each path's
            // angular-mixed channel GEMM temp Z_p = S0(l_in) @ M_p.
            const auto pre_field = foundation_pipeline_h1_pre_field;
            const auto pre_linear_up = foundation_pipeline_h1_pre_linear_up;
            const std::size_t slab_count =
                static_cast<std::size_t>(num_nodes)
                *static_cast<std::size_t>(num_LM)*channels;
            Kokkos::parallel_for(
                "Foundation pipeline field identity term",
                Kokkos::RangePolicy<
                    Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0, slab_count),
                KOKKOS_LAMBDA (const std::size_t index) {
                    pre_linear_up(index) = pre_field(index);
                });
            run_foundation_gemm(
                "Foundation pipeline field H1 forward GEMM", false,
                [&] (auto&& emit) {
                    for (int path=0; path<num_field_paths; ++path) {
                        const int l_in = field_path_input_l[
                            static_cast<std::size_t>(path)];
                        const std::size_t rows =
                            static_cast<std::size_t>(num_nodes)*(2*l_in+1);
                        Matrix input(
                            foundation_pipeline_h1_pre_field.data()
                                +angular_layout.slab_offset(l_in),
                            rows, channels);
                        Matrix output(
                            foundation_pipeline_field_z.data()
                                +static_cast<std::size_t>(path)*path_stride,
                            rows, channels);
                        Matrix weights(
                            field_path_matrix.data()
                                +static_cast<std::size_t>(path)
                                    *channels*channels,
                            channels, channels);
                        emit(input, weights, output);
                    }
                }, true);
            const auto coupling = field_coupling_tables();
            const auto path_tables = field_path_tables();
            for (int path=0; path<num_field_paths; ++path) {
                const int l_in = field_path_input_l[
                    static_cast<std::size_t>(path)];
                const int l_out = field_path_output_l[
                    static_cast<std::size_t>(path)];
                const std::size_t rows =
                    static_cast<std::size_t>(num_nodes)*(2*l_in+1);
                symmetrix::mace_h1::field_H1_compose_mix<Precision>(
                    execution_space, num_nodes, path, l_in, l_out,
                    foundation_stage_topology.channels,
                    Kokkos::View<const Precision*>(
                        foundation_pipeline_field_z.data()
                            +static_cast<std::size_t>(path)*path_stride,
                        rows*channels),
                    h1_slab_index(
                        foundation_pipeline_h1_pre_linear_up.data()),
                    electric_field, coupling, path_tables);
            }
        };
        const auto gemm_h1_linear_up_forward = [&] {
            run_h1_slab_gemm(
                "Foundation pipeline H1 linear up forward GEMM",
                foundation_pipeline_h1_pre_linear_up.data(),
                H1_linear_up_weights.data(),
                foundation_pipeline_h1.data());
        };
        // The readout stage reads packet field `m0`; copy S1 slab 0 there
        // before launch 4 so the readout and the H1->H2 skip see the
        // post-field pre-linear-up scalar block, mirroring the whole-model
        // h1_affine_M0_scalar stage output. m0's other shells are dead by then.
        const auto copy_h1_pre_linear_up_scalar_to_m0 = [&] {
            const auto source = foundation_pipeline_h1_pre_linear_up;
            const auto destination = foundation_pipeline_m0;
            const int count =
                num_nodes*foundation_stage_topology.channels;
            Kokkos::parallel_for(
                "Foundation pipeline readout pre-linear-up scalar",
                Kokkos::RangePolicy<
                    std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, count),
                KOKKOS_LAMBDA (const int index) {
                    destination(index) = source(index);
                });
        };
        const auto gemm_h1_linear_up_reverse = [&] {
            run_h1_slab_gemm(
                "Foundation pipeline H1 linear up reverse GEMM",
                foundation_pipeline_h1_adj.data(),
                H1_linear_up_weights_trans.data(),
                foundation_pipeline_h1_pre_adj.data());
        };
        // The readout's scalar adjoint belongs to S1, so add it into S1_adj
        // slab 0 and zero the packet field; otherwise m0_reverse would add
        // the same adjoint a second time.
        const auto inject_readout_scalar_adjoint = [&] {
            const auto destination = foundation_pipeline_h1_pre_adj;
            const auto source = foundation_pipeline_m0_scalar_adj;
            const int count =
                num_nodes*foundation_stage_topology.channels;
            Kokkos::parallel_for(
                "Foundation pipeline readout scalar adjoint injection",
                Kokkos::RangePolicy<
                    std::remove_cv_t<decltype(execution_space)>>(
                    execution_space, 0, count),
                KOKKOS_LAMBDA (const int index) {
                    destination(index) += source(index);
                    source(index) = Precision(0);
                });
        };
        const auto compute_h1_field_reverse = [&] {
            if (electric_field_adj.size() != 3)
                Kokkos::realloc(electric_field_adj, 3);
            const auto field_adjoint = electric_field_adj;
            const std::size_t channels = static_cast<std::size_t>(
                foundation_stage_topology.channels);
            const std::size_t path_stride =
                static_cast<std::size_t>(
                    foundation_pipeline_workspace_capacity_nodes)
                *static_cast<std::size_t>(2*L_max+1)*channels;
            const auto coupling = field_coupling_tables();
            const auto path_tables = field_path_tables();
            const auto adjoint_in = h1_slab_index(
                foundation_pipeline_h1_pre_adj.data());
            // 1. Angular mix of S1_adj into each path's source-channel temp.
            for (int path=0; path<num_field_paths; ++path) {
                const int l_in = field_path_input_l[
                    static_cast<std::size_t>(path)];
                const int l_out = field_path_output_l[
                    static_cast<std::size_t>(path)];
                const std::size_t rows =
                    static_cast<std::size_t>(num_nodes)*(2*l_in+1);
                symmetrix::mace_h1::field_H1_reverse_mix<Precision>(
                    execution_space, num_nodes, path, l_in, l_out,
                    foundation_stage_topology.channels, adjoint_in,
                    Kokkos::View<Precision*>(
                        foundation_pipeline_field_adj_z.data()
                            +static_cast<std::size_t>(path)*path_stride,
                        rows*channels),
                    electric_field, coupling, path_tables);
            }
            // 2. Field-adjoint contraction against the forward temps. This
            // runs before step 3, which reuses Z_p as the reverse GEMM
            // destination, and before the in-place copy-out rewrites S1_adj.
            const auto field_partial =
                foundation_pipeline_field_adjoint_partial;
            const bool segmented_field = factorized_prepared_geometry_segmented;
            if (segmented_field) {
                const std::size_t row_adj_entries =
                    3*static_cast<std::size_t>(num_nodes);
                if (foundation_pipeline_field_row_adj.extent(0) < row_adj_entries)
                    Kokkos::realloc(
                        Kokkos::WithoutInitializing,
                        foundation_pipeline_field_row_adj, row_adj_entries);
                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_field_row_adj,
                        Kokkos::make_pair(std::size_t(0), row_adj_entries)),
                    0.0);
            }
            const auto row_field_adj = foundation_pipeline_field_row_adj;
            const int num_entries = coupling.num_field_angular_entries;
            const int num_ch = foundation_stage_topology.channels;
            for (int path=0; path<num_field_paths; ++path) {
                const int l_in = field_path_input_l[
                    static_cast<std::size_t>(path)];
                const int l_out = field_path_output_l[
                    static_cast<std::size_t>(path)];
                const std::size_t rows =
                    static_cast<std::size_t>(num_nodes)*(2*l_in+1);
                const Kokkos::View<const Precision*> path_z(
                    foundation_pipeline_field_z.data()
                        +static_cast<std::size_t>(path)*path_stride,
                    rows*channels);
                symmetrix::mace_h1::field_H1_field_adjoint_reduce<Precision>(
                    execution_space, num_nodes, path, l_in, l_out,
                    foundation_stage_topology.channels, adjoint_in,
                    path_z,
                    electric_field, coupling, path_tables,
                    Kokkos::View<double*>(
                        field_partial.data()
                            +static_cast<std::size_t>(3*path), 3));
                if (segmented_field && num_nodes > 0) {
                    const int input_components = 2*l_in+1;
                    const int output_components = 2*l_out+1;
                    const int input_lm_offset = l_in*l_in;
                    const int output_lm_offset = l_out*l_out;
                    Kokkos::parallel_for(
                        "Foundation pipeline field per-row adjoint",
                        Kokkos::RangePolicy<
                            Kokkos::DefaultExecutionSpace>(
                            execution_space, 0, num_nodes),
                        KOKKOS_LAMBDA (const int row_idx) {
                            double local[3] = {0.0, 0.0, 0.0};
                            for (int input_m=0; input_m<input_components; ++input_m) {
                                const int input_lm = input_lm_offset+input_m;
                                const std::size_t z_row =
                                    static_cast<std::size_t>(row_idx)
                                        *static_cast<std::size_t>(input_components)
                                    +static_cast<std::size_t>(input_m);
                                for (int output_m=0; output_m<output_components; ++output_m) {
                                    const int output_lm = output_lm_offset+output_m;
                                    double dot = 0.0;
                                    for (int c=0; c<num_ch; ++c)
                                        dot += static_cast<double>(
                                                adjoint_in(row_idx, output_lm, c))
                                            *static_cast<double>(path_z(
                                                z_row*static_cast<std::size_t>(num_ch)
                                                +static_cast<std::size_t>(c)));
                                    for (int entry=0; entry<num_entries; ++entry) {
                                        if (coupling.field_entry_path(entry) != path)
                                            continue;
                                        if (coupling.field_entry_input_lm(entry) != input_lm)
                                            continue;
                                        if (coupling.field_entry_output_lm(entry) != output_lm)
                                            continue;
                                        local[coupling.field_entry_component(entry)] +=
                                            static_cast<double>(
                                                coupling.field_entry_coefficient(entry))
                                            *dot;
                                    }
                                }
                            }
                            for (int comp=0; comp<3; ++comp)
                                row_field_adj(3*row_idx+comp) += local[comp];
                        });
                }
            }
            // 3. adj_Z_p @ M_p^T. The product goes into Z_p, which step 2
            // made free, so paths that share an input rank accumulate through
            // step 4 instead of overwriting one another.
            run_foundation_gemm(
                "Foundation pipeline field H1 reverse GEMM", false,
                [&] (auto&& emit) {
                    for (int path=0; path<num_field_paths; ++path) {
                        const int l_in = field_path_input_l[
                            static_cast<std::size_t>(path)];
                        const std::size_t rows =
                            static_cast<std::size_t>(num_nodes)*(2*l_in+1);
                        Matrix input(
                            foundation_pipeline_field_adj_z.data()
                                +static_cast<std::size_t>(path)*path_stride,
                            rows, channels);
                        Matrix output(
                            foundation_pipeline_field_z.data()
                                +static_cast<std::size_t>(path)*path_stride,
                            rows, channels);
                        Matrix weights(
                            field_path_matrix_trans.data()
                                +static_cast<std::size_t>(path)
                                    *channels*channels,
                            channels, channels);
                        emit(input, weights, output);
                    }
                }, true);
            // 4. adjoint_out = adjoint_in + sum_p pushback, then the legacy
            // in-place copy back into S1_adj.
            const auto pre_adj = foundation_pipeline_h1_pre_adj;
            const auto pre_product_adj =
                foundation_pipeline_h1_pre_product_adj;
            const std::size_t slab_count =
                static_cast<std::size_t>(num_nodes)
                *static_cast<std::size_t>(num_LM)*channels;
            Kokkos::parallel_for(
                "Foundation pipeline field adjoint identity",
                Kokkos::RangePolicy<
                    Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0, slab_count),
                KOKKOS_LAMBDA (const std::size_t index) {
                    pre_product_adj(index) = pre_adj(index);
                });
            for (int path=0; path<num_field_paths; ++path) {
                const int l_in = field_path_input_l[
                    static_cast<std::size_t>(path)];
                const int input_components = 2*l_in+1;
                const int input_lm_offset = l_in*l_in;
                const std::size_t count =
                    static_cast<std::size_t>(num_nodes)
                    *static_cast<std::size_t>(input_components)*channels;
                const Precision* z = foundation_pipeline_field_z.data()
                    +static_cast<std::size_t>(path)*path_stride;
                const auto pushback_index = h1_slab_index(
                    foundation_pipeline_h1_pre_product_adj.data());
                Kokkos::parallel_for(
                    "Foundation pipeline field pushback",
                    Kokkos::RangePolicy<
                        Kokkos::DefaultExecutionSpace,
                        Kokkos::IndexType<std::size_t>>(
                        execution_space, 0, count),
                    KOKKOS_LAMBDA (const std::size_t index) {
                        const std::size_t row = index/channels;
                        const std::size_t channel = index%channels;
                        const int node = static_cast<int>(row)
                            /input_components;
                        const int m_in = static_cast<int>(row)
                            %input_components;
                        pushback_index(node, input_lm_offset+m_in,
                            static_cast<int>(channel)) += z[index];
                    });
            }
            Kokkos::parallel_for(
                "Foundation pipeline field adjoint copy out",
                Kokkos::RangePolicy<
                    Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0, slab_count),
                KOKKOS_LAMBDA (const std::size_t index) {
                    pre_adj(index) = pre_product_adj(index);
                });
            // 5. Deterministic fixed-range sum of the per-path partials: every
            // range is fixed, the accumulator is double, and final() assigns
            // the three components.
            Kokkos::parallel_reduce(
                "Foundation pipeline field adjoint partial sum",
                Kokkos::RangePolicy<
                    Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_field_paths)),
                FieldAdjointPartialSumReducer{field_partial, field_adjoint});
        };
        const auto gemm_h1_product_reverse = [&] {
            run_h1_slab_gemm(
                "Foundation pipeline H1 product reverse GEMM",
                has_field_coupling ? foundation_pipeline_h1_pre_product_adj.data()
                                   : foundation_pipeline_h1_pre_adj.data(),
                H1_product_weights_trans.data(),
                foundation_pipeline_m0_adj.data());
        };
        const auto gemm_a1_forward = [&] {
            run_foundation_gemm(
                "Foundation pipeline A1 forward GEMM", false,
                [&] (auto&& emit) {
                    for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
                        const int components = 2*l+1;
                        const int paths = phi_paths[l];
                        // phi1 and a1 are the slab's rows: the block spans
                        // the window's rows localized by the slab origin
                        // (the tile's own rows under the walk, whatever type
                        // groups they straddle; the window's global rows
                        // under a declared window; the graph's rows under
                        // the full window).
                        Matrix input(foundation_pipeline_phi1.data()
                            +phi1_layout.offset(l,
                                gemm_row_begin-gemm_slab_base, 0, 0, 0),
                            static_cast<std::size_t>(
                                gemm_row_end-gemm_row_begin)*components,
                            paths*foundation_stage_topology.channels);
                        Matrix output(foundation_pipeline_a1.data()
                            +angular_layout.offset(l,
                                gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(
                                gemm_row_end-gemm_row_begin)*components,
                            foundation_stage_topology.channels);
                        emit(input, A1_weights(l), output);
                    }
                }, a1_gemm_batched);
        };
        const auto gemm_a1_reverse = [&] {
            run_foundation_gemm(
                "Foundation pipeline A1 reverse GEMM", !a1_gemm_batched,
                [&] (auto&& emit) {
                    for (int l=0; l<foundation_stage_topology.edge_orders; ++l) {
                        const int components = 2*l+1;
                        const int paths = phi_paths[l];
                        // a1_adj and phi1_adj are the slab's rows, as in
                        // the forward leg: the window's rows localized by
                        // the slab origin.
                        Matrix input(foundation_pipeline_a1_adj.data()
                            +angular_layout.offset(l,
                                gemm_row_begin-gemm_slab_base, 0, 0),
                            static_cast<std::size_t>(
                                gemm_row_end-gemm_row_begin)*components,
                            foundation_stage_topology.channels);
                        Matrix output(foundation_pipeline_phi1_adj.data()
                            +phi1_layout.offset(l,
                                gemm_row_begin-gemm_slab_base, 0, 0, 0),
                            static_cast<std::size_t>(
                                gemm_row_end-gemm_row_begin)*components,
                            paths*foundation_stage_topology.channels);
                        if (a1_gemm_batched
                                || declined_gemm_policy
                                    == FoundationGemmPolicy::KokkosTile)
                            emit(input, A1_weights_trans(l), output);
                        else
                            emit(input, A1_weights(l), output);
                    }
                }, a1_gemm_batched);
        };

        // Shared packet builder: production supplies member-backed storage.
        FoundationPipelinePacketStorage packet_storage;
        packet_storage.nodes = num_nodes;
        packet_storage.candidate_edges = num_edges;
        packet_storage.edge_capacity =
            static_cast<std::int64_t>(foundation_pipeline_workspace_capacity_edges);
        packet_storage.node_capacity =
            static_cast<std::int64_t>(foundation_pipeline_workspace_capacity_nodes);
        packet_storage.types = static_cast<std::int32_t>(atomic_numbers_host.size());
        packet_storage.active_types = num_active_types;
        packet_storage.basis_width = foundation_stage_topology.r0_basis;
        // Every scalar-typed arena slot below is Precision, and the ABI
        // header types them by this word.
        packet_storage.scalar_size = sizeof(Precision);
        packet_storage.r0_intervals =
            compact_radial_model->num_spline_points("R0")-1;
        packet_storage.r1_intervals = num_interactions == 1
            ? 0 : compact_radial_model->num_spline_points("R1")-1;
        packet_storage.r0_h = compact_radial_model->spline_h("R0");
        packet_storage.r0_min = compact_radial_model->spline_min();
        packet_storage.r1_h = num_interactions == 1
            ? 0.0 : compact_radial_model->spline_h("R1");
        packet_storage.r1_min = compact_radial_model->spline_min();
        packet_storage.cutoff = r_cut;
        packet_storage.readout_scale = foundation_readout_mlp_scale;
        packet_storage.phi_components_per_node =
            foundation_pipeline_phi_components_per_node;
        using FD = FoundationDynamicField;
        const auto assign_view = [&] (const FD field, const void* pointer,
                                      const std::size_t elements) {
            const std::size_t index = static_cast<std::size_t>(field);
            packet_storage.data[index] = const_cast<void*>(pointer);
            packet_storage.allocation_elements[index] = elements;
        };
        // Tile window (the version-7 fields): the evaluator's window rides
        // every launch packet. The active compact edge count resolves the
        // edge extent (one host mirror of receiver_offsets per evaluation);
        // a partial window additionally hands the packet build the mirror
        // itself so it can refuse an edge window that reaches outside the
        // row window.
        packet_storage.window_row_begin = distributed_owned_only
            ? 0 : foundation_pipeline_tile_row_begin;
        packet_storage.window_row_count = distributed_owned_only
            ? static_cast<std::int64_t>(execution_prepared_owned_receivers)
            : foundation_pipeline_tile_row_count;
        packet_storage.window_edge_begin = distributed_owned_only
            ? 0 : foundation_pipeline_tile_edge_begin;
        packet_storage.window_edge_count = distributed_owned_only
            ? foundation_pipeline_active_compact_edges
            : foundation_pipeline_tile_edge_count;
        // Slab origin (ABI 8): the discriminator is the file's established
        // one — tile slabs are in use only when a window is declared and
        // the carving published a row capacity (only the walk's fills keep
        // it set). The tiled walk's launches carry their tile's window as
        // the slab; every other launch — the full regular route and a
        // declared window over whole-graph slabs — carries (0, -1, 0),
        // which resolves to the whole graph.
        const bool packet_slab_windowed = foundation_pipeline_tile_row_count > 0
            && foundation_pipeline_tile_row_capacity > 0;
        packet_storage.slab_row_begin = packet_slab_windowed
            ? foundation_pipeline_tile_row_begin : 0;
        packet_storage.slab_rows = packet_slab_windowed
            ? foundation_pipeline_tile_row_count : -1;
        packet_storage.slab_edge_begin = packet_slab_windowed
            ? foundation_pipeline_tile_edge_begin : 0;
        // The whole-graph compact edge count was published once when the
        // stream's receiver-offset kernel ran, and a carved tile window
        // hands the carving's tile slice (the tile's own offsets, indexed
        // from its first row) instead of mirroring the graph offsets here.
        packet_storage.active_compact_edges =
            foundation_pipeline_active_compact_edges;
        if (packet_storage.window_row_count >= 0
            || packet_storage.window_edge_count >= 0
            || packet_storage.window_row_begin != 0
            || packet_storage.window_edge_begin != 0) {
            if (foundation_pipeline_tile_offsets_host.empty()) {
                // A declared window without a carving (the regular route's
                // seam) is served the graph's own receiver offsets with row
                // base 0: the packet build validates the window against the
                // same global rows the stage bodies walk. The mirror is
                // cached per stream-offsets generation, so the copy and
                // fence are once per evaluation, not per launch.
                if (foundation_pipeline_graph_offsets_host.empty()
                    || foundation_pipeline_graph_offsets_generation
                        != foundation_pipeline_stream_offsets_epoch) {
                    auto graph_offsets_host = Kokkos::create_mirror_view(
                        Kokkos::HostSpace(),
                        foundation_pipeline_receiver_offsets);
                    Kokkos::deep_copy(factorized_execution_space,
                        graph_offsets_host,
                        foundation_pipeline_receiver_offsets);
                    factorized_execution_space.fence(
                        "Foundation graph receiver offsets");
                    foundation_pipeline_graph_offsets_host.assign(
                        graph_offsets_host.data(),
                        graph_offsets_host.data()+num_nodes+1);
                    foundation_pipeline_graph_offsets_generation =
                        foundation_pipeline_stream_offsets_epoch;
                }
                packet_storage.window_receiver_offsets_host =
                    foundation_pipeline_graph_offsets_host.data();
                packet_storage.window_receiver_offsets_row_base = 0;
            } else {
                packet_storage.window_receiver_offsets_host =
                    foundation_pipeline_tile_offsets_host.data();
                packet_storage.window_receiver_offsets_row_base =
                    packet_storage.window_row_begin;
            }
        }
        assign_view(FD::row_to_node, foundation_pipeline_row_to_node.data(),
            foundation_pipeline_row_to_node.extent(0));
        assign_view(FD::node_to_row, foundation_pipeline_node_to_row.data(),
            foundation_pipeline_node_to_row.extent(0));
        assign_view(FD::node_types, execution_prepared_node_types.data(),
            execution_prepared_node_types.extent(0));
        assign_view(FD::type_to_active, type_to_active.data(),
            type_to_active.extent(0));
        assign_view(FD::receiver_offsets, foundation_pipeline_receiver_offsets.data(),
            foundation_pipeline_receiver_offsets.extent(0));
        assign_view(FD::neighbor_offsets, foundation_pipeline_neighbor_offsets.data(),
            foundation_pipeline_neighbor_offsets.extent(0));
        assign_view(FD::neigh_indices, foundation_pipeline_active_neigh_indices.data(),
            foundation_pipeline_active_neigh_indices.extent(0));
        assign_view(FD::source_rows, foundation_pipeline_source_rows.data(),
            foundation_pipeline_source_rows.extent(0));
        assign_view(FD::pair_types, foundation_pipeline_pair_types.data(),
            foundation_pipeline_pair_types.extent(0));
        assign_view(FD::original_edges, foundation_pipeline_original_edges.data(),
            foundation_pipeline_original_edges.extent(0));
        // Null pointers mean unity: bound only while alchemical weights are
        // active, so every unweighted stage runs its previous code path.
        const bool packet_weights = alchemical_weights_active();
        assign_view(FD::edge_weights,
            packet_weights && foundation_pipeline_edge_weights.extent(0) > 0
                ? foundation_pipeline_edge_weights.data() : nullptr,
            packet_weights ? foundation_pipeline_edge_weights.extent(0) : 0);
        assign_view(FD::node_weights,
            packet_weights ? foundation_pipeline_node_weights.data() : nullptr,
            packet_weights ? foundation_pipeline_node_weights.extent(0) : 0);
        assign_view(FD::geometry, foundation_pipeline_geometry.data(),
            foundation_pipeline_geometry.extent(0));
        assign_view(
            FD::r0_spline_intervals,
            foundation_pipeline_r0_spline_intervals.data(),
            foundation_pipeline_r0_spline_intervals.extent(0));
        assign_view(
            FD::r0_spline_coordinates,
            foundation_pipeline_r0_spline_coordinates.data(),
            foundation_pipeline_r0_spline_coordinates.extent(0));
        assign_view(
            FD::r1_spline_intervals,
            foundation_pipeline_r1_spline_intervals.data(),
            foundation_pipeline_r1_spline_intervals.extent(0));
        assign_view(
            FD::r1_spline_coordinates,
            foundation_pipeline_r1_spline_coordinates.data(),
            foundation_pipeline_r1_spline_coordinates.extent(0));
        assign_view(FD::directed_forces, foundation_pipeline_directed_forces.data(),
            foundation_pipeline_directed_forces.extent(0));
        assign_view(FD::phi0, foundation_pipeline_phi0.data(),
            foundation_pipeline_phi0.extent(0));
        assign_view(FD::a0, foundation_pipeline_a0.data(),
            foundation_pipeline_a0.extent(0));
        assign_view(FD::m0, foundation_pipeline_m0.data(),
            foundation_pipeline_m0.extent(0));
        assign_view(FD::h1, foundation_pipeline_h1.data(),
            foundation_pipeline_h1.extent(0));
        assign_view(FD::phi1, foundation_pipeline_phi1.data(),
            foundation_pipeline_phi1.extent(0));
        assign_view(FD::a1, foundation_pipeline_a1.data(),
            foundation_pipeline_a1.extent(0));
        assign_view(FD::m1, foundation_pipeline_m1.data(),
            foundation_pipeline_m1.extent(0));
        assign_view(FD::phi0_adj, foundation_pipeline_phi0_adj.data(),
            foundation_pipeline_phi0_adj.extent(0));
        assign_view(FD::a0_adj, foundation_pipeline_a0_adj.data(),
            foundation_pipeline_a0_adj.extent(0));
        assign_view(FD::m0_adj, foundation_pipeline_m0_adj.data(),
            foundation_pipeline_m0_adj.extent(0));
        assign_view(FD::h1_adj, foundation_pipeline_h1_adj.data(),
            foundation_pipeline_h1_adj.extent(0));
        assign_view(FD::phi1_adj, foundation_pipeline_phi1_adj.data(),
            foundation_pipeline_phi1_adj.extent(0));
        assign_view(FD::a1_adj, foundation_pipeline_a1_adj.data(),
            foundation_pipeline_a1_adj.extent(0));
        assign_view(FD::m1_adj, foundation_pipeline_m1_adj.data(),
            foundation_pipeline_m1_adj.extent(0));
        assign_view(FD::m0_scalar_adj, foundation_pipeline_m0_scalar_adj.data(),
            foundation_pipeline_m0_scalar_adj.extent(0));
        assign_view(FD::density_dot0, foundation_pipeline_density_dot0.data(),
            foundation_pipeline_density_dot0.extent(0));
        assign_view(FD::density_dot1, foundation_pipeline_density_dot1.data(),
            foundation_pipeline_density_dot1.extent(0));
        assign_view(FD::inverse_density0, foundation_pipeline_inverse_density0.data(),
            foundation_pipeline_inverse_density0.extent(0));
        assign_view(FD::inverse_density1, foundation_pipeline_inverse_density1.data(),
            foundation_pipeline_inverse_density1.extent(0));
        assign_view(FD::node_energies, node_energies.data(),
            node_energies.extent(0));
        const auto packet = build_foundation_pipeline_packet(
            packet_storage, foundation_pipeline_read_only_tables());
        // Only the h1 adjoints accumulate (R1 reverse atomics) and receive an
        // explicit stream-ordered zero initialization in reverse_begin. Every
        // other adjoint and density-dot slab has a proven complete first writer.
#if defined(KOKKOS_ENABLE_CUDA)
        void* stream = reinterpret_cast<void*>(execution_space.cuda_stream());
#elif defined(KOKKOS_ENABLE_HIP)
        void* stream = reinterpret_cast<void*>(execution_space.hip_stream());
#else
        // Host module launches take no stream; entry points are plain calls.
        void* stream = nullptr;
#endif
        const auto launch = [&] (const int stage) {
            // The module's own declaration picks the launch seam: a stage
            // whose kernel declares the evaluator's source-row index (the
            // deterministic r1_reverse device variant) receives the two
            // index arrays as kernel arguments after the packet.
            const auto& module = cursor->module(stage);
#ifdef KOKKOS_ENABLE_HIP
            if ((stage == 2 || stage == 6) && foundation_halo_exchange) {
                if (!distributed_owned_only || foundation_interior_rows <= 0
                    || foundation_interior_rows >= execution_prepared_owned_receivers
                    || module.foundation_stage_needs_source_row_index())
                    throw std::logic_error("Invalid distributed R1 overlap window");
                const auto launch_rows = [&](int first, int end) {
                    // Keep the global slab stride. Only the R1 row and
                    // compact edge ranges change within this transition.
                    const auto& offsets = foundation_pipeline_graph_offsets_host;
                    auto window = packet_storage;
                    window.window_row_begin = first;
                    window.window_row_count = end-first;
                    window.window_edge_begin = offsets.at(first);
                    window.window_edge_count = offsets.at(end)-offsets.at(first);
                    const auto slice = build_foundation_pipeline_packet(
                        window, foundation_pipeline_read_only_tables());
                    module.launch_foundation_stage(slice, stream,
                        {foundation_pipeline_phi1.extent(0),
                         foundation_pipeline_h1_adj.extent(0),
                         foundation_pipeline_directed_forces.extent(0),
                         foundation_pipeline_phi0.extent(0)});
                    ++foundation_pipeline_stage_launch_count;
                };
                const int split = foundation_interior_rows;
                const auto boundary = [&] {
                    launch_rows(split, execution_prepared_owned_receivers);
                };
                // Only boundary receivers touch remote H1 slots. Complete
                // their reverse contributions before sending any adjoints.
                const bool reverse = stage == 6;
                if (reverse) boundary();
                foundation_halo_exchange(reverse, [&] { launch_rows(0, split); });
                if (!reverse) boundary();
                return;
            }
#endif
            if (module.foundation_stage_needs_source_row_index()) {
                // The index is built under any loaded deterministic
                // variant, which is loaded before the first preparation
                // in every supported route; a module that needs the index
                // with the views empty is a selection and a preparation
                // that disagreed, so refuse by name.
                if (foundation_pipeline_source_row_offsets.extent(0) == 0
                    || foundation_pipeline_source_row_edges.extent(0) == 0)
                    throw std::logic_error(
                        "Foundation pipeline source-row index is empty "
                        "while a stage requires it: the index is built "
                        "only when execution_deterministic selects a "
                        "deterministic reverse variant.");
                module.launch_foundation_stage_with_source_row_index(
                    packet, stream,
                    foundation_pipeline_source_row_offsets.data(),
                    foundation_pipeline_source_row_edges.data());
            }
            else
                module.launch_foundation_stage(packet, stream,
                    {foundation_pipeline_phi1.extent(0),
                     foundation_pipeline_h1_adj.extent(0),
                     foundation_pipeline_directed_forces.extent(0),
                     foundation_pipeline_phi0.extent(0)});
            ++foundation_pipeline_stage_launch_count;
        };
        const auto transition = [&] (const char* name, auto&& body) {
            if (cursor->selected(name)) {
                body();
                cursor->finish_transition(name);
            }
        };
        const auto launch_transition = [&] (const char* name, const int stage) {
            transition(name, [&] {
                // Mark before the native launch: a failed or partially
                // launched stage can never be swapped around afterwards.
                cursor->mark_stage_consumed(stage);
                launch(stage);
                // Identity evidence follows a completed launch, not an
                // attempt: a throwing launch never updates it.
                cursor->record_stage_launch(stage);
                cursor->record_stage(stage);
            });
        };
        if (num_interactions == 1) {
            launch_transition("r0_forward", 0);
            transition("gemm_r0_forward", gemm_r0_forward);
            launch_transition("m0_forward", 1);
            transition("gemm_h1_forward", [&] {
                gemm_h1_forward();
                if (first_interaction_residual)
                    add_h1_residual();
            });
            launch_transition("readout", 4);
            transition("gemm_h1_reverse", gemm_h1_reverse);
            launch_transition("m0_reverse", 7);
            transition("gemm_r0_reverse", gemm_r0_reverse);
            launch_transition("r0_reverse", 8);
        } else {
            launch_transition("r0_forward", 0);
            transition("gemm_r0_forward", gemm_r0_forward);
            launch_transition("m0_forward", 1);
            if (has_field_coupling) {
                transition("gemm_h1_product_forward", gemm_h1_product_forward);
                transition("field_composition", compute_h1_field);
                transition("gemm_h1_linear_up_forward", gemm_h1_linear_up_forward);
            } else if (first_interaction_residual) {
                transition("gemm_h1_forward", [&] {
                    gemm_h1_product_forward();
                    add_h1_residual();
                    gemm_h1_linear_up_forward();
                    copy_h1_pre_linear_up_scalar_to_m0();
                });
            } else {
                transition("gemm_h1_forward", gemm_h1_forward);
            }
            launch_transition("r1_forward", 2);
            transition("gemm_a1_forward", gemm_a1_forward);
            launch_transition("m1_forward", 3);
            if (has_field_coupling)
                transition("readout_scalar_forward", copy_h1_pre_linear_up_scalar_to_m0);
            launch_transition("readout", 4);
            transition("reverse_begin", [&] {
                // LES reads both primal slabs and seeds both adjoints. Do
                // this before h1_adj can alias m0 and m1_reverse consumes
                // m1_adj. These hooks are empty for standard MACE.
                prepare_model_readouts(num_nodes);
                evaluate_model_after_readouts(num_nodes);
                Kokkos::deep_copy(execution_space, foundation_pipeline_h1_adj,
                    Precision(0));
            });
            launch_transition("m1_reverse", 5);
            transition("gemm_a1_reverse", gemm_a1_reverse);
            launch_transition("r1_reverse", 6);
            if (has_field_coupling) {
                transition("gemm_h1_linear_up_reverse", gemm_h1_linear_up_reverse);
                transition("readout_scalar_adjoint_injection",
                    inject_readout_scalar_adjoint);
                transition("field_reverse", compute_h1_field_reverse);
                transition("gemm_h1_product_reverse", gemm_h1_product_reverse);
            } else if (first_interaction_residual) {
                // Species are fixed. The residual contributes an identity
                // derivative between the two transposed projections.
                transition("gemm_h1_reverse", [&] {
                    gemm_h1_linear_up_reverse();
                    inject_readout_scalar_adjoint();
                    gemm_h1_product_reverse();
                });
            } else {
                transition("gemm_h1_reverse", gemm_h1_reverse);
            }
            launch_transition("m0_reverse", 7);
            transition("gemm_r0_reverse", gemm_r0_reverse);
            launch_transition("r0_reverse", 8);
        }
        transition("finalize", [&] {
        ++foundation_pipeline_launch_count;
#if defined(KOKKOS_ENABLE_CUDA) && defined(KOKKOS_ARCH_AMPERE80)
        if constexpr (std::is_same_v<Precision, float>) {
            if (symmetrix::foundation_fp16x3::enabled()
                    && foundation_fused_gemm_status.extent(0) != 0
                    && foundation_fused_gemm_status_host.extent(0) != 0) {
                if constexpr (std::is_same_v<
                        std::remove_cvref_t<decltype(execution_space)>,
                        Kokkos::Cuda>) {
                    const cudaError_t copy_status = cudaMemcpyAsync(
                        foundation_fused_gemm_status_host.data(),
                        foundation_fused_gemm_status.data(),
                        sizeof(int), cudaMemcpyDeviceToHost,
                        execution_space.cuda_stream());
                    if (copy_status != cudaSuccess)
                        throw std::runtime_error(
                            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 "
                            "GEMM status readback failed: "
                            + std::string(cudaGetErrorString(copy_status)));
                }
            }
        }
#endif
        // The tiled walk folds each tile's forces and stress inside its own
        // pass (fold_foundation_pipeline_tile), so the finalize keeps only
        // its once-only bookkeeping here; every other route keeps the
        // whole-graph fold it always ran.
        const bool folds_done_per_tile = foundation_pipeline_tiled_walk_folds;
        if (!folds_done_per_tile) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        // Eager atom-force finalization: atom_forces is allocated and
        // stream-ordered zeroed here, and the raw warp kernel below owns both
        // the density coordinate reverse (A0/A1 derivative scales combined
        // into one compact-force update) and the source/receiver force
        // reduction, replacing the separate density pass and the deferred
        // compact atom-force reduce for direct foundation evaluations.
        // Ghost sources scatter into their own feature rows, so the buffer
        // spans every feature node while the launch keeps one warp group per
        // receiver row.
        const std::size_t force_rows = 3*static_cast<std::size_t>(
            std::max(execution_prepared_num_feature_nodes, num_nodes));
        if (atom_forces.extent(0) != force_rows)
            Kokkos::realloc(atom_forces, force_rows);
        Kokkos::deep_copy(execution_space, atom_forces, 0.0);
        const int force_receivers = distributed_owned_only
            ? execution_prepared_owned_receivers : num_nodes;
        if (force_receivers > 0) {
            const std::size_t force_threads =
                32*static_cast<std::size_t>(force_receivers);
            const unsigned force_grid = static_cast<unsigned>(
                (force_threads + foundation_pipeline_force_block_threads - 1)
                    / foundation_pipeline_force_block_threads);
            // The ordered finalize is selected here, from what this
            // evaluator loaded: a reverse-stage module whose artifact id
            // (stage:variant, the identity the bundle manifest records)
            // names the deterministic variant; the evaluator's accessor
            // names the two reverse-radial slots and the spelling once. A
            // session that selected no deterministic variant keeps the
            // kernel and its launch below exactly as they are.
            const bool ordered_finalize =
                foundation_pipeline_deterministic_variant_loaded();
            // The ordered path is two stream-ordered launches: the density
            // corrections first (each compact edge corrected exactly once by
            // its receiver row's warp, as today), then the ordered
            // accumulate, which reads the corrected compact forces only
            // after the correction launch completed — no ordering between
            // warps of one launch is needed.
            const auto launch_ordered_forces = [&] (auto stream) {
                foundation_pipeline_forces_correction_kernel<Precision><<<
                    force_grid,
                    foundation_pipeline_force_block_threads,
                    0,
                    stream>>>(
                    foundation_pipeline_row_to_node.data(),
                    foundation_pipeline_receiver_offsets.data(),
                    foundation_pipeline_pair_types.data(),
                    foundation_pipeline_geometry.data(),
                    foundation_pipeline_r0_spline_intervals.data(),
                    foundation_pipeline_r0_spline_coordinates.data(),
                    foundation_pipeline_r1_spline_intervals.data(),
                    foundation_pipeline_r1_spline_coordinates.data(),
                    A0_splines,
                    A1_splines,
                    foundation_pipeline_density_dot0.data(),
                    foundation_pipeline_density_dot1.data(),
                    foundation_pipeline_inverse_density0.data(),
                    foundation_pipeline_inverse_density1.data(),
                    foundation_pipeline_directed_forces.data(),
                    A0_scaled,
                    A1_scaled,
                    alchemical_weights_active()
                        ? foundation_pipeline_edge_weights.data() : nullptr,
                    num_nodes);
                // One warp per atom_forces feature row.
                const std::size_t ordered_threads = 32*(force_rows/3);
                const unsigned ordered_grid = static_cast<unsigned>(
                    (ordered_threads + foundation_pipeline_force_block_threads - 1)
                        / foundation_pipeline_force_block_threads);
                foundation_pipeline_forces_ordered_kernel<Precision><<<
                    ordered_grid,
                    foundation_pipeline_force_block_threads,
                    0,
                    stream>>>(
                    foundation_pipeline_node_to_row.data(),
                    foundation_pipeline_receiver_offsets.data(),
                    foundation_pipeline_active_neigh_indices.data(),
                    foundation_pipeline_source_row_offsets.data(),
                    foundation_pipeline_source_row_edges.data(),
                    foundation_pipeline_directed_forces.data(),
                    atom_forces.data(),
                    num_nodes,
                    static_cast<int>(force_rows/3));
            };
            const auto launch_forces = [&] (auto stream) {
                foundation_pipeline_forces_kernel<Precision><<<
                    force_grid,
                    foundation_pipeline_force_block_threads,
                    0,
                    stream>>>(
                    foundation_pipeline_row_to_node.data(),
                    execution_prepared_receiver_feature_indices.data(),
                    foundation_pipeline_receiver_offsets.data(),
                    foundation_pipeline_active_neigh_indices.data(),
                    foundation_pipeline_pair_types.data(),
                    foundation_pipeline_geometry.data(),
                    foundation_pipeline_r0_spline_intervals.data(),
                    foundation_pipeline_r0_spline_coordinates.data(),
                    foundation_pipeline_r1_spline_intervals.data(),
                    foundation_pipeline_r1_spline_coordinates.data(),
                    A0_splines,
                    A1_splines,
                    foundation_pipeline_density_dot0.data(),
                    foundation_pipeline_density_dot1.data(),
                    foundation_pipeline_inverse_density0.data(),
                    foundation_pipeline_inverse_density1.data(),
                    foundation_pipeline_directed_forces.data(),
                    atom_forces.data(),
                    A0_scaled,
                    A1_scaled,
                    alchemical_weights_active()
                        ? foundation_pipeline_edge_weights.data() : nullptr,
                    force_receivers);
            };
#if defined(KOKKOS_ENABLE_CUDA)
            if constexpr (std::is_same_v<
                    std::remove_cvref_t<decltype(execution_space)>,
                    Kokkos::Cuda>) {
                if (ordered_finalize)
                    launch_ordered_forces(execution_space.cuda_stream());
                else
                    launch_forces(execution_space.cuda_stream());
                const cudaError_t force_launch_status = cudaPeekAtLastError();
                if (force_launch_status != cudaSuccess)
                    throw std::runtime_error(
                        std::string(
                            "Foundation pipeline force kernel launch failed: ")
                        + cudaGetErrorString(force_launch_status));
            }
#elif defined(KOKKOS_ENABLE_HIP)
            if constexpr (std::is_same_v<
                    std::remove_cvref_t<decltype(execution_space)>,
                    Kokkos::HIP>) {
                const auto& hip_prop = execution_space.hip_device_prop();
                const auto hip_caps =
                    symmetrix::execution::hip_target_capabilities(
                        normalize_hip_agent_target(hip_prop.gcnArchName)
                            .base_isa,
                        hip_prop.warpSize);
                const bool use_f32_forces =
                    std::is_same_v<Precision, float>
                    && !ordered_finalize
                    && !alchemical_weights_active()
                    && (!hip_caps.has_native_fp64
                        || !hip_caps.has_native_fp64_atomics);
                if (ordered_finalize) {
                    launch_ordered_forces(execution_space.hip_stream());
                } else if (use_f32_forces) {
                    if constexpr (std::is_same_v<Precision, float>) {
                        const auto stream = execution_space.hip_stream();
                        auto ensure_density_f32 = [&] (
                                const RadialFunctionSetKokkos<double>& sp,
                                Kokkos::View<float*>& cache,
                                const double*& src_key,
                                int& intervals_out) {
                            const int pairs = sp.edge_type_count();
                            const int intervals = sp.interval_count();
                            const int funcs = sp.function_count();
                            const double* ptr = sp.coefficient_data();
                            if (pairs <= 0 || intervals <= 0 || funcs <= 0
                                    || ptr == nullptr) {
                                intervals_out = 0;
                                return;
                            }
                            const std::size_t needed =
                                static_cast<std::size_t>(pairs)*intervals*4u;
                            if (src_key != ptr || cache.extent(0) != needed
                                    || intervals_out != intervals) {
                                if (cache.extent(0) != needed)
                                    Kokkos::realloc(cache, needed);
                                const unsigned blk = static_cast<unsigned>(
                                    (static_cast<std::size_t>(pairs)*intervals
                                     + 255u) / 256u);
                                foundation_pack_density_spline_f32_kernel<<<
                                    blk, 256u, 0, stream>>>(
                                    ptr, cache.data(), pairs, intervals, funcs);
                                src_key = ptr;
                                intervals_out = intervals;
                            }
                        };
                        if (A0_scaled)
                            ensure_density_f32(
                                A0_splines,
                                foundation_pipeline_a0_density_coeffs_f32,
                                foundation_pipeline_a0_density_coeffs_source,
                                foundation_pipeline_a0_density_intervals_f32);
                        if (A1_scaled)
                            ensure_density_f32(
                                A1_splines,
                                foundation_pipeline_a1_density_coeffs_f32,
                                foundation_pipeline_a1_density_coeffs_source,
                                foundation_pipeline_a1_density_intervals_f32);
                        if (foundation_pipeline_atom_forces_f32.extent(0)
                                != force_rows)
                            Kokkos::realloc(
                                foundation_pipeline_atom_forces_f32, force_rows);
                        if (force_rows > 0) {
                            const hipError_t memset_status = hipMemsetAsync(
                                foundation_pipeline_atom_forces_f32.data(), 0,
                                force_rows * sizeof(float), stream);
                            if (memset_status != hipSuccess)
                                throw std::runtime_error(
                                    std::string(
                                        "Foundation pipeline FP32 force memset "
                                        "failed: ")
                                    + hipGetErrorString(memset_status));
                        }
                        const auto launch_forces_f32 = [&] (auto kernel_fn) {
                            kernel_fn<<<
                                force_grid,
                                foundation_pipeline_force_block_threads,
                                0,
                                stream>>>(
                                foundation_pipeline_row_to_node.data(),
                                execution_prepared_receiver_feature_indices.data(),
                                foundation_pipeline_receiver_offsets.data(),
                                foundation_pipeline_active_neigh_indices.data(),
                                foundation_pipeline_pair_types.data(),
                                foundation_pipeline_geometry.data(),
                                foundation_pipeline_r0_spline_intervals.data(),
                                foundation_pipeline_r0_spline_coordinates.data(),
                                foundation_pipeline_r1_spline_intervals.data(),
                                foundation_pipeline_r1_spline_coordinates.data(),
                                A0_scaled
                                    ? foundation_pipeline_a0_density_coeffs_f32.data()
                                    : nullptr,
                                foundation_pipeline_a0_density_intervals_f32,
                                A1_scaled
                                    ? foundation_pipeline_a1_density_coeffs_f32.data()
                                    : nullptr,
                                foundation_pipeline_a1_density_intervals_f32,
                                foundation_pipeline_density_dot0.data(),
                                foundation_pipeline_density_dot1.data(),
                                foundation_pipeline_inverse_density0.data(),
                                foundation_pipeline_inverse_density1.data(),
                                foundation_pipeline_directed_forces.data(),
                                foundation_pipeline_atom_forces_f32.data(),
                                A0_scaled,
                                A1_scaled,
                                force_receivers);
                        };
                        if (!hip_caps.has_native_fp32_atomics)
                            launch_forces_f32(
                                foundation_pipeline_forces_f32_kernel<true>);
                        else
                            launch_forces_f32(
                                foundation_pipeline_forces_f32_kernel<false>);
                        if (force_rows > 0) {
                            const unsigned cvt_blocks = static_cast<unsigned>(
                                (force_rows + 255u) / 256u);
                            foundation_convert_f32_to_f64_kernel<<<
                                cvt_blocks, 256u, 0, stream>>>(
                                foundation_pipeline_atom_forces_f32.data(),
                                atom_forces.data(),
                                force_rows);
                        }
                    }
                } else {
                    launch_forces(execution_space.hip_stream());
                }
                const hipError_t force_launch_status = hipGetLastError();
                if (force_launch_status != hipSuccess)
                    throw std::runtime_error(
                        std::string(
                            "Foundation pipeline force kernel HIP launch failed: ")
                        + hipGetErrorString(force_launch_status));
            }
#endif
        }
#else
        // Density coordinate reverse on the compact stream: one cooperative
        // receiver-owned traversal evaluates both density splines per edge
        // and applies the raw M input-adjoint dot times inverse squared and
        // the physical spline derivative along the packed direction as two
        // ordered float additions per component (A0 first, then A1). Every
        // compact edge belongs to exactly one receiver segment, so no
        // atomics are needed; corrections are applied exactly once before
        // the completed epoch below.
        if (A0_scaled || A1_scaled) {
            const auto row_to_node = foundation_pipeline_row_to_node;
            const auto receiver_offsets = foundation_pipeline_receiver_offsets;
            const auto pair_types = foundation_pipeline_pair_types;
            const auto geometry = foundation_pipeline_geometry;
            const auto compact_forces = foundation_pipeline_directed_forces;
            // Same pre-cast knot metadata gate as the forward owner.
            const auto r0_intervals =
                foundation_pipeline_r0_spline_intervals;
            const auto r0_coordinates =
                foundation_pipeline_r0_spline_coordinates;
            const auto r1_intervals =
                foundation_pipeline_r1_spline_intervals;
            const auto r1_coordinates =
                foundation_pipeline_r1_spline_coordinates;
            const auto spline0 = A0_splines;
            const auto spline1 = A1_splines;
            const auto dot0 = foundation_pipeline_density_dot0;
            const auto dot1 = foundation_pipeline_density_dot1;
            const auto inverse0 = foundation_pipeline_inverse_density0;
            const auto inverse1 = foundation_pipeline_inverse_density1;
            // Alchemical edge weights on the compact stream; unweighted
            // models keep the unity product exactly.
            const auto scale_edge_weights = foundation_pipeline_edge_weights;
            const bool scale_weighted = alchemical_weights_active();
            using execution_space_type =
                std::remove_cv_t<decltype(execution_space)>;
            using density_team_policy =
                Kokkos::TeamPolicy<execution_space_type>;
            using density_member_type =
                typename density_team_policy::member_type;
            // Same host-team reasoning as the active stream: rows are the
            // host parallel dimension; single-thread teams avoid the
            // team-coupled barrier overhead inside TeamThreadRange
            // traversals, with spin barriers the leading mechanism.
            const int density_team_size =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                std::min<int>(64, execution_space.concurrency());
#else
                1;
#endif
            Kokkos::parallel_for(
                "Foundation pipeline density coordinate reverse",
                density_team_policy(
                    execution_space, num_nodes, density_team_size),
                KOKKOS_LAMBDA (const density_member_type& team) {
                    const int row = team.league_rank();
                    const int node = row_to_node(row);
                    Precision inverse_scale0 = Precision(0);
                    Precision density_scale0 = Precision(0);
                    Precision inverse_scale1 = Precision(0);
                    Precision density_scale1 = Precision(0);
                    if (A0_scaled) {
                        const Precision inverse = inverse0(node);
                        inverse_scale0 = inverse*inverse;
                        density_scale0 = dot0(node);
                    }
                    if (A1_scaled) {
                        const Precision inverse = inverse1(node);
                        inverse_scale1 = inverse*inverse;
                        density_scale1 = dot1(node);
                    }
                    const int begin = receiver_offsets(row);
                    const int end = receiver_offsets(row+1);
                    Kokkos::parallel_for(
                        Kokkos::TeamThreadRange(team, end-begin),
                        [=] (const int offset) {
                            const int edge = begin+offset;
                            if (A0_scaled) {
                                const auto point0 =
                                    spline0.cached_evaluation_point(
                                        r0_intervals(edge),
                                        static_cast<double>(
                                            r0_coordinates(edge)));
                                Precision value = Precision(0);
                                Precision derivative = Precision(0);
                                if constexpr (std::is_same_v<Precision,float>)
                                    spline0.evaluate_function_float(
                                        pair_types(edge), point0, 0,
                                        value, derivative);
                                else
                                    spline0.evaluate_function(
                                        pair_types(edge), point0, 0,
                                        value, derivative);
                                const Precision scale =
                                    density_scale0*inverse_scale0*derivative
                                    *(scale_weighted
                                        ? static_cast<Precision>(
                                            scale_edge_weights(edge))
                                        : Precision(1));
                                compact_forces(3*edge) +=
                                    scale*geometry(4*edge);
                                compact_forces(3*edge+1) +=
                                    scale*geometry(4*edge+1);
                                compact_forces(3*edge+2) +=
                                    scale*geometry(4*edge+2);
                            }
                            if (A1_scaled) {
                                const auto point1 =
                                    spline1.cached_evaluation_point(
                                        r1_intervals(edge),
                                        static_cast<double>(
                                            r1_coordinates(edge)));
                                Precision value = Precision(0);
                                Precision derivative = Precision(0);
                                if constexpr (std::is_same_v<Precision,float>)
                                    spline1.evaluate_function_float(
                                        pair_types(edge), point1, 0,
                                        value, derivative);
                                else
                                    spline1.evaluate_function(
                                        pair_types(edge), point1, 0,
                                        value, derivative);
                                const Precision scale =
                                    density_scale1*inverse_scale1*derivative
                                    *(scale_weighted
                                        ? static_cast<Precision>(
                                            scale_edge_weights(edge))
                                        : Precision(1));
                                compact_forces(3*edge) +=
                                    scale*geometry(4*edge);
                                compact_forces(3*edge+1) +=
                                    scale*geometry(4*edge+1);
                                compact_forces(3*edge+2) +=
                                    scale*geometry(4*edge+2);
                            }
                        });
                });
        }
#endif
        }
        compute_foundation_pipeline_parameter_gradients(num_nodes);
        before_model_evaluation_fence();
        execution_space.fence("Foundation pipeline evaluation");
        after_model_evaluation_fence();
        check_foundation_fused_gemm_status();
        foundation_pipeline_active_completed_epoch =
            foundation_pipeline_active_epoch;
        finish_model_evaluation(num_nodes);
        cursor->complete_evaluation();
        // The external tile window is one-shot: the evaluation that
        // carried it has finished, so the next evaluation runs the full
        // window again (a graph-state rebuild clears it the same way).
        foundation_pipeline_tile_row_begin = 0;
        foundation_pipeline_tile_row_count = -1;
        foundation_pipeline_tile_edge_begin = 0;
        foundation_pipeline_tile_edge_count = -1;
        });
    }
}
template <typename Precision>
const FactorizedRadialData&
MACEKokkos<Precision>::foundation_gradient_factorized_r0(
    const int type_i, const int type_j)
{
    // The table depends on the species pair and the model only, never on
    // the graph or the positions: one materialization per pair per load.
    // A load replaces compact_radial_model, so its identity is the key the
    // table is rebuilt on.
    if (foundation_pipeline_gradient_factorized_r0_model
            != compact_radial_model.get()) {
        foundation_pipeline_gradient_factorized_r0.clear();
        foundation_pipeline_gradient_factorized_r0_model
            = compact_radial_model.get();
    }
    const auto key = std::make_pair(type_i, type_j);
    const auto found =
        foundation_pipeline_gradient_factorized_r0.find(key);
    if (found != foundation_pipeline_gradient_factorized_r0.end())
        return found->second;
    return foundation_pipeline_gradient_factorized_r0.emplace(key,
        compact_radial_model->materialize_factorized_r0(type_i, type_j))
        .first->second;
}

template <typename Precision>
const CompactRadialNetworkActivations&
MACEKokkos<Precision>::foundation_gradient_network_activations(
    const std::string& network,
    const int type_i,
    const int type_j,
    const bool factorized)
{
    // The forward state depends on the species pair, the network, and the
    // reverse extent, never on the graph or the positions: one
    // materialization per pair per model load. A load replaces
    // compact_radial_model, so its identity is the key the cache is
    // rebuilt on.
    if (foundation_pipeline_gradient_network_activations_model
            != compact_radial_model.get()) {
        foundation_pipeline_gradient_network_activations.clear();
        foundation_pipeline_gradient_network_activations_model
            = compact_radial_model.get();
    }
    const auto key = std::make_pair(network, std::make_pair(type_i, type_j));
    const auto found =
        foundation_pipeline_gradient_network_activations.find(key);
    if (found != foundation_pipeline_gradient_network_activations.end()
            && found->second.factorized == factorized)
        return found->second;
    return foundation_pipeline_gradient_network_activations.insert_or_assign(
        key, compact_radial_model->materialize_network_activations(
            network, type_i, type_j, factorized)).first->second;
}

template <typename Precision>
void MACEKokkos<Precision>::compute_foundation_pipeline_parameter_gradients(
    const int num_nodes)
{
    if (!execution_parameter_gradients_enabled)
        return;
    // The distributed finish drives this same finalize transition; its
    // replay would read one rank's local adjoints only (gradients enabled
    // after begin bypass the admission refusal). Refuse before any group
    // is published; the throwing finish abandons the walk.
    if (foundation_distributed_phase != FoundationDistributedPhase::idle)
        throw std::invalid_argument(
            "Foundation pipeline parameter gradients are not gathered "
            "across ranks on a distributed staged walk.");
    // A host replay over the walk's retained slabs: the R0 forward GEMM's
    // input (phi0) and the first-interaction adjoint (a0_adj) the reverse
    // GEMM contracts with. Gradients exclude adjoint reuse, so both slabs
    // are separate and still hold this evaluation's values at the finalize
    // transition; the accumulated groups are evaluator-owned doubles that
    // survive the next evaluation overwriting the slabs.
    const auto& active_types = foundation_pipeline_active_types_host;
    const std::size_t active_count = active_types.size();
    const int channels = foundation_stage_topology.channels;
    const std::size_t edge_orders = foundation_stage_topology.edge_orders;
    const std::size_t basis_width = foundation_stage_topology.r0_basis;
    const std::size_t phi_width = active_count*basis_width;
    const std::size_t dq_elements = checked_product(
        {active_count, edge_orders, phi_width,
         static_cast<std::size_t>(channels)});
    const std::size_t pair_count = checked_product(
        {active_count, active_count+1})/2;
    const std::size_t r0_functions = basis_width;
    const std::size_t r0_intervals = static_cast<std::size_t>(
        compact_radial_model->num_spline_points("R0")-1);
    const std::size_t r0_coefficient_elements = checked_product(
        {pair_count, r0_intervals, 4u, r0_functions});
    const std::size_t projection_elements = checked_product(
        {edge_orders, static_cast<std::size_t>(channels), basis_width});
    const bool two_interactions = num_interactions > 1;
    const std::size_t r1_functions = two_interactions
        ? static_cast<std::size_t>(
            foundation_stage_topology.r1_outputs)
        : 0;
    const std::size_t r1_intervals = two_interactions
        ? static_cast<std::size_t>(
            compact_radial_model->num_spline_points("R1")-1)
        : 0;
    const std::size_t r1_coefficient_elements = two_interactions
        ? checked_product({pair_count, r1_intervals, 4u, r1_functions})
        : 0;
    const bool kokkos_replay
        = execution_parameter_gradient_replay == "kokkos";
    // The value-slab mirrors below feed only the host replay's loops. In
    // kokkos mode no per-node or per-edge slab is mirrored (the fold
    // kernels and the dQ/A1 GEMM products read the execution space's
    // views over double copies there), so the mirror extent sum the
    // admission receives is the host replay's workspace; the double
    // copies the kokkos replay allocates live on the execution space's
    // memory and stay out of the host-bytes admission.
    const std::size_t mirror_elements = kokkos_replay
        ? 0
        : foundation_pipeline_phi0.extent(0)
        +foundation_pipeline_a0_adj.extent(0)
        +foundation_pipeline_phi0_adj.extent(0)
        +foundation_pipeline_geometry.extent(0)
        +foundation_pipeline_r0_spline_coordinates.extent(0)
        +foundation_pipeline_r1_spline_coordinates.extent(0)
        +Phi1_clebsch_gordan.extent(0)
        +(two_interactions
            ? foundation_pipeline_h1.extent(0)
                +foundation_pipeline_phi1.extent(0)
                +foundation_pipeline_a1_adj.extent(0)
                +foundation_pipeline_phi1_adj.extent(0)
            : 0);
    const std::size_t mirror_int_elements =
        foundation_pipeline_pair_types.extent(0)
        +foundation_pipeline_source_rows.extent(0)
        +foundation_pipeline_receiver_offsets.extent(0)
        +foundation_pipeline_neighbor_offsets.extent(0)
        +foundation_pipeline_r0_spline_intervals.extent(0)
        +foundation_pipeline_r1_spline_intervals.extent(0)
        +Phi1_lme.extent(0)+Phi1_lelm1lm2.extent(0)
        +Phi1_lel1l2.extent(0)+Phi1_lm1.extent(0)
        +Phi1_lm2.extent(0)+Phi1_l.extent(0)
        // The kokkos replay's edge-to-cell grouping views (R0 and R1),
        // sized by the compact edge stream of the last kokkos replay
        // (the host replay leaves them empty).
        +foundation_pipeline_r0_gradient_cell_edges.extent(0)
        +foundation_pipeline_r0_gradient_edge_segments.extent(0)
        +foundation_pipeline_r1_gradient_cell_edges.extent(0)
        +foundation_pipeline_r1_gradient_edge_rows.extent(0)
        // The folds' chunk lists are sized by the chunk count (one
        // begin/end pair per chunk item), their cell_count+1 chunk-item
        // offsets by the coefficient cells, and their partials by
        // chunk_count*4*functions doubles, one per (chunk item, cubic
        // order, table function).
        +foundation_pipeline_r0_gradient_chunk_begins.extent(0)
        +foundation_pipeline_r0_gradient_chunk_ends.extent(0)
        +foundation_pipeline_r0_gradient_cell_chunk_offsets.extent(0)
        +foundation_pipeline_r1_gradient_chunk_begins.extent(0)
        +foundation_pipeline_r1_gradient_chunk_ends.extent(0)
        +foundation_pipeline_r1_gradient_cell_chunk_offsets.extent(0);
    const std::size_t double_elements = dq_elements
        +r0_coefficient_elements+projection_elements
        +r1_coefficient_elements
        // The edge weights are a Kokkos::View<double*> mirrored below
        // and read by both network folds (per edge, only when weights
        // are active), so their extent joins the double elements, not
        // the Precision mirrors.
        +foundation_pipeline_edge_weights.extent(0)
        // The kokkos replay's R0 and R1 coefficient adjoint tables are
        // second copies of the coefficient elements the host vectors
        // above already count, allocated by the folds themselves, and
        // the R1 term table is the packed device copy of the host term
        // vector the R1 fold reads.
        +foundation_pipeline_r0_gradient_coefficient_adjoints.extent(0)
        +foundation_pipeline_r1_gradient_coefficient_adjoints.extent(0)
        +foundation_pipeline_r1_gradient_terms.extent(0)
        // The chunk partials are one double per (chunk item, cubic
        // order, table function) for R0 and R1.
        +foundation_pipeline_r0_gradient_chunk_partials.extent(0)
        +foundation_pipeline_r1_gradient_chunk_partials.extent(0);
    const std::size_t scratch_elements[3] = {
        double_elements, mirror_elements, mirror_int_elements};
    const std::size_t element_sizes[3] = {
        sizeof(double), sizeof(Precision), sizeof(int)};
    std::size_t scratch_bytes = 0;
    for (std::size_t part=0; part<3; ++part) {
        if (scratch_elements[part] != 0
            && (scratch_elements[part]
                    > std::numeric_limits<std::size_t>::max()
                        /element_sizes[part]
                || scratch_bytes
                    > std::numeric_limits<std::size_t>::max()
                        -scratch_elements[part]*element_sizes[part]))
            throw std::length_error(
                "Foundation parameter-gradient scratch size overflow.");
        scratch_bytes += scratch_elements[part]*element_sizes[part];
    }
    admit_execution_parameter_gradient_scratch(scratch_bytes);
    Kokkos::fence("Foundation pipeline parameter-gradient replay");
    auto& H0_gradient = execution_parameter_gradient_group("H0_weights").values;
    auto dq = std::vector<double>(dq_elements, 0.0);
    const auto parameter_start = std::chrono::steady_clock::now();
    const auto phi0_layout = symmetrix::foundation_pipeline::
        Phi0BasisDescriptor::make(
            num_nodes, foundation_pipeline_workspace_capacity_nodes, 3,
            static_cast<int>(active_count),
            foundation_stage_topology.r0_basis);
    const auto angular_layout = symmetrix::foundation_pipeline::
        AngularSlabDescriptor::make(
            num_nodes, foundation_pipeline_workspace_capacity_nodes, 3,
            channels);
    // The R0 GEMM weight adjoint over every receiver row group:
    // dQ[recv, l, w, out] = sum_rows phi0[row, w]*a0_adj[row, out], the
    // transpose of the forward product a0 = phi0.q.
    if (kokkos_replay) {
        // The kokkos replay: one launch_foundation_gemm call with the
        // forward GEMM's operands swapped - the a0 adjoint's transposed
        // double copy is the input, the phi0 double copy the weights -
        // computing every (row group, l) block of the transposed dQ in
        // double on the execution space. The small result is downloaded
        // once and the host loop below scatters it per l and per element
        // type into the dq vector the A0/H0 chain reads.
        const auto execution_space = factorized_execution_space;
        if (foundation_pipeline_gradient_phi0_double.extent(0)
                < foundation_pipeline_phi0.extent(0))
            foundation_pipeline_gradient_phi0_double
                = Kokkos::View<double*>(
                    "foundation dQ phi0 double copy",
                    foundation_pipeline_phi0.extent(0));
        if (foundation_pipeline_gradient_a0_adj_trans.extent(0)
                < foundation_pipeline_a0_adj.extent(0))
            foundation_pipeline_gradient_a0_adj_trans
                = Kokkos::View<double*>(
                    "foundation dQ a0 adjoint transpose",
                    foundation_pipeline_a0_adj.extent(0));
        const auto phi0_double
            = foundation_pipeline_gradient_phi0_double;
        const auto a0_adj_trans
            = foundation_pipeline_gradient_a0_adj_trans;
        {
            const auto phi0_source = foundation_pipeline_phi0;
            Kokkos::parallel_for(
                "Foundation pipeline dQ phi0 double copy",
                Kokkos::RangePolicy<
                    std::remove_cv_t<decltype(execution_space)>,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0, phi0_source.extent(0)),
                KOKKOS_LAMBDA (const std::size_t index) {
                    phi0_double(index)
                        = static_cast<double>(phi0_source(index));
                });
        }
        const auto a0_adj_source = foundation_pipeline_a0_adj;
        for (std::size_t group=0; group+1
                <foundation_pipeline_row_group_offsets.size();
             ++group) {
            const int group_begin =
                foundation_pipeline_row_group_offsets[group];
            const int group_end =
                foundation_pipeline_row_group_offsets[group+1];
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t rows =
                    static_cast<std::size_t>(group_end-group_begin)
                        *(2*l+1);
                if (rows == 0)
                    continue;
                const std::size_t adjoint_offset =
                    static_cast<std::size_t>(angular_layout.offset(
                        static_cast<int>(l), group_begin, 0, 0));
                Kokkos::parallel_for(
                    "Foundation pipeline dQ adjoint transpose",
                    Kokkos::RangePolicy<
                        std::remove_cv_t<decltype(execution_space)>,
                        Kokkos::IndexType<std::size_t>>(
                        execution_space, 0,
                        rows*static_cast<std::size_t>(channels)),
                    KOKKOS_LAMBDA (const std::size_t index) {
                        const std::size_t row
                            = index/static_cast<std::size_t>(channels);
                        const std::size_t column
                            = index%static_cast<std::size_t>(channels);
                        a0_adj_trans(
                            adjoint_offset+column*rows+row)
                            = static_cast<double>(
                                a0_adj_source(
                                    adjoint_offset
                                    +row*static_cast<std::size_t>(
                                        channels)
                                    +column));
                    });
            }
        }
        // One transposed dQ block per (row group, l): the scatter below
        // accumulates the blocks of one receiver, so two row groups of
        // the same element type never overwrite one another's block.
        const std::size_t row_group_count =
            foundation_pipeline_row_group_offsets.size()-1;
        const std::size_t dq_trans_elements = checked_product(
            {row_group_count, edge_orders, phi_width,
             static_cast<std::size_t>(channels)});
        if (foundation_pipeline_gradient_dq_trans.extent(0)
                < dq_trans_elements)
            foundation_pipeline_gradient_dq_trans
                = Kokkos::View<double*>(
                    "foundation dQ transposed gradient",
                    dq_trans_elements);
        const auto dq_trans
            = foundation_pipeline_gradient_dq_trans;
        std::vector<FoundationGemmProduct<double>> dq_products;
        std::vector<FoundationGemmProduct<double>> dq_cblas_blocks;
        std::vector<FoundationGemmProduct<double>> dq_tile_products;
        std::vector<double> dq_tile_weights;
        std::vector<std::size_t> dq_tile_offsets;
        for (std::size_t group=0; group+1
                <foundation_pipeline_row_group_offsets.size();
             ++group) {
            const int group_begin =
                foundation_pipeline_row_group_offsets[group];
            const int group_end =
                foundation_pipeline_row_group_offsets[group+1];
            const int type =
                foundation_pipeline_row_group_types[group];
            const auto found = std::lower_bound(
                active_types.begin(), active_types.end(), type);
            if (found == active_types.end() || *found != type)
                throw std::logic_error(
                    "Foundation gradient receiver type is absent from "
                    "the active species table.");
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t rows =
                    static_cast<std::size_t>(group_end-group_begin)
                        *(2*l+1);
                if (rows == 0)
                    continue;
                const std::size_t phi_offset =
                    static_cast<std::size_t>(phi0_layout.offset(
                        static_cast<int>(l), group_begin, 0, 0, 0));
                const std::size_t adjoint_offset =
                    static_cast<std::size_t>(angular_layout.offset(
                        static_cast<int>(l), group_begin, 0, 0));
                const std::size_t dq_offset =
                    ((group*edge_orders+l)*phi_width)
                        *static_cast<std::size_t>(channels);
                FoundationGemmMatrix<double> input(
                    a0_adj_trans.data()+adjoint_offset,
                    static_cast<std::size_t>(channels), rows);
                FoundationGemmMatrix<double> weights(
                    phi0_double.data()+phi_offset, rows, phi_width);
                FoundationGemmMatrix<double> output(
                    dq_trans.data()+dq_offset,
                    static_cast<std::size_t>(channels), phi_width);
                dq_products.push_back(make_foundation_gemm_product(
                    input, weights, output));
            }
        }
        launch_foundation_gemm(
            "Foundation pipeline dQ gradient GEMM",
            select_foundation_gemm_policy(execution_space),
            execution_space, false, dq_products, dq_cblas_blocks,
            dq_tile_products, dq_tile_weights, dq_tile_offsets);
        execution_space.fence(
            "Foundation pipeline dQ gradient GEMM");
        const auto h_dq_trans = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), dq_trans);
        for (std::size_t group=0; group+1
                <foundation_pipeline_row_group_offsets.size();
             ++group) {
            const int group_begin =
                foundation_pipeline_row_group_offsets[group];
            const int group_end =
                foundation_pipeline_row_group_offsets[group+1];
            const int type =
                foundation_pipeline_row_group_types[group];
            const auto found = std::lower_bound(
                active_types.begin(), active_types.end(), type);
            if (found == active_types.end() || *found != type)
                throw std::logic_error(
                    "Foundation gradient receiver type is absent from "
                    "the active species table.");
            const std::size_t receiver =
                static_cast<std::size_t>(found-active_types.begin());
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t rows =
                    static_cast<std::size_t>(group_end-group_begin)
                        *(2*l+1);
                if (rows == 0)
                    continue;
                const std::size_t dq_offset =
                    ((group*edge_orders+l)*phi_width)
                        *static_cast<std::size_t>(channels);
                double* destination = dq.data()
                    +((receiver*edge_orders+l)*phi_width)
                        *static_cast<std::size_t>(channels);
                for (std::size_t out=0;
                        out<static_cast<std::size_t>(channels);
                    ++out)
                    for (std::size_t w=0; w<phi_width; ++w)
                        destination[
                            w*static_cast<std::size_t>(channels)+out]
                            += h_dq_trans(
                                dq_offset+out*phi_width+w);
            }
        }
    } else {
        const auto h_phi0 = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), foundation_pipeline_phi0);
        const auto h_a0_adj = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), foundation_pipeline_a0_adj);
        for (std::size_t group=0; group+1
                <foundation_pipeline_row_group_offsets.size();
             ++group) {
            const int group_begin = foundation_pipeline_row_group_offsets[group];
            const int group_end =
                foundation_pipeline_row_group_offsets[group+1];
            const int type = foundation_pipeline_row_group_types[group];
            const auto found = std::lower_bound(
                active_types.begin(), active_types.end(), type);
            if (found == active_types.end() || *found != type)
                throw std::logic_error(
                    "Foundation gradient receiver type is absent from the "
                    "active species table.");
            const std::size_t receiver =
                static_cast<std::size_t>(found-active_types.begin());
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t components = 2*l+1;
                const std::size_t rows =
                    static_cast<std::size_t>(group_end-group_begin)*components;
                const Precision* phi = h_phi0.data()
                    +static_cast<std::size_t>(phi0_layout.offset(
                        static_cast<int>(l), group_begin, 0, 0, 0));
                const Precision* adjoint = h_a0_adj.data()
                    +static_cast<std::size_t>(angular_layout.offset(
                        static_cast<int>(l), group_begin, 0, 0));
                double* destination = dq.data()
                    +((receiver*edge_orders+l)*phi_width)
                        *static_cast<std::size_t>(channels);
                for (std::size_t row=0; row<rows; ++row)
                    for (int out=0; out<channels; ++out) {
                        const double mixed =
                            static_cast<double>(
                                adjoint[row*static_cast<std::size_t>(channels)
                                    +static_cast<std::size_t>(out)]);
                        const Precision* phi_row = phi+row*phi_width;
                        double* destination_column =
                            destination+static_cast<std::size_t>(out);
                        for (std::size_t w=0; w<phi_width; ++w)
                            destination_column[w*static_cast<std::size_t>(
                                    channels)]
                                += static_cast<double>(phi_row[w])*mixed;
                    }
            }
        }
    }
    // Chain through the transpose of the table fold that builds q:
    // q[recv, l, neigh*basis_width+basis, out]
    //   = sum_input A0[recv][l][input, out]*H0[neigh][input]
    //     *P[recv, neigh][l*channels+input, basis].
    const std::size_t species = atomic_numbers_host.size();
    if (H0_weights_host.size()
            != species*static_cast<std::size_t>(channels)
        || A0_weights_host.size() != species)
        throw std::runtime_error(
            "Foundation gradient parameter layout is inconsistent with "
            "model extents.");
    // The per-l gradient groups are loop-invariant: resolve them once
    // here instead of building the group name and searching the group
    // list for every receiver, neighbor and l.
    std::vector<std::vector<double>*> a0_gradients(edge_orders, nullptr);
    for (std::size_t l=0; l<edge_orders; ++l)
        a0_gradients[l] = &execution_parameter_gradient_group(
            "A0_weights.l"+std::to_string(l)).values;
    // The chain after the fold and the projection adjoint are products of
    // the dQ adjoint with the model's constant factors. For the
    // (basis x out) dQ block D of one (receiver, neighbor, l), the
    // (input x basis) projection P and the (input x out) A0 matrix:
    //   A0_adj[input, out]   += H0[neigh, input]*(P*D)[input, out]
    //   H0_adj[neigh, input] += sum_basis P[input, basis]
    //                                  *(A0*D^T)[input, basis]
    //   P_adj[input, basis]  += H0[neigh, input]*(A0*D^T)[input, basis]
    // Both contractions are GEMMs through the path the dQ product above
    // uses, with the nest's reduction index as k: P*D reduces basis and
    // A0*D^T reduces input, over an explicit (out x basis) transposed copy
    // of D (the same reason the dQ product transposes its adjoint: the
    // host tile policy has no transposed-weights arm, so every policy gets
    // one shape). The H0 row scaling of both results and the H0 basis
    // reduction are the elementwise pass over them, one kernel each.
    // Products and deltas live on the execution space in evaluator-owned
    // views that keep capacity across replays; every kernel writes every
    // element the pass reads, so a smaller replay never reads stale work.
    // LAMMPS' Kokkos accepts a view label only as a string or a string
    // literal, so the pointer is converted here; the conversion runs only
    // when a view has to grow, which no replay does per step.
    const auto chain_view = [] (auto& view, const std::size_t elements,
            const char* label) {
        using View = std::remove_reference_t<decltype(view)>;
        if (view.extent(0) < elements)
            view = View(std::string(label), elements);
        return view;
    };
    const std::size_t channel_count = static_cast<std::size_t>(channels);
    const std::size_t channel_elements = channel_count*channel_count;
    const std::size_t chain_pairs = active_count*active_count;
    const std::size_t chain_products = chain_pairs*edge_orders;
    const std::size_t a0_chain_elements =
        active_count*edge_orders*channel_elements;
    const std::size_t projection_chain_elements =
        chain_pairs*projection_elements;
    const std::size_t product_basis_elements =
        channel_count*basis_width;
    const std::size_t transposed_elements =
        chain_products*product_basis_elements;
    const std::size_t product_elements = checked_product(
        {chain_products, channel_count, channel_count});
    const auto dq_chain = chain_view(
        foundation_pipeline_gradient_chain_dq, dq_elements,
        "foundation gradient chain dQ");
    const auto dq_transposed_chain = chain_view(
        foundation_pipeline_gradient_chain_dq_transposed,
        transposed_elements, "foundation gradient chain dQ transposed");
    const auto a0_chain = chain_view(
        foundation_pipeline_gradient_chain_a0, a0_chain_elements,
        "foundation gradient chain A0");
    const auto h0_chain = chain_view(
        foundation_pipeline_gradient_chain_h0,
        active_count*channel_count, "foundation gradient chain H0");
    const auto projection_chain = chain_view(
        foundation_pipeline_gradient_chain_projection,
        projection_chain_elements, "foundation gradient chain projection");
    const auto product_chain = chain_view(
        foundation_pipeline_gradient_chain_products, product_elements,
        "foundation gradient chain products");
    const auto projection_product_chain = chain_view(
        foundation_pipeline_gradient_chain_projection_products,
        transposed_elements,
        "foundation gradient chain projection products");
    const auto a0_chain_delta = chain_view(
        foundation_pipeline_gradient_chain_a0_delta, a0_chain_elements,
        "foundation gradient chain A0 delta");
    const auto h0_chain_delta = chain_view(
        foundation_pipeline_gradient_chain_h0_delta,
        active_count*channel_count, "foundation gradient chain H0 delta");
    const auto projection_chain_delta = chain_view(
        foundation_pipeline_gradient_chain_projection_delta,
        projection_elements, "foundation gradient chain projection delta");
    // The host build's mirror is the execution space's own storage, so
    // the upload is a device-backend step only.
    const auto upload_chain_view = [&] (const auto& view, const auto& host) {
        using View = std::remove_cvref_t<decltype(view)>;
        if constexpr (!std::is_same_v<
                typename View::memory_space, Kokkos::HostSpace>)
            Kokkos::deep_copy(factorized_execution_space, view, host);
    };
    {
        const auto dq_host = Kokkos::create_mirror_view(dq_chain);
        std::copy(dq.begin(), dq.end(), dq_host.data());
        upload_chain_view(dq_chain, dq_host);
    }
    {
        const auto a0_host = Kokkos::create_mirror_view(a0_chain);
        const auto h0_host = Kokkos::create_mirror_view(h0_chain);
        const auto projection_host =
            Kokkos::create_mirror_view(projection_chain);
        for (std::size_t receiver=0; receiver<active_count; ++receiver) {
            const std::size_t receiver_global =
                static_cast<std::size_t>(active_types[receiver]);
            const auto& A0_receiver = A0_weights_host[receiver_global];
            if (A0_receiver.size() != edge_orders)
                throw std::runtime_error(
                    "Foundation gradient A0 parameter groups have "
                    "inconsistent extents.");
            for (std::size_t l=0; l<edge_orders; ++l) {
                const auto& A0_weights = A0_receiver[l];
                if (A0_weights.size() != channel_elements)
                    throw std::runtime_error(
                        "Foundation gradient requires square A0 channel "
                        "matrices.");
                std::copy(A0_weights.begin(), A0_weights.end(),
                    a0_host.data()
                        +(receiver*edge_orders+l)*channel_elements);
            }
        }
        for (std::size_t neighbor=0; neighbor<active_count; ++neighbor) {
            const std::size_t neighbor_global =
                static_cast<std::size_t>(active_types[neighbor]);
            std::copy_n(
                H0_weights_host.begin()+static_cast<std::ptrdiff_t>(
                    neighbor_global*channel_count),
                static_cast<std::ptrdiff_t>(channel_count),
                h0_host.data()+neighbor*channel_count);
        }
        for (std::size_t receiver=0; receiver<active_count; ++receiver)
            for (std::size_t neighbor=0; neighbor<active_count; ++neighbor) {
                const auto& r0 = foundation_gradient_factorized_r0(
                    active_types[receiver], active_types[neighbor]);
                if (r0.final_projection.size() != projection_elements)
                    throw std::runtime_error(
                        "Foundation gradient R0 projection has an "
                        "inconsistent extent.");
                std::copy(r0.final_projection.begin(),
                    r0.final_projection.end(),
                    projection_host.data()
                        +(receiver*active_count+neighbor)
                            *projection_elements);
            }
        upload_chain_view(a0_chain, a0_host);
        upload_chain_view(h0_chain, h0_host);
        upload_chain_view(projection_chain, projection_host);
    }
    {
        const auto dq_source = dq_chain;
        const auto destination = dq_transposed_chain;
        const std::size_t neighbor_count = active_count;
        Kokkos::parallel_for(
            "Foundation gradient chain dQ transpose",
            Kokkos::RangePolicy<
                Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, transposed_elements),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t basis = index%basis_width;
                const std::size_t out = (index/basis_width)%channel_count;
                const std::size_t product =
                    index/(basis_width*channel_count);
                const std::size_t l = product%edge_orders;
                const std::size_t pair = product/edge_orders;
                const std::size_t neighbor = pair%neighbor_count;
                const std::size_t receiver = pair/neighbor_count;
                destination[index] = dq_source[
                    ((receiver*edge_orders+l)*phi_width
                        +neighbor*basis_width+basis)
                        *channel_count+out];
            });
    }
    std::vector<FoundationGemmProduct<double>> chain_projection_products;
    std::vector<FoundationGemmProduct<double>> chain_a0_products;
    std::vector<FoundationGemmProduct<double>> chain_cblas_blocks;
    std::vector<FoundationGemmProduct<double>> chain_tile_products;
    std::vector<double> chain_tile_weights;
    std::vector<std::size_t> chain_tile_offsets;
    std::vector<FoundationGemmProduct<double>> chain_a0_cblas_blocks;
    std::vector<FoundationGemmProduct<double>> chain_a0_tile_products;
    std::vector<double> chain_a0_tile_weights;
    std::vector<std::size_t> chain_a0_tile_offsets;
    chain_projection_products.reserve(chain_products);
    chain_a0_products.reserve(chain_products);
    for (std::size_t receiver=0; receiver<active_count; ++receiver)
        for (std::size_t neighbor=0; neighbor<active_count; ++neighbor)
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t pair = receiver*active_count+neighbor;
                const std::size_t product = pair*edge_orders+l;
                FoundationGemmMatrix<double> projection(
                    projection_chain.data()+pair*projection_elements
                        +l*channel_count*basis_width,
                    channel_count, basis_width);
                FoundationGemmMatrix<double> dq_block(
                    dq_chain.data()
                        +((receiver*edge_orders+l)*phi_width
                            +neighbor*basis_width)
                            *channel_count,
                    basis_width, channel_count);
                FoundationGemmMatrix<double> dq_transposed_block(
                    dq_transposed_chain.data()
                        +product*product_basis_elements,
                    channel_count, basis_width);
                FoundationGemmMatrix<double> a0_matrix(
                    a0_chain.data()
                        +(receiver*edge_orders+l)*channel_elements,
                    channel_count, channel_count);
                FoundationGemmMatrix<double> product_matrix(
                    product_chain.data()+product*channel_elements,
                    channel_count, channel_count);
                FoundationGemmMatrix<double> projection_product(
                    projection_product_chain.data()
                        +product*product_basis_elements,
                    channel_count, basis_width);
                chain_projection_products.push_back(
                    make_foundation_gemm_product(
                        projection, dq_block, product_matrix));
                chain_a0_products.push_back(
                    make_foundation_gemm_product(
                        a0_matrix, dq_transposed_block, projection_product));
            }
    const auto chain_policy =
        select_foundation_gemm_policy(factorized_execution_space);
    launch_foundation_gemm(
        "Foundation gradient chain products", chain_policy,
        factorized_execution_space, false, chain_projection_products,
        chain_cblas_blocks, chain_tile_products, chain_tile_weights,
        chain_tile_offsets);
    launch_foundation_gemm(
        "Foundation gradient projection products", chain_policy,
        factorized_execution_space, false, chain_a0_products,
        chain_a0_cblas_blocks, chain_a0_tile_products,
        chain_a0_tile_weights, chain_a0_tile_offsets);
    {
        const auto products = product_chain;
        const auto h0_source = h0_chain;
        const auto delta = a0_chain_delta;
        const std::size_t neighbor_count = active_count;
        Kokkos::parallel_for(
            "Foundation gradient chain A0 adjoint",
            Kokkos::RangePolicy<
                Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0,
                active_count*edge_orders*channel_elements),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t out = index%channel_count;
                const std::size_t input =
                    (index/channel_count)%channel_count;
                const std::size_t l = (index/channel_elements)%edge_orders;
                const std::size_t receiver =
                    index/(channel_elements*edge_orders);
                double value = 0.0;
                for (std::size_t neighbor=0; neighbor<neighbor_count;
                     ++neighbor)
                    value += h0_source[neighbor*channel_count+input]
                        *products[((receiver*neighbor_count+neighbor)
                                *edge_orders+l)
                            *channel_elements
                            +input*channel_count+out];
                delta[index] = value;
            });
    }
    {
        const auto products = projection_product_chain;
        const auto h0_source = h0_chain;
        const auto delta = projection_chain_delta;
        const std::size_t neighbor_count = active_count;
        Kokkos::parallel_for(
            "Foundation gradient projection adjoint",
            Kokkos::RangePolicy<
                Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, projection_elements),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t basis = index%basis_width;
                const std::size_t input =
                    (index/basis_width)%channel_count;
                const std::size_t l = index/(basis_width*channel_count);
                double value = 0.0;
                for (std::size_t receiver=0; receiver<neighbor_count;
                     ++receiver)
                    for (std::size_t neighbor=0; neighbor<neighbor_count;
                         ++neighbor)
                        value += h0_source[neighbor*channel_count+input]
                            *products[((receiver*neighbor_count+neighbor)
                                    *edge_orders+l)
                                *channel_count*basis_width
                                +input*basis_width+basis];
                delta[index] = value;
            });
    }
    {
        const auto products = projection_product_chain;
        const auto projection = projection_chain;
        const auto delta = h0_chain_delta;
        const std::size_t neighbor_count = active_count;
        Kokkos::parallel_for(
            "Foundation gradient H0 adjoint",
            Kokkos::RangePolicy<
                Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0,
                active_count*channel_count),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t input = index%channel_count;
                const std::size_t neighbor = index/channel_count;
                double value = 0.0;
                for (std::size_t receiver=0; receiver<neighbor_count;
                     ++receiver)
                    for (std::size_t l=0; l<edge_orders; ++l) {
                        const std::size_t base =
                            ((receiver*neighbor_count+neighbor)
                                *edge_orders+l)
                                *channel_count*basis_width
                            +input*basis_width;
                        for (std::size_t basis=0; basis<basis_width;
                             ++basis)
                            value += projection[base+basis]
                                *products[base+basis];
                    }
                delta[index] = value;
            });
    }
    const auto a0_delta_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), a0_chain_delta);
    const auto projection_delta_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), projection_chain_delta);
    const auto h0_delta_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), h0_chain_delta);
    for (std::size_t receiver=0; receiver<active_count; ++receiver) {
        const std::size_t receiver_global =
            static_cast<std::size_t>(active_types[receiver]);
        for (std::size_t l=0; l<edge_orders; ++l) {
            auto& A0_gradient = *a0_gradients[l];
            const double* source = a0_delta_host.data()
                +(receiver*edge_orders+l)*channel_elements;
            double* destination =
                A0_gradient.data()+receiver_global*channel_elements;
            for (std::size_t entry=0; entry<channel_elements; ++entry)
                destination[entry] += source[entry];
        }
    }
    for (std::size_t neighbor=0; neighbor<active_count; ++neighbor) {
        const std::size_t neighbor_global =
            static_cast<std::size_t>(active_types[neighbor]);
        for (std::size_t input=0; input<channel_count; ++input)
            H0_gradient[neighbor_global*channel_count+input]
                += h0_delta_host(neighbor*channel_count+input);
    }
    auto projection_gradient = std::vector<double>(
        projection_elements, 0.0);
    std::copy(projection_delta_host.data(),
        projection_delta_host.data()+projection_elements,
        projection_gradient.begin());
    // The R0 network group, part two: the penultimate spline the r0
    // forward stage evaluates per edge. phi0 holds the harmonics-weighted
    // penultimate values, so the transpose contracts the retained phi0
    // adjoint with each edge's harmonics and accumulates the cubic
    // coefficient adjoint at the edge's own interval.
    // The value-slab mirrors below feed only the host fold branches: in
    // kokkos mode no per-node or per-edge slab is mirrored (the fold
    // kernels and the GEMM products read the execution space's views),
    // so each stays an empty view there. The int topology mirrors both
    // branches' preparation reads are created in either mode.
    const auto mirror_or_empty = [kokkos_replay] (const auto& view) {
        using Mirror = decltype(Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), view));
        return kokkos_replay ? Mirror{}
            : Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), view);
    };
    const auto h_phi0_adj = mirror_or_empty(
        foundation_pipeline_phi0_adj);
    const auto h_geometry = mirror_or_empty(
        foundation_pipeline_geometry);
    const auto h_r0_intervals_view = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), foundation_pipeline_r0_spline_intervals);
    const auto h_r0_coordinates = mirror_or_empty(
        foundation_pipeline_r0_spline_coordinates);
    const auto h_pair_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), foundation_pipeline_pair_types);
    const auto h_neighbor_offsets = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), foundation_pipeline_neighbor_offsets);
    const auto h_edge_weights = mirror_or_empty(
        foundation_pipeline_edge_weights);
    // The stage stages the harmonics from (uz, ux, uy): the harmonic x is
    // the geometry z, y the geometry x, z the geometry y, and the sn_norm
    // table folds the MACE normalization into both directions.
    static constexpr double kMaceHarmonicNormalization =
        3.5449077018110318;
    static constexpr double kShNorm[16] = {
        0.28209479177387814, 0.4886025119029199,  0.4886025119029199,
        0.4886025119029199,  1.0925484305920792,  1.0925484305920792,
        0.31539156525252,    1.0925484305920792,  0.5462742152960396,
        0.5900435899266435,  2.8906114426405543,  0.4570457994644657,
        0.3731763325901154,  0.4570457994644657,  1.4453057213202771,
        0.5900435899266435,
    };
    const int harmonics = num_lm;
    const auto solid_harmonics = [] (
        const double gx, const double gy, const double gz, double* s) {
        const double x = gz;
        const double y = gx;
        const double z = gy;
        const double xx = x*x;
        const double yy = y*y;
        const double zz = z*z;
        const double r2 = xx+yy+zz;
        const double f5 = 5.0*zz-r2;
        s[0] = 1.0;
        s[1] = y;
        s[2] = z;
        s[3] = x;
        s[4] = x*y;
        s[5] = y*z;
        s[6] = 3.0*zz-r2;
        s[7] = x*z;
        s[8] = xx-yy;
        s[9] = y*(3.0*xx-yy);
        s[10] = x*y*z;
        s[11] = y*f5;
        s[12] = z*(5.0*zz-3.0*r2);
        s[13] = x*f5;
        s[14] = z*(xx-yy);
        s[15] = x*(xx-3.0*yy);
    };
    // Kokkos::Array, not std::array: the kokkos fold reads this table in
    // device code, and std::array's accessors are host-only (the add-on is
    // built without --expt-relaxed-constexpr, so such a read is undefined).
    Kokkos::Array<double, 16> sn_norm_c{};
    for (int lm=0; lm<16; ++lm)
        sn_norm_c[static_cast<std::size_t>(lm)] =
            kShNorm[static_cast<std::size_t>(lm)]
            *kMaceHarmonicNormalization;
    auto r0_coefficient_adjoints = std::vector<double>(
        r0_coefficient_elements, 0.0);
    if (execution_parameter_gradient_replay == "kokkos") {
        // The kokkos replay: the fold runs as one parallel_for over the
        // R0 coefficient cells on the evaluator's execution space. The
        // compact edges are grouped by coefficient cell (pair type,
        // interval) with each cell's edges kept in compact edge order,
        // so one work item sums its cell's edges serially in that order
        // and writes the cell's 4*r0_functions adjoints once; the
        // finished table is downloaded into the host vector the
        // transpose below reads, and no atomicAdd reaches the table.
        const auto execution_space = factorized_execution_space;
        const std::size_t segment_slots =
            static_cast<std::size_t>(num_nodes)*(active_count+1);
        const int edge_total = num_nodes > 0
            ? h_neighbor_offsets(segment_slots-1) : 0;
        const std::size_t cell_count = pair_count*r0_intervals;
        // The per-edge flattened (row, source species) segment, walked
        // exactly the way the host fold walks the neighbor offsets.
        auto edge_segments = std::vector<int>(
            static_cast<std::size_t>(edge_total), 0);
        for (int row=0; row<num_nodes; ++row)
            for (std::size_t species=0; species<active_count; ++species) {
                const std::size_t segment =
                    static_cast<std::size_t>(row)*(active_count+1)
                    +species;
                const int begin = h_neighbor_offsets(segment);
                const int end = h_neighbor_offsets(segment+1);
                for (int edge=begin; edge<end; ++edge)
                    edge_segments[static_cast<std::size_t>(edge)] =
                        static_cast<int>(segment);
            }
        const auto cell_of = [&h_pair_types, &h_r0_intervals_view,
            r0_intervals] (const int edge) {
            return static_cast<std::size_t>(h_pair_types(edge))
                    *r0_intervals
                +static_cast<std::size_t>(h_r0_intervals_view(edge));
        };
        // A counting sort by cell key is stable over the compact edge
        // order, so each cell's edges keep that order.
        auto cell_offsets = std::vector<int>(cell_count+1, 0);
        for (int edge=0; edge<edge_total; ++edge)
            ++cell_offsets[cell_of(edge)+1];
        for (std::size_t cell=0; cell<cell_count; ++cell)
            cell_offsets[cell+1] += cell_offsets[cell];
        auto cell_edges = std::vector<int>(
            static_cast<std::size_t>(edge_total), 0);
        {
            auto cursor = cell_offsets;
            for (int edge=0; edge<edge_total; ++edge)
                cell_edges[static_cast<std::size_t>(
                    cursor[cell_of(edge)]++)] = edge;
        }
        // The fixed-order chunk lists over the cells' slot ranges: one
        // work item writes one partial per (chunk item, cubic order,
        // basis), and one work item per cell combines the cell's chunk
        // partials in ascending item order into the cell's coefficient
        // adjoints.
        auto chunk_begins = std::vector<int>();
        auto chunk_ends = std::vector<int>();
        auto cell_chunk_offsets = std::vector<int>();
        build_gradient_chunk_lists(
            cell_offsets, &chunk_begins, &chunk_ends,
            &cell_chunk_offsets);
        const std::size_t chunk_count = chunk_begins.size();
        const std::size_t chunk_partial_elements
            = chunk_count*4*r0_functions;
        // Evaluator-owned views on the execution space's memory: they
        // keep capacity and grow with the compact edge stream, like the
        // other staged views.
        if (foundation_pipeline_r0_gradient_cell_edges.extent(0)
                < static_cast<std::size_t>(edge_total))
            foundation_pipeline_r0_gradient_cell_edges
                = Kokkos::View<int*>(
                    "foundation R0 gradient cell edges",
                    static_cast<std::size_t>(edge_total));
        if (foundation_pipeline_r0_gradient_edge_segments.extent(0)
                < static_cast<std::size_t>(edge_total))
            foundation_pipeline_r0_gradient_edge_segments
                = Kokkos::View<int*>(
                    "foundation R0 gradient edge segments",
                    static_cast<std::size_t>(edge_total));
        if (foundation_pipeline_r0_gradient_coefficient_adjoints
                .extent(0) < r0_coefficient_elements)
            foundation_pipeline_r0_gradient_coefficient_adjoints
                = Kokkos::View<double*>(
                    "foundation R0 gradient adjoints",
                    r0_coefficient_elements);
        if (foundation_pipeline_r0_gradient_chunk_begins.extent(0)
                < chunk_count)
            foundation_pipeline_r0_gradient_chunk_begins
                = Kokkos::View<int*>(
                    "foundation R0 gradient chunk begins",
                    chunk_count);
        if (foundation_pipeline_r0_gradient_chunk_ends.extent(0)
                < chunk_count)
            foundation_pipeline_r0_gradient_chunk_ends
                = Kokkos::View<int*>(
                    "foundation R0 gradient chunk ends",
                    chunk_count);
        if (foundation_pipeline_r0_gradient_cell_chunk_offsets
                .extent(0) < cell_count+1)
            foundation_pipeline_r0_gradient_cell_chunk_offsets
                = Kokkos::View<int*>(
                    "foundation R0 gradient cell chunk offsets",
                    cell_count+1);
        if (foundation_pipeline_r0_gradient_chunk_partials.extent(0)
                < chunk_partial_elements)
            foundation_pipeline_r0_gradient_chunk_partials
                = Kokkos::View<double*>(
                    "foundation R0 gradient chunk partials",
                    chunk_partial_elements);
        // The uploads run on the evaluator's execution space: a view
        // allocated with a label zero-initializes through an async fill
        // on that instance stream, and a space-less deep_copy uses the
        // default stream, so it could land before the fill and be
        // overwritten with zeros on a device backend. The upload mirrors
        // stay alive until the fence below: deep_copy on the instance
        // stream may return before the copy has read its source, so a
        // mirror destroyed at its own closing brace would leave the
        // device read dangling.
        const auto host_cell_edges = Kokkos::create_mirror_view(
            foundation_pipeline_r0_gradient_cell_edges);
        const auto host_edge_segments
            = Kokkos::create_mirror_view(
                foundation_pipeline_r0_gradient_edge_segments);
        if (edge_total > 0) {
            std::copy(cell_edges.begin(), cell_edges.end(),
                host_cell_edges.data());
            Kokkos::deep_copy(
                execution_space,
                foundation_pipeline_r0_gradient_cell_edges,
                host_cell_edges);
            std::copy(edge_segments.begin(), edge_segments.end(),
                host_edge_segments.data());
            Kokkos::deep_copy(
                execution_space,
                foundation_pipeline_r0_gradient_edge_segments,
                host_edge_segments);
        }
        const auto host_cell_chunk_offsets
            = Kokkos::create_mirror_view(
                foundation_pipeline_r0_gradient_cell_chunk_offsets);
        std::copy(cell_chunk_offsets.begin(),
            cell_chunk_offsets.end(),
            host_cell_chunk_offsets.data());
        Kokkos::deep_copy(
            execution_space,
            foundation_pipeline_r0_gradient_cell_chunk_offsets,
            host_cell_chunk_offsets);
        // The chunk lists keep capacity and grow like the grouping
        // views; the mirrors stay alive until the fence below, the same
        // lifetime rule the other uploads follow.
        const auto host_chunk_begins = Kokkos::create_mirror_view(
            foundation_pipeline_r0_gradient_chunk_begins);
        const auto host_chunk_ends = Kokkos::create_mirror_view(
            foundation_pipeline_r0_gradient_chunk_ends);
        if (chunk_count > 0) {
            std::copy(chunk_begins.begin(), chunk_begins.end(),
                host_chunk_begins.data());
            Kokkos::deep_copy(
                execution_space,
                foundation_pipeline_r0_gradient_chunk_begins,
                host_chunk_begins);
            std::copy(chunk_ends.begin(), chunk_ends.end(),
                host_chunk_ends.data());
            Kokkos::deep_copy(
                execution_space,
                foundation_pipeline_r0_gradient_chunk_ends,
                host_chunk_ends);
        }
        execution_space.fence(
            "Foundation pipeline R0 gradient table upload");
        const auto phi0_adj = foundation_pipeline_phi0_adj;
        const auto geometry = foundation_pipeline_geometry;
        const auto r0_coordinates
            = foundation_pipeline_r0_spline_coordinates;
        const auto edge_weights = foundation_pipeline_edge_weights;
        const auto cell_edges_view
            = foundation_pipeline_r0_gradient_cell_edges;
        const auto edge_segments_view
            = foundation_pipeline_r0_gradient_edge_segments;
        const auto chunk_begins_view
            = foundation_pipeline_r0_gradient_chunk_begins;
        const auto chunk_ends_view
            = foundation_pipeline_r0_gradient_chunk_ends;
        const auto cell_chunk_offsets_view
            = foundation_pipeline_r0_gradient_cell_chunk_offsets;
        auto chunk_partials
            = foundation_pipeline_r0_gradient_chunk_partials;
        auto table
            = foundation_pipeline_r0_gradient_coefficient_adjoints;
        const std::size_t segment_stride =
            active_count*basis_width;
        const bool have_weights = edge_weights.extent(0) != 0;
        Kokkos::parallel_for(
            "Foundation pipeline R0 gradient chunk fold",
            Kokkos::RangePolicy<
                std::remove_cv_t<decltype(execution_space)>,
                Kokkos::IndexType<std::size_t>>(
                execution_space, 0,
                chunk_count*r0_functions),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t item = index/r0_functions;
                const std::size_t basis = index%r0_functions;
                const int begin_slot = chunk_begins_view(item);
                const int end_slot = chunk_ends_view(item);
                double accumulator[4] = {0.0, 0.0, 0.0, 0.0};
                for (int slot=begin_slot; slot<end_slot; ++slot) {
                    const int edge = cell_edges_view(slot);
                    const std::size_t segment
                        = static_cast<std::size_t>(
                            edge_segments_view(edge));
                    const std::size_t row =
                        segment/(active_count+1);
                    const std::size_t species =
                        segment%(active_count+1);
                    // The stage stages the harmonics from (uz, ux, uy);
                    // this mirrors the host fold's solid_harmonics
                    // lambda term for term, once per edge. The
                    // multiply/add boundaries are materialized as
                    // volatile doubles the way long_range_kernels does,
                    // so the device compiler cannot contract them into
                    // fused multiply-adds and drift from the host
                    // fold's rounding in the last bit. The chunk
                    // partials sum in compact edge order and the
                    // combine adds them in ascending item order, so the
                    // parity test compares the compact_radial groups
                    // within contract A.
                    const double gx = static_cast<double>(
                        geometry(
                            4*static_cast<std::size_t>(edge)));
                    const double gy = static_cast<double>(
                        geometry(
                            4*static_cast<std::size_t>(edge)+1));
                    const double gz = static_cast<double>(
                        geometry(
                            4*static_cast<std::size_t>(edge)+2));
                    const double x = gz;
                    const double y = gx;
                    const double z = gy;
                    volatile double xx = x*x;
                    volatile double yy = y*y;
                    volatile double zz = z*z;
                    volatile double r2 = xx+yy+zz;
                    volatile double three_zz = 3.0*zz;
                    volatile double three_xx = 3.0*xx;
                    volatile double three_yy = 3.0*yy;
                    volatile double five_zz = 5.0*zz;
                    volatile double three_r2 = 3.0*r2;
                    const double f5 = five_zz-r2;
                    double s[16];
                    s[0] = 1.0;
                    s[1] = y;
                    s[2] = z;
                    s[3] = x;
                    s[4] = x*y;
                    s[5] = y*z;
                    s[6] = three_zz-r2;
                    s[7] = x*z;
                    s[8] = xx-yy;
                    s[9] = y*(three_xx-yy);
                    s[10] = x*y*z;
                    s[11] = y*f5;
                    s[12] = z*(five_zz-three_r2);
                    s[13] = x*f5;
                    s[14] = z*(xx-yy);
                    s[15] = x*(xx-three_yy);
                    const double weight = have_weights
                        ? edge_weights(
                            static_cast<std::size_t>(edge))
                        : 1.0;
                    const double x_spline = static_cast<double>(
                        r0_coordinates(
                            static_cast<std::size_t>(edge)));
                    const double basis_order[4] = {
                        1.0, x_spline, x_spline*x_spline,
                        x_spline*x_spline*x_spline};
                    double radial_adjoint = 0.0;
                    for (int lm=0; lm<harmonics; ++lm) {
                        int l = 0;
                        while ((l+1)*(l+1) <= lm)
                            ++l;
                        const int m = lm-l*l;
                        const std::size_t adjoint_base =
                            static_cast<std::size_t>(num_nodes)
                                *static_cast<std::size_t>(l)
                                *static_cast<std::size_t>(l)
                                *segment_stride
                            +(row
                                *(static_cast<std::size_t>(2*l+1))
                                +static_cast<std::size_t>(m))
                                *segment_stride
                            +species*basis_width;
                        // The host fold rounds each product before the
                        // add.
                        volatile double scaled = sn_norm_c[
                            static_cast<std::size_t>(lm)]
                            *static_cast<double>(
                                phi0_adj(adjoint_base+basis));
                        volatile double term = scaled*s[lm];
                        radial_adjoint += term;
                    }
                    radial_adjoint *= weight;
                    for (int order=0; order<4; ++order) {
                        volatile double contribution =
                            radial_adjoint*basis_order[order];
                        accumulator[order] += contribution;
                    }
                }
                for (int order=0; order<4; ++order)
                    chunk_partials(
                        (item*4+static_cast<std::size_t>(order))
                            *r0_functions+basis)
                        = accumulator[order];
            });
        Kokkos::parallel_for(
            "Foundation pipeline R0 gradient chunk combine",
            Kokkos::RangePolicy<
                std::remove_cv_t<decltype(execution_space)>,
                Kokkos::IndexType<std::size_t>>(
                execution_space, 0,
                cell_count*4*r0_functions),
            KOKKOS_LAMBDA (const std::size_t index) {
                const std::size_t cell = index/(4*r0_functions);
                const std::size_t remainder = index%(4*r0_functions);
                const std::size_t order = remainder/r0_functions;
                const std::size_t basis = remainder%r0_functions;
                // The cell's chunk partials in ascending item order: the
                // fixed order keeps a replay repeatable, and the combine
                // writes the cell's entry exactly once.
                double accumulator = 0.0;
                const int begin_item = cell_chunk_offsets_view(cell);
                const int end_item = cell_chunk_offsets_view(cell+1);
                for (int item=begin_item; item<end_item; ++item)
                    accumulator += chunk_partials(
                        (static_cast<std::size_t>(item)*4+order)
                            *r0_functions+basis);
                table((cell*4+order)*r0_functions+basis)
                    = accumulator;
            });
        // Both phases run on the evaluator's instance stream while the
        // space-less mirror copy below uses the default stream, so the
        // fold must fence before the table is read back.
        execution_space.fence(
            "Foundation pipeline R0 gradient coefficient fold");

        // Download the table into the host vector the transpose below
        // reads, so everything after the fold is shared with the host
        // replay.
        const auto h_table = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),
            foundation_pipeline_r0_gradient_coefficient_adjoints);
        std::copy(
            h_table.data(),
            h_table.data()
                +static_cast<std::ptrdiff_t>(r0_coefficient_elements),
            r0_coefficient_adjoints.begin());
    } else {
        const std::size_t segment_stride =
            active_count*basis_width;
        // Reused per (row, species) segment: no allocation inside the
        // loop.
        auto adjoint_column = std::vector<double>(
            static_cast<std::size_t>(harmonics)*basis_width, 0.0);

        for (int row=0; row<num_nodes; ++row)
            for (std::size_t species=0; species<active_count; ++species) {
                const std::size_t segment =
                    static_cast<std::size_t>(row)*(active_count+1)
                    +species;
                const int begin = h_neighbor_offsets(segment);
                const int end = h_neighbor_offsets(segment+1);
                if (begin >= end)
                    continue;
                // The normalized phi0 adjoint column block for this
                // (row, species) segment: one base per lm.
                std::array<std::size_t, 16> adjoint_base{};
                for (int lm=0; lm<harmonics; ++lm) {
                    int l = 0;
                    while ((l+1)*(l+1) <= lm)
                        ++l;
                    const int m = lm-l*l;
                    adjoint_base[static_cast<std::size_t>(lm)] =
                        static_cast<std::size_t>(num_nodes)
                            *static_cast<std::size_t>(l)*l*segment_stride
                        +(static_cast<std::size_t>(row)
                            *static_cast<std::size_t>(2*l+1)
                            +static_cast<std::size_t>(m))
                            *segment_stride
                        +species*basis_width;
                }
                for (int lm=0; lm<harmonics; ++lm)
                    for (std::size_t basis=0; basis<basis_width; ++basis)
                        adjoint_column[
                            static_cast<std::size_t>(lm)*basis_width
                            +basis] =
                            sn_norm_c[static_cast<std::size_t>(lm)]
                            *static_cast<double>(
                                h_phi0_adj(
                                    adjoint_base[static_cast<std::size_t>(lm)]
                                    +basis));
                for (int edge=begin; edge<end; ++edge) {
                    double s[16];
                    solid_harmonics(
                        static_cast<double>(h_geometry(4*edge)),
                        static_cast<double>(h_geometry(4*edge+1)),
                        static_cast<double>(h_geometry(4*edge+2)),
                        s);
                    const double weight = h_edge_weights.extent(0) != 0
                        ? h_edge_weights(edge) : 1.0;
                    const std::size_t pair =
                        static_cast<std::size_t>(h_pair_types(edge));
                    const std::size_t interval = static_cast<std::size_t>(
                        h_r0_intervals_view(edge));
                    const double x = static_cast<double>(
                        h_r0_coordinates(edge));
                    const double basis_order[4] = {
                        1.0, x, x*x, x*x*x};
                    const std::size_t coefficient_base =
                        (pair*r0_intervals+interval)*4*r0_functions;
                    for (std::size_t basis=0; basis<basis_width; ++basis) {
                        double radial_adjoint = 0.0;
                        for (int lm=0; lm<harmonics; ++lm)
                            radial_adjoint += adjoint_column[
                                static_cast<std::size_t>(lm)*basis_width
                                +basis]*s[lm];
                        radial_adjoint *= weight;
                        if (radial_adjoint == 0.0)
                            continue;
                        for (int order=0; order<4; ++order)
                            r0_coefficient_adjoints[
                                coefficient_base
                                +static_cast<std::size_t>(order)
                                    *r0_functions
                                +basis] += radial_adjoint
                                *basis_order[order];
                    }
                }
            }
    }
    // The active triangular pair enumeration the r0 and r1 coefficient
    // tables share; both network reverses walk it.
    auto active_pair_types = std::vector<std::pair<int,int>>();
    active_pair_types.reserve(pair_count);
    for (std::size_t lo=0; lo<active_count; ++lo)
        for (std::size_t hi=lo; hi<active_count; ++hi)
            active_pair_types.emplace_back(active_types[lo], active_types[hi]);
    {
        const auto nodal_adjoints =
            compact_radial_model->transpose_spline_coefficients(
                "R0", r0_coefficient_adjoints,
                static_cast<int>(pair_count),
                static_cast<int>(r0_functions));
        auto nodal_activations =
            std::vector<const CompactRadialNetworkActivations*>();
        nodal_activations.reserve(active_pair_types.size());
        for (const auto& pair : active_pair_types)
            nodal_activations.push_back(
                &foundation_gradient_network_activations(
                    "R0", pair.first, pair.second, true));
        const auto network_gradients =
            compact_radial_model->backpropagate_network_nodal_values(
                "R0", active_pair_types, nodal_adjoints, nodal_activations,
                true, projection_gradient);
        for (std::size_t layer=0;
                layer<network_gradients.weights.size();
                ++layer) {
            auto& destination = execution_parameter_gradient_group(
                "compact_radial.R0.weights."+std::to_string(layer)).values;
            if (destination.size()
                != network_gradients.weights[layer].size())
                throw std::runtime_error(
                    "Foundation R0 compact-network gradient extent is "
                    "inconsistent.");
            destination = network_gradients.weights[layer];
        }
    }
    const auto second_interaction_start = std::chrono::steady_clock::now();
    if (two_interactions) {
        // The A1 group: the transpose of the a1 forward GEMM contracts
        // the retained phi1 slab with the retained a1 adjoint.
        std::array<std::size_t, 4> phi_paths{};
        for (int l=0; l<static_cast<int>(edge_orders); ++l)
            phi_paths[static_cast<std::size_t>(l)] =
                A1_weights(l).extent(0)
                /static_cast<std::size_t>(channels);
        const auto phi1_layout = symmetrix::foundation_pipeline::
            Phi1SlabDescriptor::make(
                num_nodes, foundation_pipeline_workspace_capacity_nodes, 3,
                static_cast<int>(channels), phi_paths);
        if (kokkos_replay) {
            // The kokkos replay: the A1 group's counterpart of the dQ
            // call - the a1 adjoint's transposed double copy is the
            // input, the phi1 double copy the weights (the a1 forward
            // GEMM's operands swapped) - computing the transposed A1
            // group per l in double on the execution space. The small
            // result is downloaded once and the host loop below
            // scatters it per l into the published group.
            const auto execution_space = factorized_execution_space;
            if (foundation_pipeline_gradient_phi1_double.extent(0)
                    < foundation_pipeline_phi1.extent(0))
                foundation_pipeline_gradient_phi1_double
                    = Kokkos::View<double*>(
                        "foundation A1 phi1 double copy",
                        foundation_pipeline_phi1.extent(0));
            if (foundation_pipeline_gradient_a1_adj_trans.extent(0)
                    < foundation_pipeline_a1_adj.extent(0))
                foundation_pipeline_gradient_a1_adj_trans
                    = Kokkos::View<double*>(
                        "foundation A1 a1 adjoint transpose",
                        foundation_pipeline_a1_adj.extent(0));
            const auto phi1_double
                = foundation_pipeline_gradient_phi1_double;
            const auto a1_adj_trans
                = foundation_pipeline_gradient_a1_adj_trans;
            {
                const auto phi1_source = foundation_pipeline_phi1;
                Kokkos::parallel_for(
                    "Foundation pipeline A1 phi1 double copy",
                    Kokkos::RangePolicy<
                        std::remove_cv_t<decltype(execution_space)>,
                        Kokkos::IndexType<std::size_t>>(
                        execution_space, 0, phi1_source.extent(0)),
                    KOKKOS_LAMBDA (const std::size_t index) {
                        phi1_double(index)
                            = static_cast<double>(phi1_source(index));
                    });
            }
            std::size_t a1_gradient_elements = 0;
            for (std::size_t l=0; l<edge_orders; ++l)
                a1_gradient_elements += checked_product(
                    {phi_paths[static_cast<std::size_t>(l)],
                     static_cast<std::size_t>(channels),
                     static_cast<std::size_t>(channels)});
            if (foundation_pipeline_gradient_a1_gradient_trans.extent(0)
                    < a1_gradient_elements)
                foundation_pipeline_gradient_a1_gradient_trans
                    = Kokkos::View<double*>(
                        "foundation A1 transposed gradient",
                        a1_gradient_elements);
            const auto a1_gradient_trans
                = foundation_pipeline_gradient_a1_gradient_trans;
            std::vector<FoundationGemmProduct<double>> a1_products;
            std::vector<FoundationGemmProduct<double>> a1_cblas_blocks;
            std::vector<FoundationGemmProduct<double>> a1_tile_products;
            std::vector<double> a1_tile_weights;
            std::vector<std::size_t> a1_tile_offsets;
            const auto a1_adj_source = foundation_pipeline_a1_adj;
            std::size_t a1_gradient_offset = 0;
            for (std::size_t l=0; l<edge_orders; ++l) {
                const std::size_t paths =
                    phi_paths[static_cast<std::size_t>(l)];
                const std::size_t rows =
                    static_cast<std::size_t>(num_nodes)*(2*l+1);
                const std::size_t slab = static_cast<std::size_t>(
                    phi1_layout.slab_offset(static_cast<int>(l)));
                const std::size_t angular_slab = static_cast<std::size_t>(
                    angular_layout.slab_offset(static_cast<int>(l)));
                if (rows > 0)
                    Kokkos::parallel_for(
                        "Foundation pipeline A1 adjoint transpose",
                        Kokkos::RangePolicy<
                            std::remove_cv_t<decltype(execution_space)>,
                            Kokkos::IndexType<std::size_t>>(
                            execution_space, 0,
                            rows*static_cast<std::size_t>(channels)),
                        KOKKOS_LAMBDA (const std::size_t index) {
                            const std::size_t row
                                = index
                                /static_cast<std::size_t>(channels);
                            const std::size_t column
                                = index
                                %static_cast<std::size_t>(channels);
                            a1_adj_trans(
                                angular_slab+column*rows+row)
                                = static_cast<double>(
                                    a1_adj_source(
                                        angular_slab
                                        +row*static_cast<std::size_t>(
                                            channels)
                                        +column));
                        });
                FoundationGemmMatrix<double> input(
                    a1_adj_trans.data()+angular_slab,
                    static_cast<std::size_t>(channels), rows);
                FoundationGemmMatrix<double> weights(
                    phi1_double.data()+slab, rows,
                    paths*static_cast<std::size_t>(channels));
                FoundationGemmMatrix<double> output(
                    a1_gradient_trans.data()+a1_gradient_offset,
                    static_cast<std::size_t>(channels),
                    paths*static_cast<std::size_t>(channels));
                a1_products.push_back(make_foundation_gemm_product(
                    input, weights, output));
                a1_gradient_offset += checked_product(
                    {paths, static_cast<std::size_t>(channels),
                     static_cast<std::size_t>(channels)});
            }
            launch_foundation_gemm(
                "Foundation pipeline A1 gradient GEMM",
                select_foundation_gemm_policy(execution_space),
                execution_space, false, a1_products, a1_cblas_blocks,
                a1_tile_products, a1_tile_weights, a1_tile_offsets);
            execution_space.fence(
                "Foundation pipeline A1 gradient GEMM");
            const auto h_a1_trans
                = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), a1_gradient_trans);
            a1_gradient_offset = 0;
            for (std::size_t l=0; l<edge_orders; ++l) {
                auto& A1_gradient = execution_parameter_gradient_group(
                    "A1_weights.l"+std::to_string(l)).values;
                const std::size_t paths =
                    phi_paths[static_cast<std::size_t>(l)];
                const std::size_t elements
                    = paths*static_cast<std::size_t>(channels)
                        *static_cast<std::size_t>(channels);
                for (std::size_t flat=0; flat<elements; ++flat) {
                    const std::size_t p
                        = flat/static_cast<std::size_t>(channels);
                    const std::size_t out
                        = flat%static_cast<std::size_t>(channels);
                    A1_gradient[flat] = h_a1_trans(
                        a1_gradient_offset+out*paths
                            *static_cast<std::size_t>(channels)+p);
                }
                a1_gradient_offset += elements;
            }
        } else {
            const auto h_phi1 = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), foundation_pipeline_phi1);
            const auto h_a1_adj = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), foundation_pipeline_a1_adj);
            for (int l=0; l<static_cast<int>(edge_orders); ++l) {
                auto& A1_gradient = execution_parameter_gradient_group(
                    "A1_weights.l"+std::to_string(l)).values;
                const std::size_t paths =
                    phi_paths[static_cast<std::size_t>(l)];
                const std::size_t slab = static_cast<std::size_t>(
                    phi1_layout.slab_offset(l));
                const std::size_t angular_slab = static_cast<std::size_t>(
                    angular_layout.slab_offset(l));
                const std::size_t row_stride =
                    static_cast<std::size_t>(2*l+1)*paths
                    *static_cast<std::size_t>(channels);
                for (int row=0; row<num_nodes; ++row)
                    for (int component=0; component<2*l+1; ++component) {
                        const std::size_t row_base =
                            static_cast<std::size_t>(row)*row_stride
                            +static_cast<std::size_t>(component)*paths
                                *static_cast<std::size_t>(channels);
                        const Precision* phi_row =
                            h_phi1.data()+slab+row_base;
                        const Precision* adjoint_row =
                            h_a1_adj.data()+angular_slab
                            +static_cast<std::size_t>(row)
                                *static_cast<std::size_t>(2*l+1)
                                *static_cast<std::size_t>(channels)
                            +static_cast<std::size_t>(component)
                                *static_cast<std::size_t>(channels);
                        for (std::size_t lp=0; lp<paths; ++lp)
                            for (int input=0; input<channels; ++input) {
                                const double phi_value = static_cast<double>(
                                    phi_row[lp
                                        *static_cast<std::size_t>(channels)
                                        +static_cast<std::size_t>(input)]);
                                if (phi_value == 0.0)
                                    continue;
                                double* gradient_row = A1_gradient.data()
                                    +(lp*static_cast<std::size_t>(channels)
                                        +static_cast<std::size_t>(input))
                                        *static_cast<std::size_t>(channels);
                                for (int out=0; out<channels; ++out)
                                    gradient_row[out] += phi_value
                                        *static_cast<double>(
                                            adjoint_row[out]);
                            }
                    }
            }
        }
        // The R1 network group: the second-interaction fold's transpose.
        // The r1 table holds the projected pair network output the r1
        // forward stage evaluates per edge, so the retained phi1 adjoint
        // chains back through each edge's harmonics and source H1 values
        // into the spline coefficient adjoints, and the network reverse
        // runs over the full projected output.
        // The value-slab mirrors here feed only the host fold branch
        // below (the kokkos fold reads the execution space's views), so
        // they stay empty views in kokkos mode; the int topology
        // mirrors both branches' preparation reads stay in either mode.
        // The Phi1 table mirrors are model constants: the evaluator
        // caches them across replays and retakes them when a model load
        // replaces the tables. The topology mirrors above are per edge
        // and per row, so they stay per replay.
        const auto h_phi1_adj = mirror_or_empty(
            foundation_pipeline_phi1_adj);
        const auto h_h1 = mirror_or_empty(foundation_pipeline_h1);
        const auto h_r1_intervals_view = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), foundation_pipeline_r1_spline_intervals);
        const auto h_r1_coordinates = mirror_or_empty(
            foundation_pipeline_r1_spline_coordinates);
        const auto h_source_rows = mirror_or_empty(
            foundation_pipeline_source_rows);
        const auto h_receiver_offsets = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), foundation_pipeline_receiver_offsets);
        const void* const phi1_tables_identity = Phi1_lme.data();
        if (foundation_pipeline_gradient_phi1_tables_identity
                != phi1_tables_identity) {
            const auto cache_table = [] (const auto& view, auto& host) {
                const auto mirror = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), view);
                host.assign(
                    mirror.data(), mirror.data()+mirror.extent(0));
            };
            cache_table(
                Phi1_lme, foundation_pipeline_gradient_phi1_lme_host);
            cache_table(
                Phi1_lelm1lm2,
                foundation_pipeline_gradient_phi1_lelm1lm2_host);
            cache_table(
                Phi1_clebsch_gordan,
                foundation_pipeline_gradient_phi1_clebsch_gordan_host);
            cache_table(
                Phi1_lm1, foundation_pipeline_gradient_phi1_lm1_host);
            cache_table(
                Phi1_lm2, foundation_pipeline_gradient_phi1_lm2_host);
            cache_table(
                Phi1_lel1l2,
                foundation_pipeline_gradient_phi1_lel1l2_host);
            cache_table(
                Phi1_l, foundation_pipeline_gradient_phi1_l_host);
            foundation_pipeline_gradient_phi1_tables_identity
                = phi1_tables_identity;
        }
        const auto& h_phi1_lme
            = foundation_pipeline_gradient_phi1_lme_host;
        const auto& h_phi1_row_of_term
            = foundation_pipeline_gradient_phi1_lelm1lm2_host;
        const auto& h_phi1_coefficients
            = foundation_pipeline_gradient_phi1_clebsch_gordan_host;
        const auto& h_phi1_lm1
            = foundation_pipeline_gradient_phi1_lm1_host;
        const auto& h_phi1_lm2
            = foundation_pipeline_gradient_phi1_lm2_host;
        const auto& h_phi1_path_of_row
            = foundation_pipeline_gradient_phi1_lel1l2_host;
        const auto& h_phi1_path_l
            = foundation_pipeline_gradient_phi1_l_host;
        std::array<std::size_t, 4> phi_offsets{};
        for (int l=1; l<4; ++l)
            phi_offsets[static_cast<std::size_t>(l)] =
                phi_offsets[static_cast<std::size_t>(l-1)]
                +static_cast<std::size_t>(2*(l-1)+1)
                    *phi_paths[static_cast<std::size_t>(l-1)];
        const std::size_t term_count = h_phi1_lme.size();
        const bool rebuild_terms
            = !foundation_pipeline_gradient_r1_terms_valid
            || foundation_pipeline_gradient_r1_terms_nodes != num_nodes
            || foundation_pipeline_gradient_r1_terms_paths != phi_paths;
        if (rebuild_terms) {
            auto& terms = foundation_pipeline_gradient_r1_terms;
            terms.clear();
            terms.reserve(term_count);
            for (std::size_t term=0; term<term_count; ++term) {
                const int lme = h_phi1_lme[term];
                const int row = h_phi1_row_of_term[term];
                const std::size_t path =
                    static_cast<std::size_t>(h_phi1_path_of_row[row]);
                const int lm1 = h_phi1_lm1[row];
                const int lm2 = h_phi1_lm2[row];
                if (path >= h_phi1_path_l.size())
                    throw std::runtime_error(
                        "Foundation R1 gradient path is out of range.");
                const int l = h_phi1_path_l[path];
                if (l < 0 || l >= static_cast<int>(edge_orders))
                    throw std::runtime_error(
                        "Foundation R1 gradient output group is out of "
                        "range.");
                const std::size_t local_offset =
                    static_cast<std::size_t>(lme)
                    -phi_offsets[static_cast<std::size_t>(l)];
                if (lme < static_cast<int>(
                        phi_offsets[static_cast<std::size_t>(l)])
                    || local_offset
                        >= static_cast<std::size_t>(2*l+1)
                            *phi_paths[static_cast<std::size_t>(l)])
                    throw std::runtime_error(
                        "Foundation R1 gradient output component is out of "
                        "range.");
                int l2 = 0;
                while ((l2+1)*(l2+1) <= lm2)
                    ++l2;
                const int m2 = lm2-l2*l2;
                FoundationR1GradientTerm replay;
                replay.lm1 = lm1;
                replay.lm2 = lm2;
                replay.path = path;
                replay.coefficient = static_cast<double>(
                    h_phi1_coefficients[term]);
                replay.phi1_slab = static_cast<std::size_t>(
                    phi1_layout.slab_offset(l));
                replay.phi1_row_stride = static_cast<std::size_t>(2*l+1)
                    *phi_paths[static_cast<std::size_t>(l)]
                    *static_cast<std::size_t>(channels);
                replay.phi1_lme_local = local_offset
                    *static_cast<std::size_t>(channels);
                replay.h1_slab = static_cast<std::size_t>(num_nodes)
                    *static_cast<std::size_t>(l2)*l2
                    *static_cast<std::size_t>(channels);
                replay.h1_row_stride = static_cast<std::size_t>(2*l2+1)
                    *static_cast<std::size_t>(channels);
                replay.h1_m = static_cast<std::size_t>(m2)
                    *static_cast<std::size_t>(channels);
                terms.push_back(replay);
            }
            foundation_pipeline_gradient_r1_terms_nodes = num_nodes;
            foundation_pipeline_gradient_r1_terms_paths = phi_paths;
            foundation_pipeline_gradient_r1_terms_valid = true;
        }
        const auto& terms = foundation_pipeline_gradient_r1_terms;
        auto r1_coefficient_adjoints = std::vector<double>(
            r1_coefficient_elements, 0.0);
        if (execution_parameter_gradient_replay == "kokkos") {
            // The kokkos replay: the R1 fold runs as one parallel_for
            // over the R1 coefficient cells on the evaluator's
            // execution space, the R0 fold's counterpart. The compact
            // edges are grouped by R1 coefficient cell (pair type, R1
            // interval) with each cell's edges kept in compact edge
            // order, so one work item sums its cell's edges serially in
            // that order and accumulates each contribution into the
            // cell's 4*r1_functions adjoints exactly the way the host
            // fold does (the launch shape is the builder's, the edge
            // order is not); the finished table is downloaded into the
            // host vector the transpose below reads, and no atomicAdd
            // reaches the table.
            const auto execution_space = factorized_execution_space;
            const int edge_total = num_nodes > 0
                ? h_receiver_offsets(num_nodes) : 0;
            const std::size_t cell_count = pair_count*r1_intervals;
            // The per-edge receiver row, walked exactly the way the
            // host fold walks the receiver offsets.
            auto edge_rows = std::vector<int>(
                static_cast<std::size_t>(edge_total), 0);
            for (int row=0; row<num_nodes; ++row)
                for (int edge=h_receiver_offsets(row);
                    edge<h_receiver_offsets(row+1); ++edge)
                    edge_rows[static_cast<std::size_t>(edge)] = row;
            const auto cell_of = [&h_pair_types, &h_r1_intervals_view,
                r1_intervals] (const int edge) {
                return static_cast<std::size_t>(h_pair_types(edge))
                        *r1_intervals
                    +static_cast<std::size_t>(h_r1_intervals_view(edge));
            };
            // A counting sort by cell key is stable over the compact
            // edge order, so each cell's edges keep that order.
            auto cell_offsets = std::vector<int>(cell_count+1, 0);
            for (int edge=0; edge<edge_total; ++edge)
                ++cell_offsets[cell_of(edge)+1];
            for (std::size_t cell=0; cell<cell_count; ++cell)
                cell_offsets[cell+1] += cell_offsets[cell];
            auto cell_edges = std::vector<int>(
                static_cast<std::size_t>(edge_total), 0);
            {
                auto cursor = cell_offsets;
                for (int edge=0; edge<edge_total; ++edge)
                    cell_edges[static_cast<std::size_t>(
                        cursor[cell_of(edge)]++)] = edge;
            }
            // The fixed-order chunk lists over the cells' slot ranges:
            // one work item writes one partial per (chunk item, cubic
            // order, function), and one work item per cell combines the
            // cell's chunk partials in ascending item order into the
            // cell's coefficient adjoints.
            auto chunk_begins = std::vector<int>();
            auto chunk_ends = std::vector<int>();
            auto cell_chunk_offsets = std::vector<int>();
            build_gradient_chunk_lists(
                cell_offsets, &chunk_begins, &chunk_ends,
                &cell_chunk_offsets);
            const std::size_t chunk_count = chunk_begins.size();
            const std::size_t chunk_partial_elements
                = chunk_count*4*r1_functions;
            // The term table the host built above, packed for the
            // execution space as r1_term_stride doubles per term in the
            // layout the header comment states.
            enum : std::size_t {
                r1_term_lm1,
                r1_term_path,
                r1_term_coefficient,
                r1_term_phi1_slab,
                r1_term_phi1_row_stride,
                r1_term_phi1_lme_local,
                r1_term_h1_slab,
                r1_term_h1_row_stride,
                r1_term_h1_m,
                r1_term_stride
            };
            const std::size_t term_count = terms.size();
            // Evaluator-owned views on the execution space's memory:
            // they keep capacity and grow with the compact edge stream,
            // like the other staged views.
            if (foundation_pipeline_r1_gradient_cell_edges.extent(0)
                    < static_cast<std::size_t>(edge_total))
                foundation_pipeline_r1_gradient_cell_edges
                    = Kokkos::View<int*>(
                        "foundation R1 gradient cell edges",
                        static_cast<std::size_t>(edge_total));
            if (foundation_pipeline_r1_gradient_edge_rows.extent(0)
                    < static_cast<std::size_t>(edge_total))
                foundation_pipeline_r1_gradient_edge_rows
                    = Kokkos::View<int*>(
                        "foundation R1 gradient edge rows",
                        static_cast<std::size_t>(edge_total));
            if (foundation_pipeline_r1_gradient_chunk_begins.extent(0)
                    < chunk_count)
                foundation_pipeline_r1_gradient_chunk_begins
                    = Kokkos::View<int*>(
                        "foundation R1 gradient chunk begins",
                        chunk_count);
            if (foundation_pipeline_r1_gradient_chunk_ends.extent(0)
                    < chunk_count)
                foundation_pipeline_r1_gradient_chunk_ends
                    = Kokkos::View<int*>(
                        "foundation R1 gradient chunk ends",
                        chunk_count);
            if (foundation_pipeline_r1_gradient_cell_chunk_offsets
                    .extent(0) < cell_count+1)
                foundation_pipeline_r1_gradient_cell_chunk_offsets
                    = Kokkos::View<int*>(
                        "foundation R1 gradient cell chunk offsets",
                        cell_count+1);
            if (foundation_pipeline_r1_gradient_chunk_partials.extent(0)
                    < chunk_partial_elements)
                foundation_pipeline_r1_gradient_chunk_partials
                    = Kokkos::View<double*>(
                        "foundation R1 gradient chunk partials",
                        chunk_partial_elements);
            if (foundation_pipeline_r1_gradient_terms.extent(0)
                    < term_count*r1_term_stride)
                foundation_pipeline_r1_gradient_terms
                    = Kokkos::View<double*>(
                        "foundation R1 gradient terms",
                        term_count*r1_term_stride);
            if (foundation_pipeline_r1_gradient_coefficient_adjoints
                    .extent(0) < r1_coefficient_elements)
                foundation_pipeline_r1_gradient_coefficient_adjoints
                    = Kokkos::View<double*>(
                        "foundation R1 gradient adjoints",
                        r1_coefficient_elements);
            // The uploads run on the evaluator's execution space: a view
            // allocated with a label zero-initializes through an async
            // fill on that instance stream, and a space-less deep_copy
            // uses the default stream, so it could land before the fill
            // and be overwritten with zeros on a device backend. The
            // upload mirrors stay alive until the fence below:
            // deep_copy on the instance stream may return before the
            // copy has read its source, so a mirror destroyed at its own
            // closing brace would leave the device read dangling.
            const auto host_cell_edges = Kokkos::create_mirror_view(
                foundation_pipeline_r1_gradient_cell_edges);
            const auto host_edge_rows
                = Kokkos::create_mirror_view(
                    foundation_pipeline_r1_gradient_edge_rows);
            if (edge_total > 0) {
                std::copy(cell_edges.begin(), cell_edges.end(),
                    host_cell_edges.data());
                Kokkos::deep_copy(
                    execution_space,
                    foundation_pipeline_r1_gradient_cell_edges,
                    host_cell_edges);
                std::copy(edge_rows.begin(), edge_rows.end(),
                    host_edge_rows.data());
                Kokkos::deep_copy(
                    execution_space,
                    foundation_pipeline_r1_gradient_edge_rows,
                    host_edge_rows);
            }
            const auto host_cell_chunk_offsets
                = Kokkos::create_mirror_view(
                    foundation_pipeline_r1_gradient_cell_chunk_offsets);
            std::copy(cell_chunk_offsets.begin(),
                cell_chunk_offsets.end(),
                host_cell_chunk_offsets.data());
            Kokkos::deep_copy(
                execution_space,
                foundation_pipeline_r1_gradient_cell_chunk_offsets,
                host_cell_chunk_offsets);
            // The chunk lists keep capacity and grow like the grouping
            // views; the mirrors stay alive until the fence below, the
            // same lifetime rule the other uploads follow.
            const auto host_chunk_begins = Kokkos::create_mirror_view(
                foundation_pipeline_r1_gradient_chunk_begins);
            const auto host_chunk_ends = Kokkos::create_mirror_view(
                foundation_pipeline_r1_gradient_chunk_ends);
            if (chunk_count > 0) {
                std::copy(chunk_begins.begin(), chunk_begins.end(),
                    host_chunk_begins.data());
                Kokkos::deep_copy(
                    execution_space,
                    foundation_pipeline_r1_gradient_chunk_begins,
                    host_chunk_begins);
                std::copy(chunk_ends.begin(), chunk_ends.end(),
                    host_chunk_ends.data());
                Kokkos::deep_copy(
                    execution_space,
                    foundation_pipeline_r1_gradient_chunk_ends,
                    host_chunk_ends);
            }
            const auto host_terms = Kokkos::create_mirror_view(
                foundation_pipeline_r1_gradient_terms);
            if (term_count > 0) {
                for (std::size_t term=0; term<term_count; ++term) {
                    const FoundationR1GradientTerm& entry = terms[term];
                    host_terms(term*r1_term_stride+r1_term_lm1) =
                        static_cast<double>(entry.lm1);
                    host_terms(term*r1_term_stride+r1_term_path) =
                        static_cast<double>(entry.path);
                    host_terms(
                        term*r1_term_stride+r1_term_coefficient) =
                        entry.coefficient;
                    host_terms(
                        term*r1_term_stride+r1_term_phi1_slab) =
                        static_cast<double>(entry.phi1_slab);
                    host_terms(
                        term*r1_term_stride+r1_term_phi1_row_stride) =
                        static_cast<double>(entry.phi1_row_stride);
                    host_terms(
                        term*r1_term_stride+r1_term_phi1_lme_local) =
                        static_cast<double>(entry.phi1_lme_local);
                    host_terms(term*r1_term_stride+r1_term_h1_slab) =
                        static_cast<double>(entry.h1_slab);
                    host_terms(
                        term*r1_term_stride+r1_term_h1_row_stride) =
                        static_cast<double>(entry.h1_row_stride);
                    host_terms(term*r1_term_stride+r1_term_h1_m) =
                        static_cast<double>(entry.h1_m);
                }
                Kokkos::deep_copy(
                    execution_space,
                    foundation_pipeline_r1_gradient_terms,
                    host_terms);
            }
            execution_space.fence(
                "Foundation pipeline R1 gradient table upload");
            // The chunk combine writes every coefficient table entry
            // exactly once, so the table needs no per-replay zero fill;
            // no work item accumulates into an entry another wrote.
            const auto phi1_adj = foundation_pipeline_phi1_adj;
            const auto h1 = foundation_pipeline_h1;
            const auto geometry = foundation_pipeline_geometry;
            const auto r1_coordinates
                = foundation_pipeline_r1_spline_coordinates;
            const auto source_rows = foundation_pipeline_source_rows;
            const auto edge_weights = foundation_pipeline_edge_weights;
            const auto cell_edges_view
                = foundation_pipeline_r1_gradient_cell_edges;
            const auto edge_rows_view
                = foundation_pipeline_r1_gradient_edge_rows;
            const auto terms_view
                = foundation_pipeline_r1_gradient_terms;
            const auto chunk_begins_view
                = foundation_pipeline_r1_gradient_chunk_begins;
            const auto chunk_ends_view
                = foundation_pipeline_r1_gradient_chunk_ends;
            const auto cell_chunk_offsets_view
                = foundation_pipeline_r1_gradient_cell_chunk_offsets;
            auto chunk_partials
                = foundation_pipeline_r1_gradient_chunk_partials;
            auto table
                = foundation_pipeline_r1_gradient_coefficient_adjoints;
            const bool have_weights = edge_weights.extent(0) != 0;
            Kokkos::parallel_for(
                "Foundation pipeline R1 gradient chunk fold",
                Kokkos::RangePolicy<
                    std::remove_cv_t<decltype(execution_space)>,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    chunk_count*r1_functions),
                KOKKOS_LAMBDA (const std::size_t index) {
                    const std::size_t item = index/r1_functions;
                    const std::size_t function = index%r1_functions;
                    const std::size_t path = function
                        /static_cast<std::size_t>(channels);
                    const std::size_t channel = function
                        %static_cast<std::size_t>(channels);
                    const int begin_slot = chunk_begins_view(item);
                    const int end_slot = chunk_ends_view(item);
                    double accumulator[4] = {
                        0.0, 0.0, 0.0, 0.0};
                    for (int slot=begin_slot; slot<end_slot; ++slot) {
                        const int edge = cell_edges_view(slot);
                        const std::size_t row = static_cast<std::size_t>(
                            edge_rows_view(edge));
                        // The stage stages the harmonics from
                        // (uz, ux, uy); this mirrors the host fold's
                        // solid_harmonics lambda term for term. The
                        // multiply/add boundaries are materialized as
                        // volatile doubles the way long_range_kernels
                        // does, so the device compiler cannot contract
                        // them into fused multiply-adds and drift from
                        // the host fold's rounding in the last bit. The
                        // chunk partials sum in compact edge order and
                        // the combine adds them in ascending item order,
                        // so the parity test compares the compact_radial
                        // groups within contract A.
                        const double gx = static_cast<double>(
                            geometry(
                                4*static_cast<std::size_t>(edge)));
                        const double gy = static_cast<double>(
                            geometry(
                                4*static_cast<std::size_t>(edge)+1));
                        const double gz = static_cast<double>(
                            geometry(
                                4*static_cast<std::size_t>(edge)+2));
                        const double x = gz;
                        const double y = gx;
                        const double z = gy;
                        volatile double xx = x*x;
                        volatile double yy = y*y;
                        volatile double zz = z*z;
                        volatile double r2 = xx+yy+zz;
                        volatile double three_zz = 3.0*zz;
                        volatile double three_xx = 3.0*xx;
                        volatile double three_yy = 3.0*yy;
                        volatile double five_zz = 5.0*zz;
                        volatile double three_r2 = 3.0*r2;
                        const double f5 = five_zz-r2;
                        double s[16];
                        s[0] = 1.0;
                        s[1] = y;
                        s[2] = z;
                        s[3] = x;
                        s[4] = x*y;
                        s[5] = y*z;
                        s[6] = three_zz-r2;
                        s[7] = x*z;
                        s[8] = xx-yy;
                        s[9] = y*(three_xx-yy);
                        s[10] = x*y*z;
                        s[11] = y*f5;
                        s[12] = z*(five_zz-three_r2);
                        s[13] = x*f5;
                        s[14] = z*(xx-yy);
                        s[15] = x*(xx-three_yy);
                        const double weight = have_weights
                            ? edge_weights(
                                static_cast<std::size_t>(edge))
                            : 1.0;
                        const double x_spline = static_cast<double>(
                            r1_coordinates(
                                static_cast<std::size_t>(edge)));
                        const double basis_order[4] = {
                            1.0, x_spline, x_spline*x_spline,
                            x_spline*x_spline*x_spline};
                        const std::size_t source_row =
                            static_cast<std::size_t>(
                                source_rows(edge));
                        for (std::size_t term=0; term<term_count;
                            ++term) {
                            const std::size_t term_base =
                                term*r1_term_stride;
                            if (static_cast<std::size_t>(
                                    terms_view(
                                        term_base+r1_term_path))
                                != path)
                                continue;
                            const int lm1 = static_cast<int>(
                                terms_view(
                                    term_base+r1_term_lm1));
                            const double harmonic_factor =
                                weight
                                *sn_norm_c[
                                    static_cast<std::size_t>(lm1)]
                                *s[lm1]
                                *terms_view(
                                    term_base
                                    +r1_term_coefficient);
                            if (harmonic_factor == 0.0)
                                continue;
                            const std::size_t phi1_base =
                                static_cast<std::size_t>(
                                    terms_view(
                                        term_base
                                        +r1_term_phi1_slab))
                                +row*static_cast<std::size_t>(
                                    terms_view(
                                        term_base
                                        +r1_term_phi1_row_stride))
                                +static_cast<std::size_t>(
                                    terms_view(
                                        term_base
                                        +r1_term_phi1_lme_local));
                            const std::size_t h1_base =
                                static_cast<std::size_t>(
                                    terms_view(
                                        term_base+r1_term_h1_slab))
                                +source_row
                                    *static_cast<std::size_t>(
                                        terms_view(
                                            term_base
                                            +r1_term_h1_row_stride))
                                +static_cast<std::size_t>(
                                    terms_view(
                                        term_base+r1_term_h1_m));
                            const double value = harmonic_factor
                                *static_cast<double>(
                                    h1(h1_base+channel))
                                *static_cast<double>(
                                    phi1_adj(phi1_base+channel));
                            if (value == 0.0)
                                continue;
                            for (int order=0; order<4; ++order) {
                                // Materialized so the product rounds
                                // before the add, exactly as the host
                                // fold's += does.
                                volatile double contribution =
                                    value*basis_order[order];
                                accumulator[order] += contribution;
                            }
                        }
                    }
                    for (int order=0; order<4; ++order)
                        chunk_partials(
                            (item*4+static_cast<std::size_t>(order))
                                *r1_functions+function)
                            = accumulator[order];
                });
            Kokkos::parallel_for(
                "Foundation pipeline R1 gradient chunk combine",
                Kokkos::RangePolicy<
                    std::remove_cv_t<decltype(execution_space)>,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    cell_count*4*r1_functions),
                KOKKOS_LAMBDA (const std::size_t index) {
                    const std::size_t cell = index/(4*r1_functions);
                    const std::size_t remainder
                        = index%(4*r1_functions);
                    const std::size_t order
                        = remainder/r1_functions;
                    const std::size_t function
                        = remainder%r1_functions;
                    // The cell's chunk partials in ascending item order:
                    // the fixed order keeps a replay repeatable, and the
                    // combine writes the cell's entry exactly once.
                    double accumulator = 0.0;
                    const int begin_item
                        = cell_chunk_offsets_view(cell);
                    const int end_item
                        = cell_chunk_offsets_view(cell+1);
                    for (int item=begin_item; item<end_item; ++item)
                        accumulator += chunk_partials(
                            (static_cast<std::size_t>(item)*4+order)
                                *r1_functions+function);
                    table((cell*4+order)*r1_functions+function)
                        = accumulator;
                });
            // Both phases run on the evaluator's instance stream while
            // the space-less mirror copy below uses the default stream,
            // so the fold must fence before the table is read back.
            execution_space.fence(
                "Foundation pipeline R1 gradient chunk fold");

            // Download the table into the host vector the transpose
            // below reads, so everything after the fold is shared with
            // the host replay.
            const auto h_table = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(),
                foundation_pipeline_r1_gradient_coefficient_adjoints);
            std::copy(
                h_table.data(),
                h_table.data()
                    +static_cast<std::ptrdiff_t>(
                        r1_coefficient_elements),
                r1_coefficient_adjoints.begin());
        } else {
            for (int row=0; row<num_nodes; ++row) {
                const int begin = h_receiver_offsets(row);
                const int end = h_receiver_offsets(row+1);
                for (int edge=begin; edge<end; ++edge) {
                    double s[16];
                    solid_harmonics(
                        static_cast<double>(h_geometry(4*edge)),
                        static_cast<double>(h_geometry(4*edge+1)),
                        static_cast<double>(h_geometry(4*edge+2)),
                        s);
                    const double weight = h_edge_weights.extent(0) != 0
                        ? h_edge_weights(edge) : 1.0;
                    double harmonics_slot[16];
                    for (int lm=0; lm<harmonics; ++lm)
                        harmonics_slot[lm] = weight
                            *sn_norm_c[static_cast<std::size_t>(lm)]*s[lm];
                    const std::size_t pair =
                        static_cast<std::size_t>(h_pair_types(edge));
                    const std::size_t interval = static_cast<std::size_t>(
                        h_r1_intervals_view(edge));
                    const double x = static_cast<double>(
                        h_r1_coordinates(edge));
                    const double basis_order[4] = {
                        1.0, x, x*x, x*x*x};
                    const std::size_t coefficient_base =
                        (pair*r1_intervals+interval)*4*r1_functions;
                    const int source_row = h_source_rows(edge);
                    for (const auto& term : terms) {
                        const double harmonic_factor =
                            harmonics_slot[term.lm1]*term.coefficient;
                        if (harmonic_factor == 0.0)
                            continue;
                        const std::size_t phi1_base = term.phi1_slab
                            +static_cast<std::size_t>(row)
                                *term.phi1_row_stride
                            +term.phi1_lme_local;
                        const std::size_t h1_base = term.h1_slab
                            +static_cast<std::size_t>(source_row)
                                *term.h1_row_stride
                            +term.h1_m;
                        for (int channel=0; channel<channels; ++channel) {
                            const double value = harmonic_factor
                                *static_cast<double>(
                                    h_h1(h1_base+channel))
                                *static_cast<double>(
                                    h_phi1_adj(phi1_base+channel));
                            if (value == 0.0)
                                continue;
                            const std::size_t function =
                                term.path
                                    *static_cast<std::size_t>(channels)
                                +static_cast<std::size_t>(channel);
                            for (int order=0; order<4; ++order)
                                r1_coefficient_adjoints[
                                    coefficient_base
                                    +static_cast<std::size_t>(order)
                                        *r1_functions
                                    +function] += value*basis_order[order];
                        }
                    }
                }
            }
        }
        const auto nodal_adjoints =
            compact_radial_model->transpose_spline_coefficients(
                "R1", r1_coefficient_adjoints,
                static_cast<int>(pair_count),
                static_cast<int>(r1_functions));
        auto nodal_activations =
            std::vector<const CompactRadialNetworkActivations*>();
        nodal_activations.reserve(active_pair_types.size());
        for (const auto& pair : active_pair_types)
            nodal_activations.push_back(
                &foundation_gradient_network_activations(
                    "R1", pair.first, pair.second, false));
        const auto network_gradients =
            compact_radial_model->backpropagate_network_nodal_values(
                "R1", active_pair_types, nodal_adjoints, nodal_activations,
                false);
        for (std::size_t layer=0;
                layer<network_gradients.weights.size();
                ++layer) {
            auto& destination = execution_parameter_gradient_group(
                "compact_radial.R1.weights."+std::to_string(layer)).values;
            if (destination.size()
                != network_gradients.weights[layer].size())
                throw std::runtime_error(
                    "Foundation R1 compact-network gradient extent is "
                    "inconsistent.");
            destination = network_gradients.weights[layer];
        }
    }
    execution_parameter_gradients_ready = true;
    execution_parameter_gradients_r0_ms =
        std::chrono::duration<double, std::milli>(
            second_interaction_start-parameter_start)
            .count();
    execution_parameter_gradients_r1_ms = two_interactions
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now()-second_interaction_start)
            .count()
        : 0.0;
    execution_parameter_gradients_r0_workers = 1;
}

template <typename Precision>
void MACEKokkos<Precision>::capture_foundation_pipeline_observer(
    std::vector<FoundationObserverField> fields)
{
    foundation_pipeline_observer_fields.clear();
    if (!factorized_observer_enabled)
        return;
    std::size_t total_bytes = 0;
    for (auto& field : fields) {
        const std::size_t bytes =
            field.values.size()*sizeof(Precision);
        if (bytes != 0
            && (bytes > factorized_observer_max_bytes
                || total_bytes
                    > factorized_observer_max_bytes-bytes)) {
            // The budget bounds evaluator-held bytes: a field that cannot be
            // held is reported with its shape but no array.
            field.ready = false;
            field.bytes = 0;
            std::vector<Precision>().swap(field.values);
        } else {
            field.ready = !field.values.empty();
            field.bytes = field.ready ? bytes : 0;
            total_bytes += field.bytes;
        }
        foundation_pipeline_observer_fields.push_back(std::move(field));
    }
}

namespace {

using H1SlabLayout = symmetrix::foundation_pipeline::AngularSlabDescriptor;

// The H1 slabs are angular-major [l][row][m][channel] with node stride
// packet.nodes, so a row is a contiguous (2l+1)*channels block per l at
// layout.offset(l, row, 0, 0). A [row][num_LM][channel] row-major view is a
// gathered copy, never a reinterpretation of that memory.
std::size_t h1_block_start(
    const H1SlabLayout& layout, const int l, const int row)
{
    return static_cast<std::size_t>(layout.offset(l, row, 0, 0));
}

std::size_t h1_block_size(const H1SlabLayout& layout, const int l)
{
    return static_cast<std::size_t>(2*l+1)
        *static_cast<std::size_t>(layout.channels);
}

std::size_t h1_lm_start(const H1SlabLayout& layout, const int l)
{
    return static_cast<std::size_t>(l*l)
        *static_cast<std::size_t>(layout.channels);
}

H1SlabLayout make_h1_layout(const int rows, const std::size_t capacity,
    const int l_max, const int channels)
{
    if (rows < 0)
        throw std::logic_error("Foundation H1 row count is negative.");
    return H1SlabLayout::make(
        static_cast<decltype(H1SlabLayout::logical_nodes)>(rows),
        static_cast<decltype(H1SlabLayout::logical_nodes)>(capacity),
        l_max, channels);
}

template <typename Scalar>
Kokkos::View<Scalar***, Kokkos::LayoutRight> gather_h1_slab(
    const Kokkos::View<Scalar*>& slab, const H1SlabLayout& layout)
{
    const std::size_t rows = static_cast<std::size_t>(layout.logical_nodes);
    const std::size_t hidden = static_cast<std::size_t>(layout.l_max+1)
        *static_cast<std::size_t>(layout.l_max+1);
    auto gathered = Kokkos::View<Scalar***, Kokkos::LayoutRight>(
        "foundation h1 rows", rows, hidden,
        static_cast<std::size_t>(layout.channels));
    for (std::size_t row=0; row<rows; ++row)
        for (int l=0; l<=layout.l_max; ++l) {
            const std::size_t count = h1_block_size(layout, l);
            const std::size_t start = h1_block_start(
                layout, l, static_cast<int>(row));
            const std::size_t destination =
                (row*hidden + static_cast<std::size_t>(l*l))
                *static_cast<std::size_t>(layout.channels);
            Kokkos::View<const Scalar*,
                Kokkos::DefaultExecutionSpace::memory_space,
                Kokkos::MemoryUnmanaged> source(slab.data()+start, count);
            Kokkos::View<Scalar*,
                Kokkos::DefaultExecutionSpace::memory_space,
                Kokkos::MemoryUnmanaged> target(
                    gathered.data()+destination, count);
            Kokkos::deep_copy(target, source);
        }
    return gathered;
}

template <typename Scalar>
void copy_h1_row_to_host(
    const Kokkos::View<Scalar*>& slab, const H1SlabLayout& layout,
    const int row, double* buffer)
{
    for (int l=0; l<=layout.l_max; ++l) {
        const std::size_t count = h1_block_size(layout, l);
        const std::size_t start = h1_block_start(layout, l, row);
        const Kokkos::View<Scalar*,
            Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::MemoryUnmanaged> block(slab.data()+start, count);
        const auto host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), block);
        const std::size_t lm_start = h1_lm_start(layout, l);
        for (std::size_t index=0; index<count; ++index)
            buffer[lm_start+index] = host(index);
    }
}

template <typename Scalar>
void add_h1_row_from_host(
    const Kokkos::View<Scalar*>& slab, const H1SlabLayout& layout,
    const int row, const double* buffer)
{
    for (int l=0; l<=layout.l_max; ++l) {
        const std::size_t count = h1_block_size(layout, l);
        const std::size_t start = h1_block_start(layout, l, row);
        const Kokkos::View<Scalar*,
            Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::MemoryUnmanaged> block(slab.data()+start, count);
        auto host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), block);
        const std::size_t lm_start = h1_lm_start(layout, l);
        for (std::size_t index=0; index<count; ++index)
            host(index) += static_cast<Scalar>(buffer[lm_start+index]);
        // On a host build the mirror is the slab block itself.
        if (host.data() != block.data())
            Kokkos::deep_copy(block, host);
    }
}

} // namespace

template <typename Precision>
std::size_t MACEKokkos<Precision>::foundation_h1_layout_capacity() const
{
    // The three-phase protocol's row slabs are the tile while its h1 and
    // h1_adj stay whole-graph (a two-layer plan keeps them at the graph's
    // node count), so the helpers lay their row gathers out at the graph's
    // slab capacity while the protocol is active. Every other route's
    // published capacity is the slab's.
    if (foundation_tiled_distributed_phase
            != FoundationTiledDistributedPhase::idle)
        return static_cast<std::size_t>(
            execution_prepared_node_types.extent(0));
    return foundation_pipeline_workspace_capacity_nodes;
}

template <typename Precision>
Kokkos::View<Precision***, Kokkos::LayoutRight>
MACEKokkos<Precision>::foundation_pipeline_h1_view() const
{
    return gather_h1_slab(foundation_pipeline_h1,
        make_h1_layout(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            foundation_h1_layout_capacity(), L_max,
            foundation_stage_topology.channels));
}

template <typename Precision>
Kokkos::View<Precision***, Kokkos::LayoutRight>
MACEKokkos<Precision>::foundation_pipeline_h1_adj_view() const
{
    return gather_h1_slab(foundation_pipeline_h1_adj,
        make_h1_layout(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            foundation_h1_layout_capacity(), L_max,
            foundation_stage_topology.channels));
}

template <typename Precision>
void MACEKokkos<Precision>::pack_foundation_h1(
    const int row, double* buffer) const
{
    factorized_execution_space.fence("Foundation h1 row pack");
    copy_h1_row_to_host(foundation_pipeline_h1,
        make_h1_layout(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            foundation_h1_layout_capacity(), L_max,
            foundation_stage_topology.channels),
        row, buffer);
}

template <typename Precision>
void MACEKokkos<Precision>::pack_foundation_h1_adj(
    const int row, double* buffer) const
{
    factorized_execution_space.fence("Foundation h1 adjoint row pack");
    copy_h1_row_to_host(foundation_pipeline_h1_adj,
        make_h1_layout(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            foundation_h1_layout_capacity(), L_max,
            foundation_stage_topology.channels),
        row, buffer);
}

template <typename Precision>
void MACEKokkos<Precision>::add_foundation_h1_adj(
    const int row, const double* buffer)
{
    factorized_execution_space.fence("Foundation h1 adjoint row add");
    add_h1_row_from_host(foundation_pipeline_h1_adj,
        make_h1_layout(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            foundation_h1_layout_capacity(), L_max,
            foundation_stage_topology.channels),
        row, buffer);
}

template <typename Precision>
void MACEKokkos<Precision>::scatter_foundation_h1_to_comm(
    const int num_owned,
    const Kokkos::View<Precision***, Kokkos::LayoutRight> communicated_h1) const
{
    Kokkos::deep_copy(factorized_execution_space, communicated_h1, Precision(0));
    if (num_owned <= 0) {
        factorized_execution_space.fence("Foundation h1 comm scatter empty");
        return;
    }
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total =
        static_cast<std::size_t>(num_owned) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    const auto h1_slab = foundation_pipeline_h1;
    Kokkos::parallel_for(
        "MACEKokkos::scatter_foundation_h1_to_comm",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t idx) {
            const int ii = static_cast<int>(idx / row_width);
            const std::size_t rem = idx % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(ii);
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            communicated_h1(ii, lm, k) = h1_slab(slab_idx);
        });
    factorized_execution_space.fence("Foundation h1 comm scatter");
}

template <typename Precision>
void MACEKokkos<Precision>::pack_foundation_h1_adj_range(
    const int first, const int n,
    const Kokkos::View<double*> device_packet) const
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    const auto h1_adj_slab = foundation_pipeline_h1_adj;
    Kokkos::parallel_for(
        "MACEKokkos::pack_foundation_h1_adj_range",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(first + atom);
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            device_packet(offset) = static_cast<double>(h1_adj_slab(slab_idx));
        });
    factorized_execution_space.fence("Foundation h1 adjoint range pack");
}

template <typename Precision>
void MACEKokkos<Precision>::add_foundation_h1_adj_indexed(
    const int n,
    const Kokkos::View<const int*> device_indices,
    const Kokkos::View<const double*> device_packet)
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    auto h1_adj_slab = foundation_pipeline_h1_adj;
    Kokkos::parallel_for(
        "MACEKokkos::add_foundation_h1_adj_indexed",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(device_indices(atom));
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            Kokkos::atomic_add(
                &h1_adj_slab(slab_idx),
                static_cast<Precision>(device_packet(offset)));
        });
    factorized_execution_space.fence("Foundation h1 adjoint indexed add");
}

template <typename Precision>
void MACEKokkos<Precision>::pack_foundation_h1_indexed_native(
    const int n,
    const Kokkos::View<const int*> device_indices,
    const Kokkos::View<Precision*> device_packet) const
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    const auto h1_slab = foundation_pipeline_h1;
    Kokkos::parallel_for(
        "MACEKokkos::pack_foundation_h1_indexed_native",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(device_indices(atom));
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            device_packet(offset) = h1_slab(slab_idx);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::unpack_foundation_h1_range_native(
    const int first, const int n,
    const Kokkos::View<const Precision*> device_packet)
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    auto h1_slab = foundation_pipeline_h1;
    Kokkos::parallel_for(
        "MACEKokkos::unpack_foundation_h1_range_native",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(first + atom);
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            h1_slab(slab_idx) = device_packet(offset);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::pack_foundation_h1_adj_range_native(
    const int first, const int n,
    const Kokkos::View<Precision*> device_packet) const
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    const auto h1_adj_slab = foundation_pipeline_h1_adj;
    Kokkos::parallel_for(
        "MACEKokkos::pack_foundation_h1_adj_range_native",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(first + atom);
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            device_packet(offset) = h1_adj_slab(slab_idx);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::add_foundation_h1_adj_indexed_native(
    const int n,
    const Kokkos::View<const int*> device_indices,
    const Kokkos::View<const Precision*> device_packet)
{
    if (n <= 0)
        return;
    const std::size_t logical_nodes =
        static_cast<std::size_t>(execution_prepared_node_types.extent(0));
    const int channels = foundation_stage_topology.channels;
    const int hidden = (L_max + 1) * (L_max + 1);
    const std::size_t row_width =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(channels);
    const std::size_t total = static_cast<std::size_t>(n) * row_width;
    const auto node_to_row = foundation_pipeline_node_to_row;
    auto h1_adj_slab = foundation_pipeline_h1_adj;
    Kokkos::parallel_for(
        "MACEKokkos::add_foundation_h1_adj_indexed_native",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, total),
        KOKKOS_LAMBDA(const std::size_t offset) {
            const int atom = static_cast<int>(offset / row_width);
            const std::size_t rem = offset % row_width;
            const int lm = static_cast<int>(rem / static_cast<std::size_t>(channels));
            const int k = static_cast<int>(rem % static_cast<std::size_t>(channels));
            const int row = node_to_row(device_indices(atom));
            int l = 0;
            while ((l + 1) * (l + 1) <= lm)
                ++l;
            const int m = lm - l * l;
            const std::size_t slab_idx =
                (logical_nodes * static_cast<std::size_t>(l * l)
                 + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * l + 1)
                 + static_cast<std::size_t>(m))
                    * static_cast<std::size_t>(channels)
                + static_cast<std::size_t>(k);
            Kokkos::atomic_add(&h1_adj_slab(slab_idx), device_packet(offset));
        });
}

template <typename Precision>
void MACEKokkos<Precision>::require_foundation_distributed_phase(
    const FoundationDistributedPhase phase, const char* name,
    const char* previous) const
{
    if (foundation_distributed_phase != phase)
        throw std::logic_error(std::string("Staged distributed ")+name
            +" phase requires a completed "+previous+" phase.");
}

template <typename Precision>
void MACEKokkos<Precision>::require_foundation_distributed_graph() const
{
    if (foundation_distributed_graph_generation == 0
        || foundation_distributed_graph_generation
            != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::logic_error(
            "Staged distributed evaluation received a stale graph token.");
}

template <typename Precision>
void MACEKokkos<Precision>::require_tiled_distributed_phase(
    const FoundationTiledDistributedPhase phase, const char* name,
    const char* previous) const
{
    if (foundation_tiled_distributed_phase != phase)
        throw std::logic_error(std::string("Staged tiled distributed ")+name
            +" phase requires a completed "+previous+" phase.");
}

template <typename Precision>
void MACEKokkos<Precision>::require_tiled_distributed_graph() const
{
    if (foundation_tiled_distributed_graph_generation == 0
        || foundation_tiled_distributed_graph_generation
            != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::logic_error(
            "Staged tiled distributed evaluation received a stale graph "
            "token.");
}

template <typename Precision>
void MACEKokkos<Precision>::clear_foundation_tiled_distributed_state(
    const bool restore_capacities) noexcept
{
    if (restore_capacities && foundation_tiled_distributed_published
        && foundation_tiled_distributed_graph_generation
            == factorized_prepared_graph_generation) {
        foundation_pipeline_tile_row_capacity =
            foundation_tiled_distributed_previous_row_capacity;
        foundation_pipeline_tile_edge_capacity =
            foundation_tiled_distributed_previous_edge_capacity;
    }
    foundation_tiled_distributed_published = false;
    foundation_tiled_distributed_empty = false;
    foundation_tiled_distributed_phase = FoundationTiledDistributedPhase::idle;
    foundation_tiled_distributed_graph_generation = 0;
    foundation_tiled_distributed_volume = 0.0;
    foundation_tiled_distributed_tiles.clear();
    foundation_tiled_distributed_previous_row_capacity = 0;
    foundation_tiled_distributed_previous_edge_capacity = 0;
    foundation_distributed_cursor.reset();
    // The window and the walk markers live on the evaluator across the
    // protocol's phases, so abandoning one must not leave them set for a
    // later evaluation.
    foundation_pipeline_tile_row_begin = 0;
    foundation_pipeline_tile_row_count = -1;
    foundation_pipeline_tile_edge_begin = 0;
    foundation_pipeline_tile_edge_count = -1;
    foundation_pipeline_tile_offsets_host.clear();
    foundation_pipeline_tile_carving = false;
    foundation_pipeline_tiled_walk_folds = false;
    // A failed or abandoned phase must never leave the single-cursor
    // refusal bypassed for a later evaluation.
    foundation_distributed_begin_active = false;
}

template <typename Precision>
void MACEKokkos<Precision>::reset_foundation_distributed_evaluation() noexcept
{
    foundation_distributed_phase = FoundationDistributedPhase::idle;
    foundation_distributed_graph_generation = 0;
    foundation_distributed_cursor.reset();
    // A throwing begin reaches this reset from its catch while the guard is
    // still armed; clear it here so the single-cursor refusal stays armed.
    foundation_distributed_begin_active = false;
    // A staged distributed walk abandoned before the finalize leaves the
    // external tile window set on the evaluator (the one-shot clear lives
    // in the finalize), so the reset must not carry it into the next
    // evaluation.
    foundation_pipeline_tile_row_begin = 0;
    foundation_pipeline_tile_row_count = -1;
    foundation_pipeline_tile_edge_begin = 0;
    foundation_pipeline_tile_edge_count = -1;
    // The tiled protocol shares that guard and window; its own state goes
    // with the same reset, and the capacities its begin published go back
    // to what they were before it.
    clear_foundation_tiled_distributed_state(true);
}

template <typename Precision>
void MACEKokkos<Precision>::begin_foundation_distributed_evaluation(
    const Kokkos::View<const double*> xyz, const Kokkos::View<const double*> r,
    const std::uint64_t execution_graph_generation)
{
    if constexpr (!std::is_same_v<Precision,float>) {
        (void)xyz;
        (void)r;
        (void)execution_graph_generation;
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        require_whole_module_graph();
        // One rank's replay would publish a gradient missing every other
        // rank's adjoint contributions: cross-rank gathers do not exist on
        // the distributed walk. Refuse the evaluation at admission, before
        // any gradient is published, on every rank.
        if (execution_parameter_gradients_enabled)
            throw std::invalid_argument(
                "Foundation pipeline parameter gradients are not gathered "
                "across ranks on a distributed staged walk.");
        const int num_nodes = static_cast<int>(
            execution_prepared_node_types.extent(0));
        // A rank without owned atoms keeps the single-rank boundary.
        if (num_nodes == 0)
            return;
        if (!direct_foundation_pipeline_enabled)
            throw std::invalid_argument(
                "Staged distributed execution requires "
                "direct_foundation_pipeline.");
        if (has_field_coupling)
            throw std::invalid_argument(
                "Staged distributed execution does not support field coupling.");
        if (alchemical_weights_active())
            throw std::invalid_argument(
                "Staged distributed execution does not support alchemical weights.");
        if (num_interactions != 2 || single_layer_readout)
            throw std::invalid_argument(
                "Staged distributed execution requires a two-layer model.");
        // The deterministic switch's multi-rank refusal. This begin is the
        // multi-rank walk's entry (the pair style routes one rank to the
        // single-cursor path), and the decision is the evaluator's one
        // accessor over the loaded reverse stage modules' artifact ids
        // (the same selection the finalize transition and the ordered
        // stress fold read): a reverse stage module naming the
        // deterministic variant selects the ordered finalize and the
        // ordered stress fold, whose single-writer ownership has no
        // multi-rank exchange.
        if (foundation_pipeline_deterministic_variant_loaded())
            throw std::invalid_argument(
                "execution_deterministic=True does not support a staged "
                "distributed walk with more than one rank: the deterministic "
                "reverse variants and the ordered finalize have no "
                "multi-rank exchange; use one rank or leave "
                "execution_deterministic unset.");
        if (foundation_distributed_phase != FoundationDistributedPhase::idle
            || foundation_tiled_distributed_phase
                != FoundationTiledDistributedPhase::idle)
            throw std::logic_error(
                "A staged distributed evaluation is already active.");
        if (factorized_prepared_graph_generation == 0
            || factorized_schedule_dirty
            || (execution_graph_generation != 0
                && execution_graph_generation
                    != factorized_prepared_graph_generation))
            throw std::invalid_argument(
                "Staged distributed evaluation received a stale graph token.");
        if (!foundation_pipeline_admitted(
                num_nodes,
                static_cast<int>(execution_prepared_neigh_indices.extent(0)),
                Kokkos::View<const int*>(execution_prepared_node_types),
                Kokkos::View<const int*>(execution_prepared_num_neigh),
                Kokkos::View<const int*>(execution_prepared_neigh_indices),
                Kokkos::View<const int*>(execution_prepared_neigh_types),
                xyz, r))
            throw std::runtime_error(
                "Staged distributed execution requires an admitted prepared graph.");
        // Hold the caller's device coordinate views directly (refcounted by
        // Kokkos::View) instead of staging xyz/r through HostSpace on every step.
        foundation_distributed_begin_active = true;
        try {
            auto cursor = std::make_shared<
                symmetrix::foundation_pipeline::
                    FoundationPipelineCursor<Precision>>(
                *this, xyz, r, std::vector<double>());
            cursor->run_until("gemm_h1_forward");
            foundation_distributed_cursor = std::move(cursor);
            foundation_distributed_graph_generation =
                factorized_prepared_graph_generation;
            foundation_distributed_phase =
                FoundationDistributedPhase::prefix_complete;
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
        foundation_distributed_begin_active = false;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::continue_foundation_distributed_evaluation_in_place()
{
    if constexpr (!std::is_same_v<Precision,float>) {
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        if (foundation_tiled_distributed_phase
                != FoundationTiledDistributedPhase::idle)
            throw std::logic_error(
                "A staged tiled distributed evaluation is already active.");
        if (execution_prepared_node_types.extent(0) == 0)
            return;
        require_foundation_distributed_phase(
            FoundationDistributedPhase::prefix_complete, "middle", "prefix");
        require_foundation_distributed_graph();
        try {
            foundation_distributed_cursor->run_until("r1_reverse");
            foundation_distributed_phase =
                FoundationDistributedPhase::middle_complete;
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::continue_foundation_distributed_evaluation(
    const Kokkos::View<const float***, Kokkos::LayoutRight> communicated_h1)
{
    if constexpr (!std::is_same_v<Precision,float>) {
        (void)communicated_h1;
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        if (foundation_tiled_distributed_phase
                != FoundationTiledDistributedPhase::idle)
            throw std::logic_error(
                "A staged tiled distributed evaluation is already active.");
        if (execution_prepared_node_types.extent(0) == 0)
            return;
        require_foundation_distributed_phase(
            FoundationDistributedPhase::prefix_complete, "middle", "prefix");
        require_foundation_distributed_graph();
        const int num_nodes = static_cast<int>(
            execution_prepared_node_types.extent(0));
        if (communicated_h1.extent(0)
                != static_cast<std::size_t>(num_nodes)
            || communicated_h1.extent(1) != static_cast<std::size_t>(num_LM)
            || communicated_h1.extent(2)
                != static_cast<std::size_t>(foundation_stage_topology.channels))
            throw std::invalid_argument(
                "Communicated H1 does not match the staged distributed graph.");
        try {
            // The owned rows keep the prefix's own product: only the ghost
            // rows (the local ids after the owned count) come from the
            // exchange. Each ghost row is written at its pipeline row of the
            // angular slab, one (2l+1)*channels block per l.
            const int owned = execution_prepared_owned_receivers;
            const int ghost_begin = std::max(owned, 0);
            if (ghost_begin < num_nodes) {
                const std::size_t logical_nodes =
                    static_cast<std::size_t>(num_nodes);
                const int channels = foundation_stage_topology.channels;
                const int hidden = (L_max + 1) * (L_max + 1);
                const std::size_t row_width =
                    static_cast<std::size_t>(hidden)
                    * static_cast<std::size_t>(channels);
                const std::size_t total =
                    static_cast<std::size_t>(num_nodes - ghost_begin) * row_width;
                const auto node_to_row = foundation_pipeline_node_to_row;
                auto h1_slab = foundation_pipeline_h1;
                Kokkos::parallel_for(
                    "MACEKokkos::gather_ghost_h1_to_slab",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                        Kokkos::IndexType<std::size_t>>(
                            factorized_execution_space, 0, total),
                    KOKKOS_LAMBDA(const std::size_t idx) {
                        const int local =
                            ghost_begin + static_cast<int>(idx / row_width);
                        const std::size_t rem = idx % row_width;
                        const int lm = static_cast<int>(
                            rem / static_cast<std::size_t>(channels));
                        const int k = static_cast<int>(
                            rem % static_cast<std::size_t>(channels));
                        const int row = node_to_row(local);
                        int l = 0;
                        while ((l + 1) * (l + 1) <= lm)
                            ++l;
                        const int m = lm - l * l;
                        const std::size_t slab_idx =
                            (logical_nodes * static_cast<std::size_t>(l * l)
                             + static_cast<std::size_t>(row)
                                 * static_cast<std::size_t>(2 * l + 1)
                             + static_cast<std::size_t>(m))
                                * static_cast<std::size_t>(channels)
                            + static_cast<std::size_t>(k);
                        h1_slab(slab_idx) = communicated_h1(local, lm, k);
                    });
            }
            foundation_distributed_cursor->run_until("r1_reverse");
            foundation_distributed_phase =
                FoundationDistributedPhase::middle_complete;
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::finish_foundation_distributed_evaluation(
    const double volume)
{
    if constexpr (!std::is_same_v<Precision,float>) {
        (void)volume;
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        if (foundation_tiled_distributed_phase
                != FoundationTiledDistributedPhase::idle)
            throw std::logic_error(
                "A staged tiled distributed evaluation is already active.");
        if (execution_prepared_node_types.extent(0) == 0)
            return;
        require_foundation_distributed_phase(
            FoundationDistributedPhase::middle_complete, "suffix", "middle");
        require_foundation_distributed_graph();
        if (!(volume >= 0.0))
            throw std::invalid_argument(
                "Staged distributed stress reduction requires a positive "
                "finite volume.");
        try {
            foundation_distributed_cursor->run_until("finalize");
            reduce_foundation_pipeline_atom_forces(
                foundation_distributed_graph_generation);
            if (volume > 0.0)
                reduce_foundation_pipeline_stress(volume,
                    foundation_distributed_graph_generation);
            factorized_execution_space.fence(
                "Foundation distributed result reduction");
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
        reset_foundation_distributed_evaluation();
    }
}

template <typename Precision>
void MACEKokkos<Precision>::begin_tiled_foundation_pipeline_evaluation(
    const Kokkos::View<const double*> xyz,
    const Kokkos::View<const double*> radii, const std::int64_t tile_rows,
    const double volume)
{
    using symmetrix::foundation_pipeline::FoundationPipelineCursor;
    if constexpr (!foundation_pipeline_precision_admitted<Precision>()) {
        (void)xyz;
        (void)radii;
        (void)tile_rows;
        (void)volume;
        throw std::logic_error(
            "Foundation pipeline execution requires "
            +std::string(foundation_pipeline_precision_policy)+".");
    } else {
        // The protocol is the two-layer distributed walk's tiled schedule;
        // the one-call tiled walk keeps serving one- and two-layer graphs
        // on its own entry, and this one refuses every model it does not
        // run before any protocol state changes.
        if (num_interactions != 2 || single_layer_readout
            || has_field_coupling || first_interaction_residual || has_les_section
            || alchemical_weights_active())
            throw std::invalid_argument(
                "Staged distributed execution requires a two-layer model.");
        if (!direct_foundation_pipeline_enabled)
            throw std::invalid_argument(
                "Staged distributed execution requires "
                "direct_foundation_pipeline.");
        if (foundation_tiled_distributed_phase
                != FoundationTiledDistributedPhase::idle
            || foundation_distributed_phase
                != FoundationDistributedPhase::idle)
            throw std::logic_error(
                "A staged distributed evaluation is already active.");
        if (execution_parameter_gradients_enabled)
            throw std::invalid_argument(
                "the staged tiled walk refuses execution parameter "
                "gradients");
        if (use_foundation_adjoint_reuse())
            throw std::invalid_argument(
                "the staged tiled walk refuses adjoint reuse; pin the MH-0 "
                "state policy to 'full-retention-v1'");
        if (!std::isfinite(volume) || !(volume > 0.0))
            throw std::invalid_argument(
                "the staged tiled walk requires a positive finite stress "
                "volume");
        // The plan's tile size is the evaluator's receiver limit -- the size
        // the route's request passes and the accounting runs -- so a
        // foreign tile_rows would describe a tiling nothing accounted.
        if (tile_rows
            != static_cast<std::int64_t>(
                single_layer_workspace_receiver_limit))
            throw std::invalid_argument(
                "the staged tiled walk requires tile_rows equal to the "
                "evaluator's single_layer_workspace_receiver_limit");
        if (factorized_prepared_graph_generation == 0
            || factorized_schedule_dirty)
            throw std::invalid_argument(
                "Staged distributed evaluation received a stale graph token.");
        const int num_nodes = static_cast<int>(
            execution_prepared_node_types.extent(0));
        if (num_nodes == 0) {
            // A graph with no rows still walks the protocol: no kernel has
            // a row to run, so the phases only advance the state a caller's
            // exchange brackets, and the results stay the empty views the
            // suffix leaves behind.
            foundation_tiled_distributed_empty = true;
            foundation_tiled_distributed_tiles.clear();
            foundation_tiled_distributed_volume = volume;
            foundation_tiled_distributed_graph_generation =
                factorized_prepared_graph_generation;
            foundation_tiled_distributed_phase =
                FoundationTiledDistributedPhase::prefix_complete;
            return;
        }
        if (foundation_pipeline_row_group_offsets.empty()
            || foundation_pipeline_row_group_offsets.back() == 0)
            throw std::logic_error(
                "the staged tiled walk requires a prepared row map");
        const std::size_t graph_rows = static_cast<std::size_t>(
            foundation_pipeline_row_group_offsets.back());
        const std::size_t slab_rows = std::min<std::size_t>(
            static_cast<std::size_t>(tile_rows), graph_rows);
        // The evaluate path reaches the single-cursor refusal on every
        // per-tile stream fill (each fill ensures the workspace), so the
        // guard stays open for the whole protocol: begin through finish.
        foundation_tiled_distributed_previous_row_capacity =
            foundation_pipeline_tile_row_capacity;
        foundation_tiled_distributed_previous_edge_capacity =
            foundation_pipeline_tile_edge_capacity;
        foundation_tiled_distributed_published = true;
        foundation_tiled_distributed_empty = false;
        foundation_tiled_distributed_volume = volume;
        foundation_tiled_distributed_graph_generation =
            factorized_prepared_graph_generation;
        foundation_distributed_begin_active = true;
        try {
            // The row tile is published before the cursor exists, so its
            // first allocation is already the tile; the compact stream's
            // bound stays unpublished until the carving has produced it.
            foundation_pipeline_tile_row_capacity = slab_rows;
            foundation_pipeline_tile_edge_capacity = 0;
            auto cursor = std::make_shared<FoundationPipelineCursor<Precision>>(
                *this, xyz, radii, std::vector<double>());
            // The stream's count, scan and receiver-offset kernels are
            // whole-graph and run once: the empty window below produces
            // them (and allocates no per-edge storage), the carving reads
            // them on the host, and each tile's fill reuses them.
            cursor->begin_evaluation();
            foundation_pipeline_tile_carving = true;
            prepare_foundation_pipeline_active_stream(
                cursor->num_nodes_, cursor->xyz_, cursor->radii_,
                cursor->positions_geometry_, 0, 0);
            foundation_pipeline_tile_carving = false;
            cursor->expected_active_epoch_ =
                foundation_pipeline_active_epoch;
            validate_foundation_pipeline_active_stream(
                factorized_prepared_graph_generation, false);
            if (foundation_pipeline_graph_generation
                    != factorized_prepared_graph_generation)
                throw std::logic_error(
                    "Foundation pipeline row permutation is stale.");
            std::vector<FoundationPipelineTile> tiles =
                foundation_pipeline_tiles(tile_rows);
            if (tiles.empty())
                throw std::invalid_argument(
                    "the staged tiled walk requires a nonempty prepared "
                    "graph");
            // The carving publishes the stream's bound: the largest tile's
            // edge count, the sole publisher of that capacity.
            foundation_pipeline_tile_edge_capacity = 0;
            for (const FoundationPipelineTile& tile : tiles)
                foundation_pipeline_tile_edge_capacity = std::max(
                    foundation_pipeline_tile_edge_capacity,
                    static_cast<std::size_t>(tile.edge_count));
            shrink_foundation_pipeline_edge_stream(
                foundation_pipeline_tile_edge_capacity);
            foundation_pipeline_tile_row_capacity = slab_rows;
            publish_tiled_foundation_pipeline_workspace(
                slab_rows, graph_rows);
            // The once-only prefix: the three phases' folds accumulate
            // into the buffers this zeroes.
            begin_foundation_pipeline_tiled_folds();
            bool zbl_consumed = false;
            for (const FoundationPipelineTile& tile : tiles)
                run_foundation_pipeline_prefix_tile(
                    *cursor, tile, zbl_consumed, volume);
            foundation_distributed_cursor = cursor;
            foundation_tiled_distributed_tiles = std::move(tiles);
            foundation_tiled_distributed_phase =
                FoundationTiledDistributedPhase::prefix_complete;
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::continue_tiled_foundation_pipeline_evaluation(
    const Kokkos::View<const float***, Kokkos::LayoutRight> communicated_h1)
{
    if constexpr (!std::is_same_v<Precision,float>) {
        (void)communicated_h1;
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        require_tiled_distributed_phase(
            FoundationTiledDistributedPhase::prefix_complete, "middle",
            "prefix");
        try {
            // The graph token and the exchange shape are part of the middle
            // phase's own admission: a graph the protocol no longer holds,
            // or an exchange that cannot be addressed, abandons the
            // protocol (and its guard window) through the catch below.
            require_tiled_distributed_graph();
            const int num_nodes = static_cast<int>(
                execution_prepared_node_types.extent(0));
            if (communicated_h1.extent(0)
                    != static_cast<std::size_t>(num_nodes)
                || communicated_h1.extent(1)
                    != static_cast<std::size_t>(num_LM)
                || communicated_h1.extent(2)
                    != static_cast<std::size_t>(
                        foundation_stage_topology.channels))
                throw std::invalid_argument(
                    "Communicated H1 does not match the staged distributed "
                    "graph.");
            if (foundation_tiled_distributed_empty) {
                // No row exists to fill: the shape above is the whole
                // contract (zero feature nodes), and the phase only
                // advances.
                foundation_tiled_distributed_phase =
                    FoundationTiledDistributedPhase::middle_complete;
                return;
            }
            // The owned rows keep phase A's own product: only the ghost
            // rows (the local ids after the owned count) come from the
            // exchange. Each ghost row is written at its pipeline row of
            // the angular slab, one (2l+1)*channels block per l, at the
            // graph-sized slab capacity the protocol publishes.
            const int owned = execution_prepared_owned_receivers;
            const int ghost_begin = std::max(owned, 0);
            if (ghost_begin < num_nodes) {
                const std::size_t logical_nodes =
                    static_cast<std::size_t>(num_nodes);
                const int channels = foundation_stage_topology.channels;
                const int hidden = (L_max + 1) * (L_max + 1);
                const std::size_t row_width =
                    static_cast<std::size_t>(hidden)
                    * static_cast<std::size_t>(channels);
                const std::size_t total =
                    static_cast<std::size_t>(num_nodes - ghost_begin) * row_width;
                const auto node_to_row = foundation_pipeline_node_to_row;
                auto h1_slab = foundation_pipeline_h1;
                Kokkos::parallel_for(
                    "MACEKokkos::gather_tiled_ghost_h1_to_slab",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                        Kokkos::IndexType<std::size_t>>(
                            factorized_execution_space, 0, total),
                    KOKKOS_LAMBDA(const std::size_t idx) {
                        const int local =
                            ghost_begin + static_cast<int>(idx / row_width);
                        const std::size_t rem = idx % row_width;
                        const int lm = static_cast<int>(
                            rem / static_cast<std::size_t>(channels));
                        const int k = static_cast<int>(
                            rem % static_cast<std::size_t>(channels));
                        const int row = node_to_row(local);
                        int l = 0;
                        while ((l + 1) * (l + 1) <= lm)
                            ++l;
                        const int m = lm - l * l;
                        const std::size_t slab_idx =
                            (logical_nodes * static_cast<std::size_t>(l * l)
                             + static_cast<std::size_t>(row)
                                 * static_cast<std::size_t>(2 * l + 1)
                             + static_cast<std::size_t>(m))
                                * static_cast<std::size_t>(channels)
                            + static_cast<std::size_t>(k);
                        h1_slab(slab_idx) = communicated_h1(local, lm, k);
                    });
            }
            // The H1 boundary: every phase-A gemm_h1_forward completes,
            // and the graph-sized h1_adj is zeroed once before phase B's
            // first tile.
            run_foundation_pipeline_h1_boundary();
            for (const FoundationPipelineTile& tile
                     : foundation_tiled_distributed_tiles)
                run_foundation_pipeline_middle_tile(
                    *foundation_distributed_cursor, tile,
                    foundation_tiled_distributed_volume);
            foundation_tiled_distributed_phase =
                FoundationTiledDistributedPhase::middle_complete;
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
    }
}

template <typename Precision>
void MACEKokkos<Precision>::finish_tiled_foundation_pipeline_evaluation()
{
    if constexpr (!std::is_same_v<Precision,float>) {
        throw std::logic_error("Foundation pipeline execution requires FP32.");
    } else {
        require_tiled_distributed_phase(
            FoundationTiledDistributedPhase::middle_complete, "suffix",
            "middle");
        try {
            // The graph token is the suffix's own admission: a graph the
            // protocol no longer holds abandons the protocol (and its guard
            // window) through the catch below.
            require_tiled_distributed_graph();
            if (foundation_tiled_distributed_empty) {
                // No kernel ran and no row exists: the row results are
                // empty views (the energies view is a subview of the
                // execution result storage, so it is cleared rather than
                // reallocated) and the stress tensor is a zeroed
                // nine-component view, never a stale tensor of an earlier
                // evaluation.
                node_energies = {};
                atom_forces = {};
                stress_tensor = Kokkos::View<double*>(
                    "Foundation tiled distributed stress", std::size_t(9));
                Kokkos::deep_copy(factorized_execution_space,
                    stress_tensor, 0.0);
                factorized_execution_space.fence(
                    "Foundation tiled distributed empty results");
            } else {
                // The H1 adjoint boundary: every phase-B r1_reverse
                // completes (and the caller's reverse exchange has been
                // packed and added) before any tile's gemm_h1_reverse reads
                // h1_adj.
                run_foundation_pipeline_h1_adjoint_boundary();
                for (const FoundationPipelineTile& tile
                         : foundation_tiled_distributed_tiles)
                    run_foundation_pipeline_suffix_tile(
                        *foundation_distributed_cursor, tile,
                        foundation_tiled_distributed_volume);
                foundation_pipeline_tile_row_begin = 0;
                foundation_pipeline_tile_row_count = -1;
                foundation_pipeline_tile_edge_begin = 0;
                foundation_pipeline_tile_edge_count = -1;
                foundation_pipeline_tile_offsets_host.clear();
                auto& cursor = *foundation_distributed_cursor;
                const std::vector<std::string>& checkpoints =
                    cursor.checkpoints();
                cursor.position_ = checkpoints.size()-1;
                cursor.transition_consumed_ = false;
                const Kokkos::View<const double*> no_field;
                execute_foundation_pipeline_impl(
                    cursor.num_nodes_, no_field, &cursor);
                if (!cursor.finished())
                    throw std::logic_error(
                        "the staged tiled walk stopped before finalization "
                        "at "+cursor.position());
                factorized_execution_space.fence(
                    "Foundation tiled distributed results");
            }
        } catch (...) {
            reset_foundation_distributed_evaluation();
            throw;
        }
        // The results stay in the evaluator's three result views; the
        // capacities stay published exactly as the one-call walk leaves
        // them, so a later cursor step of a finished walk keeps the tile
        // allocation.
        clear_foundation_tiled_distributed_state(false);
    }
}

template class MACEKokkos<float>;
template class MACEKokkos<double>;

template std::unique_ptr<symmetrix::execution::OperatorModule>
symmetrix::foundation_pipeline::load_foundation_pipeline_stage_candidate<float>(
    MACEKokkos<float>&,
    const symmetrix::foundation_pipeline::FoundationPipelineStageSwapRequest&);
template std::unique_ptr<symmetrix::execution::OperatorModule>
symmetrix::foundation_pipeline::load_foundation_pipeline_stage_candidate<double>(
    MACEKokkos<double>&,
    const symmetrix::foundation_pipeline::FoundationPipelineStageSwapRequest&);
