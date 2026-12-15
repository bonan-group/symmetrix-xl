#include "mh1_batched_gemm.hpp"

#include <Kokkos_Macros.hpp>

#include <limits>
#include <stdexcept>
#include <string>

#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace symmetrix::execution {

#if defined(KOKKOS_ENABLE_HIP)
namespace {

constexpr int BM = mh1_batched_gemm_rows;
constexpr int BN = mh1_batched_gemm_columns;
constexpr int NT = mh1_batched_gemm_threads;
constexpr int TX = BN / 4;
constexpr int LA = BM * 4 / NT;
constexpr int LB = BN * 4 / NT;

// The ported upstream k_sgemm<64, 32> body: 128 threads, double-buffered
// shared stages, one block per tile, per-descriptor tile0 segments, and
// 16-deep k windows. `Vector` is the float4 fast path whose geometry the
// host guarantees through mh1_batched_gemm_vectorizable; the scalar entry
// predicates every load and store so arbitrary M, N, and K tails stay in
// bounds (the generalized test models and the factored l0 projection
// geometry exercise it). `Trans` reads B as the n x k row-major table of
// the reverse l0 projection instead of the k x n weight-panel layout.
template <bool Vector, bool Trans>
__global__ __launch_bounds__(NT) void mh1_batched_sgemm_kernel(
    const Mh1BatchedGemmBatch batch)
{
    static_assert(!(Vector && Trans), "the transposed entry is scalar-only");
    __shared__ __align__(16) float As[2][16][BM + 4];
    __shared__ __align__(16) float Bs[2][16][BN];
    int gi = 0;
    while (gi + 1 < batch.count
        && batch.entries[gi + 1].tile0 <= static_cast<int>(blockIdx.x))
        ++gi;
    const Mh1BatchedGemmEntry d = batch.entries[gi];
    const int tile = blockIdx.x - d.tile0;
    const int n_tiles = (d.n + BN - 1) / BN;
    const int m0 = tile / n_tiles * BM;
    const int n0 = tile % n_tiles * BN;
    const int tx = threadIdx.x % TX;
    const int ty = threadIdx.x / TX;
    [[maybe_unused]] float4 ra[LA];
    [[maybe_unused]] float4 rb[LB];
    [[maybe_unused]] float sa[LA][4];
    [[maybe_unused]] float sb[LB][4];
    const auto fetch = [&](const int k0) {
        if constexpr (Vector) {
            for (int i = 0; i < LA; ++i) {
                const int c = threadIdx.x + i * NT;
                const int r = m0 + c / 4;
                ra[i] = r < d.m
                    ? *reinterpret_cast<const float4*>(
                        d.a + static_cast<std::size_t>(r) * d.lda + k0
                        + c % 4 * 4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int i = 0; i < LB; ++i) {
                const int c = threadIdx.x + i * NT;
                rb[i] = *reinterpret_cast<const float4*>(
                    d.b + static_cast<std::size_t>(k0 + c / TX) * d.ldb + n0
                    + c % TX * 4);
            }
        } else {
            for (int i = 0; i < LA; ++i) {
                const int c = threadIdx.x + i * NT;
                const int r = m0 + c / 4;
                for (int lane = 0; lane < 4; ++lane) {
                    const int k = k0 + c % 4 * 4 + lane;
                    sa[i][lane] =
                        r < d.m && k < d.k
                            ? d.a[static_cast<std::size_t>(r) * d.lda + k]
                            : 0.0f;
                }
            }
            for (int i = 0; i < LB; ++i) {
                const int c = threadIdx.x + i * NT;
                const int k = k0 + c / TX;
                for (int lane = 0; lane < 4; ++lane) {
                    const int n = n0 + c % TX * 4 + lane;
                    const bool inside = k < d.k && n < d.n;
                    if constexpr (Trans)
                        sb[i][lane] = inside
                            ? d.b[static_cast<std::size_t>(n) * d.ldb + k]
                            : 0.0f;
                    else
                        sb[i][lane] = inside
                            ? d.b[static_cast<std::size_t>(k) * d.ldb + n]
                            : 0.0f;
                }
            }
        }
    };
    float acc[4][4] = {};
    fetch(0);
    for (int k0 = 0; k0 < d.k; k0 += 16) {
        const int s = k0 / 16 % 2;
        for (int i = 0; i < LA; ++i) {
            const int c = threadIdx.x + i * NT;
            const int r = c / 4;
            const int k = c % 4 * 4;
            if constexpr (Vector) {
                As[s][k][r] = ra[i].x;
                As[s][k + 1][r] = ra[i].y;
                As[s][k + 2][r] = ra[i].z;
                As[s][k + 3][r] = ra[i].w;
            } else {
                for (int lane = 0; lane < 4; ++lane)
                    As[s][k + lane][r] = sa[i][lane];
            }
        }
        for (int i = 0; i < LB; ++i) {
            const int c = threadIdx.x + i * NT;
            if constexpr (Vector)
                *reinterpret_cast<float4*>(&Bs[s][c / TX][c % TX * 4]) =
                    rb[i];
            else
                for (int lane = 0; lane < 4; ++lane)
                    Bs[s][c / TX][c % TX * 4 + lane] = sb[i][lane];
        }
        __syncthreads();
        if (k0 + 16 < d.k)
            fetch(k0 + 16);
        for (int k = 0; k < 16 && k0 + k < d.k; ++k) {
            if constexpr (Vector) {
                const float4 a = *reinterpret_cast<const float4*>(
                    &As[s][k][4 * ty]);
                const float4 b = *reinterpret_cast<const float4*>(
                    &Bs[s][k][4 * tx]);
                const float av[4] = {a.x, a.y, a.z, a.w};
                const float bv[4] = {b.x, b.y, b.z, b.w};
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += av[i] * bv[j];
            } else {
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += As[s][k][4 * ty + i] * Bs[s][k][4 * tx + j];
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + 4 * ty + i;
        if (r >= d.m)
            continue;
        if constexpr (Vector) {
            float4 value = make_float4(
                acc[i][0] * d.path_weight, acc[i][1] * d.path_weight,
                acc[i][2] * d.path_weight, acc[i][3] * d.path_weight);
            float4* const output = reinterpret_cast<float4*>(
                d.c + static_cast<std::size_t>(r) * d.ldc + n0 + 4 * tx);
            if (d.accumulate) {
                const float4 previous = *output;
                value.x += previous.x;
                value.y += previous.y;
                value.z += previous.z;
                value.w += previous.w;
            }
            *output = value;
        } else {
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + 4 * tx + j;
                if (n >= d.n)
                    continue;
                float* const output =
                    d.c + static_cast<std::size_t>(r) * d.ldc + n;
                float value = acc[i][j] * d.path_weight;
                if (d.accumulate)
                    value += *output;
                *output = value;
            }
        }
    }
}

} // namespace

void launch_mh1_batched_gemm(void* stream,
    const std::span<const Mh1BatchedGemmEntry> entries, const bool vectorized,
    const bool transposed, const long long tiles,
    const std::string_view phase)
{
    if (entries.empty())
        throw std::invalid_argument(
            "MH1 batched-GEMM phase '" + std::string(phase)
            + "' has no descriptor");
    if (entries.size() > static_cast<std::size_t>(mh1_batched_gemm_capacity))
        throw std::invalid_argument(
            "MH1 batched-GEMM phase '" + std::string(phase)
            + "' chunks at " + std::to_string(mh1_batched_gemm_capacity)
            + " descriptors");
    if (tiles <= 0 || tiles > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument(
            "MH1 batched-GEMM phase '" + std::string(phase)
            + "' tile count " + std::to_string(tiles)
            + " is outside the launchable grid range");
    Mh1BatchedGemmBatch batch {};
    int tile0 = 0;
    for (const Mh1BatchedGemmEntry& entry : entries) {
        batch.entries[batch.count] = entry;
        batch.entries[batch.count].tile0 = tile0;
        ++batch.count;
        tile0 += static_cast<int>(
            (entry.m + BM - 1) / BM * ((entry.n + BN - 1) / BN));
    }
    const hipStream_t hip_stream = static_cast<hipStream_t>(stream);
    if (transposed)
        mh1_batched_sgemm_kernel<false, true><<<
            static_cast<unsigned>(tiles), NT, 0, hip_stream>>>(batch);
    else if (vectorized)
        mh1_batched_sgemm_kernel<true, false><<<
            static_cast<unsigned>(tiles), NT, 0, hip_stream>>>(batch);
    else
        mh1_batched_sgemm_kernel<false, false><<<
            static_cast<unsigned>(tiles), NT, 0, hip_stream>>>(batch);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess)
        throw std::runtime_error(
            "MH1 batched-GEMM phase '" + std::string(phase)
            + "' kernel launch failed: " + hipGetErrorString(status));
}

#else

void launch_mh1_batched_gemm(void*, std::span<const Mh1BatchedGemmEntry>,
    bool, bool, long long, const std::string_view phase)
{
    throw std::runtime_error(
        "MH1 batched-GEMM phase '" + std::string(phase)
        + "' requires a HIP build with the batched-GEMM kernel");
}

#endif

} // namespace symmetrix::execution
