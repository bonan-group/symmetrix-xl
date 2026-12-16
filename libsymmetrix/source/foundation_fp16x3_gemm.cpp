// Fused 3xFP16 whole-product GEMM for CUDA sm_80 (A100).
//
// One tensor-core GEMM computes C = A * B with a three-product hi/lo split of
// each FP32 operand: a = a_hi + a_lo and b = b_hi + b_lo with 11-bit mantissas,
// then a*b ~= a_hi*b_hi + a_hi*b_lo + a_lo*b_hi. The products accumulate in
// FP32 and keep FP32-class accuracy while running on FP16 tensor cores.
//
// This translation unit is CUDA-only. Host and HIP builds exclude it in CMake
// and take the named refusal from `foundation_fp16x3_gemm.hpp`; the HIP
// preprocessor path below is an explicit exclusion if the file is ever listed
// in a HIP build.

#include "foundation_fp16x3_gemm.hpp"

#if !defined(KOKKOS_ENABLE_CUDA)
// Not compiled into host or HIP builds: the header owns their refusal.
#else

#include <cuda_runtime.h>
#if defined(KOKKOS_ARCH_AMPERE80)
#include <cuda_fp16.h>
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace symmetrix::foundation_fp16x3 {

#if !defined(KOKKOS_ARCH_AMPERE80)

bool device_supported()
{
    return false;
}

void require_supported()
{
    throw std::runtime_error(
        "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
        "requires a CUDA sm_80 build; this CUDA build targets another "
        "architecture and does not compile the fused kernel; refusing.");
}

bool launch(
    const Product&, bool, cudaStream_t, int*, int)
{
    throw std::runtime_error(
        "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
        "requires a CUDA sm_80 build; this CUDA build targets another "
        "architecture and does not compile the fused kernel; refusing.");
}

void reset_status(int*, cudaStream_t)
{
}

#else

namespace {

constexpr int tile_n = 128;
constexpr int tile_m = 64;
constexpr int k_chunk = 32;
constexpr int stages = 2;
constexpr int as_ld = k_chunk + 4;
constexpr int atn_ld = k_chunk + 4;
constexpr int atn_raw_ld = tile_m + 4;
constexpr int as_u32 = tile_n * as_ld;
constexpr int at_u32 = tile_m * atn_ld;
constexpr int atn_raw_u32 = k_chunk * atn_raw_ld;
constexpr int stage_u32 = as_u32 + atn_raw_u32 + at_u32;
constexpr int smem_bytes = stage_u32 * 4 * stages;

void cuda_check(cudaError_t error, const char* what)
{
    if (error != cudaSuccess)
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 GEMM "
            + std::string(what) + " failed: " + cudaGetErrorString(error));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok)
{
    const unsigned d = unsigned(__cvta_generic_to_shared(dst));
    const int sz = ok ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;"
        ::"r"(d), "l"(src), "r"(sz));
}

__device__ __forceinline__ unsigned h2u(__half2 h)
{
    union { __half2 h; unsigned u; } c;
    c.h = h;
    return c.u;
}

__device__ __forceinline__ void split_pair(
    float x0, float x1, unsigned& hi2, unsigned& lo2,
    unsigned& out_of_range)
{
    // 65504 is FP16's maximum finite value. The ordered comparison rejects
    // NaN, both infinities, and every finite |x| >= 65504.0; one predicate per
    // element accumulates into a stage-local flag so the rare status write is
    // tested once per stage rather than once per element.
    out_of_range |= !(fabsf(x0) < 65504.0f);
    out_of_range |= !(fabsf(x1) < 65504.0f);
    const unsigned h0 = (__float_as_uint(x0) + 0x1000u) & 0xffffe000u;
    const unsigned h1 = (__float_as_uint(x1) + 0x1000u) & 0xffffe000u;
    const float fh0 = __uint_as_float(h0);
    const float fh1 = __uint_as_float(h1);
    hi2 = h2u(__floats2half2_rn(fh0, fh1));
    lo2 = h2u(__floats2half2_rn(x0 - fh0, x1 - fh1));
}

__device__ __forceinline__ void mma_f16(
    float* c, const unsigned* a, const unsigned* b)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldm4(
    unsigned& d0, unsigned& d1, unsigned& d2, unsigned& d3, const void* p)
{
    const unsigned a = unsigned(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a));
}

__device__ __forceinline__ void ldm2(
    unsigned& d0, unsigned& d1, const void* p)
{
    const unsigned a = unsigned(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(d0), "=r"(d1) : "r"(a));
}

template <bool TA, bool EXACT>
__global__ void __launch_bounds__(256, 2) foundation_fp16x3_gemm_kernel(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, int m, int n, int k, int ldc,
    float alpha, float beta, int* range_status, int product_code)
{
    constexpr int threads = 256;
    constexpr int warps = threads / 32;
    constexpr int nw_n = 4;
    constexpr int nw_m = warps / nw_n;
    constexpr int wtm = tile_m / nw_m;
    constexpr int mt = 2;
    constexpr int nt = wtm / 8;

    extern __shared__ __align__(16) unsigned sm2[];
    unsigned* As = sm2;
    unsigned* Atn = sm2 + stages * as_u32;
    unsigned* Atnr = TA ? nullptr : (Atn + stages * at_u32);

    const int b = int(blockIdx.x);
    const int tiles_m = (m + tile_m - 1) / tile_m;
    const int n0 = (b / tiles_m) * tile_n;
    const int m0 = (b % tiles_m) * tile_m;

    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wn = warp & (nw_n - 1), wm = warp >> 2;
    const int g = lane >> 2, t = lane & 3;

    const int nst = (k + k_chunk - 1) / k_chunk;
    const int n0w = n0 + wn * 32;
    const int m0w = m0 + wm * wtm;

    float acc[mt][nt][4];
#pragma unroll
    for (int i = 0; i < mt; ++i)
#pragma unroll
        for (int j = 0; j < nt; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

    int lk = 0;
    auto issue = [&](int buf) {
        unsigned* Ad = As + buf * as_u32;
        unsigned* Bdn = Atn + buf * at_u32;
        unsigned* Bdr = TA ? Bdn : (Atnr + buf * atn_raw_u32);
#pragma unroll
        for (int j = 0; j < tile_n * k_chunk / 4 / threads; ++j) {
            const int idx = tid + threads * j;
            const int nn = idx >> 3, kv = (idx & 7) * 4;
            const int kkk = lk + kv;
            const bool ok = (n0 + nn) < n && (EXACT || (kkk + 3) < k);
            cp16(Ad + nn * as_ld + kv,
                ok ? (B + int64_t(n0 + nn) * k + kkk) : B, ok);
        }
        if (TA) {
#pragma unroll
            for (int j = 0; j < tile_m * k_chunk / 4 / threads; ++j) {
                const int idx = tid + threads * j;
                const int mm = idx >> 3, kv = (idx & 7) * 4;
                const int kkk = lk + kv;
                const bool ok =
                    (m0 + mm) < m && (EXACT || (kkk + 3) < k);
                cp16(Bdn + mm * atn_ld + kv,
                    ok ? (A + int64_t(m0 + mm) * k + kkk) : A, ok);
            }
        } else {
#pragma unroll
            for (int j = 0; j < k_chunk * tile_m / 4 / threads; ++j) {
                const int idx = tid + threads * j;
                const int kk = idx >> 4, mc = (idx & 15) * 4;
                const int kkk = lk + kk;
                const bool ok =
                    (m0 + mc + 3) < m && (EXACT || kkk < k);
                cp16(Bdr + kk * atn_raw_ld + mc,
                    ok ? (A + int64_t(kkk) * m + m0 + mc) : A, ok);
            }
        }
        lk += k_chunk;
    };

    auto convert_read = [&](int buf, unsigned* hbuf, unsigned* lbuf,
                             unsigned& out_of_range) {
        const int row = tid >> 1;
        const int p0 = 8 * (tid & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = p0 + j;
            const float2 x = *(const float2*)(
                As + buf * as_u32 + row * as_ld + 2 * p);
            split_pair(x.x, x.y, hbuf[j], lbuf[j], out_of_range);
        }
        const int mrow = tid >> 2;
        const int q0 = 4 * (tid & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = q0 + j;
            if (TA) {
                const float2 x = *(const float2*)(
                    Atn + buf * at_u32 + mrow * atn_ld + 2 * p);
                split_pair(x.x, x.y, hbuf[8 + j], lbuf[8 + j], out_of_range);
            } else {
                const unsigned* Bdr = Atnr + buf * atn_raw_u32;
                const float x0 =
                    __uint_as_float(Bdr[2 * p * atn_raw_ld + mrow]);
                const float x1 =
                    __uint_as_float(Bdr[(2 * p + 1) * atn_raw_ld + mrow]);
                split_pair(x0, x1, hbuf[8 + j], lbuf[8 + j], out_of_range);
            }
        }
    };
    auto convert_write = [&](int buf, const unsigned* hbuf,
                             const unsigned* lbuf) {
        const int row = tid >> 1;
        const int p0 = 8 * (tid & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = p0 + j;
            As[buf * as_u32 + row * as_ld + p] = hbuf[j];
            As[buf * as_u32 + row * as_ld + 16 + p] = lbuf[j];
        }
        const int mrow = tid >> 2;
        const int q0 = 4 * (tid & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = q0 + j;
            Atn[buf * at_u32 + mrow * atn_ld + p] = hbuf[8 + j];
            Atn[buf * at_u32 + mrow * atn_ld + 16 + p] = lbuf[8 + j];
        }
    };

#pragma unroll
    for (int s = 0; s < stages - 1; ++s) {
        if (s < nst) { issue(s); asm volatile("cp.async.commit_group;"); }
    }
    for (int s = 0; s < nst; ++s) {
        if (s + stages - 1 < nst) {
            issue((s + stages - 1) % stages);
            asm volatile("cp.async.commit_group;");
        }
        const int nw = (nst - 1 - s) < (stages - 1)
            ? (nst - 1 - s) : (stages - 1);
        if (nw >= stages - 1)
            asm volatile("cp.async.wait_group %0;" :: "n"(stages - 1));
        else if (nw == 0) asm volatile("cp.async.wait_group 0;");
        else if (nw == 1) asm volatile("cp.async.wait_group 1;");
        else asm volatile("cp.async.wait_group 2;");
        __syncthreads();
        unsigned hbuf[12], lbuf[12];
        unsigned out_of_range = 0;
        convert_read(s % stages, hbuf, lbuf, out_of_range);
        if (out_of_range)
            atomicExch(range_status, product_code);
        __syncthreads();
        convert_write(s % stages, hbuf, lbuf);
        __syncthreads();
        const unsigned* As_ = As + (s % stages) * as_u32;
        const unsigned* At_ = Atn + (s % stages) * at_u32;
#pragma unroll
        for (int kb = 0; kb < k_chunk; kb += 16) {
            const int kbh = kb >> 1;
            unsigned ahi[mt][4], alo[mt][4];
#pragma unroll
            for (int mt_ = 0; mt_ < mt; ++mt_) {
                const int rbase =
                    wn * 32 + mt_ * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
                const unsigned* ph =
                    As_ + rbase * as_ld + kbh + 4 * (lane >> 4);
                ldm4(ahi[mt_][0], ahi[mt_][1], ahi[mt_][2], ahi[mt_][3], ph);
                ldm4(alo[mt_][0], alo[mt_][1], alo[mt_][2], alo[mt_][3], ph + 16);
            }
#pragma unroll
            for (int nt_ = 0; nt_ < nt; ++nt_) {
                unsigned bhi[2], blo[2];
                const int mb = wm * wtm + nt_ * 8 + (lane & 7);
                const unsigned* ph =
                    At_ + mb * atn_ld + kbh + 4 * ((lane >> 3) & 1);
                ldm2(bhi[0], bhi[1], ph);
                ldm2(blo[0], blo[1], ph + 16);
#pragma unroll
                for (int mt_ = 0; mt_ < mt; ++mt_) {
                    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16(tmp, alo[mt_], bhi);
                    mma_f16(tmp, ahi[mt_], blo);
                    mma_f16(tmp, ahi[mt_], bhi);
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mt_][nt_][q] += tmp[q];
                }
            }
        }
        __syncthreads();
    }
    const bool beta1 = (beta != 0.f);
#pragma unroll
    for (int mt_ = 0; mt_ < mt; ++mt_)
#pragma unroll
        for (int nt_ = 0; nt_ < nt; ++nt_) {
            const int nr = n0w + mt_ * 16 + g;
            const int mc = m0w + nt_ * 8 + 2 * t;
            if (mc + 1 >= m) continue;
            float2* p0 = (float2*)(C + int64_t(nr) * ldc + mc);
            float2* p1 = (float2*)(C + int64_t(nr + 8) * ldc + mc);
            float v0[2], v1[2];
            v0[0] = acc[mt_][nt_][0]; v0[1] = acc[mt_][nt_][1];
            v1[0] = acc[mt_][nt_][2]; v1[1] = acc[mt_][nt_][3];
            if (nr < n) {
                if (beta1) {
                    float2 o = *p0;
                    v0[0] = alpha * v0[0] + beta * o.x;
                    v0[1] = alpha * v0[1] + beta * o.y;
                } else {
                    v0[0] *= alpha; v0[1] *= alpha;
                }
                *p0 = make_float2(v0[0], v0[1]);
            }
            if (nr + 8 < n) {
                if (beta1) {
                    float2 o = *p1;
                    v1[0] = alpha * v1[0] + beta * o.x;
                    v1[1] = alpha * v1[1] + beta * o.y;
                } else {
                    v1[0] *= alpha; v1[1] *= alpha;
                }
                *p1 = make_float2(v1[0], v1[1]);
            }
        }
}

struct KernelConfig {
    bool ok = false;
    std::string reason;
};

KernelConfig configure_kernel(int device)
{
    KernelConfig config;
    int major = 0, minor = 0, max_smem = 0;
    cudaError_t error = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device);
    if (error == cudaSuccess)
        error = cudaDeviceGetAttribute(
            &minor, cudaDevAttrComputeCapabilityMinor, device);
    if (error != cudaSuccess) {
        config.reason = "compute capability query failed: "
            + std::string(cudaGetErrorString(error));
        return config;
    }
    if (major != 8 || minor != 0) {
        config.reason = "device compute capability "
            + std::to_string(major) + "." + std::to_string(minor)
            + " is not sm_80";
        return config;
    }
    error = cudaDeviceGetAttribute(
        &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (error != cudaSuccess) {
        config.reason = "opt-in shared memory query failed: "
            + std::string(cudaGetErrorString(error));
        return config;
    }
    if (max_smem < smem_bytes) {
        config.reason = "device opt-in shared memory "
            + std::to_string(max_smem) + " bytes is below the required "
            + std::to_string(smem_bytes) + " bytes";
        return config;
    }
    const void* kernels[] = {
        reinterpret_cast<const void*>(foundation_fp16x3_gemm_kernel<false, true>),
        reinterpret_cast<const void*>(foundation_fp16x3_gemm_kernel<false, false>),
        reinterpret_cast<const void*>(foundation_fp16x3_gemm_kernel<true, true>),
        reinterpret_cast<const void*>(foundation_fp16x3_gemm_kernel<true, false>)};
    for (const void* kernel : kernels) {
        error = cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
        if (error != cudaSuccess) {
            config.reason = "shared memory attribute failed: "
                + std::string(cudaGetErrorString(error));
            return config;
        }
    }
    config.ok = true;
    return config;
}

const KernelConfig& kernel_config(int device)
{
    static std::mutex mutex;
    static std::map<int, KernelConfig> configs;
    thread_local int last_device = -1;
    thread_local const KernelConfig* last_config = nullptr;
    if (last_config != nullptr && last_device == device)
        return *last_config;

    std::lock_guard lock(mutex);
    auto entry = configs.find(device);
    if (entry == configs.end())
        entry = configs.emplace(device, configure_kernel(device)).first;
    // Map entries have stable addresses and are immutable after insertion.
    last_device = device;
    last_config = &entry->second;
    return *last_config;
}

struct ShapeDecision {
    bool ok = false;
    const char* reason = "unsupported";
};

ShapeDecision shape_support(
    const Product& product, const bool transpose_weights)
{
    if (product.m <= 0 || product.n <= 0 || product.k <= 0)
        return {false, "nonpositive_extent"};
    if (product.a == nullptr || product.b == nullptr
            || product.c == nullptr)
        return {false, "null_pointer"};
    if (product.lda != product.k)
        return {false, "input_lda_not_k"};
    if (transpose_weights) {
        if (product.ldb != product.k)
            return {false, "weights_ldb_not_k"};
    } else {
        if (product.ldb != product.n)
            return {false, "weights_ldb_not_n"};
    }
    if (product.ldc < product.n)
        return {false, "output_ldc_lt_n"};
    if (product.ldc % 2 != 0)
        return {false, "output_ldc_odd"};
    if (product.k % 4 != 0)
        return {false, "k_not_multiple_of_4"};
    if (product.n % 2 != 0)
        return {false, "n_not_even"};
    if (!transpose_weights && product.n % 4 != 0)
        return {false, "n_not_multiple_of_4_nn"};
    if ((reinterpret_cast<std::uintptr_t>(product.a) & 15u) != 0)
        return {false, "input_not_16b_aligned"};
    if ((reinterpret_cast<std::uintptr_t>(product.b) & 15u) != 0)
        return {false, "weights_not_16b_aligned"};
    if ((reinterpret_cast<std::uintptr_t>(product.c) & 7u) != 0)
        return {false, "output_not_8b_aligned"};
    const long long grid =
        ((static_cast<long long>(product.m) + tile_n - 1) / tile_n)
        * ((static_cast<long long>(product.n) + tile_m - 1) / tile_m);
    if (grid <= 0 || grid > std::numeric_limits<int>::max())
        return {false, "grid_overflow"};
    return {true, "ok"};
}

void launch_kernel(
    cudaStream_t stream, const Product& product,
    const bool transpose_weights, int* range_status, int product_code)
{
    const int m = product.n;
    const int n = product.m;
    const int k = product.k;
    const int tiles_m = (m + tile_m - 1) / tile_m;
    const int grid = ((n + tile_n - 1) / tile_n) * tiles_m;
    const bool exact = (k % 32) == 0;
    if (transpose_weights) {
        if (exact)
            foundation_fp16x3_gemm_kernel<true, true><<<
                grid, 256, smem_bytes, stream>>>(
                product.b, product.a, product.c, m, n, k, product.ldc,
                1.0f, 0.0f, range_status, product_code);
        else
            foundation_fp16x3_gemm_kernel<true, false><<<
                grid, 256, smem_bytes, stream>>>(
                product.b, product.a, product.c, m, n, k, product.ldc,
                1.0f, 0.0f, range_status, product_code);
    } else {
        if (exact)
            foundation_fp16x3_gemm_kernel<false, true><<<
                grid, 256, smem_bytes, stream>>>(
                product.b, product.a, product.c, m, n, k, product.ldc,
                1.0f, 0.0f, range_status, product_code);
        else
            foundation_fp16x3_gemm_kernel<false, false><<<
                grid, 256, smem_bytes, stream>>>(
                product.b, product.a, product.c, m, n, k, product.ldc,
                1.0f, 0.0f, range_status, product_code);
    }
    cuda_check(cudaGetLastError(), "kernel launch");
}

} // namespace

bool device_supported()
{
    int device = -1;
    const cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return false;
    return kernel_config(device).ok;
}

void require_supported()
{
    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
            "requires a CUDA sm_80 device; device query failed: "
            + std::string(cudaGetErrorString(error)) + "; refusing.");
    const KernelConfig& config = kernel_config(device);
    if (!config.ok)
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
            "cannot serve this device: " + config.reason + "; refusing.");
}

bool launch(
    const Product& product, bool transpose_weights, cudaStream_t stream,
    int* range_status, int product_code)
{
    auto& counters = stats();
    const ShapeDecision decision = shape_support(product, transpose_weights);
    if (!decision.ok) {
        counters.fallback_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    int device = -1;
    cuda_check(cudaGetDevice(&device), "device query");
    const KernelConfig& config = kernel_config(device);
    if (!config.ok)
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
            "cannot serve this device: " + config.reason + "; refusing.");
    if (range_status == nullptr)
        throw std::runtime_error(
            "SYMMETRIX_STAGED_FUSED_FP16_GEMM: fused 3xFP16 whole-product GEMM "
            "requires a range-guard status word; refusing.");
    launch_kernel(stream, product, transpose_weights, range_status,
        product_code);
    counters.served.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void reset_status(int* range_status, cudaStream_t stream)
{
    if (range_status == nullptr)
        return;
    cuda_check(cudaMemsetAsync(range_status, 0, sizeof(int), stream),
        "range guard status reset");
}

#endif // KOKKOS_ARCH_AMPERE80

} // namespace symmetrix::foundation_fp16x3

#endif // KOKKOS_ENABLE_CUDA
