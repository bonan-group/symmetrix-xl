#pragma once

// MH-1 batched-GEMM sub-threshold arm (HIP only).
//
// Upstream Symmetrix v0.3.x dispatches its FP32 GEMM queue per descriptor:
// above a tile-count threshold every product runs on the library
// (cuBLAS/rocBLAS), below it the whole queue runs as one custom batched
// kernel per <= 32 descriptors (`k_sgemm<64, 32>`,
// mace_foundation_cuda.hpp:1117 with `products()` at :1575). This header
// carries that contract for `Mh1CublasPhaseExecutor`'s HIP arm: the shared
// host/device batch ABI, the host-side dispatch arithmetic, and the
// threshold policy. The kernel itself lives in mh1_batched_gemm.cpp and is
// compiled only for HIP builds (the CUDA executor arm stays on cuBLAS per
// descriptor, byte-identical to before).
//
// The batch entry is upstream's `GemmDesc` minus the weight pointers: our
// executor resolves operand addresses from the launch struct exactly like
// its rocBLAS loop does, so an entry is one resolved padded-slab product
// `C[m, n] = path_weight * A[m, k] * B + (accumulate ? C : 0)` with
// row-major operands and explicit leading dimensions. The transposed
// entry reads B as the n x k row-major table the reverse l0 projection
// shares with the forward (upstream instead stores pre-transposed
// weights; sharing the table is this repo's deliberate layout).

#include "mh1_gemm_descriptor.hpp"

#include <cstdlib>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::execution {

// Upstream k_sgemm<64, 32>: one block per tile, BM*BN/16 threads.
inline constexpr int mh1_batched_gemm_capacity = 32;
inline constexpr int mh1_batched_gemm_rows = 64;
inline constexpr int mh1_batched_gemm_columns = 32;
inline constexpr int mh1_batched_gemm_threads =
    mh1_batched_gemm_rows * mh1_batched_gemm_columns / 16;

// gfx1151 dispatch constants, in tiles per device multiprocessor.
// gfx1151 sweep (2026-12-02, MH-1 ladder STO40-5000 and C64-1728, 72
// records): the batched kernel arm is fastest at every point, including
// per-call tile counts up to 25,034 (STO-5000's largest wave), so the
// measured crossover floor is > 626 tiles per CU. The placement keeps a
// 1.6x margin above the largest measured per-call count: the aligned
// multiplier 1024 selects the kernel across the whole measured regime and
// leaves the library arm reachable for out-of-regime workloads. The
// unaligned branch is unmeasured (every real MH-1 output width is a
// multiple of 64); it keeps upstream v0.3.x's 2:1 shape. Upstream's own
// 40/80 stand-in values were replaced by this measurement.
inline constexpr long long mh1_batched_gemm_threshold_sms_aligned = 1024;
inline constexpr long long mh1_batched_gemm_threshold_sms_unaligned = 2048;

// One resolved GEMM of a batch (host and device share this layout).
struct Mh1BatchedGemmEntry {
    const float* a; // m x k row-major slab base; lda is the row stride
    int lda;
    const float* b; // k x n row-major (normal) or n x k row-major (transposed)
    int ldb;
    float* c; // m x n row-major slab base; ldc is the row stride
    int ldc;
    int m;
    int n;
    int k;
    int accumulate;
    float path_weight;
    int tile0; // first block of this entry's tile segment
};

struct Mh1BatchedGemmBatch {
    int count;
    Mh1BatchedGemmEntry entries[mh1_batched_gemm_capacity];
};

// The recorded decision of one executor call: tests, the sweep, and the
// report read this instead of inferring the arm from timings.
struct Mh1BatchedGemmDispatch {
    long long tiles = 0;
    long long threshold = 0;
    bool kernel_arm = false;
    int kernel_launches = 0;
    bool vectorized = false;
    bool all_n64 = true;
};

// Tiles of one descriptor at the batched tile shape (ceil on both axes:
// the scalar kernel entry handles M and N tails).
inline long long mh1_batched_gemm_descriptor_tiles(
    const Mh1CublasDescriptor& descriptor, const std::int64_t nodes)
{
    const long long rows =
        nodes * static_cast<long long>(descriptor.rows_per_node);
    const long long m_tiles =
        (rows + mh1_batched_gemm_rows - 1) / mh1_batched_gemm_rows;
    const long long n_tiles =
        (descriptor.n + mh1_batched_gemm_columns - 1)
        / mh1_batched_gemm_columns;
    return m_tiles * n_tiles;
}

inline long long mh1_batched_gemm_tiles(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const std::int64_t nodes)
{
    long long tiles = 0;
    for (const Mh1CublasDescriptor& descriptor : descriptors)
        tiles += mh1_batched_gemm_descriptor_tiles(descriptor, nodes);
    return tiles;
}

// Upstream's n64 rule: every output width a multiple of 64 lowers the
// library-favoring threshold multiplier.
inline bool mh1_batched_gemm_all_n64(
    const std::span<const Mh1CublasDescriptor> descriptors)
{
    for (const Mh1CublasDescriptor& descriptor : descriptors)
        if (descriptor.n <= 0 || descriptor.n % 64 != 0)
            return false;
    return true;
}

// One resolved batch entry. `transposed` selects the reverse l0
// projection's B layout (n x k row-major, ldb = k); the normal entry
// reads B as k x n row-major (ldb = n), the layout every weight panel
// and the forward projection store.
inline Mh1BatchedGemmEntry mh1_batched_gemm_entry(
    const Mh1CublasDescriptor& descriptor, const float* a, float* c,
    const float* b, const std::int64_t nodes, const bool transposed)
{
    return Mh1BatchedGemmEntry{
        a + nodes * descriptor.a_prefix + descriptor.a_within,
        descriptor.a_width,
        b + descriptor.b_off,
        transposed ? descriptor.k : descriptor.n,
        c + nodes * descriptor.c_prefix + descriptor.c_within,
        descriptor.c_width,
        static_cast<int>(nodes * descriptor.rows_per_node),
        descriptor.n,
        descriptor.k,
        descriptor.accumulate,
        descriptor.path_weight,
        0};
}

// The vectorized kernel entry needs 16-byte-aligned float4 operand
// access: the descriptor's strides and offsets must be multiples of four
// and the resolved slab bases 16-byte aligned. The scalar entry handles
// everything else; there is no shape-based library fallback.
inline bool mh1_batched_gemm_vectorizable(
    const std::span<const Mh1BatchedGemmEntry> entries)
{
    for (const Mh1BatchedGemmEntry& entry : entries) {
        if (entry.m <= 0 || entry.n <= 0 || entry.k <= 0)
            return false;
        if (entry.k % 16 != 0 || entry.n % 32 != 0)
            return false;
        if (entry.lda % 4 != 0 || entry.ldb % 4 != 0 || entry.ldc % 4 != 0)
            return false;
        if (reinterpret_cast<std::uintptr_t>(entry.a) % 16 != 0
            || reinterpret_cast<std::uintptr_t>(entry.b) % 16 != 0
            || reinterpret_cast<std::uintptr_t>(entry.c) % 16 != 0)
            return false;
    }
    return true;
}

// The batched kernel launches a chunk's descriptors concurrently, so their
// C writes must not overlap each other, and no C write may overlap an A or
// B read the rocBLAS loop's sequential execution tolerated. Real waves
// guarantee disjoint per-level regions on the shared C slab; a descriptor
// set that violates this is refused by name instead of racing. All C
// regions live on the one `c` base by construction (prefix + within
// offsets), so their intervals compare directly; A and B reads only matter
// when their base aliases `c` exactly (distinct launch-struct fields are
// distinct workspace slabs).
inline bool mh1_batched_gemm_regions_disjoint(
    const std::span<const Mh1CublasDescriptor> descriptors, const float* a,
    const float* c, const float* b, const std::int64_t nodes)
{
    struct Interval {
        const float* base;
        long long extent;
    };
    std::vector<Interval> writes(descriptors.size());
    for (std::size_t index = 0; index < descriptors.size(); ++index) {
        const Mh1CublasDescriptor& d = descriptors[index];
        writes[index] = {
            c + nodes * d.c_prefix + d.c_within,
            nodes * d.rows_per_node * d.c_width};
    }
    const auto overlaps = [](const Interval& first, const Interval& second) {
        return first.extent > 0 && second.extent > 0
            && first.base < second.base + second.extent
            && second.base < first.base + first.extent;
    };
    for (std::size_t i = 0; i < writes.size(); ++i)
        for (std::size_t j = i + 1; j < writes.size(); ++j)
            if (overlaps(writes[i], writes[j]))
                return false;
    if (a != c && b != c)
        return true;
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        const Mh1CublasDescriptor& d = descriptors[i];
        if (a == c) {
            const Interval read {
                a + nodes * d.a_prefix + d.a_within,
                nodes * d.rows_per_node * d.a_width};
            for (const Interval& write : writes)
                if (overlaps(read, write))
                    return false;
        }
        if (b == c) {
            const Interval read {
                b + d.b_off,
                static_cast<long long>(d.k) * d.n};
            for (const Interval& write : writes)
                if (overlaps(read, write))
                    return false;
        }
    }
    return true;
}

// The environment override of the dispatch threshold, read once when an
// executor is constructed: an absolute tile count. `0` forces the
// library arm; a huge value forces the batched kernel arm. An invalid
// spelling refuses by name at construction.
inline std::optional<long long> mh1_batched_gemm_threshold_override(
    const std::string_view phase)
{
    const char* text = std::getenv("SYMMETRIX_MH1_GEMM_TILE_THRESHOLD");
    if (text == nullptr || *text == '\0')
        return std::nullopt;
    long long value = 0;
    for (const char* character = text; *character != '\0'; ++character) {
        if (*character < '0' || *character > '9')
            throw std::invalid_argument(
                "MH1 cuBLAS phase '" + std::string(phase)
                + "' cannot read SYMMETRIX_MH1_GEMM_TILE_THRESHOLD='" + text
                + "': it must be a nonnegative integer tile count");
        if (value > (9223372036854775807LL - (*character - '0')) / 10)
            throw std::invalid_argument(
                "MH1 cuBLAS phase '" + std::string(phase)
                + "' cannot read SYMMETRIX_MH1_GEMM_TILE_THRESHOLD='" + text
                + "': the tile count overflows");
        value = value * 10 + (*character - '0');
    }
    return value;
}

// The gfx1151 threshold scales with the device's multiprocessor count.
// Other HIP targets pass zero to select rocBLAS for every nonempty wave.
inline long long mh1_batched_gemm_default_threshold(
    const std::span<const Mh1CublasDescriptor> descriptors,
    const long long multiprocessor_count)
{
    const bool all_n64 = mh1_batched_gemm_all_n64(descriptors);
    return (all_n64 ? mh1_batched_gemm_threshold_sms_aligned
                    : mh1_batched_gemm_threshold_sms_unaligned)
        * multiprocessor_count;
}

// Launch one batched-GEMM chunk of at most `mh1_batched_gemm_capacity`
// entries as a single kernel on `stream`. `tiles` is the chunk's tile
// count with `tile0` segments assigned inside; `vectorized` selects the
// float4 entry (the caller must have checked
// `mh1_batched_gemm_vectorizable`), `transposed` the reverse l0
// projection's B layout. Non-HIP builds refuse by name.
void launch_mh1_batched_gemm(void* stream,
    std::span<const Mh1BatchedGemmEntry> entries, bool vectorized,
    bool transposed, long long tiles, std::string_view phase);

} // namespace symmetrix::execution
