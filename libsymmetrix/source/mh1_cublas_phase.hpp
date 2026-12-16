#pragma once

// MH1 h-stage native BLAS GEMM phases (FP32 sm_120 or gfx).
//
// A rendered h-stage GEMM phase of kind 2 runs as one cuBLAS/rocBLAS SGEMM per
// descriptor; kind 3 additionally launches the artifact's `<phase>_epilogue`
// bias kernel after the product (the caller owns that launch). The artifact's
// FP32 `Mh1GemmDesc` constant is the descriptor source for both the native
// module and the Python device walk, so both share this executor and its
// validation. No BLAS type appears here: builds without the active backend
// BLAS compile the validation and refuse at `run`.
//
// The HIP arm adds the upstream v0.3.x sub-threshold dispatch: below a
// tile-count threshold the call's descriptors run as one batched custom
// kernel per <= 32 descriptors instead of the per-descriptor library loop
// (mh1_batched_gemm.hpp owns that contract). The CUDA arm is unchanged.

#include "mh1_batched_gemm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace symmetrix::execution {

// Copy the artifact's descriptor bytes and validate them for `kind`.
// Throws std::invalid_argument naming `phase` and the offending field.
std::vector<Mh1CublasDescriptor> mh1_cublas_descriptors(
    std::span<const std::byte> bytes, std::int32_t kind, std::string_view phase);

void validate_mh1_cublas_descriptors(
    std::span<const Mh1CublasDescriptor> descriptors, std::int32_t kind,
    std::string_view phase);

// Admission of one rendered kind 2/3 phase: the suffix (wave index stripped)
// must be in the closed armed set for its direction with that kind, the
// artifact must be FP32, the bind table must name exactly the armed A, C and
// B fields of the launch struct, and the descriptors must validate.
void admit_mh1_cublas_phase(
    bool reverse, std::string_view suffix, std::int32_t kind,
    const std::array<std::int32_t, 3>& bind, std::size_t scalar_size,
    std::span<const Mh1CublasDescriptor> descriptors);

// True for a CUDA build linked with cuBLAS or a HIP build linked with rocBLAS.
bool mh1_cublas_available() noexcept;

// One lazily created active-backend BLAS handle in the device context current
// at the first run. `run` binds the stream on every call and keeps the
// library's default math and pointer modes. Not thread-safe: the owner
// serializes its launches.
class Mh1CublasPhaseExecutor {
public:
    Mh1CublasPhaseExecutor();
    ~Mh1CublasPhaseExecutor();
    Mh1CublasPhaseExecutor(const Mh1CublasPhaseExecutor&) = delete;
    Mh1CublasPhaseExecutor& operator=(const Mh1CublasPhaseExecutor&) = delete;

    // C rows <- path_weight * A rows x B (+ C when `accumulate`), one SGEMM
    // per descriptor; finalize descriptors are left to the caller's epilogue.
    // On the HIP arm the upstream sub-threshold dispatch may replace the
    // library loop with the batched custom kernel.
    void run(std::span<const Mh1CublasDescriptor> descriptors,
        std::int32_t kind, std::string_view phase, const float* a, float* c,
        const float* b, std::int64_t nodes, void* stream);

    // The tiled twin of `run`: the same descriptors and the same one-SGEMM-
    // per-descriptor contract, over `rows` tile rows. `a_first`/`c_first` are
    // the operands' first tile row and `a_nodes`/`c_nodes` their prefix node
    // counts, so an operand may be a resident full-N tensor (the tile's first
    // row, `nodes` = the full node count) or tile scratch (row 0, `nodes` =
    // the tile's row count).
    void run_tile(std::span<const Mh1CublasDescriptor> descriptors,
        std::int32_t kind, std::string_view phase, const float* a, float* c,
        const float* b, std::int64_t rows, std::int64_t a_nodes,
        std::int64_t a_first, std::int64_t c_nodes, std::int64_t c_first,
        void* stream);

    // M4.4 5B narrow transpose entry: C rows x n <- path_weight * A rows x k
    // * B^T, where B is the row-major n x k matrix the forward projection
    // already stores (the level's Q), so the reverse projection needs no
    // second table copy. No new GEMM algorithm: the same one-descriptor-per-
    // level loop, with the native BLAS transpose operator on stored B.
    void run_transpose(std::span<const Mh1CublasDescriptor> descriptors,
        std::int32_t kind, std::string_view phase, const float* a, float* c,
        const float* b, std::int64_t nodes, void* stream);

    // Destroy the handle; the next run recreates it.
    void reset() noexcept;

    // The recorded sub-threshold dispatch decision of the last
    // `run`/`run_transpose` call: the HIP arm reports the tile count,
    // threshold, selected arm, kernel launch count, and vectorization of
    // the batched-GEMM port; other arms always run the library arm and
    // report a zeroed decision. Tests and the threshold sweep read this
    // instead of inferring the arm from timings. Not thread-safe: the
    // owner serializes its launches.
    Mh1BatchedGemmDispatch last_dispatch() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace symmetrix::execution
