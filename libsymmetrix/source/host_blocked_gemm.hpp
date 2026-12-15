#pragma once

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace symmetrix {

// Row-blocked host GEMM policy for the staged foundation projections, read
// once per process. `automatic` keeps the whole product at one worker and
// selects the blocked kernel from two workers up; `1`, `true`, or `on` selects
// it at one worker too; `0`, `false`, or `off` never selects it.
inline int host_blocked_gemm_policy_code()
{
    static const int policy = [] {
        const char* raw = std::getenv("SYMMETRIX_HOST_GEMM_BLOCKED");
        const std::string_view value = raw == nullptr
            ? std::string_view("automatic") : std::string_view(raw);
        if (value.empty() || value == "automatic")
            return 0;
        if (value == "1" || value == "true" || value == "on")
            return 1;
        if (value == "0" || value == "false" || value == "off")
            return 2;
        throw std::invalid_argument(
            "SYMMETRIX_HOST_GEMM_BLOCKED must be 'automatic', '1', 'true', "
            "'on', '0', 'false', or 'off'.");
    }();
    return policy;
}

inline std::string_view host_blocked_gemm_requested_policy()
{
    switch (host_blocked_gemm_policy_code()) {
    case 0:
        return "automatic";
    case 1:
        return "on";
    default:
        return "off";
    }
}

// Whether a host execution space with `concurrency` workers selects the
// blocked kernel: always when forced on, never when off, and under the
// automatic policy from two workers up, so one worker keeps the whole product.
inline bool host_blocked_gemm_selected(const int concurrency)
{
    switch (host_blocked_gemm_policy_code()) {
    case 1:
        return true;
    case 2:
        return false;
    default:
        return concurrency > 1;
    }
}

// Host row-blocked GEMM for the staged foundation projections.
//
// One work item owns one row block of kBlockedGemmRows rows. Inside a row
// block the output columns are swept in panels of 32, and the 8x32
// accumulator tile stays in registers while the contracted dimension is
// swept, so every weight element is loaded once per row block. The weights
// are read where the caller stores them: nothing is copied and the output is
// never cleared first, because every element is assigned exactly once by the
// row block that owns it. Splitting work over row blocks only therefore gives
// every output element exactly one writer, so the result does not depend on
// the number of workers.
inline constexpr int kBlockedGemmRows = 8;

// One row block of C[rows x n] = A[rows x k] * B[k x n], row-major, overwrite,
// with B stored at leading dimension ldb. Plain weights only: a transposed
// product reads B with stride, which measured an order of magnitude slower
// than BLAS, so the staged launch leaves transposed products to the policy it
// would have selected without this kernel. Defined in host_blocked_gemm.cpp,
// outside the translation unit that must not contract.
void host_blocked_gemm_row_block(
    const float* a, std::size_t lda,
    const float* b, std::size_t ldb,
    float* c, std::size_t ldc,
    int rows, int n, int k);

}
