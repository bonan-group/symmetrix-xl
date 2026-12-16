// The blocked host GEMM kernel, in a translation unit of its own.
//
// The staged foundation driver is compiled without contraction because its
// compositions must reproduce the source block-loop arithmetic exactly. This
// kernel stands in for BLAS calls, whose own kernels contract their products,
// so it is compiled with contraction allowed; the options are set next to the
// strict list in libsymmetrix/CMakeLists.txt. It contracts but never
// reassociates: every output element is one sequential sum over the contracted
// dimension, assigned once by the row block that owns it, so the result does
// not depend on the worker count.

#include "host_blocked_gemm.hpp"

namespace symmetrix {

namespace {

constexpr int kPanelColumns = 32;

// One full 8x32 accumulator tile of C = A * B; `a` points at the first row of
// the row block and `b` at the first column of the panel.
void blocked_gemm_full_panel(
    const float* a, const std::size_t lda,
    const float* b, const std::size_t ldb,
    float* c, const std::size_t ldc, const int k)
{
    float acc[kBlockedGemmRows][kPanelColumns];
    for (int row=0; row<kBlockedGemmRows; ++row)
        for (int column=0; column<kPanelColumns; ++column)
            acc[row][column] = 0.0f;
    for (int inner=0; inner<k; ++inner) {
        const float* weights = b+static_cast<std::size_t>(inner)*ldb;
        for (int row=0; row<kBlockedGemmRows; ++row) {
            const float value = a[static_cast<std::size_t>(row)*lda
                +static_cast<std::size_t>(inner)];
#if defined(_OPENMP)
#pragma omp simd
#endif
            for (int column=0; column<kPanelColumns; ++column)
                acc[row][column] += value*weights[column];
        }
    }
    for (int row=0; row<kBlockedGemmRows; ++row)
        for (int column=0; column<kPanelColumns; ++column)
            c[static_cast<std::size_t>(row)*ldc
                +static_cast<std::size_t>(column)] = acc[row][column];
}

// One remainder block: fewer than kBlockedGemmRows rows or fewer than
// kPanelColumns columns. The per-element accumulation order is identical to
// the full tile, so a remainder block produces the value the full tile would
// produce for that element.
void blocked_gemm_edge_panel(
    const float* a, const std::size_t lda,
    const float* b, const std::size_t ldb,
    float* c, const std::size_t ldc,
    const int k, const int rows, const int columns)
{
    float acc[kBlockedGemmRows][kPanelColumns];
    for (int row=0; row<rows; ++row)
        for (int column=0; column<columns; ++column)
            acc[row][column] = 0.0f;
    for (int inner=0; inner<k; ++inner) {
        const float* weights = b+static_cast<std::size_t>(inner)*ldb;
        for (int row=0; row<rows; ++row) {
            const float value = a[static_cast<std::size_t>(row)*lda
                +static_cast<std::size_t>(inner)];
#if defined(_OPENMP)
#pragma omp simd
#endif
            for (int column=0; column<columns; ++column)
                acc[row][column] += value*weights[column];
        }
    }
    for (int row=0; row<rows; ++row)
        for (int column=0; column<columns; ++column)
            c[static_cast<std::size_t>(row)*ldc
                +static_cast<std::size_t>(column)] = acc[row][column];
}

}

void host_blocked_gemm_row_block(
    const float* a, const std::size_t lda,
    const float* b, const std::size_t ldb,
    float* c, const std::size_t ldc,
    const int rows, const int n, const int k)
{
    for (int column_begin=0; column_begin<n; column_begin+=kPanelColumns) {
        const int columns = n-column_begin < kPanelColumns
            ? n-column_begin : kPanelColumns;
        const float* panel_b = b+static_cast<std::size_t>(column_begin);
        float* panel_c = c+static_cast<std::size_t>(column_begin);
        if (rows == kBlockedGemmRows && columns == kPanelColumns) {
            blocked_gemm_full_panel(a, lda, panel_b, ldb, panel_c, ldc, k);
        } else {
            blocked_gemm_edge_panel(
                a, lda, panel_b, ldb, panel_c, ldc, k, rows, columns);
        }
    }
}

}
