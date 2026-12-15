#pragma once

// Comparison-only value guards for translation units compiled with fast-math.
//
// libsymmetrix's host C++ is built with -ffast-math, i.e.
// -ffinite-math-only: the compiler may assume that no NaN or infinity ever
// reaches the code and folds `std::isfinite(x)` to true and `std::isnan(x)`
// to false. Every such probe is dead code, silently and at every optimisation
// level; M4 Task 11b stored a NaN bound through a "passing" isfinite check and
// disabled the R68 radial gate on CUDA.
//
// These helpers keep validation alive by comparing against finite constants
// instead. NaN fails every ordered comparison, and a magnitude at or beyond
// half of the representable maximum would overflow in the products the
// validation protects (`x*x`, `h*h*h`, `weight*value`), so both are rejected.
// Empirically (GCC 15, -O2/-O3 -ffast-math) these predicates are preserved for
// NaN, +-inf and normal values; `std::isfinite`, `std::isnan`, `x == x` and
// `std::abs(x) <= max` are folded away. A *single* negated comparison such as
// `!(x > 0)` or `x <= 0` is folded too and accepts NaN, so the guard must
// negate the whole conjunction (`if (!finite(x)) throw`), never an
// individual comparison.
//
// Use this for validating inputs and derived values, never to probe a
// sentinel: value paths must carry structural bounds (node counts, table
// extents), because a NaN sentinel cannot be observed at all in a fast-math
// translation unit. See docs/openmp_simd_coding_standard.md,
// "Fast-math validation guards".

#include <limits>

namespace symmetrix_guard {

// Largest magnitude the following arithmetic can consume without overflowing:
// |x| >= max/2 overflows in products such as x*x.
template <class Real>
constexpr Real magnitude_bound()
{
    return std::numeric_limits<Real>::max()/Real(2);
}

template <class Real>
inline bool finite(const Real value)
{
    const Real bound = magnitude_bound<Real>();
    return value < bound && value > -bound;
}

template <class Real>
inline bool positive(const Real value)
{
    return value > Real(0) && finite(value);
}

}  // namespace symmetrix_guard
