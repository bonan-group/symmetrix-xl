#pragma once

// Residency-derived persistent launch grid.
//
// A persistent kernel is launched with a grid smaller than its work, and each
// block grid-strides over an equal share of that work. The machine holds
// `resident_blocks_per_sm * compute_units` blocks at a time, so the launch is
// scheduled in whole rounds and a grid that is not a multiple of that resident
// wave leaves the last round partly empty.
//
// Sizing the grid as a fixed multiple of the SM count cannot avoid that: the
// same source compiles to 63 registers on sm_80 and 128 on sm_120, which halves
// the resident blocks per SM, so one constant is tail-free on one device and
// wave-wasted on the other. This rule sizes the grid from the residency the
// driver reports for the loaded cubin instead.
//
// The two block divisors are deliberately different quantities and must stay so:
//   - `owners_per_block` is the work granularity. The grid clamp divides the
//     work by it, because one block-iteration retires that many owners.
//   - `threads_per_block` is the block size. The occupancy query takes it, and
//     the grid-stride amortization gate divides by it, because amortization is
//     about how many records each *thread* revisits.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace symmetrix::execution {

struct ResidencyGridRequest {
    // Records the launch must retire (edges, owners, nodes - the caller's unit).
    std::int64_t work_items = 0;
    // Work granularity: records retired per block-iteration.
    std::int32_t owners_per_block = 0;
    // Block size: the value the occupancy query and the amortization gate use.
    std::int32_t threads_per_block = 0;
    // Resident blocks per SM for this cubin, from the driver's occupancy query.
    std::int32_t resident_blocks_per_sm = 0;
    std::int32_t compute_units = 0;
    // Each thread should revisit at least this many records so per-block setup
    // is amortized.
    std::int32_t minimum_grid_stride_waves = 8;
    // Ceiling on how many resident waves the launch may spend.
    std::int32_t maximum_waves = 8;
};

struct ResidencyGrid {
    // Blocks to launch. Zero means "derived nothing": the caller keeps its own
    // static grid.
    std::int32_t blocks = 0;
    // Whole resident waves the rule allowed for.
    std::int32_t waves = 0;
    // Rounds the scheduler actually needs for `blocks`.
    std::int32_t rounds = 0;
    // `resident_blocks_per_sm * compute_units`.
    std::int32_t resident_wave_blocks = 0;
    // blocks / (rounds * resident_wave_blocks); 1.0 means no partial round.
    double wave_utilization = 0.0;
    bool residency_derived = false;
    // False when filling the machine costs more than the amortization
    // invariant allows; the caller decides what to do about it.
    bool amortization_satisfied = false;
};

inline std::int64_t residency_ceil_div(
    const std::int64_t numerator, const std::int64_t denominator)
{
    return (numerator+denominator-1)/denominator;
}

// One driver occupancy answer, keyed by the complete launch identity. The
// dynamic-shared-memory component is part of the key because a kernel can be
// launched with different dynamic smem and the driver answers occupancy from
// it: the R0 coordinate-reverse kernel reserves gradient scratch only when
// harmonic gradients are not retained, so one entry per variant is required.
struct ResidencyQuery {
    void* function = nullptr;
    std::int32_t threads_per_block = 0;
    std::uint32_t dynamic_shared_bytes = 0;
};

struct ResidencyCacheEntry {
    ResidencyQuery query;
    // 0 means the driver could not answer; it is cached so a failing query is
    // not repeated on every launch, and it is never a divisor.
    std::int32_t resident_blocks_per_sm = 0;
};

inline bool residency_query_equal(
    const ResidencyQuery& left, const ResidencyQuery& right)
{
    return left.function == right.function
        && left.threads_per_block == right.threads_per_block
        && left.dynamic_shared_bytes == right.dynamic_shared_bytes;
}

inline const ResidencyCacheEntry* find_residency_cache_entry(
    const std::vector<ResidencyCacheEntry>& cache, const ResidencyQuery& query)
{
    for (const auto& entry : cache)
        if (residency_query_equal(entry.query, query))
            return &entry;
    return nullptr;
}

inline void store_residency_cache_entry(
    std::vector<ResidencyCacheEntry>& cache, const ResidencyQuery& query,
    const std::int32_t resident_blocks_per_sm)
{
    for (auto& entry : cache)
        if (residency_query_equal(entry.query, query)) {
            entry.resident_blocks_per_sm = resident_blocks_per_sm;
            return;
        }
    cache.push_back({query, resident_blocks_per_sm});
}


inline ResidencyGrid resolve_residency_grid(const ResidencyGridRequest& request)
{
    ResidencyGrid grid;
    if (request.work_items <= 0)
        return grid;
    if (request.owners_per_block <= 0 || request.threads_per_block <= 0
        || request.resident_blocks_per_sm <= 0 || request.compute_units <= 0
        || request.minimum_grid_stride_waves <= 0
        || request.maximum_waves <= 0)
        return grid;

    const std::int64_t wave =
        static_cast<std::int64_t>(request.resident_blocks_per_sm)
        *static_cast<std::int64_t>(request.compute_units);
    const std::int64_t required = residency_ceil_div(
        request.work_items, request.owners_per_block);
    // The largest whole number of resident waves that still leaves every thread
    // `minimum_grid_stride_waves` records, held to `maximum_waves`. Every
    // multiple of the resident wave is tail-free, so this spends the
    // amortization margin on parallelism rather than on a partial round.
    const std::int64_t amortization_cap = request.work_items
        /(static_cast<std::int64_t>(request.minimum_grid_stride_waves)
          *static_cast<std::int64_t>(request.threads_per_block));
    const std::int64_t waves = std::clamp<std::int64_t>(
        amortization_cap/wave, 1, request.maximum_waves);

    const std::int64_t blocks = std::min(required, waves*wave);
    const std::int64_t rounds = residency_ceil_div(blocks, wave);

    grid.blocks = static_cast<std::int32_t>(blocks);
    grid.waves = static_cast<std::int32_t>(waves);
    grid.rounds = static_cast<std::int32_t>(rounds);
    grid.resident_wave_blocks = static_cast<std::int32_t>(wave);
    grid.wave_utilization =
        static_cast<double>(blocks)/static_cast<double>(rounds*wave);
    grid.residency_derived = true;
    grid.amortization_satisfied =
        blocks*static_cast<std::int64_t>(request.threads_per_block)
            *static_cast<std::int64_t>(request.minimum_grid_stride_waves)
        <= request.work_items;
    return grid;
}

// Provenance-aware wrapper around the residency rule. The caller supplies the
// profile's static grid and any admitted calibration override; this decides
// which one wins and reports why, so the launch site and its diagnostic share
// one decision.
struct R0GridPolicyRequest {
    std::int64_t work_items = 0;
    std::int32_t owners_per_block = 0;
    std::int32_t threads_per_block = 0;
    std::int32_t resident_blocks_per_sm = 0;
    std::int32_t compute_units = 0;
    std::int32_t static_blocks = 0;
    bool static_policy = false;
    // 0 means no admitted calibration override.
    std::int32_t calibration_override_blocks_per_sm = 0;
    std::int32_t minimum_grid_stride_waves = 8;
    std::int32_t maximum_waves = 8;
};

struct R0GridPolicyResult {
    std::int32_t blocks = 0;
    std::int32_t resident_blocks_per_sm = 0;
    std::int32_t resident_wave_blocks = 0;
    std::int32_t waves = 0;
    double wave_utilization = 0.0;
    const char* selection_source = "static_fallback";
    const char* rejection_reason = "";
};

inline R0GridPolicyResult resolve_r0_grid_policy(
    const R0GridPolicyRequest& request)
{
    R0GridPolicyResult result;
    result.blocks = request.static_blocks;
    if (request.static_policy) {
        result.selection_source = "static";
        if (request.calibration_override_blocks_per_sm > 0)
            result.rejection_reason =
                "static policy ignores calibration override";
        return result;
    }
    if (request.calibration_override_blocks_per_sm > 0) {
        const std::int64_t requested =
            static_cast<std::int64_t>(
                request.calibration_override_blocks_per_sm)
            *static_cast<std::int64_t>(request.compute_units);
        const std::int64_t required = request.owners_per_block > 0
            ? residency_ceil_div(request.work_items, request.owners_per_block)
            : requested;
        const std::int64_t blocks = std::min(requested, required);
        result.blocks = static_cast<std::int32_t>(std::min<std::int64_t>(
            blocks, std::numeric_limits<std::int32_t>::max()));
        result.resident_blocks_per_sm = request.resident_blocks_per_sm;
        result.selection_source = "calibrated";
        return result;
    }
    if (request.resident_blocks_per_sm <= 0) {
        result.selection_source = "static_fallback";
        result.rejection_reason = "driver occupancy query unavailable";
        return result;
    }
    ResidencyGridRequest grid_request;
    grid_request.work_items = request.work_items;
    grid_request.owners_per_block = request.owners_per_block;
    grid_request.threads_per_block = request.threads_per_block;
    grid_request.resident_blocks_per_sm = request.resident_blocks_per_sm;
    grid_request.compute_units = request.compute_units;
    grid_request.minimum_grid_stride_waves = request.minimum_grid_stride_waves;
    grid_request.maximum_waves = request.maximum_waves;
    const auto grid = resolve_residency_grid(grid_request);
    if (!grid.residency_derived) {
        result.selection_source = "static_fallback";
        result.rejection_reason = "residency rule declined the launch";
        return result;
    }
    result.blocks = grid.blocks;
    result.resident_blocks_per_sm = request.resident_blocks_per_sm;
    result.resident_wave_blocks = grid.resident_wave_blocks;
    result.waves = grid.waves;
    result.wave_utilization = grid.wave_utilization;
    result.selection_source = "occupancy_derived";
    return result;
}

} // namespace symmetrix::execution
