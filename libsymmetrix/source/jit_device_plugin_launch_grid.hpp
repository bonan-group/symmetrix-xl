#pragma once

// The R1 factorized plugin's persistent stages and their residency decision.
//
// Every R1 launch hands the generated plugin a persistent block count, and the
// plugin clamps it with `launch_blocks(work, threads_per_block, blocks)`. The
// count is therefore the whole grid, and it is sized here: one resident wave of
// the stage's own kernel, never one shared multiple of the SM count.

#include "residency_launch_grid.hpp"

#include <cstdint>

namespace symmetrix::execution {

// R1 entry points whose launch grid is residency-derived. Each stage owns its
// kernel, its work granularity and its dynamic shared memory, so no two stages
// share one residency answer.
enum class R1LaunchStage {
    forward,
    coordinate_reverse,
    tiled_forward,
    tiled_reverse,
    projected_forward,
    projected_reverse,
    prepared_reverse,
};

// What the grid decision needs to know about a loaded stage. `available` is
// false when the module does not carry the stage's kernel(s) at all.
//
// `owners_per_block` is the stage's work granularity - the records one
// block-iteration retires - and `threads_per_block` is its block size, the
// occupancy query input and the grid-stride amortization divisor. A stage that
// launches two kernels with one block count (the split coordinate reverse)
// reports the smaller granularity and the larger block size; the resident
// value is then the smaller of the two answers.
struct R1LaunchStageGeometry {
    bool available = false;
    std::int32_t owners_per_block = 0;
    std::int32_t threads_per_block = 0;
    // 0 means the driver could not answer; the caller keeps its static grid.
    std::int32_t resident_blocks_per_sm = 0;
};

// One R1 stage's grid and its provenance. `blocks` is always launchable; when
// `selection_source` is "static_fallback" it is the caller's static grid.
inline R0GridPolicyResult resolve_r1_stage_launch_grid(
    const R1LaunchStageGeometry& geometry, const std::int64_t work_items,
    const std::int32_t static_blocks, const std::int32_t compute_units,
    const std::int32_t calibration_override_blocks_per_sm,
    const bool static_policy)
{
    if (!geometry.available || geometry.owners_per_block <= 0
        || geometry.threads_per_block <= 0) {
        R0GridPolicyResult result;
        result.blocks = static_blocks;
        result.selection_source = "static_fallback";
        result.rejection_reason = "stage unavailable";
        return result;
    }
    R0GridPolicyRequest request;
    request.work_items = work_items;
    request.owners_per_block = geometry.owners_per_block;
    request.threads_per_block = geometry.threads_per_block;
    request.resident_blocks_per_sm = geometry.resident_blocks_per_sm;
    request.compute_units = compute_units;
    request.static_blocks = static_blocks;
    request.static_policy = static_policy;
    request.calibration_override_blocks_per_sm =
        calibration_override_blocks_per_sm;
    return resolve_r0_grid_policy(request);
}

} // namespace symmetrix::execution
