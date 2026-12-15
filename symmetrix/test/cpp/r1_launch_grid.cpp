// Behavioural contract for the R1 factorized stages' residency-derived grid.
//
// The R1 generated plugin launches every factorized kernel with a persistent
// block count the host supplies, and the grid has to be one whole resident
// wave: `blocks = min(ceil(work / owners_per_block), resident_blocks_per_sm *
// compute_units)`. `owners_per_block` is the stage's work granularity and
// `threads_per_block` is the block size the occupancy query and the
// amortization gate use; they are different quantities.
//
// Every case below is a launch geometry of one of the R1 stage kernels (a
// grid-strided forward kernel at 128 threads, the fused reverse at 64 threads
// over one source per block-iteration, the projected kernels at 128 threads
// over one node per block-iteration). A regression in either the rule or the
// per-stage granularity shows up as a wrong grid here.
//
// This program is compiled and run by symmetrix/test/test_r1_launch_grid.py.

#include "jit_device_plugin_launch_grid.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using symmetrix::execution::R0GridPolicyResult;
using symmetrix::execution::R1LaunchStageGeometry;
using symmetrix::execution::resolve_r1_stage_launch_grid;

int failures = 0;

void expect_equal(
    const char* case_name, const char* field,
    const long long actual, const long long expected)
{
    if (actual != expected) {
        std::fprintf(
            stderr, "FAIL %s: %s = %lld, expected %lld\n",
            case_name, field, actual, expected);
        ++failures;
    }
}

void expect_text(
    const char* case_name, const char* field,
    const char* actual, const char* expected)
{
    if (std::string(actual) != expected) {
        std::fprintf(
            stderr, "FAIL %s: %s = '%s', expected '%s'\n",
            case_name, field, actual, expected);
        ++failures;
    }
}

void expect_near(
    const char* case_name, const char* field,
    const double actual, const double expected)
{
    if (actual < expected-1e-9 || actual > expected+1e-9) {
        std::fprintf(
            stderr, "FAIL %s: %s = %.6f, expected %.6f\n",
            case_name, field, actual, expected);
        ++failures;
    }
}

void print_case(const char* case_name, const R0GridPolicyResult& grid)
{
    std::printf(
        "case=%s blocks=%d resident_blocks_per_sm=%d resident_wave_blocks=%d "
        "waves=%d utilization=%.6f selection_source=%s\n",
        case_name, grid.blocks, grid.resident_blocks_per_sm,
        grid.resident_wave_blocks, grid.waves, grid.wave_utilization,
        grid.selection_source);
}

// The whole-module forward kernel grids over `num_nodes * channels` owners
// with one owner per thread, so one block-iteration retires
// `threads_per_block` owners.
R1LaunchStageGeometry forward_stage(
    const std::int32_t resident, const std::int32_t compute_units)
{
    static_cast<void>(compute_units);
    return R1LaunchStageGeometry{true, 128, 128, resident};
}

// The fused coordinate reverse grids over sources with one source retired per
// block-iteration regardless of the 64-thread block.
R1LaunchStageGeometry fused_reverse_stage(const std::int32_t resident)
{
    return R1LaunchStageGeometry{true, 1, 64, resident};
}

// The projected kernels grid over nodes with one node per thread.
R1LaunchStageGeometry projected_stage(const std::int32_t resident)
{
    return R1LaunchStageGeometry{true, 128, 128, resident};
}

} // namespace

int main()
{
    // 5,000 atoms, 128 channels: 640,000 owners, so the forward launch needs
    // 5,000 blocks - far more than one resident wave.
    const std::int64_t forward_5k_owners = 640000;
    const std::int32_t default_blocks = 4;
    const std::int32_t static_5090 = default_blocks*170;

    const auto forward_5090 = resolve_r1_stage_launch_grid(
        forward_stage(2, 170), forward_5k_owners, static_5090, 170, 0, false);
    print_case("forward_5090", forward_5090);
    expect_text(
        "forward_5090", "selection_source",
        forward_5090.selection_source, "occupancy_derived");
    expect_equal("forward_5090", "blocks", forward_5090.blocks, 340);
    expect_equal(
        "forward_5090", "resident_wave_blocks",
        forward_5090.resident_wave_blocks, 340);
    expect_equal("forward_5090", "waves", forward_5090.waves, 1);
    expect_near(
        "forward_5090", "utilization", forward_5090.wave_utilization, 1.0);

    // The same cubin on an A100 (108 SMs) allows four resident blocks per SM:
    // wave = 432, again exactly one whole wave.
    const auto forward_a100 = resolve_r1_stage_launch_grid(
        forward_stage(4, 108), forward_5k_owners, default_blocks*108, 108, 0,
        false);
    print_case("forward_a100", forward_a100);
    expect_equal("forward_a100", "blocks", forward_a100.blocks, 432);
    expect_near(
        "forward_a100", "utilization", forward_a100.wave_utilization, 1.0);

    // The fused reverse at 40,000 sources: one source per block-iteration, so
    // the work bound is the source count and the wave caps it.
    const auto reverse_40k = resolve_r1_stage_launch_grid(
        fused_reverse_stage(8), 40000, static_5090, 170, 0, false);
    print_case("reverse_40k", reverse_40k);
    expect_equal("reverse_40k", "blocks", reverse_40k.blocks, 1360);
    expect_near(
        "reverse_40k", "utilization", reverse_40k.wave_utilization, 1.0);

    // Work smaller than one wave: the grid is work-bound, not wave-bound, and
    // still whole (one round).
    const auto projected_5k = resolve_r1_stage_launch_grid(
        projected_stage(6), 5000, static_5090, 170, 0, false);
    print_case("projected_5k", projected_5k);
    expect_equal("projected_5k", "blocks", projected_5k.blocks, 40);
    expect_equal("projected_5k", "waves", projected_5k.waves, 1);

    // A stage whose kernels the module does not carry keeps the static grid.
    const auto unavailable = resolve_r1_stage_launch_grid(
        R1LaunchStageGeometry{}, forward_5k_owners, static_5090, 170, 0, false);
    print_case("unavailable_stage", unavailable);
    expect_text(
        "unavailable_stage", "selection_source",
        unavailable.selection_source, "static_fallback");
    expect_equal(
        "unavailable_stage", "blocks", unavailable.blocks, static_5090);

    // A failed occupancy query (the driver answered 0) keeps the static grid
    // instead of dividing by zero.
    const auto no_query = resolve_r1_stage_launch_grid(
        forward_stage(0, 170), forward_5k_owners, static_5090, 170, 0, false);
    print_case("failed_query", no_query);
    expect_text(
        "failed_query", "selection_source",
        no_query.selection_source, "static_fallback");
    expect_equal("failed_query", "blocks", no_query.blocks, static_5090);
    expect_equal(
        "failed_query", "resident_blocks_per_sm",
        no_query.resident_blocks_per_sm, 0);

    // The static policy keeps the profile grid and never derives one.
    const auto static_policy = resolve_r1_stage_launch_grid(
        forward_stage(2, 170), forward_5k_owners, static_5090, 170, 0, true);
    print_case("static_policy", static_policy);
    expect_text(
        "static_policy", "selection_source",
        static_policy.selection_source, "static");
    expect_equal("static_policy", "blocks", static_policy.blocks, static_5090);

    // An admitted calibration override wins over the derived grid.
    const auto calibrated = resolve_r1_stage_launch_grid(
        forward_stage(2, 170), forward_5k_owners, static_5090, 170, 8, false);
    print_case("calibrated", calibrated);
    expect_text(
        "calibrated", "selection_source",
        calibrated.selection_source, "calibrated");
    expect_equal("calibrated", "blocks", calibrated.blocks, 1360);

    if (failures != 0) {
        std::fprintf(stderr, "%d residency grid check(s) failed\n", failures);
        return 1;
    }
    std::printf("all R1 launch grid checks passed\n");
    return 0;
}
