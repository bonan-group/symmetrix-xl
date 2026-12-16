// Behavioural contract for the residency-derived persistent grid.
//
// The rule exists because a grid sized as a fixed multiple of the SM count is
// tail-free on one device and 25% wave-wasted on another: `symmetrix_r0_coordinate_reverse_v1`
// launched 6 blocks per SM over 2 resident slots on an RTX 5090 (exactly 3
// rounds, utilisation 1.00) and over 4 resident slots on an A100 (1.5 rounds,
// utilisation 0.75). Every case below is a real launch geometry from that
// measurement, so a regression in the rule shows up as a wrong grid here.
//
// This program is compiled and run by symmetrix/test/test_residency_launch_grid.py.

#include "residency_launch_grid.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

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

void expect_true(const char* case_name, const char* field, const bool actual)
{
    if (!actual) {
        std::fprintf(stderr, "FAIL %s: %s is false\n", case_name, field);
        ++failures;
    }
}

void expect_false(const char* case_name, const char* field, const bool actual)
{
    if (actual) {
        std::fprintf(stderr, "FAIL %s: %s is true\n", case_name, field);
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

void print_case(const char* case_name, const symmetrix::execution::ResidencyGrid& grid)
{
    std::printf(
        "case=%s blocks=%d waves=%d rounds=%d resident_wave_blocks=%d "
        "utilization=%.6f residency_derived=%d amortization_satisfied=%d\n",
        case_name, grid.blocks, grid.waves, grid.rounds,
        grid.resident_wave_blocks, grid.wave_utilization,
        grid.residency_derived ? 1 : 0,
        grid.amortization_satisfied ? 1 : 0);
}

} // namespace

int main()
{
    using symmetrix::execution::ResidencyGrid;
    using symmetrix::execution::ResidencyGridRequest;
    using symmetrix::execution::resolve_residency_grid;

    // 40,000 atoms: ~1.044e6 edges, 16 owners per block, 256 threads per
    // block. `owners_per_block` is the work granularity; `threads_per_block`
    // is the block size the occupancy query and the amortization gate use.
    const ResidencyGridRequest r0_40k{
        .work_items = 1044000,
        .owners_per_block = 16,
        .threads_per_block = 256,
        .resident_blocks_per_sm = 4,
        .compute_units = 108,
        .minimum_grid_stride_waves = 8,
        .maximum_waves = 8,
    };
    const auto a100_40k = resolve_residency_grid(r0_40k);
    print_case("a100_40k", a100_40k);
    // wave = 4 * 108 = 432; the amortization cap is floor(1044000 / (8*256)) = 509
    // blocks, so exactly one whole wave fits and the grid is tail-free.
    expect_equal("a100_40k", "resident_wave_blocks", a100_40k.resident_wave_blocks, 432);
    expect_equal("a100_40k", "blocks", a100_40k.blocks, 432);
    expect_equal("a100_40k", "waves", a100_40k.waves, 1);
    expect_equal("a100_40k", "rounds", a100_40k.rounds, 1);
    expect_near("a100_40k", "wave_utilization", a100_40k.wave_utilization, 1.0);
    expect_true("a100_40k", "residency_derived", a100_40k.residency_derived);
    expect_true("a100_40k", "amortization_satisfied", a100_40k.amortization_satisfied);

    // The same request on the device whose cubin allows 2 resident blocks per
    // SM: wave = 2 * 170 = 340, again exactly one whole wave.
    auto request_5090_40k = r0_40k;
    request_5090_40k.resident_blocks_per_sm = 2;
    request_5090_40k.compute_units = 170;
    const auto rtx_40k = resolve_residency_grid(request_5090_40k);
    print_case("rtx5090_40k", rtx_40k);
    expect_equal("rtx5090_40k", "resident_wave_blocks", rtx_40k.resident_wave_blocks, 340);
    expect_equal("rtx5090_40k", "blocks", rtx_40k.blocks, 340);
    expect_equal("rtx5090_40k", "waves", rtx_40k.waves, 1);
    expect_equal("rtx5090_40k", "rounds", rtx_40k.rounds, 1);
    expect_near("rtx5090_40k", "wave_utilization", rtx_40k.wave_utilization, 1.0);
    expect_true("rtx5090_40k", "amortization_satisfied", rtx_40k.amortization_satisfied);

    // 5,000 atoms on the A100: the amortization cap is 63 blocks, far below one
    // 432-block wave. No grid is both tail-free and amortization-compliant, so
    // the rule still fills the machine with one whole wave and reports that the
    // amortization invariant is not met - the caller decides what to do.
    auto request_5k = r0_40k;
    request_5k.work_items = 130700;
    const auto a100_5k = resolve_residency_grid(request_5k);
    print_case("a100_5k", a100_5k);
    expect_equal("a100_5k", "blocks", a100_5k.blocks, 432);
    expect_equal("a100_5k", "waves", a100_5k.waves, 1);
    expect_equal("a100_5k", "rounds", a100_5k.rounds, 1);
    expect_near("a100_5k", "wave_utilization", a100_5k.wave_utilization, 1.0);
    expect_false("a100_5k", "amortization_satisfied", a100_5k.amortization_satisfied);

    // Work smaller than one wave: the grid must not exceed what the work needs.
    auto request_tiny = r0_40k;
    request_tiny.work_items = 1000;
    const auto tiny = resolve_residency_grid(request_tiny);
    print_case("tiny", tiny);
    expect_equal("tiny", "blocks", tiny.blocks, 63);
    expect_equal("tiny", "rounds", tiny.rounds, 1);
    expect_near("tiny", "wave_utilization", tiny.wave_utilization, 63.0/432.0);

    // An unavailable residency query must not silently divide by zero: the
    // resolver reports that it derived nothing and the caller keeps its static
    // grid.
    auto request_no_residency = r0_40k;
    request_no_residency.resident_blocks_per_sm = 0;
    const auto no_residency = resolve_residency_grid(request_no_residency);
    print_case("no_residency", no_residency);
    expect_false("no_residency", "residency_derived", no_residency.residency_derived);
    expect_equal("no_residency", "blocks", no_residency.blocks, 0);

    // The policy is the largest whole number of resident waves that still
    // leaves every thread `minimum_grid_stride_waves` records, capped by
    // `maximum_waves`. With 8,000,000 records the amortization cap is
    // floor(8000000 / (8*256)) = 3906 blocks and one wave is 340, so the rule
    // admits 11 waves and the ceiling holds it to 8: 2720 blocks, still a
    // whole multiple of the resident wave and therefore tail-free.
    auto request_many_waves = r0_40k;
    request_many_waves.work_items = 8000000;
    request_many_waves.resident_blocks_per_sm = 2;
    request_many_waves.compute_units = 170;
    const auto many_waves = resolve_residency_grid(request_many_waves);
    print_case("largest_admissible_multiple", many_waves);
    expect_equal("largest_admissible_multiple", "resident_wave_blocks", many_waves.resident_wave_blocks, 340);
    expect_equal("largest_admissible_multiple", "blocks", many_waves.blocks, 2720);
    expect_equal("largest_admissible_multiple", "waves", many_waves.waves, 8);
    expect_equal("largest_admissible_multiple", "rounds", many_waves.rounds, 8);
    expect_near("largest_admissible_multiple", "wave_utilization", many_waves.wave_utilization, 1.0);
    expect_true("largest_admissible_multiple", "amortization_satisfied", many_waves.amortization_satisfied);

    // No work at all.
    auto request_empty = r0_40k;
    request_empty.work_items = 0;
    const auto empty = resolve_residency_grid(request_empty);
    print_case("empty", empty);
    expect_equal("empty", "blocks", empty.blocks, 0);

    // The invariant the whole change exists for: whenever the work covers at
    // least one wave, the launched grid is a whole multiple of the resident
    // wave, so no partial round is ever scheduled.
    int partial_round_cases = 0;
    for (int resident = 1; resident <= 8; ++resident) {
        for (int compute_units : {64, 108, 132, 170}) {
            for (long long work_items : {200000LL, 1044000LL, 8000000LL}) {
                auto request = r0_40k;
                request.resident_blocks_per_sm = resident;
                request.compute_units = compute_units;
                request.work_items = work_items;
                const auto grid = resolve_residency_grid(request);
                const long long wave =
                    static_cast<long long>(resident)*compute_units;
                const long long required =
                    (work_items+request.owners_per_block-1)
                    /request.owners_per_block;
                if (required < wave)
                    continue;
                if (grid.blocks % wave != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL partial round: resident=%d compute_units=%d "
                        "work_items=%lld blocks=%d wave=%lld\n",
                        resident, compute_units, work_items, grid.blocks, wave);
                    ++failures;
                    ++partial_round_cases;
                }
            }
        }
    }
    expect_equal("sweep", "partial_round_cases", partial_round_cases, 0);

    // The residency cache is keyed by the complete launch identity. The same
    // coordinate-reverse kernel has two residencies because harmonic-gradient
    // retention changes its dynamic shared memory, so a lookup keyed on the
    // function alone would answer one of them with the other's value.
    {
        using symmetrix::execution::ResidencyCacheEntry;
        using symmetrix::execution::ResidencyQuery;
        using symmetrix::execution::find_residency_cache_entry;
        using symmetrix::execution::store_residency_cache_entry;
        std::vector<ResidencyCacheEntry> cache;
        auto* function = reinterpret_cast<void*>(std::uintptr_t{0x1});
        const ResidencyQuery with_scratch{function, 256, 3072};
        const ResidencyQuery without_scratch{function, 256, 0};
        store_residency_cache_entry(cache, with_scratch, 2);
        store_residency_cache_entry(cache, without_scratch, 4);
        const auto* hit_with = find_residency_cache_entry(cache, with_scratch);
        const auto* hit_without =
            find_residency_cache_entry(cache, without_scratch);
        expect_true("cache", "with_scratch_hit", hit_with != nullptr);
        expect_true("cache", "without_scratch_hit", hit_without != nullptr);
        expect_equal("cache", "with_scratch_resident",
            hit_with == nullptr ? -1 : hit_with->resident_blocks_per_sm, 2);
        expect_equal("cache", "without_scratch_resident",
            hit_without == nullptr ? -1 : hit_without->resident_blocks_per_sm,
            4);

        // A different block size is a different occupancy answer.
        const ResidencyQuery other_threads{function, 128, 0};
        expect_true("cache", "other_threads_miss",
            find_residency_cache_entry(cache, other_threads) == nullptr);

        // A failed query is remembered as unavailable and never becomes a
        // divisor; a second lookup must not resurrect it as a residency.
        const ResidencyQuery failed{
            reinterpret_cast<void*>(std::uintptr_t{0x2}), 256, 0};
        store_residency_cache_entry(cache, failed, 0);
        const auto* failed_hit = find_residency_cache_entry(cache, failed);
        expect_true("cache", "failed_hit", failed_hit != nullptr);
        expect_equal("cache", "failed_resident",
            failed_hit == nullptr ? -1 : failed_hit->resident_blocks_per_sm,
            0);
    }

    // The policy layer decides provenance and fallback, which the residency
    // rule itself does not: static policy and an admitted calibration override
    // must keep their old grids, a failed query must keep the static grid.
    {
        using symmetrix::execution::R0GridPolicyRequest;
        using symmetrix::execution::resolve_r0_grid_policy;
        const auto request = [] {
            R0GridPolicyRequest value;
            value.work_items = 1044000;
            value.owners_per_block = 16;
            value.threads_per_block = 256;
            value.resident_blocks_per_sm = 2;
            value.compute_units = 170;
            value.static_blocks = 1020;
            return value;
        }();

        const auto derived = resolve_r0_grid_policy(request);
        expect_equal("policy", "derived_blocks", derived.blocks, 340);
        expect_equal("policy", "derived_wave", derived.resident_wave_blocks, 340);
        expect_equal("policy", "derived_blocks_multiple_of_wave",
            derived.blocks % derived.resident_wave_blocks, 0);
        expect_true("policy", "derived_source",
            std::string(derived.selection_source) == "occupancy_derived");

        auto static_request = request;
        static_request.static_policy = true;
        static_request.calibration_override_blocks_per_sm = 4;
        const auto statically = resolve_r0_grid_policy(static_request);
        expect_equal("policy", "static_blocks", statically.blocks, 1020);
        expect_true("policy", "static_source",
            std::string(statically.selection_source) == "static");
        expect_true("policy", "static_notes_override",
            std::string(statically.rejection_reason).find("override")
            != std::string::npos);

        auto calibrated_request = request;
        calibrated_request.calibration_override_blocks_per_sm = 4;
        const auto calibrated = resolve_r0_grid_policy(calibrated_request);
        expect_equal("policy", "calibrated_blocks", calibrated.blocks, 680);
        expect_true("policy", "calibrated_source",
            std::string(calibrated.selection_source) == "calibrated");

        auto failed_request = request;
        failed_request.resident_blocks_per_sm = 0;
        const auto failed = resolve_r0_grid_policy(failed_request);
        expect_equal("policy", "failed_blocks", failed.blocks, 1020);
        expect_true("policy", "failed_source",
            std::string(failed.selection_source) == "static_fallback");
        expect_true("policy", "failed_reason",
            std::string(failed.rejection_reason).size() > 0);

        auto small_request = request;
        small_request.work_items = 3000;
        const auto small = resolve_r0_grid_policy(small_request);
        expect_equal("policy", "small_blocks", small.blocks, 188);
        expect_true("policy", "small_source",
            std::string(small.selection_source) == "occupancy_derived");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all residency grid checks passed\n");
    return 0;
}
