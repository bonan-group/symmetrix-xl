#pragma once

// C++ port of the R1 stages of symmetrix.foundation_pipeline_r1_codegen
// (M1 Task 8): r1_forward / r1_reverse device kernels for every registry
// variant (baseline, packed_edge, sparse_hoist, sparse_hoist_v4,
// upstream_full, upstream_v03), the baseline host bodies, and the EB-tiled
// host variant. The Python renderer stays the production path and the
// numerical oracle until the Task 10 cutover.

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <utility>

namespace symmetrix::render {

// Returns {channels, r1_path_count} for the model's R1 radial stage.
std::pair<std::size_t, std::size_t> r1_radial_dimensions(
    const nlohmann::json& model);

// CUDA FP32 row schedules select ownership at JIT time. Other stage
// variants, targets and precisions retain their own staging rules.
enum class R1RowSchedule { generic, block, warp };
enum class R1ReverseSchedule { standard, avoid_fp32_atomics, prefetch_bp8 };

// Python: render_r1_stage_kernels(model_data, stage=..., edge_tile=...,
// reverse_variant=..., forward_variant=...) — one stage body with the
// shared namespace prelude. Serves the sm_120 device target. The edge
// tile is the caller's effective value (the registry seam passes the
// effective_launch_topology result, where packed_edge/upstream_v03 force
// 128); the v03 emitter bakes 128 internally and ignores it, exactly as
// the Python entry does.
std::string render_r1_stage_source(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, long long edge_tile, R1RowSchedule schedule,
    int staging_tile = 0, int unroll = 0,
    R1ReverseSchedule reverse_schedule = R1ReverseSchedule::standard,
    bool specialized_radial = false);

// The deterministic r1_reverse device body (task 3 of the staged device
// determinism plan): the packed_edge arithmetic with whole-module's
// source-row ownership, one block per source row over the evaluator's
// index (the kernel takes the two index pointers after the packet), one
// plain write per h1_adj element. The host target keeps serving the host
// body above.
std::string render_r1_reverse_deterministic_device(
    const nlohmann::json& model, long long edge_tile);

// Python: render_foundation_pipeline_r1_forward_host /
// render_foundation_pipeline_r1_reverse_host (baseline),
// ..._forward_eb_host / ..._reverse_eb_host (eb_tiled), and the host-only
// deterministic r1_reverse (source-row CSR, no lock or atomic). Host OpenMP
// bodies behind the uniform launch entry.
std::string render_r1_forward_host(const nlohmann::json& model);
std::string render_r1_reverse_host(const nlohmann::json& model);
std::string render_r1_forward_eb_host(const nlohmann::json& model);
std::string render_r1_reverse_eb_host(const nlohmann::json& model);
std::string render_r1_reverse_deterministic_host(const nlohmann::json& model);

} // namespace symmetrix::render
