#pragma once

// MH1 forward composition (M5 Task 4): the native port of the Python walk's
// forward pass (`symmetrix/mh1_pipeline_walk.py:walk_forward`).
//
// The composition is a set of fixed-sequence primitives over the walk's
// carrier (`Mh1PipelineWorkspace`) plus the graph the caller assembled (Python
// graph assembly stays Python). Their order is owned by the evaluator
// (`MaceNonlinearKokkosT::execute_mh1_pipeline_forward`), which is the same
// ownership the MH0 launcher has; sequence v3's two-layer forward order is a
// compile-time contract, not a runtime layer loop:
//
//     e interlude -> layer 0 -> layer 1 -> readout -> energy tail
//
// Three properties are load-bearing, all inherited from the oracle:
//
// - **The radial schedule is layer-split.** Layer 0 and the factored r0 arm
//   run once per `streamed_edge_block_size` (1024 on host) edge block over a
//   block-local receiver CSR, accumulate the block outputs in block order
//   (Ruling 47), and keep the oracle's bitwise association; a whole-graph
//   launch there would be a different association. Layer 1 instead passes the
//   stage's `num_edges` sentinel (`edge_block_size = 0`): one internal block
//   per receiver with one per-channel accumulator, matching upstream
//   `k_Phi1`'s receiver accumulator. The layer-1 `messages`/`densities` are
//   therefore banded at `1e-6*max|ref|`, not bitwise, while layer 0 and the
//   h stage's `up` cross-check stay bitwise. The `messages` accumulator keeps
//   the oracle's mul-ir order and the h stage consumes the ir_mul projection
//   of the *finished* accumulator.
// - **The up cross-check is a contract, validated once per bundle generation.**
//   The interlude launches the h artifact's own emitted `linear_up` symbol; on
//   the first evaluation with each admitted bundle the h stage's internal `up`
//   (from a launch on zeroed messages/density) must equal it bitwise. Later
//   evaluations retain that proof and launch only the real h stage. Divergence
//   refuses, naming the layer (R-M5.5's Ruling-40 check).
// - **Parameters come from the workspace's packet arenas**, assembled from the
//   renderer's projected offsets (M5 Task 3 R2): the node-program pack is the
//   arena concatenation in the declared field order, and the product/readout
//   packs are their own arenas. The whole-module runtime pack is never read
//   (it carries the host-only stage fusion).
//
// Host and SM120-device capable (M7-A Task 7A). The loaded stage artifacts
// execute through `OperatorModule::launch_mh1_stage`, which calls a host
// artifact's C entry on a host build and launches a CUDA artifact's
// `__global__` kernel with the same packet by value on a device build. The
// per-graph and per-layer tables carry execution-space mirrors for the device
// path (`device` fields); the host composition never reads them, so the host
// numerics are unchanged. A HIP build (and any other device backend) has no
// MH1 staged arm and refuses explicitly instead of falling back.

#include "mace_jit_operator_module.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_workspace.hpp"
#include "mh1_stage_timing.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace symmetrix::mh1_pipeline {

// Host-only block size of the oracle's streamed pair execution (the Python
// walk's `STREAMED_EDGE_BLOCK_SIZE_HOST`).
inline constexpr std::size_t mh1_pipeline_forward_block_size = 1024;

// M7-A fix round 1: one 64-bit validation word packs the offending (index,
// value) pair so a device atomic_min can never pair one edge's index with
// another edge's value. The pair is decoded only after the reduction.
KOKKOS_INLINE_FUNCTION std::uint64_t mh1_pipeline_validation_pack(
    const std::size_t index, const std::int32_t value)
{
    return (static_cast<std::uint64_t>(index) << 32)
        | static_cast<std::uint64_t>(static_cast<std::uint32_t>(value));
}

KOKKOS_INLINE_FUNCTION std::size_t mh1_pipeline_validation_index(
    const std::uint64_t packed)
{
    return static_cast<std::size_t>(packed >> 32);
}

KOKKOS_INLINE_FUNCTION std::int32_t mh1_pipeline_validation_value(
    const std::uint64_t packed)
{
    return static_cast<std::int32_t>(
        static_cast<std::uint32_t>(packed & 0xffffffffu));
}

// The empty sentinel of a packed validation minimum (index 0xffffffff, value
// -1), written before the reduction.
inline constexpr std::uint64_t mh1_pipeline_validation_none =
    ~std::uint64_t{0};

// Bitwise equality of two launch-side float buffers: +0 and -0 differ, and
// identical NaN payloads compare equal while different payloads do not. A
// host build uses memcmp on the host pointers; a device build runs a device
// bit-pattern reduction over the same representation. Returns false on an
// extent mismatch.
template <typename Scalar>
bool mh1_pipeline_up_bitwise_equal(
    const Scalar* launch_a, const Scalar* launch_b, std::size_t elements);

// The first element of `types` that is absent from `vocabulary`, as the
// packed (index, type) pair; `mh1_pipeline_validation_none` when every type is
// present. `scratch` is one execution-space word the reduction writes.
// Shared by the forward composition's node validation and the qualification
// seam, so the deterministic lowest-index diagnostic is the production one.
std::uint64_t mh1_pipeline_first_unmapped(
    const std::int32_t* types, std::size_t count,
    const std::int32_t* vocabulary, std::size_t vocabulary_count,
    std::uint64_t* scratch);


template <typename Scalar>
struct Mh1PipelineForwardEmbeddingDeviceT;

// The `e` interlude's program: the node-embedding linear restated as the
// artifact-style instruction table the walk evaluates. The native E3 linear
// coalesces adjacent same-output instructions on host builds (e3nn_kokkos.cpp
// ~:74-101), which reassociates the source sum, so the interlude cannot call
// it and stay bit-identical to the walk; it evaluates this table instead.
template <typename Scalar>
struct Mh1PipelineForwardEmbeddingProgramT {
    std::size_t num_attributes = 0;   // one-hot attribute columns
    std::size_t num_instructions = 0;
    std::size_t output_dimension = 0;
    // Length `num_attributes`: the attribute column of each node type (the
    // model's own index map, the evaluator's `model_indices`).
    const std::int32_t* model_indices = nullptr;
    // `num_instructions` rows of 6: input_offset, output_offset,
    // input_multiplicity, output_multiplicity, width, weight_offset.
    const std::int32_t* instructions = nullptr;
    const Scalar* path_weights = nullptr;
    // The packed path weights (concatenated in instruction order).
    const Scalar* weights = nullptr;
    // Per output slot, in ir_mul order: the mask the interlude multiplies by.
    const Scalar* output_mask = nullptr;
    // Execution-space mirror; null on a host build (M7-A Task 7A).
    const Mh1PipelineForwardEmbeddingDeviceT<Scalar>* device = nullptr;
};

using Mh1PipelineForwardEmbeddingProgram =
    Mh1PipelineForwardEmbeddingProgramT<float>;

// Device mirrors of the model-static and per-graph inputs (M7-A Task 7A). On
// a host build every `device` pointer stays null and the composition reads the
// host fields exactly as before; on a device build the execution-space kernels
// read these mirrors while the host fields remain the assembly-side views (the
// reverse's graph schedules are assembled from them once per evaluation). The
// mirror structs are set by the evaluator's walk plan; a stage artifact can
// therefore never be launched against a pointer the device cannot dereference.
template <typename Scalar>
struct Mh1PipelineForwardGraphDeviceT {
    const std::int32_t* node_types = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* num_neigh = nullptr;
    const std::int32_t* sources = nullptr;
    const std::int32_t* candidate_sources = nullptr;
    const std::int32_t* candidate_num_neigh = nullptr;
    const std::int32_t* candidate_neigh_types = nullptr;
    const double* radius = nullptr;
    const Scalar* harmonics = nullptr;
};

template <typename Scalar>
struct Mh1PipelineForwardSplineDeviceT {
    const Scalar* coefficients = nullptr;
};

template <typename Scalar>
struct Mh1PipelineForwardTableDeviceT {
    const Scalar* spline_coefficients = nullptr;
    const int* global_types = nullptr;
    const Scalar* output_mask = nullptr;
};

template <typename Scalar>
struct Mh1PipelineForwardEmbeddingDeviceT {
    const std::int32_t* model_indices = nullptr;
    const std::int32_t* instructions = nullptr;
    const Scalar* path_weights = nullptr;
    const Scalar* weights = nullptr;
    const Scalar* output_mask = nullptr;
};

using Mh1PipelineForwardGraphDevice = Mh1PipelineForwardGraphDeviceT<float>;
using Mh1PipelineForwardSplineDevice = Mh1PipelineForwardSplineDeviceT<float>;
using Mh1PipelineForwardTableDevice = Mh1PipelineForwardTableDeviceT<float>;
using Mh1PipelineForwardEmbeddingDevice =
    Mh1PipelineForwardEmbeddingDeviceT<float>;

// One layer's radial (`r`) stage tables: the fitted pair-spline table and the
// boundary projection the layer's message stage consumes.
template <typename Scalar>
struct Mh1PipelineForwardSplineT {
    const Scalar* coefficients = nullptr;
    std::uint32_t edge_types = 0;
    std::uint32_t intervals = 0;
    std::uint32_t functions = 0;
    double h = 0.0;
    double x0 = 0.0;
};

template <typename Scalar>
struct Mh1PipelineForwardLayerTablesT {
    Mh1PipelineForwardSplineT<Scalar> spline;
    // The compacted spline species vocabulary (the pair table's own order).
    const int* global_types = nullptr;
    std::size_t global_type_count = 0;
    // The conditioned per-edge mask for the staged l-major message rows,
    // and its element count (the declared message width).
    const Scalar* output_mask = nullptr;
    std::size_t output_mask_dimension = 0;
    // Execution-space mirrors; null on a host build (M7-A Task 7A).
    const Mh1PipelineForwardTableDeviceT<Scalar>* device = nullptr;
    const Mh1PipelineForwardSplineDeviceT<Scalar>* device_spline = nullptr;
    // M4.4 5A: request the explicit factored layer-0 route (layer 0 only).
    // The composition selects it only when the workspace holds a supported
    // prepared state; otherwise it runs the named legacy route and still
    // computes. Layer 1 ignores this flag.
    bool factored_requested = false;
};

using Mh1PipelineForwardSpline = Mh1PipelineForwardSplineT<float>;
using Mh1PipelineForwardLayerTables = Mh1PipelineForwardLayerTablesT<float>;

// The graph view the caller assembled: extents, the global type ids, the
// receiver CSR, the per-edge geometry, and the evaluator's harmonics.
template <typename Scalar>
struct Mh1PipelineForwardGraphT {
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
    const std::int32_t* node_types = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* num_neigh = nullptr;
    const std::int32_t* sources = nullptr;
    const double* radius = nullptr;
    const Scalar* harmonics = nullptr;
    std::size_t harmonics_extent = 0;
    // Execution-space mirror; null on a host build (M7-A Task 7A).
    const Mh1PipelineForwardGraphDeviceT<Scalar>* device = nullptr;
    // Candidate topology retained for in-skin geometry updates. The active
    // arrays above remain the explicit-geometry entry's own; an update runs
    // the positions producer over these candidate rows instead.
    std::size_t candidate_edges = 0;
    const std::int32_t* candidate_sources = nullptr;
    const std::int32_t* candidate_num_neigh = nullptr;
    const std::int32_t* candidate_neigh_types = nullptr;
    // Geometry-update inputs: current positions plus the prepared reference
    // geometry the positions producer reconstructs each edge from.
    const double* positions = nullptr;
    const double* reference_positions = nullptr;
    const double* reference_xyz = nullptr;
    const double* cell = nullptr;
    const double* inverse_cell = nullptr;
    const std::int32_t* pbc = nullptr;
    // True when the evaluator already produced this evaluation's compact
    // stream (the production geometry routes). The composition then binds
    // `workspace.compact` directly; otherwise a qualification call hands its
    // candidate arrays here and the producer compacts them in
    // explicit-geometry mode.
    bool compact_prepared = false;
};

using Mh1PipelineForwardGraph = Mh1PipelineForwardGraphT<float>;

// One forward stage's timer per seam the composition owns, in the evaluator's
// call order.  A layer's two probes are memoized per bundle generation, so on a
// warm evaluation their counts stay zero by design.
struct Mh1PipelineForwardStageTimings {
    StageTimer begin;
    StageTimer e;
    StageTimer h0_up_interlude;
    StageTimer h0_forward_probe;
    StageTimer r0_forward;
    StageTimer h0_forward;
    StageTimer h1_up_interlude;
    StageTimer h1_forward_probe;
    StageTimer r1_forward;
    StageTimer h1_forward;
    StageTimer readout;
    StageTimer energy_tail;
};

// What one forward composition did, in the executor's reporting vocabulary:
// the executed slot names in sequence order (superseded slots excluded), the
// superseded names, and the launch accounting (radial slots launch once per
// streamed block, so their artifact launch count is the block count).
//
// `timings` is filled only while `stage_timing_enabled`; a disabled
// composition records nothing, so every timer stays at count zero and the
// binding reports the absent record as None.
struct Mh1PipelineForwardReport {
    std::vector<std::string> order;
    std::vector<std::string> superseded;
    std::size_t artifact_slots = 0;
    std::size_t interlude_slots = 0;
    std::size_t radial_block_launches = 0;
    // The edge-block size each layer's radial launch passed. Layer 1 uses 0,
    // the stage's "resolve to num_edges" sentinel, so its receiver body runs
    // one block spanning all of the receiver's edges; layer 0 and the
    // factored r0 route keep the streamed 1024-edge blocks.
    std::array<std::size_t, mh1_pipeline_layer_count>
        radial_edge_block_size{};
    std::size_t node_program_launches = 0;
    // The tiled forward's own accounting (Task 3), per layer: the number of
    // `[first, first + rows)` tile launches of the h stage and the sum of
    // their rows. Both are zero in an untiled walk, where the one full-N
    // launch is counted by `node_program_launches`/`legacy_l0_h0_launches`.
    std::array<std::size_t, mh1_pipeline_layer_count> tile_launches{};
    std::array<std::size_t, mh1_pipeline_layer_count> tile_node_rows{};
    std::size_t up_interludes = 0;
    std::size_t up_validation_launches = 0;
    std::size_t linear_parameter_packs = 0;
    std::size_t readout_launches = 0;
    bool stage_timing_enabled = false;
    // M4.4 5A explicit factored layer-0 route: the selected route
    // ("factored" or "legacy"), the named fallback reason when the factored
    // arm was requested but could not run (empty otherwise), and the launch
    // accounting that proves the two routes are never partially mixed.
    std::string l0_route = "legacy";
    std::string l0_fallback_reason;
    std::size_t factored_r0_launches = 0;
    std::size_t factored_h0_launches = 0;
    std::size_t legacy_l0_r0_launches = 0;
    std::size_t legacy_l0_h0_launches = 0;
    std::size_t projection_gemms = 0;
    // The implementation that executed the factored layer-0 Q projection:
    // "host-kokkos" for the qualified Host/FP64 route, "cublas" for the
    // SM120/FP32 device route, and empty when the factored route did not run.
    std::string l0_projection_backend;
    // Task 3: the fixed walk grid the composition ran over. An untiled walk
    // reports "untiled", 0 rows, 0 tiles; a tiled walk reports the grid
    // `begin_mh1_pipeline_walk` froze for this walk.
    std::string tile_mode = "untiled";
    std::size_t tile_rows = 0;
    std::size_t tile_count = 0;
    Mh1PipelineForwardStageTimings timings;
};

// The sequence-v3 forward primitives. Each owns the numerical kernels, the
// typed ABI argument builders, the streamed block loop, and the launch
// accounting of exactly one step; none of them chooses an order. The forward
// cursor (`mh1_pipeline_cursor.hpp`) owns the order — begin -> embedding ->
// layer 0 (pack, up, route, radial, h) -> layer 1 (pack, up, probe, radial,
// h) -> readout -> energy tail -> accounting — and the production entry
// (`MaceNonlinearKokkosT::execute_mh1_pipeline_forward`) executes exactly that
// cursor. The evaluator resolves each stage module from its own admitted
// module array by the compile-time slot position of its (kind, layer,
// direction) identity, which the resolver re-checks before use. The generic
// slot executor (`mh1_pipeline_executor.hpp`) is a qualification harness and
// has no production role.
//
// Host and SM120-device composition: the loaded stage artifacts execute
// through `OperatorModule::launch_mh1_stage` (host C entry or CUDA kernel,
// dispatched by the binding). The backend rule is enforced by the composition
// entry point, `begin_mh1_pipeline_forward`; the step primitives assume that
// precondition rather than re-checking it, because the evaluator only reaches
// them through the entry point.

// Validate the graph, the embedding program, the per-layer tables, and the
// workspace extents; size the forward scratch; and seed the executed-order
// accounting. No stage launches here. `tables` has `mh1_pipeline_layer_count`
// entries.
//
// `stage_timing_enabled` is the evaluator's opt-in flag: it is copied into the
// returned report and gates every stage observation.  A disabled composition
// executes the bodies directly (no fence, clock read, allocation, or output
// change).
//
// Requires (and enforces): a host or CUDA build (HIP refuses); `workspace`
// sized by `ensure_mh1_pipeline_workspace` for these extents; the payload's
// parameter arenas filled (the pack source: task-3 R2); `graph`'s global types
// all present in each layer's `global_types`. Allocations happen only in the
// growth-only forward scratch; repeated calls on a graph no larger than the
// first allocate nothing.
template <typename Scalar>
Mh1PipelineForwardReport begin_mh1_pipeline_forward(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    const Mh1PipelineForwardLayerTablesT<Scalar>* tables,
    bool stage_timing_enabled);

// The `e` interlude: one-hot node attributes through the artifact-style
// embedding program into the payload's layer-0 `node_embeddings`, which IS
// layer 0's node-program `layer_input`.  Times itself into `report.timings.e`.
template <typename Scalar>
void execute_mh1_pipeline_embedding(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    Mh1PipelineForwardReport& report);

// One interaction layer's node-program pack: the seven packet arenas
// concatenated in the renderer's declared field order. Memoized per admitted
// bundle generation (the pack is model-derived, so an artifact swap never
// reruns it); `++linear_parameter_packs` only on the fill.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_pack(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t layer,
    std::uint64_t bundle_generation, Mh1PipelineForwardReport& report);

// One interaction layer's sole-producer `up`: the layer-0 reduced per-element
// table gathered through the graph's species rows, or the layer-1 artifact
// interlude. Also zeroes the layer's density accumulator, which the radial
// stage accumulates into with `+=`. `h<layer>_up_interlude` covers the layer-1
// interlude launch; the layer-0 gather is untimed, exactly as before.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_up(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, std::size_t layer,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& node_program,
    Mh1PipelineForwardReport& report);

// The first-evaluation sentinel non-write h probe of the layer-1 `up`
// ownership contract, memoized per (bundle generation, h-artifact generation).
// A warm workspace returns without a launch; the real h launch still runs
// every evaluation. `h<layer>_forward_probe` covers the probe's launch and
// bitwise non-write check.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_probe(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, std::size_t layer,
    std::uint64_t bundle_generation, std::uint64_t artifact_generation,
    const execution::OperatorModule& node_program,
    Mh1PipelineForwardReport& report);

// The explicit factored layer-0 route decision for one evaluation: record the
// requested/evaluated route on the workspace (the reverse composition's
// authority), consult the layer-0 reverse artifacts' factored entries, and
// prepare the factored tables' compact species rows. Every check runs before
// the first launch; a refusal records the named legacy fallback and leaves the
// whole layer on the legacy route.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_route(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    const execution::OperatorModule* radial_reverse,
    const execution::OperatorModule* node_program_reverse,
    Mh1PipelineForwardReport& report);

// One interaction layer's radial stage: the factored r0 + Q projection arm
// when the recorded route selected it, otherwise the streamed legacy block
// loop over the compact receiver CSR (zeroing `messages` on the edgeless
// path). `r<layer>_forward` covers the loop and the ordered accumulation; the
// factored arm's zero and projection stay inside the same interval.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_radial(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, std::size_t layer,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    Mh1PipelineForwardReport& report);

// One interaction layer's real h launch (factored h0 or the legacy h), on the
// walk's own l-major messages and densities. `h<layer>_forward` covers the
// ir_mul projection and the launch.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_h(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, std::size_t layer,
    const execution::OperatorModule& node_program,
    Mh1PipelineForwardReport& report);

// The model-wide readout: zero both layers' node-state adjoints and the node
// energies, then one launch over both layers' outputs that also seeds the
// reverse chain's adjoints. `readout` owns that zeroing and the launch.
template <typename Scalar>
void execute_mh1_pipeline_readout(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const execution::OperatorModule& readout,
    Mh1PipelineForwardReport& report);

// The energy tail over the seeded node energies: the per-species atomic
// constant and composed shift, then the accumulated readout contribution.
// `energy_tail` owns it; the readout's zero/launch/tail order is unchanged.
template <typename Scalar>
void execute_mh1_pipeline_energy_tail(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    Mh1PipelineForwardReport& report);

// The final accounting check: the fixed sequence launched every advanced slot
// exactly once. Called after the last primitive; refuses otherwise.
void require_mh1_pipeline_forward_accounting(
    const Mh1PipelineForwardReport& report);

} // namespace symmetrix::mh1_pipeline
