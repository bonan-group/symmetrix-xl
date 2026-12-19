#pragma once

// MH1 reverse composition (M5 Task 5): the native port of the Python walk's
// reverse pass (`symmetrix/mh1_pipeline_walk.py:walk_reverse`).
//
// The composition is a set of fixed-sequence primitives over the walk's
// carrier (`Mh1PipelineWorkspace`) after the forward composition has run on
// the same workspace. Their order is owned by the evaluator
// (`MaceNonlinearKokkosT::execute_mh1_pipeline_reverse`), which is the same
// ownership the MH0 launcher has; sequence v3's two-layer reverse order is a
// compile-time contract, not a runtime layer loop:
//
//     readout seeding -> layer 1 reverse -> layer-1 adjoint fold
//                     -> layer 0 reverse -> force + stress reduction
//
// Four properties are load-bearing, all inherited from the oracle:
//
// - **The receiver CSR is the only schedule (descriptor 3).** The reverse is
//   receiver-owned in both execution spaces: no source CSR is built, stored,
//   or uploaded. The host traverses receivers serially with respect to shared
//   source rows and adds ordinarily; the device scatters the shared source
//   rows with atomic additions.
// - **The descending chain is the oracle's.** Per layer: the h reverse (post
//   then pre in one launch) with the readout-seeded output adjoint, then
//   the live spline r reverse (whole edge set, source adjoint + directed
//   forces). The superseded message reverse's zero-adjoint proof and the
//   layer-0 sentinel check run once per admitted bundle/workspace/layer;
//   repeat evaluations reuse that validation without skipping live stages.
//   The conditioning reverse has no live counterpart: sequence v3
//   marks it superseded and the chain launches nothing for it.
// - **The layer-1 adjoint fold is a SINGLE `linear_up` transpose.** The
//   staged h reverse is one post+pre launch, so its previous-layer output
//   already contains the transpose of the h stage's own seam up adjoint; only
//   the r reverse's source adjoint is missing, and folding (h + r) through a
//   second transpose would double-count the seam path (the Python walk's
//   Task-5 F1 root cause). The fold reproduces the walk's vectorized
//   `_linear_reverse` arithmetic and accumulation order element by element,
//   because that is the association the emitted kernel uses and the one the
//   directed-force digests were pinned with.
// - **The reductions are native and receiver-owned.** The directed forces
//   reduce to per-atom forces with the descriptor-3 receiver traversal (+f on
//   the source, -f on the receiver, one receiver's edges at a time; atomic
//   source adds on a device) and the virial is the monolith's `reduce_stress`
//   formula over the same directed buffer. Nothing is borrowed from the
//   monolith's arena (R3).
//
// Host and SM120-device capable (M7-A Task 7A), exactly like the forward
// composition: the loaded stage artifacts execute through
// `OperatorModule::launch_mh1_stage` (host C entry or CUDA kernel). The graph
// and tables carry execution-space mirrors for the device path (`device`
// fields); the host fields stay the assembly-side views the reverse's graph
// schedules are built from once per evaluation, exactly like the Python device
// harness that qualified the same artifacts. A HIP build has no MH1 staged arm
// and refuses explicitly instead of falling back.

#include "mace_jit_operator_module.hpp"
#include "mh1_pipeline_forward.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_workspace.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace symmetrix::mh1_pipeline {

// The walk's sentinel fill (the Python walk's `_SENTINEL`): fresh reverse
// outputs start at 777.0 so the declared overwrite semantics are observable.
// The layer-0 h reverse writes no `previous_layer_adjoint` (Ruling 24), so it
// must still read the sentinel after its launch. Its `up_adjoint` is written
// since M2.4 Task 3: the retained-seam density dot subtracts `W_res^T G`, and
// that transpose output propagates no further.
inline constexpr float mh1_pipeline_reverse_sentinel = 777.0f;

// The same sentinel in a pipeline's own scalar width.
template <typename Scalar>
inline constexpr Scalar mh1_pipeline_reverse_sentinel_v = Scalar(777);

// One layer's reverse-side stage extents (the interaction ABI's own
// dimensions; the artifacts address their tensors with them):
struct Mh1PipelineReverseLayerExtents {
    // The message interaction's per-edge harmonic width (the `m` reverse's
    // input_2 and harmonics adjoint width).
    std::size_t message_edge_harmonics = 0;
    // The message interaction's per-node output width (the `m` reverse's
    // output adjoint). Must equal the layer's declared message width.
    std::size_t message_output = 0;
    // The radial interaction's per-node source adjoint width
    // (`source_harmonics * channels`). Must equal the layer's declared `up`
    // width: the r reverse's adjoint is the derivative wrt its `up` input.
    std::size_t radial_source_width = 0;
};

// One layer's reverse tables: the r stage's spline/boundary projection (the
// same tables the forward consumes) plus the reverse-side extents.
template <typename Scalar>
struct Mh1PipelineReverseLayerTablesT {
    Mh1PipelineForwardLayerTablesT<Scalar> stage;
    Mh1PipelineReverseLayerExtents extents;
    const Scalar* prepared_reverse_weights = nullptr;
    std::size_t prepared_reverse_weights_count = 0;
};

using Mh1PipelineReverseLayerTables = Mh1PipelineReverseLayerTablesT<float>;

template <typename Scalar>
struct Mh1PipelineReverseLinearDeviceT;

// The layer-1 `linear_up` transpose the adjoint fold applies to the r
// reverse's source adjoint. The parameters come from the walk's own
// node-program pack; the descriptor table is the same projected layout the
// emitted linear uses (M5 Task 4's `e` interlude precedent: model-static
// descriptor data stays caller-assembled).
//
// `instructions` is `num_paths` rows of 13 columns. Columns 0-6 are the
// projected linear (node-major ir_mul bases selecting the path's elements,
// pack offsets absolute into the layer-1 pack); columns 7-12 place those
// elements in the staged l-major tensors, `N*prefix + (node*width_q + m)*
// level_width + within + channel` with `width_q` = column 4:
//
//     0 input_base        1 output_base       2 input_multiplicity
//     3 output_multiplicity                   4 width (components)
//     5 weight_offset     6 mask_base
//     7 input_prefix      8 input_level_width 9 input_within
//    10 output_prefix    11 output_level_width 12 output_within
inline constexpr std::size_t mh1_pipeline_fold_instruction_columns = 13;

// Each block's (prefix, level_width, within) in the staged l-major layout:
// consecutive same-l blocks form one level, levels ascend in l (the h
// stage's `mh1_node_program_lmajor_levels`). `Block` has `offset`,
// `multiplicity`, and `width` (= 2l+1).
template <typename Block>
std::vector<std::array<std::int32_t, 3>> mh1_pipeline_lmajor_block_slots(
    const std::vector<Block>& blocks)
{
    std::vector<std::array<std::int32_t, 3>> slots(blocks.size());
    std::size_t level_first = 0;
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        if (index == 0 || blocks[index].width != blocks[level_first].width) {
            level_first = index;
            slots[index] = {blocks[index].offset, 0, 0};
        } else {
            slots[index] = {slots[index - 1][0], 0,
                slots[index - 1][2] + blocks[index - 1].multiplicity};
        }
        for (std::size_t member = level_first; member <= index; ++member)
            slots[member][1] = slots[index][2] + blocks[index].multiplicity;
    }
    return slots;
}

template <typename Scalar>
struct Mh1PipelineReverseLinearT {
    std::size_t input_dimension = 0;
    std::size_t output_dimension = 0;
    std::size_t num_paths = 0;
    const std::int32_t* instructions = nullptr;
    const Scalar* path_weights = nullptr;
    // Execution-space mirror; null on a host build (M7-A Task 7A).
    const Mh1PipelineReverseLinearDeviceT<Scalar>* device = nullptr;
    std::size_t layer = 1;
    const Mh1PipelineReverseLinearT* next = nullptr;
};

using Mh1PipelineReverseLinear = Mh1PipelineReverseLinearT<float>;

// Execution-space mirrors of the reverse inputs (M7-A Task 7A). Null on a host
// build; on a device build the kernels read these while the host fields stay
// the schedule builder's own views.
template <typename Scalar>
struct Mh1PipelineReverseGraphDeviceT {
    const std::int32_t* node_types = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* num_neigh = nullptr;
    const std::int32_t* sources = nullptr;
    const double* radius = nullptr;
    const double* xyz = nullptr;
    const Scalar* harmonics = nullptr;
};

template <typename Scalar>
struct Mh1PipelineReverseLinearDeviceT {
    const std::int32_t* instructions = nullptr;
    const Scalar* path_weights = nullptr;
};

using Mh1PipelineReverseGraphDevice = Mh1PipelineReverseGraphDeviceT<float>;
using Mh1PipelineReverseLinearDevice = Mh1PipelineReverseLinearDeviceT<float>;

// The graph view the caller assembled: extents, the global type ids, the
// receiver CSR, the per-edge geometry, the evaluator's harmonics, and the raw
// displacement vectors (the reverse's unit directions are their row-wise
// normalization by the edge radius).
template <typename Scalar>
struct Mh1PipelineReverseGraphT {
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
    const std::int32_t* node_types = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* num_neigh = nullptr;
    const std::int32_t* sources = nullptr;
    const double* radius = nullptr;
    // `num_edges` row-major xyz triples: the raw displacement vectors.
    const double* xyz = nullptr;
    const Scalar* harmonics = nullptr;
    std::size_t harmonics_extent = 0;
    // Execution-space mirror; null on a host build (M7-A Task 7A).
    const Mh1PipelineReverseGraphDeviceT<Scalar>* device = nullptr;
    // True only when this workspace already derived CSR/species state from
    // exactly equal topology arrays. Geometry still refreshes every call.
    bool reuse_derived_graph = false;
    // True when the evaluator already produced this evaluation's compact
    // stream (the production geometry routes); the composition then binds
    // `workspace.compact` directly. Otherwise a qualification call hands its
    // candidate arrays here and the producer compacts them in
    // explicit-geometry mode.
    bool compact_prepared = false;
    // M4.4 5B: the caller requests the explicit factored layer-0 reverse.
    // Default false preserves the legacy composition. A factored request
    // consumes this workspace's recorded preceding forward route (factored
    // forward -> factored reverse; named forward fallback -> the whole legacy
    // reverse with the same reason) and never decides a route of its own.
    bool factored_requested = false;
};

using Mh1PipelineReverseGraph = Mh1PipelineReverseGraphT<float>;

// One reverse stage's timer per seam the composition owns, in the evaluator's
// call order. The `m0_reverse`/`m1_reverse` timers stay at count zero: their
// slots are superseded and the zero-adjoint proof is CI-only. The ZBL arm
// records only when the model has one.
struct Mh1PipelineReverseStageTimings {
    StageTimer begin;
    StageTimer h1_reverse;
    StageTimer m1_reverse;
    StageTimer r1_reverse;
    StageTimer fold;
    StageTimer h0_reverse;
    StageTimer m0_reverse;
    StageTimer r0_reverse;
    StageTimer zbl;
    StageTimer node_forces;
    StageTimer stress;
};

// What one reverse composition did, in the executor's reporting vocabulary:
// the executed reverse slot names in sequence order (superseded slots
// excluded), the superseded names, and the launch accounting.
//
// `timings` is filled only while `stage_timing_enabled`; a disabled
// composition records nothing, so every timer stays at count zero and the
// binding reports the absent record as None.
struct Mh1PipelineReverseReport {
    std::vector<std::string> order;
    std::vector<std::string> superseded;
    std::size_t artifact_slots = 0;
    std::size_t proof_launches = 0;
    std::size_t superseded_skips = 0;
    std::size_t node_program_launches = 0;
    // Task 4's tiled h reverse: the tile launches that read the resident
    // (full-N) pre-gate seam, and the seam-recompute phases those launches
    // ran (`pre_gate` and/or `interaction_output` replayed per tile).
    std::size_t retained_pre_gate_launches = 0;
    std::size_t recompute_launches = 0;
    // The dispatched h reverse phase geometry, recorded per layer alongside
    // the actual native walk launches for behavioral qualification.
    std::array<std::size_t, mh1_pipeline_layer_capacity>
        node_program_reverse_threads{};
    // Always zero: the message reverses are superseded, so no composition
    // launches their zero-adjoint proof (it is CI-only, via the cursor).
    std::size_t message_proof_launches = 0;
    std::size_t radial_launches = 0;
    // Task 6's receiver-sliced r reverse: one launch per receiver tile over
    // the walk's fixed grid (zero in an untiled walk), and the pointer offset
    // the tiled packet applied to the source-indexed `neighbor_features`.
    // R10 keeps that full-N base, so the offset must stay zero.
    std::size_t radial_tile_launches = 0;
    std::size_t radial_neighbor_features_offset = 0;
    std::size_t fold_transposes = 0;
    // Task 5's tiled fold: the number of fold launches over the walk's fixed
    // grid (one per tile; one in an untiled walk). `fold_transposes` stays the
    // single-transpose accounting the sequence check requires.
    std::size_t fold_launches = 0;
    // Qualification record of the last radial reverse launch (M7-A fix
    // round 1): the spline coefficients pointer the launch actually used
    // (the execution-space mirror on a device build) and the launch geometry,
    // so a test can prove no pageable host pointer reaches the kernel and
    // that the declared block count is the dispatched one. The pointer is
    // reported precision-neutrally; the pipeline's scalar width is the
    // workspace's.
    const void* radial_spline_coefficients = nullptr;
    std::size_t radial_reverse_blocks = 0;
    std::size_t radial_reverse_threads = 0;
    bool stage_timing_enabled = false;
    // M4.4 5B explicit factored layer-0 reverse: the actual route this
    // composition ran (consumed from the forward's recorded route, never
    // chosen independently), the named fallback reason when the forward had
    // fallen back, and the launch accounting that proves the two routes are
    // never partially mixed.
    std::string l0_route = "legacy";
    std::string l0_fallback_reason;
    std::size_t factored_h0_reverse_launches = 0;
    std::size_t factored_r0_reverse_launches = 0;
    std::size_t legacy_l0_h0_reverse_launches = 0;
    std::size_t legacy_l0_r0_reverse_launches = 0;
    std::size_t projection_transposes = 0;
    // "host-kokkos" for the qualified Host/FP64 route, "cublas" for the
    // SM120/FP32 device route, empty when the factored route did not run.
    std::string l0_projection_backend;
    Mh1PipelineReverseStageTimings timings;
};

// The sequence-v3 reverse primitives. Each owns the numerical kernels, the
// typed ABI argument builders, and the launch accounting of exactly one step;
// none of them chooses an order. The evaluator
// (`MaceNonlinearKokkosT::execute_mh1_pipeline_reverse`) calls them as
// begin -> layer 1 -> layer-1 fold -> layer 0 -> reductions, and resolves each
// stage module from its own admitted module array by the compile-time slot
// position of its (kind, layer, direction) identity, which the resolver
// re-checks before use. The generic slot executor
// (`mh1_pipeline_executor.hpp`) is a qualification harness and has no
// production role.
//
// Host and SM120-device composition, exactly like the forward primitives: the
// loaded stage artifacts execute through `OperatorModule::launch_mh1_stage`.
// The backend rule is enforced by the composition entry point,
// `begin_mh1_pipeline_reverse`; the step primitives assume that precondition
// rather than re-checking it, because the evaluator only reaches them through
// the entry point.

// Validate the graph, the tables, the fold, and the volume; size the reverse
// scratch over the device-compacted graph (its receiver CSR, sources, and unit
// directions are consumed, never rebuilt here); zero the directed-force
// buffer; and seed the reverse-slot accounting. No stage launches here.
// `tables` has `mh1_pipeline_layer_count` entries.
//
// Requires (and enforces): a host or CUDA build (HIP refuses); `workspace`
// sized by `ensure_mh1_pipeline_workspace` for these extents and a forward
// composition run on it since the last readout seeding (the readout's seeded
// adjoints start the chain, and the h stages read the forward's retained `up`
// and its messages/density).
//
// `volume` is the stress reduction's denominator (the evaluator's cell
// volume). It must be finite and positive; the rejection is comparison-based
// (`!(volume > 0.0)` on a bounded magnitude), so no NaN/Inf probe runs in this
// TU.
//
// `stage_timing_enabled` is the evaluator's opt-in flag: it is copied into the
// returned report and gates every stage observation.  A disabled composition
// executes the bodies directly (no fence, clock read, allocation, or output
// change).
template <typename Scalar>
Mh1PipelineReverseReport begin_mh1_pipeline_reverse(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const Mh1PipelineReverseLayerTablesT<Scalar>* tables,
    const Mh1PipelineReverseLinearT<Scalar>& fold, double volume,
    bool stage_timing_enabled);

// Independent reverse checkpoints. Both receive the same admitted layer
// modules; each launches only its named body and owns only its timer.
template <typename Scalar>
void execute_mh1_pipeline_reverse_h(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, std::size_t layer,
    std::uint64_t bundle_generation, std::uint64_t artifact_generation,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report);

// The extents one CI-only zero-adjoint proof launched at. `num_nodes` and
// `num_edges` are the full graph the caller handed over (never a receiver
// prefix), so a test can prove the proof ran at production extent.
struct Mh1PipelineMessageZeroAdjointProof {
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
    std::size_t source_adjoint_elements = 0;
    std::size_t weight_adjoint_elements = 0;
    std::size_t harmonics_adjoint_elements = 0;
};

// CI-only zero-adjoint proof of one layer's superseded message reverse
// (Ruling 38 amended); no production walk calls it. Launches the admitted
// message artifact with zero `input_1`, `input_2`, `weights` and
// `output_adjoint` over the whole graph, then requires `source_adjoint`,
// `weight_adjoint` and `harmonics_adjoint` to be exactly zero (rejects
// otherwise). Its arenas are local to the call. Requires the workspace's
// compact stream (the reverse's `begin` or the evaluator's compaction) and
// the layer's reverse table.
template <typename Scalar>
Mh1PipelineMessageZeroAdjointProof prove_mh1_pipeline_message_zero_adjoint(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, std::size_t layer,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& message);

template <typename Scalar>
void execute_mh1_pipeline_reverse_radial(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, std::size_t layer,
    std::uint64_t bundle_generation, std::uint64_t artifact_generation,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report);

// The layer-1 adjoint fold: ONE `linear_up` transpose of the r reverse's
// source adjoint, combined with the readout's layer-0 seeding and the h
// reverse's previous-layer output into the seed layer 0 consumes.  The `fold`
// stage owns both the transpose and the combine.
template <typename Scalar>
void execute_mh1_pipeline_reverse_fold(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseLinearT<Scalar>& fold,
    const Scalar* prepared_reverse_weights,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report);

// The native reductions and the final accounting check: the per-atom forces,
// the virial tensor, and the fixed-sequence launch counts. Results land on the
// carrier: `slot->directed_forces` (3 x edges, float64), `slot->node_forces`
// (3 x nodes, float64), and `reverse.stress_tensor` (9, row-major 3x3).
// `node_forces` times the force reduction; `stress` times the virial reduction
// including the host sync that makes its host tensor readable.
template <typename Scalar>
void end_mh1_pipeline_reverse_node_forces(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    double volume, Mh1PipelineReverseReport& report);

template <typename Scalar>
void end_mh1_pipeline_reverse_stress(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    double volume, Mh1PipelineReverseReport& report);

template <typename Scalar>
void end_mh1_pipeline_reverse_directed_forces(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    double volume, Mh1PipelineReverseReport& report);

template <typename Scalar>
std::vector<double> reduce_mh1_segmented_stress(
    const Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<std::size_t>& atom_offsets,
    const std::vector<double>& volumes);

} // namespace symmetrix::mh1_pipeline
