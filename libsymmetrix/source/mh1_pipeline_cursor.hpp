#pragma once

// MH1 forward pipeline cursor (Task 2): the persistent, step-addressable owner
// of one forward evaluation's plan.
//
// The composition primitives in `mh1_pipeline_forward.hpp` own one numerical
// seam each and no order. This cursor owns the order: it advances through the
// sequence-v3 forward transitions one at a time, so a qualification caller can
// stop between them and observe what each step made valid, while the
// production full-forward entry (`MaceBackboneKokkosT::
// execute_mh1_pipeline_forward`) executes exactly the same transitions through
// `run_all()`. There is no second numerical route: a step calls the same
// primitive the monolithic composition called, with the same arguments, launch
// order, block sizes, and accounting.
//
// The observed transition order is fixed:
//
//     begin -> embedding -> h0_up -> h0_route -> r0_forward -> h0_forward
//           -> h1_up -> h1_probe -> r1_forward -> h1_forward
//           -> readout -> energy_tail -> forward_complete
//
// `h0_up`/`h1_up` carry the layer's node-program pack (memoized per admitted
// bundle generation) and its sole-producer `up`; `h1_probe` is the layer-1
// h-stage's read-only-`up` probe (memoized per bundle generation, so a warm
// workspace reports it as a memoized transition instead of hiding it from the
// checkpoint list); `readout` and `energy_tail` are the two halves of the
// model-wide readout so a caller can inspect the seeded adjoints and the
// partially accumulated energies. `r0_forward` executes the factored radial +
// projection arm when the route selected it, otherwise the streamed legacy
// radial block loop; `h0_forward` correspondingly launches the factored or the
// legacy h0.
//
// The four superseded forward slots (`c0_forward`, `m0_forward`, `c1_forward`,
// `m1_forward`) are folded into later slots, so they appear in `coverage()`
// metadata and never as no-op steps.
//
// Ownership: the cursor owns its plan (graph, embedding program, per-layer
// tables) and, when the plan is storage-backed (`plan.storage`), every array
// and execution-space mirror that plan's pointers address. It references the
// caller's workspace, which owns the payload, the compact stream, and the
// stage scratch; a Python cursor handle keeps both alive. Nothing the cursor
// hands a stage points at binding-local storage, so a cursor that outlives the
// call that built it never launches against freed pointers.
//
// State projection: `state_view()` describes pipeline-visible logical state
// with Task 1's native descriptors (`pipeline_state.hpp`): active extents come
// from the graph and declared widths, retained capacity from the buffer, and
// validity from the transition that last wrote the field. No payload is copied
// to the host for a comparison; `field_signatures()` reduces on the native
// execution space.

#include "mh1_pipeline_forward.hpp"
#include "mh1_pipeline_reverse.hpp"
#include "pipeline_state.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::mh1_pipeline {

// Semantic forward checkpoints. `initial` is the pre-transition state a reset
// returns to and is never a runnable target; `forward_complete` is the post-accounting
// state. The numbered order is the execution order.
//
// `retained_product` is the retained-basis composition: the step that turns each
// layer's published contraction into the product output a derived family's own
// stage kinds consume (`products[l].linear(contr_l) + skip_l(input_l)`). It sits
// between `h1_forward` and `readout` because both layers' h outputs must exist,
// and it walks the layers in ascending order because layer l+1's skip consumes
// layer l's product.
enum class Mh1PipelineForwardCheckpoint {
    initial = 0,
    begin,
    embedding,
    h0_up,
    h0_route,
    r0_forward,
    h0_forward,
    h1_up,
    h1_probe,
    r1_forward,
    h1_forward,
    retained_product,
    readout,
    energy_tail,
    forward_complete,
};

// Runnable transitions (`begin` through `forward_complete`), i.e. the checkpoint rows
// `checkpoints()` returns.
inline constexpr std::size_t mh1_pipeline_forward_step_count = 14;

const char* mh1_pipeline_forward_checkpoint_name(
    Mh1PipelineForwardCheckpoint checkpoint) noexcept;

// Index of a checkpoint name in the enum order, or -1 when the name is not a
// forward checkpoint at all.
int mh1_pipeline_forward_checkpoint_index(const std::string& name) noexcept;

// The 14 runnable checkpoint names in execution order (`begin`..`forward_complete`).
std::vector<std::string> mh1_pipeline_forward_checkpoints();

// The forward slots sequence v3 folds into later slots. Coverage metadata
// only; these never execute as cursor steps.
std::vector<std::string> mh1_pipeline_forward_superseded_slots();

// Reverse transitions continue the same session after forward_complete.
// `pending` is the configured-but-not-started handoff and is not runnable.
//
// `h1_product_seed`/`h0_product_seed` fold a consumer's product-output seed into
// the carrier the following layer reverse reads: the top layer's own record,
// which `readout` seeds earlier in the same session, before `h1_reverse`; the
// fold's own output before `h0_reverse`. The order is the contract — a merge
// runs only after the step that rewrites its whole carrier in this evaluation,
// because `reset` poisons the dynamic buffers instead of zero-filling them, so
// an accumulated baseline from a previous evaluation must never be reachable.
enum class Mh1PipelineReverseCheckpoint {
    pending = 0,
    reverse_begin,
    h1_product_seed,
    h1_reverse,
    m1_reverse,
    r1_reverse,
    fold,
    h0_product_seed,
    h0_reverse,
    m0_reverse,
    r0_reverse,
    zbl,
    node_forces,
    stress,
    directed_forces,
    finished,
};

const char* mh1_pipeline_reverse_checkpoint_name(
    Mh1PipelineReverseCheckpoint checkpoint) noexcept;
int mh1_pipeline_reverse_checkpoint_index(const std::string& name) noexcept;

// The admitted stage modules one forward evaluation launches through, plus the
// generations its memos key on. The evaluator resolves these once; the cursor
// never re-resolves, reloads, or recompacts anything.
//
// `radial_reverse`/`node_program_reverse` are the layer-0 reverse artifacts the
// factored-route preflight consults (the factored forward is admitted only
// with its reverse pair). `h1_artifact_generation` is the per-artifact
// generation of the layer-1 h forward artifact: Task 7 bumps it on an artifact
// swap, which invalidates the memoized up probe without rerunning the
// model-derived parameter packs. It is zero until such a swap exists.
struct Mh1PipelineForwardModules {
    const execution::OperatorModule* radial[mh1_pipeline_layer_count]{};
    const execution::OperatorModule* node_program[mh1_pipeline_layer_count]{};
    const execution::OperatorModule* radial_reverse = nullptr;
    const execution::OperatorModule* node_program_reverse = nullptr;
    const execution::OperatorModule* readout = nullptr;
    std::uint64_t bundle_generation = 0;
    std::uint64_t h1_artifact_generation = 0;
};

// Execution-space mirrors of a storage-backed plan (M7-A Task 7A). On a host
// build every view stays empty and the plan's table pointers stay null, so the
// composition reads the host arrays exactly as before; on a device build the
// kernels read these mirrors while the storage vectors remain the
// assembly-side views.
template <typename Scalar>
struct Mh1PipelineCursorMirrorViewsT {
    Kokkos::View<std::int32_t*> node_types;
    Kokkos::View<std::int32_t*> neigh_types;
    Kokkos::View<std::int32_t*> num_neigh;
    Kokkos::View<std::int32_t*> sources;
    Kokkos::View<double*> radius;
    Kokkos::View<Scalar*> harmonics;
    Kokkos::View<std::int32_t*> candidate_sources;
    Kokkos::View<std::int32_t*> candidate_num_neigh;
    Kokkos::View<std::int32_t*> candidate_neigh_types;
    Kokkos::View<double*> positions;
    Kokkos::View<double*> reference_positions;
    Kokkos::View<double*> reference_xyz;
    Kokkos::View<double*> cell;
    Kokkos::View<double*> inverse_cell;
    Kokkos::View<std::int32_t*> pbc;
    Kokkos::View<std::int32_t*> embedding_model_indices;
    Kokkos::View<std::int32_t*> embedding_instructions;
    Kokkos::View<Scalar*> embedding_path_weights;
    Kokkos::View<Scalar*> embedding_weights;
    Kokkos::View<Scalar*> embedding_output_mask;
    std::array<Kokkos::View<Scalar*>, mh1_pipeline_layer_count>
        spline_coefficients;
    std::array<Kokkos::View<std::int32_t*>, mh1_pipeline_layer_count>
        global_types;
    std::array<Kokkos::View<Scalar*>, mh1_pipeline_layer_count> output_mask;
    Mh1PipelineForwardGraphDeviceT<Scalar> graph{};
    Mh1PipelineForwardEmbeddingDeviceT<Scalar> embedding{};
    std::array<Mh1PipelineForwardTableDeviceT<Scalar>,
        mh1_pipeline_layer_count> tables{};
    std::array<Mh1PipelineForwardSplineDeviceT<Scalar>,
        mh1_pipeline_layer_count> splines{};
};

// The owning backing of a storage-backed plan. A persistent cursor needs the
// arrays a plan's pointers address to outlive the binding call that supplied
// them, so the values are copied once into this owner (and mirrored once on a
// device build); the plan's non-owning views then address it for the cursor's
// whole lifetime. Model-static table parameters (`edge_types`, `intervals`,
// ...) are scalars and live beside the arrays.
template <typename Scalar>
struct Mh1PipelineCursorStorageT {
    // Binding-time provenance: empty candidate vectors have null data pointers
    // but still represent a retained production topology.
    bool retained_candidate_topology = false;
    std::vector<std::int32_t> node_types;
    std::vector<std::int32_t> neigh_types;
    std::vector<std::int32_t> num_neigh;
    std::vector<std::int32_t> sources;
    std::vector<double> radius;
    std::vector<Scalar> harmonics;
    std::size_t harmonics_extent = 0;
    std::vector<std::int32_t> candidate_sources;
    std::vector<std::int32_t> candidate_num_neigh;
    std::vector<std::int32_t> candidate_neigh_types;
    std::vector<double> positions;
    std::vector<double> reference_positions;
    std::vector<double> reference_xyz;
    std::vector<double> cell;
    std::vector<double> inverse_cell;
    std::vector<std::int32_t> pbc;
    std::vector<std::int32_t> embedding_model_indices;
    std::vector<std::int32_t> embedding_instructions;
    // Instruction ROWS (the artifact's instruction count), not the flattened
    // n x 6 table length the vector holds: `num_instructions` names rows and
    // the kernel indexes `instructions + index * 6`.
    std::size_t embedding_instruction_rows = 0;
    std::vector<Scalar> embedding_path_weights;
    std::vector<Scalar> embedding_weights;
    std::vector<Scalar> embedding_output_mask;
    std::array<std::vector<Scalar>, mh1_pipeline_layer_count>
        spline_coefficients;
    std::array<std::vector<std::int32_t>, mh1_pipeline_layer_count>
        global_types;
    std::array<std::vector<Scalar>, mh1_pipeline_layer_count> output_mask;
    std::array<std::uint32_t, mh1_pipeline_layer_count> edge_types{};
    std::array<std::uint32_t, mh1_pipeline_layer_count> intervals{};
    std::array<std::uint32_t, mh1_pipeline_layer_count> functions{};
    std::array<double, mh1_pipeline_layer_count> h{};
    std::array<double, mh1_pipeline_layer_count> x0{};
    Mh1PipelineCursorMirrorViewsT<Scalar> mirrors;
};

// One forward evaluation's plan: the non-owning views the primitives launch
// against, plus the owning backing when the plan is a qualification cursor's.
template <typename Scalar>
struct Mh1PipelineForwardPlanT {
    Mh1PipelineForwardGraphT<Scalar> graph;
    Mh1PipelineForwardEmbeddingProgramT<Scalar> embedding;
    std::array<Mh1PipelineForwardLayerTablesT<Scalar>,
        mh1_pipeline_layer_count>
        tables{};
    std::shared_ptr<Mh1PipelineCursorStorageT<Scalar>> storage;
};

// Reverse-only storage owns only inputs absent from the forward plan. Graph,
// harmonics, spline, type, and mask arrays are referenced from the forward
// owner; production reverse uses caller references and has no storage owner.
template <typename Scalar>
struct Mh1PipelineReverseCursorStorageT {
    std::shared_ptr<Mh1PipelineCursorStorageT<Scalar>> forward;
    std::vector<double> xyz;
    std::array<Mh1PipelineReverseLayerTablesT<Scalar>,
        mh1_pipeline_layer_count>
        tables{};
    std::array<std::vector<Scalar>, mh1_pipeline_layer_count>
        prepared_reverse_weights;
    std::array<Kokkos::View<Scalar*>, mh1_pipeline_layer_count>
        prepared_reverse_weight_mirrors;
    std::vector<std::int32_t> fold_instructions;
    std::vector<Scalar> fold_path_weights;
    Mh1PipelineReverseLinearT<Scalar> fold;
    Kokkos::View<double*> xyz_mirror;
    Kokkos::View<std::int32_t*> fold_instruction_mirror;
    Kokkos::View<Scalar*> fold_path_weight_mirror;
    Mh1PipelineReverseGraphDeviceT<Scalar> graph_device{};
    Mh1PipelineReverseLinearDeviceT<Scalar> fold_device{};
};

template <typename Scalar>
struct Mh1PipelineReversePlanT {
    Mh1PipelineReverseGraphT<Scalar> graph;
    std::array<Mh1PipelineReverseLayerTablesT<Scalar>,
        mh1_pipeline_layer_count>
        tables{};
    Mh1PipelineReverseLinearT<Scalar> fold;
    double volume = 0.0;
    std::shared_ptr<Mh1PipelineReverseCursorStorageT<Scalar>> storage;
};

template <typename Scalar>
struct Mh1PipelineReverseModulesT {
    const execution::OperatorModule* radial[mh1_pipeline_layer_count]{};
    const execution::OperatorModule* node_program[mh1_pipeline_layer_count]{};
    const execution::OperatorModule* message[mh1_pipeline_layer_count]{};
    const execution::OperatorModule* fold = nullptr;
    std::uint64_t bundle_generation = 0;
    std::array<std::uint64_t, mh1_pipeline_layer_count>
        h_artifact_generation{};
    std::array<std::uint64_t, mh1_pipeline_layer_count>
        message_artifact_generation{};
    std::function<void(Mh1PipelineWorkspaceT<Scalar>&,
        const Mh1PipelineReverseGraphT<Scalar>&, Mh1PipelineReverseReport&)>
        zbl;
};

// What one `step()` did. `memoized` marks a transition whose launch was
// skipped because the workspace already holds its proof (`h1_probe` on a warm
// workspace). A superseded slot's checkpoint (`m0_reverse`, `m1_reverse`)
// reports neither: it is consumed and launches nothing.
struct Mh1PipelineForwardStep {
    std::string checkpoint;
    bool executed = true;
    bool memoized = false;
};

// One candidate MH1 stage artifact offered to `swap_stage` (Task 7). The
// candidate was compiled by the production single-stage compiler against the
// session's own model identity; this struct carries the artifact identity the
// loader re-validates before one cursor-owned module changes.
struct Mh1PipelineStageSwapRequest {
    std::string stage;
    std::string path;
    std::string artifact_id;
    std::string stage_fingerprint;
    std::string cache_key;
    std::string artifact_sha256;
    std::string target;
    std::string variant;
    // Emitted topology text (`symmetrix_mh1_stage_topology_v1` JSON), the
    // contract Python compared against the admitted record before this call.
    std::string topology;
    std::string access;
    std::string access_sha256;
    std::int32_t stage_code = -1;
    bool source_free = false;
};

// Exact, compare-visible generation/route metadata of one cursor state.
struct Mh1PipelineForwardStateMetadata {
    std::uint64_t bundle_generation = 0;
    std::uint64_t l0_pack_generation = 0;
    std::uint64_t l1_pack_generation = 0;
    std::uint64_t h1_probe_generation = 0;
    std::uint64_t h1_artifact_generation = 0;
    std::uint64_t h1_probe_artifact_generation = 0;
    std::string l0_route = "legacy";
    std::string l0_route_reason;
    std::string l0_projection_backend;
    bool l0_route_requested = false;
    bool l0_route_evaluated = false;
    std::size_t projection_gemms = 0;
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
};

// One captured logical state: Task 1's view plus the exact scalar storage its
// generation/route fields address. The scalars are shared-owned so a captured
// state stays internally consistent when the cursor advances.
template <typename Scalar>
struct Mh1PipelineCursorStateT {
    pipeline_state::PipelineStateView view;
    std::shared_ptr<std::array<std::int32_t, 12>> scalars;
};

// The forward state projection at one checkpoint: the cursor's `state_view()`
// is this function at its current position, and a full-forward control captures
// the same rows from the report the production entry returned. `num_nodes` is
// the graph's active node extent (never a retained capacity).
template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_forward_state_view(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t num_nodes,
    const Mh1PipelineForwardReport& report,
    Mh1PipelineForwardCheckpoint checkpoint);

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_reverse_state_view(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t num_nodes,
    const Mh1PipelineForwardReport& forward_report,
    Mh1PipelineReverseCheckpoint checkpoint);

// Point a plan at a caller-owned graph/embedding/table set (the production
// path). The caller keeps those arrays alive for the cursor's lifetime; the
// plan copies only the small descriptor structs.
template <typename Scalar>
Mh1PipelineForwardPlanT<Scalar> make_mh1_pipeline_forward_plan(
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    const Mh1PipelineForwardLayerTablesT<Scalar>* tables);

// Bind a storage-backed plan: address the host arrays out of the storage and,
// on a device build, build its execution-space mirrors and the compact stream
// from them. A host build leaves `graph.compact_prepared` false, so the host
// composition's own explicit compaction runs exactly as it did for the
// reference binding. Never reloads an artifact and never recompacts a
// production graph.
template <typename Scalar>
void prepare_mh1_pipeline_forward_plan(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    Mh1PipelineForwardPlanT<Scalar>& plan);

// Production reverse: descriptors reference caller-owned arrays for the
// cursor's lifetime. No graph/table/compact ownership is duplicated.
template <typename Scalar>
Mh1PipelineReversePlanT<Scalar> make_mh1_pipeline_reverse_plan(
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const Mh1PipelineReverseLayerTablesT<Scalar>* tables,
    const Mh1PipelineReverseLinearT<Scalar>& fold, double volume);

// Python-persistent reverse: reuse the prepared forward owner and attach only
// reverse-specific xyz/fold/panel storage. Never recompacts the stream.
template <typename Scalar>
void prepare_mh1_pipeline_reverse_plan(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardPlanT<Scalar>& forward,
    Mh1PipelineReversePlanT<Scalar>& plan);

// Allocation identity of every buffer a forward evaluation writes, in a fixed
// order. A `reset()` or a refused transition must leave it unchanged.
template <typename Scalar>
std::vector<std::pair<std::string, std::uint64_t>>
mh1_pipeline_forward_allocation_generations(
    const Mh1PipelineWorkspaceT<Scalar>& workspace);

// The persistent forward cursor.
template <typename Scalar>
class Mh1PipelineCursorT {
public:
    Mh1PipelineCursorT(Mh1PipelineWorkspaceT<Scalar>& workspace,
        Mh1PipelineForwardPlanT<Scalar> plan,
        Mh1PipelineForwardModules modules, bool stage_timing_enabled);
    // Production reverse-only composition: forward is already complete in the
    // supplied workspace; run_all starts at reverse_begin.
    Mh1PipelineCursorT(Mh1PipelineWorkspaceT<Scalar>& workspace,
        Mh1PipelineReversePlanT<Scalar> plan,
        Mh1PipelineReverseModulesT<Scalar> modules, bool stage_timing_enabled);
    ~Mh1PipelineCursorT();
    Mh1PipelineCursorT(const Mh1PipelineCursorT&) = delete;
    Mh1PipelineCursorT& operator=(const Mh1PipelineCursorT&) = delete;

    // Attach reverse inputs before a run, after forward_complete, or after
    // reset. Reconfiguration does not touch modules, memos, or allocations.
    void configure_reverse(Mh1PipelineReversePlanT<Scalar> plan,
        Mh1PipelineReverseModulesT<Scalar> modules);

    // The evaluator's own retained-basis seams. They are not admitted
    // artifacts -- the composition reads the model's product linears and skips,
    // not a loaded stage -- so they are the cursor's, not the module set's: the
    // cursor owns when they run, the evaluator owns what they compute. Unset,
    // the matching checkpoint publishes nothing and reports `executed == false`.
    void set_hidden_exchange(std::function<void(std::size_t)> exchange) {
        hidden_exchange_=std::move(exchange);
    }
    void set_retained_product_publisher(
        std::function<void(Mh1PipelineWorkspaceT<Scalar>&)> publisher);
    void set_product_seed_publisher(
        std::function<void(Mh1PipelineWorkspaceT<Scalar>&, std::size_t)>
            publisher);
    bool finished() const;

    // Advance one transition. Rejects a finished cursor.
    Mh1PipelineForwardStep step();

    // Execute every remaining transition and return the cumulative report. On
    // a fresh cursor this is exactly the production full forward.
    Mh1PipelineForwardReport run_all();

    // Execute forward transitions until `checkpoint` is reached. An unknown,
    // pre-`begin`, backward, or already-reached target is refused before any
    // launch, so a refused call leaves the workspace and the report untouched.
    Mh1PipelineForwardReport run_until(const std::string& checkpoint);

    // Current (post-step) checkpoint, or "initial" before the first step.
    std::string position() const;

    // The 13 runnable checkpoint names in execution order.
    std::vector<std::string> checkpoints() const;

    // Forward slots sequence v3 folds into later slots (coverage metadata).
    std::vector<std::string> coverage() const;

    // Logical state at the current checkpoint, described with Task 1's native
    // descriptors. Cheap: no payload crosses to the host.
    Mh1PipelineCursorStateT<Scalar> state_view() const;

    Mh1PipelineForwardStateMetadata state_metadata() const;

    // Compact own-state checksums of every valid field, reduced natively.
    std::map<std::string, pipeline_state::PipelineFieldSignature>
    field_signatures() const;

    const Mh1PipelineForwardReport& report() const { return report_; }
    const Mh1PipelineReverseReport& reverse_report() const
    {
        return reverse_report_;
    }

    // Return to `initial` without recompiling or reallocating: clear the
    // cumulative report and the per-evaluation route record. No buffer is
    // zeroed: every dynamic payload buffer is written by the producer of the
    // stage that reads it, which `poison_workspace_for_testing` pins over the
    // whole capacity. Pack/probe generation memos, the admitted modules, the
    // plan, the compact stream, and every allocation survive.
    void reset();

    // Re-run the compact producer over the retained candidate topology with
    // new positions. Refuses unless the cursor is at `initial` and the plan carries the
    // geometry-update arrays; the topology itself is unchanged. Optional
    // reference geometry arrays advance the compaction reference so the next
    // compaction starts from zero displacement. A cell update also supplies
    // the new absolute cell volume for reverse stress normalization.
    void update_geometry(const double* positions, std::size_t count,
        const double* cell = nullptr, const double* inverse_cell = nullptr,
        const double* reference_positions = nullptr,
        std::size_t reference_position_count = 0,
        const double* reference_xyz = nullptr,
        std::size_t reference_xyz_count = 0, double volume = 0.0,
        bool cartesian_shifts = false);

    // The current evaluation's active (within-cutoff) edge count, read from
    // the compact stream. A geometry update refreshes it without rebuilding
    // the topology; the cursor graph's own `num_edges` stays the candidate
    // capacity. Falls back to the graph extent when no compact stream exists
    // (the explicit-geometry qualification harness).
    std::size_t active_edges() const;

    // CI-only zero-adjoint proof of one layer's superseded message reverse
    // (Ruling 38 amended): launches the admitted `m<layer>_reverse` artifact,
    // including a swapped candidate, with zero inputs over the whole graph
    // and rejects any non-zero adjoint. Refuses unless the cursor sits at
    // `m<layer>_reverse`. Never called by `step()`, `run_until` or `run_all`.
    Mh1PipelineMessageZeroAdjointProof prove_message_zero_adjoint(
        std::size_t layer);

    std::uint64_t bundle_generation() const
    {
        return modules_.bundle_generation;
    }

    // -- transactional artifact swap (Task 7) ----------------------------
    // The transitions one admitted artifact serves. Superseded slots have no
    // launches and therefore an empty coverage.
    std::vector<std::string> artifact_coverage(const std::string& stage) const;
    // The subset of `artifact_coverage(stage)` already launched in the current
    // evaluation. A finished cursor reports its whole coverage.
    std::vector<std::string> consumed_transitions(const std::string& stage) const;
    std::uint64_t artifact_generation(const std::string& stage) const;
    // The path of the module this cursor last used to serve one artifact's
    // transitions (`""` before its first launch). Test/diagnostic identity: it
    // proves a committed replacement actually executed.
    std::string launched_module_path(const std::string& stage) const;
    // The modules the factor-route *preflight consulted* for one artifact
    // (`""` when the route was not requested or not yet evaluated). This is a
    // capability consultation, never a launch.
    std::string preflight_module_path(const std::string& stage) const;
    // Load, validate, and commit one candidate artifact for future launches.
    // Refuses a stage whose served transition already ran and returns the new
    // per-artifact generation. Module pointers and that artifact's memo key
    // are the only native state that changes.
    std::uint64_t swap_stage(const Mh1PipelineStageSwapRequest& request);

private:
    bool has_candidate_topology() const;
    void compact_current_geometry();
    void advance(Mh1PipelineForwardCheckpoint checkpoint);
    void execute_begin();
    void execute_embedding();
    void execute_layer_pack(std::size_t layer);
    void execute_layer_up(std::size_t layer);
    void execute_h0_route();
    void execute_layer_radial(std::size_t layer);
    void execute_layer_h(std::size_t layer);
    void execute_h1_probe();
    void execute_retained_product();
    void execute_readout();
    void execute_energy_tail();
    void execute_forward_complete();
    void advance_reverse(Mh1PipelineReverseCheckpoint checkpoint);
    void execute_reverse_layer(std::size_t layer,
        Mh1PipelineReverseCheckpoint checkpoint);
    void execute_reverse_fold();
    void execute_product_seed(std::size_t layer);
    void execute_reverse_zbl();
    void execute_reverse_end(Mh1PipelineReverseCheckpoint checkpoint);
    void mark_consumed(std::string_view transition);
    void record_launch(std::size_t slot_index,
        const execution::OperatorModule& module);
    void record_preflight(std::size_t slot_index,
        const execution::OperatorModule& module);
    void apply_replacements();
    const execution::OperatorModule* current_artifact_module(
        std::size_t slot_index) const;

    Mh1PipelineWorkspaceT<Scalar>& workspace_;
    Mh1PipelineForwardPlanT<Scalar> plan_;
    Mh1PipelineForwardModules modules_;
    std::function<void(Mh1PipelineWorkspaceT<Scalar>&)>
        retained_product_publisher_;
    std::function<void(std::size_t)> hidden_exchange_;
    std::function<void(Mh1PipelineWorkspaceT<Scalar>&, std::size_t)>
        product_seed_publisher_;
    // The admitted module set exactly as the evaluator/binding supplied it;
    // `apply_replacements` rebuilds `modules_`/`reverse_modules_` from this
    // snapshot plus any committed per-artifact candidate.
    Mh1PipelineForwardModules admitted_modules_;
    Mh1PipelineReverseModulesT<Scalar> admitted_reverse_modules_;
    std::array<std::unique_ptr<execution::OperatorModule>,
        mh1_pipeline_artifact_stage_count> replacements_;
    std::array<std::uint64_t, mh1_pipeline_artifact_stage_count>
        artifact_generation_{};
    std::array<bool, mh1_pipeline_artifact_stage_count> replaced_{};
    std::vector<std::string> consumed_transitions_;
    std::array<std::string, mh1_pipeline_artifact_stage_count>
        launched_module_paths_{};
    std::array<std::string, mh1_pipeline_artifact_stage_count>
        preflight_module_paths_{};
    // The candidate-sized reference buffer can instead hold shift @ cell.
    bool cartesian_shifts_ = false;
    bool stage_timing_enabled_ = false;
    Mh1PipelineForwardCheckpoint checkpoint_ =
        Mh1PipelineForwardCheckpoint::initial;
    Mh1PipelineForwardReport report_;
    Mh1PipelineReversePlanT<Scalar> reverse_plan_;
    Mh1PipelineReverseModulesT<Scalar> reverse_modules_;
    Mh1PipelineReverseReport reverse_report_;
    Mh1PipelineReverseCheckpoint reverse_checkpoint_ =
        Mh1PipelineReverseCheckpoint::pending;
    bool reverse_configured_ = false;
    bool in_reverse_ = false;
    bool failed_ = false;
    std::string failed_checkpoint_;

    const execution::OperatorModule& radial_module(std::size_t layer) const
    {
        return *modules_.radial[layer];
    }
    const execution::OperatorModule& node_program_module(
        std::size_t layer) const
    {
        return *modules_.node_program[layer];
    }
};

} // namespace symmetrix::mh1_pipeline
