#pragma once

#include <functional>
#include <memory>
#include <limits>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <span>
#include <array>
#include <chrono>
#include <type_traits>
#include <tuple>

#include "Kokkos_UnorderedMap.hpp"
#include "nlohmann/json.hpp"

#include "compact_radial.hpp"
#include "mace_field_coupling.hpp"
#include "mace_h1_affine_schema.hpp"
#include "cubic_spline_kokkos.hpp"
#include "cubic_spline_set_kokkos.hpp"
#include "device_backend.hpp"
#include "execution_plan.hpp"
#include "family_interface.hpp"
#include "implementation_registry.hpp"
#include "mace_device_backend.hpp"
#include "mace_model_document.hpp"
#include "execution_mode.hpp"
#include "multilayer_perceptron_kokkos.hpp"
#include "multivariate_polynomial.hpp"//TODO
#include "multivariate_polynomial_kokkos.hpp"
#include "plan_candidate_space.hpp"
#include "radial_function_set_kokkos.hpp"
#include "mace_jit_cuda_plugin.hpp"
#include "mace_jit_hip_plugin.hpp"
#include "mace_jit_host_plugin.hpp"
#include "mace_jit_m0_host_plugin.hpp"
#include "mace_jit_r0_host_plugin.hpp"
#include "mace_jit_operator_module.hpp"
#include "tools_kokkos.hpp"
#include "zbl_kokkos.hpp"

struct FactorizedBlasContext;

namespace symmetrix::execution {
struct FoundationStageModuleRequest;
struct LaunchProfile;
}

namespace symmetrix::foundation_pipeline {
struct FoundationPipelineReadOnlyTables;
template <typename Precision> class FoundationPipelineCursor;
struct FoundationPipelineTopology;
struct FoundationPipelineReducedResult;
}
namespace symmetrix::spatial_tiles {
struct SpatialTileGraph;
}

// Declared topology of one evaluator's staged MH0 bundle: the qualified C128
// shape is the default and admission derives it from the loaded model. Every
// workspace, extent, and stage-loader derivation reads it, so it belongs to
// the evaluator: two models admitted in one process may declare different
// topologies, and neither may resize the other.
struct FoundationStageTopology {
    int channels = 128;
    int r0_basis = 64;
    int edge_harmonics = 16;
    int source_harmonics = 4;
    int readout_hidden = 16;
    int r1_outputs = 1280;
    // Declared edge angular shells (edge l_max + 1); edge_harmonics is its
    // square. Admission derives both from the model's declared edge l_max.
    int edge_orders = 4;
};

namespace symmetrix::execution::metal {
class MetalM0Module;
class MetalViewRegistry;
class HostMemoryMap;
class MetalR0Module;
class MetalR1Module;
}

struct ExecutionParameterGradientGroup {
    std::string name;
    std::string layout;
    std::vector<std::size_t> shape;
    std::vector<double> values;
};

struct FactorizedOperatorBenchmarkMeasurement {
    double cold_ms = 0.0;
    std::size_t warmup_count = 0;
    std::vector<double> samples_ms;
};

struct KernelLaunchProfileDiagnostic {
    std::string stage;
    std::string implementation_id;
    std::string implementation_kind;
    std::string profile_id;
    std::string selection_source;
    std::string rejection_reason;
    int default_blocks_per_compute_unit = 0;
    int active_blocks_per_compute_unit = 0;
    int persistent_blocks = 0;
    // Driver-reported resident blocks per SM for a plugin-backed stage whose
    // grid is occupancy-derived; 0 when the static grid was used.
    int resident_blocks_per_compute_unit = 0;
    // persistent_blocks / (rounds * resident wave); 1.0 means no partial
    // round was scheduled. 0 when the grid was not residency-derived.
    double wave_utilization = 0.0;
    std::vector<int> calibration_candidates;
    bool calibration_permitted = false;
};

enum class MACEModelCapability {
    alchemical,
    distributed_prepared,
    fixed_workspace,
    metal_artifact,
};

// The one refusal shared by ghost-feature graph admission and a state-policy
// pin that follows the prepare.
inline const char* foundation_ghost_feature_adjoint_reuse_message()
{
    return "MH-0 state policy 'reuse-adjoints-v1' does not support a graph "
           "whose receivers are a subset of its feature nodes: its adjoint "
           "alias cannot hold a feature-sized adjoint; leave the policy "
           "unpinned or pin 'full-retention-v1'.";
}

// Resolved tile window and graph extents of one staged launch packet
// (packet ABI 8), for the packet-view seam. `receiver_offsets` is the host
// mirror the packet build validated the window against.
struct FoundationPipelineTileWindow {
    std::int64_t nodes = 0;
    std::int64_t active_edges = 0;
    std::int64_t row_begin = 0;
    std::int64_t row_count = 0;
    std::int64_t edge_begin = 0;
    std::int64_t edge_count = 0;
    std::vector<std::int32_t> receiver_offsets;
};
// One type-grouped row tile of the staged graph (packet ABI 8): a
// contiguous run of receiver rows in the type-grouped row order, its
// compact active edge range, and its per-tile views of the inverse row
// map and the receiver offsets. Both views keep global row and edge
// indices; a node whose receiver row is outside the tile keeps -1.
struct FoundationPipelineTile {
    std::int64_t row_begin = 0;
    std::int64_t row_count = 0;
    std::int64_t edge_begin = 0;
    std::int64_t edge_count = 0;
    std::vector<std::int32_t> node_to_row;
    std::vector<std::int32_t> receiver_offsets;
};

class MACEModelCapabilityError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// True when this build includes the Apple Metal execution layer.
bool symmetrix_metal_supported();
// Whether a Metal device usable by the Metal layer is present: a GPU with
// the Metal 3 family and unified memory. Sets reason when it is not.
bool symmetrix_metal_device_ready(std::string& reason);
std::string symmetrix_metal_device_name();

// The stress fold's CUDA block width: the stress kernels launch
// foundation_stress_block_threads-thread blocks with one 32-lane warp per
// receiver row. Shared by the ordered stress fold's partials sizing and
// the workspace estimate's deterministic-route accounting.
constexpr int foundation_stress_block_threads = 128;

namespace symmetrix::spatial_tiles {
class KokkosSpatialTileSearch;
}

template <typename Precision>
class MACEKokkos {
    KokkosLiveObjectGuard kokkos_live_object_guard;

public:

// One field of the staged execution observer: a foundation-walk field copied
// into evaluator-owned host storage after the walk. `ready` is false when the
// walk did not retain the field or the byte budget could not hold it.
struct FoundationObserverField {
    std::string name;
    std::vector<std::size_t> shape;
    bool ready = false;
    std::size_t bytes = 0;
    std::vector<Precision> values;
};

MACEKokkos(std::string filename, std::string requested_head = {});
virtual ~MACEKokkos();
void set_streamed_edges(std::string mode);
std::string streamed_edges_mode() const;
void set_execution_plan_request(
    std::string algorithm, std::string profile, std::string debug_plan = {});
void resolve_execution_plan();
const symmetrix::execution::ExecutionPlanReport& execution_plan_report() const;

// --- Family adapter interface (family_interface.hpp) ------------------------
// The neutral lifecycle, capability, program-compilation, artifact, and
// diagnostic surface.  Each member delegates to the family entry point that
// already exists under its MH-0 spelling, so the interface adds no second
// execution path.
symmetrix::execution::FamilyCapabilities family_capabilities() const;
symmetrix::execution::Program compile_program() const;
std::uint64_t prepare_graph(
    int num_nodes,
    std::span<const int> node_types,
    std::span<const int> num_neigh,
    std::span<const int> neigh_indices,
    std::span<const int> neigh_types);
void prepare_geometry(
    std::uint64_t graph_generation,
    std::span<const double> reference_positions,
    std::span<const double> reference_xyz,
    std::span<const double> cell,
    std::span<const double> inverse_cell,
    std::span<const int> pbc);
void compute_prepared(
    std::uint64_t graph_generation,
    std::span<const double> xyz,
    std::span<const double> distances);
void reduce_forces(std::uint64_t graph_generation);
void reduce_stress(double volume, std::uint64_t graph_generation);
std::uint64_t graph_generation() const;
std::uint64_t geometry_generation() const;
symmetrix::execution::ArtifactReadiness load_family_artifact(
    const symmetrix::execution::ArtifactRequest& request);
bool family_artifact_ready() const;
symmetrix::execution::ArtifactReadiness family_artifact_readiness() const;
// The readiness of one artifact class, so a caller can ask about either target
// without loading anything.
symmetrix::execution::ArtifactReadiness artifact_readiness_for(
    const std::string& target) const;
symmetrix::execution::FamilyDiagnostics family_diagnostics() const;
// --- Tiered implementation registry (implementation_registry.hpp) -----------
symmetrix::execution::ImplementationRegistry
family_implementation_registry() const;
symmetrix::execution::ImplementationBindingReport family_binding_report() const;
// The implementation id the MH-0 execution path dispatches for one operator
// node of the compiled program: the module the loader selected while the path
// that owns it is in use, the generated implementation while the direct JIT
// profile is selected, and the generic implementation otherwise.  The binding
// report records this as the node's `selected_implementation_id`, so the
// report states what ran rather than what the readiness flags qualify.  It
// reads dispatch state only, never a readiness flag.
std::string dispatched_implementation_id(
    const std::string& capability_key,
    const symmetrix::execution::ImplementationBinding& planned) const;
// The execution target this instance runs on: "host" for the default host
// execution space, otherwise the accelerator backend name.
std::string family_execution_target() const;

bool supports_fused_streamed_reverse() const;
bool supports_factorized() const;
// Whether the CUDA strided-batched BLAS implementation serves the MH-0
// second-interaction contractions (A1 forward and reverse) for this instance.
// The implementation registry binds this same predicate, so the binding report
// and the dispatch cannot disagree.
bool admits_batched_a1_blas() const;
// Whether the CUDA per-output-element implementation serves the MH-0 M1
// polynomial forward for this instance: it evaluates each monomial term from
// its leaves, so it needs no scratch memory and no team cooperation.  The
// implementation registry binds this same predicate, so the binding report and
// the dispatch cannot disagree.
bool admits_m1_device_terms() const;
// Whether the CUDA fused H2 stages serve this instance: the forward evaluates
// both second-interaction contributions into one register accumulator and the
// reverse does the same for both adjoint outputs, so neither reads its output
// back from memory inside the reduction loop.  The implementation registry
// binds this same predicate, so the binding report and the dispatch cannot
// disagree.
bool admits_device_h2_stages() const;
void load_jit_cuda_plugin(
    std::string path, int persistent_blocks_per_compute_unit = 8);
void validate_model_artifact_load(std::string_view loader) const;
bool jit_cuda_plugin_ready() const;
std::string jit_cuda_plugin_path() const;
std::string jit_cuda_plugin_artifact_id() const;
void load_jit_hip_plugin(std::string path);
bool jit_hip_plugin_ready() const;
std::string jit_hip_plugin_path() const;
std::string jit_hip_plugin_artifact_id() const;
void load_jit_device_plugin(
    std::string path, int persistent_blocks_per_compute_unit = 8);
bool jit_device_plugin_ready() const;
std::string jit_device_plugin_path() const;
std::string jit_device_plugin_artifact_id() const;
void load_m0_device_module(
    std::string path, std::string schedule = "chunk32",
    int persistent_blocks_per_compute_unit = 8);
bool m0_device_module_ready() const;
std::string m0_device_module_path() const;
std::string m0_device_module_artifact_id() const;
std::string m0_device_module_schedule_name() const;
void load_m0_host_plugin(std::string path);
bool m0_host_plugin_ready() const;
std::string m0_host_plugin_path() const;
std::string m0_host_plugin_artifact_id() const;
void load_m1_device_module(
    std::string path, std::string schedule = "chunk32",
    int persistent_blocks_per_compute_unit = 8);
bool m1_device_module_ready() const;
std::string m1_device_module_path() const;
std::string m1_device_module_artifact_id() const;
void load_m1_host_plugin(std::string path);
bool m1_host_plugin_ready() const;
std::string m1_host_plugin_path() const;
std::string m1_host_plugin_artifact_id() const;
void load_r0_device_module(
    std::string path, int persistent_blocks_per_compute_unit = 8,
    bool apply_edge_weights = false,
    std::string schedule = "receiver-edge16");
bool r0_device_module_ready() const;
std::string r0_device_module_path() const;
std::string r0_device_module_artifact_id() const;
void load_r0_host_plugin(
    std::string path, bool apply_edge_weights = false,
    std::string target = "host");
bool r0_host_plugin_ready() const;
std::string r0_host_plugin_path() const;
std::string r0_host_plugin_artifact_id() const;
bool device_cuda_available() const;
std::string execution_cuda_device_name() const;
int execution_cuda_device_ordinal() const;
int execution_cuda_compute_capability() const;
int execution_cuda_multiprocessor_count() const;
int execution_cuda_warp_width() const;
int execution_cuda_runtime_version() const;
int execution_cuda_driver_version() const;
void load_jit_host_plugin(std::string path);
bool jit_host_plugin_ready() const;
// FP32 Metal execution of the R1 owners; requires a loaded host plugin.
void load_metal_r1_module(
    std::string source, int channels, int edge_harmonics,
    int source_harmonics, int output_components);
void clear_metal_r1_module();
bool metal_r1_module_ready() const;
// FP32 Metal execution of the standard R0 first interaction.
void load_metal_r0_module();
bool metal_r0_module_ready() const;
// Whether a loaded Metal module serves the stage. The Metal R0 and M1 kernels
// run inside the builtin implementations, so a generated host plugin for the
// same stage is not selected while one is loaded.
bool metal_r0_owns_dispatch() const;
bool metal_m1_owns_dispatch() const;
// FP32 Metal execution of the generated M0 product basis.
void load_metal_m0_module(
    std::string source,
    int channels,
    int input_components,
    int output_components,
    int term_count);
bool metal_m0_module_ready() const;
// FP32 Metal execution of the standard M1 contraction with the M0 kernels.
void load_metal_m1_module(
    std::string source,
    int channels,
    int input_components,
    int output_components,
    int term_count);
bool metal_m1_module_ready() const;
void set_metal_module_ready_for_testing();
// Fills the per-degree A1 layout consumed by the Metal R1 module; returns
// false when the model's A1 blocks fall outside its supported shape.
bool metal_a1_layout(void* layout) const;
bool metal_r0_reverse_admitted(int receiver_base, int edge_begin) const;
template <class ExecutionSpace, class CoordinateView>
void metal_r0_coordinate_reverse(
    const ExecutionSpace& execution_space,
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    const CoordinateView& coordinates,
    bool coordinates_are_unit,
    Kokkos::View<const double*> r);
std::map<std::string, double> metal_statistics() const;
std::string metal_r1_device_name() const;
std::string jit_host_plugin_path() const;
std::string jit_host_plugin_artifact_id() const;
void set_factorized_source_strategy(std::string strategy);
void set_direct_artifact_diagnostic(std::string code, std::string description);
void set_standard_r0_executor(std::string executor);
void set_direct_foundation(bool enabled);
void set_direct_foundation_pipeline(bool enabled);
void load_foundation_pipeline_bundle(
    const std::vector<symmetrix::execution::FoundationStageModuleRequest>& requests);
// Bundle admission body. `load_foundation_pipeline_bundle` records the
// refusal it raises in `foundation_pipeline_last_rejection_reason` before
// rethrowing, so a failed admission stays diagnosable after the rollback.
void load_foundation_pipeline_bundle_impl(
    const std::vector<symmetrix::execution::FoundationStageModuleRequest>& requests);
// Single-stage host-target module loading for stage replay and parity
// qualification on CPU builds; the production bundle stays CUDA-only.
void load_foundation_stage_module(
    const symmetrix::execution::FoundationStageModuleRequest& request);
bool direct_foundation_pipeline_requested() const;
// Tile window (packet ABI 8). Sets the window the next staged evaluation
// carries in its launch packet; negative counts mean "to the graph
// extent" and (0, -1, 0, -1) restores the full window. Validation
// happens when the packet is built.
void set_foundation_pipeline_tile_window(std::int64_t row_begin,
    std::int64_t row_count, std::int64_t edge_begin,
    std::int64_t edge_count);
// Build one launch packet over the captured graph with the requested
// window and return its resolved fields (the packet build validates and
// refuses bad windows by name).
FoundationPipelineTileWindow foundation_pipeline_tile_window(
    std::int64_t row_begin, std::int64_t row_count,
    std::int64_t edge_begin, std::int64_t edge_count,
    const bool attach_receiver_offsets = true);
// The type-grouped row tiles of the staged graph (packet ABI 8): the
// receiver rows in type-grouped order carved into consecutive runs of
// tile_rows rows, each with its compact active edge range (exactly the
// compact edges of the tile's rows) and its per-tile node_to_row and
// receiver_offsets views.
std::vector<FoundationPipelineTile> foundation_pipeline_tiles(
    std::int64_t tile_rows);
// The staged tiled walk (packet ABI 8): drive one Foundation cursor over
// the prepared graph tile by tile — every rendered stage runs once per
// type-grouped row tile inside that tile's window, and every layer
// transition (the fused GEMMs) and the finalize run once on the full
// window — then reduce the completed evaluation once. Single-layer
// field-free standard MACE only; adjoint reuse is refused by name (the
// walk requires the full-retention-v1 state policy).
symmetrix::foundation_pipeline::FoundationPipelineReducedResult
compute_tiled_foundation_pipeline_evaluation(
    const std::vector<double>& xyz, const std::vector<double>& radii,
    std::int64_t tile_rows, double volume);
// The device-view entry of the same walk: the two coordinate views are
// consumed as transient producer input with no host staging, and the walk
// leaves its results in `node_energies`, `atom_forces` and `stress_tensor`
// on the device (the host-array entry uploads, runs, fences and copies).
void run_tiled_foundation_pipeline_evaluation(
    Kokkos::View<const double*> xyz, Kokkos::View<const double*> radii,
    std::int64_t tile_rows, double volume);
// tile-v4 spatial-tile streaming (foundation-pipeline-v4-tiled):
// Tile-v4 spatial-tile streaming (Plan 3): bounded-memory execution that
// evaluates 1- and 2-layer MH0 models (standard, MACEField, and alchemical)
// using Morton-sorted spatial tiles with self-contained T-shell halos so all
// neural activations and edge-stream buffers stay bounded by tile size B
// independent of N.
struct TileV4EvaluationOptions {
    // When >= 0, [0, num_owned_atoms) are owned tile candidates and
    // [num_owned_atoms, N) are explicit halo-only ghost search candidates
    // (requiring pbc == (0, 0, 0) when ghosts are present). Default -1 treats
    // all N atoms as owned.
    int num_owned_atoms = -1;
    std::span<const double> electric_field;
    double field_volume = 0.0;
    bool compute_polarizability = false;
    bool compute_becs = false;
    double response_field_step = 1.6e-2;
    double eps0 = 8.8541878128e-12 / 1.602176634e-19 / 1e10;
    std::span<const int> atom_virtual_offsets;
    std::span<const int> virtual_types;
    std::span<const int> virtual_slots;
    std::span<const double> slot_weights;

    bool alchemical_active() const noexcept { return !atom_virtual_offsets.empty(); }
};
void set_tile_v4_options(
    bool enabled,
    std::int64_t tile_atoms,
    std::size_t memory_budget_bytes,
    double neighbor_skin = 0.0);
bool tile_v4_enabled() const { return tile_v4_plan_active; }
std::int64_t tile_v4_tile_atoms() const { return tile_v4_tile_atoms_request; }
std::size_t tile_v4_memory_budget() const { return tile_v4_memory_budget_bytes; }
symmetrix::foundation_pipeline::FoundationPipelineReducedResult
compute_tile_v4_foundation_pipeline_evaluation(
    std::span<const double> positions,
    std::span<const int> node_types,
    std::span<const double> cell,
    std::span<const int> pbc,
    std::int64_t tile_atoms,
    double volume,
    std::size_t memory_budget_bytes = 0,
    const TileV4EvaluationOptions& options = {});
std::map<std::string, std::string> tile_v4_report() const;
bool foundation_pipeline_ready() const;
std::map<std::string, std::string> foundation_pipeline_report() const;
// Exact candidate device bytes for `num_nodes` receiver rows over
// `num_feature_nodes` feature nodes and `num_edges` candidate edges, including
// retained capacity and the packed active stream: foundation-pipeline
// workspace buffer (two Phi0 slabs, A0/H1/A1/M0/Phi1 slabs and adjoints,
// scalar readout adjoint, density state, 4N doubles, the receiver row map and
// the feature-indexed inverse row map). Implemented by the foundation
// pipeline unit; fixed model tables are accounted separately by
// foundation_pipeline_fixed_table_bytes.
std::size_t foundation_pipeline_workspace_estimate(
    int num_nodes, std::size_t num_edges, int num_feature_nodes) const;
// Exact candidate device bytes for the tiled staged plan over
// `num_receivers` receiver rows: every full-size row slab the tiled walk
// fills, the row-driven stream offsets, every per-edge view of the
// compact active stream at its allocated whole-graph extent (the walk's
// cursor ensures the workspace over the full edge count), the cursor's
// per-edge geometry staging, and the row maps. The plan requires full
// retention, so the adjoint slabs are always counted as distinct.
std::size_t foundation_pipeline_workspace_estimate_tiled(
    int num_receivers) const;
// The same plan's terms for a candidate graph whose extents the caller
// names: `num_receivers` and `num_feature_nodes` are the candidate graph's
// counts, `slab_rows` is the walk's row tile and `tile_edge_bound` bounds
// any tile's listed edges. Reads no evaluator graph state, so a plan
// admission sizes a fresh request independently of the graph the evaluator
// walked last; no alchemical weights are bound before the graph exists.
std::size_t foundation_pipeline_workspace_estimate_tiled(
    int num_receivers, int num_feature_nodes,
    std::size_t slab_rows, std::size_t tile_edge_bound) const;
// The tiled plan's terms over the extents both estimators name.
std::size_t foundation_pipeline_workspace_estimate_tiled_terms(
    std::size_t receivers, std::size_t nodes, std::size_t row_capacity,
    std::size_t edges, std::size_t row_to_node, std::size_t node_to_row,
    bool alchemical_weights_bound) const;
// The candidate graph's own device bytes for the tiled staged plan over
// `num_receivers` receiver rows and `num_edges` directed edges: the node
// types, receiver degrees and receiver offsets, the source indices,
// neighbour types and edge receivers, and, for a device-built graph, the
// shift codes and the position geometry. The walk's compact-stream index
// views ride its tile and are counted by the walk's estimate, not here.
// Reads no evaluator graph state.
std::size_t foundation_pipeline_tiled_graph_bytes(
    std::size_t num_receivers, std::size_t num_edges,
    bool positions_geometry) const;
// The measured peak of the tiled walk: the allocated extents of the
// full-size row slabs and of every per-edge view of the compact active
// stream at the whole-graph edge extent, plus the cursor's per-edge
// geometry staging, the instrumentation whole-module's tiled plan report
// uses.
std::size_t foundation_pipeline_tiled_measured_workspace_bytes() const;
void set_standard_m0_executor(std::string executor);
void set_kernel_launch_policy(std::string policy);
void set_kernel_launch_profile_override(std::string profile_id, int blocks);
void set_jit_device_plugin_launch_override(std::string stage, int blocks);
void clear_kernel_launch_profile_overrides();
std::string kernel_launch_policy_name() const;
std::vector<KernelLaunchProfileDiagnostic>
kernel_launch_profile_diagnostics() const;
void set_m1_polynomial_policy(std::string policy);
void set_m1_recompute_tile_channels(int channels);
void set_m1_recompute_scratch_limit_for_testing(std::size_t bytes);
void set_mh0_state_policy(std::string policy);
void set_mh0_state_policy(std::string policy, bool pin);
void set_readout_policy(std::string policy);
void set_phi1_policy(std::string policy);
void set_edge_geometry_policy(std::string policy);
void set_harmonic_storage_policy(std::string policy);
// Internal harmonic-storage writes (bundle and consistency resets) decline
// when the caller pinned the policy through the pybind layer, so a pinned
// harmonic policy survives for the evaluator's lifetime.
void apply_harmonic_storage_policy(const char* policy);
void set_low_memory_device_memory_info_for_testing(
    std::size_t free_bytes, std::size_t total_bytes);
void set_single_layer_workspace_receiver_limit_for_testing(int receivers);
void set_dual_layer_workspace_receiver_limit_for_testing(int receivers);
void set_use_tiled_execution(bool enabled);
bool use_tiled_execution() const;
void set_low_memory(bool enabled);
void set_factorized_reverse_cache_policy(std::string policy);
void set_factorized_planner_budget_bytes(std::size_t budget_bytes);
std::string factorized_source_strategy_name() const;
std::string factorized_execution_strategy_name() const;
std::string factorized_execution_profile_name() const;
std::string factorized_derivative_signature_name() const;
std::string factorized_selected_direct_forward_executor_name() const;
std::string factorized_selected_direct_reverse_executor_name() const;
std::string standard_r0_executor_name() const;
std::string standard_r0_selected_executor_name() const;
bool direct_foundation_requested() const;
std::string standard_m0_executor_name() const;
std::string standard_m0_selected_executor_name() const;
std::string r0_implementation_name() const;
std::string r0_loader_implementation_name() const;
std::string r0_backend_name() const;
std::string r0_artifact_origin_name() const;
std::string r0_schedule_name() const;
std::string r0_profile_name() const;
void set_r0_artifact_origin(std::string origin);
std::string m0_implementation_name() const;
std::string r0_selected_module_id() const;
std::string m0_selected_module_id() const;
bool r0_supports_low_memory() const;
bool m0_supports_low_memory() const;
std::string m1_polynomial_policy_name() const;
std::string m1_polynomial_policy_request_name() const;
std::string m1_recompute_backend_name() const;
std::string m1_recompute_fallback_reason_name() const;
std::size_t m1_poly_values_active_bytes() const;
std::size_t m1_poly_values_capacity_bytes() const;
std::size_t m1_poly_adjoints_active_bytes() const;
std::size_t m1_poly_adjoints_capacity_bytes() const;
std::size_t m1_recompute_scratch_bytes() const;
std::size_t m1_recompute_scratch_limit_bytes() const;
std::string mh0_state_policy_name() const;
std::string mh0_state_policy_request_name() const;
std::string mh0_state_policy_fallback_reason_name() const;
std::size_t mh0_reused_state_bytes() const;
std::size_t mh0_auxiliary_state_bytes() const;
bool h1_m0_adjoint_ping_pong_active() const;
std::size_t h1_m0_adjoint_ping_pong_bytes() const;
bool mh0_m0_adjoint_alias_active() const;
std::size_t mh0_m0_forward_replacement_count_value() const;
std::size_t mh0_m0_adjoint_allocation_count_value() const;
std::size_t mh0_m0_alias_detach_count_value() const;
std::size_t mh0_a0_adjoint_allocation_count = 0;
std::size_t mh0_a1_adjoint_allocation_count = 0;
std::string readout_policy_name() const;
std::string phi1_policy_name() const;
std::size_t phi1_workspace_bytes() const;
std::size_t readout_workspace_bytes() const;
bool low_memory_enabled() const;
bool low_memory_requested() const;
std::string low_memory_policy_name() const;
std::string low_memory_selection_reason_name() const;
std::size_t low_memory_device_free_bytes() const;
std::size_t low_memory_device_total_bytes() const;
std::size_t low_memory_reserve_bytes() const;
std::size_t low_memory_available_bytes() const;
std::size_t low_memory_speed_estimated_bytes() const;
std::size_t low_memory_capacity_y_only_estimated_bytes() const;
std::size_t low_memory_capacity_retained_estimated_bytes() const;
std::size_t low_memory_capacity_estimated_bytes() const;
std::size_t low_memory_selected_estimated_bytes() const;
std::string execution_geometry_growth_reason_name() const;
int execution_active_receiver_count() const;
int execution_active_feature_node_count() const;
int execution_active_edge_count() const;
int execution_planned_receiver_capacity() const;
int execution_planned_feature_node_capacity() const;
int execution_planned_edge_capacity() const;
std::size_t execution_planned_capacity_bytes() const;
std::string execution_capacity_selection_reason_name() const;
std::size_t execution_result_allocation_count_value() const;
int single_layer_workspace_active_receivers() const;
int single_layer_workspace_planned_receivers() const;
int single_layer_workspace_active_edges() const;
int single_layer_workspace_planned_edges() const;
std::size_t single_layer_workspace_bytes() const;
std::size_t single_layer_workspace_bytes_per_receiver() const;
std::size_t single_layer_workspace_bytes_per_edge() const;
std::size_t single_layer_workspace_replacement_count() const;
std::size_t single_layer_workspace_reuse_count() const;
std::size_t single_layer_workspace_batch_count() const;
std::size_t single_layer_tiled_evaluation_count() const;
int dual_layer_workspace_active_receivers() const;
int dual_layer_workspace_planned_receivers() const;
int dual_layer_workspace_active_edges() const;
int dual_layer_workspace_planned_edges() const;
int dual_layer_source_segment_count() const;
std::size_t dual_layer_workspace_bytes() const;
std::size_t dual_layer_workspace_bytes_per_receiver() const;
std::size_t dual_layer_workspace_bytes_per_edge() const;
std::size_t dual_layer_schedule_bytes() const;
std::size_t dual_layer_schedule_preparation_explicit_scratch_bytes() const;
std::size_t dual_layer_workspace_replacement_count() const;
std::size_t dual_layer_workspace_reuse_count() const;
std::size_t dual_layer_workspace_batch_count() const;
std::size_t dual_layer_tiled_evaluation_count() const;
std::string edge_geometry_policy_name() const;
std::size_t compact_edge_geometry_bytes() const;
// One extent(0) per prepared graph array, read from the view metadata.
std::map<std::string, std::size_t> execution_prepared_graph_extents() const;
std::string harmonic_storage_policy_name() const;
std::string harmonic_storage_policy_request_name() const;
std::string harmonic_storage_selection_reason_name() const;
std::string harmonic_storage_fallback_reason_name() const;
std::size_t harmonic_value_bytes() const;
std::size_t harmonic_gradient_bytes() const;
std::size_t shuffled_coordinate_bytes() const;
int macefield_response_m1_recompute_tile_channels() const;
std::size_t macefield_response_m1_recompute_scratch_bytes() const;
std::size_t macefield_response_m1_recompute_scratch_limit_bytes() const;
std::string factorized_reverse_cache_policy_name() const;
std::string factorized_selected_reverse_cache_policy_name() const;
std::vector<int> factorized_retained_reverse_groups() const;
std::vector<int> factorized_recomputed_reverse_groups() const;
std::string factorized_jit_artifact_id() const;
std::string factorized_jit_contract_fingerprint() const;
std::string standard_r0_module_id() const;
int standard_r0_module_revision() const;
std::string standard_m0_module_id() const;
int standard_m0_module_revision() const;
std::size_t standard_m0_poly_values_active_bytes() const;
std::size_t standard_m0_poly_values_capacity_bytes() const;
std::size_t standard_m0_poly_adjoints_active_bytes() const;
std::size_t standard_m0_poly_adjoints_capacity_bytes() const;
std::size_t factorized_forward_coupling_workspace_bytes() const;
std::size_t factorized_reverse_coupling_workspace_bytes() const;
std::size_t factorized_prepared_r1_metadata_bytes() const;
std::size_t factorized_prepared_r1_metadata_capacity_bytes() const;
std::size_t factorized_custom_blas_launch_count() const;
std::size_t batched_a1_blas_launch_count() const {
    return batched_a1_blas_launches;
}
std::size_t m1_device_terms_launch_count() const {
    return m1_device_terms_launches;
}
std::size_t device_h2_stage_launch_count() const {
    return device_h2_stage_launches;
}
std::size_t factorized_blas_stream_bind_count() const;
std::size_t factorized_cuda_small_gemm_planned_descriptor_count() const;
std::size_t factorized_cuda_small_gemm_custom_launch_count() const;
std::size_t factorized_cuda_small_gemm_cublas_fallback_descriptor_count() const;
std::size_t factorized_cuda_small_gemm_cublas_fallback_call_count() const;
std::string factorized_cuda_small_gemm_backend() const;
void validate_graph_cardinality(
    std::size_t num_receivers,
    std::size_t num_feature_nodes,
    std::size_t num_edges) const;
std::uint64_t prepare_factorized_graph(
    int num_nodes,
    std::span<const int> node_types,
    std::span<const int> num_neigh,
    std::span<const int> neigh_indices,
    std::span<const int> neigh_types);
std::uint64_t prepare_factorized_graph(
    int num_receivers,
    int num_feature_nodes,
    std::span<const int> node_types,
    std::span<const int> num_neigh,
    std::span<const int> neigh_indices,
    std::span<const int> neigh_types);
std::uint64_t prepare_factorized_graph(
    int num_receivers,
    int num_feature_nodes,
    std::span<const int> receiver_feature_indices,
    std::span<const int> node_types,
    std::span<const int> feature_types,
    std::span<const int> num_neigh,
    std::span<const int> neigh_indices,
    std::span<const int> neigh_types);
void set_alchemical_weights(
    std::uint64_t graph_generation,
    std::span<const double> node_weights,
    std::span<const double> edge_weights);
void clear_alchemical_weights();
bool alchemical_weights_active() const;
void validate_alchemical_execution() const;
Kokkos::View<double*> alchemical_node_weights;
Kokkos::View<double*> alchemical_edge_weights;
std::uint64_t prepare_factorized_graph_device(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types);
std::pair<std::uint64_t,std::size_t> prepare_periodic_factorized_graph(
    std::span<const int> node_types,
    std::span<const double> positions,
    std::span<const double> cell,
    std::span<const double> inverse_cell,
    double neighbor_cutoff,
    std::span<const int> atom_offsets = {},
    std::span<const int> periodic = {});
std::uint64_t prepare_factorized_graph_device(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    int owned_receivers = -1);
std::uint64_t prepare_factorized_graph_device(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const int*> receiver_feature_indices,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> feature_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types);
void prepare_factorized_geometry(
    std::uint64_t graph_generation,
    std::span<const double> reference_positions,
    std::span<const double> reference_xyz,
    std::span<const double> cell,
    std::span<const double> inverse_cell,
    std::span<const int> pbc);
void update_factorized_reference_geometry(
    std::uint64_t graph_generation,
    std::span<const double> reference_positions,
    std::span<const double> reference_xyz);
void prepare_factorized_segment_geometry(
    std::uint64_t graph_generation,
    std::span<const double> reference_positions,
    std::span<const int> edge_shifts,
    std::span<const double> cells,
    bool device_shifts = false);
void update_factorized_segment_cells(
    std::uint64_t graph_generation,
    std::span<const double> cells);
void prepare_factorized_shift_geometry(
    std::uint64_t graph_generation,
    std::span<const double> reference_positions,
    std::span<const int> shifts,
    std::span<const double> cell,
    std::span<const double> inverse_cell,
    std::span<const int> pbc);
void prepare_factorized_fractional_geometry(
    std::uint64_t graph_generation,
    std::span<const double> fractional_positions,
    std::span<const double> fractional_xyz,
    std::span<const double> cell,
    std::span<const double> inverse_cell,
    std::span<const int> pbc);
void update_factorized_cell(
    std::uint64_t graph_generation,
    std::span<const double> cell,
    std::span<const double> inverse_cell);
void compute_prepared_factorized(
    std::uint64_t graph_generation,
    std::span<const double> xyz,
    std::span<const double> r);
// When images_aligned is true, the list owner has already chosen one
// periodic image per atom. Do not wrap these displacements a second time.
void compute_prepared_factorized_positions(
    std::uint64_t graph_generation,
    std::span<const double> positions, bool images_aligned = false);
void compute_prepared_factorized_positions_field(
    std::uint64_t graph_generation,
    std::span<const double> positions,
    std::span<const double> electric_field, bool images_aligned = false);
void compute_prepared_factorized_field(
    std::uint64_t graph_generation,
    std::span<const double> xyz,
    std::span<const double> r,
    std::span<const double> electric_field);
void update_prepared_factorized_positions_geometry(
    std::uint64_t graph_generation,
    std::span<const double> positions, bool images_aligned = false);
// Geometry-only companion of the positions evaluation entries: refreshes the
// displacements and publishes the positions-geometry generation for a cursor
// without evaluating.
void prepare_prepared_factorized_positions(std::span<const double> positions, bool images_aligned = false);
// Device-view twins of the prepared-geometry entries for callers whose
// positions and reference vectors already live on the execution space (the
// LAMMPS pair style). They serve the foundation pipeline's Cartesian
// non-segmented geometry only: the pipeline rebuilds its compact geometry from
// the retained reference vectors and the wrapped per-node displacements, so the
// per-edge mirror kernel the host entries run afterwards has nothing to do.
void prepare_factorized_geometry_device(
    std::uint64_t graph_generation,
    Kokkos::View<const double*> reference_positions,
    Kokkos::View<const double*> reference_xyz,
    Kokkos::View<const double*> cell,
    Kokkos::View<const double*> inverse_cell,
    Kokkos::View<const int*> pbc);
void update_prepared_factorized_positions_geometry_device(
    std::uint64_t graph_generation,
    Kokkos::View<const double*> positions);
// Finiteness probes for the prepared-positions entries, defined in the
// fast-math-exempt foundation-pipeline unit: `-ffast-math` folds
// `std::isfinite` over plain host values to a constant, so the checks must
// live where the build keeps IEEE classification intact.
bool prepared_positions_are_finite(std::span<const double> positions) const;
int count_non_finite_prepared_positions(
    Kokkos::View<const double*> positions,
    int position_count) const;
void validate_prepared_factorized_positions_geometry() const;
std::size_t execution_geometry_workspace_bytes() const;
void set_factorized_observer(bool enabled, std::size_t max_bytes);
// Copy the staged walk's retained fields into evaluator-owned host storage,
// bounded by the observer's configured byte limit.
void capture_foundation_pipeline_observer(
    std::vector<FoundationObserverField> fields);
// Host replay over the staged walk's retained slabs after the reverse pass;
// accumulates the H0 and A0 parameter-gradient groups in evaluator-owned
// storage, chained through the transpose of the q table fold.
void compute_foundation_pipeline_parameter_gradients(int num_nodes);
void set_execution_parameter_gradients(bool enabled, std::size_t max_bytes);
// Selects where the staged parameter-gradient replay computes the
// per-edge network folds: "host" is the serial host replay (the
// reference the parity tests compare against), "kokkos" runs the folds
// as Kokkos kernels on the evaluator's execution space.
void set_execution_parameter_gradient_replay(const std::string& mode);
std::uint64_t prepare_factorized_operator_benchmark(
    std::uint64_t graph_generation,
    std::span<const double> xyz,
    std::span<const double> r);
void run_factorized_operator_benchmark(
    std::uint64_t token,
    const std::string& mode);
void synchronize_factorized_operator_benchmark(std::uint64_t token);
FactorizedOperatorBenchmarkMeasurement measure_factorized_operator_benchmark(
    std::uint64_t token,
    const std::string& mode,
    std::size_t warmup_iterations,
    double warmup_ms,
    std::size_t min_samples,
    std::size_t max_samples,
    double min_sample_ms);
std::vector<Precision> factorized_operator_benchmark_radial_linear(
    std::uint64_t token) const;
void validate_factorized_operator_benchmark(std::uint64_t token) const;
ExecutionMode streamed_edges = ExecutionMode::direct;

// Basic model information
int num_elements;
int num_channels;
int num_interactions = 2;
bool single_layer_readout = false;
double r_cut;
int l_max, num_lm;
int L_max, num_LM;
Kokkos::View<int*> atomic_numbers;
Kokkos::View<double*> atomic_energies;
std::string selected_head;
std::vector<std::string> available_heads;
std::vector<int> atomic_numbers_host;
std::vector<int> active_atomic_numbers;
void prepare_active_types(std::vector<int> node_types);
void set_radial_table_cache_limits(std::size_t max_pair_bytes=256*1024*1024,
    std::size_t max_pair_entries=1024, std::size_t max_set_bytes=128*1024*1024,
    std::size_t max_set_entries=4);
nlohmann::json radial_table_cache_report() const;

// Node energies, forces, and graph stress
Kokkos::View<double*> node_energies, node_forces, atom_forces, stress_tensor;
Kokkos::View<double*> node_energies_storage, node_forces_storage;
std::size_t execution_result_allocation_count = 0;
bool single_layer_tiled_plan_active = false;
bool dual_layer_tiled_plan_active = false;
int single_layer_workspace_receiver_limit = 32768;
int single_layer_workspace_active_capacity = 0;
int single_layer_workspace_planned_capacity = 0;
int single_layer_workspace_active_edge_capacity = 0;
int single_layer_workspace_planned_edge_capacity = 0;
std::size_t single_layer_workspace_payload_bytes = 0;
std::size_t single_layer_workspace_receiver_bytes = 0;
std::size_t single_layer_workspace_edge_bytes = 0;
std::size_t single_layer_workspace_replacements = 0;
std::size_t single_layer_workspace_reuses = 0;
std::size_t single_layer_workspace_batches = 0;
std::size_t single_layer_tiled_evaluations = 0;
Kokkos::View<std::uint64_t*> single_layer_workspace_arena;
Kokkos::View<Precision***,Kokkos::LayoutRight> single_layer_workspace_a0;
Kokkos::View<Precision***,Kokkos::LayoutRight> single_layer_workspace_a0_adjoint;
Kokkos::View<Precision***,Kokkos::LayoutRight> single_layer_workspace_equivariant_a;
Kokkos::View<Precision***,Kokkos::LayoutRight> single_layer_workspace_equivariant_b;
Kokkos::View<Precision**,Kokkos::LayoutRight> single_layer_workspace_m1;
Kokkos::View<double**,Kokkos::LayoutRight> single_layer_workspace_h2;
Kokkos::View<double*> single_layer_workspace_density;
Kokkos::View<int*> single_layer_workspace_first_neigh;
Kokkos::View<int*> single_layer_workspace_neigh_types;
Kokkos::View<double*> single_layer_workspace_virial;
bool single_layer_tiled_outputs_ready = false;
// Latch the virial request per evaluation so skipped results cannot be read.
bool tiled_virial_requested = true;
bool tiled_virial_accumulated = true;
void prepare_single_layer_tiled_workspace(int num_receivers);
void bind_single_layer_tiled_workspace_batch(int active_receivers);
void prepare_single_layer_tiled_geometry(
    int receiver_begin, int receiver_count, int edge_begin, int edge_count);
void accumulate_single_layer_tiled_outputs(
    int receiver_begin, int receiver_count, int edge_begin, int edge_count);
void compute_single_layer_tiled(
    int num_receivers,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);
int dual_layer_workspace_receiver_limit = 32768;
int dual_layer_workspace_active_capacity = 0;
int dual_layer_workspace_planned_capacity = 0;
int dual_layer_workspace_active_edge_capacity = 0;
int dual_layer_workspace_planned_edge_capacity = 0;
int dual_layer_source_segments = 0;
int dual_layer_active_tile = 0;
int dual_layer_active_segment_begin = 0;
int dual_layer_active_segment_count = 0;
std::size_t dual_layer_workspace_payload_bytes = 0;
std::size_t dual_layer_workspace_receiver_bytes = 0;
std::size_t dual_layer_workspace_edge_bytes = 0;
std::size_t dual_layer_source_schedule_bytes = 0;
std::size_t dual_layer_source_schedule_preparation_explicit_scratch_bytes = 0;
std::size_t dual_layer_workspace_replacements = 0;
std::size_t dual_layer_workspace_reuses = 0;
std::size_t dual_layer_workspace_batches = 0;
std::size_t dual_layer_tiled_evaluations = 0;
Kokkos::View<std::uint64_t*> dual_layer_workspace_arena;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_a0;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_a0_adjoint;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_equivariant_a;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_equivariant_b;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_a1;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_a1_adjoint;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_workspace_phi1;
Kokkos::View<Precision**,Kokkos::LayoutRight> dual_layer_workspace_m1;
Kokkos::View<double**,Kokkos::LayoutRight> dual_layer_workspace_h2;
Kokkos::View<double*> dual_layer_workspace_density_a0;
Kokkos::View<double*> dual_layer_workspace_density_a1;
Kokkos::View<int*> dual_layer_workspace_first_neigh;
Kokkos::View<int*> dual_layer_workspace_neigh_types;
Kokkos::View<double*> dual_layer_workspace_virial;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_graph_h1;
Kokkos::View<Precision***,Kokkos::LayoutRight> dual_layer_graph_h1_adjoint;
Kokkos::View<int*> dual_layer_tile_segment_offsets;
Kokkos::View<int*> dual_layer_segment_source_ids;
Kokkos::View<int*> dual_layer_segment_edge_offsets;
Kokkos::View<int*> dual_layer_source_edges;
Kokkos::View<int*> dual_layer_edge_local_receivers;
std::vector<int> dual_layer_tile_segment_offsets_host;
void prepare_dual_layer_tiled_workspace(
    int num_receivers, int num_feature_nodes);
void bind_dual_layer_phase1_workspace(int receiver_begin, int receiver_count);
void bind_dual_layer_phase2_workspace(int receiver_begin, int receiver_count);
void bind_dual_layer_phase3_workspace(int receiver_begin, int receiver_count);
void prepare_dual_layer_tile_source_schedule_host(
    int num_receivers, int num_feature_nodes,
    const std::vector<int>& num_neigh,
    const std::vector<int>& neigh_indices);
void prepare_dual_layer_tile_source_schedule_device(
    int num_receivers, int num_feature_nodes, int num_edges);
void compute_dual_layer_tiled(
    int num_receivers,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);
void compute_dual_layer_tiled_phase1(int num_receivers);
void compute_dual_layer_tiled_phase2(int num_receivers);
void compute_dual_layer_tiled_phase3(int num_receivers);
void compute_dual_layer_tiled_phase(int num_receivers, int phase);
void compute_readout_1(
    int num_nodes, Kokkos::View<const int*> node_types,
    bool initialize_h1_adjoint);
void compute_readout_2(int num_nodes);
static constexpr int streamed_fused_max_num_LM = 16;
static constexpr int streamed_fused_max_num_paths = 16;
Kokkos::View<int*> streamed_first_neigh;
void compute_node_energies_forces(const int num_nodes,
                                  Kokkos::View<const int*> node_types,
                                  Kokkos::View<const int*> num_neigh,
                                  Kokkos::View<const int*> neigh_indices,
                                  Kokkos::View<const int*> neigh_types,
                                  Kokkos::View<const double*> xyz,
                                  Kokkos::View<const double*> r,
                                  std::uint64_t execution_graph_generation = 0);
void compute_node_energies_forces_field(const int num_nodes,
                                        Kokkos::View<const int*> node_types,
                                        Kokkos::View<const int*> num_neigh,
                                        Kokkos::View<const int*> neigh_indices,
                                        Kokkos::View<const int*> neigh_types,
                                        Kokkos::View<const double*> xyz,
                                        Kokkos::View<const double*> r,
                                        Kokkos::View<const double*> electric_field,
                                        std::uint64_t execution_graph_generation = 0);
void begin_factorized_distributed_evaluation(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    std::uint64_t execution_graph_generation);
void begin_factorized_distributed_positions_evaluation(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const double*> positions,
    std::uint64_t execution_graph_generation);
void compute_factorized_single_layer_distributed_evaluation(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    std::uint64_t execution_graph_generation);
void compute_factorized_single_layer_distributed_positions_evaluation(
    int num_receivers,
    int num_feature_nodes,
    Kokkos::View<const double*> positions,
    std::uint64_t execution_graph_generation);
void continue_factorized_distributed_evaluation(
    Kokkos::View<Precision***,Kokkos::LayoutRight> communicated_h1,
    Kokkos::View<const double*> electric_field = {});
void finish_factorized_distributed_evaluation();
void reduce_node_forces(
    int num_nodes,
    Kokkos::View<const int*> edge_receivers,
    Kokkos::View<const int*> edge_sources);
void reduce_prepared_node_forces(std::uint64_t graph_generation);
void reduce_stress(double volume, Kokkos::View<const double*> xyz);
void reduce_prepared_stress(double volume, std::uint64_t graph_generation);
void prepare_factorized_batch(
    std::uint64_t graph_generation,
    std::span<const std::int64_t> edge_offsets);
void reduce_prepared_batched_stress(
    std::span<const double> volumes,
    std::uint64_t graph_generation);

// ZBL
bool has_zbl;
ZBLKokkos zbl;

// R0
std::unique_ptr<CompactRadialModel> compact_radial_model;
// Assembled table views are immutable and may be rebound to another graph.
// Their shared Kokkos allocations stay alive until both the active state and
// the bounded cache release them.
struct ActiveRadialTableSet {
    Kokkos::View<const Precision****,Kokkos::LayoutRight> r0;
    RadialFunctionSetKokkos<Precision> r1;
    RadialFunctionSetKokkos<double> a0, a1;
    Kokkos::View<int*> type_map;

    std::size_t bytes() const {
        const auto radial_bytes = [](const auto& radial, std::size_t scalar_bytes) {
            return radial.edge_type_count() > 0
                ? static_cast<std::size_t>(radial.edge_type_count())
                    *radial.interval_count()*4*radial.function_count()*scalar_bytes
                : 0;
        };
        return r0.span()*sizeof(Precision)+type_map.span()*sizeof(int)
            +radial_bytes(r1, sizeof(Precision))+radial_bytes(a0, sizeof(double))
            +radial_bytes(a1, sizeof(double));
    }
};
struct FoundationRadialTableSet {
    Kokkos::View<Precision*> r0, r1, q, q_trans;

    std::size_t bytes() const {
        return sizeof(Precision)*(r0.span()+r1.span()+q.span()+q_trans.span());
    }
};
enum class RadialTableSetKind { active, foundation };
using RadialTableSetKey = std::pair<RadialTableSetKind, std::vector<int>>;
using RadialTableSet = std::variant<ActiveRadialTableSet, FoundationRadialTableSet>;
RadialTableCache<RadialTableSetKey, RadialTableSet> radial_table_set_cache{
    128u*1024u*1024u, 4};
std::vector<int> active_types;
Kokkos::View<int*> type_to_active;
int num_active_types = 0;
std::vector<double> H0_weights_host;
std::vector<std::vector<std::vector<double>>> A0_weights_host;
double R0_spline_h;
double R0_spline_min = 0.0;
Kokkos::View<const Precision****,Kokkos::LayoutRight> R0_spline_coefficients;
Kokkos::View<Precision**,Kokkos::LayoutRight> R0, R0_deriv;
bool standard_r0_has_model_contract = false;
enum class R0Implementation {
    generic,
    builtin,
    device_module,
    host_plugin,
};
enum class StandardR0Executor {
    automatic,
    v1,
    v2_receiver,
    v2_edge16,
    v2_edge32,
};
StandardR0Executor standard_r0_executor = StandardR0Executor::automatic;
bool direct_foundation_enabled = false;
bool direct_foundation_pipeline_enabled = false;
bool foundation_pipeline_module_ready = false;
FoundationStageTopology foundation_stage_topology{};
// Advances on bundle load and active-table refresh; cursors validate against
// it before every launch because fixed-table views may be reallocated.
std::uint64_t foundation_pipeline_table_generation = 0;
std::array<std::unique_ptr<symmetrix::execution::OperatorModule>,9>
    foundation_pipeline_modules;
// The loaded stage modules' artifact ids (stage:variant, the identity the
// bundle manifest records) answer the deterministic selection. Slots 8
// and 6 are the reverse radial stages r0_reverse and r1_reverse; each is
// named once, here, and the finalize, the ordered stress fold and the
// staged distributed begin read the selection through these accessors
// instead of spelling the ids again.
std::string_view foundation_pipeline_loaded_artifact(const int stage) const {
    const auto& module = foundation_pipeline_modules[stage];
    if (module == nullptr || !static_cast<bool>(module))
        return {};
    return module->artifact_id();
}
bool foundation_pipeline_r1_deterministic_loaded() const {
    return foundation_pipeline_loaded_artifact(6)
        == "r1_reverse:deterministic";
}
bool foundation_pipeline_deterministic_variant_loaded() const {
    return foundation_pipeline_loaded_artifact(8)
            == "r0_reverse:deterministic"
        || foundation_pipeline_r1_deterministic_loaded();
}
std::string foundation_pipeline_bundle_manifest;
std::string foundation_pipeline_payload_json;
// Raw SHA-256 of the constructor's model file bytes.
std::string model_file_sha256;
std::vector<double> foundation_readout_h2_m1_weights;
std::vector<double> foundation_readout_mlp_weights_1;
std::vector<double> foundation_readout_mlp_weights_2;
double foundation_readout_mlp_scale = 1.0;
std::string foundation_pipeline_plan_id = "foundation-pipeline-v2-active-csr";
std::size_t foundation_pipeline_workspace_capacity_nodes = 0;
std::size_t foundation_pipeline_workspace_capacity_edges = 0;
std::size_t foundation_pipeline_workspace_bytes = 0;
std::size_t foundation_pipeline_launch_count = 0;
std::size_t foundation_pipeline_stage_launch_count = 0;
std::string foundation_pipeline_last_rejection_reason;
// The tiled staged plan (foundation-pipeline-v3-tiled) is selected only
// by an explicit request; the flag is the one source of that selection
// and both the plan report and the candidate list read it.
bool foundation_pipeline_tiled_plan_active = false;
// tile-v4 spatial-tile streaming state and last-evaluation diagnostics.
struct TileV4RuntimeState;
std::shared_ptr<TileV4RuntimeState> tile_v4_state;
Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> tile_v4_active_edge_count_host;
bool foundation_tile_v4_active = false;
bool foundation_tile_v4_tile_has_skin = false;
bool tile_v4_workspace_owned = false;
std::int64_t tile_v4_workspace_tile_atoms = 0;
std::size_t tile_v4_workspace_budget = 0;
bool tile_v4_workspace_reuse_adjoints = false;
bool tile_v4_plan_active = false;
std::int64_t tile_v4_tile_atoms_request = 0;
std::size_t tile_v4_memory_budget_bytes = 0;
double tile_v4_neighbor_skin = 0.0;
std::string tile_v4_spatial_search_backend = "host";
std::size_t tile_v4_last_system_atoms = 0;
std::int64_t tile_v4_last_tile_atoms = 0;
std::size_t tile_v4_last_tile_count = 0;
std::size_t tile_v4_last_max_tile_owned = 0;
std::size_t tile_v4_last_max_tile_active_nodes = 0;
std::size_t tile_v4_last_max_tile_feature_nodes = 0;
std::size_t tile_v4_last_max_tile_edges = 0;
std::size_t tile_v4_last_workspace_peak_bytes = 0;
std::size_t tile_v4_last_persistent_bytes = 0;
std::size_t tile_v4_topology_cache_hits = 0;
std::size_t tile_v4_topology_cache_misses = 0;
// True for a graph prepared while that plan was selected: it carries only
// the arrays the staged tiled walk reads, so whole-module entries must not
// evaluate it.
bool factorized_prepared_graph_staged_tiled = false;
bool prepared_graph_staged_tiled() const;
void require_whole_module_graph() const;

Kokkos::View<int*> foundation_pipeline_row_to_node;
Kokkos::View<int*> foundation_pipeline_node_to_row;
// Staged distributed protocol state. A field-free two-layer graph whose
// feature nodes outnumber its receivers runs only through the three
// distributed entries, which pause the ordinary cursor after
// `gemm_h1_forward` and after `r1_reverse`.
enum class FoundationDistributedPhase { idle, prefix_complete, middle_complete };
FoundationDistributedPhase foundation_distributed_phase =
    FoundationDistributedPhase::idle;
// True from a distributed begin until the protocol finishes or is reset:
// the three phases are the one place the entries themselves reach the
// single-cursor refusal, so the window spans every phase of the walk.
bool foundation_distributed_begin_active = false;
// The tiled three-phase protocol's own state machine: the two-layer tiled
// walk split around the H1 exchange. It keeps its own phase and graph token
// so a graph prepared while the protocol is paused is refused by the
// entries' stale-graph check -- the graph preparation itself only knows the
// untiled protocol's phase.
enum class FoundationTiledDistributedPhase {
    idle,
    prefix_complete,
    middle_complete,
};
FoundationTiledDistributedPhase foundation_tiled_distributed_phase =
    FoundationTiledDistributedPhase::idle;
// The protocol's carved row tiles, the fold volume it keeps, and the
// capacities its begin published: a failed or abandoned protocol restores
// the evaluator exactly as it was.
std::vector<FoundationPipelineTile> foundation_tiled_distributed_tiles;
double foundation_tiled_distributed_volume = 0.0;
std::uint64_t foundation_tiled_distributed_graph_generation = 0;
std::size_t foundation_tiled_distributed_previous_row_capacity = 0;
std::size_t foundation_tiled_distributed_previous_edge_capacity = 0;
// True once the begin published the tile capacities (so reset restores
// them) and false again when the protocol completes with them published as
// the walk left them. True while an admitted graph carries no rows: the
// phases advance without kernels.
bool foundation_tiled_distributed_published = false;
bool foundation_tiled_distributed_empty = false;
Kokkos::View<int*> foundation_pipeline_phi_offsets;
Kokkos::View<int*> foundation_pipeline_phi_paths;
Kokkos::View<int*> foundation_pipeline_r1_term_offsets;
Kokkos::View<int*> foundation_pipeline_r1_term_lm1;
Kokkos::View<int*> foundation_pipeline_r1_term_lm2;
Kokkos::View<int*> foundation_pipeline_r1_term_path;
Kokkos::View<Precision*> foundation_pipeline_r1_term_coefficients;
Kokkos::View<Precision*> foundation_pipeline_r0_basis_coefficients;
Kokkos::View<Precision*> foundation_pipeline_r1_coefficients;
Kokkos::View<Precision*> foundation_pipeline_m0_weights;
Kokkos::View<Precision*> foundation_pipeline_m1_weights;
Kokkos::View<Precision*> foundation_pipeline_readout_m0;
Kokkos::View<Precision*> foundation_pipeline_readout_m1;
Kokkos::View<Precision*> foundation_pipeline_readout_hidden_m0;
Kokkos::View<Precision*> foundation_pipeline_q;
Kokkos::View<Precision*> foundation_pipeline_q_trans;
Kokkos::View<double*> foundation_pipeline_readout_linear;
Kokkos::View<double*> foundation_pipeline_readout_bias;
Kokkos::View<double*> foundation_pipeline_readout_last;
Kokkos::View<double*> foundation_pipeline_atomic_energies;

Kokkos::View<Precision*> foundation_pipeline_phi0;
Kokkos::View<Precision*> foundation_pipeline_a0;
Kokkos::View<Precision*> foundation_pipeline_m0;
Kokkos::View<Precision*> foundation_pipeline_h1;
Kokkos::View<Precision*> foundation_pipeline_phi1;
Kokkos::View<Precision*> foundation_pipeline_a1;
Kokkos::View<Precision*> foundation_pipeline_m1;
Kokkos::View<Precision*> foundation_pipeline_phi0_adj;
Kokkos::View<Precision*> foundation_pipeline_a0_adj;
Kokkos::View<Precision*> foundation_pipeline_m0_adj;
Kokkos::View<Precision*> foundation_pipeline_h1_adj;
Kokkos::View<Precision*> foundation_pipeline_phi1_adj;
Kokkos::View<Precision*> foundation_pipeline_a1_adj;
Kokkos::View<Precision*> foundation_pipeline_m1_adj;
Kokkos::View<Precision*> foundation_pipeline_m0_scalar_adj;
// The two-layer tiled walk's per-tile carry of the readout's skip seed:
// the readout (phase B) writes the tile's rows of `m0_scalar_adj`, the
// first layer's reverse (phase C) reads them, and this graph-sized carry
// keeps every tile's rows across the phase boundary. Allocated only on
// the tiled two-layer plan; empty everywhere else.
Kokkos::View<Precision*> foundation_pipeline_m0_scalar_adj_carry;
// MACEField staged H1 composition, allocated only when the model couples an
// electric field. The forward route splits the field-free fused C = P*U leg
// into S0 = M0*P_l (`h1_pre_field`), S1 = S0 + field
// (`h1_pre_linear_up`, whose slab 0 is the readout input) and
// S2 = S1*U_l (`foundation_pipeline_h1`). The reverse route writes the
// linear-up adjoint S1_adj (`h1_pre_adj`, which also receives the readout
// scalar adjoint) and then the field adjoint S0_adj
// (`h1_pre_product_adj`, consumed by the product reverse) into distinct
// buffers: the field kernels forbid in-place operation.
Kokkos::View<Precision*> foundation_pipeline_h1_pre_field;
Kokkos::View<Precision*> foundation_pipeline_h1_pre_linear_up;
Kokkos::View<Precision*> foundation_pipeline_h1_pre_adj;
Kokkos::View<Precision*> foundation_pipeline_h1_pre_product_adj;
// Per-compiled-path channel GEMM temps for the staged field H1 legs: the
// forward S0 slab product Z_p = S0(l_in) @ M_p (reused as the reverse GEMM
// product once the field-adjoint reduce has consumed it), the reverse
// angular-mix temp adj_Z_p, and the per-path field adjoint partials the
// fixed-range reduce writes before their final sum. Each path owns
// capacity_nodes*(2*L_max+1)*channels floats at offset path*that stride; the
// path's own rows are node-major within its region.
Kokkos::View<Precision*> foundation_pipeline_field_z;
Kokkos::View<Precision*> foundation_pipeline_field_adj_z;
Kokkos::View<double*> foundation_pipeline_field_adjoint_partial;
Kokkos::View<double*> foundation_pipeline_field_row_adj;
Kokkos::View<double*> foundation_pipeline_segmented_field_adj;
Kokkos::View<Precision*> foundation_pipeline_density_dot0;
Kokkos::View<Precision*> foundation_pipeline_density_dot1;
Kokkos::View<Precision*> foundation_pipeline_inverse_density0;
Kokkos::View<Precision*> foundation_pipeline_inverse_density1;
std::size_t foundation_pipeline_phi_components_per_node = 0;
std::vector<int> foundation_pipeline_row_group_offsets;
std::vector<int> foundation_pipeline_row_group_types;
std::uint64_t foundation_pipeline_graph_generation = 0;
// Tile window (packet ABI 8) for the staged walk: the rows and compact
// edges the next evaluation covers. Negative counts mean "to the graph
// extent"; the defaults are the full window, which reproduces the untiled
// arithmetic and launch order bitwise. The window is one-shot: it is
// resolved and validated when each launch packet is built, the evaluation
// that carried it restores the full window at its finalize, and a
// graph-state rebuild clears it, so no window survives into a later
// evaluation.
std::int64_t foundation_pipeline_tile_row_begin = 0;
std::int64_t foundation_pipeline_tile_row_count = -1;
std::int64_t foundation_pipeline_tile_edge_begin = 0;
std::int64_t foundation_pipeline_tile_edge_count = -1;
// The tiled plan's per-edge stream bound: the largest tile's edge count,
// computed on the host at the tile carving. The per-edge views of the
// compact active stream are allocated to it, so the stream's memory is
// bounded by the tile and not by the graph. Zero means no carving has run
// (the untiled plan and every pre-evaluation estimate).
std::size_t foundation_pipeline_tile_edge_capacity = 0;
// The tiled plan's row-slab bound: the largest tile's row count, published
// at the same carving. The workspace's row slabs are allocated at it and a
// caller that asks for the graph's node count (the cursor contract) is
// clamped to it while it is set, so an observer or a later cursor step of a
// finished walk keeps the tile allocation. Zero means no carving has run;
// an untiled full-window stream build clears it beside the edge capacity.
std::size_t foundation_pipeline_tile_row_capacity = 0;
// The largest row count the workspace allocation branch has ever sized the
// row slabs at since this evaluator's construction: the graph's rows on the
// untiled route, the tile under a tiled plan. It never resets -- a rebuilt
// graph that fits the tile keeps the earlier graph's figure -- and the
// report publishes it as workspace_rows_high_water, the evidence that a
// tiled walk's first allocation was the tile and not the graph.
std::size_t foundation_pipeline_workspace_rows_high_water = 0;
// The largest per-edge extent the allocation has ever given the compact
// stream's views since this evaluator's construction: the graph's edges on
// the untiled route, the carving's largest tile under a tiled plan (the
// cursor's first allocation takes none). The report publishes it as
// workspace_edges_high_water, the evidence that no graph-extent per-edge
// transient precedes the carving.
std::size_t foundation_pipeline_workspace_edges_high_water = 0;
// The host copy of the graph's whole-graph compact edge count, published
// once when the stream's count/scan kernels run. Every launch packet reads
// it instead of copying receiver_offsets to the host per call.
std::int64_t foundation_pipeline_active_compact_edges = 0;
// The graph generation whose count/scan/receiver-offset kernels have run for
// the current tiled walk (produced by the carving's empty-window call and
// reused by each tile's fill within that same evaluation), plus a monotonic
// counter bumped on every offset build so declared-window host mirrors refresh
// whenever active edges are re-classified on a reused candidate graph.
std::uint64_t foundation_pipeline_stream_offsets_generation = 0;
std::uint64_t foundation_pipeline_stream_offsets_epoch = 0;
// The tiled walk's own markers: `tile_carving` marks the empty-window call
// that produces the offsets (so it allocates no per-edge storage before the
// capacity is known), and `tiled_walk_folds` marks that the walk folded each
// tile's forces and stress itself (the finalize then keeps only its
// bookkeeping).
bool foundation_pipeline_tile_carving = false;
bool foundation_pipeline_tiled_walk_folds = false;
// Test-only fault injection: makes the active-stream build throw at its
// entry, where the carve's marker is set, so a failing carve exercises the
// capacity guard's restore.
bool foundation_pipeline_stream_failure_injected = false;
// The served window's receiver offsets (row_count+1 ints, the tile's own
// slice of the graph offsets) — the mirror a carved tile window's packet
// build validates the window against. A declared window on the regular
// route leaves it empty (the setter clears it) and is served the graph
// mirror below instead.
std::vector<std::int32_t> foundation_pipeline_tile_offsets_host;
// The graph's own receiver offsets on the host, served to a declared
// window's packet build when no carving published a tile slice (the
// regular route's seam). Cached per stream-offsets generation so the
// copy and fence are once per evaluation, not per launch.
std::vector<std::int32_t> foundation_pipeline_graph_offsets_host;
std::uint64_t foundation_pipeline_graph_offsets_generation = 0;
// Per-evaluation foundation-active compact edge stream, produced once per C
// evaluation by prepare_foundation_pipeline_active_stream and consumed by
// ZBL, density, the generated stages and the force/stress reducers. Indexed
// by pipeline row; within a row the stream's edge order is an
// implementation detail of the fill kernel that no consumer relies on
// (the source-row index below lists each row's edges ascending by its own
// insertion sort). Capacity is the retained candidate capacity; the
// active count stays device-only.
Kokkos::View<int*> foundation_pipeline_receiver_offsets;
Kokkos::View<int*> foundation_pipeline_neighbor_offsets;
Kokkos::View<int*> foundation_pipeline_active_neigh_indices;
Kokkos::View<int*> foundation_pipeline_source_rows;
// Source-row index over the compact stream, built — only when a
// deterministic reverse variant is loaded, the same selection the
// finalize and the ordered stress fold read — by the same guarded
// preparation that fills
// foundation_pipeline_source_rows and valid exactly as long as it is:
// nodes+1 exclusive prefix of the per-source-row edge counts, and
// foundation_pipeline_source_row_edges lists, within each row, that row's
// compact edges in ascending index order — an order that depends only on
// the graph. The deterministic r1_reverse device variant receives both as
// kernel arguments after the packet.
Kokkos::View<int*> foundation_pipeline_source_row_offsets;
Kokkos::View<int*> foundation_pipeline_source_row_edges;
// Grow-only scatter cursors over the source-row index: each deterministic
// build copies the offsets into this member's prefix and consumes it with
// atomics, so the steady state allocates nothing per call.
Kokkos::View<int*> foundation_pipeline_source_row_cursors;
// Scratch for the deterministic stress fold's first launch: one row of
// nine folded slot sums per 128-thread stress block, written by that
// block and folded in block order by the second launch. Sized on demand
// in reduce_foundation_pipeline_stress; the default stress kernel never
// touches it.
Kokkos::View<double*> foundation_pipeline_stress_block_partials;
// Cached FP32 workspaces used on no-native-FP64 targets (e.g. gfx928) to avoid
// per-edge software-emulated FP64 in FP32 foundation-pipeline evaluations.
Kokkos::View<float*> foundation_pipeline_stress_block_partials_f32;
Kokkos::View<float*> foundation_pipeline_atom_forces_f32;
Kokkos::View<float*> foundation_pipeline_reference_xyz_f32;
std::uint64_t foundation_pipeline_reference_xyz_f32_generation = 0;
Kokkos::View<float*> foundation_pipeline_displacements_f32;
Kokkos::View<float*> foundation_pipeline_cell_f32;
Kokkos::View<float*> foundation_pipeline_a0_density_coeffs_f32;
const double* foundation_pipeline_a0_density_coeffs_source = nullptr;
int foundation_pipeline_a0_density_intervals_f32 = 0;
Kokkos::View<float*> foundation_pipeline_a1_density_coeffs_f32;
const double* foundation_pipeline_a1_density_coeffs_source = nullptr;
int foundation_pipeline_a1_density_intervals_f32 = 0;
// Monotonic atom offsets [0..num_nodes] for segmented foundation stress
// reductions over joined batches; cached per (graph_generation, contents).
Kokkos::View<std::int64_t*> foundation_pipeline_batch_atom_offsets;
std::vector<std::int64_t> foundation_pipeline_batch_atom_offsets_host;
std::uint64_t foundation_pipeline_batch_atom_offsets_generation = 0;
// Internal packed-edge adapter metadata.  One entry per compact edge, owned
// by the active-stream workspace and valid exactly while
// foundation_pipeline_active_stream_valid is true.  The stream's receiver
// offsets, source rows, and original-edge identities remain authoritative;
// this view only makes the receiver-contiguous order explicit for the
// experimental packed-edge reverse consumer.
Kokkos::View<int*> foundation_pipeline_packed_edge_receivers;
Kokkos::View<int*> foundation_pipeline_pair_types;
Kokkos::View<int*> foundation_pipeline_original_edges;
Kokkos::View<Precision*> foundation_pipeline_geometry;
Kokkos::View<int*> foundation_pipeline_r0_spline_intervals;
Kokkos::View<Precision*> foundation_pipeline_r0_spline_coordinates;
Kokkos::View<int*> foundation_pipeline_r1_spline_intervals;
Kokkos::View<Precision*> foundation_pipeline_r1_spline_coordinates;
// Alchemical weights gathered to the compact stream while weights are
// active: one per compact edge (aligned through original_edges) and one per
// pipeline row. Empty for an unweighted evaluator, which publishes null
// packet pointers (unity).
Kokkos::View<double*> foundation_pipeline_edge_weights;
Kokkos::View<double*> foundation_pipeline_node_weights;
Kokkos::View<Precision*> foundation_pipeline_directed_forces;
// Parameter-gradient replay scratch on the execution space, allocated
// only while the replay mode is "kokkos": the compact edges grouped by
// R0 coefficient cell (pair type, interval) with each cell's edges in
// compact edge order (cell_edges), the per-edge flattened
// (row, source species) segment that locates the edge's phi0 adjoint
// block, and the R0 coefficient adjoint table the fold kernel writes
// once per cell. The edge-sized views keep capacity and grow with the
// compact edge stream; the host replay leaves all three empty.
Kokkos::View<int*> foundation_pipeline_r0_gradient_cell_edges;
Kokkos::View<int*> foundation_pipeline_r0_gradient_edge_segments;
Kokkos::View<double*> foundation_pipeline_r0_gradient_coefficient_adjoints;
// The R0 fold's fixed-order chunk reduce over its coefficient cells: the
// chunk lists of foundation_pipeline_gradient_fold_chunk_edges
// consecutive cell slots (chunk_begins/chunk_ends, one half-open slot
// range per chunk item), the cell_count+1 chunk-item offsets per cell,
// and the chunk partials each item's work item alone writes
// (chunk_count*4*r0_functions doubles, one per cubic order and basis
// function). The combine reads the cell's partials in ascending item
// order and writes the coefficient adjoint table once; no atomicAdd
// reaches a coefficient table or the partials table. The same growth and
// admission rules as the R0 views above.
Kokkos::View<int*> foundation_pipeline_r0_gradient_chunk_begins;
Kokkos::View<int*> foundation_pipeline_r0_gradient_chunk_ends;
Kokkos::View<int*> foundation_pipeline_r0_gradient_cell_chunk_offsets;
Kokkos::View<double*> foundation_pipeline_r0_gradient_chunk_partials;
// The R1 fold's grouping views: the compact edges grouped by R1
// coefficient cell (pair type, R1 interval) with each cell's edges in
// compact edge order (cell_edges), the
// per-edge receiver row that locates the edge's phi1 adjoint block, the
// R1 term table the host prepares once per node count and the kernel
// reads on the execution space as r1_term_stride = 9 doubles per term (lm1,
// path, coefficient, phi1_slab, phi1_row_stride, phi1_lme_local,
// h1_slab, h1_row_stride, h1_m), and the R1 coefficient adjoint table
// the fold kernel writes once per cell. The same growth and admission
// rules as the R0 views.
Kokkos::View<int*> foundation_pipeline_r1_gradient_cell_edges;
Kokkos::View<int*> foundation_pipeline_r1_gradient_edge_rows;
Kokkos::View<double*> foundation_pipeline_r1_gradient_terms;
Kokkos::View<double*> foundation_pipeline_r1_gradient_coefficient_adjoints;
// The R1 fold's fixed-order chunk reduce over its coefficient cells: the
// chunk lists of foundation_pipeline_gradient_fold_chunk_edges
// consecutive cell slots (chunk_begins/chunk_ends, one half-open slot
// range per chunk item), the cell_count+1 chunk-item offsets per cell,
// and the chunk partials each item's work item alone writes
// (chunk_count*4*r1_functions doubles, one per cubic order and table
// function). The combine reads the cell's partials in ascending item
// order and writes the coefficient adjoint table once; no atomicAdd
// reaches a coefficient table or the partials table. The same growth and
// admission rules as the R1 views above.
Kokkos::View<int*> foundation_pipeline_r1_gradient_chunk_begins;
Kokkos::View<int*> foundation_pipeline_r1_gradient_chunk_ends;
Kokkos::View<int*> foundation_pipeline_r1_gradient_cell_chunk_offsets;
Kokkos::View<double*> foundation_pipeline_r1_gradient_chunk_partials;
// The gradient replay's retained device scratch: the double copies of the
// phi0/a0_adj and phi1/a1_adj slabs the dQ/A1 transposed GEMMs contract,
// and the transposed products those GEMMs write. The host replay leaves
// them empty; the kokkos replay grows them with their sources like the
// views above, uses the first extent elements it needs and never reads
// beyond them. They live on the execution space's memory, outside the
// host-bytes admission, like the double copies they are.
Kokkos::View<double*> foundation_pipeline_gradient_phi0_double;
Kokkos::View<double*> foundation_pipeline_gradient_a0_adj_trans;
Kokkos::View<double*> foundation_pipeline_gradient_dq_trans;
Kokkos::View<double*> foundation_pipeline_gradient_phi1_double;
Kokkos::View<double*> foundation_pipeline_gradient_a1_adj_trans;
Kokkos::View<double*> foundation_pipeline_gradient_a1_gradient_trans;
// The Phi1 expansion tables the R1 gradient term build reads: model
// constants, so their host mirrors are taken once per table load instead
// of once per replay, and retaken when a load replaces the tables.
std::vector<int> foundation_pipeline_gradient_phi1_lme_host;
std::vector<int> foundation_pipeline_gradient_phi1_lelm1lm2_host;
std::vector<Precision> foundation_pipeline_gradient_phi1_clebsch_gordan_host;
std::vector<int> foundation_pipeline_gradient_phi1_lm1_host;
std::vector<int> foundation_pipeline_gradient_phi1_lm2_host;
std::vector<int> foundation_pipeline_gradient_phi1_lel1l2_host;
std::vector<int> foundation_pipeline_gradient_phi1_l_host;
const void* foundation_pipeline_gradient_phi1_tables_identity = nullptr;
// The chain after the fold and the projection adjoint as products: the
// dQ adjoint and the model's A0/H0/projection factors the GEMMs contract,
// the transposed dQ copy and the two product tables they write, and the
// scaled deltas the elementwise pass produces. Grown and retained like the
// views above, on the execution space's memory and outside the host-bytes
// admission; the host replay keeps and uses them too, because the host
// BLAS arm reads the same products.
Kokkos::View<double*> foundation_pipeline_gradient_chain_dq;
Kokkos::View<double*> foundation_pipeline_gradient_chain_dq_transposed;
Kokkos::View<double*> foundation_pipeline_gradient_chain_a0;
Kokkos::View<double*> foundation_pipeline_gradient_chain_h0;
Kokkos::View<double*> foundation_pipeline_gradient_chain_projection;
Kokkos::View<double*> foundation_pipeline_gradient_chain_products;
Kokkos::View<double*> foundation_pipeline_gradient_chain_projection_products;
Kokkos::View<double*> foundation_pipeline_gradient_chain_a0_delta;
Kokkos::View<double*> foundation_pipeline_gradient_chain_h0_delta;
Kokkos::View<double*> foundation_pipeline_gradient_chain_projection_delta;
// The R0 radial tables the chain's projection factor reads: atom-position
// independent, so one materialization per species pair per model load,
// owned by the evaluator rather than the model object. Keyed by the pair;
// the model identity beside it clears the table when a load replaces the
// compact radial model.
std::map<std::pair<int,int>, FactorizedRadialData>
    foundation_pipeline_gradient_factorized_r0;
const void* foundation_pipeline_gradient_factorized_r0_model = nullptr;
// The compact networks' forward state at every spline node, per species
// pair: model constants, so the R0/R1 reverses read the activations once
// per pair per model load instead of repeating each node's forward pass.
// Keyed by the network and the pair; the model identity beside it clears
// the cache when a load replaces the compact radial model.
std::map<std::pair<std::string,std::pair<int,int>>,
    CompactRadialNetworkActivations>
    foundation_pipeline_gradient_network_activations;
const void* foundation_pipeline_gradient_network_activations_model = nullptr;
// One R1 gradient fold term: the table lookups and the slab strides the
// fold reads for one term. The slab offsets scale with the logical node
// count, so the cached term table is rebuilt when the node count or the
// active-species path counts change; the rest of each entry is a model
// constant.
struct FoundationR1GradientTerm {
    int lm1;
    int lm2;
    std::size_t path;
    double coefficient;
    std::size_t phi1_slab;
    std::size_t phi1_row_stride;
    std::size_t phi1_lme_local;
    std::size_t h1_slab;
    std::size_t h1_row_stride;
    std::size_t h1_m;
};
std::vector<FoundationR1GradientTerm> foundation_pipeline_gradient_r1_terms;
std::array<std::size_t, 4> foundation_pipeline_gradient_r1_terms_paths{};
int foundation_pipeline_gradient_r1_terms_nodes = -1;
bool foundation_pipeline_gradient_r1_terms_valid = false;
// Transient count/cursor scratch for the producer scan; retained capacity.
Kokkos::View<int*> foundation_pipeline_active_counts;
// Host-side epochs: geometry_epoch advances once per producer build,
// completed_epoch records the epoch consumed by the last completed
// evaluation, and the reducers reject mismatches as stale geometry.
std::size_t foundation_pipeline_active_stream_builds = 0;
std::uint64_t foundation_pipeline_active_epoch = 0;
std::uint64_t foundation_pipeline_active_completed_epoch = 0;
std::uint64_t foundation_pipeline_active_stream_generation = 0;
bool foundation_pipeline_active_stream_valid = false;
// Set by the prepared-positions evaluation entry after it refreshed the
// retained reference/displacement geometry for the current graph token and
// cleared by every evaluation start; tells the producer that this
// evaluation's coordinates come from the retained double geometry state
// rather than caller-supplied explicit xyz/r views.
std::uint64_t foundation_pipeline_positions_geometry_generation = 0;
// Active species set the fixed pipeline tables (Q and radial pair
// coefficients) were last built for; compared against active_types to
// rebuild tables when the active species set changes.
std::vector<int> foundation_pipeline_active_types_host;

void ensure_foundation_pipeline_workspace(int num_nodes, int num_edges);
void prepare_foundation_pipeline_graph_state();
// Device count/scan/fill building the receiver-major foundation-cutoff-active
// compact edge stream for one C evaluation: strict transient double cutoff
// classification from the entry-path geometry sources, packed float
// geometry, spline interval/local metadata computed pre-cast in double, and
// source row / symmetric pair / original candidate identities. Runs after
// either prepared-position geometry entry point and before C ZBL. In
// prepared-positions mode the double geometry is recomputed from the
// retained reference/displacement state; otherwise the caller's explicit
// xyz/r views are consumed as transient producer input.
// The count, scan and receiver-offset kernels are whole-graph and run once
// per graph generation; the fill runs for the window's rows with tile-local
// cursors from zero while every stored identity stays global. A zero
// row_count is an empty window (the counts the carving needs, no fill).
void prepare_foundation_pipeline_active_stream(
    int num_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    bool positions_geometry,
    std::int64_t row_begin = 0,
    std::int64_t row_count = -1);
// Reallocates the compact stream's per-edge views to the tile capacity and
// publishes it as the workspace's edge capacity (the tiled walk calls it
// once, after the carving, before the first tile's fill).
void shrink_foundation_pipeline_edge_stream(std::size_t capacity);
// Allocates and zeroes the tiled walk's once-only reduction buffers
// (atom_forces and the stress tensor) before the first tile; each tile's
// pass then folds its forces and stress into them.
void begin_foundation_pipeline_tiled_folds();
// Which parts of one tile's fold run: the two-layer walk folds each phase
// separately -- `forces` scatters only what ZBL assigned (phase A), while
// `density_a1` and `density_a0` run one density-reverse arm each beside
// the scatter (phases B and C); `all` is the single-layer walk's one fold
// after the tile's whole pass, both arms the admission enables.
enum class FoundationPipelineTiledFold {
    forces,
    density_a1,
    density_a0,
    all,
};
// One tile's force and stress fold over its own rows and edges: the density
// coordinate reverse, the atom-force scatter and the stress virial, exactly
// the finalize's arithmetic restricted to the window (the buffer was zeroed
// by begin_foundation_pipeline_tiled_folds).
void fold_foundation_pipeline_tile(
    std::int64_t row_begin, std::int64_t row_count,
    std::int64_t edge_begin, std::int64_t edge_count, double volume,
    FoundationPipelineTiledFold part);
// The fold's two windowed reductions: the same arithmetic as the whole-graph
// reducers, over the window's rows and its tile-local edge indices. The
// buffers are zeroed once by begin_foundation_pipeline_tiled_folds, so each
// tile's call accumulates.
void reduce_foundation_pipeline_atom_forces_window(
    std::uint64_t graph_generation, int row_begin, int row_count,
    int edge_base, bool zero);
void reduce_foundation_pipeline_stress_window(
    double volume, std::uint64_t graph_generation, int row_begin,
    int row_count, int edge_base, bool zero);
// Rejects evaluations whose compact stream is stale for the requested graph
// token; used by the pipeline itself and by the compact reducers.
void validate_foundation_pipeline_active_stream(
    std::uint64_t graph_generation, bool require_completed) const;
// Rebuilds active-species Q and symmetric radial pair coefficients after
// active_types changes; no-op when the table set is
// current. Called from prepare_active_types once the module is ready.
void refresh_foundation_pipeline_active_tables(
    const std::vector<std::vector<std::vector<double>>>& r1_values = {},
    const std::vector<std::vector<std::vector<double>>>& r1_derivatives = {});
// Uploads every model-derived fixed pipeline table (M0/M1 weights, folded
// readout, phi path offsets, R1 term tables, atomic energies) from the
// foundation pipeline payload and model views. Backend-neutral; shared by
// the CUDA bundle loader and the single-stage host module loader.
void materialize_foundation_pipeline_model_tables();
// Device bytes of every uploaded fixed pipeline table (species/channel
// weights, Q, radial pair coefficients, tree topology, folded readout).
// The two row permutation maps are excluded: their extent is stale during
// planning (allocated later by prepare_foundation_pipeline_graph_state), so
// the workspace estimate owns their retained capacity instead.
// foundation_pipeline_atomic_energies aliases the shared model energies
// allocation and is intentionally excluded.
std::size_t foundation_pipeline_fixed_table_bytes() const;
// Rejects active memory/harmonic policies that the candidate plan cannot
// run under (Y-only harmonics, tiled fixed workspaces).
void check_foundation_pipeline_plan_conflicts();
// Fails closed when a legacy node-major feature allocation is attempted
// while the foundation pipeline policy is active: the candidate owns its
// angular-slab feature buffers, and a legacy allocation there would be a
// duplicate full feature graph.
void reject_legacy_node_major_allocation() const;
bool foundation_pipeline_admitted(
    int num_nodes, int num_edges,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r) const;
// True for a distributed graph: some local feature rows own no edge and the
// prepared graph was expanded to one receiver row per feature. Only the
// distributed entries run that shape.
bool foundation_pipeline_requires_distributed_entries() const;
// Throws by name when a single cursor reaches it outside the entries' own
// begin.
void refuse_single_cursor_on_two_layer_ghost_graph() const;
// The staged distributed three-phase protocol over the ordinary two-layer
// cursor; the cursor's checkpoint tables are unchanged. begin runs to
// `gemm_h1_forward`; continue copies the communicated ghost rows of `h1`
// into the slab and runs to `r1_reverse`; finish runs the rest of the walk
// and reduces the forces (and the stress for a positive volume). Explicit
// edge geometry is optional: empty views select the prepared-positions
// geometry, and a zero token means the graph prepared now.
void begin_foundation_distributed_evaluation(
    Kokkos::View<const double*> xyz = {},
    Kokkos::View<const double*> r = {},
    std::uint64_t execution_graph_generation = 0);
void continue_foundation_distributed_evaluation(
    Kokkos::View<const float***, Kokkos::LayoutRight> communicated_h1);
// Resume after ghost H1 rows were already unpacked directly into
// `foundation_pipeline_h1` (e.g. via direct RCCL/NCCL/MPI halo exchange).
void continue_foundation_distributed_evaluation_in_place();
#ifdef KOKKOS_ENABLE_HIP
// Opt-in distributed R1 split. Only the pair style owns the transport.
// The exchange runs the supplied interior launch once before joining.
bool foundation_partition_halo = false;
int foundation_interior_rows = 0;
std::function<void(bool, const std::function<void()>&)> foundation_halo_exchange;
#endif
void finish_foundation_distributed_evaluation(double volume = 0.0);
// The tiled three-phase protocol: the same two-layer walk over the tiled
// plan's carved row tiles, split around the H1 exchange. begin validates as
// the one-call tiled walk, arms the single-cursor guard, carves the tiles,
// keeps the fold volume and runs phase A; continue copies the communicated
// ghost rows of `h1` into the graph-sized slab, zeroes `h1_adj` and runs
// phase B; finish runs phase C and the finalize, leaves the results in the
// three result views and clears the protocol. A graph without ghost rows is
// the full walk of its rank, and a graph with no rows advances without
// kernels. Each entry refuses by name when called out of order, on a graph
// the protocol no longer holds, or for a model the walk does not serve.
void begin_tiled_foundation_pipeline_evaluation(
    Kokkos::View<const double*> xyz, Kokkos::View<const double*> radii,
    std::int64_t tile_rows, double volume);
void continue_tiled_foundation_pipeline_evaluation(
    Kokkos::View<const float***, Kokkos::LayoutRight> communicated_h1);
void finish_tiled_foundation_pipeline_evaluation();
// The node capacity the H1 helpers lay their row gathers out at: the
// tiled protocol's row slabs are the tile while its h1 and h1_adj stay
// whole-graph, so the helpers address the graph's slab while it is active.
std::size_t foundation_h1_layout_capacity() const;
// Gathered [rows][num_LM][num_channels] row-major copies of the two angular
// H1 slabs. The slab itself is [l][row][m][channel]; a row is only
// block-contiguous, so these views own a fresh buffer per call.
Kokkos::View<Precision***, Kokkos::LayoutRight>
    foundation_pipeline_h1_view() const;
Kokkos::View<Precision***, Kokkos::LayoutRight>
    foundation_pipeline_h1_adj_view() const;
// One slab row in whole-module's double buffer convention.
void pack_foundation_h1(int row, double* buffer) const;
void pack_foundation_h1_adj(int row, double* buffer) const;
void add_foundation_h1_adj(int row, const double* buffer);
// Batched device-side H1 / H1-adjoint exchange helpers for distributed MPI.
void scatter_foundation_h1_to_comm(
    int num_owned,
    Kokkos::View<Precision***, Kokkos::LayoutRight> communicated_h1) const;
void pack_foundation_h1_adj_range(
    int first, int n, Kokkos::View<double*> device_packet) const;
void add_foundation_h1_adj_indexed(
    int n,
    Kokkos::View<const int*> device_indices,
    Kokkos::View<const double*> device_packet);
// Direct-to-slab native-precision (e.g. FP32) asynchronous halo helpers for
// RCCL/NCCL/GPU-aware/staged MeshCollective exchange (stream-ordered on
// `factorized_execution_space`, zero host fences).
void pack_foundation_h1_indexed_native(
    int n,
    Kokkos::View<const int*> device_indices,
    Kokkos::View<Precision*> device_packet) const;
void unpack_foundation_h1_range_native(
    int first, int n, Kokkos::View<const Precision*> device_packet);
void pack_foundation_h1_adj_range_native(
    int first, int n, Kokkos::View<Precision*> device_packet) const;
void add_foundation_h1_adj_indexed_native(
    int n,
    Kokkos::View<const int*> device_indices,
    Kokkos::View<const Precision*> device_packet);
std::uint64_t foundation_distributed_graph_generation = 0;
std::shared_ptr<symmetrix::foundation_pipeline::
    FoundationPipelineCursor<Precision>>
    foundation_distributed_cursor;
void require_foundation_distributed_phase(
    FoundationDistributedPhase phase, const char* name, const char* previous) const;
void require_foundation_distributed_graph() const;
void reset_foundation_distributed_evaluation() noexcept;
void require_tiled_distributed_phase(
    FoundationTiledDistributedPhase phase, const char* name,
    const char* previous) const;
void require_tiled_distributed_graph() const;
// Clears the tiled protocol's state. `restore_capacities` is the abandon
// path: the capacities the begin published go back to the values they had
// before it. The complete path keeps the tile published, exactly as the
// one-call walk leaves it, so a later cursor step of a finished walk keeps
// the tile allocation.
void clear_foundation_tiled_distributed_state(
    bool restore_capacities) noexcept;
// The tiled walk's per-tile machinery, shared by the one-call entry and the
// three-phase protocol: the window and stream prelude, the named
// transitions, the tile's ZBL, the three phase passes and the two layer
// boundaries between them.
void enter_foundation_pipeline_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile);
void run_foundation_pipeline_tile_transitions(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile,
    std::initializer_list<std::string_view> transitions);
void run_foundation_pipeline_zbl_tile(
    const FoundationPipelineTile& tile);
void zero_foundation_pipeline_tile_forces(
    const FoundationPipelineTile& tile);
void run_foundation_pipeline_prefix_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile,
    bool& zbl_consumed, double volume);
void run_foundation_pipeline_middle_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile,
    double volume);
void run_foundation_pipeline_suffix_tile(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const FoundationPipelineTile& tile,
    double volume);
void run_foundation_pipeline_h1_boundary();
void run_foundation_pipeline_h1_adjoint_boundary();
// Re-sizes the staged workspace for the tiled plan: the row slabs are the
// tile while a two-layer plan keeps h1 and h1_adj whole-graph (the design's
// D2), and the report's workspace bytes follow the graph.
void publish_tiled_foundation_pipeline_workspace(
    std::size_t slab_rows, std::size_t graph_rows);
// Field-free callers leave `electric_field` empty; a field-coupled model
// must pass a graph-level (3,) field, which the staged route requires.
void execute_foundation_pipeline(
    int num_nodes, Kokkos::View<const double*> electric_field = {});
void execute_foundation_pipeline_impl(
    int num_nodes, Kokkos::View<const double*> electric_field,
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>* cursor);
// Throw the named refusal when the opt-in fused 3xFP16 whole-product GEMM
// range guard recorded a violation, leaving the status word zeroed for a
// later call.
void check_foundation_fused_gemm_status();
void foundation_pipeline_begin(
    int num_nodes, Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r, bool positions_geometry);
symmetrix::foundation_pipeline::FoundationPipelineTopology
foundation_pipeline_cursor_topology() const;
friend class symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>;
// Fixed evaluator tables/scalars for the shared packet builder, referencing
// the current member views (rebuilt fresh at every launch because active-type
// refresh may reallocate them).
symmetrix::foundation_pipeline::FoundationPipelineReadOnlyTables
foundation_pipeline_read_only_tables() const;
void reduce_foundation_pipeline_atom_forces(
    std::uint64_t graph_generation);
void record_model_file_sha256(const std::string& filename);
// Raw model-file identity recorded at construction.
const std::string& foundation_model_file_sha256() const;
// Build-embedded native source content hash (unknown when unqualified).
std::string foundation_native_source_sha256() const;
void reduce_foundation_pipeline_stress(
    double volume, std::uint64_t graph_generation);
void reduce_foundation_pipeline_segmented_stress_device(
    Kokkos::View<const std::int64_t*> offsets,
    Kokkos::View<const double*> volumes, std::uint64_t graph_generation);
void reduce_foundation_pipeline_segmented_stress(
    std::span<const std::int64_t> atom_offsets,
    std::span<const double> volumes,
    std::uint64_t graph_generation);
void reduce_foundation_pipeline_segmented_field_adj(
    std::span<const std::int64_t> atom_offsets,
    std::uint64_t graph_generation);
bool standard_r0_module_ready = false;
R0Implementation selected_r0_implementation = R0Implementation::generic;
std::string selected_r0_artifact_origin;
std::string r0_device_module_schedule;
bool r0_model_payload_verified = false;
std::unique_ptr<symmetrix::execution::OperatorModule> r0_device_module;
std::unique_ptr<symmetrix::execution::R0HostPlugin> r0_host_plugin;
int r0_device_persistent_blocks_per_compute_unit = 8;
std::string standard_r0_module_fallback_reason;
bool standard_r0_module_active = false;
Kokkos::View<double*> standard_r0_density_state;
std::string standard_r0_model_contract_fingerprint;
std::string standard_r0_model_semantic_fingerprint;
std::string standard_r0_model_structure_fingerprint;
std::size_t standard_r0_module_launch_count = 0;
// R0 launches through the loaded device module only (a subset of the above).
std::size_t r0_device_module_launch_count = 0;
std::size_t standard_r0_prepared_forward_launch_count = 0;
std::size_t standard_r0_prepared_coordinate_reverse_launch_count = 0;
bool standard_r0_segmented_forward_active = false;
bool standard_r0_density_scale_fused = false;
// R1
RadialFunctionSetKokkos<Precision> radial_1;
Kokkos::View<Precision**,Kokkos::LayoutRight> R1, R1_deriv;

// Spherical harmonics
Kokkos::View<Precision*> xyz_shuffled;
Kokkos::View<Precision*> Y, Y_grad;// TODO: make multidimensional
Kokkos::View<Precision*> Y_grad_shuffled;
struct SphericalHarmonicsState;
std::unique_ptr<SphericalHarmonicsState> spherical_harmonics_state;
std::size_t execution_sphericart_initialization_count = 0;
std::size_t execution_sphericart_launch_count = 0;
std::size_t execution_sphericart_async_launch_count = 0;
std::size_t execution_direct_harmonic_launch_count = 0;
void ensure_spherical_harmonics_state();
void compute_Y(
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r = {},
    bool evaluator_stream = false,
    int edge_begin = 0,
    int edge_count = -1);

// A0
Kokkos::View<Precision***,Kokkos::LayoutRight> A0, A0_adj;
void compute_A0_streamed(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r,
    int edge_begin = 0);
void reverse_A0_streamed(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    int receiver_base = 0,
    int edge_begin = 0,
    int edge_count = -1);

// A0 rescaling
bool A0_scaled;
RadialFunctionSetKokkos<double> A0_splines;
Kokkos::View<double**,Kokkos::LayoutRight> A0_spline_values;
Kokkos::View<double**,Kokkos::LayoutRight> A0_spline_derivs;
void compute_A0_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
void reverse_A0_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);

// M0
Kokkos::View<Precision***,Kokkos::LayoutRight> M0, M0_adj;
std::size_t mh0_m0_forward_replacement_count = 0;
std::size_t mh0_m0_adjoint_allocation_count = 0;
std::size_t mh0_m0_alias_detach_count = 0;
Kokkos::View<Kokkos::View<int**,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_monomials;
Kokkos::View<Kokkos::View<Precision***,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_weights;
Kokkos::View<Kokkos::View<int**,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_poly_spec;
Kokkos::View<Kokkos::View<Precision***,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_poly_coeff;
Kokkos::View<Kokkos::View<Precision***,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_poly_values;
Kokkos::View<Kokkos::View<Precision***,Kokkos::LayoutRight>*,Kokkos::HostSpace> M0_poly_adjoints;
// Device handles to the polynomial arrays above, for the runtime polynomial
// M0 kernels (fill_device_handles).
DeviceHandles<Kokkos::View<int**,Kokkos::LayoutRight>> M0_poly_spec_device;
DeviceHandles<Kokkos::View<Precision***,Kokkos::LayoutRight>>
    M0_poly_coeff_device, M0_poly_values_device, M0_poly_adjoints_device;
enum class StandardM0Executor {
    automatic,
    runtime,
    standard,
};
enum class StandardM0ModuleVariant {
    none,
    scalar_lmax0,
    full_lmax1,
};
enum class M0Implementation {
    generic,
    builtin,
    device_module,
    host_plugin,
};
StandardM0Executor standard_m0_executor = StandardM0Executor::automatic;
StandardM0ModuleVariant standard_m0_module_variant =
    StandardM0ModuleVariant::none;
bool standard_m0_module_ready = false;
M0Implementation selected_m0_implementation = M0Implementation::generic;
bool standard_m0_has_model_contract = false;
bool m0_model_payload_verified = false;
int m0_correlation = 0;
int m0_module_term_count = 0;
std::string standard_m0_model_contract_fingerprint;
std::string standard_m0_model_semantic_fingerprint;
std::string standard_m0_model_structure_fingerprint;
std::string standard_m0_module_fallback_reason;
Kokkos::View<Precision***,Kokkos::LayoutRight> standard_m0_module_weights;
std::unique_ptr<symmetrix::execution::OperatorModule> m0_device_module;
std::unique_ptr<symmetrix::execution::M0HostPlugin> m0_host_plugin;
std::string m0_device_module_schedule = "none";
int m0_device_persistent_blocks_per_compute_unit = 8;
std::size_t standard_m0_module_forward_launch_count = 0;
std::size_t standard_m0_module_reverse_launch_count = 0;
std::size_t standard_m0_input_scale_adjoint_launch_count = 0;
bool use_standard_m0_module() const;
bool use_r0_module() const;
bool use_r0_comparison_dispatch() const;
bool use_generated_r0_dispatch() const;
bool use_m0_module() const;
void ensure_m0_polynomial_workspace();
void release_m0_polynomial_workspace();
void compute_M0(const int num_nodes, Kokkos::View<const int*> node_types);
void reverse_M0(const int num_nodes, Kokkos::View<const int*> node_types);
void compute_M0_module(
    const int num_nodes, Kokkos::View<const int*> node_types);
void reverse_M0_module(
    const int num_nodes, Kokkos::View<const int*> node_types);
void launch_M0_module_reverse(
    const Kokkos::DefaultExecutionSpace& execution_space,
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> input,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> output_adjoint,
    Kokkos::View<Precision***,Kokkos::LayoutRight> input_adjoint,
    Kokkos::View<double*> input_scale_adjoint,
    bool capture_input_scale_adjoint);

// H1
Kokkos::View<Precision***,Kokkos::LayoutRight> H1, H1_adj, H1_pre_linear_up;
Kokkos::View<Precision***,Kokkos::LayoutRight>
    H1_weights, H1_weights_trans, H1_product_weights, H1_linear_up_weights;
// Transposes of the split v4 weights, used only by the staged field reverse
// (S1_adj = h1_adj*U_l^T, m0_adj = S0_adj*P_l^T). Built beside the other H1
// tables, for field models only.
Kokkos::View<Precision***,Kokkos::LayoutRight>
    H1_product_weights_trans, H1_linear_up_weights_trans;
bool first_interaction_residual = false;
Kokkos::View<Precision***,Kokkos::LayoutRight> H1_first_residual_weights;
Kokkos::View<Precision***,Kokkos::LayoutRight> H1_first_residual_fused_weights;
void compute_H1(const int num_nodes);
// Fused H1 reverse plus the direct inverse-free affine adjoint.
void reverse_H1(const int num_nodes);
void reverse_H1_fused(const int num_nodes);

// In format v4, the first readout and H1->H2 skip act on a retained scalar
// block rather than the post-linear_up H1 block.  Keeping this state separate
// prevents the message adjoint from being mixed with the direct readout/skip
// adjoint in FP32.
symmetrix::h1_affine::Mode h1_affine_mode = symmetrix::h1_affine::Mode::legacy;
bool h1_affine_v4() const {
    return h1_affine_mode != symmetrix::h1_affine::Mode::legacy;
}
bool h1_affine_pre_linear_up() const {
    return h1_affine_mode == symmetrix::h1_affine::Mode::pre_linear_up;
}
std::string h1_affine_mode_name() const {
    return symmetrix::h1_affine::mode_name(h1_affine_mode);
}
int h1_affine_direct_rows = 0;
Kokkos::View<Precision***,Kokkos::LayoutRight> h1_affine_M0_scalar;
Kokkos::View<double**,Kokkos::LayoutRight> h1_affine_M0_direct_adj;
Kokkos::View<Precision**,Kokkos::LayoutRight> h1_affine_graph_M0_scalar;
Kokkos::View<double**,Kokkos::LayoutRight> h1_affine_graph_M0_direct_adj;
void ensure_h1_affine_capacity(int local_rows, int graph_rows = 0);
void capture_h1_affine_M0_scalar(int num_nodes);
void add_h1_affine_direct_adjoint(int num_nodes);
void compute_H1_product(const int num_nodes);
void compute_H1_linear_up(const int num_nodes);
void reverse_H1_linear_up(const int num_nodes);
void reverse_H1_product(const int num_nodes);
void add_H1_first_residual(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    bool fused);

// The selected document carries an LES section (model_type MACELES). The
// staged MACELES route refuses adjoint reuse: its charge readout is not
// reuse-safe, while the whole-module route keeps the explicit opt-in.
bool has_les_section = false;

// MACEField coupling after H1 product
bool has_field_coupling;
int num_field_paths = 0;
int num_field_angular_entries = 0;
Kokkos::View<Precision***,Kokkos::LayoutRight> H1_pre_field;
Kokkos::View<int*> field_entry_input_lm;
Kokkos::View<int*> field_entry_component;
Kokkos::View<int*> field_entry_output_lm;
Kokkos::View<int*> field_entry_path;
Kokkos::View<int*> field_component_entry_offsets;
Kokkos::View<int*> field_component_entries;
Kokkos::View<Precision*> field_entry_coefficient;
Kokkos::View<Precision***,Kokkos::LayoutRight> field_path_matrix;
// Transpose of each compiled path matrix [num_paths, channels, channels],
// built beside field_path_matrix for the staged reverse GEMM so every field
// product is emitted non-transposed (the batched CUDA launcher has no
// transpose mode). The input/output angular ranks of each compiled path are
// also retained here: the staged GEMM legs need the slab offsets and widths on
// the host, and the device entry tables carry global lm indices only.
Kokkos::View<Precision***,Kokkos::LayoutRight> field_path_matrix_trans;
std::vector<int> field_path_input_l;
std::vector<int> field_path_output_l;
Kokkos::View<Precision***,Kokkos::LayoutRight> field_path_up_matrix;
Kokkos::View<double*> electric_field_adj;
Kokkos::View<double*> electric_field_hessian;
Kokkos::View<double*> electric_field_force_derivative;
Kokkos::View<double***,Kokkos::LayoutRight> electric_field_bec_bins;
Kokkos::View<Precision***,Kokkos::LayoutRight> field_H1_pre_adj;
Kokkos::View<double**,Kokkos::LayoutRight> field_H1_global_partial;
void compute_field_H1(const int num_nodes, Kokkos::View<const double*> electric_field);
void reverse_field_H1(const int num_nodes, Kokkos::View<const double*> electric_field);
void compute_electric_field_hessian(const int num_nodes,
                                    Kokkos::View<const int*> node_types,
                                    Kokkos::View<const int*> num_neigh,
                                    Kokkos::View<const int*> neigh_indices,
                                    Kokkos::View<const int*> neigh_types,
                                    Kokkos::View<const double*> xyz,
                                    Kokkos::View<const double*> r,
                                    Kokkos::View<const double*> electric_field);
void compute_current_electric_field_hessian(const int num_nodes,
                                            Kokkos::View<const int*> node_types,
                                            Kokkos::View<const int*> num_neigh,
                                            Kokkos::View<const int*> neigh_indices,
                                            Kokkos::View<const int*> neigh_types,
                                            Kokkos::View<const double*> xyz,
                                            Kokkos::View<const double*> r,
                                            Kokkos::View<const double*> electric_field,
                                            std::uint64_t graph_generation);
void compute_electric_field_force_derivative(const int num_nodes,
                                             Kokkos::View<const int*> node_types,
                                             Kokkos::View<const int*> num_neigh,
                                             Kokkos::View<const int*> neigh_indices,
                                             Kokkos::View<const int*> neigh_types,
                                             Kokkos::View<const double*> xyz,
                                             Kokkos::View<const double*> r,
                                             Kokkos::View<const double*> electric_field);
void compute_current_electric_field_force_derivative(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> electric_field,
    std::uint64_t graph_generation);
void compute_current_electric_field_bec_bins(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> electric_field,
    std::uint64_t graph_generation);
void compute_prepared_factorized_field_response(
    std::uint64_t graph_generation,
    Kokkos::View<const double*> electric_field,
    bool include_force_derivative,
    bool scatter_bec_bins = false);
void compute_electric_field_response(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> electric_field,
    bool recompute_primal,
    bool include_force_derivative,
    bool scatter_bec_bins = false);
void reconstruct_mh0_field_response_state(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);

// Phi1
int num_lelm1lm2, num_lme;
Kokkos::View<int*> Phi1_l, Phi1_l1, Phi1_l2;
Kokkos::View<int*> Phi1_lme, Phi1_lelm1lm2;
Kokkos::View<Precision*> Phi1_clebsch_gordan;
Kokkos::View<Precision***,Kokkos::LayoutRight> Phi1r, dPhi1r;
Kokkos::View<Precision***,Kokkos::LayoutRight> Phi1, dPhi1;
void compute_Phi1_streamed_jit(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);

// TODO for testing of Phi1 strategies
Kokkos::View<int*> Phi1_lm1, Phi1_lm2, Phi1_lel1l2;
Kokkos::View<int*> Phi1_path_row_offsets;

// A1
Kokkos::View<Precision***,Kokkos::LayoutRight> A1, A1_adj;
Kokkos::View<double*> A1_inverse_scale;
bool a1_scale_factors_ready = false;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace> A1_weights;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace> A1_weights_trans;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace>
    A1_channel_tile_weights;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace>
    A1_channel_tile_weights_trans;
// Device handles to the four A1 weight arrays above, for the team A1 kernels
// (fill_device_handles).
DeviceHandles<Kokkos::View<Precision**,Kokkos::LayoutRight>>
    A1_weights_device, A1_weights_trans_device,
    A1_channel_tile_weights_device, A1_channel_tile_weights_trans_device;
static constexpr int phi1_channel_tile_size = 64;
// Flattened A1 BLAS staging, used by the CUDA prepared-execution route only.
// Each node tile's (2l+1) rows are gathered into one contiguous operand so a
// single large GEMM replaces the per-node batch.  The tile is bounded because
// these buffers scale with it, and they are grown on demand, never initialized
// and never part of the retained state bundle.
Kokkos::View<Precision*> A1_blas_flatten_input;
Kokkos::View<Precision*> A1_blas_flatten_output;
static constexpr int a1_blas_flatten_tile_nodes = 8192;
static constexpr int a1_blas_flatten_min_nodes = 512;
bool admits_flattened_a1_blas(int num_nodes) const;
void ensure_a1_blas_flatten_capacity(
    std::size_t input_elements, std::size_t output_elements);
std::size_t a1_blas_flatten_workspace_bytes() const;
// Host owner-computes blocking of the A1 dense contractions: nodes are grouped
// so one worker stages a contiguous Phi1 (or A1-adjoint) block, issues one
// larger GEMM, and unpacks the result.  The staging uses transient host
// scratch, so it adds no persistent workspace or capacity-plan bytes.
static constexpr int a1_host_block_nodes = 32;
static constexpr int a1_host_block_min_block = 4;
static constexpr int a1_host_block_min_nodes = 8;
std::size_t a1_host_blocked_forward_launch_count = 0;
std::size_t a1_host_blocked_reverse_launch_count = 0;
int a1_host_block_nodes_used = 0;
std::size_t a1_host_blocked_scratch_bytes = 0;
void compute_A1(int num_nodes, bool completion_fence = true);
void compute_A1_channel_tile(int num_nodes, int channel_begin);
void reverse_A1(int num_nodes, bool completion_fence = true);
void reverse_A1_channel_tile(int num_nodes, int channel_begin);
void reverse_A1_from(
    int num_nodes,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> output_adjoint,
    bool completion_fence = true);

// Receiver-factorized Execution R1 path
Kokkos::DefaultExecutionSpace factorized_execution_space;
std::unique_ptr<FactorizedBlasContext> factorized_blas_context;
static constexpr int factorized_default_chunk_size =
    std::is_same_v<Precision,float> ? 24 : 16;
int factorized_chunk_size = factorized_default_chunk_size;
std::string factorized_tile_selection_reason = "default tile";
enum class FactorizedSourceStrategy {
    serial_reference,
    jit_plugin,
};
enum class FactorizedReverseCachePolicy {
    automatic,
    recompute,
    retain,
};
enum class FactorizedOperatorBenchmarkMode {
    forward,
    reverse,
    forward_reverse,
};
enum class KernelLaunchPolicy {
    automatic,
    static_profile,
};
KernelLaunchPolicy kernel_launch_policy = KernelLaunchPolicy::automatic;
std::map<std::string,int> kernel_launch_profile_overrides;
std::map<std::string,int> jit_device_plugin_launch_overrides;
std::map<std::string,KernelLaunchProfileDiagnostic>
    kernel_launch_profile_diagnostic_records;
bool factorized_ready = false;
bool factorized_tiled_ready = false;
bool factorized_has_model_contract = false;
bool factorized_model_payload_verified = false;
int factorized_model_embedding = 0;
std::string factorized_model_contract_fingerprint;
std::string factorized_model_semantic_fingerprint;
std::string factorized_model_structure_fingerprint;
std::string factorized_model_payload_fallback_reason;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
std::unique_ptr<JitDevicePlugin> jit_device_plugin;
#endif
std::unique_ptr<symmetrix::execution::HostPlugin> jit_host_plugin;
std::shared_ptr<symmetrix::execution::metal::MetalR1Module> metal_r1_module;
std::shared_ptr<symmetrix::execution::metal::MetalR0Module> metal_r0_module;
std::shared_ptr<symmetrix::execution::metal::MetalM0Module> metal_m0_module;
std::shared_ptr<symmetrix::execution::metal::MetalM0Module> metal_m1_module;
bool metal_module_ready_for_testing = false;
// Evaluator views that Metal modules access in place; shared by all modules.
std::shared_ptr<symmetrix::execution::metal::MetalViewRegistry> metal_views;
#ifdef SYMMETRIX_ENABLE_METAL
std::shared_ptr<const symmetrix::execution::metal::HostMemoryMap> ensure_metal_views();
#endif
// Drops the Metal modules' device copies of host tables after a rebuild.
void release_metal_tables();
// Clears results that Metal modules keep for later stages of one evaluation.
void begin_metal_evaluation();
// The fused M0 forward writes H1 in place; distributed evaluations rebind H1
// to caller buffers, so they compute it separately.
bool metal_h1_fusion_enabled = true;
Kokkos::View<Precision*> execution_receiver_projection;
Kokkos::View<Precision*> execution_a1_projection_weights;
FactorizedSourceStrategy factorized_source_strategy =
    FactorizedSourceStrategy::serial_reference;
std::string direct_artifact_diagnostic_code;
std::string direct_artifact_diagnostic_description;
FactorizedReverseCachePolicy factorized_reverse_cache_policy =
    FactorizedReverseCachePolicy::automatic;
static constexpr std::size_t factorized_default_planner_budget_bytes =
    64u*1024u*1024u;
std::size_t factorized_planner_budget_bytes =
    factorized_default_planner_budget_bytes;
std::vector<bool> factorized_reverse_group_retain;
std::vector<std::size_t> factorized_reverse_group_workspace_bytes;
std::size_t factorized_planned_coupling_workspace_bytes = 0;
int factorized_planned_coupling_columns = 0;
int factorized_embedding_width = 0;
int factorized_max_coupling_columns = 0;
RadialFunctionSetKokkos<Precision> execution_radial_1;
std::vector<int> execution_group_path_offsets_host;
std::vector<int> execution_group_lme_offsets_host;
Kokkos::View<int*> execution_group_paths;
Kokkos::View<int*> execution_path_component_offsets;
Kokkos::View<int*> execution_path_component_lme;
Kokkos::View<int*> execution_cg_offsets;
Kokkos::View<int*> execution_cg_rows;
Kokkos::View<Precision*> execution_cg_coefficients;
Kokkos::View<int*> execution_source_lm_offsets;
Kokkos::View<int*> execution_source_eta_components;
Kokkos::View<int*> execution_source_lm1;
Kokkos::View<Precision*> execution_source_coefficients;
Kokkos::View<int*> execution_row_cg_offsets;
Kokkos::View<int*> execution_row_cg_lme;
Kokkos::View<Precision*> execution_row_cg_coefficients;
Kokkos::View<int*> execution_lme_component;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace>
    execution_projection;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace>
    execution_projection_trans;
Kokkos::View<Kokkos::View<Precision**,Kokkos::LayoutRight>*,Kokkos::HostSpace>
    execution_final_projection;
using ExecutionScratchMatrix = Kokkos::View<
    Precision**,Kokkos::LayoutRight,Kokkos::MemoryUnmanaged>;
using ExecutionScratchTensor = Kokkos::View<
    Precision***,Kokkos::LayoutRight,Kokkos::MemoryUnmanaged>;
Kokkos::View<Precision*> factorized_workspace_arena;
std::size_t factorized_arena_allocation_count = 0;
Kokkos::View<Precision**,Kokkos::LayoutRight> execution_radial_values;
Kokkos::View<Precision**,Kokkos::LayoutRight> execution_radial_derivatives;
Kokkos::View<Precision**,Kokkos::LayoutRight> execution_coupling_adjoint;
Kokkos::View<int*> execution_source_chunk_offsets;
Kokkos::View<int*> execution_source_edges;
Kokkos::View<int*> execution_direct_source_offsets;
Kokkos::View<int*> execution_direct_source_edges;
Kokkos::View<int*> execution_edge_receivers;
Kokkos::View<int*> execution_prepared_receiver_feature_indices;
Kokkos::View<int*> execution_prepared_node_types;
Kokkos::View<int*> execution_prepared_feature_types;
Kokkos::View<int*> execution_prepared_num_neigh;
Kokkos::View<int*> execution_prepared_neigh_indices;
Kokkos::View<int*> execution_prepared_neigh_types;
Kokkos::View<int*> execution_prepared_edge_types;
Kokkos::View<int*> execution_prepared_r1_pair_types;
Kokkos::View<int*> execution_prepared_r1_active;
Kokkos::View<int*> execution_prepared_r1_spline_intervals;
Kokkos::View<Precision*> execution_prepared_r1_local_coordinates;
Kokkos::View<int*> execution_prepared_r0_edge_types;
Kokkos::View<int*> execution_prepared_neighbor_offsets;
Kokkos::View<int*> execution_prepared_neighbor_edges;
// Owning graph views retain admitted high-water capacity. The views above and
// streamed_first_neigh are active-prefix subviews consumed by kernels.
Kokkos::View<int*> execution_source_chunk_offsets_storage;
Kokkos::View<int*> execution_source_edges_storage;
Kokkos::View<int*> execution_direct_source_offsets_storage;
Kokkos::View<int*> execution_direct_source_edges_storage;
Kokkos::View<int*> execution_edge_receivers_storage;
Kokkos::View<int*> execution_prepared_receiver_feature_indices_storage;
Kokkos::View<int*> execution_prepared_node_types_storage;
Kokkos::View<int*> execution_prepared_feature_types_storage;
Kokkos::View<int*> execution_prepared_num_neigh_storage;
Kokkos::View<int*> execution_prepared_neigh_indices_storage;
Kokkos::View<int*> execution_prepared_neigh_types_storage;
Kokkos::View<int*> execution_prepared_edge_types_storage;
Kokkos::View<int*> execution_prepared_r1_pair_types_storage;
Kokkos::View<int*> execution_prepared_r1_active_storage;
Kokkos::View<int*> execution_prepared_r1_spline_intervals_storage;
Kokkos::View<Precision*> execution_prepared_r1_local_coordinates_storage;
Kokkos::View<int*> execution_prepared_r0_edge_types_storage;
Kokkos::View<int*> execution_prepared_neighbor_offsets_storage;
Kokkos::View<int*> execution_prepared_neighbor_edges_storage;
Kokkos::View<int*> streamed_first_neigh_storage;
Kokkos::View<double*> execution_prepared_xyz;
Kokkos::View<Precision*> execution_prepared_unit_direction;
Kokkos::View<double*> execution_prepared_r;
Kokkos::View<double*> single_layer_workspace_xyz;
Kokkos::View<
    const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>
    single_layer_explicit_xyz_host;
Kokkos::View<
    const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>
    single_layer_explicit_r_host;
Kokkos::View<const double*> single_layer_explicit_xyz_device;
Kokkos::View<const double*> single_layer_explicit_r_device;
Kokkos::View<const double*> single_layer_explicit_feature_positions_device;
Kokkos::View<double*> execution_prepared_positions;
Kokkos::View<double*> execution_prepared_reference_positions;
Kokkos::View<double*> execution_prepared_reference_xyz;
Kokkos::View<double*> execution_prepared_displacements;
Kokkos::View<double*> execution_prepared_positions_storage;
Kokkos::View<double*> execution_prepared_reference_positions_storage;
Kokkos::View<double*> execution_prepared_reference_xyz_storage;
Kokkos::View<double*> execution_prepared_displacements_storage;
Kokkos::View<int*> execution_prepared_edge_shifts;
Kokkos::View<int*> execution_prepared_edge_shifts_storage;
Kokkos::View<double*> execution_prepared_cell;
Kokkos::View<double*> execution_prepared_inverse_cell;
Kokkos::View<double*,Kokkos::HostSpace> execution_prepared_cell_host;
Kokkos::View<double*,Kokkos::HostSpace> execution_prepared_inverse_cell_host;
Kokkos::View<int*> execution_prepared_pbc;
Kokkos::View<int*> execution_prepared_geometry_invalid;
Kokkos::View<double*> execution_prepared_electric_field;
Kokkos::View<std::int64_t*> execution_prepared_batch_edge_offsets;
Kokkos::View<double*> execution_prepared_batch_volumes;
Kokkos::View<int*> execution_prepared_batch_edge_shifts;
Kokkos::View<double*> execution_prepared_batch_cells;
int execution_geometry_capacity_edges = 0;
int execution_geometry_planned_capacity_edges = 0;
std::string execution_geometry_growth_reason = "geometric growth";
std::size_t execution_geometry_allocation_count = 0;
std::size_t execution_geometry_copy_count = 0;
int execution_active_receivers = 0;
int execution_active_feature_nodes = 0;
int execution_active_edges = 0;
int execution_planned_receivers = 0;
int execution_planned_feature_nodes = 0;
int execution_planned_edges = 0;
std::size_t execution_planned_bytes = 0;
std::string execution_capacity_selection_reason = "exact active capacity";
enum class EdgeGeometryPolicy {
    cartesian_f64,
    unit_f32_radius_f64,
};
enum class Phi1Policy {
    retained,
    channel_tiled_64,
    receiver_local,
};
enum class HarmonicStoragePolicy {
    automatic,
    retained,
    y_only_direct,
};
enum class LowMemoryPolicy {
    disabled,
    pending,
    speed,
    capacity_retained,
    capacity_y_only,
};
Phi1Policy phi1_policy = Phi1Policy::retained;
HarmonicStoragePolicy harmonic_storage_policy =
    HarmonicStoragePolicy::retained;
HarmonicStoragePolicy harmonic_storage_policy_request =
    HarmonicStoragePolicy::retained;
std::string harmonic_storage_selection_reason = "explicit retained policy";
bool low_memory_request = false;
bool use_tiled_execution_ = false;
LowMemoryPolicy low_memory_policy = LowMemoryPolicy::disabled;
symmetrix::execution::ExecutionPlanReport execution_plan_;
std::string execution_plan_debug_id_;
std::string low_memory_speed_m1_policy_request = "automatic";
bool low_memory_speed_m1_recompute = false;
std::string low_memory_selection_reason = "low_memory=False";
std::size_t low_memory_device_free = 0;
std::size_t low_memory_device_total = 0;
std::size_t low_memory_reserve = 0;
std::size_t low_memory_capacity_y_only_estimate = 0;
std::size_t low_memory_capacity_retained_estimate = 0;
std::size_t low_memory_available = 0;
std::size_t low_memory_speed_estimate = 0;
std::size_t low_memory_selected_estimate = 0;
std::size_t single_layer_tiled_estimate = 0;
std::size_t dual_layer_tiled_estimate = 0;
bool low_memory_device_memory_info_override = false;
EdgeGeometryPolicy edge_geometry_policy = EdgeGeometryPolicy::cartesian_f64;
bool compact_edge_geometry_active = false;
bool factorized_prepared_geometry_uses_shifts = false;
bool factorized_prepared_geometry_segmented = false;
bool use_compact_edge_geometry() const;
bool use_y_only_direct_harmonics() const;
std::string y_only_direct_harmonics_admission_reason() const;
// The whole-plan candidate space MH-0 declares: the five direct plans, with the
// ids, order, and qualification semantics the frontends and the debug-plan pin
// match on.
symmetrix::execution::PlanCandidateSpace plan_candidate_space() const;
void select_low_memory_policy_for_graph(
    int num_receivers, int num_feature_nodes, std::size_t num_edges,
    std::span<const int> num_neigh, bool graph_carries_positions_geometry);
void refresh_execution_plan_report();
void apply_low_memory_policy(LowMemoryPolicy policy);
LowMemoryPolicy preferred_speed_policy(std::size_t num_edges = 0) const;
void apply_speed_policy(LowMemoryPolicy policy);
void apply_preferred_speed_policy(std::size_t num_edges = 0);
std::size_t estimate_graph_bytes(
    int num_receivers, int num_feature_nodes, std::size_t num_edges,
    bool capacity_bundle, bool retain_harmonic_gradients) const;
std::size_t estimate_single_layer_tiled_graph_bytes(
    int num_receivers, int num_feature_nodes, std::size_t num_edges,
    int workspace_receivers, std::size_t workspace_edges) const;
std::string single_layer_tiled_admission_reason() const;
std::size_t estimate_dual_layer_tiled_graph_bytes(
    int num_receivers, int num_feature_nodes, std::size_t num_edges,
    int workspace_receivers, std::size_t workspace_edges,
    std::size_t source_segments) const;
std::string dual_layer_tiled_admission_reason() const;
std::size_t estimate_geometry_bytes_per_edge(
    bool capacity_bundle, bool retain_harmonic_gradients) const;
std::vector<int> execution_schedule_num_neigh_host;
std::vector<int> execution_schedule_neigh_indices_host;
std::vector<int> execution_prepared_receiver_feature_indices_host;
// Identity receiver mapping permits direct graph-row bindings.
bool execution_receiver_feature_rows_identity = true;
std::vector<int> execution_prepared_node_types_host;
std::vector<int> execution_prepared_feature_types_host;
std::vector<int> execution_prepared_num_neigh_host;
std::vector<int> execution_prepared_neigh_indices_host;
std::vector<int> execution_prepared_neigh_types_host;
std::vector<std::int64_t> execution_prepared_batch_edge_offsets_host;
std::vector<int> execution_receiver_offsets_host;
std::vector<int> execution_chunk_edge_offsets_host;
int execution_schedule_num_nodes = 0;
int execution_schedule_num_feature_nodes = 0;
int execution_prepared_num_feature_nodes = 0;
// Owned receiver rows of a distributed two-layer graph: the leading local
// feature ids. Equal to the prepared node count on a single-rank graph.
int execution_prepared_owned_receivers = 0;
int execution_schedule_num_chunks = 0;
enum class FactorizedDistributedPhase {
    idle,
    prefix_complete,
    middle_complete,
};
FactorizedDistributedPhase factorized_distributed_phase =
    FactorizedDistributedPhase::idle;
int factorized_distributed_num_receivers = 0;
int factorized_distributed_num_feature_nodes = 0;
std::uint64_t factorized_distributed_graph_generation = 0;
Kokkos::View<const double*> factorized_distributed_xyz;
Kokkos::View<const double*> factorized_distributed_r;
Kokkos::View<const double*> factorized_distributed_electric_field;
Kokkos::View<Precision***,Kokkos::LayoutRight>
    factorized_distributed_prefix_h1;
std::chrono::steady_clock::time_point factorized_distributed_start;
bool factorized_schedule_dirty = true;
std::uint64_t factorized_graph_generation_counter = 0;
std::uint64_t factorized_prepared_graph_generation = 0;
std::uint64_t factorized_prepared_geometry_graph_generation = 0;
std::uint64_t factorized_prepared_batch_graph_generation = 0;
std::size_t factorized_prepared_graph_count = 0;
std::size_t factorized_graph_device_replacement_count = 0;
std::size_t factorized_graph_device_update_count = 0;
std::size_t factorized_graph_device_capacity_bytes = 0;
std::size_t factorized_distributed_prefix_h1_allocation_count = 0;
std::size_t factorized_prepared_evaluation_count = 0;
std::size_t factorized_prepared_geometry_update_count = 0;
std::size_t factorized_fractional_geometry_preparation_count = 0;
std::size_t factorized_fractional_geometry_initialization_bytes = 0;
std::size_t factorized_cell_update_count = 0;
std::size_t factorized_cell_update_bytes = 0;
std::size_t factorized_geometry_state_allocation_count = 0;
bool factorized_prepared_geometry_fractional = false;
std::size_t factorized_fallback_evaluation_count = 0;
std::size_t factorized_topology_validation_count = 0;
std::size_t factorized_topology_validation_skip_count = 0;
std::size_t factorized_preparation_fence_count = 0;
std::size_t factorized_evaluation_fence_count = 0;
std::size_t factorized_stage_fence_count = 0;
std::size_t factorized_jit_launch_count = 0;
std::size_t factorized_jit_forward_launch_count = 0;
std::size_t factorized_jit_reverse_launch_count = 0;
std::size_t factorized_jit_prepared_r1_reverse_launch_count = 0;
double factorized_last_graph_prepare_ms = 0.0;
double factorized_last_evaluation_ms = 0.0;
// Pinned staging for the per-evaluation position upload. A pageable source
// makes the H2D call block until the copy drains behind the already-queued
// setup kernels; two buffers alternate so a reuse cannot race an in-flight
// copy from the previous evaluation.
Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>
    factorized_positions_staging[2];
std::uint64_t factorized_positions_staging_index = 0;
// Pinned staging for the prepared-result readback: node energies, atom forces
// and the stress tensor leave the device through these buffers under one
// fence instead of one blocking copy per property.
Kokkos::View<Precision*, Kokkos::SharedHostPinnedSpace>
    factorized_results_energy_staging;
Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>
    factorized_results_scalar_staging;
// The opt-in fused 3xFP16 whole-product GEMM range-guard status: one device
// int owned by this evaluator and its pinned host readback slot, allocated
// once.
Kokkos::View<int*> foundation_fused_gemm_status;
Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>
    foundation_fused_gemm_status_host;
bool factorized_operator_benchmark_ready = false;
std::uint64_t factorized_operator_benchmark_token_counter = 0;
std::uint64_t factorized_operator_benchmark_token = 0;
std::uint64_t factorized_operator_benchmark_graph_generation = 0;
std::uint64_t factorized_operator_benchmark_evaluation_epoch = 0;
std::uint64_t factorized_completed_evaluation_epoch_counter = 0;
std::uint64_t factorized_completed_evaluation_epoch = 0;
std::uint64_t factorized_completed_evaluation_graph_generation = 0;
std::uint64_t model_evaluation_graph_generation = 0;
int factorized_operator_benchmark_num_nodes = 0;
int factorized_operator_benchmark_num_edges = 0;
Kokkos::View<double*> factorized_operator_benchmark_xyz;
Kokkos::View<double*> factorized_operator_benchmark_r;
Kokkos::View<Precision***,Kokkos::LayoutRight>
    factorized_operator_benchmark_a1_adjoint;
Kokkos::View<Precision**,Kokkos::LayoutRight>
    factorized_operator_benchmark_phi;
Kokkos::View<Precision**,Kokkos::LayoutRight>
    factorized_operator_benchmark_dphi_dr;
std::size_t factorized_schedule_build_count = 0;
std::size_t factorized_schedule_bytes = 0;
std::size_t factorized_state_workspace_bytes = 0;
std::size_t factorized_radial_workspace_bytes = 0;
std::size_t factorized_coupling_workspace_bytes = 0;
std::size_t factorized_coupling_capacity_bytes = 0;
std::size_t factorized_compact_workspace_bytes = 0;
std::size_t factorized_workspace_bytes = 0;
std::vector<std::string> model_load_phase_names;
std::vector<double> model_load_phase_ms;
std::size_t factorized_workspace_capacity_bytes = 0;
bool factorized_observer_enabled = false;
bool factorized_observer_ready = false;
std::size_t factorized_observer_max_bytes = 256u*1024u*1024u;
std::size_t factorized_observer_bytes = 0;
int factorized_observer_num_nodes = 0;
int factorized_observer_num_edges = 0;
std::vector<std::vector<Precision>> factorized_observer_state;
std::vector<std::vector<Precision>> factorized_observer_state_adjoint;
std::vector<Precision> factorized_observer_output;
std::vector<Precision> factorized_observer_output_adjoint;
std::vector<Precision> standard_r0_observer_output;
std::vector<Precision> standard_r0_observer_output_adjoint;
std::vector<Precision> factorized_observer_source_h1_delta;
std::vector<Precision> factorized_observer_source_h1_before;
std::vector<double> factorized_observer_directed_force_delta;
std::vector<double> factorized_observer_directed_force_before;
std::vector<double> standard_r0_observer_directed_force_delta;
std::vector<double> standard_r0_observer_directed_force_before;
std::vector<FoundationObserverField> foundation_pipeline_observer_fields;
bool execution_parameter_gradients_enabled = false;
bool execution_parameter_gradients_ready = false;
std::size_t execution_parameter_gradients_max_bytes = 256u*1024u*1024u;
// The staged gradient replay mode: "host" is the serial host replay (the
// reference the parity tests compare against) and the default, because the
// recorded cost shows "kokkos" slower wherever "host" fits (2,086.1
// against 981.1 us/atom of gradient cost at 1,029 atoms); "kokkos"
// computes the per-edge network folds as Kokkos kernels and the dQ/A1
// products as GEMMs in double over double slab copies on the evaluator's
// execution space, mirroring no per-node or per-edge slab to the host,
// and is the mode whose admission bounds host bytes, so it serves a cell
// "host" refuses.
std::string execution_parameter_gradient_replay = "host";
std::size_t execution_parameter_gradients_result_bytes = 0;
std::size_t execution_parameter_gradients_workspace_bytes = 0;
double execution_parameter_gradients_r1_ms = 0.0;
double execution_parameter_gradients_r0_ms = 0.0;
double execution_parameter_gradients_density_ms = 0.0;
std::size_t execution_parameter_gradients_r1_workers = 0;
std::size_t execution_parameter_gradients_r0_workers = 0;
std::vector<ExecutionParameterGradientGroup> execution_parameter_gradient_groups;

enum class MH0StatePolicy {
    full_retention,
    reuse_adjoints,
};
MH0StatePolicy mh0_state_policy = MH0StatePolicy::full_retention;
std::string mh0_state_policy_request = "full-retention-v1";
bool readout_recompute = false;
// Explicit _set_* requests recorded by the pybind layer. A pinned policy is
// never rewritten by the automatic throughput bundle, so a caller-selected
// policy survives calculate(); the flags stay set for the evaluator lifetime.
bool readout_policy_pinned = false;
bool m1_polynomial_policy_pinned = false;
bool mh0_state_policy_pinned = false;
bool harmonic_storage_policy_pinned = false;
bool edge_geometry_policy_pinned = false;
Kokkos::View<double*> mh0_a1_scale_adjoint;
Kokkos::View<double*> mh0_a0_scale_adjoint;
bool use_mh0_adjoint_reuse() const;
bool mh0_adjoint_reuse_admitted() const;
bool use_foundation_adjoint_reuse() const;
bool foundation_pipeline_ghost_feature_graph() const;
void prepare_foundation_state_policy_views();
template <typename Visitor>
void visit_foundation_reuse_pairs(Visitor&& visit);
void validate_foundation_reuse_access() const;
void validate_foundation_reuse_access(
    const std::string& stage, const std::string& access,
    const std::string& alias_class) const;
bool m0_reverse_captures_a0_scale_adjoint() const;
bool use_h1_m0_adjoint_ping_pong() const;
void prepare_mh0_state_policy_views();
ExecutionParameterGradientGroup& execution_parameter_gradient_group(
    const std::string& name);
void begin_execution_parameter_gradients();
void admit_execution_parameter_gradient_scratch(std::size_t scratch_bytes);
void compute_factorized_parameter_gradients(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
void compute_standard_r0_parameter_gradients(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
void compute_execution_density_parameter_gradients(
    const std::string& network,
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r,
    Kokkos::View<Precision***,Kokkos::LayoutRight> output,
    Kokkos::View<Precision***,Kokkos::LayoutRight> output_adjoint);
const FactorizedRadialData& foundation_gradient_factorized_r0(
    int type_i, int type_j);
const CompactRadialNetworkActivations&
foundation_gradient_network_activations(
    const std::string& network, int type_i, int type_j, bool factorized);
void begin_factorized_observation(int num_nodes, int num_edges);
void update_factorized_workspace_accounting();
void update_factorized_schedule_accounting();
void refresh_factorized_workspace_readiness();
std::size_t estimate_factorized_state_workspace_bytes(
    int chunk_size,
    int num_nodes = 0) const;
std::size_t estimate_factorized_factorized_core_workspace_bytes() const;
ExecutionScratchMatrix factorized_state_view(int l) const;
ExecutionScratchMatrix factorized_output_view(int l) const;
ExecutionScratchTensor factorized_packed_state_view() const;
ExecutionScratchMatrix factorized_compact_message_view() const;
ExecutionScratchTensor factorized_source_compensation_view() const;
int select_factorized_chunk_size(
    int num_receivers,
    int num_feature_nodes,
    int num_edges,
    const std::vector<int>& num_neigh);
void resize_factorized_tile_workspace(int chunk_size, int num_nodes = 0);
void ensure_factorized_stateful_workspace();
void release_factorized_stateful_workspace();
void plan_factorized_reverse_cache();
void ensure_factorized_coupling_workspace(int coupling_columns);
void release_factorized_coupling_workspace();
void capture_factorized_state_tile(
    int l,
    int receiver_begin,
    int receiver_count,
    ExecutionScratchTensor packed_state);
void capture_factorized_state_tile(
    int l,
    int receiver_begin,
    int receiver_count,
    ExecutionScratchMatrix state);
void capture_factorized_state_adjoint_tile(
    int l,
    int receiver_begin,
    int receiver_count,
    ExecutionScratchTensor packed_state_adjoint);
void capture_factorized_state_adjoint_tile(
    int l,
    int receiver_begin,
    int receiver_count,
    ExecutionScratchMatrix state_adjoint);
void capture_factorized_output(int num_nodes);
void capture_standard_r0_output(int num_nodes);
void begin_factorized_reverse_observation(int num_nodes, int num_edges);
void finish_factorized_reverse_observation();
void begin_standard_r0_reverse_observation(int num_nodes, int num_edges);
void finish_standard_r0_reverse_observation();
void prepare_factorized_model(
    const std::vector<std::shared_ptr<const CompactRadialFactorizedPairTables>>& pair_tables,
    double h,
    double x0);
void prepare_factorized_schedule(
    int num_nodes,
    int num_edges,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices);
void prepare_factorized_schedule(
    int num_receivers,
    int num_feature_nodes,
    int num_edges,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices);
bool prepare_factorized_schedule_host(
    int num_nodes,
    const std::vector<int>& num_neigh,
    const std::vector<int>& neigh_indices);
bool prepare_factorized_schedule_host(
    int num_receivers,
    int num_feature_nodes,
    const std::vector<int>& num_neigh,
    const std::vector<int>& neigh_indices);
void release_dual_layer_source_schedule();
bool reserve_factorized_graph_device_capacity(
    int num_receivers,
    int num_feature_nodes,
    int num_edges,
    std::size_t source_chunk_offset_count,
    std::size_t source_edge_count);
void invalidate_factorized_operator_benchmark();
void begin_factorized_production_evaluation();
void complete_factorized_prepared_evaluation(std::uint64_t graph_generation);
void invalidate_factorized_prepared_graph();
int resolve_execution_persistent_blocks(
    std::string_view implementation_id,
    const Kokkos::DefaultExecutionSpace& execution_space,
    std::size_t work_items,
    std::string_view stage);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// Grid for an R0 device-module stage, derived from the loaded cubin's
// residency unless the static policy or an admitted calibration override
// selects otherwise. Records the stage's diagnostic.
int resolve_r0_device_module_blocks(
    symmetrix::execution::R0LaunchStage stage,
    std::int64_t base_items,
    bool retain_harmonic_gradients,
    int static_blocks,
    const Kokkos::DefaultExecutionSpace& execution_space,
    std::string_view stage_name);
#endif
int apply_kernel_launch_profile(
    const symmetrix::execution::LaunchProfile* profile,
    std::string_view implementation_id,
    std::string_view implementation_kind,
    bool host,
    int compute_units,
    int max_threads_per_block,
    std::size_t work_items,
    std::string_view stage);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
int resolve_jit_device_plugin_persistent_blocks(
    const JitDevicePlugin& plugin,
    const Kokkos::DefaultExecutionSpace& execution_space,
    std::size_t work_items,
    std::string_view stage);
#endif
void reserve_execution_geometry_workspace(int num_edges);
void ensure_execution_result_capacity(
    int num_receivers, int num_feature_nodes, int num_edges);
void reserve_prepared_geometry_state_capacity(
    std::size_t num_nodes, std::size_t num_edges,
    bool shift_geometry = false);
void ensure_mh0_y_gradient_capacity(std::size_t harmonic_values);
void ensure_mh0_a0_forward_capacity(int num_nodes);
void ensure_mh0_m0_forward_capacity(int num_nodes);
void ensure_mh0_m0_adjoint_capacity();
void ensure_mh0_a1_forward_capacity(int num_nodes);
void ensure_mh0_phi1_forward_capacity(int num_nodes, int channel_count);
void ensure_mh0_m1_forward_capacity(int num_nodes);
void ensure_mh0_h2_forward_capacity(int num_nodes);
void compute_factorized(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
bool use_factorized_direct_inference() const;
bool factorized_direct_profile_requested() const;
std::string direct_artifact_requirement_message() const;
bool use_factorized_async_inference() const;
bool use_gpu_field_h1_reverse() const;
void complete_device_stage(const char* label);
bool use_channel_tiled_phi1() const;
bool use_receiver_local_phi1() const;
FactorizedOperatorBenchmarkMode factorized_operator_benchmark_mode(
    const std::string& mode) const;
void run_factorized_operator_benchmark(
    FactorizedOperatorBenchmarkMode mode);
void reverse_factorized_direct(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);
void reverse_factorized(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);

// A1 rescaling
bool A1_scaled;
RadialFunctionSetKokkos<double> A1_splines;
Kokkos::View<double**,Kokkos::LayoutRight> A1_spline_values;
Kokkos::View<double**,Kokkos::LayoutRight> A1_spline_derivs;
// rows[node, :] /= scales[node], on the GPU when Metal maps the rows.
void scale_A1_rows_by_inverse(
    Precision* rows, int num_nodes, std::size_t row_length,
    const std::vector<double>& scales);
void compute_A1_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
void prepare_A1_scale_factors(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r);
void reverse_A1_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r);

// M1
enum class M1PolynomialPolicy {
    retained,
    recompute,
};
M1PolynomialPolicy m1_polynomial_policy = M1PolynomialPolicy::retained;
bool standard_m1_module_ready = false;
enum class M1Implementation {
    generic,
    builtin,
    device_module,
    host_plugin,
};
M1Implementation selected_m1_implementation = M1Implementation::generic;
bool m1_has_model_contract = false;
bool m1_model_payload_verified = false;
int m1_correlation = 0;
int m1_module_term_count = 0;
std::string m1_model_contract_fingerprint;
std::string m1_model_semantic_fingerprint;
std::string m1_model_structure_fingerprint;
std::string m1_module_fallback_reason;
Kokkos::View<Precision***,Kokkos::LayoutRight> generated_m1_module_weights;
std::unique_ptr<symmetrix::execution::OperatorModule> m1_device_module;
std::unique_ptr<symmetrix::execution::M0HostPlugin> m1_host_plugin;
std::string m1_device_module_schedule = "none";
int m1_device_persistent_blocks_per_compute_unit = 8;
std::size_t generated_m1_module_forward_launch_count = 0;
std::size_t generated_m1_module_reverse_launch_count = 0;
// Fixed-order A1 scale-adjoint reductions after the generated M1 reverse.
std::size_t generated_m1_scale_adjoint_reduction_count = 0;
std::size_t standard_m1_module_forward_launch_count = 0;
std::size_t standard_m1_module_reverse_launch_count = 0;
// Strided-batched BLAS launches the bound A1 route performed (diagnostic).
std::size_t batched_a1_blas_launches = 0;
std::size_t m1_device_terms_launches = 0;
std::size_t device_h2_stage_launches = 0;
std::string m1_polynomial_policy_request = "automatic";
std::string m1_recompute_fallback_reason;
int m1_recompute_tile_channels = 32;
std::size_t m1_recompute_scratch_limit_override_bytes = 0;
std::size_t m1_recompute_forward_launch_count = 0;
std::size_t m1_recompute_reverse_launch_count = 0;
std::size_t macefield_response_m1_recompute_forward_launch_count = 0;
std::size_t macefield_response_m1_recompute_reverse_launch_count = 0;
std::string macefield_response_receiver_ownership = "uninitialized";
std::string macefield_response_source_ownership = "uninitialized";
std::size_t macefield_response_call_count = 0;
std::size_t macefield_response_factorized_topology_count = 0;
std::size_t macefield_response_primal_reconstruction_count = 0;
std::size_t macefield_response_phi1_fused_launch_count = 0;
std::size_t macefield_response_phi1_generic_launch_count = 0;
std::size_t macefield_response_a0_fused_launch_count = 0;
std::size_t macefield_response_a0_generic_launch_count = 0;
std::size_t macefield_response_radial_inline_evaluation_count = 0;
std::size_t macefield_response_phi1r_slab_launch_count = 0;
std::size_t macefield_response_phi1r_generic_launch_count = 0;
bool macefield_response_cg_tables_built = false;
std::size_t macefield_response_cg_table_build_count = 0;
Kokkos::View<int*> macefield_response_cg_row_offsets;
Kokkos::View<Precision*> macefield_response_cg_values;
Kokkos::View<int*> macefield_response_cg_outputs;
Kokkos::View<Precision**,Kokkos::LayoutRight> M1, M1_adj;
Kokkos::View<int**,Kokkos::LayoutRight> M1_monomials;
Kokkos::View<Precision***,Kokkos::LayoutRight> M1_weights;
Kokkos::View<int**,Kokkos::LayoutRight> M1_poly_spec;
Kokkos::View<Precision***,Kokkos::LayoutRight> M1_poly_coeff;
// The flattened monomial specification the per-output-element M1 kernel reads:
// one row per represented term (its leaves, -1 padded) and the coefficient row
// that term's product feeds.  Built once at model load; empty when the model's
// monomial lists do not fit the flattened form.
Kokkos::View<int**,Kokkos::LayoutRight> M1_term_leaves;
Kokkos::View<int*,Kokkos::LayoutRight> M1_term_nodes;
int M1_term_count = 0;
bool m1_terms_ready = false;
Kokkos::View<Precision***,Kokkos::LayoutRight> M1_poly_values;
Kokkos::View<Precision***,Kokkos::LayoutRight> M1_poly_adjoints;
void compute_M1(int num_nodes, Kokkos::View<const int*> node_types);
void reverse_M1(int num_nodes, Kokkos::View<const int*> node_types);
void reduce_generated_m1_scale_adjoint(
    const Kokkos::DefaultExecutionSpace& execution_space,
    int num_nodes,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> input,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> input_adjoint);
void release_m1_polynomial_workspace();
int macefield_response_m1_recompute_tile_channels_for(int requested) const;
std::size_t m1_recompute_required_scratch_bytes(
    int tile_channels, bool include_field_response) const;
std::size_t m1_recompute_effective_scratch_bytes(
    int tile_channels,
    bool include_field_response,
    bool require_adjoint_overlap) const;
int select_m1_recompute_tile_channels(
    int requested, bool require_adjoint_overlap = false) const;
void validate_m1_recompute_scratch(
    int requested, bool require_adjoint_overlap = false) const;
int m1_recompute_vector_length() const;
int m1_recompute_scratch_level() const;

// H2
using H2WeightPrecision = std::conditional_t<
    std::is_same_v<
        typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>,
    Precision,
    double>;
Kokkos::View<double**,Kokkos::LayoutRight> H2, H2_adj;
Kokkos::View<H2WeightPrecision**,Kokkos::LayoutRight> H2_weights_for_H1;
Kokkos::View<H2WeightPrecision*> H2_weights_for_M1;
Kokkos::View<H2WeightPrecision**,Kokkos::LayoutRight>
    H2_weights_for_H1_reverse;
Kokkos::View<H2WeightPrecision*> H2_weights_for_M1_reverse;
Kokkos::View<H2WeightPrecision**,Kokkos::LayoutRight>
    H2_weights_for_M0, H2_weights_for_M0_reverse;
void compute_H2(int num_nodes, Kokkos::View<const int*> node_types);
void reverse_H2(int num_nodes, Kokkos::View<const int*> node_types, bool zero_H1_adj = true);
void ensure_h1_adjoint_capacity();

// Readouts
Kokkos::View<double*> readout_1_weights;
Kokkos::View<double*> readout_1_weights_for_M0;
MultilayerPerceptronKokkos readout_2;
Kokkos::View<double*> readout_2_output;
double compute_readouts(
    int num_nodes,
    const Kokkos::View<const int*> node_types,
    bool compute_total_energy = true,
    bool completion_fence = true);

// Native staged fine-tuning workspace & operations (mace_kokkos_staged_training.cpp).
struct StagedTrainingWorkspace;
struct StagedTrainingDeleter {
    void operator()(StagedTrainingWorkspace* ptr) const noexcept;
};
std::unique_ptr<StagedTrainingWorkspace, StagedTrainingDeleter>
    staged_training_workspace;
void staged_training_init(std::span<const double> full_params);
void staged_training_sync_weights(
    std::span<const double> flat_params, bool readout_only);
void staged_training_sync_live_tables_from_device(bool readout_only);
void staged_training_read_params(
    bool readout_only, std::span<double> out_params);
void staged_training_reset_optimizer_state();
void staged_training_set_optimizer_buffer(
    const std::string& state_name, std::span<const double> values);
void staged_training_get_optimizer_buffer(
    const std::string& state_name, std::span<double> out_values);
std::pair<double, double> staged_training_device_optimizer_step(
    const std::string& optimizer,
    bool readout_only,
    const std::vector<std::tuple<std::size_t, std::size_t, double, double>>& slices,
    int step_count,
    double beta1,
    double beta2,
    double epsilon,
    bool amsgrad,
    double momentum_coeff,
    bool nesterov,
    double clip_norm);
void staged_training_zero_gradients(bool readout_only);
void staged_training_accumulate_gradients(
    bool readout_only,
    std::span<const double> struct_seeds,
    std::span<const std::int64_t> atom_offsets,
    double scale);
void staged_training_read_gradients(
    bool readout_only, std::span<double> out_grad);

// Public so NVCC extended __host__ __device__ lambdas inside these tile-v4
// helpers compile under CUDA (NVCC forbids device lambdas in protected/private
// member functions).
TileV4RuntimeState& ensure_tile_v4_state();
void prepare_tile_v4_active_types(std::span<const int> node_types_in);
bool maybe_reset_tile_v4_workspace(
    std::int64_t resolved_tile_atoms, std::size_t memory_budget_bytes);
void validate_tile_v4_admission(
    bool allow_les,
    double volume,
    std::span<const int> pbc,
    bool alchemical_active = false) const;
void reset_foundation_workspace_for_tile_v4();
std::array<std::size_t, 2> tile_v4_per_unit_workspace_bytes() const;
std::size_t tile_v4_current_workspace_bytes() const;
void load_tile_v4_tile_graph(
    const symmetrix::spatial_tiles::SpatialTileGraph& tile,
    std::size_t staging_slot,
    bool upload_shifts,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global,
    symmetrix::spatial_tiles::KokkosSpatialTileSearch* device_search = nullptr);
void refresh_tile_v4_single_tile_geometry(
    std::span<const double> positions,
    std::size_t staging_slot,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global);
void refresh_tile_v4_multi_tile_verlet_tile(
    std::size_t tile_idx,
    const Kokkos::View<const double*>& global_positions,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global,
    int& out_active_edges,
    int& out_owned_edges);
void run_tile_v4_tile_zbl(int num_owned, int num_total_edges);
void begin_tile_v4_tile_cursor(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    int num_active);
void run_tile_v4_tile_transitions(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    std::initializer_list<std::string_view> transitions,
    bool owned_window,
    int num_owned,
    int num_owned_edges,
    const std::vector<std::int32_t>& owned_offsets_host,
    Kokkos::View<const double*> electric_field = {});
void apply_tile_v4_density_coordinate_reverse(
    int num_owned,
    int num_active,
    bool fold_a0,
    bool fold_a1);
void fold_tile_v4_tile_outputs(
    int num_owned,
    int num_active,
    int num_active_edges,
    bool fold_a0,
    bool fold_a1,
    double volume,
    Kokkos::View<const int*> tile_local_to_global,
    Kokkos::View<double*> global_forces,
    Kokkos::View<double*> global_stress);
void fold_tile_v4_tile_becs(
    int num_owned,
    int num_active,
    int num_active_edges,
    bool fold_a0,
    bool fold_a1,
    int field_axis,
    double scale,
    Kokkos::View<const int*> tile_local_to_global,
    Kokkos::View<double*> global_becs);

protected:
MACEKokkos(
    const SelectedMACEModel& selected,
    MACEModelKind expected_kind);
void load_mace_backbone(const SelectedMACEModel& selected);
virtual void begin_model_evaluation(int num_nodes);
virtual void prepare_model_readouts(int num_nodes);
virtual void evaluate_model_after_readouts(int num_nodes);
virtual void before_model_evaluation_fence();
virtual void after_model_evaluation_fence();
virtual void finish_model_evaluation(int num_nodes);
virtual void compose_model_forces(int num_nodes);
virtual void compose_model_stress(double volume);
virtual void compose_model_segmented_stress(std::span<const double> volumes);
virtual bool supports_foundation_pipeline() const;
virtual void validate_model_capability(MACEModelCapability capability) const;
virtual void validate_model_execution_mode(ExecutionMode mode) const;
virtual void on_model_execution_mode_change(
    ExecutionMode previous,
    ExecutionMode next);

};

#include "mace_model_hooks.hpp"
