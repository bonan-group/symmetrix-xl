#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

// TODO: remove some of these headers?
#include "KokkosBatched_Util.hpp"
#include "KokkosBlas.hpp"
#include "KokkosBatched_Gemm_Decl.hpp"
#include "KokkosBlas_tpl_spec.hpp"
#include "Kokkos_Sort.hpp"
#if defined(KOKKOS_ENABLE_HIP) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <rocblas/rocblas.h>
#endif
#include "nlohmann/json.hpp"
#include "sphericart.hpp"
#include "sphericart_cuda.hpp"
#include "spherical_harmonic_device.hpp"

#include "cblas.hpp"
#include "tools_kokkos.hpp"
#include "mace_kokkos.hpp"
#include "neighbor_graph_kokkos.hpp"
#include "mace_kokkos_edge_geometry_shift.hpp"
#include "device_backend.hpp"
#include "factorized_blas.hpp"
#include "standard_r0_pair.hpp"

using Kokkos::ALL;
using Kokkos::LayoutRight;
using Kokkos::make_pair;
using Kokkos::MemoryUnmanaged;
using Kokkos::parallel_for;
using Kokkos::PerTeam;
using Kokkos::subview;
using Kokkos::TeamPolicy;
using Kokkos::TeamVectorRange;
using Kokkos::TeamVectorMDRange;
using Kokkos::View;
#include "mace_kokkos_kernel_launch_detail.hpp"

namespace {

struct DualLayerSourceEdge {
    int source;
    int local_edge;
};

struct DualLayerSourceEdgeLess {
    KOKKOS_FUNCTION
    bool operator()(
        const DualLayerSourceEdge left,
        const DualLayerSourceEdge right) const
    {
        if (left.source != right.source)
            return left.source < right.source;
        return left.local_edge < right.local_edge;
    }
};

std::size_t checked_workspace_product(
    const std::string_view name,
    const std::initializer_list<std::size_t> factors)
{
    std::size_t product = 1;
    for (const auto factor : factors) {
        if (factor != 0
            && product > std::numeric_limits<std::size_t>::max()/factor)
            throw std::length_error(
                "Single-layer "+std::string(name)+" size overflows size_t.");
        product *= factor;
    }
    return product;
}

std::size_t checked_workspace_sum(
    const std::string_view name,
    const std::initializer_list<std::size_t> terms)
{
    std::size_t total = 0;
    for (const auto term : terms) {
        if (total > std::numeric_limits<std::size_t>::max()-term)
            throw std::length_error(
                "Single-layer "+std::string(name)+" size overflows size_t.");
        total += term;
    }
    return total;
}

std::size_t checked_workspace_align_up(
    const std::string_view name,
    const std::size_t value,
    const std::size_t alignment)
{
    if (alignment == 0)
        throw std::logic_error("Single-layer workspace alignment is zero.");
    const std::size_t remainder = value%alignment;
    return remainder == 0 ? value : checked_workspace_sum(
        name, {value, alignment-remainder});
}

template <typename ViewType, typename ArenaType, typename... Extents>
ViewType make_tracked_workspace_alias(
    const ArenaType& arena,
    typename ViewType::pointer_type data,
    Extents... extents)
{
    (void)arena;
    return ViewType(
        data, typename ViewType::array_layout(extents...));
}

void copy_int_prefix(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const Kokkos::View<int*>& storage,
    Kokkos::View<int*>& active,
    const std::vector<int>& values)
{
    if (values.empty()) {
        active = Kokkos::View<int*>();
        return;
    }
    if (storage.extent(0) < values.size())
        throw std::logic_error("Factorized graph storage does not cover its active prefix.");
    active = Kokkos::subview(
        storage,
        Kokkos::make_pair(std::size_t(0), values.size()));
    auto host = Kokkos::create_mirror_view(active);
    std::copy(values.begin(), values.end(), host.data());
    Kokkos::deep_copy(execution_space, active, host);
}

} // namespace

template <typename Precision>
bool MACEKokkos<Precision>::prepared_graph_staged_tiled() const
{
    return factorized_prepared_graph_staged_tiled;
}

template <typename Precision>
void MACEKokkos<Precision>::require_whole_module_graph() const
{
    if (factorized_prepared_graph_staged_tiled)
        throw std::invalid_argument(
            "the prepared graph was built for the staged tiled walk and carries no "
            "whole-module edge tables; evaluate through the staged tiled walk, or "
            "clear use_tiled_execution and prepare the graph again");
}

template <typename Precision>
std::string MACEKokkos<Precision>::streamed_edges_mode() const
{
    return execution_mode_name(streamed_edges);
}

template <typename Precision>
void MACEKokkos<Precision>::set_execution_plan_request(
    std::string algorithm, std::string profile, std::string debug_plan)
{
    const auto requested = parse_execution_mode(algorithm);
    set_streamed_edges(std::move(algorithm));
    execution_plan_.requested_algorithm = requested;
    execution_plan_.requested_profile =
        symmetrix::execution::parse_execution_profile(profile);
    if (!debug_plan.empty() && !plan_candidate_space().declares(debug_plan))
        throw std::invalid_argument(
            "_debug_execution_plan must be one of 'mh0-direct-speed', "
            "'mh0-direct-capacity-retained', or "
            "'mh0-direct-capacity-y-only', or "
            "'mh0-single-layer-tiled-v1', or "
            "'mh0-dual-layer-tiled-v1'.");
    if (!debug_plan.empty() && !uses_direct_execution(requested))
        throw std::invalid_argument(
            "_debug_execution_plan requires streamed_edges='direct'.");
    if (debug_plan == "mh0-direct-speed"
        && execution_plan_.requested_profile
            != symmetrix::execution::ExecutionProfile::speed)
        throw std::invalid_argument(
            "mh0-direct-speed requires execution_profile='speed'.");
    if ((debug_plan == "mh0-direct-capacity-retained"
         || debug_plan == "mh0-direct-capacity-y-only"
         || debug_plan == "mh0-single-layer-tiled-v1"
         || debug_plan == "mh0-dual-layer-tiled-v1")
        && execution_plan_.requested_profile
            != symmetrix::execution::ExecutionProfile::capacity)
        throw std::invalid_argument(
            "MH-0 capacity debug plans require execution_profile='capacity'.");
    execution_plan_debug_id_ = std::move(debug_plan);
    execution_plan_.selection_source = execution_plan_debug_id_.empty()
        ? "native_request" : "debug_override";
    execution_plan_.state = "pending";
    execution_plan_.selected_id.clear();
    execution_plan_.selection_reason = "awaiting direct artifact resolution";
    execution_plan_.available_bytes = 0;
    execution_plan_.reserve_bytes = 0;
    execution_plan_.boundary_attempt = false;
    execution_plan_.candidates.clear();
}

template <typename Precision>
void MACEKokkos<Precision>::resolve_execution_plan()
{
    if (execution_plan_.requested_algorithm != streamed_edges)
        throw std::logic_error(
            "execution-plan algorithm differs from the active streamed-edge mode.");
    if (execution_plan_.requested_profile
        == symmetrix::execution::ExecutionProfile::capacity) {
        set_low_memory(true);
        execution_plan_.selection_reason =
            "capacity request pending prepared-graph memory selection";
        return;
    }
    set_low_memory(false);
    apply_preferred_speed_policy();
    execution_plan_.state = "active";
    execution_plan_.selected_id = "mh0-direct-speed";
    execution_plan_.selection_reason =
        execution_plan_debug_id_.empty()
        ? "speed request selected the backend-qualified throughput plan"
        : "debug override selected the backend-qualified throughput plan";
}

template <typename Precision>
const symmetrix::execution::ExecutionPlanReport&
MACEKokkos<Precision>::execution_plan_report() const
{
    return execution_plan_;
}

// --- Family adapter lifecycle ----------------------------------------------
// The neutral lifecycle names delegate to the MH-0 entry points that own the
// behaviour; nothing here re-implements a preparation or a reduction.

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_graph(
    const int num_nodes, const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    return prepare_factorized_graph(
        num_nodes, node_types, num_neigh, neigh_indices, neigh_types);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    prepare_factorized_geometry(graph_generation, reference_positions,
        reference_xyz, cell, inverse_cell, pbc);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_prepared(
    const std::uint64_t graph_generation, const std::span<const double> xyz,
    const std::span<const double> distances)
{
    compute_prepared_factorized(graph_generation, xyz, distances);
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::graph_generation() const
{
    return factorized_prepared_graph_generation;
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::geometry_generation() const
{
    return factorized_prepared_geometry_graph_generation;
}

template <typename Precision>
void MACEKokkos<Precision>::set_streamed_edges(std::string mode)
{
    ExecutionMode requested = ExecutionMode::direct;
    try {
        requested = parse_execution_mode(mode);
    } catch (const std::invalid_argument& error) {
        // The parser is shared by every family, so its text stays
        // family-neutral; the guidance a retired spelling needs is the
        // family's to add, because only it knows what replaces the route for
        // its own users.
        throw std::invalid_argument(
            std::string(error.what())
            + " Use mace-torch for the reference implementation.");
    }
    validate_model_execution_mode(requested);
    if (uses_prepared_execution(requested) && !supports_factorized())
        throw std::invalid_argument(
            "direct execution requires a factorable format-v2 "
            "compact MACE model.");
    if (requested != streamed_edges)
        on_model_execution_mode_change(streamed_edges, requested);
    Kokkos::fence();
    streamed_edges = requested;
    if (uses_direct_execution(streamed_edges)
        && (jit_host_plugin_ready() || jit_device_plugin_ready()))
        factorized_source_strategy = FactorizedSourceStrategy::jit_plugin;
    if (use_m0_module())
        release_m0_polynomial_workspace();
    standard_r0_module_active = false;
    standard_r0_segmented_forward_active = false;
    standard_r0_density_scale_fused = false;
    R1 = decltype(R1)();
    R1_deriv = decltype(R1_deriv)();
    active_types.clear();
    factorized_ready = false;
    factorized_schedule_dirty = true;
    invalidate_factorized_prepared_graph();
    Phi1r = decltype(Phi1r)();
    Phi1 = decltype(Phi1)();
    dPhi1r = decltype(dPhi1r)();
    dPhi1 = decltype(dPhi1)();
    R0 = decltype(R0)();
    R0_deriv = decltype(R0_deriv)();
    A0_spline_values = decltype(A0_spline_values)();
    A0_spline_derivs = decltype(A0_spline_derivs)();
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_schedule(
    const int num_nodes,
    const int num_edges,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices)
{
    prepare_factorized_schedule(
        num_nodes, num_nodes, num_edges, num_neigh, neigh_indices);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_schedule(
    const int num_receivers,
    const int num_feature_nodes,
    const int num_edges,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices)
{
    if (static_cast<int>(num_neigh.extent(0)) != num_receivers
        || static_cast<int>(neigh_indices.extent(0)) != num_edges)
        throw std::invalid_argument("Execution R1 graph extents are inconsistent.");

    factorized_topology_validation_count += 1;
    const auto h_num_neigh =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), num_neigh);
    const auto h_neigh_indices =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), neigh_indices);
    auto schedule_num_neigh = std::vector<int>(num_receivers);
    auto schedule_neigh_indices = std::vector<int>(num_edges);
    for (int receiver=0; receiver<num_receivers; ++receiver)
        schedule_num_neigh[receiver] = h_num_neigh(receiver);
    for (int edge=0; edge<num_edges; ++edge)
        schedule_neigh_indices[edge] = h_neigh_indices(edge);

    if (factorized_prepared_graph_generation != 0
        && (schedule_num_neigh != execution_prepared_num_neigh_host
            || schedule_neigh_indices != execution_prepared_neigh_indices_host))
        invalidate_factorized_prepared_graph();

    if (prepare_factorized_schedule_host(
            num_receivers, num_feature_nodes,
            schedule_num_neigh, schedule_neigh_indices)) {
        factorized_execution_space.fence("Execution R1 fallback graph preparation");
        factorized_preparation_fence_count += 1;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::invalidate_factorized_operator_benchmark()
{
    factorized_operator_benchmark_ready = false;
    factorized_operator_benchmark_token = 0;
    factorized_operator_benchmark_graph_generation = 0;
    factorized_operator_benchmark_evaluation_epoch = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::begin_factorized_production_evaluation()
{
    if (alchemical_weights_active())
        validate_alchemical_execution();
    begin_metal_evaluation();
    if (uses_direct_execution(streamed_edges)
        && !single_layer_readout
        && !(foundation_pipeline_ready() && foundation_tile_v4_active)
        && !factorized_observer_enabled
        && !execution_parameter_gradients_enabled
        && !jit_host_plugin_ready() && !jit_device_plugin_ready())
        throw std::runtime_error(
            "streamed_edges='direct' requires a loaded RTC artifact; "
            "direct execution does not fall back to another algorithm.");
    invalidate_factorized_operator_benchmark();
    factorized_completed_evaluation_epoch = 0;
    factorized_completed_evaluation_graph_generation = 0;
    foundation_pipeline_positions_geometry_generation = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::complete_factorized_prepared_evaluation(
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::logic_error(
            "Cannot complete a Execution R1 evaluation for a stale prepared graph.");
    factorized_completed_evaluation_epoch_counter += 1;
    if (factorized_completed_evaluation_epoch_counter == 0)
        factorized_completed_evaluation_epoch_counter += 1;
    factorized_completed_evaluation_epoch =
        factorized_completed_evaluation_epoch_counter;
    factorized_completed_evaluation_graph_generation = graph_generation;
}


template <typename Precision>
void MACEKokkos<Precision>::invalidate_factorized_prepared_graph()
{
    if (alchemical_weights_active()) {
        factorized_execution_space.fence("Release alchemical graph coefficients");
        alchemical_node_weights = {};
        alchemical_edge_weights = {};
    }
    factorized_prepared_graph_generation = 0;
    factorized_prepared_geometry_graph_generation = 0;
    factorized_prepared_batch_graph_generation = 0;
    factorized_prepared_geometry_fractional = false;
    factorized_prepared_geometry_uses_shifts = false;
    factorized_prepared_geometry_segmented = false;
    execution_prepared_batch_edge_offsets_host.clear();
    invalidate_factorized_operator_benchmark();
    factorized_completed_evaluation_epoch = 0;
    factorized_completed_evaluation_graph_generation = 0;
    foundation_pipeline_positions_geometry_generation = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::release_dual_layer_source_schedule()
{
    const std::size_t released_bytes = dual_layer_source_schedule_bytes;
    const bool allocated = dual_layer_tile_segment_offsets.extent(0) != 0
        || dual_layer_segment_source_ids.extent(0) != 0
        || dual_layer_segment_edge_offsets.extent(0) != 0
        || dual_layer_source_edges.extent(0) != 0;
    if (allocated) {
        factorized_execution_space.fence(
            "Release previous dual-layer source schedule");
        factorized_preparation_fence_count += 1;
    }
    if (factorized_schedule_bytes >= released_bytes)
        factorized_schedule_bytes -= released_bytes;
    else
        factorized_schedule_bytes = 0;
    if (low_memory_selected_estimate >= released_bytes)
        low_memory_selected_estimate -= released_bytes;
    else
        low_memory_selected_estimate = 0;
    if (execution_planned_bytes >= released_bytes)
        execution_planned_bytes -= released_bytes;
    else
        execution_planned_bytes = 0;
    dual_layer_tile_segment_offsets = {};
    dual_layer_segment_source_ids = {};
    dual_layer_segment_edge_offsets = {};
    dual_layer_source_edges = {};
    dual_layer_tile_segment_offsets_host.clear();
    dual_layer_source_segments = 0;
    dual_layer_active_tile = 0;
    dual_layer_active_segment_begin = 0;
    dual_layer_active_segment_count = 0;
    dual_layer_source_schedule_bytes = 0;
    dual_layer_source_schedule_preparation_explicit_scratch_bytes = 0;
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph(
    const int num_nodes,
    const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    return prepare_factorized_graph(
        num_nodes, num_nodes, node_types, num_neigh, neigh_indices, neigh_types);
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph(
    const int num_receivers,
    const int num_feature_nodes,
    const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    if (num_receivers < 0 || num_feature_nodes < num_receivers
        || node_types.size() != static_cast<std::size_t>(num_receivers)
        || num_neigh.size() != static_cast<std::size_t>(num_receivers)
        || neigh_indices.size() != neigh_types.size())
        throw std::invalid_argument(
            "Prepared Execution R1 graph extents are inconsistent.");
    std::vector<int> receiver_feature_indices(
        static_cast<std::size_t>(num_receivers));
    std::iota(
        receiver_feature_indices.begin(), receiver_feature_indices.end(), 0);
    std::vector<int> feature_types(
        static_cast<std::size_t>(num_feature_nodes), 0);
    std::copy(node_types.begin(), node_types.end(), feature_types.begin());
    for (std::size_t edge=0; edge<neigh_indices.size(); ++edge) {
        const int source = neigh_indices[edge];
        if (source >= 0 && source < num_feature_nodes)
            feature_types[static_cast<std::size_t>(source)] = neigh_types[edge];
    }
    return prepare_factorized_graph(
        num_receivers, num_feature_nodes, receiver_feature_indices, node_types,
        feature_types, num_neigh, neigh_indices, neigh_types);
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph(
    const int requested_num_receivers,
    const int requested_num_feature_nodes,
    const std::span<const int> requested_receiver_feature_indices,
    const std::span<const int> requested_node_types,
    const std::span<const int> requested_feature_types,
    const std::span<const int> requested_num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    const auto start = std::chrono::steady_clock::now();
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "A prepared factorized graph cannot change during a distributed evaluation.");
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "Prepared Execution R1 graphs require streamed_edges='factorized'.");
    if (!single_layer_readout
        && !factorized_observer_enabled
        && !execution_parameter_gradients_enabled
        && !jit_host_plugin_ready() && !jit_device_plugin_ready())
        throw std::runtime_error(direct_artifact_requirement_message());
    if (requested_num_receivers < 0
        || requested_num_feature_nodes < requested_num_receivers
        || requested_receiver_feature_indices.size()
            != static_cast<std::size_t>(requested_num_receivers)
        || requested_node_types.size()
            != static_cast<std::size_t>(requested_num_receivers)
        || requested_feature_types.size()
            != static_cast<std::size_t>(requested_num_feature_nodes)
        || requested_num_neigh.size()
            != static_cast<std::size_t>(requested_num_receivers)
        || neigh_indices.size() != neigh_types.size())
        throw std::invalid_argument(
            "Prepared Execution R1 graph extents are inconsistent.");
    validate_graph_cardinality(
        static_cast<std::size_t>(requested_num_receivers),
        static_cast<std::size_t>(requested_num_feature_nodes),
        neigh_indices.size());
    if (direct_foundation_pipeline_enabled
        && foundation_distributed_phase != FoundationDistributedPhase::idle)
        throw std::logic_error(
            "A staged distributed evaluation is already active; the "
            "prepared graph cannot change.");
    // Adjoint reuse has no alias for a feature-sized adjoint: a pinned reuse
    // request is refused before any prepared state changes.
    if (direct_foundation_pipeline_enabled
        && requested_num_feature_nodes > requested_num_receivers
        && mh0_state_policy_pinned
        && mh0_state_policy == MH0StatePolicy::reuse_adjoints)
        throw std::invalid_argument(
            foundation_ghost_feature_adjoint_reuse_message());
    // A two-layer distributed rank prepares its owned receivers only: every
    // other local feature is a ghost receiver row that owns no edge. Expand
    // here so the prepared graph has num_receivers == num_feature_nodes with
    // the owned rows first; the angular h1 slabs then address every row with
    // the packet's feature-count node stride. The owned count rides on the
    // evaluator for the distributed entries. Single-layer keeps its
    // receiver-owned slabs and its own ghost handling.
    const int num_feature_nodes = requested_num_feature_nodes;
    int num_receivers = requested_num_receivers;
    std::span<const int> receiver_feature_indices =
        requested_receiver_feature_indices;
    std::span<const int> node_types = requested_node_types;
    std::span<const int> num_neigh = requested_num_neigh;
    std::vector<int> expanded_receivers;
    std::vector<int> expanded_node_types;
    std::vector<int> expanded_num_neigh;
    if (direct_foundation_pipeline_enabled && !single_layer_readout
        && requested_num_receivers < requested_num_feature_nodes) {
        if (has_field_coupling)
            throw std::invalid_argument(
                "Staged distributed execution does not support field coupling.");
        for (std::size_t receiver = 0;
             receiver < requested_receiver_feature_indices.size(); ++receiver)
            if (requested_receiver_feature_indices[receiver]
                != static_cast<int>(receiver))
                throw std::invalid_argument(
                    "Staged distributed execution requires identity "
                    "receiver feature indices.");
        expanded_receivers.resize(
            static_cast<std::size_t>(num_feature_nodes));
        std::iota(expanded_receivers.begin(), expanded_receivers.end(), 0);
        expanded_node_types.assign(
            requested_feature_types.begin(), requested_feature_types.end());
        expanded_num_neigh.assign(
            static_cast<std::size_t>(num_feature_nodes), 0);
        std::copy(requested_num_neigh.begin(), requested_num_neigh.end(),
            expanded_num_neigh.begin());
        receiver_feature_indices = std::span<const int>(
            expanded_receivers.data(), expanded_receivers.size());
        node_types = std::span<const int>(
            expanded_node_types.data(), expanded_node_types.size());
        num_neigh = std::span<const int>(
            expanded_num_neigh.data(), expanded_num_neigh.size());
        num_receivers = num_feature_nodes;
    }
    const auto prepared_receiver_feature_indices = std::vector<int>(
        receiver_feature_indices.begin(), receiver_feature_indices.end());
    const auto prepared_node_types = std::vector<int>(
        node_types.begin(), node_types.end());
    const auto prepared_feature_types = std::vector<int>(
        requested_feature_types.begin(), requested_feature_types.end());
    const auto prepared_num_neigh = std::vector<int>(
        num_neigh.begin(), num_neigh.end());
    const auto prepared_neigh_indices = std::vector<int>(
        neigh_indices.begin(), neigh_indices.end());
    const auto prepared_neigh_types = std::vector<int>(
        neigh_types.begin(), neigh_types.end());
    for (const int type : prepared_node_types)
        if (type < 0 || type >= static_cast<int>(atomic_numbers_host.size()))
            throw std::out_of_range(
                "Prepared Execution R1 node type is out of range.");
    for (const int type : prepared_feature_types)
        if (type < 0 || type >= static_cast<int>(atomic_numbers_host.size()))
            throw std::out_of_range(
                "Prepared Execution R1 feature type is out of range.");
    for (std::size_t receiver=0;
         receiver<prepared_receiver_feature_indices.size(); ++receiver) {
        const int feature = prepared_receiver_feature_indices[receiver];
        if (feature < 0 || feature >= num_feature_nodes)
            throw std::out_of_range(
                "Prepared Execution R1 receiver feature index is out of range.");
        if (prepared_node_types[receiver]
            != prepared_feature_types[static_cast<std::size_t>(feature)])
            throw std::invalid_argument(
                "Prepared Execution R1 receiver and feature types disagree.");
    }
    {
        std::vector<unsigned char> receiver_features_seen(
            static_cast<std::size_t>(num_feature_nodes), 0);
        for (const int feature : prepared_receiver_feature_indices) {
            if (receiver_features_seen[static_cast<std::size_t>(feature)] != 0)
                throw std::invalid_argument(
                    "Prepared Execution R1 receiver feature indices must be unique.");
            receiver_features_seen[static_cast<std::size_t>(feature)] = 1;
        }
    }
    for (const int type : prepared_neigh_types)
        if (type < 0 || type >= static_cast<int>(atomic_numbers_host.size()))
            throw std::out_of_range(
                "Prepared Execution R1 neighbor type is out of range.");
    for (const int source : prepared_neigh_indices)
        if (source < 0 || source >= num_feature_nodes)
            throw std::out_of_range(
                "Prepared Execution R1 source index is out of range.");
    if (direct_foundation_pipeline_enabled)
        for (std::size_t edge=0; edge<prepared_neigh_indices.size(); ++edge)
            if (prepared_neigh_types[edge]
                != prepared_feature_types[prepared_neigh_indices[edge]])
                throw std::invalid_argument(
                    "Foundation pipeline neighbor types must match source feature types.");

    const bool same_identity = factorized_prepared_graph_generation != 0
        && num_feature_nodes == execution_prepared_num_feature_nodes
        && requested_num_receivers == execution_prepared_owned_receivers
        && prepared_receiver_feature_indices
            == execution_prepared_receiver_feature_indices_host
        && prepared_node_types == execution_prepared_node_types_host
        && prepared_feature_types == execution_prepared_feature_types_host
        && prepared_num_neigh == execution_prepared_num_neigh_host
        && prepared_neigh_indices == execution_prepared_neigh_indices_host
        && prepared_neigh_types == execution_prepared_neigh_types_host
        && !factorized_schedule_dirty;
    // CSR identity omits segment boundaries and the physical-to-virtual map.
    // Retained weighted batches stream positions without calling prepare again.
    const bool weighted_batch = alchemical_weights_active()
        && factorized_prepared_batch_graph_generation != 0;
    if (same_identity && !weighted_batch) {
        factorized_last_graph_prepare_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        return factorized_prepared_graph_generation;
    }

    invalidate_factorized_prepared_graph();
    release_dual_layer_source_schedule();
    select_low_memory_policy_for_graph(
        num_receivers, num_feature_nodes, prepared_neigh_indices.size(),
        prepared_num_neigh, false);
    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active) {
        for (std::size_t edge=0; edge<prepared_neigh_indices.size(); ++edge)
            if (prepared_neigh_types[edge]
                != prepared_feature_types[prepared_neigh_indices[edge]])
                throw std::invalid_argument(
                    "Fixed-workspace tiled neighbor types must match source feature types.");
    }
    const std::size_t graph_replacements_before =
        factorized_graph_device_replacement_count;
    prepare_factorized_schedule_host(
        num_receivers, num_feature_nodes,
        prepared_num_neigh, prepared_neigh_indices);
    if (dual_layer_tiled_plan_active)
        prepare_dual_layer_tile_source_schedule_host(
            num_receivers, num_feature_nodes,
            prepared_num_neigh, prepared_neigh_indices);
    if (single_layer_tiled_plan_active)
        prepare_single_layer_tiled_workspace(num_receivers);
    if (dual_layer_tiled_plan_active)
        prepare_dual_layer_tiled_workspace(num_receivers, num_feature_nodes);
    const bool staged_tiled = foundation_pipeline_tiled_plan_active;
#ifdef KOKKOS_ENABLE_CUDA
    const bool prepared_r1_admitted = direct_foundation_enabled
        && std::is_same_v<Precision,float>
        && num_receivers == num_feature_nodes
        && num_channels == 128
        && l_max == 3
        && L_max == 1
        && !single_layer_readout
        && !single_layer_tiled_plan_active
        && !dual_layer_tiled_plan_active
        && !staged_tiled
        && !use_receiver_local_phi1()
        && !use_channel_tiled_phi1()
        && edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
#else
    const bool prepared_r1_admitted = false;
#endif
    reserve_execution_geometry_workspace(
        static_cast<int>(prepared_neigh_indices.size()));
    copy_int_prefix(
        factorized_execution_space,
        execution_prepared_receiver_feature_indices_storage,
        execution_prepared_receiver_feature_indices,
        prepared_receiver_feature_indices);
    copy_int_prefix(
        factorized_execution_space, execution_prepared_node_types_storage,
        execution_prepared_node_types, prepared_node_types);
    copy_int_prefix(
        factorized_execution_space, execution_prepared_feature_types_storage,
        execution_prepared_feature_types, prepared_feature_types);
    copy_int_prefix(
        factorized_execution_space, execution_prepared_num_neigh_storage,
        execution_prepared_num_neigh, prepared_num_neigh);
    copy_int_prefix(
        factorized_execution_space, execution_prepared_neigh_indices_storage,
        execution_prepared_neigh_indices, prepared_neigh_indices);
    execution_prepared_r1_pair_types = {};
    execution_prepared_r1_active = {};
    execution_prepared_r1_spline_intervals = {};
    execution_prepared_r1_local_coordinates = {};
    const auto host_type_to_active = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), type_to_active);
    if (prepared_r1_admitted) {
        execution_prepared_r1_pair_types = Kokkos::subview(
            execution_prepared_r1_pair_types_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        execution_prepared_r1_active = Kokkos::subview(
            execution_prepared_r1_active_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        execution_prepared_r1_spline_intervals = Kokkos::subview(
            execution_prepared_r1_spline_intervals_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        execution_prepared_r1_local_coordinates = Kokkos::subview(
            execution_prepared_r1_local_coordinates_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        std::vector<int> r1_pair_types(prepared_neigh_types.size());
        for (int receiver=0, edge=0; receiver<num_receivers; ++receiver) {
            const int receiver_type = host_type_to_active(
                prepared_node_types[receiver]);
            for (int offset=0; offset<prepared_num_neigh[receiver];
                 ++offset, ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_neigh_types[edge]);
                const int lower = std::min(receiver_type, neighbor_type);
                const int upper = std::max(receiver_type, neighbor_type);
                r1_pair_types[edge] = lower
                    * (2*num_active_types-lower-1)/2 + upper;
            }
        }
        auto r1_pair_types_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(
                r1_pair_types.data(), r1_pair_types.size());
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_r1_pair_types,
            r1_pair_types_host);
    }
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active)
        copy_int_prefix(
            factorized_execution_space, execution_prepared_neigh_types_storage,
            execution_prepared_neigh_types, prepared_neigh_types);
    else {
        execution_prepared_neigh_types = {};
        execution_prepared_edge_types = {};
        execution_prepared_r0_edge_types = {};
        execution_prepared_neighbor_offsets = {};
        execution_prepared_neighbor_edges = {};
    }
    // The staged tiled walk skips the R0 segment table's fill below, so its
    // graph leaves the offsets unbound as well.
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active
        && !staged_tiled)
        execution_prepared_neighbor_offsets = Kokkos::subview(
            execution_prepared_neighbor_offsets_storage,
            Kokkos::make_pair(
                std::size_t(0),
                static_cast<std::size_t>(num_receivers)
                    *(static_cast<std::size_t>(num_active_types)+1)));
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active
        && !staged_tiled) {
        execution_prepared_edge_types = Kokkos::subview(
            execution_prepared_edge_types_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        execution_prepared_r0_edge_types = Kokkos::subview(
            execution_prepared_r0_edge_types_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        execution_prepared_neighbor_edges = Kokkos::subview(
            execution_prepared_neighbor_edges_storage,
            Kokkos::make_pair(std::size_t(0), prepared_neigh_types.size()));
        std::vector<int> segment_offsets(
            static_cast<std::size_t>(num_receivers)
                *(static_cast<std::size_t>(num_active_types)+1), 0);
        std::vector<int> segment_edges(prepared_neigh_types.size());
        std::vector<int> r0_edge_types(prepared_neigh_types.size());
        for (int receiver=0; receiver<num_receivers; ++receiver) {
            const int begin = execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver));
            const int end = begin+prepared_num_neigh[receiver];
            const int receiver_type = host_type_to_active(
                prepared_node_types[receiver]);
            const std::size_t base = static_cast<std::size_t>(receiver)
                *(static_cast<std::size_t>(num_active_types)+1);
            for (int edge=begin; edge<end; ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_neigh_types[edge]);
                segment_offsets[base+neighbor_type+1] += 1;
                // R0 tables are materialized for ordered receiver/neighbor
                // pairs; this differs from the symmetric density convention.
                r0_edge_types[edge] = symmetrix::standard_r0::ordered_pair_id(
                    receiver_type, neighbor_type, num_active_types);
            }
            for (int type=0; type<num_active_types; ++type)
                segment_offsets[base+type+1] += segment_offsets[base+type];
            std::vector<int> cursor(num_active_types);
            for (int type=0; type<num_active_types; ++type) {
                segment_offsets[base+type] += begin;
                cursor[type] = segment_offsets[base+type];
            }
            segment_offsets[base+num_active_types] += begin;
            for (int edge=begin; edge<end; ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_neigh_types[edge]);
                segment_edges[cursor[neighbor_type]++] = edge;
            }
        }
        auto offsets_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(segment_offsets.data(), segment_offsets.size());
        auto edges_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(segment_edges.data(), segment_edges.size());
        auto r0_types_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(r0_edge_types.data(), r0_edge_types.size());
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_neighbor_offsets,
            offsets_host);
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_neighbor_edges,
            edges_host);
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_r0_edge_types,
            r0_types_host);
    } else if (staged_tiled) {
        execution_prepared_edge_types = {};
        execution_prepared_r0_edge_types = {};
        execution_prepared_neighbor_edges = {};
    }
    update_factorized_schedule_accounting();
    update_factorized_workspace_accounting();
    factorized_execution_space.fence("Execution R1 explicit graph preparation");
    if (direct_foundation_pipeline_enabled)
        ensure_execution_result_capacity(
            num_receivers, num_feature_nodes,
            static_cast<int>(prepared_neigh_indices.size()));
    factorized_preparation_fence_count += 1;
    if (factorized_graph_device_replacement_count
            == graph_replacements_before)
        factorized_graph_device_update_count += 1;

    execution_prepared_receiver_feature_indices_host =
        prepared_receiver_feature_indices;
    execution_receiver_feature_rows_identity = true;
    for (std::size_t node=0; node<prepared_receiver_feature_indices.size(); ++node)
        if (prepared_receiver_feature_indices[node] != static_cast<int>(node)) {
            execution_receiver_feature_rows_identity = false;
            break;
        }
    execution_prepared_node_types_host = prepared_node_types;
    execution_prepared_feature_types_host = prepared_feature_types;
    execution_prepared_num_neigh_host = prepared_num_neigh;
    execution_prepared_neigh_indices_host = prepared_neigh_indices;
    execution_prepared_neigh_types_host = prepared_neigh_types;
    execution_prepared_num_feature_nodes = num_feature_nodes;
    execution_prepared_owned_receivers = requested_num_receivers;
    factorized_graph_generation_counter += 1;
    if (factorized_graph_generation_counter == 0)
        factorized_graph_generation_counter += 1;
    factorized_prepared_graph_generation = factorized_graph_generation_counter;
    prepare_foundation_pipeline_graph_state();
    factorized_prepared_graph_staged_tiled = staged_tiled;
    factorized_prepared_graph_count += 1;
    factorized_last_graph_prepare_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    return factorized_prepared_graph_generation;
}

template <typename Precision>
bool MACEKokkos<Precision>::alchemical_weights_active() const
{
    return alchemical_node_weights.extent(0) != 0
        || alchemical_edge_weights.extent(0) != 0;
}

template <typename Precision>
void MACEKokkos<Precision>::validate_alchemical_execution() const
{
    if (metal_r0_module_ready() || metal_r1_module_ready()
        || metal_m0_module_ready() || metal_m1_module_ready())
        throw std::invalid_argument(
            "Alchemical coefficients do not support Metal execution.");
    if (!uses_direct_execution(streamed_edges))
        throw std::invalid_argument(
            "Alchemical coefficients require prepared direct execution.");
    // The weights reach the stages through the packet of an admitted bundle.
    if (direct_foundation_pipeline_enabled && !foundation_pipeline_ready())
        throw std::invalid_argument(
            "staged alchemical requires an admitted stage bundle");
    if (!compact_radial_model
        || num_interactions != 2 || single_layer_readout
        || first_interaction_residual)
        throw std::invalid_argument(
            "Alchemical coefficients require a standard compact two-interaction MACE or MACEField model.");
    if (has_field_coupling) {
        if (!direct_foundation_pipeline_enabled || !foundation_pipeline_ready())
            throw std::invalid_argument(
                "Alchemical MACEField execution requires the staged foundation pipeline.");
        if (!h1_affine_pre_linear_up())
            throw std::invalid_argument(
                "Alchemical MACEField execution requires the pre_linear_up H1 basis.");
        if constexpr (!std::is_same_v<Precision, float>)
            throw std::invalid_argument(
                "Alchemical MACEField staged execution supports FP32 evaluators only.");
    } else if (h1_affine_pre_linear_up()) {
        throw std::invalid_argument(
            "Alchemical execution does not support pre_linear_up H1 maps on non-field models.");
    }
    if (available_heads.size() > 1 && selected_head.empty())
        throw std::invalid_argument(
            "Alchemical coefficients require one selected prediction head.");
    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active)
        throw std::invalid_argument(
            "Alchemical coefficients do not support tiled fixed-workspace execution.");
    if (execution_parameter_gradients_enabled || factorized_observer_enabled)
        throw std::invalid_argument(
            "Alchemical coefficients do not support parameter gradients or execution observers.");
    if (!direct_foundation_pipeline_enabled) {
        if (!r0_supports_low_memory())
            throw std::invalid_argument(
                "Alchemical coefficients require a state-free builtin v2 or generated R0 "
                "operator; generic and v1 R0 execution are unsupported.");
        if (!use_factorized_direct_inference())
            throw std::invalid_argument(
                "Alchemical coefficients require a loaded direct RTC artifact without fallback.");
    }
    if (factorized_prepared_graph_generation == 0 || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Alchemical coefficients require a current prepared graph.");
    // The distributed entries expand every local feature into a receiver
    // row, so the feature count no longer records the ghost split; the owned
    // receiver count does.
    if (execution_prepared_owned_receivers
            < static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "Alchemical coefficients do not support distributed prepared graphs.");
    for (std::size_t node=0;
         node<execution_prepared_receiver_feature_indices_host.size(); ++node)
        if (execution_prepared_receiver_feature_indices_host[node]
                != static_cast<int>(node))
            throw std::invalid_argument(
                "Alchemical coefficients require identity receiver feature indices.");
}

template <typename Precision>
void MACEKokkos<Precision>::set_alchemical_weights(
    const std::uint64_t graph_generation,
    const std::span<const double> node_weights,
    const std::span<const double> edge_weights)
{
    validate_model_capability(MACEModelCapability::alchemical);
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Alchemical coefficient graph token is stale; prepare the graph again.");
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "Alchemical coefficients cannot change during a distributed evaluation.");
    validate_alchemical_execution();
    if (node_weights.size() != execution_prepared_node_types.extent(0)
        || edge_weights.size() != execution_prepared_neigh_indices.extent(0))
        throw std::invalid_argument(
            "Alchemical coefficient extents must match the prepared nodes and edges.");
    const auto valid_coefficient = [] (const double value) {
        // std::isfinite can be folded to true under the core's -ffast-math.
        static_assert(std::numeric_limits<double>::is_iec559);
        constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
        return (std::bit_cast<std::uint64_t>(value) & exponent) != exponent
            && value >= 0.0;
    };
    if (!std::all_of(node_weights.begin(), node_weights.end(), valid_coefficient)
        || !std::all_of(edge_weights.begin(), edge_weights.end(), valid_coefficient))
        throw std::invalid_argument(
            "Alchemical coefficients must be finite and nonnegative.");

    // Stage both arrays before replacing either published view. Synchronous
    // copies also protect host input lifetimes and retire preceding evaluations.
    Kokkos::View<double*> candidate_nodes(
        Kokkos::view_alloc("Alchemical node coefficients", Kokkos::WithoutInitializing),
        node_weights.size());
    Kokkos::View<double*> candidate_edges;
    if (!edge_weights.empty())
        candidate_edges = Kokkos::View<double*>(
            Kokkos::view_alloc("Alchemical edge coefficients", Kokkos::WithoutInitializing),
            edge_weights.size());
    Kokkos::deep_copy(candidate_nodes,
        Kokkos::View<const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            node_weights.data(), node_weights.size()));
    if (!edge_weights.empty())
        Kokkos::deep_copy(candidate_edges,
            Kokkos::View<const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                edge_weights.data(), edge_weights.size()));
    Kokkos::fence("Publish alchemical graph coefficients");
    alchemical_node_weights = std::move(candidate_nodes);
    alchemical_edge_weights = std::move(candidate_edges);
    // The gathered stream holds the previous coefficients: the next walk
    // re-gathers them instead of serving this update stale.
    foundation_pipeline_active_stream_valid = false;
    invalidate_factorized_operator_benchmark();
    factorized_completed_evaluation_epoch = 0;
    factorized_completed_evaluation_graph_generation = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::clear_alchemical_weights()
{
    if (!alchemical_weights_active())
        return;
    factorized_execution_space.fence("Clear alchemical graph coefficients");
    alchemical_node_weights = {};
    alchemical_edge_weights = {};
    foundation_pipeline_edge_weights = {};
    foundation_pipeline_node_weights = {};
    foundation_pipeline_active_stream_valid = false;
    invalidate_factorized_operator_benchmark();
    factorized_completed_evaluation_epoch = 0;
    factorized_completed_evaluation_graph_generation = 0;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_single_layer_tiled_workspace(
    const int num_receivers)
{
    if (!single_layer_tiled_plan_active)
        return;
    const int capacity = std::min(
        num_receivers, single_layer_workspace_receiver_limit);
    if (num_receivers == 0) {
        single_layer_workspace_active_capacity = 0;
        single_layer_workspace_active_edge_capacity = 0;
        return;
    }
    int edge_capacity = 0;
    for (int receiver_begin=0; receiver_begin<num_receivers;) {
        const int receiver_end = receiver_begin
            +std::min(capacity, num_receivers-receiver_begin);
        const int edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int edge_end = receiver_end == num_receivers
            ? execution_active_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        edge_capacity = std::max(edge_capacity, edge_end-edge_begin);
        receiver_begin = receiver_end;
    }
    single_layer_workspace_active_edge_capacity = edge_capacity;

    const std::size_t precision_per_receiver =
        (2*static_cast<std::size_t>(num_lm)
         +2*static_cast<std::size_t>(num_LM)+1)
        *static_cast<std::size_t>(num_channels);
    single_layer_workspace_receiver_bytes = checked_workspace_sum(
        "single-layer workspace receiver bytes",
        {precision_per_receiver*sizeof(Precision),
         static_cast<std::size_t>(num_channels)*sizeof(double),
         sizeof(double), sizeof(int)});
    const std::size_t precision_bytes = checked_workspace_product(
        "single-layer precision workspace bytes",
        {static_cast<std::size_t>(capacity), precision_per_receiver,
         sizeof(Precision)});
    const std::size_t double_offset = checked_workspace_align_up(
        "single-layer FP64 workspace alignment", precision_bytes,
        alignof(double));
    const std::size_t required_bytes = checked_workspace_sum(
        "single-layer workspace bytes",
        {double_offset,
         checked_workspace_product(
             "single-layer H2 slot",
             {static_cast<std::size_t>(capacity),
              static_cast<std::size_t>(num_channels), sizeof(double)}),
         checked_workspace_product(
             "single-layer density slot",
             {static_cast<std::size_t>(capacity), sizeof(double)}),
         checked_workspace_product(
             "single-layer receiver-offset slot",
             {static_cast<std::size_t>(capacity), sizeof(int)})});
    single_layer_workspace_active_capacity = capacity;
    single_layer_workspace_planned_edge_capacity = std::max(
        single_layer_workspace_planned_edge_capacity, edge_capacity);
    const std::size_t geometry_bytes_per_edge =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64
        ? std::size_t(3)*sizeof(Precision)
        : std::size_t(3)*sizeof(double);
    single_layer_workspace_edge_bytes = checked_workspace_sum(
        "single-layer edge workspace bytes",
        {checked_workspace_product(
             "single-layer harmonic workspace bytes",
             {static_cast<std::size_t>(
                  single_layer_workspace_planned_edge_capacity),
              static_cast<std::size_t>(num_lm), sizeof(Precision)}),
         checked_workspace_product(
             "single-layer directed-force workspace bytes",
             {static_cast<std::size_t>(
                  single_layer_workspace_planned_edge_capacity),
              std::size_t(3), sizeof(double)}),
         checked_workspace_product(
             "single-layer geometry workspace bytes",
             {static_cast<std::size_t>(
                  single_layer_workspace_planned_edge_capacity),
              geometry_bytes_per_edge}),
         checked_workspace_product(
             "single-layer radius workspace bytes",
             {static_cast<std::size_t>(
                  single_layer_workspace_planned_edge_capacity),
              sizeof(double)}),
         checked_workspace_product(
             "single-layer neighbor-type workspace bytes",
             {static_cast<std::size_t>(
                  single_layer_workspace_planned_edge_capacity),
              sizeof(int)})});
    if (single_layer_workspace_arena.data() != nullptr
        && single_layer_workspace_planned_capacity >= capacity) {
        single_layer_workspace_reuses += 1;
        return;
    }

    factorized_execution_space.fence("Replace single-layer tiled workspace");
    A0 = {};
    A0_adj = {};
    M0 = {};
    M0_adj = {};
    H1 = {};
    H1_adj = {};
    M1 = {};
    M1_adj = {};
    H2 = {};
    H2_adj = {};
    standard_r0_density_state = {};
    mh0_a0_scale_adjoint = {};
    single_layer_workspace_a0 = {};
    single_layer_workspace_a0_adjoint = {};
    single_layer_workspace_equivariant_a = {};
    single_layer_workspace_equivariant_b = {};
    single_layer_workspace_m1 = {};
    single_layer_workspace_h2 = {};
    single_layer_workspace_density = {};
    single_layer_workspace_first_neigh = {};
    single_layer_workspace_arena = {};

    const std::size_t arena_words = (required_bytes+sizeof(std::uint64_t)-1)
        /sizeof(std::uint64_t);
    single_layer_workspace_arena = decltype(single_layer_workspace_arena)(
        Kokkos::view_alloc(
            "Single-layer tiled workspace", Kokkos::WithoutInitializing),
        arena_words);
    auto* raw = reinterpret_cast<unsigned char*>(
        single_layer_workspace_arena.data());
    std::size_t offset = 0;
    single_layer_workspace_a0 = make_tracked_workspace_alias<
        decltype(single_layer_workspace_a0)>(
            single_layer_workspace_arena,
            reinterpret_cast<Precision*>(raw+offset),
            capacity, num_lm, num_channels);
    offset += checked_workspace_product(
        "single-layer A0 slot",
        {static_cast<std::size_t>(capacity), static_cast<std::size_t>(num_lm),
         static_cast<std::size_t>(num_channels), sizeof(Precision)});
    single_layer_workspace_a0_adjoint = make_tracked_workspace_alias<
        decltype(single_layer_workspace_a0_adjoint)>(
            single_layer_workspace_arena,
            reinterpret_cast<Precision*>(raw+offset),
            capacity, num_lm, num_channels);
    offset += checked_workspace_product(
        "single-layer A0 adjoint slot",
        {static_cast<std::size_t>(capacity), static_cast<std::size_t>(num_lm),
         static_cast<std::size_t>(num_channels), sizeof(Precision)});
    single_layer_workspace_equivariant_a = make_tracked_workspace_alias<
        decltype(single_layer_workspace_equivariant_a)>(
            single_layer_workspace_arena,
            reinterpret_cast<Precision*>(raw+offset),
            capacity, num_LM, num_channels);
    offset += checked_workspace_product(
        "single-layer equivariant A slot",
        {static_cast<std::size_t>(capacity), static_cast<std::size_t>(num_LM),
         static_cast<std::size_t>(num_channels), sizeof(Precision)});
    single_layer_workspace_equivariant_b = make_tracked_workspace_alias<
        decltype(single_layer_workspace_equivariant_b)>(
            single_layer_workspace_arena,
            reinterpret_cast<Precision*>(raw+offset),
            capacity, num_LM, num_channels);
    offset += checked_workspace_product(
        "single-layer equivariant B slot",
        {static_cast<std::size_t>(capacity), static_cast<std::size_t>(num_LM),
         static_cast<std::size_t>(num_channels), sizeof(Precision)});
    single_layer_workspace_m1 = make_tracked_workspace_alias<
        decltype(single_layer_workspace_m1)>(
        single_layer_workspace_arena,
        reinterpret_cast<Precision*>(raw+offset), capacity, num_channels);
    offset += checked_workspace_product(
        "single-layer M1 slot",
        {static_cast<std::size_t>(capacity),
         static_cast<std::size_t>(num_channels), sizeof(Precision)});
    offset = checked_workspace_align_up(
        "single-layer FP64 workspace alignment", offset, alignof(double));
    single_layer_workspace_h2 = make_tracked_workspace_alias<
        decltype(single_layer_workspace_h2)>(
        single_layer_workspace_arena,
        reinterpret_cast<double*>(raw+offset), capacity, num_channels);
    offset += checked_workspace_product(
        "single-layer H2 slot",
        {static_cast<std::size_t>(capacity),
         static_cast<std::size_t>(num_channels), sizeof(double)});
    single_layer_workspace_density = make_tracked_workspace_alias<
        decltype(single_layer_workspace_density)>(
        single_layer_workspace_arena,
        reinterpret_cast<double*>(raw+offset), capacity);
    offset += checked_workspace_product(
        "single-layer density slot",
        {static_cast<std::size_t>(capacity), sizeof(double)});
    single_layer_workspace_first_neigh = make_tracked_workspace_alias<
        decltype(single_layer_workspace_first_neigh)>(
        single_layer_workspace_arena,
        reinterpret_cast<int*>(raw+offset), capacity);
    offset += checked_workspace_product(
        "single-layer receiver-offset slot",
        {static_cast<std::size_t>(capacity), sizeof(int)});
    if (offset != required_bytes)
        throw std::logic_error("Single-layer workspace slot accounting mismatch.");

    single_layer_workspace_planned_capacity = capacity;
    single_layer_workspace_payload_bytes = required_bytes;
    single_layer_workspace_replacements += 1;
    bind_single_layer_tiled_workspace_batch(capacity);
}

template <typename Precision>
void MACEKokkos<Precision>::bind_single_layer_tiled_workspace_batch(
    const int active_receivers)
{
    if (active_receivers <= 0
        || active_receivers > single_layer_workspace_planned_capacity)
        throw std::logic_error(
            "Single-layer workspace batch exceeds the prepared capacity.");
    const auto rows = Kokkos::make_pair(
        std::size_t(0), static_cast<std::size_t>(active_receivers));
    A0 = Kokkos::subview(
        single_layer_workspace_a0, rows, Kokkos::ALL, Kokkos::ALL);
    A0_adj = Kokkos::subview(
        single_layer_workspace_a0_adjoint, rows, Kokkos::ALL, Kokkos::ALL);
    M0 = Kokkos::subview(
        single_layer_workspace_equivariant_a,
        rows, Kokkos::ALL, Kokkos::ALL);
    H1 = Kokkos::subview(
        single_layer_workspace_equivariant_b,
        rows, Kokkos::ALL, Kokkos::ALL);
    M1 = Kokkos::subview(single_layer_workspace_m1, rows, Kokkos::ALL);
    H2 = Kokkos::subview(single_layer_workspace_h2, rows, Kokkos::ALL);
    standard_r0_density_state = Kokkos::subview(
        single_layer_workspace_density, rows);
    streamed_first_neigh = Kokkos::subview(
        single_layer_workspace_first_neigh, rows);

    M0_adj = {};
    H1_adj = {};
    M1_adj = {};
    H2_adj = {};
    // H2 is dead before M0 reverse. Reuse its leading doubles for the density
    // scale adjoint while retaining the density value in its dedicated slot.
    mh0_a0_scale_adjoint = make_tracked_workspace_alias<
        decltype(mh0_a0_scale_adjoint)>(
        single_layer_workspace_arena,
        single_layer_workspace_h2.data(), active_receivers);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_dual_layer_tiled_workspace(
    const int num_receivers, const int num_feature_nodes)
{
    if (!dual_layer_tiled_plan_active)
        return;
    const int capacity = std::min(
        num_receivers, dual_layer_workspace_receiver_limit);
    const auto channels = static_cast<std::size_t>(num_channels);
    const std::size_t graph_elements = checked_workspace_product(
        "dual-layer graph H1 state",
        {static_cast<std::size_t>(num_feature_nodes),
         static_cast<std::size_t>(num_LM), channels});
    const auto graph_view_fits = [&] (const auto& view) {
        return view.size() >= graph_elements
            && view.extent_int(1) == num_LM
            && view.extent_int(2) == num_channels;
    };
    const bool graph_state_fits = graph_view_fits(dual_layer_graph_h1)
        && graph_view_fits(dual_layer_graph_h1_adjoint);
    if (!graph_state_fits) {
        factorized_execution_space.fence("Replace graph-sized tiled state");
        dual_layer_graph_h1 = decltype(dual_layer_graph_h1)(
            Kokkos::view_alloc(
                "Dual-layer graph H1", Kokkos::WithoutInitializing),
            num_feature_nodes, num_LM, num_channels);
        dual_layer_graph_h1_adjoint = decltype(dual_layer_graph_h1_adjoint)(
            Kokkos::view_alloc(
                "Dual-layer graph H1 adjoint", Kokkos::WithoutInitializing),
            num_feature_nodes, num_LM, num_channels);
    }
    if (A1_inverse_scale.extent(0) > static_cast<std::size_t>(capacity)) {
        factorized_execution_space.fence("Release oversized A1 scale workspace");
        A1_inverse_scale = {};
        a1_scale_factors_ready = false;
    }
    // Format-4 affine state covers the feature graph even on ghost-only ranks.
    ensure_h1_affine_capacity(capacity, num_feature_nodes);
    if (num_receivers == 0) {
        dual_layer_workspace_active_capacity = 0;
        dual_layer_workspace_active_edge_capacity = 0;
        return;
    }
    int edge_capacity = 0;
    for (int receiver_begin=0; receiver_begin<num_receivers;) {
        const int receiver_end = receiver_begin
            +std::min(capacity, num_receivers-receiver_begin);
        const int edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int edge_end = receiver_end == num_receivers
            ? execution_active_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        edge_capacity = std::max(edge_capacity, edge_end-edge_begin);
        receiver_begin = receiver_end;
    }
    dual_layer_workspace_active_capacity = capacity;
    dual_layer_workspace_active_edge_capacity = edge_capacity;
    dual_layer_workspace_planned_edge_capacity = std::max(
        dual_layer_workspace_planned_edge_capacity, edge_capacity);

    const std::size_t receivers = static_cast<std::size_t>(capacity);
    const std::size_t a_slot_elements = checked_workspace_product(
        "dual-layer A slot", {receivers, static_cast<std::size_t>(num_lm), channels});
    const std::size_t equivariant_elements = checked_workspace_product(
        "dual-layer equivariant slot",
        {receivers, static_cast<std::size_t>(num_LM), channels});
    const std::size_t phi_elements = checked_workspace_product(
        "dual-layer Phi1 slot",
        {receivers, static_cast<std::size_t>(num_lme),
         static_cast<std::size_t>(phi1_channel_tile_size)});
    const std::size_t m1_elements = checked_workspace_product(
        "dual-layer M1 slot", {receivers, channels});
    const std::size_t precision_bytes = checked_workspace_product(
        "dual-layer precision slots",
        {checked_workspace_sum(
             "dual-layer precision slots",
             {std::size_t(4)*a_slot_elements, std::size_t(2)*equivariant_elements,
              phi_elements, m1_elements}),
         sizeof(Precision)});
    const std::size_t double_offset = checked_workspace_align_up(
        "dual-layer FP64 workspace alignment", precision_bytes, alignof(double));
    const std::size_t h2_bytes = checked_workspace_product(
        "dual-layer H2 slot", {receivers, channels, sizeof(double)});
    const std::size_t density_bytes = checked_workspace_product(
        "dual-layer density slots", {receivers, std::size_t(2), sizeof(double)});
    const std::size_t first_neigh_bytes = checked_workspace_product(
        "dual-layer receiver offsets", {receivers, sizeof(int)});
    const std::size_t required_bytes = checked_workspace_sum(
        "dual-layer workspace",
        {double_offset, h2_bytes, density_bytes, first_neigh_bytes});
    dual_layer_workspace_receiver_bytes = required_bytes/receivers;
    const std::size_t geometry_bytes_per_edge =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64
        ? std::size_t(3)*sizeof(Precision)
        : std::size_t(3)*sizeof(double);
    dual_layer_workspace_edge_bytes = checked_workspace_product(
        "dual-layer edge workspace",
        {static_cast<std::size_t>(dual_layer_workspace_planned_edge_capacity),
         checked_workspace_sum(
             "dual-layer edge workspace per edge",
             {static_cast<std::size_t>(num_lm)*sizeof(Precision),
              std::size_t(3)*sizeof(double), geometry_bytes_per_edge,
              sizeof(double), std::size_t(2)*sizeof(int)})});

    const bool arena_fits = dual_layer_workspace_arena.data() != nullptr
        && dual_layer_workspace_planned_capacity >= capacity;
    const bool edge_receiver_fits = dual_layer_edge_local_receivers.extent(0)
        >= static_cast<std::size_t>(dual_layer_workspace_planned_edge_capacity);
    if (arena_fits && graph_state_fits && edge_receiver_fits) {
        dual_layer_workspace_reuses += 1;
        bind_dual_layer_phase1_workspace(0, capacity);
        return;
    }

    factorized_execution_space.fence("Replace dual-layer tiled workspace");
    A0 = {};
    A0_adj = {};
    M0 = {};
    M0_adj = {};
    H1 = {};
    H1_adj = {};
    Phi1 = {};
    dPhi1 = {};
    A1 = {};
    A1_adj = {};
    A1_inverse_scale = {};
    a1_scale_factors_ready = false;
    M1 = {};
    M1_adj = {};
    H2 = {};
    H2_adj = {};
    standard_r0_density_state = {};
    mh0_a0_scale_adjoint = {};
    mh0_a1_scale_adjoint = {};

    if (!arena_fits) {
        dual_layer_workspace_a0 = {};
        dual_layer_workspace_a0_adjoint = {};
        dual_layer_workspace_equivariant_a = {};
        dual_layer_workspace_equivariant_b = {};
        dual_layer_workspace_a1 = {};
        dual_layer_workspace_a1_adjoint = {};
        dual_layer_workspace_phi1 = {};
        dual_layer_workspace_m1 = {};
        dual_layer_workspace_h2 = {};
        dual_layer_workspace_density_a0 = {};
        dual_layer_workspace_density_a1 = {};
        dual_layer_workspace_first_neigh = {};
        dual_layer_workspace_arena = {};
        const std::size_t words = (required_bytes+sizeof(std::uint64_t)-1)
            /sizeof(std::uint64_t);
        dual_layer_workspace_arena = decltype(dual_layer_workspace_arena)(
            Kokkos::view_alloc(
                "Dual-layer tiled workspace", Kokkos::WithoutInitializing),
            words);
        auto* raw = reinterpret_cast<unsigned char*>(
            dual_layer_workspace_arena.data());
        std::size_t offset = 0;
        auto* a_slot = reinterpret_cast<Precision*>(raw+offset);
        dual_layer_workspace_a0 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_a0)>(
                dual_layer_workspace_arena, a_slot,
                capacity, num_lm, num_channels);
        offset += a_slot_elements*sizeof(Precision);
        dual_layer_workspace_a0_adjoint = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_a0_adjoint)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_lm, num_channels);
        offset += a_slot_elements*sizeof(Precision);
        dual_layer_workspace_a1 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_a1)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_lm, num_channels);
        offset += a_slot_elements*sizeof(Precision);
        dual_layer_workspace_a1_adjoint = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_a1_adjoint)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_lm, num_channels);
        offset += a_slot_elements*sizeof(Precision);
        dual_layer_workspace_equivariant_a = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_equivariant_a)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_LM, num_channels);
        offset += equivariant_elements*sizeof(Precision);
        dual_layer_workspace_equivariant_b = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_equivariant_b)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_LM, num_channels);
        offset += equivariant_elements*sizeof(Precision);
        dual_layer_workspace_phi1 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_phi1)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_lme, phi1_channel_tile_size);
        offset += phi_elements*sizeof(Precision);
        dual_layer_workspace_m1 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_m1)>(
                dual_layer_workspace_arena,
                reinterpret_cast<Precision*>(raw+offset),
                capacity, num_channels);
        offset += m1_elements*sizeof(Precision);
        offset = checked_workspace_align_up(
            "dual-layer FP64 workspace alignment", offset, alignof(double));
        dual_layer_workspace_h2 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_h2)>(
                dual_layer_workspace_arena,
                reinterpret_cast<double*>(raw+offset), capacity, num_channels);
        offset += h2_bytes;
        dual_layer_workspace_density_a0 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_density_a0)>(
                dual_layer_workspace_arena,
                reinterpret_cast<double*>(raw+offset), capacity);
        offset += receivers*sizeof(double);
        dual_layer_workspace_density_a1 = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_density_a1)>(
                dual_layer_workspace_arena,
                reinterpret_cast<double*>(raw+offset), capacity);
        offset += receivers*sizeof(double);
        dual_layer_workspace_first_neigh = make_tracked_workspace_alias<
            decltype(dual_layer_workspace_first_neigh)>(
                dual_layer_workspace_arena,
                reinterpret_cast<int*>(raw+offset), capacity);
        offset += first_neigh_bytes;
        if (offset != required_bytes)
            throw std::logic_error(
                "Dual-layer workspace slot accounting mismatch.");
        dual_layer_workspace_planned_capacity = capacity;
        dual_layer_workspace_payload_bytes = required_bytes;
    }
    if (!edge_receiver_fits) {
        dual_layer_edge_local_receivers = Kokkos::View<int*>(
            Kokkos::view_alloc(
                "Dual-layer tile-local edge receivers",
                Kokkos::WithoutInitializing),
            static_cast<std::size_t>(dual_layer_workspace_planned_edge_capacity));
    }
    dual_layer_workspace_replacements += 1;
    bind_dual_layer_phase1_workspace(0, capacity);
}

template <typename Precision>
void MACEKokkos<Precision>::bind_dual_layer_phase1_workspace(
    const int receiver_begin, const int receiver_count)
{
    if (receiver_count <= 0
        || receiver_count > dual_layer_workspace_planned_capacity)
        throw std::logic_error(
            "Dual-layer phase-1 batch exceeds the prepared capacity.");
    const auto local_rows = Kokkos::make_pair(
        std::size_t(0), static_cast<std::size_t>(receiver_count));
    A0 = Kokkos::subview(
        dual_layer_workspace_a0, local_rows, Kokkos::ALL, Kokkos::ALL);
    A0_adj = Kokkos::subview(
        dual_layer_workspace_a0_adjoint,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    M0 = Kokkos::subview(
        dual_layer_workspace_equivariant_a,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    H1 = Kokkos::subview(
        dual_layer_workspace_equivariant_b,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    H1_adj = M0;
    standard_r0_density_state = Kokkos::subview(
        dual_layer_workspace_density_a0, local_rows);
    streamed_first_neigh = Kokkos::subview(
        dual_layer_workspace_first_neigh, local_rows);
    M0_adj = {};
}

template <typename Precision>
void MACEKokkos<Precision>::bind_dual_layer_phase2_workspace(
    const int receiver_begin, const int receiver_count)
{
    if (receiver_count <= 0
        || receiver_count > dual_layer_workspace_planned_capacity)
        throw std::logic_error(
            "Dual-layer phase-2 batch exceeds the prepared capacity.");
    const auto local_rows = Kokkos::make_pair(
        std::size_t(0), static_cast<std::size_t>(receiver_count));
    A1 = Kokkos::subview(
        dual_layer_workspace_a1, local_rows, Kokkos::ALL, Kokkos::ALL);
    A1_adj = Kokkos::subview(
        dual_layer_workspace_a1_adjoint,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    Phi1 = Kokkos::subview(
        dual_layer_workspace_phi1, local_rows, Kokkos::ALL, Kokkos::ALL);
    M1 = Kokkos::subview(
        dual_layer_workspace_m1, local_rows, Kokkos::ALL);
    H2 = Kokkos::subview(
        dual_layer_workspace_h2, local_rows, Kokkos::ALL);
    H1 = Kokkos::subview(
        dual_layer_workspace_equivariant_a,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    H1_adj = Kokkos::subview(
        dual_layer_workspace_equivariant_b,
        local_rows, Kokkos::ALL, Kokkos::ALL);
    M0 = {};
    streamed_first_neigh = Kokkos::subview(
        dual_layer_workspace_first_neigh, local_rows);
    // A1_inverse_scale keeps its tile-capacity storage: the next tile refills it.
    a1_scale_factors_ready = false;
    dPhi1 = {};
    M1_adj = {};
    H2_adj = {};
    mh0_a1_scale_adjoint = make_tracked_workspace_alias<
        decltype(mh0_a1_scale_adjoint)>(
            dual_layer_workspace_arena,
            dual_layer_workspace_h2.data(), receiver_count);
    (void)receiver_begin;
}

template <typename Precision>
void MACEKokkos<Precision>::bind_dual_layer_phase3_workspace(
    const int receiver_begin, const int receiver_count)
{
    bind_dual_layer_phase1_workspace(receiver_begin, receiver_count);
    H1_adj = H1;
    mh0_a0_scale_adjoint = make_tracked_workspace_alias<
        decltype(mh0_a0_scale_adjoint)>(
            dual_layer_workspace_arena,
            dual_layer_workspace_h2.data(), receiver_count);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_single_layer_tiled_geometry(
    const int receiver_begin,
    const int receiver_count,
    const int edge_begin,
    const int edge_count)
{
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active)
        throw std::logic_error(
            "Single-layer tiled geometry requires tiled execution.");
    if (receiver_begin < 0 || receiver_count <= 0
        || edge_begin < 0 || edge_count < 0)
        throw std::invalid_argument(
            "Single-layer tiled geometry has invalid edge bounds.");
    const std::size_t receiver_end = static_cast<std::size_t>(receiver_begin)
        +static_cast<std::size_t>(receiver_count);
    const bool compact_geometry = use_compact_edge_geometry();
    const bool explicit_host_geometry =
        single_layer_explicit_xyz_host.extent(0) != 0
        || single_layer_explicit_r_host.extent(0) != 0;
    const bool explicit_device_geometry =
        single_layer_explicit_xyz_device.extent(0) != 0
        || single_layer_explicit_r_device.extent(0) != 0;
    const bool explicit_edge_geometry =
        explicit_host_geometry || explicit_device_geometry;
    const bool explicit_feature_positions =
        single_layer_explicit_feature_positions_device.extent(0) != 0;
    const std::size_t edge_end = static_cast<std::size_t>(edge_begin)
        +static_cast<std::size_t>(edge_count);
    const bool explicit_geometry_fits =
        (explicit_host_geometry
            ? single_layer_explicit_xyz_host.extent(0) >= 3*edge_end
                && single_layer_explicit_r_host.extent(0) >= edge_end
            : single_layer_explicit_xyz_device.extent(0) >= 3*edge_end
                && single_layer_explicit_r_device.extent(0) >= edge_end)
        && single_layer_workspace_xyz.extent(0)
            >= static_cast<std::size_t>(3)*edge_count;
    const bool explicit_feature_positions_fit =
        single_layer_explicit_feature_positions_device.extent(0)
            >= std::size_t(3)*static_cast<std::size_t>(
                execution_prepared_num_feature_nodes)
        && execution_prepared_receiver_feature_indices.extent(0)
            >= receiver_end;
    const bool retained_geometry_fits = factorized_prepared_geometry_uses_shifts
        ? execution_prepared_edge_shifts.extent(0) >= 3*edge_end
            && execution_prepared_reference_positions.extent(0)
                >= std::size_t(3)*execution_prepared_node_types.extent(0)
        : execution_prepared_reference_xyz.extent(0) >= 3*edge_end;
    const auto feature_types = execution_prepared_feature_types.extent(0) == 0
        ? execution_prepared_node_types : execution_prepared_feature_types;
    if (receiver_end > execution_prepared_node_types.extent(0)
        || edge_end > execution_prepared_neigh_indices.extent(0)
        || feature_types.extent(0)
            < static_cast<std::size_t>(execution_prepared_num_feature_nodes)
        || (explicit_edge_geometry
            ? !explicit_geometry_fits
            : explicit_feature_positions
                ? !explicit_feature_positions_fit
                : !retained_geometry_fits)
        || (compact_geometry
            ? execution_prepared_unit_direction.extent(0)
            : single_layer_workspace_xyz.extent(0))
            < static_cast<std::size_t>(3)*edge_count
        || execution_prepared_r.extent(0)
            < static_cast<std::size_t>(edge_count)
        || (dual_layer_tiled_plan_active
                ? dual_layer_workspace_neigh_types.extent(0)
                : single_layer_workspace_neigh_types.extent(0))
            < static_cast<std::size_t>(edge_count))
        throw std::invalid_argument(
            "Single-layer tiled geometry has invalid edge bounds.");

    const auto reference_xyz = execution_prepared_reference_xyz;
    const auto reference_positions = execution_prepared_reference_positions;
    const auto shifts = execution_prepared_edge_shifts;
    const auto cell = execution_prepared_cell;
    const auto edge_sources = execution_prepared_neigh_indices;
    const auto receiver_features =
        execution_prepared_receiver_feature_indices;
    const auto num_neigh = execution_prepared_num_neigh;
    const auto first_neigh = streamed_first_neigh;
    const auto neigh_types = dual_layer_tiled_plan_active
        ? dual_layer_workspace_neigh_types
        : single_layer_workspace_neigh_types;
    const auto edge_local_receivers = dual_layer_edge_local_receivers;
    const bool fill_local_receivers = dual_layer_tiled_plan_active;
    const auto displacements = execution_prepared_displacements;
    const bool fractional_geometry = factorized_prepared_geometry_fractional;
    const bool shift_geometry = factorized_prepared_geometry_uses_shifts;
    const auto direction = execution_prepared_unit_direction;
    const auto radius = execution_prepared_r;
    const auto explicit_xyz = single_layer_workspace_xyz;
    const auto explicit_positions =
        single_layer_explicit_feature_positions_device;
    const auto invalid = execution_prepared_geometry_invalid;
    const double cutoff = r_cut;
    if (explicit_host_geometry) {
        Kokkos::deep_copy(
            factorized_execution_space,
            Kokkos::subview(
                explicit_xyz,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(3)*edge_count)),
            Kokkos::subview(
                single_layer_explicit_xyz_host,
                Kokkos::make_pair(
                    static_cast<std::size_t>(3)*edge_begin,
                    static_cast<std::size_t>(3)*edge_end)));
        Kokkos::deep_copy(
            factorized_execution_space,
            Kokkos::subview(
                radius,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(edge_count))),
            Kokkos::subview(
                single_layer_explicit_r_host,
                Kokkos::make_pair(
                    static_cast<std::size_t>(edge_begin),
                    edge_end)));
    } else if (explicit_device_geometry) {
        Kokkos::deep_copy(
            factorized_execution_space,
            Kokkos::subview(
                explicit_xyz,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(3)*edge_count)),
            Kokkos::subview(
                single_layer_explicit_xyz_device,
                Kokkos::make_pair(
                    static_cast<std::size_t>(3)*edge_begin,
                    static_cast<std::size_t>(3)*edge_end)));
        Kokkos::deep_copy(
            factorized_execution_space,
            Kokkos::subview(
                radius,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(edge_count))),
            Kokkos::subview(
                single_layer_explicit_r_device,
                Kokkos::make_pair(
                    static_cast<std::size_t>(edge_begin), edge_end)));
    }
    using team_policy = Kokkos::TeamPolicy<
        decltype(factorized_execution_space)>;
    using member_type = typename team_policy::member_type;
    Kokkos::parallel_for(
        "MACEKokkos::single_layer_tiled_edge_geometry",
        team_policy(factorized_execution_space, receiver_count, Kokkos::AUTO),
        KOKKOS_LAMBDA (const member_type& team) {
            const int local_receiver = team.league_rank();
            const int receiver = receiver_begin+local_receiver;
            const int local_edge_begin = first_neigh(local_receiver);
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, num_neigh(receiver)),
                [=] (const int neighbor) {
                    const int local_edge = local_edge_begin+neighbor;
                    const int edge = edge_begin+local_edge;
                    if (fill_local_receivers)
                        edge_local_receivers(local_edge) = local_receiver;
                    const std::size_t reference_offset = std::size_t(3)
                        *static_cast<std::size_t>(edge);
                    const int source = edge_sources(edge);
                    neigh_types(local_edge) = feature_types(source);
                    double vector[3];
                    if (explicit_edge_geometry) {
                        const double distance = radius(local_edge);
                        bool valid = Kokkos::isfinite(distance) && distance > 0.0;
                        for (int component=0; component<3; ++component) {
                            vector[component] = explicit_xyz(
                                3*local_edge+component);
                            valid = valid && Kokkos::isfinite(vector[component]);
                        }
                        if (!valid) {
                            Kokkos::atomic_add(&invalid(0), 1);
                            if (compact_geometry) {
                                direction(3*local_edge) = Precision(1);
                                direction(3*local_edge+1) = Precision(0);
                                direction(3*local_edge+2) = Precision(0);
                            } else {
                                explicit_xyz(3*local_edge) = cutoff;
                                explicit_xyz(3*local_edge+1) = 0.0;
                                explicit_xyz(3*local_edge+2) = 0.0;
                            }
                            radius(local_edge) = cutoff;
                            return;
                        }
                        const double scale = distance >= cutoff
                            ? cutoff/distance : 1.0;
                        for (int component=0; component<3; ++component) {
                            if (compact_geometry)
                                direction(3*local_edge+component) =
                                    static_cast<Precision>(
                                        vector[component]/distance);
                            else
                                explicit_xyz(3*local_edge+component) =
                                    scale*vector[component];
                        }
                        radius(local_edge) = distance >= cutoff ? cutoff : distance;
                        return;
                    }
                    double squared_distance = 0.0;
                    if (explicit_feature_positions) {
                        const int receiver_feature = receiver_features(receiver);
                        for (int component=0; component<3; ++component) {
                            vector[component] = explicit_positions(
                                3*source+component)-explicit_positions(
                                3*receiver_feature+component);
                            squared_distance +=
                                vector[component]*vector[component];
                        }
                    } else {
                        for (int component=0; component<3; ++component) {
                            double reference;
                            if (shift_geometry) {
                                reference = symmetrix::execution::
                                    shift_reference_component(
                                        reference_positions, shifts, cell,
                                        source, receiver,
                                        static_cast<int>(reference_offset),
                                        component);
                            } else {
                                reference = reference_xyz(
                                    reference_offset+component);
                                if (fractional_geometry) {
                                    reference = 0.0;
                                    for (int lattice=0; lattice<3; ++lattice)
                                        reference += reference_xyz(
                                            reference_offset+lattice)
                                            *cell(3*lattice+component);
                                }
                            }
                            vector[component] = reference
                                +displacements(3*source+component)
                                -displacements(3*receiver+component);
                            squared_distance +=
                                vector[component]*vector[component];
                        }
                    }
                    if (!Kokkos::isfinite(squared_distance)
                        || !(squared_distance > 0.0)) {
                        Kokkos::atomic_add(&invalid(0), 1);
                        if (compact_geometry) {
                            direction(3*local_edge) = Precision(1);
                            direction(3*local_edge+1) = Precision(0);
                            direction(3*local_edge+2) = Precision(0);
                        } else {
                            explicit_xyz(3*local_edge) = cutoff;
                            explicit_xyz(3*local_edge+1) = 0.0;
                            explicit_xyz(3*local_edge+2) = 0.0;
                        }
                        radius(local_edge) = cutoff;
                        return;
                    }
                    const double distance = Kokkos::sqrt(squared_distance);
                    const double scale = distance >= cutoff
                        ? cutoff/distance : 1.0;
                    for (int component=0; component<3; ++component) {
                        if (compact_geometry)
                            direction(3*local_edge+component) =
                                static_cast<Precision>(
                                    vector[component]/distance);
                        else
                            explicit_xyz(3*local_edge+component) =
                                scale*vector[component];
                    }
                    radius(local_edge) = distance >= cutoff ? cutoff : distance;
                });
        });
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph_device(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types)
{
    return prepare_factorized_graph_device(
        num_nodes, num_nodes, node_types, num_neigh, neigh_indices, neigh_types);
}

template <typename Precision>
std::pair<std::uint64_t,std::size_t>
MACEKokkos<Precision>::prepare_periodic_factorized_graph(
    const std::span<const int> node_types,
    const std::span<const double> positions,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const double neighbor_cutoff)
{
    const auto start = std::chrono::steady_clock::now();
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "A prepared factorized graph cannot change during a distributed evaluation.");
    if (!uses_direct_execution(streamed_edges))
        throw std::invalid_argument(
            "Native periodic graph construction requires streamed_edges='direct'.");
    if (positions.size()%3 != 0
        || node_types.size() != positions.size()/3)
        throw std::invalid_argument(
            "Native periodic graph node and position extents are inconsistent.");
    if (node_types.size()
            >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "Native periodic graph exceeds 32-bit node indexing.");
    const int num_nodes = static_cast<int>(node_types.size());
    auto prepared_node_types = std::vector<int>(node_types.begin(), node_types.end());
    for (const int type : prepared_node_types)
        if (type < 0 || type >= static_cast<int>(atomic_numbers_host.size()))
            throw std::out_of_range(
                "Native periodic graph node type is out of range.");

    prepare_active_types(prepared_node_types);
    release_dual_layer_source_schedule();
    std::size_t graph_replacements_before =
        factorized_graph_device_replacement_count;
    auto graph = symmetrix::execution::build_periodic_neighbor_graph_kokkos(
        positions, cell, inverse_cell, neighbor_cutoff, false,
        [&] (symmetrix::execution::KokkosNeighborGraph& counted_graph) {
            validate_graph_cardinality(
                num_nodes, num_nodes, counted_graph.num_edges);
            invalidate_factorized_prepared_graph();
            const auto counted_num_neigh = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), counted_graph.num_neigh);
            select_low_memory_policy_for_graph(
                num_nodes, num_nodes, counted_graph.num_edges,
                std::span<const int>(
                    counted_num_neigh.data(), counted_num_neigh.extent(0)),
                true);
            graph_replacements_before =
                factorized_graph_device_replacement_count;
            reserve_factorized_graph_device_capacity(
                num_nodes, num_nodes,
                static_cast<int>(counted_graph.num_edges), 0, 0);
            const bool shift_geometry = single_layer_tiled_plan_active
                || dual_layer_tiled_plan_active
                || foundation_pipeline_tiled_plan_active;
            reserve_prepared_geometry_state_capacity(
                node_types.size(), counted_graph.num_edges, shift_geometry);
            if (counted_graph.num_edges == 0) {
                execution_prepared_neigh_indices = {};
                execution_prepared_edge_shifts = {};
                counted_graph.sources = {};
                counted_graph.shifts = {};
                counted_graph.fractional_xyz = {};
                return;
            }
            execution_prepared_neigh_indices = Kokkos::subview(
                execution_prepared_neigh_indices_storage,
                Kokkos::make_pair(std::size_t(0), counted_graph.num_edges));
            counted_graph.sources = execution_prepared_neigh_indices;
            if (shift_geometry) {
                const std::size_t shift_capacity = std::size_t(3)*std::max(
                    counted_graph.num_edges,
                    static_cast<std::size_t>(
                        std::max(0, execution_planned_edges)));
                if (execution_prepared_edge_shifts_storage.extent(0)
                        < shift_capacity) {
                    execution_prepared_edge_shifts = {};
                    execution_prepared_edge_shifts_storage = Kokkos::View<int*>(
                        Kokkos::view_alloc(
                            "Execution prepared edge shifts capacity",
                            Kokkos::WithoutInitializing),
                        shift_capacity);
                    factorized_geometry_state_allocation_count += 1;
                }
                execution_prepared_edge_shifts = Kokkos::subview(
                    execution_prepared_edge_shifts_storage,
                    Kokkos::make_pair(
                        std::size_t(0),
                        std::size_t(3)*counted_graph.num_edges));
                counted_graph.shifts = Kokkos::View<
                    int*[3],Kokkos::LayoutRight>(
                        execution_prepared_edge_shifts.data(),
                        counted_graph.num_edges);
                counted_graph.fractional_xyz = {};
            } else {
                execution_prepared_edge_shifts = {};
                counted_graph.shifts = {};
                counted_graph.fractional_xyz = Kokkos::View<
                    double*[3],Kokkos::LayoutRight>(
                    execution_prepared_reference_xyz.data(),
                    counted_graph.num_edges);
            }
        });
    validate_graph_cardinality(num_nodes, num_nodes, graph.num_edges);
    const int num_edges = static_cast<int>(graph.num_edges);
    const auto host_num_neigh = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), graph.num_neigh);
    auto prepared_num_neigh = std::vector<int>(num_nodes);
    auto receiver_offsets = std::vector<int>(num_nodes);
    auto chunk_edge_offsets = std::vector<int>();
    int counted_edges = 0;
    for (int receiver=0; receiver<num_nodes; ++receiver) {
        prepared_num_neigh[receiver] = host_num_neigh(receiver);
        receiver_offsets[receiver] = counted_edges;
        counted_edges += prepared_num_neigh[receiver];
    }
    if (counted_edges != num_edges)
        throw std::runtime_error(
            "Native periodic graph receiver degrees do not sum to its edge count.");

    factorized_chunk_size = select_factorized_chunk_size(
        num_nodes, num_nodes, num_edges, prepared_num_neigh);
    const int num_chunks = num_nodes/factorized_chunk_size
        +(num_nodes%factorized_chunk_size != 0);
    chunk_edge_offsets.resize(num_chunks+1, num_edges);
    for (int chunk=0; chunk<num_chunks; ++chunk)
        chunk_edge_offsets[chunk] = receiver_offsets[chunk*factorized_chunk_size];

    const bool fixed_workspace_tiled = single_layer_tiled_plan_active
        || dual_layer_tiled_plan_active;
    const bool staged_tiled = foundation_pipeline_tiled_plan_active;
    // The staged tiled walk rebuilds each tile's edge geometry from the
    // reference positions and the shift codes, so it keeps shift geometry.
    const bool shift_geometry = fixed_workspace_tiled || staged_tiled;
#ifdef KOKKOS_ENABLE_CUDA
    const bool prepared_r1_admitted = direct_foundation_enabled
        && std::is_same_v<Precision,float>
        && num_nodes == static_cast<int>(node_types.size())
        && num_channels == 128
        && l_max == 3
        && L_max == 1
        && !single_layer_readout
        && !fixed_workspace_tiled
        && !staged_tiled
        && !use_receiver_local_phi1()
        && !use_channel_tiled_phi1()
        && edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
#else
    const bool prepared_r1_admitted = false;
#endif
    const bool source_schedule_required = !single_layer_readout
        && !dual_layer_tiled_plan_active
        && !staged_tiled;
    if (A0_scaled && r0_supports_low_memory()
        && !fixed_workspace_tiled
        && !(direct_foundation_pipeline_enabled
            && foundation_pipeline_ready())
        && standard_r0_density_state.extent(0)
            != static_cast<std::size_t>(num_nodes))
        Kokkos::realloc(standard_r0_density_state, num_nodes);

    const auto active_prefix = [] (
        const Kokkos::View<int*>& storage,
        const std::size_t count) -> Kokkos::View<int*> {
        if (count == 0)
            return {};
        return Kokkos::subview(
            storage, Kokkos::make_pair(std::size_t(0), count));
    };
    execution_source_chunk_offsets = {};
    execution_source_edges = {};
    execution_prepared_node_types = active_prefix(
        execution_prepared_node_types_storage, node_types.size());
    execution_prepared_num_neigh = active_prefix(
        execution_prepared_num_neigh_storage, node_types.size());
    execution_prepared_neigh_indices = active_prefix(
        execution_prepared_neigh_indices_storage, graph.num_edges);
    execution_prepared_r1_pair_types = {};
    execution_prepared_r1_active = {};
    execution_prepared_r1_spline_intervals = {};
    execution_prepared_r1_local_coordinates = {};
    if (prepared_r1_admitted) {
        execution_prepared_r1_pair_types = active_prefix(
            execution_prepared_r1_pair_types_storage, graph.num_edges);
        execution_prepared_r1_active = active_prefix(
            execution_prepared_r1_active_storage, graph.num_edges);
        execution_prepared_r1_spline_intervals = active_prefix(
            execution_prepared_r1_spline_intervals_storage, graph.num_edges);
        execution_prepared_r1_local_coordinates = Kokkos::subview(
            execution_prepared_r1_local_coordinates_storage,
            Kokkos::make_pair(std::size_t(0), graph.num_edges));
    }
    if (fixed_workspace_tiled) {
        execution_prepared_neigh_types = {};
        execution_prepared_edge_types = {};
        execution_prepared_r0_edge_types = {};
        execution_prepared_neighbor_offsets = {};
        execution_prepared_neighbor_edges = {};
        execution_edge_receivers = {};
        execution_direct_source_offsets = {};
        execution_direct_source_edges = {};
        streamed_first_neigh = {};
    } else {
        execution_prepared_neigh_types = active_prefix(
            execution_prepared_neigh_types_storage, graph.num_edges);
        if (staged_tiled) {
            // The staged tiled walk skips the R0 segment table's fill below,
            // so its graph leaves the offsets unbound as well.
            execution_prepared_neighbor_offsets = {};
            execution_prepared_edge_types = {};
            execution_prepared_r0_edge_types = {};
            execution_prepared_neighbor_edges = {};
        } else {
            execution_prepared_neighbor_offsets = active_prefix(
                execution_prepared_neighbor_offsets_storage,
                static_cast<std::size_t>(num_nodes)
                    *(static_cast<std::size_t>(num_active_types)+1));
            execution_prepared_edge_types = active_prefix(
                execution_prepared_edge_types_storage, graph.num_edges);
            execution_prepared_r0_edge_types = active_prefix(
                execution_prepared_r0_edge_types_storage, graph.num_edges);
            execution_prepared_neighbor_edges = active_prefix(
                execution_prepared_neighbor_edges_storage, graph.num_edges);
        }
        execution_edge_receivers = active_prefix(
            execution_edge_receivers_storage, graph.num_edges);
        if (source_schedule_required) {
            execution_direct_source_offsets = active_prefix(
                execution_direct_source_offsets_storage,
                static_cast<std::size_t>(num_nodes)+1);
            execution_direct_source_edges = active_prefix(
                execution_direct_source_edges_storage, graph.num_edges);
        } else {
            execution_direct_source_offsets = {};
            execution_direct_source_edges = {};
        }
        streamed_first_neigh = active_prefix(
            streamed_first_neigh_storage, node_types.size());
    }

    copy_int_prefix(
        factorized_execution_space, execution_prepared_node_types_storage,
        execution_prepared_node_types, prepared_node_types);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_num_neigh,
        graph.num_neigh);
#if defined(KOKKOS_ENABLE_HIP)
    // HIP has no prepared R1 pair table. Keep the periodic edges on device
    // and assign each receiver's entire R0 segment to one work item.
    if (!fixed_workspace_tiled && !staged_tiled) {
        const auto offsets = execution_prepared_neighbor_offsets;
        const auto members = execution_prepared_neighbor_edges;
        const auto pairs = execution_prepared_r0_edge_types;
        const auto nodes = execution_prepared_node_types;
        const auto active_map = type_to_active;
        const auto sources = graph.sources;
        const auto rows = graph.receiver_offsets;
        const auto degrees = graph.num_neigh;
        const int ntypes = num_active_types;
        Kokkos::parallel_for(
            "MACEKokkos::prepare_periodic_r0_segments",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, num_nodes),
            KOKKOS_LAMBDA (const int receiver) {
                const int begin = rows(receiver);
                const int end = begin+degrees(receiver);
                const int receiver_type = active_map(nodes(receiver));
                const std::size_t base = static_cast<std::size_t>(receiver)
                    *(static_cast<std::size_t>(ntypes)+1);
                for (int type=0; type<ntypes; ++type)
                    offsets(base+type) = 0;
                for (int edge=begin; edge<end; ++edge) {
                    const int type = active_map(nodes(sources(edge)));
                    ++offsets(base+type);
                    pairs(edge) = symmetrix::standard_r0::ordered_pair_id(
                        receiver_type, type, ntypes);
                }
                int cursor = begin;
                for (int type=0; type<ntypes; ++type) {
                    cursor += offsets(base+type);
                    offsets(base+type) = cursor;
                }
                offsets(base+ntypes) = end;
                // Filling backwards preserves input order within each type
                // and turns the end cursors into the final start offsets.
                for (int edge=end; edge>begin; --edge) {
                    const int type = active_map(nodes(sources(edge-1)));
                    members(--offsets(base+type)) = edge-1;
                }
            });
    }
#else
    const auto host_sources = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), graph.sources);
    const auto host_type_to_active = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), type_to_active);
    if (prepared_r1_admitted) {
        std::vector<int> r1_pair_types(num_edges);
        for (int receiver=0; receiver<num_nodes; ++receiver) {
            const int begin = receiver_offsets[receiver];
            const int end = begin+prepared_num_neigh[receiver];
            const int receiver_type = host_type_to_active(
                prepared_node_types[receiver]);
            for (int edge=begin; edge<end; ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_node_types[host_sources(edge)]);
                const int lower = std::min(receiver_type, neighbor_type);
                const int upper = std::max(receiver_type, neighbor_type);
                r1_pair_types[edge] = lower
                    * (2*num_active_types-lower-1)/2 + upper;
            }
        }
        auto r1_pair_types_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(
                r1_pair_types.data(), r1_pair_types.size());
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_r1_pair_types,
            r1_pair_types_host);
    }
    if (!fixed_workspace_tiled && !staged_tiled) {
        std::vector<int> segment_offsets(
            static_cast<std::size_t>(num_nodes)
                *(static_cast<std::size_t>(num_active_types)+1), 0);
        std::vector<int> segment_edges(num_edges);
        std::vector<int> r0_edge_types(num_edges);
        for (int receiver=0; receiver<num_nodes; ++receiver) {
            const int begin = receiver_offsets[receiver];
            const int end = begin+prepared_num_neigh[receiver];
            const int receiver_type = host_type_to_active(
                prepared_node_types[receiver]);
            const std::size_t base = static_cast<std::size_t>(receiver)
                *(static_cast<std::size_t>(num_active_types)+1);
            for (int edge=begin; edge<end; ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_node_types[host_sources(edge)]);
                segment_offsets[base+neighbor_type+1] += 1;
                r0_edge_types[edge] = symmetrix::standard_r0::ordered_pair_id(
                    receiver_type, neighbor_type, num_active_types);
            }
            for (int type=0; type<num_active_types; ++type)
                segment_offsets[base+type+1] += segment_offsets[base+type];
            std::vector<int> cursor(num_active_types);
            for (int type=0; type<num_active_types; ++type) {
                segment_offsets[base+type] += begin;
                cursor[type] = segment_offsets[base+type];
            }
            segment_offsets[base+num_active_types] += begin;
            for (int edge=begin; edge<end; ++edge) {
                const int neighbor_type = host_type_to_active(
                    prepared_node_types[host_sources(edge)]);
                segment_edges[cursor[neighbor_type]++] = edge;
            }
        }
        auto offsets_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(segment_offsets.data(), segment_offsets.size());
        auto edges_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(segment_edges.data(), segment_edges.size());
        auto r0_types_host = Kokkos::View<const int*,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(r0_edge_types.data(), r0_edge_types.size());
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_neighbor_offsets,
            offsets_host);
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_neighbor_edges,
            edges_host);
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_r0_edge_types,
            r0_types_host);
    }
#endif
    if (!fixed_workspace_tiled) {
        Kokkos::deep_copy(
            factorized_execution_space, streamed_first_neigh,
            Kokkos::subview(
                graph.receiver_offsets,
                Kokkos::make_pair(std::size_t(0), node_types.size())));
        const auto prepared_sources = execution_prepared_neigh_indices;
        const auto prepared_types = execution_prepared_neigh_types;
        const auto prepared_nodes = execution_prepared_node_types;
        const auto edge_receivers = execution_edge_receivers;
        const auto first_neigh = streamed_first_neigh;
        const auto num_neigh_device = execution_prepared_num_neigh;
        auto direct_source_offsets = execution_direct_source_offsets;
        auto direct_source_edges = execution_direct_source_edges;
        if (source_schedule_required)
            Kokkos::deep_copy(
                factorized_execution_space, direct_source_offsets, 0);
        Kokkos::parallel_for(
            "MACEKokkos::prepare_periodic_edge_metadata",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, num_nodes),
            KOKKOS_LAMBDA (const int receiver) {
                const int edge_begin = first_neigh(receiver);
                const int edge_end = edge_begin+num_neigh_device(receiver);
                for (int edge=edge_begin; edge<edge_end; ++edge) {
                    const int source = prepared_sources(edge);
                    edge_receivers(edge) = receiver;
                    prepared_types(edge) = prepared_nodes(source);
                    if (source_schedule_required)
                        Kokkos::atomic_fetch_add(
                            &direct_source_offsets(source+1), 1);
                }
            });
        if (source_schedule_required) {
            Kokkos::parallel_scan(
                "MACEKokkos::scan_periodic_source_offsets",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, num_nodes+1),
                KOKKOS_LAMBDA (const int source, int& update, const bool final) {
                    update += direct_source_offsets(source);
                    if (final)
                        direct_source_offsets(source) = update;
                });
            auto direct_source_cursors = Kokkos::View<int*>(
                Kokkos::view_alloc(
                    Kokkos::WithoutInitializing,
                    "Execution periodic direct source cursors"),
                static_cast<std::size_t>(num_nodes)+1);
            Kokkos::deep_copy(
                factorized_execution_space,
                direct_source_cursors, direct_source_offsets);
            Kokkos::parallel_for(
                "MACEKokkos::fill_periodic_direct_source_edges",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, num_edges),
                KOKKOS_LAMBDA (const int edge) {
                    const int source = prepared_sources(edge);
                    const int offset = Kokkos::atomic_fetch_add(
                        &direct_source_cursors(source), 1);
                    direct_source_edges(offset) = edge;
                });
            Kokkos::parallel_for(
                "MACEKokkos::sort_periodic_direct_source_edges",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, num_nodes),
                KOKKOS_LAMBDA (const int source) {
                    const int begin = direct_source_offsets(source);
                    const int end = direct_source_offsets(source+1);
                    for (int index=begin+1; index<end; ++index) {
                        const int edge = direct_source_edges(index);
                        int insertion = index;
                        while (insertion > begin
                            && direct_source_edges(insertion-1) > edge) {
                            direct_source_edges(insertion) =
                                direct_source_edges(insertion-1);
                            --insertion;
                        }
                        direct_source_edges(insertion) = edge;
                    }
                });
        }
    }

    execution_schedule_num_neigh_host = prepared_num_neigh;
    execution_schedule_neigh_indices_host.clear();
    execution_prepared_node_types_host = prepared_node_types;
    execution_prepared_num_neigh_host = prepared_num_neigh;
    execution_prepared_neigh_indices_host.clear();
    execution_prepared_neigh_types_host.clear();
    execution_receiver_offsets_host = std::move(receiver_offsets);
    execution_chunk_edge_offsets_host = std::move(chunk_edge_offsets);
    execution_schedule_num_nodes = num_nodes;
    execution_schedule_num_feature_nodes = num_nodes;
    execution_prepared_num_feature_nodes = num_nodes;
    execution_schedule_num_chunks = num_chunks;
    update_factorized_schedule_accounting();
    if (dual_layer_tiled_plan_active) {
        prepare_dual_layer_tile_source_schedule_device(
            num_nodes, num_nodes, num_edges);
        prepare_dual_layer_tiled_workspace(num_nodes, num_nodes);
    } else if (single_layer_tiled_plan_active)
        prepare_single_layer_tiled_workspace(num_nodes);
    factorized_coupling_capacity_bytes = 0;
    factorized_schedule_build_count += 1;
    update_factorized_workspace_accounting();
    plan_factorized_reverse_cache();
    release_factorized_stateful_workspace();
    factorized_schedule_dirty = false;

    reserve_execution_geometry_workspace(num_edges);
    reserve_prepared_geometry_state_capacity(
        node_types.size(), graph.num_edges, shift_geometry);
    const auto reference_positions = execution_prepared_reference_positions;
    if (shift_geometry) {
        const auto positions_host = Kokkos::View<
            const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                positions.data(), positions.size());
        Kokkos::deep_copy(
            factorized_execution_space, reference_positions, positions_host);
    } else {
        const auto graph_fractional_positions = graph.fractional_positions;
        Kokkos::parallel_for(
            "MACEKokkos::copy_periodic_fractional_reference_positions",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, std::size_t(0),
                std::size_t(3)*static_cast<std::size_t>(num_nodes)),
            KOKKOS_LAMBDA (const std::size_t flat) {
                reference_positions(flat) = graph_fractional_positions(
                    flat/3, flat%3);
            });
    }
    if (execution_prepared_cell.extent(0) != 9) {
        execution_prepared_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared cell", Kokkos::WithoutInitializing), 9);
        execution_prepared_cell_host = Kokkos::View<double*,Kokkos::HostSpace>(
            Kokkos::view_alloc(
                "Execution prepared cell host", Kokkos::WithoutInitializing), 9);
        factorized_geometry_state_allocation_count += 2;
    }
    if (execution_prepared_inverse_cell.extent(0) != 9) {
        execution_prepared_inverse_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared inverse cell", Kokkos::WithoutInitializing), 9);
        execution_prepared_inverse_cell_host =
            Kokkos::View<double*,Kokkos::HostSpace>(
                Kokkos::view_alloc(
                    "Execution prepared inverse cell host",
                    Kokkos::WithoutInitializing), 9);
        factorized_geometry_state_allocation_count += 2;
    }
    std::copy(cell.begin(), cell.end(), execution_prepared_cell_host.data());
    std::copy(
        inverse_cell.begin(), inverse_cell.end(),
        execution_prepared_inverse_cell_host.data());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_cell,
        execution_prepared_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_inverse_cell,
        execution_prepared_inverse_cell_host);
    if (execution_prepared_pbc.extent(0) != 3) {
        execution_prepared_pbc = Kokkos::View<int*>(
            "Execution prepared pbc", 3);
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(factorized_execution_space, execution_prepared_pbc, 1);
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }

    factorized_execution_space.fence(
        "Native periodic factorized graph preparation");
    if (direct_foundation_pipeline_enabled)
        ensure_execution_result_capacity(
            static_cast<int>(node_types.size()),
            static_cast<int>(node_types.size()), graph.num_edges);
    factorized_preparation_fence_count += 1;
    if (factorized_graph_device_replacement_count == graph_replacements_before)
        factorized_graph_device_update_count += 1;
    if (direct_foundation_pipeline_enabled) {
        execution_prepared_feature_types = execution_prepared_node_types;
        execution_prepared_feature_types_host = prepared_node_types;
        // A full-local periodic graph owns every receiver row: recording the
        // owned count keeps the staged distributed-entries refusal armed only
        // for graphs that carry ghost rows beyond the owned receivers.
        execution_prepared_owned_receivers =
            static_cast<int>(node_types.size());
        // Full-local periodic graphs are their own receiver permutation.
        // Candidate admission and row-map preparation read the shared
        // permutation state explicitly, so the identity permutation is made
        // concrete under the pipeline; B keeps the empty-means-identity
        // convention.
        std::vector<int> identity_receiver_features(node_types.size());
        std::iota(identity_receiver_features.begin(),
            identity_receiver_features.end(), 0);
        copy_int_prefix(
            factorized_execution_space,
            execution_prepared_receiver_feature_indices_storage,
            execution_prepared_receiver_feature_indices,
            identity_receiver_features);
        execution_prepared_receiver_feature_indices_host =
            identity_receiver_features;
    }
    factorized_graph_generation_counter += 1;
    if (factorized_graph_generation_counter == 0)
        factorized_graph_generation_counter += 1;
    factorized_prepared_graph_generation = factorized_graph_generation_counter;
    prepare_foundation_pipeline_graph_state();
    factorized_prepared_graph_staged_tiled = staged_tiled;
    factorized_prepared_geometry_graph_generation =
        factorized_prepared_graph_generation;
    factorized_prepared_geometry_fractional = !shift_geometry;
    factorized_prepared_geometry_uses_shifts = shift_geometry;
    factorized_prepared_geometry_segmented = false;
    factorized_prepared_graph_count += 1;
    factorized_fractional_geometry_preparation_count += 1;
    factorized_fractional_geometry_initialization_bytes +=
        sizeof(double)*(3*node_types.size()+18)
        +(shift_geometry
            ? sizeof(int)*3*graph.num_edges
            : sizeof(double)*3*graph.num_edges)
        +3*sizeof(int);
    factorized_last_graph_prepare_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    return {factorized_prepared_graph_generation, graph.num_edges};
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph_device(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    const int owned_receivers)
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // Device-resident fast path for untiled staged MH0 foundation pipelines:
    // keeps O(E) topology (neigh_indices, neigh_types) 100% on device without
    // a D2H/H2D round-trip or unused whole-module host schedule construction.
    if (direct_foundation_pipeline_enabled
        && foundation_pipeline_ready()
        && uses_prepared_execution(streamed_edges)
        && factorized_distributed_phase == FactorizedDistributedPhase::idle
        && foundation_distributed_phase == FoundationDistributedPhase::idle
        && num_receivers >= 0
        && num_receivers == num_feature_nodes
        && !single_layer_readout
        && !use_tiled_execution_
        && !single_layer_tiled_plan_active
        && !dual_layer_tiled_plan_active
        && !foundation_pipeline_tiled_plan_active
        && !alchemical_weights_active()
        && !execution_parameter_gradients_enabled
        && !factorized_observer_enabled
        && node_types.extent(0) == static_cast<std::size_t>(num_receivers)
        && num_neigh.extent(0) == static_cast<std::size_t>(num_receivers)
        && neigh_indices.extent(0) == neigh_types.extent(0)) {
        if (owned_receivers < -1 || owned_receivers > num_receivers)
            throw std::invalid_argument("Invalid device receiver ownership");
        const auto start = std::chrono::steady_clock::now();
        const std::size_t n_nodes = static_cast<std::size_t>(num_receivers);
        const std::size_t n_edges = neigh_indices.extent(0);
        validate_graph_cardinality(n_nodes, n_nodes, n_edges);

        // Copy only tiny O(N) per-node arrays to host for validation and
        // species-grouped row permutation; never copy O(E) edge arrays to host.
        const auto host_node_types_v = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), node_types);
        const auto host_num_neigh_v = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), num_neigh);
        const int num_model_types = static_cast<int>(atomic_numbers_host.size());
        std::vector<int> receiver_offsets(n_nodes, 0);
        std::size_t edge_sum = 0;
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const int t = host_node_types_v(i);
            if (t < 0 || t >= num_model_types)
                throw std::out_of_range(
                    "Prepared Execution R1 node type is out of range.");
            const int deg = host_num_neigh_v(i);
            if (owned_receivers >= 0 && i >= static_cast<std::size_t>(owned_receivers) && deg)
                throw std::invalid_argument("Ghost receiver must have zero edges");
            if (deg < 0)
                throw std::invalid_argument(
                    "Prepared Execution R1 neighbor counts must be nonnegative.");
            receiver_offsets[i] = static_cast<int>(edge_sum);
            edge_sum += static_cast<std::size_t>(deg);
        }
        if (edge_sum != n_edges)
            throw std::invalid_argument(
                "Prepared Execution R1 neighbor counts do not match edge count.");

        // The compact domain contains all owned atoms and precisely the
        // remote sources, so its feature types cover every local pair.
        if (owned_receivers >= 0 && n_nodes)
            prepare_active_types(std::vector<int>(
                host_node_types_v.data(), host_node_types_v.data() + n_nodes));

        const std::size_t graph_replacements_before =
            factorized_graph_device_replacement_count;
        invalidate_factorized_prepared_graph();
        release_dual_layer_source_schedule();

        execution_prepared_receiver_feature_indices_host.resize(n_nodes);
        std::iota(
            execution_prepared_receiver_feature_indices_host.begin(),
            execution_prepared_receiver_feature_indices_host.end(), 0);
        execution_prepared_node_types_host.assign(
            host_node_types_v.data(), host_node_types_v.data() + n_nodes);
        execution_prepared_feature_types_host =
            execution_prepared_node_types_host;
        execution_prepared_num_neigh_host.assign(
            host_num_neigh_v.data(), host_num_neigh_v.data() + n_nodes);
        execution_prepared_neigh_indices_host.clear();
        execution_prepared_neigh_types_host.clear();

        select_low_memory_policy_for_graph(
            num_receivers, num_feature_nodes, n_edges,
            execution_prepared_num_neigh_host, false);

        auto ensure_int_prefix = [&](Kokkos::View<int*>& storage,
                                     Kokkos::View<int*>& active,
                                     const std::size_t count,
                                     const char* label) {
            if (storage.extent(0) < count) {
                active = {};
                storage = Kokkos::View<int*>(
                    Kokkos::view_alloc(
                        std::string(label), Kokkos::WithoutInitializing),
                    count);
                factorized_graph_device_replacement_count += 1;
            }
            if (count > 0)
                active = Kokkos::subview(
                    storage, Kokkos::make_pair(std::size_t(0), count));
            else
                active = Kokkos::View<int*>();
        };

        ensure_int_prefix(
            execution_prepared_receiver_feature_indices_storage,
            execution_prepared_receiver_feature_indices, n_nodes,
            "Execution prepared receiver feature indices");
        ensure_int_prefix(
            execution_prepared_node_types_storage,
            execution_prepared_node_types, n_nodes,
            "Execution prepared node types");
        ensure_int_prefix(
            execution_prepared_feature_types_storage,
            execution_prepared_feature_types, n_nodes,
            "Execution prepared feature types");
        ensure_int_prefix(
            execution_prepared_num_neigh_storage,
            execution_prepared_num_neigh, n_nodes,
            "Execution prepared num neigh");
        ensure_int_prefix(
            streamed_first_neigh_storage,
            streamed_first_neigh, n_nodes,
            "Streamed first neigh");
        ensure_int_prefix(
            execution_prepared_neigh_indices_storage,
            execution_prepared_neigh_indices, n_edges,
            "Execution prepared neigh indices");
        ensure_int_prefix(
            execution_prepared_neigh_types_storage,
            execution_prepared_neigh_types, n_edges,
            "Execution prepared neigh types");
        ensure_int_prefix(
            execution_edge_receivers_storage,
            execution_edge_receivers, n_edges,
            "Execution edge receivers");

        using ExecSpace = std::remove_cvref_t<decltype(factorized_execution_space)>;
        if (n_nodes > 0) {
            const auto recv_idx = execution_prepared_receiver_feature_indices;
            Kokkos::parallel_for(
                "MACEKokkos::init_identity_receivers",
                Kokkos::RangePolicy<ExecSpace>(
                    factorized_execution_space, 0, num_receivers),
                KOKKOS_LAMBDA (const int i) { recv_idx(i) = i; });
            Kokkos::deep_copy(
                factorized_execution_space,
                execution_prepared_node_types, node_types);
            Kokkos::deep_copy(
                factorized_execution_space,
                execution_prepared_feature_types, node_types);
            Kokkos::deep_copy(
                factorized_execution_space,
                execution_prepared_num_neigh, num_neigh);
            const auto first_n = streamed_first_neigh;
            const auto num_n = execution_prepared_num_neigh;
            Kokkos::parallel_scan(
                "MACEKokkos::scan_streamed_first_neigh",
                Kokkos::RangePolicy<ExecSpace>(
                    factorized_execution_space, 0, num_receivers),
                KOKKOS_LAMBDA (const int i, int& running, const bool final) {
                    if (final)
                        first_n(i) = running;
                    running += num_n(i);
                });
            if (n_edges > 0) {
                const auto edge_recv = execution_edge_receivers;
                Kokkos::parallel_for(
                    "MACEKokkos::fill_device_edge_receivers",
                    Kokkos::RangePolicy<ExecSpace>(
                        factorized_execution_space, 0, num_receivers),
                    KOKKOS_LAMBDA (const int i) {
                        const int begin = first_n(i);
                        const int end = begin + num_n(i);
                        for (int e = begin; e < end; ++e)
                            edge_recv(e) = i;
                    });
            }
        }
        if (n_edges > 0) {
            Kokkos::deep_copy(
                factorized_execution_space,
                execution_prepared_neigh_indices, neigh_indices);
            Kokkos::deep_copy(
                factorized_execution_space,
                execution_prepared_neigh_types, neigh_types);
        }

        execution_prepared_r1_pair_types = {};
        execution_prepared_r1_active = {};
        execution_prepared_r1_spline_intervals = {};
        execution_prepared_r1_local_coordinates = {};
        execution_prepared_edge_types = {};
        execution_prepared_r0_edge_types = {};
        execution_prepared_neighbor_offsets = {};
        execution_prepared_neighbor_edges = {};
        execution_source_chunk_offsets = {};
        execution_source_edges = {};
        execution_direct_source_offsets = {};
        execution_direct_source_edges = {};

        execution_schedule_num_neigh_host = execution_prepared_num_neigh_host;
        execution_schedule_neigh_indices_host.clear();
        execution_receiver_offsets_host = std::move(receiver_offsets);
        execution_chunk_edge_offsets_host.clear();
        execution_schedule_num_nodes = num_receivers;
        execution_schedule_num_feature_nodes = num_feature_nodes;
        execution_schedule_num_chunks = 0;

        reserve_execution_geometry_workspace(static_cast<int>(n_edges));
        ensure_execution_result_capacity(
            num_receivers, num_feature_nodes, static_cast<int>(n_edges));
        update_factorized_schedule_accounting();
        update_factorized_workspace_accounting();
        if (factorized_graph_device_replacement_count
                == graph_replacements_before)
            factorized_graph_device_update_count += 1;
        execution_receiver_feature_rows_identity = true;
        execution_prepared_num_feature_nodes = num_feature_nodes;
        execution_prepared_owned_receivers =
            owned_receivers < 0 ? num_receivers : owned_receivers;
        factorized_schedule_dirty = false;
        factorized_graph_generation_counter += 1;
        if (factorized_graph_generation_counter == 0)
            factorized_graph_generation_counter += 1;
        factorized_prepared_graph_generation =
            factorized_graph_generation_counter;
        prepare_foundation_pipeline_graph_state();
        factorized_prepared_graph_staged_tiled = false;
        factorized_prepared_graph_count += 1;
        factorized_last_graph_prepare_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        return factorized_prepared_graph_generation;
    }
#endif
    if (owned_receivers != -1)
        throw std::invalid_argument("Distributed device graph requires untiled staged execution");
    const auto host_node_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), node_types);
    const auto host_num_neigh = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), num_neigh);
    const auto host_neigh_indices = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), neigh_indices);
    const auto host_neigh_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), neigh_types);
    return prepare_factorized_graph(
        num_receivers, num_feature_nodes,
        std::span<const int>(host_node_types.data(), host_node_types.extent(0)),
        std::span<const int>(host_num_neigh.data(), host_num_neigh.extent(0)),
        std::span<const int>(
            host_neigh_indices.data(), host_neigh_indices.extent(0)),
        std::span<const int>(
            host_neigh_types.data(), host_neigh_types.extent(0)));
}

template <typename Precision>
std::uint64_t MACEKokkos<Precision>::prepare_factorized_graph_device(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const int*> receiver_feature_indices,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> feature_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types)
{
    const auto host_receiver_feature_indices =
        Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), receiver_feature_indices);
    const auto host_node_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), node_types);
    const auto host_feature_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), feature_types);
    const auto host_num_neigh = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), num_neigh);
    const auto host_neigh_indices = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), neigh_indices);
    const auto host_neigh_types = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), neigh_types);
    return prepare_factorized_graph(
        num_receivers, num_feature_nodes,
        std::span<const int>(
            host_receiver_feature_indices.data(),
            host_receiver_feature_indices.extent(0)),
        std::span<const int>(host_node_types.data(), host_node_types.extent(0)),
        std::span<const int>(
            host_feature_types.data(), host_feature_types.extent(0)),
        std::span<const int>(host_num_neigh.data(), host_num_neigh.extent(0)),
        std::span<const int>(
            host_neigh_indices.data(), host_neigh_indices.extent(0)),
        std::span<const int>(
            host_neigh_types.data(), host_neigh_types.extent(0)));
}

template <typename Precision>
void MACEKokkos<Precision>::reserve_prepared_geometry_state_capacity(
    const std::size_t num_nodes,
    const std::size_t num_edges,
    const bool shift_geometry)
{
    const std::size_t node_capacity = std::max(
        num_nodes,
        static_cast<std::size_t>(std::max(0, execution_planned_feature_nodes)));
    const std::size_t edge_capacity = std::max(
        num_edges,
        static_cast<std::size_t>(std::max(0, execution_planned_edges)));
    // Graph cardinality validation bounds both capacities by signed int max.
    const std::size_t node_scalars = std::size_t(3)*node_capacity;
    const std::size_t edge_scalars = std::size_t(3)*edge_capacity;
    const bool fits = execution_prepared_reference_positions_storage.extent(0)
            >= node_scalars
        && execution_prepared_displacements_storage.extent(0) >= node_scalars
        && (shift_geometry
            ? execution_prepared_positions_storage.extent(0) == 0
                && execution_prepared_reference_xyz_storage.extent(0) == 0
            : execution_prepared_positions_storage.extent(0) >= node_scalars
                && execution_prepared_reference_xyz_storage.extent(0)
                    >= edge_scalars);
    if (!fits) {
        factorized_execution_space.fence(
            "Replace prepared geometry state capacity");
        execution_prepared_positions = {};
        execution_prepared_reference_positions = {};
        execution_prepared_reference_xyz = {};
        execution_prepared_displacements = {};
        execution_prepared_positions_storage = {};
        execution_prepared_reference_positions_storage = {};
        execution_prepared_reference_xyz_storage = {};
        execution_prepared_displacements_storage = {};
        const auto allocate = [] (const char* label, const std::size_t count) {
            return Kokkos::View<double*>(
                Kokkos::view_alloc(
                    std::string(label), Kokkos::WithoutInitializing), count);
        };
        if (!shift_geometry)
            execution_prepared_positions_storage = allocate(
                "Execution prepared positions capacity", node_scalars);
        execution_prepared_reference_positions_storage = allocate(
            "Execution prepared reference positions capacity", node_scalars);
        if (!shift_geometry)
            execution_prepared_reference_xyz_storage = allocate(
                "Execution prepared reference xyz capacity", edge_scalars);
        execution_prepared_displacements_storage = allocate(
            "Execution prepared displacements capacity", node_scalars);
        factorized_geometry_state_allocation_count += shift_geometry ? 2 : 4;
    }
    const auto prefix = [] (
        const Kokkos::View<double*>& storage,
        const std::size_t count) -> Kokkos::View<double*> {
        if (count == 0)
            return {};
        return Kokkos::subview(
            storage, Kokkos::make_pair(std::size_t(0), count));
    };
    execution_prepared_positions = shift_geometry ? Kokkos::View<double*>() : prefix(
        execution_prepared_positions_storage, 3*num_nodes);
    execution_prepared_reference_positions = prefix(
        execution_prepared_reference_positions_storage, 3*num_nodes);
    execution_prepared_reference_xyz = shift_geometry ? Kokkos::View<double*>() : prefix(
        execution_prepared_reference_xyz_storage, 3*num_edges);
    execution_prepared_displacements = prefix(
        execution_prepared_displacements_storage, 3*num_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 geometry requires the current prepared graph token.");
    if (execution_prepared_num_feature_nodes
        != static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "Prepared position geometry does not support distributed factorized graphs.");
    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (reference_positions.size() != 3*num_nodes
        || reference_xyz.size() != 3*num_edges
        || cell.size() != 9 || inverse_cell.size() != 9 || pbc.size() != 3)
        throw std::invalid_argument(
            "Execution R1 prepared geometry extents are inconsistent.");
    if (!std::all_of(
            reference_positions.begin(), reference_positions.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            reference_xyz.begin(), reference_xyz.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            cell.begin(), cell.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            inverse_cell.begin(), inverse_cell.end(),
            [] (const double value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "Execution R1 prepared geometry contains a non-finite value.");

    reserve_prepared_geometry_state_capacity(num_nodes, num_edges);
    const auto copy_double = [&] (
        const std::span<const double> source,
        Kokkos::View<double*>& destination) {
        const auto host = Kokkos::View<
            const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                source.data(), source.size());
        if (destination.extent(0) != source.size())
            throw std::logic_error(
                "Prepared geometry active prefix has an invalid extent.");
        Kokkos::deep_copy(factorized_execution_space, destination, host);
    };
    copy_double(
        reference_positions,
        execution_prepared_reference_positions);
    copy_double(
        reference_xyz,
        execution_prepared_reference_xyz);
    if (execution_prepared_cell.extent(0) != cell.size()) {
        execution_prepared_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared cell", Kokkos::WithoutInitializing),
            cell.size());
        execution_prepared_cell_host =
            Kokkos::View<double*,Kokkos::HostSpace>(
                Kokkos::view_alloc(
                    "Execution prepared cell host", Kokkos::WithoutInitializing),
                cell.size());
        factorized_geometry_state_allocation_count += 2;
    }
    if (execution_prepared_inverse_cell.extent(0) != inverse_cell.size()) {
        execution_prepared_inverse_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared inverse cell", Kokkos::WithoutInitializing),
            inverse_cell.size());
        execution_prepared_inverse_cell_host =
            Kokkos::View<double*,Kokkos::HostSpace>(
                Kokkos::view_alloc(
                    "Execution prepared inverse cell host",
                    Kokkos::WithoutInitializing),
                inverse_cell.size());
        factorized_geometry_state_allocation_count += 2;
    }
    std::copy(cell.begin(), cell.end(), execution_prepared_cell_host.data());
    std::copy(
        inverse_cell.begin(), inverse_cell.end(),
        execution_prepared_inverse_cell_host.data());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_cell,
        execution_prepared_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_inverse_cell,
        execution_prepared_inverse_cell_host);
    const auto pbc_host = Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            pbc.data(), pbc.size());
    if (execution_prepared_pbc.extent(0) != pbc.size()) {
        execution_prepared_pbc = Kokkos::View<int*>(
            Kokkos::view_alloc(
                Kokkos::WithoutInitializing, "Execution prepared pbc"),
            pbc.size());
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(factorized_execution_space, execution_prepared_pbc, pbc_host);
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    factorized_execution_space.fence("Execution R1 geometry preparation");
    factorized_prepared_geometry_graph_generation = graph_generation;
    factorized_prepared_geometry_fractional = false;
    factorized_prepared_geometry_uses_shifts = false;
    factorized_prepared_geometry_segmented = false;
}

template <typename Precision>
void MACEKokkos<Precision>::update_factorized_reference_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_geometry_graph_generation
        || factorized_schedule_dirty
        || factorized_prepared_geometry_fractional
        || factorized_prepared_geometry_uses_shifts
        || factorized_prepared_geometry_segmented)
        throw std::invalid_argument(
            "Reference geometry update requires current Cartesian geometry tokens.");
    if (reference_positions.size()
            != execution_prepared_reference_positions.extent(0)
        || reference_xyz.size() != execution_prepared_reference_xyz.extent(0))
        throw std::invalid_argument(
            "Reference geometry update extents are inconsistent.");
    if (!std::all_of(
            reference_positions.begin(), reference_positions.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            reference_xyz.begin(), reference_xyz.end(),
            [] (const double value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "Reference geometry update contains a non-finite value.");

    const auto positions_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            reference_positions.data(), reference_positions.size());
    const auto xyz_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            reference_xyz.data(), reference_xyz.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_reference_positions,
        positions_host);
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_reference_xyz,
        xyz_host);
    execution_geometry_copy_count += 2;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_segment_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const int> edge_shifts,
    const std::span<const double> cells)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_batch_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Segment geometry requires current graph and batch tokens.");
    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    const std::size_t batch_offset_count =
        execution_prepared_batch_edge_offsets.extent(0);
    if (batch_offset_count < 2)
        throw std::invalid_argument(
            "Segment geometry requires prepared batch edge offsets.");
    const std::size_t graph_count = batch_offset_count-1;
    if (reference_positions.size() != 3*num_nodes
        || edge_shifts.size() != 3*num_edges
        || cells.size() != 9*graph_count)
        throw std::invalid_argument(
            "Segment geometry extents are inconsistent.");
    if (!std::all_of(
            reference_positions.begin(), reference_positions.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(cells.begin(), cells.end(), [] (const double value) {
            return std::isfinite(value);
        }))
        throw std::invalid_argument(
            "Segment geometry contains a non-finite value.");
    for (std::size_t graph=0; graph<graph_count; ++graph) {
        const double* cell = cells.data()+9*graph;
        const double determinant =
            cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
            -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
            +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
        if (!std::isfinite(determinant) || determinant == 0.0)
            throw std::invalid_argument(
                "Segment geometry cells must be invertible.");
    }

    reserve_prepared_geometry_state_capacity(num_nodes, num_edges);
    const auto positions_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            reference_positions.data(), reference_positions.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_reference_positions,
        positions_host);
    if (execution_prepared_batch_edge_shifts.extent(0) != edge_shifts.size()) {
        execution_prepared_batch_edge_shifts = Kokkos::View<int*>(
            Kokkos::view_alloc(
                "MACE prepared batch edge shifts", Kokkos::WithoutInitializing),
            edge_shifts.size());
        factorized_geometry_state_allocation_count += 1;
    }
    const auto shifts_host = Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            edge_shifts.data(), edge_shifts.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_batch_edge_shifts,
        shifts_host);
    if (execution_prepared_batch_cells.extent(0) != cells.size()) {
        execution_prepared_batch_cells = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "MACE prepared batch cells", Kokkos::WithoutInitializing),
            cells.size());
        factorized_geometry_state_allocation_count += 1;
    }
    const auto cells_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            cells.data(), cells.size());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_batch_cells, cells_host);
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    factorized_execution_space.fence("Execution segment geometry preparation");
    factorized_prepared_geometry_graph_generation = graph_generation;
    factorized_prepared_geometry_fractional = false;
    factorized_prepared_geometry_uses_shifts = false;
    factorized_prepared_geometry_segmented = true;
}

template <typename Precision>
void MACEKokkos<Precision>::update_factorized_segment_cells(
    const std::uint64_t graph_generation,
    const std::span<const double> cells)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_geometry_graph_generation
        || factorized_schedule_dirty
        || !factorized_prepared_geometry_segmented
        || cells.size() != execution_prepared_batch_cells.extent(0))
        throw std::invalid_argument(
            "Segment cell update requires current segment geometry tokens.");
    if (!std::all_of(cells.begin(), cells.end(), [] (const double value) {
            return std::isfinite(value);
        }))
        throw std::invalid_argument(
            "Segment cell update contains a non-finite value.");
    for (std::size_t graph=0; graph<cells.size()/9; ++graph) {
        const double* cell = cells.data()+9*graph;
        const double determinant =
            cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
            -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
            +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
        if (!std::isfinite(determinant) || determinant == 0.0)
            throw std::invalid_argument(
                "Segment cell update requires invertible cells.");
    }
    const auto cells_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            cells.data(), cells.size());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_batch_cells, cells_host);
    factorized_cell_update_count += 1;
    factorized_cell_update_bytes += sizeof(double)*cells.size();
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_shift_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const int> shifts,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active)
        throw std::invalid_argument(
            "Shift geometry requires a fixed-workspace tiled plan.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Shift geometry requires the current prepared graph token.");
    if (execution_prepared_num_feature_nodes
        != static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "Shift geometry does not support distributed factorized graphs.");
    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (reference_positions.size() != 3*num_nodes
        || shifts.size() != 3*num_edges
        || cell.size() != 9 || inverse_cell.size() != 9 || pbc.size() != 3)
        throw std::invalid_argument(
            "Shift geometry extents are inconsistent.");
    if (!std::all_of(
            reference_positions.begin(), reference_positions.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            cell.begin(), cell.end(),
            [] (const double value) { return std::isfinite(value); })
        || !std::all_of(
            inverse_cell.begin(), inverse_cell.end(),
            [] (const double value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "Shift geometry contains a non-finite value.");

    reserve_prepared_geometry_state_capacity(num_nodes, num_edges, true);
    const auto reference_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            reference_positions.data(), reference_positions.size());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_reference_positions,
        reference_host);

    const std::size_t shift_capacity = std::size_t(3)*std::max(
        num_edges,
        static_cast<std::size_t>(std::max(0, execution_planned_edges)));
    if (execution_prepared_edge_shifts_storage.extent(0) < shift_capacity) {
        factorized_execution_space.fence(
            "Replace prepared edge shift capacity");
        execution_prepared_edge_shifts = {};
        execution_prepared_edge_shifts_storage = Kokkos::View<int*>(
            Kokkos::view_alloc(
                "Execution prepared edge shifts capacity",
                Kokkos::WithoutInitializing),
            shift_capacity);
        factorized_geometry_state_allocation_count += 1;
    }
    execution_prepared_edge_shifts = Kokkos::subview(
        execution_prepared_edge_shifts_storage,
        Kokkos::make_pair(std::size_t(0), shifts.size()));
    const auto shifts_host = Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            shifts.data(), shifts.size());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_edge_shifts,
        shifts_host);

    if (execution_prepared_cell.extent(0) != cell.size()) {
        execution_prepared_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared cell", Kokkos::WithoutInitializing),
            cell.size());
        execution_prepared_cell_host = Kokkos::View<double*,Kokkos::HostSpace>(
            Kokkos::view_alloc(
                "Execution prepared cell host", Kokkos::WithoutInitializing),
            cell.size());
        factorized_geometry_state_allocation_count += 2;
    }
    if (execution_prepared_inverse_cell.extent(0) != inverse_cell.size()) {
        execution_prepared_inverse_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared inverse cell", Kokkos::WithoutInitializing),
            inverse_cell.size());
        execution_prepared_inverse_cell_host =
            Kokkos::View<double*,Kokkos::HostSpace>(
                Kokkos::view_alloc(
                    "Execution prepared inverse cell host",
                    Kokkos::WithoutInitializing),
                inverse_cell.size());
        factorized_geometry_state_allocation_count += 2;
    }
    std::copy(cell.begin(), cell.end(), execution_prepared_cell_host.data());
    std::copy(
        inverse_cell.begin(), inverse_cell.end(),
        execution_prepared_inverse_cell_host.data());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_cell,
        execution_prepared_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_inverse_cell,
        execution_prepared_inverse_cell_host);
    const auto pbc_host = Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            pbc.data(), pbc.size());
    if (execution_prepared_pbc.extent(0) != pbc.size()) {
        execution_prepared_pbc = Kokkos::View<int*>(
            Kokkos::view_alloc(
                Kokkos::WithoutInitializing, "Execution prepared pbc"),
            pbc.size());
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_pbc, pbc_host);
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    factorized_execution_space.fence("Execution shift geometry preparation");
    factorized_prepared_geometry_graph_generation = graph_generation;
    factorized_prepared_geometry_fractional = false;
    factorized_prepared_geometry_uses_shifts = true;
    factorized_prepared_geometry_segmented = false;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_fractional_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> fractional_positions,
    const std::span<const double> fractional_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    if (cell.size() != 9 || inverse_cell.size() != 9 || pbc.size() != 3)
        throw std::invalid_argument(
            "Fractional Execution R1 geometry requires 3x3 cell matrices and "
            "three PBC flags.");
    if (!std::all_of(pbc.begin(), pbc.end(), [] (const int value) {
            return value != 0;
        }))
        throw std::invalid_argument(
            "Fractional Execution R1 geometry requires a fully periodic cell.");
    const double determinant =
        cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
        -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
        +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
    if (!std::isfinite(determinant) || determinant == 0.0)
        throw std::invalid_argument(
            "Fractional Execution R1 cell matrix must be invertible.");
    prepare_factorized_geometry(
        graph_generation, fractional_positions, fractional_xyz, cell,
        inverse_cell, pbc);
    factorized_prepared_geometry_fractional = true;
    factorized_fractional_geometry_preparation_count += 1;
    factorized_fractional_geometry_initialization_bytes +=
        sizeof(double)*(fractional_positions.size()+fractional_xyz.size()
            +cell.size()+inverse_cell.size())
        +sizeof(int)*pbc.size();
}

template <typename Precision>
void MACEKokkos<Precision>::update_factorized_cell(
    const std::uint64_t graph_generation,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_geometry_graph_generation
        || factorized_schedule_dirty
        || (!factorized_prepared_geometry_fractional
            && !factorized_prepared_geometry_uses_shifts))
        throw std::invalid_argument(
            "Prepared Execution R1 cell update requires current graph and "
            "fractional or shift geometry tokens.");
    if (cell.size() != 9 || inverse_cell.size() != 9)
        throw std::invalid_argument(
            "Prepared Execution R1 cell matrices must contain nine values.");
    if (!std::all_of(cell.begin(), cell.end(), [] (const double value) {
            return std::isfinite(value);
        }) || !std::all_of(
            inverse_cell.begin(), inverse_cell.end(), [] (const double value) {
                return std::isfinite(value);
            }))
        throw std::invalid_argument(
            "Prepared Execution R1 cell matrices contain a non-finite value.");
    const double determinant =
        cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
        -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
        +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
    if (!std::isfinite(determinant) || determinant == 0.0)
        throw std::invalid_argument(
            "Prepared Execution R1 cell matrix must be invertible.");

    std::copy(cell.begin(), cell.end(), execution_prepared_cell_host.data());
    std::copy(
        inverse_cell.begin(), inverse_cell.end(),
        execution_prepared_inverse_cell_host.data());
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_cell,
        execution_prepared_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_inverse_cell,
        execution_prepared_inverse_cell_host);
    factorized_cell_update_count += 1;
    factorized_cell_update_bytes += sizeof(double)*(cell.size()+inverse_cell.size());
}

template <typename Precision>
void MACEKokkos<Precision>::compute_prepared_factorized(
    const std::uint64_t graph_generation,
    const std::span<const double> xyz,
    const std::span<const double> r)
{
    // Match the legacy prepared entry point: even a rejected evaluation
    // invalidates any operator benchmark tied to the preceding coordinates.
    begin_factorized_production_evaluation();
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "An execution graph token requires streamed_edges='direct'.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 graph token is stale; prepare the graph again.");
    if (execution_prepared_num_feature_nodes
        != static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "The monolithic factorized evaluator does not accept distributed graphs.");

    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (r.size() != num_edges || xyz.size() != 3*num_edges)
        throw std::invalid_argument(
            "Execution R1 prepared coordinates do not match the graph extents.");
    reserve_execution_geometry_workspace(static_cast<int>(num_edges));

    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active) {
        const std::size_t num_nodes = execution_prepared_node_types.extent(0);
        if (execution_prepared_geometry_invalid.extent(0) != 1) {
            execution_prepared_geometry_invalid = Kokkos::View<int*>(
                "Execution prepared geometry invalid", 1);
            factorized_geometry_state_allocation_count += 1;
        }
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_geometry_invalid, 0);
        single_layer_explicit_xyz_host = decltype(single_layer_explicit_xyz_host)(
            xyz.data(), xyz.size());
        single_layer_explicit_r_host = decltype(single_layer_explicit_r_host)(
            r.data(), r.size());
        factorized_prepared_geometry_graph_generation = 0;
        factorized_prepared_geometry_fractional = false;
        factorized_prepared_geometry_uses_shifts = false;
        factorized_prepared_geometry_segmented = false;
        compact_edge_geometry_active =
            edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
        try {
            compute_node_energies_forces(
                static_cast<int>(num_nodes),
                Kokkos::View<const int*>(), Kokkos::View<const int*>(),
                Kokkos::View<const int*>(), Kokkos::View<const int*>(),
                Kokkos::View<const double*>(), execution_prepared_r,
                graph_generation);
        } catch (...) {
            compact_edge_geometry_active = false;
            const auto failure = std::current_exception();
            factorized_execution_space.fence(
                "Execution R1 failed tiled geometry input lifetime");
            factorized_evaluation_fence_count += 1;
            single_layer_explicit_xyz_host = {};
            single_layer_explicit_r_host = {};
            std::rethrow_exception(failure);
        }
        compact_edge_geometry_active = false;
        single_layer_explicit_xyz_host = {};
        single_layer_explicit_r_host = {};
        execution_geometry_copy_count += 2;
        validate_prepared_factorized_positions_geometry();
        return;
    }

    const bool compact_geometry =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    if (direct_foundation_pipeline_enabled) {
        // C evaluates from transient local uploads owned until the
        // evaluation fence; no candidate radius/direction/xyz mirror is
        // written or retained. The R1 candidate metadata pass is likewise
        // skipped: the producer classifies the cutoff and packs spline
        // metadata itself.
        auto xyz_upload = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Foundation explicit xyz upload", Kokkos::WithoutInitializing),
            xyz.size());
        auto r_upload = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Foundation explicit radius upload",
                Kokkos::WithoutInitializing),
            r.size());
        const auto xyz_host = Kokkos::View<
            const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                xyz.data(), xyz.size());
        const auto r_host = Kokkos::View<
            const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                r.data(), r.size());
        try {
            Kokkos::deep_copy(factorized_execution_space, xyz_upload, xyz_host);
            Kokkos::deep_copy(factorized_execution_space, r_upload, r_host);
            execution_geometry_copy_count += 2;
            compact_edge_geometry_active = compact_geometry;
            compute_node_energies_forces(
                static_cast<int>(execution_prepared_node_types.extent(0)),
                Kokkos::View<const int*>(),
                Kokkos::View<const int*>(),
                Kokkos::View<const int*>(),
                Kokkos::View<const int*>(),
                xyz_upload,
                r_upload,
                graph_generation);
        } catch (...) {
            compact_edge_geometry_active = false;
            const auto failure = std::current_exception();
            factorized_execution_space.fence(
                "Execution R1 failed evaluation host input lifetime");
            factorized_evaluation_fence_count += 1;
            std::rethrow_exception(failure);
        }
        compact_edge_geometry_active = false;
        return;
    }
    const auto xyz_device = execution_prepared_xyz;
    const auto direction_device = execution_prepared_unit_direction;
    const auto r_device = Kokkos::subview(
        execution_prepared_r, Kokkos::make_pair(std::size_t(0), r.size()));
    const auto xyz_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            xyz.data(), xyz.size());
    const auto r_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            r.data(), r.size());
    std::vector<Precision> direction_storage;
    try {
        if (compact_geometry) {
            direction_storage.resize(xyz.size());
            for (std::size_t edge=0; edge<num_edges; ++edge)
                for (int component=0; component<3; ++component)
                    direction_storage[3*edge+component] =
                        static_cast<Precision>(
                            xyz[3*edge+component]/r[edge]);
            const auto direction_host = Kokkos::View<
                const Precision*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                    direction_storage.data(), direction_storage.size());
            Kokkos::deep_copy(
                factorized_execution_space,
                Kokkos::subview(
                    direction_device,
                    Kokkos::make_pair(std::size_t(0), xyz.size())),
                direction_host);
        } else {
            Kokkos::deep_copy(
                factorized_execution_space,
                Kokkos::subview(
                    xyz_device,
                    Kokkos::make_pair(std::size_t(0), xyz.size())),
                xyz_host);
        }
        Kokkos::deep_copy(factorized_execution_space, r_device, r_host);
        execution_geometry_copy_count += 2;
        if (execution_prepared_r1_active.extent(0) >= num_edges) {
            const auto prepared_r1_active = execution_prepared_r1_active;
            const auto prepared_r1_intervals = execution_prepared_r1_spline_intervals;
            const auto prepared_r1_coordinates = execution_prepared_r1_local_coordinates;
            const double spline_x0 = radial_1.spline_x0();
            const double spline_h = radial_1.spline_h();
            const int spline_intervals = radial_1.interval_count();
            const double cutoff = r_cut;
            Kokkos::parallel_for(
                "MACEKokkos::prepared_r1_edge_metadata",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, static_cast<int>(num_edges)),
                KOKKOS_LAMBDA (const int edge) {
                    const double radius = r_device(edge);
                    int interval = static_cast<int>(Kokkos::floor(
                        (radius-spline_x0)/spline_h));
                    double local = radius-spline_x0-spline_h*interval;
                    if (interval < 0) {
                        interval = 0;
                        local = 0.0;
                    } else if (interval >= spline_intervals) {
                        interval = spline_intervals-1;
                        local = spline_h;
                    }
                    prepared_r1_active(edge) = radius < cutoff ? 1 : 0;
                    prepared_r1_intervals(edge) = interval;
                    prepared_r1_coordinates(edge) = static_cast<Precision>(local);
                });
        }
        compact_edge_geometry_active = compact_geometry;
        compute_node_energies_forces(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            xyz_device,
            r_device,
            graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        const auto failure = std::current_exception();
        factorized_execution_space.fence(
            "Execution R1 failed evaluation host input lifetime");
        factorized_evaluation_fence_count += 1;
        std::rethrow_exception(failure);
    }
    compact_edge_geometry_active = false;
}

template <typename Precision>
void MACEKokkos<Precision>::update_prepared_factorized_positions_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> positions)
{
    begin_factorized_production_evaluation();
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "Prepared Execution R1 positions require streamed_edges='factorized'.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_geometry_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 positions require current graph and geometry tokens.");
    if (execution_prepared_num_feature_nodes
        != static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "Prepared positions do not support distributed factorized graphs.");
    const int num_nodes = static_cast<int>(execution_prepared_node_types.extent(0));
    const int num_edges = static_cast<int>(execution_prepared_neigh_indices.extent(0));
    if (positions.size() != 3*static_cast<std::size_t>(num_nodes))
        throw std::invalid_argument(
            "Execution R1 prepared positions do not match the graph extent.");
    if (!prepared_positions_are_finite(positions))
        throw std::invalid_argument(
            "Execution R1 prepared positions contain a non-finite value.");

    // Upload through pinned staging: the pageable source would make the copy
    // synchronous, so the call would wait behind the queued setup kernels.
    const auto upload_positions = [&] (const Kokkos::View<double*>& destination) {
        auto& staging = factorized_positions_staging[
            factorized_positions_staging_index++ % 2];
        if (staging.extent(0) < positions.size()) {
            factorized_execution_space.fence(
                "Execution R1 positions staging growth");
            Kokkos::realloc(staging, positions.size());
        }
        const auto staged = Kokkos::subview(
            staging, Kokkos::make_pair(std::size_t(0), positions.size()));
        std::memcpy(
            staged.data(), positions.data(), positions.size()*sizeof(double));
        Kokkos::deep_copy(factorized_execution_space, destination, staged);
        execution_geometry_copy_count += 1;
    };
    if (factorized_prepared_geometry_segmented) {
        upload_positions(execution_prepared_positions);
        Kokkos::deep_copy(
            factorized_execution_space, execution_prepared_geometry_invalid, 0);
        if (direct_foundation_pipeline_enabled) {
            // The foundation active-stream producer computes exact double
            // segment edge geometry directly from execution_prepared_positions,
            // shifts, and per-segment cells; skip the candidate-edge mirror.
            factorized_prepared_geometry_update_count += 1;
            return;
        }
        const auto current_positions = execution_prepared_positions;
        const auto edge_receivers = execution_edge_receivers;
        const auto edge_sources = execution_prepared_neigh_indices;
        const auto shifts = execution_prepared_batch_edge_shifts;
        const auto offsets = execution_prepared_batch_edge_offsets;
        const auto cells = execution_prepared_batch_cells;
        const bool compact_geometry =
            edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
        auto xyz = execution_prepared_xyz;
        auto direction = execution_prepared_unit_direction;
        auto r = Kokkos::subview(
            execution_prepared_r,
            Kokkos::make_pair(std::size_t(0), std::size_t(num_edges)));
        auto invalid = execution_prepared_geometry_invalid;
        const double cutoff = r_cut;
        const std::size_t graph_count = offsets.extent(0)-1;
        Kokkos::parallel_for(
            "MACEKokkos::prepared_segment_edge_geometry",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, num_edges),
            KOKKOS_LAMBDA (const int edge) {
                std::size_t lower = 0;
                std::size_t upper = graph_count;
                while (lower+1 < upper) {
                    const std::size_t middle = (lower+upper)/2;
                    if (edge < offsets(middle))
                        upper = middle;
                    else
                        lower = middle;
                }
                const int receiver = edge_receivers(edge);
                const int source = edge_sources(edge);
                double vector[3];
                double squared_distance = 0.0;
                for (int component=0; component<3; ++component) {
                    double value = current_positions(3*source+component)
                        -current_positions(3*receiver+component);
                    for (int lattice=0; lattice<3; ++lattice)
                        value += shifts(3*edge+lattice)
                            *cells(9*lower+3*lattice+component);
                    vector[component] = value;
                    squared_distance += value*value;
                }
                if (!Kokkos::isfinite(squared_distance)
                    || !(squared_distance > 0.0)) {
                    Kokkos::atomic_add(&invalid(0), 1);
                    if (compact_geometry) {
                        direction(3*edge) = Precision(1);
                        direction(3*edge+1) = Precision(0);
                        direction(3*edge+2) = Precision(0);
                    } else {
                        xyz(3*edge) = cutoff;
                        xyz(3*edge+1) = 0.0;
                        xyz(3*edge+2) = 0.0;
                    }
                    r(edge) = cutoff;
                    return;
                }
                const double distance = Kokkos::sqrt(squared_distance);
                const double scale = distance >= cutoff ? cutoff/distance : 1.0;
                for (int component=0; component<3; ++component) {
                    if (compact_geometry)
                        direction(3*edge+component) = static_cast<Precision>(
                            vector[component]/distance);
                    else
                        xyz(3*edge+component) = scale*vector[component];
                }
                r(edge) = distance >= cutoff ? cutoff : distance;
            });
        factorized_prepared_geometry_update_count += 1;
        return;
    }
    if (factorized_prepared_geometry_uses_shifts)
        upload_positions(execution_prepared_displacements);
    else
        upload_positions(execution_prepared_positions);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_geometry_invalid, 0);

    const auto current_positions = factorized_prepared_geometry_uses_shifts
        ? execution_prepared_displacements : execution_prepared_positions;
    const auto reference_positions = execution_prepared_reference_positions;
    const auto reference_xyz = execution_prepared_reference_xyz;
    const auto cell = execution_prepared_cell;
    const auto inverse_cell = execution_prepared_inverse_cell;
    const auto pbc = execution_prepared_pbc;
    const auto edge_receivers = execution_edge_receivers;
    const auto edge_sources = execution_prepared_neigh_indices;
    const auto prepared_node_types = execution_prepared_node_types;
    const auto prepared_neigh_types = execution_prepared_neigh_types;
    const auto prepared_edge_types = execution_prepared_edge_types;
    const auto prepared_r1_pair_types = execution_prepared_r1_pair_types;
    const auto prepared_r0_edge_types = execution_prepared_r0_edge_types;
    const auto active_type_map = type_to_active;
    const int active_type_count = num_active_types;
    const bool fractional_geometry = factorized_prepared_geometry_fractional;
    auto displacements = execution_prepared_displacements;
    const bool compact_geometry =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    auto xyz = execution_prepared_xyz;
    auto direction = execution_prepared_unit_direction;
    auto prepared_r1_active = execution_prepared_r1_active;
    auto prepared_r1_intervals = execution_prepared_r1_spline_intervals;
    auto prepared_r1_coordinates = execution_prepared_r1_local_coordinates;
    const bool fixed_workspace_tiled = single_layer_tiled_plan_active
        || dual_layer_tiled_plan_active;
    const bool staged_tiled = foundation_pipeline_tiled_plan_active;
    const std::size_t geometry_edges = fixed_workspace_tiled
        ? static_cast<std::size_t>(dual_layer_tiled_plan_active
            ? dual_layer_workspace_planned_edge_capacity
            : single_layer_workspace_planned_edge_capacity)
        : static_cast<std::size_t>(num_edges);
    Kokkos::View<double*> r;
    if (!direct_foundation_pipeline_enabled)
        r = Kokkos::subview(execution_prepared_r,
            Kokkos::make_pair(std::size_t(0), geometry_edges));
    auto invalid = execution_prepared_geometry_invalid;
    const double cutoff = r_cut;
    const double spline_x0 = radial_1.spline_x0();
    const double spline_h = radial_1.spline_h();
    const int spline_intervals = radial_1.interval_count();

    Kokkos::parallel_for(
        "MACEKokkos::prepared_atom_displacements",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int atom) {
            double delta[3];
            double fractional[3];
            for (int component=0; component<3; ++component) {
                double reference = reference_positions(3*atom+component);
                if (fractional_geometry) {
                    reference = 0.0;
                    for (int lattice=0; lattice<3; ++lattice)
                        reference += reference_positions(3*atom+lattice)
                            *cell(3*lattice+component);
                }
                delta[component] = current_positions(3*atom+component)-reference;
            }
            if (pbc(0) == 0 && pbc(1) == 0 && pbc(2) == 0) {
                for (int component=0; component<3; ++component)
                    displacements(3*atom+component) = delta[component];
                return;
            }
            for (int lattice=0; lattice<3; ++lattice) {
                fractional[lattice] = 0.0;
                for (int component=0; component<3; ++component)
                    fractional[lattice] +=
                        delta[component]*inverse_cell(3*component+lattice);
                if (pbc(lattice) != 0)
                    fractional[lattice] -= Kokkos::floor(
                        fractional[lattice]+0.5);
            }
            for (int component=0; component<3; ++component) {
                double value = 0.0;
                for (int lattice=0; lattice<3; ++lattice)
                    value += fractional[lattice]*cell(3*lattice+component);
                displacements(3*atom+component) = value;
            }
        });
    // The foundation-active producer rebuilds exact double geometry from the
    // retained reference vectors and wrapped displacements, so C never runs
    // the candidate per-edge mirror kernel (edge types, unit direction,
    // radius, xyz, R1 metadata). Displacements and the invalid marker above
    // are the only state the producer consumes.
    if (fixed_workspace_tiled || direct_foundation_pipeline_enabled
        || staged_tiled) {
        factorized_prepared_geometry_update_count += 1;
        return;
    }
    Kokkos::parallel_for(
        "MACEKokkos::prepared_edge_geometry",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_edges),
        KOKKOS_LAMBDA (const int edge) {
            const int receiver = edge_receivers(edge);
            const int source = edge_sources(edge);
            const int receiver_type = active_type_map(
                prepared_node_types(receiver));
            const int neighbor_type = active_type_map(
                prepared_neigh_types(edge));
            if (prepared_edge_types.extent(0) > 0) {
                prepared_edge_types(edge) = receiver_type <= neighbor_type
                    ? receiver_type
                        * (2*active_type_count
                            -receiver_type-1)/2 +neighbor_type
                    : neighbor_type*(2*active_type_count
                            -neighbor_type-1)/2 +receiver_type;
                prepared_r0_edge_types(edge) =
                    symmetrix::standard_r0::ordered_pair_id(
                        receiver_type, neighbor_type, active_type_count);
            }
            if (prepared_r1_pair_types.extent(0) > 0) {
                prepared_r1_pair_types(edge) = receiver_type <= neighbor_type
                    ? receiver_type
                        * (2*active_type_count-receiver_type-1)/2
                        +neighbor_type
                    : neighbor_type
                        * (2*active_type_count-neighbor_type-1)/2
                        +receiver_type;
            }
            double vector[3];
            double squared_distance = 0.0;
            for (int component=0; component<3; ++component) {
                double reference = reference_xyz(3*edge+component);
                if (fractional_geometry) {
                    reference = 0.0;
                    for (int lattice=0; lattice<3; ++lattice)
                        reference += reference_xyz(3*edge+lattice)
                            *cell(3*lattice+component);
                }
                vector[component] = reference+displacements(3*source+component)
                    -displacements(3*receiver+component);
                squared_distance += vector[component]*vector[component];
            }
            if (!Kokkos::isfinite(squared_distance) || !(squared_distance > 0.0)) {
                Kokkos::atomic_add(&invalid(0), 1);
                if (prepared_r1_active.extent(0) > 0) {
                    prepared_r1_active(edge) = 0;
                    prepared_r1_intervals(edge) = 0;
                    prepared_r1_coordinates(edge) = Precision(0);
                }
                if (compact_geometry) {
                    direction(3*edge) = Precision(1);
                    direction(3*edge+1) = Precision(0);
                    direction(3*edge+2) = Precision(0);
                } else {
                    xyz(3*edge) = cutoff;
                    xyz(3*edge+1) = 0.0;
                    xyz(3*edge+2) = 0.0;
                }
                r(edge) = cutoff;
                return;
            }
            const double distance = Kokkos::sqrt(squared_distance);
            const double scale = distance >= cutoff ? cutoff/distance : 1.0;
            if (prepared_r1_active.extent(0) > 0) {
                const bool active = distance < cutoff;
                int interval = static_cast<int>(Kokkos::floor(
                    (distance-spline_x0)/spline_h));
                double local = distance-spline_x0-spline_h*interval;
                if (interval < 0) {
                    interval = 0;
                    local = 0.0;
                } else if (interval >= spline_intervals) {
                    interval = spline_intervals-1;
                    local = spline_h;
                }
                prepared_r1_active(edge) = active ? 1 : 0;
                prepared_r1_intervals(edge) = interval;
                prepared_r1_coordinates(edge) = static_cast<Precision>(local);
            }
            for (int component=0; component<3; ++component) {
                if (compact_geometry)
                    direction(3*edge+component) = static_cast<Precision>(
                        vector[component]/distance);
                else
                    xyz(3*edge+component) = scale*vector[component];
            }
            r(edge) = distance >= cutoff ? cutoff : distance;
        });
    factorized_prepared_geometry_update_count += 1;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_geometry_device(
    const std::uint64_t graph_generation,
    Kokkos::View<const double*> reference_positions,
    Kokkos::View<const double*> reference_xyz,
    Kokkos::View<const double*> cell,
    Kokkos::View<const double*> inverse_cell,
    Kokkos::View<const int*> pbc)
{
    if (!direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "Device prepared geometry serves the foundation pipeline only.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 geometry requires the current prepared graph token.");
    if (execution_prepared_num_feature_nodes
        != static_cast<int>(execution_prepared_node_types.extent(0)))
        throw std::invalid_argument(
            "Prepared position geometry does not support distributed factorized graphs.");
    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (reference_positions.extent(0) != 3*num_nodes
        || reference_xyz.extent(0) != 3*num_edges
        || cell.extent(0) != 9 || inverse_cell.extent(0) != 9
        || pbc.extent(0) != 3)
        throw std::invalid_argument(
            "Execution R1 prepared geometry extents are inconsistent.");

    reserve_prepared_geometry_state_capacity(num_nodes, num_edges);
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_reference_positions, reference_positions);
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_reference_xyz, reference_xyz);
    if (execution_prepared_cell.extent(0) != cell.extent(0)) {
        execution_prepared_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared cell", Kokkos::WithoutInitializing),
            cell.extent(0));
        execution_prepared_cell_host = Kokkos::View<double*,Kokkos::HostSpace>(
            Kokkos::view_alloc(
                "Execution prepared cell host", Kokkos::WithoutInitializing),
            cell.extent(0));
        factorized_geometry_state_allocation_count += 2;
    }
    if (execution_prepared_inverse_cell.extent(0) != inverse_cell.extent(0)) {
        execution_prepared_inverse_cell = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "Execution prepared inverse cell", Kokkos::WithoutInitializing),
            inverse_cell.extent(0));
        execution_prepared_inverse_cell_host =
            Kokkos::View<double*,Kokkos::HostSpace>(
                Kokkos::view_alloc(
                    "Execution prepared inverse cell host",
                    Kokkos::WithoutInitializing),
                inverse_cell.extent(0));
        factorized_geometry_state_allocation_count += 2;
    }
    const auto cell_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), cell);
    const auto inverse_cell_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), inverse_cell);
    Kokkos::deep_copy(execution_prepared_cell_host, cell_host);
    Kokkos::deep_copy(execution_prepared_inverse_cell_host, inverse_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_cell, cell);
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_inverse_cell, inverse_cell);
    if (execution_prepared_pbc.extent(0) != pbc.extent(0)) {
        execution_prepared_pbc = Kokkos::View<int*>(
            Kokkos::view_alloc(
                Kokkos::WithoutInitializing, "Execution prepared pbc"),
            pbc.extent(0));
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_pbc, pbc);
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    factorized_execution_space.fence("Execution R1 device geometry preparation");
    factorized_prepared_geometry_graph_generation = graph_generation;
    factorized_prepared_geometry_fractional = false;
    factorized_prepared_geometry_uses_shifts = false;
    factorized_prepared_geometry_segmented = false;
}

template <typename Precision>
void MACEKokkos<Precision>::update_prepared_factorized_positions_geometry_device(
    const std::uint64_t graph_generation,
    Kokkos::View<const double*> positions)
{
    begin_factorized_production_evaluation();
    if (!direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "Device prepared positions serve the foundation pipeline only.");
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "Prepared Execution R1 positions require streamed_edges='factorized'.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_geometry_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 positions require current graph and geometry tokens.");
    if (factorized_prepared_geometry_segmented
        || factorized_prepared_geometry_uses_shifts)
        throw std::invalid_argument(
            "Device prepared positions require Cartesian non-segmented geometry.");
    const int num_nodes = static_cast<int>(execution_prepared_node_types.extent(0));
    if (positions.extent(0) != 3*static_cast<std::size_t>(num_nodes))
        throw std::invalid_argument(
            "Execution R1 prepared positions do not match the graph extent.");
    if (count_non_finite_prepared_positions(positions, 3*num_nodes) != 0)
        throw std::invalid_argument(
            "Execution R1 prepared positions contain a non-finite value.");

    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_geometry_invalid, 0);
    const auto current_positions = positions;
    const auto reference_positions = execution_prepared_reference_positions;
    const auto cell = execution_prepared_cell;
    const auto inverse_cell = execution_prepared_inverse_cell;
    const auto pbc = execution_prepared_pbc;
    auto displacements = execution_prepared_displacements;
    const bool fractional_geometry = factorized_prepared_geometry_fractional;

    Kokkos::parallel_for(
        "MACEKokkos::prepared_atom_displacements_device",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int atom) {
            double delta[3];
            double fractional[3];
            for (int component=0; component<3; ++component) {
                double reference = reference_positions(3*atom+component);
                if (fractional_geometry) {
                    reference = 0.0;
                    for (int lattice=0; lattice<3; ++lattice)
                        reference += reference_positions(3*atom+lattice)
                            *cell(3*lattice+component);
                }
                delta[component] = current_positions(3*atom+component)-reference;
            }
            if (pbc(0) == 0 && pbc(1) == 0 && pbc(2) == 0) {
                for (int component=0; component<3; ++component)
                    displacements(3*atom+component) = delta[component];
                return;
            }
            for (int lattice=0; lattice<3; ++lattice) {
                fractional[lattice] = 0.0;
                for (int component=0; component<3; ++component)
                    fractional[lattice] +=
                        delta[component]*inverse_cell(3*component+lattice);
                if (pbc(lattice) != 0)
                    fractional[lattice] -= Kokkos::floor(
                        fractional[lattice]+0.5);
            }
            for (int component=0; component<3; ++component) {
                double value = 0.0;
                for (int lattice=0; lattice<3; ++lattice)
                    value += fractional[lattice]*cell(3*lattice+component);
                displacements(3*atom+component) = value;
            }
        });
    factorized_prepared_geometry_update_count += 1;
}

template <typename Precision>
void MACEKokkos<Precision>::validate_prepared_factorized_positions_geometry() const
{
    const auto invalid_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), execution_prepared_geometry_invalid);
    if (invalid_host(0) != 0)
        throw std::invalid_argument(
            "Execution R1 prepared positions produced an invalid edge geometry.");
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_prepared_factorized_positions(
    const std::span<const double> positions)
{
    if (factorized_prepared_graph_generation == 0)
        throw std::invalid_argument(
            "Execution R1 positions preparation requires a prepared graph.");
    // Same provenance contract as the evaluation entries: clear before the
    // refresh so a failed geometry update cannot leave it set, and publish it
    // only after the refreshed geometry has been validated.
    foundation_pipeline_positions_geometry_generation = 0;
    update_prepared_factorized_positions_geometry(
        factorized_prepared_graph_generation, positions);
    if (!(direct_foundation_pipeline_enabled
            && factorized_prepared_geometry_segmented)) {
        factorized_execution_space.fence(
            "Native prepared factorized positions preparation");
        validate_prepared_factorized_positions_geometry();
    }
    foundation_pipeline_positions_geometry_generation =
        factorized_prepared_graph_generation;
}

template <typename Precision>
void MACEKokkos<Precision>::compute_prepared_factorized_positions(
    const std::uint64_t graph_generation,
    const std::span<const double> positions)
{
    // Provenance must describe the call that is running: clear the previous
    // value before the refresh so a failed geometry update cannot leave it
    // set for the next evaluation.
    foundation_pipeline_positions_geometry_generation = 0;
    update_prepared_factorized_positions_geometry(graph_generation, positions);
    // This evaluation's coordinates come from the retained reference and
    // wrapped-displacement state refreshed above; the producer may recompute
    // its double geometry from that state.
    foundation_pipeline_positions_geometry_generation = graph_generation;
    const int num_nodes = static_cast<int>(execution_prepared_node_types.extent(0));
    const int num_edges = static_cast<int>(execution_prepared_neigh_indices.extent(0));
    const bool compact_geometry =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    const auto xyz = execution_prepared_xyz;
    const bool fixed_workspace_tiled = single_layer_tiled_plan_active
        || dual_layer_tiled_plan_active;
    const std::size_t geometry_edges = fixed_workspace_tiled
        ? static_cast<std::size_t>(dual_layer_tiled_plan_active
            ? dual_layer_workspace_planned_edge_capacity
            : single_layer_workspace_planned_edge_capacity)
        : static_cast<std::size_t>(num_edges);
    Kokkos::View<double*> r;
    if (!direct_foundation_pipeline_enabled)
        r = Kokkos::subview(execution_prepared_r,
            Kokkos::make_pair(std::size_t(0), geometry_edges));

    compact_edge_geometry_active = compact_geometry;
    try {
        compute_node_energies_forces(
            num_nodes,
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            xyz, r, graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        throw;
    }
    compact_edge_geometry_active = false;
    validate_prepared_factorized_positions_geometry();
}

template <typename Precision>
void MACEKokkos<Precision>::compute_prepared_factorized_positions_field(
    const std::uint64_t graph_generation,
    const std::span<const double> positions,
    const std::span<const double> electric_field)
{
    if (!has_field_coupling)
        throw std::invalid_argument(
            "Prepared Execution field evaluation requires field coupling.");
    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    if (electric_field.size() != 3 && electric_field.size() != 3*num_nodes)
        throw std::invalid_argument(
            "Prepared MACEField electric_field must have shape (3,) or "
            "(num_nodes, 3).");
    if (!std::all_of(
            electric_field.begin(), electric_field.end(),
            [] (const double value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "Prepared MACEField electric_field contains a non-finite value.");

    // Same provenance contract as the field-free positions entry.
    foundation_pipeline_positions_geometry_generation = 0;
    update_prepared_factorized_positions_geometry(graph_generation, positions);
    // Same provenance as the field-free positions entry: this evaluation's
    // coordinates come from the retained reference/displacement state, so the
    // staged producer must recompute its double geometry from that state
    // instead of reading the prepared (packed) edge arrays as caller input.
    foundation_pipeline_positions_geometry_generation = graph_generation;
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (execution_prepared_electric_field.extent(0) < electric_field.size())
        Kokkos::realloc(execution_prepared_electric_field, electric_field.size());
    const auto field_device = Kokkos::subview(
        execution_prepared_electric_field,
        Kokkos::make_pair(std::size_t(0), electric_field.size()));
    const auto field_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            electric_field.data(), electric_field.size());
    Kokkos::deep_copy(factorized_execution_space, field_device, field_host);
    execution_geometry_copy_count += 1;

    const bool compact_geometry =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    const auto xyz = execution_prepared_xyz;
    const auto r = Kokkos::subview(
        execution_prepared_r,
        Kokkos::make_pair(std::size_t(0), num_edges));
    compact_edge_geometry_active = compact_geometry;
    try {
        compute_node_energies_forces_field(
            static_cast<int>(num_nodes),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            xyz, r, field_device, graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        const auto failure = std::current_exception();
        factorized_execution_space.fence(
            "Execution R1 failed position field input lifetime");
        factorized_evaluation_fence_count += 1;
        std::rethrow_exception(failure);
    }
    compact_edge_geometry_active = false;
    validate_prepared_factorized_positions_geometry();
}

template <typename Precision>
void MACEKokkos<Precision>::compute_prepared_factorized_field(
    const std::uint64_t graph_generation,
    const std::span<const double> xyz,
    const std::span<const double> r,
    const std::span<const double> electric_field)
{
    // The explicit entry never inherits positions provenance: this call's
    // coordinates are the caller's arrays. Clear before the prologue so an
    // earlier positions entry that failed before its own reset cannot make
    // the producer recompute geometry from the retained reference and
    // wrapped-displacement state.
    foundation_pipeline_positions_geometry_generation = 0;
    begin_factorized_production_evaluation();
    if (!has_field_coupling)
        throw std::invalid_argument(
            "Prepared Execution field evaluation requires field coupling.");
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "An execution graph token requires streamed_edges='direct' or "
            "'direct'.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 graph token is stale; prepare the graph again.");

    const std::size_t num_nodes = execution_prepared_node_types.extent(0);
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (r.size() != num_edges || xyz.size() != 3*num_edges)
        throw std::invalid_argument(
            "Execution R1 prepared coordinates do not match the graph extents.");
    if (electric_field.size() != 3
        && electric_field.size() != 3*static_cast<std::size_t>(num_nodes))
        throw std::invalid_argument(
            "Prepared MACEField electric_field must have shape (3,) or "
            "(num_nodes, 3).");
    reserve_execution_geometry_workspace(static_cast<int>(num_edges));
    if (execution_prepared_electric_field.extent(0) < electric_field.size())
        Kokkos::realloc(execution_prepared_electric_field, electric_field.size());

    const bool compact_geometry =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    // A foundation stream never allocates the candidate radius/direction/xyz
    // mirrors (the pipeline owns its compact geometry stream), so the explicit
    // entry stages the caller's cartesian arrays in transient buffers; the
    // producer then classifies and packs that geometry directly instead of
    // recomputing it from the retained reference/displacement state.
    const bool foundation_stream = direct_foundation_pipeline_enabled;
    const auto xyz_device = execution_prepared_xyz;
    const auto direction_device = execution_prepared_unit_direction;
    const auto field_device = Kokkos::subview(
        execution_prepared_electric_field,
        Kokkos::make_pair(std::size_t(0), electric_field.size()));
    const auto xyz_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            xyz.data(), xyz.size());
    const auto r_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            r.data(), r.size());
    const auto field_host = Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            electric_field.data(), electric_field.size());
    Kokkos::View<double*> explicit_xyz;
    Kokkos::View<double*> explicit_r;
    Kokkos::View<const double*> input_xyz;
    Kokkos::View<const double*> input_r;
    std::vector<Precision> direction_storage;
    try {
        if (foundation_stream) {
            explicit_xyz = Kokkos::View<double*>(
                "Execution explicit xyz", xyz.size());
            explicit_r = Kokkos::View<double*>(
                "Execution explicit radii", r.size());
            Kokkos::deep_copy(
                factorized_execution_space, explicit_xyz, xyz_host);
            Kokkos::deep_copy(
                factorized_execution_space, explicit_r, r_host);
            input_xyz = explicit_xyz;
            input_r = explicit_r;
        } else {
            const auto r_device = Kokkos::subview(
                execution_prepared_r,
                Kokkos::make_pair(std::size_t(0), r.size()));
            if (compact_geometry) {
                direction_storage.resize(xyz.size());
                for (std::size_t edge=0; edge<num_edges; ++edge)
                    for (int component=0; component<3; ++component)
                        direction_storage[3*edge+component] =
                            static_cast<Precision>(
                                xyz[3*edge+component]/r[edge]);
                const auto direction_host = Kokkos::View<
                    const Precision*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                        direction_storage.data(), direction_storage.size());
                Kokkos::deep_copy(
                    factorized_execution_space,
                    Kokkos::subview(
                        direction_device,
                        Kokkos::make_pair(std::size_t(0), xyz.size())),
                    direction_host);
            } else {
                Kokkos::deep_copy(
                    factorized_execution_space,
                    Kokkos::subview(
                        xyz_device,
                        Kokkos::make_pair(std::size_t(0), xyz.size())),
                    xyz_host);
            }
            Kokkos::deep_copy(factorized_execution_space, r_device, r_host);
            input_xyz = xyz_device;
            input_r = r_device;
        }
        Kokkos::deep_copy(factorized_execution_space, field_device, field_host);
        execution_geometry_copy_count += 3;
        compact_edge_geometry_active = compact_geometry;
        compute_node_energies_forces_field(
            static_cast<int>(num_nodes),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),
            input_xyz,
            input_r,
            field_device,
            graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        const auto failure = std::current_exception();
        factorized_execution_space.fence(
            "Execution R1 failed field evaluation host input lifetime");
        factorized_evaluation_fence_count += 1;
        std::rethrow_exception(failure);
    }
    compact_edge_geometry_active = false;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_dual_layer_tile_source_schedule_host(
    const int num_receivers,
    const int num_feature_nodes,
    const std::vector<int>& num_neigh,
    const std::vector<int>& neigh_indices)
{
    if (!dual_layer_tiled_plan_active)
        return;
    dual_layer_source_schedule_preparation_explicit_scratch_bytes = 0;
    if (num_receivers < 0 || num_feature_nodes < num_receivers
        || num_neigh.size() != static_cast<std::size_t>(num_receivers))
        throw std::invalid_argument(
            "Dual-layer tile-source schedule requires a valid distributed graph.");
    const int capacity = dual_layer_workspace_active_capacity;
    if (num_receivers > 0 && capacity <= 0)
        throw std::logic_error(
            "Dual-layer tile-source schedule has no receiver capacity.");

    const int num_tiles = num_receivers == 0 ? 0
        : num_receivers/capacity+(num_receivers%capacity != 0);
    std::vector<int> tile_segment_offsets;
    std::vector<int> segment_source_ids;
    std::vector<int> segment_edge_offsets;
    std::vector<int> source_edges;
    tile_segment_offsets.reserve(static_cast<std::size_t>(num_tiles)+1);
    source_edges.reserve(neigh_indices.size());
    tile_segment_offsets.push_back(0);

    std::size_t global_edge = 0;
    for (int tile=0; tile<num_tiles; ++tile) {
        const int receiver_begin = tile*capacity;
        const int receiver_end = receiver_begin
            +std::min(capacity, num_receivers-receiver_begin);
        const std::size_t tile_edge_begin = global_edge;
        std::vector<std::pair<int,int>> ordered_edges;
        for (int receiver=receiver_begin; receiver<receiver_end; ++receiver) {
            for (int offset=0; offset<num_neigh[receiver]; ++offset) {
                if (global_edge >= neigh_indices.size())
                    throw std::runtime_error(
                        "Dual-layer tile-source schedule exceeded its edge extent.");
                const int local_edge = static_cast<int>(global_edge-tile_edge_begin);
                ordered_edges.emplace_back(neigh_indices[global_edge], local_edge);
                ++global_edge;
            }
        }
        std::stable_sort(
            ordered_edges.begin(), ordered_edges.end(),
            [] (const auto& left, const auto& right) {
                return left.first < right.first;
            });
        int previous_source = -1;
        for (const auto [source, local_edge] : ordered_edges) {
            if (source < 0 || source >= num_feature_nodes)
                throw std::out_of_range(
                    "Dual-layer tile-source schedule has an invalid source.");
            if (segment_source_ids.empty() || source != previous_source) {
                segment_source_ids.push_back(source);
                segment_edge_offsets.push_back(
                    static_cast<int>(source_edges.size()));
                previous_source = source;
            }
            source_edges.push_back(local_edge);
        }
        tile_segment_offsets.push_back(
            static_cast<int>(segment_source_ids.size()));
    }
    if (global_edge != neigh_indices.size()
        || source_edges.size() != neigh_indices.size())
        throw std::runtime_error(
            "Dual-layer tile-source schedule does not cover every edge exactly once.");
    segment_edge_offsets.push_back(static_cast<int>(source_edges.size()));

    const auto make_int_view = [&] (
        const std::string& label, const std::vector<int>& values) {
        auto result = Kokkos::View<int*>(
            Kokkos::view_alloc(label, Kokkos::WithoutInitializing),
            values.size());
        if (!values.empty()) {
            auto host = Kokkos::create_mirror_view(result);
            std::copy(values.begin(), values.end(), host.data());
            Kokkos::deep_copy(factorized_execution_space, result, host);
        }
        return result;
    };
    dual_layer_tile_segment_offsets = make_int_view(
        "Dual-layer tile segment offsets", tile_segment_offsets);
    dual_layer_tile_segment_offsets_host = tile_segment_offsets;
    dual_layer_segment_source_ids = make_int_view(
        "Dual-layer segment source IDs", segment_source_ids);
    dual_layer_segment_edge_offsets = make_int_view(
        "Dual-layer segment edge offsets", segment_edge_offsets);
    dual_layer_source_edges = make_int_view(
        "Dual-layer source edges", source_edges);
    dual_layer_source_segments = static_cast<int>(segment_source_ids.size());
    dual_layer_source_schedule_bytes = sizeof(int)*(
        dual_layer_tile_segment_offsets.size()
        +dual_layer_segment_source_ids.size()
        +dual_layer_segment_edge_offsets.size()
        +dual_layer_source_edges.size());
    factorized_schedule_bytes += dual_layer_source_schedule_bytes;
    dual_layer_tiled_estimate = estimate_dual_layer_tiled_graph_bytes(
        num_receivers, num_feature_nodes, neigh_indices.size(), capacity,
        static_cast<std::size_t>(dual_layer_workspace_active_edge_capacity),
        segment_source_ids.size());
    low_memory_selected_estimate = dual_layer_tiled_estimate;
    execution_planned_bytes = dual_layer_tiled_estimate;
    refresh_execution_plan_report();
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_dual_layer_tile_source_schedule_device(
    const int num_receivers,
    const int num_feature_nodes,
    const int num_edges)
{
    if (!dual_layer_tiled_plan_active)
        return;
    if (num_receivers < 0 || num_feature_nodes < num_receivers
        || num_edges < 0
        || execution_prepared_num_neigh.extent_int(0) != num_receivers
        || execution_prepared_neigh_indices.extent_int(0) != num_edges)
        throw std::invalid_argument(
            "Dual-layer device tile-source schedule requires a valid distributed graph.");
    const int capacity = dual_layer_workspace_active_capacity;
    if (num_receivers > 0 && capacity <= 0)
        throw std::logic_error(
            "Dual-layer device tile-source schedule has no receiver capacity.");
    const int num_tiles = num_receivers == 0 ? 0
        : num_receivers/capacity+(num_receivers%capacity != 0);

    if (execution_receiver_offsets_host.size()
            != static_cast<std::size_t>(num_receivers))
        throw std::logic_error(
            "Dual-layer device tile-source schedule has no receiver offsets.");
    const int scratch_capacity = dual_layer_workspace_active_edge_capacity;
    if (scratch_capacity < 0 || scratch_capacity > num_edges)
        throw std::logic_error(
            "Dual-layer device tile-source scratch capacity is invalid.");
    auto entries_storage = Kokkos::View<DualLayerSourceEdge*>(
        Kokkos::view_alloc(
            "Dual-layer device tile-source sort entries",
            Kokkos::WithoutInitializing),
        static_cast<std::size_t>(scratch_capacity));
    dual_layer_source_edges = Kokkos::View<int*>(
        Kokkos::view_alloc(
            "Dual-layer source edges", Kokkos::WithoutInitializing),
        static_cast<std::size_t>(num_edges));

    const auto edge_sources = execution_prepared_neigh_indices;
    const auto source_edges = dual_layer_source_edges;
    auto tile_segment_offsets = std::vector<int>(
        static_cast<std::size_t>(num_tiles)+1, 0);
    for (int tile=0; tile<num_tiles; ++tile) {
        const int receiver_begin = tile*capacity;
        const int receiver_end = receiver_begin
            +std::min(capacity, num_receivers-receiver_begin);
        const int tile_edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int tile_edge_end = receiver_end == num_receivers
            ? num_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        const int tile_edges = tile_edge_end-tile_edge_begin;
        if (tile_edges < 0 || tile_edges > scratch_capacity)
            throw std::logic_error(
                "Dual-layer device tile exceeds its schedule scratch capacity.");
        if (tile_edges == 0) {
            tile_segment_offsets[static_cast<std::size_t>(tile)+1] =
                tile_segment_offsets[static_cast<std::size_t>(tile)];
            continue;
        }

        auto entries = Kokkos::subview(
            entries_storage,
            Kokkos::make_pair(
                std::size_t(0), static_cast<std::size_t>(tile_edges)));
        Kokkos::parallel_for(
            "MACEKokkos::fill_dual_layer_tile_source_sort_entries",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, tile_edges),
            KOKKOS_LAMBDA (const int local_edge) {
                entries(local_edge) = {
                    edge_sources(tile_edge_begin+local_edge), local_edge};
            });
        int invalid_sources = 0;
        Kokkos::parallel_reduce(
            "MACEKokkos::validate_dual_layer_tile_source_entries",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, tile_edges),
            KOKKOS_LAMBDA (const int local_edge, int& invalid) {
                invalid += entries(local_edge).source < 0
                    || entries(local_edge).source >= num_feature_nodes;
            },
            invalid_sources);
        if (invalid_sources != 0)
            throw std::out_of_range(
                "Dual-layer device tile-source schedule has an invalid source.");

        Kokkos::sort(
            factorized_execution_space, entries, DualLayerSourceEdgeLess{});
        Kokkos::parallel_for(
            "MACEKokkos::store_dual_layer_tile_source_edges",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, tile_edges),
            KOKKOS_LAMBDA (const int ordered_edge) {
                source_edges(tile_edge_begin+ordered_edge) =
                    entries(ordered_edge).local_edge;
            });
        int tile_segments = 0;
        Kokkos::parallel_reduce(
            "MACEKokkos::count_dual_layer_tile_source_segments",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, tile_edges),
            KOKKOS_LAMBDA (const int ordered_edge, int& count) {
                count += ordered_edge == 0
                    || entries(ordered_edge).source
                        != entries(ordered_edge-1).source;
            },
            tile_segments);
        const int previous_segments = tile_segment_offsets[
            static_cast<std::size_t>(tile)];
        if (tile_segments < 0
            || previous_segments > std::numeric_limits<int>::max()-tile_segments)
            throw std::overflow_error(
                "Dual-layer tile-source segment count exceeds 32-bit indexing.");
        tile_segment_offsets[static_cast<std::size_t>(tile)+1] =
            previous_segments+tile_segments;
    }

    const int source_segments = tile_segment_offsets.back();
    dual_layer_segment_source_ids = {};
    dual_layer_segment_edge_offsets = {};
    dual_layer_tile_segment_offsets = Kokkos::View<int*>(
        Kokkos::view_alloc(
            "Dual-layer tile segment offsets", Kokkos::WithoutInitializing),
        static_cast<std::size_t>(num_tiles)+1);
    dual_layer_segment_source_ids = Kokkos::View<int*>(
        Kokkos::view_alloc(
            "Dual-layer segment source IDs", Kokkos::WithoutInitializing),
        static_cast<std::size_t>(source_segments));
    dual_layer_segment_edge_offsets = Kokkos::View<int*>(
        Kokkos::view_alloc(
            "Dual-layer segment edge offsets", Kokkos::WithoutInitializing),
        static_cast<std::size_t>(source_segments)+1);
    const auto segment_sources = dual_layer_segment_source_ids;
    const auto segment_offsets = dual_layer_segment_edge_offsets;
    for (int tile=0; tile<num_tiles; ++tile) {
        const int receiver_begin = tile*capacity;
        const int receiver_end = receiver_begin
            +std::min(capacity, num_receivers-receiver_begin);
        const int tile_edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int tile_edge_end = receiver_end == num_receivers
            ? num_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        const int tile_edges = tile_edge_end-tile_edge_begin;
        const int segment_base = tile_segment_offsets[
            static_cast<std::size_t>(tile)];
        if (tile_edges == 0)
            continue;
        Kokkos::parallel_scan(
            "MACEKokkos::fill_dual_layer_tile_source_segments",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, tile_edges),
            KOKKOS_LAMBDA (
                const int ordered_edge, int& update, const bool final) {
                const int local_edge = source_edges(
                    tile_edge_begin+ordered_edge);
                const int source = edge_sources(tile_edge_begin+local_edge);
                const bool segment_start = ordered_edge == 0
                    || source != edge_sources(
                        tile_edge_begin+source_edges(
                            tile_edge_begin+ordered_edge-1));
                if (final && segment_start) {
                    segment_sources(segment_base+update) = source;
                    segment_offsets(segment_base+update) =
                        tile_edge_begin+ordered_edge;
                }
                update += segment_start;
            });
    }
    Kokkos::deep_copy(
        factorized_execution_space,
        Kokkos::subview(segment_offsets, source_segments), num_edges);

    const auto tile_offsets_host = Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            tile_segment_offsets.data(), tile_segment_offsets.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        dual_layer_tile_segment_offsets, tile_offsets_host);
    factorized_execution_space.fence(
        "Prepare bounded dual-layer tile-source schedule");
    dual_layer_tile_segment_offsets_host = std::move(tile_segment_offsets);

    dual_layer_source_segments = source_segments;
    dual_layer_source_schedule_bytes = sizeof(int)*(
        dual_layer_tile_segment_offsets.size()
        +dual_layer_segment_source_ids.size()
        +dual_layer_segment_edge_offsets.size()
        +dual_layer_source_edges.size());
    // Backend sort implementations may allocate additional temporary storage.
    dual_layer_source_schedule_preparation_explicit_scratch_bytes =
        sizeof(DualLayerSourceEdge)*entries_storage.size();
    factorized_schedule_bytes += dual_layer_source_schedule_bytes;
    dual_layer_tiled_estimate = estimate_dual_layer_tiled_graph_bytes(
        num_receivers, num_feature_nodes, static_cast<std::size_t>(num_edges),
        capacity,
        static_cast<std::size_t>(dual_layer_workspace_active_edge_capacity),
        static_cast<std::size_t>(source_segments));
    low_memory_selected_estimate = dual_layer_tiled_estimate;
    execution_planned_bytes = dual_layer_tiled_estimate;
    refresh_execution_plan_report();
}

template <typename Precision>
bool MACEKokkos<Precision>::prepare_factorized_schedule_host(
    const int num_nodes,
    const std::vector<int>& schedule_num_neigh,
    const std::vector<int>& schedule_neigh_indices)
{
    return prepare_factorized_schedule_host(
        num_nodes, num_nodes, schedule_num_neigh, schedule_neigh_indices);
}

template <typename Precision>
bool MACEKokkos<Precision>::prepare_factorized_schedule_host(
    const int num_receivers,
    const int num_feature_nodes,
    const std::vector<int>& schedule_num_neigh,
    const std::vector<int>& schedule_neigh_indices)
{
    if (num_receivers < 0 || num_feature_nodes < num_receivers
        || schedule_num_neigh.size() != static_cast<std::size_t>(num_receivers))
        throw std::invalid_argument("Execution R1 graph extents are inconsistent.");
    validate_graph_cardinality(
        static_cast<std::size_t>(num_receivers),
        static_cast<std::size_t>(num_feature_nodes),
        schedule_neigh_indices.size());
    const int num_edges = static_cast<int>(schedule_neigh_indices.size());
    long long counted_edges = 0;
    for (int receiver=0; receiver<num_receivers; ++receiver) {
        if (schedule_num_neigh[receiver] < 0)
            throw std::invalid_argument("Execution R1 graph has a negative receiver degree.");
        counted_edges += schedule_num_neigh[receiver];
    }
    if (counted_edges != num_edges)
        throw std::invalid_argument(
            "Execution R1 receiver degrees do not sum to the edge count.");
    for (int edge=0; edge<num_edges; ++edge) {
        const int source = schedule_neigh_indices[edge];
        if (source < 0 || source >= num_feature_nodes)
            throw std::out_of_range("Execution R1 source index is out of range.");
    }

    if (!factorized_schedule_dirty
        && num_receivers == execution_schedule_num_nodes
        && num_feature_nodes == execution_schedule_num_feature_nodes
        && schedule_num_neigh == execution_schedule_num_neigh_host
        && schedule_neigh_indices == execution_schedule_neigh_indices_host)
        return false;

    if (A0_scaled && r0_supports_low_memory()
        && !single_layer_tiled_plan_active && !dual_layer_tiled_plan_active
        && !(direct_foundation_pipeline_enabled
            && foundation_pipeline_ready())
        && standard_r0_density_state.extent(0)
            != static_cast<std::size_t>(num_receivers))
        Kokkos::realloc(standard_r0_density_state, num_receivers);

    const int selected_chunk_size = select_factorized_chunk_size(
        num_receivers, num_feature_nodes, num_edges, schedule_num_neigh);
    const bool direct_inference = factorized_direct_profile_requested()
        || (single_layer_readout
            && uses_direct_execution(streamed_edges));
    constexpr bool host_execution = std::is_same_v<
        typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>;
    const bool host_single_layer = single_layer_readout && host_execution;
    if (direct_inference || host_single_layer)
        factorized_chunk_size = selected_chunk_size;
    else
        resize_factorized_tile_workspace(selected_chunk_size, num_feature_nodes);
    const int num_chunks = num_receivers/factorized_chunk_size
        +(num_receivers%factorized_chunk_size != 0);
    const int source_stride = num_feature_nodes+1;
    auto source_chunk_offsets = std::vector<int>();
    if (!direct_inference) {
        const std::size_t source_schedule_entries =
            static_cast<std::size_t>(num_chunks)
            *static_cast<std::size_t>(source_stride);
        if (source_schedule_entries
                >static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error(
                "Execution factorized source schedule exceeds 32-bit indexing.");
        source_chunk_offsets.assign(source_schedule_entries, 0);
    }
    auto first_neigh = std::vector<int>(num_receivers);
    auto chunk_edge_offsets = std::vector<int>(num_chunks+1, 0);
    const bool fixed_workspace_tiled = single_layer_tiled_plan_active
        || dual_layer_tiled_plan_active;
    const bool staged_tiled = foundation_pipeline_tiled_plan_active;
    auto edge_receivers = fixed_workspace_tiled
        ? std::vector<int>() : std::vector<int>(num_edges);
    int edge = 0;
    for (int receiver=0; receiver<num_receivers; ++receiver) {
        if (receiver%factorized_chunk_size == 0)
            chunk_edge_offsets[receiver/factorized_chunk_size] = edge;
        first_neigh[receiver] = edge;
        const int chunk = receiver/factorized_chunk_size;
        const std::size_t base = static_cast<std::size_t>(chunk)
            *static_cast<std::size_t>(source_stride);
        for (int offset=0; offset<schedule_num_neigh[receiver]; ++offset, ++edge) {
            const int source = schedule_neigh_indices[edge];
            if (!direct_inference)
                source_chunk_offsets[base+source+1] += 1;
            if (!fixed_workspace_tiled)
                edge_receivers[edge] = receiver;
        }
    }
    chunk_edge_offsets[num_chunks] = edge;

    auto source_edges = std::vector<int>();
    if (!direct_inference) {
        int scheduled_edges = 0;
        for (int chunk=0; chunk<num_chunks; ++chunk) {
            const std::size_t base = static_cast<std::size_t>(chunk)
                *static_cast<std::size_t>(source_stride);
            source_chunk_offsets[base] = scheduled_edges;
            for (int source=0; source<num_feature_nodes; ++source)
                source_chunk_offsets[base+source+1] +=
                    source_chunk_offsets[base+source];
            scheduled_edges = source_chunk_offsets[base+num_feature_nodes];
        }
        if (scheduled_edges != num_edges)
            throw std::runtime_error("Execution R1 source schedule is incomplete.");

        auto source_cursor = source_chunk_offsets;
        source_edges.resize(num_edges);
        for (int original_edge=0; original_edge<num_edges; ++original_edge) {
            const int receiver = edge_receivers[original_edge];
            const int source = schedule_neigh_indices[original_edge];
            const std::size_t base =
                static_cast<std::size_t>(receiver/factorized_chunk_size)
                *static_cast<std::size_t>(source_stride);
            source_edges[source_cursor[base+source]++] = original_edge;
        }
    }

    auto direct_source_offsets = std::vector<int>();
    auto direct_source_edges = std::vector<int>();
    if (!single_layer_readout && !dual_layer_tiled_plan_active && !staged_tiled) {
        direct_source_offsets.assign(num_feature_nodes+1, 0);
        for (const int source : schedule_neigh_indices)
            direct_source_offsets[source+1] += 1;
        for (int source=0; source<num_feature_nodes; ++source)
            direct_source_offsets[source+1] += direct_source_offsets[source];
        auto direct_source_cursor = direct_source_offsets;
        direct_source_edges.resize(num_edges);
        for (int original_edge=0; original_edge<num_edges; ++original_edge) {
            const int source = schedule_neigh_indices[original_edge];
            direct_source_edges[direct_source_cursor[source]++] = original_edge;
        }
    }

    reserve_factorized_graph_device_capacity(
        num_receivers, num_feature_nodes, num_edges,
        source_chunk_offsets.size(), source_edges.size());
    copy_int_prefix(
        factorized_execution_space, execution_source_chunk_offsets_storage,
        execution_source_chunk_offsets, source_chunk_offsets);
    copy_int_prefix(
        factorized_execution_space, execution_source_edges_storage,
        execution_source_edges, source_edges);
    copy_int_prefix(
        factorized_execution_space, execution_direct_source_offsets_storage,
        execution_direct_source_offsets, direct_source_offsets);
    copy_int_prefix(
        factorized_execution_space, execution_direct_source_edges_storage,
        execution_direct_source_edges, direct_source_edges);
    if (!fixed_workspace_tiled)
        copy_int_prefix(
            factorized_execution_space, execution_edge_receivers_storage,
            execution_edge_receivers, edge_receivers);
    if (fixed_workspace_tiled)
        streamed_first_neigh = {};
    else
        copy_int_prefix(
            factorized_execution_space, streamed_first_neigh_storage,
            streamed_first_neigh, first_neigh);
    execution_schedule_num_neigh_host = schedule_num_neigh;
    execution_schedule_neigh_indices_host = schedule_neigh_indices;
    execution_receiver_offsets_host = std::move(first_neigh);
    execution_chunk_edge_offsets_host = std::move(chunk_edge_offsets);
    execution_schedule_num_nodes = num_receivers;
    execution_schedule_num_feature_nodes = num_feature_nodes;
    execution_schedule_num_chunks = num_chunks;
    int maximum_chunk_edges = 0;
    for (int chunk=0; chunk<num_chunks; ++chunk)
        maximum_chunk_edges = std::max(
            maximum_chunk_edges,
            execution_chunk_edge_offsets_host[chunk+1]
                -execution_chunk_edge_offsets_host[chunk]);
    if (!direct_inference) {
        if (execution_radial_values.extent(0)
                != static_cast<std::size_t>(maximum_chunk_edges)
            || execution_radial_values.extent(1)
                != static_cast<std::size_t>(factorized_embedding_width))
            Kokkos::realloc(
                execution_radial_values,
                maximum_chunk_edges, factorized_embedding_width);
        if (execution_radial_derivatives.extent(0)
                != static_cast<std::size_t>(maximum_chunk_edges)
            || execution_radial_derivatives.extent(1)
                != static_cast<std::size_t>(factorized_embedding_width))
            Kokkos::realloc(
                execution_radial_derivatives,
                maximum_chunk_edges,
                factorized_embedding_width);
    }
    factorized_coupling_capacity_bytes = sizeof(Precision)
        *static_cast<std::size_t>(maximum_chunk_edges)
        *static_cast<std::size_t>(factorized_max_coupling_columns);
    factorized_schedule_build_count += 1;
    update_factorized_schedule_accounting();
    update_factorized_workspace_accounting();
    plan_factorized_reverse_cache();
    if (use_factorized_direct_inference() || host_single_layer)
        release_factorized_stateful_workspace();
    factorized_schedule_dirty = false;
    return true;
}

template <typename Precision>
void MACEKokkos<Precision>::update_factorized_schedule_accounting()
{
    factorized_schedule_bytes = sizeof(int)*(
        execution_source_chunk_offsets.size()+execution_source_edges.size()
        +execution_direct_source_offsets.size()+execution_direct_source_edges.size()
        +execution_edge_receivers.size()+streamed_first_neigh.size()
        +execution_prepared_edge_types.size()
        +execution_prepared_r1_pair_types.size()
        +execution_prepared_r1_active.size()
        +execution_prepared_r1_spline_intervals.size()
        +execution_prepared_r0_edge_types.size()
        +execution_prepared_neighbor_offsets.size()
        +execution_prepared_neighbor_edges.size())
        +sizeof(Precision)*execution_prepared_r1_local_coordinates.size()
        +dual_layer_source_schedule_bytes;
}

template <typename Precision>
bool MACEKokkos<Precision>::reserve_factorized_graph_device_capacity(
    const int num_receivers,
    const int num_feature_nodes,
    const int num_edges,
    const std::size_t source_chunk_offset_count,
    const std::size_t source_edge_count)
{
    if (num_receivers < 0 || num_feature_nodes < num_receivers || num_edges < 0)
        throw std::invalid_argument(
            "Factorized graph capacity requires valid active cardinalities.");
    const std::size_t receiver_capacity = static_cast<std::size_t>(std::max(
        num_receivers, execution_planned_receivers));
    const std::size_t feature_capacity = static_cast<std::size_t>(std::max(
        num_feature_nodes, execution_planned_feature_nodes));
    const std::size_t edge_capacity = static_cast<std::size_t>(std::max(
        num_edges, execution_planned_edges));
    // The staged tiled walk reads no direct source schedule, edge types or
    // segmented edges, so their storage is zero and a bundle that holds it
    // is replaced.
    const bool staged_tiled = foundation_pipeline_tiled_plan_active;
    const std::size_t direct_offset_capacity =
        (single_layer_readout || dual_layer_tiled_plan_active || staged_tiled)
        ? 0 : feature_capacity+1;
    const std::size_t direct_edge_capacity =
        (single_layer_readout || dual_layer_tiled_plan_active || staged_tiled)
        ? 0 : edge_capacity;
    // The chunked R1 source schedule is the only bundle entry sized in chunks
    // and feature nodes rather than in receivers or edges, so it has to follow
    // the planned capacity as well; sizing it from the active counts replaces
    // the whole bundle on node growth inside the admitted high-water. A caller
    // without a chunked schedule (the direct profile, and the native periodic
    // graph reservation) passes zero and keeps zero-sized source arrays.
    const bool chunked_source_schedule = source_chunk_offset_count > 0;
    const std::size_t chunk_stride = static_cast<std::size_t>(
        std::max(1, factorized_chunk_size));
    const std::size_t planned_source_offset_capacity = chunked_source_schedule
        ? ((receiver_capacity+chunk_stride-1)/chunk_stride)*(feature_capacity+1)
        : 0;
    const std::size_t source_offset_capacity = std::max(
        source_chunk_offset_count, planned_source_offset_capacity);
    const std::size_t source_schedule_edge_capacity = chunked_source_schedule
        ? std::max(source_edge_count, edge_capacity) : source_edge_count;
    const bool fixed_workspace_tiled = single_layer_tiled_plan_active
        || dual_layer_tiled_plan_active;
#ifdef KOKKOS_ENABLE_CUDA
    const bool prepared_r1_admitted = direct_foundation_enabled
        && std::is_same_v<Precision,float>
        && num_receivers == num_feature_nodes
        && num_channels == 128
        && l_max == 3
        && L_max == 1
        && !single_layer_readout
        && !fixed_workspace_tiled
        && !staged_tiled
        && !use_receiver_local_phi1()
        && !use_channel_tiled_phi1()
        && edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
#else
    const bool prepared_r1_admitted = false;
#endif
    const std::size_t prepared_r1_edge_capacity = prepared_r1_admitted
        ? edge_capacity : 0;
    const std::size_t receiver_offset_capacity = fixed_workspace_tiled
        ? 0 : receiver_capacity;
    const std::size_t edge_receiver_capacity = fixed_workspace_tiled
        ? 0 : edge_capacity;
    const std::size_t neighbor_type_capacity = fixed_workspace_tiled
        ? 0 : edge_capacity;
    const std::size_t segmented_edge_capacity =
        (fixed_workspace_tiled || staged_tiled) ? 0 : edge_capacity;
    const std::size_t neighbor_offset_capacity =
        (fixed_workspace_tiled || staged_tiled)
        ? 0 : receiver_capacity*(static_cast<std::size_t>(num_active_types)+1);

    const bool fits =
        execution_prepared_receiver_feature_indices_storage.extent(0)
            >= receiver_capacity
        && execution_prepared_node_types_storage.extent(0) >= receiver_capacity
        && execution_prepared_feature_types_storage.extent(0) >= feature_capacity
        && execution_prepared_num_neigh_storage.extent(0) >= receiver_capacity
        && execution_prepared_neigh_indices_storage.extent(0) >= edge_capacity
        && (neighbor_type_capacity == 0
            ? execution_prepared_neigh_types_storage.extent(0) == 0
            : execution_prepared_neigh_types_storage.extent(0)
                >= neighbor_type_capacity)
        && (segmented_edge_capacity == 0
            ? execution_prepared_edge_types_storage.extent(0) == 0
            : execution_prepared_edge_types_storage.extent(0)
                >= segmented_edge_capacity)
        && (prepared_r1_edge_capacity == 0
            ? execution_prepared_r1_pair_types_storage.extent(0) == 0
            : execution_prepared_r1_pair_types_storage.extent(0)
                >= prepared_r1_edge_capacity)
        && (prepared_r1_edge_capacity == 0
            ? execution_prepared_r1_active_storage.extent(0) == 0
            : execution_prepared_r1_active_storage.extent(0)
                >= prepared_r1_edge_capacity)
        && (prepared_r1_edge_capacity == 0
            ? execution_prepared_r1_spline_intervals_storage.extent(0) == 0
            : execution_prepared_r1_spline_intervals_storage.extent(0)
                >= prepared_r1_edge_capacity)
        && (prepared_r1_edge_capacity == 0
            ? execution_prepared_r1_local_coordinates_storage.extent(0) == 0
            : execution_prepared_r1_local_coordinates_storage.extent(0)
                >= prepared_r1_edge_capacity)
        && (segmented_edge_capacity == 0
            ? execution_prepared_r0_edge_types_storage.extent(0) == 0
            : execution_prepared_r0_edge_types_storage.extent(0)
                >= segmented_edge_capacity)
        && (neighbor_offset_capacity == 0
            ? execution_prepared_neighbor_offsets_storage.extent(0) == 0
            : execution_prepared_neighbor_offsets_storage.extent(0)
                >= neighbor_offset_capacity)
        && (segmented_edge_capacity == 0
            ? execution_prepared_neighbor_edges_storage.extent(0) == 0
            : execution_prepared_neighbor_edges_storage.extent(0)
                >= segmented_edge_capacity)
        && streamed_first_neigh_storage.extent(0) >= receiver_offset_capacity
        && execution_source_chunk_offsets_storage.extent(0)
            >= source_offset_capacity
        && execution_source_edges_storage.extent(0)
            >= source_schedule_edge_capacity
        && execution_direct_source_offsets_storage.extent(0)
            >= direct_offset_capacity
        && execution_direct_source_edges_storage.extent(0)
            >= direct_edge_capacity
        && (edge_receiver_capacity == 0
            ? execution_edge_receivers_storage.extent(0) == 0
            : execution_edge_receivers_storage.extent(0)
                >= edge_receiver_capacity);
    if (fits)
        return false;

    factorized_execution_space.fence(
        "Replace factorized graph device capacity bundle");
    // The bundle is gone, so the whole-module tables it served are gone too;
    // the preparation that follows publishes the new layout's flag.
    factorized_prepared_graph_staged_tiled = false;
    execution_source_chunk_offsets = {};
    execution_source_edges = {};
    execution_direct_source_offsets = {};
    execution_direct_source_edges = {};
    execution_edge_receivers = {};
    execution_prepared_receiver_feature_indices = {};
    execution_prepared_node_types = {};
    execution_prepared_feature_types = {};
    execution_prepared_num_neigh = {};
    execution_prepared_neigh_indices = {};
    execution_prepared_neigh_types = {};
    execution_prepared_edge_types = {};
    execution_prepared_r1_pair_types = {};
    execution_prepared_r1_active = {};
    execution_prepared_r1_spline_intervals = {};
    execution_prepared_r1_local_coordinates = {};
    execution_prepared_r0_edge_types = {};
    execution_prepared_neighbor_offsets = {};
    execution_prepared_neighbor_edges = {};
    streamed_first_neigh = {};
    execution_source_chunk_offsets_storage = {};
    execution_source_edges_storage = {};
    execution_direct_source_offsets_storage = {};
    execution_direct_source_edges_storage = {};
    execution_edge_receivers_storage = {};
    execution_prepared_receiver_feature_indices_storage = {};
    execution_prepared_node_types_storage = {};
    execution_prepared_feature_types_storage = {};
    execution_prepared_num_neigh_storage = {};
    execution_prepared_neigh_indices_storage = {};
    execution_prepared_neigh_types_storage = {};
    execution_prepared_edge_types_storage = {};
    execution_prepared_r1_pair_types_storage = {};
    execution_prepared_r1_active_storage = {};
    execution_prepared_r1_spline_intervals_storage = {};
    execution_prepared_r1_local_coordinates_storage = {};
    execution_prepared_r0_edge_types_storage = {};
    execution_prepared_neighbor_offsets_storage = {};
    execution_prepared_neighbor_edges_storage = {};
    streamed_first_neigh_storage = {};

    const auto allocate = [] (const char* label, const std::size_t count) {
        return count == 0 ? Kokkos::View<int*>() : Kokkos::View<int*>(
            Kokkos::view_alloc(
                std::string(label), Kokkos::WithoutInitializing), count);
    };
    execution_source_chunk_offsets_storage = allocate(
        "Execution R1 source chunk offsets capacity", source_offset_capacity);
    execution_source_edges_storage = allocate(
        "Execution R1 source edges capacity", source_schedule_edge_capacity);
    execution_direct_source_offsets_storage = allocate(
        "Execution direct R1 source offsets capacity", direct_offset_capacity);
    execution_direct_source_edges_storage = allocate(
        "Execution direct R1 source edges capacity", direct_edge_capacity);
    execution_edge_receivers_storage = allocate(
        "Execution R1 edge receivers capacity", edge_receiver_capacity);
    execution_prepared_receiver_feature_indices_storage = allocate(
        "Execution R1 receiver feature indices capacity", receiver_capacity);
    execution_prepared_node_types_storage = allocate(
        "Execution R1 prepared node types capacity", receiver_capacity);
    execution_prepared_feature_types_storage = allocate(
        "Execution R1 prepared feature types capacity", feature_capacity);
    execution_prepared_num_neigh_storage = allocate(
        "Execution R1 prepared receiver degrees capacity", receiver_capacity);
    execution_prepared_neigh_indices_storage = allocate(
        "Execution R1 prepared source indices capacity", edge_capacity);
    execution_prepared_neigh_types_storage = allocate(
        "Execution R1 prepared neighbor types capacity", neighbor_type_capacity);
    execution_prepared_edge_types_storage = allocate(
        "Execution R1 prepared edge types capacity", segmented_edge_capacity);
    execution_prepared_r1_pair_types_storage = allocate(
        "Execution R1 prepared symmetric pair types capacity",
        prepared_r1_edge_capacity);
    execution_prepared_r1_active_storage = allocate(
        "Execution R1 prepared active-edge state capacity",
        prepared_r1_edge_capacity);
    execution_prepared_r1_spline_intervals_storage = allocate(
        "Execution R1 prepared spline interval capacity",
        prepared_r1_edge_capacity);
    execution_prepared_r1_local_coordinates_storage = prepared_r1_edge_capacity == 0
        ? Kokkos::View<Precision*>() : Kokkos::View<Precision*>(Kokkos::view_alloc(
            "Execution R1 prepared spline coordinate capacity",
            Kokkos::WithoutInitializing), prepared_r1_edge_capacity);
    execution_prepared_r0_edge_types_storage = allocate(
        "Execution R0 prepared edge types capacity", segmented_edge_capacity);
    execution_prepared_neighbor_offsets_storage = allocate(
        "Execution R0 neighbor segment offsets capacity", neighbor_offset_capacity);
    execution_prepared_neighbor_edges_storage = allocate(
        "Execution R0 neighbor segment edges capacity", segmented_edge_capacity);
    streamed_first_neigh_storage = allocate(
        "Execution R1 receiver offsets capacity", receiver_offset_capacity);
    factorized_graph_device_capacity_bytes = sizeof(int)*(
        execution_source_chunk_offsets_storage.size()
        +execution_source_edges_storage.size()
        +execution_direct_source_offsets_storage.size()
        +execution_direct_source_edges_storage.size()
        +execution_edge_receivers_storage.size()
        +execution_prepared_receiver_feature_indices_storage.size()
        +execution_prepared_node_types_storage.size()
        +execution_prepared_feature_types_storage.size()
        +execution_prepared_num_neigh_storage.size()
        +execution_prepared_neigh_indices_storage.size()
        +execution_prepared_neigh_types_storage.size()
        +execution_prepared_edge_types_storage.size()
        +execution_prepared_r1_pair_types_storage.size()
        +execution_prepared_r1_active_storage.size()
        +execution_prepared_r1_spline_intervals_storage.size()
        +execution_prepared_r0_edge_types_storage.size()
        +execution_prepared_neighbor_offsets_storage.size()
        +execution_prepared_neighbor_edges_storage.size()
        +streamed_first_neigh_storage.size())
        +sizeof(Precision)*execution_prepared_r1_local_coordinates_storage.size();
    factorized_graph_device_replacement_count += 1;
    return true;
}

template <typename Precision>
nlohmann::json MACEKokkos<Precision>::radial_table_cache_report() const
{
    return {{"pair", compact_radial_model->cache_report()},
        {"set", radial_table_set_cache.report()}};
}

template <typename Precision>
void MACEKokkos<Precision>::set_radial_table_cache_limits(
    std::size_t max_pair_bytes, std::size_t max_pair_entries,
    std::size_t max_set_bytes, std::size_t max_set_entries)
{
    Kokkos::fence();
    compact_radial_model->set_cache_limits(max_pair_bytes, max_pair_entries);
    radial_table_set_cache.set_limits(max_set_bytes, max_set_entries);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_active_types(std::vector<int> node_types)
{
    std::sort(node_types.begin(), node_types.end());
    node_types.erase(std::unique(node_types.begin(), node_types.end()), node_types.end());
    if (node_types.empty())
        throw std::invalid_argument("MACEKokkos compact radial cache requires at least one active type.");
    for (const int type : node_types)
        if (type < 0 || type >= atomic_numbers_host.size())
            throw std::out_of_range("MACEKokkos active type index is out of range.");
    if (node_types == active_types
        && (!uses_prepared_execution(streamed_edges) || factorized_ready))
        return;

    Kokkos::fence();
    const int active_count = node_types.size();
    const int pair_count = active_count*(active_count+1)/2;
    const bool prepare_factorized_tables = !direct_foundation_pipeline_enabled
        && uses_prepared_execution(streamed_edges) && !single_layer_readout;
    const double h0 = compact_radial_model->spline_h("R0");
    const double h1 = compact_radial_model->spline_h("R1");
    const double x0 = compact_radial_model->spline_min();
    std::vector<std::vector<std::vector<double>>> R1_values, R1_derivatives;

    const RadialTableSetKey cache_key{RadialTableSetKind::active, node_types};
    auto cached = radial_table_set_cache.find(cache_key);
    if (!cached) {
        std::vector<std::shared_ptr<const CompactRadialPairTables>> pair_tables;
        pair_tables.reserve(pair_count);
        for (int active_i=0; active_i<active_count; ++active_i)
            for (int active_j=active_i; active_j<active_count; ++active_j)
                pair_tables.push_back(compact_radial_model->cached_projected_pair(
                    node_types[active_i], node_types[active_j]));

        const int r0_spline_nodes = compact_radial_model->num_spline_points("R0");
        const int R0_functions = (l_max+1)*num_channels;
        auto new_R0_coefficients = Kokkos::View<Precision****,Kokkos::LayoutRight>(
            "R0 compact coefficients", active_count*active_count,
            r0_spline_nodes-1, 4, R0_functions);
        auto h_R0_coefficients = Kokkos::create_mirror_view(new_R0_coefficients);
        // Each interval contributes four rows to the same channel projection.
        // Bound the host scratch independently of the number of spline nodes.
        constexpr int interval_tile = 64;
        const std::size_t channels = num_channels;
        std::vector<Precision> weighted(4*interval_tile*channels);
        std::vector<Precision> projection(channels*channels);
        for (int active_i=0; active_i<active_count; ++active_i) {
            for (int active_j=0; active_j<active_count; ++active_j) {
                const int ordered_pair = active_i*active_count+active_j;
                const int unordered_pair = (active_i <= active_j)
                    ? active_i*(2*active_count-active_i-1)/2+active_j
                    : active_j*(2*active_count-active_j-1)/2+active_i;
                const int global_i = node_types[active_i];
                const int global_j = node_types[active_j];
                const auto& values = pair_tables[unordered_pair]->R0.values;
                const auto& derivatives = pair_tables[unordered_pair]->R0.derivatives;
                if (values.size() != R0_functions || derivatives.size() != R0_functions)
                    throw std::runtime_error("Compact radial R0 output has an invalid size.");
                for (int l=0; l<=l_max; ++l) {
                    const auto& weights = A0_weights_host[global_i][l];
                    std::copy_n(weights.begin(), projection.size(), projection.begin());
                    const std::size_t offset = l*channels;
                    for (int first=0; first<r0_spline_nodes-1;) {
                        const int count = std::min(interval_tile, r0_spline_nodes-1-first);
                        for (int row=0; row<count; ++row) {
                            const int node = first+row;
                            auto* cubic = weighted.data()+4*channels*row;
                            for (std::size_t channel=0; channel<channels; ++channel) {
                                const auto& v = values[offset+channel];
                                const auto& d = derivatives[offset+channel];
                                const Precision scale = static_cast<Precision>(
                                    H0_weights_host[global_j*channels+channel]);
                                // Round each cubic coefficient before scaling, as in
                                // the stored Precision table consumed by the model.
                                cubic[channel] = static_cast<Precision>(v[node])*scale;
                                cubic[channels+channel] = static_cast<Precision>(d[node])*scale;
                                cubic[2*channels+channel] = static_cast<Precision>(
                                    (-3*v[node]-2*h0*d[node]+3*v[node+1]-h0*d[node+1])
                                    /(h0*h0))*scale;
                                cubic[3*channels+channel] = static_cast<Precision>(
                                    (2*v[node]+h0*d[node]-2*v[node+1]+h0*d[node+1])
                                    /(h0*h0*h0))*scale;
                            }
                        }
                        // LayoutRight interleaves angular blocks in each output row.
                        symmetrix_blas_gemm<Precision>(
                            CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            4*count, num_channels, num_channels,
                            1, weighted.data(), num_channels, projection.data(), num_channels,
                            0, &h_R0_coefficients(ordered_pair,first,0,offset), R0_functions);
                        first += count;
                    }
                }
            }
        }
        Kokkos::deep_copy(new_R0_coefficients, h_R0_coefficients);

        auto A0_values = std::vector<std::vector<std::vector<double>>>();
        auto A0_derivatives = std::vector<std::vector<std::vector<double>>>();
        auto A1_values = std::vector<std::vector<std::vector<double>>>();
        auto A1_derivatives = std::vector<std::vector<std::vector<double>>>();
        if (!single_layer_readout) {
            R1_values.reserve(pair_count);
            R1_derivatives.reserve(pair_count);
        }
        for (const auto& tables : pair_tables) {
            if (!single_layer_readout) {
                const auto expected_R1 = static_cast<std::size_t>(
                    Phi1_l.size()*num_channels);
                if (tables->R1.values.size() != expected_R1
                    || tables->R1.derivatives.size() != expected_R1)
                    throw std::runtime_error(
                        "Compact radial R1 output has an invalid size.");
                R1_values.push_back(tables->R1.values);
                R1_derivatives.push_back(tables->R1.derivatives);
            }
            if (A0_scaled) {
                A0_values.push_back(tables->A0.values);
                A0_derivatives.push_back(tables->A0.derivatives);
            }
            if (A1_scaled) {
                A1_values.push_back(tables->A1.values);
                A1_derivatives.push_back(tables->A1.derivatives);
            }
        }
        auto new_radial_1 = RadialFunctionSetKokkos<Precision>();
        if (!single_layer_readout)
            new_radial_1 = RadialFunctionSetKokkos<Precision>(
                h1, R1_values, R1_derivatives, x0, r_cut);
        auto new_A0_splines = RadialFunctionSetKokkos<double>();
        auto new_A1_splines = RadialFunctionSetKokkos<double>();
        if (A0_scaled)
            new_A0_splines =
                RadialFunctionSetKokkos<double>(
                    h0, A0_values, A0_derivatives, x0);
        if (A1_scaled)
            new_A1_splines =
                RadialFunctionSetKokkos<double>(
                    h1, A1_values, A1_derivatives, x0);

        auto new_type_to_active = Kokkos::View<int*>("compact type_to_active", atomic_numbers_host.size());
        auto h_type_to_active = Kokkos::create_mirror_view(new_type_to_active);
        Kokkos::deep_copy(h_type_to_active, -1);
        for (int active=0; active<active_count; ++active)
            h_type_to_active(node_types[active]) = active;
        Kokkos::deep_copy(new_type_to_active, h_type_to_active);
        Kokkos::fence();

        ActiveRadialTableSet table{new_R0_coefficients, std::move(new_radial_1),
            std::move(new_A0_splines), std::move(new_A1_splines), new_type_to_active};
        const auto bytes = table.bytes();
        cached = radial_table_set_cache.insert(cache_key,
            RadialTableSet(std::move(table)), bytes);
    }
    const auto& table = std::get<ActiveRadialTableSet>(*cached);
    R0_spline_h = h0;
    R0_spline_min = x0;
    R0_spline_coefficients = table.r0;
    radial_1 = table.r1;
    release_metal_tables();
    A0_splines = table.a0;
    A1_splines = table.a1;
    if (prepare_factorized_tables) {
        std::vector<std::shared_ptr<const CompactRadialFactorizedPairTables>> pairs;
        pairs.reserve(pair_count);
        for (int active_i=0; active_i<active_count; ++active_i)
            for (int active_j=active_i; active_j<active_count; ++active_j)
                pairs.push_back(compact_radial_model->cached_factorized_pair(
                    node_types[active_i], node_types[active_j]));
        prepare_factorized_model(pairs, h1, x0);
    } else if (uses_prepared_execution(streamed_edges)) {
        factorized_ready = true;
    }
    type_to_active = table.type_map;
    num_active_types = active_count;
    active_atomic_numbers.clear();
    active_atomic_numbers.reserve(active_count);
    for (const int type : node_types)
        active_atomic_numbers.push_back(atomic_numbers_host[type]);
    active_types = std::move(node_types);
    if (direct_foundation_pipeline_enabled) {
        factorized_schedule_dirty = true;
        invalidate_factorized_prepared_graph();
        foundation_pipeline_graph_generation = 0;
        foundation_pipeline_row_group_offsets.clear();
        foundation_pipeline_row_group_types.clear();
    }
    if (foundation_pipeline_module_ready)
        refresh_foundation_pipeline_active_tables(R1_values, R1_derivatives);
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_model(
    const std::vector<std::shared_ptr<const CompactRadialFactorizedPairTables>>& pair_tables,
    double h,
    double x0)
{
    if (pair_tables.empty())
        throw std::invalid_argument("Execution R1 requires at least one active species pair.");
    release_factorized_coupling_workspace();
    factorized_chunk_size = factorized_default_chunk_size;
    factorized_schedule_dirty = true;
    invalidate_factorized_prepared_graph();

    const auto& reference = pair_tables.front()->R1;
    const int embedding_width = reference.embedding_width;
    const int num_paths = static_cast<int>(Phi1_l.extent(0));
    const int expected_output_width = num_paths*num_channels;
    if (embedding_width <= 0 || reference.output_width != expected_output_width)
        throw std::runtime_error("Execution R1 radial projection has incompatible extents.");

    auto penultimate_values = std::vector<std::vector<std::vector<double>>>();
    auto penultimate_derivatives = std::vector<std::vector<std::vector<double>>>();
    penultimate_values.reserve(pair_tables.size());
    penultimate_derivatives.reserve(pair_tables.size());
    for (const auto& pair : pair_tables) {
        const auto& factorized = pair->R1;
        if (factorized.embedding_width != embedding_width
            || factorized.output_width != expected_output_width
            || factorized.final_projection.size() != reference.final_projection.size())
            throw std::runtime_error("Execution R1 species-pair factorizations disagree.");
        for (std::size_t index=0; index<reference.final_projection.size(); ++index)
            if (factorized.final_projection[index] != reference.final_projection[index])
                throw std::runtime_error(
                    "Execution R1 final projection must be shared across species pairs.");
        penultimate_values.push_back(factorized.penultimate.values);
        penultimate_derivatives.push_back(factorized.penultimate.derivatives);
    }
    auto new_radial = RadialFunctionSetKokkos<Precision>(
        h, std::move(penultimate_values), std::move(penultimate_derivatives),
        x0, r_cut);

    const auto h_path_l = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_l);
    const auto h_path_l1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_l1);
    const auto h_path_l2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_l2);
    const auto h_lme = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_lme);
    const auto h_rows =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_lelm1lm2);
    const auto h_coefficients =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_clebsch_gordan);
    const auto h_lm1_rows =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_lm1);
    const auto h_lm2_rows =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Phi1_lm2);

    auto group_path_offsets = std::vector<int>(l_max+2, 0);
    for (int path=0; path<num_paths; ++path) {
        const int l = h_path_l(path);
        if (l < 0 || l > l_max)
            throw std::runtime_error("Execution R1 path has an invalid output irrep.");
        group_path_offsets[l+1] += 1;
    }
    for (int l=0; l<=l_max; ++l)
        group_path_offsets[l+1] += group_path_offsets[l];
    group_path_offsets[l_max+1] = num_paths;
    auto group_paths = std::vector<int>(num_paths);
    auto group_cursor = group_path_offsets;
    for (int path=0; path<num_paths; ++path)
        group_paths[group_cursor[h_path_l(path)]++] = path;

    auto path_lme_offsets = std::vector<int>(num_paths+1, 0);
    for (int path=0; path<num_paths; ++path)
        path_lme_offsets[path+1] = path_lme_offsets[path]+2*h_path_l(path)+1;
    if (path_lme_offsets.back() != num_lme)
        throw std::runtime_error("Execution R1 path/component layout is inconsistent.");

    auto path_component_lme = std::vector<int>(num_lme, -1);
    auto lme_component = std::vector<int>(num_lme, -1);
    auto group_lme_offsets = std::vector<int>(l_max+2, 0);
    int group_lme_begin = 0;
    for (int l=0; l<=l_max; ++l) {
        const int num_eta = group_path_offsets[l+1]-group_path_offsets[l];
        for (int eta=0; eta<num_eta; ++eta) {
            const int path = group_paths[group_path_offsets[l]+eta];
            for (int component=0; component<2*l+1; ++component) {
                const int lme = group_lme_begin+component*num_eta+eta;
                path_component_lme[path_lme_offsets[path]+component] = lme;
                lme_component[lme] = component;
            }
        }
        group_lme_begin += (2*l+1)*num_eta;
        group_lme_offsets[l+1] = group_lme_begin;
    }
    if (group_lme_begin != num_lme
        || std::find(path_component_lme.begin(), path_component_lme.end(), -1)
            != path_component_lme.end())
        throw std::runtime_error("Execution R1 packed lme mapping is incomplete.");

    auto cg_offsets = std::vector<int>(num_lme+1, 0);
    for (std::size_t term=0; term<h_lme.extent(0); ++term) {
        const int lme = h_lme(term);
        if (lme < 0 || lme >= num_lme)
            throw std::runtime_error("Execution R1 CG output index is invalid.");
        cg_offsets[lme+1] += 1;
    }
    for (int lme=0; lme<num_lme; ++lme)
        cg_offsets[lme+1] += cg_offsets[lme];
    auto cg_rows = std::vector<int>(h_lme.extent(0));
    auto cg_coefficients = std::vector<Precision>(h_lme.extent(0));
    auto cg_cursor = cg_offsets;
    for (std::size_t term=0; term<h_lme.extent(0); ++term) {
        const int destination = cg_cursor[h_lme(term)]++;
        cg_rows[destination] = h_rows(term);
        cg_coefficients[destination] = h_coefficients(term);
    }

    const int source_key_count = (l_max+1)*num_LM;
    auto source_lm_offsets = std::vector<int>(source_key_count+1, 0);
    for (int l=0; l<=l_max; ++l) {
        const int components = 2*l+1;
        const int group_begin = group_path_offsets[l];
        const int num_eta = group_path_offsets[l+1]-group_begin;
        for (int eta=0; eta<num_eta; ++eta) {
            const int path = group_paths[group_begin+eta];
            for (int component=0; component<components; ++component) {
                const int lme = path_component_lme[
                    path_lme_offsets[path]+component];
                for (int term=cg_offsets[lme]; term<cg_offsets[lme+1]; ++term) {
                    const int lm2 = h_lm2_rows(cg_rows[term]);
                    if (lm2 < 0 || lm2 >= num_LM)
                        throw std::runtime_error(
                            "Execution R1 source harmonic index is invalid.");
                    source_lm_offsets[l*num_LM+lm2+1] += 1;
                }
            }
        }
    }
    for (int key=0; key<source_key_count; ++key)
        source_lm_offsets[key+1] += source_lm_offsets[key];
    auto source_eta_components = std::vector<int>(h_lme.extent(0));
    auto source_lm1 = std::vector<int>(h_lme.extent(0));
    auto source_coefficients = std::vector<Precision>(h_lme.extent(0));
    auto source_cursor = source_lm_offsets;
    for (int l=0; l<=l_max; ++l) {
        const int components = 2*l+1;
        const int group_begin = group_path_offsets[l];
        const int num_eta = group_path_offsets[l+1]-group_begin;
        for (int eta=0; eta<num_eta; ++eta) {
            const int path = group_paths[group_begin+eta];
            for (int component=0; component<components; ++component) {
                const int lme = path_component_lme[
                    path_lme_offsets[path]+component];
                for (int term=cg_offsets[lme]; term<cg_offsets[lme+1]; ++term) {
                    const int row = cg_rows[term];
                    const int lm2 = h_lm2_rows(row);
                    const int destination = source_cursor[l*num_LM+lm2]++;
                    source_eta_components[destination] =
                        eta*components+component;
                    source_lm1[destination] = h_lm1_rows(row);
                    source_coefficients[destination] = cg_coefficients[term];
                }
            }
        }
    }

    auto row_cg_offsets = std::vector<int>(num_lelm1lm2+1, 0);
    for (std::size_t term=0; term<h_rows.extent(0); ++term) {
        const int row = h_rows(term);
        if (row < 0 || row >= num_lelm1lm2)
            throw std::runtime_error("Execution R1 CG raw-row index is invalid.");
        row_cg_offsets[row+1] += 1;
    }
    for (int row=0; row<num_lelm1lm2; ++row)
        row_cg_offsets[row+1] += row_cg_offsets[row];
    auto row_cg_lme = std::vector<int>(h_rows.extent(0));
    auto row_cg_coefficients = std::vector<Precision>(h_rows.extent(0));
    auto row_cg_cursor = row_cg_offsets;
    for (std::size_t term=0; term<h_rows.extent(0); ++term) {
        const int destination = row_cg_cursor[h_rows(term)]++;
        row_cg_lme[destination] = h_lme(term);
        row_cg_coefficients[destination] = h_coefficients(term);
    }

    using Matrix = Kokkos::View<Precision**,Kokkos::LayoutRight>;
    using MatrixArray = Kokkos::View<Matrix*,Kokkos::HostSpace>;
    auto projection = MatrixArray(
        Kokkos::view_alloc("Execution R1 projections", Kokkos::SequentialHostInit),
        l_max+1);
    auto projection_trans = MatrixArray(
        Kokkos::view_alloc(
            "Execution R1 transposed projections", Kokkos::SequentialHostInit),
        l_max+1);
    auto final_projection = MatrixArray(
        Kokkos::view_alloc(
            "Execution R1 final radial projections", Kokkos::SequentialHostInit),
        l_max+1);
    std::size_t receiver_projection_elements = 0;
    for (int l=0; l<=l_max; ++l) {
        const int num_eta = group_path_offsets[l+1]-group_path_offsets[l];
        receiver_projection_elements += static_cast<std::size_t>(
            num_eta*embedding_width*num_channels)*num_channels;
    }
    auto receiver_projection = Kokkos::View<Precision*>(
        Kokkos::view_alloc(
            "Receiver-factorized R1 projection",
            Kokkos::WithoutInitializing),
        receiver_projection_elements);
    auto h_receiver_projection = Kokkos::create_mirror_view(receiver_projection);
    std::size_t receiver_projection_offset = 0;
    int maximum_coupling_columns = 0;
    for (int l=0; l<=l_max; ++l) {
        const int num_eta = group_path_offsets[l+1]-group_path_offsets[l];
        maximum_coupling_columns = std::max(
            maximum_coupling_columns,
            num_eta*(2*l+1)*num_channels);
        const int contracted_width = num_eta*embedding_width*num_channels;
        projection(l) = Matrix(
            Kokkos::view_alloc(
                "Execution R1 projection " + std::to_string(l),
                Kokkos::WithoutInitializing),
            contracted_width,
            num_channels);
        projection_trans(l) = Matrix(
            Kokkos::view_alloc(
                "Execution R1 transposed projection " + std::to_string(l),
                Kokkos::WithoutInitializing),
            num_channels,
            contracted_width);
        final_projection(l) = Matrix(
            Kokkos::view_alloc(
                "Execution R1 final radial projection " + std::to_string(l),
                Kokkos::WithoutInitializing),
            num_eta*num_channels,
            embedding_width);
        auto h_projection = Kokkos::create_mirror_view(projection(l));
        auto h_projection_trans = Kokkos::create_mirror_view(projection_trans(l));
        auto h_final_projection =
            Kokkos::create_mirror_view(final_projection(l));
        const auto h_A1 =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), A1_weights(l));
        for (int eta=0; eta<num_eta; ++eta) {
            const int path = group_paths[group_path_offsets[l]+eta];
            for (int q=0; q<embedding_width; ++q) {
                for (int input_channel=0; input_channel<num_channels; ++input_channel) {
                    const int row = (eta*embedding_width+q)*num_channels+input_channel;
                    const Precision radial_weight = static_cast<Precision>(
                        reference.final_projection[
                            (path*num_channels+input_channel)*embedding_width+q]);
                    h_final_projection(
                        eta*num_channels+input_channel,q) = radial_weight;
                    for (int output_channel=0; output_channel<num_channels; ++output_channel) {
                        const Precision value = radial_weight
                            *h_A1(eta*num_channels+input_channel, output_channel);
                        h_projection(row,output_channel) = value;
                        h_projection_trans(output_channel,row) = value;
                        h_receiver_projection(
                            receiver_projection_offset
                                +static_cast<std::size_t>(row)*num_channels
                                +output_channel) = value;
                    }
                }
            }
        }
        Kokkos::deep_copy(projection(l), h_projection);
        Kokkos::deep_copy(projection_trans(l), h_projection_trans);
        Kokkos::deep_copy(final_projection(l), h_final_projection);
        receiver_projection_offset +=
            static_cast<std::size_t>(contracted_width)*num_channels;
    }
    Kokkos::deep_copy(receiver_projection, h_receiver_projection);

    execution_radial_1 = std::move(new_radial);
    release_metal_tables();
    factorized_embedding_width = embedding_width;
    execution_group_path_offsets_host = group_path_offsets;
    execution_group_lme_offsets_host = std::move(group_lme_offsets);
    execution_group_paths = toKokkosView("Execution R1 group paths", group_paths);
    execution_path_component_offsets = toKokkosView(
        "Execution R1 path component offsets", path_lme_offsets);
    execution_path_component_lme = toKokkosView(
        "Execution R1 path component lme", path_component_lme);
    execution_cg_offsets = toKokkosView("Execution R1 CG offsets", cg_offsets);
    execution_cg_rows = toKokkosView("Execution R1 CG rows", cg_rows);
    execution_cg_coefficients = toKokkosView(
        "Execution R1 CG coefficients", cg_coefficients);
    execution_source_lm_offsets = toKokkosView(
        "Execution R1 source harmonic offsets", source_lm_offsets);
    execution_source_eta_components = toKokkosView(
        "Execution R1 source eta components", source_eta_components);
    execution_source_lm1 = toKokkosView(
        "Execution R1 source lm1", source_lm1);
    execution_source_coefficients = toKokkosView(
        "Execution R1 source coefficients", source_coefficients);
    execution_row_cg_offsets = toKokkosView(
        "Execution R1 row CG offsets", row_cg_offsets);
    execution_row_cg_lme = toKokkosView("Execution R1 row CG lme", row_cg_lme);
    execution_row_cg_coefficients = toKokkosView(
        "Execution R1 row CG coefficients", row_cg_coefficients);
    execution_lme_component = toKokkosView(
        "Execution R1 lme components", lme_component);
    execution_projection = std::move(projection);
    execution_projection_trans = std::move(projection_trans);
    execution_final_projection = std::move(final_projection);
    execution_receiver_projection = std::move(receiver_projection);
    factorized_max_coupling_columns = maximum_coupling_columns;
    factorized_workspace_arena = {};
    factorized_state_workspace_bytes = 0;
    factorized_chunk_size = factorized_default_chunk_size;
    factorized_compact_workspace_bytes = 0;
    update_factorized_workspace_accounting();
    factorized_ready = true;
    Kokkos::fence();
}


template class MACEKokkos<float>;
template class MACEKokkos<double>;
