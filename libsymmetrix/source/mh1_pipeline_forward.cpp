#include "mh1_pipeline_forward.hpp"

#include "mh1_interlude_seams.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

// M4.2 Host/FP64 projection seam, defined (and explicitly instantiated) in
// mace_nonlinear_kokkos_impl.tpp. Declared here rather than included because
// the evaluator header includes this one; the factored route must use the
// same Kokkos GEMM path as the qualified projection seam. The declaration is
// at global scope because mace_nonlinear_kokkos.hpp declares the seam there
// (that header opens no namespace); placing it in namespace symmetrix would
// name a different symbol and fail to link.
template <typename Precision>
void mh1_l0_project_pre_gate(const Precision* phi0, const Precision* q,
    Precision* pre_gate, int num_nodes, int rows_per_node, int k0, int width);

namespace symmetrix::mh1_pipeline {

namespace {

using execution::OperatorModule;

constexpr std::string_view reject_prefix = "mh1 pipeline forward";

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(std::string(reject_prefix) + ": " + message);
}

constexpr bool is_host_execution_space()
{
    return std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>;
}

// Host builds call the artifacts' C entries. CUDA and HIP builds launch
// their device kernels with the same packets and the default execution-space
// stream. The staged launches and Kokkos kernels run on ONE stream. Stream
// ordering, rather than a fence per stage, orders device dependencies; host
// copies and reductions synchronize only when the host consumes a result.
void* execution_stream()
{
#if defined(KOKKOS_ENABLE_CUDA)
    return reinterpret_cast<void*>(
        Kokkos::DefaultExecutionSpace().cuda_stream());
#elif defined(KOKKOS_ENABLE_HIP)
    return reinterpret_cast<void*>(
        Kokkos::DefaultExecutionSpace().hip_stream());
#else
    return nullptr;
#endif
}

template <typename Value>
void zero_range(Value* pointer, std::size_t elements);

// The factored layer-0 compact-type mapping is a pure function of the compact
// stream the active-set build published: the graph-local species rows, the
// compact edge order, and each edge's source. Derive it on the launch side,
// once per compact generation, instead of walking the 5k nodes and 370k
// compact edges on the host (and mirroring the compact rows back) on every
// evaluation. `prepare_factored_l0` calls this only when the workspace's
// derived mapping does not already cover the compact generation.
constexpr std::uint64_t compact_type_none = ~std::uint64_t{0};
constexpr std::int32_t compact_type_code_node = 1;
constexpr std::int32_t compact_type_code_edge = 2;
constexpr std::int32_t compact_type_code_source = 3;
constexpr std::int32_t compact_type_code_mismatch = 4;

KOKKOS_INLINE_FUNCTION
std::uint64_t compact_type_pack(const std::int64_t index,
    const std::int32_t code)
{
    return (static_cast<std::uint64_t>(index) << 32)
        | static_cast<std::uint64_t>(static_cast<std::uint32_t>(code));
}

template <typename Scalar>
std::string derive_factored_compact_types(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    auto& factored = workspace.factored_l0;
    const auto& tables = *factored.tables;
    const auto& compact = workspace.compact;
    const std::size_t types =
        static_cast<std::size_t>(tables.active_type_count);
    const std::size_t rows = workspace.h0_table_rows;
    const std::int32_t map_size =
        static_cast<std::int32_t>(factored.model_compact_types.size());
    const std::int64_t nodes = static_cast<std::int64_t>(graph.num_nodes);
    const std::int64_t graph_capacity =
        static_cast<std::int64_t>(graph.num_edges);
    const std::int64_t capacity =
        static_cast<std::int64_t>(compact.evaluated_capacity);
    // The derived edge array is only guaranteed to cover the graph's own
    // candidate extent; never index it with a stream that claims more. The
    // named fallback (checked on the launch side below) replaces the legacy
    // host guard without a per-evaluation readback.
    const std::int64_t scan =
        capacity < graph_capacity ? capacity : graph_capacity;
    auto global_nodes = compact.global_node_types;
    auto global_edges = compact.global_neigh_types;
    auto sources = compact.sources;
    auto offsets = compact.receiver_offsets;
    auto model_indices = workspace.h0_model_indices.view;
    auto mapping = factored.model_compact_types.view;
    auto node_out = factored.node_compact_types.view;
    auto neigh_out = factored.neigh_compact_types.view;
    auto diagnostic = factored.compact_type_diagnostic.view;
    Kokkos::parallel_for("mh1 factored compact type diagnostic init", 1,
        KOKKOS_LAMBDA(const int) {
            diagnostic(0) = compact_type_none;
            diagnostic(1) = compact_type_none;
            diagnostic(2) = 0;
        });
    Kokkos::parallel_for("mh1 factored compact type edge extent", 1,
        KOKKOS_LAMBDA(const int) {
            if (static_cast<std::int64_t>(offsets(nodes)) > graph_capacity)
                Kokkos::atomic_max(&diagnostic(2), std::uint64_t{1});
        });
    Kokkos::parallel_for("mh1 factored compact type nodes",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, nodes),
        KOKKOS_LAMBDA(const std::int64_t node) {
            const std::int32_t global = global_nodes(node);
            std::int32_t value = -1;
            if (global >= 0 && static_cast<std::size_t>(global) < rows) {
                const std::int32_t model = model_indices(global);
                if (model >= 0 && model < map_size) {
                    const std::int32_t mapped = mapping(model);
                    if (mapped >= 0
                        && static_cast<std::size_t>(mapped) < types)
                        value = mapped;
                }
            }
            if (value < 0)
                Kokkos::atomic_min(&diagnostic(0),
                    compact_type_pack(node, compact_type_code_node));
            node_out(node) = value;
        });
    Kokkos::parallel_for("mh1 factored compact type edges",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, scan),
        KOKKOS_LAMBDA(const std::int64_t edge) {
            if (edge >= offsets(nodes))
                return;
            const std::int32_t global = global_edges(edge);
            std::int32_t value = -1;
            if (global >= 0 && static_cast<std::size_t>(global) < rows) {
                const std::int32_t model = model_indices(global);
                if (model >= 0 && model < map_size) {
                    const std::int32_t mapped = mapping(model);
                    if (mapped >= 0
                        && static_cast<std::size_t>(mapped) < types)
                        value = mapped;
                }
            }
            if (value < 0) {
                Kokkos::atomic_min(&diagnostic(1),
                    compact_type_pack(edge, compact_type_code_edge));
                neigh_out(edge) = -1;
                return;
            }
            const std::int32_t source = sources(edge);
            if (source < 0 || static_cast<std::int64_t>(source) >= nodes) {
                Kokkos::atomic_min(&diagnostic(1),
                    compact_type_pack(edge, compact_type_code_source));
                neigh_out(edge) = value;
                return;
            }
            // Factored Q folds each source species' `h0_up` row, while the
            // legacy r0 multiplies by the source NODE's row. The compact
            // explicit graph deliberately does not tie an edge's declared
            // species to its source, so fold-route correctness needs this
            // cross-check: the graph-local species ids must agree. A
            // disagreement is a named legacy fallback, not a silently
            // different composition.
            if (global != global_nodes(source))
                Kokkos::atomic_min(&diagnostic(1),
                    compact_type_pack(edge, compact_type_code_mismatch));
            neigh_out(edge) = value;
        });
    std::uint64_t node_failure = compact_type_none;
    std::uint64_t edge_failure = compact_type_none;
    std::uint64_t extent_failure = 0;
    {
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            diagnostic);
        node_failure = host(0);
        edge_failure = host(1);
        extent_failure = host(2);
    }
    if (extent_failure != 0)
        return "factored l0 compact stream exceeds the graph's edge extent";
    if (node_failure != compact_type_none) {
        const auto node = static_cast<std::int64_t>(node_failure >> 32);
        return "factored l0 node " + std::to_string(node)
            + " names a model element outside the prepared active set";
    }
    if (edge_failure != compact_type_none) {
        const auto edge = static_cast<std::int64_t>(edge_failure >> 32);
        const auto code = static_cast<std::int32_t>(edge_failure);
        if (code == compact_type_code_edge)
            return "factored l0 edge " + std::to_string(edge)
                + " names a model element outside the prepared active set";
        if (code == compact_type_code_source)
            return "factored l0 edge " + std::to_string(edge)
                + " names a source node outside the graph";
        // Only a refused input reaches this branch: copy the three compact
        // rows the message names, once, with the producer's own readback
        // mechanism.
        const auto host_edges = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), compact.global_neigh_types);
        const auto host_sources = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), compact.sources);
        const auto host_nodes = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), compact.global_node_types);
        const std::int32_t declared = host_edges(edge);
        const std::int32_t source = host_sources(edge);
        const std::int32_t source_element = host_nodes(source);
        return "factored l0 edge " + std::to_string(edge)
            + " declares model element " + std::to_string(declared)
            + " but its source node " + std::to_string(source)
            + " names " + std::to_string(source_element);
    }
    factored.compact_type_generation = compact.row_generation;
    ++factored.compact_type_builds;
    return {};
}

// M4.4 5A: decide and stage the explicit factored layer-0 route for one
// evaluation. Returns an empty string when the route can run (and fills the
// launch-space compact species arrays); otherwise the named reason the
// composition must select the existing legacy route. Every check runs before
// any launch, so the two routes can never be partially mixed: both secondary
// factored entries, the prepared tables, the route precision/build, the
// compact stream, the active species mapping, and the per-edge source-species
// invariant are all decided here.
// The graph's local type is the model element the exported `model_indices`
// table names. The factored compact id is therefore the exact sorted
// model-index mapping (`model_index_to_compact[element]`), never the
// pair-spline vocabulary id: the active set can be a strict superset of this
// graph's species, in which case the two disagree.
template <typename Scalar>
std::string prepare_factored_l0(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const execution::OperatorModule& radial_module,
    const execution::OperatorModule& node_program_module)
{
    auto& factored = workspace.factored_l0;
    if (!factored.unavailable_reason.empty())
        return factored.unavailable_reason;
    if (factored.tables == nullptr)
        return "factored l0 tables are not prepared";
    // Both secondary entries are optional artifact exports. Their absence (or
    // an incomplete device phase family, folded into the same predicate) is a
    // named legacy fallback, never a throw from a factored launch: the whole
    // legacy layer still runs and the two routes are never mixed.
    if (!radial_module.mh1_factored_entry_ready())
        return "factored l0 requires the radial forward artifact's factored "
               "entry";
    if (!node_program_module.mh1_factored_entry_ready())
        return "factored l0 requires the node-program forward artifact's "
               "factored entry";
    if constexpr (is_host_execution_space()) {
        if constexpr (!std::is_same_v<Scalar, double>)
            return "factored l0 requires the FP64 pipeline scalar on a host "
                   "build";
    } else {
#if defined(KOKKOS_ENABLE_HIP)
        // The factored device bodies keep upstream's CUDA-warp staging (a
        // 32-lane `__syncwarp` tile per receiver, 32-lane shuffle folds) and
        // have no gfx-qualified emission. Refuse this ROUTE by name so the
        // legacy r0 arm runs; the build itself keeps its staged MH-1 arm.
        return "factored l0 requires a host or CUDA build: the HIP arm has no "
               "gfx-qualified factored radial stage";
#else
        if constexpr (!std::is_same_v<Scalar, float>)
            return "factored l0 requires the FP32 pipeline scalar on a CUDA "
                   "build";
        // The device arm projects through the M1 BLAS executor, which needs
        // the binding-time FP32 table copies; a missing set is a named
        // fallback, never a partially prepared device route.
        if (!factored.device_tables_ready())
            return "factored l0 device projection tables are not prepared";
#endif
    }
    const auto& tables = *factored.tables;
    const std::size_t levels = tables.Q.size();
    if (levels == 0 || factored.phi0_prefix.size() != levels + 1)
        return "factored l0 tables declare no projection levels";
    if (levels * levels != graph.harmonics_extent)
        return "factored l0 requires contiguous levels matching the layer-0 "
               "edge harmonics";
    if (factored.pre_gate_stride() != workspace.widths.layers[0].pre_gate)
        return "factored l0 requires the contiguous layer-0 pre-gate layout";
    if (workspace.h0_model_indices.empty() || workspace.h0_table_rows == 0)
        return "factored l0 requires the exported h0 species table";
    if (factored.phi0.size() < graph.num_nodes * factored.phi0_stride())
        return "factored l0 Phi0 workspace is not sized for this graph";
    const auto& compact = workspace.compact;
    if (!compact.ready || compact.evaluated_num_nodes != graph.num_nodes)
        return "factored l0 requires the compact stream for this graph";
    if (factored.node_compact_types.size() < graph.num_nodes
        || (graph.num_edges > 0
            && factored.neigh_compact_types.size() < graph.num_edges))
        return "factored l0 compact-type scratch is not sized for this graph";

    // The mapping is a pure function of the compact stream and the prepared
    // model-element tables. Derive it once per compact generation, not per
    // evaluation: no host walk over the nodes/active edges, no compact-row
    // mirror, and no launch-space upload on a repeated evaluation.
    if (factored.compact_type_generation != compact.row_generation) {
        const std::string reason =
            derive_factored_compact_types(workspace, graph);
        if (!reason.empty())
            return reason;
    } else {
        ++factored.compact_type_hits;
    }
    return {};
}

// Execute the explicit factored layer-0 radial: factored r0 into the shared
// Phi0 buffer (+ density) and the contiguous Phi0_l @ Q_l projection into the
// retained pre-gate slab. The caller selected this arm only after
// `prepare_factored_l0` returned empty; the factored h0 launch is the separate
// `execute_factored_l0_h` transition.
template <typename Scalar>
void execute_factored_l0_radial(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const execution::OperatorModule& radial_module,
    Mh1PipelineForwardReport& report, StageTimer& radial_timer)
{
    const auto& factored = workspace.factored_l0;
    if constexpr (is_host_execution_space()) {
        if constexpr (!std::is_same_v<Scalar, double>)
            reject("the factored l0 host route requires the FP64 pipeline "
                   "scalar");
    } else {
        if constexpr (!std::is_same_v<Scalar, float>)
            reject("the factored l0 device route requires the FP32 pipeline "
                   "scalar");
    }
    const auto& tables = *factored.tables;
    const std::size_t nodes = graph.num_nodes;
    const auto& compact = workspace.compact;
    Scalar* phi0 = factored.phi0.device_data();
    // The factored layer-0 route does not compose with a tiled walk. This
    // stage writes the full-N pre-gate slab, and the reverse's tile body
    // refuses to replay a factored layer 0 (`execute_mh1_pipeline_reverse_
    // layer_h`), so no policy rescues the combination: a recompute policy
    // has no resident slab to write into, and a retained policy reaches the
    // reverse and is refused there. Refuse here, at the walk's first
    // factored stage, naming both escapes.
    if (workspace.tile_mode == Mh1PipelineTileMode::tiled)
        reject("the tiled factored layer-0 route is not supported: run the "
               "walk untiled for that route, or select "
               "execution_mh1_l0_route='legacy' to keep the walk tiled");
    Scalar* pre_gate = workspace.layer_scratch[0].pre_gate.device_data();
    Scalar* densities = workspace.slot->layers[0].densities.device_data();

    // ---- factored r0 and the Q projection, attributed to r0 -------------
    {
        StageObservation observation(radial_timer, report.stage_timing_enabled);
        zero_range(densities, nodes);

        SymmetrixMh1RadialSplineV1 radial{};
        radial.struct_size = static_cast<std::uint32_t>(sizeof(radial));
        radial.edge_types = static_cast<std::uint32_t>(
            tables.active_type_count * tables.active_type_count);
        radial.intervals = static_cast<std::uint32_t>(tables.interval_count);
        radial.functions =
            static_cast<std::uint32_t>(tables.basis_width + 1);
        radial.h = tables.h;
        radial.x0 = tables.x0;
        if constexpr (is_host_execution_space())
            radial.coefficients = tables.basis.data();
        else if constexpr (std::is_same_v<Scalar, float>)
            // The device route reads the binding-time FP32 execution-space
            // copy of the FP64 prepared basis, never a host table pointer.
            radial.coefficients = factored.basis_device.device_data();
        else
            radial.coefficients = nullptr;

        SymmetrixMh1RadialForwardArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.num_edges = static_cast<std::int64_t>(graph.num_edges);
        args.active_type_count =
            static_cast<std::uint32_t>(tables.active_type_count);
        args.edge_block_size = mh1_pipeline_forward_block_size;
        args.radial = radial;
        args.node_types = factored.node_compact_types.device_data();
        args.num_neigh = compact.active_counts.data();
        args.first_neigh = compact.receiver_offsets.data();
        args.type_offsets = compact.type_offsets.data();
        args.type_counts = compact.type_counts.data();
        args.type_edges = compact.type_edges.data();
        args.radius = compact.radius.data();
        args.harmonics_values = compact.harmonics.data();
        // The factored r0 body reads no neighbor feature and writes no
        // message/output-mask element; those ABI fields stay null so an
        // accidental read fails closed.
        args.neigh_indices = nullptr;
        args.neigh_types = factored.neigh_compact_types.device_data();
        args.neighbor_features = nullptr;
        args.output_mask = nullptr;
        args.node_density = densities;
        args.output = phi0;
        radial_module.launch_mh1_factored_stage(args, execution_stream());
        ++report.radial_block_launches;
        ++report.factored_r0_launches;

        if constexpr (is_host_execution_space()) {
            if constexpr (std::is_same_v<Scalar, double>) {
                const int k0 = tables.active_type_count * tables.basis_width;
                for (std::size_t level = 0; level < tables.Q.size(); ++level) {
                    const int rows_per_node =
                        static_cast<int>(2 * level + 1);
                    const int width = tables.level_widths[level];
                    ::mh1_l0_project_pre_gate<Scalar>(
                        phi0 + nodes * factored.phi0_prefix[level],
                        tables.Q[level].data(),
                        pre_gate + nodes * factored.pre_gate_prefix[level],
                        static_cast<int>(nodes), rows_per_node, k0, width);
                    ++report.projection_gemms;
                }
                report.l0_projection_backend = "host-kokkos";
            }
        } else if constexpr (std::is_same_v<Scalar, float>) {
            // The SM120 arm projects EVERY prepared level through the M1
            // cuBLAS executor: device pointers on the composition stream, the
            // level descriptors prepared with the table copies, and the same
            // compact rows as the host route. No host projection runs.
            factored.projection_executor->run(
                factored.projection_descriptors,
                execution::mh1_phase_kind_cublas, "r0_forward", phi0,
                pre_gate, factored.q_device.device_data(),
                static_cast<std::int64_t>(nodes), execution_stream());
            report.projection_gemms += tables.Q.size();
            report.l0_projection_backend = "cublas";
        }
        observation.stop();
    }
}

// Execute the explicit factored layer-0 h0: the retained seam, gate, linear_2,
// and product over the pre-gate slab the factored radial projected. The
// factored h0 body receives no messages (its pre-gate slab already carries
// Phi0 @ Q), so only the factored linear_1 work is omitted.
// The native tree weights arena and its shape for one layer's product phase.
template <typename Scalar>
void bind_mh1_product_tree_args(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::uint32_t layer,
    SymmetrixMh1NodeProgramForwardArgsV1& args)
{
    const auto field = layer == 0
        ? Mh1PipelineDynamicField::layer_0_product_tree_weights
        : Mh1PipelineDynamicField::layer_1_product_tree_weights;
    const auto& weights = workspace.parameters[static_cast<std::size_t>(field)];
    args.product_weights = weights.device_data();
    const std::int64_t species = static_cast<std::int64_t>(
        workspace.topology.product_tree_species);
    const std::int64_t channels = static_cast<std::int64_t>(
        workspace.topology.edge_channels[layer]);
    const std::int64_t extent = static_cast<std::int64_t>(weights.size());
    args.product_species = static_cast<std::int32_t>(species);
    args.product_channels = static_cast<std::int32_t>(channels);
    args.product_num_m = species > 0 && channels > 0
        ? static_cast<std::int32_t>(extent / (species * channels)) : 0;
}

template <typename Scalar>
void execute_factored_l0_h(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const execution::OperatorModule& node_program_module,
    const Scalar* layer_input, const Scalar* linear_parameters,
    Mh1PipelineForwardReport& report, StageTimer& h_timer)
{
    auto& stage = workspace.layer_scratch[0];
    const std::size_t nodes = graph.num_nodes;
    Scalar* densities = workspace.slot->layers[0].densities.device_data();
    Scalar* node_program =
        workspace.slot->layers[0].node_program.device_data();
    Scalar* up = stage.up.device_data();
    StageObservation h_observation(h_timer, report.stage_timing_enabled);
    SymmetrixMh1NodeProgramForwardArgsV1 args{};
    args.struct_size = static_cast<std::uint32_t>(sizeof(args));
    args.layer = 0;
    args.num_nodes = static_cast<std::int64_t>(nodes);
    args.layer_input = layer_input;
    // The factored h0 body receives no messages: its pre-gate slab already
    // carries Phi0 @ Q, so only factored linear_1 work is omitted.
    args.messages = nullptr;
    args.node_density = densities;
    args.linear_parameters = linear_parameters;
    bind_mh1_product_tree_args(workspace, 0u, args);
    args.node_species = workspace.forward.node_species.device_data();
    args.h0_residual = workspace.h0_residual.device_data();
    args.h0_residual_width =
        static_cast<std::int32_t>(workspace.h0_residual_width);
    args.up = up;
    args.pre_gate = stage.pre_gate.device_data();
    args.interaction_output = stage.interaction_output.device_data();
    args.layer_output = node_program;
    args.gated = stage.gated.device_data();
    args.skip_block = stage.skip_block.device_data();
    args.contracted = stage.contracted.device_data();
    // Layer 0's residual is the reduced table; it has no residual row.
    args.residual_output = nullptr;
    node_program_module.launch_mh1_factored_stage(args, execution_stream());
    ++report.factored_h0_launches;
    h_observation.stop();
}

// Execution-space pointer selection: a host build passes the host views, a
// device build passes the plan's device mirrors. The host fields stay the
// assembly side even on a device build (the reverse's schedules are built from
// them), so both are always present.
template <typename Scalar>
const std::int32_t* selected_node_types(
    const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->node_types
                                   : graph.node_types;
}

template <typename Scalar>
const std::int32_t* selected_neigh_types(
    const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->neigh_types
                                   : graph.neigh_types;
}

template <typename Scalar>
const std::int32_t* selected_num_neigh(
    const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->num_neigh
                                   : graph.num_neigh;
}

template <typename Scalar>
const std::int32_t* selected_sources(
    const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->sources : graph.sources;
}

template <typename Scalar>
const double* selected_radius(const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->radius : graph.radius;
}

template <typename Scalar>
const Scalar* selected_harmonics(const Mh1PipelineForwardGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->harmonics
                                   : graph.harmonics;
}

template <typename Scalar>
const Scalar* selected_spline_coefficients(
    const Mh1PipelineForwardLayerTablesT<Scalar>& table)
{
    return table.device_spline != nullptr ? table.device_spline->coefficients
                                          : table.spline.coefficients;
}

template <typename Scalar>
const int* selected_global_types(
    const Mh1PipelineForwardLayerTablesT<Scalar>& table)
{
    return table.device != nullptr ? table.device->global_types
                                   : table.global_types;
}

template <typename Scalar>
const Scalar* selected_output_mask(
    const Mh1PipelineForwardLayerTablesT<Scalar>& table)
{
    return table.device != nullptr ? table.device->output_mask
                                   : table.output_mask;
}

template <typename Scalar>
const std::int32_t* selected_embedding_model_indices(
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding)
{
    return embedding.device != nullptr ? embedding.device->model_indices
                                       : embedding.model_indices;
}

template <typename Scalar>
const std::int32_t* selected_embedding_instructions(
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding)
{
    return embedding.device != nullptr ? embedding.device->instructions
                                       : embedding.instructions;
}

template <typename Scalar>
const Scalar* selected_embedding_path_weights(
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding)
{
    return embedding.device != nullptr ? embedding.device->path_weights
                                       : embedding.path_weights;
}

template <typename Scalar>
const Scalar* selected_embedding_weights(
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding)
{
    return embedding.device != nullptr ? embedding.device->weights
                                       : embedding.weights;
}

template <typename Scalar>
const Scalar* selected_embedding_output_mask(
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding)
{
    return embedding.device != nullptr ? embedding.device->output_mask
                                       : embedding.output_mask;
}

// Device builds require the mirrors: a null mirror would launch a kernel
// against a host address, which is exactly the silent fallback this task
// forbids.
template <typename Scalar>
void require_device_mirrors(
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    const Mh1PipelineForwardLayerTablesT<Scalar>* tables)
{
    if constexpr (is_host_execution_space())
        return;
    else {
        if (graph.device == nullptr)
            reject("a device build needs the graph's execution-space mirror");
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
            const auto& table = tables[layer];
            if (table.device == nullptr || table.device_spline == nullptr)
                reject("a device build needs layer " + std::to_string(layer)
                    + "'s execution-space table mirrors");
            if (table.device->global_types == nullptr
                || table.device->output_mask == nullptr
                || table.device_spline->coefficients == nullptr)
                reject("a device build needs every layer "
                    + std::to_string(layer) + " table mirror pointer");
        }
        if (embedding.device == nullptr)
            reject("a device build needs the embedding program's "
                "execution-space mirror");
    }
}

void require_pointer(const void* pointer, const char* name)
{
    if (pointer == nullptr)
        reject(std::string("'") + name + "' is null");
}

void require_count(const std::size_t value, const char* name)
{
    if (value == 0)
        reject(std::string("'") + name + "' is zero");
}

template <typename Value>
void zero_range(Value* pointer, const std::size_t elements)
{
    Kokkos::parallel_for("mh1 forward zero", elements,
        KOKKOS_LAMBDA(const std::size_t index) { pointer[index] = Value(0); });
}

// One layer's node-program pack: the seven packet arenas concatenated in the
// renderer's declared field order. The arenas are the walk's own pack source
// (M5 Task 3 R2); the whole-module runtime array is never read.
template <typename Scalar>
void fill_node_program_pack(Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::size_t layer)
{
    auto& buffer = workspace.forward.layers[layer].linear_parameters;
    std::size_t offset = 0;
    for (const auto field : mh1_pipeline_node_program_pack_fields[layer]) {
        const auto& arena =
            workspace.parameters[static_cast<std::size_t>(field)];
        const std::size_t count = arena.size();
        if (count == 0)
            reject("packet arena '" + std::string(mh1_pipeline_field_name(
                static_cast<std::size_t>(field)))
                + "' is unsized; fill the workspace's parameter arenas "
                "before the walk");
        if (offset + count > buffer.size())
            reject("node-program pack overflow at layer "
                + std::to_string(layer));
        std::copy_n(arena.host_data(), count, buffer.host_data() + offset);
        offset += count;
    }
    if (offset != buffer.size())
        reject("node-program pack size " + std::to_string(buffer.size())
            + " != the arena concatenation " + std::to_string(offset)
            + " at layer " + std::to_string(layer));
    buffer.sync_to_device();
}

} // namespace

template <typename Scalar>
bool mh1_pipeline_up_bitwise_equal(
    const Scalar* launch_a, const Scalar* launch_b, const std::size_t elements)
{
    if (launch_a == nullptr || launch_b == nullptr)
        return false;
    if constexpr (is_host_execution_space()) {
        return elements == 0
            || std::memcmp(launch_a, launch_b, elements * sizeof(Scalar)) == 0;
    } else {
        // Compare the representation, not the value: a double's bit pattern
        // is one 64-bit word, a float's one 32-bit word.
        using bits_type = std::conditional_t<sizeof(Scalar) == sizeof(double),
            std::uint64_t, std::uint32_t>;
        int divergent = 0;
        Kokkos::parallel_reduce("mh1 up bitwise cross-check", elements,
            KOKKOS_LAMBDA(const std::size_t index, int& bad) {
                const auto* bits_a =
                    reinterpret_cast<const bits_type*>(launch_a);
                const auto* bits_b =
                    reinterpret_cast<const bits_type*>(launch_b);
                if (bits_a[index] != bits_b[index])
                    ++bad;
            }, divergent);

        return divergent == 0;
    }
}

template <typename Scalar>
bool mh1_pipeline_up_probe_unchanged(
    const Scalar* probe, const Scalar sentinel, const std::size_t elements)
{
    if (probe == nullptr)
        return false;
    if constexpr (is_host_execution_space()) {
        for (std::size_t index = 0; index < elements; ++index)
            if (std::memcmp(probe + index, &sentinel, sizeof(Scalar)) != 0)
                return false;
        return true;
    } else {
        using bits_type = std::conditional_t<sizeof(Scalar) == sizeof(double),
            std::uint64_t, std::uint32_t>;
        bits_type sentinel_bits;
        std::memcpy(&sentinel_bits, &sentinel, sizeof(Scalar));
        int divergent = 0;
        Kokkos::parallel_reduce("mh1 up read-only probe", elements,
            KOKKOS_LAMBDA(const std::size_t index, int& bad) {
                const auto* bits = reinterpret_cast<const bits_type*>(probe);
                if (bits[index] != sentinel_bits)
                    ++bad;
            }, divergent);
        return divergent == 0;
    }
}

std::uint64_t mh1_pipeline_first_unmapped(
    const std::int32_t* types, const std::size_t count,
    const std::int32_t* vocabulary, const std::size_t vocabulary_count,
    std::uint64_t* scratch)
{
    if (scratch == nullptr)
        return mh1_pipeline_validation_none;
    using launch_view =
        Kokkos::View<std::uint64_t*, Kokkos::MemoryUnmanaged>;
    launch_view packed(scratch, 1);
    Kokkos::parallel_for("mh1 validation init", 1,
        KOKKOS_LAMBDA(const int) {
            packed(0) = mh1_pipeline_validation_none;
        });
    if (count != 0 && types != nullptr) {
        int unmatched = 0;
        Kokkos::parallel_reduce("mh1 validation scan", count,
            KOKKOS_LAMBDA(const std::size_t index, int& bad) {
                bool found = false;
                for (std::size_t entry = 0; entry < vocabulary_count; ++entry)
                    if (vocabulary[entry] == types[index]) {
                        found = true;
                        break;
                    }
                if (!found) {
                    Kokkos::atomic_min(&packed(0),
                        mh1_pipeline_validation_pack(
                            index, types[index]));
                    ++bad;
                }
            }, unmatched);
    }

    Kokkos::View<std::uint64_t*, Kokkos::HostSpace> host(
        "mh1 validation host", 1);
    Kokkos::deep_copy(host, packed);
    return host(0);
}

// One layer's node-program pack, memoized per admitted bundle generation. The
// pack is model-derived, so a bundle reload (or a later per-artifact swap)
// refills it only when the generation actually changed.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_pack(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t layer,
    const std::uint64_t bundle_generation, Mh1PipelineForwardReport& report)
{
    auto& scratch = workspace.forward.layers[layer];
    if (scratch.linear_parameters_generation != bundle_generation) {
        fill_node_program_pack(workspace, layer);
        scratch.linear_parameters_generation = bundle_generation;
        ++report.linear_parameter_packs;
    }
}

// One layer's sole-producer `up` and the density accumulator's zero. Layer 0
// gathers the reduced per-element table through the graph's species rows;
// layer 1 launches the artifact interlude. Both are complete before the radial
// and h stages consume them.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_up(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, const std::size_t layer,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& node_program_module,
    Mh1PipelineForwardReport& report)
{
    auto& stage = workspace.layer_scratch[layer];
    auto& payload = *workspace.slot;
    const auto& widths = workspace.widths.layers[layer];
    const std::size_t nodes = graph.num_nodes;
    const std::size_t message_dim = widths.messages;
    const std::size_t up_dim = widths.up;
    if (table.output_mask_dimension != message_dim)
        reject("layer " + std::to_string(layer) + " output mask has "
            + std::to_string(table.output_mask_dimension) + " slots but the "
            "message width is " + std::to_string(message_dim));

    const Scalar* layer_input = layer == 0
        ? payload.node_embeddings.device_data()
        : payload.layers[0].node_program.device_data();
    Scalar* up = stage.up.device_data();
    Scalar* densities = payload.layers[layer].densities.device_data();
    const Scalar* linear_parameters =
        workspace.forward.layers[layer].linear_parameters.device_data();

    // The radial stage stores every message element (l-major, the h stage's
    // layout) and accumulates the density with `+=`, so only the density
    // starts at zero here; `messages` is zeroed where nothing overwrites it
    // (the probe and an edgeless graph).
    zero_range(densities, nodes);

    // The interlude is the sole producer of layer 1's `up`; layer 0's `up`
    // is the reduced per-element table gathered through the graph's species
    // rows. Both are complete before the radial and h stages consume them.
    if (layer == 0) {
        if (workspace.h0_up.empty()
            || workspace.h0_residual.empty()
            || workspace.h0_model_indices.empty())
            reject("layer 0's reduced h0 tables are unset; fill them once "
                "with fill_mh1_pipeline_h0_tables");
        const std::int32_t* node_types = selected_node_types(graph);
        const int table_rows = static_cast<int>(workspace.h0_table_rows);
        int* species = workspace.forward.node_species.device_data();
        Kokkos::parallel_for("mh1 forward h0 species", nodes,
            KOKKOS_LAMBDA(const std::size_t node) {
                const int local = node_types[node];
                species[node] = local >= 0 && local < table_rows ? local : -1;
            });
        if constexpr (is_host_execution_space()) {
            // Graph species are exported local rows; model_indices maps such
            // a row to its model element, not the other way around.
            for (std::size_t node = 0; node < nodes; ++node) {
                const int local = node_types[node];
                if (local < 0 || local >= table_rows)
                    reject("layer 0 node " + std::to_string(node)
                        + " has an element outside the exported h0 species "
                        "domain");
            }
        }
        const Scalar* h0_up = workspace.h0_up.device_data();
        Kokkos::parallel_for("mh1 forward h0 up gather", nodes * up_dim,
            KOKKOS_LAMBDA(const std::size_t flat) {
                const std::size_t node = flat / up_dim;
                const std::size_t slot = flat % up_dim;
                up[flat] = h0_up[static_cast<std::size_t>(species[node])
                    * up_dim + slot];
            });
    } else {
        if (workspace.h1_bias.empty()
            || workspace.forward.node_species.empty())
            reject("layer 1's composed H1_bias table or the exported species "
                "rows are unset; fill the h1 tables and run the layer-0 "
                "forward first");
        StageObservation observation(report.timings.h1_up_interlude,
            report.stage_timing_enabled);
        node_program_module.launch_mh1_up_interlude(
            layer_input, linear_parameters, workspace.h1_bias.device_data(),
            workspace.forward.node_species.device_data(), up,
            static_cast<std::int32_t>(nodes), execution_stream());
        observation.stop();
        ++report.up_interludes;
    }
}

// Task 3's tiled h launchers, defined beside the production h stage below.
template <typename Scalar>
void require_mh1_pipeline_forward_tile_grid(
    const Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t nodes);
template <typename Scalar>
void launch_mh1_pipeline_forward_h_tile(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t layer,
    std::size_t first, std::size_t rows, Scalar* up,
    const execution::OperatorModule& node_program_module);

// The layer-1 h stage's read-only `up` ownership probe, memoized per (bundle
// generation, h-artifact generation). Layer 0's table gather is regenerated
// every evaluation, so it has no interlude to probe. The real h launch still
// runs every evaluation; only this sentinel non-write probe is memoized.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_probe(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, const std::size_t layer,
    const std::uint64_t bundle_generation,
    const std::uint64_t artifact_generation,
    const execution::OperatorModule& node_program_module,
    Mh1PipelineForwardReport& report)
{
    if (layer == 0)
        return;
    auto& scratch = workspace.forward.layers[layer];
    if (scratch.up_validated_generation == bundle_generation
        && scratch.up_validated_artifact_generation == artifact_generation)
        return;
    auto& stage = workspace.layer_scratch[layer];
    auto& payload = *workspace.slot;
    auto& state = payload.layers[layer];
    const auto& widths = workspace.widths.layers[layer];
    const std::size_t nodes = graph.num_nodes;
    const std::size_t message_dim = widths.messages;
    const std::size_t up_dim = widths.up;
    const Scalar* layer_input = payload.layers[0].node_program.device_data();
    // Sized only when the probe actually runs (once per bundle/artifact
    // generation) and released once it passes: the buffer is not part of a
    // steady-state evaluation's retained memory.
    scratch.up_probe.reserve(nodes * up_dim);
    Scalar* up_probe = scratch.up_probe.device_data();
    Scalar* messages = state.messages.device_data();
    Scalar* densities = state.densities.device_data();
    Scalar* node_program = state.node_program.device_data();
    const Scalar* linear_parameters = scratch.linear_parameters.device_data();

    StageObservation observation(report.timings.h1_forward_probe,
        report.stage_timing_enabled);
    constexpr Scalar up_probe_sentinel = Scalar(777);
    Kokkos::parallel_for("mh1 up probe sentinel", nodes * up_dim,
        KOKKOS_LAMBDA(const std::size_t index) {
            up_probe[index] = up_probe_sentinel;
        });
    SymmetrixMh1NodeProgramForwardArgsV1 args{};
    if (workspace.tile_mode == Mh1PipelineTileMode::tiled) {
        // One tile of the fixed grid proves the ownership contract: the h
        // body may only read its `up` input, and one tile exercises the same
        // rendered body. The tile-sized scratch stands in for the stage
        // buffers, and every row outside the tile keeps its sentinel.
        require_mh1_pipeline_forward_tile_grid(workspace, nodes);
        const std::size_t first = workspace.tile_first;
        const std::size_t rows = nodes > first
            ? std::min(workspace.tile_rows, nodes - first) : 0;
        zero_range(messages, nodes * message_dim);
        launch_mh1_pipeline_forward_h_tile(workspace, layer, first, rows,
            up_probe, node_program_module);
    } else {
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.layer = static_cast<std::uint32_t>(layer);
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.layer_input = layer_input;
        zero_range(messages, nodes * message_dim);
        args.messages = messages;
        args.node_density = densities;
        args.linear_parameters = linear_parameters;
        args.up = up_probe;
        args.pre_gate = stage.pre_gate.device_data();
        args.interaction_output = stage.interaction_output.device_data();
        args.layer_output = node_program;
        args.gated = stage.gated.device_data();
        args.skip_block = stage.skip_block.device_data();
        args.contracted = stage.contracted.device_data();
        args.residual_output = stage.residual_output.device_data();
        bind_mh1_product_tree_args(workspace, 1u, args);
        args.node_species = workspace.forward.node_species.device_data();

        node_program_module.launch_mh1_stage(args, execution_stream());
    }
    ++report.node_program_launches;
    ++report.up_validation_launches;
    // Compare representations on the launch side: any h-phase write,
    // including a signed-zero or NaN-payload change, violates ownership.
    if (!mh1_pipeline_up_probe_unchanged(
            up_probe, up_probe_sentinel, nodes * up_dim))
        reject("layer " + std::to_string(layer)
            + " h forward wrote its read-only up input");
    scratch.up_validated_generation = bundle_generation;
    scratch.up_validated_artifact_generation = artifact_generation;
    scratch.up_probe.release();
    observation.stop();
}

// M4.4 5A/5B: decide and record the explicit factored layer-0 route for one
// evaluation. Every check runs before the first launch; a refusal names the
// existing legacy route and leaves the whole layer on it. The route record on
// the workspace is the reverse composition's authority, so a factored forward
// and an unfactored layer-0 reverse can never be paired.
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_route(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial_module,
    const execution::OperatorModule& node_program_module,
    const execution::OperatorModule* radial_reverse,
    const execution::OperatorModule* node_program_reverse,
    Mh1PipelineForwardReport& report)
{
    auto& record = workspace.factored_l0;
    record.forward_route = "legacy";
    record.forward_route_reason.clear();
    record.forward_route_requested = table.factored_requested;
    record.forward_route_evaluated = true;
    record.forward_route_nodes = graph.num_nodes;
    record.forward_route_edges = graph.num_edges;
    if (!table.factored_requested)
        return;
    // A factored forward discards the legacy message/source state. Admit it
    // only when the matching reverse pair is also present.
    if (radial_reverse == nullptr || node_program_reverse == nullptr)
        reject("the factored l0 route needs the admitted layer-0 reverse "
            "artifact pair");
    if (!radial_reverse->mh1_factored_entry_ready())
        set_mh1_pipeline_factored_l0_unavailable(workspace,
            "factored l0 requires the radial reverse artifact's factored "
            "entry");
    else if (!node_program_reverse->mh1_factored_entry_ready())
        set_mh1_pipeline_factored_l0_unavailable(workspace,
            "factored l0 requires the node-program reverse artifact's "
            "factored entry");
    const std::string reason = prepare_factored_l0(
        workspace, graph, radial_module, node_program_module);
    if (reason.empty()) {
        workspace.factored_l0.forward_route = "factored";
        report.l0_route = "factored";
        return;
    }
    workspace.factored_l0.forward_route_reason = reason;
    report.l0_fallback_reason = reason;
}

// The radial launch over the COMPACT stream, or the explicit factored r0 +
// projection arm once the recorded route selected it. The active receiver CSR
// (`first_neigh`/`num_neigh`) and the compact rows are the graph the stage
// reads: inactive candidates were removed by the evaluator's producer, so the
// block boundaries are defined over the surviving edges, the accumulation
// stays receiver-major and ascending, and the capacity tail is never read.
// Layer 0 and the factored r0 arm pass 1024, the oracle's streamed partition;
// layer 1 passes 0, the stage's `num_edges` sentinel, for one block per
// receiver (messages/densities banded, not bitwise).
template <typename Scalar>
void execute_mh1_pipeline_forward_layer_radial(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, const std::size_t layer,
    const Mh1PipelineForwardLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial_module,
    Mh1PipelineForwardReport& report)
{
    // Layer 1 runs one internal block per receiver: 0 is the stage's
    // "resolve to num_edges" sentinel. Layer 0 and the factored r0 route keep
    // the oracle's streamed 1024-edge blocks.
    const std::uint32_t radial_edge_block_size =
        layer == 1 ? 0u
                   : static_cast<std::uint32_t>(
                         mh1_pipeline_forward_block_size);
    report.radial_edge_block_size[layer] = radial_edge_block_size;
    auto& stage = workspace.layer_scratch[layer];
    auto& state = workspace.slot->layers[layer];
    const auto& widths = workspace.widths.layers[layer];
    const std::size_t nodes = graph.num_nodes;
    const std::size_t message_dim = widths.messages;
    Scalar* up = stage.up.device_data();
    Scalar* messages = state.messages.device_data();
    Scalar* densities = state.densities.device_data();
    StageTimer& radial_timer = layer == 0 ? report.timings.r0_forward
                                          : report.timings.r1_forward;
    if (layer == 0 && workspace.factored_l0.forward_route_evaluated
        && workspace.factored_l0.forward_route == "factored") {
        execute_factored_l0_radial(workspace, graph, radial_module, report,
            radial_timer);
        return;
    }

    SymmetrixMh1RadialSplineV1 radial{};
    radial.struct_size = static_cast<std::uint32_t>(sizeof(radial));
    radial.edge_types = table.spline.edge_types;
    radial.intervals = table.spline.intervals;
    radial.functions = table.spline.functions;
    radial.h = table.spline.h;
    radial.x0 = table.spline.x0;
    radial.coefficients = selected_spline_coefficients(table);

    const auto& compact = workspace.compact;
    std::int64_t active_edges = static_cast<std::int64_t>(graph.num_edges);
    if constexpr (is_host_execution_space())
        // The host build may use its directly accessible active count; a
        // device build never reads it back, so it always launches and lets
        // the receiver ranges bound the body.
        active_edges = static_cast<std::int64_t>(
            compact.receiver_offsets.data()[nodes]);
    if (active_edges > 0 || !is_host_execution_space()) {
        StageObservation observation(radial_timer,
            report.stage_timing_enabled);
        SymmetrixMh1RadialForwardArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.num_nodes = static_cast<std::int64_t>(nodes);
        // The launch record is capacity-sized (the allocation); the body is
        // bounded by the device-resident active offsets tail.
        args.num_edges = static_cast<std::int64_t>(graph.num_edges);
        args.active_type_count = static_cast<std::uint32_t>(
            table.global_type_count);
        args.edge_block_size = radial_edge_block_size;
        args.radial = radial;
        args.node_types = compact.node_types.data();
        args.num_neigh = compact.active_counts.data();
        args.first_neigh = compact.receiver_offsets.data();
        args.type_offsets = compact.type_offsets.data();
        args.type_counts = compact.type_counts.data();
        args.type_edges = compact.type_edges.data();
        args.neigh_indices = compact.sources.data();
        args.neigh_types = compact.neigh_types.data();
        args.radius = compact.radius.data();
        args.harmonics_values = compact.harmonics.data();
        args.neighbor_features = up;
        args.output_mask = selected_output_mask(table);
        args.node_density = densities;
        args.output = messages;
        radial_module.launch_mh1_stage(args, execution_stream());
        ++report.radial_block_launches;
        if (layer == 0)
            ++report.legacy_l0_r0_launches;

        observation.stop();
    } else {
        zero_range(messages, nodes * message_dim);
    }
}

// The real h launch on the walk's own l-major messages and densities, or the
// factored h0 launch once the recorded route selected it. M2.2's product
// contract writes M0/M1 (the composed `sc0` contributions live in `H1_bias`,
// `H2_bias`, and the atomic-energy shift), so layer 0 no longer seeds a skip
// slab.

// The walk's fixed grid, refusing a zero grid by name (R8) and a grid chosen
// for another graph. `begin_mh1_pipeline_walk` re-selects the grid per walk,
// so a mismatched count is a caller error, not something to paper over with a
// default tile.
template <typename Scalar>
void require_mh1_pipeline_forward_tile_grid(
    const Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::size_t nodes)
{
    // Task 3d: the tiled h forward runs on both execution spaces; the device
    // artifact carries its own tile phase family and refuses a missing twin by
    // name in the launcher. Task 4d extends the same contract to the h
    // reverse, Task 7d to the radial reverse, and Task 6e to the fold, which
    // shares the h1 reverse artifact's tile family.
    if (workspace.tile_rows == 0)
        reject("the tiled h forward requires a chosen non-zero tile grid; "
            "tile_rows is 0 (call begin_mh1_pipeline_walk for this walk)");
    const std::size_t first = workspace.tile_first;
    const std::size_t remaining = nodes > first ? nodes - first : 0;
    const std::size_t expected = remaining == 0 ? 0
        : (remaining + workspace.tile_rows - 1) / workspace.tile_rows;
    if (workspace.tile_count != expected)
        reject("the tiled h forward grid is "
            + std::to_string(workspace.tile_count) + " tiles of "
            + std::to_string(workspace.tile_rows) + " rows, but the graph's "
            + std::to_string(nodes) + " nodes need "
            + std::to_string(expected)
            + "; call begin_mh1_pipeline_walk for this graph");
}

// One row tile's staged h-forward packet (Task 3). The staged node tensors
// are l-major over the full node count, so a tile of rows
// `[first, first + rows)` cannot be reached by offsetting a base pointer: the
// resident tensors keep their full-N base pointer and the packet carries the
// tile's first row and their l-major prefix stride. The node-indexed inputs
// (`node_species`, `node_density`) are node-major and take the `first` row
// offset directly; the tile-sized forward scratch inherits the packet's
// `num_nodes` as its stride. `tile_resident` marks the two seam tensors the
// node-state policy kept full-N; every other tile field is Task 2's forward
// scratch. `up` is resident full-N under every policy (R10): the h body reads
// it read-only.
template <typename Scalar>
void fill_mh1_pipeline_forward_tile_args(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t layer,
    const std::size_t first, const std::size_t rows, Scalar* up,
    SymmetrixMh1NodeProgramForwardArgsV1& args)
{
    auto& payload = *workspace.slot;
    auto& stage = workspace.layer_scratch[layer];
    auto& state = payload.layers[layer];
    auto& tile = workspace.tile_scratch[layer];
    const bool pre_gate_resident =
        workspace.field_is_resident(layer, "pre_gate");
    const bool interaction_resident =
        workspace.field_is_resident(layer, "interaction_output");
    args.struct_size = static_cast<std::uint32_t>(sizeof(args));
    args.layer = static_cast<std::uint32_t>(layer);
    args.num_nodes = static_cast<std::int64_t>(rows);
    args.tile_first = static_cast<std::int64_t>(first);
    args.tile_node_stride = static_cast<std::int64_t>(workspace.num_nodes);
    args.tile_resident = (pre_gate_resident ? 1u : 0u)
        | (interaction_resident ? 2u : 0u);
    args.layer_input = layer == 0
        ? payload.node_embeddings.device_data()
        : payload.layers[0].node_program.device_data();
    args.messages = state.messages.device_data();
    args.node_density = state.densities.device_data() + first;
    args.linear_parameters =
        workspace.forward.layers[layer].linear_parameters.device_data();
    bind_mh1_product_tree_args(workspace, args.layer, args);
    args.node_species = workspace.forward.node_species.device_data() + first;
    if (layer == 0) {
        args.h0_residual = workspace.h0_residual.device_data();
        args.h0_residual_width =
            static_cast<std::int32_t>(workspace.h0_residual_width);
    }
    args.up = up;
    args.pre_gate = pre_gate_resident
        ? stage.pre_gate.device_data() : tile.pre_gate.device_data();
    args.interaction_output = interaction_resident
        ? stage.interaction_output.device_data()
        : tile.interaction_output.device_data();
    args.layer_output = state.node_program.device_data();
    args.gated = tile.gated.device_data();
    args.skip_block = tile.skip_block.device_data();
    args.contracted = tile.contracted.device_data();
    // Layer 0's residual is the reduced table; it has no residual row.
    args.residual_output = layer == 0
        ? nullptr : tile.residual_output.device_data();
}

// One tile launch of the production h forward. `rows` is already clamped to
// the graph; a zero-row tile is never launched.
template <typename Scalar>
void launch_mh1_pipeline_forward_h_tile(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t layer,
    const std::size_t first, const std::size_t rows, Scalar* up,
    const execution::OperatorModule& node_program_module)
{
    if (rows == 0)
        return;
    SymmetrixMh1NodeProgramForwardArgsV1 args{};
    fill_mh1_pipeline_forward_tile_args(
        workspace, layer, first, rows, up, args);
    node_program_module.launch_mh1_stage(args, execution_stream());
}

// The whole fixed grid of one layer's h forward: the untiled launch runs one
// stage over every node, the tiled launch runs the same stage over each
// `[first, first + rows)` tile.
template <typename Scalar>
void launch_mh1_pipeline_forward_h_grid(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t layer,
    const std::size_t nodes, Scalar* up,
    const execution::OperatorModule& node_program_module,
    Mh1PipelineForwardReport& report)
{
    require_mh1_pipeline_forward_tile_grid(workspace, nodes);
    std::size_t first = workspace.tile_first;
    while (first < nodes) {
        const std::size_t rows = std::min(workspace.tile_rows, nodes - first);
        launch_mh1_pipeline_forward_h_tile(
            workspace, layer, first, rows, up, node_program_module);
        ++report.tile_launches[layer];
        report.tile_node_rows[layer] += rows;
        // The launch accounting follows the launches, not the walks.
        ++report.node_program_launches;
        if (layer == 0)
            ++report.legacy_l0_h0_launches;
        first += rows;
    }
}

template <typename Scalar>
void execute_mh1_pipeline_forward_layer_h(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph, const std::size_t layer,
    const execution::OperatorModule& node_program_module,
    Mh1PipelineForwardReport& report)
{
    auto& stage = workspace.layer_scratch[layer];
    auto& payload = *workspace.slot;
    auto& state = payload.layers[layer];
    const std::size_t nodes = graph.num_nodes;
    StageTimer& h_timer = layer == 0 ? report.timings.h0_forward
                                     : report.timings.h1_forward;
    const Scalar* layer_input = layer == 0
        ? payload.node_embeddings.device_data()
        : payload.layers[0].node_program.device_data();
    Scalar* up = stage.up.device_data();
    Scalar* messages = state.messages.device_data();
    Scalar* densities = state.densities.device_data();
    Scalar* node_program = state.node_program.device_data();
    const Scalar* linear_parameters =
        workspace.forward.layers[layer].linear_parameters.device_data();
    if (workspace.tile_mode == Mh1PipelineTileMode::tiled) {
        // Task 3: the untiled launch below is the unchanged release path; the
        // tiled route is a separate branch over the walk's fixed grid.
        report.tile_mode = mh1_pipeline_tile_mode_name(workspace.tile_mode);
        report.tile_rows = workspace.tile_rows;
        report.tile_count = workspace.tile_count;
        // The factored layer-0 route does not compose with a tiled walk: the
        // reverse's tile body refuses to replay it. The factored l0 stage
        // refuses the same combination at the walk's first factored launch;
        // this guard covers a caller that drives the h stage alone.
        if (layer == 0 && workspace.factored_l0.forward_route_evaluated
            && workspace.factored_l0.forward_route == "factored")
            reject("the tiled factored layer-0 route is not supported: run the "
                "walk untiled for that route, or select "
                "execution_mh1_l0_route='legacy' to keep the walk tiled");
        StageObservation tiled_observation(
            h_timer, report.stage_timing_enabled);
        launch_mh1_pipeline_forward_h_grid(
            workspace, layer, nodes, up, node_program_module, report);
        tiled_observation.stop();
        return;
    }
    if (layer == 0 && workspace.factored_l0.forward_route_evaluated
        && workspace.factored_l0.forward_route == "factored") {
        execute_factored_l0_h(workspace, graph, node_program_module,
            layer_input, linear_parameters, report, h_timer);
        ++report.node_program_launches;
        return;
    }

    StageObservation h_observation(h_timer, report.stage_timing_enabled);
    {
        SymmetrixMh1NodeProgramForwardArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.layer = static_cast<std::uint32_t>(layer);
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.layer_input = layer_input;
        args.messages = messages;
        args.node_density = densities;
        args.linear_parameters = linear_parameters;
        bind_mh1_product_tree_args(workspace, args.layer, args);
        args.node_species =
            workspace.forward.node_species.device_data();
        if (layer == 0) {
            args.h0_residual = workspace.h0_residual.device_data();
            args.h0_residual_width = static_cast<std::int32_t>(
                workspace.h0_residual_width);
        }
        args.up = up;
        args.pre_gate = stage.pre_gate.device_data();
        args.interaction_output = stage.interaction_output.device_data();
        args.layer_output = node_program;
        args.gated = stage.gated.device_data();
        args.skip_block = stage.skip_block.device_data();
        args.contracted = stage.contracted.device_data();
        // Layer 0's residual is the reduced table; it has no residual row.
        args.residual_output = layer == 0
            ? nullptr
            : stage.residual_output.device_data();

        node_program_module.launch_mh1_stage(args, execution_stream());
    }
    h_observation.stop();
    ++report.node_program_launches;
    if (layer == 0)
        ++report.legacy_l0_h0_launches;

}

template <typename Scalar>
Mh1PipelineForwardReport begin_mh1_pipeline_forward(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    const Mh1PipelineForwardLayerTablesT<Scalar>* tables,
    const bool stage_timing_enabled)
{
    // The report is created before validation so the composition's own setup
    // is timed as the `begin` stage; a refusal records nothing because the
    // observation only records on its completed path.
    Mh1PipelineForwardReport report;
    report.stage_timing_enabled = stage_timing_enabled;
    StageObservation begin_observation(report.timings.begin,
        stage_timing_enabled);
    require_count(graph.num_nodes, "num_nodes");
    require_count(graph.harmonics_extent, "harmonics_extent");
    require_pointer(graph.node_types, "node_types");
    require_pointer(graph.num_neigh, "num_neigh");
    require_count(embedding.num_attributes, "embedding num_attributes");
    require_count(embedding.output_dimension, "embedding output_dimension");
    require_pointer(embedding.model_indices, "embedding model_indices");
    // The `e` interlude's output IS layer 0's `layer_input`: a program of any
    // other width would make the h stage read past (or short of) the rows the
    // interlude wrote, so the mismatch refuses here instead.
    if (embedding.output_dimension
        != workspace.widths.layers[0].layer_input)
        reject("embedding output dimension "
            + std::to_string(embedding.output_dimension)
            + " != layer 0 layer_input width "
            + std::to_string(workspace.widths.layers[0].layer_input));
    if (embedding.num_instructions > 0) {
        require_pointer(embedding.instructions, "embedding instructions");
        require_pointer(embedding.path_weights, "embedding path_weights");
        require_pointer(embedding.weights, "embedding weights");
        require_pointer(embedding.output_mask, "embedding output_mask");
    }
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        require_pointer(tables[layer].spline.coefficients,
            "spline coefficients");
        require_pointer(tables[layer].output_mask, "layer output_mask");
        require_count(tables[layer].global_type_count, "global_type_count");
        require_pointer(tables[layer].global_types, "global_types");
    }
    require_device_mirrors(graph, embedding, tables);
    if (workspace.num_nodes != graph.num_nodes
        || workspace.num_edges != graph.num_edges)
        reject("workspace extents (" + std::to_string(workspace.num_nodes)
            + ", " + std::to_string(workspace.num_edges)
            + ") do not match the graph's (" + std::to_string(graph.num_nodes)
            + ", " + std::to_string(graph.num_edges)
            + "); ensure the workspace for this graph first");

    ensure_mh1_pipeline_forward_scratch(workspace.forward, workspace.topology,
        workspace.widths, graph.num_nodes, graph.num_edges,
        graph.harmonics_extent, embedding.num_attributes);

    // The compact stream: the evaluator's geometry routes produce it before
    // the composition; a direct qualification call (the composition harness)
    // hands the candidate arrays here and the producer compacts them in
    // explicit-geometry mode. Its harmonics are the caller's qualified
    // table, so only the active rows are copied on that path.
    if (!graph.compact_prepared) {
        if constexpr (!is_host_execution_space()) {
            reject("a device build needs the evaluator to produce the "
                "compact stream (the candidate arrays are launch-side views)");
        } else {
            if (graph.num_edges > 0) {
                require_pointer(graph.neigh_types, "neigh_types");
                require_pointer(graph.sources, "sources");
                require_pointer(selected_radius(graph), "radius");
            }
            if (!(workspace.read_only_tables.cutoff > 0.0))
                reject("the compact producer needs the model cutoff; set the "
                    "workspace's read-only tables first");
            Mh1PipelineCompactTopologyT<Scalar> topology;
            topology.num_nodes = graph.num_nodes;
            topology.capacity = graph.num_edges;
            topology.node_types = graph.node_types;
            topology.num_neigh = graph.num_neigh;
            topology.sources = graph.sources;
            topology.neigh_types = graph.neigh_types;
            topology.global_types = tables[0].global_types;
            topology.global_type_count = tables[0].global_type_count;
            topology.cutoff = workspace.read_only_tables.cutoff;
            Mh1PipelineCompactGeometryT<Scalar> geometry;
            geometry.mode = Mh1PipelineCompactMode::explicit_geometry;
            geometry.radius = graph.num_edges > 0
                ? selected_radius(graph) : nullptr;
            // The forward composition consumes radius and harmonics; its
            // graph view carries no displacement, so the unit direction rows
            // are the reverse producer's (or the evaluator's) output.
            geometry.xyz = nullptr;
            geometry.harmonics = selected_harmonics(graph);
            compact_mh1_pipeline_graph(workspace.compact, topology, geometry,
                true);
        }
    }
    if (graph.num_nodes > workspace.compact.num_nodes
        || graph.num_edges > workspace.compact.capacity)
        reject("the compact stream is sized for ("
            + std::to_string(workspace.compact.num_nodes) + ", "
            + std::to_string(workspace.compact.capacity)
            + ") but the graph has (" + std::to_string(graph.num_nodes)
            + ", " + std::to_string(graph.num_edges) + ")");

    for (std::size_t index = 0; index < mh1_pipeline_stage_count; ++index) {
        const Mh1StageSlot& slot = mh1_pipeline_stage(index);
        if (slot.artifact && !mh1_slot_launches(slot)) {
            report.superseded.emplace_back(slot.name);
            continue;
        }
        report.order.emplace_back(slot.name);
        if (slot.artifact)
            ++report.artifact_slots;
        else
            ++report.interlude_slots;
    }
    if (report.artifact_slots != mh1_pipeline_live_stage_count
        || report.superseded.size() != mh1_pipeline_superseded_stage_count
        || report.interlude_slots != mh1_pipeline_interlude_stage_count)
        reject("sequence v3 executed-order accounting is inconsistent");
    begin_observation.stop();
    return report;
}

template <typename Scalar>
void execute_mh1_pipeline_embedding(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    Mh1PipelineForwardReport& report)
{
    StageObservation e_observation(report.timings.e,
        report.stage_timing_enabled);
    auto& payload = *workspace.slot;
    const std::size_t nodes = graph.num_nodes;

    // ---- e interlude: one-hot attributes through the node embedding -------
    {
        auto& forward = workspace.forward;
        Scalar* attributes = forward.attributes.device_data();
        const std::size_t attribute_count = embedding.num_attributes;
        Kokkos::parallel_for("mh1 forward e attributes",
            nodes * attribute_count, KOKKOS_LAMBDA(const std::size_t flat) {
                attributes[flat] = Scalar(0);
            });

        if (embedding.device == nullptr) {
            // Host arm: the monolith's own seam, unchanged (M7-A Task 7A
            // keeps the host composition byte-identical).
            using index_view = Kokkos::View<const int*, Kokkos::LayoutRight,
                Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
            using attribute_view = Kokkos::View<Scalar**, Kokkos::LayoutRight,
                Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
            using product_view = Kokkos::View<int*, Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>;
            index_view node_types(graph.node_types, nodes);
            index_view model_indices(
                embedding.model_indices, attribute_count);
            attribute_view attrs(attributes, nodes, attribute_count);
            product_view product(
                forward.product_elements.device_data(), nodes);
            mh1_seam_embedding_attributes<Scalar>(
                static_cast<int>(nodes), node_types, model_indices, attrs,
                product);
        } else {
            // Device arm: the SAME one-hot fill as the seam, executed in the
            // launch side's memory (the seam's views are host-only).
            const std::int32_t* node_types = selected_node_types(graph);
            const std::int32_t* model_indices =
                selected_embedding_model_indices(embedding);
            int* product = forward.product_elements.device_data();
            Kokkos::parallel_for("mh1 forward e attributes device", nodes,
                KOKKOS_LAMBDA(const std::size_t node) {
                    const int element = model_indices[node_types[node]];
                    attributes[node * attribute_count
                        + static_cast<std::size_t>(element)] = Scalar(1);
                    product[node] = element;
                });

        }

        Scalar* layer_input = payload.node_embeddings.device_data();
        const std::size_t dimension = embedding.output_dimension;
        const std::int32_t* instructions =
            selected_embedding_instructions(embedding);
        const Scalar* path_weights =
            selected_embedding_path_weights(embedding);
        const Scalar* weights = selected_embedding_weights(embedding);
        const Scalar* output_mask = selected_embedding_output_mask(embedding);
        const std::size_t instruction_count = embedding.num_instructions;
        Kokkos::parallel_for("mh1 forward e linear", nodes * dimension,
            KOKKOS_LAMBDA(const std::size_t flat) {
                const std::size_t node = flat / dimension;
                const std::size_t slot = flat % dimension;
                Scalar value = Scalar(0);
                for (std::size_t index = 0; index < instruction_count;
                     ++index) {
                    const std::int32_t* instruction =
                        instructions + index * 6;
                    const std::int32_t input_offset = instruction[0];
                    const std::int32_t output_offset = instruction[1];
                    const std::int32_t input_multiplicity = instruction[2];
                    const std::int32_t output_multiplicity = instruction[3];
                    const std::int32_t width = instruction[4];
                    const std::int32_t weight_offset = instruction[5];
                    const std::int64_t local =
                        static_cast<std::int64_t>(slot) - output_offset;
                    if (local < 0
                        || local >= static_cast<std::int64_t>(
                            output_multiplicity) * width)
                        continue;
                    const std::size_t component =
                        static_cast<std::size_t>(local) / output_multiplicity;
                    const std::size_t target =
                        static_cast<std::size_t>(local) % output_multiplicity;
                    Scalar term = Scalar(0);
                    for (std::int32_t source = 0;
                         source < input_multiplicity; ++source) {
                        const Scalar weight = weights[weight_offset
                            + source * output_multiplicity + target];
                        const Scalar factor = attributes[node * attribute_count
                            + input_offset + component * input_multiplicity
                            + source];
                        term = term + (path_weights[index] * weight) * factor;
                    }
                    value = value + term;
                }
                layer_input[flat] = value * output_mask[slot];
            });

    }
    e_observation.stop();
}

template <typename Scalar>
void execute_mh1_pipeline_readout(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const execution::OperatorModule& readout_module,
    Mh1PipelineForwardReport& report)
{
    StageObservation readout_observation(report.timings.readout,
        report.stage_timing_enabled);
    auto& payload = *workspace.slot;
    const std::size_t nodes = graph.num_nodes;

    // ---- readout: one launch over both layers (the energy tail is the
    // separate `execute_mh1_pipeline_energy_tail` transition) -------------
    {
        Scalar* layer_output[mh1_pipeline_layer_count]{};
        const void* readout_parameters[mh1_pipeline_layer_count]{};
        void* layer_adjoint[mh1_pipeline_layer_count]{};
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count;
             ++layer) {
            layer_output[layer] = payload.layers[layer].node_program
                .device_data();
            const auto field = static_cast<std::size_t>(layer == 0
                ? Mh1PipelineDynamicField::layer_0_readout
                : Mh1PipelineDynamicField::layer_1_readout);
            readout_parameters[layer] = workspace.parameters[field]
                .device_data();
            layer_adjoint[layer] = payload.layers[layer].node_program_adjoint
                .device_data();
            zero_range(payload.layers[layer].node_program_adjoint
                .device_data(),
                nodes * workspace.widths.layers[layer].layer_output);
        }
        double* energies = payload.node_energies.device_data();
        zero_range(energies, nodes);

        const auto& tables_readonly = workspace.read_only_tables;
        if (tables_readonly.atomic_energies == nullptr)
            reject("the workspace's atomic-energy table is unset");
        if constexpr (Mh1PipelineDoubleBuffer::mirrored) {
            if (tables_readonly.atomic_energies_device == nullptr)
                reject("the workspace's device atomic-energy table is unset");
        }
        if (workspace.atomic_energy_shift.empty())
            reject("the workspace's per-species atomic-energy shift is unset; "
                "fill it once with fill_mh1_pipeline_h1_tables");
        if (workspace.forward.node_species.empty())
            reject("the exported species rows are unset; run the forward "
                "composition's species derivation first");
        const int* species_rows =
            workspace.forward.node_species.device_data();

        SymmetrixMh1ReadoutArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.layer_count = mh1_pipeline_layer_count;
        // The composed `q`/`w2` carry the model scale, so the readout
        // accumulates the unscaled contribution and seeds the composed
        // adjoints directly; the energy tail adds the reduced per-species
        // shift without scaling again.
        args.energy_scale = 0.0;
        args.node_species = species_rows;
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count;
             ++layer) {
            args.layer_output[layer] = layer_output[layer];
            args.readout_parameters[layer] = readout_parameters[layer];
            args.layer_output_adjoint[layer] = layer_adjoint[layer];
        }
        args.node_energies = energies;
        readout_module.launch_mh1_stage(args, execution_stream());
        ++report.readout_launches;
        readout_observation.stop();
    }
}

template <typename Scalar>
void execute_mh1_pipeline_energy_tail(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    Mh1PipelineForwardReport& report)
{
    StageObservation energy_tail_observation(report.timings.energy_tail,
        report.stage_timing_enabled);
    auto& payload = *workspace.slot;
    const std::size_t nodes = graph.num_nodes;
    const auto& tables_readonly = workspace.read_only_tables;
    const int* species_rows = workspace.forward.node_species.device_data();
    double* energies = payload.node_energies.device_data();

    // The launch side reads the device mirror on a device build; the host
    // pointer is its own launch-side pointer on a host build. Never fall back
    // to the host pointer on a device build: on HMM/ATS systems that reads
    // host memory silently, and on other GPUs it faults with illegal address.
    const double* atomic = nullptr;
    if constexpr (Mh1PipelineDoubleBuffer::mirrored) {
        if (tables_readonly.atomic_energies_device == nullptr)
            reject("the workspace's device atomic-energy table is unset");
        atomic = tables_readonly.atomic_energies_device;
    } else {
        atomic = tables_readonly.atomic_energies;
    }
    const double* shift = workspace.atomic_energy_shift.device_data();
    const std::int32_t* node_types = selected_node_types(graph);
    Kokkos::parallel_for("mh1 forward energy tail", nodes,
        KOKKOS_LAMBDA(const std::size_t node) {
            energies[node] = atomic[node_types[node]]
                + shift[static_cast<std::size_t>(species_rows[node])]
                + energies[node];
        });
    energy_tail_observation.stop();
}

void require_mh1_pipeline_forward_accounting(
    const Mh1PipelineForwardReport& report)
{
    // Layer 1 is the only layer with an up interlude; its first evaluation
    // also runs the memoized up-ownership probe (layer 0 gathers its up from
    // the reduced table, which needs no probe). The untiled walk launches one
    // h stage per layer; a tiled walk launches one per tile and records those
    // in `tile_launches`, plus at most that one validation launch.
    const std::size_t tiled_h_launches =
        report.tile_launches[0] + report.tile_launches[1];
    const std::size_t expected_h_launches = tiled_h_launches == 0
        ? mh1_pipeline_layer_count : tiled_h_launches;
    if (report.up_interludes != mh1_pipeline_layer_count - 1
        || report.node_program_launches
            != expected_h_launches + report.up_validation_launches
        || report.up_validation_launches > 1
        || report.linear_parameter_packs > mh1_pipeline_layer_count
        || report.readout_launches != 1)
        reject("forward composition launch accounting is inconsistent");
}

// Exactly two scalar widths exist (see mh1_pipeline_workspace.cpp): the FP32
// route's float and the full-FP64 route's double. These instantiations are
// the only ones the link provides.
template bool mh1_pipeline_up_bitwise_equal<float>(
    const float*, const float*, std::size_t);
template bool mh1_pipeline_up_bitwise_equal<double>(
    const double*, const double*, std::size_t);

template Mh1PipelineForwardReport begin_mh1_pipeline_forward<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    const Mh1PipelineForwardEmbeddingProgramT<float>&,
    const Mh1PipelineForwardLayerTablesT<float>*, bool);
template Mh1PipelineForwardReport begin_mh1_pipeline_forward<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    const Mh1PipelineForwardEmbeddingProgramT<double>&,
    const Mh1PipelineForwardLayerTablesT<double>*, bool);

template void execute_mh1_pipeline_embedding<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    const Mh1PipelineForwardEmbeddingProgramT<float>&,
    Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_embedding<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    const Mh1PipelineForwardEmbeddingProgramT<double>&,
    Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_pack<float>(
    Mh1PipelineWorkspaceT<float>&, std::size_t, std::uint64_t,
    Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_pack<double>(
    Mh1PipelineWorkspaceT<double>&, std::size_t, std::uint64_t,
    Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_up<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    std::size_t, const Mh1PipelineForwardLayerTablesT<float>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_up<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    std::size_t, const Mh1PipelineForwardLayerTablesT<double>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_probe<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    std::size_t, std::uint64_t, std::uint64_t,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_probe<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    std::size_t, std::uint64_t, std::uint64_t,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_route<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    const Mh1PipelineForwardLayerTablesT<float>&,
    const execution::OperatorModule&, const execution::OperatorModule&,
    const execution::OperatorModule*, const execution::OperatorModule*,
    Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_route<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    const Mh1PipelineForwardLayerTablesT<double>&,
    const execution::OperatorModule&, const execution::OperatorModule&,
    const execution::OperatorModule*, const execution::OperatorModule*,
    Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_radial<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    std::size_t, const Mh1PipelineForwardLayerTablesT<float>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_radial<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    std::size_t, const Mh1PipelineForwardLayerTablesT<double>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_forward_layer_h<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    std::size_t, const execution::OperatorModule&,
    Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_forward_layer_h<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    std::size_t, const execution::OperatorModule&,
    Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_readout<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_readout<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    const execution::OperatorModule&, Mh1PipelineForwardReport&);

template void execute_mh1_pipeline_energy_tail<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardGraphT<float>&,
    Mh1PipelineForwardReport&);
template void execute_mh1_pipeline_energy_tail<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardGraphT<double>&,
    Mh1PipelineForwardReport&);

} // namespace symmetrix::mh1_pipeline
