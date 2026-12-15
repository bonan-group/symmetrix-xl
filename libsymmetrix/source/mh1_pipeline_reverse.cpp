#include "mh1_pipeline_reverse.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

// M4.2 Host/FP64 projection seam, defined (and explicitly instantiated) in
// mace_nonlinear_kokkos_impl.tpp. Declared here at global scope, exactly like
// the forward composition, so the factored reverse uses the same Kokkos BLAS
// GEMM path the qualified forward projection and the Python factored oracle
// use. It is a transpose projection by contract: the caller passes the
// prepared Q^T, C = A * Q^T.
template <typename Precision>
void mh1_l0_project_pre_gate(const Precision* phi0, const Precision* q,
    Precision* pre_gate, int num_nodes, int rows_per_node, int k0, int width);

namespace symmetrix::mh1_pipeline {

namespace {

using execution::OperatorModule;

constexpr std::string_view reject_prefix = "mh1 pipeline reverse";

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

// Execution-space pointer selection (see the forward composition). The graph's
// host fields stay the schedule builder's views even on a device build; the
// kernels read the plan's mirrors.
template <typename Scalar>
const std::int32_t* selected_sources(
    const Mh1PipelineReverseGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->sources : graph.sources;
}

template <typename Scalar>
const double* selected_radius(const Mh1PipelineReverseGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->radius : graph.radius;
}

template <typename Scalar>
const double* selected_xyz(const Mh1PipelineReverseGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->xyz : graph.xyz;
}

template <typename Scalar>
const Scalar* selected_harmonics(
    const Mh1PipelineReverseGraphT<Scalar>& graph)
{
    return graph.device != nullptr ? graph.device->harmonics
                                   : graph.harmonics;
}

template <typename Scalar>
const Scalar* selected_output_mask(
    const Mh1PipelineReverseLayerTablesT<Scalar>& table)
{
    return table.stage.device != nullptr ? table.stage.device->output_mask
                                         : table.stage.output_mask;
}

template <typename Scalar>
void require_device_mirrors(
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const Mh1PipelineReverseLayerTablesT<Scalar>* tables,
    const Mh1PipelineReverseLinearT<Scalar>& fold)
{
    if constexpr (is_host_execution_space())
        return;
    else {
        if (graph.device == nullptr)
            reject("a device build needs the graph's execution-space mirror");
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
            if (tables[layer].stage.device == nullptr
                || tables[layer].stage.device_spline == nullptr
                || tables[layer].stage.device_spline->coefficients == nullptr)
                reject("a device build needs layer " + std::to_string(layer)
                    + "'s execution-space table and spline mirrors");
        }
        if (fold.num_paths > 0 && fold.device == nullptr)
            reject("a device build needs the fold's execution-space mirror");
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
    Kokkos::parallel_for("mh1 reverse zero", elements,
        KOKKOS_LAMBDA(const std::size_t index) { pointer[index] = Value(0); });
}

template <typename Value>
void fill_range(Value* pointer, const std::size_t elements, const Value value)
{
    Kokkos::parallel_for("mh1 reverse fill", elements,
        KOKKOS_LAMBDA(const std::size_t index) { pointer[index] = value; });
}

// The coefficients pointer is the execution-space selection, exactly like the
// forward radial stage: the device mirror on a device build, the host view on
// a host build. A pageable host pointer must never reach a CUDA kernel, so the
// caller passes the selected pointer explicitly (M7-A fix round 1).
template <typename Scalar>
SymmetrixMh1RadialSplineV1 make_spline(
    const Mh1PipelineForwardSplineT<Scalar>& spline,
    const Scalar* coefficients)
{
    SymmetrixMh1RadialSplineV1 radial{};
    radial.struct_size = static_cast<std::uint32_t>(sizeof(radial));
    radial.edge_types = spline.edge_types;
    radial.intervals = spline.intervals;
    radial.functions = spline.functions;
    radial.h = spline.h;
    radial.x0 = spline.x0;
    radial.coefficients = coefficients;
    return radial;
}

// The walk's vectorized `_linear_reverse` (mh1_pipeline_walk.py:1329-1402)
// for one node. Every product is a float32 operation in the emitted kernel's
// order — `((path_weight * weight) * mask) * adjoint` — and the accumulation
// is the same two-level association: the targets of one path sum
// sequentially into that path's value, then the path values accumulate.
// Elements are enumerated in node-major ir_mul order and addressed l-major in
// both tensors; uncovered elements are left to the caller's zero fill.
template <typename Scalar>
void fold_node(const Mh1PipelineReverseLinearT<Scalar>& linear,
    const Scalar* parameters, const Scalar* adjoint, Scalar* correction,
    const std::size_t node, const std::size_t nodes)
{
    constexpr std::size_t columns = mh1_pipeline_fold_instruction_columns;
    for (std::size_t index = 0; index < linear.input_dimension; ++index) {
        Scalar value = Scalar(0);
        std::size_t target = 0;
        bool covered = false;
        for (std::size_t path = 0; path < linear.num_paths; ++path) {
            const std::int32_t* instruction = linear.instructions + path * columns;
            const std::int64_t local =
                static_cast<std::int64_t>(index) - instruction[0];
            const std::int64_t width =
                static_cast<std::int64_t>(instruction[2]) * instruction[4];
            if (local < 0 || local >= width)
                continue;
            const std::size_t component =
                static_cast<std::size_t>(local) / instruction[2];
            const std::size_t source =
                static_cast<std::size_t>(local) % instruction[2];
            const std::size_t rows = static_cast<std::size_t>(instruction[4]);
            if (!covered) {
                target = nodes * static_cast<std::size_t>(instruction[7])
                    + (node * rows + component)
                        * static_cast<std::size_t>(instruction[8])
                    + static_cast<std::size_t>(instruction[9]) + source;
                covered = true;
            }
            const Scalar path_weight = linear.path_weights[path];
            const Scalar* weight =
                parameters + instruction[5] + source * instruction[3];
            const Scalar* mask = parameters + instruction[6]
                + component;
            const Scalar* output_adjoint = adjoint
                + nodes * static_cast<std::size_t>(instruction[10])
                + (node * rows + component)
                    * static_cast<std::size_t>(instruction[11])
                + static_cast<std::size_t>(instruction[12]);
            Scalar term_sum = Scalar(0);
            for (std::int32_t target_index = 0;
                 target_index < instruction[3]; ++target_index) {
                const Scalar weight_value = weight[target_index];
                const Scalar mask_value = mask[
                    static_cast<std::size_t>(target_index) * instruction[4]];
                const Scalar term = ((path_weight * weight_value) * mask_value)
                    * output_adjoint[target_index];
                term_sum = term_sum + term;
            }
            value = value + term_sum;
        }
        if (covered)
            correction[target] = value;
    }
}

// The h reverse's four declared outputs start at the sentinel so an
// unwritten buffer is observable (the layer-0 launch writes neither the
// previous-layer adjoint nor the up adjoint).
template <typename Scalar>
void fill_reverse_outputs(Mh1PipelineLayerWorkspaceT<Scalar>& scratch,
    const std::size_t nodes, const Mh1PipelineLayerWidths& widths)
{
    fill_range(scratch.previous_adjoint.device_data(),
        nodes * widths.layer_input, mh1_pipeline_reverse_sentinel_v<Scalar>);
    fill_range(scratch.message_adjoint.device_data(),
        nodes * widths.messages, mh1_pipeline_reverse_sentinel_v<Scalar>);
    fill_range(scratch.up_adjoint.device_data(), nodes * widths.up,
        mh1_pipeline_reverse_sentinel_v<Scalar>);
    fill_range(scratch.density_adjoint.device_data(), nodes,
        mh1_pipeline_reverse_sentinel_v<Scalar>);
    // The fills write the launch side; pushing the host mirrors afterwards
    // would clobber them on a device build, and a host build aliases the two
    // views, so no sync is needed.

}

} // namespace

// One layer's h reverse and radial reverse, in the walk's descending order.
// The evaluator calls it for layer 1 and layer 0 explicitly; there is no layer
// loop here.
enum class Mh1PipelineReverseLayerPart { h, radial };

template <typename Scalar>
void execute_mh1_pipeline_reverse_layer_part(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, const std::size_t layer,
    const std::uint64_t bundle_generation,
    const std::uint64_t artifact_generation,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    const Mh1PipelineReverseLayerPart part,
    Mh1PipelineReverseReport& report)
{
    auto& payload = *workspace.slot;
    auto& scratch = workspace.layer_scratch[layer];
    auto& reverse = workspace.reverse;
    auto& forward = workspace.forward;
    const auto& widths = workspace.widths.layers[layer];
    const auto& extents = table.extents;
    const std::size_t nodes = graph.num_nodes;
    const std::size_t edges = graph.num_edges;
    if (extents.message_output != widths.messages)
        reject("layer " + std::to_string(layer) + " message output width "
            + std::to_string(extents.message_output)
            + " != the declared message width "
            + std::to_string(widths.messages));
    if (extents.radial_source_width != widths.up)
        reject("layer " + std::to_string(layer) + " radial source adjoint "
            "width " + std::to_string(extents.radial_source_width)
            + " != the declared up width " + std::to_string(widths.up));

    // This layer's timers: the record has one fixed field per layer and seam.
    // M4.4 5B: layer 0's explicit factored route, as recorded by the
    // preceding forward evaluation. Layer 1 is untouched.
    const bool factored_l0 = layer == 0 && report.l0_route == "factored";
    if (factored_l0 && !node_program.mh1_factored_entry_ready())
        reject("the factored layer-0 reverse requires the node-program "
            "reverse artifact's factored entry");
    if (factored_l0 && !radial.mh1_factored_entry_ready())
        reject("the factored layer-0 reverse requires the radial reverse "
            "artifact's factored entry");

    auto& timings = report.timings;
    StageTimer& h_timer = layer == 0 ? timings.h0_reverse
                                    : timings.h1_reverse;
    StageTimer& radial_timer = layer == 0 ? timings.r0_reverse
                                         : timings.r1_reverse;

    // Layer 1's seed is the forward readout's own seeding; every descending
    // layer after it consumes the fold's seed. A consumer seed merges into the
    // same carrier, so both sides ask one place which buffer that is.
    const Scalar* layer_output_adjoint =
        mh1_pipeline_layer_output_adjoint(workspace, layer).device_data();


    // The h reverse's interval: its sentinel output fill, the staged launch,
    // and (first evaluation only) the layer-0 no-write check that reads the
    // launch's result back.
    if (part == Mh1PipelineReverseLayerPart::h) {
        StageObservation h_observation(h_timer, report.stage_timing_enabled);
        // Task 4: the tiled reverse must replay the forward's exact tiles.
        // The grid is chosen once by `begin_walk`, so a zero grid, a nonzero
        // first row, a tile count that no longer matches this graph, or a
        // backend without the host `_tile` entry refuse by name.
        const bool tiled = workspace.tile_mode == Mh1PipelineTileMode::tiled;
        if (tiled) {
            if (factored_l0)
                reject("the tiled h reverse cannot run the factored layer-0 "
                    "route; run the walk untiled for that route");
            // The grid guards are state refusals, not argument errors: the
            // caller asked for a tiled walk the forward did not run.
            if (workspace.tile_rows == 0)
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the tiled h reverse needs a tile grid chosen by "
                    "begin_walk; the workspace's tile grid is empty");
            if (workspace.tile_first != 0)
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the h reverse's tile grid does not start at row 0");
            const std::size_t expected_tiles =
                (nodes + workspace.tile_rows - 1) / workspace.tile_rows;
            if (workspace.tile_count != expected_tiles
                || (workspace.tile_grid_nodes != 0
                    && workspace.tile_grid_nodes != nodes))
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the h reverse's tile grid changed since the forward "
                    "composition: the forward ran "
                    + std::to_string(workspace.tile_count) + " tiles of "
                    + std::to_string(workspace.tile_rows) + " rows for "
                    + std::to_string(workspace.tile_grid_nodes)
                    + " nodes but this graph needs "
                    + std::to_string(expected_tiles) + " tiles for "
                    + std::to_string(nodes) + " nodes");
        }
        if (tiled) {
            // The full-N boundary adjoints the untiled fold and r reverse
            // still consume are gathered per tile; layer 0 leaves the
            // previous-layer one untouched, so it starts at the sentinel.
            fill_range(scratch.previous_adjoint.device_data(),
                nodes * widths.layer_input,
                mh1_pipeline_reverse_sentinel_v<Scalar>);
        } else {
            fill_reverse_outputs(scratch, nodes, widths);
        }


    // ---- h reverse: post then pre, per tile or whole-stage ----------------
    if (tiled) {
        // R10: `up`, `messages` and the layer input stay resident full-N; the
        // tile body reads them at the tile's rows. `node_density`, the species
        // row and the layer-output adjoint are node-major/read-only and are
        // offset by the tile's first row.
        if (workspace.forward.node_species.empty())
            reject("the reverse product phase needs the forward's species rows; "
                "run the forward composition on this workspace first");
        if (layer == 0 && workspace.h0_residual.empty())
            reject("layer 0's reduced h0 tables are unset; run the forward "
                "composition (which derives the species rows) on this "
                "workspace first");
        const auto tree_field = static_cast<std::size_t>(
            layer == 0
            ? Mh1PipelineDynamicField::layer_0_product_tree_weights
            : Mh1PipelineDynamicField::layer_1_product_tree_weights);
        auto& tile = workspace.tile_scratch[layer];
        const bool retain_pre_gate =
            workspace.field_is_resident(layer, "pre_gate");
        const bool retain_interaction =
            workspace.field_is_resident(layer, "interaction_output");
        if (retain_pre_gate && !retain_interaction)
            reject("the tiled h reverse cannot replay interaction_output "
                "while pre_gate is retained; the policy table has no such "
                "combination");
        const std::uint32_t resident_bits =
            (retain_pre_gate ? 1u : 0u) | (retain_interaction ? 2u : 0u);
        const std::size_t tile_rows = workspace.tile_rows;
        for (std::size_t first = 0; first < nodes; first += tile_rows) {
            const std::size_t rows = std::min(tile_rows, nodes - first);
            SymmetrixMh1NodeProgramReverseArgsV1 args{};
            args.struct_size = static_cast<std::uint32_t>(sizeof(args));
            args.layer = static_cast<std::uint32_t>(layer);
            args.num_nodes = static_cast<std::int64_t>(rows);
            args.tile_first = static_cast<std::int64_t>(first);
            args.tile_node_stride = static_cast<std::int64_t>(nodes);
            args.tile_resident = resident_bits;
            args.up = scratch.up.device_data();
            args.messages = payload.layers[layer].messages.device_data();
            args.node_density =
                payload.layers[layer].densities.device_data() + first;
            args.layer_output_adjoint = layer_output_adjoint;
            args.linear_parameters =
                forward.layers[layer].linear_parameters.device_data();
            args.product_weights =
                workspace.parameters[tree_field].device_data();
            args.node_species =
                workspace.forward.node_species.device_data() + first;
            if (layer == 0) {
                args.h0_residual = workspace.h0_residual.device_data();
                args.h0_residual_width = static_cast<std::int32_t>(
                    workspace.h0_residual_width);
            }
            args.previous_layer_adjoint = tile.previous_adjoint.device_data();
            args.message_adjoint = tile.message_adjoint.device_data();
            args.up_adjoint = tile.up_adjoint.device_data();
            args.density_adjoint = tile.density_adjoint.device_data();
            args.gated = tile.gated.device_data();
            args.pre_gate_adjoint = tile.pre_gate_adjoint.device_data();
            args.gated_adjoint = tile.gated_adjoint.device_data();
            args.interaction_adjoint = tile.interaction_adjoint.device_data();
            args.contracted_adjoint = tile.contracted_adjoint.device_data();
            args.up_input_adjoint = tile.up_input_adjoint.device_data();
            args.retained_pre_gate = retain_pre_gate
                ? scratch.pre_gate.device_data() : nullptr;
            args.retained_interaction_output = retain_interaction
                ? scratch.interaction_output.device_data() : nullptr;
            args.tile_pre_gate = retain_pre_gate
                ? nullptr : tile.pre_gate.device_data();
            args.tile_interaction_output = retain_interaction
                ? nullptr : tile.interaction_output.device_data();
            args.tile_residual_output = layer == 0
                ? nullptr : tile.residual_output.device_data();
            args.full_previous_layer_adjoint = layer == 0
                ? nullptr : scratch.previous_adjoint.device_data();
            args.full_message_adjoint = scratch.message_adjoint.device_data();
            args.full_density_adjoint = scratch.density_adjoint.device_data();
            args.prepared_reverse_weights = table.prepared_reverse_weights;
            if (node_program.mh1_reverse_panel_count() != 0
                && node_program.mh1_reverse_panel_count()
                    != table.prepared_reverse_weights_count)
                reject("layer " + std::to_string(layer) + " prepared "
                    + std::to_string(table.prepared_reverse_weights_count)
                    + " reverse panel values but the artifact declares "
                    + std::to_string(node_program.mh1_reverse_panel_count()));
            node_program.launch_mh1_stage(args, execution_stream());
            if ((resident_bits & 1u) != 0u)
                ++report.retained_pre_gate_launches;
            if ((resident_bits & 1u) == 0u)
                ++report.recompute_launches;
            if ((resident_bits & 2u) == 0u)
                ++report.recompute_launches;
        }
        if (layer == 0)
            ++report.legacy_l0_h0_reverse_launches;
        report.node_program_reverse_threads[layer] =
            static_cast<std::size_t>(mh1_pipeline_node_program_threads);
    } else {
        SymmetrixMh1NodeProgramReverseArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.layer = static_cast<std::uint32_t>(layer);
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.up = scratch.up.device_data();
        args.messages = payload.layers[layer].messages.device_data();
        args.node_density = payload.layers[layer].densities.device_data();
        args.layer_output_adjoint = layer_output_adjoint;
        args.linear_parameters =
            forward.layers[layer].linear_parameters.device_data();
        const auto tree_field = static_cast<std::size_t>(
            layer == 0
            ? Mh1PipelineDynamicField::layer_0_product_tree_weights
            : Mh1PipelineDynamicField::layer_1_product_tree_weights);
        args.product_weights =
            workspace.parameters[tree_field].device_data();
        if (workspace.forward.node_species.empty())
            reject("the reverse product phase needs the forward's species rows; "
                "run the forward composition on this workspace first");
        args.node_species = workspace.forward.node_species.device_data();
        if (layer == 0) {
            if (workspace.h0_residual.empty())
                reject("layer 0's reduced h0 tables are unset; run the "
                    "forward composition (which derives the species rows) on "
                    "this workspace first");
            args.h0_residual = workspace.h0_residual.device_data();
            args.h0_residual_width = static_cast<std::int32_t>(
                workspace.h0_residual_width);
        }
        args.previous_layer_adjoint = scratch.previous_adjoint.device_data();
        args.message_adjoint = scratch.message_adjoint.device_data();
        args.up_adjoint = scratch.up_adjoint.device_data();
        args.density_adjoint = scratch.density_adjoint.device_data();
        args.pre_gate_row = scratch.pre_gate_row.device_data();
        args.gated = scratch.gated.device_data();
        args.interaction_row = scratch.interaction_row.device_data();
        args.pre_gate_adjoint = scratch.pre_gate_adjoint.device_data();
        args.gated_adjoint = scratch.gated_adjoint.device_data();
        args.interaction_adjoint = scratch.interaction_adjoint.device_data();
        args.contracted_adjoint = scratch.contracted_adjoint.device_data();
        args.up_input_adjoint = scratch.up_input_adjoint.device_data();
        args.density_path_values = scratch.density_path_values.device_data();
        // The forward seam state the reverse consumes instead of recomputing
        // the normalization, the gate, and linear_2 (the upstream A/X/Tg
        // reuse). These rows are the forward launch's overwrite outputs, so
        // the two compositions are one tape across the h stage boundary.
        args.retained_pre_gate = scratch.pre_gate.device_data();
        args.retained_interaction_output =
            scratch.interaction_output.device_data();
        args.prepared_reverse_weights = table.prepared_reverse_weights;
        // A device artifact declares its panel arena; the host monolithic
        // bodies consume the linear_parameters pack and declare zero. Only a
        // nonzero artifact count is a contract to compare against.
        if (node_program.mh1_reverse_panel_count() != 0
            && node_program.mh1_reverse_panel_count()
                != table.prepared_reverse_weights_count)
            reject("layer " + std::to_string(layer) + " prepared "
                + std::to_string(table.prepared_reverse_weights_count)
                + " reverse panel values but the artifact declares "
                + std::to_string(node_program.mh1_reverse_panel_count()));

        if (factored_l0) {
            node_program.launch_mh1_factored_stage(
                args, execution_stream());
            ++report.factored_h0_reverse_launches;
        } else {
            node_program.launch_mh1_stage(args, execution_stream());
            if (layer == 0)
                ++report.legacy_l0_h0_reverse_launches;
        }
        report.node_program_reverse_threads[layer] =
            static_cast<std::size_t>(mh1_pipeline_node_program_threads);
    }
    ++report.node_program_launches;


    if (layer == 0
            && (scratch.reverse_h_validated_generation != bundle_generation
                || scratch.reverse_h_validated_artifact_generation
                    != artifact_generation)) {
        // Ruling 24: the layer-0 reverse writes no previous layer; the
        // artifact leaves that buffer at its sentinel fill. Since M2.1
        // layer 0 has no residual producer at all (its density identity
        // subtracts the reduced `h0_residual` table), so neither up_adjoint
        // nor the previous-layer adjoint is written.
        if (!mh1_pipeline_all_equal(scratch.previous_adjoint.view,
                nodes * widths.layer_input,
                mh1_pipeline_reverse_sentinel_v<Scalar>))
            reject("the layer-0 h reverse wrote the previous-layer adjoint; "
                "its body must leave that buffer at the sentinel");
        scratch.reverse_h_validated_generation = bundle_generation;
        scratch.reverse_h_validated_artifact_generation = artifact_generation;
    }
    h_observation.stop();
    }

    // ---- r reverse: source arm + edge arm on the whole edge set -----------
    if (part == Mh1PipelineReverseLayerPart::radial) {
        StageObservation radial_observation(radial_timer,
            report.stage_timing_enabled);
    {
        // Task 6/7d: the r reverse must replay the forward's exact tiles. The
        // grid is chosen once by `begin_walk`; a zero grid, a nonzero first
        // row, or a grid chosen for another graph refuses by name. The
        // factored r0 route stays untiled (`pre_gate_adjoint` and `dPhi0`
        // are full-N there).
        const bool tiled = workspace.tile_mode == Mh1PipelineTileMode::tiled;
        if (tiled) {
            if (factored_l0)
                reject("the tiled r reverse cannot run the factored layer-0 "
                    "route; run the walk untiled for that route");
            if (workspace.tile_rows == 0)
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the tiled r reverse needs a tile grid chosen by "
                    "begin_walk; the workspace's tile grid is empty");
            if (workspace.tile_first != 0)
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the r reverse's tile grid does not start at row 0");
            const std::size_t expected_tiles =
                (nodes + workspace.tile_rows - 1) / workspace.tile_rows;
            if (workspace.tile_count != expected_tiles
                || (workspace.tile_grid_nodes != 0
                    && workspace.tile_grid_nodes != nodes))
                throw std::runtime_error(std::string(reject_prefix)
                    + ": the r reverse's tile grid changed since the forward "
                    "composition: the forward ran "
                    + std::to_string(workspace.tile_count) + " tiles of "
                    + std::to_string(workspace.tile_rows) + " rows for "
                    + std::to_string(workspace.tile_grid_nodes)
                    + " nodes but this graph needs "
                    + std::to_string(expected_tiles) + " tiles for "
                    + std::to_string(nodes) + " nodes");
        }
        if (!factored_l0)
            zero_range(reverse.source_adjoint.device_data(), nodes * widths.up);

        // The same execution-space selection the forward radial stage uses.
        const Scalar* spline_coefficients = table.stage.device_spline != nullptr
            ? table.stage.device_spline->coefficients
            : table.stage.spline.coefficients;
        const auto& compact = workspace.compact;
        SymmetrixMh1RadialSourceArgsV1 source_args{};
        source_args.struct_size =
            static_cast<std::uint32_t>(sizeof(source_args));
        source_args.num_nodes = static_cast<std::int64_t>(nodes);
        // Candidate-capacity launch record; the receiver-owned body walks the
        // compact offsets and never reads the capacity tail.
        source_args.num_edges = static_cast<std::int64_t>(edges);
        source_args.active_type_count =
            static_cast<std::uint32_t>(table.stage.global_type_count);
        source_args.radial = make_spline(
            table.stage.spline, spline_coefficients);
        source_args.node_types = compact.node_types.data();
        source_args.neigh_indices = compact.sources.data();
        source_args.neigh_types = compact.neigh_types.data();
        source_args.radius = compact.radius.data();
        source_args.node_density_adjoint =
            scratch.density_adjoint.device_data();
        source_args.receiver_offsets = compact.receiver_offsets.data();
        source_args.type_offsets = compact.type_offsets.data();
        source_args.type_counts = compact.type_counts.data();
        source_args.type_edges = compact.type_edges.data();
        // The legacy r0/r1 reverse consumes the h reverse's masked message
        // adjoint and emits the source adjoint. The factored layer-0 reverse
        // consumes the projected dPhi0 instead and owns no layer-0 source
        // adjoint (the forward's r0 reads the fixed h0 species rows).
        source_args.output_adjoint = factored_l0
            ? nullptr : scratch.message_adjoint.device_data();
        source_args.output_mask = factored_l0
            ? nullptr : selected_output_mask(table);
        source_args.source_adjoint = factored_l0
            ? nullptr : reverse.source_adjoint.device_data();

        SymmetrixMh1RadialEdgeArgsV1 edge_args{};
        edge_args.struct_size = static_cast<std::uint32_t>(sizeof(edge_args));
        edge_args.coordinate_scalar_size =
            static_cast<std::uint32_t>(sizeof(Scalar));
        edge_args.coordinates_are_unit = 1;
        edge_args.num_nodes = static_cast<std::int64_t>(nodes);
        edge_args.num_edges = static_cast<std::int64_t>(edges);
        // The compact producer already emitted the unit directions (from the
        // FP64 geometry into the pipeline scalar); no separate full-edge
        // normalization kernel exists any more.
        edge_args.xyz = compact.unit_xyz.data();
        edge_args.radius = compact.radius.data();
        edge_args.radial = source_args.radial;
        edge_args.harmonics_values = compact.harmonics.data();
        // A null gradient table selects the direct harmonic-gradient path,
        // the path the oracle mirrors (the emitter differentiates on the
        // fly).
        edge_args.harmonics_gradients = nullptr;
        edge_args.neighbor_features = factored_l0
            ? nullptr : scratch.up.device_data();
        edge_args.output_adjoint = factored_l0
            ? nullptr : scratch.message_adjoint.device_data();
        // Both layers accumulate into the compact directed-forces buffer
        // (zero-filled before the chain): one `-=` per compact edge per
        // layer, which is the same rounding as the walk's per-layer buffer
        // then add. `end_mh1_pipeline_reverse` publishes it candidate-indexed.
        edge_args.directed_forces = compact.directed_forces.data();

        // The declared geometry, passed explicitly: the binding dispatches
        // exactly these blocks (the earlier extent form was divided by the
        // thread count a second time and always produced one block).
        const std::int32_t radial_blocks =
            mh1_pipeline_radial_reverse_blocks(
                static_cast<std::int64_t>(nodes));
        if (factored_l0) {
            // ---- Q^T projection of the retained pre-gate adjoint ----------
            // One GEMM per prepared level, in level order, into that level's
            // dPhi0 rows. Host/FP64 runs the Kokkos BLAS transpose GEMM over
            // the unmanaged host slabs; SM120/FP32 runs the M1 cuBLAS
            // executor's narrow transpose entry over device pointers. No
            // table or intermediate adjoint is copied to the host.
            const auto& factored = workspace.factored_l0;
            const auto& tables = *factored.tables;
            Scalar* dphi0 = factored.dphi0.device_data();
            Scalar* pre_gate_adjoint = scratch.pre_gate_adjoint.device_data();
            [[maybe_unused]] const int k0 =
                tables.active_type_count * tables.basis_width;
            // The factored r0 body differentiates Phi0 = harmonic * basis over
            // the Task-1 prepared basis, exactly like the factored forward: the
            // padded `basis_width + 1` spline columns (radial coefficients, the
            // affine bias column, and the density column at `basis_width`), the
            // active-type-pair vocabulary `T * T`, and the prepared intervals.
            // The graph's pair spline the legacy r0/r1 reverse reads has a
            // different (unpadded) function count and a model-global pair
            // vocabulary, so binding it here indexes K0 = T * basis_width rows
            // with the wrong stride and evaluates the wrong coefficients.
            SymmetrixMh1RadialSplineV1 factored_radial{};
            factored_radial.struct_size =
                static_cast<std::uint32_t>(sizeof(factored_radial));
            factored_radial.edge_types = static_cast<std::uint32_t>(
                tables.active_type_count * tables.active_type_count);
            factored_radial.intervals =
                static_cast<std::uint32_t>(tables.interval_count);
            factored_radial.functions =
                static_cast<std::uint32_t>(tables.basis_width + 1);
            factored_radial.h = tables.h;
            factored_radial.x0 = tables.x0;
            if constexpr (is_host_execution_space())
                factored_radial.coefficients = tables.basis.data();
            else if constexpr (std::is_same_v<Scalar, float>)
                // The device route reads the binding-time FP32 execution-space
                // copy of the FP64 prepared basis, never a host table pointer.
                factored_radial.coefficients =
                    factored.basis_device.device_data();
            else
                factored_radial.coefficients = nullptr;
            source_args.radial = factored_radial;
            edge_args.radial = factored_radial;
            source_args.active_type_count =
                static_cast<std::uint32_t>(tables.active_type_count);
            source_args.node_types =
                factored.node_compact_types.device_data();
            source_args.neigh_types =
                factored.neigh_compact_types.device_data();
            if constexpr (is_host_execution_space()) {
                if constexpr (std::is_same_v<Scalar, double>) {
                    for (std::size_t level = 0; level < tables.Q.size();
                         ++level) {
                        ::mh1_l0_project_pre_gate<Scalar>(
                            pre_gate_adjoint
                                + nodes * factored.pre_gate_prefix[level],
                            tables.Q_transpose[level].data(),
                            dphi0 + nodes * factored.phi0_prefix[level],
                            static_cast<int>(nodes),
                            static_cast<int>(2 * level + 1),
                            tables.level_widths[level], k0);
                        ++report.projection_transposes;
                    }
                    report.l0_projection_backend = "host-kokkos";
                } else {
                    reject("the factored l0 reverse requires the FP64 "
                        "pipeline scalar on a host build");
                }
            } else {
                if constexpr (std::is_same_v<Scalar, float>) {
                    factored.projection_executor->run_transpose(
                        factored.transpose_descriptors,
                        execution::mh1_phase_kind_cublas, "r0_reverse",
                        pre_gate_adjoint, dphi0,
                        factored.q_device.device_data(),
                        static_cast<std::int64_t>(nodes),
                        execution_stream());
                    report.projection_transposes += tables.Q.size();
                    report.l0_projection_backend = "cublas";
                } else {
#if defined(KOKKOS_ENABLE_HIP)
                    reject("the factored l0 reverse requires the FP32 "
                        "pipeline scalar on a HIP build");
#else
                    reject("the factored l0 reverse requires the FP32 "
                        "pipeline scalar on a CUDA build");
#endif
                }
            }
            // The factored r0 reverse reads the level-major dPhi0 rows and
            // the density adjoint, and owns the directed forces (never a
            // layer-0 source adjoint).
            source_args.output_adjoint = dphi0;
            source_args.active_type_count =
                static_cast<std::uint32_t>(tables.active_type_count);
            edge_args.output_adjoint = dphi0;
            radial.launch_mh1_factored_stage(source_args, edge_args,
                execution_stream(), radial_blocks);
            ++report.factored_r0_reverse_launches;
        } else if (tiled) {
            // Task 6: launch the legacy r reverse once per receiver tile. The
            // shared packet above already carries the full-N l-major bases;
            // only the node-major inputs, the receiver CSR and the pair-type
            // segmentation move to the tile's first receiver, and the packet
            // names the slice through `tile_first`/`tile_node_stride` (R11).
            // R10: `neighbor_features` is the full-N `up` base and is never
            // offset.
            const std::size_t tile_rows = workspace.tile_rows;
            const std::size_t type_stride =
                static_cast<std::size_t>(table.stage.global_type_count) + 1;
            for (std::size_t first = 0; first < nodes; first += tile_rows) {
                const std::size_t rows = std::min(tile_rows, nodes - first);
                SymmetrixMh1RadialSourceArgsV1 tile_source = source_args;
                tile_source.num_nodes = static_cast<std::int64_t>(rows);
                tile_source.node_types = compact.node_types.data() + first;
                tile_source.node_density_adjoint =
                    scratch.density_adjoint.device_data() + first;
                tile_source.receiver_offsets =
                    compact.receiver_offsets.data() + first;
                tile_source.type_offsets =
                    compact.type_offsets.data() + first * type_stride;
                tile_source.type_counts =
                    compact.type_counts.data() + first * type_stride;
                tile_source.tile_first = static_cast<std::int64_t>(first);
                tile_source.tile_node_stride =
                    static_cast<std::int64_t>(nodes);
                SymmetrixMh1RadialEdgeArgsV1 tile_edge = edge_args;
                tile_edge.num_nodes = static_cast<std::int64_t>(rows);
                radial.launch_mh1_stage(tile_source, tile_edge,
                    execution_stream(), radial_blocks);
                ++report.radial_tile_launches;
            }
            report.radial_neighbor_features_offset = 0;
            if (layer == 0)
                ++report.legacy_l0_r0_reverse_launches;
        } else {
            radial.launch_mh1_stage(source_args, edge_args,
                execution_stream(), radial_blocks);
            if (layer == 0)
                ++report.legacy_l0_r0_reverse_launches;
        }
        report.radial_spline_coefficients = spline_coefficients;
        report.radial_reverse_blocks =
            static_cast<std::size_t>(radial_blocks);
        report.radial_reverse_threads =
            static_cast<std::size_t>(radial.mh1_radial_threads());
        ++report.radial_launches;

    }
    radial_observation.stop();
    }
}

template <typename Scalar>
void execute_mh1_pipeline_reverse_h(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, const std::size_t layer,
    const std::uint64_t bundle_generation,
    const std::uint64_t artifact_generation,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report)
{
    execute_mh1_pipeline_reverse_layer_part(workspace, graph, layer,
        bundle_generation, artifact_generation, table, radial, node_program,
        Mh1PipelineReverseLayerPart::h, report);
}

// CI-only zero-adjoint proof of a superseded message reverse (Ruling 38
// amended). No production walk calls this: the `m*_reverse` slots are
// superseded, and their artifact's contract — with zero inputs and a zero
// output adjoint it leaves `source_adjoint`, `weight_adjoint` and
// `harmonics_adjoint` exactly zero, so the superseded UVU contribution stays
// zero — is enforced by a test at the walk's full graph extent. The seven
// arenas are local to the call (never workspace memory) and are released on
// return, pass or reject. `report` is not touched.
template <typename Scalar>
Mh1PipelineMessageZeroAdjointProof prove_mh1_pipeline_message_zero_adjoint(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, const std::size_t layer,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& message)
{
    if (layer >= mh1_pipeline_layer_count)
        reject("layer " + std::to_string(layer)
            + " is outside the walk's layers");
    const Mh1PipelineReverseLayerTablesT<Scalar> mirrors[]{
        table, table};
    require_device_mirrors(graph, mirrors, Mh1PipelineReverseLinearT<Scalar>{});
    const auto& widths = workspace.widths.layers[layer];
    const auto& extents = table.extents;
    const std::size_t nodes = graph.num_nodes;
    const std::size_t edges = graph.num_edges;
    if (extents.message_output != widths.messages)
        reject("layer " + std::to_string(layer) + " message output width "
            + std::to_string(extents.message_output)
            + " != the declared message width "
            + std::to_string(widths.messages));
    if (workspace.compact.num_nodes < nodes
        || workspace.compact.capacity < edges)
        reject("the compact stream is sized for ("
            + std::to_string(workspace.compact.num_nodes) + ", "
            + std::to_string(workspace.compact.capacity)
            + ") but the graph has (" + std::to_string(nodes) + ", "
            + std::to_string(edges) + ")");

    Mh1PipelineMessageZeroAdjointProof proof;
    proof.num_nodes = nodes;
    proof.num_edges = edges;
    proof.source_adjoint_elements = nodes * widths.up;
    proof.weight_adjoint_elements = edges * widths.edge_weights;
    proof.harmonics_adjoint_elements = edges * extents.message_edge_harmonics;
    // A zero-extent graph still names its buffers, so each arena keeps at
    // least one element, exactly as the launch bindings require.
    const auto proof_extent = [](const std::size_t value) {
        return std::max<std::size_t>(1, value);
    };
    Mh1PipelineBuffer<Scalar> input_1;
    Mh1PipelineBuffer<Scalar> input_2;
    Mh1PipelineBuffer<Scalar> weights;
    Mh1PipelineBuffer<Scalar> output_adjoint;
    Mh1PipelineBuffer<Scalar> source_adjoint;
    Mh1PipelineBuffer<Scalar> weight_adjoint;
    Mh1PipelineBuffer<Scalar> harmonics_adjoint;
    input_1.reserve(proof_extent(proof.source_adjoint_elements));
    input_2.reserve(proof_extent(proof.harmonics_adjoint_elements));
    weights.reserve(proof_extent(proof.weight_adjoint_elements));
    output_adjoint.reserve(
        proof_extent(nodes * extents.message_output));
    source_adjoint.reserve(proof_extent(proof.source_adjoint_elements));
    weight_adjoint.reserve(proof_extent(proof.weight_adjoint_elements));
    harmonics_adjoint.reserve(
        proof_extent(proof.harmonics_adjoint_elements));
    zero_range(input_1.device_data(), proof.source_adjoint_elements);
    zero_range(input_2.device_data(), proof.harmonics_adjoint_elements);
    zero_range(weights.device_data(), proof.weight_adjoint_elements);
    zero_range(output_adjoint.device_data(), nodes * extents.message_output);
    zero_range(source_adjoint.device_data(), proof.source_adjoint_elements);
    zero_range(weight_adjoint.device_data(), proof.weight_adjoint_elements);
    zero_range(harmonics_adjoint.device_data(),
        proof.harmonics_adjoint_elements);

    SymmetrixMh1MessageReverseArgsV1 args{};
    args.struct_size = static_cast<std::uint32_t>(sizeof(args));
    args.num_nodes = static_cast<std::int64_t>(nodes);
    // The launch record is candidate-capacity sized; the body walks the
    // compact receiver offsets, so inactive rows are never read.
    args.num_edges = static_cast<std::int64_t>(edges);
    args.neigh_indices = workspace.compact.sources.data();
    args.receiver_offsets = workspace.compact.receiver_offsets.data();
    args.input_1 = input_1.device_data();
    args.input_2 = input_2.device_data();
    args.weights = weights.device_data();
    args.output_mask = selected_output_mask(table);
    args.output_adjoint = output_adjoint.device_data();
    args.source_adjoint = source_adjoint.device_data();
    args.weight_adjoint = weight_adjoint.device_data();
    args.harmonics_adjoint = harmonics_adjoint.device_data();
    message.launch_mh1_stage(args, execution_stream());

    if (!mh1_pipeline_all_equal(source_adjoint.view,
            proof.source_adjoint_elements, Scalar(0))
        || !mh1_pipeline_all_equal(weight_adjoint.view,
            proof.weight_adjoint_elements, Scalar(0))
        || !mh1_pipeline_all_equal(harmonics_adjoint.view,
            proof.harmonics_adjoint_elements, Scalar(0)))
        reject("the layer " + std::to_string(layer)
            + " message reverse wrote a non-zero adjoint; the superseded "
            "UVU contribution must stay exactly zero");
    return proof;
}

template <typename Scalar>
void execute_mh1_pipeline_reverse_radial(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph, const std::size_t layer,
    const std::uint64_t bundle_generation,
    const std::uint64_t artifact_generation,
    const Mh1PipelineReverseLayerTablesT<Scalar>& table,
    const execution::OperatorModule& radial,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report)
{
    execute_mh1_pipeline_reverse_layer_part(workspace, graph, layer,
        bundle_generation, artifact_generation, table, radial, node_program,
        Mh1PipelineReverseLayerPart::radial, report);
}

namespace {

// The descriptor-3 final-force merge, upstream-style receiver traversal: one
// receiver owner accumulates its directed edge forces, adds each directed
// force to the source atom, and subtracts the locally reduced sum from the
// receiver. The host arm is serial with respect to the shared source rows
// (ordinary additions); the device arm scatters with atomicAdd. No source CSR
// exists.
void reduce_node_forces_impl(const double* directed,
    const std::int32_t* sources, const std::int32_t* receiver_offsets,
    double* atom_forces, const std::size_t nodes)
{
    if constexpr (is_host_execution_space()) {
        for (std::size_t node = 0; node < nodes; ++node)
            for (std::size_t component = 0; component < 3; ++component)
                atom_forces[3 * node + component] = 0.0;
        for (std::size_t receiver = 0; receiver < nodes; ++receiver) {
            double local[3] = {0.0, 0.0, 0.0};
            const std::size_t begin =
                static_cast<std::size_t>(receiver_offsets[receiver]);
            const std::size_t end =
                static_cast<std::size_t>(receiver_offsets[receiver + 1]);
            for (std::size_t edge = begin; edge < end; ++edge) {
                const std::size_t source =
                    static_cast<std::size_t>(sources[edge]);
                for (std::size_t component = 0; component < 3; ++component) {
                    const double value = directed[3 * edge + component];
                    atom_forces[3 * source + component] += value;
                    local[component] += value;
                }
            }
            for (std::size_t component = 0; component < 3; ++component)
                atom_forces[3 * receiver + component] -= local[component];
        }
        return;
    } else {
        Kokkos::parallel_for("mh1 reverse node forces zero", nodes,
            KOKKOS_LAMBDA(const std::size_t node) {
                for (std::size_t component = 0; component < 3; ++component)
                    atom_forces[3 * node + component] = 0.0;
            });
        Kokkos::parallel_for("mh1 reverse node forces", nodes,
            KOKKOS_LAMBDA(const std::size_t receiver) {
                double local[3] = {0.0, 0.0, 0.0};
                const std::size_t begin =
                    static_cast<std::size_t>(receiver_offsets[receiver]);
                const std::size_t end =
                    static_cast<std::size_t>(receiver_offsets[receiver + 1]);
                for (std::size_t edge = begin; edge < end; ++edge) {
                    const std::size_t source =
                        static_cast<std::size_t>(sources[edge]);
                    for (std::size_t component = 0; component < 3;
                         ++component) {
                        const double value = directed[3 * edge + component];
                        Kokkos::atomic_add(
                            &atom_forces[3 * source + component], value);
                        local[component] += value;
                    }
                }
                for (std::size_t component = 0; component < 3; ++component)
                    Kokkos::atomic_add(
                        &atom_forces[3 * receiver + component],
                        -local[component]);
            });
    }
}

// Staged virial over the compact stream: force/displacement products in the
// pipeline's own scalar width, followed by FP64 accumulation and one final
// volume scale. The traversal is receiver-owned and only the compact rows are
// read. In production the displacement is reconstructed from the compact
// radius and unit direction (no full-candidate xyz array exists); the
// qualification harness, which still owns its candidate displacement table,
// passes `candidate_xyz` so its pinned FP32-product bytes are unchanged.
template <typename Scalar>
void reduce_compact_stress_impl(const double* directed, const double* radius,
    const Scalar* unit_xyz, const double* candidate_xyz,
    const std::int64_t* candidate_of_edge,
    const std::int32_t* receiver_offsets,
    const std::size_t nodes, const double volume, double* tensor)
{
    const double scale = -1.0 / volume;
    if constexpr (is_host_execution_space()) {
        double values[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (std::size_t receiver = 0; receiver < nodes; ++receiver) {
            const std::size_t begin = static_cast<std::size_t>(
                receiver_offsets[receiver]);
            const std::size_t end = static_cast<std::size_t>(
                receiver_offsets[receiver + 1]);
            for (std::size_t edge = begin; edge < end; ++edge)
                for (std::size_t component = 0; component < 9; ++component) {
                    const Scalar force = static_cast<Scalar>(
                        directed[3 * edge + component / 3]);
                    const Scalar vector = candidate_xyz != nullptr
                        ? static_cast<Scalar>(candidate_xyz[
                            3 * static_cast<std::size_t>(
                                candidate_of_edge[edge])
                            + component % 3])
                        : static_cast<Scalar>(radius[edge]
                            * static_cast<double>(unit_xyz[3 * edge
                                + component % 3]));
                    values[component] += static_cast<double>(force * vector);
                }
        }
        for (std::size_t component = 0; component < 9; ++component)
            tensor[component] = scale * values[component];
        return;
    }
    double* output = tensor;
    Kokkos::parallel_for("mh1 reverse stress zero", Kokkos::RangePolicy<>(0, 9),
        KOKKOS_LAMBDA(const std::size_t component) {
            output[component] = 0.0;
        });
    Kokkos::parallel_for("mh1 reverse stress", nodes,
        KOKKOS_LAMBDA(const std::size_t receiver) {
            double local[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            const std::size_t begin =
                static_cast<std::size_t>(receiver_offsets[receiver]);
            const std::size_t end =
                static_cast<std::size_t>(receiver_offsets[receiver + 1]);
            for (std::size_t edge = begin; edge < end; ++edge)
                for (std::size_t component = 0; component < 9; ++component) {
                    const Scalar force = static_cast<Scalar>(
                        directed[3 * edge + component / 3]);
                    const Scalar vector = static_cast<Scalar>(radius[edge]
                        * static_cast<double>(unit_xyz[3 * edge
                            + component % 3]));
                    local[component] += static_cast<double>(force * vector);
                }
            for (std::size_t component = 0; component < 9; ++component)
                Kokkos::atomic_add(&output[component], local[component]);
        });
    // One final volume scale, exactly like the monolithic reduction.
    Kokkos::parallel_for("mh1 reverse stress scale",
        Kokkos::RangePolicy<>(0, 9), KOKKOS_LAMBDA(const std::size_t component) {
            output[component] = scale * output[component];
        });
}

} // namespace

template <typename Scalar>
Mh1PipelineReverseReport begin_mh1_pipeline_reverse(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const Mh1PipelineReverseLayerTablesT<Scalar>* tables,
    const Mh1PipelineReverseLinearT<Scalar>& fold, const double volume,
    const bool stage_timing_enabled)
{
    // The report is created before validation so the composition's own setup
    // (validation, scratch sizing, schedules, the directed-force zero fill) is
    // timed as the `begin` stage; a refusal records nothing because the
    // observation only records on its completed path.
    Mh1PipelineReverseReport report;
    report.stage_timing_enabled = stage_timing_enabled;
    StageObservation begin_observation(report.timings.begin,
        stage_timing_enabled);
    require_count(graph.num_nodes, "num_nodes");
    require_count(graph.harmonics_extent, "harmonics_extent");
    require_pointer(graph.node_types, "node_types");
    require_pointer(graph.num_neigh, "num_neigh");
    // The stress denominator: a positive magnitude inside a finite bound.
    // The conjunction rejects NaN, -inf, and +inf without probing them
    // (R-M4.61/R-M5.3), and this TU is compiled without fast-math.
    if (!(volume > 0.0) || !(volume < 1.0e300))
        reject("the stress reduction needs a positive finite volume");
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const auto& stage = tables[layer].stage;
        require_pointer(stage.spline.coefficients, "spline coefficients");
        require_pointer(stage.global_types, "global_types");
        require_count(stage.global_type_count, "global_type_count");
        require_pointer(stage.output_mask, "layer output_mask");
        if (tables[layer].extents.message_edge_harmonics == 0)
            reject("layer " + std::to_string(layer)
                + " message harmonic extent is zero");
        if (tables[layer].extents.message_output == 0
            || tables[layer].extents.radial_source_width == 0)
            reject("layer " + std::to_string(layer)
                + " reverse extents are zero");
    }
    require_device_mirrors(graph, tables, fold);
    if (workspace.num_nodes != graph.num_nodes
        || workspace.num_edges != graph.num_edges)
        reject("workspace extents (" + std::to_string(workspace.num_nodes)
            + ", " + std::to_string(workspace.num_edges)
            + ") do not match the graph's (" + std::to_string(graph.num_nodes)
            + ", " + std::to_string(graph.num_edges)
            + "); ensure the workspace for this graph first");
    // M4.4 5B: the layer-0 route is the forward's recorded one, never an
    // independent decision. A factored request consumes the same workspace's
    // preceding actual route; only a missing or stale record is refused, and
    // a forward that fell back runs the whole legacy reverse with the same
    // named reason. A factored forward can never be paired with an
    // unfactored layer-0 reverse.
    {
        const auto& factored = workspace.factored_l0;
        if (graph.factored_requested) {
            if (!factored.forward_route_evaluated)
                reject("the factored layer-0 reverse needs a preceding "
                    "forward evaluation on this workspace");
            if (factored.forward_route_nodes != graph.num_nodes
                || factored.forward_route_edges != graph.num_edges)
                reject("the workspace's recorded forward route is for ("
                    + std::to_string(factored.forward_route_nodes) + ", "
                    + std::to_string(factored.forward_route_edges)
                    + ") but the reverse graph is ("
                    + std::to_string(graph.num_nodes) + ", "
                    + std::to_string(graph.num_edges)
                    + "); the recorded route is stale");
            if (!factored.forward_route_requested)
                reject("the factored layer-0 reverse request has no matching "
                    "factored forward request on this workspace");
            report.l0_route = factored.forward_route;
            report.l0_fallback_reason = factored.forward_route_reason;
            if (report.l0_route == "factored") {
                if (factored.tables == nullptr
                    || factored.phi0_stride() == 0)
                    reject("the factored layer-0 reverse needs the forward's "
                        "prepared table set on this workspace");
                if (factored.dphi0.size()
                    < graph.num_nodes * factored.phi0_stride())
                    reject("the factored layer-0 dPhi0 workspace is not sized "
                        "for this graph");
            }
        } else if (factored.forward_route_evaluated
            && factored.forward_route_requested
            && factored.forward_route == "factored") {
            reject("the workspace's preceding forward ran the factored "
                "layer-0 route; an unfactored layer-0 reverse would mix the "
                "two routes");
        }
    }
    // The reverse consumes the forward composition's outputs; a workspace
    // without them would read unallocated scratch. In tiled mode the seam
    // buffers are tile-sized when the policy does not retain them (and the
    // reverse replays them), so the untiled full-N seam is not required.
    const bool tiled_workspace =
        workspace.tile_mode == Mh1PipelineTileMode::tiled;
    if (workspace.slot == nullptr || workspace.slot->layers[0].messages.empty()
        || workspace.forward.layers[0].linear_parameters.empty()
        || workspace.layer_scratch[0].up.empty()
        || (!tiled_workspace
            && (workspace.layer_scratch[0].pre_gate.empty()
                || workspace.layer_scratch[0].interaction_output.empty())))
        reject("the reverse composition needs the forward composition to have "
            "run on this workspace first (the readout seeding, the retained "
            "up and the pre_gate/interaction_output seam, the messages, and "
            "the node-program pack are its outputs)");
    if (tiled_workspace) {
        if (workspace.tile_scratch.size() < mh1_pipeline_layer_count)
            reject("the tiled reverse needs the tile scratch sets; size the "
                "workspace in tiled mode first");
        const auto& tile_0 = workspace.tile_scratch[0];
        const bool retain_pre = workspace.field_is_resident(0, "pre_gate");
        const bool retain_interaction =
            workspace.field_is_resident(0, "interaction_output");
        if ((retain_pre && workspace.layer_scratch[0].pre_gate.empty())
            || (!retain_pre && tile_0.pre_gate.empty())
            || (retain_interaction
                && workspace.layer_scratch[0].interaction_output.empty())
            || (!retain_interaction
                && tile_0.interaction_output.empty()))
            reject("the tiled reverse needs its seam buffers sized for the "
                "active node_state_policy");
    }
    if (workspace.widths.layers[1].layer_input != fold.input_dimension)
        reject("the fold's input dimension "
            + std::to_string(fold.input_dimension)
            + " != layer 1's layer_input width "
            + std::to_string(workspace.widths.layers[1].layer_input));
    if (workspace.widths.layers[1].up != fold.output_dimension)
        reject("the fold's output dimension "
            + std::to_string(fold.output_dimension)
            + " != layer 1's up width "
            + std::to_string(workspace.widths.layers[1].up));
    if (fold.num_paths > 0) {
        require_pointer(fold.instructions, "fold instructions");
        require_pointer(fold.path_weights, "fold path weights");
    }
    const int* global_types = tables[0].stage.global_types;
    const std::size_t global_type_count = tables[0].stage.global_type_count;
    for (std::size_t layer = 1; layer < mh1_pipeline_layer_count; ++layer) {
        const auto& stage = tables[layer].stage;
        bool same = stage.global_type_count == global_type_count;
        for (std::size_t type = 0; same && type < global_type_count; ++type)
            same = stage.global_types[type] == global_types[type];
        if (!same)
            reject("layer " + std::to_string(layer)
                + " declares a different pair-spline species vocabulary than "
                "layer 0; the reverse consumes one compacted vocabulary");
    }

    std::size_t message_edge_harmonics = 0;
    std::size_t message_output = 0;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        message_edge_harmonics = std::max(message_edge_harmonics,
            tables[layer].extents.message_edge_harmonics);
        message_output = std::max(message_output,
            tables[layer].extents.message_output);
    }
    ensure_mh1_pipeline_reverse_scratch(workspace.reverse, workspace.topology,
        workspace.widths, graph.num_nodes, graph.num_edges,
        message_edge_harmonics, message_output);
    auto& reverse = workspace.reverse;
    reverse.fold_requires_zero_fill = false;
    for (std::size_t index = 0; index < fold.input_dimension; ++index) {
        bool covered = false;
        for (std::size_t path = 0; path < fold.num_paths && !covered; ++path) {
            const std::int32_t* instruction = fold.instructions
                + path * mh1_pipeline_fold_instruction_columns;
            const std::int64_t local =
                static_cast<std::int64_t>(index) - instruction[0];
            const std::int64_t width =
                static_cast<std::int64_t>(instruction[2]) * instruction[4];
            covered = local >= 0 && local < width;
        }
        if (!covered) {
            reverse.fold_requires_zero_fill = true;
            break;
        }
    }

    auto& payload = *workspace.slot;
    const std::size_t edges = graph.num_edges;

    // The compact stream: the evaluator's geometry routes produced it before
    // the composition; a direct qualification call hands the candidate
    // arrays here and the producer compacts them in explicit-geometry mode
    // (radius, displacement, and the caller's qualified harmonic table).
    if (!graph.compact_prepared) {
        if constexpr (!is_host_execution_space()) {
            reject("a device build needs the evaluator to produce the "
                "compact stream (the candidate arrays are launch-side views)");
        } else {
            if (graph.num_edges > 0) {
                require_pointer(selected_harmonics(graph), "harmonics");
                require_pointer(graph.neigh_types, "neigh_types");
                require_pointer(graph.sources, "sources");
                require_pointer(selected_radius(graph), "radius");
                require_pointer(selected_xyz(graph), "xyz");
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
            topology.global_types = global_types;
            topology.global_type_count = global_type_count;
            topology.cutoff = workspace.read_only_tables.cutoff;
            Mh1PipelineCompactGeometryT<Scalar> geometry;
            geometry.mode = Mh1PipelineCompactMode::explicit_geometry;
            geometry.radius = graph.num_edges > 0
                ? selected_radius(graph) : nullptr;
            geometry.xyz = graph.num_edges > 0 ? selected_xyz(graph) : nullptr;
            geometry.harmonics = selected_harmonics(graph);
            compact_mh1_pipeline_graph(workspace.compact, topology, geometry,
                !graph.reuse_derived_graph);
        }
    }
    if (graph.num_nodes > workspace.compact.num_nodes
        || graph.num_edges > workspace.compact.capacity)
        reject("the compact stream is sized for ("
            + std::to_string(workspace.compact.num_nodes) + ", "
            + std::to_string(workspace.compact.capacity)
            + ") but the graph has (" + std::to_string(graph.num_nodes)
            + ", " + std::to_string(graph.num_edges) + ")");
    // Both the compact directed rows and the candidate-indexed publication
    // start at zero: the radial edge arm accumulates with `-=`.
    const auto& compact = workspace.compact;
    zero_range(compact.directed_forces.data(), 3 * edges);
    zero_range(payload.directed_forces.device_data(), 3 * edges);


    for (std::size_t index = 0; index < mh1_pipeline_stage_count; ++index) {
        const Mh1StageSlot& slot = mh1_pipeline_stage(index);
        if (!slot.reverse)
            continue;
        if (slot.artifact && !mh1_slot_launches(slot)) {
            report.superseded.emplace_back(slot.name);
            ++report.superseded_skips;
            continue;
        }
        report.order.emplace_back(slot.name);
        if (slot.artifact) {
            ++report.artifact_slots;
            if (slot.proof_only)
                ++report.proof_launches;
        }
    }
    if (report.artifact_slots + report.superseded_skips
            != 2 * mh1_pipeline_per_layer_kind_count
        || report.proof_launches != mh1_pipeline_proof_stage_count)
        reject("sequence v3 reverse-slot accounting is inconsistent");
    begin_observation.stop();
    return report;
}

template <typename Scalar>
void execute_mh1_pipeline_reverse_fold(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseLinearT<Scalar>& fold,
    const Scalar* prepared_reverse_weights,
    const execution::OperatorModule& node_program,
    Mh1PipelineReverseReport& report)
{
    // The layer-1 adjoint fold: ONE linear_up transpose of the r reverse's
    // source adjoint, then the readout's layer-0 seeding plus the h reverse's
    // previous-layer output plus that correction.
    //
    // Precondition: `begin_mh1_pipeline_reverse` validated
    // `workspace.num_nodes == graph.num_nodes` and seeded the report and the
    // fold scratch, so the workspace node count used here and the graph node
    // count `end_mh1_pipeline_reverse` reduces over cannot disagree in the
    // prescribed sequence.
    StageObservation fold_observation(report.timings.fold,
        report.stage_timing_enabled);
    auto& payload = *workspace.slot;
    auto& scratch = workspace.reverse;
    const std::size_t nodes = workspace.num_nodes;
    const std::size_t input_width = fold.input_dimension;
    // Task 5: the tiled fold runs one transpose and one join per tile of the
    // walk's fixed grid. The grid was chosen before the forward and is
    // frozen, so the tiled h reverse's guard set applies here too: a zero
    // grid, a nonzero first row, or a grid that no longer matches the graph
    // refuse by name instead of folding a different partition.
    const bool tiled = workspace.tile_mode == Mh1PipelineTileMode::tiled;
    if (tiled) {
        if (workspace.tile_rows == 0)
            throw std::runtime_error(std::string(reject_prefix)
                + ": the tiled fold needs a tile grid chosen by begin_walk; "
                "the workspace's tile grid is empty");
        if (workspace.tile_first != 0)
            throw std::runtime_error(std::string(reject_prefix)
                + ": the fold's tile grid does not start at row 0");
        const std::size_t expected_tiles =
            (nodes + workspace.tile_rows - 1) / workspace.tile_rows;
        if (workspace.tile_count != expected_tiles
            || (workspace.tile_grid_nodes != 0
                && workspace.tile_grid_nodes != nodes))
            throw std::runtime_error(std::string(reject_prefix)
                + ": the fold's tile grid changed since the forward "
                "composition: the forward ran "
                + std::to_string(workspace.tile_count) + " tiles of "
                + std::to_string(workspace.tile_rows) + " rows for "
                + std::to_string(workspace.tile_grid_nodes)
                + " nodes but this graph needs "
                + std::to_string(expected_tiles) + " tiles for "
                + std::to_string(nodes) + " nodes");
    }
    if (tiled) {
        // Tiled arm (host and device): one artifact launch per tile. The h1
        // reverse artifact's fold twin runs the `linear_up` transpose and the
        // join inside the artifact (R15: the untiled fold arm below is
        // untouched and keeps its byte-identical host loop). The fold's
        // resident buffers are addressed at the tile's rows, so a later task
        // can size them per tile without moving the join.
        const Scalar* readout_seed =
            payload.layers[0].node_program_adjoint.device_data();
        // `full_previous_layer_adjoint` is a mutable ABI slot; the fold reads
        // it as the h1 reverse's gathered previous-layer adjoint.
        Scalar* previous =
            workspace.layer_scratch[1].previous_adjoint.device_data();
        Scalar* seed = scratch.previous_seed.device_data();
        const std::size_t tile_rows = workspace.tile_rows;
        for (std::size_t first = 0; first < nodes; first += tile_rows) {
            const std::size_t rows = std::min(tile_rows, nodes - first);
            SymmetrixMh1NodeProgramReverseArgsV1 args{};
            args.struct_size = static_cast<std::uint32_t>(sizeof(args));
            args.layer = 1;
            args.num_nodes = static_cast<std::int64_t>(rows);
            args.tile_first = static_cast<std::int64_t>(first);
            args.tile_node_stride = static_cast<std::int64_t>(nodes);
            args.up_adjoint = scratch.source_adjoint.device_data();
            args.up_input_adjoint = scratch.correction.device_data();
            args.prepared_reverse_weights = prepared_reverse_weights;
            // The reverse A-load masks live in the h1 linear parameter pack.
            args.linear_parameters =
                workspace.forward.layers[1].linear_parameters.device_data();
            // The fold tile entry's per-tile join reads the readout's layer-0
            // seeding and layer-1's previous-layer adjoint, and writes the
            // seed layer 0 consumes.
            args.layer_output_adjoint = readout_seed;
            args.full_previous_layer_adjoint = previous;
            args.previous_layer_adjoint = seed;
            node_program.launch_mh1_fold(args, execution_stream());
            ++report.fold_launches;
        }
        ++report.fold_transposes;
        fold_observation.stop();
        return;
    }
    if (fold.device == nullptr) {
        // Host arm: the vectorized `_linear_reverse` elementwise loop over the
        // host mirrors (M7-A Task 7A keeps it byte-identical).

        scratch.source_adjoint.sync_to_host();
        Scalar* correction_host = scratch.correction.host_data();
        if (scratch.fold_requires_zero_fill)
            std::fill(correction_host, correction_host + nodes * input_width,
                Scalar(0));
        for (std::size_t node = 0; node < nodes; ++node)
            fold_node(fold,
                workspace.forward.layers[1].linear_parameters.host_data(),
                scratch.source_adjoint.host_data(), correction_host, node,
                nodes);
        scratch.correction.sync_to_device();
    } else {
        // The h1 reverse artifact's linear_up GEMM is this transpose, with
        // the same masked-transposed panel prefix and ascending wave order.
        if (scratch.fold_requires_zero_fill)
            zero_range(scratch.correction.device_data(), nodes * input_width);
        SymmetrixMh1NodeProgramReverseArgsV1 args{};
        args.struct_size = static_cast<std::uint32_t>(sizeof(args));
        args.layer = 1;
        args.num_nodes = static_cast<std::int64_t>(nodes);
        args.up_adjoint = scratch.source_adjoint.device_data();
        args.up_input_adjoint = scratch.correction.device_data();
        args.prepared_reverse_weights = prepared_reverse_weights;
        // The reverse A-load masks live in the h1 linear parameter pack.
        args.linear_parameters =
            workspace.forward.layers[1].linear_parameters.device_data();
        node_program.launch_mh1_fold(args, execution_stream());
    }
    ++report.fold_transposes;
    ++report.fold_launches;

    const Scalar* readout_seed =
        payload.layers[0].node_program_adjoint.device_data();
    const Scalar* previous =
        workspace.layer_scratch[1].previous_adjoint.device_data();
    const Scalar* correction = scratch.correction.device_data();
    Scalar* seed = scratch.previous_seed.device_data();
    Kokkos::parallel_for("mh1 reverse fold combine", nodes * input_width,
        KOKKOS_LAMBDA(const std::size_t flat) {
            seed[flat] = (readout_seed[flat] + previous[flat])
                + correction[flat];
        });
    fold_observation.stop();

}

enum class Mh1PipelineReverseEndPart { node_forces, stress, directed_forces };

template <typename Scalar>
void end_mh1_pipeline_reverse_part(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const double volume, const Mh1PipelineReverseEndPart part,
    Mh1PipelineReverseReport& report)
{
    auto& payload = *workspace.slot;
    const std::size_t nodes = graph.num_nodes;
    const std::size_t edges = graph.num_edges;
    const auto& compact = workspace.compact;

    // ---- native reductions over the compact stream ------------------------
    // Every atom's three components are assigned by the reduction, so the
    // buffer needs no zero-fill.
    if (part == Mh1PipelineReverseEndPart::node_forces) {
        StageObservation observation(report.timings.node_forces,
            report.stage_timing_enabled);
        reduce_node_forces_impl(compact.directed_forces.data(),
            compact.sources.data(),
            compact.receiver_offsets.data(),
            payload.node_forces.device_data(), nodes);
        observation.stop();
    }
    if (part == Mh1PipelineReverseEndPart::stress) {
        StageObservation observation(report.timings.stress,
            report.stage_timing_enabled);
        reduce_compact_stress_impl<Scalar>(compact.directed_forces.data(),
            compact.radius.data(), compact.unit_xyz.data(),
            graph.compact_prepared ? nullptr : selected_xyz(graph),
            compact.candidate_of_edge.data(),
            compact.receiver_offsets.data(), nodes, volume,
            workspace.reverse.stress_tensor.device_data());
        workspace.reverse.stress_tensor.sync_to_host();
        observation.stop();
    }

    // Publish the caller's contract: one directed-force triple per CANDIDATE,
    // in candidate order, with inactive candidates exactly zero. Edge-flat but
    // guarded by the device-resident active tail, so no tail row is read.
    if (part == Mh1PipelineReverseEndPart::directed_forces) {
        const auto* candidate_of_edge = compact.candidate_of_edge.data();
        const auto* compact_directed = compact.directed_forces.data();
        auto* published = payload.directed_forces.device_data();
        const auto* offsets = compact.receiver_offsets.data();
        Kokkos::parallel_for("mh1 reverse publish directed", edges,
            KOKKOS_LAMBDA(const std::size_t edge) {
                if (edge >= static_cast<std::size_t>(offsets[nodes]))
                    return;
                const std::size_t candidate =
                    static_cast<std::size_t>(candidate_of_edge[edge]);
                for (std::size_t component = 0; component < 3; ++component)
                    published[3 * candidate + component]
                        = compact_directed[3 * edge + component];
            });
    }

    if (part != Mh1PipelineReverseEndPart::directed_forces)
        return;
    if (report.l0_route == "factored") {
        if (report.factored_h0_reverse_launches != 1
            || report.factored_r0_reverse_launches != 1
            || report.legacy_l0_h0_reverse_launches != 0
            || report.legacy_l0_r0_reverse_launches != 0
            || report.projection_transposes == 0
            || report.l0_projection_backend.empty())
            reject("factored layer-0 reverse launch accounting is "
                "inconsistent; the factored and legacy stages were mixed");
    } else if (report.factored_h0_reverse_launches != 0
        || report.factored_r0_reverse_launches != 0
        || report.projection_transposes != 0
        || !report.l0_projection_backend.empty()) {
        reject("legacy layer-0 reverse ran a factored stage; the two routes "
            "were mixed");
    }
    if (report.node_program_launches != mh1_pipeline_layer_count
        || report.message_proof_launches != 0
        || report.radial_launches != mh1_pipeline_layer_count
        || report.fold_transposes != 1)
        reject("reverse composition launch accounting is inconsistent");
}

template <typename Scalar>
void end_mh1_pipeline_reverse_node_forces(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const double volume, Mh1PipelineReverseReport& report)
{
    end_mh1_pipeline_reverse_part(workspace, graph, volume,
        Mh1PipelineReverseEndPart::node_forces, report);
}

template <typename Scalar>
void end_mh1_pipeline_reverse_stress(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const double volume, Mh1PipelineReverseReport& report)
{
    end_mh1_pipeline_reverse_part(workspace, graph, volume,
        Mh1PipelineReverseEndPart::stress, report);
}

template <typename Scalar>
void end_mh1_pipeline_reverse_directed_forces(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const double volume, Mh1PipelineReverseReport& report)
{
    end_mh1_pipeline_reverse_part(workspace, graph, volume,
        Mh1PipelineReverseEndPart::directed_forces, report);
}

template <typename Scalar>
std::vector<double> reduce_mh1_segmented_stress(
    const Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<std::size_t>& atom_offsets,
    const std::vector<double>& volumes)
{
    const auto& compact = workspace.compact;
    if (!compact.ready || volumes.empty()
        || atom_offsets.size() != volumes.size() + 1
        || atom_offsets.front() != 0
        || atom_offsets.back() != compact.evaluated_num_nodes
        || !std::is_sorted(atom_offsets.begin(), atom_offsets.end()))
        reject("segmented stress needs atom offsets spanning the compact graph");
    for (const double volume : volumes)
        if (!(volume > 0.0 && volume < 1.0e300))
            reject("segmented stress needs positive finite volumes");

    // Compact edge offsets remain absolute when slicing the receiver CSR.
    // Reuse the single walk's product precision, accumulation and scaling.
    Kokkos::View<double*> tensors("mh1 segmented stress", 9 * volumes.size());
    for (std::size_t i = 0; i < volumes.size(); ++i)
        reduce_compact_stress_impl<Scalar>(compact.directed_forces.data(),
            compact.radius.data(), compact.unit_xyz.data(), nullptr,
            compact.candidate_of_edge.data(),
            compact.receiver_offsets.data() + atom_offsets[i],
            atom_offsets[i + 1] - atom_offsets[i], volumes[i],
            tensors.data() + 9 * i);
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), tensors);
    return {host.data(), host.data() + host.extent(0)};
}

template std::vector<double> reduce_mh1_segmented_stress(
    const Mh1PipelineWorkspaceT<float>&, const std::vector<std::size_t>&,
    const std::vector<double>&);
template std::vector<double> reduce_mh1_segmented_stress(
    const Mh1PipelineWorkspaceT<double>&, const std::vector<std::size_t>&,
    const std::vector<double>&);

// Exactly two scalar widths exist (see mh1_pipeline_workspace.cpp): the FP32
// route's float and the full-FP64 route's double.
template Mh1PipelineReverseReport begin_mh1_pipeline_reverse<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineReverseGraphT<float>&,
    const Mh1PipelineReverseLayerTablesT<float>*,
    const Mh1PipelineReverseLinearT<float>&, double, bool);
template Mh1PipelineReverseReport begin_mh1_pipeline_reverse<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineReverseGraphT<double>&,
    const Mh1PipelineReverseLayerTablesT<double>*,
    const Mh1PipelineReverseLinearT<double>&, double, bool);

#define SYMMETRIX_INSTANTIATE_REVERSE_LAYER(NAME)                         \
    template void NAME<float>(                                           \
        Mh1PipelineWorkspaceT<float>&,                                   \
        const Mh1PipelineReverseGraphT<float>&, std::size_t,             \
        std::uint64_t, std::uint64_t,                                    \
        const Mh1PipelineReverseLayerTablesT<float>&,                    \
        const execution::OperatorModule&, const execution::OperatorModule&, \
        Mh1PipelineReverseReport&);                                       \
    template void NAME<double>(                                          \
        Mh1PipelineWorkspaceT<double>&,                                  \
        const Mh1PipelineReverseGraphT<double>&, std::size_t,            \
        std::uint64_t, std::uint64_t,                                    \
        const Mh1PipelineReverseLayerTablesT<double>&,                   \
        const execution::OperatorModule&, const execution::OperatorModule&, \
        Mh1PipelineReverseReport&)
SYMMETRIX_INSTANTIATE_REVERSE_LAYER(execute_mh1_pipeline_reverse_h);
template Mh1PipelineMessageZeroAdjointProof
prove_mh1_pipeline_message_zero_adjoint<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineReverseGraphT<float>&,
    std::size_t, const Mh1PipelineReverseLayerTablesT<float>&,
    const execution::OperatorModule&);
template Mh1PipelineMessageZeroAdjointProof
prove_mh1_pipeline_message_zero_adjoint<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineReverseGraphT<double>&,
    std::size_t, const Mh1PipelineReverseLayerTablesT<double>&,
    const execution::OperatorModule&);
SYMMETRIX_INSTANTIATE_REVERSE_LAYER(execute_mh1_pipeline_reverse_radial);
#undef SYMMETRIX_INSTANTIATE_REVERSE_LAYER

template void execute_mh1_pipeline_reverse_fold<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineReverseLinearT<float>&,
    const float*, const execution::OperatorModule&, Mh1PipelineReverseReport&);
template void execute_mh1_pipeline_reverse_fold<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineReverseLinearT<double>&,
    const double*, const execution::OperatorModule&, Mh1PipelineReverseReport&);

#define SYMMETRIX_INSTANTIATE_REVERSE_END(NAME)                    \
    template void NAME<float>(Mh1PipelineWorkspaceT<float>&,       \
        const Mh1PipelineReverseGraphT<float>&, double,            \
        Mh1PipelineReverseReport&);                                \
    template void NAME<double>(Mh1PipelineWorkspaceT<double>&,     \
        const Mh1PipelineReverseGraphT<double>&, double,           \
        Mh1PipelineReverseReport&)
SYMMETRIX_INSTANTIATE_REVERSE_END(end_mh1_pipeline_reverse_node_forces);
SYMMETRIX_INSTANTIATE_REVERSE_END(end_mh1_pipeline_reverse_stress);
SYMMETRIX_INSTANTIATE_REVERSE_END(end_mh1_pipeline_reverse_directed_forces);
#undef SYMMETRIX_INSTANTIATE_REVERSE_END

} // namespace symmetrix::mh1_pipeline
