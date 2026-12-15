#pragma once

// Binding-only MH1 forward marshalling shared by the production-adjacent
// full-forward entry (`_execute_mh1_pipeline_forward`) and the persistent
// forward cursor (`_Mh1PipelineCursor`).
//
// One marshalling path, one ownership rule: a plan built here copies the
// Python-supplied graph, embedding program, and per-layer tables into a
// storage owner, and the library `prepare_mh1_pipeline_forward_plan` binds the
// plan's views (and, on a device build, its execution-space mirrors and the
// compact stream) to that owner. Nothing a stage launches against points at a
// binding-local array or at a NumPy buffer, so a cursor that outlives this
// call can never launch against freed storage. The full-forward entry keeps its
// historical behavior by executing the same plan through the evaluator (which
// builds a per-evaluation cursor over it) and reporting the same accounting.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mh1_l0_tables.hpp"
#include "mh1_pipeline_cursor.hpp"
#include "mh1_pipeline_workspace_binding.hpp"
#include "mh1_stage_timings_report.hpp"

namespace symmetrix::mh1_pipeline::binding {

namespace py = pybind11;

// One named field of a declared layer-table mapping. A namespace-scope helper
// (not a lambda inside a templated binding) so the result is a plain
// `py::object` and the `.cast<T>()` calls that follow parse as member
// templates.
inline py::object mh1_layer_field(const py::dict& declared, const char* name)
{
    if (!declared.contains(name))
        throw py::value_error(
            std::string("layer table '") + name + "' is missing");
    return declared[name];
}

// Bind the M4.4 5A prepared Task-1 layer-0 owner to a workspace and size the
// factored route's grow-only scratch. `prepared` is the native preparation
// dict (or None, which requests the route and records the named legacy
// fallback). A previous owner/device mirror is fenced before replacement.
template <typename Scalar>
void bind_mh1_pipeline_factored_l0(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& prepared)
{
    using namespace symmetrix::mh1_pipeline;
    if (prepared.is_none()) {
        set_mh1_pipeline_factored_l0_unavailable(workspace,
            "no prepared layer-0 table set was supplied");
        return;
    }
    const py::dict declared = prepared.cast<py::dict>();
    const auto field = [&declared](const char* name) -> py::object {
        if (!declared.contains(name))
            throw py::value_error(std::string(
                "prepared layer-0 tables are missing '") + name + "'");
        return declared[name];
    };
    if (!py::cast<bool>(field("available"))) {
        set_mh1_pipeline_factored_l0_unavailable(workspace,
            py::cast<std::string>(field("unavailable_reason")));
        return;
    }
    Mh1L0Tables tables;
    tables.active_type_count = py::cast<int>(field("T"));
    tables.hidden_width = py::cast<int>(field("H"));
    tables.weight_count = py::cast<int>(field("K"));
    tables.basis_width = py::cast<int>(field("NB"));
    tables.interval_count = py::cast<int>(field("intervals"));
    tables.h = py::cast<double>(field("h"));
    tables.x0 = py::cast<double>(field("x0"));
    const auto copy_doubles = [](const py::object& object) {
        const auto array = py::cast<py::array_t<double,
            py::array::c_style | py::array::forcecast>>(object);
        return std::vector<double>(array.data(), array.data() + array.size());
    };
    const auto copy_ints = [](const py::object& object) {
        const auto array =
            py::cast<py::array_t<int, py::array::c_style>>(object);
        return std::vector<int>(array.data(), array.data() + array.size());
    };
    tables.basis = copy_doubles(field("basis"));
    tables.model_index_to_compact =
        copy_ints(field("model_index_to_compact"));
    tables.sorted_active_model_indices =
        copy_ints(field("sorted_active_model_indices"));
    const auto projections = py::cast<py::list>(field("Q"));
    const auto transposes = py::cast<py::list>(field("Q_transpose"));
    if (projections.size() != transposes.size())
        throw py::value_error(
            "prepared layer-0 tables declare a different number of Q and Q^T "
            "matrices");
    const auto k0 = tables.active_type_count * tables.basis_width;
    for (py::ssize_t level = 0; level < projections.size(); ++level) {
        const auto q = py::cast<py::array_t<double,
            py::array::c_style | py::array::forcecast>>(projections[level]);
        const auto qt = py::cast<py::array_t<double,
            py::array::c_style | py::array::forcecast>>(transposes[level]);
        if (q.ndim() != 2 || q.shape(0) != k0 || q.shape(1) <= 0
            || qt.ndim() != 2 || qt.shape(0) != q.shape(1)
            || qt.shape(1) != k0)
            throw py::value_error(
                "prepared layer-0 Q/Q^T level "
                + std::to_string(level) + " does not have shape K0 x width "
                "(K0 = " + std::to_string(k0) + ")");
        tables.level_widths.push_back(static_cast<int>(q.shape(1)));
        tables.Q.emplace_back(q.data(), q.data() + q.size());
        tables.Q_transpose.emplace_back(qt.data(), qt.data() + qt.size());
    }
    set_mh1_pipeline_factored_l0_tables(workspace, std::move(tables));
    ensure_mh1_pipeline_factored_l0_scratch(
        workspace, workspace.num_nodes, workspace.num_edges);
}

// Convert one declared layer-table entry into the plan's owning storage.
template <typename Scalar>
void declare_forward_layer_table(
    symmetrix::mh1_pipeline::Mh1PipelineCursorStorageT<Scalar>& storage,
    const py::dict& declared, const std::size_t layer)
{
    using scalar_array =
        py::array_t<Scalar, py::array::c_style | py::array::forcecast>;
    const auto coefficients =
        mh1_layer_field(declared, "coefficients").cast<scalar_array>();
    const auto global_types =
        mh1_layer_field(declared, "global_types").cast<
            py::array_t<int, py::array::c_style | py::array::forcecast>>();
    const auto mask =
        mh1_layer_field(declared, "output_mask").cast<scalar_array>();
    storage.spline_coefficients[layer].assign(
        coefficients.data(), coefficients.data() + coefficients.size());
    storage.global_types[layer].assign(
        global_types.data(), global_types.data() + global_types.size());
    storage.output_mask[layer].assign(
        mask.data(), mask.data() + mask.size());
    storage.edge_types[layer] =
        mh1_layer_field(declared, "edge_types").cast<std::uint32_t>();
    storage.intervals[layer] =
        mh1_layer_field(declared, "intervals").cast<std::uint32_t>();
    storage.functions[layer] =
        mh1_layer_field(declared, "functions").cast<std::uint32_t>();
    storage.h[layer] = mh1_layer_field(declared, "h").cast<double>();
    storage.x0[layer] = mh1_layer_field(declared, "x0").cast<double>();
}

// Build one forward plan from the Python graph/embedding/table arguments.
// The storage owner keeps every array the plan addresses alive; the library
// binds the views (and builds the device mirrors and compact stream) before
// returning.
template <typename Scalar>
symmetrix::mh1_pipeline::Mh1PipelineForwardPlanT<Scalar>
build_mh1_pipeline_forward_plan(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& node_types_object,
    const py::object& num_neigh_object,
    const py::object& neigh_types_object,
    const py::object& sources_object,
    const py::object& radius_object,
    const py::object& harmonics_object,
    const py::object& candidate_sources_object,
    const py::object& candidate_num_neigh_object,
    const py::object& candidate_neigh_types_object,
    const py::object& positions_object,
    const py::object& reference_positions_object,
    const py::object& reference_xyz_object,
    const py::object& cell_object,
    const py::object& inverse_cell_object,
    const py::object& pbc_object,
    const py::object& embedding_model_indices_object,
    const py::object& embedding_instructions_object,
    const py::object& embedding_path_weights_object,
    const py::object& embedding_weights_object,
    const py::object& embedding_output_mask_object,
    const py::list& layer_tables)
{
    using namespace symmetrix::mh1_pipeline;
    using IntArray =
        py::array_t<int, py::array::c_style | py::array::forcecast>;
    using ScalarArray =
        py::array_t<Scalar, py::array::c_style | py::array::forcecast>;
    using DoubleArray =
        py::array_t<double, py::array::c_style | py::array::forcecast>;
    const auto node_types = node_types_object.cast<IntArray>();
    const auto num_neigh = num_neigh_object.cast<IntArray>();
    const auto neigh_types = neigh_types_object.cast<IntArray>();
    const auto sources = sources_object.cast<IntArray>();
    const auto radius = radius_object.cast<DoubleArray>();
    const auto harmonics = harmonics_object.cast<ScalarArray>();
    const bool has_candidate_topology = !candidate_sources_object.is_none()
        && !candidate_num_neigh_object.is_none()
        && !candidate_neigh_types_object.is_none();
    const bool has_geometry = !positions_object.is_none()
        && !reference_positions_object.is_none()
        && !reference_xyz_object.is_none() && !cell_object.is_none()
        && !inverse_cell_object.is_none() && !pbc_object.is_none();
    if (has_candidate_topology != has_geometry)
        throw py::value_error(
            "geometry updates need the candidate topology and the reference "
            "geometry together");
    IntArray candidate_sources;
    IntArray candidate_num_neigh;
    IntArray candidate_neigh_types;
    DoubleArray positions;
    DoubleArray reference_positions;
    DoubleArray reference_xyz;
    DoubleArray cell;
    DoubleArray inverse_cell;
    IntArray pbc;
    std::size_t candidate_edges = 0;
    if (has_candidate_topology) {
        candidate_sources = candidate_sources_object.cast<IntArray>();
        candidate_num_neigh = candidate_num_neigh_object.cast<IntArray>();
        candidate_neigh_types =
            candidate_neigh_types_object.cast<IntArray>();
        positions = positions_object.cast<DoubleArray>();
        reference_positions =
            reference_positions_object.cast<DoubleArray>();
        reference_xyz = reference_xyz_object.cast<DoubleArray>();
        cell = cell_object.cast<DoubleArray>();
        inverse_cell = inverse_cell_object.cast<DoubleArray>();
        pbc = pbc_object.cast<IntArray>();
        candidate_edges = static_cast<std::size_t>(candidate_sources.size());
    }
    const auto embedding_model_indices =
        embedding_model_indices_object.cast<IntArray>();
    const auto embedding_instructions =
        embedding_instructions_object.cast<IntArray>();
    const auto embedding_path_weights =
        embedding_path_weights_object.cast<ScalarArray>();
    const auto embedding_weights =
        embedding_weights_object.cast<ScalarArray>();
    const auto embedding_output_mask =
        embedding_output_mask_object.cast<ScalarArray>();
    const auto nodes = static_cast<std::size_t>(node_types.size());
    const auto edges = static_cast<std::size_t>(sources.size());
    if (num_neigh.size() != static_cast<py::ssize_t>(nodes))
        throw py::value_error("num_neigh must have one entry per node");
    if (neigh_types.size() != static_cast<py::ssize_t>(edges)
        || radius.size() != static_cast<py::ssize_t>(edges))
        throw py::value_error(
            "neigh_types and radius must have one entry per edge");
    if (harmonics.ndim() != 2
        || harmonics.shape(0) != static_cast<py::ssize_t>(edges))
        throw py::value_error(
            "harmonics must be an (edges, extent) array");
    if (has_candidate_topology) {
        if (candidate_num_neigh.size() != static_cast<py::ssize_t>(nodes))
            throw py::value_error(
                "candidate num_neigh must have one entry per node");
        if (candidate_neigh_types.size()
                != static_cast<py::ssize_t>(candidate_edges)
            || candidate_edges < edges)
            throw py::value_error(
                "candidate neigh_types must cover every active edge");
        if (positions.size() != static_cast<py::ssize_t>(3 * nodes)
            || reference_positions.size()
                != static_cast<py::ssize_t>(3 * nodes))
            throw py::value_error(
                "positions and reference positions must hold three "
                "components per node");
        if (reference_xyz.size()
            != static_cast<py::ssize_t>(3 * candidate_edges))
            throw py::value_error(
                "reference xyz must hold three components per candidate edge");
        if (cell.size() != 9 || inverse_cell.size() != 9 || pbc.size() != 3)
            throw py::value_error(
                "cell and inverse cell must be 3x3 and pbc must have three "
                "entries");
    }
    if (embedding_instructions.ndim() != 2
        || embedding_instructions.shape(1) != 6)
        throw py::value_error(
            "embedding instructions must be an (n, 6) array");
    if (embedding_path_weights.size() != embedding_instructions.shape(0))
        throw py::value_error(
            "embedding path weights must match the instruction count");
    if (layer_tables.size()
        != static_cast<py::ssize_t>(mh1_pipeline_layer_count))
        throw py::value_error("layer tables must name exactly two layers");

    auto storage = std::make_shared<Mh1PipelineCursorStorageT<Scalar>>();
    storage->retained_candidate_topology = has_candidate_topology;
    storage->node_types.assign(node_types.data(),
        node_types.data() + node_types.size());
    storage->num_neigh.assign(
        num_neigh.data(), num_neigh.data() + num_neigh.size());
    storage->neigh_types.assign(
        neigh_types.data(), neigh_types.data() + neigh_types.size());
    storage->sources.assign(sources.data(), sources.data() + sources.size());
    storage->radius.assign(radius.data(), radius.data() + radius.size());
    storage->harmonics.assign(
        harmonics.data(), harmonics.data() + harmonics.size());
    storage->harmonics_extent =
        static_cast<std::size_t>(harmonics.shape(1));
    if (has_candidate_topology) {
        storage->candidate_sources.assign(candidate_sources.data(),
            candidate_sources.data() + candidate_sources.size());
        storage->candidate_num_neigh.assign(candidate_num_neigh.data(),
            candidate_num_neigh.data() + candidate_num_neigh.size());
        storage->candidate_neigh_types.assign(candidate_neigh_types.data(),
            candidate_neigh_types.data() + candidate_neigh_types.size());
        storage->positions.assign(positions.data(),
            positions.data() + positions.size());
        storage->reference_positions.assign(reference_positions.data(),
            reference_positions.data() + reference_positions.size());
        storage->reference_xyz.assign(reference_xyz.data(),
            reference_xyz.data() + reference_xyz.size());
        storage->cell.assign(cell.data(), cell.data() + cell.size());
        storage->inverse_cell.assign(inverse_cell.data(),
            inverse_cell.data() + inverse_cell.size());
        storage->pbc.assign(pbc.data(), pbc.data() + pbc.size());
    }
    storage->embedding_model_indices.assign(
        embedding_model_indices.data(),
        embedding_model_indices.data() + embedding_model_indices.size());
    storage->embedding_instructions.assign(
        embedding_instructions.data(),
        embedding_instructions.data() + embedding_instructions.size());
    // The validated n x 6 shape's row count is the artifact's instruction
    // count; the flattened vector length is six times that.
    storage->embedding_instruction_rows =
        static_cast<std::size_t>(embedding_instructions.shape(0));
    storage->embedding_path_weights.assign(embedding_path_weights.data(),
        embedding_path_weights.data() + embedding_path_weights.size());
    storage->embedding_weights.assign(
        embedding_weights.data(),
        embedding_weights.data() + embedding_weights.size());
    storage->embedding_output_mask.assign(embedding_output_mask.data(),
        embedding_output_mask.data() + embedding_output_mask.size());
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const py::dict declared = layer_tables[layer].cast<py::dict>();
        declare_forward_layer_table(*storage, declared, layer);
    }

    Mh1PipelineForwardPlanT<Scalar> plan;
    plan.storage = std::move(storage);
    prepare_mh1_pipeline_forward_plan(workspace, plan);
    return plan;
}

// Build only the reverse-specific storage. The cursor attaches it to its
// forward owner in configure_reverse(), so common graph/table arrays and
// device mirrors have exactly one owner.
template <typename Scalar>
symmetrix::mh1_pipeline::Mh1PipelineReversePlanT<Scalar>
build_mh1_pipeline_reverse_plan(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& xyz_object, const py::list& layer_tables,
    const py::object& fold_instructions_object,
    const py::object& fold_path_weights_object, const double volume)
{
    using namespace symmetrix::mh1_pipeline;
    using ScalarArray = py::array_t<Scalar, py::array::c_style | py::array::forcecast>;
    using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
    using IntArray = py::array_t<std::int32_t,
        py::array::c_style | py::array::forcecast>;
    const auto xyz = xyz_object.cast<DoubleArray>();
    const auto fold_instructions = fold_instructions_object.cast<IntArray>();
    const auto fold_path_weights = fold_path_weights_object.cast<ScalarArray>();
    if (xyz.size() != static_cast<py::ssize_t>(3 * workspace.num_edges))
        throw py::value_error("xyz must hold three components per edge");
    if (fold_instructions.ndim() != 2
        || fold_instructions.shape(1) != static_cast<py::ssize_t>(
            mh1_pipeline_fold_instruction_columns))
        throw py::value_error("the fold instructions must be an (n, 13) array");
    if (fold_path_weights.size() != fold_instructions.shape(0))
        throw py::value_error(
            "the fold path weights must match the instruction count");
    if (layer_tables.size()
        != static_cast<py::ssize_t>(mh1_pipeline_layer_count))
        throw py::value_error("layer tables must name exactly two layers");

    auto storage = std::make_shared<Mh1PipelineReverseCursorStorageT<Scalar>>();
    storage->xyz.assign(xyz.data(), xyz.data() + xyz.size());
    storage->fold.input_dimension = workspace.widths.layers[1].layer_input;
    storage->fold.output_dimension = workspace.widths.layers[1].up;
    storage->fold.num_paths =
        static_cast<std::size_t>(fold_instructions.shape(0));
    storage->fold_instructions.assign(fold_instructions.data(),
        fold_instructions.data() + fold_instructions.size());
    storage->fold_path_weights.assign(fold_path_weights.data(),
        fold_path_weights.data() + fold_path_weights.size());
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const py::dict declared = layer_tables[layer].cast<py::dict>();
        auto& entry = storage->tables[layer];
        entry.extents.message_edge_harmonics =
            mh1_layer_field(declared, "message_edge_harmonics")
                .cast<std::size_t>();
        entry.extents.message_output =
            mh1_layer_field(declared, "message_output").cast<std::size_t>();
        entry.extents.radial_source_width =
            mh1_layer_field(declared, "radial_source_width")
                .cast<std::size_t>();
        if (declared.contains("prepared_reverse_weights")) {
            const auto panels =
                declared["prepared_reverse_weights"].cast<ScalarArray>();
            storage->prepared_reverse_weights[layer].assign(panels.data(),
                panels.data() + panels.size());
        }
    }
    Mh1PipelineReversePlanT<Scalar> plan;
    plan.storage = std::move(storage);
    plan.volume = volume;
    return plan;
}

// The report as the Python surfaces publish it. One conversion for the
// full-forward entry, the walk report, and the cursor, so the accounting
// vocabulary cannot drift between them.
inline py::dict forward_report_to_dict(
    const symmetrix::mh1_pipeline::Mh1PipelineForwardReport& report)
{
    py::dict result;
    result["order"] = report.order;
    result["superseded"] = report.superseded;
    result["artifact_slots"] = report.artifact_slots;
    result["interlude_slots"] = report.interlude_slots;
    result["radial_block_launches"] = report.radial_block_launches;
    py::list radial_edge_block_size;
    for (const auto size : report.radial_edge_block_size)
        radial_edge_block_size.append(size);
    result["radial_edge_block_size"] = radial_edge_block_size;
    result["node_program_launches"] = report.node_program_launches;
    py::list tile_launches;
    py::list tile_node_rows;
    for (const auto count : report.tile_launches)
        tile_launches.append(count);
    for (const auto rows : report.tile_node_rows)
        tile_node_rows.append(rows);
    result["tile_launches"] = tile_launches;
    result["tile_node_rows"] = tile_node_rows;
    result["tile_mode"] = report.tile_mode;
    result["tile_rows"] = report.tile_rows;
    result["tile_count"] = report.tile_count;
    result["up_interludes"] = report.up_interludes;
    result["up_validation_launches"] = report.up_validation_launches;
    result["linear_parameter_packs"] = report.linear_parameter_packs;
    result["readout_launches"] = report.readout_launches;
    result["l0_route"] = report.l0_route;
    result["l0_fallback_reason"] = report.l0_fallback_reason;
    result["factored_r0_launches"] = report.factored_r0_launches;
    result["factored_h0_launches"] = report.factored_h0_launches;
    result["legacy_l0_r0_launches"] = report.legacy_l0_r0_launches;
    result["legacy_l0_h0_launches"] = report.legacy_l0_h0_launches;
    result["projection_gemms"] = report.projection_gemms;
    result["l0_projection_backend"] = report.l0_projection_backend;
    result["stage_timing"] =
        symmetrix::mh1_pipeline::binding::forward_stage_timing_report(report);
    return result;
}

inline py::dict reverse_report_to_dict(
    const symmetrix::mh1_pipeline::Mh1PipelineReverseReport& report)
{
    py::dict result;
    result["order"] = report.order;
    result["superseded"] = report.superseded;
    result["artifact_slots"] = report.artifact_slots;
    result["proof_launches"] = report.proof_launches;
    result["superseded_skips"] = report.superseded_skips;
    result["node_program_launches"] = report.node_program_launches;
    result["retained_pre_gate_launches"] =
        report.retained_pre_gate_launches;
    result["recompute_launches"] = report.recompute_launches;
    result["message_proof_launches"] = report.message_proof_launches;
    result["radial_launches"] = report.radial_launches;
    result["radial_tile_launches"] = report.radial_tile_launches;
    result["radial_neighbor_features_offset"] =
        report.radial_neighbor_features_offset;
    result["fold_transposes"] = report.fold_transposes;
    result["fold_launches"] = report.fold_launches;
    result["l0_route"] = report.l0_route;
    result["l0_fallback_reason"] = report.l0_fallback_reason;
    result["factored_h0_reverse_launches"] =
        report.factored_h0_reverse_launches;
    result["factored_r0_reverse_launches"] =
        report.factored_r0_reverse_launches;
    result["legacy_l0_h0_reverse_launches"] =
        report.legacy_l0_h0_reverse_launches;
    result["legacy_l0_r0_reverse_launches"] =
        report.legacy_l0_r0_reverse_launches;
    result["projection_transposes"] = report.projection_transposes;
    result["l0_projection_backend"] = report.l0_projection_backend;
    result["stage_timing"] =
        symmetrix::mh1_pipeline::binding::reverse_stage_timing_report(report);
    return result;
}

// The admitted forward modules (and, when the factored route is requested, the
// layer-0 reverse pair its preflight consults) with the generation the memos
// key on. Resolved once per cursor; never reloaded or recompacted.
template <typename Evaluator>
symmetrix::mh1_pipeline::Mh1PipelineForwardModules mh1_forward_module_set(
    Evaluator& self, const bool factored_requested)
{
    using namespace symmetrix::mh1_pipeline;
    Mh1PipelineForwardModules modules;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        modules.radial[layer] = &self.mh1_pipeline_forward_module(
            Mh1StageKind::radial, layer, false);
        modules.node_program[layer] = &self.mh1_pipeline_forward_module(
            Mh1StageKind::node_program, layer, false);
    }
    modules.readout = &self.mh1_pipeline_forward_module(
        Mh1StageKind::readout, 0, false);
    modules.bundle_generation = self.mh1_pipeline_bundle_generation();
    if (factored_requested) {
        modules.radial_reverse = &self.mh1_pipeline_forward_module(
            Mh1StageKind::radial, 0, true);
        modules.node_program_reverse = &self.mh1_pipeline_forward_module(
            Mh1StageKind::node_program, 0, true);
    }
    return modules;
}

template <typename Scalar, typename Evaluator>
symmetrix::mh1_pipeline::Mh1PipelineReverseModulesT<Scalar>
mh1_reverse_module_set(Evaluator& self)
{
    using namespace symmetrix::mh1_pipeline;
    Mh1PipelineReverseModulesT<Scalar> modules;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        modules.radial[layer] = &self.mh1_pipeline_forward_module(
            Mh1StageKind::radial, layer, true);
        modules.node_program[layer] = &self.mh1_pipeline_forward_module(
            Mh1StageKind::node_program, layer, true);
        modules.message[layer] = &self.mh1_pipeline_forward_module(
            Mh1StageKind::message, layer, true);
    }
    modules.fold = &self.mh1_pipeline_forward_module(
        Mh1StageKind::node_program, 1, true);
    modules.bundle_generation = self.mh1_pipeline_bundle_generation();
    modules.h_artifact_generation.fill(modules.bundle_generation);
    modules.message_artifact_generation.fill(modules.bundle_generation);
    if (self.mh1_pipeline_has_zbl())
        modules.zbl = [&self](Mh1PipelineWorkspaceT<Scalar>& workspace,
                          const Mh1PipelineReverseGraphT<Scalar>& graph,
                          Mh1PipelineReverseReport& report) {
            self.execute_mh1_pipeline_zbl(workspace, graph, report);
        };
    return modules;
}

// The Python handle of one persistent forward cursor. It owns a copy of the
// workspace handle (so the workspace, its read-only tables, and the compact
// stream outlive every Python-side cursor reference) and the cursor itself
// (which owns the plan and its storage).
struct Mh1PipelineCursorHandle {
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle workspace;
    std::shared_ptr<symmetrix::mh1_pipeline::Mh1PipelineCursorT<float>> cursor;
    std::shared_ptr<symmetrix::mh1_pipeline::Mh1PipelineCursorT<double>>
        cursor64;
    // Evaluator guard: the native stage modules belong to the evaluator's
    // admitted module array, so a bundle reload invalidates every module
    // pointer this cursor holds. The Python factory keeps the evaluator alive
    // for the handle's lifetime; this callback lets each transition entry
    // refuse a stale generation before any launch or mutation.
    std::function<void()> validate_generation;
    mutable std::uint64_t state_access_generation = 0;

    bool is_float64() const { return workspace.is_float64(); }

    void require_current_generation() const
    {
        if (validate_generation)
            validate_generation();
    }
};

template <typename Scalar, typename Evaluator>
void configure_mh1_pipeline_reverse_cursor(
    Evaluator& self, Mh1PipelineCursorHandle& handle,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& xyz, const py::list& layer_tables,
    const py::object& fold_instructions, const py::object& fold_path_weights,
    const double volume)
{
    using namespace symmetrix::mh1_pipeline;
    handle.require_current_generation();
    auto plan = build_mh1_pipeline_reverse_plan<Scalar>(workspace, xyz,
        layer_tables, fold_instructions, fold_path_weights, volume);
    auto modules = mh1_reverse_module_set<Scalar>(self);
    if constexpr (std::is_same_v<Scalar, double>) {
        if (!handle.cursor64)
            throw py::value_error("the cursor does not own a float64 session");
        handle.cursor64->configure_reverse(std::move(plan), std::move(modules));
    } else {
        if (!handle.cursor)
            throw py::value_error("the cursor does not own a float32 session");
        handle.cursor->configure_reverse(std::move(plan), std::move(modules));
    }
}

// One captured logical state. Every field array is copied into immutable
// snapshot-owned storage in its original memory space, so later transitions,
// reset, and donor destruction cannot alter the captured state.
struct Mh1PipelineStateSnapshot {
    symmetrix::pipeline_state::PipelineStateSnapshot state;

    const symmetrix::pipeline_state::PipelineStateView& view() const
    {
        return state.view;
    }
};

// Capture the state the production full-forward entry left in `workspace`,
// using the report that entry returned for its route/generation metadata.
template <typename Scalar>
Mh1PipelineStateSnapshot capture_mh1_forward_state(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& ws,
    const std::size_t num_nodes,
    const symmetrix::mh1_pipeline::Mh1PipelineForwardReport& report)
{
    Mh1PipelineStateSnapshot snapshot;
    auto state = symmetrix::mh1_pipeline::mh1_pipeline_forward_state_view<Scalar>(
        ws, num_nodes, report,
        symmetrix::mh1_pipeline::Mh1PipelineForwardCheckpoint::forward_complete);
    snapshot.state = symmetrix::pipeline_state::copy_pipeline_state(state.view);
    return snapshot;
}

template <typename Scalar>
Mh1PipelineStateSnapshot capture_mh1_reverse_state(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& ws,
    const std::size_t num_nodes)
{
    Mh1PipelineStateSnapshot snapshot;
    symmetrix::mh1_pipeline::Mh1PipelineForwardReport forward_report;
    forward_report.l0_route = ws.factored_l0.forward_route;
    forward_report.l0_fallback_reason = ws.factored_l0.forward_route_reason;
    auto state = symmetrix::mh1_pipeline::mh1_pipeline_reverse_state_view<Scalar>(
        ws, num_nodes, forward_report,
        symmetrix::mh1_pipeline::Mh1PipelineReverseCheckpoint::finished);
    snapshot.state = symmetrix::pipeline_state::copy_pipeline_state(state.view);
    return snapshot;
}

// Construct one persistent cursor from the same arguments the full-forward
// entry takes. Construction performs no forward work; the first `step()` is
// `begin`.
template <typename Scalar, typename Evaluator>
Mh1PipelineCursorHandle make_mh1_pipeline_forward_cursor(
    Evaluator& self,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& node_types_object,
    const py::object& num_neigh_object,
    const py::object& neigh_types_object,
    const py::object& sources_object,
    const py::object& radius_object,
    const py::object& harmonics_object,
    const py::object& candidate_sources_object,
    const py::object& candidate_num_neigh_object,
    const py::object& candidate_neigh_types_object,
    const py::object& positions_object,
    const py::object& reference_positions_object,
    const py::object& reference_xyz_object,
    const py::object& cell_object,
    const py::object& inverse_cell_object,
    const py::object& pbc_object,
    const py::object& embedding_model_indices_object,
    const py::object& embedding_instructions_object,
    const py::object& embedding_path_weights_object,
    const py::object& embedding_weights_object,
    const py::object& embedding_output_mask_object,
    const py::list& layer_tables,
    const py::object& prepared_l0,
    const bool request_factored,
    const bool use_bound)
{
    using namespace symmetrix::mh1_pipeline;
    auto plan = build_mh1_pipeline_forward_plan<Scalar>(workspace,
        node_types_object, num_neigh_object, neigh_types_object,
        sources_object, radius_object, harmonics_object,
        candidate_sources_object, candidate_num_neigh_object,
        candidate_neigh_types_object, positions_object,
        reference_positions_object, reference_xyz_object, cell_object,
        inverse_cell_object, pbc_object, embedding_model_indices_object,
        embedding_instructions_object, embedding_path_weights_object,
        embedding_weights_object, embedding_output_mask_object, layer_tables);
    // The factored arm binds (or reuses) the Task-1 owner before the route is
    // requested, exactly as the full-forward entry does.
    if (request_factored) {
        if (!use_bound)
            bind_mh1_pipeline_factored_l0(workspace, prepared_l0);
        plan.tables[0].factored_requested = true;
    }
    auto modules = mh1_forward_module_set(
        self, plan.tables[0].factored_requested);
    Mh1PipelineCursorHandle result;
    result.workspace = handle;
    const auto generation = self.mh1_pipeline_bundle_generation();
    result.validate_generation = [&self, generation]() {
        if (self.mh1_pipeline_bundle_generation() != generation)
            throw std::logic_error(
                "mh1 forward cursor: the evaluator's MH1 pipeline bundle was "
                "replaced after this cursor was constructed; its admitted "
                "modules are stale (rebuild the cursor)");
    };
    if constexpr (std::is_same_v<Scalar, double>) {
        result.cursor64 = std::make_shared<Mh1PipelineCursorT<double>>(
            workspace, std::move(plan), modules,
            self.mh1_stage_timing_enabled());
    } else {
        result.cursor = std::make_shared<Mh1PipelineCursorT<float>>(
            workspace, std::move(plan), modules,
            self.mh1_stage_timing_enabled());
    }
    return result;
}

} // namespace symmetrix::mh1_pipeline::binding
