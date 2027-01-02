#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <barrier>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

#include "device_environment.hpp"
#include "mace_kokkos_binding_helpers.hpp"

#include "family_interface.hpp"
#include "implementation_registry.hpp"
#include "mace_nonlinear_kokkos.hpp"
#include "mace_polar_binding.hpp"
#include "mace_polar_delta_binding.hpp"
#include "mace_polar_deltas.hpp"
#include "mace_polar_kokkos.hpp"
#include "mace_polar_schema.hpp"
#include "mh1_l0_tables.hpp"
#include "mh1_model_reduction.hpp"
#include "mh1_pipeline_binding.hpp"
#include "mh1_pipeline_workspace_binding.hpp"
#include "mh1_stage_timings_report.hpp"
#include "utilities_kokkos.hpp"

namespace py=pybind11;
using IntArray=py::array_t<int,py::array::c_style|py::array::forcecast>;
using Int64Array=py::array_t<std::int64_t,py::array::c_style|py::array::forcecast>;
using FloatArray=py::array_t<float,py::array::c_style|py::array::forcecast>;
using DoubleArray=py::array_t<double,py::array::c_style|py::array::forcecast>;

// The MH1 forward marshalling and factored-owner binding live in the shared
// binding header so the full-forward entry and the forward cursor cannot
// diverge; the reverse marshalling below resolves the same field helper.
using symmetrix::mh1_pipeline::binding::bind_mh1_pipeline_factored_l0;
using symmetrix::mh1_pipeline::binding::mh1_layer_field;

namespace {

// A whole result view as a new flat NumPy array, filled by one deep copy.
py::array_t<double> result_array(const Kokkos::View<double*>& view)
{
    const auto extent=view.extent(0);
    return symmetrix::python::detail::view_prefix_array(
        view,extent,{static_cast<py::ssize_t>(extent)});
}

// The neutral artifact envelope as the dict every readiness binding reports, so
// the readiness property and the artifact loader cannot drift apart.
py::dict family_artifact_readiness_dict(
    const symmetrix::execution::ArtifactReadiness& readiness)
{
    py::dict result;
    result["ready"] = readiness.ready;
    result["target"] = readiness.target;
    result["artifact_id"] = readiness.artifact_id;
    result["generation_fingerprint"] = readiness.generation_fingerprint;
    result["semantic_fingerprint"] = readiness.semantic_fingerprint;
    result["structure_fingerprint"] = readiness.structure_fingerprint;
    result["reason"] = readiness.reason;
    return result;
}

py::list mh1_irrep_block_pattern_list(
    const std::vector<MaceMH1IrrepBlockPattern>& blocks)
{
    py::list result;
    for (const auto& block : blocks) {
        py::dict entry;
        entry["multiplicity"] = block.multiplicity;
        entry["l"] = block.l;
        entry["parity"] = block.parity;
        result.append(std::move(entry));
    }
    return result;
}

py::dict mh1_layer_descriptor_dict(const MaceMH1LayerDescriptor& layer)
{
    py::dict result;
    result["interaction_index"] = layer.interaction_index;
    result["uvu_channels"] = layer.uvu_channels;
    result["edge_blocks"] = mh1_irrep_block_pattern_list(layer.edge_blocks);
    result["product_output_blocks"] =
        mh1_irrep_block_pattern_list(layer.product_output_blocks);
    result["final_output_policy"] =
        mace_mh1_final_output_policy_name(layer.final_output_policy);
    return result;
}

py::dict mh1_family_descriptor_dict(
    const MaceMH1FamilyDescriptor& descriptor)
{
    py::dict result;
    result["compatible"] = descriptor.compatible;
    result["l_max"] = descriptor.l_max;
    result["radial_size"] = descriptor.radial_size;
    result["node_channels"] = descriptor.node_channels;
    result["first_layer_edge_channels"] =
        descriptor.first_layer_edge_channels();
    result["rejection_reason"] = descriptor.rejection_reason;
    py::list layers;
    for (const auto& layer : descriptor.layers)
        layers.append(mh1_layer_descriptor_dict(layer));
    result["layers"] = std::move(layers);
    return result;
}

// The MH-1 stage description rendered in the contract's own schedule
// vocabulary, so a test can compare the native description with the schedule
// the contract generates for the same layer count instead of trusting that the
// two vocabularies still agree.
py::dict stage_description_dict(
    const symmetrix::mace_nonlinear::StageDescription& description)
{
    auto stage_entry = [](const symmetrix::mace_nonlinear::Stage& stage) {
        py::dict entry;
        switch (stage.kind) {
        case symmetrix::mace_nonlinear::StageKind::node_program:
            entry["kind"] = "node_program";
            entry["phase"] = stage.phase;
            break;
        case symmetrix::mace_nonlinear::StageKind::edge_tensor_product:
            entry["kind"] = "edge_tensor_product";
            entry["layer"] = stage.layer;
            break;
        case symmetrix::mace_nonlinear::StageKind::edge_tensor_product_reverse:
            entry["kind"] = "edge_tensor_product_reverse";
            entry["layer"] = stage.layer;
            break;
        }
        return entry;
    };
    py::dict result;
    result["layer_count"] = description.layer_count();
    auto regions = py::list();
    for (std::size_t layer = 0; layer < description.layer_count(); ++layer) {
        py::dict entry;
        entry["layer"] = layer;
        entry["edge_forward"] = std::string(description.edge_forward(layer));
        entry["node_forward"] = std::string(description.node_forward(layer));
        entry["node_reverse"] = std::string(description.node_reverse(layer));
        entry["edge_reverse"] = std::string(description.edge_reverse(layer));
        regions.append(std::move(entry));
    }
    result["profile_regions"] = std::move(regions);
    auto forward = py::list();
    for (const auto& stage : description.forward_schedule())
        forward.append(stage_entry(stage));
    auto reverse = py::list();
    for (const auto& stage : description.reverse_schedule())
        reverse.append(stage_entry(stage));
    result["forward_schedule"] = forward;
    result["reverse_schedule"] = reverse;
    return result;
}

// nlohmann::json has no pybind type caster; project it to plain Python
// containers exactly like the foundation binding (mace_kokkos.cpp).
py::object mh1_json_to_py(const nlohmann::json& json)
{
    if (json.is_null())
        return py::none();
    if (json.is_boolean())
        return py::bool_(json.get<bool>());
    if (json.is_number_integer())
        return py::int_(json.get<std::int64_t>());
    if (json.is_number_unsigned())
        return py::int_(json.get<std::uint64_t>());
    if (json.is_number_float())
        return py::float_(json.get<double>());
    if (json.is_string())
        return py::str(json.get<std::string>());
    if (json.is_array()) {
        py::list list;
        for (const auto& item : json)
            list.append(mh1_json_to_py(item));
        return py::object(std::move(list));
    }
    if (json.is_object()) {
        py::dict dict;
        for (auto it = json.begin(); it != json.end(); ++it)
            dict[py::str(it.key())] = mh1_json_to_py(it.value());
        return py::object(std::move(dict));
    }
    throw py::type_error("MH1 fixture table value type is unsupported.");
}
// Python -> JSON projection for the MH1 bundle loader: mappings with string
// keys, integers (booleans excluded from the integer arm, admitted as JSON
// booleans), strings, JSON null, and sequences, recursively. The bundle and
// packet objects are JSON documents (prepared manifests and packet extents),
// so build metadata such as provenance legitimately carries booleans and
// nulls; typed admission still rejects a boolean or null where an integer,
// string, or object is required, with the descriptive field error. Same
// converter shape as the packet and executor bindings.
nlohmann::json mh1_py_to_json(const py::handle& object)
{
    if (py::isinstance<py::bool_>(object))
        return nlohmann::json(object.cast<bool>());
    if (object.is_none())
        return nlohmann::json(nullptr);
    if (py::isinstance<py::int_>(object)) {
        int overflow = 0;
        const long long value =
            PyLong_AsLongLongAndOverflow(object.ptr(), &overflow);
        if (overflow != 0 || PyErr_Occurred()) {
            PyErr_Clear();
            throw py::value_error("MH1 bundle integers must fit the 64-bit range");
        }
        if (value >= 0)
            return nlohmann::json(static_cast<unsigned long long>(value));
        return nlohmann::json(value);
    }
    if (py::isinstance<py::float_>(object))
        return nlohmann::json(object.cast<double>());
    if (py::isinstance<py::str>(object))
        return nlohmann::json(object.cast<std::string>());
    if (py::isinstance<py::list>(object) || py::isinstance<py::tuple>(object)) {
        nlohmann::json result = nlohmann::json::array();
        for (const auto& item : object)
            result.push_back(mh1_py_to_json(item));
        return result;
    }
    if (py::isinstance<py::dict>(object)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : object.cast<py::dict>()) {
            if (!py::isinstance<py::str>(item.first))
                throw py::type_error("MH1 bundle keys must be strings");
            result[item.first.cast<std::string>()] =
                mh1_py_to_json(item.second);
        }
        return result;
    }
    throw py::type_error(
        std::string("MH1 bundle values must be JSON scalars, sequences, or "
                    "mappings, not ")
        + std::string(py::str(py::type::of(object).attr("__name__"))));
}

} // namespace

// ---------------------------------------------------------------------------
// MH1 walk composition bindings (one body per direction, specialized on the
// pipeline's scalar width). The marshalling, the model-static table
// construction, the keepalive contract, and the GIL window are identical for
// FP32 and FP64; only the numpy conversions and the workspace/graph types
// follow `Scalar`. The two dispatchers below route a call to the arm matching
// both the evaluator's precision and the workspace's, and refuse a mismatch by
// name instead of converting between them.
// ---------------------------------------------------------------------------

template <typename Scalar, typename Evaluator>
py::dict execute_mh1_forward_binding(
    Evaluator& self,
    const symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& node_types_object,
    const py::object& num_neigh_object,
    const py::object& neigh_types_object,
    const py::object& sources_object,
    const py::object& radius_object,
    const py::object& harmonics_object,
    const py::object& embedding_model_indices_object,
    const py::object& embedding_instructions_object,
    const py::object& embedding_path_weights_object,
    const py::object& embedding_weights_object,
    const py::object& embedding_output_mask_object,
    const py::list& layer_tables,
    const py::object& prepared_l0_object = py::none(),
    const bool request_factored = false,
    const bool use_bound_factored = false,
    symmetrix::mh1_pipeline::binding::Mh1PipelineStateSnapshot* out_state
        = nullptr)
{
    using namespace symmetrix::mh1_pipeline;
    // One marshalling path: the shared plan builder copies the Python graph,
    // embedding program, and layer tables into a storage owner (and, on a
    // device build, mirrors them and prepares the compact stream). The
    // evaluator then executes that exact plan through the forward cursor, so
    // the full-forward entry and a stepped cursor launch the same modules over
    // the same pointers and publish the same accounting.
    auto plan = symmetrix::mh1_pipeline::binding::
        build_mh1_pipeline_forward_plan<Scalar>(workspace,
            node_types_object, num_neigh_object, neigh_types_object,
            sources_object, radius_object, harmonics_object,
            py::none(), py::none(), py::none(), py::none(), py::none(),
            py::none(), py::none(), py::none(), py::none(),
            embedding_model_indices_object, embedding_instructions_object,
            embedding_path_weights_object, embedding_weights_object,
            embedding_output_mask_object, layer_tables);
    // M4.4 5A/5C: the explicit factored arm binds the Task-1 owner and
    // requests the route. The production lifecycle prebinds the selected
    // owner once in its prepare hook (`use_bound_factored`), so the timed run
    // only requests the already-bound state and never re-converts/re-fences.
    // An absent/invalid prepared set is still a request: the composition then
    // names the legacy fallback and computes normally.
    if (request_factored) {
        if (!use_bound_factored)
            bind_mh1_pipeline_factored_l0(workspace, prepared_l0_object);
        plan.tables[0].factored_requested = true;
    }

    // R4: release the GIL around the native region only. All marshalling is
    // done above; the plan (and the storage it owns) stays alive until the
    // scope exits after the GIL is reacquired (R1).
    symmetrix::mh1_pipeline::Mh1PipelineForwardReport report;
    {
        py::gil_scoped_release release;
        report = self.execute_mh1_pipeline_forward(workspace, plan.graph,
            plan.embedding, plan.tables.data());
    }
    if (out_state != nullptr)
        *out_state = symmetrix::mh1_pipeline::binding::
            capture_mh1_forward_state<Scalar>(
                workspace, plan.graph.num_nodes, report);
    return symmetrix::mh1_pipeline::binding::forward_report_to_dict(report);
}

template <typename Scalar, typename Evaluator>
py::dict execute_mh1_reverse_binding(
    Evaluator& self,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& node_types_object,
    const py::object& num_neigh_object,
    const py::object& neigh_types_object,
    const py::object& sources_object,
    const py::object& radius_object,
    const py::object& xyz_object,
    const py::object& harmonics_object,
    const py::list& layer_tables,
    const py::object& fold_instructions_object,
    const py::object& fold_path_weights_object,
    const double volume, const bool request_factored = false,
    symmetrix::mh1_pipeline::binding::Mh1PipelineStateSnapshot*
        out_state = nullptr)
{
    using namespace symmetrix::mh1_pipeline;
    using ScalarArray =
        py::array_t<Scalar, py::array::c_style|py::array::forcecast>;
    const auto node_types = node_types_object.cast<IntArray>();
    const auto num_neigh = num_neigh_object.cast<IntArray>();
    const auto neigh_types = neigh_types_object.cast<IntArray>();
    const auto sources = sources_object.cast<IntArray>();
    const auto radius = radius_object.cast<DoubleArray>();
    const auto xyz = xyz_object.cast<DoubleArray>();
    const auto harmonics = harmonics_object.cast<ScalarArray>();
    const auto fold_instructions =
        fold_instructions_object.cast<IntArray>();
    const auto fold_path_weights =
        fold_path_weights_object.cast<ScalarArray>();
    const auto nodes = static_cast<std::size_t>(node_types.size());
    const auto edges = static_cast<std::size_t>(sources.size());
    if (num_neigh.size() != static_cast<py::ssize_t>(nodes))
        throw py::value_error("num_neigh must have one entry per node");
    if (neigh_types.size() != static_cast<py::ssize_t>(edges)
        || radius.size() != static_cast<py::ssize_t>(edges))
        throw py::value_error(
            "neigh_types and radius must have one entry per edge");
    if (xyz.size() != static_cast<py::ssize_t>(3 * edges))
        throw py::value_error("xyz must hold three components per edge");
    if (harmonics.ndim() != 2
        || harmonics.shape(0) != static_cast<py::ssize_t>(edges))
        throw py::value_error(
            "harmonics must be an (edges, extent) array");
    if (fold_instructions.ndim() != 2
        || fold_instructions.shape(1)
            != static_cast<py::ssize_t>(
                symmetrix::mh1_pipeline::mh1_pipeline_fold_instruction_columns))
        throw py::value_error(
            "the fold instructions must be an (n, 13) array");
    if (fold_path_weights.size() != fold_instructions.shape(0))
        throw py::value_error(
            "the fold path weights must match the instruction count");
    if (layer_tables.size()
        != static_cast<py::ssize_t>(mh1_pipeline_layer_count))
        throw py::value_error("layer tables must name exactly two layers");

    Mh1PipelineReverseGraphT<Scalar> graph;
    graph.num_nodes = nodes;
    graph.num_edges = edges;
    graph.node_types = node_types.data();
    graph.num_neigh = num_neigh.data();
    graph.neigh_types = neigh_types.data();
    graph.sources = sources.data();
    graph.radius = radius.data();
    graph.xyz = xyz.data();
    graph.harmonics = harmonics.data();
    graph.harmonics_extent = static_cast<std::size_t>(harmonics.shape(1));
    // M4.4 5B: a factored request consumes the workspace's recorded forward
    // route (bound by the preceding forward call) and never re-binds or
    // re-decides the tables.
    graph.factored_requested = request_factored;

    std::array<Mh1PipelineReverseLayerTablesT<Scalar>,
        mh1_pipeline_layer_count>
        tables{};
    std::vector<py::object> keepalive;
    keepalive.reserve(4 * mh1_pipeline_layer_count);
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const py::dict declared = layer_tables[layer].cast<py::dict>();
        const auto coefficients =
            mh1_layer_field(declared, "coefficients").cast<ScalarArray>();
        const auto global_types =
            mh1_layer_field(declared, "global_types").cast<IntArray>();
        const auto mask =
            mh1_layer_field(declared, "output_mask").cast<ScalarArray>();
        auto& entry = tables[layer];
        entry.stage.spline.coefficients = coefficients.data();
        entry.stage.spline.edge_types =
            mh1_layer_field(declared, "edge_types").cast<std::uint32_t>();
        entry.stage.spline.intervals =
            mh1_layer_field(declared, "intervals").cast<std::uint32_t>();
        entry.stage.spline.functions =
            mh1_layer_field(declared, "functions").cast<std::uint32_t>();
        entry.stage.spline.h = mh1_layer_field(declared, "h").cast<double>();
        entry.stage.spline.x0 =
            mh1_layer_field(declared, "x0").cast<double>();
        entry.stage.global_types = global_types.data();
        entry.stage.global_type_count =
            static_cast<std::size_t>(global_types.size());
        entry.stage.output_mask = mask.data();
        entry.stage.output_mask_dimension =
            static_cast<std::size_t>(mask.size());
        // The device reverse's prepared panel arena (the transposed reverse
        // weight pack). Optional: the host monolithic bodies read the
        // linear_parameters pack instead, and a caller that omits it keeps
        // the legacy host behavior unchanged.
        if (declared.contains("prepared_reverse_weights")) {
            const auto panels =
                declared["prepared_reverse_weights"].cast<ScalarArray>();
            entry.prepared_reverse_weights = panels.data();
            entry.prepared_reverse_weights_count =
                static_cast<std::size_t>(panels.size());
            keepalive.emplace_back(panels);
        }
        entry.extents.message_edge_harmonics =
            mh1_layer_field(declared, "message_edge_harmonics")
                .cast<std::size_t>();
        entry.extents.message_output =
            mh1_layer_field(declared, "message_output").cast<std::size_t>();
        entry.extents.radial_source_width =
            mh1_layer_field(declared, "radial_source_width")
                .cast<std::size_t>();
        keepalive.emplace_back(coefficients);
        keepalive.emplace_back(global_types);
        keepalive.emplace_back(mask);
    }

    // The fold's input/output widths are the layer-1 stage widths the
    // workspace already declares (single source).
    Mh1PipelineReverseLinearT<Scalar> fold;
    fold.input_dimension = workspace.widths.layers[1].layer_input;
    fold.output_dimension = workspace.widths.layers[1].up;
    fold.num_paths = static_cast<std::size_t>(fold_instructions.shape(0));
    fold.instructions = fold_instructions.data();
    fold.path_weights = fold_path_weights.data();

    // Device builds launch stage kernels against execution-space pointers, so
    // this qualification binding uploads its own mirrors exactly like the
    // forward binding. The reverse's host fields stay the schedule builder's
    // views; production never takes this path.
    struct ReverseDeviceMirrors {
        std::vector<Kokkos::View<std::int32_t*>> i32;
        std::vector<Kokkos::View<Scalar*>> scalar;
        std::vector<Kokkos::View<double*>> f64;
        Mh1PipelineReverseGraphDeviceT<Scalar> graph{};
        Mh1PipelineReverseLinearDeviceT<Scalar> fold{};
        Mh1PipelineForwardTableDeviceT<Scalar>
            tables[mh1_pipeline_layer_count]{};
        Mh1PipelineForwardSplineDeviceT<Scalar>
            splines[mh1_pipeline_layer_count]{};
    } mirrors;
    const auto mirror_i32 = [&mirrors](
                                const IntArray& values) -> const std::int32_t* {
        if (values.size() == 0)
            return nullptr;
        Kokkos::View<std::int32_t*> device(
            "mh1 reverse int mirror", values.size());
        Kokkos::View<const std::int32_t*, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>
            host(values.data(), values.size());
        Kokkos::deep_copy(device, host);
        mirrors.i32.push_back(device);
        return device.data();
    };
    const auto mirror_scalar = [&mirrors](
                                   const ScalarArray& values) -> const Scalar* {
        if (values.size() == 0)
            return nullptr;
        Kokkos::View<Scalar*> device(
            "mh1 reverse scalar mirror", values.size());
        Kokkos::View<const Scalar*, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>
            host(values.data(), values.size());
        Kokkos::deep_copy(device, host);
        mirrors.scalar.push_back(device);
        return device.data();
    };
    const auto mirror_double = [&mirrors](
                                   const DoubleArray& values) -> const double* {
        if (values.size() == 0)
            return nullptr;
        Kokkos::View<double*> device(
            "mh1 reverse double mirror", values.size());
        Kokkos::View<const double*, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>
            host(values.data(), values.size());
        Kokkos::deep_copy(device, host);
        mirrors.f64.push_back(device);
        return device.data();
    };
    (void)mirrors;
    (void)mirror_i32;
    (void)mirror_scalar;
    (void)mirror_double;

    if constexpr (!std::is_same_v<typename Kokkos::DefaultExecutionSpace::
                                      memory_space,
                  Kokkos::HostSpace>) {
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
            const py::dict declared = layer_tables[layer].cast<py::dict>();
            const auto coefficients =
                mh1_layer_field(declared, "coefficients").cast<ScalarArray>();
            const auto global_types =
                mh1_layer_field(declared, "global_types").cast<IntArray>();
            const auto mask =
                mh1_layer_field(declared, "output_mask").cast<ScalarArray>();
            auto& device = mirrors.tables[layer];
            device.spline_coefficients = mirror_scalar(coefficients);
            device.global_types = mirror_i32(global_types);
            device.output_mask = mirror_scalar(mask);
            mirrors.splines[layer].coefficients = device.spline_coefficients;
            if (declared.contains("prepared_reverse_weights")) {
                const auto panels =
                    declared["prepared_reverse_weights"].cast<ScalarArray>();
                tables[layer].prepared_reverse_weights = mirror_scalar(panels);
            }
            tables[layer].stage.device = &device;
            tables[layer].stage.device_spline = &mirrors.splines[layer];
        }
        mirrors.graph.node_types = mirror_i32(node_types);
        mirrors.graph.neigh_types = mirror_i32(neigh_types);
        mirrors.graph.num_neigh = mirror_i32(num_neigh);
        mirrors.graph.sources = mirror_i32(sources);
        mirrors.graph.radius = mirror_double(radius);
        mirrors.graph.xyz = mirror_double(xyz);
        mirrors.graph.harmonics = mirror_scalar(harmonics);
        graph.device = &mirrors.graph;
        if (fold.num_paths > 0) {
            mirrors.fold.instructions = mirror_i32(fold_instructions);
            mirrors.fold.path_weights = mirror_scalar(fold_path_weights);
            fold.device = &mirrors.fold;
        }
        // The reverse consumes the compact stream; the qualification call
        // produces it on the launch side from the same graph and geometry the
        // host path describes (including the displacement rows the radial
        // edge arm and the virial need).
        Mh1PipelineCompactTopologyT<Scalar> topology;
        topology.num_nodes = nodes;
        topology.capacity = edges;
        topology.node_types = mirrors.graph.node_types;
        topology.num_neigh = mirrors.graph.num_neigh;
        topology.sources = edges > 0 ? mirrors.graph.sources : nullptr;
        topology.neigh_types = edges > 0 ? mirrors.graph.neigh_types : nullptr;
        topology.global_types = tables[0].stage.device->global_types;
        topology.global_type_count = tables[0].stage.global_type_count;
        topology.cutoff = workspace.read_only_tables.cutoff;
        Mh1PipelineCompactGeometryT<Scalar> geometry;
        geometry.mode = Mh1PipelineCompactMode::explicit_geometry;
        geometry.radius = edges > 0 ? mirrors.graph.radius : nullptr;
        geometry.xyz = edges > 0 ? mirrors.graph.xyz : nullptr;
        geometry.harmonics = mirrors.graph.harmonics;
        compact_mh1_pipeline_graph(
            workspace.compact, topology, geometry, true);
        graph.compact_prepared = true;
    }

    symmetrix::mh1_pipeline::Mh1PipelineReverseReport report;
    {
        py::gil_scoped_release release;
        report = self.execute_mh1_pipeline_reverse(
            workspace, graph, tables.data(), fold, volume);
    }
    if (out_state != nullptr)
        *out_state = symmetrix::mh1_pipeline::binding::
            capture_mh1_reverse_state<Scalar>(workspace, nodes);
    return symmetrix::mh1_pipeline::binding::reverse_report_to_dict(report);
}

template <typename Scalar, typename Evaluator>
py::tuple execute_mh1_reverse_with_state_binding(
    Evaluator& self,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Scalar>& workspace,
    const py::object& node_types, const py::object& num_neigh,
    const py::object& neigh_types, const py::object& sources,
    const py::object& radius, const py::object& xyz,
    const py::object& harmonics, const py::list& layer_tables,
    const py::object& fold_instructions, const py::object& fold_path_weights,
    const double volume, const bool request_factored)
{
    symmetrix::mh1_pipeline::binding::Mh1PipelineStateSnapshot state;
    auto report = execute_mh1_reverse_binding<Scalar>(self, workspace,
        node_types, num_neigh, neigh_types, sources, radius, xyz, harmonics,
        layer_tables, fold_instructions, fold_path_weights, volume,
        request_factored, &state);
    return py::make_tuple(report, state);
}


template<typename Scalar>
void mh1_l0_project_pre_gate_binding(
    py::array_t<Scalar, py::array::c_style> phi0,
    py::array_t<Scalar, py::array::c_style> q,
    py::array_t<Scalar, py::array::c_style> pre_gate,
    int num_nodes, int rows_per_node, int k0, int width)
{
    if (phi0.ndim() != 1 || pre_gate.ndim() != 1 || q.ndim() != 2)
        throw py::value_error("factored h0 projection requires flat slabs and a Q matrix");
    const auto rows = static_cast<std::int64_t>(num_nodes) * rows_per_node;
    if (num_nodes < 0 || rows_per_node <= 0 || k0 <= 0 || width <= 0
        || q.shape(0) != k0 || q.shape(1) != width || rows < 0
        || phi0.size() != rows * k0 || pre_gate.size() != rows * width)
        throw py::value_error("factored h0 projection slab extents do not match Q");
    mh1_l0_project_pre_gate<Scalar>(
        phi0.data(), q.data(), pre_gate.mutable_data(), num_nodes, rows_per_node,
        k0, width);
}


template<typename Evaluator>
py::class_<Evaluator> bind_mace_nonlinear_kokkos_evaluator(
    py::module_& module,const char* name)
{
    py::class_<Evaluator> evaluator(module,name);
    evaluator
        .def(py::init<const std::string&, const std::string&>(),
            py::arg("filename"), py::arg("head") = "")
        .def_readonly("r_cut",&Evaluator::r_cut)
        .def_readonly("has_field_coupling",&Evaluator::has_field_coupling)
        .def_readonly("selected_head",&Evaluator::selected_head)
        .def_readonly("available_heads",&Evaluator::available_heads)
        .def_property_readonly("is_mh1_family",&Evaluator::is_mh1_family)
        .def_property_readonly("mh1_node_channels",&Evaluator::mh1_node_channels)
        .def_property_readonly("mh1_layer_count",&Evaluator::mh1_layer_count)
        .def(
            "mh1_layer_descriptor",
            [](const Evaluator& self, const std::size_t index) {
                return mh1_layer_descriptor_dict(
                    self.mh1_layer_descriptor(index));
            },
            py::arg("index"))
        .def(
            "mh1_layer_retained_feature_layout",
            [](const Evaluator& self, const std::size_t index) {
                const auto& layout=
                    self.mh1_layer_retained_feature_layout(index);
                py::dict result;
                result["width"] = layout.width;
                result["channels"] = layout.channels;
                result["scalar_offset"] = layout.scalar_offset;
                result["scalar_multiplicity"] = layout.scalar_multiplicity;
                result["vector_offset"] = layout.vector_offset;
                result["vector_multiplicity"] = layout.vector_multiplicity;
                result["vector_components"] = layout.vector_components;
                result["retained_from_native_components"] =
                    layout.retained_from_native_components;
                result["retained_from_native_signs"] =
                    layout.retained_from_native_signs;
                result["portable_storage"] = "mul_ir";
                result["generated_storage"] = "ir_mul";
                return result;
            },
            py::arg("index"))
        .def_property_readonly(
            "mh1_first_layer_edge_channels",
            &Evaluator::mh1_first_layer_edge_channels)
        .def_property_readonly("mh1_radial_size",&Evaluator::mh1_radial_size)
        .def_property_readonly("mh1_l_max",&Evaluator::mh1_l_max)
        .def_property_readonly(
            "mh1_family_rejection_reason",
            &Evaluator::mh1_family_rejection_reason)
        .def_property_readonly(
            "mh1_uses_compiled_products",
            &Evaluator::mh1_uses_compiled_products)
        .def_property_readonly(
            "mh1_uses_pair_conditioning",
            &Evaluator::mh1_uses_pair_conditioning)
        .def_property_readonly(
            "mh1_uses_external_uvu_tensors",
            &Evaluator::mh1_uses_external_uvu_tensors)
        .def_property_readonly(
            "mh1_fast_path_rejection_reason",
            &Evaluator::mh1_fast_path_rejection_reason)
        .def_property_readonly(
            "mh1_portable_diagnostics",
            [] (const Evaluator& self) {
                py::dict result;
                result["portable_executor"] = self.mh1_edge_executor();
                py::list layers;
                for(std::size_t index=0;index<self.mh1_layer_count();++index) {
                    const auto& descriptor=self.mh1_layer_descriptor(index);
                    py::dict layer;
                    layer["interaction_index"] = descriptor.interaction_index;
                    layer["uvu_channels"] = descriptor.uvu_channels;
                    layer["architecture_admitted"] = self.is_mh1_family();
                    layer["tensor_product_ready"] =
                        self.mh1_layer_tensor_product_ready(index);
                    layer["compiled_product_ready"] =
                        self.mh1_layer_compiled_product_ready(index);
                    layer["pair_conditioning_ready"] =
                        self.mh1_layer_pair_conditioning_ready(index);
                    layer["portable_ready"] =
                        self.mh1_layer_portable_ready(index);
                    layer["reason"] = self.mh1_layer_capability_reason(index);
                    layers.append(std::move(layer));
                }
                result["layers"] = std::move(layers);
                return result;
            })
        .def_property_readonly("scalar_size_bytes",[](const Evaluator&) {
            return sizeof(typename Evaluator::precision_type);
        })
        .def_property_readonly("uses_mh1_fast_path",&Evaluator::uses_mh1_fast_path)
        .def_property_readonly(
            "mh1_portable_final_layer_ready",
            &Evaluator::mh1_portable_final_layer_ready)
        .def_property_readonly(
            "mh1_portable_final_layer_enabled",
            &Evaluator::mh1_portable_final_layer_enabled)
        .def_property_readonly(
            "mh1_portable_final_layer_kind",
            &Evaluator::mh1_portable_final_layer_kind)
        .def_property_readonly(
            "mh1_portable_final_layer_evaluation_count",
            &Evaluator::mh1_portable_final_layer_evaluation_count)
        .def("_set_mh1_portable_final_layer",
            &Evaluator::set_mh1_portable_final_layer,
            py::arg("enabled"))
        .def_property_readonly("supports_streamed_edges",&Evaluator::supports_streamed_edges)
        .def_property_readonly("supports_factorized",&Evaluator::supports_factorized)
        .def_property_readonly(
            "has_execution_mh1_contract",&Evaluator::has_execution_mh1_contract)
        .def_property_readonly(
            "execution_mh1_generation_fingerprint",
            &Evaluator::execution_mh1_generation_fingerprint)
        .def_property_readonly(
            "execution_mh1_semantic_fingerprint",
            &Evaluator::execution_mh1_semantic_fingerprint)
        .def_property_readonly(
            "execution_mh1_structure_fingerprint",
            &Evaluator::execution_mh1_structure_fingerprint)
        .def(
            "_set_execution_mh1_contract_identity",
            &Evaluator::set_execution_mh1_contract_identity)
        .def(
            "_set_execution_mh1_v4_contract_identity",
            &Evaluator::set_execution_mh1_v4_contract_identity)
        .def("_load_jit_mh1_host_plugin",
            &Evaluator::load_jit_mh1_host_plugin)
        .def("_load_jit_mh1_host_plugin_v4",
            &Evaluator::load_jit_mh1_host_plugin_v4)
        .def("_load_jit_mh1_host_plugin_v5",
            &Evaluator::load_jit_mh1_host_plugin_v5)
        .def("_load_jit_mh1_host_plugin_v6",
            &Evaluator::load_jit_mh1_host_plugin_v6)
        .def("_load_jit_mh1_host_plugin_v7",
            &Evaluator::load_jit_mh1_host_plugin_v7)
        .def("_load_metal_tensor_products",
            &Evaluator::load_metal_tensor_products)
        .def("_metal_tensor_products_ready",
            &Evaluator::metal_tensor_products_ready)
        .def("_metal_tensor_product_statistics",
            &Evaluator::metal_tensor_product_statistics)
        .def_property_readonly(
            "jit_mh1_host_plugin_ready",
            &Evaluator::jit_mh1_host_plugin_ready)
        .def_property_readonly(
            "jit_mh1_host_plugin_v4_ready",
            &Evaluator::jit_mh1_host_plugin_v4_ready)
        .def_property_readonly(
            "jit_mh1_host_plugin_v5_ready",
            &Evaluator::jit_mh1_host_plugin_v5_ready)
        .def_property_readonly(
            "jit_mh1_host_plugin_v6_ready",
            &Evaluator::jit_mh1_host_plugin_v6_ready)
        .def_property_readonly(
            "jit_mh1_host_plugin_v7_ready",
            &Evaluator::jit_mh1_host_plugin_v7_ready)
        .def_property_readonly(
            "jit_mh1_host_plugin_path",
            &Evaluator::jit_mh1_host_plugin_path)
        .def_property_readonly(
            "jit_mh1_host_plugin_artifact_id",
            &Evaluator::jit_mh1_host_plugin_artifact_id)
        .def_property_readonly(
            "execution_mh1_retained_interaction_output_dimensions",
            &Evaluator::execution_mh1_retained_interaction_output_dimensions)
        .def_property_readonly(
            "execution_mh1_retained_interaction_output_bytes",
            &Evaluator::execution_mh1_retained_interaction_output_bytes)
        .def_property_readonly(
            "execution_mh1_retained_pre_gate_bytes",
            &Evaluator::execution_mh1_retained_pre_gate_bytes)
        .def_property_readonly(
            "execution_mh1_product_tile_scratch_bytes",
            &Evaluator::execution_mh1_product_tile_scratch_bytes)
        .def_property_readonly(
            "execution_mh1_layer_up_adjoint_storage_bytes",
            &Evaluator::execution_mh1_layer_up_adjoint_storage_bytes)
        .def_property_readonly(
            "execution_mh1_up_adjoint_scratch_bytes",
            &Evaluator::execution_mh1_up_adjoint_scratch_bytes)
        .def_property_readonly(
            "execution_mh1_up_adjoint_scratch_reuse_count",
            &Evaluator::execution_mh1_up_adjoint_scratch_reuse_count)
        .def_property_readonly(
            "execution_mh1_walk_topology_reuse_count",
            &Evaluator::execution_mh1_walk_topology_reuse_count)
        .def("_load_jit_mh1_cuda_plugin",
            &Evaluator::load_jit_mh1_cuda_plugin)
        .def("_load_jit_mh1_cuda_plugin_v4",
            &Evaluator::load_jit_mh1_cuda_plugin_v4,
            py::arg("path"),py::arg("launch_plan_json")="")
        .def("_load_jit_mh1_cuda_plugin_v5",
            &Evaluator::load_jit_mh1_cuda_plugin_v5,
            py::arg("path"),py::arg("launch_plan_json"))
        .def_property_readonly(
            "jit_mh1_cuda_plugin_ready",
            &Evaluator::jit_mh1_cuda_plugin_ready)
        .def_property_readonly(
            "jit_mh1_cuda_plugin_v4_ready",
            &Evaluator::jit_mh1_cuda_plugin_v4_ready)
        .def_property_readonly(
            "jit_mh1_cuda_plugin_v5_ready",
            &Evaluator::jit_mh1_cuda_plugin_v5_ready)
        .def_property_readonly(
            "jit_mh1_cuda_plugin_path",
            &Evaluator::jit_mh1_cuda_plugin_path)
        .def_property_readonly(
            "jit_mh1_cuda_plugin_artifact_id",
            &Evaluator::jit_mh1_cuda_plugin_artifact_id)
        .def(
            "_load_execution_mh1_product_module",
            &Evaluator::load_execution_mh1_product_module,
            py::arg("layer"),py::arg("kind"),py::arg("path"),
            py::arg("metadata_json"),py::arg("schedule"),
            py::arg("persistent_blocks"),py::arg("backend"))
        .def(
            "_execution_mh1_product_module_ready",
            &Evaluator::execution_mh1_product_module_ready)
        .def_property_readonly(
            "execution_mh1_product_modules_ready",
            &Evaluator::execution_mh1_product_modules_ready)
        .def(
            "_clear_execution_mh1_product_modules",
            &Evaluator::clear_execution_mh1_product_modules)
        .def(
            "_execution_mh1_product_module_artifact_id",
            &Evaluator::execution_mh1_product_module_artifact_id)
        .def(
            "_execution_mh1_product_module_forward_launch_count",
            &Evaluator::execution_mh1_product_module_forward_launch_count)
        .def(
            "_execution_mh1_product_module_reverse_launch_count",
            &Evaluator::execution_mh1_product_module_reverse_launch_count)
        .def(
            "_test_execution_mh1_product_module_launch_validation",
            &Evaluator::test_execution_mh1_product_module_launch_validation,
            py::arg("layer"),py::arg("reverse"),py::arg("num_nodes"),
            py::arg("alias_input")=true)
        .def_property_readonly(
            "execution_mh1_product_module_diagnostics",
            &Evaluator::execution_mh1_product_module_diagnostics)
        .def_property_readonly(
            "device_cuda_environment",
            [] (const Evaluator& self) {
                py::dict result;
                result["available"] = self.device_cuda_available();
                if (!self.device_cuda_available())
                    return result;
                const int compute_capability =
                    self.execution_cuda_compute_capability();
                result["backend"] = "cuda";
                result["device_name"] = self.execution_cuda_device_name();
                result["device_ordinal"] = self.execution_cuda_device_ordinal();
                result["compute_capability"] =
                    std::to_string(compute_capability/10)+"."
                    +std::to_string(compute_capability%10);
                result["compute_capability_code"] = compute_capability;
                result["multiprocessor_count"] =
                    self.execution_cuda_multiprocessor_count();
                result["warp_width"] = self.execution_cuda_warp_width();
                result["runtime_version"] = self.execution_cuda_runtime_version();
                result["driver_version"] = self.execution_cuda_driver_version();
                return result;
            })
        .def_property_readonly(
            "execution_device_execution_environment",
            [] (const Evaluator&) { return execution_device_environment_dict(); })
        .def_property_readonly(
            "execution_mh1_execution_backend",
            &Evaluator::execution_mh1_execution_backend)
        .def_property_readonly("streamed_edges_mode",&Evaluator::streamed_edges_mode)
        .def("set_retain_layer_features",&Evaluator::set_retain_layer_features,
            py::arg("retain"),
            "Retain the per-layer node features of the next forward passes: the "
            "product outputs the model's own per-layer readouts consume.  The "
            "feature mixer and the spin-source heads of the polar family read "
            "exactly these, so the retention is what gives the chain's input a "
            "producer on the evaluator's surface.  Retaining copies each "
            "layer's output, so it is opt-in.")
        .def_property_readonly("retains_layer_features",
            &Evaluator::retains_layer_features)
        .def("layer_features",
            [] (const Evaluator& self) {
                py::list result;
                for (const auto& layer : self.layer_features()) {
                    const auto mirror=Kokkos::create_mirror_view_and_copy(
                        Kokkos::HostSpace(),layer);
                    py::array_t<double> array(std::vector<py::ssize_t>{
                        static_cast<py::ssize_t>(mirror.extent(0)),
                        static_cast<py::ssize_t>(mirror.extent(1))});
                    double* data=array.mutable_data();
                    for(std::size_t row=0;row<mirror.extent(0);++row)
                        for(std::size_t column=0;column<mirror.extent(1);++column)
                            data[row*mirror.extent(1)+column]=
                                static_cast<double>(mirror(row,column));
                    result.append(std::move(array));
                }
                return result;
            },
            "The retained per-layer node features, in layer order ([nodes, "
            "hidden width] each); empty when the retention is off or no "
            "forward pass has run since it was enabled.")
        .def("set_layer_product_seed",
            [] (Evaluator& self,py::list seeds) {
                using Precision=typename Evaluator::precision_type;
                using SeedView=Kokkos::View<
                    const Precision**,Kokkos::LayoutRight>;
                std::vector<SeedView> views;
                views.reserve(seeds.size());
                // The arrays are copied into the evaluator's own storage, so
                // the caller's buffers do not have to outlive the call.
                for (const auto& item : seeds) {
                    const auto array=py::array_t<double,py::array::c_style
                        |py::array::forcecast>::ensure(item);
                    if (!array || array.ndim() != 2)
                        throw py::value_error(
                            "MH-1 layer-product seeds must be [nodes, width] "
                            "float64 arrays.");
                    const py::ssize_t rows=array.shape(0);
                    const py::ssize_t columns=array.shape(1);
                    Kokkos::View<Precision**,Kokkos::LayoutRight> storage(
                        "MH-1 layer product seed",rows,columns);
                    auto mirror=Kokkos::create_mirror_view(storage);
                    for(py::ssize_t row=0;row<rows;++row)
                        for(py::ssize_t column=0;column<columns;++column)
                            mirror(row,column)=static_cast<Precision>(
                                array.at(row,column));
                    Kokkos::deep_copy(storage,mirror);
                    views.emplace_back(storage);
                }
                self.set_layer_product_seed(views);
            },
            py::arg("seeds"),
            "Adopt one product seed per interaction layer, in layer order: the "
            "consumer's derivative of that layer's *retained* node features "
            "(the reverse tap of ``set_retain_layer_features``).  The reverse "
            "adds each seed, converted back to the product basis, into the "
            "layer's product adjoint where the model's own per-layer readouts "
            "enter, so a consumer that reads the retained features takes its "
            "share of the backbone's own gradient and of every cross term "
            "through them.  An empty list clears.")
        .def("clear_layer_product_seed",&Evaluator::clear_layer_product_seed,
            "Drop the adopted per-layer product seeds (the next reverse is "
            "unseeded).")
        .def_property_readonly("has_layer_product_seed",
            &Evaluator::has_layer_product_seed)
        .def("layer_feature_components",&Evaluator::layer_feature_components,
            py::arg("width"),
            "The number of spherical-harmonic components per node channel of a "
            "layer whose node-feature width is ``width``, or an error naming the "
            "basis this build cannot convert (only l<=1 node features have a "
            "model-convention conversion).  The retention and the reverse tap "
            "share the rule, so a family that has to refuse such a basis before "
            "its first forward asks here.")
        .def("set_streamed_edges",&Evaluator::set_streamed_edges)
        .def_property_readonly("mh1_edge_executor",&Evaluator::mh1_edge_executor)
        .def("set_mh1_edge_executor",&Evaluator::set_mh1_edge_executor)
        .def_property_readonly(
            "mh1_pair_spline_ready",&Evaluator::mh1_pair_spline_ready)
        .def_property_readonly(
            "mh1_pair_spline_nodes",&Evaluator::mh1_pair_spline_nodes)
        .def_property_readonly(
            "mh1_pair_spline_type_count",&Evaluator::mh1_pair_spline_type_count)
        .def(
            "mh1_pair_spline_fixture_tables",
            [](const Evaluator& self) {
                return mh1_json_to_py(self.mh1_pair_spline_fixture_tables());
            },
            "Fixture-surface read of the fitted pair-spline tables (M2 Task 4 "
            "qualification): per-layer coefficients, extents, and the compact "
            "type vocabulary the whole-module spline_r path evaluates.")
        .def(
            "mh1_pipeline_fixture_intermediates",
            [](const Evaluator& self) {
                return mh1_json_to_py(
                    self.mh1_pipeline_fixture_intermediates());
            },
            "Fixture-surface read of the retained forward intermediates of "
            "the last evaluation (M3 Task 5 qualification): per-edge "
            "harmonics/radial/cutoff glue and per-layer chaining state, "
            "read-only, for staged stage-boundary verification.")
        .def(
            "_mh1_node_parameter_packs",
            [](Evaluator& self) {
                return mh1_json_to_py(
                    self.mh1_pipeline_node_parameter_packs());
            },
            "Qualification seam (M5 Task 3 R2): the packed node-program "
            "parameter arenas the native execution path launches with, per "
            "layer, plus the layer-0 node_embedding prefix length. Prepares "
            "the model-static packs on demand; values only.")
        .def(
            "radial_table_cache_report",
            [](const Evaluator& self) {
                return mh1_json_to_py(self.radial_table_cache_report());
            },
            "Report model-local radial pair and assembled table cache activity.")
        .def(
            "set_radial_table_cache_limits",
            &Evaluator::set_radial_table_cache_limits,
            py::arg("max_pair_bytes")=256*1024*1024,
            py::arg("max_pair_entries")=1024,
            py::arg("max_set_bytes")=128*1024*1024,
            py::arg("max_set_entries")=4)
        .def(
            "mh1_pair_spline_tables",
            [](const Evaluator& self, bool as_arrays) {
                if (!as_arrays)
                    return mh1_json_to_py(self.mh1_pair_spline_tables());
                using Precision = typename Evaluator::precision_type;
                std::vector<py::array_t<Precision>> arrays;
                auto metadata = self.mh1_pair_spline_tables(
                    [&](std::size_t layer, std::size_t count) {
                        arrays.resize(layer+1);
                        arrays[layer] = py::array_t<Precision>(count);
                        return arrays[layer].mutable_data();
                    });
                py::object result = mh1_json_to_py(metadata);
                auto layers = result["layers"].cast<py::list>();
                for (std::size_t i=0; i<arrays.size(); ++i)
                    if (arrays[i].size())
                        layers[i]["coefficients"] = arrays[i];
                return result;
            },
            py::arg("as_arrays") = false,
            "Production projection of the fitted pair-spline tables (M3 "
            "Task 6): per-layer coefficients, extents, and the compact type "
            "vocabulary the bundle-path walk's r artifact consumes.")
        .def(
            "_prepare_mh1_pair_splines",
            [](Evaluator& self, IntArray node_types, IntArray neigh_types,
                    const Mh1L0Source* source) {
                self.prepare_mh1_pair_spline_for_graph(
                    create_kokkos_view("MH-1 spline node types", node_types),
                    create_kokkos_view("MH-1 spline neigh types", neigh_types), source);
            },
            py::arg("node_types"),
            py::arg("neigh_types"),
            py::arg("source") = nullptr,
            "Prepare the lazy MH-1 pair-spline tables for the graph's "
            "species (the whole-module fast path's own preparation, exposed "
            "for the bundle-path walk).")
        .def(
            "_compute_mh1_pipeline_harmonics",
            [](Evaluator& self, DoubleArray xyz) {
                const auto to_python = [](const auto& values) {
                    const py::ssize_t edges =
                        static_cast<py::ssize_t>(values.extent(0));
                    const py::ssize_t num_lm =
                        static_cast<py::ssize_t>(values.extent(1));
                    py::array_t<float> harmonics({edges, num_lm});
                    auto flat = harmonics.mutable_data();
                    for (py::ssize_t edge = 0; edge < edges; ++edge)
                        for (py::ssize_t lm = 0; lm < num_lm; ++lm)
                            flat[edge * num_lm + lm] = values(edge, lm);
                    return harmonics;
                };
                const auto host = self.compute_mh1_pipeline_harmonics(
                    create_kokkos_view("MH-1 pipeline harmonics xyz", xyz));
                if (host.extent(0) != 0 || xyz.size() == 0)
                    return to_python(host);
                const auto device_host = self.mh1_pipeline_harmonics_host_mirror();
                return to_python(device_host);
            },
            py::arg("xyz"),
            "Production glue for the MH1 bundle walk (M3 Task 6, Ruling 45): "
            "compute the per-edge spherical harmonics with the evaluator's "
            "own compute_Y/SpheriCart path and return the normalized Y as an "
            "(edges, num_lm) host array. CUDA copies its computed staged edge "
            "table for cursor construction instead of returning an empty mirror.")
        .def(
            "_load_mh1_pipeline_bundle",
            [](Evaluator& self, const py::object& bundle,
               const py::object& packet_extents,
               const py::object& model_topology) {
                self.load_mh1_pipeline_bundle(
                    mh1_py_to_json(bundle),
                    mh1_py_to_json(packet_extents),
                    mh1_py_to_json(model_topology));
            },
            py::arg("bundle"), py::arg("packet_extents"),
            py::arg("model_topology"),
            "Load one MH1 stage bundle (M3 Task 1 qualification surface): "
            "three-party admission, one module per artifact slot through the "
            "kind-5 acceptance path, and an all-or-nothing commit.")
        .def(
            "_launch_mh1_stage_for_testing",
            [](const Evaluator& self, const std::string& stage,
               const std::string& symbol, const std::string& primary_args,
               const std::string& secondary_args) {
                self.launch_mh1_pipeline_stage_for_testing(
                    stage, symbol, primary_args, secondary_args);
            },
            py::arg("stage"), py::arg("symbol"), py::arg("primary_args"),
            py::arg("secondary_args") = std::string(),
            "M5 Task-1 qualification seam: launch one loaded bundle stage "
            "through the native OperatorModule::launch_mh1_stage binding with "
            "an already-built ABI launch struct (raw bytes). The parity "
            "harness launches the same struct through ctypes and compares the "
            "output bytes.")
        .def(
            "_launch_mh1_up_interlude_for_testing",
            [](const Evaluator& self, const std::string& stage,
               std::uintptr_t layer_input, std::uintptr_t linear_parameters,
               std::uintptr_t h1_bias, std::uintptr_t node_species,
               std::uintptr_t up, std::int32_t num_nodes) {
                self.launch_mh1_pipeline_up_interlude_for_testing(
                    stage, layer_input, linear_parameters, h1_bias,
                    node_species, up, num_nodes);
            },
            py::arg("stage"), py::arg("layer_input"),
            py::arg("linear_parameters"), py::arg("h1_bias"),
            py::arg("node_species"), py::arg("up"), py::arg("num_nodes"),
            "M5 Task-1 qualification seam: launch a node-program forward "
            "artifact's emitted up interlude through the native binding.")
        .def(
            "_launch_mh1_fold_for_testing",
            [](const Evaluator& self, const std::string& stage,
               std::uintptr_t source_adjoint,
               std::uintptr_t prepared_reverse_weights,
               std::uintptr_t linear_parameters, std::uintptr_t correction,
               std::int64_t num_nodes) {
                self.launch_mh1_pipeline_fold_for_testing(
                    stage, source_adjoint, prepared_reverse_weights,
                    linear_parameters, correction, num_nodes);
            },
            py::arg("stage"), py::arg("source_adjoint"),
            py::arg("prepared_reverse_weights"), py::arg("linear_parameters"),
            py::arg("correction"), py::arg("num_nodes"),
            "Launch the layer-1 fold through the reused h1 linear_up GEMM phases.")
        .def(
            "_mh1_fold_phase_count_for_testing",
            [](const Evaluator& self, const std::string& stage) {
                return self.mh1_pipeline_fold_phase_count_for_testing(stage);
            },
            py::arg("stage"),
            "Number of h1 reverse linear_up GEMM waves resolved for fold.")
        .def(
            "_mh1_walk_forward_report_for_testing",
            [](const Evaluator& self) {
                const auto report = self.mh1_walk_forward_report();
                py::dict result;
                result["order"] = report.order;
                result["superseded"] = report.superseded;
                result["artifact_slots"] = report.artifact_slots;
                result["interlude_slots"] = report.interlude_slots;
                result["radial_block_launches"] =
                    report.radial_block_launches;
                result["node_program_launches"] =
                    report.node_program_launches;
                result["up_interludes"] = report.up_interludes;
                result["up_validation_launches"] =
                    report.up_validation_launches;
                result["linear_parameter_packs"] =
                    report.linear_parameter_packs;
                result["readout_launches"] = report.readout_launches;
                result["stage_timing"] =
                    symmetrix::mh1_pipeline::binding::
                        forward_stage_timing_report(report);
                return result;
            },
            "The last native walk forward composition's actual launch "
            "accounting.")
        .def(
            "_mh1_walk_reverse_report_for_testing",
            [](const Evaluator& self) {
                const auto report = self.mh1_walk_reverse_report();
                py::dict result;
                result["order"] = report.order;
                result["superseded"] = report.superseded;
                result["artifact_slots"] = report.artifact_slots;
                result["proof_launches"] = report.proof_launches;
                result["superseded_skips"] = report.superseded_skips;
                result["node_program_launches"] =
                    report.node_program_launches;
                result["node_program_reverse_threads"] = py::make_tuple(
                    report.node_program_reverse_threads[0],
                    report.node_program_reverse_threads[1]);
                result["message_proof_launches"] =
                    report.message_proof_launches;
                result["radial_launches"] = report.radial_launches;
                result["fold_transposes"] = report.fold_transposes;
                result["radial_spline_coefficients"] =
                    reinterpret_cast<std::uintptr_t>(
                        report.radial_spline_coefficients);
                result["radial_reverse_blocks"] =
                    static_cast<std::uintptr_t>(
                        report.radial_reverse_blocks);
                result["radial_reverse_threads"] =
                    static_cast<std::uintptr_t>(
                        report.radial_reverse_threads);
                result["stage_timing"] =
                    symmetrix::mh1_pipeline::binding::
                        reverse_stage_timing_report(report);
                return result;
            },
            "M7-A fix-round qualification seam: the last reverse "
            "composition's radial record (the spline pointer the launch used "
            "and the dispatched block/thread counts).")
        .def(
            "_mh1_up_bitwise_equal_for_testing",
            [](const Evaluator& self, FloatArray left, FloatArray right) {
                (void)self;
                const auto a = create_kokkos_view(
                    "MH1 up bitwise left", left);
                const auto b = create_kokkos_view(
                    "MH1 up bitwise right", right);
                return symmetrix::mh1_pipeline::mh1_pipeline_up_bitwise_equal(
                    a.data(), b.data(), static_cast<std::size_t>(a.extent(0)));
            },
            py::arg("left"), py::arg("right"),
            "M7-A fix-round qualification seam: the Ruling-40 cross-check's "
            "bitwise comparison in the active execution space.")
        .def(
            "_mh1_first_unmapped_for_testing",
            [](const Evaluator& self, IntArray types, IntArray vocabulary) {
                (void)self;
                const auto values = create_kokkos_view(
                    "MH1 validation types", types);
                const auto words = create_kokkos_view(
                    "MH1 validation vocabulary", vocabulary);
                Kokkos::View<std::uint64_t*> scratch(
                    "MH1 validation scratch", 1);
                const auto packed =
                    symmetrix::mh1_pipeline::mh1_pipeline_first_unmapped(
                        values.data(),
                        static_cast<std::size_t>(values.extent(0)),
                        words.data(),
                        static_cast<std::size_t>(words.extent(0)),
                        scratch.data());
                return py::make_tuple(
                    static_cast<std::uintptr_t>(
                        symmetrix::mh1_pipeline::
                            mh1_pipeline_validation_index(packed)),
                    symmetrix::mh1_pipeline::
                        mh1_pipeline_validation_value(packed));
            },
            py::arg("types"), py::arg("vocabulary"),
            "M7-A fix-round qualification seam: the packed (index, value) "
            "diagnostic of the first type absent from the vocabulary.")
        .def(
            "_execute_mh1_pipeline_forward",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& harmonics,
               const py::object& embedding_model_indices,
               const py::object& embedding_instructions,
               const py::object& embedding_path_weights,
               const py::object& embedding_weights,
               const py::object& embedding_output_mask,
               const py::list& layer_tables) {
                // The evaluator and the workspace must agree on the pipeline
                // scalar. `if constexpr` on the evaluator's own precision
                // means the discarded arm is never instantiated, so an FP32
                // evaluator cannot even compile the double call. A mismatched
                // pair is refused by name instead of converted.
                using Precision = typename Evaluator::precision_type;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a "
                            "float64 MH1 workspace");
                    return execute_mh1_forward_binding<double>(self,
                        handle, *handle.workspace64, node_types, num_neigh,
                        neigh_types, sources, radius, harmonics,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    return execute_mh1_forward_binding<float>(self,
                        handle, *handle.workspace, node_types, num_neigh,
                        neigh_types, sources, radius, harmonics,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables);
                }
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("harmonics"),
            py::arg("embedding_model_indices"),
            py::arg("embedding_instructions"),
            py::arg("embedding_path_weights"), py::arg("embedding_weights"),
            py::arg("embedding_output_mask"), py::arg("layer_tables"),
            "M5 Task-4 forward composition: one native call over the walk's "
            "workspace for the whole forward pass (`e`, per-layer up "
            "interlude / h probe / streamed r block loop / h, readout, and "
            "the energy tail). Python assembles the graph and the model-static "
            "tables; the composition runs the loaded bundle's host artifacts "
            "through the native launch bindings.")
        .def(
            "_execute_mh1_pipeline_forward_factored",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& harmonics,
               const py::object& embedding_model_indices,
               const py::object& embedding_instructions,
               const py::object& embedding_path_weights,
               const py::object& embedding_weights,
               const py::object& embedding_output_mask,
               const py::list& layer_tables,
               const py::object& prepared_l0,
               const bool use_bound) {
                // M4.4 5A explicit arm: identical composition with the
                // factored layer-0 route requested. `prepared_l0` is the
                // native Task-1 preparation dict (or None, which requests the
                // route and lands on the named legacy fallback). `use_bound`
                // consumes the owner the prepare hook already bound instead
                // of re-converting and re-fencing it on every evaluation.
                using Precision = typename Evaluator::precision_type;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a "
                            "float64 MH1 workspace");
                    return execute_mh1_forward_binding<double>(self,
                        handle, *handle.workspace64, node_types, num_neigh,
                        neigh_types, sources, radius, harmonics,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables, prepared_l0,
                        true, use_bound);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    return execute_mh1_forward_binding<float>(self,
                        handle, *handle.workspace, node_types, num_neigh,
                        neigh_types, sources, radius, harmonics,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables, prepared_l0,
                        true, use_bound);
                }
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("harmonics"),
            py::arg("embedding_model_indices"),
            py::arg("embedding_instructions"),
            py::arg("embedding_path_weights"), py::arg("embedding_weights"),
            py::arg("embedding_output_mask"), py::arg("layer_tables"),
            py::arg("prepared_l0") = py::none(),
            py::arg("use_bound") = false,
            "M4.4 5A explicit factored layer-0 forward: the same forward "
            "composition with the prepared Task-1 tables bound and the "
            "factored r0/Phi0/Q/factored-h0 route requested. The route runs "
            "only when the prepared state, the graph's exact model-index "
            "mapping, the contiguous level layout, the host/FP64 build, and "
            "the grow-only Phi0 workspace all support it; otherwise the "
            "report names the legacy fallback and the legacy route computes. "
            "No cache or calculator dispatch is involved.")
        .def(
            "_bind_mh1_pipeline_factored_l0",
            [](Evaluator&,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& prepared_l0) {
                // M4.4 5C: bind the prepared Task-1 owner to an existing
                // workspace without executing a forward composition. The
                // production prepare hook calls this once per selected entry;
                // the timed run then requests `use_bound=True`. The binding
                // fences before replacing a previous owner/device mirror.
                if (handle.is_float64())
                    bind_mh1_pipeline_factored_l0<double>(
                        *handle.workspace64, prepared_l0);
                else
                    bind_mh1_pipeline_factored_l0<float>(
                        *handle.workspace, prepared_l0);
            },
            py::arg("workspace"), py::arg("prepared_l0") = py::none(),
            "Prebind a prepared Task-1 layer-0 table dict to an existing MH1 "
            "workspace: validate and adopt the owner, size the factored "
            "scratch, and fence before replacing any previous owner/device "
            "mirrors. Does not run the forward composition.")
        .def(
            "_mh1_pipeline_forward_cursor",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& harmonics,
               const py::object& candidate_sources,
               const py::object& candidate_num_neigh,
               const py::object& candidate_neigh_types,
               const py::object& positions,
               const py::object& reference_positions,
               const py::object& reference_xyz, const py::object& cell,
               const py::object& inverse_cell, const py::object& pbc,
               const py::object& embedding_model_indices,
               const py::object& embedding_instructions,
               const py::object& embedding_path_weights,
               const py::object& embedding_weights,
               const py::object& embedding_output_mask,
               const py::list& layer_tables,
               const py::object& prepared_l0,
               const bool request_factored,
               const bool use_bound) {
                // One persistent forward cursor over the caller's workspace.
                // Construction marshals the plan once and performs no forward
                // work; `step()`/`run_all()` then execute the same transitions
                // the production full-forward entry runs. The evaluator and
                // the workspace must agree on the pipeline scalar.
                using Precision = typename Evaluator::precision_type;
                namespace binding = symmetrix::mh1_pipeline::binding;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a "
                            "float64 MH1 workspace");
                    return binding::make_mh1_pipeline_forward_cursor<double>(
                        self, handle, *handle.workspace64, node_types,
                        num_neigh, neigh_types, sources, radius, harmonics,
                        candidate_sources, candidate_num_neigh,
                        candidate_neigh_types, positions, reference_positions,
                        reference_xyz, cell, inverse_cell, pbc,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables, prepared_l0,
                        request_factored, use_bound);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    return binding::make_mh1_pipeline_forward_cursor<float>(
                        self, handle, *handle.workspace, node_types,
                        num_neigh, neigh_types, sources, radius, harmonics,
                        candidate_sources, candidate_num_neigh,
                        candidate_neigh_types, positions, reference_positions,
                        reference_xyz, cell, inverse_cell, pbc,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables, prepared_l0,
                        request_factored, use_bound);
                }
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("harmonics"),
            py::arg("candidate_sources") = py::none(),
            py::arg("candidate_num_neigh") = py::none(),
            py::arg("candidate_neigh_types") = py::none(),
            py::arg("positions") = py::none(),
            py::arg("reference_positions") = py::none(),
            py::arg("reference_xyz") = py::none(),
            py::arg("cell") = py::none(),
            py::arg("inverse_cell") = py::none(),
            py::arg("pbc") = py::none(),
            py::arg("embedding_model_indices"),
            py::arg("embedding_instructions"),
            py::arg("embedding_path_weights"), py::arg("embedding_weights"),
            py::arg("embedding_output_mask"), py::arg("layer_tables"),
            py::arg("prepared_l0") = py::none(),
            py::arg("request_factored") = false,
            py::arg("use_bound") = false,
            // The cursor holds pointers into this evaluator's admitted module
            // array; the evaluator must outlive every cursor that resolves
            // them (its generation guard then refuses a replaced bundle).
            py::keep_alive<0, 1>(),
            "Task-2 forward cursor: marshal this graph, embedding program, "
            "and layer tables once into a persistent plan (owning its arrays "
            "and execution-space mirrors) and return a step-addressable "
            "cursor. `step`/`run_all`/`run_until` execute the same native "
            "transitions the full forward composition runs; `state_view` "
            "describes logical state with the Task-1 native descriptors.")
        .def(
            "_mh1_pipeline_configure_reverse",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::binding::Mh1PipelineCursorHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& xyz,
               const py::object& harmonics, const py::list& layer_tables,
               const py::object& fold_instructions,
               const py::object& fold_path_weights, const double volume,
               const bool request_factored) {
                (void)node_types;
                (void)num_neigh;
                (void)neigh_types;
                (void)sources;
                (void)radius;
                (void)harmonics;
                (void)request_factored;
                using Precision = typename Evaluator::precision_type;
                namespace binding = symmetrix::mh1_pipeline::binding;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a float64 "
                            "workspace and cursor");
                    binding::configure_mh1_pipeline_reverse_cursor<double>(self,
                        handle, *handle.workspace.workspace64, xyz, layer_tables,
                        fold_instructions, fold_path_weights, volume);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 workspace "
                            "and cursor");
                    binding::configure_mh1_pipeline_reverse_cursor<float>(self,
                        handle, *handle.workspace.workspace, xyz, layer_tables,
                        fold_instructions, fold_path_weights, volume);
                }
            },
            py::arg("cursor"), py::arg("node_types"), py::arg("num_neigh"),
            py::arg("neigh_types"), py::arg("sources"), py::arg("radius"),
            py::arg("xyz"), py::arg("harmonics"), py::arg("layer_tables"),
            py::arg("fold_instructions"), py::arg("fold_path_weights"),
            py::arg("volume"), py::arg("request_factored") = false,
            "Attach persistent reverse inputs to an existing forward cursor; "
            "common graph/table ownership and the compact stream are reused.")
        .def(
            "_mh1_pipeline_forward_with_state_for_testing",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& harmonics,
               const py::object& embedding_model_indices,
               const py::object& embedding_instructions,
               const py::object& embedding_path_weights,
               const py::object& embedding_weights,
               const py::object& embedding_output_mask,
               const py::list& layer_tables,
               const py::object& prepared_l0,
               const bool request_factored,
               const bool use_bound) {
                // Private full-forward control: run the production forward
                // composition through the same marshalling the compatibility
                // entry uses, and capture the logical state it left in its own
                // workspace with metadata from its own report. The capture
                // owns copies of the Task-1 field arrays, so a stepped cursor
                // can compare against the real full forward after either
                // evaluation advances or its workspace is released.
                using Precision = typename Evaluator::precision_type;
                symmetrix::mh1_pipeline::binding::Mh1PipelineStateSnapshot
                    state;
                py::dict report;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a "
                            "float64 MH1 workspace");
                    report = execute_mh1_forward_binding<double>(self, handle,
                        *handle.workspace64, node_types, num_neigh,
                        neigh_types, sources, radius, harmonics,
                        embedding_model_indices, embedding_instructions,
                        embedding_path_weights, embedding_weights,
                        embedding_output_mask, layer_tables, prepared_l0,
                        request_factored, use_bound, &state);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    report = execute_mh1_forward_binding<float>(self, handle,
                        *handle.workspace, node_types, num_neigh, neigh_types,
                        sources, radius, harmonics, embedding_model_indices,
                        embedding_instructions, embedding_path_weights,
                        embedding_weights, embedding_output_mask,
                        layer_tables, prepared_l0, request_factored, use_bound,
                        &state);
                }
                return py::make_tuple(report, state);
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("harmonics"),
            py::arg("embedding_model_indices"),
            py::arg("embedding_instructions"),
            py::arg("embedding_path_weights"), py::arg("embedding_weights"),
            py::arg("embedding_output_mask"), py::arg("layer_tables"),
            py::arg("prepared_l0") = py::none(),
            py::arg("request_factored") = false,
            py::arg("use_bound") = false,
            "Private full-forward control: execute the production forward "
            "composition and return its report together with the captured "
            "logical state of its own workspace (Task-1 descriptors, no "
            "payload download).")
        .def(
            "_execute_mh1_pipeline_reverse",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& xyz,
               const py::object& harmonics, const py::list& layer_tables,
               const py::object& fold_instructions,
               const py::object& fold_path_weights, const double volume,
               const bool request_factored = false) {
                // Same dispatch rule as the forward composition: the
                // evaluator's own precision selects the one arm, and a
                // workspace of the other width is refused by name.
                using Precision = typename Evaluator::precision_type;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a "
                            "float64 MH1 workspace");
                    return execute_mh1_reverse_binding<double>(self,
                        *handle.workspace64, node_types, num_neigh,
                        neigh_types, sources, radius, xyz, harmonics,
                        layer_tables, fold_instructions, fold_path_weights,
                        volume, request_factored);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    return execute_mh1_reverse_binding<float>(self,
                        *handle.workspace, node_types, num_neigh,
                        neigh_types, sources, radius, xyz, harmonics,
                        layer_tables, fold_instructions, fold_path_weights,
                        volume, request_factored);
                }
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("xyz"),
            py::arg("harmonics"), py::arg("layer_tables"),
            py::arg("fold_instructions"), py::arg("fold_path_weights"),
            py::arg("volume"), py::arg("request_factored") = false,
            "M5 Task-5 reverse composition: one native call over the walk's "
            "workspace for the whole reverse pass (the descending h / r "
            "chain, the single-transpose layer-1 "
            "adjoint fold, and the directed-force, per-atom-force, and stress "
            "reductions). Requires a forward composition on the same "
            "workspace first. Python assembles the graph, the model-static "
            "tables, and the linear_up descriptor; the composition runs the "
            "loaded bundle's host artifacts through the native launch "
            "bindings.")
        .def(
            "_mh1_pipeline_reverse_with_state_for_testing",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle,
               const py::object& node_types, const py::object& num_neigh,
               const py::object& neigh_types, const py::object& sources,
               const py::object& radius, const py::object& xyz,
               const py::object& harmonics, const py::list& layer_tables,
               const py::object& fold_instructions,
               const py::object& fold_path_weights, const double volume,
               const bool request_factored = false) {
                using Precision = typename Evaluator::precision_type;
                if constexpr (std::is_same_v<Precision, double>) {
                    if (!handle.is_float64())
                        throw py::value_error(
                            "the double-precision evaluator requires a float64 "
                            "MH1 workspace");
                    return execute_mh1_reverse_with_state_binding<double>(self,
                        handle, *handle.workspace64, node_types, num_neigh,
                        neigh_types, sources, radius, xyz, harmonics,
                        layer_tables, fold_instructions, fold_path_weights,
                        volume, request_factored);
                } else {
                    if (handle.is_float64())
                        throw py::value_error(
                            "the float32 evaluator requires a float32 MH1 "
                            "workspace");
                    return execute_mh1_reverse_with_state_binding<float>(self,
                        handle, *handle.workspace, node_types, num_neigh,
                        neigh_types, sources, radius, xyz, harmonics,
                        layer_tables, fold_instructions, fold_path_weights,
                        volume, request_factored);
                }
            },
            py::arg("workspace"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_types"),
            py::arg("sources"), py::arg("radius"), py::arg("xyz"),
            py::arg("harmonics"), py::arg("layer_tables"),
            py::arg("fold_instructions"), py::arg("fold_path_weights"),
            py::arg("volume"), py::arg("request_factored") = false,
            "Run the production reverse entry and return its report plus the "
            "native final-state descriptors (no payload download).")
        .def_property_readonly(
            "mh1_pipeline_bundle_ready",
            &Evaluator::mh1_pipeline_bundle_ready)
        .def_property_readonly(
            "mh1_pipeline_bundle_manifest",
            [](const Evaluator& self) {
                const auto manifest = self.mh1_pipeline_bundle_manifest();
                if (manifest.empty())
                    return py::object(py::dict());
                return mh1_json_to_py(nlohmann::json::parse(manifest));
            })
        .def_property_readonly(
            "mh1_pipeline_table_generation",
            &Evaluator::mh1_pipeline_table_generation)
        .def_property_readonly(
            "mh1_pipeline_module_count",
            &Evaluator::mh1_pipeline_module_count)
        .def("_configure_mh1_walk_tiling",
            &Evaluator::configure_mh1_walk_tiling,
            py::arg("rows"),py::arg("node_state_policy"))
        .def(
            "set_mh1_pipeline_walk",
            &Evaluator::set_mh1_pipeline_walk,
            py::arg("mode"),
            "M5 Task-7 walk selection: 'automatic' walks when a bundle is "
            "loaded, 'native' requires one (a missing bundle throws), and "
            "'whole-module' never walks. Mirrors the LAMMPS mh1_walk "
            "keyword.")
        .def_property_readonly(
            "mh1_pipeline_walk",
            &Evaluator::mh1_pipeline_walk)
        .def(
            "set_mh1_stage_timing_enabled",
            &Evaluator::set_mh1_stage_timing_enabled,
            py::arg("enabled"),
            "Opt in to the native composition's per-stage timing. The "
            "construction default follows SYMMETRIX_MH1_STAGE_TIMING; this "
            "setter overrides it. Enabled runs fence around every stage and "
            "records seconds in the last forward/reverse report "
            "('stage_timing'); disabled runs record nothing and report None.")
        .def_property_readonly(
            "mh1_stage_timing_enabled",
            &Evaluator::mh1_stage_timing_enabled)
        .def_property_readonly(
            "mh1_last_evaluation_ran_walk",
            &Evaluator::mh1_last_evaluation_ran_walk)
        .def_property_readonly(
            "mh1_walk_evaluation_count",
            &Evaluator::mh1_walk_evaluation_count)
        .def_property_readonly(
            "mh1_walk_stage_launch_count",
            &Evaluator::mh1_walk_stage_launch_count)
        .def_property_readonly(
            "mh1_l0_diagnostics",
            [](const Evaluator& self) {
                return mh1_json_to_py(self.mh1_l0_diagnostics());
            })
        .def(
            "_mh1_load_byte_diagnostics",
            [](Evaluator& self) {
                py::dict result;
                for (const auto& entry : self.mh1_load_byte_diagnostics())
                    result[py::str(entry.first)] = py::int_(entry.second);
                return result;
            },
            "Native fixed-load census: runtime parameter copies, retained "
            "model JSON dump/tree estimate, L0 cache bytes, stage modules.")
        .def(
            "_mh1_walk_model_reduction",
            [](const Evaluator& self) {
                const auto& reduced = self.mh1_walk_reduction();
                py::dict arrays;
                for (const auto& [key, values] : reduced.arrays)
                    arrays[py::str(key)] = py::array_t<double>(
                        static_cast<py::ssize_t>(values.size()), values.data());
                arrays["source_sha"] = py::int_(reduced.source_sha);
                return py::make_tuple(arrays, self.mh1_walk_l0_source(),
                                      self.mh1_walk_model_identity());
            },
            "Return owned copies of the evaluator's reduced model arrays and "
            "radial preparation source for the staged walk.")
        .def(
            "_release_staged_model_json",
            &Evaluator::release_staged_model_json,
            "Drop the parsed model JSON tree on the staged arm; the prepare "
            "path re-reads the durable model file.")
        .def(
            "_set_mh1_model_source_file",
            &Evaluator::set_mh1_model_source_file,
            py::arg("filename"),
            "Point the staged JSON re-read at the durable model file.")
        .def(
            "_release_mh1_pipeline_walk_buffers",
            [](Evaluator& self,
               symmetrix::mh1_pipeline::Mh1PipelineWorkspaceHandle& handle) {
                if (handle.is_float64()) {
                    if constexpr (std::is_same_v<
                            typename Evaluator::precision_type, double>)
                        self.release_mh1_pipeline_walk_buffers(
                            *handle.workspace64);
                } else {
                    if constexpr (std::is_same_v<
                            typename Evaluator::precision_type, float>)
                        self.release_mh1_pipeline_walk_buffers(
                            *handle.workspace);
                }
            })
        .def(
            "_arm_mh1_l0_prepare_failure_for_testing",
            &Evaluator::arm_mh1_l0_prepare_failure_for_testing,
            py::arg("reason"))
        .def(
            "_invalidate_mh1_l0_selection_for_testing",
            &Evaluator::invalidate_mh1_l0_selection_for_testing,
            py::arg("reason"))
        .def(
            "_set_mh1_l0_cache_limits_for_testing",
            &Evaluator::set_mh1_l0_cache_limits_for_testing,
            py::arg("entries"), py::arg("bytes"), py::arg("clear") = false)
        .def(
            "_evict_mh1_l0_cache_for_testing",
            &Evaluator::evict_mh1_l0_cache_for_testing)
        .def(
            "_require_mh1_pipeline_table_generation",
            &Evaluator::require_mh1_pipeline_table_generation,
            py::arg("generation"),
            "Generation guard: reject a stage walk that captured a table "
            "generation the bundle has since left behind.")
        .def(
            "_set_execution_mh1_node_arena_policy",
            &Evaluator::set_execution_mh1_node_arena_policy)
        .def_property_readonly(
            "execution_mh1_node_arena_policy",
            &Evaluator::execution_mh1_node_arena_policy)
        .def_property_readonly(
            "execution_mh1_node_arena_tile_rows",
            &Evaluator::execution_mh1_node_arena_tile_rows)
        .def(
            "_set_execution_mh1_node_arena_tile_rows_for_testing",
            &Evaluator::set_execution_mh1_node_arena_tile_rows_for_testing)
        .def(
            "_execution_mh1_node_arena_bytes_for_testing",
            &Evaluator::execution_mh1_node_arena_bytes_for_testing,
            py::arg("num_nodes"),py::arg("tile_rows"))
        .def(
            "_select_execution_mh1_capacity_node_arena_tile_rows_for_testing",
            &Evaluator::
                select_execution_mh1_capacity_node_arena_tile_rows_for_testing,
            py::arg("num_nodes"))
        .def_property_readonly(
            "factorized_forward_evaluation_count",
            &Evaluator::factorized_forward_evaluation_count)
        .def_property_readonly(
            "factorized_reverse_evaluation_count",
            &Evaluator::factorized_reverse_evaluation_count)
        .def_property_readonly(
            "factorized_fallback_evaluation_count",
            &Evaluator::factorized_fallback_evaluation_count)
        .def_property_readonly(
            "factorized_schedule_build_count",
            &Evaluator::factorized_schedule_build_count)
        .def_property_readonly(
            "factorized_device_schedule_build_count",
            &Evaluator::factorized_device_schedule_build_count)
        .def_property_readonly(
            "factorized_schedule_topology_d2h_elements",
            &Evaluator::factorized_schedule_topology_d2h_elements)
        .def_property_readonly(
            "factorized_prepared_host_topology_elements",
            &Evaluator::factorized_prepared_host_topology_elements)
        .def_property_readonly(
            "factorized_schedule_host_topology_elements",
            &Evaluator::factorized_schedule_host_topology_elements)
        .def_property_readonly(
            "factorized_schedule_entries",
            &Evaluator::factorized_schedule_entries)
        .def_property_readonly(
            "factorized_schedule_active_sources",
            &Evaluator::factorized_schedule_active_sources)
        .def_property_readonly(
            "factorized_schedule_bytes",
            &Evaluator::factorized_schedule_bytes)
        .def_property_readonly(
            "factorized_graph_generation",
            &Evaluator::factorized_graph_generation)
        .def_property_readonly(
            "factorized_prepared_graph_count",
            &Evaluator::factorized_prepared_graph_count)
        .def_property_readonly(
            "factorized_prepared_evaluation_count",
            &Evaluator::factorized_prepared_evaluation_count)
        .def_property_readonly(
            "factorized_topology_validation_count",
            &Evaluator::factorized_topology_validation_count)
        .def_property_readonly(
            "factorized_topology_validation_skip_count",
            &Evaluator::factorized_topology_validation_skip_count)
        .def_property_readonly(
            "factorized_preparation_fence_count",
            &Evaluator::factorized_preparation_fence_count)
        .def_property_readonly(
            "factorized_evaluation_fence_count",
            &Evaluator::factorized_evaluation_fence_count)
        .def_property_readonly(
            "factorized_stage_fence_count",
            &Evaluator::factorized_stage_fence_count)
        .def_property_readonly(
            "factorized_zbl_evaluator_stream_launch_count",
            &Evaluator::factorized_zbl_evaluator_stream_launch_count)
        .def_property_readonly(
            "execution_geometry_capacity_edges",
            &Evaluator::execution_geometry_capacity_edges)
        .def_property_readonly(
            "execution_geometry_growth_reason",
            &Evaluator::execution_geometry_growth_reason)
        .def(
            "_set_execution_geometry_device_memory_info_for_testing",
            &Evaluator::set_execution_geometry_device_memory_info_for_testing)
        .def_property_readonly(
            "execution_geometry_workspace_bytes",
            &Evaluator::execution_geometry_workspace_bytes)
        .def_property_readonly(
            "execution_geometry_device_memory",
            &Evaluator::execution_geometry_device_memory)
        .def(
            "_set_execution_mh1_scratch_budget_bytes",
            [] (Evaluator& self,const py::ssize_t budget_bytes) {
                if(budget_bytes<0)
                    throw py::value_error(
                        "Execution MH-1 scratch budget must be non-negative.");
                self.set_execution_mh1_scratch_budget_bytes(
                    static_cast<std::size_t>(budget_bytes));
            },
            py::arg("budget_bytes"))
        .def_property_readonly(
            "execution_mh1_scratch_budget_bytes",
            &Evaluator::execution_mh1_scratch_budget_bytes)
        .def_property_readonly(
            "execution_mh1_scratch_minimum_bytes",
            &Evaluator::execution_mh1_scratch_minimum_bytes)
        .def_property_readonly(
            "execution_mh1_scratch_planned_bytes",
            &Evaluator::execution_mh1_scratch_planned_bytes)
        .def_property_readonly(
            "execution_mh1_scratch_retained_bytes",
            &Evaluator::execution_mh1_scratch_retained_bytes)
        .def_property_readonly(
            "execution_mh1_scratch_recomputed_bytes",
            &Evaluator::execution_mh1_scratch_recomputed_bytes)
        .def_property_readonly(
            "execution_mh1_scratch_recomputed_layer_count",
            &Evaluator::execution_mh1_scratch_recomputed_layer_count)
        .def_property_readonly(
            "execution_mh1_scratch_budget_satisfied",
            &Evaluator::execution_mh1_scratch_budget_satisfied)
        .def_property_readonly(
            "execution_mh1_conditioning_recomputation_count",
            &Evaluator::execution_mh1_conditioning_recomputation_count)
        .def_property_readonly(
            "execution_geometry_allocation_count",
            &Evaluator::execution_geometry_allocation_count)
        .def_property_readonly(
            "execution_geometry_copy_count",
            &Evaluator::execution_geometry_copy_count)
        .def_property_readonly(
            "execution_sphericart_initialization_count",
            &Evaluator::execution_sphericart_initialization_count)
        .def_property_readonly(
            "execution_sphericart_launch_count",
            &Evaluator::execution_sphericart_launch_count)
        .def_property_readonly(
            "execution_sphericart_async_launch_count",
            &Evaluator::execution_sphericart_async_launch_count)
        .def_property_readonly(
            "execution_mh1_generated_forward_launch_count",
            &Evaluator::execution_mh1_generated_forward_launch_count)
        .def_property_readonly(
            "execution_mh1_generated_source_reverse_launch_count",
            &Evaluator::execution_mh1_generated_source_reverse_launch_count)
        .def_property_readonly(
            "execution_mh1_generated_edge_reverse_launch_count",
            &Evaluator::execution_mh1_generated_edge_reverse_launch_count)
        .def_property_readonly(
            "execution_mh1_generated_conditioning_forward_launch_count",
            &Evaluator::execution_mh1_generated_conditioning_forward_launch_count)
        .def_property_readonly(
            "execution_mh1_generated_conditioning_reverse_launch_count",
            &Evaluator::execution_mh1_generated_conditioning_reverse_launch_count)
        .def_property_readonly(
            "factorized_source_owned_reverse",
            &Evaluator::factorized_source_owned_reverse)
        .def_property_readonly("edge_workspace_rows",&Evaluator::edge_workspace_rows)
        .def_property_readonly("edge_workspace_bytes",&Evaluator::edge_workspace_bytes)
        .def_property_readonly(
            "conditioned_mlp_workspace_bytes",
            &Evaluator::conditioned_mlp_workspace_bytes)
        .def("fence",&Evaluator::fence)
        .def("set_e3_linear_backend",&Evaluator::set_e3_linear_backend)
        .def_property_readonly("e3_linear_backend",&Evaluator::e3_linear_backend)
        .def("selected_e3_linear_backend",&Evaluator::selected_e3_linear_backend)
        .def(
            "set_execution_mh1_host_node_backend",
            &Evaluator::set_execution_mh1_host_node_backend)
        .def_property_readonly(
            "execution_mh1_host_node_backend",
            &Evaluator::execution_mh1_host_node_backend)
        .def_property_readonly(
            "selected_execution_mh1_host_node_backend",
            &Evaluator::selected_execution_mh1_host_node_backend)
        .def_property_readonly("tensor_product_backend",&Evaluator::tensor_product_backend)
        .def_property_readonly(
            "tensor_product_execution_backend",
            &Evaluator::tensor_product_execution_backend)
        .def_property_readonly(
            "tensor_product_channel_team_size",
            &Evaluator::tensor_product_channel_team_size)
        .def_property_readonly(
            "tensor_product_harmonic_team_size",
            &Evaluator::tensor_product_harmonic_team_size)
        .def(
            "set_fused_gate_normalization_reverse",
            &Evaluator::set_fused_gate_normalization_reverse)
        .def_property_readonly(
            "fused_gate_normalization_reverse_available",
            &Evaluator::fused_gate_normalization_reverse_available)
        .def_property_readonly(
            "uses_fused_gate_normalization_reverse",
            &Evaluator::uses_fused_gate_normalization_reverse)
        .def(
            "set_direct_node_tensor_reverse",
            &Evaluator::set_direct_node_tensor_reverse)
        .def_property_readonly(
            "direct_node_tensor_reverse_available",
            &Evaluator::direct_node_tensor_reverse_available)
        .def_property_readonly(
            "uses_direct_node_tensor_reverse",
            &Evaluator::uses_direct_node_tensor_reverse)
        .def_property_readonly("linear_workspace_bytes",&Evaluator::linear_workspace_bytes)
        .def_property_readonly("tensor_workspace_bytes",&Evaluator::tensor_workspace_bytes)
        .def_property_readonly("product_workspace_bytes",&Evaluator::product_workspace_bytes)
        .def_property_readonly("node_workspace_bytes",&Evaluator::node_workspace_bytes)
        .def_property_readonly("precision_workspace_bytes",&Evaluator::precision_workspace_bytes)
        .def_property_readonly("atomic_numbers",[](Evaluator& self){return self.atomic_numbers_host;})
        .def_property_readonly("atomic_energies",[](Evaluator& self){return view2vector(self.atomic_energies);})
        .def_property_readonly("node_energies",[](Evaluator& self){return result_array(self.node_energies);})
        .def_property_readonly("node_forces",[](Evaluator& self){return view2vector(self.node_forces);})
        .def("_prepare_factorized_graph",
            [] (Evaluator& self,const int num_nodes,IntArray node_types,
                    IntArray num_neigh,IntArray neigh_indices,
                    IntArray neigh_types) {
                return self.prepare_factorized_graph(
                    num_nodes,
                    std::span<const int>(node_types.data(),node_types.size()),
                    std::span<const int>(num_neigh.data(),num_neigh.size()),
                    std::span<const int>(
                        neigh_indices.data(),neigh_indices.size()),
                    std::span<const int>(neigh_types.data(),neigh_types.size()));
            },
            py::arg("num_nodes"),py::arg("node_types"),
            py::arg("num_neigh"),py::arg("neigh_indices"),
            py::arg("neigh_types"))
        .def("_prepare_periodic_factorized_graph",
            [] (Evaluator& self,IntArray node_types,DoubleArray positions,
                    DoubleArray cell,DoubleArray inverse_cell,
                    const double neighbor_cutoff) {
                const auto [generation,num_edges]=
                    self.prepare_periodic_factorized_graph(
                        std::span<const int>(
                            node_types.data(),node_types.size()),
                        std::span<const double>(
                            positions.data(),positions.size()),
                        std::span<const double>(cell.data(),cell.size()),
                        std::span<const double>(
                            inverse_cell.data(),inverse_cell.size()),
                        neighbor_cutoff);
                py::dict result;
                result["generation"]=generation;
                result["num_edges"]=num_edges;
                return result;
            },
            py::arg("node_types"),py::arg("positions"),py::arg("cell"),
            py::arg("inverse_cell"),py::arg("neighbor_cutoff"))
        .def("_prepare_factorized_geometry",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    DoubleArray reference_positions,DoubleArray reference_xyz,
                    DoubleArray cell,DoubleArray inverse_cell,IntArray pbc) {
                self.prepare_factorized_geometry(
                    graph_generation,
                    std::span<const double>(
                        reference_positions.data(),reference_positions.size()),
                    std::span<const double>(
                        reference_xyz.data(),reference_xyz.size()),
                    std::span<const double>(cell.data(),cell.size()),
                    std::span<const double>(
                        inverse_cell.data(),inverse_cell.size()),
                    std::span<const int>(pbc.data(),pbc.size()));
            },
            py::arg("graph_generation"),py::arg("reference_positions"),
            py::arg("reference_xyz"),py::arg("cell"),
            py::arg("inverse_cell"),py::arg("pbc"))
        .def("_prepare_factorized_segment_geometry",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    DoubleArray reference_positions,IntArray edge_shifts,
                    DoubleArray cells) {
                self.prepare_factorized_segment_geometry(
                    graph_generation,
                    std::span<const double>(
                        reference_positions.data(),reference_positions.size()),
                    std::span<const int>(edge_shifts.data(),edge_shifts.size()),
                    std::span<const double>(cells.data(),cells.size()));
            },
            py::arg("graph_generation"),py::arg("reference_positions"),
            py::arg("edge_shifts"),py::arg("cells"))
        .def("_update_factorized_segment_cells",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    DoubleArray cells) {
                self.update_factorized_segment_cells(
                    graph_generation,
                    std::span<const double>(cells.data(),cells.size()));
            },
            py::arg("graph_generation"),py::arg("cells"))
        .def("_arm_factorized_geometry_prepare_failure",
            &Evaluator::arm_factorized_geometry_prepare_failure_for_testing,
            "Inject one failure after staged geometry initialization but "
            "before prepared-state publication.")
        .def("_compute_prepared_factorized",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    DoubleArray xyz,DoubleArray distances) {
                self.compute_prepared_factorized(
                    graph_generation,
                    std::span<const double>(xyz.data(),xyz.size()),
                    std::span<const double>(
                        distances.data(),distances.size()));
            },
            py::arg("graph_generation"),py::arg("xyz"),
            py::arg("distances"))
        .def("_compute_prepared_factorized_positions",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    DoubleArray positions, bool images_aligned) {
                self.compute_prepared_factorized_positions(
                    graph_generation,
                    std::span<const double>(positions.data(),positions.size()), images_aligned);
            },
            py::arg("graph_generation"),py::arg("positions"),
            py::arg("images_aligned") = false)
        .def("_reduce_atom_forces",
            [] (Evaluator& self,const int num_nodes,IntArray edge_receivers,
                    IntArray edge_sources,const std::uint64_t graph_generation) {
                if(num_nodes<0
                    ||edge_receivers.size()!=edge_sources.size())
                    throw py::value_error(
                        "MH-1 atom-force reduction extents are inconsistent.");
                if(graph_generation!=0)
                    self.reduce_prepared_node_forces(graph_generation);
                else
                    self.reduce_node_forces(
                        num_nodes,
                        create_kokkos_view(
                            "MH-1 force reduction receivers",edge_receivers),
                        create_kokkos_view(
                            "MH-1 force reduction sources",edge_sources));
                if(self.atom_forces.size()
                    !=3*static_cast<std::size_t>(num_nodes))
                    throw py::value_error(
                        "MH-1 atom-force reduction node extent is inconsistent.");
                return result_array(self.atom_forces);
            },
            py::arg("num_nodes"),py::arg("edge_receivers"),
            py::arg("edge_sources"),py::arg("graph_generation")=0)
        .def("_reduce_stress",
            [] (Evaluator& self,const double volume,DoubleArray xyz,
                    const std::uint64_t graph_generation) {
                if(graph_generation!=0)
                    self.reduce_prepared_stress(volume,graph_generation);
                else
                    self.reduce_stress(
                        volume,create_kokkos_view("MH-1 stress xyz",xyz));
                if(self.stress_tensor.size()!=9)
                    throw py::value_error(
                        "MH-1 stress reduction tensor extent is inconsistent.");
                return result_array(self.stress_tensor);
            },
            py::arg("volume"),py::arg("xyz"),
            py::arg("graph_generation")=0)
        .def("_prepare_factorized_batch",
            [] (Evaluator& self,const std::uint64_t graph_generation,
                    Int64Array edge_offsets) {
                self.prepare_factorized_batch(
                    graph_generation,
                    std::span<const std::int64_t>(
                        edge_offsets.data(),edge_offsets.size()));
            },
            py::arg("graph_generation"),py::arg("edge_offsets"))
        .def("_reduce_batched_stress",
            [] (Evaluator& self,DoubleArray volumes,
                    const std::uint64_t graph_generation) {
                self.reduce_prepared_batched_stress(
                    std::span<const double>(volumes.data(),volumes.size()),
                    graph_generation);
                if(self.stress_tensor.size()!=9*volumes.size())
                    throw py::value_error(
                        "MH-1 batched stress tensor extent is inconsistent.");
                return result_array(self.stress_tensor);
            },
            py::arg("volumes"),py::arg("graph_generation"))
        .def("_reduce_segmented_stress",
            [] (Evaluator& self,DoubleArray volumes,
                    Int64Array edge_offsets,DoubleArray xyz) {
                if(edge_offsets.size()!=volumes.size()+1
                    ||edge_offsets.size()<2||edge_offsets.data()[0]!=0)
                    throw py::value_error(
                        "Segmented stress edge offsets are inconsistent.");
                for(py::ssize_t graph=0;graph+1<edge_offsets.size();++graph)
                    if(edge_offsets.data()[graph]<0
                        ||edge_offsets.data()[graph]
                            >edge_offsets.data()[graph+1])
                        throw py::value_error(
                            "Segmented stress edge offsets must be monotonic.");
                const auto current_edges=
                    edge_offsets.data()[edge_offsets.size()-1];
                if(current_edges<0||xyz.size()!=3*current_edges)
                    throw py::value_error(
                        "Segmented stress geometry is inconsistent.");
                self.reduce_prepared_batched_stress(
                    std::span<const double>(volumes.data(),volumes.size()),
                    self.factorized_graph_generation());
                if(self.stress_tensor.size()!=9*volumes.size())
                    throw py::value_error(
                        "Segmented stress tensor extent is inconsistent.");
                return result_array(self.stress_tensor);
            },
            py::arg("volumes"),py::arg("edge_offsets"),py::arg("xyz"))
        .def("_set_mh1_tile_v4_options",
            &Evaluator::set_mh1_tile_v4_options,
            py::arg("enabled"),
            py::arg("tile_atoms") = 0,
            py::arg("memory_budget_bytes") = 0,
            py::arg("neighbor_skin") = 0.0)
        .def_property_readonly("mh1_tile_v4_enabled",
            &Evaluator::mh1_tile_v4_enabled)
        .def_property_readonly("mh1_tile_v4_tile_atoms",
            &Evaluator::mh1_tile_v4_tile_atoms)
        .def_property_readonly("mh1_tile_v4_memory_budget",
            &Evaluator::mh1_tile_v4_memory_budget)
        .def_property_readonly("mh1_tile_v4_report",
            &Evaluator::mh1_tile_v4_report)
        .def("_compute_mh1_tile_v4_evaluation",
            [](Evaluator& self,
               DoubleArray positions,
               IntArray node_types,
               DoubleArray cell,
               IntArray pbc,
               const std::int64_t tile_atoms,
               const double volume,
               const std::size_t memory_budget_bytes,
               const bool include_forces,
               const bool include_stress) {
                const std::span<const double> pos_span(
                    positions.data(), static_cast<std::size_t>(positions.size()));
                const std::span<const int> types_span(
                    node_types.data(), static_cast<std::size_t>(node_types.size()));
                const std::span<const double> cell_span(
                    cell.data(), static_cast<std::size_t>(cell.size()));
                const std::span<const int> pbc_span(
                    pbc.data(), static_cast<std::size_t>(pbc.size()));
                symmetrix::mh1_pipeline::Mh1TileV4Result result;
                {
                    py::gil_scoped_release release;
                    result = self.compute_mh1_tile_v4_evaluation(
                        pos_span, types_span, cell_span, pbc_span,
                        tile_atoms, volume, memory_budget_bytes,
                        include_forces, include_stress);
                }
                const auto to_numpy = [](const std::vector<double>& values) {
                    py::array_t<double> arr(
                        static_cast<py::ssize_t>(values.size()));
                    if (!values.empty())
                        std::memcpy(
                            arr.mutable_data(), values.data(),
                            values.size() * sizeof(double));
                    return arr;
                };
                py::dict output;
                output["node_energies"] = to_numpy(result.node_energies);
                output["atom_forces"] = to_numpy(result.atom_forces);
                output["stress"] = to_numpy(result.stress);
                return output;
            },
            py::arg("positions"), py::arg("node_types"), py::arg("cell"),
            py::arg("pbc"), py::arg("tile_atoms") = 0,
            py::arg("volume") = 0.0, py::arg("memory_budget_bytes") = 0,
            py::arg("include_forces") = true,
            py::arg("include_stress") = false)
        .def("compute_node_energies_forces",
            [](Evaluator& self,int num_nodes,IntArray node_types,
                    IntArray num_neigh,IntArray neigh_indices,
                    IntArray neigh_types,DoubleArray xyz,
                    DoubleArray distances) {
                try {
                    self.compute_node_energies_forces(
                        num_nodes,
                        create_kokkos_view("nonlinear node types",node_types),
                        create_kokkos_view("nonlinear num neigh",num_neigh),
                        create_kokkos_view("nonlinear neigh indices",neigh_indices),
                        create_kokkos_view("nonlinear neigh types",neigh_types),
                        create_kokkos_view("nonlinear xyz",xyz),
                        create_kokkos_view("nonlinear distances",distances));
                } catch (...) {
                    self.fence();
                    throw;
                }
            })
        // --- Family adapter interface ---------------------------------------
        .def_property_readonly(
            "family_capabilities",
            [] (const Evaluator& self) {
                const auto capabilities = self.family_capabilities();
                py::dict result;
                result["target"] = capabilities.target;
                result["precision"] = capabilities.precision;
                result["reference"] = capabilities.reference_ready;
                result["portable"] = capabilities.portable_ready;
                result["generated"] = capabilities.generated_ready;
                result["stress"] = capabilities.stress;
                result["field"] = capabilities.field;
                result["parameter_gradients"] =
                    capabilities.parameter_gradients;
                result["host_artifact"] = capabilities.loads_host_artifact;
                result["device_artifact"] = capabilities.loads_device_artifact;
                return result;
            })
        .def_property_readonly("family_program",
            [] (const Evaluator& self) {
                const auto program = self.compile_program();
                const auto buffer_dict = [] (
                    const symmetrix::execution::BufferContract& buffer) {
                    py::dict entry;
                    entry["name"] = buffer.name;
                    entry["dtype"] = buffer.dtype;
                    py::list shape;
                    for (const auto size : buffer.shape)
                        shape.append(size);
                    entry["shape"] = shape;
                    entry["layout"] = buffer.layout.order;
                    entry["irreps"] = buffer.layout.irreps;
                    return entry;
                };
                py::dict result;
                result["family"] = program.family;
                result["precision"] = program.precision;
                result["version"] = program.version;
                result["fingerprint"] = program.fingerprint;
                py::list operators;
                for (const auto& node : program.operators) {
                    py::dict entry;
                    // The neutral node-program enum is an internal identity
                    // split.  Keep the established Python contract spelling,
                    // which also matches its legacy fingerprint token.
                    entry["kind"] = node.kind
                            == symmetrix::execution::OperatorKind::node_program
                        ? "custom"
                        : symmetrix::execution::operator_kind_name(node);
                    entry["id"] = node.id;
                    entry["capability_key"] = node.capability_key;
                    py::dict parameters;
                    for (const auto& [name, value] : node.parameters)
                        parameters[py::cast(name)] = value;
                    entry["parameters"] = parameters;
                    py::list inputs;
                    for (const auto& input : node.inputs)
                        inputs.append(buffer_dict(input));
                    entry["inputs"] = inputs;
                    py::list outputs;
                    for (const auto& output : node.outputs)
                        outputs.append(buffer_dict(output));
                    entry["outputs"] = outputs;
                    operators.append(entry);
                }
                result["operators"] = operators;
                return result;
            })
        .def_property_readonly(
            "family_binding_report",
            [] (const Evaluator& self) {
                const auto report = self.family_binding_report();
                py::dict result;
                result["version"] = report.version;
                result["target"] = report.target;
                result["precision"] = report.precision;
                result["artifact_ready"] = report.artifact_ready;
                result["admitted"] = report.admitted;
                result["node_count"] = report.node_count;
                result["portable_node_count"] = report.portable_node_count;
                py::list bindings;
                for (const auto& binding : report.bindings) {
                    py::dict entry;
                    entry["operator_id"] = binding.operator_id;
                    entry["kind"] = binding.kind
                            == symmetrix::execution::OperatorKind::node_program
                        ? "custom"
                        : !binding.custom_kind.empty()
                        ? binding.custom_kind
                        : symmetrix::execution::operator_kind_name(binding.kind);
                    entry["capability_key"] = binding.capability_key;
                    entry["implementation_id"] = binding.implementation_id;
                    entry["selected_implementation_id"] =
                        binding.selected_implementation_id;
                    entry["tier"] = symmetrix::execution::implementation_tier_name(
                        binding.tier);
                    entry["target"] = binding.target;
                    py::dict precision;
                    precision["compute"] = binding.precision.compute;
                    precision["accumulator"] = binding.precision.accumulator;
                    entry["precision"] = precision;
                    entry["identity_fingerprint"] = binding.identity_fingerprint;
                    entry["qualified"] = binding.qualified;
                    entry["portable_covered"] = binding.portable_covered;
                    entry["artifact_required"] = binding.artifact_required;
                    entry["reason"] = binding.reason;
                    bindings.append(entry);
                }
                result["bindings"] = bindings;
                return result;
            })
        .def_property_readonly(
            "family_artifact_ready",
            [] (const Evaluator& self) {
                return self.family_artifact_ready();
            })
        .def_property_readonly(
            "family_artifact_readiness",
            [] (const Evaluator& self) {
                return family_artifact_readiness_dict(
                    self.family_artifact_readiness());
            })
        .def_property_readonly(
            "family_diagnostics",
            [] (const Evaluator& self) {
                const auto diagnostics = self.family_diagnostics();
                py::dict result;
                result["fallback_count"] = diagnostics.fallback_count;
                result["diagnostic"] = diagnostics.diagnostic;
                return result;
            })
        .def("load_family_artifact",
            [] (Evaluator& self,const std::string& path,
                    const std::string& target) {
                symmetrix::execution::ArtifactRequest request;
                request.path = path;
                request.target = target;
                return family_artifact_readiness_dict(
                    self.load_family_artifact(request));
            },
            py::arg("path"),py::arg("target")="host");
    return evaluator;
}


py::dict mh1_l0_cache_concurrency_for_testing(
    const int iterations, const bool disjoint)
{
    if (iterations <= 0)
        throw std::invalid_argument("cache stress iterations must be positive");
    auto& cache = mh1_l0_table_cache();
    cache.configure(disjoint ? 1 : 16, std::size_t{2} * 1024 * 1024 * 1024,
        true);
    auto tables = std::make_shared<const Mh1L0Tables>();
    const auto key_for = [](const int worker) {
        Mh1L0CacheKey key;
        key.model_sha256 = "cache-stress-" + std::to_string(worker);
        key.sorted_active_model_indices = {0};
        key.precision = "float64";
        return key;
    };
    if (!disjoint) cache.insert(key_for(0), tables);
    std::barrier round(2);
    std::array<std::exception_ptr, 2> failures;
    std::array<std::thread, 2> workers;
    for (int worker = 0; worker < 2; ++worker)
        workers[worker] = std::thread([&, worker] {
            try {
                const auto key = key_for(disjoint ? worker : 0);
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    round.arrive_and_wait();
                    auto entry = cache.find(key);
                    if (!entry) entry = cache.insert(key, tables);
                    cache.acquire(entry);
                    cache.evict();
                    cache.release(entry);
                    round.arrive_and_wait();
                }
            } catch (...) {
                failures[worker] = std::current_exception();
                round.arrive_and_drop();
            }
        });
    for (auto& worker : workers) worker.join();
    for (const auto& failure : failures) {
        if (failure) {
            cache.configure(16, std::size_t{2} * 1024 * 1024 * 1024, true);
            std::rethrow_exception(failure);
        }
    }
    cache.evict();
    const auto diagnostics = cache.diagnostics();
    py::dict result;
    result["workers"] = 2;
    result["iterations"] = iterations;
    result["worker_iterations"] = std::array<int, 2>{iterations, iterations};
    result["hits"] = diagnostics.hits;
    result["misses"] = diagnostics.misses;
    result["preparations"] = diagnostics.preparations;
    result["entries"] = diagnostics.entries;
    result["bytes"] = diagnostics.bytes;
    result["evictions"] = diagnostics.evictions;
    result["in_use"] = diagnostics.in_use;
    result["max_entries"] = diagnostics.max_entries;
    result["max_bytes"] = diagnostics.max_bytes;
    cache.configure(16, std::size_t{2} * 1024 * 1024 * 1024, true);
    return result;
}


void bind_mace_nonlinear_kokkos(py::module_& module)
{
    module.def(
        "_mh1_l0_cache_concurrency_for_testing",
        &mh1_l0_cache_concurrency_for_testing,
        py::arg("iterations") = 2000, py::arg("disjoint") = false,
        "Exercise the process-wide L0 cache with two native workers.");
    module.def(
        "_mh1_l0_project_pre_gate",
        &mh1_l0_project_pre_gate_binding<float>,
        py::arg("phi0"), py::arg("q"), py::arg("pre_gate"),
        py::arg("num_nodes"), py::arg("rows_per_node"),
        py::arg("k0"), py::arg("width"));
    module.def(
        "_mh1_l0_project_pre_gate",
        &mh1_l0_project_pre_gate_binding<double>,
        py::arg("phi0"), py::arg("q"), py::arg("pre_gate"),
        py::arg("num_nodes"), py::arg("rows_per_node"),
        py::arg("k0"), py::arg("width"));
    py::class_<Mh1L0Source>(module, "_Mh1L0Source", py::module_local());
    module.def(
        "_mh1_prepare_l0_tables",
        [](py::object model_json, const std::vector<int>& active_model_indices) {
            Mh1L0TablePreparation preparation;
            if (py::isinstance<Mh1L0Source>(model_json)) {
                const auto& source = model_json.cast<const Mh1L0Source&>();
                if (source.unavailable_reason.empty())
                    preparation = prepare_mh1_l0_tables(
                        source.model, active_model_indices, &source.reduced);
                else
                    preparation.unavailable_reason = source.unavailable_reason;
            } else {
                py::object parsed;
                try {
                    parsed = py::module_::import("json").attr("loads")(model_json);
                } catch (const py::error_already_set& error) {
                    throw std::invalid_argument(
                        "MH1 model JSON is malformed: " + std::string(error.what()));
                }
                preparation = prepare_mh1_l0_tables(
                    mh1_py_to_json(parsed), active_model_indices);
            }
            py::dict result;
            result["available"] = preparation.tables.has_value();
            result["unavailable_reason"] = preparation.unavailable_reason;
            if (!preparation.tables) return result;
            const auto& tables = *preparation.tables;
            const auto double_array = [](const std::vector<double>& values,
                    const std::vector<py::ssize_t>& shape) {
                py::array_t<double> array(shape);
                std::copy(values.begin(), values.end(), array.mutable_data());
                return array;
            };
            const auto int_array = [](const std::vector<int>& values) {
                py::array_t<int> array(values.size());
                std::copy(values.begin(), values.end(), array.mutable_data());
                return array;
            };
            result["T"] = tables.active_type_count;
            result["H"] = tables.hidden_width;
            result["K"] = tables.weight_count;
            result["NB"] = tables.basis_width;
            result["K0"] = tables.active_type_count * tables.basis_width;
            result["intervals"] = tables.interval_count;
            result["h"] = tables.h;
            result["x0"] = tables.x0;
            result["sorted_active_model_indices"] = int_array(
                tables.sorted_active_model_indices);
            result["model_index_to_compact"] = int_array(
                tables.model_index_to_compact);
            result["grid"] = double_array(tables.grid,
                {static_cast<py::ssize_t>(tables.grid.size())});
            result["basis"] = double_array(tables.basis,
                {tables.active_type_count, tables.active_type_count,
                    tables.interval_count, 4, tables.basis_width + 1});
            py::list projections;
            py::list transposes;
            for (std::size_t level = 0; level < tables.Q.size(); ++level) {
                const int width = tables.level_widths[level];
                const int rows = tables.active_type_count * tables.basis_width;
                projections.append(double_array(tables.Q[level], {rows, width}));
                transposes.append(double_array(
                    tables.Q_transpose[level], {width, rows}));
            }
            result["Q"] = std::move(projections);
            result["Q_transpose"] = std::move(transposes);
            result["proof_value_residual"] = tables.proof_value_residual;
            result["proof_derivative_residual"] = tables.proof_derivative_residual;
            result["proof_final_affine_residual"] =
                tables.proof_final_affine_residual;
            return result;
        },
        py::arg("model_json"), py::arg("active_model_indices"),
        "Prepare deterministic FP64 MH1 layer-0 factored tables and proof.");
    module.def(
        "_mh1_reduce_model",
        [](const std::string& model_json, bool with_l0_source) -> py::object {
            py::object parsed;
            try {
                parsed = py::module_::import("json").attr("loads")(model_json);
            } catch (const py::error_already_set& error) {
                throw std::invalid_argument(
                    "MH1 model JSON is malformed: "
                    + std::string(error.what()));
            }
            auto model = mh1_py_to_json(parsed);
            auto reduced = reduce_mh1_model(model);
            py::dict result;
            for (const auto& [key, values] : reduced.arrays)
                result[py::str(key)] = py::array_t<double>(
                    static_cast<py::ssize_t>(values.size()), values.data());
            result["source_sha"] = py::int_(reduced.source_sha);
            if (with_l0_source)
                return py::make_tuple(result, make_mh1_l0_source(
                    std::move(model), std::move(reduced)));
            return result;
        },
        py::arg("model_json"), py::arg("with_l0_source") = false,
        "Reduce one serialized MH1 model to deterministic FP64 arrays.");
    module.def(
        "_analyze_mh1_family_architecture",
        [](const std::string& serialized_model) {
            const auto data = nlohmann::json::parse(serialized_model);
            const auto model_type =
                data.value("model_type", std::string());
            MaceBackboneSchema schema;
            try {
                if (model_type == symmetrix::mace_polar::model_type) {
                    schema = MaceBackboneSchema::polar;
                    symmetrix::mace_polar::validate_mace_polar_schema(data);
                } else {
                    schema = MaceBackboneSchema::mh1;
                    validate_mace_nonlinear_schema(data);
                }
            } catch (const std::exception& error) {
                MaceMH1FamilyDescriptor rejected;
                rejected.rejection_reason =
                    model_type == symmetrix::mace_polar::model_type
                    ? std::string("Polar MH-1 identity validation failed: ")
                        + error.what()
                    : std::string("MH-1 identity validation failed: ")
                        + error.what();
                return mh1_family_descriptor_dict(rejected);
            }
            return mh1_family_descriptor_dict(
                analyze_mh1_family_architecture(data, schema));
        },
        py::arg("serialized_model"));
    // The stage description the evaluator orchestrates through, exposed in the
    // contract's schedule vocabulary so its equality with the contract's own
    // generated schedule is a test rather than an assumption.
    module.def(
        "mace_nonlinear_stage_description",
        [](const std::size_t layer_count) {
            return stage_description_dict(
                symmetrix::mace_nonlinear::StageDescription::canonical(
                    layer_count));
        },
        py::arg("layer_count"));
    bind_mace_nonlinear_kokkos_evaluator<MaceNonlinearKokkos>(
        module,"MACENonlinearKokkos");
    bind_mace_nonlinear_kokkos_evaluator<MaceNonlinearFloatKokkos>(
        module,"MACENonlinearKokkosFloat");
    auto bind_backbone = [&]<typename Evaluator>(const char* name) {
        return bind_mace_nonlinear_kokkos_evaluator<Evaluator>(module, name);
    };
    symmetrix::mace_polar::bind_mace_polar_kokkos_evaluators(
        module, bind_backbone);
}
