#include <pybind11/pybind11.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "device_environment.hpp"
#include "mace_kokkos_binding_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>

#include "utilities_kokkos.hpp"
#include "mace_kokkos.hpp"
#include "foundation_pipeline_cursor.hpp"
#include "foundation_spatial_tiles.hpp"

#include "nlohmann/json.hpp"

namespace py = pybind11;
using ContiguousIntArray =
    py::array_t<int, py::array::c_style | py::array::forcecast>;
using ContiguousInt64Array =
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using ContiguousDoubleArray =
    py::array_t<double, py::array::c_style | py::array::forcecast>;
using symmetrix::python::detail::shaped_array;
using symmetrix::python::detail::view_prefix_1d;
using symmetrix::python::detail::view_prefix_3d;
using symmetrix::python::detail::view_prefix_array;

// Serialization of the neutral family-interface data the evaluators expose.
// The dict keys are the cross-language spelling of the interface, so they live
// in one place per binding unit rather than inline in each property.

py::list operand_contracts_to_python(
    const std::vector<symmetrix::execution::BufferContract>& contracts)
{
    py::list result;
    for (const auto& contract : contracts) {
        py::dict entry;
        entry["name"] = contract.name;
        entry["dtype"] = contract.dtype;
        entry["shape"] = contract.shape;
        entry["layout"] = contract.layout.order;
        entry["irreps"] = contract.layout.irreps;
        result.append(entry);
    }
    return result;
}

py::dict implementation_precision_to_python(
    const symmetrix::execution::PrecisionPolicy& precision)
{
    py::dict result;
    result["compute"] = precision.compute;
    result["accumulator"] = precision.accumulator;
    return result;
}

py::list family_bindings_to_python(
    const std::vector<symmetrix::execution::ImplementationBinding>& bindings)
{
    py::list result;
    for (const auto& binding : bindings) {
        py::dict entry;
        entry["operator_id"] = binding.operator_id;
        entry["kind"] = !binding.custom_kind.empty()
            ? binding.custom_kind
            : operator_kind_name(binding.kind);
        entry["capability_key"] = binding.capability_key;
        entry["implementation_id"] = binding.implementation_id;
        entry["selected_implementation_id"] = binding.selected_implementation_id;
        entry["tier"] = implementation_tier_name(binding.tier);
        entry["target"] = binding.target;
        entry["precision"] = implementation_precision_to_python(
            binding.precision);
        entry["identity_fingerprint"] = binding.identity_fingerprint;
        entry["qualified"] = binding.qualified;
        entry["portable_covered"] = binding.portable_covered;
        entry["artifact_required"] = binding.artifact_required;
        entry["reason"] = binding.reason;
        result.append(entry);
    }
    return result;
}

template <typename Precision>
py::dict dual_layer_source_schedule_for_testing(
    const MACEKokkos<Precision>& self)
{
    if (!self.dual_layer_tiled_plan_active)
        throw std::logic_error(
            "Dual-layer source schedule is unavailable outside the tiled plan.");
    const std::size_t edges = static_cast<std::size_t>(
        self.execution_active_edges);
    const std::size_t segments = static_cast<std::size_t>(
        self.dual_layer_source_segments);
    const std::size_t tiles = self.dual_layer_tile_segment_offsets.extent(0);
    const std::size_t receivers = static_cast<std::size_t>(
        self.execution_active_receivers);
    py::dict result;
    result["tile_segment_offsets"] = shaped_array(
        view_prefix_1d(self.dual_layer_tile_segment_offsets, tiles),
        {static_cast<py::ssize_t>(tiles)});
    result["segment_source_ids"] = shaped_array(
        view_prefix_1d(self.dual_layer_segment_source_ids, segments),
        {static_cast<py::ssize_t>(segments)});
    result["segment_edge_offsets"] = shaped_array(
        view_prefix_1d(self.dual_layer_segment_edge_offsets, segments+1),
        {static_cast<py::ssize_t>(segments+1)});
    result["source_edges"] = shaped_array(
        view_prefix_1d(self.dual_layer_source_edges, edges),
        {static_cast<py::ssize_t>(edges)});
    result["num_neigh"] = shaped_array(
        view_prefix_1d(self.execution_prepared_num_neigh, receivers),
        {static_cast<py::ssize_t>(receivers)});
    result["edge_sources"] = shaped_array(
        view_prefix_1d(self.execution_prepared_neigh_indices, edges),
        {static_cast<py::ssize_t>(edges)});
    return result;
}

template <typename Precision>
py::dict foundation_pipeline_source_row_index_for_testing(
    const MACEKokkos<Precision>& self)
{
    if (!self.foundation_pipeline_active_stream_valid)
        throw std::logic_error(
            "Foundation pipeline compact edge stream has not been built.");
    const auto offsets_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), self.foundation_pipeline_source_row_offsets);
    if (offsets_host.extent(0) == 0)
        throw std::logic_error(
            "Foundation pipeline source-row index is unavailable.");
    const std::size_t nodes = offsets_host.extent(0)-1;
    const std::size_t edges = static_cast<std::size_t>(offsets_host(nodes));
    py::dict result;
    result["nodes"] = nodes;
    result["edges"] = edges;
    result["source_row_offsets"] = shaped_array(
        view_prefix_1d(
            self.foundation_pipeline_source_row_offsets, nodes+1),
        {static_cast<py::ssize_t>(nodes+1)});
    result["source_row_edges"] = shaped_array(
        view_prefix_1d(self.foundation_pipeline_source_row_edges, edges),
        {static_cast<py::ssize_t>(edges)});
    result["source_rows"] = shaped_array(
        view_prefix_1d(self.foundation_pipeline_source_rows, edges),
        {static_cast<py::ssize_t>(edges)});
    return result;
}

template <typename Precision>
py::dict foundation_pipeline_active_stream_for_testing(
    const MACEKokkos<Precision>& self)
{
    if (!self.foundation_pipeline_active_stream_valid)
        throw std::logic_error(
            "Foundation pipeline compact edge stream has not been built.");
    const std::size_t nodes = self.execution_prepared_node_types.extent(0);
    const std::size_t active_types =
        static_cast<std::size_t>(std::max(self.num_active_types, 0));
    const std::size_t stride = active_types+1;
    const std::size_t edges = static_cast<std::size_t>(
        std::max<std::int64_t>(
            self.foundation_pipeline_active_compact_edges, 0));
    auto vector_array = [&] (const auto& view, const std::size_t count,
                              std::initializer_list<py::ssize_t> shape) {
        using T = typename std::decay_t<decltype(view)>::non_const_value_type;
        if (count == 0) {
            const std::vector<T> empty;
            return shaped_array(empty, shape);
        }
        return shaped_array(view_prefix_1d(view, count), shape);
    };
    py::dict result;
    result["nodes"] = nodes;
    result["active_types"] = active_types;
    result["edges"] = edges;
    result["receiver_offsets"] = vector_array(
        self.foundation_pipeline_receiver_offsets, nodes+1,
        {static_cast<py::ssize_t>(nodes+1)});
    result["neighbor_offsets"] = vector_array(
        self.foundation_pipeline_neighbor_offsets, nodes*stride,
        {static_cast<py::ssize_t>(nodes), static_cast<py::ssize_t>(stride)});
    result["active_counts"] = vector_array(
        self.foundation_pipeline_active_counts, nodes*stride,
        {static_cast<py::ssize_t>(nodes), static_cast<py::ssize_t>(stride)});
    result["compact_indices"] = vector_array(
        self.foundation_pipeline_active_neigh_indices, edges,
        {static_cast<py::ssize_t>(edges)});
    result["compact_rows"] = vector_array(
        self.foundation_pipeline_source_rows, edges,
        {static_cast<py::ssize_t>(edges)});
    result["packed_receivers"] = vector_array(
        self.foundation_pipeline_packed_edge_receivers, edges,
        {static_cast<py::ssize_t>(edges)});
    result["pair_types"] = vector_array(
        self.foundation_pipeline_pair_types, edges,
        {static_cast<py::ssize_t>(edges)});
    result["original_edges"] = vector_array(
        self.foundation_pipeline_original_edges, edges,
        {static_cast<py::ssize_t>(edges)});
    result["geometry"] = vector_array(
        self.foundation_pipeline_geometry, 4*edges,
        {static_cast<py::ssize_t>(edges), 4});
    result["r0_intervals"] = vector_array(
        self.foundation_pipeline_r0_spline_intervals, edges,
        {static_cast<py::ssize_t>(edges)});
    result["r0_coordinates"] = vector_array(
        self.foundation_pipeline_r0_spline_coordinates, edges,
        {static_cast<py::ssize_t>(edges)});
    result["r1_intervals"] = vector_array(
        self.foundation_pipeline_r1_spline_intervals, edges,
        {static_cast<py::ssize_t>(edges)});
    result["r1_coordinates"] = vector_array(
        self.foundation_pipeline_r1_spline_coordinates, edges,
        {static_cast<py::ssize_t>(edges)});
    result["inverse_density0"] = vector_array(
        self.foundation_pipeline_inverse_density0, nodes,
        {static_cast<py::ssize_t>(nodes)});
    result["inverse_density1"] = vector_array(
        self.foundation_pipeline_inverse_density1, nodes,
        {static_cast<py::ssize_t>(nodes)});
    return result;
}

template <typename Precision>
py::dict factorized_operator_benchmark_outputs(
    MACEKokkos<Precision>& self,
    const std::uint64_t token)
{
    self.synchronize_factorized_operator_benchmark(token);
    const int num_nodes = self.factorized_operator_benchmark_num_nodes;
    const int num_edges = self.factorized_operator_benchmark_num_edges;
    py::dict result;
    result["expected_out"] = shaped_array(
        view_prefix_3d(
            self.A1, num_nodes, self.num_lm, self.num_channels),
        {num_nodes, self.num_lm, self.num_channels});
    result["expected_grad_x"] = shaped_array(
        view_prefix_3d(
            self.H1_adj, num_nodes, self.num_LM, self.num_channels),
        {num_nodes, self.num_LM, self.num_channels});
    result["expected_directed_force"] = shaped_array(
        view_prefix_1d(self.node_forces, 3*static_cast<std::size_t>(num_edges)),
        {num_edges, 3});
    return result;
}

template <typename Precision>
py::dict factorized_operator_export(
    MACEKokkos<Precision>& self,
    const std::uint64_t token)
{
    self.synchronize_factorized_operator_benchmark(token);
    const int num_nodes = self.factorized_operator_benchmark_num_nodes;
    const int num_edges = self.factorized_operator_benchmark_num_edges;
    const int channels = self.num_channels;
    const int embedding = self.factorized_embedding_width;

    const auto edge_sources = view_prefix_1d(
        self.execution_prepared_neigh_indices, num_edges);
    const auto edge_receivers = view_prefix_1d(
        self.execution_edge_receivers, num_edges);
    auto edge_index =
        std::vector<std::int64_t>(2*static_cast<std::size_t>(num_edges));
    std::copy(edge_sources.begin(), edge_sources.end(), edge_index.begin());
    std::copy(
        edge_receivers.begin(), edge_receivers.end(),
        edge_index.begin()+num_edges);

    py::dict result;
    result["x"] = shaped_array(
        view_prefix_3d(
            self.H1, num_nodes, self.num_LM, channels),
        {num_nodes, self.num_LM, channels});
    result["edge_index"] = shaped_array(
        edge_index, {2, num_edges});
    result["sh"] = shaped_array(
        view_prefix_1d(
            self.Y, static_cast<std::size_t>(num_edges)*self.num_lm),
        {num_edges, self.num_lm});
    result["phi"] = shaped_array(
        view2vector(self.factorized_operator_benchmark_phi),
        {num_edges, embedding});
    result["radial_linear"] = shaped_array(
        self.factorized_operator_benchmark_radial_linear(token),
        {embedding, 10*channels*channels});
    result["grad_out"] = shaped_array(
        view_prefix_3d(
            self.factorized_operator_benchmark_a1_adjoint,
            num_nodes, self.num_lm, channels),
        {num_nodes, self.num_lm, channels});
    result["xyz"] = shaped_array(
        view_prefix_1d(
            self.factorized_operator_benchmark_xyz,
            3*static_cast<std::size_t>(num_edges)),
        {num_edges, 3});
    result["r"] = shaped_array(
        view_prefix_1d(self.factorized_operator_benchmark_r, num_edges),
        {num_edges});
    result["dsh_dxyz"] = shaped_array(
        view_prefix_1d(
            self.Y_grad,
            3*static_cast<std::size_t>(num_edges)*self.num_lm),
        {num_edges, 3, self.num_lm});
    result["dphi_dr"] = shaped_array(
        view2vector(self.factorized_operator_benchmark_dphi_dr),
        {num_edges, embedding});

    const auto outputs = factorized_operator_benchmark_outputs(self, token);
    result["expected_out"] = outputs["expected_out"];
    result["expected_grad_x"] = outputs["expected_grad_x"];
    result["expected_directed_force"] =
        outputs["expected_directed_force"];
    return result;
}

template <typename Precision>
std::unique_ptr<MACEKokkos<Precision>> load_mace_kokkos(
    const std::string& filename, const std::string& requested_head)
{
    return std::make_unique<MACEKokkos<Precision>>(
        filename, requested_head);
}

template <typename Precision>
void prepare_active_types(
    MACEKokkos<Precision>& self,
    const ContiguousIntArray& node_types)
{
    self.prepare_active_types(std::vector<int>(
        node_types.data(), node_types.data()+node_types.size()));
}

template <typename Precision>
void prepare_active_types(
    MACEKokkos<Precision>& self,
    const ContiguousIntArray& node_types,
    const ContiguousIntArray& neigh_types)
{
    auto types = std::vector<int>();
    types.reserve(self.atomic_numbers.size());
    auto seen = std::vector<unsigned char>(self.atomic_numbers.size(), 0);
    const auto append = [&] (const ContiguousIntArray& input) {
        for (py::ssize_t index=0; index<input.size(); ++index) {
            const int type = input.data()[index];
            if (type < 0 || type >= static_cast<int>(seen.size())) {
                types.push_back(type);
            } else if (!seen[type]) {
                seen[type] = 1;
                types.push_back(type);
            }
        }
    };
    append(node_types);
    append(neigh_types);
    self.prepare_active_types(std::move(types));
}

// The direct foundation pipeline owns the complete prepared evaluation; the
// low-level standalone stages would overwrite active species, layouts, or
// results that the pipeline reads, so public stage requests are rejected
// before any state changes while the native methods stay callable from the
// supported internal execution path.
namespace foundation_bridge {

nlohmann::json py_to_json(const py::handle& value)
{
    if (value.is_none())
        return nullptr;
    if (py::isinstance<py::dict>(value)) {
        nlohmann::json object = nlohmann::json::object();
        for (const auto& item : py::reinterpret_borrow<py::dict>(value)) {
            object[py::cast<std::string>(item.first)] = py_to_json(item.second);
        }
        return object;
    }
    if (py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value)) {
        nlohmann::json array = nlohmann::json::array();
        const auto sequence = py::reinterpret_borrow<py::sequence>(value);
        for (py::ssize_t index=0; index<sequence.size(); ++index)
            array.push_back(py_to_json(sequence[index]));
        return array;
    }
    if (py::isinstance<py::str>(value))
        return py::cast<std::string>(value);
    if (py::isinstance<py::bool_>(value))
        return py::cast<bool>(value);
    if (py::isinstance<py::int_>(value))
        return py::cast<std::int64_t>(value);
    if (py::isinstance<py::float_>(value))
        return py::cast<double>(value);
    throw py::type_error("Foundation stage manifest value type is unsupported.");
}

} // namespace foundation_bridge

template <typename Precision>
void reject_foundation_pipeline_stage(
    const MACEKokkos<Precision>& self,
    const char* stage)
{
    if (self.direct_foundation_pipeline_requested())
        throw std::invalid_argument(
            std::string("direct_foundation_pipeline does not support the "
                "standalone stage '")+stage+"'.");
}

template <typename Precision>
void reject_foundation_pipeline_field(
    const MACEKokkos<Precision>& self)
{
    if (self.direct_foundation_pipeline_requested())
        throw std::invalid_argument(
            "Foundation pipeline evaluation does not support field coupling.");
}

template <typename Precision>
void reject_foundation_pipeline_operator_benchmark(
    const MACEKokkos<Precision>& self)
{
    if (self.direct_foundation_pipeline_requested())
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support the factorized "
            "operator benchmark.");
}

template <typename Precision>
void bind_mace_kokkos(py::module_ &m, const char* class_name)
{
    using ContiguousPrecisionArray =
        py::array_t<Precision, py::array::c_style | py::array::forcecast>;

    py::class_<MACEKokkos<Precision>>(m, class_name)
        .def(py::init(&load_mace_kokkos<Precision>),
            py::arg("filename"), py::arg("head") = "")
        .def("set_streamed_edges", &MACEKokkos<Precision>::set_streamed_edges)
        .def("_begin_factorized_distributed_evaluation_for_testing",
            [] (MACEKokkos<Precision>& self) {
                const auto empty = Kokkos::View<const double*>();
                self.begin_factorized_distributed_evaluation(
                    0, 0, empty, empty, 0);
            })
        .def("_set_execution_plan_request",
            &MACEKokkos<Precision>::set_execution_plan_request,
            py::arg("algorithm"), py::arg("profile"),
            py::arg("debug_plan") = "")
        .def("_resolve_execution_plan", &MACEKokkos<Precision>::resolve_execution_plan)
        .def_property_readonly("execution_plan_report",
            [] (const MACEKokkos<Precision>& self) {
                const auto& report = self.execution_plan_report();
                py::dict result;
                result["requested_algorithm"] =
                    execution_mode_name(report.requested_algorithm);
                result["requested_profile"] =
                    symmetrix::execution::execution_profile_name(
                        report.requested_profile);
                result["selection_source"] = report.selection_source;
                result["state"] = report.state;
                result["selected_id"] = report.selected_id;
                result["selection_reason"] = report.selection_reason;
                result["direct_foundation_requested"] =
                    self.direct_foundation_requested();
                result["available_bytes"] = report.available_bytes;
                result["reserve_bytes"] = report.reserve_bytes;
                result["boundary_attempt"] = report.boundary_attempt;
                py::list candidates;
                for (const auto& candidate : report.candidates) {
                    py::dict entry;
                    entry["id"] = candidate.id;
                    entry["qualified"] = candidate.qualified;
                    entry["estimated_bytes"] = candidate.estimated_bytes
                        ? py::cast(*candidate.estimated_bytes) : py::none();
                    entry["reason"] = candidate.reason;
                    candidates.append(entry);
                }
                result["candidates"] = candidates;
                // Additive tier-binding fields.  Every key above is unchanged;
                // these two state which tier serves each operator node.
                result["binding_report_version"] = report.binding_report_version;
                result["bindings"] = family_bindings_to_python(report.bindings);
                return result;
            })
        .def_property_readonly("family_capabilities",
            [] (const MACEKokkos<Precision>& self) {
                const auto capabilities = self.family_capabilities();
                py::dict result;
                result["target"] = capabilities.target;
                result["precision"] = capabilities.precision;
                result["reference"] = capabilities.reference_ready;
                result["portable"] = capabilities.portable_ready;
                result["generated"] = capabilities.generated_ready;
                result["stress"] = capabilities.stress;
                result["field"] = capabilities.field;
                result["parameter_gradients"] = capabilities.parameter_gradients;
                result["host_artifact"] = capabilities.loads_host_artifact;
                result["device_artifact"] = capabilities.loads_device_artifact;
                return result;
            })
        .def_property_readonly("family_program",
            [] (const MACEKokkos<Precision>& self) {
                const auto program = self.compile_program();
                py::dict result;
                result["family"] = program.family;
                result["precision"] = program.precision;
                result["version"] = program.version;
                result["fingerprint"] = program.fingerprint;
                py::list operators;
                for (const auto& node : program.operators) {
                    py::dict entry;
                    entry["kind"] = operator_kind_name(node);
                    entry["id"] = node.id;
                    entry["capability_key"] = node.capability_key;
                    py::dict parameters;
                    for (const auto& [name, value] : node.parameters)
                        parameters[py::str(name)] = value;
                    entry["parameters"] = parameters;
                    entry["inputs"] = operand_contracts_to_python(node.inputs);
                    entry["outputs"] = operand_contracts_to_python(node.outputs);
                    operators.append(entry);
                }
                result["operators"] = operators;
                return result;
            })
        .def_property_readonly("family_binding_report",
            [] (const MACEKokkos<Precision>& self) {
                const auto report = self.family_binding_report();
                py::dict result;
                result["version"] = report.version;
                result["target"] = report.target;
                result["precision"] = report.precision;
                result["artifact_ready"] = report.artifact_ready;
                result["admitted"] = report.admitted;
                result["node_count"] = report.node_count;
                result["portable_node_count"] = report.portable_node_count;
                result["bindings"] = family_bindings_to_python(report.bindings);
                return result;
            })
        .def_property_readonly("family_artifact_ready",
            &MACEKokkos<Precision>::family_artifact_ready)
        .def_property_readonly("family_artifact_readiness",
            [] (const MACEKokkos<Precision>& self) {
                const auto readiness = self.family_artifact_readiness();
                py::dict result;
                result["ready"] = readiness.ready;
                result["target"] = readiness.target;
                result["artifact_id"] = readiness.artifact_id;
                result["generation_fingerprint"] = readiness.generation_fingerprint;
                result["semantic_fingerprint"] = readiness.semantic_fingerprint;
                result["structure_fingerprint"] = readiness.structure_fingerprint;
                result["reason"] = readiness.reason;
                return result;
            })
        .def_property_readonly("family_diagnostics",
            [] (const MACEKokkos<Precision>& self) {
                const auto diagnostics = self.family_diagnostics();
                py::dict result;
                result["fallback_count"] = diagnostics.fallback_count;
                result["diagnostic"] = diagnostics.diagnostic;
                return result;
            })
        .def("load_family_artifact",
            [] (MACEKokkos<Precision>& self, const std::string& path,
                const std::string& target) {
                symmetrix::execution::ArtifactRequest request;
                request.path = path;
                request.target = target;
                const auto readiness = self.load_family_artifact(request);
                py::dict result;
                result["ready"] = readiness.ready;
                result["target"] = readiness.target;
                result["artifact_id"] = readiness.artifact_id;
                result["generation_fingerprint"] = readiness.generation_fingerprint;
                result["semantic_fingerprint"] = readiness.semantic_fingerprint;
                result["structure_fingerprint"] = readiness.structure_fingerprint;
                result["reason"] = readiness.reason;
                return result;
            },
            py::arg("path"), py::arg("target") = "host")
        .def("_load_jit_cuda_plugin",
            &MACEKokkos<Precision>::load_jit_cuda_plugin,
            py::arg("path"),
            py::arg("persistent_blocks_per_compute_unit") = 4)
        .def("_load_jit_hip_plugin",
            &MACEKokkos<Precision>::load_jit_hip_plugin)
        .def("_load_jit_device_plugin",
            &MACEKokkos<Precision>::load_jit_device_plugin,
            py::arg("path"),
            py::arg("persistent_blocks_per_compute_unit") = 8)
        .def("_load_m0_device_module",
            &MACEKokkos<Precision>::load_m0_device_module,
            py::arg("path"),
            py::arg("schedule") = "chunk32",
            py::arg("persistent_blocks_per_compute_unit") = 8)
        .def("_load_m0_host_plugin",
            &MACEKokkos<Precision>::load_m0_host_plugin)
        .def("_load_m1_device_module",
            &MACEKokkos<Precision>::load_m1_device_module,
            py::arg("path"),
            py::arg("schedule") = "chunk32",
            py::arg("persistent_blocks_per_compute_unit") = 8)
        .def("_load_m1_host_plugin",
            &MACEKokkos<Precision>::load_m1_host_plugin)
        .def("_load_r0_device_module",
            &MACEKokkos<Precision>::load_r0_device_module,
            py::arg("path"),
            py::arg("persistent_blocks_per_compute_unit") = 8,
            py::arg("apply_edge_weights") = false,
            py::arg("schedule") = "receiver-edge16")
        .def("_load_r0_host_plugin",
            &MACEKokkos<Precision>::load_r0_host_plugin,
            py::arg("path"), py::arg("apply_edge_weights") = false,
            py::arg("target") = "host")
        .def("_set_r0_artifact_origin",
            &MACEKokkos<Precision>::set_r0_artifact_origin)
        .def("_load_jit_host_plugin",
            &MACEKokkos<Precision>::load_jit_host_plugin)
        .def("_set_direct_artifact_diagnostic",
            &MACEKokkos<Precision>::set_direct_artifact_diagnostic)
        .def("_load_metal_r1_module",
            &MACEKokkos<Precision>::load_metal_r1_module,
            py::arg("source"),
            py::arg("channels"),
            py::arg("edge_harmonics"),
            py::arg("source_harmonics"),
            py::arg("output_components"))
        .def("_clear_metal_r1_module",
            &MACEKokkos<Precision>::clear_metal_r1_module)
        .def("_metal_r1_module_ready",
            &MACEKokkos<Precision>::metal_r1_module_ready)
        .def("_load_metal_r0_module",
            &MACEKokkos<Precision>::load_metal_r0_module)
        .def("_metal_r0_module_ready",
            &MACEKokkos<Precision>::metal_r0_module_ready)
        .def("_load_metal_m0_module",
            &MACEKokkos<Precision>::load_metal_m0_module,
            py::arg("source"),
            py::arg("channels"),
            py::arg("input_components"),
            py::arg("output_components"),
            py::arg("term_count"))
        .def("_metal_m0_module_ready",
            &MACEKokkos<Precision>::metal_m0_module_ready)
        .def("_load_metal_m1_module",
            &MACEKokkos<Precision>::load_metal_m1_module,
            py::arg("source"),
            py::arg("channels"),
            py::arg("input_components"),
            py::arg("output_components"),
            py::arg("term_count"))
        .def("_metal_m1_module_ready",
            &MACEKokkos<Precision>::metal_m1_module_ready)
        .def("_set_metal_module_ready_for_testing",
            &MACEKokkos<Precision>::set_metal_module_ready_for_testing)
        .def("_metal_statistics",
            &MACEKokkos<Precision>::metal_statistics)
        .def("_metal_r1_device_name",
            &MACEKokkos<Precision>::metal_r1_device_name)
        .def("_set_standard_r0_executor",
            &MACEKokkos<Precision>::set_standard_r0_executor)
        .def("_set_direct_foundation",
            [] (MACEKokkos<Precision>& self, py::object enabled) {
                if (!py::isinstance<py::bool_>(enabled))
                    throw py::type_error("direct_foundation must be a bool.");
                self.set_direct_foundation(enabled.cast<bool>());
            }, py::arg("enabled"))
        .def("_set_direct_foundation_pipeline",
            [] (MACEKokkos<Precision>& self, py::object enabled) {
                if (!py::isinstance<py::bool_>(enabled))
                    throw py::type_error(
                        "direct_foundation_pipeline must be a bool.");
                self.set_direct_foundation_pipeline(enabled.cast<bool>());
            }, py::arg("enabled"))
        .def("_load_foundation_pipeline_bundle",
            [] (MACEKokkos<Precision>& self, const py::list& requests) {
                std::vector<symmetrix::execution::FoundationStageModuleRequest> native;
                native.reserve(requests.size());
                for (const auto handle : requests) {
                    const auto request = py::reinterpret_borrow<py::dict>(handle);
                    // Optional profile request field: absent or empty means
                    // the generic profile; the generic request dict shape is
                    // unchanged.
                    std::string profile;
                    if (request.contains("profile")) {
                        if (!py::isinstance<py::str>(request["profile"]))
                            throw py::type_error(
                                "foundation stage request profile must be a "
                                "string.");
                        profile = request["profile"].cast<std::string>();
                    }
                const auto request_sha = request.contains("cubin_sha256")
                    ? request["cubin_sha256"].cast<std::string>()
                    : request["so_sha256"].cast<std::string>();
                std::string stage_key;
                if (request.contains("stage_key")) {
                    if (!py::isinstance<py::str>(request["stage_key"]))
                        throw py::type_error(
                            "foundation stage request stage_key must be a "
                            "string.");
                    stage_key = request["stage_key"].cast<std::string>();
                }
                bool source_free = false;
                if (request.contains("source_free")) {
                    if (!py::isinstance<py::bool_>(request["source_free"]))
                        throw py::type_error(
                            "foundation stage request source_free must be a "
                            "bool.");
                    source_free = request["source_free"].cast<bool>();
                }
                native.push_back({
                    request["stage"].cast<std::string>(),
                    request["path"].cast<std::string>(),
                    request["artifact_id"].cast<std::string>(),
                    request["stage_fingerprint"].cast<std::string>(),
                    request["cache_key"].cast<std::string>(),
                    request_sha,
                    request["variant"].cast<std::string>(),
                    request["layout"].cast<std::string>(),
                    request["target"].cast<std::string>(),
                    request["native_source_content_sha256"].cast<std::string>(),
                    request["model_sha256"].cast<std::string>(),
                    request["model_file_sha256"].cast<std::string>(),
                    request["access"].cast<std::string>(),
                    request["access_sha256"].cast<std::string>(),
                    std::move(profile),
                    std::move(stage_key),
                    source_free});
                }
                self.load_foundation_pipeline_bundle(native);
            }, py::arg("requests"))
        .def("_load_foundation_stage_host_module",
            [] (MACEKokkos<Precision>& self, const py::dict& request) {
                for (const char* field : {"stage", "path", "artifact_id",
                    "stage_fingerprint", "cache_key", "variant", "layout",
                    "target", "native_source_content_sha256", "model_sha256",
                    "model_file_sha256", "access", "access_sha256"}) {
                    if (!request.contains(field)
                        || !py::isinstance<py::str>(request[field]))
                        throw py::type_error(
                            std::string("foundation stage host request field ")
                                + field + " must be a string.");
                }
                if (!request.contains("so_sha256")
                    || !py::isinstance<py::str>(request["so_sha256"]))
                    throw py::type_error(
                        "foundation stage host request field so_sha256 must "
                        "be a string.");
                std::string profile;
                if (request.contains("profile")) {
                    if (!py::isinstance<py::str>(request["profile"]))
                        throw py::type_error(
                            "foundation stage request profile must be a "
                            "string.");
                    profile = request["profile"].cast<std::string>();
                }
                std::string stage_key;
                if (request.contains("stage_key")) {
                    if (!py::isinstance<py::str>(request["stage_key"]))
                        throw py::type_error(
                            "foundation stage request stage_key must be a "
                            "string.");
                    stage_key = request["stage_key"].cast<std::string>();
                }
                bool source_free = false;
                if (request.contains("source_free")) {
                    if (!py::isinstance<py::bool_>(request["source_free"]))
                        throw py::type_error(
                            "foundation stage request source_free must be a "
                            "bool.");
                    source_free = request["source_free"].cast<bool>();
                }
                self.load_foundation_stage_module({
                    request["stage"].cast<std::string>(),
                    request["path"].cast<std::string>(),
                    request["artifact_id"].cast<std::string>(),
                    request["stage_fingerprint"].cast<std::string>(),
                    request["cache_key"].cast<std::string>(),
                    request["so_sha256"].cast<std::string>(),
                    request["variant"].cast<std::string>(),
                    request["layout"].cast<std::string>(),
                    request["target"].cast<std::string>(),
                    request["native_source_content_sha256"].cast<std::string>(),
                    request["model_sha256"].cast<std::string>(),
                    request["model_file_sha256"].cast<std::string>(),
                    request["access"].cast<std::string>(),
                    request["access_sha256"].cast<std::string>(),
                    std::move(profile),
                    std::move(stage_key),
                    source_free});
            }, py::arg("request"))
        .def("_model_file_sha256",
            &MACEKokkos<Precision>::foundation_model_file_sha256)
        .def("_native_source_content_sha256",
            &MACEKokkos<Precision>::foundation_native_source_sha256)
        .def("_set_standard_m0_executor",
            &MACEKokkos<Precision>::set_standard_m0_executor)
        .def("_set_kernel_launch_policy",
            &MACEKokkos<Precision>::set_kernel_launch_policy)
        .def("_set_kernel_launch_profile_override",
            &MACEKokkos<Precision>::set_kernel_launch_profile_override)
        .def("_set_jit_device_plugin_launch_override",
            &MACEKokkos<Precision>::set_jit_device_plugin_launch_override)
        .def("_clear_kernel_launch_profile_overrides",
            &MACEKokkos<Precision>::clear_kernel_launch_profile_overrides)
        .def_property_readonly("kernel_launch_policy",
            &MACEKokkos<Precision>::kernel_launch_policy_name)
        .def_property_readonly("kernel_launch_profile_diagnostics",
            [] (const MACEKokkos<Precision>& self) {
                py::dict result;
                for (const auto& diagnostic :
                     self.kernel_launch_profile_diagnostics()) {
                    py::dict stage;
                    stage["implementation_id"] = diagnostic.implementation_id;
                    stage["implementation_kind"] =
                        diagnostic.implementation_kind;
                    stage["profile_id"] = diagnostic.profile_id;
                    stage["selection_source"] = diagnostic.selection_source;
                    stage["rejection_reason"] = diagnostic.rejection_reason;
                    stage["default_blocks_per_compute_unit"] =
                        diagnostic.default_blocks_per_compute_unit;
                    stage["active_blocks_per_compute_unit"] =
                        diagnostic.active_blocks_per_compute_unit;
                    stage["persistent_blocks"] = diagnostic.persistent_blocks;
                    stage["resident_blocks_per_compute_unit"] =
                        diagnostic.resident_blocks_per_compute_unit;
                    stage["wave_utilization"] = diagnostic.wave_utilization;
                    stage["calibration_candidates"] =
                        diagnostic.calibration_candidates;
                    stage["calibration_permitted"] =
                        diagnostic.calibration_permitted;
                    result[py::str(diagnostic.stage)] = stage;
                }
                return result;
            })
        .def("_set_m1_polynomial_policy",
            [] (MACEKokkos<Precision>& self, const std::string& policy,
                const bool pin) {
                if (pin)
                    self.m1_polynomial_policy_pinned = true;
                self.set_m1_polynomial_policy(policy);
            }, py::arg("policy"), py::arg("pin") = true)
        .def("_set_m1_recompute_tile_channels",
            &MACEKokkos<Precision>::set_m1_recompute_tile_channels)
        .def("_set_m1_recompute_scratch_limit_for_testing",
            &MACEKokkos<Precision>::set_m1_recompute_scratch_limit_for_testing)
        .def("_set_mh0_state_policy",
            [] (MACEKokkos<Precision>& self, const std::string& policy,
                const bool pin) {
                self.set_mh0_state_policy(policy, pin);
            }, py::arg("policy"), py::arg("pin") = true)
        .def("_validate_foundation_reuse_access",
            [] (const MACEKokkos<Precision>& self) {
                self.validate_foundation_reuse_access();
            })
        .def("_validate_foundation_reuse_access",
            [] (const MACEKokkos<Precision>& self, const std::string& stage,
                const std::string& access, const std::string& alias_class) {
                self.validate_foundation_reuse_access(
                    stage, access, alias_class);
            }, py::arg("stage"), py::arg("access"), py::arg("alias_class"))
        .def("_set_edge_geometry_policy",
            [] (MACEKokkos<Precision>& self, const std::string& policy,
                const bool pin) {
                if (pin)
                    self.edge_geometry_policy_pinned = true;
                self.set_edge_geometry_policy(policy);
            }, py::arg("policy"), py::arg("pin") = true)
        .def("_set_harmonic_storage_policy",
            [] (MACEKokkos<Precision>& self, const std::string& policy,
                const bool pin) {
                if (pin)
                    self.harmonic_storage_policy_pinned = true;
                self.set_harmonic_storage_policy(policy);
            }, py::arg("policy"), py::arg("pin") = true)
        .def("_set_low_memory_device_memory_info_for_testing",
            &MACEKokkos<Precision>::set_low_memory_device_memory_info_for_testing)
        .def("_set_single_layer_workspace_receiver_limit_for_testing",
            &MACEKokkos<Precision>::
                set_single_layer_workspace_receiver_limit_for_testing)
        .def("_set_dual_layer_workspace_receiver_limit_for_testing",
            &MACEKokkos<Precision>::
                set_dual_layer_workspace_receiver_limit_for_testing)
        .def("_inject_foundation_pipeline_stream_failure_for_testing",
            [] (MACEKokkos<Precision>& self, const bool injected) {
                self.foundation_pipeline_stream_failure_injected = injected;
            },
            py::arg("injected"))
        .def("_dual_layer_source_schedule_for_testing",
            &dual_layer_source_schedule_for_testing<Precision>)
        .def("_foundation_pipeline_source_row_index_for_testing",
            &foundation_pipeline_source_row_index_for_testing<Precision>)
        .def("_foundation_pipeline_active_stream_for_testing",
            &foundation_pipeline_active_stream_for_testing<Precision>)
        .def("_set_use_tiled_execution",
            &MACEKokkos<Precision>::set_use_tiled_execution)
        .def_property_readonly("use_tiled_execution",
            &MACEKokkos<Precision>::use_tiled_execution)
        .def("_set_tile_v4_options",
            &MACEKokkos<Precision>::set_tile_v4_options,
            py::arg("enabled"),
            py::arg("tile_atoms") = 0,
            py::arg("memory_budget_bytes") = 0,
            py::arg("neighbor_skin") = 0.0)
        .def_property_readonly("tile_v4_enabled",
            &MACEKokkos<Precision>::tile_v4_enabled)
        .def_property_readonly("tile_v4_tile_atoms",
            &MACEKokkos<Precision>::tile_v4_tile_atoms)
        .def_property_readonly("tile_v4_memory_budget",
            &MACEKokkos<Precision>::tile_v4_memory_budget)
        .def_property_readonly("tile_v4_report",
            &MACEKokkos<Precision>::tile_v4_report)
        .def_property_readonly("single_layer_workspace_receiver_limit",
            [] (const MACEKokkos<Precision>& self) {
                return self.single_layer_workspace_receiver_limit;
            })
        .def("_set_low_memory",
            &MACEKokkos<Precision>::set_low_memory)
        .def("_set_readout_policy",
            [] (MACEKokkos<Precision>& self, const std::string& policy,
                const bool pin) {
                if (pin)
                    self.readout_policy_pinned = true;
                self.set_readout_policy(policy);
            }, py::arg("policy"), py::arg("pin") = true)
        .def("_set_phi1_policy",
            &MACEKokkos<Precision>::set_phi1_policy)
        .def_property_readonly("m1_polynomial_policy",
            &MACEKokkos<Precision>::m1_polynomial_policy_name)
        .def_property_readonly("m1_polynomial_policy_request",
            &MACEKokkos<Precision>::m1_polynomial_policy_request_name)
        .def_property_readonly("m1_recompute_backend",
            &MACEKokkos<Precision>::m1_recompute_backend_name)
        .def_property_readonly("m1_recompute_fallback_reason",
            &MACEKokkos<Precision>::m1_recompute_fallback_reason_name)
        .def_property_readonly("m1_recompute_tile_channels",
            [] (const MACEKokkos<Precision>& self) {
                return self.m1_recompute_tile_channels;
            })
        .def_property_readonly("m1_poly_values_active_bytes",
            &MACEKokkos<Precision>::m1_poly_values_active_bytes)
        .def_property_readonly("m1_poly_values_capacity_bytes",
            &MACEKokkos<Precision>::m1_poly_values_capacity_bytes)
        .def_property_readonly("m1_poly_adjoints_active_bytes",
            &MACEKokkos<Precision>::m1_poly_adjoints_active_bytes)
        .def_property_readonly("m1_poly_adjoints_capacity_bytes",
            &MACEKokkos<Precision>::m1_poly_adjoints_capacity_bytes)
        .def_property_readonly("m1_recompute_scratch_bytes",
            &MACEKokkos<Precision>::m1_recompute_scratch_bytes)
        .def_property_readonly("m1_recompute_scratch_limit_bytes",
            &MACEKokkos<Precision>::m1_recompute_scratch_limit_bytes)
        .def_property_readonly("standard_m1_module_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m1_module_ready;
            })
        .def_property_readonly("standard_m1_module_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m1_module_forward_launch_count;
            })
        .def_property_readonly("standard_m1_module_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m1_module_reverse_launch_count;
            })
        .def_property_readonly("generated_m1_module_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.generated_m1_module_forward_launch_count;
            })
        .def_property_readonly("generated_m1_module_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.generated_m1_module_reverse_launch_count;
            })
        .def_property_readonly("generated_m1_scale_adjoint_reduction_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.generated_m1_scale_adjoint_reduction_count;
            })
        .def_property_readonly("m1_model_payload_verified",
            [] (const MACEKokkos<Precision>& self) {
                return self.m1_model_payload_verified;
            })
        .def_property_readonly("m1_module_fallback_reason",
            [] (const MACEKokkos<Precision>& self) {
                return self.m1_module_fallback_reason;
            })
        .def_property_readonly("mh0_state_policy",
            &MACEKokkos<Precision>::mh0_state_policy_name)
        .def_property_readonly("mh0_state_policy_request",
            &MACEKokkos<Precision>::mh0_state_policy_request_name)
        .def_property_readonly("mh0_state_policy_fallback_reason",
            &MACEKokkos<Precision>::mh0_state_policy_fallback_reason_name)
        .def_property_readonly("mh0_reused_state_bytes",
            &MACEKokkos<Precision>::mh0_reused_state_bytes)
        .def_property_readonly("mh0_auxiliary_state_bytes",
            &MACEKokkos<Precision>::mh0_auxiliary_state_bytes)
        .def_property_readonly("h1_m0_adjoint_ping_pong_active",
            &MACEKokkos<Precision>::h1_m0_adjoint_ping_pong_active)
        .def_property_readonly("h1_m0_adjoint_ping_pong_bytes",
            &MACEKokkos<Precision>::h1_m0_adjoint_ping_pong_bytes)
        .def_property_readonly("mh0_m0_adjoint_alias_active",
            &MACEKokkos<Precision>::mh0_m0_adjoint_alias_active)
        .def_property_readonly("mh0_m0_forward_replacement_count",
            &MACEKokkos<Precision>::mh0_m0_forward_replacement_count_value)
        .def_property_readonly("mh0_m0_adjoint_allocation_count",
            &MACEKokkos<Precision>::mh0_m0_adjoint_allocation_count_value)
        .def_property_readonly("mh0_m0_alias_detach_count",
            &MACEKokkos<Precision>::mh0_m0_alias_detach_count_value)
        .def_readonly("mh0_a0_adjoint_allocation_count",
            &MACEKokkos<Precision>::mh0_a0_adjoint_allocation_count)
        .def_readonly("mh0_a1_adjoint_allocation_count",
            &MACEKokkos<Precision>::mh0_a1_adjoint_allocation_count)
        .def("_test_mh0_adjoint_addresses",
            [] (const MACEKokkos<Precision>& self) {
                return py::make_tuple(
                    reinterpret_cast<std::uintptr_t>(self.M0_adj.data()),
                    reinterpret_cast<std::uintptr_t>(self.M0.data()),
                    reinterpret_cast<std::uintptr_t>(self.A0_adj.data()),
                    reinterpret_cast<std::uintptr_t>(self.A0.data()),
                    reinterpret_cast<std::uintptr_t>(self.A1_adj.data()),
                    reinterpret_cast<std::uintptr_t>(self.A1.data()));
            })
        .def_property_readonly("readout_workspace_bytes",
            &MACEKokkos<Precision>::readout_workspace_bytes)
        .def_property_readonly("a1_blas_flatten_workspace_bytes",
            &MACEKokkos<Precision>::a1_blas_flatten_workspace_bytes)
        .def_property_readonly("readout_policy",
            &MACEKokkos<Precision>::readout_policy_name)
        .def_property_readonly("phi1_policy",
            &MACEKokkos<Precision>::phi1_policy_name)
        .def_property_readonly("phi1_workspace_bytes",
            &MACEKokkos<Precision>::phi1_workspace_bytes)
        .def_property_readonly("low_memory",
            &MACEKokkos<Precision>::low_memory_enabled)
        .def_property_readonly("low_memory_requested",
            &MACEKokkos<Precision>::low_memory_requested)
        .def_property_readonly("low_memory_policy",
            &MACEKokkos<Precision>::low_memory_policy_name)
        .def_property_readonly("low_memory_selection_reason",
            &MACEKokkos<Precision>::low_memory_selection_reason_name)
        .def_property_readonly("low_memory_device_free_bytes",
            &MACEKokkos<Precision>::low_memory_device_free_bytes)
        .def_property_readonly("low_memory_device_total_bytes",
            &MACEKokkos<Precision>::low_memory_device_total_bytes)
        .def_property_readonly("low_memory_reserve_bytes",
            &MACEKokkos<Precision>::low_memory_reserve_bytes)
        .def_property_readonly("low_memory_available_bytes",
            &MACEKokkos<Precision>::low_memory_available_bytes)
        .def_property_readonly("low_memory_speed_estimated_bytes",
            &MACEKokkos<Precision>::low_memory_speed_estimated_bytes)
        .def_property_readonly("low_memory_capacity_y_only_estimated_bytes",
            &MACEKokkos<Precision>::low_memory_capacity_y_only_estimated_bytes)
        .def_property_readonly("low_memory_capacity_retained_estimated_bytes",
            &MACEKokkos<Precision>::low_memory_capacity_retained_estimated_bytes)
        .def_property_readonly("low_memory_capacity_estimated_bytes",
            &MACEKokkos<Precision>::low_memory_capacity_estimated_bytes)
        .def_property_readonly("low_memory_selected_estimated_bytes",
            &MACEKokkos<Precision>::low_memory_selected_estimated_bytes)
        .def_property_readonly("execution_geometry_growth_reason",
            &MACEKokkos<Precision>::execution_geometry_growth_reason_name)
        .def_property_readonly("execution_active_receiver_count",
            &MACEKokkos<Precision>::execution_active_receiver_count)
        .def_property_readonly("execution_active_feature_node_count",
            &MACEKokkos<Precision>::execution_active_feature_node_count)
        .def_property_readonly("execution_active_edge_count",
            &MACEKokkos<Precision>::execution_active_edge_count)
        .def_property_readonly("execution_planned_receiver_capacity",
            &MACEKokkos<Precision>::execution_planned_receiver_capacity)
        .def_property_readonly("execution_planned_feature_node_capacity",
            &MACEKokkos<Precision>::execution_planned_feature_node_capacity)
        .def_property_readonly("execution_planned_edge_capacity",
            &MACEKokkos<Precision>::execution_planned_edge_capacity)
        .def_property_readonly("single_layer_workspace_active_receivers",
            &MACEKokkos<Precision>::single_layer_workspace_active_receivers)
        .def_property_readonly("single_layer_workspace_planned_receivers",
            &MACEKokkos<Precision>::single_layer_workspace_planned_receivers)
        .def_property_readonly("single_layer_workspace_active_edges",
            &MACEKokkos<Precision>::single_layer_workspace_active_edges)
        .def_property_readonly("single_layer_workspace_planned_edges",
            &MACEKokkos<Precision>::single_layer_workspace_planned_edges)
        .def_property_readonly("single_layer_workspace_bytes",
            &MACEKokkos<Precision>::single_layer_workspace_bytes)
        .def_property_readonly("single_layer_workspace_bytes_per_receiver",
            &MACEKokkos<Precision>::single_layer_workspace_bytes_per_receiver)
        .def_property_readonly("single_layer_workspace_bytes_per_edge",
            &MACEKokkos<Precision>::single_layer_workspace_bytes_per_edge)
        .def_property_readonly("single_layer_workspace_replacement_count",
            &MACEKokkos<Precision>::single_layer_workspace_replacement_count)
        .def_property_readonly("single_layer_workspace_reuse_count",
            &MACEKokkos<Precision>::single_layer_workspace_reuse_count)
        .def_property_readonly("single_layer_workspace_batch_count",
            &MACEKokkos<Precision>::single_layer_workspace_batch_count)
        .def_property_readonly("single_layer_tiled_evaluation_count",
            &MACEKokkos<Precision>::single_layer_tiled_evaluation_count)
        .def_property_readonly("dual_layer_workspace_active_receivers",
            &MACEKokkos<Precision>::dual_layer_workspace_active_receivers)
        .def_property_readonly("dual_layer_workspace_planned_receivers",
            &MACEKokkos<Precision>::dual_layer_workspace_planned_receivers)
        .def_property_readonly("dual_layer_workspace_active_edges",
            &MACEKokkos<Precision>::dual_layer_workspace_active_edges)
        .def_property_readonly("dual_layer_workspace_planned_edges",
            &MACEKokkos<Precision>::dual_layer_workspace_planned_edges)
        .def_property_readonly("dual_layer_source_segment_count",
            &MACEKokkos<Precision>::dual_layer_source_segment_count)
        .def_property_readonly("dual_layer_workspace_bytes",
            &MACEKokkos<Precision>::dual_layer_workspace_bytes)
        .def_property_readonly("dual_layer_workspace_bytes_per_receiver",
            &MACEKokkos<Precision>::dual_layer_workspace_bytes_per_receiver)
        .def_property_readonly("dual_layer_workspace_bytes_per_edge",
            &MACEKokkos<Precision>::dual_layer_workspace_bytes_per_edge)
        .def_property_readonly("dual_layer_schedule_bytes",
            &MACEKokkos<Precision>::dual_layer_schedule_bytes)
        .def_property_readonly(
            "dual_layer_schedule_preparation_explicit_scratch_bytes",
            &MACEKokkos<Precision>::
                dual_layer_schedule_preparation_explicit_scratch_bytes)
        .def_property_readonly("dual_layer_workspace_replacement_count",
            &MACEKokkos<Precision>::dual_layer_workspace_replacement_count)
        .def_property_readonly("dual_layer_workspace_reuse_count",
            &MACEKokkos<Precision>::dual_layer_workspace_reuse_count)
        .def_property_readonly("dual_layer_workspace_batch_count",
            &MACEKokkos<Precision>::dual_layer_workspace_batch_count)
        .def_property_readonly("dual_layer_tiled_evaluation_count",
            &MACEKokkos<Precision>::dual_layer_tiled_evaluation_count)
        .def_property_readonly("execution_planned_capacity_bytes",
            &MACEKokkos<Precision>::execution_planned_capacity_bytes)
        .def_property_readonly("execution_capacity_selection_reason",
            &MACEKokkos<Precision>::execution_capacity_selection_reason_name)
        .def_property_readonly("execution_result_allocation_count",
            &MACEKokkos<Precision>::execution_result_allocation_count_value)
        .def_property_readonly("edge_geometry_policy",
            &MACEKokkos<Precision>::edge_geometry_policy_name)
        .def_property_readonly("compact_edge_geometry_bytes",
            &MACEKokkos<Precision>::compact_edge_geometry_bytes)
        .def_property_readonly("execution_prepared_graph_extents",
            &MACEKokkos<Precision>::execution_prepared_graph_extents)
        .def("foundation_pipeline_tiled_graph_bytes",
            &MACEKokkos<Precision>::foundation_pipeline_tiled_graph_bytes,
            py::arg("num_receivers"), py::arg("num_edges"),
            py::arg("positions_geometry"))
        .def_property_readonly("prepared_graph_staged_tiled",
            &MACEKokkos<Precision>::prepared_graph_staged_tiled)
        .def_property_readonly("harmonic_storage_policy",
            &MACEKokkos<Precision>::harmonic_storage_policy_name)
        .def_property_readonly("harmonic_storage_policy_request",
            &MACEKokkos<Precision>::harmonic_storage_policy_request_name)
        .def_property_readonly("harmonic_storage_selection_reason",
            &MACEKokkos<Precision>::harmonic_storage_selection_reason_name)
        .def_property_readonly("harmonic_storage_fallback_reason",
            &MACEKokkos<Precision>::harmonic_storage_fallback_reason_name)
        .def_property_readonly("harmonic_value_bytes",
            &MACEKokkos<Precision>::harmonic_value_bytes)
        .def_property_readonly("harmonic_gradient_bytes",
            &MACEKokkos<Precision>::harmonic_gradient_bytes)
        .def_property_readonly("shuffled_coordinate_bytes",
            &MACEKokkos<Precision>::shuffled_coordinate_bytes)
        .def_property_readonly("m1_recompute_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.m1_recompute_forward_launch_count;
            })
        .def_property_readonly("m1_recompute_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.m1_recompute_reverse_launch_count;
            })
        .def_property_readonly("macefield_response_m1_recompute_scratch_bytes",
            &MACEKokkos<Precision>::macefield_response_m1_recompute_scratch_bytes)
        .def_property_readonly(
            "macefield_response_m1_recompute_scratch_limit_bytes",
            &MACEKokkos<Precision>::
                macefield_response_m1_recompute_scratch_limit_bytes)
        .def_property_readonly(
            "macefield_response_m1_recompute_tile_channels",
            &MACEKokkos<Precision>::macefield_response_m1_recompute_tile_channels)
        .def_property_readonly(
            "macefield_response_m1_recompute_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_m1_recompute_forward_launch_count;
            })
        .def_property_readonly(
            "macefield_response_m1_recompute_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_m1_recompute_reverse_launch_count;
            })
        .def_property_readonly(
            "macefield_response_receiver_ownership",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_receiver_ownership;
            })
        .def_property_readonly(
            "macefield_response_source_ownership",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_source_ownership;
            })
        .def_property_readonly(
            "macefield_response_call_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_call_count;
            })
        .def_property_readonly(
            "macefield_response_factorized_topology_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_factorized_topology_count;
            })
        .def_property_readonly(
            "macefield_response_primal_reconstruction_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_primal_reconstruction_count;
            })
        .def_property_readonly(
            "macefield_response_phi1_fused_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_phi1_fused_launch_count;
            })
        .def_property_readonly(
            "macefield_response_phi1_generic_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_phi1_generic_launch_count;
            })
        .def_property_readonly(
            "macefield_response_a0_fused_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_a0_fused_launch_count;
            })
        .def_property_readonly(
            "macefield_response_a0_generic_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_a0_generic_launch_count;
            })
        .def_property_readonly(
            "macefield_response_radial_inline_evaluation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self
                    .macefield_response_radial_inline_evaluation_count;
            })
        .def_property_readonly(
            "macefield_response_phi1r_slab_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_phi1r_slab_launch_count;
            })
        .def_property_readonly(
            "macefield_response_phi1r_generic_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_phi1r_generic_launch_count;
            })
        .def_property_readonly(
            "macefield_response_cg_table_build_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.macefield_response_cg_table_build_count;
            })
        .def_property_readonly(
            "streamed_edges_mode", &MACEKokkos<Precision>::streamed_edges_mode)
        .def_property_readonly(
            "supports_factorized", &MACEKokkos<Precision>::supports_factorized)
        .def_property_readonly(
            "jit_cuda_plugin_ready",
            &MACEKokkos<Precision>::jit_cuda_plugin_ready)
        .def_property_readonly(
            "jit_cuda_plugin_path",
            &MACEKokkos<Precision>::jit_cuda_plugin_path)
        .def_property_readonly(
            "jit_cuda_plugin_artifact_id",
            &MACEKokkos<Precision>::jit_cuda_plugin_artifact_id)
        .def_property_readonly(
            "jit_hip_plugin_ready",
            &MACEKokkos<Precision>::jit_hip_plugin_ready)
        .def_property_readonly(
            "jit_hip_plugin_path",
            &MACEKokkos<Precision>::jit_hip_plugin_path)
        .def_property_readonly(
            "jit_hip_plugin_artifact_id",
            &MACEKokkos<Precision>::jit_hip_plugin_artifact_id)
        .def_property_readonly(
            "jit_device_plugin_ready",
            &MACEKokkos<Precision>::jit_device_plugin_ready)
        .def_property_readonly(
            "jit_device_plugin_path",
            &MACEKokkos<Precision>::jit_device_plugin_path)
        .def_property_readonly(
            "jit_device_plugin_artifact_id",
            &MACEKokkos<Precision>::jit_device_plugin_artifact_id)
        .def_property_readonly(
            "m0_device_module_ready",
            &MACEKokkos<Precision>::m0_device_module_ready)
        .def_property_readonly(
            "m0_host_plugin_ready",
            &MACEKokkos<Precision>::m0_host_plugin_ready)
        .def_property_readonly(
            "m0_host_plugin_path",
            &MACEKokkos<Precision>::m0_host_plugin_path)
        .def_property_readonly(
            "m0_host_plugin_artifact_id",
            &MACEKokkos<Precision>::m0_host_plugin_artifact_id)
        .def_property_readonly(
            "m0_device_module_path",
            &MACEKokkos<Precision>::m0_device_module_path)
        .def_property_readonly(
            "m0_device_module_artifact_id",
            &MACEKokkos<Precision>::m0_device_module_artifact_id)
        .def_property_readonly(
            "m0_device_module_schedule",
            &MACEKokkos<Precision>::m0_device_module_schedule_name)
        .def_property_readonly(
            "m1_device_module_ready",
            &MACEKokkos<Precision>::m1_device_module_ready)
        .def_property_readonly(
            "m1_host_plugin_ready",
            &MACEKokkos<Precision>::m1_host_plugin_ready)
        .def_property_readonly(
            "m1_host_plugin_path",
            &MACEKokkos<Precision>::m1_host_plugin_path)
        .def_property_readonly(
            "m1_host_plugin_artifact_id",
            &MACEKokkos<Precision>::m1_host_plugin_artifact_id)
        .def_property_readonly(
            "m1_device_module_path",
            &MACEKokkos<Precision>::m1_device_module_path)
        .def_property_readonly(
            "m1_device_module_artifact_id",
            &MACEKokkos<Precision>::m1_device_module_artifact_id)
        .def_property_readonly(
            "r0_device_module_ready",
            &MACEKokkos<Precision>::r0_device_module_ready)
        .def_property_readonly(
            "r0_host_plugin_ready",
            &MACEKokkos<Precision>::r0_host_plugin_ready)
        .def_property_readonly(
            "r0_host_plugin_path",
            &MACEKokkos<Precision>::r0_host_plugin_path)
        .def_property_readonly(
            "r0_host_plugin_artifact_id",
            &MACEKokkos<Precision>::r0_host_plugin_artifact_id)
        .def_property_readonly(
            "r0_device_module_path",
            &MACEKokkos<Precision>::r0_device_module_path)
        .def_property_readonly(
            "r0_device_module_artifact_id",
            &MACEKokkos<Precision>::r0_device_module_artifact_id)
        .def_property_readonly(
            "device_cuda_environment",
            [] (const MACEKokkos<Precision>& self) {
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
            [] (const MACEKokkos<Precision>&) {
                return execution_device_environment_dict();
            })
        .def_property_readonly(
            "jit_host_plugin_ready",
            &MACEKokkos<Precision>::jit_host_plugin_ready)
        .def_property_readonly(
            "jit_host_plugin_path",
            &MACEKokkos<Precision>::jit_host_plugin_path)
        .def_property_readonly(
            "jit_host_plugin_artifact_id",
            &MACEKokkos<Precision>::jit_host_plugin_artifact_id)
        .def_property_readonly("factorized_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_ready;
            })
        .def_property_readonly("factorized_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_workspace_bytes;
            })
        .def_property_readonly("factorized_workspace_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_workspace_capacity_bytes;
            })
        .def_property_readonly("a1_blas_flatten_workspace_bytes",
            &MACEKokkos<Precision>::a1_blas_flatten_workspace_bytes)
        .def_property_readonly("a1_host_blocked_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.a1_host_blocked_forward_launch_count;
            })
        .def_property_readonly("a1_host_blocked_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.a1_host_blocked_reverse_launch_count;
            })
        .def_property_readonly("a1_host_block_nodes_used",
            [] (const MACEKokkos<Precision>& self) {
                return self.a1_host_block_nodes_used;
            })
        .def_property_readonly("a1_host_blocked_scratch_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.a1_host_blocked_scratch_bytes;
            })
        .def_property_readonly("factorized_schedule_build_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_schedule_build_count;
            })
        .def_property_readonly("factorized_schedule_entries",
            [] (const MACEKokkos<Precision>& self) {
                return std::max(
                    self.execution_source_edges.size(),
                    self.execution_direct_source_edges.size());
            })
        .def_property_readonly("factorized_schedule_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_schedule_bytes;
            })
        .def_property_readonly("factorized_prepared_r1_metadata_bytes",
            &MACEKokkos<Precision>::factorized_prepared_r1_metadata_bytes)
        .def_property_readonly(
            "factorized_prepared_r1_metadata_capacity_bytes",
            &MACEKokkos<Precision>::
                factorized_prepared_r1_metadata_capacity_bytes)
        .def_property_readonly("model_load_phase_ms",
            [] (const MACEKokkos<Precision>& self) {
                auto result = py::dict();
                for (std::size_t index=0;
                     index<self.model_load_phase_names.size(); ++index)
                    result[py::str(self.model_load_phase_names[index])] =
                        self.model_load_phase_ms[index];
                return result;
            })
        .def_property_readonly("factorized_graph_generation",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_prepared_graph_generation;
            })
        .def_property_readonly("factorized_prepared_graph_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_prepared_graph_count;
            })
        .def_property_readonly("factorized_graph_device_replacement_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_graph_device_replacement_count;
            })
        .def_property_readonly("factorized_graph_device_update_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_graph_device_update_count;
            })
        .def_property_readonly("factorized_graph_device_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_graph_device_capacity_bytes;
            })
        .def_property_readonly(
            "factorized_distributed_prefix_h1_allocation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_distributed_prefix_h1_allocation_count;
            })
        .def_property_readonly("factorized_prepared_evaluation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_prepared_evaluation_count;
            })
        .def_property_readonly("factorized_fallback_evaluation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_fallback_evaluation_count;
            })
        .def_property_readonly("factorized_topology_validation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_topology_validation_count;
            })
        .def_property_readonly("factorized_topology_validation_skip_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_topology_validation_skip_count;
            })
        .def_property_readonly("factorized_preparation_fence_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_preparation_fence_count;
            })
        .def_property_readonly("factorized_evaluation_fence_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_evaluation_fence_count;
            })
        .def_property_readonly("factorized_stage_fence_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_stage_fence_count;
            })
        .def_property_readonly("execution_geometry_capacity_edges",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_geometry_capacity_edges;
            })
        .def_property_readonly("execution_geometry_workspace_bytes",
            &MACEKokkos<Precision>::execution_geometry_workspace_bytes)
        .def_property_readonly("execution_geometry_allocation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_geometry_allocation_count;
            })
        .def_property_readonly("execution_geometry_copy_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_geometry_copy_count;
            })
        .def_property_readonly("execution_prepared_geometry_update_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_prepared_geometry_update_count;
            })
        .def_property_readonly("factorized_fractional_geometry_preparation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_fractional_geometry_preparation_count;
            })
        .def_property_readonly(
            "factorized_fractional_geometry_initialization_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_fractional_geometry_initialization_bytes;
            })
        .def_property_readonly("factorized_cell_update_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_cell_update_count;
            })
        .def_property_readonly("factorized_cell_update_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_cell_update_bytes;
            })
        .def_property_readonly("factorized_geometry_state_allocation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_geometry_state_allocation_count;
            })
        .def_property_readonly("execution_sphericart_initialization_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_sphericart_initialization_count;
            })
        .def_property_readonly("execution_sphericart_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_sphericart_launch_count;
            })
        .def_property_readonly("execution_sphericart_async_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_sphericart_async_launch_count;
            })
        .def_property_readonly("execution_direct_harmonic_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_direct_harmonic_launch_count;
            })
        .def_property_readonly("factorized_jit_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_jit_launch_count;
            })
        .def_property_readonly("factorized_jit_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_jit_forward_launch_count;
            })
        .def_property_readonly("factorized_jit_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_jit_reverse_launch_count;
            })
        .def_property_readonly(
            "factorized_jit_prepared_r1_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_jit_prepared_r1_reverse_launch_count;
            })
        .def_property_readonly("factorized_custom_blas_launch_count",
            &MACEKokkos<Precision>::factorized_custom_blas_launch_count)
        .def_property_readonly("batched_a1_blas_launch_count",
            &MACEKokkos<Precision>::batched_a1_blas_launch_count)
        .def_property_readonly("admits_batched_a1_blas",
            &MACEKokkos<Precision>::admits_batched_a1_blas)
        .def_property_readonly("m1_device_terms_launch_count",
            &MACEKokkos<Precision>::m1_device_terms_launch_count)
        .def_property_readonly("admits_m1_device_terms",
            &MACEKokkos<Precision>::admits_m1_device_terms)
        .def_property_readonly("device_h2_stage_launch_count",
            &MACEKokkos<Precision>::device_h2_stage_launch_count)
        .def_property_readonly("admits_device_h2_stages",
            &MACEKokkos<Precision>::admits_device_h2_stages)
        .def_property_readonly("factorized_blas_stream_bind_count",
            &MACEKokkos<Precision>::factorized_blas_stream_bind_count)
        .def_property_readonly(
            "factorized_cuda_small_gemm_planned_descriptor_count",
            &MACEKokkos<Precision>::
                factorized_cuda_small_gemm_planned_descriptor_count)
        .def_property_readonly("factorized_cuda_small_gemm_custom_launch_count",
            &MACEKokkos<Precision>::factorized_cuda_small_gemm_custom_launch_count)
        .def_property_readonly(
            "factorized_cuda_small_gemm_cublas_fallback_descriptor_count",
            &MACEKokkos<Precision>::
                factorized_cuda_small_gemm_cublas_fallback_descriptor_count)
        .def_property_readonly(
            "factorized_cuda_small_gemm_cublas_fallback_call_count",
            &MACEKokkos<Precision>::
                factorized_cuda_small_gemm_cublas_fallback_call_count)
        .def_property_readonly("factorized_cuda_small_gemm_backend",
            &MACEKokkos<Precision>::factorized_cuda_small_gemm_backend)
        .def_property_readonly("factorized_last_graph_prepare_ms",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_last_graph_prepare_ms;
            })
        .def_property_readonly("factorized_last_evaluation_ms",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_last_evaluation_ms;
            })
        .def_property_readonly("factorized_source_owned_reverse",
            [] (const MACEKokkos<Precision>& self) {
                return uses_prepared_execution(self.streamed_edges)
                    && self.factorized_schedule_build_count > 0;
            })
        .def_property_readonly("standard_r0_module_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_module_ready;
            })
        .def_property_readonly("standard_r0_module_fallback_reason",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_module_fallback_reason;
            })
        .def_property_readonly("standard_r0_module_id",
            &MACEKokkos<Precision>::standard_r0_module_id)
        .def_property_readonly("standard_r0_module_revision",
            &MACEKokkos<Precision>::standard_r0_module_revision)
        .def_property_readonly("standard_r0_executor",
            &MACEKokkos<Precision>::standard_r0_executor_name)
        .def_property_readonly("standard_r0_selected_executor",
            &MACEKokkos<Precision>::standard_r0_selected_executor_name)
        .def_property_readonly("direct_foundation_requested",
            &MACEKokkos<Precision>::direct_foundation_requested)
        .def_property_readonly("direct_foundation_pipeline_requested",
            &MACEKokkos<Precision>::direct_foundation_pipeline_requested)
        .def_property_readonly("foundation_pipeline_ready",
            &MACEKokkos<Precision>::foundation_pipeline_ready)
        .def_property_readonly("foundation_pipeline_report",
            &MACEKokkos<Precision>::foundation_pipeline_report)
        .def_property_readonly("standard_m0_module_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_ready;
            })
        .def_property_readonly("standard_m0_has_model_contract",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_has_model_contract;
            })
        .def_property_readonly("standard_m0_model_structure_fingerprint",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_model_structure_fingerprint;
            })
        .def_property_readonly("standard_m0_module_fallback_reason",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_fallback_reason;
            })
        .def_property_readonly("standard_m0_module_id",
            &MACEKokkos<Precision>::standard_m0_module_id)
        .def_property_readonly("standard_m0_module_revision",
            &MACEKokkos<Precision>::standard_m0_module_revision)
        .def_property_readonly("standard_m0_executor",
            &MACEKokkos<Precision>::standard_m0_executor_name)
        .def_property_readonly("standard_m0_selected_executor",
            &MACEKokkos<Precision>::standard_m0_selected_executor_name)
        .def_property_readonly("r0_implementation",
            &MACEKokkos<Precision>::r0_implementation_name)
        .def_property_readonly("_r0_loader_implementation",
            &MACEKokkos<Precision>::r0_loader_implementation_name)
        .def_property_readonly("r0_backend",
            &MACEKokkos<Precision>::r0_backend_name)
        .def_property_readonly("r0_artifact_origin",
            [] (const MACEKokkos<Precision>& self) -> py::object {
                const auto origin = self.r0_artifact_origin_name();
                return origin.empty() ? py::none() : py::cast(origin);
            })
        .def_property_readonly("r0_schedule",
            &MACEKokkos<Precision>::r0_schedule_name)
        .def_property_readonly("r0_profile",
            &MACEKokkos<Precision>::r0_profile_name)
        .def_property_readonly("m0_implementation",
            &MACEKokkos<Precision>::m0_implementation_name)
        .def_property_readonly("r0_module_id",
            &MACEKokkos<Precision>::r0_selected_module_id)
        .def_property_readonly("m0_module_id",
            &MACEKokkos<Precision>::m0_selected_module_id)
        .def_property_readonly("r0_supports_low_memory",
            &MACEKokkos<Precision>::r0_supports_low_memory)
        .def_property_readonly("m0_supports_low_memory",
            &MACEKokkos<Precision>::m0_supports_low_memory)
        .def_property_readonly("standard_m0_module_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_forward_launch_count;
            })
        .def_property_readonly("m0_module_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_forward_launch_count;
            })
        .def_property_readonly("standard_m0_module_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_reverse_launch_count;
            })
        .def_property_readonly("m0_module_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_module_reverse_launch_count;
            })
        .def_property_readonly("standard_m0_input_scale_adjoint_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_input_scale_adjoint_launch_count;
            })
        .def_property_readonly("m0_input_scale_adjoint_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_m0_input_scale_adjoint_launch_count;
            })
        .def_property_readonly("standard_m0_poly_values_active_bytes",
            &MACEKokkos<Precision>::standard_m0_poly_values_active_bytes)
        .def_property_readonly("standard_m0_poly_values_capacity_bytes",
            &MACEKokkos<Precision>::standard_m0_poly_values_capacity_bytes)
        .def_property_readonly("standard_m0_poly_adjoints_active_bytes",
            &MACEKokkos<Precision>::standard_m0_poly_adjoints_active_bytes)
        .def_property_readonly("standard_m0_poly_adjoints_capacity_bytes",
            &MACEKokkos<Precision>::standard_m0_poly_adjoints_capacity_bytes)
        .def_property_readonly("standard_r0_has_model_contract",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_has_model_contract;
            })
        .def_property_readonly("standard_r0_model_contract_fingerprint",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_model_contract_fingerprint;
            })
        .def_property_readonly("standard_r0_model_semantic_fingerprint",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_model_semantic_fingerprint;
            })
        .def_property_readonly("standard_r0_module_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_module_launch_count;
            })
        .def_property_readonly("standard_r0_prepared_forward_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_prepared_forward_launch_count;
            })
        .def_property_readonly(
            "standard_r0_prepared_coordinate_reverse_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_prepared_coordinate_reverse_launch_count;
            })
        .def_property_readonly("r0_module_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_module_launch_count;
            })
        .def_property_readonly("r0_device_module_launch_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.r0_device_module_launch_count;
            })
        .def_property_readonly("standard_r0_density_scale_fused",
            [] (const MACEKokkos<Precision>& self) {
                return self.standard_r0_density_scale_fused;
            })
        .def_property_readonly("standard_r0_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*(self.R0.size()+self.R0_deriv.size())
                    +sizeof(double)*(self.A0_spline_values.size()
                        +self.A0_spline_derivs.size()
                        +self.standard_r0_density_state.size());
            })
        .def_property_readonly("execution_unified_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_workspace_bytes
                    +sizeof(Precision)*(self.R0.size()+self.R0_deriv.size())
                    +sizeof(double)*(self.A0_spline_values.size()
                        +self.A0_spline_derivs.size()
                        +self.standard_r0_density_state.size());
            })
        .def_property_readonly(
            "factorized_source_strategy",
            &MACEKokkos<Precision>::factorized_source_strategy_name)
        .def_property_readonly(
            "factorized_execution_strategy",
            &MACEKokkos<Precision>::factorized_execution_strategy_name)
        .def_property_readonly(
            "factorized_execution_profile",
            &MACEKokkos<Precision>::factorized_execution_profile_name)
        .def_property_readonly(
            "factorized_derivative_signature",
            &MACEKokkos<Precision>::factorized_derivative_signature_name)
        .def_property_readonly("factorized_selected_direct_forward_executor",
            &MACEKokkos<Precision>::factorized_selected_direct_forward_executor_name)
        .def_property_readonly("factorized_selected_direct_reverse_executor",
            &MACEKokkos<Precision>::factorized_selected_direct_reverse_executor_name)
        .def_property_readonly("factorized_jit_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.jit_host_plugin_ready()
                    || self.jit_device_plugin_ready();
            })
        .def_property_readonly("factorized_jit_artifact_id",
            &MACEKokkos<Precision>::factorized_jit_artifact_id)
        .def_property_readonly("factorized_jit_contract_fingerprint",
            &MACEKokkos<Precision>::factorized_jit_contract_fingerprint)
        .def_property_readonly("execution_phi1r_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*self.Phi1r.size();
            })
        .def_property_readonly("execution_phi1r_active_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.use_factorized_direct_inference()
                    ? std::size_t(0)
                    : sizeof(Precision)*self.Phi1r.size();
            })
        .def_property_readonly("execution_phi1_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*self.Phi1.size();
            })
        .def_property_readonly("execution_dphi1r_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*self.dPhi1r.size();
            })
        .def_property_readonly("execution_dphi1r_active_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.use_factorized_direct_inference()
                    ? std::size_t(0)
                    : sizeof(Precision)*self.dPhi1r.size();
            })
        .def_property_readonly("execution_dphi1_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*self.dPhi1.size();
            })
        .def_property_readonly(
            "factorized_reverse_cache_policy",
            &MACEKokkos<Precision>::factorized_reverse_cache_policy_name)
        .def_property_readonly(
            "factorized_selected_reverse_cache_policy",
            &MACEKokkos<Precision>::factorized_selected_reverse_cache_policy_name)
        .def_property_readonly(
            "factorized_retained_reverse_groups",
            &MACEKokkos<Precision>::factorized_retained_reverse_groups)
        .def_property_readonly(
            "factorized_recomputed_reverse_groups",
            &MACEKokkos<Precision>::factorized_recomputed_reverse_groups)
        .def_property_readonly("factorized_planner_budget_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_planner_budget_bytes;
            })
        .def_property_readonly("factorized_reverse_group_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_reverse_group_workspace_bytes;
            })
        .def_property_readonly("factorized_planned_coupling_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_planned_coupling_workspace_bytes;
            })
        .def_property_readonly("factorized_forward_coupling_workspace_bytes",
            &MACEKokkos<Precision>::factorized_forward_coupling_workspace_bytes)
        .def_property_readonly("factorized_reverse_coupling_workspace_bytes",
            &MACEKokkos<Precision>::factorized_reverse_coupling_workspace_bytes)
        .def_property_readonly("factorized_has_model_contract",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_has_model_contract;
            })
        .def_property_readonly("factorized_model_payload_verified",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_model_payload_verified;
            })
        .def_property_readonly("factorized_model_payload_fallback_reason",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_model_payload_fallback_reason;
            })
        .def_property_readonly("factorized_model_contract_fingerprint",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_model_contract_fingerprint;
            })
        .def_property_readonly("factorized_model_semantic_fingerprint",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_model_semantic_fingerprint;
            })
        .def_property_readonly("factorized_observer_enabled",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_observer_enabled;
            })
        .def_property_readonly("factorized_observer_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_observer_ready;
            })
        .def_property_readonly("factorized_observer_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_observer_bytes;
            })
        .def_property_readonly("execution_parameter_gradients_enabled",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_parameter_gradients_enabled;
            })
        .def_property_readonly("execution_parameter_gradients_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_parameter_gradients_ready;
            })
        .def_property_readonly("execution_parameter_gradients_result_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_parameter_gradients_result_bytes;
            })
        .def_property_readonly("execution_parameter_gradients_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_parameter_gradients_workspace_bytes;
            })
        .def_property_readonly("execution_parameter_gradient_replay",
            [] (const MACEKokkos<Precision>& self) {
                return self.execution_parameter_gradient_replay;
            })
        .def("_staged_training_state",
            [] (const MACEKokkos<Precision>& self, bool readout_only) {
                if (self.use_foundation_adjoint_reuse()
                        || self.foundation_pipeline_tiled_plan_active
                        || !self.foundation_pipeline_modules[0])
                    throw std::invalid_argument(
                        "Staged training requires full retention on an untiled walk.");
                py::dict result;
                const auto snapshot = [&](const char* name, const auto& view) {
                    using T = typename std::decay_t<decltype(view)>::non_const_value_type;
                    py::array_t<T> values(view.size());
                    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
                        host(values.mutable_data(), view.size());
                    Kokkos::deep_copy(host, view);
                    result[name] = values;
                };
                snapshot("rows", self.foundation_pipeline_row_to_node);
                snapshot("m0", self.foundation_pipeline_m0);
                snapshot("m1", self.foundation_pipeline_m1);
                if (!readout_only) {
                    snapshot("a0", self.foundation_pipeline_a0);
                    snapshot("a1", self.foundation_pipeline_a1);
                    snapshot("inverse0", self.foundation_pipeline_inverse_density0);
                    snapshot("inverse1", self.foundation_pipeline_inverse_density1);
                    snapshot("m0_adj", self.foundation_pipeline_m0_adj);
                    snapshot("scalar_adj", self.foundation_pipeline_m0_scalar_adj);
                    snapshot("m1_adj", self.foundation_pipeline_m1_adj);
                    snapshot("h1_adj", self.foundation_pipeline_h1_adj);
                    snapshot("phi1", self.foundation_pipeline_phi1);
                    snapshot("a1_adj", self.foundation_pipeline_a1_adj);
                }
                return result;
            })
        .def("_update_staged_training_tables",
            [] (MACEKokkos<Precision>& self, const py::dict& tables) {
                if (!self.foundation_pipeline_modules[0])
                    throw std::invalid_argument("Staged training requires a loaded bundle.");
                // Validate the entire update before modifying any live view.
                std::vector<std::function<void()>> uploads;
                const auto bind = [&](const std::string& name, const auto& view) {
                    using T = typename std::decay_t<decltype(view)>::non_const_value_type;
                    using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
                    auto values = tables[py::str(name)].cast<Array>();
                    if (static_cast<std::size_t>(values.size()) != view.size()
                            || !view.span_is_contiguous()
                            || !std::all_of(values.data(), values.data()+values.size(),
                                [](T value) { return std::isfinite(value); }))
                        throw std::invalid_argument("Invalid staged training table " + name);
                    uploads.emplace_back([values, view] {
                        Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
                            host(values.data(), view.size());
                        Kokkos::View<T*, Kokkos::MemoryUnmanaged>
                            target(view.data(), view.size());
                        Kokkos::deep_copy(target, host);
                    });
                };
                bind("linear", self.foundation_pipeline_readout_m0);
                bind("hidden", self.foundation_pipeline_readout_hidden_m0);
                bind("second", self.foundation_pipeline_readout_m1);
                bind("last", self.foundation_pipeline_readout_last);
                if (tables.contains("M0")) {
                    bind("M0", self.foundation_pipeline_m0_weights);
                    bind("M1", self.foundation_pipeline_m1_weights);
                    bind("H1", self.H1_weights);
                    bind("H1_T", self.H1_weights_trans);
                    for (int l=0; l<=self.l_max; ++l) {
                        bind("A1."+std::to_string(l), self.A1_weights(l));
                        bind("A1_T."+std::to_string(l), self.A1_weights_trans(l));
                    }
                }
                for (auto& upload : uploads)
                    upload();
            })
        .def("_staged_training_init",
            [] (MACEKokkos<Precision>& self,
                py::array_t<double, py::array::c_style | py::array::forcecast> full_params) {
                const auto info = full_params.request();
                const std::span<const double> span(
                    static_cast<const double*>(info.ptr),
                    static_cast<std::size_t>(info.size));
                py::gil_scoped_release release;
                self.staged_training_init(span);
            })
        .def("_staged_training_sync_weights",
            [] (MACEKokkos<Precision>& self,
                py::array_t<double, py::array::c_style | py::array::forcecast> flat_params,
                bool readout_only) {
                const auto info = flat_params.request();
                const std::span<const double> span(
                    static_cast<const double*>(info.ptr),
                    static_cast<std::size_t>(info.size));
                py::gil_scoped_release release;
                self.staged_training_sync_weights(span, readout_only);
            })
        .def("_staged_training_zero_gradients",
            [] (MACEKokkos<Precision>& self, bool readout_only) {
                py::gil_scoped_release release;
                self.staged_training_zero_gradients(readout_only);
            })
        .def("_staged_training_accumulate_gradients",
            [] (MACEKokkos<Precision>& self,
                bool readout_only,
                py::array_t<double, py::array::c_style | py::array::forcecast> struct_seeds,
                py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> atom_offsets,
                double scale) {
                const auto s_info = struct_seeds.request();
                const auto o_info = atom_offsets.request();
                const std::span<const double> s_span(
                    static_cast<const double*>(s_info.ptr),
                    static_cast<std::size_t>(s_info.size));
                const std::span<const std::int64_t> o_span(
                    static_cast<const std::int64_t*>(o_info.ptr),
                    static_cast<std::size_t>(o_info.size));
                py::gil_scoped_release release;
                self.staged_training_accumulate_gradients(
                    readout_only, s_span, o_span, scale);
            })
        .def("_staged_training_read_gradients",
            [] (MACEKokkos<Precision>& self, bool readout_only, std::size_t count) {
                py::array_t<double> out(static_cast<py::ssize_t>(count));
                const std::span<double> out_span(out.mutable_data(), count);
                {
                    py::gil_scoped_release release;
                    self.staged_training_read_gradients(readout_only, out_span);
                }
                return out;
            })
        .def("_staged_training_read_params",
            [] (MACEKokkos<Precision>& self, bool readout_only,
                py::array_t<double, py::array::c_style> out) {
                const auto info = out.request();
                const std::span<double> out_span(
                    static_cast<double*>(info.ptr),
                    static_cast<std::size_t>(info.size));
                py::gil_scoped_release release;
                self.staged_training_read_params(readout_only, out_span);
            })
        .def("_staged_training_reset_optimizer_state",
            [] (MACEKokkos<Precision>& self) {
                py::gil_scoped_release release;
                self.staged_training_reset_optimizer_state();
            })
        .def("_staged_training_set_optimizer_buffer",
            [] (MACEKokkos<Precision>& self, const std::string& state_name,
                py::array_t<double, py::array::c_style | py::array::forcecast> values) {
                const auto info = values.request();
                const std::span<const double> span(
                    static_cast<const double*>(info.ptr),
                    static_cast<std::size_t>(info.size));
                py::gil_scoped_release release;
                self.staged_training_set_optimizer_buffer(state_name, span);
            })
        .def("_staged_training_get_optimizer_buffer",
            [] (MACEKokkos<Precision>& self, const std::string& state_name,
                py::array_t<double, py::array::c_style> out) {
                const auto info = out.request();
                const std::span<double> span(
                    static_cast<double*>(info.ptr),
                    static_cast<std::size_t>(info.size));
                py::gil_scoped_release release;
                self.staged_training_get_optimizer_buffer(state_name, span);
            })
        .def("_staged_training_device_optimizer_step",
            [] (MACEKokkos<Precision>& self,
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
                double clip_norm) {
                py::gil_scoped_release release;
                return self.staged_training_device_optimizer_step(
                    optimizer, readout_only, slices, step_count,
                    beta1, beta2, epsilon, amsgrad,
                    momentum_coeff, nesterov, clip_norm);
            })
        .def("set_execution_parameter_gradients",
            [] (MACEKokkos<Precision>& self,
                const bool enabled,
                const std::size_t max_bytes) {
                self.set_execution_parameter_gradients(enabled, max_bytes);
            },
            py::arg("enabled"),
            py::arg("max_bytes") = std::size_t(256)*1024*1024)
        .def("set_execution_parameter_gradient_replay",
            [] (MACEKokkos<Precision>& self, const std::string& mode) {
                self.set_execution_parameter_gradient_replay(mode);
            },
            py::arg("mode"))
        .def("execution_parameter_gradients",
            [] (const MACEKokkos<Precision>& self) {
                const auto double_array = [] (const std::vector<double>& values) {
                    py::array_t<double> result(values.size());
                    std::copy(values.begin(), values.end(), result.mutable_data());
                    return result;
                };
                py::dict result;
                result["schema"] = "symmetrix.execution.parameter-gradients";
                result["version"] = 1;
                result["enabled"] = self.execution_parameter_gradients_enabled;
                result["ready"] = self.execution_parameter_gradients_ready;
                result["result_bytes"] =
                    self.execution_parameter_gradients_result_bytes;
                result["workspace_bytes"] =
                    self.execution_parameter_gradients_workspace_bytes;
                result["max_bytes"] = self.execution_parameter_gradients_max_bytes;
                result["owner"] = "parameter-element,receiver-order";
                result["dtype"] = "float64";
                // The staged route replays the retained slabs of the
                // foundation walk and chains through its table fold, so its
                // declared parameterization and coverage differ from the
                // whole-module host replay over the compact checkpoint.
                if (self.direct_foundation_pipeline_enabled) {
                    result["parameterization"] = "staged-table-fold-v1";
                    result["coverage"] = "staged-reverse-pass-replay";
                    result["source_checkpoint_mapping"] =
                        "R0-A0-H0-A1-R1-staged-table-fold";
                } else {
                    result["parameterization"] = "extracted-compact-v2";
                    result["coverage"] = "two-interaction-execution-replay";
                    result["source_checkpoint_mapping"] =
                        "compact-radial-exact;H0-A0-runtime-fused";
                }
                py::dict phase_times_ms;
                phase_times_ms["r1"] =
                    self.execution_parameter_gradients_r1_ms;
                phase_times_ms["r0"] =
                    self.execution_parameter_gradients_r0_ms;
                phase_times_ms["density"] =
                    self.execution_parameter_gradients_density_ms;
                result["phase_times_ms"] = std::move(phase_times_ms);
                py::dict worker_counts;
                worker_counts["r1"] =
                    self.execution_parameter_gradients_r1_workers;
                worker_counts["r0"] =
                    self.execution_parameter_gradients_r0_workers;
                result["worker_counts"] = std::move(worker_counts);
                py::list groups;
                for (const auto& source : self.execution_parameter_gradient_groups) {
                    py::dict group;
                    group["name"] = source.name;
                    group["layout"] = source.layout;
                    group["shape"] = source.shape;
                    group["values"] = double_array(source.values);
                    groups.append(std::move(group));
                }
                result["groups"] = std::move(groups);
                return result;
            })
        .def("execution_parameter_gradient_group",
            [] (const MACEKokkos<Precision>& self,
                const std::string& name) {
                const auto found = std::find_if(
                    self.execution_parameter_gradient_groups.begin(),
                    self.execution_parameter_gradient_groups.end(),
                    [&] (const ExecutionParameterGradientGroup& candidate) {
                        return candidate.name == name;
                    });
                if (found == self.execution_parameter_gradient_groups.end()) {
                    if (self.direct_foundation_pipeline_enabled) {
                        if (self.execution_parameter_gradient_groups
                                .empty()) {
                            // The setter refused this route before any
                            // group was built (the MACELES route), so
                            // name the route instead of rendering an
                            // empty served set.
                            if (self.has_les_section)
                                throw std::invalid_argument(
                                    "Foundation pipeline evaluation does "
                                    "not support parameter gradients on "
                                    "the MACELES route.");
                        } else {
                            std::string served;
                            for (const auto& group :
                                    self.execution_parameter_gradient_groups) {
                                if (!served.empty())
                                    served += ", ";
                                served += "'"+group.name+"'";
                            }
                            throw std::invalid_argument(
                                "The staged foundation route serves the "
                                "parameter-gradient groups "+served
                                +" only; '"+name+"' is refused.");
                        }
                    }
                    throw std::runtime_error(
                        "Execution parameter-gradient group is missing: "
                        +name+".");
                }
                const auto double_array = [] (const std::vector<double>& values) {
                    py::array_t<double> result(values.size());
                    std::copy(values.begin(), values.end(), result.mutable_data());
                    return result;
                };
                py::dict group;
                group["name"] = found->name;
                group["layout"] = found->layout;
                group["shape"] = found->shape;
                group["values"] = double_array(found->values);
                return group;
            },
            py::arg("name"),
            "Return one published parameter-gradient group by name; the "
            "staged foundation route refuses every unserved group by name.")

        .def("_set_factorized_observer",
            [] (MACEKokkos<Precision>& self,
                const bool enabled,
                const std::size_t max_bytes) {
                self.set_factorized_observer(enabled, max_bytes);
            },
            py::arg("enabled"),
            py::arg("max_bytes") = std::size_t(256)*1024*1024)
        .def("_factorized_observer",
            [] (const MACEKokkos<Precision>& self) {
                const auto precision_array = [] (
                    const std::vector<Precision>& values) {
                    py::array_t<Precision> result(values.size());
                    std::copy(values.begin(), values.end(), result.mutable_data());
                    return result;
                };
                const auto double_array = [] (const std::vector<double>& values) {
                    py::array_t<double> result(values.size());
                    std::copy(values.begin(), values.end(), result.mutable_data());
                    return result;
                };
                py::dict result;
                result["enabled"] = self.factorized_observer_enabled;
                result["ready"] = self.factorized_observer_ready;
                result["bytes"] = self.factorized_observer_bytes;
                result["max_bytes"] = self.factorized_observer_max_bytes;
                result["num_nodes"] = self.factorized_observer_num_nodes;
                result["num_edges"] = self.factorized_observer_num_edges;
                result["embedding"] = self.factorized_embedding_width;
                result["channels"] = self.num_channels;
                result["state_layout"] =
                    "node,component,path,embedding,channel";
                py::list groups;
                for (int l=0; l<=self.l_max; ++l) {
                    const int components = 2*l+1;
                    const int paths = self.execution_group_path_offsets_host.empty()
                        ? 0 : self.execution_group_path_offsets_host[l+1]
                            -self.execution_group_path_offsets_host[l];
                    py::dict group;
                    group["l"] = l;
                    group["shape"] = py::make_tuple(
                        self.factorized_observer_num_nodes, components, paths,
                        self.factorized_embedding_width, self.num_channels);
                    if (l < static_cast<int>(self.factorized_observer_state.size())) {
                        group["state"] = precision_array(
                            self.factorized_observer_state[l]);
                        group["state_adjoint"] =
                            precision_array(
                                self.factorized_observer_state_adjoint[l]);
                    } else {
                        group["state"] = py::array_t<Precision>(0);
                        group["state_adjoint"] = py::array_t<Precision>(0);
                    }
                    groups.append(std::move(group));
                }
                result["groups"] = std::move(groups);
                result["output_layout"] = "node,harmonic,channel";
                result["output_shape"] = py::make_tuple(
                    self.factorized_observer_num_nodes,
                    self.num_lm, self.num_channels);
                result["output"] = precision_array(
                    self.factorized_observer_output);
                result["output_adjoint"] =
                    precision_array(self.factorized_observer_output_adjoint);
                result["r0_output_layout"] = "node,harmonic,channel";
                result["r0_output_shape"] = py::make_tuple(
                    self.factorized_observer_num_nodes,
                    self.num_lm, self.num_channels);
                result["r0_output"] = precision_array(
                    self.standard_r0_observer_output);
                result["r0_output_adjoint"] = precision_array(
                    self.standard_r0_observer_output_adjoint);
                result["source_h1_delta_layout"] =
                    "source,harmonic,channel";
                result["source_h1_delta_shape"] = py::make_tuple(
                    self.factorized_observer_num_nodes,
                    self.num_LM, self.num_channels);
                result["source_h1_delta"] =
                    precision_array(self.factorized_observer_source_h1_delta);
                result["directed_edge_force_delta_layout"] =
                    "directed_edge,cartesian";
                result["directed_edge_force_delta_shape"] = py::make_tuple(
                    self.factorized_observer_num_edges, 3);
                result["directed_edge_force_delta"] =
                    double_array(self.factorized_observer_directed_force_delta);
                result["r0_directed_edge_force_delta_layout"] =
                    "directed_edge,cartesian";
                result["r0_directed_edge_force_delta_shape"] = py::make_tuple(
                    self.factorized_observer_num_edges, 3);
                result["r0_directed_edge_force_delta"] =
                    double_array(self.standard_r0_observer_directed_force_delta);
                return result;
            })
        .def("_capture_foundation_pipeline_observer",
            [] (MACEKokkos<Precision>& self, const py::list& fields) {
                std::vector<
                    typename MACEKokkos<Precision>::FoundationObserverField>
                    captured;
                captured.reserve(fields.size());
                for (const auto& item : fields) {
                    const py::sequence entry = item.cast<py::sequence>();
                    typename MACEKokkos<Precision>::FoundationObserverField
                        field;
                    field.name = entry[0].cast<std::string>();
                    for (const auto& extent : entry[1].cast<py::sequence>())
                        field.shape.push_back(extent.cast<std::size_t>());
                    const auto array = entry[2].cast<py::array_t<Precision,
                        py::array::c_style | py::array::forcecast>>();
                    field.values.assign(
                        array.data(), array.data()+array.size());
                    captured.push_back(std::move(field));
                }
                self.capture_foundation_pipeline_observer(std::move(captured));
            },
            py::arg("fields"),
            "Copy the staged walk's retained fields into evaluator-owned storage.")
        .def_property_readonly("foundation_pipeline_observer",
            [] (const MACEKokkos<Precision>& self) {
                py::dict result;
                for (const auto& field :
                        self.foundation_pipeline_observer_fields) {
                    py::dict entry;
                    py::tuple shape(field.shape.size());
                    for (std::size_t index=0; index<field.shape.size(); ++index)
                        shape[index] = field.shape[index];
                    entry["shape"] = std::move(shape);
                    entry["ready"] = field.ready;
                    entry["bytes"] = field.bytes;
                    py::array_t<Precision> array(field.values.size());
                    std::copy(field.values.begin(), field.values.end(),
                        array.mutable_data());
                    entry["array"] = std::move(array);
                    result[py::str(field.name)] = std::move(entry);
                }
                return result;
            })
        .def_property_readonly("factorized_radial_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_radial_workspace_bytes;
            })
        .def_property_readonly("factorized_arena_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return sizeof(Precision)*self.factorized_workspace_arena.size();
            })
        .def_property_readonly("factorized_arena_allocation_count",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_arena_allocation_count;
            })
        .def_property_readonly("factorized_coupling_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_coupling_workspace_bytes;
            })
        .def_property_readonly("factorized_coupling_capacity_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_coupling_capacity_bytes;
            })
        .def_property_readonly("factorized_compact_workspace_bytes",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_compact_workspace_bytes;
            })
        .def_property_readonly("factorized_tiled_ready",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_tiled_ready;
            })
        .def_property_readonly("factorized_chunk_size",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_chunk_size;
            })
        .def_property_readonly("factorized_default_chunk_size",
            [] (const MACEKokkos<Precision>&) {
                return MACEKokkos<Precision>::factorized_default_chunk_size;
            })
        .def_property_readonly("factorized_tile_selection_reason",
            [] (const MACEKokkos<Precision>& self) {
                return self.factorized_tile_selection_reason;
            })
        .def("_set_factorized_source_strategy",
            &MACEKokkos<Precision>::set_factorized_source_strategy)
        .def("_set_factorized_reverse_cache_policy",
            &MACEKokkos<Precision>::set_factorized_reverse_cache_policy)
        .def("_set_factorized_planner_budget_bytes",
            &MACEKokkos<Precision>::set_factorized_planner_budget_bytes)
        .def("_set_alchemical_weights",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t graph_generation,
                    ContiguousDoubleArray node_weights,
                    ContiguousDoubleArray edge_weights) {
                if (node_weights.ndim() != 1 || edge_weights.ndim() != 1)
                    throw std::invalid_argument(
                        "Alchemical coefficient arrays must be one-dimensional.");
                self.set_alchemical_weights(
                    graph_generation,
                    std::span<const double>(node_weights.data(), node_weights.size()),
                    std::span<const double>(edge_weights.data(), edge_weights.size()));
            },
            py::arg("graph_generation"), py::arg("node_weights"),
            py::arg("edge_weights"))
        .def("_clear_alchemical_weights",
            &MACEKokkos<Precision>::clear_alchemical_weights)
        .def_property_readonly("alchemical_weights_active",
            &MACEKokkos<Precision>::alchemical_weights_active)
        .def("_prepare_factorized_graph",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    const py::object& num_receivers_request,
                    const py::object& receiver_feature_indices_request,
                    const py::object& feature_types_request) {
                if (num_receivers_request.is_none()
                    && receiver_feature_indices_request.is_none()
                    && feature_types_request.is_none()) {
                    if (self.direct_foundation_pipeline_requested()) {
                        if (num_nodes < 0
                            || node_types.size() != static_cast<std::size_t>(num_nodes)
                            || num_neigh.size() != static_cast<std::size_t>(num_nodes)
                            || neigh_indices.size() != neigh_types.size())
                            throw std::invalid_argument(
                                "Foundation pipeline graph extents are inconsistent.");
                        for (py::ssize_t edge=0; edge<neigh_indices.size(); ++edge) {
                            const int source = neigh_indices.data()[edge];
                            if (source < 0 || source >= num_nodes
                                || neigh_types.data()[edge] != node_types.data()[source])
                                throw std::invalid_argument(
                                    "Foundation pipeline neighbor types must match source feature types.");
                        }
                    }
                    prepare_active_types(self, node_types, neigh_types);
                    return self.prepare_factorized_graph(
                        num_nodes,
                        std::span<const int>(node_types.data(), node_types.size()),
                        std::span<const int>(num_neigh.data(), num_neigh.size()),
                        std::span<const int>(
                            neigh_indices.data(), neigh_indices.size()),
                        std::span<const int>(neigh_types.data(), neigh_types.size()));
                }
                // Partial-receiver form (the single-rank distributed shape):
                // num_nodes is the feature-node count, receivers are a subset
                // given in receiver-row order, and the native overload owns
                // every index, uniqueness, and type-agreement check.
                const char* missing = nullptr;
                if (num_receivers_request.is_none())
                    missing = "num_receivers";
                else if (receiver_feature_indices_request.is_none())
                    missing = "receiver_feature_indices";
                else if (feature_types_request.is_none())
                    missing = "feature_types";
                if (missing != nullptr)
                    throw std::invalid_argument(std::string(
                        "Prepared Execution R1 partial graph requires num_receivers, "
                        "receiver_feature_indices, and feature_types together; ")
                        + missing + " is missing.");
                if (!py::isinstance<py::int_>(num_receivers_request))
                    throw std::invalid_argument("num_receivers must be an integer.");
                const int num_receivers = num_receivers_request.cast<int>();
                const auto one_dimensional = [] (
                        const py::object& request, const char* name) {
                    if (!py::isinstance<py::buffer>(request))
                        throw std::invalid_argument(
                            std::string(name) + " must be an integer array.");
                    const auto array = request.cast<ContiguousIntArray>();
                    if (array.ndim() != 1)
                        throw std::invalid_argument(
                            std::string(name) + " must be one-dimensional.");
                    return array;
                };
                const auto receiver_feature_indices = one_dimensional(
                    receiver_feature_indices_request, "receiver_feature_indices");
                const auto feature_types = one_dimensional(
                    feature_types_request, "feature_types");
                if (num_nodes < 0 || num_receivers < 0 || num_receivers > num_nodes)
                    throw std::invalid_argument(
                        "num_receivers must satisfy 0 <= num_receivers <= num_nodes.");
                if (receiver_feature_indices.size()
                    != static_cast<std::size_t>(num_receivers))
                    throw std::invalid_argument(
                        "receiver_feature_indices must hold num_receivers entries.");
                if (node_types.size() != static_cast<std::size_t>(num_receivers)
                    || num_neigh.size() != static_cast<std::size_t>(num_receivers))
                    throw std::invalid_argument(
                        "node_types and num_neigh must hold num_receivers entries.");
                if (feature_types.size() != static_cast<std::size_t>(num_nodes))
                    throw std::invalid_argument(
                        "feature_types must hold num_nodes entries.");
                if (neigh_indices.size() != neigh_types.size())
                    throw std::invalid_argument(
                        "neigh_indices and neigh_types must have the same length.");
                if (self.direct_foundation_pipeline_requested())
                    for (py::ssize_t edge=0; edge<neigh_indices.size(); ++edge) {
                        const int source = neigh_indices.data()[edge];
                        if (source < 0 || source >= num_nodes
                            || neigh_types.data()[edge] != feature_types.data()[source])
                            throw std::invalid_argument(
                                "Foundation pipeline neighbor types must match source feature types.");
                    }
                // A rank that owns no receiver carries no receiver or
                // neighbor type of its own: its expanded distributed graph
                // holds one receiver row per local feature, so those features
                // are the types it activates. A graph with no rows at all has
                // none to activate and keeps whatever its last prepare
                // established, so an empty rank prepares cleanly instead of
                // refusing the compact radial cache.
                if (num_receivers == 0 && neigh_types.size() == 0) {
                    if (feature_types.size() != 0)
                        prepare_active_types(self, feature_types);
                } else {
                    prepare_active_types(self, node_types, neigh_types);
                }
                const auto generation = self.prepare_factorized_graph(
                    num_receivers,
                    num_nodes,
                    std::span<const int>(
                        receiver_feature_indices.data(),
                        receiver_feature_indices.size()),
                    std::span<const int>(node_types.data(), node_types.size()),
                    std::span<const int>(feature_types.data(), feature_types.size()),
                    std::span<const int>(num_neigh.data(), num_neigh.size()),
                    std::span<const int>(
                        neigh_indices.data(), neigh_indices.size()),
                    std::span<const int>(neigh_types.data(), neigh_types.size()));
                // The retained route indexes its rows by receiver order, so a
                // permuted receiver map would be evaluated against the wrong
                // feature rows. Tiled plans and the staged pipeline map rows
                // explicitly; every other caller keeps identity rows.
                if (!self.execution_receiver_feature_rows_identity
                    && !self.single_layer_tiled_plan_active
                    && !self.dual_layer_tiled_plan_active
                    && !self.direct_foundation_pipeline_requested()) {
                    self.invalidate_factorized_prepared_graph();
                    throw std::invalid_argument(
                        "Non-identity receiver feature indices require a tiled plan.");
                }
                return generation;
            },
            py::arg("num_nodes"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_indices"),
            py::arg("neigh_types"), py::kw_only(),
            py::arg("num_receivers") = py::none(),
            py::arg("receiver_feature_indices") = py::none(),
            py::arg("feature_types") = py::none())
        .def("_prepare_periodic_factorized_graph",
            [] (MACEKokkos<Precision>& self,
                    ContiguousIntArray node_types,
                    ContiguousDoubleArray positions,
                    ContiguousDoubleArray cell,
                    ContiguousDoubleArray inverse_cell,
                    const double neighbor_cutoff) {
                const auto [generation, num_edges] =
                    self.prepare_periodic_factorized_graph(
                        std::span<const int>(
                            node_types.data(), node_types.size()),
                        std::span<const double>(
                            positions.data(), positions.size()),
                        std::span<const double>(cell.data(), cell.size()),
                        std::span<const double>(
                            inverse_cell.data(), inverse_cell.size()),
                        neighbor_cutoff);
                py::dict result;
                result["generation"] = generation;
                result["num_edges"] = num_edges;
                return result;
            },
            py::arg("node_types"), py::arg("positions"), py::arg("cell"),
            py::arg("inverse_cell"), py::arg("neighbor_cutoff"))
        .def("_prepare_periodic_factorized_batch",
            [] (MACEKokkos<Precision>& self,
                    ContiguousIntArray node_types,
                    ContiguousDoubleArray positions,
                    ContiguousDoubleArray cells,
                    ContiguousDoubleArray inverse_cells,
                    const double neighbor_cutoff,
                    ContiguousIntArray atom_offsets,
                    ContiguousIntArray periodic) {
                if (atom_offsets.size() < 2)
                    throw std::invalid_argument("Expected batch atom offsets.");
                const auto [generation, num_edges] =
                    self.prepare_periodic_factorized_graph(
                        {node_types.data(), static_cast<std::size_t>(node_types.size())},
                        {positions.data(), static_cast<std::size_t>(positions.size())},
                        {cells.data(), static_cast<std::size_t>(cells.size())},
                        {inverse_cells.data(), static_cast<std::size_t>(inverse_cells.size())},
                        neighbor_cutoff,
                        {atom_offsets.data(), static_cast<std::size_t>(atom_offsets.size())},
                        {periodic.data(), static_cast<std::size_t>(periodic.size())});
                return py::make_tuple(
                    generation, num_edges, self.execution_prepared_batch_edge_offsets_host);
            },
            py::arg("node_types"), py::arg("positions"), py::arg("cells"),
            py::arg("inverse_cells"), py::arg("neighbor_cutoff"),
            py::arg("atom_offsets"), py::arg("periodic"))
        .def("_validate_graph_cardinality",
            &MACEKokkos<Precision>::validate_graph_cardinality,
            py::arg("num_receivers"), py::arg("num_feature_nodes"),
            py::arg("num_edges"))
        .def("_prepare_factorized_geometry",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray reference_positions,
                    ContiguousDoubleArray reference_xyz,
                    ContiguousDoubleArray cell,
                    ContiguousDoubleArray inverse_cell,
                    ContiguousIntArray pbc) {
                self.prepare_factorized_geometry(
                    execution_graph_generation,
                    std::span<const double>(
                        reference_positions.data(), reference_positions.size()),
                    std::span<const double>(
                        reference_xyz.data(), reference_xyz.size()),
                    std::span<const double>(cell.data(), cell.size()),
                    std::span<const double>(
                        inverse_cell.data(), inverse_cell.size()),
                    std::span<const int>(pbc.data(), pbc.size()));
            },
            py::arg("execution_graph_generation"),
            py::arg("reference_positions"), py::arg("reference_xyz"),
            py::arg("cell"), py::arg("inverse_cell"), py::arg("pbc"))
        .def("_update_factorized_reference_geometry",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray reference_positions,
                    ContiguousDoubleArray reference_xyz) {
                self.update_factorized_reference_geometry(
                    execution_graph_generation,
                    std::span<const double>(
                        reference_positions.data(), reference_positions.size()),
                    std::span<const double>(
                        reference_xyz.data(), reference_xyz.size()));
            },
            py::arg("execution_graph_generation"),
            py::arg("reference_positions"), py::arg("reference_xyz"))
        .def("_prepare_factorized_segment_geometry",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray reference_positions,
                    ContiguousIntArray edge_shifts,
                    ContiguousDoubleArray cells) {
                self.prepare_factorized_segment_geometry(
                    execution_graph_generation,
                    std::span<const double>(
                        reference_positions.data(), reference_positions.size()),
                    std::span<const int>(
                        edge_shifts.data(), edge_shifts.size()),
                    std::span<const double>(cells.data(), cells.size()));
            },
            py::arg("execution_graph_generation"),
            py::arg("reference_positions"), py::arg("edge_shifts"),
            py::arg("cells"))
        .def("_update_factorized_segment_cells",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray cells) {
                self.update_factorized_segment_cells(
                    execution_graph_generation,
                    std::span<const double>(cells.data(), cells.size()));
            },
            py::arg("execution_graph_generation"), py::arg("cells"))
        .def("_prepare_factorized_shift_geometry",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray reference_positions,
                    ContiguousIntArray shifts,
                    ContiguousDoubleArray cell,
                    ContiguousDoubleArray inverse_cell,
                    ContiguousIntArray pbc) {
                self.prepare_factorized_shift_geometry(
                    execution_graph_generation,
                    std::span<const double>(
                        reference_positions.data(), reference_positions.size()),
                    std::span<const int>(shifts.data(), shifts.size()),
                    std::span<const double>(cell.data(), cell.size()),
                    std::span<const double>(
                        inverse_cell.data(), inverse_cell.size()),
                    std::span<const int>(pbc.data(), pbc.size()));
            },
            py::arg("execution_graph_generation"),
            py::arg("reference_positions"), py::arg("shifts"),
            py::arg("cell"), py::arg("inverse_cell"), py::arg("pbc"))
        .def("_prepare_factorized_fractional_geometry",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray fractional_positions,
                    ContiguousDoubleArray fractional_xyz,
                    ContiguousDoubleArray cell,
                    ContiguousDoubleArray inverse_cell,
                    ContiguousIntArray pbc) {
                self.prepare_factorized_fractional_geometry(
                    execution_graph_generation,
                    std::span<const double>(
                        fractional_positions.data(), fractional_positions.size()),
                    std::span<const double>(
                        fractional_xyz.data(), fractional_xyz.size()),
                    std::span<const double>(cell.data(), cell.size()),
                    std::span<const double>(
                        inverse_cell.data(), inverse_cell.size()),
                    std::span<const int>(pbc.data(), pbc.size()));
            },
            py::arg("execution_graph_generation"),
            py::arg("fractional_positions"), py::arg("fractional_xyz"),
            py::arg("cell"), py::arg("inverse_cell"), py::arg("pbc"))
        .def("_update_factorized_cell",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray cell,
                    ContiguousDoubleArray inverse_cell) {
                self.update_factorized_cell(
                    execution_graph_generation,
                    std::span<const double>(cell.data(), cell.size()),
                    std::span<const double>(
                        inverse_cell.data(), inverse_cell.size()));
            },
            py::arg("execution_graph_generation"), py::arg("cell"),
            py::arg("inverse_cell"))
        .def("_prepare_factorized_operator_benchmark",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t graph_generation,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r) {
                reject_foundation_pipeline_operator_benchmark(self);
                return self.prepare_factorized_operator_benchmark(
                    graph_generation,
                    std::span<const double>(xyz.data(), xyz.size()),
                    std::span<const double>(r.data(), r.size()));
            },
            py::arg("graph_generation"), py::arg("xyz"), py::arg("r"))
        .def("_run_factorized_operator_benchmark",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t token,
                    const std::string& mode,
                    const bool synchronize) {
                reject_foundation_pipeline_operator_benchmark(self);
                self.run_factorized_operator_benchmark(token, mode);
                if (synchronize)
                    self.synchronize_factorized_operator_benchmark(token);
            },
            py::arg("token"), py::arg("mode"),
            py::arg("synchronize") = true)
        .def("_measure_factorized_operator_benchmark",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t token,
                    const std::string& mode,
                    const std::size_t warmup_iterations,
                    const double warmup_ms,
                    const std::size_t min_samples,
                    const std::size_t max_samples,
                    const double min_sample_ms) {
                reject_foundation_pipeline_operator_benchmark(self);
                const auto measurement =
                    self.measure_factorized_operator_benchmark(
                        token, mode,
                        warmup_iterations, warmup_ms,
                        min_samples, max_samples, min_sample_ms);
                auto ordered = measurement.samples_ms;
                std::sort(ordered.begin(), ordered.end());
                const auto quantile = [&] (const double q) {
                    const double index = (ordered.size()-1)*q;
                    const auto low = static_cast<std::size_t>(
                        std::floor(index));
                    const auto high = static_cast<std::size_t>(
                        std::ceil(index));
                    if (low == high)
                        return ordered[low];
                    const double weight = index-low;
                    return ordered[low]*(1.0-weight)+ordered[high]*weight;
                };
                const double total_ms = std::accumulate(
                    measurement.samples_ms.begin(),
                    measurement.samples_ms.end(), 0.0);
                const double mean_ms =
                    total_ms/measurement.samples_ms.size();
                double squared_error = 0.0;
                for (const double sample : measurement.samples_ms) {
                    const double error = sample-mean_ms;
                    squared_error += error*error;
                }
                const double std_ms = std::sqrt(
                    squared_error/measurement.samples_ms.size());
                const double median_ms = quantile(0.5);
                const int num_edges =
                    self.factorized_operator_benchmark_num_edges;

                py::dict result;
                result["mode"] = mode;
                result["cold_ms"] = measurement.cold_ms;
                result["samples_ms"] = measurement.samples_ms;
                result["median_ms"] = median_ms;
                result["mean_ms"] = mean_ms;
                result["std_ms"] = std_ms;
                result["p20_ms"] = quantile(0.2);
                result["p80_ms"] = quantile(0.8);
                result["min_ms"] = ordered.front();
                result["max_ms"] = ordered.back();
                result["sample_count"] = measurement.samples_ms.size();
                result["warmup_count"] = measurement.warmup_count;
                result["total_sample_ms"] = total_ms;
                result["ns_per_edge"] = median_ms*1.0e6
                    /std::max(1, num_edges);
                result["edges_per_second"] = median_ms > 0.0
                    ? num_edges/(median_ms/1000.0) : 0.0;
#ifdef KOKKOS_ENABLE_CUDA
                result["timing_backend"] = "cuda_events";
                result["execution_stream"] =
                    "factorized_execution_space.cuda_stream";
#else
                result["timing_backend"] = "steady_clock_with_fence";
                result["execution_stream"] =
                    "factorized_execution_space";
#endif
                py::dict config;
                config["warmup_iterations"] = warmup_iterations;
                config["warmup_ms"] = warmup_ms;
                config["min_samples"] = min_samples;
                config["max_samples"] = max_samples;
                config["min_sample_ms"] = min_sample_ms;
                config["measure_isolated_gradients"] = false;
                result["measurement_config"] = std::move(config);
#ifdef KOKKOS_ENABLE_CUDA
                const auto& device =
                    self.factorized_execution_space.cuda_device_prop();
                py::dict cuda;
                cuda["name"] = std::string(device.name);
                cuda["compute_capability"] =
                    std::to_string(device.major)+"."
                    +std::to_string(device.minor);
                cuda["multiprocessor_count"] = device.multiProcessorCount;
                int runtime_version = 0;
                int driver_version = 0;
                cudaRuntimeGetVersion(&runtime_version);
                cudaDriverGetVersion(&driver_version);
                cuda["runtime_version"] = runtime_version;
                cuda["driver_version"] = driver_version;
                result["cuda"] = std::move(cuda);
#endif
                return result;
            },
            py::arg("token"), py::arg("mode"),
            py::arg("warmup_iterations") = std::size_t(10),
            py::arg("warmup_ms") = 100.0,
            py::arg("min_samples") = std::size_t(20),
            py::arg("max_samples") = std::size_t(100),
            py::arg("min_sample_ms") = 1000.0)
        .def("_factorized_operator_benchmark_outputs",
            &factorized_operator_benchmark_outputs<Precision>,
            py::arg("token"))
        .def("_factorized_operator_export",
            &factorized_operator_export<Precision>,
            py::arg("token"))
        .def("_compute_prepared_factorized",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r) {
                self.compute_prepared_factorized(
                    execution_graph_generation,
                    std::span<const double>(xyz.data(), xyz.size()),
                    std::span<const double>(r.data(), r.size()));
            },
            py::arg("execution_graph_generation"), py::arg("xyz"), py::arg("r"))
        .def("_compute_prepared_factorized_positions",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray positions, bool images_aligned) {
                self.compute_prepared_factorized_positions(
                    execution_graph_generation,
                    std::span<const double>(positions.data(), positions.size()), images_aligned);
            },
            py::arg("execution_graph_generation"), py::arg("positions"),
            py::arg("images_aligned") = false)
        .def("_prepare_prepared_factorized_positions",
            [] (MACEKokkos<Precision>& self, ContiguousDoubleArray positions, bool images_aligned) {
                self.prepare_prepared_factorized_positions(
                    std::span<const double>(positions.data(), positions.size()), images_aligned);
                return self.factorized_prepared_graph_generation;
            },
            py::arg("positions"),
            py::arg("images_aligned") = false)
        .def("_update_prepared_factorized_positions_geometry_device",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray positions) {
                // The pair style's positions route hands the device entry
                // a view in the evaluator's execution space; stage the
                // caller's host array into one before the call.
                Kokkos::View<double*> device_positions(
                    "prepared positions device input",
                    positions.size());
                const auto host_positions = Kokkos::create_mirror_view(
                    device_positions);
                if (positions.size() != 0)
                    std::memcpy(
                        host_positions.data(), positions.data(),
                        positions.size()*sizeof(double));
                Kokkos::deep_copy(
                    self.factorized_execution_space, device_positions,
                    host_positions);
                self.update_prepared_factorized_positions_geometry_device(
                    execution_graph_generation, device_positions);
            },
            py::arg("execution_graph_generation"), py::arg("positions"))
        .def("_compute_prepared_factorized_positions_field",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray positions,
                    ContiguousDoubleArray electric_field, bool images_aligned) {
                self.compute_prepared_factorized_positions_field(
                    execution_graph_generation,
                    std::span<const double>(positions.data(), positions.size()),
                    std::span<const double>(
                        electric_field.data(), electric_field.size()), images_aligned);
            },
            py::arg("execution_graph_generation"), py::arg("positions"),
            py::arg("electric_field"),
            py::arg("images_aligned") = false)
        .def("_compute_prepared_factorized_field",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field) {
                self.compute_prepared_factorized_field(
                    execution_graph_generation,
                    std::span<const double>(xyz.data(), xyz.size()),
                    std::span<const double>(r.data(), r.size()),
                    std::span<const double>(
                        electric_field.data(), electric_field.size()));
            },
            py::arg("execution_graph_generation"), py::arg("xyz"), py::arg("r"),
            py::arg("electric_field"))
        .def("_compute_prepared_factorized_field_response",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t execution_graph_generation,
                    ContiguousDoubleArray electric_field,
                    const bool include_force_derivative,
                    const bool scatter_bec_bins) {
                self.compute_prepared_factorized_field_response(
                    execution_graph_generation,
                    create_kokkos_view("electric_field", electric_field),
                    include_force_derivative,
                    scatter_bec_bins);
            },
            py::arg("execution_graph_generation"), py::arg("electric_field"),
            py::arg("include_force_derivative"),
            py::arg("scatter_bec_bins") = false)
        .def_property_readonly("scalar_size_bytes", [] (const MACEKokkos<Precision>&) {
            return sizeof(Precision);
        })
        .def_property_readonly("R0_storage_size", [] (const MACEKokkos<Precision>& self) {
            return self.R0.size()+self.R0_deriv.size();
        })
        .def_property_readonly("A0_scale_storage_size", [] (const MACEKokkos<Precision>& self) {
            return self.A0_spline_values.size()+self.A0_spline_derivs.size();
        })
        .def_property_readonly("R1_storage_size", [] (const MACEKokkos<Precision>& self) {
            return self.R1.size()+self.R1_deriv.size();
        })
        .def_property_readonly("Phi1_path_row_offsets",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.Phi1_path_row_offsets);
            })
        .def_property_readonly("atomic_numbers",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.atomic_numbers);
            })
        .def_property_readonly("atomic_energies",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.atomic_energies);
            })
        .def_readonly("selected_head", &MACEKokkos<Precision>::selected_head)
        .def_readonly("available_heads", &MACEKokkos<Precision>::available_heads)
        .def_property_readonly("active_atomic_numbers",
            [] (MACEKokkos<Precision>& self) {
                return self.active_atomic_numbers;
            })
        .def("_compact_radial_factorization_report",
            [] (MACEKokkos<Precision>& self,
                const std::string& network,
                int type_i,
                int type_j) {
                if (!self.compact_radial_model)
                    throw std::invalid_argument(
                        "Factorized radial data require a format-v2 compact model.");
                const auto report = self.compact_radial_model->factorization_report(
                    network, type_i, type_j);
                py::dict result;
                result["network"] = network;
                result["embedding_width"] = report.embedding_width;
                result["output_width"] = report.output_width;
                result["projection_layout"] = "row-major-output-by-embedding";
                result["max_value_error"] = report.max_value_error;
                result["max_derivative_error"] = report.max_derivative_error;
                return result;
            },
            py::arg("network"),
            py::arg("type_i"),
            py::arg("type_j"))
        .def("_compact_radial_backpropagation_report",
            [] (MACEKokkos<Precision>& self,
                const std::string& network,
                ContiguousIntArray pair_types_array,
                ContiguousDoubleArray coefficient_adjoints_array,
                bool factorized,
                const std::vector<double>& final_projection_adjoints) {
                if (!self.compact_radial_model)
                    throw std::invalid_argument(
                        "Compact radial backpropagation requires a format-v2 compact model.");
                if (pair_types_array.ndim() != 2
                    || pair_types_array.shape(1) != 2)
                    throw std::invalid_argument(
                        "Compact radial pair types must have shape (pair_count, 2).");

                const int pair_count = pair_types_array.shape(0);
                auto pair_types = std::vector<std::pair<int,int>>();
                pair_types.reserve(pair_count);
                for (int pair=0; pair<pair_count; ++pair)
                    pair_types.emplace_back(
                        pair_types_array.at(pair, 0),
                        pair_types_array.at(pair, 1));

                auto nodal_values = std::vector<double>();
                auto coefficient_values = std::vector<double>();
                int function_count = -1;
                const int node_count =
                    self.compact_radial_model->num_spline_points(network);
                const int interval_count = node_count-1;
                const double h =
                    self.compact_radial_model->spline_h(network);
                for (const auto& pair : pair_types) {
                    RadialSplineData data;
                    if (factorized) {
                        auto tables = self.compact_radial_model->materialize_factorized_pair(
                            pair.first, pair.second);
                        if (network == "R0")
                            data = std::move(tables.R0.penultimate);
                        else if (network == "R1")
                            data = std::move(tables.R1.penultimate);
                        else
                            throw std::invalid_argument(
                                "Only compact radial R0/R1 networks can be factorized.");
                    } else {
                        auto tables = self.compact_radial_model->materialize_pair(
                            pair.first, pair.second);
                        if (network == "R0")
                            data = std::move(tables.R0);
                        else if (network == "R1")
                            data = std::move(tables.R1);
                        else if (network == "A0")
                            data = std::move(tables.A0);
                        else if (network == "A1")
                            data = std::move(tables.A1);
                        else
                            throw std::invalid_argument(
                                "Compact radial network must be R0, R1, A0, or A1.");
                    }
                    if (data.values.empty())
                        throw std::invalid_argument(
                            "Requested compact radial network is absent from the model.");
                    if (function_count < 0)
                        function_count = data.values.size();
                    if (data.values.size() != static_cast<std::size_t>(function_count)
                        || data.derivatives.size()
                            != static_cast<std::size_t>(function_count))
                        throw std::runtime_error(
                            "Compact radial diagnostic has inconsistent function counts.");

                    const std::size_t nodal_offset = nodal_values.size();
                    nodal_values.resize(
                        nodal_offset+static_cast<std::size_t>(node_count)*function_count);
                    const std::size_t coefficient_offset = coefficient_values.size();
                    coefficient_values.resize(
                        coefficient_offset
                            +static_cast<std::size_t>(interval_count)*4*function_count);
                    for (int function=0; function<function_count; ++function) {
                        if (data.values[function].size()
                                != static_cast<std::size_t>(node_count)
                            || data.derivatives[function].size()
                                != static_cast<std::size_t>(node_count))
                            throw std::runtime_error(
                                "Compact radial diagnostic has inconsistent node counts.");
                        for (int node=0; node<node_count; ++node)
                            nodal_values[
                                nodal_offset+node*function_count+function] =
                                    data.values[function][node];
                        for (int interval=0; interval<interval_count; ++interval) {
                            const double value = data.values[function][interval];
                            const double next_value = data.values[function][interval+1];
                            const double derivative = data.derivatives[function][interval];
                            const double next_derivative =
                                data.derivatives[function][interval+1];
                            const std::size_t base = coefficient_offset
                                +(static_cast<std::size_t>(interval)*4)*function_count
                                +function;
                            coefficient_values[base] = value;
                            coefficient_values[base+function_count] = derivative;
                            coefficient_values[base+2*function_count] =
                                (-3.0*value-2.0*h*derivative
                                    +3.0*next_value-h*next_derivative)/(h*h);
                            coefficient_values[base+3*function_count] =
                                (2.0*value+h*derivative
                                    -2.0*next_value+h*next_derivative)/(h*h*h);
                        }
                    }
                }

                const auto coefficient_adjoints = std::vector<double>(
                    coefficient_adjoints_array.data(),
                    coefficient_adjoints_array.data()+coefficient_adjoints_array.size());
                const auto nodal_adjoints =
                    self.compact_radial_model->transpose_spline_coefficients(
                        network, coefficient_adjoints, pair_count, function_count);
                const auto gradients =
                    self.compact_radial_model->backpropagate_network_nodal_values(
                        network,
                        pair_types,
                        nodal_adjoints,
                        factorized,
                        final_projection_adjoints);

                const auto as_array = [] (const std::vector<double>& values) {
                    py::array_t<double> result(values.size());
                    std::copy(values.begin(), values.end(), result.mutable_data());
                    return result;
                };
                py::dict result;
                result["coefficient_layout"] =
                    "pair-interval-order-function";
                result["nodal_layout"] = "pair-node-function";
                result["function_count"] = function_count;
                result["coefficient_values"] = as_array(coefficient_values);
                result["nodal_values"] = as_array(nodal_values);
                result["nodal_adjoints"] = as_array(nodal_adjoints);
                py::list weight_gradients;
                for (const auto& layer : gradients.weights)
                    weight_gradients.append(as_array(layer));
                result["weight_gradients"] = weight_gradients;
                return result;
            },
            py::arg("network"),
            py::arg("pair_types"),
            py::arg("coefficient_adjoints"),
            py::arg("factorized") = false,
            py::arg("final_projection_adjoints") = std::vector<double>())
        .def("set_radial_table_cache_limits",
            [] (MACEKokkos<Precision>& self, std::size_t max_pair_bytes,
                std::size_t max_pair_entries, std::size_t max_set_bytes,
                std::size_t max_set_entries) {
                self.set_radial_table_cache_limits(max_pair_bytes,
                    max_pair_entries, max_set_bytes, max_set_entries);
            }, py::arg("max_pair_bytes")=256*1024*1024,
            py::arg("max_pair_entries")=1024,
            py::arg("max_set_bytes")=128*1024*1024,
            py::arg("max_set_entries")=4)
        .def("radial_table_cache_report",
            [] (const MACEKokkos<Precision>& self) {
                py::dict result;
                const nlohmann::json report = self.radial_table_cache_report();
                for (const auto& cache : report.items()) {
                    py::dict counters;
                    for (const auto& counter : cache.value().items())
                        counters[py::str(counter.key())] =
                            counter.value().get<std::size_t>();
                    result[py::str(cache.key())] = counters;
                }
                return result;
            }, "Report model-local radial pair and assembled table cache activity.")
        .def("prepare_active_types",
            [] (MACEKokkos<Precision>& self, ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "prepare_active_types");
                prepare_active_types(self, node_types);
            })
        .def_readonly("r_cut", &MACEKokkos<Precision>::r_cut)
        .def_readonly("l_max", &MACEKokkos<Precision>::l_max)
        .def_readonly("L_max", &MACEKokkos<Precision>::L_max)
        .def_readonly(
            "single_layer_readout", &MACEKokkos<Precision>::single_layer_readout)
        // node energies
        .def_property("node_energies",
            [] (MACEKokkos<Precision>& self) {
                const auto nodes = self.node_energies.extent(0);
                return view_prefix_array(
                    self.node_energies, nodes,
                    {static_cast<py::ssize_t>(nodes)});
            },
            [] (MACEKokkos<Precision>& self, ContiguousDoubleArray node_energies) {
                set_kokkos_view(self.node_energies, node_energies);
            })
        // partial forces
        .def_property("node_forces",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.node_forces);
            },
            [] (MACEKokkos<Precision>& self, ContiguousDoubleArray node_forces) {
                set_kokkos_view(self.node_forces, node_forces);
            })
        .def("_node_energies",
            [] (MACEKokkos<Precision>& self, const int num_nodes) {
                const std::size_t extent =
                    static_cast<std::size_t>(num_nodes);
                if (extent == 0 || self.node_energies.extent(0) < extent)
                    throw std::logic_error(
                        "A node-energy export extent is invalid.");
                py::array_t<double> result(
                    {static_cast<py::ssize_t>(extent)});
                auto host = Kokkos::create_mirror_view(
                    Kokkos::HostSpace(), self.node_energies);
                Kokkos::deep_copy(host, self.node_energies);
                auto* destination = result.mutable_data();
                for (std::size_t i=0; i<extent; ++i)
                    destination[i] = host(i);
                return result;
            },
            py::arg("num_nodes"))
        .def("_reduce_atom_forces",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray edge_receivers,
                    ContiguousIntArray edge_sources,
                    const std::uint64_t execution_graph_generation) {
                if (execution_graph_generation != 0) {
                    self.reduce_prepared_node_forces(
                        execution_graph_generation);
                } else {
                    if (self.direct_foundation_pipeline_requested())
                        throw std::invalid_argument(
                            "direct_foundation_pipeline requires a nonzero "
                            "prepared graph token.");
                    if (edge_receivers.size() != edge_sources.size())
                        throw std::invalid_argument(
                            "Atom-force reduction edge extents are inconsistent.");
                    self.reduce_node_forces(
                        num_nodes,
                        create_kokkos_view("edge_receivers", edge_receivers),
                        create_kokkos_view("edge_sources", edge_sources));
                }
                return view_prefix_array(
                    self.atom_forces,
                    3*static_cast<std::size_t>(num_nodes),
                    {num_nodes, 3});
            },
            py::arg("num_nodes"), py::arg("edge_receivers"),
            py::arg("edge_sources"),
            py::arg("execution_graph_generation") = 0)
        .def("_collect_prepared_results",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    const double volume,
                    const bool want_stress,
                    const std::uint64_t execution_graph_generation) {
                const std::size_t nodes = static_cast<std::size_t>(num_nodes);
                if (nodes == 0)
                    throw std::logic_error("A result export extent is invalid.");
                self.reduce_prepared_node_forces(execution_graph_generation);
                if (want_stress)
                    self.reduce_prepared_stress(
                        volume, execution_graph_generation);
                if (self.node_energies.extent(0) < nodes)
                    throw std::logic_error(
                        "A node-energy export extent is invalid.");
                if (self.atom_forces.extent(0) < 3*nodes)
                    throw std::logic_error(
                        "An atom-force export extent is invalid.");
                if (want_stress && self.stress_tensor.extent(0) < 9)
                    throw std::logic_error(
                        "A stress export extent is invalid.");
                const std::size_t force_values = 3*nodes;
                const std::size_t stress_values = want_stress ? 9 : 0;
                if (self.factorized_results_energy_staging.extent(0) < nodes)
                    Kokkos::realloc(self.factorized_results_energy_staging, nodes);
                if (self.factorized_results_scalar_staging.extent(0)
                        < force_values+stress_values)
                    Kokkos::realloc(
                        self.factorized_results_scalar_staging,
                        force_values+stress_values);
                const auto energy_staging = Kokkos::subview(
                    self.factorized_results_energy_staging,
                    Kokkos::make_pair(std::size_t(0), nodes));
                const auto force_staging = Kokkos::subview(
                    self.factorized_results_scalar_staging,
                    Kokkos::make_pair(std::size_t(0), force_values));
                // The reductions above already run on this execution space, so
                // the three copies queue behind them and one fence retires all
                // of it.
                Kokkos::deep_copy(
                    self.factorized_execution_space, energy_staging,
                    Kokkos::subview(
                        self.node_energies,
                        Kokkos::make_pair(std::size_t(0), nodes)));
                Kokkos::deep_copy(
                    self.factorized_execution_space, force_staging,
                    Kokkos::subview(
                        self.atom_forces,
                        Kokkos::make_pair(std::size_t(0), force_values)));
                if (want_stress)
                    Kokkos::deep_copy(
                        self.factorized_execution_space,
                        Kokkos::subview(
                            self.factorized_results_scalar_staging,
                            Kokkos::make_pair(
                                force_values, force_values+stress_values)),
                        Kokkos::subview(
                            self.stress_tensor,
                            Kokkos::make_pair(std::size_t(0), std::size_t(9))));
                self.factorized_execution_space.fence(
                    "Execution R1 prepared result readback");

                py::array_t<double> energies(
                    {static_cast<py::ssize_t>(nodes)});
                auto* energies_out = energies.mutable_data();
                for (std::size_t i=0; i<nodes; ++i)
                    energies_out[i] = static_cast<double>(energy_staging(i));
                py::array_t<double> forces(
                    {static_cast<py::ssize_t>(num_nodes),
                     static_cast<py::ssize_t>(3)});
                std::memcpy(
                    forces.mutable_data(), force_staging.data(),
                    force_values*sizeof(double));
                py::object stress = py::none();
                if (want_stress) {
                    py::array_t<double> tensor(
                        {static_cast<py::ssize_t>(3),
                         static_cast<py::ssize_t>(3)});
                    std::memcpy(
                        tensor.mutable_data(),
                        self.factorized_results_scalar_staging.data()
                            + force_values,
                        stress_values*sizeof(double));
                    stress = std::move(tensor);
                }
                return py::make_tuple(energies, forces, stress);
            },
            py::arg("num_nodes"), py::arg("volume"), py::arg("want_stress"),
            py::arg("execution_graph_generation") = 0)
        .def("_reduce_stress",
            [] (MACEKokkos<Precision>& self,
                    const double volume,
                    ContiguousDoubleArray xyz,
                    const std::uint64_t execution_graph_generation) {
                if (execution_graph_generation != 0) {
                    self.reduce_prepared_stress(
                        volume, execution_graph_generation);
                } else {
                    if (self.direct_foundation_pipeline_requested())
                        throw std::invalid_argument(
                            "direct_foundation_pipeline requires a nonzero "
                            "prepared graph token.");
                    self.reduce_stress(
                        volume, create_kokkos_view("stress xyz", xyz));
                }
                return view_prefix_array(self.stress_tensor, 9, {3, 3});
            },
            py::arg("volume"), py::arg("xyz"),
            py::arg("execution_graph_generation") = 0)
        .def("_prepare_factorized_batch",
            [] (MACEKokkos<Precision>& self,
                    const std::uint64_t graph_generation,
                    ContiguousInt64Array edge_offsets) {
                self.prepare_factorized_batch(
                    graph_generation,
                    std::span<const std::int64_t>(
                        edge_offsets.data(), edge_offsets.size()));
            },
            py::arg("graph_generation"), py::arg("edge_offsets"))
        .def("_reduce_batched_stress",
            [] (MACEKokkos<Precision>& self,
                    ContiguousDoubleArray volumes,
                    const std::uint64_t graph_generation) {
                self.reduce_prepared_batched_stress(
                    std::span<const double>(volumes.data(), volumes.size()),
                    graph_generation);
                return view_prefix_array(
                    self.stress_tensor, 9*volumes.size(),
                    {volumes.size(), 3, 3});
            },
            py::arg("volumes"), py::arg("graph_generation"))
        .def("_reduce_segmented_stress",
            [] (MACEKokkos<Precision>& self,
                    ContiguousDoubleArray volumes,
                    ContiguousInt64Array edge_offsets,
                    ContiguousDoubleArray xyz) {
                if (edge_offsets.size() != volumes.size()+1
                    || edge_offsets.size() < 2
                    || edge_offsets.data()[0] != 0)
                    throw py::value_error(
                        "Segmented stress edge offsets are inconsistent.");
                for (py::ssize_t graph=0; graph+1<edge_offsets.size(); ++graph)
                    if (edge_offsets.data()[graph] < 0
                        || edge_offsets.data()[graph]
                            > edge_offsets.data()[graph+1])
                        throw py::value_error(
                            "Segmented stress edge offsets must be monotonic.");
                const auto current_edges = edge_offsets.data()[
                    edge_offsets.size()-1];
                if (current_edges < 0
                    || xyz.size() != 3*current_edges)
                    throw py::value_error(
                        "Segmented stress geometry is inconsistent.");
                self.reduce_prepared_batched_stress(
                    std::span<const double>(volumes.data(), volumes.size()),
                    self.factorized_completed_evaluation_graph_generation);
                return view_prefix_array(
                    self.stress_tensor, 9*volumes.size(),
                    {volumes.size(), 3, 3});
            },
            py::arg("volumes"), py::arg("edge_offsets"), py::arg("xyz"))
        .def("_reduce_foundation_segmented_stress",
            [] (MACEKokkos<Precision>& self,
                    ContiguousInt64Array atom_offsets,
                    ContiguousDoubleArray volumes,
                    const std::uint64_t graph_generation) {
                self.reduce_foundation_pipeline_segmented_stress(
                    std::span<const std::int64_t>(
                        atom_offsets.data(), atom_offsets.size()),
                    std::span<const double>(volumes.data(), volumes.size()),
                    graph_generation);
                return view_prefix_array(
                    self.stress_tensor, 9*volumes.size(),
                    {volumes.size(), 3, 3});
            },
            py::arg("atom_offsets"), py::arg("volumes"),
            py::arg("graph_generation"))
        .def_readonly("has_field_coupling", &MACEKokkos<Precision>::has_field_coupling)
        .def_property_readonly("electric_field_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.electric_field_adj);
            })
        .def_property_readonly("electric_field_hessian",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.electric_field_hessian);
            })
        .def_property_readonly("electric_field_force_derivative",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.electric_field_force_derivative);
            })
        // node energies and forces
        .def("compute_node_energies_forces",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    const std::uint64_t execution_graph_generation) {
                if (execution_graph_generation == 0) {
                    if (self.direct_foundation_pipeline_requested())
                        throw std::invalid_argument(
                            "direct_foundation_pipeline requires a nonzero "
                            "prepared graph token.");
                    prepare_active_types(self, node_types, neigh_types);
                    self.compute_node_energies_forces(
                        num_nodes,
                        create_kokkos_view("node_types", node_types),
                        create_kokkos_view("num_neigh", num_neigh),
                        create_kokkos_view("neigh_indices", neigh_indices),
                        create_kokkos_view("neigh_types", neigh_types),
                        create_kokkos_view("xyz", xyz),
                        create_kokkos_view("r", r));
                    return;
                }
                self.compute_node_energies_forces(
                    num_nodes,
                    Kokkos::View<const int*>(),
                    Kokkos::View<const int*>(),
                    Kokkos::View<const int*>(),
                    Kokkos::View<const int*>(),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    execution_graph_generation);
            },
            py::arg("num_nodes"), py::arg("node_types"),
            py::arg("num_neigh"), py::arg("neigh_indices"),
            py::arg("neigh_types"), py::arg("xyz"), py::arg("r"),
            py::arg("execution_graph_generation") = 0)
        .def("compute_node_energies_forces_field",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field) {
                prepare_active_types(self, node_types, neigh_types);
                self.compute_node_energies_forces_field(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field));
            })
        .def("compute_electric_field_hessian",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field) {
                reject_foundation_pipeline_field(self);
                prepare_active_types(self, node_types, neigh_types);
                self.compute_electric_field_hessian(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field));
            })
        .def("compute_electric_field_force_derivative",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field) {
                reject_foundation_pipeline_field(self);
                prepare_active_types(self, node_types, neigh_types);
                self.compute_electric_field_force_derivative(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field));
            })
        .def("_compute_current_electric_field_hessian",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field,
                    std::uint64_t graph_generation) {
                self.compute_current_electric_field_hessian(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field),
                    graph_generation);
            })
        .def("_compute_current_electric_field_force_derivative",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field,
                    std::uint64_t graph_generation) {
                self.compute_current_electric_field_force_derivative(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field),
                    graph_generation);
            })
        // R0
        .def("_compute_current_electric_field_bec_bins",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_indices,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r,
                    ContiguousDoubleArray electric_field,
                    std::uint64_t graph_generation) {
                self.compute_current_electric_field_bec_bins(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_indices", neigh_indices),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r),
                    create_kokkos_view("electric_field", electric_field),
                    graph_generation);
            })
        .def_property_readonly(
            "electric_field_bec_bins",
            [] (MACEKokkos<Precision>& self) {
                auto host_bins = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), self.electric_field_bec_bins);
                py::array_t<double, py::array::c_style> bins(
                    {static_cast<py::ssize_t>(host_bins.extent(0)),
                     static_cast<py::ssize_t>(host_bins.extent(1)),
                     static_cast<py::ssize_t>(host_bins.extent(2))});
                if (host_bins.span() != 0)
                    std::memcpy(
                        bins.mutable_data(), host_bins.data(),
                        host_bins.span()*sizeof(double));
                return bins;
            })
        .def_property("R0",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.R0);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray R0) {
                reject_foundation_pipeline_stage(self, "R0 setter");
                const int total_num_neigh = R0.size()/((self.l_max+1)*self.num_channels);
                set_kokkos_view(self.R0, R0, total_num_neigh, (self.l_max+1)*self.num_channels);
            })
        // R1
        .def_property("R1",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.R1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray R1) {
                reject_foundation_pipeline_stage(self, "R1 setter");
                const int num_le = self.Phi1_l.size();
                const int total_num_neigh = R1.size()/(num_le*self.num_channels);
                set_kokkos_view(self.R1, R1, total_num_neigh, num_le*self.num_channels);
            })
        // Y
        .def("compute_Y",
            [] (MACEKokkos<Precision>& self,
                    ContiguousDoubleArray xyz) {
                reject_foundation_pipeline_stage(self, "compute_Y");
                self.compute_Y(
                    create_kokkos_view("xyz", xyz));
            })
        // A0
        .def_property("A0",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.A0);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray A0) {
                reject_foundation_pipeline_stage(self, "A0 setter");
                const int num_nodes = A0.size()/(self.num_lm*self.num_channels);
                set_kokkos_view(self.A0, A0, num_nodes, self.num_lm, self.num_channels);
            })
        .def_property("A0_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.A0_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray A0_adj) {
                reject_foundation_pipeline_stage(self, "A0_adj setter");
                const int num_nodes = A0_adj.size()/(self.num_lm*self.num_channels);
                set_kokkos_view(self.A0_adj, A0_adj, num_nodes, self.num_lm, self.num_channels);
            })
        .def("compute_A0_scaled",
            [](MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray r) {
                reject_foundation_pipeline_stage(self, "compute_A0_scaled");
                prepare_active_types(self, node_types, neigh_types);
                self.compute_A0_scaled(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("r", r));
            })
        .def("reverse_A0_scaled",
            [](MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r) {
                reject_foundation_pipeline_stage(self, "reverse_A0_scaled");
                prepare_active_types(self, node_types, neigh_types);
                self.reverse_A0_scaled(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r));
            })
        // M0
        .def_property("M0",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.M0);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray M0) {
                reject_foundation_pipeline_stage(self, "M0 setter");
                const int num_nodes = M0.size()/(self.num_LM*self.num_channels);
                set_kokkos_view(self.M0, M0, num_nodes, self.num_LM, self.num_channels);
            })
        .def_property("M0_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.M0_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray M0_adj) {
                reject_foundation_pipeline_stage(self, "M0_adj setter");
                const int num_nodes = M0_adj.size()/(self.num_LM*self.num_channels);
                set_kokkos_view(self.M0_adj, M0_adj, num_nodes, self.num_LM, self.num_channels);
            })
        .def("compute_M0",
            [] (MACEKokkos<Precision>& self,
                    int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "compute_M0");
                self.compute_M0(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            })
        .def("reverse_M0",
            [] (MACEKokkos<Precision>& self,
                    int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "reverse_M0");
                self.reverse_M0(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            })
        // H1
        .def_property("H1",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.H1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray H1) {
                reject_foundation_pipeline_stage(self, "H1 setter");
                const int num_nodes = H1.size()/(self.num_LM*self.num_channels);
                set_kokkos_view(self.H1, H1, num_nodes, self.num_LM, self.num_channels);
            })
        .def_property("H1_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.H1_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray H1_adj) {
                reject_foundation_pipeline_stage(self, "H1_adj setter");
                const int num_nodes = H1_adj.size()/(self.num_LM*self.num_channels);
                set_kokkos_view(self.H1_adj, H1_adj, num_nodes, self.num_LM, self.num_channels);
            })
        .def_readonly(
            "first_interaction_residual",
            &MACEKokkos<Precision>::first_interaction_residual)
        .def_property_readonly(
            "H1_first_residual_weights",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.H1_first_residual_weights);
            })
        .def("compute_H1",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "compute_H1");
                self.compute_H1(num_nodes);
            })
        .def("reverse_H1",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "reverse_H1");
                self.reverse_H1(num_nodes);
            })
        .def("add_H1_first_residual",
            [] (MACEKokkos<Precision>& self,
                    int num_nodes,
                    ContiguousIntArray node_types,
                    bool fused) {
                reject_foundation_pipeline_stage(self, "add_H1_first_residual");
                self.add_H1_first_residual(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    fused);
            })
        .def("compute_H1_product",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "compute_H1_product");
                self.compute_H1_product(num_nodes);
            })
        .def("compute_H1_linear_up",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "compute_H1_linear_up");
                self.compute_H1_linear_up(num_nodes);
            })
        .def("reverse_H1_linear_up",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "reverse_H1_linear_up");
                self.reverse_H1_linear_up(num_nodes);
            })
        .def("reverse_H1_product",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "reverse_H1_product");
                self.reverse_H1_product(num_nodes);
            })
        .def("compute_field_H1",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousDoubleArray electric_field) {
                reject_foundation_pipeline_stage(self, "compute_field_H1");
                self.compute_field_H1(
                    num_nodes,
                    create_kokkos_view("electric_field", electric_field));
            })
        .def("reverse_field_H1",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousDoubleArray electric_field) {
                reject_foundation_pipeline_stage(self, "reverse_field_H1");
                self.reverse_field_H1(
                    num_nodes,
                    create_kokkos_view("electric_field", electric_field));
            })
        // Phi1
        .def_property("Phi1",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.Phi1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray Phi1) {
                reject_foundation_pipeline_stage(self, "Phi1 setter");
                const int num_nodes = Phi1.size()/(self.num_lme*self.num_channels);
                set_kokkos_view(self.Phi1, Phi1, num_nodes, self.num_lme, self.num_channels);
            })
        .def_property("Phi1_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.dPhi1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray dPhi1) {
                reject_foundation_pipeline_stage(self, "Phi1_adj setter");
                const int num_nodes = dPhi1.size()/(self.num_lme*self.num_channels);
                set_kokkos_view(self.dPhi1, dPhi1, num_nodes, self.num_lme, self.num_channels);
            })

        // A1
        .def_property("A1",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.A1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray A1) {
                reject_foundation_pipeline_stage(self, "A1 setter");
                const int num_nodes = A1.size()/(self.num_lm*self.num_channels);
                set_kokkos_view(self.A1, A1, num_nodes, self.num_lm, self.num_channels);
            })
        .def_property("A1_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.A1_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray A1_adj) {
                reject_foundation_pipeline_stage(self, "A1_adj setter");
                const int num_nodes = A1_adj.size()/(self.num_lm*self.num_channels);
                set_kokkos_view(self.A1_adj, A1_adj, num_nodes, self.num_lm, self.num_channels);
            })
        .def("compute_A1",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "compute_A1");
                self.compute_A1(num_nodes);
            })
        .def("reverse_A1",
            [] (MACEKokkos<Precision>& self, int num_nodes) {
                reject_foundation_pipeline_stage(self, "reverse_A1");
                self.reverse_A1(num_nodes);
            })
        .def("compute_A1_scaled",
            [](MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray r) {
                reject_foundation_pipeline_stage(self, "compute_A1_scaled");
                prepare_active_types(self, node_types, neigh_types);
                self.compute_A1_scaled(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("r", r));
            })
        .def("reverse_A1_scaled",
            [](MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    ContiguousIntArray num_neigh,
                    ContiguousIntArray neigh_types,
                    ContiguousDoubleArray xyz,
                    ContiguousDoubleArray r) {
                reject_foundation_pipeline_stage(self, "reverse_A1_scaled");
                prepare_active_types(self, node_types, neigh_types);
                self.reverse_A1_scaled(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    create_kokkos_view("num_neigh", num_neigh),
                    create_kokkos_view("neigh_types", neigh_types),
                    create_kokkos_view("xyz", xyz),
                    create_kokkos_view("r", r));
            })
        // M1
        .def_property("M1",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.M1);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray M1) {
                reject_foundation_pipeline_stage(self, "M1 setter");
                const int num_nodes = M1.size()/(self.num_channels);
                set_kokkos_view(self.M1, M1, num_nodes, self.num_channels);
            })
        .def_property("M1_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.M1_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousPrecisionArray M1_adj) {
                reject_foundation_pipeline_stage(self, "M1_adj setter");
                const int num_nodes = M1_adj.size()/(self.num_channels);
                set_kokkos_view(self.M1_adj, M1_adj, num_nodes, self.num_channels);
            })
        .def("compute_M1",
            [] (MACEKokkos<Precision>& self,
                    int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "compute_M1");
                self.compute_M1(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            })
        .def("reverse_M1",
            [] (MACEKokkos<Precision>& self,
                    int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "reverse_M1");
                self.reverse_M1(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            })
        // H2
        .def_property("H2",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.H2);
            },
            [] (MACEKokkos<Precision>& self, ContiguousDoubleArray H2) {
                reject_foundation_pipeline_stage(self, "H2 setter");
                const int num_nodes = H2.size()/self.num_channels;
                set_kokkos_view(self.H2, H2, num_nodes, self.num_channels);
            })
        .def_property("H2_adj",
            [] (MACEKokkos<Precision>& self) {
                return view2vector(self.H2_adj);
            },
            [] (MACEKokkos<Precision>& self, ContiguousDoubleArray H2_adj) {
                reject_foundation_pipeline_stage(self, "H2_adj setter");
                const int num_nodes = H2_adj.size()/self.num_channels;
                set_kokkos_view(self.H2_adj, H2_adj, num_nodes, self.num_channels);
            })
        .def("compute_H2",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "compute_H2");
                self.compute_H2(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            })
        .def("reverse_H2",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types,
                    bool zero_H1_adj) {
                reject_foundation_pipeline_stage(self, "reverse_H2");
                self.reverse_H2(
                    num_nodes,
                    create_kokkos_view("node_types", node_types),
                    zero_H1_adj);
            })
        // readouts
        .def("compute_readouts",
            [] (MACEKokkos<Precision>& self,
                    const int num_nodes,
                    ContiguousIntArray node_types) {
                reject_foundation_pipeline_stage(self, "compute_readouts");
                return self.compute_readouts(
                    num_nodes,
                    create_kokkos_view("node_types", node_types));
            });
}

void bind_mace_kokkos(py::module_ &m)
{
    m.def("_metal_supported", &symmetrix_metal_supported,
        "Return whether this build includes the Apple Metal execution layer.");
    m.def("_metal_device_ready", [] {
        std::string reason;
        const bool ready = symmetrix_metal_device_ready(reason);
        return py::make_tuple(ready, reason);
    }, "Return (ready, reason) for the Metal GPU used by metal=True.");
    // Staged tiled-walk testing entry (packet ABI 8): one native
    // tile-by-tile walk over the evaluator's prepared graph, finalised
    // once. The result dict matches the Foundation cursor's
    // reduce_results shape; arrays cross the GIL boundary as copies and
    // the walk runs with the GIL released.
    m.def("compute_tiled_foundation_pipeline_evaluation",
        [] (py::object evaluator_object,
            ContiguousDoubleArray xyz,
            ContiguousDoubleArray radii,
            const std::int64_t tile_rows,
            const double volume) {
            const auto values = [] (const ContiguousDoubleArray& array) {
                return std::vector<double>(
                    array.data(), array.data()+array.size());
            };
            const std::vector<double> xyz_values = values(xyz);
            const std::vector<double> radii_values = values(radii);
            using symmetrix::foundation_pipeline::
                FoundationPipelineReducedResult;
            const auto reduced_result_dict =
                [] (const FoundationPipelineReducedResult& result) {
                    py::dict output;
                    output["node_energies"] = result.node_energies;
                    output["atom_forces"] = result.atom_forces;
                    output["stress"] = result.stress;
                    output["electric_field_adj"] = result.electric_field_adj;
                    output["polarization"] = result.polarization;
                    return output;
                };
            if (py::isinstance<MACEKokkos<double>>(evaluator_object)) {
                auto& native =
                    evaluator_object.cast<MACEKokkos<double>&>();
                FoundationPipelineReducedResult result;
                {
                    py::gil_scoped_release release;
                    result = native
                        .compute_tiled_foundation_pipeline_evaluation(
                            xyz_values, radii_values, tile_rows, volume);
                }
                return reduced_result_dict(result);
            }
            if (py::isinstance<MACEKokkos<float>>(evaluator_object)) {
                auto& native =
                    evaluator_object.cast<MACEKokkos<float>&>();
                FoundationPipelineReducedResult result;
                {
                    py::gil_scoped_release release;
                    result = native
                        .compute_tiled_foundation_pipeline_evaluation(
                            xyz_values, radii_values, tile_rows, volume);
                }
                return reduced_result_dict(result);
            }
            throw py::type_error(
                "compute_tiled_foundation_pipeline_evaluation requires an "
                "MH0 evaluator");
        }, py::arg("evaluator"), py::arg("xyz"), py::arg("radii"),
        py::arg("tile_rows"), py::arg("volume"),
        "Run the staged tiled walk over the evaluator's prepared graph: "
        "every rendered stage runs once per type-grouped row tile inside "
        "that tile's window, the finalize runs once on the full window, and "
        "the forces and virial are accumulated in double precision. Serves "
        "one- and two-layer field-free standard MACE (including two-layer "
        "alchemical weights); field, LES, single-layer alchemical, parameter "
        "gradients, and adjoint reuse are refused by name.");
    m.def("compute_tile_v4_foundation_pipeline_evaluation",
        [] (py::object evaluator_object,
            ContiguousDoubleArray positions,
            ContiguousIntArray node_types,
            ContiguousDoubleArray cell,
            ContiguousIntArray pbc,
            const std::int64_t tile_atoms,
            const double volume,
            const std::size_t memory_budget_bytes,
            py::object electric_field_obj,
            const double field_volume,
            const bool compute_polarizability,
            const bool compute_becs,
            const double response_field_step,
            const double eps0,
            py::object atom_virtual_offsets_obj,
            py::object virtual_types_obj,
            py::object virtual_slots_obj,
            py::object slot_weights_obj) {
            const std::span<const double> pos_span(
                positions.data(), static_cast<std::size_t>(positions.size()));
            const std::span<const int> types_span(
                node_types.data(), static_cast<std::size_t>(node_types.size()));
            const std::span<const double> cell_span(
                cell.data(), static_cast<std::size_t>(cell.size()));
            const std::span<const int> pbc_span(
                pbc.data(), static_cast<std::size_t>(pbc.size()));

            ContiguousDoubleArray electric_field_arr;
            std::span<const double> electric_field_span;
            if (!electric_field_obj.is_none()) {
                electric_field_arr =
                    py::cast<ContiguousDoubleArray>(electric_field_obj);
                electric_field_span = std::span<const double>(
                    electric_field_arr.data(),
                    static_cast<std::size_t>(electric_field_arr.size()));
            }

            ContiguousIntArray offsets_arr;
            ContiguousIntArray vtypes_arr;
            ContiguousIntArray vslots_arr;
            ContiguousDoubleArray sweights_arr;
            std::span<const int> offsets_span;
            std::span<const int> vtypes_span;
            std::span<const int> vslots_span;
            std::span<const double> sweights_span;
            const bool any_alch = !atom_virtual_offsets_obj.is_none()
                || !virtual_types_obj.is_none()
                || !virtual_slots_obj.is_none()
                || !slot_weights_obj.is_none();
            if (any_alch) {
                if (atom_virtual_offsets_obj.is_none()
                    || virtual_types_obj.is_none()
                    || virtual_slots_obj.is_none()
                    || slot_weights_obj.is_none())
                    throw std::invalid_argument(
                        "tile-v4 alchemical evaluation requires all four "
                        "descriptor arrays (atom_virtual_offsets, virtual_types, "
                        "virtual_slots, slot_weights).");
                offsets_arr =
                    py::cast<ContiguousIntArray>(atom_virtual_offsets_obj);
                vtypes_arr =
                    py::cast<ContiguousIntArray>(virtual_types_obj);
                vslots_arr =
                    py::cast<ContiguousIntArray>(virtual_slots_obj);
                sweights_arr =
                    py::cast<ContiguousDoubleArray>(slot_weights_obj);
                offsets_span = std::span<const int>(
                    offsets_arr.data(),
                    static_cast<std::size_t>(offsets_arr.size()));
                vtypes_span = std::span<const int>(
                    vtypes_arr.data(),
                    static_cast<std::size_t>(vtypes_arr.size()));
                vslots_span = std::span<const int>(
                    vslots_arr.data(),
                    static_cast<std::size_t>(vslots_arr.size()));
                sweights_span = std::span<const double>(
                    sweights_arr.data(),
                    static_cast<std::size_t>(sweights_arr.size()));
            }

            using symmetrix::foundation_pipeline::
                FoundationPipelineReducedResult;
            const auto to_numpy = [] (const std::vector<double>& values) {
                py::array_t<double> arr(
                    static_cast<py::ssize_t>(values.size()));
                if (!values.empty())
                    std::memcpy(
                        arr.mutable_data(), values.data(),
                        values.size() * sizeof(double));
                return arr;
            };
            const auto reduced_result_dict =
                [&] (const FoundationPipelineReducedResult& result) {
                    py::dict output;
                    output["node_energies"] = to_numpy(result.node_energies);
                    output["atom_forces"] = to_numpy(result.atom_forces);
                    output["stress"] = to_numpy(result.stress);
                    output["electric_field_adj"] =
                        to_numpy(result.electric_field_adj);
                    output["polarization"] = to_numpy(result.polarization);
                    if (!result.polarizability.empty())
                        output["polarizability"] =
                            to_numpy(result.polarizability);
                    if (!result.becs.empty() || compute_becs)
                        output["becs"] = to_numpy(result.becs);
                    return output;
                };
            if (py::isinstance<MACEKokkos<double>>(evaluator_object)) {
                auto& native =
                    evaluator_object.cast<MACEKokkos<double>&>();
                typename MACEKokkos<double>::TileV4EvaluationOptions options;
                options.electric_field = electric_field_span;
                options.field_volume = field_volume;
                options.compute_polarizability = compute_polarizability;
                options.compute_becs = compute_becs;
                options.response_field_step = response_field_step;
                options.eps0 = eps0;
                options.atom_virtual_offsets = offsets_span;
                options.virtual_types = vtypes_span;
                options.virtual_slots = vslots_span;
                options.slot_weights = sweights_span;
                FoundationPipelineReducedResult result;
                {
                    py::gil_scoped_release release;
                    result = native
                        .compute_tile_v4_foundation_pipeline_evaluation(
                            pos_span, types_span, cell_span, pbc_span,
                            tile_atoms, volume, memory_budget_bytes, options);
                }
                return reduced_result_dict(result);
            }
            if (py::isinstance<MACEKokkos<float>>(evaluator_object)) {
                auto& native =
                    evaluator_object.cast<MACEKokkos<float>&>();
                typename MACEKokkos<float>::TileV4EvaluationOptions options;
                options.electric_field = electric_field_span;
                options.field_volume = field_volume;
                options.compute_polarizability = compute_polarizability;
                options.compute_becs = compute_becs;
                options.response_field_step = response_field_step;
                options.eps0 = eps0;
                options.atom_virtual_offsets = offsets_span;
                options.virtual_types = vtypes_span;
                options.virtual_slots = vslots_span;
                options.slot_weights = sweights_span;
                FoundationPipelineReducedResult result;
                {
                    py::gil_scoped_release release;
                    result = native
                        .compute_tile_v4_foundation_pipeline_evaluation(
                            pos_span, types_span, cell_span, pbc_span,
                            tile_atoms, volume, memory_budget_bytes, options);
                }
                return reduced_result_dict(result);
            }
            throw py::type_error(
                "compute_tile_v4_foundation_pipeline_evaluation requires an "
                "MH0 evaluator");
        },
        py::arg("evaluator"), py::arg("positions"), py::arg("node_types"),
        py::arg("cell"), py::arg("pbc"), py::arg("tile_atoms"),
        py::arg("volume"), py::arg("memory_budget_bytes") = 0,
        py::arg("electric_field") = py::none(),
        py::arg("field_volume") = 0.0,
        py::arg("compute_polarizability") = false,
        py::arg("compute_becs") = false,
        py::arg("response_field_step") = 1.6e-2,
        py::arg("eps0") = 8.8541878128e-12 / 1.602176634e-19 / 1e10,
        py::arg("atom_virtual_offsets") = py::none(),
        py::arg("virtual_types") = py::none(),
        py::arg("virtual_slots") = py::none(),
        py::arg("slot_weights") = py::none(),
        "Run tile-v4 memory-bounded spatial-tile streaming over the MH0 "
        "staged foundation pipeline using self-contained T-shell halo tiles.");
    m.def("_spatial_tile_host_worker_count",
        &symmetrix::spatial_tiles::spatial_tile_host_worker_count,
        "Return the host worker-thread count selected for spatial-tile "
        "construction after CPU affinity and thread-env caps.");
    // Device-view testing entries: the run stages the array-likes into
    // views in the evaluator's execution space and leaves the walk's
    // results on the device; the reader fences and copies those views
    // without running anything.
    m.def("run_tiled_foundation_pipeline_evaluation_for_testing",
        [] (py::object evaluator_object,
            ContiguousDoubleArray xyz,
            ContiguousDoubleArray radii,
            const std::int64_t tile_rows,
            const double volume) {
            const auto stage = [] (const ContiguousDoubleArray& array) {
                const std::size_t size =
                    static_cast<std::size_t>(array.size());
                if (size == 0)
                    return Kokkos::View<double*>();
                Kokkos::View<double*> view(
                    Kokkos::view_alloc("tiled walk testing coordinates",
                        Kokkos::WithoutInitializing),
                    size);
                using HostView = Kokkos::View<const double*,
                    Kokkos::HostSpace,
                    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                Kokkos::deep_copy(view, HostView(array.data(), size));
                return view;
            };
            if (py::isinstance<MACEKokkos<double>>(evaluator_object)) {
                auto& native = evaluator_object.cast<MACEKokkos<double>&>();
                const Kokkos::View<double*> xyz_view = stage(xyz);
                const Kokkos::View<double*> radii_view = stage(radii);
                {
                    py::gil_scoped_release release;
                    native.run_tiled_foundation_pipeline_evaluation(
                        xyz_view, radii_view, tile_rows, volume);
                }
                return py::none();
            }
            if (py::isinstance<MACEKokkos<float>>(evaluator_object)) {
                auto& native = evaluator_object.cast<MACEKokkos<float>&>();
                const Kokkos::View<double*> xyz_view = stage(xyz);
                const Kokkos::View<double*> radii_view = stage(radii);
                {
                    py::gil_scoped_release release;
                    native.run_tiled_foundation_pipeline_evaluation(
                        xyz_view, radii_view, tile_rows, volume);
                }
                return py::none();
            }
            throw py::type_error(
                "run_tiled_foundation_pipeline_evaluation_for_testing "
                "requires an MH0 evaluator");
        }, py::arg("evaluator"), py::arg("xyz"), py::arg("radii"),
        py::arg("tile_rows"), py::arg("volume"),
        "Run the staged tiled walk over the evaluator's prepared graph from "
        "device coordinate views and leave the finalised results in the "
        "evaluator's device views.");

    m.def("foundation_pipeline_result_views_for_testing",
        [] (py::object evaluator_object) {
            const auto copy = [] (const auto& view) {
                const auto host = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), view);
                return std::vector<double>(
                    host.data(), host.data()+host.extent(0));
            };
            const auto read_views = [&copy] (auto& native) {
                std::vector<double> node_energies;
                std::vector<double> atom_forces;
                std::vector<double> stress;
                {
                    py::gil_scoped_release release;
                    native.factorized_execution_space.fence(
                        "Foundation pipeline result views");
                    node_energies = copy(native.node_energies);
                    atom_forces = copy(native.atom_forces);
                    stress = copy(native.stress_tensor);
                }
                py::dict output;
                output["node_energies"] = shaped_array(node_energies,
                    {static_cast<py::ssize_t>(node_energies.size())});
                output["atom_forces"] = shaped_array(atom_forces,
                    {static_cast<py::ssize_t>(atom_forces.size())});
                output["stress"] = shaped_array(stress,
                    {static_cast<py::ssize_t>(stress.size())});
                return output;
            };
            if (py::isinstance<MACEKokkos<double>>(evaluator_object))
                return read_views(
                    evaluator_object.cast<MACEKokkos<double>&>());
            if (py::isinstance<MACEKokkos<float>>(evaluator_object))
                return read_views(
                    evaluator_object.cast<MACEKokkos<float>&>());
            throw py::type_error(
                "foundation_pipeline_result_views_for_testing requires an "
                "MH0 evaluator");
        }, py::arg("evaluator"),
        "Return the evaluator's node energies, atom forces and stress "
        "device views as NumPy copies taken after a fence; runs no "
        "evaluation or reduction.");
    m.def("_staged_training_optimizer_step",
        [] (const std::string& optimizer,
            py::array_t<double, py::array::c_style> params,
            py::array_t<double, py::array::c_style | py::array::forcecast> grads,
            py::object first_moment_obj,
            py::object second_moment_obj,
            py::object max_second_moment_obj,
            py::object momentum_obj,
            const std::vector<std::tuple<std::size_t, std::size_t, double, double>>& slices,
            int step_count,
            double beta1,
            double beta2,
            double epsilon,
            bool amsgrad,
            double momentum_coeff,
            bool nesterov,
            double clip_norm) {
            const auto p_info = params.request();
            const auto g_info = grads.request();
            if (p_info.size != g_info.size)
                throw std::invalid_argument("Parameter and gradient buffer lengths differ.");
            const std::size_t n = static_cast<std::size_t>(p_info.size);
            double* p_ptr = static_cast<double*>(p_info.ptr);
            const double* g_ptr = static_cast<const double*>(g_info.ptr);

            auto extract_opt = [&](py::object obj) -> double* {
                if (obj.is_none())
                    return nullptr;
                auto arr = obj.cast<py::array_t<double, py::array::c_style>>();
                const auto info = arr.request();
                if (static_cast<std::size_t>(info.size) != n)
                    throw std::invalid_argument("Optimizer state buffer length mismatch.");
                return static_cast<double*>(info.ptr);
            };
            double* m1_ptr = extract_opt(first_moment_obj);
            double* m2_ptr = extract_opt(second_moment_obj);
            double* vmax_ptr = extract_opt(max_second_moment_obj);
            double* mom_ptr = extract_opt(momentum_obj);

            double grad_norm = 0.0;
            double clip_coeff = 1.0;
            bool non_finite = false;
            {
                py::gil_scoped_release release;
                double sum_sq = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double g = g_ptr[i];
                    if (!std::isfinite(g)) {
                        non_finite = true;
                        break;
                    }
                    sum_sq += g * g;
                }
                if (!non_finite) {
                    grad_norm = std::sqrt(sum_sq);
                    if (!std::isfinite(grad_norm)) {
                        non_finite = true;
                    } else {
                        if (clip_norm > 0.0 && grad_norm > clip_norm)
                            clip_coeff = clip_norm / grad_norm;
                        const bool is_sgd = (optimizer == "sgd");
                        const bool is_adamw = (optimizer == "adamw");
                        const double inv_bias1 = is_sgd ? 1.0 : 1.0 / (1.0 - std::pow(beta1, step_count));
                        const double inv_bias2 = is_sgd ? 1.0 : 1.0 / (1.0 - std::pow(beta2, step_count));
                        const double one_m_b1 = 1.0 - beta1;
                        const double one_m_b2 = 1.0 - beta2;
                        for (const auto& [off, len, lr, wd] : slices) {
                            const std::size_t end = off + len;
                            if (is_sgd) {
                                for (std::size_t i = off; i < end; ++i) {
                                    double g = g_ptr[i] * clip_coeff;
                                    if (wd != 0.0)
                                        g += wd * p_ptr[i];
                                    if (momentum_coeff != 0.0) {
                                        double b = (step_count == 1)
                                            ? g
                                            : (mom_ptr[i] * momentum_coeff + g);
                                        mom_ptr[i] = b;
                                        g = nesterov ? (g + momentum_coeff * b) : b;
                                    }
                                    p_ptr[i] -= lr * g;
                                }
                            } else {
                                const double decay_mult = is_adamw ? (1.0 - lr * wd) : 1.0;
                                for (std::size_t i = off; i < end; ++i) {
                                    double p = p_ptr[i];
                                    double g = g_ptr[i] * clip_coeff;
                                    if (is_adamw && wd != 0.0) {
                                        p *= decay_mult;
                                    } else if (!is_adamw && wd != 0.0) {
                                        g += wd * p;
                                    }
                                    const double m1 = beta1 * m1_ptr[i] + one_m_b1 * g;
                                    const double m2 = beta2 * m2_ptr[i] + one_m_b2 * g * g;
                                    m1_ptr[i] = m1;
                                    m2_ptr[i] = m2;
                                    double denom_m = m2;
                                    if (amsgrad) {
                                        const double vm = vmax_ptr[i] > m2 ? vmax_ptr[i] : m2;
                                        vmax_ptr[i] = vm;
                                        denom_m = vm;
                                    }
                                    p -= lr * (m1 * inv_bias1) / (std::sqrt(denom_m * inv_bias2) + epsilon);
                                    p_ptr[i] = p;
                                }
                            }
                        }
                    }
                }
            }
            if (non_finite)
                throw std::invalid_argument("Gradient contains non-finite values.");
            return std::make_pair(grad_norm, clip_coeff);
        });
    m.def("_metal_device_name", &symmetrix_metal_device_name,
        "Return the name of the Metal GPU used by metal=True, or an empty string.");
    bind_mace_kokkos<double>(m, "MACEKokkos");
    bind_mace_kokkos<float>(m, "MACEKokkosFloat");
}
