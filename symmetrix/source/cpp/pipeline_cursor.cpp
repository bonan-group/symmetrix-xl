// Private pybind handle for the Task-2 persistent MH1 forward cursor.
//
// The cursor itself is library code (`mh1_pipeline_cursor.hpp`); this TU only
// publishes it, its captured logical states, and the native comparisons the
// lockstep qualification needs. Nothing here downloads a logical payload: a
// state view is a set of Task-1 descriptors over the workspace's own buffers,
// and both comparison and transition verification reduce on the native
// execution space. `_state_field` is the explicit single-field exception: it
// exports one named field for the lockstep adapter, never a whole-state payload.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mh1_pipeline_binding.hpp"
#include "foundation_pipeline_cursor.hpp"
#include "foundation_pipeline_runtime.hpp"
#include "pipeline_state.hpp"
#ifdef KOKKOS_ENABLE_HIP
#include "mace_local_foundation_halo.hpp"
#endif

namespace py = pybind11;

namespace {

using namespace symmetrix::pipeline_state;
using symmetrix::mh1_pipeline::binding::Mh1PipelineCursorHandle;
using symmetrix::mh1_pipeline::binding::Mh1PipelineStateSnapshot;
using symmetrix::mh1_pipeline::Mh1PipelineForwardStateMetadata;

template <typename Precision>
struct FoundationPipelineCursorHandle {
    py::object evaluator;
    std::shared_ptr<
        symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>> cursor;
    mutable std::uint64_t state_access_generation = 0;
};

struct FoundationPipelineStateSnapshot {
    PipelineStateSnapshot state;
};

PipelineComparisonPolicy policy_from_python(const py::object& object)
{
    PipelineComparisonPolicy policy;
    if (object.is_none())
        return policy;
    const py::dict declared = object.cast<py::dict>();
    if (declared.contains("atol"))
        policy.atol = declared["atol"].cast<double>();
    if (declared.contains("rtol"))
        policy.rtol = declared["rtol"].cast<double>();
    if (declared.contains("max_ulp") && !declared["max_ulp"].is_none())
        policy.max_ulp = declared["max_ulp"].cast<double>();
    if (declared.contains("ulp_advisory"))
        policy.ulp_advisory = declared["ulp_advisory"].cast<bool>();
    return policy;
}

py::dict state_view_dict(const PipelineStateView& view)
{
    py::dict result;
    result["backend"] = view.backend;
    result["checkpoint"] = view.checkpoint;
    py::dict fields;
    for (const auto& [name, field] : view.fields) {
        py::dict entry;
        entry["dtype"] = pipeline_dtype_name(field.dtype);
        entry["space"] = field.space == PipelineMemorySpace::device
            ? "device" : "host";
        entry["shape"] = field.shape;
        entry["active_elements"] = field.active_elements;
        entry["capacity_elements"] = field.capacity_elements;
        entry["valid"] = field.valid;
        entry["partial_validity"] = field.partial_validity;
        entry["determinism"] = pipeline_determinism_name(field.determinism);
        entry["exact"] = field.exact;
        entry["alias_group"] = field.alias_group;
        entry["alias_relation"] = field.alias_relation;
        entry["exact_alias_of"] = field.exact_alias_of;
        entry["leading_guard_elements"] = field.leading_guard_elements;
        entry["trailing_guard_elements"] = field.trailing_guard_elements;
        entry["nonzero_required"] = field.nonzero_required;
        py::dict policies;
        for (const auto& [backend, policy] : field.declared_policies) {
            py::dict value;
            value["atol"] = policy.atol;
            value["rtol"] = policy.rtol;
            policies[py::str(backend)] = value;
        }
        entry["declared_policies"] = policies;
        fields[py::str(name)] = entry;
    }
    result["fields"] = fields;
    return result;
}

py::dtype state_field_dtype(const PipelineFieldDType dtype)
{
    switch (dtype) {
    case PipelineFieldDType::int32:
        return py::dtype::of<std::int32_t>();
    case PipelineFieldDType::float32:
        return py::dtype::of<float>();
    case PipelineFieldDType::float64:
        return py::dtype::of<double>();
    }
    throw std::logic_error("Unknown pipeline field dtype.");
}

std::vector<py::ssize_t> state_field_shape(const PipelineFieldView& field)
{
    std::vector<py::ssize_t> shape;
    shape.reserve(field.shape.size());
    std::int64_t elements = 1;
    for (const std::int64_t extent : field.shape) {
        if (extent < 0 || (extent != 0 && elements > field.active_elements/extent))
            throw std::logic_error("Pipeline field logical shape is invalid.");
        shape.push_back(static_cast<py::ssize_t>(extent));
        elements *= extent;
    }
    if (elements != field.active_elements)
        throw std::logic_error(
            "Pipeline field logical shape does not match its active extent.");
    return shape;
}

template <typename Value>
void copy_device_state_field(const PipelineFieldView& field, py::array& result)
{
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using DeviceMemory = typename ExecutionSpace::memory_space;
    using HostUnmanaged = Kokkos::View<Value*, Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged>;
    using DeviceUnmanaged = Kokkos::View<const Value*, DeviceMemory,
        Kokkos::MemoryUnmanaged>;
    const auto count = static_cast<std::size_t>(field.active_elements);
    if (count == 0)
        return;
    ExecutionSpace space;
    HostUnmanaged host(static_cast<Value*>(result.mutable_data()), count);
    const auto* data = static_cast<const Value*>(field.data);
    const auto stride = field.item_stride_bytes == 0
        ? sizeof(Value)
        : static_cast<std::size_t>(field.item_stride_bytes);
    if (stride == sizeof(Value)) {
        Kokkos::deep_copy(space, host, DeviceUnmanaged(data, count));
    } else {
        Kokkos::View<Value*, DeviceMemory> contiguous("pipeline state field copy", count);
        Kokkos::parallel_for(
            "pipeline state field stride copy",
            Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(
                space, 0, count),
            KOKKOS_LAMBDA (const std::size_t index) {
                contiguous(index) = *reinterpret_cast<const Value*>(
                    reinterpret_cast<const char*>(data)+index*stride);
            });
        Kokkos::deep_copy(space, host, contiguous);
    }
    space.fence("Pipeline state field host copy");
}

py::array state_field_array(const PipelineStateView& state,
    const std::string& name, const py::object& owner)
{
    const auto found = state.fields.find(name);
    if (found == state.fields.end())
        throw std::invalid_argument("unknown pipeline state field: " + name);
    const auto& field = found->second;
    if (!field.valid)
        throw std::invalid_argument(
            "pipeline state field '" + name + "' is not valid at "
            + state.checkpoint);
    const auto shape = state_field_shape(field);
    const auto dtype = state_field_dtype(field.dtype);
    if (field.space == PipelineMemorySpace::host) {
        std::vector<py::ssize_t> strides(shape.size());
        py::ssize_t next = static_cast<py::ssize_t>(
            field.item_stride_bytes == 0
                ? pipeline_dtype_size(field.dtype)
                : field.item_stride_bytes);
        for (std::size_t index = shape.size(); index-- > 0;) {
            strides[index] = next;
            next *= shape[index];
        }
        py::array result(dtype, shape, strides, field.data, owner);
        result.attr("flags").attr("writeable") = false;
        return result;
    }
    py::array result(dtype, shape);
    switch (field.dtype) {
    case PipelineFieldDType::int32:
        copy_device_state_field<std::int32_t>(field, result);
        break;
    case PipelineFieldDType::float32:
        copy_device_state_field<float>(field, result);
        break;
    case PipelineFieldDType::float64:
        copy_device_state_field<double>(field, result);
        break;
    }
    result.attr("flags").attr("writeable") = false;
    return result;
}

py::dict comparison_dict(const PipelineComparisonReport& report)
{
    py::dict result;
    result["backend"] = report.backend;
    result["checkpoint"] = report.checkpoint;
    result["ok"] = report.ok;
    result["coverage_reduced"] = report.coverage_reduced;
    result["structural_errors"] = report.structural_errors;
    result["failing_fields"] = report.failing_fields;
    result["device_to_host_payload_bytes"] = report.device_to_host_payload_bytes;
    result["device_to_host_bytes"] = report.device_to_host_bytes;
    py::dict fields;
    for (const auto& field : report.fields) {
        py::dict entry;
        entry["name"] = field.name;
        entry["dtype"] = pipeline_dtype_name(field.dtype);
        entry["determinism"] = pipeline_determinism_name(field.determinism);
        entry["compared"] = field.compared;
        entry["compared_elements"] = field.compared_elements;
        entry["atol"] = field.policy.atol;
        entry["rtol"] = field.policy.rtol;
        entry["bitwise"] = field.policy.bitwise;
        entry["exact"] = field.policy.exact;
        entry["policy_source"] = field.policy.source;
        entry["max_ulp"] = field.policy.max_ulp
            ? py::cast(*field.policy.max_ulp) : py::none();
        entry["ulp_advisory"] = field.policy.ulp_advisory;
        entry["ulp_excess_count"] = field.ulp_excess_count;
        entry["max_ulp_distance"] = field.max_ulp_distance;
        entry["first_mismatch_index"] = field.first_mismatch_index;
        entry["first_reference"] = field.first_reference;
        entry["first_candidate"] = field.first_candidate;
        entry["mismatch_count"] = field.mismatch_count;
        entry["max_abs_error"] = field.max_abs_error;
        entry["max_abs_reference"] = field.max_abs_reference;
        entry["max_rel_error"] = field.max_rel_error;
        entry["bitwise_drift"] = field.bitwise_drift;
        entry["bitwise_drift_count"] = field.bitwise_drift_count;
        entry["first_bitwise_drift_index"] = field.first_bitwise_drift_index;
        entry["first_nonfinite_index"] = field.first_nonfinite_index;
        entry["policy_failed"] = field.policy_failed;
        fields[py::str(field.name)] = entry;
    }
    result["fields"] = fields;
    return result;
}

py::dict metadata_dict(const Mh1PipelineForwardStateMetadata& metadata)
{
    py::dict result;
    result["bundle_generation"] = metadata.bundle_generation;
    result["l0_pack_generation"] = metadata.l0_pack_generation;
    result["l1_pack_generation"] = metadata.l1_pack_generation;
    result["h1_probe_generation"] = metadata.h1_probe_generation;
    result["h1_artifact_generation"] = metadata.h1_artifact_generation;
    result["h1_probe_artifact_generation"] =
        metadata.h1_probe_artifact_generation;
    result["l0_route"] = metadata.l0_route;
    result["l0_route_reason"] = metadata.l0_route_reason;
    result["l0_projection_backend"] = metadata.l0_projection_backend;
    result["l0_route_requested"] = metadata.l0_route_requested;
    result["l0_route_evaluated"] = metadata.l0_route_evaluated;
    result["projection_gemms"] = metadata.projection_gemms;
    result["num_nodes"] = metadata.num_nodes;
    result["num_edges"] = metadata.num_edges;
    return result;
}

py::dict step_dict(
    const symmetrix::mh1_pipeline::Mh1PipelineForwardStep& step)
{
    py::dict result;
    result["checkpoint"] = step.checkpoint;
    result["executed"] = step.executed;
    result["memoized"] = step.memoized;
    return result;
}

py::dict signatures_dict(
    const std::map<std::string, PipelineFieldSignature>& signatures)
{
    py::dict result;
    for (const auto& [name, signature] : signatures) {
        py::dict entry;
        entry["elements"] = signature.elements;
        entry["sum0"] = signature.sum0;
        entry["sum1"] = signature.sum1;
        entry["tail_elements"] = signature.tail_elements;
        entry["tail_sum0"] = signature.tail_sum0;
        entry["tail_sum1"] = signature.tail_sum1;
        result[py::str(name)] = entry;
    }
    return result;
}

std::vector<std::string> field_selection(const py::object& object)
{
    std::vector<std::string> fields;
    if (object.is_none())
        return fields;
    for (const auto& entry : object.cast<py::sequence>())
        fields.push_back(entry.cast<std::string>());
    return fields;
}

std::map<std::string, PipelineComparisonPolicy> field_policy_overrides(
    const PipelineStateView& reference,
    const PipelineStateView& development,
    const PipelineComparisonPolicy& policy,
    const std::vector<std::string>& fields)
{
    std::map<std::string, PipelineComparisonPolicy> overrides;
    if (!fields.empty()) {
        for (const auto& name : fields)
            overrides.emplace(name, policy);
        return overrides;
    }
    for (const auto& entry : reference.fields)
        overrides.emplace(entry.first, policy);
    for (const auto& entry : development.fields)
        overrides.emplace(entry.first, policy);
    return overrides;
}

py::dict cursor_report(const Mh1PipelineCursorHandle& handle)
{
    if (handle.is_float64())
        return symmetrix::mh1_pipeline::binding::forward_report_to_dict(
            handle.cursor64->report());
    return symmetrix::mh1_pipeline::binding::forward_report_to_dict(
        handle.cursor->report());
}

py::dict cursor_reverse_report(const Mh1PipelineCursorHandle& handle)
{
    if (handle.is_float64())
        return symmetrix::mh1_pipeline::binding::reverse_report_to_dict(
            handle.cursor64->reverse_report());
    return symmetrix::mh1_pipeline::binding::reverse_report_to_dict(
        handle.cursor->reverse_report());
}

py::dict cursor_state(const Mh1PipelineCursorHandle& handle)
{
    if (handle.is_float64())
        return state_view_dict(handle.cursor64->state_view().view);
    return state_view_dict(handle.cursor->state_view().view);
}

Mh1PipelineForwardStateMetadata cursor_metadata(
    const Mh1PipelineCursorHandle& handle)
{
    if (handle.is_float64())
        return handle.cursor64->state_metadata();
    return handle.cursor->state_metadata();
}

py::dict cursor_signatures(const Mh1PipelineCursorHandle& handle)
{
    if (handle.is_float64())
        return signatures_dict(handle.cursor64->field_signatures());
    return signatures_dict(handle.cursor->field_signatures());
}

py::dict foundation_report(
    const symmetrix::foundation_pipeline::FoundationPipelineReport& report)
{
    py::dict result;
    result["transitions"] = report.transitions;
    result["launch_stage_ids"] = report.launch_stage_ids;
    return result;
}

py::array_t<double> foundation_result_array(const std::vector<double>& values)
{
    // The cursor's reduced result is a host copy of the device mirrors; the
    // array owns one more copy so a caller can never reach evaluator state.
    py::array_t<double> array(static_cast<py::ssize_t>(values.size()));
    if (!values.empty())
        std::memcpy(array.mutable_data(), values.data(),
            values.size()*sizeof(double));
    return array;
}

py::dict foundation_reduced_result(
    const symmetrix::foundation_pipeline::FoundationPipelineReducedResult& result)
{
    py::dict output;
    output["node_energies"] = foundation_result_array(result.node_energies);
    output["atom_forces"] = foundation_result_array(result.atom_forces);
    output["stress"] = foundation_result_array(result.stress);
    output["electric_field_adj"] =
        foundation_result_array(result.electric_field_adj);
    output["polarization"] = foundation_result_array(result.polarization);
    return output;
}

py::dict foundation_segmented_result(
    const symmetrix::foundation_pipeline::FoundationPipelineSegmentedResult& result)
{
    py::dict output;
    output["node_energies"] = foundation_result_array(result.node_energies);
    output["atom_forces"] = foundation_result_array(result.atom_forces);
    output["stresses"] = foundation_result_array(result.stresses);
    if (!result.polarizations.empty())
        output["polarizations"] = foundation_result_array(result.polarizations);
    return output;
}

template <typename Precision>
FoundationPipelineStateSnapshot foundation_snapshot(
    const FoundationPipelineCursorHandle<Precision>& handle)
{
    return {copy_pipeline_state(handle.cursor->state_view())};
}

} // namespace

namespace {

void bind_foundation_pipeline_state_snapshot(py::module_& m)
{
    // Staged tile-window seams (packet ABI 8): one packet view over the
    // captured graph and the evaluator's walk window. Arrays cross the GIL
    // boundary as copies, and every native call runs with the GIL released.
    py::class_<FoundationPipelineTileWindow>(m,
        "_FoundationPipelinePacketView",
        "The resolved tile window and graph extents of one staged launch "
        "packet (packet ABI 8).")
        .def_readonly("nodes", &FoundationPipelineTileWindow::nodes)
        .def_readonly("active_edges",
            &FoundationPipelineTileWindow::active_edges)
        .def_readonly("row_begin",
            &FoundationPipelineTileWindow::row_begin)
        .def_readonly("row_count",
            &FoundationPipelineTileWindow::row_count)
        .def_readonly("edge_begin",
            &FoundationPipelineTileWindow::edge_begin)
        .def_readonly("edge_count",
            &FoundationPipelineTileWindow::edge_count)
        .def_property_readonly("receiver_offsets",
            [] (const FoundationPipelineTileWindow& self) {
                py::array_t<std::int32_t> result(
                    static_cast<py::ssize_t>(self.receiver_offsets.size()));
                for (std::size_t index=0; index<self.receiver_offsets.size();
                     ++index)
                    result.mutable_data()[index] =
                        self.receiver_offsets[index];
                return result;
            });
    const auto window_values = [] (const py::object& window) {
        std::array<std::int64_t, 4> values{0, -1, 0, -1};
        if (!window.is_none()) {
            const auto sequence = window.cast<py::sequence>();
            if (py::len(sequence) != 4)
                throw py::value_error(
                    "tile window must be (row_begin, row_count, "
                    "edge_begin, edge_count)");
            for (std::size_t index=0; index<4; ++index)
                values[index] = sequence[static_cast<py::ssize_t>(index)]
                    .cast<std::int64_t>();
        }
        return values;
    };
    m.def("foundation_pipeline_packet_for_testing",
        [window_values] (py::object evaluator, const py::object& window,
                         const bool attach_receiver_offsets) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            const auto values = window_values(window);
            FoundationPipelineTileWindow probe;
            {
                py::gil_scoped_release release;
                probe = native.foundation_pipeline_tile_window(
                    values[0], values[1], values[2], values[3],
                    attach_receiver_offsets);
            }
            return probe;
        }, py::arg("evaluator"), py::arg("window") = py::none(),
        py::arg("attach_receiver_offsets") = true,
        "Build one staged launch packet over the captured graph with the "
        "requested tile window (None is the full window) and return its "
        "resolved fields; a bad window is refused by name when the packet "
        "is built. attach_receiver_offsets=False models a producer with "
        "no host receiver-offset mirror, which the packet build refuses "
        "by name for a declared window.");
    m.def("foundation_pipeline_set_tile_window_for_testing",
        [window_values] (py::object evaluator, const py::object& window) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            const auto values = window_values(window);
            {
                py::gil_scoped_release release;
                native.set_foundation_pipeline_tile_window(
                    values[0], values[1], values[2], values[3]);
            }
        }, py::arg("evaluator"), py::arg("window") = py::none(),
        "Set the tile window the next staged evaluation carries in its "
        "launch packets; the window is one-shot (the evaluation's "
        "finalize consumes it and a graph rebuild clears it), and None "
        "restores the full window.");
    py::class_<FoundationPipelineTile>(m, "_FoundationPipelineTileView",
        "One type-grouped row tile of the staged graph (packet ABI 8): a "
        "contiguous run of receiver rows in the type-grouped row order "
        "with its compact active edge range and its per-tile node_to_row "
        "and receiver_offsets views (global row and edge indices; a node "
        "whose receiver row is outside the tile keeps -1).")
        .def_readonly("row_begin", &FoundationPipelineTile::row_begin)
        .def_readonly("row_count", &FoundationPipelineTile::row_count)
        .def_readonly("edge_begin", &FoundationPipelineTile::edge_begin)
        .def_readonly("edge_count", &FoundationPipelineTile::edge_count)
        .def_property_readonly("node_to_row",
            [] (const FoundationPipelineTile& self) {
                py::array_t<std::int32_t> result(
                    static_cast<py::ssize_t>(self.node_to_row.size()));
                for (std::size_t index=0; index<self.node_to_row.size();
                     ++index)
                    result.mutable_data()[index] =
                        self.node_to_row[index];
                return result;
            })
        .def_property_readonly("receiver_offsets",
            [] (const FoundationPipelineTile& self) {
                py::array_t<std::int32_t> result(
                    static_cast<py::ssize_t>(
                        self.receiver_offsets.size()));
                for (std::size_t index=0;
                     index<self.receiver_offsets.size(); ++index)
                    result.mutable_data()[index] =
                        self.receiver_offsets[index];
                return result;
            });
    m.def("foundation_pipeline_tiles_for_testing",
        [] (py::object evaluator, const std::int64_t tile_rows) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            std::vector<FoundationPipelineTile> tiles;
            {
                py::gil_scoped_release release;
                tiles = native.foundation_pipeline_tiles(tile_rows);
            }
            return tiles;
        }, py::arg("evaluator"), py::arg("tile_rows"),
        "The type-grouped row tiles of the captured graph: consecutive "
        "runs of tile_rows receiver rows in the type-grouped row order, "
        "each with its compact active edge range (exactly the compact "
        "edges of the tile's rows) and its per-tile node_to_row and "
        "receiver_offsets views; tile_rows must be positive.");
    // Staged distributed entries: test seams over the native three-phase
    // protocol. Arrays cross the GIL boundary as copies, and every native
    // call runs with the GIL released.
    const auto upload_doubles = [] (const char* label,
                                    const py::object& object) {
        const auto array = object.cast<py::array_t<double,
            py::array::c_style | py::array::forcecast>>();
        const auto count = static_cast<std::size_t>(array.size());
        Kokkos::View<double*> view(std::string(label), count);
        if (count != 0) {
            const auto host = Kokkos::create_mirror_view(view);
            for (std::size_t index=0; index<count; ++index)
                host(index) = array.data()[index];
            Kokkos::deep_copy(view, host);
        }
        return Kokkos::View<const double*>(view);
    };
    m.def("begin_foundation_distributed_evaluation_for_testing",
        [upload_doubles] (py::object evaluator, const py::object& xyz_object,
                          const py::object& radii_object,
                          const std::uint64_t execution_graph_generation) {
            const auto xyz = upload_doubles(
                "Foundation distributed xyz", xyz_object);
            const auto radii = upload_doubles(
                "Foundation distributed radii", radii_object);
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::gil_scoped_release release;
            native.begin_foundation_distributed_evaluation(
                xyz, radii, execution_graph_generation);
        }, py::arg("evaluator"), py::arg("xyz"), py::arg("radii"),
        py::arg("execution_graph_generation") = 0,
        "Run the staged distributed prefix phase on the prepared graph.");
    m.def("continue_foundation_distributed_evaluation_for_testing",
        [] (py::object evaluator, py::array_t<float,
               py::array::c_style | py::array::forcecast> communicated) {
            const auto info = communicated.request();
            if (info.ndim != 3)
                throw std::invalid_argument(
                    "communicated_h1 must be [features][num_LM][channels].");
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::gil_scoped_release release;
            const std::size_t rows = static_cast<std::size_t>(info.shape[0]);
            const std::size_t hidden = static_cast<std::size_t>(info.shape[1]);
            const std::size_t channels = static_cast<std::size_t>(info.shape[2]);
            Kokkos::View<float***, Kokkos::LayoutRight> staged(
                std::string("Foundation communicated H1"), rows, hidden, channels);
            Kokkos::deep_copy(staged,
                Kokkos::View<const float***, Kokkos::LayoutRight,
                    Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                    static_cast<const float*>(info.ptr), rows, hidden, channels));
            native.continue_foundation_distributed_evaluation(staged);
        }, py::arg("evaluator"), py::arg("communicated_h1"),
        "Copy the communicated H1 into the slab and run to r1_reverse.");
    // Slab values leave the GIL-free region as a vector; the array is built
    // once the GIL is held again.
    const auto slab_values = [] (
            const Kokkos::View<float***, Kokkos::LayoutRight>& slab) {
        const auto host = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), slab);
        std::vector<float> values(slab.size());
        std::size_t index = 0;
        for (std::size_t row=0; row<slab.extent(0); ++row)
            for (std::size_t lm=0; lm<slab.extent(1); ++lm)
                for (std::size_t channel=0; channel<slab.extent(2); ++channel)
                    values[index++] = host(row, lm, channel);
        return values;
    };
    const auto slab_array = [] (
            const Kokkos::View<float***, Kokkos::LayoutRight>& slab,
            const std::vector<float>& values) {
        const std::vector<py::ssize_t> shape{
            static_cast<py::ssize_t>(slab.extent(0)),
            static_cast<py::ssize_t>(slab.extent(1)),
            static_cast<py::ssize_t>(slab.extent(2))};
        py::array_t<float> result(shape);
        for (std::size_t index=0; index<values.size(); ++index)
            result.mutable_data()[index] = values[index];
        return result;
    };
    const auto export_slab = [slab_values, slab_array] (
            MACEKokkos<float>& native,
            Kokkos::View<float***, Kokkos::LayoutRight>
                (MACEKokkos<float>::*view)() const,
            const char* fence) {
        const auto slab = (native.*view)();
        std::vector<float> values;
        {
            py::gil_scoped_release release;
            native.factorized_execution_space.fence(fence);
            values = slab_values(slab);
        }
        return slab_array(slab, values);
    };
    m.def("foundation_pipeline_h1_view_for_testing",
        [export_slab] (py::object evaluator) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            return export_slab(native,
                &MACEKokkos<float>::foundation_pipeline_h1_view,
                "Foundation H1 slab export");
        }, py::arg("evaluator"),
        "The h1 slab as [rows][num_LM][num_channels] float32.");
    m.def("foundation_pipeline_h1_adj_view_for_testing",
        [export_slab] (py::object evaluator) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            return export_slab(native,
                &MACEKokkos<float>::foundation_pipeline_h1_adj_view,
                "Foundation H1 adjoint slab export");
        }, py::arg("evaluator"),
        "The h1_adj slab as [rows][num_LM][num_channels] float32.");
    m.def("foundation_pipeline_node_to_row_for_testing", [] (py::object evaluator) {
        auto& native = evaluator.cast<MACEKokkos<float>&>();
        py::array_t<std::int32_t> result(static_cast<py::ssize_t>(
            native.foundation_pipeline_node_to_row.extent(0)));
        {
            py::gil_scoped_release release;
            native.factorized_execution_space.fence("Foundation node to row export");
            const auto host = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), native.foundation_pipeline_node_to_row);
            for (std::size_t index=0; index<host.extent(0); ++index)
                result.mutable_data()[index] = host(index);
        }
        return result;
    }, py::arg("evaluator"),
    "The feature-node inverse row map of the prepared graph.");
    const auto row_elements = [] (MACEKokkos<float>& native) {
        return static_cast<std::size_t>(native.num_LM)
            *static_cast<std::size_t>(
                native.foundation_stage_topology.channels);
    };
    m.def("pack_foundation_h1_for_testing",
        [row_elements] (py::object evaluator, const int row) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::array_t<double> result(
                static_cast<py::ssize_t>(row_elements(native)));
            py::gil_scoped_release release;
            native.pack_foundation_h1(row, result.mutable_data());
            return result;
        }, py::arg("evaluator"), py::arg("row"),
        "One h1 row as num_LM * num_channels doubles.");
    m.def("pack_foundation_h1_adj_for_testing",
        [row_elements] (py::object evaluator, const int row) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::array_t<double> result(
                static_cast<py::ssize_t>(row_elements(native)));
            py::gil_scoped_release release;
            native.pack_foundation_h1_adj(row, result.mutable_data());
            return result;
        }, py::arg("evaluator"), py::arg("row"),
        "One h1_adj row as num_LM * num_channels doubles.");
    m.def("add_foundation_h1_adj_for_testing",
        [row_elements] (py::object evaluator, const int row,
                        py::array_t<double,
                            py::array::c_style | py::array::forcecast> values) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            if (static_cast<std::size_t>(values.size()) != row_elements(native))
                throw std::invalid_argument(
                    "an h1_adj row holds num_LM * num_channels values.");
            py::gil_scoped_release release;
            native.add_foundation_h1_adj(row, values.data());
        }, py::arg("evaluator"), py::arg("row"), py::arg("values"),
        "Add one communicated h1_adj row into the slab.");
    const auto finish_distributed = [] (py::object evaluator, const double volume) {
        auto& native = evaluator.cast<MACEKokkos<float>&>();
        std::vector<double> energies;
        std::vector<double> forces;
        std::vector<double> stress;
        {
            py::gil_scoped_release release;
            native.finish_foundation_distributed_evaluation(volume);
            const auto host_copy = [] (const auto& view) {
                const auto host = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), view);
                return std::vector<double>(
                    host.data(), host.data()+host.size());
            };
            energies = host_copy(native.node_energies);
            forces = host_copy(native.atom_forces);
            // The native suffix reduces the stress only for a positive
            // volume and never clears the tensor, so a non-positive
            // volume publishes a loud absence rather than a stale value.
            if (volume > 0.0)
                stress = host_copy(native.stress_tensor);
        }
        const auto array_of = [] (const std::vector<double>& values) {
            py::array_t<double> result(
                static_cast<py::ssize_t>(values.size()));
            for (std::size_t index=0; index<values.size(); ++index)
                result.mutable_data()[index] = values[index];
            return result;
        };
        py::dict result;
        result["node_energies"] = array_of(energies);
        result["atom_forces"] = array_of(forces);
        if (volume > 0.0)
            result["stress"] = array_of(stress);
        return result;
    };
    m.def("finish_foundation_distributed_evaluation_for_testing", finish_distributed,
        py::arg("evaluator"), py::arg("volume") = 0.0,
        "Run the staged distributed suffix phase and return the reduced results.");
#ifdef KOKKOS_ENABLE_HIP
    using Halo = symmetrix::LocalFoundationHalo;
    using Collective = symmetrix::DeviceCollective;
    m.def("_local_hip_bus_id", [] {
        int device = 0;
        char bus[32]{};
        symmetrix::HaloStream::check(hipGetDevice(&device));
        symmetrix::HaloStream::check(hipDeviceGetPCIBusId(bus, sizeof(bus), device));
        return std::string(bus);
    });
    m.def("_local_rccl_id", [] {
        const auto id = Collective::unique_id();
        return py::bytes(id.bytes, sizeof(id.bytes));
    });
    py::class_<Halo>(m, "_LocalFoundationHalo")
        .def(py::init([](const py::bytes& key, int rank, int size, bool overlap) {
            Collective::UniqueId id{};
            const std::string bytes = key;
            if (bytes.size() != sizeof(id.bytes))
                throw std::invalid_argument("Invalid RCCL bootstrap ID");
            std::memcpy(id.bytes, bytes.data(), bytes.size());
            py::gil_scoped_release release;
            return std::make_unique<Halo>(id, rank, size, overlap);
        }))
        .def("prepare_domain", [](Halo& halo, MACEKokkos<float>& model,
                py::array_t<double, py::array::c_style> positions,
                py::array_t<int, py::array::c_style> types,
                py::array_t<double, py::array::c_style> cell,
                py::array_t<double, py::array::c_style> inverse,
                double cutoff, std::array<int, 3> grid) {
            const std::span<const double> x(positions.data(), positions.size());
            const std::span<const int> t(types.data(), types.size());
            const std::span<const double> h(cell.data(), cell.size());
            const std::span<const double> inv(inverse.data(), inverse.size());
            Halo::Domain domain;
            {
                py::gil_scoped_release release;
                domain = halo.prepare_domain(model, x, t, h, inv, cutoff, grid);
            }
            py::array_t<int> local(domain.local.size());
            std::copy(domain.local.begin(), domain.local.end(), local.mutable_data());
            return py::make_tuple(domain.owners, domain.edges, local);
        })
        .def("prepare", [](Halo& halo, MACEKokkos<float>& model, int owned,
                const std::vector<int>& rows, const std::vector<int>& outgoing,
                const std::vector<int>& incoming,
                py::array_t<int, py::array::c_style> targets,
                py::array_t<double, py::array::c_style> images) {
            const std::span<const int> receivers(targets.data(), targets.size());
            const std::span<const double> offsets(images.data(), images.size());
            py::gil_scoped_release release;
            halo.prepare(model, owned, rows, outgoing, incoming, receivers, offsets);
        })
        .def("evaluate", [finish_distributed](Halo& halo, py::object evaluator,
                py::array_t<double, py::array::c_style> positions, double volume) {
            auto& model = evaluator.cast<MACEKokkos<float>&>();
            const std::span<const double> xyz(positions.data(), positions.size());
            {
                py::gil_scoped_release release;
                halo.run(model, xyz);
            }
            return finish_distributed(evaluator, volume);
        });
#endif
    // The tiled three-phase protocol: the same seams over the two-layer
    // walk's carved row tiles. begin keeps its fold volume, so the suffix
    // always publishes the stress the walk reduced.
    m.def("begin_tiled_foundation_pipeline_evaluation_for_testing",
        [upload_doubles] (py::object evaluator, const py::object& xyz_object,
                          const py::object& radii_object,
                          const std::int64_t tile_rows, const double volume) {
            const auto xyz = upload_doubles(
                "Foundation tiled distributed xyz", xyz_object);
            const auto radii = upload_doubles(
                "Foundation tiled distributed radii", radii_object);
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::gil_scoped_release release;
            native.begin_tiled_foundation_pipeline_evaluation(
                xyz, radii, tile_rows, volume);
        }, py::arg("evaluator"), py::arg("xyz"), py::arg("radii"),
        py::arg("tile_rows"), py::arg("volume"),
        "Run the tiled distributed prefix phase (ZBL and the first layer) "
        "over the prepared graph's row tiles.");
    m.def("continue_tiled_foundation_pipeline_evaluation_for_testing",
        [] (py::object evaluator, py::array_t<float,
               py::array::c_style | py::array::forcecast> communicated) {
            const auto info = communicated.request();
            if (info.ndim != 3)
                throw std::invalid_argument(
                    "communicated_h1 must be [features][num_LM][channels].");
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            py::gil_scoped_release release;
            const std::size_t rows = static_cast<std::size_t>(info.shape[0]);
            const std::size_t hidden = static_cast<std::size_t>(info.shape[1]);
            const std::size_t channels = static_cast<std::size_t>(info.shape[2]);
            Kokkos::View<float***, Kokkos::LayoutRight> staged(
                std::string("Foundation communicated tiled H1"), rows, hidden,
                channels);
            if (rows != 0)
                Kokkos::deep_copy(staged,
                    Kokkos::View<const float***, Kokkos::LayoutRight,
                        Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                        static_cast<const float*>(info.ptr), rows, hidden,
                        channels));
            native.continue_tiled_foundation_pipeline_evaluation(staged);
        }, py::arg("evaluator"), py::arg("communicated_h1"),
        "Copy the communicated H1 ghost rows into the slab and run the "
        "middle phase.");
    m.def("finish_tiled_foundation_pipeline_evaluation_for_testing",
        [] (py::object evaluator) {
            auto& native = evaluator.cast<MACEKokkos<float>&>();
            std::vector<double> energies;
            std::vector<double> forces;
            std::vector<double> stress;
            {
                py::gil_scoped_release release;
                native.finish_tiled_foundation_pipeline_evaluation();
                const auto host_copy = [] (const auto& view) {
                    std::vector<double> values;
                    if (view.extent(0) == 0)
                        return values;
                    const auto host = Kokkos::create_mirror_view_and_copy(
                        Kokkos::HostSpace(), view);
                    return std::vector<double>(
                        host.data(), host.data()+host.size());
                };
                energies = host_copy(native.node_energies);
                forces = host_copy(native.atom_forces);
                stress = host_copy(native.stress_tensor);
            }
            const auto array_of = [] (const std::vector<double>& values) {
                py::array_t<double> result(
                    static_cast<py::ssize_t>(values.size()));
                for (std::size_t index=0; index<values.size(); ++index)
                    result.mutable_data()[index] = values[index];
                return result;
            };
            py::dict result;
            result["node_energies"] = array_of(energies);
            result["atom_forces"] = array_of(forces);
            result["stress"] = array_of(stress);
            return result;
        }, py::arg("evaluator"),
        "Run the tiled distributed suffix phase and return the results.");
    py::class_<FoundationPipelineStateSnapshot>(m,
        "_FoundationPipelineStateSnapshot",
        "One immutable MH0 logical state with independently owned field arrays.")
        .def_property_readonly("checkpoint",
            [](const FoundationPipelineStateSnapshot& self) {
                return self.state.view.checkpoint;
            })
        .def_property_readonly("backend",
            [](const FoundationPipelineStateSnapshot& self) {
                return self.state.view.backend;
            });
}

// One class per evaluator precision; `_make_foundation_pipeline_cursor`
// dispatches on the evaluator's bound class.
template <typename Precision>
void bind_foundation_pipeline_cursor(py::module_& m, const char* name)
{
    py::class_<FoundationPipelineCursorHandle<Precision>>(m, name,
        "Persistent native MH0 forward/readout cursor over evaluator-owned buffers.")
        .def_property_readonly("precision", [](const FoundationPipelineCursorHandle<Precision>&) {
            return std::is_same_v<Precision,double>
                ? "float64" : "float32";
        })
        .def_property_readonly("route", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.cursor->route_name();
        })
        .def_property_readonly("stage_ids", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.cursor->stage_ids();
        })
        .def_property_readonly("bundle_generation",
            [](const FoundationPipelineCursorHandle<Precision>& self) {
                return self.cursor->bundle_generation();
            })
        .def("_artifact_coverage",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const std::string& stage) {
                return self.cursor->artifact_coverage(stage);
            }, py::arg("stage"),
            "The checkpoint one admitted MH0 artifact serves.")
        .def("_consumed_transitions",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const std::string& stage) {
                return self.cursor->consumed_transitions(stage);
            }, py::arg("stage"),
            "The served transitions already launched in this evaluation.")
        .def("_artifact_generation",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const std::string& stage) {
                return self.cursor->artifact_generation(stage);
            }, py::arg("stage"))
        .def("_r1_schedule_records",
            [](const FoundationPipelineCursorHandle<Precision>& self) {
                self.cursor->require_current_generation();
                std::map<std::string, std::string> records;
                // A live swap replaces only the cursor's module. The
                // evaluator retains its original bundle for other sessions.
                for (const int slot : self.cursor->stage_ids()) {
                    const char* key = nullptr;
                    switch (slot) {
                    case 0: key = "r0_forward_schedule"; break;
                    case 2: key = "r1_forward_schedule"; break;
                    case 6: key = "r1_reverse_schedule"; break;
                    case 8: key = "r0_reverse_schedule"; break;
                    default: continue;
                    }
                    auto record =
                        self.cursor->module(slot).foundation_stage_schedule_report();
                    if (!record.empty())
                        records[key] = std::move(record);
                }
                return records;
            })
        .def("_launched_module_path",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const std::string& stage) {
                return self.cursor->launched_module_path(stage);
            }, py::arg("stage"),
            "The module path this cursor last launched for one artifact.")
        .def("_swap_stage",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const py::dict& object) {
                self.cursor->require_current_generation();
                const auto text = [&object](const char* key) {
                    return object[py::str(key)].cast<std::string>();
                };
                symmetrix::foundation_pipeline::
                    FoundationPipelineStageSwapRequest request;
                request.stage = text("stage");
                request.path = text("path");
                request.artifact_id = text("artifact_id");
                request.stage_fingerprint = text("stage_fingerprint");
                request.cache_key = text("cache_key");
                request.cubin_sha256 = text("cubin_sha256");
                request.target = text("target");
                request.variant = text("variant");
                request.access = text("access");
                request.access_sha256 = text("access_sha256");
                request.model_file_sha256 = text("model_file_sha256");
                request.native_source_content_sha256 =
                    text("native_source_content_sha256");
                if (object.contains("profile"))
                    request.profile = object["profile"].cast<std::string>();
                request.source_free = object.contains("source_free")
                    && object["source_free"].cast<bool>();
                std::uint64_t generation = 0;
                {
                    // The GIL is released around the native load and commit
                    // only; a failed swap leaves the token unchanged.
                    py::gil_scoped_release release;
                    generation = self.cursor->swap_stage(request);
                }
                ++self.state_access_generation;
                return generation;
            }, py::arg("request"),
            "Load, validate, and commit one candidate MH0 artifact for future "
            "launches; the old module and session state survive any failure.")
        .def_property_readonly("finished", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.cursor->finished();
        })
        .def("position", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.cursor->position();
        })
        .def("checkpoints", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.cursor->checkpoints();
        })
        .def("step", [](const FoundationPipelineCursorHandle<Precision>& self) {
            self.cursor->require_current_generation();
            if (self.cursor->finished())
                throw py::stop_iteration();
            ++self.state_access_generation;
            symmetrix::foundation_pipeline::FoundationPipelineStep info;
            {
                py::gil_scoped_release release;
                info = self.cursor->step();
            }
            py::dict result;
            result["checkpoint"] = info.checkpoint;
            return result;
        })
        .def("run_all", [](const FoundationPipelineCursorHandle<Precision>& self) {
            self.cursor->require_current_generation();
            ++self.state_access_generation;
            symmetrix::foundation_pipeline::FoundationPipelineReport report;
            {
                py::gil_scoped_release release;
                report = self.cursor->run_all();
            }
            return foundation_report(report);
        })
        .def("run_until", [](const FoundationPipelineCursorHandle<Precision>& self,
                              const std::string& checkpoint) {
            self.cursor->require_current_generation();
            ++self.state_access_generation;
            symmetrix::foundation_pipeline::FoundationPipelineReport report;
            {
                py::gil_scoped_release release;
                report = self.cursor->run_until(checkpoint);
            }
            return foundation_report(report);
        }, py::arg("checkpoint"))
        .def("report", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return foundation_report(self.cursor->report());
        })
        .def("_poison_dynamic_outputs_for_testing",
            [](const FoundationPipelineCursorHandle<Precision>& self) {
                py::gil_scoped_release release;
                self.cursor->poison_dynamic_outputs_for_testing();
            })
        .def("_seat_adjoint_after_primal_for_testing",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const std::string& adjoint) {
                std::size_t separation = 0;
                {
                    py::gil_scoped_release release;
                    separation =
                        self.cursor->seat_adjoint_after_primal_for_testing(adjoint);
                }
                return separation;
            }, py::arg("adjoint"))
        .def("_state_field", [](const py::object& handle_object,
                                const std::string& name) {
            auto& self =
                handle_object.cast<FoundationPipelineCursorHandle<Precision>&>();
            self.cursor->require_current_generation();
            return state_field_array(
                self.cursor->state_view(), name, handle_object);
        }, py::arg("name"))
        .def("_state_field_token", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return self.state_access_generation;
        })
        .def("state_view", [](const FoundationPipelineCursorHandle<Precision>& self) {
            auto result = state_view_dict(self.cursor->state_view());
            result["route"] = self.cursor->route_name();
            result["completed"] = self.cursor->completed();
            return result;
        })
        .def("field_signatures", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return signatures_dict(self.cursor->field_signatures());
        })
        .def_property_readonly("active_edge_count_reads",
            [](const FoundationPipelineCursorHandle<Precision>& self) {
                return self.cursor->active_edge_count_reads();
            },
            "Blocking device-to-host reads of the compact edge count this "
            "cursor has performed; a walk performs none.")
        .def_property_readonly("workspace_bytes",
            [](const FoundationPipelineCursorHandle<Precision>& self) {
                // The Foundation cursor borrows the evaluator's retained
                // pipeline workspace; this is the estimator's exact byte
                // count for the prepared node/edge capacities, not a new
                // allocation counter.
                return self.evaluator.template cast<MACEKokkos<Precision>&>()
                    .foundation_pipeline_workspace_bytes;
            },
            "Exact retained Foundation-pipeline workspace bytes for the "
            "prepared graph capacities.")
        .def("capture_state", [](const FoundationPipelineCursorHandle<Precision>& self) {
            return foundation_snapshot(self);
        })
        .def("capture_retained_state", [](const FoundationPipelineCursorHandle<Precision>& self) {
            self.cursor->capture_retained_state();
            return foundation_snapshot(self);
        }, "Observe the forward/readout fields of the evaluator's completed production run.")
        .def("compare", [](const FoundationPipelineCursorHandle<Precision>& self,
                            const FoundationPipelineStateSnapshot& reference,
                            const py::object& policy_object,
                            const py::object& fields_object) {
            const auto policy = policy_from_python(policy_object);
            const auto fields = field_selection(fields_object);
            const auto development = self.cursor->state_view();
            if (policy_object.is_none())
                return comparison_dict(compare_pipeline_state(
                    reference.state.view, development, policy, fields));
            const auto overrides = field_policy_overrides(
                reference.state.view, development, policy, fields);
            return comparison_dict(compare_pipeline_state(
                reference.state.view, development, policy, overrides, fields));
        }, py::arg("reference"), py::arg("policy") = py::none(),
        py::arg("fields") = py::none())
        .def("verify_transition",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const FoundationPipelineStateSnapshot& before,
               const FoundationPipelineStateSnapshot& after,
               const std::string& name,
               const py::object& access_object) {
                self.cursor->require_current_generation();
                PipelineTransition transition;
                transition.name = name;
                if (!access_object.is_none())
                    for (const auto& entry : access_object.cast<py::dict>())
                        transition.access.emplace(
                            entry.first.cast<std::string>(),
                            entry.second.cast<std::string>());
                py::list violations;
                for (const auto& violation : verify_pipeline_transition(
                         before.state.view, after.state.view, transition))
                    violations.append(py::str(violation));
                return violations;
            },
            py::arg("before"), py::arg("after"), py::arg("name") = "transition",
            py::arg("access") = py::none(),
            "Verify one Foundation transition's read-only/validity/alias "
            "contract against two captured states.")
        .def("reduce_results", [](const FoundationPipelineCursorHandle<Precision>& self,
                                   const double volume) {
            symmetrix::foundation_pipeline::FoundationPipelineReducedResult result;
            {
                py::gil_scoped_release release;
                result = self.cursor->reduce_results(volume);
            }
            return foundation_reduced_result(result);
        }, py::arg("volume"))
        .def("reduce_segmented_results",
            [](const FoundationPipelineCursorHandle<Precision>& self,
               const py::object& atom_offsets_object,
               const py::object& volumes_object,
               const py::object& field_volumes_object) {
                std::vector<std::int64_t> atom_offsets;
                if (!atom_offsets_object.is_none()) {
                    const auto array = atom_offsets_object.cast<
                        py::array_t<std::int64_t,
                            py::array::c_style | py::array::forcecast>>();
                    atom_offsets.assign(array.data(), array.data()+array.size());
                }
                std::vector<double> volumes;
                if (!volumes_object.is_none()) {
                    const auto array = volumes_object.cast<
                        py::array_t<double,
                            py::array::c_style | py::array::forcecast>>();
                    volumes.assign(array.data(), array.data()+array.size());
                }
                std::vector<double> field_volumes;
                if (!field_volumes_object.is_none()) {
                    const auto array = field_volumes_object.cast<
                        py::array_t<double,
                            py::array::c_style | py::array::forcecast>>();
                    field_volumes.assign(array.data(), array.data()+array.size());
                }
                symmetrix::foundation_pipeline::FoundationPipelineSegmentedResult result;
                {
                    py::gil_scoped_release release;
                    result = self.cursor->reduce_segmented_results(
                        atom_offsets, volumes, field_volumes);
                }
                return foundation_segmented_result(result);
            },
            py::arg("atom_offsets"),
            py::arg("volumes") = py::none(),
            py::arg("field_volumes") = py::none(),
            "Reduce node energies, atom forces, and optional per-segment stresses "
            "and polarizations on the execution space without downloading compact "
            "edge arrays.")
        .def("reset", [](const FoundationPipelineCursorHandle<Precision>& self) {
            ++self.state_access_generation;
            py::gil_scoped_release release;
            self.cursor->reset();
        })
        .def("update_geometry",
            [](FoundationPipelineCursorHandle<Precision>& self,
               const py::object& xyz_object, const py::object& radii_object) {
                // The upload buffers survive the cursor, so a reused cursor
                // pays one host→device copy per array and no allocation.
                const auto doubles = [](const py::object& object) {
                    if (object.is_none())
                        return std::vector<double>();
                    const auto array = object.cast<py::array_t<double,
                        py::array::c_style | py::array::forcecast>>();
                    return std::vector<double>(
                        array.data(), array.data()+array.size());
                };
                auto xyz = doubles(xyz_object);
                auto radii = doubles(radii_object);
                py::gil_scoped_release release;
                self.cursor->update_geometry(xyz, radii);
            }, py::arg("xyz"), py::arg("radii"),
            "Replace the input geometry of a reset cursor in place; the "
            "extents must match the ones the cursor was built with.");
}

} // namespace

void bind_pipeline_cursor(py::module_& m)
{
    m.def("_foundation_sha256_hex", [](const py::bytes& bytes) {
        return symmetrix::foundation_pipeline::foundation_sha256_hex(
            bytes.cast<std::string>());
    }, "SHA-256 of canonical Foundation runtime bytes.");
    // The staged route follows the evaluator's precision: the double
    // evaluator gets the double cursor over double arenas, never a cast
    // through the float class.
    m.def("_make_foundation_pipeline_cursor",
        [](py::object evaluator, const py::object& xyz_object,
           const py::object& radii_object, const py::object& field_object) {
            const auto doubles = [](const py::object& object) {
                if (object.is_none())
                    return std::vector<double>();
                const auto array = object.cast<py::array_t<double,
                    py::array::c_style | py::array::forcecast>>();
                return std::vector<double>(array.data(), array.data()+array.size());
            };
            const auto make = [&] (auto precision_tag) -> py::object {
                using Precision = std::decay_t<decltype(precision_tag)>;
                auto& native = evaluator.cast<MACEKokkos<Precision>&>();
                return py::cast(FoundationPipelineCursorHandle<Precision>{
                    evaluator,
                    std::make_shared<
                        symmetrix::foundation_pipeline::
                            FoundationPipelineCursor<Precision>>(native,
                        doubles(xyz_object), doubles(radii_object),
                        doubles(field_object))});
            };
            if (py::isinstance<MACEKokkos<double>>(evaluator))
                return make(double{});
            if (py::isinstance<MACEKokkos<float>>(evaluator))
                return make(float{});
            throw py::type_error(
                "the Foundation pipeline cursor requires an MH0 evaluator");
        }, py::arg("evaluator"), py::arg("xyz"), py::arg("radii"),
        py::arg("electric_field") = py::none(),
        "Construct a persistent native MH0 forward/readout cursor without launching work.");
    bind_foundation_pipeline_state_snapshot(m);
    bind_foundation_pipeline_cursor<float>(m, "_FoundationPipelineCursor");
    bind_foundation_pipeline_cursor<double>(
        m, "_FoundationPipelineCursorDouble");

    m.def("_mh1_all_equal_on_device",
        [](const py::array& values, const double value) {
            const auto info = values.request();
            if (info.ndim != 1)
                throw py::value_error(
                    "expected a one-dimensional array of pipeline scalars");
            const std::size_t elements =
                static_cast<std::size_t>(info.shape[0]);
            // Dispatch on the dtype, not its width: an int32 buffer reinterprets
            // as float bits, so a width test would silently accept integers.
            const auto dtype = values.dtype();
            if (dtype.is(py::dtype::of<float>())) {
                Kokkos::View<float*> device("mh1 all_equal probe", elements);
                Kokkos::View<const float*, Kokkos::HostSpace,
                    Kokkos::MemoryUnmanaged>
                    host(static_cast<const float*>(info.ptr), elements);
                Kokkos::deep_copy(device, host);
                return symmetrix::mh1_pipeline::mh1_pipeline_all_equal(
                    device, elements, static_cast<float>(value));
            }
            if (dtype.is(py::dtype::of<double>())) {
                Kokkos::View<double*> device("mh1 all_equal probe", elements);
                Kokkos::View<const double*, Kokkos::HostSpace,
                    Kokkos::MemoryUnmanaged>
                    host(static_cast<const double*>(info.ptr), elements);
                Kokkos::deep_copy(device, host);
                return symmetrix::mh1_pipeline::mh1_pipeline_all_equal(
                    device, elements, value);
            }
            throw py::value_error("expected a float32 or float64 array");
        },
        py::arg("values"), py::arg("value"),
        "Whether every element equals the value, decided on the launch "
        "space: the reduction the reverse sentinel and zero-adjoint proof "
        "checks use.");
    m.def("_mh1_pipeline_forward_checkpoints", [] {
        return symmetrix::mh1_pipeline::mh1_pipeline_forward_checkpoints();
    }, "The 13 runnable forward cursor checkpoints, in execution order.");
    m.def("_mh1_pipeline_forward_coverage", [] {
        return symmetrix::mh1_pipeline::mh1_pipeline_forward_superseded_slots();
    }, "The forward sequence-v3 slots folded into later slots (coverage-only "
       "names; they never execute as cursor steps).");

    py::class_<Mh1PipelineStateSnapshot>(m, "_Mh1PipelineStateSnapshot",
        "One immutable captured logical state with independently owned field arrays.")
        .def_property_readonly("checkpoint",
            [](const Mh1PipelineStateSnapshot& self) {
                return self.view().checkpoint;
            })
        .def_property_readonly("backend",
            [](const Mh1PipelineStateSnapshot& self) {
                return self.view().backend;
            })
        .def_property_readonly("valid_fields",
            [](const Mh1PipelineStateSnapshot& self) {
                py::list names;
                for (const auto& [name, field] : self.view().fields)
                    if (field.valid)
                        names.append(py::str(name));
                return names;
            });

    py::class_<Mh1PipelineCursorHandle>(m, "_Mh1PipelineCursor",
        "One persistent MH1 forward cursor: the native transition order with "
        "each step addressable, over a workspace and a plan it owns.")
        .def_property_readonly("precision",
            [](const Mh1PipelineCursorHandle& self) {
                return self.workspace.precision;
            })
        .def_property_readonly("bundle_generation",
            [](const Mh1PipelineCursorHandle& self) {
                return self.is_float64()
                    ? self.cursor64->bundle_generation()
                    : self.cursor->bundle_generation();
            })
        .def("_artifact_coverage",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& stage) {
                return self.is_float64() ? self.cursor64->artifact_coverage(stage)
                                         : self.cursor->artifact_coverage(stage);
            }, py::arg("stage"),
            "Every transition one admitted MH1 artifact serves.")
        .def("_consumed_transitions",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& stage) {
                return self.is_float64()
                    ? self.cursor64->consumed_transitions(stage)
                    : self.cursor->consumed_transitions(stage);
            }, py::arg("stage"),
            "The served transitions already launched in this evaluation.")
        .def("_artifact_generation",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& stage) {
                return self.is_float64()
                    ? self.cursor64->artifact_generation(stage)
                    : self.cursor->artifact_generation(stage);
            }, py::arg("stage"))
        .def("_launched_module_path",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& stage) {
                return self.is_float64()
                    ? self.cursor64->launched_module_path(stage)
                    : self.cursor->launched_module_path(stage);
            }, py::arg("stage"),
            "The module path this cursor last launched for one artifact.")
        .def("prove_message_zero_adjoint",
            [](const Mh1PipelineCursorHandle& self, const std::size_t layer) {
                self.require_current_generation();
                const auto prove = [&](auto& cursor) {
                    symmetrix::mh1_pipeline::Mh1PipelineMessageZeroAdjointProof
                        proof;
                    {
                        py::gil_scoped_release release;
                        proof = cursor.prove_message_zero_adjoint(layer);
                    }
                    py::dict result;
                    result["num_nodes"] = proof.num_nodes;
                    result["num_edges"] = proof.num_edges;
                    result["source_adjoint_elements"] =
                        proof.source_adjoint_elements;
                    result["weight_adjoint_elements"] =
                        proof.weight_adjoint_elements;
                    result["harmonics_adjoint_elements"] =
                        proof.harmonics_adjoint_elements;
                    return result;
                };
                return self.is_float64() ? prove(*self.cursor64)
                                         : prove(*self.cursor);
            }, py::arg("layer"),
            "CI-only: launch the admitted message reverse of `layer` with "
            "zero inputs over the whole graph and require its source, weight "
            "and harmonics adjoints to be exactly zero. Refuses unless the "
            "cursor sits at the layer's superseded message-reverse "
            "checkpoint.")
        .def("_preflight_module_path",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& stage) {
                return self.is_float64()
                    ? self.cursor64->preflight_module_path(stage)
                    : self.cursor->preflight_module_path(stage);
            }, py::arg("stage"),
            "The module path the factored layer-0 route preflight consulted "
            "for one artifact (consultation, never a launch).")
        .def("_swap_stage",
            [](const Mh1PipelineCursorHandle& self,
               const py::dict& object) {
                self.require_current_generation();
                const auto text = [&object](const char* key) {
                    return object[py::str(key)].cast<std::string>();
                };
                symmetrix::mh1_pipeline::Mh1PipelineStageSwapRequest request;
                request.stage = text("stage");
                request.path = text("path");
                request.artifact_id = text("artifact_id");
                request.stage_fingerprint = text("stage_fingerprint");
                request.cache_key = text("cache_key");
                request.artifact_sha256 = text("artifact_sha256");
                request.target = text("target");
                request.variant = text("variant");
                request.topology = text("topology");
                request.access = text("access");
                request.access_sha256 = text("access_sha256");
                request.stage_code = object["stage_code"].cast<std::int32_t>();
                request.source_free = object.contains("source_free")
                    && object["source_free"].cast<bool>();
                std::uint64_t generation = 0;
                {
                    // The GIL is released around the native load and commit
                    // only; a failed swap leaves the token unchanged.
                    py::gil_scoped_release release;
                    generation = self.is_float64()
                        ? self.cursor64->swap_stage(request)
                        : self.cursor->swap_stage(request);
                }
                ++self.state_access_generation;
                return generation;
            }, py::arg("request"),
            "Load, validate, and commit one candidate MH1 artifact for future "
            "launches; the old module and session state survive any failure.")
        .def_property_readonly("finished",
            [](const Mh1PipelineCursorHandle& self) {
                return self.is_float64() ? self.cursor64->finished()
                                         : self.cursor->finished();
            })
        .def("step", [](const Mh1PipelineCursorHandle& self) {
            self.require_current_generation();
            if (self.is_float64() ? self.cursor64->finished()
                                  : self.cursor->finished())
                throw py::stop_iteration();
            ++self.state_access_generation;
            symmetrix::mh1_pipeline::Mh1PipelineForwardStep info;
            {
                // The GIL is released around the native transition only; the
                // guard above ran (and every report conversion below runs)
                // with the GIL held.
                py::gil_scoped_release release;
                if (self.is_float64())
                    info = self.cursor64->step();
                else
                    info = self.cursor->step();
            }
            return step_dict(info);
        }, "Advance exactly one forward transition.")
        .def("run_all", [](const Mh1PipelineCursorHandle& self) {
            self.require_current_generation();
            ++self.state_access_generation;
            {
                py::gil_scoped_release release;
                if (self.is_float64())
                    self.cursor64->run_all();
                else
                    self.cursor->run_all();
            }
            return cursor_report(self);
        }, "Execute every remaining transition and return the cumulative "
           "launch accounting.")
        .def("run_until",
            [](const Mh1PipelineCursorHandle& self,
               const std::string& checkpoint) {
                self.require_current_generation();
                ++self.state_access_generation;
                {
                    py::gil_scoped_release release;
                    if (self.is_float64())
                        self.cursor64->run_until(checkpoint);
                    else
                        self.cursor->run_until(checkpoint);
                }
                return cursor_report(self);
            },
            py::arg("checkpoint"),
            "Execute forward transitions until `checkpoint`. An unknown, "
            "pre-begin, backward, or already-reached target raises before any "
            "launch.")
        .def("position", [](const Mh1PipelineCursorHandle& self) {
            return self.is_float64() ? self.cursor64->position()
                                     : self.cursor->position();
        }, "The current checkpoint name ('initial' before the first step).")
        .def("checkpoints", [](const Mh1PipelineCursorHandle& self) {
            return self.is_float64() ? self.cursor64->checkpoints()
                                     : self.cursor->checkpoints();
        }, "The 13 runnable checkpoint names, in execution order.")
        .def("reduce_segmented_stress",
            [](const Mh1PipelineCursorHandle& self,
               const std::vector<std::size_t>& atom_offsets,
               const std::vector<double>& volumes) {
                self.require_current_generation();
                const auto position = self.is_float64()
                    ? self.cursor64->position() : self.cursor->position();
                if (position != "finished")
                    throw py::value_error(
                        "segmented stress requires a finished MH1 walk");
                py::gil_scoped_release release;
                return self.workspace.visit_as<std::vector<double>>(
                    [&](const auto& workspace, const auto&) {
                        return symmetrix::mh1_pipeline::reduce_mh1_segmented_stress(
                            workspace, atom_offsets, volumes);
                    });
            }, py::arg("atom_offsets"), py::arg("volumes"))
        .def("reduce_segmented_results",
            [](const Mh1PipelineCursorHandle& self,
               const std::vector<std::size_t>& atom_offsets,
               const py::object& volumes_object) {
                self.require_current_generation();
                const auto position = self.is_float64()
                    ? self.cursor64->position() : self.cursor->position();
                if (position != "finished")
                    throw py::value_error(
                        "segmented results require a finished MH1 walk");
                std::vector<double> volumes;
                if (!volumes_object.is_none()) {
                    const auto array = volumes_object.cast<
                        py::array_t<double,
                            py::array::c_style | py::array::forcecast>>();
                    volumes.assign(array.data(), array.data()+array.size());
                }
                std::vector<double> node_energies;
                std::vector<double> node_forces;
                std::vector<double> stresses;
                {
                    py::gil_scoped_release release;
                    self.workspace.visit(
                        [&](auto& workspace, const auto&) {
                            const std::size_t nodes =
                                workspace.compact.evaluated_num_nodes;
                            auto& payload = *workspace.slot;
                            payload.node_energies.sync_to_host();
                            payload.node_forces.sync_to_host();
                            node_energies.resize(nodes);
                            for (std::size_t i = 0; i < nodes; ++i)
                                node_energies[i] = static_cast<double>(
                                    payload.node_energies.host_data()[i]);
                            node_forces.resize(3 * nodes);
                            for (std::size_t i = 0; i < 3 * nodes; ++i)
                                node_forces[i] = static_cast<double>(
                                    payload.node_forces.host_data()[i]);
                            if (!volumes.empty())
                                stresses = symmetrix::mh1_pipeline::
                                    reduce_mh1_segmented_stress(
                                        workspace, atom_offsets, volumes);
                        });
                }
                py::dict output;
                output["node_energies"] = foundation_result_array(node_energies);
                output["atom_forces"] = foundation_result_array(node_forces);
                if (!stresses.empty())
                    output["stresses"] = foundation_result_array(stresses);
                return output;
            }, py::arg("atom_offsets"), py::arg("volumes") = py::none())
        .def("active_edges", [](const Mh1PipelineCursorHandle& self) {
            self.require_current_generation();
            return self.is_float64() ? self.cursor64->active_edges()
                                     : self.cursor->active_edges();
        }, "The current evaluation's active (within-cutoff) edge count from "
           "the compact stream; it tracks the current geometry without "
           "mutating the candidate-extent graph.")
        .def("coverage", [](const Mh1PipelineCursorHandle& self) {
            return self.is_float64() ? self.cursor64->coverage()
                                     : self.cursor->coverage();
        }, "The forward superseded slots: coverage metadata, never steps.")
        .def("report", [](const Mh1PipelineCursorHandle& self) {
            return cursor_report(self);
        }, "The cumulative forward report of the transitions this cursor "
           "executed.")
        .def("reverse_report", [](const Mh1PipelineCursorHandle& self) {
            return cursor_reverse_report(self);
        }, "The cumulative reverse report; valid throughout a configured "
           "full session.")
        .def("_state_field", [](const py::object& handle_object,
                                const std::string& name) {
            auto& self = handle_object.cast<Mh1PipelineCursorHandle&>();
            self.require_current_generation();
            if (self.is_float64())
                return state_field_array(
                    self.cursor64->state_view().view, name, handle_object);
            return state_field_array(
                self.cursor->state_view().view, name, handle_object);
        }, py::arg("name"))
        .def("_state_field_token", [](const Mh1PipelineCursorHandle& self) {
            return self.state_access_generation;
        })
        .def("state_view", [](const Mh1PipelineCursorHandle& self) {
            return cursor_state(self);
        }, "The logical state at the current checkpoint, described with the "
           "Task-1 native descriptors (no payload copy).")
        .def("state_metadata", [](const Mh1PipelineCursorHandle& self) {
            return metadata_dict(cursor_metadata(self));
        }, "Exact generation and route metadata of the current state.")
        .def("field_signatures", [](const Mh1PipelineCursorHandle& self) {
            return cursor_signatures(self);
        }, "Compact own-state checksums of every valid field, reduced on the "
           "native execution space.")
        .def("allocation_generations",
            [](const Mh1PipelineCursorHandle& self) {
                return self.workspace.template visit_as<py::dict>(
                    [](const auto& workspace, const auto&) {
                        py::dict result;
                        for (const auto& [name, generation]
                             : symmetrix::mh1_pipeline::
                                 mh1_pipeline_forward_allocation_generations(
                                     workspace))
                            result[py::str(name)] = generation;
                        return result;
                    });
            },
            "Allocation identity of every forward-visible buffer (a reset or a "
            "refused transition must leave it unchanged).")
        .def_property_readonly("workspace_bytes",
            [](const Mh1PipelineCursorHandle& self) {
                return self.workspace.template visit_as<std::size_t>(
                    [](const auto& workspace, const auto&) {
                        return workspace.bytes();
                    });
            })
        .def("capture_state",
            [](const Mh1PipelineCursorHandle& self) {
                Mh1PipelineStateSnapshot snapshot;
                if (self.is_float64())
                    snapshot.state = copy_pipeline_state(
                        self.cursor64->state_view().view);
                else
                    snapshot.state = copy_pipeline_state(
                        self.cursor->state_view().view);
                return snapshot;
            },
            "Capture the current logical state for a later native comparison "
            "or transition check.")
        .def("compare",
            [](const Mh1PipelineCursorHandle& self,
               const Mh1PipelineStateSnapshot& reference,
               const py::object& policy_object,
               const py::object& fields_object) {
                const auto policy = policy_from_python(policy_object);
                const auto fields = field_selection(fields_object);
                const auto compare = [&](const PipelineStateView& development) {
                    if (policy_object.is_none())
                        return comparison_dict(compare_pipeline_state(
                            reference.view(), development, policy, fields));
                    const auto overrides = field_policy_overrides(
                        reference.view(), development, policy, fields);
                    return comparison_dict(compare_pipeline_state(
                        reference.view(), development, policy, overrides, fields));
                };
                if (self.is_float64()) {
                    const auto development = self.cursor64->state_view();
                    return compare(development.view);
                }
                const auto development = self.cursor->state_view();
                return compare(development.view);
            },
            py::arg("reference"), py::arg("policy") = py::none(),
            py::arg("fields") = py::none(),
            "Compare this cursor's current state (development) with a captured "
            "reference state using Task-1's native comparison. No payload "
            "crosses to the host.")
        .def("verify_transition",
            [](const Mh1PipelineCursorHandle& self,
               const Mh1PipelineStateSnapshot& before,
               const Mh1PipelineStateSnapshot& after,
               const std::string& name,
               const py::object& access_object) {
                (void)self;
                PipelineTransition transition;
                transition.name = name;
                if (!access_object.is_none())
                    for (const auto& entry
                         : access_object.cast<py::dict>())
                        transition.access.emplace(
                            entry.first.cast<std::string>(),
                            entry.second.cast<std::string>());
                py::list violations;
                for (const auto& violation : verify_pipeline_transition(
                         before.view(), after.view(), transition))
                    violations.append(py::str(violation));
                return violations;
            },
            py::arg("before"), py::arg("after"), py::arg("name") = "transition",
            py::arg("access") = py::none(),
            "Verify one transition's read-only/validity/alias contract against "
            "two captured states.")
        .def("reset", [](const Mh1PipelineCursorHandle& self) {
            self.require_current_generation();
            ++self.state_access_generation;
            // The reset mutates native state; no Python object is touched while
            // the GIL is released.
            py::gil_scoped_release release;
            if (self.is_float64())
                self.cursor64->reset();
            else
                self.cursor->reset();
        }, "Return to 'initial' without recompiling or reallocating: the "
           "cumulative report and per-evaluation route record are cleared, the "
           "reverse-owned accumulators are zeroed, and the pack/probe memos, "
           "the plan, the compact stream, and every allocation survive.")
        .def("update_geometry",
            [](Mh1PipelineCursorHandle& self,
               const py::array_t<double,
                   py::array::c_style | py::array::forcecast>& positions,
               const py::object& cell_object,
               const py::object& inverse_cell_object,
               const py::object& reference_positions_object,
               const py::object& reference_xyz_object,
               const double volume, const bool cartesian_shifts) {
                self.require_current_generation();
                ++self.state_access_generation;
                if (positions.ndim() == 2) {
                    if (positions.shape(1) != 3)
                        throw py::value_error(
                            "positions must have three components per node");
                } else if (positions.ndim() == 1) {
                    if (positions.size() % 3 != 0)
                        throw py::value_error(
                            "a flat positions array must hold three "
                            "components per node");
                } else {
                    throw py::value_error(
                        "positions must be an (N, 3) or flat 3N array");
                }
                using DoubleArray = py::array_t<double,
                    py::array::c_style | py::array::forcecast>;
                DoubleArray cell;
                DoubleArray inverse_cell;
                const double* cell_data = nullptr;
                const double* inverse_cell_data = nullptr;
                if (!cell_object.is_none() || !inverse_cell_object.is_none()) {
                    if (cell_object.is_none() || inverse_cell_object.is_none())
                        throw py::value_error(
                            "cell and inverse_cell must be supplied together");
                    cell = cell_object.cast<DoubleArray>();
                    inverse_cell = inverse_cell_object.cast<DoubleArray>();
                    if (cell.size() != 9 || inverse_cell.size() != 9)
                        throw py::value_error(
                            "cell and inverse_cell must be 3x3 arrays");
                    cell_data = cell.data();
                    inverse_cell_data = inverse_cell.data();
                }
                DoubleArray reference_positions;
                DoubleArray reference_xyz;
                const double* reference_positions_data = nullptr;
                std::size_t reference_position_count = 0;
                const double* reference_xyz_data = nullptr;
                std::size_t reference_xyz_count = 0;
                if (!reference_positions_object.is_none()) {
                    reference_positions =
                        reference_positions_object.cast<DoubleArray>();
                    if (reference_positions.ndim() == 2) {
                        if (reference_positions.shape(1) != 3)
                            throw py::value_error(
                                "reference_positions must have three "
                                "components per node");
                    } else if (reference_positions.ndim() == 1) {
                        if (reference_positions.size() % 3 != 0)
                            throw py::value_error(
                                "a flat reference_positions array must hold "
                                "three components per node");
                    } else {
                        throw py::value_error(
                            "reference_positions must be an (N, 3) or flat "
                            "3N array");
                    }
                    reference_positions_data = reference_positions.data();
                    reference_position_count = static_cast<std::size_t>(
                        reference_positions.size());
                }
                if (!reference_xyz_object.is_none()) {
                    reference_xyz = reference_xyz_object.cast<DoubleArray>();
                    if (reference_xyz.ndim() != 1
                        || reference_xyz.size() % 3 != 0)
                        throw py::value_error(
                            "reference_xyz must be a flat 3E array");
                    reference_xyz_data = reference_xyz.data();
                    reference_xyz_count = static_cast<std::size_t>(
                        reference_xyz.size());
                }
                const double* data = positions.data();
                const std::size_t count =
                    static_cast<std::size_t>(positions.size());
                py::gil_scoped_release release;
                if (self.is_float64())
                    self.cursor64->update_geometry(data, count, cell_data,
                        inverse_cell_data, reference_positions_data,
                        reference_position_count, reference_xyz_data,
                        reference_xyz_count, volume, cartesian_shifts);
                else
                    self.cursor->update_geometry(data, count, cell_data,
                        inverse_cell_data, reference_positions_data,
                        reference_position_count, reference_xyz_data,
                        reference_xyz_count, volume, cartesian_shifts);
            },
            py::arg("positions"), py::arg("cell") = py::none(),
            py::arg("inverse_cell") = py::none(),
            py::arg("reference_positions") = py::none(),
            py::arg("reference_xyz") = py::none(), py::arg("volume") = 0.0,
            py::arg("cartesian_shifts") = false,
            "With cartesian_shifts, reference_xyz supplies periodic translations "
            "on first use and when the cell changes. "
            "Re-run the compact producer over the retained candidate topology "
            "with new positions (and optionally a new cell). Optional "
            "reference arrays advance the retained reference geometry to the "
            "new positions so the next compaction starts from zero "
            "displacement. The cursor must be at 'initial' and its plan must "
            "carry the geometry-update arrays; the skin reuse decision is the "
            "Python session's contract, not this native entry's.");
}
