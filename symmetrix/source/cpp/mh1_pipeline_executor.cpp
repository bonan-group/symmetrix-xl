// Python bindings for the MH1 pipeline sequence and executor (M2 Task 2,
// payload-carrying bindings from M3 Task 1): the qualification surface that
// mirrors the foundation executor's test bindings. Host-side only: no Kokkos
// headers, links wherever the packet and sequence TUs link.
//
// Nothing here is reachable from the calculator or from `prepare_model`; MH1
// production evaluation stays on the whole-module monolith until the M3
// execution flip. The walk always records its dispatch accounting; callers
// additionally pass real launch/interlude callables, so the same walk
// exercises the compiled stage artifacts and the native interlude seams. Every
// slot of one walk receives the same payload object (`_Mh1PipelinePayload`),
// which is how a native interlude and the stage after it share buffers in both
// directions.

#include "mh1_cublas_phase.hpp"
#include "mh1_pipeline_executor.hpp"
#include "mh1_pipeline_packet.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_workspace_binding.hpp"
#include "tools_kokkos.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace py = pybind11;

namespace symmetrix::mh1_pipeline {

namespace {

// The walk's carrier is Kokkos-backed: allocating a buffer requires the
// process's Kokkos runtime. The Python surface normally initializes it before
// any evaluator; a caller that reaches the executor first (the qualification
// harness) gets the same initialization here.
void ensure_kokkos_runtime()
{
    if (!_kokkos_is_initialized())
        _init_kokkos();
}


// Python -> JSON projection of a mapping: the same converter shape the
// packet binding uses, so bundle/admission dicts round-trip unchanged. The
// bundle is a JSON document (prepared manifest or packet extents), whose
// build metadata legitimately carries booleans and nulls; typed admission
// still rejects a boolean or null where an integer, string, or object is
// required, with the descriptive field error.
nlohmann::json to_json(const py::handle& object)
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
            throw py::value_error(
                "declared integers must fit the 64-bit range");
        }
        if (value >= 0)
            return nlohmann::json(static_cast<unsigned long long>(value));
        return nlohmann::json(value);
    }
    if (py::isinstance<py::str>(object))
        return nlohmann::json(object.cast<std::string>());
    if (py::isinstance<py::list>(object) || py::isinstance<py::tuple>(object)) {
        nlohmann::json result = nlohmann::json::array();
        for (const auto& item : object)
            result.push_back(to_json(item));
        return result;
    }
    if (py::isinstance<py::dict>(object)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : object.cast<py::dict>()) {
            if (!py::isinstance<py::str>(item.first))
                throw py::type_error("declared keys must be strings");
            result[item.first.cast<std::string>()] = to_json(item.second);
        }
        return result;
    }
    throw py::type_error(
        std::string("declared values must be JSON scalars, sequences, or "
                    "mappings, not ")
        + std::string(py::str(py::type::of(object).attr("__name__"))));
}

py::dict admission_to_dict(const Mh1PipelineAdmission& admission)
{
    py::dict result;
    result["sequence_version"] = admission.sequence_version;
    py::list stages;
    for (const auto& stage : admission.stages) {
        py::dict entry;
        entry["stage"] = stage.stage;
        entry["kind"] = stage.kind;
        entry["layer"] = stage.layer;
        entry["variant"] = stage.variant;
        entry["artifact_id"] = stage.artifact_id;
        entry["path"] = stage.path;
        entry["cache_key"] = stage.cache_key;
        entry["stage_fingerprint"] = stage.stage_fingerprint;
        stages.append(entry);
    }
    result["stages"] = stages;
    return result;
}

py::dict execution_to_dict(const Mh1PipelineExecution& execution)
{
    py::dict result;
    result["order"] = execution.order;
    result["superseded"] = execution.superseded;
    result["artifact_launches"] = execution.artifact_launches;
    result["proof_launches"] = execution.proof_launches;
    result["superseded_skips"] = execution.superseded_skips;
    result["interlude_dispatches"] = execution.interlude_dispatches;
    return result;
}

// The walk's payload, bound for the qualification harness. The wrapper holds
// the shared state (the executor hands the same instance to every slot) and
// exposes the per-layer buffers as writable numpy views, so a Python stage or
// interlude writes the buffer the next slot reads. A view stays valid until
// that buffer is resized: the setters assign a whole array, which is the
// allocation a caller owns.
struct Mh1PipelinePayload {
    std::shared_ptr<Mh1PipelineSlotState> state;
};

struct Mh1PipelineLayerPayload {
    std::shared_ptr<Mh1PipelineSlotState> state;
    std::size_t layer = 0;
};

// Keep-alive for one view: a capsule holding its own shared_ptr copy, so the
// state outlives every array that references its buffers without the array
// having to know anything about the C++ type.
template <typename Owner>
py::capsule owner_keepalive(const std::shared_ptr<Owner>& owner)
{
    auto* held = new std::shared_ptr<Owner>(owner);
    return py::capsule(held, [](void* value) {
        delete static_cast<std::shared_ptr<Owner>*>(value);
    });
}

// One buffer as a numpy view of its HOST side (the observation side of the
// host+device carrier): on a device build the launch-side values are copied
// into the mirror first, so a view always names current values.
template <typename Buffer, typename Owner>
py::object buffer_view(Buffer& buffer, const std::shared_ptr<Owner>& owner)
{
    using Value = typename Buffer::view_type::value_type;
    buffer.sync_to_host();
    if (buffer.empty())
        return py::array(py::dtype::of<Value>(), py::ssize_t{0}, nullptr,
            owner_keepalive(owner));
    return py::array(py::dtype::of<Value>(),
        {static_cast<py::ssize_t>(buffer.size())},
        {static_cast<py::ssize_t>(sizeof(Value))}, buffer.host_data(),
        owner_keepalive(owner));
}

// Assign a whole array to one buffer: exact sizing (the setter owns the
// buffer's extent), host write, then one push to the launch side.
template <typename Buffer, typename Value>
void assign_buffer(Buffer& buffer,
    const py::array_t<Value, py::array::c_style|py::array::forcecast>& values)
{
    buffer.resize(static_cast<std::size_t>(values.size()));
    if (values.size() == 0)
        return;
    std::copy_n(values.data(), static_cast<std::size_t>(values.size()),
        buffer.host_data());
    buffer.sync_to_device();
}

// One device-compacted graph row as a numpy copy: the compact arrays are raw
// execution-space views (no host mirror), so the observation surface copies
// the current launch-side values out.
template <typename View>
py::object compact_values(const View& view)
{
    using Value = typename View::non_const_value_type;
    const std::size_t elements = static_cast<std::size_t>(view.span());
    py::array_t<Value> result(static_cast<py::ssize_t>(elements));
    if (elements == 0)
        return result;
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
    std::memcpy(result.mutable_data(), host.data(),
        elements * sizeof(Value));
    return result;
}

template <typename Buffer>
void bind_layer_buffer(py::class_<Mh1PipelineLayerPayload>& cls,
    const char* name, Buffer Mh1PipelineLayerState::* member)
{
    using Value = typename Buffer::view_type::value_type;
    cls.def_property(name,
        [member](Mh1PipelineLayerPayload& payload) {
            return buffer_view(
                payload.state->layers[payload.layer].*member, payload.state);
        },
        [member](Mh1PipelineLayerPayload& payload,
            const py::array_t<Value, py::array::c_style|py::array::forcecast>&
                values) {
            assign_buffer(payload.state->layers[payload.layer].*member, values);
        });
}

template <typename Buffer>
void bind_model_buffer(py::class_<Mh1PipelinePayload>& cls, const char* name,
    Buffer Mh1PipelineSlotState::* member)
{
    using Value = typename Buffer::view_type::value_type;
    cls.def_property(name,
        [member](Mh1PipelinePayload& payload) {
            return buffer_view((*payload.state).*member, payload.state);
        },
        [member](Mh1PipelinePayload& payload,
            const py::array_t<Value, py::array::c_style|py::array::forcecast>&
                values) {
            assign_buffer((*payload.state).*member, values);
        });
}

void bind_payload_classes(py::module_& module)
{
    auto layer = py::class_<Mh1PipelineLayerPayload>(module,
        "_Mh1PipelineLayerPayload",
        "One interaction layer's forward buffers and reverse adjoints, shared "
        "by the slots of a single sequence walk. The forward slots write the "
        "buffers and the descending mirror writes the adjoints.");
    layer.def_readonly("layer", &Mh1PipelineLayerPayload::layer);
    layer.def_property_readonly("index", [](const Mh1PipelineLayerPayload& payload) {
        return payload.layer;
    });
    bind_layer_buffer(layer, "embeddings",
        &Mh1PipelineLayerState::embeddings);
    bind_layer_buffer(layer, "messages", &Mh1PipelineLayerState::messages);
    bind_layer_buffer(layer, "densities", &Mh1PipelineLayerState::densities);
    bind_layer_buffer(layer, "node_program",
        &Mh1PipelineLayerState::node_program);
    bind_layer_buffer(layer, "embeddings_adjoint",
        &Mh1PipelineLayerState::embeddings_adjoint);
    bind_layer_buffer(layer, "messages_adjoint",
        &Mh1PipelineLayerState::messages_adjoint);
    bind_layer_buffer(layer, "densities_adjoint",
        &Mh1PipelineLayerState::densities_adjoint);
    bind_layer_buffer(layer, "node_program_adjoint",
        &Mh1PipelineLayerState::node_program_adjoint);

    auto payload = py::class_<Mh1PipelinePayload>(module,
        "_Mh1PipelinePayload",
        "The payload one MH1 sequence walk carries: graph extents, the "
        "admitted topology, one record per interaction layer, and the "
        "model-wide energy/force accumulators. Every slot of a walk receives "
        "the same object.");
    payload.def_property("num_nodes",
        [](const Mh1PipelinePayload& self) { return self.state->num_nodes; },
        [](Mh1PipelinePayload& self, const std::size_t value) {
            self.state->num_nodes = value;
        })
        .def_property("num_edges",
            [](const Mh1PipelinePayload& self) { return self.state->num_edges; },
            [](Mh1PipelinePayload& self, const std::size_t value) {
                self.state->num_edges = value;
            })
        .def_property_readonly("layer_count",
            [](const Mh1PipelinePayload& self) {
                return self.state->layers.size();
            })
        .def_property_readonly("topology",
            [](const Mh1PipelinePayload& self) {
                const auto& topology = self.state->topology;
                py::dict result;
                result["layers"] = topology.layers;
                result["types"] = topology.types;
                result["channels"] = *std::max_element(
                    topology.channels.begin(), topology.channels.end());
                result["l_max"] = topology.l_max;
                result["radial"] = topology.radial;
                result["edge_channels"] = *std::max_element(
                    topology.edge_channels.begin(),
                    topology.edge_channels.end());
                return result;
            })
        .def("layer",
            [](const Mh1PipelinePayload& self, const std::size_t index) {
                if (index >= self.state->layers.size())
                    throw py::index_error(
                        "the payload has "
                        + std::to_string(self.state->layers.size())
                        + " layer records; layer " + std::to_string(index)
                        + " was requested");
                return Mh1PipelineLayerPayload{self.state, index};
            },
            py::arg("index"));
    bind_model_buffer(payload, "node_embeddings",
        &Mh1PipelineSlotState::node_embeddings);
    bind_model_buffer(payload, "node_energies",
        &Mh1PipelineSlotState::node_energies);
    bind_model_buffer(payload, "node_forces", &Mh1PipelineSlotState::node_forces);
    bind_model_buffer(payload, "directed_forces",
        &Mh1PipelineSlotState::directed_forces);
}

// The declared topology as Python sees it: the scalar axes plus the
// per-layer axis table (the packet's field names, one entry per layer).
py::dict topology_to_dict(const Mh1PipelineTopology& topology)
{
    py::dict result;
    result["layers"] = topology.layers;
    result["types"] = topology.types;
    result["channels"] = *std::max_element(
        topology.channels.begin(), topology.channels.end());
    result["l_max"] = topology.l_max;
    result["radial"] = topology.radial;
    result["edge_channels"] = *std::max_element(
        topology.edge_channels.begin(), topology.edge_channels.end());
    py::list layers;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        py::dict entry;
        entry["channels"] = topology.channels[layer];
        entry["edge_channels"] = topology.edge_channels[layer];
        entry["product_correlation"] = topology.product_correlation[layer];
        entry["node_embedding"] = topology.node_embedding[layer];
        entry["linear_up"] = topology.linear_up[layer];
        entry["linear_res"] = topology.linear_res[layer];
        entry["skip"] = topology.skip[layer];
        entry["linear_1"] = topology.linear_1[layer];
        entry["linear_2"] = topology.linear_2[layer];
        entry["product_linear"] = topology.product_linear[layer];
        entry["folded_correlation_coefficients"] =
            topology.folded_correlation_coefficients[layer];
        entry["normalization_alpha_beta"] =
            topology.normalization_alpha_beta[layer];
        entry["gate_scalars"] = topology.gate_scalars[layer];
        entry["gate_channels"] = topology.gate_channels[layer];
        entry["readout"] = topology.readout[layer];
        entry["conditioned_mlp"] = topology.conditioned_mlp[layer];
        entry["density_mlp"] = topology.density_mlp[layer];
        layers.append(entry);
    }
    result["layer_axes"] = layers;
    return result;
}

Mh1PipelineWalkWidths walk_widths_from_python(const py::object& declared)
{
    const py::sequence layers = declared.cast<py::sequence>();
    if (static_cast<std::size_t>(layers.size()) != mh1_pipeline_layer_count)
        throw py::value_error(
            "the declared widths must name exactly "
            + std::to_string(mh1_pipeline_layer_count) + " layers, not "
            + std::to_string(layers.size()));
    Mh1PipelineWalkWidths widths;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const py::dict entry = layers[layer].cast<py::dict>();
        const auto value = [&entry, layer](const char* name) {
            if (!entry.contains(name))
                throw py::value_error("layer " + std::to_string(layer)
                    + " width '" + name + "' is missing");
            return entry[name].cast<std::size_t>();
        };
        auto& target = widths.layers[layer];
        target.layer_input = value("layer_input");
        target.messages = value("messages");
        target.edge_weights = value("edge_weights");
        target.up = value("up");
        target.pre_gate = value("pre_gate");
        target.interaction_output = value("interaction_output");
        target.layer_output = value("layer_output");
        target.gated = value("gated");
        target.density_path_values = value("density_path_values");
    }
    return widths;
}

// One walk's workspace, bound for the qualification surface and the entry
// point T4's composition port takes: `ensure` sizes it from the declared
// extents, `parameter(name)` reads or writes one arena, and `packet()` builds
// the pipeline packet from those arenas through the single packet mapping.
// (The handle type is shared with the evaluator binding through
// `mh1_pipeline_workspace_binding.hpp` so the forward composition can take
// the workspace from either TU.)

void bind_workspace_class(py::module_& module)
{
    auto workspace = py::class_<Mh1PipelineWorkspaceHandle>(module,
        "_Mh1PipelineWorkspace",
        "One MH1 walk's memory: the Kokkos-backed payload every slot shares, "
        "the per-layer stage scratch, the device-compacted graph, and one "
        "arena per packet dynamic field. Sized once per (topology, widths, "
        "graph extents) and never borrowed from the evaluator's own arena.");
    workspace
        .def_property_readonly("precision",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.precision;
            })
        .def_property_readonly("topology", [](const Mh1PipelineWorkspaceHandle& self) {
            return self.template visit_as<py::dict>(
                [](const auto& ws, const auto&) {
                    return topology_to_dict(ws.topology);
                });
        })
        .def_property_readonly("num_nodes", [](const Mh1PipelineWorkspaceHandle& self) {
            return self.template visit_as<std::size_t>(
                [](const auto& ws, const auto&) { return ws.num_nodes; });
        })
        .def_property_readonly("num_edges", [](const Mh1PipelineWorkspaceHandle& self) {
            return self.template visit_as<std::size_t>(
                [](const auto& ws, const auto&) { return ws.num_edges; });
        })
        .def_property_readonly("bytes", [](const Mh1PipelineWorkspaceHandle& self) {
            return self.template visit_as<std::size_t>(
                [](const auto& ws, const auto&) { return ws.bytes(); });
        })
        .def_property_readonly("carrier_bytes",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return ws.carrier_bytes();
                    });
            })
        .def_property_readonly("mirror_bytes",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return ws.mirror_bytes();
                    });
            })
        .def_property_readonly("view_count",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return mh1_pipeline_workspace_view_count(ws);
                    });
            })
        .def_property("tile_mode",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::string>(
                    [](const auto& ws, const auto&) {
                        return std::string(
                            mh1_pipeline_tile_mode_name(ws.tile_mode));
                    });
            },
            [](Mh1PipelineWorkspaceHandle& self, const std::string& name) {
                self.visit([&](auto& ws, const auto&) {
                    ws.tile_mode = mh1_pipeline_tile_mode_from_name(name);
                    // A grid chosen for the previous mode must not survive
                    // the flip: Tasks 3/4 refuse a zero grid in tiled mode,
                    // and the next `begin_walk` re-selects.
                    ws.tile_rows = 0;
                    ws.tile_first = 0;
                    ws.tile_count = 0;
                    ws.tile_grid_nodes = 0;
                });
            },
            "The buffer set this workspace sizes: 'untiled' (the release "
            "default) or 'tiled'.")
        .def_property("node_state_policy",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::string>(
                    [](const auto& ws, const auto&) {
                        return ws.node_state_policy;
                    });
            },
            [](Mh1PipelineWorkspaceHandle& self, const std::string& policy) {
                self.visit([&](auto& ws, const auto&) {
                    set_mh1_pipeline_node_state_policy(ws, policy);
                });
            },
            "The node-state retention policy: 'full-retention-v1', "
            "'retain-interaction-v1', 'recompute-v1' (host default), or "
            "'reuse-adjoints-v1' (device default full-retention-v1). Frozen "
            "once a walk chooses its grid.")
        .def_property_readonly("tile_rows",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return ws.tile_rows;
                    });
            })
        .def_property_readonly("tile_first",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return ws.tile_first;
                    });
            })
        .def_property_readonly("tile_count",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<std::size_t>(
                    [](const auto& ws, const auto&) {
                        return ws.tile_count;
                    });
            })
        .def("select_tile_rows",
            [](const Mh1PipelineWorkspaceHandle& self,
               const std::size_t num_nodes, const std::size_t free_bytes,
               const std::size_t total_bytes) {
                return self.template visit_as<std::size_t>(
                    [&](const auto& ws, const auto&) {
                        return select_mh1_pipeline_tile_rows(
                            ws, num_nodes, free_bytes, total_bytes);
                    });
            },
            py::arg("num_nodes"), py::arg("free_bytes"),
            py::arg("total_bytes"),
            "Choose the largest tile-row candidate whose live bytes fit the "
            "reclaimable device window, or throw naming the byte counts.")
        .def("begin_walk",
            [](Mh1PipelineWorkspaceHandle& self,
               const std::size_t num_nodes) {
                self.visit([&](auto& ws, const auto&) {
                    begin_mh1_pipeline_walk(ws, num_nodes);
                });
            },
            py::arg("num_nodes"),
            "Start one walk: freeze the node-state policy, choose and fence "
            "the tile grid, and record the tile count.")
        .def("tile_bytes_for_rows",
            [](const Mh1PipelineWorkspaceHandle& self,
               const std::size_t rows) {
                return self.template visit_as<std::size_t>(
                    [&](const auto& ws, const auto&) {
                        return ws.tile_bytes_for_rows(rows);
                    });
            },
            py::arg("rows"),
            "The live tile bytes a `rows`-row grid needs under the active "
            "policy: the two per-layer tile sets, skipping the fields the "
            "node-state policy keeps resident full-N (zero in untiled mode, "
            "where no tile set is sized).")
        .def("field_is_resident",
            [](const Mh1PipelineWorkspaceHandle& self,
               const std::size_t layer, const std::string& field) {
                return self.template visit_as<bool>(
                    [&](const auto& ws, const auto&) {
                        return ws.field_is_resident(layer, field);
                    });
            },
            py::arg("layer"), py::arg("field"),
            "Whether `field` stays resident full-N under the active "
            "node-state policy.")
        .def("byte_report",
            [](const Mh1PipelineWorkspaceHandle& self) {
                return self.template visit_as<
                    std::map<std::string, std::size_t>>(
                    [](const auto& ws, const auto&) {
                        return mh1_pipeline_workspace_byte_report(ws);
                    });
            },
            "Bytes by buffer name: `l<layer>.scratch.<field>` for the "
            "untiled set and `l<layer>.tile.fwd|rev.<field>` for the tile "
            "sets.")
        .def("set_device_memory_info",
            [](Mh1PipelineWorkspaceHandle& self,
               const std::size_t free_bytes, const std::size_t total_bytes) {
                self.visit([&](auto& ws, const auto&) {
                    ws.device_free_bytes = free_bytes;
                    ws.device_total_bytes = total_bytes;
                });
            },
            py::arg("free_bytes"), py::arg("total_bytes"),
            "Record the walk device's free/total bytes (the whole-module's "
            "`execution_geometry_device_free_/total_` override). Zero total "
            "means no device memory info; the row policy then uses 512.")
        .def_property_readonly("payload",
            [](const Mh1PipelineWorkspaceHandle& self) {
                if (self.is_float64())
                    throw py::value_error(
                        "the float64 MH1 workspace has no qualification "
                        "payload (the Python-walk carrier is the FP32 "
                        "harness); use the evaluator-native walk");
                return Mh1PipelinePayload{self.workspace->slot};
            })
        .def("ensure",
            [](Mh1PipelineWorkspaceHandle& self, const py::object& topology,
               const py::object& widths, const std::size_t num_nodes,
               const std::size_t num_edges) {
                const auto declared = mh1_pipeline_topology_from_json(
                    to_json(topology), "workspace");
                const auto declared_widths = walk_widths_from_python(widths);
                self.visit([&](auto& ws, const auto&) {
                    ensure_mh1_pipeline_workspace(
                        ws, declared, declared_widths, num_nodes, num_edges);
                });
            },
            py::arg("topology"), py::arg("widths"), py::arg("num_nodes"),
            py::arg("num_edges"),
            "Re-size in place: growth-only, so a graph no larger than the "
            "current capacities moves no buffer.")
        .def("ensure",
            [](Mh1PipelineWorkspaceHandle& self,
               const std::optional<std::size_t> nodes,
               const std::optional<std::size_t> edges) {
                self.visit([&](auto& ws, const auto&) {
                    // `same_topology`/`same_widths` compare before any write,
                    // and self-assigning these value types through the
                    // const-reference parameter is well-defined.
                    ensure_mh1_pipeline_workspace(ws, ws.topology, ws.widths,
                        nodes.value_or(ws.num_nodes),
                        edges.value_or(ws.num_edges));
                });
            },
            py::arg("nodes") = py::none(), py::arg("edges") = py::none(),
            "Re-size in place at new graph extents, reusing the stored "
            "topology and stage widths (growth-only).")
        .def("poison_workspace_for_testing",
            [](Mh1PipelineWorkspaceHandle& self) {
                py::gil_scoped_release release;
                self.visit([&](auto& ws, const auto&) {
                    poison_mh1_pipeline_dynamic_buffers(ws);
                });
            },
            "Fill every dynamic buffer with quiet NaN over its whole "
            "capacity. A walk that reproduces its result afterwards never "
            "reads a buffer's previous contents.")
        .def("parameter",
            [](Mh1PipelineWorkspaceHandle& self, const std::string& name) {
                const std::size_t index = mh1_pipeline_field_index(name);
                return self.visit_as<py::object>(
                    [&](auto& ws, const auto& owner) {
                        auto& buffer = ws.parameters[index];
                        // Read-only view: on a mirrored (device) build the
                        // host side is a mirror, so a write through this view
                        // would be silently dropped instead of reaching the
                        // launch space. `set_parameter` is the supported
                        // write path.
                        py::object view = buffer_view(buffer, owner);
                        view.attr("flags").attr("writeable") = py::bool_(false);
                        return view;
                    });
            },
            py::arg("name"))
        .def("layer_scratch",
            [](Mh1PipelineWorkspaceHandle& self, const std::size_t index) {
                return self.visit_as<py::dict>(
                    [&](auto& workspace, const auto& owner) {
                        if (index >= workspace.layer_scratch.size())
                            throw py::index_error(
                                "the workspace has "
                                + std::to_string(
                                    workspace.layer_scratch.size())
                                + " layer scratch records; layer "
                                + std::to_string(index) + " was requested");
                        auto& scratch = workspace.layer_scratch[index];
                        auto& forward = workspace.forward.layers[index];
                        py::dict result;
                        result["up"] = buffer_view(scratch.up, owner);
                        result["pre_gate"] =
                            buffer_view(scratch.pre_gate, owner);
                        result["interaction_output"] =
                            buffer_view(scratch.interaction_output, owner);
                        result["up_probe"] =
                            buffer_view(forward.up_probe, owner);
                        result["linear_parameters"] =
                            buffer_view(forward.linear_parameters, owner);
                        // Width-neutral observation of the layer's cross-slot
                        // payload (the FP64 workspace has no Python-walk
                        // carrier): read the h stage's inputs/outputs too.
                        auto& state = workspace.slot->layers[index];
                        result["messages"] = buffer_view(state.messages, owner);
                        result["densities"] =
                            buffer_view(state.densities, owner);
                        result["node_program"] =
                            buffer_view(state.node_program, owner);
                        // The h reverse's four declared outputs (M5 Task 5):
                        // the previous-layer adjoint, the message/density
                        // adjoints the r reverse consumes, and the up adjoint
                        // (layer 1 only).
                        result["previous_adjoint"] =
                            buffer_view(scratch.previous_adjoint, owner);
                        result["message_adjoint"] =
                            buffer_view(scratch.message_adjoint, owner);
                        result["up_adjoint"] =
                            buffer_view(scratch.up_adjoint, owner);
                        result["density_adjoint"] =
                            buffer_view(scratch.density_adjoint, owner);
                        // M4.4 5B: the retained pre-gate adjoint the factored
                        // layer-0 reverse projects through each level's Q^T.
                        result["pre_gate_adjoint"] =
                            buffer_view(scratch.pre_gate_adjoint, owner);
                        return result;
                    });
            },
            py::arg("index"),
            "The forward composition's per-layer tensors (the scratch the "
            "walk owns): the h stage's retained tensors, the ir_mul message "
            "projection, the up probe output, and the assembled node-program "
            "pack. Observation surface for the boundary digests.")
        .def("reverse_scratch",
            [](Mh1PipelineWorkspaceHandle& self) {
                return self.visit_as<py::dict>(
                    [&](auto& workspace, const auto& owner) {
                        auto& reverse = workspace.reverse;
                        auto& compact = workspace.compact;
                        py::dict result;
                        // The receiver CSR and unit directions are the
                        // device-compacted graph's rows now; the copy is the
                        // observation surface, not the launch side.
                        result["receiver_offsets"] = compact_values(
                            compact.receiver_offsets);
                        result["unit_xyz"] = compact_values(compact.unit_xyz);
                        result["source_adjoint"] =
                            buffer_view(reverse.source_adjoint, owner);
                        result["correction"] =
                            buffer_view(reverse.correction, owner);
                        result["previous_seed"] =
                            buffer_view(reverse.previous_seed, owner);
                        result["stress"] =
                            buffer_view(reverse.stress_tensor, owner);
                        // The retained total this composition scratch owns.
                        result["bytes"] = reverse.bytes();
                        return result;
                    });
            },
            "The reverse composition's graph schedule and transposes (the "
            "workspace owns them): the compact receiver CSR, the compact unit "
            "directions, the r reverse's source adjoint, the fold's "
            "correction and layer-0 seed, and the 3x3 stress reduction. "
            "Observation surface only.")
        .def("reduction_buffers",
            [](Mh1PipelineWorkspaceHandle& self) {
                // The reverse composition's reduction outputs, read from the
                // carrier on either precision. The FP32 qualification payload
                // exposes the same slot; the FP64 workspace deliberately has
                // no Python-walk payload, so this is the width-neutral
                // observation surface (the evaluator's own reductions are the
                // production reader).
                return self.visit_as<py::dict>(
                    [](auto& workspace, const auto&) {
                        py::dict result;
                        result["node_energies"] = buffer_view(
                            workspace.slot->node_energies, workspace.slot);
                        result["node_forces"] = buffer_view(
                            workspace.slot->node_forces, workspace.slot);
                        result["directed_forces"] = buffer_view(
                            workspace.slot->directed_forces, workspace.slot);
                        return result;
                    });
            },
            "The per-node energies, per-atom forces, and per-directed-edge "
            "forces of the last composition, at the workspace's own precision. "
            "Observation surface only.")
        .def("set_parameter",
            [](Mh1PipelineWorkspaceHandle& self, const std::string& name,
               const py::object& values) {
                const std::size_t index = mh1_pipeline_field_index(name);
                self.visit([&](auto& workspace, const auto&) {
                    using Scalar = typename std::decay_t<
                        decltype(workspace)>::scalar_type;
                    const py::object declared = values.attr("dtype");
                    const py::object expected = py::dtype::of<Scalar>();
                    if (!declared.equal(expected))
                        throw py::type_error(
                            "parameter arena '" + name + "' holds "
                            + std::string(py::str(expected))
                            + " elements; the assigned array is "
                            + std::string(py::str(declared))
                            + " (an FP64 pipeline never accepts an FP32 "
                              "parameter array)");
                    const auto array =
                        values.cast<py::array_t<Scalar,
                            py::array::c_style>>();
                    auto& buffer = workspace.parameters[index];
                    const std::size_t logical = buffer.size();
                    if (static_cast<std::size_t>(array.size()) != logical)
                        throw py::value_error(
                            "parameter arena '" + name + "' has "
                            + std::to_string(logical) + " elements; "
                            + std::to_string(array.size()) + " were assigned");
                    if (logical != 0)
                        std::copy_n(
                            array.data(), logical, buffer.host_data());
                    buffer.sync_to_device();
                });
            },
            py::arg("name"), py::arg("values"))
        .def("set_read_only_tables",
            [](Mh1PipelineWorkspaceHandle& self, const py::object& radial_basis,
               const py::object& atomic_energies, const double cutoff,
               const double scale, const double shift) {
                const auto radial =
                    radial_basis.cast<py::array_t<double,
                        py::array::c_style|py::array::forcecast>>();
                const auto energies =
                    atomic_energies.cast<py::array_t<double,
                        py::array::c_style|py::array::forcecast>>();
                self.radial_basis = radial_basis;
                self.atomic_energies = atomic_energies;
                // The read-only tables are FP64 in both precisions: the
                // evaluator's Bessel basis and atomic energies are FP64 model
                // data and the launch-side contract declares them double.
                self.visit([&](auto& workspace, const auto&) {
                    workspace.read_only_tables.radial_basis = radial.data();
                    workspace.read_only_tables.atomic_energies =
                        energies.data();
                    if constexpr (Mh1PipelineDoubleBuffer::mirrored) {
                        auto& mirror = workspace.atomic_energies_mirror;
                        const auto count =
                            static_cast<std::size_t>(energies.size());
                        mirror.resize(count);
                        if (count != 0)
                            std::copy_n(energies.data(), count,
                                mirror.host_data());
                        mirror.sync_to_device();
                        workspace.read_only_tables.atomic_energies_device =
                            count != 0 ? mirror.device_data() : nullptr;
                    } else {
                        workspace.read_only_tables.atomic_energies_device =
                            nullptr;
                    }
                    workspace.read_only_tables.cutoff = cutoff;
                    workspace.read_only_tables.scale = scale;
                    workspace.read_only_tables.shift = shift;
                });
            },
            py::arg("radial_basis"), py::arg("atomic_energies"),
            py::arg("cutoff"), py::arg("scale"), py::arg("shift"))
        .def("set_h0_tables",
            [](Mh1PipelineWorkspaceHandle& self, const py::object& up,
               const py::object& skip, const py::object& residual,
               const py::object& model_indices) {
                self.visit([&](auto& workspace, const auto&) {
                    using Scalar = typename std::decay_t<
                        decltype(workspace)>::scalar_type;
                    const auto scalar_rows = [](const py::object& object,
                                                  const char* name) {
                        const py::object expected = py::dtype::of<Scalar>();
                        const py::object declared = object.attr("dtype");
                        if (!declared.equal(expected))
                            throw py::type_error(
                                std::string("h0 table '") + name
                                + "' holds "
                                + std::string(py::str(expected))
                                + " elements; the assigned array is "
                                + std::string(py::str(declared)));
                        const auto array = object.cast<
                            py::array_t<Scalar, py::array::c_style>>();
                        return std::vector<Scalar>(
                            array.data(), array.data() + array.size());
                    };
                    const py::object declared_indices =
                        model_indices.attr("dtype");
                    if (!declared_indices.equal(
                            py::dtype::of<std::int32_t>()))
                        throw py::type_error(
                            "h0 table 'model_indices' must be int32");
                    const auto indices = model_indices.cast<
                        py::array_t<std::int32_t, py::array::c_style>>();
                    const std::vector<std::int32_t> index_vector(
                        indices.data(), indices.data() + indices.size());
                    const std::size_t rows = index_vector.size();
                    if (rows == 0)
                        throw py::value_error(
                            "h0 tables need at least one exported species");
                    const auto width = [rows](const py::object& object,
                                              const char* name) {
                        const auto elements = static_cast<std::size_t>(
                            object.attr("size").cast<py::ssize_t>());
                        if (elements % rows != 0)
                            throw py::value_error(
                                std::string("h0 table '") + name + "' holds "
                                + std::to_string(elements)
                                + " elements, not a whole number of "
                                + std::to_string(rows) + " rows");
                        return elements / rows;
                    };
                    const auto up_width = width(up, "up");
                    const auto skip_width = width(skip, "skip");
                    const auto residual_width = width(residual, "residual");
                    fill_mh1_pipeline_h0_tables(workspace,
                        scalar_rows(up, "up"), up_width,
                        scalar_rows(skip, "skip"), skip_width,
                        scalar_rows(residual, "residual"), residual_width,
                        index_vector);
                });
            },
            py::arg("up"), py::arg("skip"), py::arg("residual"),
            py::arg("model_indices"),
            "Fill the M2.1 model-static layer-0 per-element tables once: one "
            "row per exported species (`up`, `skip`, `residual`, each at the "
            "pipeline's scalar width) and the exported row -> model element "
            "map (`model_indices`, int32). The compositions gather and read "
            "these arenas; nothing is copied per evaluation.")
        .def("set_h1_tables",
            [](Mh1PipelineWorkspaceHandle& self, const py::object& h1_bias,
               const py::object& atomic_energy_shift) {
                self.visit([&](auto& workspace, const auto&) {
                    using workspace_type =
                        std::remove_reference_t<decltype(workspace)>;
                    using scalar_type =
                        typename workspace_type::scalar_type;
                    const auto scalar_rows = [](const py::object& object,
                                                  const char* name) {
                        const auto array = object.cast<py::array_t<scalar_type,
                            py::array::c_style | py::array::forcecast>>();
                        return std::vector<scalar_type>(
                            array.data(), array.data() + array.size());
                    };
                    const auto h1_bias_array = h1_bias.cast<py::array_t<
                        scalar_type, py::array::c_style | py::array::forcecast>>();
                    const std::size_t rows = workspace.h0_table_rows;
                    if (rows == 0)
                        throw py::value_error(
                            "fill the h0 tables before the h1 tables");
                    const std::size_t elements = static_cast<std::size_t>(
                        h1_bias_array.size());
                    if (elements % rows != 0)
                        throw py::value_error(
                            "h1 table 'bias' holds "
                            + std::to_string(elements)
                            + " elements, not a whole number of "
                            + std::to_string(rows) + " species rows");
                    // The energy tail accumulates in FP64: the shift is
                    // stored at double precision regardless of the pipeline
                    // scalar width, unlike the GEMM-bound H1_bias rows.
                    const auto shift_array = atomic_energy_shift.cast<
                        py::array_t<double, py::array::c_style
                            | py::array::forcecast>>();
                    const std::vector<double> shift_values(shift_array.data(),
                        shift_array.data() + shift_array.size());
                    fill_mh1_pipeline_h1_tables(workspace,
                        scalar_rows(h1_bias, "h1_bias"), elements / rows,
                        shift_values);
                });
            },
            py::arg("h1_bias"), py::arg("atomic_energy_shift"),
            "Fill the M2.2 composed model-static tables once: the layer-1 "
            "`H1_bias[T][C_l0]` row per exported species and the per-species "
            "`atomic_energy_shift[T]` the final energy tail adds.")
        .def("packet", [](Mh1PipelineWorkspaceHandle& self) {
            return self.visit_as<py::dict>(
                [](auto& workspace, const auto&) {
                    const auto carrier =
                        build_mh1_pipeline_workspace_packet(workspace);
                    return std::visit([&](const auto& packet) {
                        py::dict result;
                        result["struct_size"] = packet.struct_size;
                        result["abi_version"] = packet.abi_version;
                        result["layers"] = packet.layers;
                        result["types"] = packet.types;
                        result["channels"] = packet.channels;
                        result["l_max"] = packet.l_max;
                        result["radial"] = packet.radial;
                        result["edge_channels"] = packet.edge_channels;
                        result["field_type"] = mh1_pipeline_field_type_name(
                            workspace.packet_storage.field_type);
                        result["field_type_size"] =
                            mh1_pipeline_storage_scalar_size(
                                workspace.packet_storage);
                        py::list correlations;
                        for (std::size_t layer = 0;
                             layer < static_cast<std::size_t>(packet.layers); ++layer)
                            correlations.append(packet.product_correlation[layer]);
                        result["product_correlation"] = correlations;
                        py::dict arenas;
                        for (const auto& spec : mh1_pipeline_fields(packet.layers)) {
                            const std::size_t index =
                                static_cast<std::size_t>(spec.field);
                            py::dict entry;
                            entry["pointer"] = reinterpret_cast<std::uintptr_t>(
                                workspace.packet_storage.data[index]);
                            entry["elements"] =
                                workspace.packet_storage.allocation_elements[index];
                            arenas[spec.name] = entry;
                        }
                        result["arenas"] = arenas;
                        result["radial_basis"] = reinterpret_cast<std::uintptr_t>(
                            packet.radial_basis);
                        result["atomic_energies"] =
                            reinterpret_cast<std::uintptr_t>(
                                packet.atomic_energies);
                        result["atomic_energies_device"] =
                            reinterpret_cast<std::uintptr_t>(
                                workspace.read_only_tables.atomic_energies_device);
                        result["cutoff"] = packet.cutoff;
                        result["scale"] = packet.scale;
                        result["shift"] = packet.shift;
                        return result;
                    }, carrier);
                });
        })
        .def("factored_scratch", [](Mh1PipelineWorkspaceHandle& self) {
            return self.visit_as<py::dict>([](auto& workspace, const auto&) {
                const auto copy = [](auto& buffer) -> py::array {
                    using value_type = typename std::decay_t<decltype(
                        buffer)>::view_type::value_type;
                    buffer.sync_to_host();
                    py::array_t<value_type> array(
                        static_cast<py::ssize_t>(buffer.size()));
                    if (buffer.size() != 0)
                        std::copy(buffer.host_data(),
                            buffer.host_data() + buffer.size(),
                            array.mutable_data());
                    return array;
                };
                auto& state = workspace.factored_l0;
                py::dict result;
                result["requested"] = state.requested;
                result["available"] = state.tables != nullptr
                    && state.unavailable_reason.empty();
                result["unavailable_reason"] = state.unavailable_reason;
                if (state.tables) {
                    const auto& tables = *state.tables;
                    result["T"] = tables.active_type_count;
                    result["NB"] = tables.basis_width;
                    result["K0"] = tables.active_type_count
                        * tables.basis_width;
                    result["levels"] =
                        static_cast<int>(tables.Q.size());
                    py::list widths;
                    for (const int width : tables.level_widths)
                        widths.append(width);
                    result["level_widths"] = widths;
                }
                result["phi0_capacity_nodes"] = state.phi0_capacity_nodes;
                result["neigh_capacity"] = state.neigh_capacity;
                result["phi0_stride"] = state.phi0_stride();
                result["pre_gate_stride"] = state.pre_gate_stride();
                // The compact-type derivation bookkeeping: the generation the
                // launch-space mapping covers, how many times it was actually
                // derived, and how many evaluations consumed it unchanged.
                result["compact_type_generation"] =
                    state.compact_type_generation;
                result["compact_type_builds"] = state.compact_type_builds;
                result["compact_type_hits"] = state.compact_type_hits;
                // Allocation identity per grow-only buffer: the generation
                // advances only when the storage is actually replaced, and the
                // address is stable while it is reused. Together they prove a
                // steady-state evaluation allocated nothing, including dPhi0.
                const auto storage = [&result](const char* name,
                                            const auto& buffer) {
                    result[py::str(std::string(name) + "_generation")] =
                        buffer.allocation_generation();
                    result[py::str(std::string(name) + "_address")] =
                        reinterpret_cast<std::uintptr_t>(
                            buffer.device_data());
                };
                storage("phi0", state.phi0);
                storage("dphi0", state.dphi0);
                storage("node_compact_types", state.node_compact_types);
                storage("neigh_compact_types", state.neigh_compact_types);
                result["phi0"] = copy(state.phi0);
                result["dphi0"] = copy(state.dphi0);
                result["node_compact_types"] =
                    copy(state.node_compact_types);
                result["neigh_compact_types"] =
                    copy(state.neigh_compact_types);
                return result;
            });
        },
            "M4.4 5A factored layer-0 scratch: the bound Task-1 table shape, "
            "the named route status, and the grow-only Phi0/dPhi0 and "
            "launch-space compact-type arrays. Diagnostics only; the "
            "composition never reads these through Python.");
}

// The Python device walk's cuBLAS phase arm: the same descriptor validation,
// admission and executor the native module uses. Descriptors arrive as the
// artifact's `_desc_v1` bytes; operands and the stream are raw addresses.
std::span<const std::byte> descriptor_bytes(const py::bytes& bytes)
{
    const std::string_view view(bytes);
    return {reinterpret_cast<const std::byte*>(view.data()), view.size()};
}

py::dict dispatch_dict(const execution::Mh1BatchedGemmDispatch& dispatch)
{
    py::dict result;
    result["tiles"] = dispatch.tiles;
    result["threshold"] = dispatch.threshold;
    result["kernel_arm"] = dispatch.kernel_arm;
    result["kernel_launches"] = dispatch.kernel_launches;
    result["vectorized"] = dispatch.vectorized;
    result["all_n64"] = dispatch.all_n64;
    return result;
}

#if defined(KOKKOS_ENABLE_HIP)
// Construct one executor with the threshold environment temporarily forced
// to `threshold` (nullopt leaves the ambient value), restoring the previous
// environment before returning. The executor keeps its frozen value: this is
// the documented per-construction freeze mechanism, exercised exactly as the
// sweep and the lockstep forcing drive it.
std::unique_ptr<execution::Mh1CublasPhaseExecutor> forced_threshold_executor(
    const std::optional<long long> threshold)
{
    constexpr const char* name = "SYMMETRIX_MH1_GEMM_TILE_THRESHOLD";
    const char* previous = std::getenv(name);
    const std::string saved = previous == nullptr ? std::string() : previous;
    const bool was_set = previous != nullptr;
    if (threshold.has_value())
        ::setenv(name, std::to_string(*threshold).c_str(), 1);
    else
        ::unsetenv(name);
    auto executor = std::make_unique<execution::Mh1CublasPhaseExecutor>();
    if (was_set)
        ::setenv(name, saved.c_str(), 1);
    else
        ::unsetenv(name);
    return executor;
}

// Drive both GEMM arms of the executor on the same host inputs and return
// both results plus each arm's dispatch decision. The qualification harness
// for the batched-GEMM port: small-matrix cases, tails, accumulate, path
// weights, chunking, and both B layouts, all against the rocBLAS arm within
// the FP32 reassociation policy.
void bind_batched_gemm_probe(py::module_& module)
{
    module.def(
        "_mh1_batched_gemm_probe",
        [](const py::bytes& descriptors, const std::int32_t kind,
           const std::string& phase,
           const py::array_t<float,
               py::array::c_style | py::array::forcecast>& a,
           const py::array_t<float,
               py::array::c_style | py::array::forcecast>& c,
           const py::array_t<float,
               py::array::c_style | py::array::forcecast>& b,
           const std::int64_t nodes,
           const std::optional<long long> threshold, const bool transpose) {
            ensure_kokkos_runtime();
            if (!execution::mh1_cublas_available())
                throw std::runtime_error(
                    "MH1 batched-GEMM probe '" + phase
                    + "' requires a HIP build linked with rocBLAS");
            const auto parsed = execution::mh1_cublas_descriptors(
                descriptor_bytes(descriptors), kind, phase);
            const auto check = [phase](const hipError_t status,
                                    const char* operation) {
                if (status != hipSuccess)
                    throw std::runtime_error(
                        "MH1 batched-GEMM probe '" + phase + "' " + operation
                        + " failed: " + hipGetErrorString(status));
            };
            float* device_a = nullptr;
            float* device_b = nullptr;
            float* device_kernel = nullptr;
            float* device_blas = nullptr;
            check(hipMalloc(&device_a, a.nbytes()), "hipMalloc(a)");
            try {
                check(hipMalloc(&device_b, b.nbytes()), "hipMalloc(b)");
                try {
                    check(hipMalloc(&device_kernel, c.nbytes()),
                        "hipMalloc(kernel C)");
                    try {
                        check(hipMalloc(&device_blas, c.nbytes()),
                            "hipMalloc(blas C)");
                        try {
                            check(hipMemcpy(device_a, a.data(), a.nbytes(),
                                      hipMemcpyHostToDevice),
                                "hipMemcpy(a)");
                            check(hipMemcpy(device_b, b.data(), b.nbytes(),
                                      hipMemcpyHostToDevice),
                                "hipMemcpy(b)");
                            check(hipMemcpy(device_kernel, c.data(), c.nbytes(),
                                      hipMemcpyHostToDevice),
                                "hipMemcpy(kernel C)");
                            check(hipMemcpy(device_blas, c.data(), c.nbytes(),
                                      hipMemcpyHostToDevice),
                                "hipMemcpy(blas C)");
                            const auto run = [&](auto& executor, float* target) {
                                if (transpose)
                                    executor.run_transpose(parsed, kind, phase,
                                        device_a, target, device_b, nodes,
                                        nullptr);
                                else
                                    executor.run(parsed, kind, phase, device_a,
                                        target, device_b, nodes, nullptr);
                            };
                            auto kernel_executor =
                                forced_threshold_executor(threshold);
                            run(*kernel_executor, device_kernel);
                            auto blas_executor = forced_threshold_executor(0);
                            run(*blas_executor, device_blas);
                            check(hipDeviceSynchronize(),
                                "hipDeviceSynchronize");
                            py::array_t<float> kernel_result(c.size());
                            check(hipMemcpy(kernel_result.mutable_data(),
                                      device_kernel, c.nbytes(),
                                      hipMemcpyDeviceToHost),
                                "hipMemcpy(kernel C back)");
                            py::array_t<float> blas_result(c.size());
                            check(hipMemcpy(blas_result.mutable_data(),
                                      device_blas, c.nbytes(),
                                      hipMemcpyDeviceToHost),
                                "hipMemcpy(blas C back)");
                            py::dict result;
                            result["kernel"] = kernel_result;
                            result["blas"] = blas_result;
                            result["dispatch"] =
                                dispatch_dict(kernel_executor->last_dispatch());
                            result["blas_dispatch"] =
                                dispatch_dict(blas_executor->last_dispatch());
                            return result;
                        } catch (...) {
                            hipFree(device_blas);
                            throw;
                        }
                    } catch (...) {
                        hipFree(device_kernel);
                        throw;
                    }
                } catch (...) {
                    hipFree(device_b);
                    throw;
                }
            } catch (...) {
                hipFree(device_a);
                throw;
            }
        },
        py::arg("descriptors"), py::arg("kind"), py::arg("phase"),
        py::arg("a"), py::arg("c"), py::arg("b"), py::arg("nodes"),
        py::arg("threshold") = py::none(), py::arg("transpose") = false);
}
#endif
void bind_cublas_phase(py::module_& module)
{
    using execution::Mh1CublasPhaseExecutor;
    module.def(
        "_mh1_cublas_validate_phase",
        [](const py::bytes& descriptors, const std::int32_t kind,
           const std::string& phase) {
            (void)execution::mh1_cublas_descriptors(
                descriptor_bytes(descriptors), kind, phase);
        },
        py::arg("descriptors"), py::arg("kind"), py::arg("phase"));
    module.def(
        "_mh1_cublas_admit_phase",
        [](const bool reverse, const std::string& suffix,
           const std::int32_t kind, const std::array<std::int32_t, 3>& bind,
           const std::size_t scalar_size, const py::bytes& descriptors) {
            const auto parsed = execution::mh1_cublas_descriptors(
                descriptor_bytes(descriptors), kind, suffix);
            execution::admit_mh1_cublas_phase(
                reverse, suffix, kind, bind, scalar_size, parsed);
        },
        py::arg("reverse"), py::arg("suffix"), py::arg("kind"),
        py::arg("bind"), py::arg("scalar_size"), py::arg("descriptors"));
    module.def("_mh1_cublas_available", &execution::mh1_cublas_available);
    py::class_<Mh1CublasPhaseExecutor>(module, "_Mh1CublasPhaseExecutor")
        .def(py::init<>())
        .def(
            "run",
            [](Mh1CublasPhaseExecutor& executor, const py::bytes& descriptors,
               const std::int32_t kind, const std::string& phase,
               const std::uintptr_t a, const std::uintptr_t c,
               const std::uintptr_t b, const std::int64_t nodes,
               const std::uintptr_t stream) {
                const auto parsed = execution::mh1_cublas_descriptors(
                    descriptor_bytes(descriptors), kind, phase);
                executor.run(parsed, kind, phase,
                    reinterpret_cast<const float*>(a),
                    reinterpret_cast<float*>(c),
                    reinterpret_cast<const float*>(b), nodes,
                    reinterpret_cast<void*>(stream));
            },
            py::arg("descriptors"), py::arg("kind"), py::arg("phase"),
            py::arg("a"), py::arg("c"), py::arg("b"), py::arg("nodes"),
            py::arg("stream"))
        .def("reset", &Mh1CublasPhaseExecutor::reset)
        .def(
            "last_dispatch",
            [](const Mh1CublasPhaseExecutor& executor) {
                return dispatch_dict(executor.last_dispatch());
            });

    // The batched-GEMM dispatch plan of a descriptor set: pure host
    // arithmetic (tile count, n64 rule, default threshold, chunk count,
    // vectorizability of the resolved layout against null bases), testable
    // on every backend.
    module.def(
        "_mh1_batched_gemm_plan",
        [](const py::bytes& descriptors, const std::int64_t nodes,
           const long long multiprocessor_count, const bool transposed) {
            const auto parsed = execution::mh1_cublas_descriptors(
                descriptor_bytes(descriptors),
                execution::mh1_phase_kind_cublas, "plan_phase");
            std::vector<execution::Mh1BatchedGemmEntry> entries;
            entries.reserve(parsed.size());
            for (const auto& descriptor : parsed)
                entries.push_back(execution::mh1_batched_gemm_entry(
                    descriptor, nullptr, nullptr, nullptr, nodes, transposed));
            py::dict result;
            result["tiles"] = py::int_(
                execution::mh1_batched_gemm_tiles(parsed, nodes));
            result["threshold"] = py::int_(
                execution::mh1_batched_gemm_default_threshold(
                    parsed, multiprocessor_count));
            result["all_n64"] = execution::mh1_batched_gemm_all_n64(parsed);
            result["kernel_launches"] = py::int_(
                (parsed.size() + execution::mh1_batched_gemm_capacity - 1)
                / execution::mh1_batched_gemm_capacity);
            result["vectorizable"] =
                execution::mh1_batched_gemm_vectorizable(entries);
            return result;
        },
        py::arg("descriptors"), py::arg("nodes"),
        py::arg("multiprocessor_count"), py::arg("transposed") = false);

    // The threshold override an executor constructed now would freeze:
    // None (default formula), a nonnegative tile count, or a named refusal
    // for an invalid spelling.
    module.def(
        "_mh1_batched_gemm_threshold_override",
        []() -> py::object {
            const auto override =
                execution::mh1_batched_gemm_threshold_override("construction");
            if (!override.has_value())
                return py::none();
            return py::int_(*override);
        });

#if defined(KOKKOS_ENABLE_HIP)
    bind_batched_gemm_probe(module);
#endif
}

} // namespace

void bind_mh1_pipeline_executor(py::module_& module)
{
    bind_payload_classes(module);
    bind_workspace_class(module);

    // Minimal native entry T4's composition port takes: one workspace sized
    // from the declared topology, the declared stage widths, and the graph
    // extents. The object owns its buffers; the payload it exposes is the
    // same view set the executor's walk hands to every slot.
    module.def(
        "_mh1_pipeline_workspace",
        [](const py::object& topology, const py::object& widths,
           const std::size_t num_nodes, const std::size_t num_edges,
           const std::string& precision,
           const std::string& node_state_policy,
           const std::string& tile_mode,
           const std::size_t tile_rows,
           const std::size_t free_bytes,
           const std::size_t total_bytes) {
            ensure_kokkos_runtime();
            if (precision != "float32" && precision != "float64")
                throw py::value_error(
                    "MH1 workspace precision must be float32 or float64; got '"
                    + precision + "'");
            Mh1PipelineWorkspaceHandle handle;
            handle.precision = precision;
            const auto declared = mh1_pipeline_topology_from_json(
                to_json(topology), "workspace");
            const auto declared_widths = walk_widths_from_python(widths);
            // The configured policy, tile mode, pinned row count, and device
            // window are all installed before the first sizing, so the initial
            // allocation already reflects them instead of the defaults
            // (construct-then-resize would move every grow-only buffer once).
            // An empty policy keeps the struct's own default: recompute-v1 on
            // host, full-retention-v1 on device. An empty tile mode keeps
            // untiled; a zero tile_rows selects from the device window.
            const auto configure = [&](auto& workspace) {
                if (!node_state_policy.empty())
                    set_mh1_pipeline_node_state_policy(
                        workspace, node_state_policy);
                if (!tile_mode.empty())
                    workspace.tile_mode =
                        mh1_pipeline_tile_mode_from_name(tile_mode);
                if (tile_rows != 0)
                    workspace.tile_rows = tile_rows;
                workspace.device_free_bytes = free_bytes;
                workspace.device_total_bytes = total_bytes;
            };
            if (precision == "float64") {
                handle.workspace64 = std::make_shared<
                    Mh1PipelineWorkspaceT<double>>();
                configure(*handle.workspace64);
                ensure_mh1_pipeline_workspace(*handle.workspace64,
                    declared, declared_widths, num_nodes, num_edges);
            } else {
                handle.workspace = std::make_shared<
                    Mh1PipelineWorkspaceT<float>>();
                configure(*handle.workspace);
                ensure_mh1_pipeline_workspace(*handle.workspace,
                    declared, declared_widths, num_nodes, num_edges);
            }
            return handle;
        },
        py::arg("topology"), py::arg("widths"), py::arg("num_nodes"),
        py::arg("num_edges"), py::arg("precision") = std::string("float32"),
        py::arg("node_state_policy") = std::string(""),
        py::arg("tile_mode") = std::string(""),
        py::arg("tile_rows") = std::size_t{0},
        py::arg("free_bytes") = std::size_t{0},
        py::arg("total_bytes") = std::size_t{0},
        "Size one MH1 walk workspace (the Kokkos-backed carrier, the stage "
        "scratch, and the packet parameter arenas) from the declared "
        "topology, stage widths, graph extents, and pipeline precision. "
        "`node_state_policy` is applied before the first sizing; an empty "
        "string keeps the memory-space default. `tile_mode` ('untiled' or "
        "'tiled'), an explicit non-zero `tile_rows` pin, and the device "
        "`free_bytes`/`total_bytes` window are applied before sizing too; "
        "zero `tile_rows` selects from the recorded window.");

    module.def("_mh1_pipeline_sequence", [](std::size_t layers) {
        return mh1_pipeline_sequence_manifest(layers).dump();
    }, py::arg("layers") = 2);
    module.def("_mh1_pipeline_stage_kind", [](const std::string& name) {
        Mh1StageKind kind{};
        if (!mh1_stage_kind_from_name(name, kind))
            throw py::value_error(
                "MH1 stage kind '" + name + "' is outside the closed "
                "vocabulary");
        return std::string(mh1_stage_kind_name(kind));
    }, py::arg("name"));
    module.def(
        "_mh1_pipeline_admit_bundle",
        [](const py::object& bundle, const py::object& packet_extents,
           const py::object& model_topology) {
            return admission_to_dict(admit_mh1_pipeline_bundle(
                to_json(bundle), to_json(packet_extents),
                to_json(model_topology)));
        },
        py::arg("bundle"), py::arg("packet_extents"),
        py::arg("model_topology"));
    module.def(
        "_mh1_pipeline_execute",
        [](const py::object& bundle, const py::object& packet_extents,
           const py::object& model_topology, const py::object& launch_stage,
           const py::object& dispatch_interlude, const py::object& payload) {
            const auto admission = admit_mh1_pipeline_bundle(
                to_json(bundle), to_json(packet_extents),
                to_json(model_topology));
            // The walk's payload: created from the admitted topology unless the
            // caller continues one from a previous walk. One Python wrapper is
            // created here and handed to every slot, so a test can rely on the
            // same object (and therefore the same buffers) per walk.
            ensure_kokkos_runtime();
            std::shared_ptr<Mh1PipelineSlotState> state;
            py::object payload_object;
            if (payload.is_none()) {
                state = std::make_shared<Mh1PipelineSlotState>(
                    make_mh1_pipeline_slot_state<float>(admission.topology));
                payload_object = py::cast(Mh1PipelinePayload{state});
            } else {
                // Continuing a caller's payload: the same Python object stays
                // the walk's carrier, so identity comparisons keep working.
                payload_object = payload;
                state = payload.cast<Mh1PipelinePayload>().state;
            }
            // The recording lists always accumulate: they are the executor's
            // dispatch accounting (order, launch count, interlude count), and
            // a caller that also passes real callables gets both.
            py::list launches;
            py::list interludes;
            Mh1PipelineExecutionBindings bindings;
            const py::object stage_launch = launch_stage.is_none()
                ? py::object() : py::reinterpret_borrow<py::object>(launch_stage);
            const py::object interlude_call = dispatch_interlude.is_none()
                ? py::object() : py::reinterpret_borrow<py::object>(dispatch_interlude);
            bindings.launch_stage = [&launches, stage_launch, payload_object](
                const std::size_t artifact_index, const Mh1StageSlot& slot,
                const Mh1PipelineStageRequest& request,
                Mh1PipelineSlotState&) {
                py::dict entry;
                entry["artifact_index"] = artifact_index;
                entry["stage"] = slot.name;
                entry["kind"] = mh1_stage_kind_name(slot.kind);
                entry["layer"] = slot.layer;
                entry["reverse"] = slot.reverse;
                entry["liveness"] = mh1_slot_liveness_name(slot.liveness);
                entry["proof_only"] = slot.proof_only;
                entry["artifact_id"] = request.artifact_id;
                launches.append(entry);
                // Qualification hook: run the compiled artifact. The executor
                // owns the sequence walk and accounting; the caller owns the
                // launch, exactly as the M3 loader owns the module.
                if (stage_launch)
                    stage_launch(artifact_index, entry, payload_object);
            };
            bindings.dispatch_interlude =
                [&interludes, interlude_call, payload_object](
                    const std::size_t slot_index, const Mh1StageSlot& slot,
                    Mh1PipelineSlotState&) {
                    py::dict entry;
                    entry["slot_index"] = slot_index;
                    entry["stage"] = slot.name;
                    entry["kind"] = mh1_stage_kind_name(slot.kind);
                    entry["layer"] = slot.layer;
                    entry["reverse"] = slot.reverse;
                    interludes.append(entry);
                    if (interlude_call)
                        interlude_call(slot_index, entry, payload_object);
                };
            py::dict result = execution_to_dict(
                execute_mh1_pipeline(admission, bindings, *state));
            result["launches"] = launches;
            result["interludes"] = interludes;
            result["payload"] = payload_object;
            return result;
        },
        py::arg("bundle"), py::arg("packet_extents"),
        py::arg("model_topology"), py::arg("launch_stage") = py::none(),
        py::arg("dispatch_interlude") = py::none(),
        py::arg("payload") = py::none());

    bind_cublas_phase(module);
}

} // namespace symmetrix::mh1_pipeline
