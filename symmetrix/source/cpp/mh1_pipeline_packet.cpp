// Python bindings for the MH1 pipeline packet (M2 Task 1): the identity
// cross-check surface, the three-party admission entry, and the
// field-extent table used to size packet arenas from Python. Host-side
// only: no Kokkos headers, links wherever the packet TU links.

#include "mh1_pipeline_packet.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace symmetrix::mh1_pipeline {

namespace {

// Strict converter for declared-topology JSON: mappings with string keys,
// integers (booleans excluded), and strings are accepted; anything else is
// a TypeError, matching the projection dicts the Python side produces.
nlohmann::json topology_to_json(const py::handle& object)
{
    if (py::isinstance<py::bool_>(object))
        throw py::type_error(
            "declared topology values must be integers or strings, not bool");
    if (py::isinstance<py::int_>(object)) {
        int overflow = 0;
        const long long value =
            PyLong_AsLongLongAndOverflow(object.ptr(), &overflow);
        if (overflow != 0 || PyErr_Occurred()) {
            PyErr_Clear();
            throw py::value_error(
                "declared topology integers must fit the 64-bit range");
        }
        // Negative values flow through as signed JSON so native admission
        // rejects them with the parameter named.
        if (value >= 0)
            return nlohmann::json(static_cast<unsigned long long>(value));
        return nlohmann::json(value);
    }
    if (py::isinstance<py::str>(object))
        return nlohmann::json(object.cast<std::string>());
    if (py::isinstance<py::dict>(object)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : object.cast<py::dict>()) {
            if (!py::isinstance<py::str>(item.first))
                throw py::type_error("declared topology keys must be strings");
            result[item.first.cast<std::string>()] =
                topology_to_json(item.second);
        }
        return result;
    }
    throw py::type_error(
        std::string("declared topology values must be integers, strings, or "
                    "mappings, not ")
        + std::string(py::str(py::type::of(object).attr("__name__"))));
}

py::dict topology_to_dict(const Mh1PipelineTopology& topology)
{
    py::dict result;
    const auto maximum =
        [](const auto& values) {
            return *std::max_element(values.begin(), values.end());
        };
    result["layers"] = py::int_(topology.layers);
    result["types"] = py::int_(topology.types);
    // The admitted dict carries the declared maxima at the top level and the
    // per-layer values under each layer, mirroring the packet schema.
    result["channels"] = py::int_(maximum(topology.channels));
    result["l_max"] = py::int_(topology.l_max);
    result["radial"] = py::int_(topology.radial);
    result["edge_channels"] = py::int_(maximum(topology.edge_channels));
    const auto layer = [&](const std::size_t index) {
        py::dict layer_result;
        layer_result["channels"] = py::int_(topology.channels[index]);
        layer_result["edge_channels"] = py::int_(topology.edge_channels[index]);
        layer_result["product_correlation"] =
            py::int_(topology.product_correlation[index]);
        layer_result["node_embedding"] = py::int_(topology.node_embedding[index]);
        layer_result["linear_up"] = py::int_(topology.linear_up[index]);
        layer_result["linear_res"] = py::int_(topology.linear_res[index]);
        layer_result["skip"] = py::int_(topology.skip[index]);
        layer_result["linear_1"] = py::int_(topology.linear_1[index]);
        layer_result["linear_2"] = py::int_(topology.linear_2[index]);
        layer_result["product_linear"] =
            py::int_(topology.product_linear[index]);
        layer_result["folded_correlation_coefficients"] = py::int_(
            topology.folded_correlation_coefficients[index]);
        layer_result["normalization_alpha_beta"] =
            py::int_(topology.normalization_alpha_beta[index]);
        layer_result["gate_scalars"] = py::int_(topology.gate_scalars[index]);
        layer_result["gate_channels"] = py::int_(topology.gate_channels[index]);
        layer_result["readout"] = py::int_(topology.readout[index]);
        layer_result["conditioned_mlp"] =
            py::int_(topology.conditioned_mlp[index]);
        layer_result["density_mlp"] = py::int_(topology.density_mlp[index]);
        return layer_result;
    };
    for (std::size_t index = 0; index < topology.layers; ++index)
        result[py::str("layer_" + std::to_string(index))] = layer(index);
    return result;
}

// Declared allocation count for one field. Negatives are a caller error, not
// a wrapped-unsigned arena size: reject them with the field named and both
// values readable, before the native extent comparison sees a huge number.
std::size_t allocation_count(const nlohmann::json& entry,
    const std::string& name)
{
    if (entry.is_number_unsigned())
        return entry.get<std::uint64_t>();
    if (entry.is_number_integer()) {
        const auto value = entry.get<std::int64_t>();
        if (value >= 0)
            return static_cast<std::size_t>(value);
        throw py::value_error(
            "allocation count for field '" + name + "' is " +
            std::to_string(value) + "; counts must be non-negative integers");
    }
    throw py::value_error(
        "allocation count for field '" + name + "' must be an integer");
}

} // namespace

void bind_mh1_pipeline_packet(py::module_& module)
{
    module.def("_mh1_pipeline_information", [](std::size_t layers) {
        py::dict result;
        result["identity"] = std::string(mh1_pipeline_identity_for(layers));
        result["abi_version"] = layers == mh1_pipeline_layer_count
            ? mh1_pipeline_abi_version_v1 : SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V2;
        result["layer_count"] = layers;
        py::list fields;
        for (const auto& spec : mh1_pipeline_fields(layers)) {
            py::dict field;
            field["name"] = std::string(spec.name);
            field["type"] = std::string(mh1_pipeline_field_type_name(spec.type));
            field["axis"] =
                std::string(mh1_pipeline_axis_name(spec.axis));
            field["layer"] = spec.layer;
            fields.append(field);
        }
        result["fields"] = fields;
        result["field_count"] =
            fields.size();
        return result;
    }, py::arg("layers") = mh1_pipeline_layer_count);
    module.def(
        "_mh1_pipeline_admit",
        [](const py::object& packet_extents, const py::object& bundle_topology,
           const py::object& model_topology) {
            return topology_to_dict(admit_mh1_pipeline_packet(
                topology_to_json(packet_extents),
                topology_to_json(bundle_topology),
                topology_to_json(model_topology)));
        },
        py::arg("packet_extents"), py::arg("bundle_topology"),
        py::arg("model_topology"));
    module.def(
        "_mh1_pipeline_field_elements",
        [](const py::object& declared) {
            const Mh1PipelineTopology topology =
                mh1_pipeline_topology_from_json(
                    topology_to_json(declared), "declared");
            py::dict result;
            for (const auto& spec : mh1_pipeline_fields(topology.layers))
                result[py::str(spec.name)] = py::int_(
                    mh1_pipeline_field_logical_elements(spec, topology));
            return result;
        },
        py::arg("declared"));
    module.def(
        "_mh1_pipeline_validate_storage",
        [](const py::object& declared, const py::object& allocation_elements) {
            const Mh1PipelineTopology topology =
                mh1_pipeline_topology_from_json(
                    topology_to_json(declared), "declared");
            const nlohmann::json elements =
                topology_to_json(allocation_elements);
            Mh1PipelinePacketStorage storage;
            storage.topology = topology;
            static float backing = 0.0F;
            for (const auto& spec : mh1_pipeline_fields(topology.layers)) {
                const auto index = static_cast<std::size_t>(spec.field);
                const auto entry = elements.find(spec.name);
                storage.allocation_elements[index] =
                    entry == elements.end()
                        ? 0
                        : allocation_count(*entry, spec.name);
                storage.data[index] =
                    storage.allocation_elements[index] > 0 ? &backing
                                                          : nullptr;
            }
            validate_mh1_pipeline_storage(storage);
        },
        py::arg("declared"), py::arg("allocation_elements"));
    // Qualification surface for the single production/replay packet mapping:
    // every dynamic field is backed by its own sentinel address so a test can
    // assert the 27-slot pointer mapping (field name -> packet member) and the
    // scalar/read-only assignments without a real model.
    module.def(
        "_mh1_pipeline_build_packet",
        [](const py::object& declared, const bool back_radial_basis,
           const bool back_atomic_energies) {
            const Mh1PipelineTopology topology =
                mh1_pipeline_topology_from_json(
                    topology_to_json(declared), "declared");
            constexpr std::size_t count =
                static_cast<std::size_t>(Mh1PipelineDynamicField::count);
            // One sentinel per field, spaced so no two slots can alias.
            static std::array<float, count*16> sentinels{};
            static std::array<double, 4> tables{};
            Mh1PipelinePacketStorage storage;
            storage.topology = topology;
            py::dict arena_addresses;
            for (const auto& spec : mh1_pipeline_fields(topology.layers)) {
                const auto index = static_cast<std::size_t>(spec.field);
                storage.allocation_elements[index] =
                    mh1_pipeline_field_logical_elements(spec, topology);
                storage.data[index] = sentinels.data()+index*16;
                arena_addresses[py::str(spec.name)] = py::int_(
                    reinterpret_cast<std::uintptr_t>(sentinels.data()+index*16));
            }
            Mh1PipelineReadOnlyTables read_only;
            // The two flags exist so the descriptive null-table rejection is
            // provable from Python; production always backs both tables.
            read_only.radial_basis =
                back_radial_basis ? tables.data() : nullptr;
            read_only.atomic_energies =
                back_atomic_energies ? tables.data()+1 : nullptr;
            read_only.cutoff = 4.5;
            read_only.scale = 1.25;
            read_only.shift = -0.5;
            const auto carrier =
                build_mh1_pipeline_packet(storage, read_only);
            return std::visit([&](const auto& packet) {
                const auto address = [](const void* pointer) {
                    return py::int_(
                        reinterpret_cast<std::uintptr_t>(pointer));
                };
                py::dict slots;
                slots["node_embedding"] = address(packet.node_embedding);
                const auto fill_slots = [&](const char* name,
                                            const float* const pointers[]) {
                    py::list entries;
                    for (std::size_t layer = 0; layer < topology.layers;
                         ++layer)
                        entries.append(address(pointers[layer]));
                    slots[name] = entries;
                };
                fill_slots("linear_up", packet.linear_up);
                fill_slots("linear_res", packet.linear_res);
                fill_slots("skip", packet.skip);
                fill_slots("linear_1", packet.linear_1);
                fill_slots("linear_2", packet.linear_2);
                fill_slots("product_linear", packet.product_linear);
                fill_slots("folded_correlation_coefficients",
                    packet.folded_correlation_coefficients);
                fill_slots("product_tree_weights", packet.product_tree_weights);
                fill_slots("normalization_alpha_beta",
                    packet.normalization_alpha_beta);
                fill_slots("gate_scalars", packet.gate_scalars);
                fill_slots("gate_channels", packet.gate_channels);
                fill_slots("readout", packet.readout);
                fill_slots("conditioned_mlp", packet.conditioned_mlp);
                fill_slots("density_mlp", packet.density_mlp);
                py::dict result;
                result["arena_addresses"] = arena_addresses;
                result["slots"] = slots;
                result["radial_basis"] = address(packet.radial_basis);
                result["atomic_energies"] = address(packet.atomic_energies);
                result["cutoff"] = packet.cutoff;
                result["scale"] = packet.scale;
                result["shift"] = packet.shift;
                result["struct_size"] = packet.struct_size;
                result["abi_version"] = packet.abi_version;
                py::dict extents;
                extents["layers"] = packet.layers;
                extents["types"] = packet.types;
                extents["channels"] = packet.channels;
                extents["l_max"] = packet.l_max;
                extents["radial"] = packet.radial;
                extents["edge_channels"] = packet.edge_channels;
                py::list product_correlation;
                for (std::size_t index = 0; index < topology.layers; ++index)
                    product_correlation.append(py::int_(packet.product_correlation[index]));
                extents["product_correlation"] = product_correlation;
                result["extents"] = extents;
                return result;
            }, carrier);
        },
        py::arg("declared"), py::arg("back_radial_basis") = true,
        py::arg("back_atomic_energies") = true);
}

} // namespace symmetrix::mh1_pipeline
