#include "mh1_pipeline_packet.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::mh1_pipeline {

namespace {

constexpr std::string_view reject_prefix = "mh1 pipeline packet";

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(message);
}

std::size_t checked_axis_value(const nlohmann::json& declared,
    const std::string& source, const std::string& key,
    const std::string& name)
{
    const auto value = declared.find(key);
    if (value == declared.end())
        reject(std::string(reject_prefix) + " topology '" + source
            + "' parameter '" + name + "' is missing");
    if (value->is_number_unsigned())
        return value->get<std::uint64_t>();
    if (value->is_number_integer()) {
        const auto signed_value = value->get<std::int64_t>();
        if (signed_value >= 0)
            return static_cast<std::size_t>(signed_value);
    }
    reject(std::string(reject_prefix) + " topology '" + source
        + "' parameter '" + name + "' must be a non-negative integer");
}

} // namespace

const Mh1PipelineFieldSpec* mh1_pipeline_field_spec(const std::string_view name)
{
    for (const auto& spec : mh1_pipeline_field_specs)
        if (name == spec.name)
            return &spec;
    return nullptr;
}

std::size_t mh1_pipeline_field_index(const std::string_view name)
{
    const auto* spec = mh1_pipeline_field_spec(name);
    if (spec == nullptr)
        reject(std::string(reject_prefix) + " field '" + std::string(name)
            + "' is not one of the dynamic arenas");
    return static_cast<std::size_t>(spec->field);
}

const char* mh1_pipeline_field_name(const std::size_t index)
{
    for (const auto& spec : mh1_pipeline_field_specs)
        if (index == static_cast<std::size_t>(spec.field))
            return spec.name;
    reject(std::string(reject_prefix) + " field index is out of range");
}

std::size_t mh1_pipeline_field_type_size(const Mh1PipelineFieldType type)
{
    switch (type) {
    case Mh1PipelineFieldType::float32: return sizeof(float);
    case Mh1PipelineFieldType::float64: return sizeof(double);
    }
    reject(std::string(reject_prefix) + " field type is invalid");
}

const char* mh1_pipeline_field_type_name(const Mh1PipelineFieldType type)
{
    switch (type) {
    case Mh1PipelineFieldType::float32: return "float32";
    case Mh1PipelineFieldType::float64: return "float64";
    }
    reject(std::string(reject_prefix) + " field type is invalid");
}

std::size_t mh1_pipeline_storage_scalar_size(
    const Mh1PipelinePacketStorage& storage)
{
    return mh1_pipeline_field_type_size(storage.field_type);
}

const char* mh1_pipeline_axis_name(const Mh1PipelineAxis axis)
{
    switch (axis) {
    case Mh1PipelineAxis::layers: return "layers";
    case Mh1PipelineAxis::types: return "types";
    case Mh1PipelineAxis::channels: return "channels";
    case Mh1PipelineAxis::l_max: return "l_max";
    case Mh1PipelineAxis::radial: return "radial";
    case Mh1PipelineAxis::edge_channels: return "edge_channels";
    case Mh1PipelineAxis::product_tree_species: return "product_tree_species";
    case Mh1PipelineAxis::product_correlation: return "product_correlation";
    case Mh1PipelineAxis::node_embedding: return "node_embedding";
    case Mh1PipelineAxis::linear_up: return "linear_up";
    case Mh1PipelineAxis::linear_res: return "linear_res";
    case Mh1PipelineAxis::skip: return "skip";
    case Mh1PipelineAxis::linear_1: return "linear_1";
    case Mh1PipelineAxis::linear_2: return "linear_2";
    case Mh1PipelineAxis::product_linear: return "product_linear";
    case Mh1PipelineAxis::folded_correlation_coefficients:
        return "folded_correlation_coefficients";
    case Mh1PipelineAxis::product_tree_weights:
        return "product_tree_weights";
    case Mh1PipelineAxis::normalization_alpha_beta:
        return "normalization_alpha_beta";
    case Mh1PipelineAxis::gate_scalars: return "gate_scalars";
    case Mh1PipelineAxis::gate_channels: return "gate_channels";
    case Mh1PipelineAxis::readout: return "readout";
    case Mh1PipelineAxis::conditioned_mlp: return "conditioned_mlp";
    case Mh1PipelineAxis::density_mlp: return "density_mlp";
    }
    reject(std::string(reject_prefix) + " axis is invalid");
}

bool mh1_pipeline_axis_is_scalar(const Mh1PipelineAxis axis)
{
    switch (axis) {
    case Mh1PipelineAxis::layers:
    case Mh1PipelineAxis::types:
    case Mh1PipelineAxis::l_max:
    case Mh1PipelineAxis::radial:
    case Mh1PipelineAxis::product_tree_species:
        return true;
    default:
        return false;
    }
}

const std::array<std::size_t, mh1_pipeline_layer_count>&
mh1_pipeline_layer_axis(const Mh1PipelineTopology& topology,
    const Mh1PipelineAxis axis)
{
    switch (axis) {
    case Mh1PipelineAxis::channels: return topology.channels;
    case Mh1PipelineAxis::edge_channels: return topology.edge_channels;
    case Mh1PipelineAxis::product_correlation:
        return topology.product_correlation;
    case Mh1PipelineAxis::node_embedding: return topology.node_embedding;
    case Mh1PipelineAxis::linear_up: return topology.linear_up;
    case Mh1PipelineAxis::linear_res: return topology.linear_res;
    case Mh1PipelineAxis::skip: return topology.skip;
    case Mh1PipelineAxis::linear_1: return topology.linear_1;
    case Mh1PipelineAxis::linear_2: return topology.linear_2;
    case Mh1PipelineAxis::product_linear: return topology.product_linear;
    case Mh1PipelineAxis::folded_correlation_coefficients:
        return topology.folded_correlation_coefficients;
    case Mh1PipelineAxis::product_tree_weights:
        return topology.product_tree_weights;
    case Mh1PipelineAxis::normalization_alpha_beta:
        return topology.normalization_alpha_beta;
    case Mh1PipelineAxis::gate_scalars: return topology.gate_scalars;
    case Mh1PipelineAxis::gate_channels: return topology.gate_channels;
    case Mh1PipelineAxis::readout: return topology.readout;
    case Mh1PipelineAxis::conditioned_mlp: return topology.conditioned_mlp;
    case Mh1PipelineAxis::density_mlp: return topology.density_mlp;
    default:
        reject(std::string(reject_prefix) + " axis '"
            + mh1_pipeline_axis_name(axis) + "' is not a per-layer arena");
    }
}

std::size_t mh1_pipeline_field_logical_elements(
    const Mh1PipelineFieldSpec& spec, const Mh1PipelineTopology& topology)
{
    if (spec.layer >= mh1_pipeline_layer_count)
        reject(std::string(reject_prefix) + " field '" + spec.name
            + "' addresses layer " + std::to_string(spec.layer)
            + " outside the declared layer count");
    return mh1_pipeline_layer_axis(topology, spec.axis)[spec.layer];
}

void validate_mh1_pipeline_storage(const Mh1PipelinePacketStorage& storage)
{
    for (const auto& spec : mh1_pipeline_field_specs) {
        const auto index = static_cast<std::size_t>(spec.field);
        const std::size_t logical =
            mh1_pipeline_field_logical_elements(spec, storage.topology);
        if (storage.allocation_elements[index] != logical)
            reject(std::string(reject_prefix) + " storage field '" + spec.name
                + "' extent mismatch: "
                + std::to_string(storage.allocation_elements[index]) + " != "
                + std::to_string(logical) + " (allocation vs topology)");
        if (logical > 0 && storage.data[index] == nullptr)
            reject(std::string(reject_prefix) + " storage field '" + spec.name
                + "' has " + std::to_string(logical)
                + " elements but a null pointer");
    }
}

SymmetrixMh1PipelineArgsV1 build_mh1_pipeline_packet(
    const Mh1PipelinePacketStorage& storage,
    const Mh1PipelineReadOnlyTables& read_only_tables)
{
    validate_mh1_pipeline_storage(storage);
    // Read-only evaluator tables follow the arena policy: a table an MH1
    // stage dereferences unconditionally must be backed by a pointer, and
    // admission names the parameter rather than letting a stage fault.
    if (read_only_tables.radial_basis == nullptr)
        reject(std::string(reject_prefix)
            + " read-only table 'radial_basis' is null");
    if (read_only_tables.atomic_energies == nullptr)
        reject(std::string(reject_prefix)
            + " read-only table 'atomic_energies' is null");
    SymmetrixMh1PipelineArgsV1 packet{};
    packet.struct_size = sizeof(packet);
    packet.abi_version = mh1_pipeline_abi_version_v1;
    packet.layers = static_cast<std::int32_t>(storage.topology.layers);
    packet.types = static_cast<std::int32_t>(storage.topology.types);
    packet.channels = static_cast<std::int32_t>(
        *std::max_element(storage.topology.channels.begin(),
            storage.topology.channels.end()));
    packet.l_max = static_cast<std::int32_t>(storage.topology.l_max);
    packet.radial = static_cast<std::int32_t>(storage.topology.radial);
    packet.edge_channels = static_cast<std::int32_t>(
        *std::max_element(storage.topology.edge_channels.begin(),
            storage.topology.edge_channels.end()));
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer)
        packet.product_correlation[layer] = static_cast<std::int32_t>(
            storage.topology.product_correlation[layer]);
    using F = Mh1PipelineDynamicField;
    const auto& data = storage.data;
    // The arena pointers are handed through unchanged. The ABI header keeps
    // its FP32 `const float*` spelling (the exact bytes every FP32 generated
    // stage pins); an FP64 stage source includes the widened header, where
    // the same slots are `const void*`, so this core mapping may hold a
    // double arena behind the FP32-typed field without a value conversion.
    const auto arena = [&data](const Mh1PipelineDynamicField field) {
        return data[static_cast<std::size_t>(field)];
    };
    packet.node_embedding = static_cast<const float*>(
        arena(F::layer_0_node_embedding));
    const auto fill = [&](const Mh1PipelineDynamicField fields[mh1_pipeline_layer_count],
                          const float* slots[mh1_pipeline_layer_count]) {
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer)
            slots[layer] = static_cast<const float*>(arena(fields[layer]));
    };
    {
        const Mh1PipelineDynamicField up[mh1_pipeline_layer_count] = {
            F::layer_0_linear_up, F::layer_1_linear_up};
        const Mh1PipelineDynamicField res[mh1_pipeline_layer_count] = {
            F::layer_0_linear_res, F::layer_1_linear_res};
        const Mh1PipelineDynamicField skip[mh1_pipeline_layer_count] = {
            F::layer_0_skip, F::layer_1_skip};
        const Mh1PipelineDynamicField one[mh1_pipeline_layer_count] = {
            F::layer_0_linear_1, F::layer_1_linear_1};
        const Mh1PipelineDynamicField two[mh1_pipeline_layer_count] = {
            F::layer_0_linear_2, F::layer_1_linear_2};
        const Mh1PipelineDynamicField product[mh1_pipeline_layer_count] = {
            F::layer_0_product_linear, F::layer_1_product_linear};
        const Mh1PipelineDynamicField coefficients[mh1_pipeline_layer_count] = {
            F::layer_0_folded_correlation_coefficients,
            F::layer_1_folded_correlation_coefficients};
        const Mh1PipelineDynamicField tree_weights[mh1_pipeline_layer_count] = {
            F::layer_0_product_tree_weights,
            F::layer_1_product_tree_weights};
        const Mh1PipelineDynamicField normalization[mh1_pipeline_layer_count] =
            {
                F::layer_0_normalization_alpha_beta,
                F::layer_1_normalization_alpha_beta};
        const Mh1PipelineDynamicField gate_scalars[mh1_pipeline_layer_count] =
            {
                F::layer_0_gate_scalars, F::layer_1_gate_scalars};
        const Mh1PipelineDynamicField gate_channels[mh1_pipeline_layer_count] =
            {
                F::layer_0_gate_channels, F::layer_1_gate_channels};
        const Mh1PipelineDynamicField readout[mh1_pipeline_layer_count] = {
            F::layer_0_readout, F::layer_1_readout};
        const Mh1PipelineDynamicField conditioned[mh1_pipeline_layer_count] =
            {
                F::layer_0_conditioned_mlp, F::layer_1_conditioned_mlp};
        const Mh1PipelineDynamicField density[mh1_pipeline_layer_count] = {
            F::layer_0_density_mlp, F::layer_1_density_mlp};
        fill(up, packet.linear_up);
        fill(res, packet.linear_res);
        fill(skip, packet.skip);
        fill(one, packet.linear_1);
        fill(two, packet.linear_2);
        fill(product, packet.product_linear);
        fill(coefficients, packet.folded_correlation_coefficients);
        fill(tree_weights, packet.product_tree_weights);
        fill(normalization, packet.normalization_alpha_beta);
        fill(gate_scalars, packet.gate_scalars);
        fill(gate_channels, packet.gate_channels);
        fill(readout, packet.readout);
        fill(conditioned, packet.conditioned_mlp);
        fill(density, packet.density_mlp);
    }
    packet.radial_basis = read_only_tables.radial_basis;
    packet.atomic_energies = read_only_tables.atomic_energies;
    packet.cutoff = read_only_tables.cutoff;
    packet.scale = read_only_tables.scale;
    packet.shift = read_only_tables.shift;
    return packet;
}

Mh1PipelineTopology mh1_pipeline_topology_from_json(
    const nlohmann::json& declared, const std::string& source)
{
    if (!declared.is_object())
        reject(std::string(reject_prefix) + " topology '" + source
            + "' must be an object");
    const auto identity = declared.find("identity");
    if (identity == declared.end() || !identity->is_string())
        reject(std::string(reject_prefix) + " topology '" + source
            + "' is missing the identity literal");
    if (identity->get_ref<const std::string&>() != mh1_pipeline_identity_v1)
        reject(std::string(reject_prefix) + " topology '" + source
            + "' identity: '" + identity->get_ref<const std::string&>()
            + "' != '" + std::string(mh1_pipeline_identity_v1) + "'");

    Mh1PipelineTopology topology;
    topology.layers = checked_axis_value(declared, source, "layers", "layers");
    topology.types = checked_axis_value(declared, source, "types", "types");
    const std::size_t declared_channels =
        checked_axis_value(declared, source, "channels", "channels");
    topology.l_max = checked_axis_value(declared, source, "l_max", "l_max");
    topology.radial = checked_axis_value(declared, source, "radial", "radial");
    const std::size_t declared_edge_channels =
        checked_axis_value(declared, source, "edge_channels", "edge_channels");
    topology.product_tree_species = checked_axis_value(
        declared, source, "product_tree_species", "product_tree_species");
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const std::string layer_key = "layer_" + std::to_string(layer);
        const auto layer_object = declared.find(layer_key);
        if (layer_object == declared.end() || !layer_object->is_object())
            reject(std::string(reject_prefix) + " topology '" + source
                + "' layer '" + layer_key + "' is missing");
        const auto assign = [&](const Mh1PipelineAxis axis,
                                const std::size_t value) {
            const_cast<std::array<std::size_t, mh1_pipeline_layer_count>&>(
                mh1_pipeline_layer_axis(topology, axis))[layer] = value;
        };
        const Mh1PipelineAxis layer_axes[] = {
            Mh1PipelineAxis::channels, Mh1PipelineAxis::edge_channels,
            Mh1PipelineAxis::product_correlation,
            Mh1PipelineAxis::node_embedding, Mh1PipelineAxis::linear_up,
            Mh1PipelineAxis::linear_res, Mh1PipelineAxis::skip,
            Mh1PipelineAxis::linear_1, Mh1PipelineAxis::linear_2,
            Mh1PipelineAxis::product_linear,
            Mh1PipelineAxis::folded_correlation_coefficients,
            Mh1PipelineAxis::product_tree_weights,
            Mh1PipelineAxis::normalization_alpha_beta,
            Mh1PipelineAxis::gate_scalars, Mh1PipelineAxis::gate_channels,
            Mh1PipelineAxis::readout, Mh1PipelineAxis::conditioned_mlp,
            Mh1PipelineAxis::density_mlp};
        for (const auto axis : layer_axes)
            assign(axis,
                checked_axis_value(*layer_object, source,
                    mh1_pipeline_axis_name(axis),
                    layer_key + "." + mh1_pipeline_axis_name(axis)));
    }
    // The top-level widths are declared maxima, never a layer value that
    // happens to be first: each must equal the per-layer array's maximum, or
    // a packet could size a stage against a width no layer declares.
    const auto require_maximum = [&](const Mh1PipelineAxis axis,
                                     const std::size_t declared_value) {
        const auto& values = mh1_pipeline_layer_axis(topology, axis);
        const std::size_t maximum =
            *std::max_element(values.begin(), values.end());
        if (declared_value != maximum)
            reject(std::string(reject_prefix) + " topology '" + source + "': "
                + mh1_pipeline_axis_name(axis) + ": "
                + std::to_string(declared_value) + " != "
                + std::to_string(maximum) + " (declared maximum)");
    };
    require_maximum(Mh1PipelineAxis::channels, declared_channels);
    require_maximum(Mh1PipelineAxis::edge_channels, declared_edge_channels);
    return topology;
}

Mh1PipelineTopology admit_mh1_pipeline_packet(
    const nlohmann::json& packet_extents, const nlohmann::json& bundle_topology,
    const nlohmann::json& model_topology)
{
    const Mh1PipelineTopology packet =
        mh1_pipeline_topology_from_json(packet_extents, "packet");
    const Mh1PipelineTopology bundle =
        mh1_pipeline_topology_from_json(bundle_topology, "bundle");
    const Mh1PipelineTopology model =
        mh1_pipeline_topology_from_json(model_topology, "model");

    const auto compare = [&](const Mh1PipelineAxis axis,
                             const std::size_t layer, const std::size_t left,
                             const std::size_t right, const char* left_name,
                             const char* right_name) {
        if (left == right)
            return;
        std::string name = mh1_pipeline_axis_name(axis);
        if (layer != static_cast<std::size_t>(-1))
            name = "layer_" + std::to_string(layer) + "." + name;
        reject(std::string(reject_prefix)
            + " admission failed: " + name + ": " + std::to_string(left)
            + " != " + std::to_string(right) + " (" + left_name + " != "
            + right_name + ")");
    };
    const auto compare_topology = [&](const Mh1PipelineTopology& other,
                                      const char* other_name) {
        compare(Mh1PipelineAxis::layers, static_cast<std::size_t>(-1),
            packet.layers, other.layers, "packet", other_name);
        compare(Mh1PipelineAxis::types, static_cast<std::size_t>(-1),
            packet.types, other.types, "packet", other_name);
        compare(Mh1PipelineAxis::l_max, static_cast<std::size_t>(-1),
            packet.l_max, other.l_max, "packet", other_name);
        compare(Mh1PipelineAxis::radial, static_cast<std::size_t>(-1),
            packet.radial, other.radial, "packet", other_name);
        compare(Mh1PipelineAxis::product_tree_species,
            static_cast<std::size_t>(-1), packet.product_tree_species,
            other.product_tree_species, "packet", other_name);
        const Mh1PipelineAxis axis_order[] = {
            Mh1PipelineAxis::channels, Mh1PipelineAxis::edge_channels,
            Mh1PipelineAxis::product_correlation,
            Mh1PipelineAxis::node_embedding, Mh1PipelineAxis::linear_up,
            Mh1PipelineAxis::linear_res, Mh1PipelineAxis::skip,
            Mh1PipelineAxis::linear_1, Mh1PipelineAxis::linear_2,
            Mh1PipelineAxis::product_linear,
            Mh1PipelineAxis::folded_correlation_coefficients,
            Mh1PipelineAxis::product_tree_weights,
            Mh1PipelineAxis::normalization_alpha_beta,
            Mh1PipelineAxis::gate_scalars, Mh1PipelineAxis::gate_channels,
            Mh1PipelineAxis::readout, Mh1PipelineAxis::conditioned_mlp,
            Mh1PipelineAxis::density_mlp};
        for (const auto axis : axis_order) {
            const auto& packet_axis = mh1_pipeline_layer_axis(packet, axis);
            const auto& other_axis = mh1_pipeline_layer_axis(other, axis);
            for (std::size_t layer = 0; layer < mh1_pipeline_layer_count;
                 ++layer)
                compare(axis, layer, packet_axis[layer], other_axis[layer],
                    "packet", other_name);
        }
    };
    compare_topology(bundle, "bundle");
    compare_topology(model, "model");

    // Structural invariants of the v4 node contract: exactly two layers,
    // positive model axes, the layer-0-only embedding arena, and the
    // two-scalar normalization pair (alpha, then the derived beta/alpha).
    const auto require = [](const std::string& name, const std::size_t value,
                            const std::size_t expected) {
        if (value != expected)
            reject(std::string(reject_prefix) + " admission failed: " + name
                + ": " + std::to_string(value) + " != "
                + std::to_string(expected) + " (contract invariant)");
    };
    require("layers", packet.layers, mh1_pipeline_layer_count);
    const auto require_positive = [](const std::string& name,
                                     const std::size_t value) {
        if (value == 0)
            reject(std::string(reject_prefix) + " admission failed: " + name
                + ": 0 is not a positive extent");
    };
    require_positive("types", packet.types);
    require_positive("radial", packet.radial);
    require_positive("layer_0.node_embedding", packet.node_embedding[0]);
    require("layer_1.node_embedding", packet.node_embedding[1], 0);
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        require_positive("layer_" + std::to_string(layer) + ".channels",
            packet.channels[layer]);
        require_positive("layer_" + std::to_string(layer) + ".edge_channels",
            packet.edge_channels[layer]);
        require("layer_" + std::to_string(layer) + ".normalization_alpha_beta",
            packet.normalization_alpha_beta[layer], 2);
        require_positive(
            "layer_" + std::to_string(layer) + ".product_correlation",
            packet.product_correlation[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".linear_up",
            packet.linear_up[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".linear_res",
            packet.linear_res[layer]);
        require_positive("layer_" + std::to_string(layer) + ".skip",
            packet.skip[layer]);
        require_positive("layer_" + std::to_string(layer) + ".linear_1",
            packet.linear_1[layer]);
        require_positive("layer_" + std::to_string(layer) + ".linear_2",
            packet.linear_2[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".product_linear",
            packet.product_linear[layer]);
        require_positive(
            "layer_" + std::to_string(layer)
                + ".folded_correlation_coefficients",
            packet.folded_correlation_coefficients[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".product_tree_weights",
            packet.product_tree_weights[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".gate_scalars",
            packet.gate_scalars[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".gate_channels",
            packet.gate_channels[layer]);
        require_positive("layer_" + std::to_string(layer) + ".readout",
            packet.readout[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".conditioned_mlp",
            packet.conditioned_mlp[layer]);
        require_positive(
            "layer_" + std::to_string(layer) + ".density_mlp",
            packet.density_mlp[layer]);
    }
    return packet;
}

} // namespace symmetrix::mh1_pipeline
