#include "foundation_pipeline_packet.hpp"

#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace symmetrix::foundation_pipeline {

namespace {

std::size_t checked_mul(const std::size_t left, const std::size_t right,
    const char* what)
{
    if (left != 0 && right > std::numeric_limits<std::size_t>::max()/left)
        throw std::length_error(std::string("Foundation packet ") + what
            + " extent overflow");
    return left*right;
}

std::size_t checked_add(const std::size_t left, const std::size_t right,
    const char* what)
{
    if (right > std::numeric_limits<std::size_t>::max()-left)
        throw std::length_error(std::string("Foundation packet ") + what
            + " extent overflow");
    return left+right;
}

} // namespace

const FoundationFieldSpec* foundation_field_spec(const std::string_view name)
{
    for (const auto& spec : foundation_field_specs)
        if (name == spec.name)
            return &spec;
    return nullptr;
}

std::size_t foundation_field_index(const std::string_view name)
{
    const auto* spec = foundation_field_spec(name);
    if (spec == nullptr)
        throw std::invalid_argument(
            std::string("Unknown foundation dynamic field '") + std::string(name)
            + "'.");
    return static_cast<std::size_t>(spec->field);
}

const char* foundation_stage_name(const std::size_t index)
{
    if (index >= std::size(foundation_stage_names))
        throw std::invalid_argument("Foundation stage index is out of range.");
    return foundation_stage_names[index].data();
}

std::size_t foundation_stage_index(const std::string_view name)
{
    for (std::size_t index=0; index<std::size(foundation_stage_names); ++index)
        if (name == foundation_stage_names[index])
            return index;
    throw std::invalid_argument(
        std::string("Foundation stage '") + std::string(name)
        + "' is not one of the nine pipeline stages.");
}

std::size_t foundation_field_type_size(const FoundationFieldType type)
{
    switch (type) {
    case FoundationFieldType::int32: return sizeof(std::int32_t);
    case FoundationFieldType::float32: return sizeof(float);
    case FoundationFieldType::float64: return sizeof(double);
    }
    throw std::invalid_argument("Foundation field type is invalid.");
}

const char* foundation_field_type_name(const FoundationFieldType type)
{
    switch (type) {
    case FoundationFieldType::int32: return "int32";
    case FoundationFieldType::float32: return "float32";
    case FoundationFieldType::float64: return "float64";
    }
    throw std::invalid_argument("Foundation field type is invalid.");
}

std::size_t foundation_field_logical_elements(
    const FoundationFieldSpec& spec,
    const std::size_t logical_nodes,
    const std::size_t active_compact_edges,
    const std::size_t types,
    const std::size_t active_types,
    const std::size_t phi_components_per_node,
    const std::size_t edge_components,
    const std::size_t node_components,
    const std::size_t channels,
    const std::size_t basis)
{
    switch (spec.extent) {
    case FoundationFieldExtent::nodes:
        return logical_nodes;
    case FoundationFieldExtent::nodes_plus_one:
        return checked_add(logical_nodes, 1, spec.name);
    case FoundationFieldExtent::species:
        return types;
    case FoundationFieldExtent::nodes_times_species_plus_one:
        return checked_mul(logical_nodes, checked_add(active_types, 1, spec.name),
            spec.name);
    case FoundationFieldExtent::edges:
        return active_compact_edges;
    case FoundationFieldExtent::edges_times_four:
        return checked_mul(active_compact_edges, 4, spec.name);
    case FoundationFieldExtent::edges_times_three:
        return checked_mul(active_compact_edges, 3, spec.name);
    case FoundationFieldExtent::nodes_times_phi0:
        return checked_mul(checked_mul(logical_nodes, edge_components, spec.name),
            checked_mul(active_types, basis, spec.name), spec.name);
    case FoundationFieldExtent::nodes_times_a0:
        return checked_mul(checked_mul(logical_nodes, edge_components, spec.name),
            channels, spec.name);
    case FoundationFieldExtent::nodes_times_m0:
        return checked_mul(checked_mul(logical_nodes, node_components, spec.name),
            channels, spec.name);
    case FoundationFieldExtent::nodes_times_phi1:
        return checked_mul(checked_mul(logical_nodes, phi_components_per_node,
            spec.name), channels, spec.name);
    case FoundationFieldExtent::nodes_times_m1:
        return checked_mul(logical_nodes, channels, spec.name);
    }
    throw std::invalid_argument("Foundation field extent is invalid.");
}

SymmetrixFoundationPipelineArgsV1 build_foundation_pipeline_packet(
    const FoundationPipelinePacketStorage& storage,
    const FoundationPipelineReadOnlyTables& read_only_tables)
{
    SymmetrixFoundationPipelineArgsV1 packet{};
    packet.struct_size = sizeof(packet);
    packet.abi_version = SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1;
    packet.scalar_size = storage.scalar_size;
    packet.nodes = storage.nodes;
    packet.edges = storage.candidate_edges;
    packet.types = storage.types;
    packet.active_types = storage.active_types;
    packet.basis_width = storage.basis_width;
    using F = FoundationDynamicField;
    const auto& data = storage.data;
    packet.row_to_node =
        static_cast<const std::int32_t*>(data[static_cast<std::size_t>(F::row_to_node)]);
    packet.node_to_row =
        static_cast<const std::int32_t*>(data[static_cast<std::size_t>(F::node_to_row)]);
    packet.node_types =
        static_cast<const std::int32_t*>(data[static_cast<std::size_t>(F::node_types)]);
    packet.type_to_active = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::type_to_active)]);
    packet.receiver_offsets = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::receiver_offsets)]);
    packet.neighbor_offsets = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::neighbor_offsets)]);
    packet.neigh_indices = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::neigh_indices)]);
    packet.source_rows = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::source_rows)]);
    packet.pair_types = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::pair_types)]);
    packet.original_edges = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::original_edges)]);
    packet.geometry =
        static_cast<const float*>(data[static_cast<std::size_t>(F::geometry)]);
    packet.r0_spline_intervals = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::r0_spline_intervals)]);
    packet.r0_spline_coordinates = static_cast<const float*>(
        data[static_cast<std::size_t>(F::r0_spline_coordinates)]);
    packet.r1_spline_intervals = static_cast<const std::int32_t*>(
        data[static_cast<std::size_t>(F::r1_spline_intervals)]);
    packet.r1_spline_coordinates = static_cast<const float*>(
        data[static_cast<std::size_t>(F::r1_spline_coordinates)]);
    packet.phi_offsets = read_only_tables.phi_offsets;
    packet.phi_paths = read_only_tables.phi_paths;
    packet.r1_term_offsets = read_only_tables.r1_term_offsets;
    packet.r1_term_lm1 = read_only_tables.r1_term_lm1;
    packet.r1_term_lm2 = read_only_tables.r1_term_lm2;
    packet.r1_term_path = read_only_tables.r1_term_path;
    packet.r1_term_coefficients = read_only_tables.r1_term_coefficients;
    packet.r0_basis_coefficients = read_only_tables.r0_basis_coefficients;
    packet.r1_coefficients = read_only_tables.r1_coefficients;
    packet.r0_intervals = storage.r0_intervals;
    packet.r1_intervals = storage.r1_intervals;
    packet.r0_h = storage.r0_h;
    packet.r0_min = storage.r0_min;
    packet.r1_h = storage.r1_h;
    packet.r1_min = storage.r1_min;
    packet.cutoff = storage.cutoff;
    packet.inverse_density0 = static_cast<const float*>(
        data[static_cast<std::size_t>(F::inverse_density0)]);
    packet.inverse_density1 = static_cast<const float*>(
        data[static_cast<std::size_t>(F::inverse_density1)]);
    packet.m0_weights = read_only_tables.m0_weights;
    packet.m1_weights = read_only_tables.m1_weights;
    packet.readout_m0 = read_only_tables.readout_m0;
    packet.readout_m1 = read_only_tables.readout_m1;
    packet.readout_hidden_m0 = read_only_tables.readout_hidden_m0;
    packet.readout_linear = read_only_tables.readout_linear;
    packet.readout_bias = read_only_tables.readout_bias;
    packet.readout_last = read_only_tables.readout_last;
    packet.atomic_energies = read_only_tables.atomic_energies;
    packet.readout_scale = storage.readout_scale;
    packet.phi0 = static_cast<float*>(data[static_cast<std::size_t>(F::phi0)]);
    packet.a0 = static_cast<float*>(data[static_cast<std::size_t>(F::a0)]);
    packet.m0 = static_cast<float*>(data[static_cast<std::size_t>(F::m0)]);
    packet.h1 = static_cast<float*>(data[static_cast<std::size_t>(F::h1)]);
    packet.phi1 = static_cast<float*>(data[static_cast<std::size_t>(F::phi1)]);
    packet.a1 = static_cast<float*>(data[static_cast<std::size_t>(F::a1)]);
    packet.m1 = static_cast<float*>(data[static_cast<std::size_t>(F::m1)]);
    packet.phi0_adj = static_cast<float*>(data[static_cast<std::size_t>(F::phi0_adj)]);
    packet.a0_adj = static_cast<float*>(data[static_cast<std::size_t>(F::a0_adj)]);
    packet.m0_adj = static_cast<float*>(data[static_cast<std::size_t>(F::m0_adj)]);
    packet.h1_adj = static_cast<float*>(data[static_cast<std::size_t>(F::h1_adj)]);
    packet.phi1_adj = static_cast<float*>(data[static_cast<std::size_t>(F::phi1_adj)]);
    packet.a1_adj = static_cast<float*>(data[static_cast<std::size_t>(F::a1_adj)]);
    packet.m1_adj = static_cast<float*>(data[static_cast<std::size_t>(F::m1_adj)]);
    packet.m0_scalar_adj =
        static_cast<float*>(data[static_cast<std::size_t>(F::m0_scalar_adj)]);
    packet.density_dot0 =
        static_cast<float*>(data[static_cast<std::size_t>(F::density_dot0)]);
    packet.density_dot1 =
        static_cast<float*>(data[static_cast<std::size_t>(F::density_dot1)]);
    packet.node_energies =
        static_cast<double*>(data[static_cast<std::size_t>(F::node_energies)]);
    packet.directed_forces =
        static_cast<float*>(data[static_cast<std::size_t>(F::directed_forces)]);
    packet.edge_weights = static_cast<const double*>(
        data[static_cast<std::size_t>(F::edge_weights)]);
    packet.node_weights = static_cast<const double*>(
        data[static_cast<std::size_t>(F::node_weights)]);
    // Tile window (the version-7 fields): resolve the declared window
    // against the graph extents (a negative count means "to the extent";
    // the defaults are the full window), validate it, and publish the
    // resolved values.
    if (storage.window_row_begin < 0 || storage.window_row_count < -1
        || storage.window_edge_begin < 0 || storage.window_edge_count < -1)
        throw std::invalid_argument(
            "Foundation packet tile window offsets and counts must be "
            "non-negative.");
    const std::int64_t row_begin = storage.window_row_begin;
    const std::int64_t row_count = storage.window_row_count < 0
        ? storage.nodes-row_begin : storage.window_row_count;
    if (row_count < 0 || storage.nodes-row_begin < row_count)
        throw std::invalid_argument("tile window rows exceed the graph");
    const std::int64_t edge_begin = storage.window_edge_begin;
    const std::int64_t edge_count = storage.window_edge_count < 0
        ? storage.active_compact_edges-edge_begin
        : storage.window_edge_count;
    if (edge_count < 0
        || storage.active_compact_edges-edge_begin < edge_count)
        throw std::invalid_argument("tile window edges exceed the graph");
    // A declared window (anything but the all-defaults full window) must
    // carry the host receiver-offset mirror and must declare exactly the
    // edges of its rows: the receiver of a compact edge is the row whose
    // receiver-offset segment contains it, and the flat-plane R0/R1
    // bodies walk each window row's full edge range and write the
    // edge-indexed directed_forces over it, while only the deterministic
    // EB reverse clamps to the edge window. A strict-subset edge window
    // would therefore be written outside its declaration and make the
    // flat-plane and EB bodies disagree about which edges participate; a
    // full-row window with an edge subset has the same defect and is
    // refused the same way.
    if (storage.window_row_begin != 0 || storage.window_row_count != -1
        || storage.window_edge_begin != 0 || storage.window_edge_count != -1) {
        // An empty window is not a walk: a declared window must cover at
        // least one row, or the device launch would size a zero-row grid
        // and the host path would silently compute nothing.
        if (row_count == 0)
            throw std::invalid_argument(
                "tile window rows must not be empty");
        if (storage.window_receiver_offsets_host == nullptr)
            throw std::invalid_argument(
                "a declared tile window requires the graph receiver offsets");
        const std::int64_t first_edge =
            storage.window_receiver_offsets_host[
                row_begin-storage.window_receiver_offsets_row_base];
        const std::int64_t last_edge =
            storage.window_receiver_offsets_host[
                row_begin+row_count
                -storage.window_receiver_offsets_row_base];
        if (edge_begin < first_edge || edge_begin+edge_count > last_edge)
            throw std::invalid_argument(
                "tile window edges reach outside their rows");
        if (edge_begin != first_edge || edge_begin+edge_count != last_edge)
            throw std::invalid_argument(
                "tile window edges must be exactly the edges of their rows");
    }
    packet.row_begin = row_begin;
    packet.row_count = row_count;
    packet.edge_begin = edge_begin;
    packet.edge_count = edge_count;
    // Slab origin (ABI 8): resolve the extent (a negative slab_rows means
    // "to the node count from the slab's first row") and validate that the
    // row slab covers the window and the edge slab's origin precedes the
    // edge window (the per-edge stream's extent is the graph's own).
    if (storage.slab_row_begin < 0 || storage.slab_rows < -1
        || storage.slab_edge_begin < 0)
        throw std::invalid_argument(
            "Foundation packet slab origin and extent must be "
            "non-negative.");
    const std::int64_t slab_rows = storage.slab_rows < 0
        ? storage.nodes-storage.slab_row_begin : storage.slab_rows;
    if (slab_rows < 0 || storage.slab_row_begin > row_begin
        || row_begin+row_count > storage.slab_row_begin+slab_rows)
        throw std::invalid_argument(
            "tile window rows exceed their slab");
    if (storage.slab_edge_begin > edge_begin)
        throw std::invalid_argument(
            "tile window edges precede their slab");
    packet.slab_row_begin = storage.slab_row_begin;
    packet.slab_rows = slab_rows;
    packet.slab_edge_begin = storage.slab_edge_begin;
    return packet;
}

nlohmann::json foundation_pipeline_packet_layout(const unsigned int scalar_size)
{
    using P = SymmetrixFoundationPipelineArgsV1;
    return {
        {"struct_size", sizeof(P)},
        {"abi_version", SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1},
        {"scalar_size", scalar_size},
        {"valid_scalar_size", scalar_size == sizeof(float)
            || scalar_size == sizeof(double)},
        {"scalar_size_offset", offsetof(P, scalar_size)},
        {"offsets", {
            {"row_to_node", offsetof(P, row_to_node)},
            {"geometry", offsetof(P, geometry)},
            {"r0_spline_coordinates", offsetof(P, r0_spline_coordinates)},
            {"r1_spline_coordinates", offsetof(P, r1_spline_coordinates)},
            {"r1_term_coefficients", offsetof(P, r1_term_coefficients)},
            {"r0_basis_coefficients", offsetof(P, r0_basis_coefficients)},
            {"r1_coefficients", offsetof(P, r1_coefficients)},
            {"inverse_density0", offsetof(P, inverse_density0)},
            {"inverse_density1", offsetof(P, inverse_density1)},
            {"m0_weights", offsetof(P, m0_weights)},
            {"m1_weights", offsetof(P, m1_weights)},
            {"readout_m0", offsetof(P, readout_m0)},
            {"readout_m1", offsetof(P, readout_m1)},
            {"readout_hidden_m0", offsetof(P, readout_hidden_m0)},
            {"readout_linear", offsetof(P, readout_linear)},
            {"atomic_energies", offsetof(P, atomic_energies)},
            {"phi0", offsetof(P, phi0)},
            {"a0", offsetof(P, a0)},
            {"m0", offsetof(P, m0)},
            {"h1", offsetof(P, h1)},
            {"phi1", offsetof(P, phi1)},
            {"a1", offsetof(P, a1)},
            {"m1", offsetof(P, m1)},
            {"m0_scalar_adj", offsetof(P, m0_scalar_adj)},
            {"node_energies", offsetof(P, node_energies)},
            {"directed_forces", offsetof(P, directed_forces)},
            {"edge_weights", offsetof(P, edge_weights)},
            {"node_weights", offsetof(P, node_weights)},
            {"row_begin", offsetof(P, row_begin)},
            {"row_count", offsetof(P, row_count)},
            {"edge_begin", offsetof(P, edge_begin)},
            {"edge_count", offsetof(P, edge_count)},
            {"slab_row_begin", offsetof(P, slab_row_begin)},
            {"slab_rows", offsetof(P, slab_rows)},
            {"slab_edge_begin", offsetof(P, slab_edge_begin)}}},
    };
}

std::string foundation_stage_abi_header(
    std::string header, const unsigned int scalar_size)
{
    if (scalar_size != sizeof(float) && scalar_size != sizeof(double))
        throw std::invalid_argument(
            "foundation stage scalar width must be 4 or 8 bytes; got "
            + std::to_string(scalar_size));
    const std::string spelling =
        scalar_size == sizeof(float) ? "float" : "double";
    std::size_t replaced = 0;
    for (const auto& [token, replacement] :
         std::array<std::pair<const char*, std::string>, 2>{
             {{"const void*", "const " + spelling + "*"},
              {"void*", spelling + "*"}}}) {
        std::size_t position = 0;
        while ((position = header.find(token, position)) != std::string::npos) {
            header.replace(position, std::strlen(token), replacement);
            position += replacement.size();
            ++replaced;
        }
    }
    if (replaced == 0)
        throw std::invalid_argument(
            "foundation stage ABI header declares no scalar `void*` slot to "
            "spell; a rendered body would read the wrong scalar width");
    return header;
}

} // namespace symmetrix::foundation_pipeline
