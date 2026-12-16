#pragma once

#include "foundation_pipeline_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::foundation_pipeline {

// Dynamic packet fields owned or referenced by FoundationPipelinePacketStorage.
// This covers the graph/runtime-owned views (row maps, prepared node types,
// the active-species map, compact CSR/geometry, inverse densities, every
// work/adjoint/result view) and logical/capacity extents. Fixed evaluator
// tables (radial coefficients, M weights, readout tables, atomic energies,
// and the Phi/R1 term topology) are referenced separately by
// FoundationPipelineReadOnlyTables.
enum class FoundationDynamicField : std::size_t {
    row_to_node = 0,
    node_to_row,
    node_types,
    type_to_active,
    receiver_offsets,
    neighbor_offsets,
    neigh_indices,
    source_rows,
    pair_types,
    original_edges,
    geometry,
    r0_spline_intervals,
    r0_spline_coordinates,
    r1_spline_intervals,
    r1_spline_coordinates,
    directed_forces,
    phi0,
    a0,
    m0,
    h1,
    phi1,
    a1,
    m1,
    phi0_adj,
    a0_adj,
    m0_adj,
    h1_adj,
    phi1_adj,
    a1_adj,
    m1_adj,
    m0_scalar_adj,
    density_dot0,
    density_dot1,
    inverse_density0,
    inverse_density1,
    node_energies,
    edge_weights,
    node_weights,
    count
};

enum class FoundationFieldType { int32, float32, float64 };

enum class FoundationFieldExtent {
    nodes,
    nodes_plus_one,
    species,
    nodes_times_species_plus_one,
    edges,
    edges_times_four,
    edges_times_three,
    nodes_times_phi0,
    nodes_times_a0,
    nodes_times_m0,
    nodes_times_phi1,
    nodes_times_m1
};

struct FoundationFieldSpec {
    FoundationDynamicField field;
    const char* name;
    FoundationFieldType type;
    FoundationFieldExtent extent;
};

inline constexpr std::array<FoundationFieldSpec, 38> foundation_field_specs = {{
    {FoundationDynamicField::row_to_node, "row_to_node", FoundationFieldType::int32,
     FoundationFieldExtent::nodes},
    {FoundationDynamicField::node_to_row, "node_to_row", FoundationFieldType::int32,
     FoundationFieldExtent::nodes},
    {FoundationDynamicField::node_types, "node_types", FoundationFieldType::int32,
     FoundationFieldExtent::nodes},
    {FoundationDynamicField::type_to_active, "type_to_active",
     FoundationFieldType::int32, FoundationFieldExtent::species},
    {FoundationDynamicField::receiver_offsets, "receiver_offsets",
     FoundationFieldType::int32, FoundationFieldExtent::nodes_plus_one},
    {FoundationDynamicField::neighbor_offsets, "neighbor_offsets",
     FoundationFieldType::int32, FoundationFieldExtent::nodes_times_species_plus_one},
    {FoundationDynamicField::neigh_indices, "neigh_indices",
     FoundationFieldType::int32, FoundationFieldExtent::edges},
    {FoundationDynamicField::source_rows, "source_rows", FoundationFieldType::int32,
     FoundationFieldExtent::edges},
    {FoundationDynamicField::pair_types, "pair_types", FoundationFieldType::int32,
     FoundationFieldExtent::edges},
    {FoundationDynamicField::original_edges, "original_edges",
     FoundationFieldType::int32, FoundationFieldExtent::edges},
    {FoundationDynamicField::geometry, "geometry", FoundationFieldType::float32,
     FoundationFieldExtent::edges_times_four},
    {FoundationDynamicField::r0_spline_intervals, "r0_spline_intervals",
     FoundationFieldType::int32, FoundationFieldExtent::edges},
    {FoundationDynamicField::r0_spline_coordinates, "r0_spline_coordinates",
     FoundationFieldType::float32, FoundationFieldExtent::edges},
    {FoundationDynamicField::r1_spline_intervals, "r1_spline_intervals",
     FoundationFieldType::int32, FoundationFieldExtent::edges},
    {FoundationDynamicField::r1_spline_coordinates, "r1_spline_coordinates",
     FoundationFieldType::float32, FoundationFieldExtent::edges},
    {FoundationDynamicField::directed_forces, "directed_forces",
     FoundationFieldType::float32, FoundationFieldExtent::edges_times_three},
    {FoundationDynamicField::phi0, "phi0", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_phi0},
    {FoundationDynamicField::a0, "a0", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_a0},
    {FoundationDynamicField::m0, "m0", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m0},
    {FoundationDynamicField::h1, "h1", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m0},
    {FoundationDynamicField::phi1, "phi1", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_phi1},
    {FoundationDynamicField::a1, "a1", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_a0},
    {FoundationDynamicField::m1, "m1", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m1},
    {FoundationDynamicField::phi0_adj, "phi0_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_phi0},
    {FoundationDynamicField::a0_adj, "a0_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_a0},
    {FoundationDynamicField::m0_adj, "m0_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m0},
    {FoundationDynamicField::h1_adj, "h1_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m0},
    {FoundationDynamicField::phi1_adj, "phi1_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_phi1},
    {FoundationDynamicField::a1_adj, "a1_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_a0},
    {FoundationDynamicField::m1_adj, "m1_adj", FoundationFieldType::float32,
     FoundationFieldExtent::nodes_times_m1},
    {FoundationDynamicField::m0_scalar_adj, "m0_scalar_adj",
     FoundationFieldType::float32, FoundationFieldExtent::nodes_times_m1},
    {FoundationDynamicField::density_dot0, "density_dot0",
     FoundationFieldType::float32, FoundationFieldExtent::nodes},
    {FoundationDynamicField::density_dot1, "density_dot1",
     FoundationFieldType::float32, FoundationFieldExtent::nodes},
    {FoundationDynamicField::inverse_density0, "inverse_density0",
     FoundationFieldType::float32, FoundationFieldExtent::nodes},
    {FoundationDynamicField::inverse_density1, "inverse_density1",
     FoundationFieldType::float32, FoundationFieldExtent::nodes},
    {FoundationDynamicField::node_energies, "node_energies",
     FoundationFieldType::float64, FoundationFieldExtent::nodes},
    {FoundationDynamicField::edge_weights, "edge_weights",
     FoundationFieldType::float64, FoundationFieldExtent::edges},
    {FoundationDynamicField::node_weights, "node_weights",
     FoundationFieldType::float64, FoundationFieldExtent::nodes},
}};

inline constexpr std::string_view foundation_stage_names[] = {
    "r0_forward", "m0_forward", "r1_forward", "m1_forward", "readout",
    "m1_reverse", "r1_reverse", "m0_reverse", "r0_reverse"};

const FoundationFieldSpec* foundation_field_spec(std::string_view name);
std::size_t foundation_field_index(std::string_view name);
const char* foundation_stage_name(std::size_t index);
std::size_t foundation_stage_index(std::string_view name);
std::size_t foundation_field_type_size(FoundationFieldType type);
const char* foundation_field_type_name(FoundationFieldType type);

// Logical element count for a dynamic field at the given logical extents.
// channels and basis are the declared pipeline topology (capture scalars /
// packet storage), not literals; edge_components is the declared edge
// harmonic count (edge_l_max+1)^2 and node_components the declared hidden
// node component count (L_max+1)^2.
std::size_t foundation_field_logical_elements(
    const FoundationFieldSpec& spec,
    std::size_t logical_nodes,
    std::size_t active_compact_edges,
    std::size_t types,
    std::size_t active_types,
    std::size_t phi_components_per_node,
    std::size_t edge_components,
    std::size_t node_components,
    std::size_t channels,
    std::size_t basis);

// Every dynamic packet view and scalar extent behind one launch packet.
// Production fills data[] from member views; replay fills it from owned,
// guarded backing allocations. No native pointer is ever serialized: capture
// records backing identity and offsets only.
struct FoundationPipelinePacketStorage {
    std::int64_t nodes = 0;
    std::int64_t candidate_edges = 0;
    std::int64_t edge_capacity = 0;
    std::int64_t active_compact_edges = 0;
    std::int64_t node_capacity = 0;
    std::int32_t types = 0;
    std::int32_t active_types = 0;
    std::int32_t basis_width = 64;
    std::int32_t r0_intervals = 0;
    std::int32_t r1_intervals = 0;
    double r0_h = 0.0;
    double r0_min = 0.0;
    double r1_h = 0.0;
    double r1_min = 0.0;
    double cutoff = 0.0;
    double readout_scale = 1.0;
    // Scalar width in bytes of every scalar-typed arena slot (4 or 8).
    std::uint32_t scalar_size = sizeof(float);
    std::size_t phi_components_per_node = 0;
    // Tile window (the version-7 fields): rows [window_row_begin,
    // window_row_begin+window_row_count) and compact edges
    // [window_edge_begin, window_edge_begin+window_edge_count). Negative
    // counts mean "to the graph extent"; (0, -1, 0, -1) is the full
    // window. Resolved and validated by build_foundation_pipeline_packet.
    //
    // The slab origin (ABI 8) rides beside it: the row-slab origin and
    // extent and the edge stream origin the rendered bodies localize by.
    // A tiled-walk launch sets (window_row_begin, window_row_count,
    // window_edge_begin); every other launch sets (0, -1, 0) — the
    // resolved node count, so the full regular route and a declared
    // window both index the whole-graph slabs at global positions.
    std::int64_t window_row_begin = 0;
    std::int64_t window_row_count = -1;
    std::int64_t window_edge_begin = 0;
    std::int64_t window_edge_count = -1;
    std::int64_t slab_row_begin = 0;
    std::int64_t slab_rows = -1;
    std::int64_t slab_edge_begin = 0;
    // Host mirror of receiver_offsets[0..nodes], required whenever a
    // partial window is declared: the packet build refuses an edge window
    // whose edges reach outside the row window. A producer that already
    // holds the window's own slice (the tiled walk's carving) sets the row
    // base instead of mirroring the graph offsets: the mirror is then
    // indexed from `window_receiver_offsets_row_base`.
    const std::int32_t* window_receiver_offsets_host = nullptr;
    std::int64_t window_receiver_offsets_row_base = 0;
    // Device pointers and retained element extents per dynamic field.
    std::array<void*, static_cast<std::size_t>(FoundationDynamicField::count)> data{};
    std::array<std::size_t, static_cast<std::size_t>(FoundationDynamicField::count)>
        allocation_elements{};
};

// Evaluator-owned fixed tables and scalars; replay revalidates identity and
// references the matching model's current views at every launch. Graph/runtime
// fields (node types, type_to_active) live in the dynamic storage instead.
struct FoundationPipelineReadOnlyTables {
    const std::int32_t* phi_offsets = nullptr;
    const std::int32_t* phi_paths = nullptr;
    const std::int32_t* r1_term_offsets = nullptr;
    const std::int32_t* r1_term_lm1 = nullptr;
    const std::int32_t* r1_term_lm2 = nullptr;
    const std::int32_t* r1_term_path = nullptr;
    // Scalar-typed fixed tables: the packet carries each address through a
    // `const void*` slot and the loaded stage source types it by the
    // packet's `scalar_size` word.
    const void* r1_term_coefficients = nullptr;
    const void* r0_basis_coefficients = nullptr;
    const void* r1_coefficients = nullptr;
    const void* m0_weights = nullptr;
    const void* m1_weights = nullptr;
    const void* readout_m0 = nullptr;
    const void* readout_m1 = nullptr;
    const void* readout_hidden_m0 = nullptr;
    const double* readout_linear = nullptr;
    const double* readout_bias = nullptr;
    const double* readout_last = nullptr;
    const double* atomic_energies = nullptr;
};

// The single packet-field mapping used by production and replay. Every
// production packet flows through here; replay rebuilds the packet fresh for
// every launch through the same mapping.
SymmetrixFoundationPipelineArgsV1 build_foundation_pipeline_packet(
    const FoundationPipelinePacketStorage& storage,
    const FoundationPipelineReadOnlyTables& read_only_tables);

// The ABI-6 layout recorded against every `scalar_size` a stage source may
// declare: packet byte size, the scalar word, and the offset of every
// scalar-typed arena slot. The offsets are precision-independent; pinning
// them per scalar width is what proves the ABI-5 FP32 layout did not move.
nlohmann::json foundation_pipeline_packet_layout(unsigned int scalar_size);

// Spell the scalar-typed ABI header for one stage source. The packaged header
// declares every scalar arena slot `void*`; a generated source declares the
// slots of the one scalar it compiles with (`float` for 4 bytes, `double` for
// 8). Precision-independent typed tables are copied unchanged. Throws
// std::invalid_argument for a width other than 4 or 8, or for a header with
// no scalar slot to spell.
std::string foundation_stage_abi_header(
    std::string header, unsigned int scalar_size);

} // namespace symmetrix::foundation_pipeline
