#pragma once

// tile-v4-style spatial cell list, Morton-ordered tile partitioning, and
// self-contained T-shell halo subgraph builder.
//
// Family-agnostic pure C++20 engine reusable across staged MH0 and MH1.
// Persistent system memory is O(N) (atom coordinates, species, and cell-list
// indices). Each tile subgraph is constructed on the fly with strictly
// tile-bounded local nodes and edges:
//   - 1-layer: owned atoms O_t (receivers) + 1-hop halo H_t^(1) (sources).
//   - 2-layer: owned atoms O_t + inner 1-hop halo H_t^(1) (Layer-0 receivers,
//     with O_t placed first in rows [0, n_own) and H_t^(1) in [n_own, n_act),
//     each segment sorted by species) + outer 2-hop halo H_t^(2) (Layer-0
//     sources only).

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace symmetrix::spatial_tiles {

struct SpatialTilePartition {
    std::vector<int> ordered_atoms;
    std::vector<std::size_t> tile_offsets;

    std::size_t num_tiles() const noexcept
    {
        return tile_offsets.size() >= 2 ? tile_offsets.size() - 1 : 0;
    }
};

struct SpatialTileGraph {
    int num_owned = 0;
    int num_active = 0;   // owned + inner halo (Layer-0 receivers)
    int num_features = 0; // owned + inner halo + outer halo (all local nodes)
    int num_owned_edges = 0;
    int num_total_edges = 0;
    bool has_shifts = false;

    // Local node index -> original global atom index in [0, N).
    // [0, num_owned): owned atoms, sorted by species.
    // [num_owned, num_active): inner-halo atoms, sorted by species.
    // [num_active, num_features): outer-halo atoms.
    std::vector<int> local_to_global;

    // Local receiver species (length num_active) and feature species
    // (length num_features).
    std::vector<int> node_types;
    std::vector<int> feature_types;

    // Species-contiguous runs across [0, num_owned) followed by
    // [num_owned, num_active). Owned and inner-halo runs are kept separate so
    // Layer-1 windows [0, num_owned) align on exact group boundaries.
    std::vector<int> row_group_offsets;
    std::vector<int> row_group_types;

    // Local CSR over receivers [0, num_active):
    // edges [0, num_owned_edges) belong to owned receivers [0, num_owned);
    // edges [num_owned_edges, num_total_edges) belong to inner-halo receivers.
    std::vector<int> num_neigh;
    std::vector<int> first_neigh;
    std::vector<int> neigh_indices;
    std::vector<int> neigh_types;

    // Exact periodic edge vectors (x_source + S*h - x_receiver) and distances
    // for the active local edges (< cutoff).
    std::vector<double> xyz;
    std::vector<double> radii;

    // Optional integer periodic image shifts S_ij (length 3 * num_total_edges)
    // relative to the raw input coordinates and local receiver indices
    // (length num_total_edges), populated when `record_shifts == true` to
    // enable exact Verlet-skin on-device geometry refresh.
    std::vector<int> edge_shifts;
    std::vector<int> edge_receivers;
};

struct SpatialCellList {
    int num_atoms = 0;
    double cutoff = 0.0;
    bool any_periodic = false;
    bool all_periodic = false;
    std::array<bool, 3> pbc{false, false, false};
    std::array<double, 9> cell{};
    std::array<double, 9> basis{};
    std::array<double, 9> inv_basis{};
    std::array<double, 3> origin{};
    std::array<double, 3> bin_size{};
    std::array<int, 3> bins{1, 1, 1};
    std::array<int, 3> stencil_reach{1, 1, 1};
    double estimated_density = 0.0;

    // Persistent O(N) system arrays.
    std::vector<double> wrapped_positions; // 3 * N
    std::vector<int> wrap_shifts;          // 3 * N (integer lattice wraps k_i)
    std::vector<int> atom_types;           // N
    std::vector<int> atom_bins;            // N
    std::vector<std::uint64_t> morton_keys; // N
    std::vector<int> bin_offsets;          // num_bins + 1
    std::vector<int> bin_atoms;            // N

    // Internal reusable scratch to avoid heap reallocations across steps.
    std::vector<double> scratch_frac_coords;
    std::vector<int> scratch_bin_counts;
    std::vector<int> scratch_bin_cursors;

    std::size_t persistent_bytes() const noexcept;

    // Sample average active neighbor degree from up to `sample_count` atoms.
    double sample_mean_degree(std::size_t sample_count = 32) const;
};

// Encode 3D coordinates quantized to 21 bits per axis into a 63-bit Morton key.
std::uint64_t spatial_morton_encode_3d(
    std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept;

// Build an O(N) spatial cell list into reusable storage `out`, supporting
// non-periodic, mixed-PBC, and arbitrary triclinic / small periodic cells
// (including periodic self-images).
void build_spatial_cell_list_into(
    std::span<const double> positions,
    std::span<const int> node_types,
    std::span<const double> cell,
    std::span<const int> pbc,
    double cutoff,
    int num_species,
    SpatialCellList& out);

// Convenience wrapper returning a new SpatialCellList.
SpatialCellList build_spatial_cell_list(
    std::span<const double> positions,
    std::span<const int> node_types,
    std::span<const double> cell,
    std::span<const int> pbc,
    double cutoff,
    int num_species);

// Plan tile size B (owned atoms per spatial tile).
// If `requested_tile_atoms > 0`, returns min(requested_tile_atoms, num_atoms).
// If `requested_tile_atoms == 0` and `memory_budget_bytes > 0`, chooses the
// largest B in [1, num_atoms] whose estimated tile workspace fits within
// `memory_budget_bytes` (throwing std::invalid_argument if even B=1 exceeds
// the budget). Otherwise uses `min(default_auto_tile_atoms, num_atoms)`.
std::int64_t plan_spatial_tile_atoms(
    const SpatialCellList& cell_list,
    int num_layers,
    std::size_t per_active_node_bytes,
    std::size_t per_edge_bytes,
    std::int64_t requested_tile_atoms,
    std::size_t memory_budget_bytes,
    std::int64_t default_auto_tile_atoms = 512);

// Partition all owned atoms [0, N) into Morton-ordered contiguous spatial tiles
// of at most `tile_atoms` owned atoms, reusing `out`'s storage.
void partition_spatial_morton_tiles_into(
    const SpatialCellList& cell_list,
    std::int64_t tile_atoms,
    SpatialTilePartition& out);

// Convenience wrapper returning a new SpatialTilePartition.
SpatialTilePartition partition_spatial_morton_tiles(
    const SpatialCellList& cell_list,
    std::int64_t tile_atoms);

// Reusable scratch buffers for O(tile) halo discovery with zero O(N) per-tile
// resets (monotonic stamp generation) and zero steady-state heap allocations.
struct SpatialTileBuilderScratch {
    struct RawEdge {
        int source_global;
        int shift_x;
        int shift_y;
        int shift_z;
        double dx;
        double dy;
        double dz;
        double dist;
    };

    std::vector<std::uint32_t> stamp;
    std::vector<int> local_id;
    std::uint32_t current_stamp = 0;

    std::vector<int> owned_sorted;
    std::vector<int> owned_degrees;
    std::vector<int> halo1_globals;
    std::vector<int> halo1_degrees;
    std::vector<RawEdge> owned_edges;
    std::vector<RawEdge> halo1_edges;
    std::vector<std::vector<RawEdge>> thread_edges;
    std::vector<std::size_t> thread_offsets;

    void prepare(std::size_t num_atoms);
    std::uint32_t next_stamp();
    std::size_t bytes() const noexcept;
};

// Construct one self-contained T-shell halo tile subgraph (T = 1 or 2).
// When `record_shifts == true`, populates `out.edge_shifts` and
// `out.edge_receivers` for exact on-device Verlet-skin geometry refresh.
// When `allow_parallel == true`, uses the internal C++ worker pool for large
// tiles while preserving bit-identical output order.
void build_spatial_tile_graph(
    const SpatialCellList& cell_list,
    std::span<const int> owned_atoms,
    int num_layers,
    SpatialTileBuilderScratch& scratch,
    SpatialTileGraph& out,
    bool record_shifts = false,
    bool allow_parallel = true);

// Recommended host worker count (respects OMP_NUM_THREADS / KOKKOS_NUM_THREADS).
std::size_t spatial_tile_host_worker_count() noexcept;

} // namespace symmetrix::spatial_tiles
