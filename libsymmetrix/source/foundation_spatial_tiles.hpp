#pragma once

// Spatial cell list, Morton-ordered tile partitioning, and self-contained
// T-shell halo subgraph builder (T = 1, 2, or 3 interaction layers).
//
// Family-agnostic pure C++20 engine shared across staged MH0, MH1, and Polar.
// Persistent system memory is O(N) (atom coordinates, species, and cell-list
// indices). Each tile subgraph is constructed on the fly with strictly
// tile-bounded local nodes and edges:
//   - T = 1: owned atoms S_0 [0, n_own) + 1-hop outer shell S_1 [n_own, n_feat).
//   - T = 2: S_0 [0, n_own) + inner 1-hop S_1 [n_own, n_act) + outer 2-hop S_2.
//   - T = 3: S_0 [0, n_own) + S_1 [n_own, n_s1) + S_2 [n_s1, n_act) + outer S_3.
// Each active shell S_0..S_{T-1} is independently sorted by (species, global)
// so every layer l in [0, T) operates on exact contiguous prefixes:
//   receivers [0, layer_active_nodes[l]) and edges [0, layer_edge_counts[l]).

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
    static constexpr int kMaxLayers = 3;

    int num_layers = 0;
    int num_owned = 0;
    int num_active = 0;   // sum of active shells S_0..S_{T-1} (Layer-0 receivers)
    int num_features = 0; // active shells + outer shell S_T (all local nodes)
    int num_owned_edges = 0;
    int num_total_edges = 0;
    bool has_shifts = false;

    // Cumulative node counts after each shell:
    //   shell_offsets[0] = |S_0| = num_owned
    //   shell_offsets[s] = sum_{k=0..s} |S_k| for s <= num_layers
    //   shell_offsets[num_layers - 1] == num_active
    //   shell_offsets[num_layers]     == num_features
    std::array<int, kMaxLayers + 1> shell_offsets{};

    // Per-layer exact active receiver prefix and edge prefix:
    //   layer l reads sources in [0, shell_offsets[num_layers - l])
    //   and updates receivers [0, layer_active_nodes[l]) over
    //   edges [0, layer_edge_counts[l]).
    std::array<int, kMaxLayers> layer_active_nodes{};
    std::array<int, kMaxLayers> layer_edge_counts{};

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

    // Optional alchemical weights populated only by
    // expand_spatial_tile_graph_alchemical; empty for standard evaluations.
    std::vector<double> node_weights; // [num_active]
    std::vector<double> edge_weights; // [num_total_edges]
};

// Compact O(N) physical-atom descriptor for lazy per-tile alchemical
// expansion: physical atom g in [0, N) owns virtual copies in
// [atom_virtual_offsets[g], atom_virtual_offsets[g + 1]), each carrying a
// species index in virtual_types and either -1 (normal) or a slot index in
// [0, slot_weights.size()) in virtual_slots.
struct TileAlchemicalDescriptor {
    std::span<const int> atom_virtual_offsets;
    std::span<const int> virtual_types;
    std::span<const int> virtual_slots;
    std::span<const double> slot_weights;

    bool active() const noexcept { return !atom_virtual_offsets.empty(); }
};

struct SpatialCellList {
    int num_atoms = 0;
    int num_owned = -1; // <= num_atoms; [num_owned, num_atoms) are halo-only ghosts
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

// Compute the host worker-thread budget used by the spatial-tile builder,
// bounded by hardware concurrency, Linux CPU affinity (sched_getaffinity),
// OMP_NUM_THREADS, KOKKOS_NUM_THREADS, and the internal pool cap (8).
std::size_t spatial_tile_host_worker_count() noexcept;

// Build an O(N) spatial cell list into reusable storage `out`, supporting
// non-periodic, mixed-PBC, and arbitrary triclinic / small periodic cells
// (including periodic self-images). When `num_owned_atoms >= 0`, atoms
// [0, num_owned_atoms) are owned tile candidates and [num_owned_atoms, N) are
// halo-only ghost search candidates (requiring pbc == (0, 0, 0) when ghosts
// are present).
void build_spatial_cell_list_into(
    std::span<const double> positions,
    std::span<const int> node_types,
    std::span<const double> cell,
    std::span<const int> pbc,
    double cutoff,
    int num_species,
    SpatialCellList& out,
    int num_owned_atoms = -1);

// Convenience wrapper returning a new SpatialCellList.
SpatialCellList build_spatial_cell_list(
    std::span<const double> positions,
    std::span<const int> node_types,
    std::span<const double> cell,
    std::span<const int> pbc,
    double cutoff,
    int num_species,
    int num_owned_atoms = -1);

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

// Partition a periodic cell into balanced low-halo spatial regions by recursive
// bisection along the longest lattice face normal height (handles skew cells).
void partition_periodic_verlet_tiles_into(
    const SpatialCellList& cell_list,
    std::int64_t tile_atoms,
    SpatialTilePartition& out);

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

    std::array<std::vector<int>, SpatialTileGraph::kMaxLayers> shell_globals;
    std::array<std::vector<int>, SpatialTileGraph::kMaxLayers> shell_degrees;
    std::array<std::vector<RawEdge>, SpatialTileGraph::kMaxLayers> shell_edges;
    std::vector<std::vector<RawEdge>> thread_edges;
    std::vector<std::size_t> thread_offsets;

    void prepare(std::size_t num_atoms);
    std::uint32_t next_stamp();
    std::size_t bytes() const noexcept;
};

// A batched search appends ordered edges directly to a tile or retains edges
// on device while returning unique halo source IDs in `out.neigh_indices`.
struct SpatialTileSearch {
    virtual ~SpatialTileSearch() = default;
    // When true, `append_shell` appends only unique halo candidate global IDs
    // into `out.neigh_indices` and exact per-receiver counts into `degrees`,
    // keeping full edge records resident in the search implementation.
    virtual bool keeps_edges() const noexcept { return false; }
    virtual void append_shell(
        const SpatialCellList& cells,
        std::span<const int> receivers,
        std::vector<int>& degrees,
        SpatialTileGraph& out) = 0;
};

// Verify a single shell's host edge records against the exact host oracle.
void check_spatial_shell(
    const SpatialCellList& cells,
    std::span<const int> receivers,
    std::span<const int> degrees,
    std::size_t edge,
    const SpatialTileGraph& tile);

// Construct one self-contained T-shell halo tile subgraph (T = 1, 2, or 3).
// When `record_shifts == true`, populates `out.edge_shifts` and
// `out.edge_receivers` for exact on-device Verlet-skin geometry refresh.
// When `allow_parallel == true`, uses the internal C++ worker pool for large
// tiles while preserving bit-identical output order. When `search != nullptr`,
// delegates per-shell neighbor discovery to `search`.
void build_spatial_tile_graph(
    const SpatialCellList& cell_list,
    std::span<const int> owned_atoms,
    int num_layers,
    SpatialTileBuilderScratch& scratch,
    SpatialTileGraph& out,
    bool record_shifts = false,
    bool allow_parallel = true,
    SpatialTileSearch* search = nullptr);

// Lazily expand a physical-atom tile subgraph `phys` into a virtual-node
// alchemical tile subgraph `out` in O(tile) time and memory, preserving
// species-sorted active shells, exact AlchemicalTopology edge/weight rules,
// and mapping every virtual node back to its physical atom via
// `out.local_to_global`.
void expand_spatial_tile_graph_alchemical(
    const SpatialTileGraph& phys,
    const TileAlchemicalDescriptor& descriptor,
    SpatialTileGraph& out);

// Recommended host worker count (respects OMP_NUM_THREADS / KOKKOS_NUM_THREADS).
std::size_t spatial_tile_host_worker_count() noexcept;

} // namespace symmetrix::spatial_tiles
