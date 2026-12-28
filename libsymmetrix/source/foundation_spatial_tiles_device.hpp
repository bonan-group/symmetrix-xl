#pragma once

// Portable Kokkos device-resident spatial-tile neighbor search.
//
// Runs per-shell neighbor discovery on the active Kokkos execution space
// (CUDA or HIP), keeping full edge records (global source indices, exact FP64
// edge vectors, radii, and optional Verlet periodic shifts) resident on device
// while returning only deduplicated halo atom IDs to the host shell builder.
// After host shell sorting assigns local IDs, `materialize_tile_edges` remaps
// global source IDs to local IDs directly on device with zero edge H2D/D2H
// transfers.

#include "foundation_spatial_tiles.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace symmetrix::spatial_tiles {

enum class SpatialSearchMode {
    host,
    device,
};

// Resolve `SYMMETRIX_TILE_V4_SPATIAL_SEARCH` (`auto` / `device` / `host`).
// On CUDA and HIP builds, `auto` selects `device`; on host builds, `auto`
// selects `host` and explicit `device` throws std::invalid_argument.
SpatialSearchMode resolve_spatial_search_mode();

const char* spatial_search_mode_name(SpatialSearchMode mode) noexcept;

class KokkosSpatialTileSearch final : public SpatialTileSearch {
public:
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;

    KokkosSpatialTileSearch();
    ~KokkosSpatialTileSearch() override;
    KokkosSpatialTileSearch(const KokkosSpatialTileSearch&) = delete;
    KokkosSpatialTileSearch& operator=(const KokkosSpatialTileSearch&) = delete;

    bool keeps_edges() const noexcept override { return true; }

    // Upload the O(N) spatial cell list once per step and pack bin-ordered
    // wrapped coordinates on device for coalesced neighbor scans.
    void prepare(
        const ExecutionSpace& exec,
        const SpatialCellList& cell_list,
        bool record_shifts = false,
        bool strict_budget = false);

    // Reset per-tile accumulated device edge buffers before calling
    // `build_spatial_tile_graph(..., this)`.
    void begin_tile(
        const ExecutionSpace& exec,
        bool record_shifts = false);

    // SpatialTileSearch hook: discovers all neighbors of `receivers` on device,
    // keeps edge arrays on device, fills `degrees`, and appends deduplicated
    // global source IDs to `out.neigh_indices`.
    void append_shell(
        const SpatialCellList& cells,
        std::span<const int> receivers,
        std::vector<int>& degrees,
        SpatialTileGraph& out) override;

    // Remap accumulated device global source IDs to local IDs using the
    // already-uploaded `local_to_global` view and bind exact-extent views to
    // the device-resident edge geometry `(out_xyz, out_radii)`.
    void materialize_tile_edges(
        const ExecutionSpace& exec,
        const Kokkos::View<const int*>& local_to_global,
        std::size_t num_edges,
        bool strict_budget,
        Kokkos::View<int*>& storage_neigh_indices,
        Kokkos::View<int*>& storage_neigh_types,
        Kokkos::View<int*>& out_neigh_indices,
        Kokkos::View<int*>& out_neigh_types,
        Kokkos::View<double*>& out_xyz,
        Kokkos::View<double*>& out_radii);

    // Access device-resident shift and local-receiver views populated when
    // `record_shifts == true`.
    Kokkos::View<const int*> edge_shifts_view(std::size_t num_edges) const;
    Kokkos::View<const int*> edge_receivers_view(std::size_t num_edges) const;

    // Approximate bytes currently allocated in device scratch buffers.
    std::size_t device_bytes() const noexcept;

    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace symmetrix::spatial_tiles
