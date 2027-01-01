#pragma once

// MH1 device-resident compact graph (device-compaction Task 2).
//
// The compact graph is the ONE production representation of an evaluation's
// active edges. Graph preparation still owns the skin candidate list (the
// receiver-major candidate CSR and its source/species arrays); this workspace
// turns that list into the cutoff-compacted stream every MH1 stage consumes:
//
//   - `receiver_offsets` is the active CSR. Its tail
//     (`receiver_offsets[num_nodes]`) is the active extent and lives on the
//     device, so no stage launch is sized from a host readback.
//   - `sources`, `neigh_types`, `radius`, `unit_xyz`, and `harmonics` are the
//     compact rows: original node indices, the pair-spline species, the FP64
//     radius, and the pipeline-scalar unit direction and harmonics. Active
//     edges stay receiver-major and in ascending candidate order, so node
//     numbering never changes.
//
// Four geometry routes feed the one producer:
//
//   1. `explicit_geometry` — the caller's FP64 displacement triples and FP64
//      radius (the prepared explicit-geometry entry and the pair style's
//      candidate list).
//   2. `positions` — minimum-image atom displacements from current positions
//      plus the prepared reference-xyz/cell/pbc (the non-segmented positions
//      entry).
//   3. `segmented_positions` — current positions plus each edge's lattice
//      shift and its segment cell (the segmented positions entry).
//   4. `cartesian_shifts` — current positions plus a retained FP64 periodic
//      translation per candidate, refreshed when the cell changes.
//
// The producer runs count -> scan -> fill each evaluation:
//
//   count  validates every candidate (finite coordinates; a finite, strictly
//          positive radius; valid inactive source/species) and marks the ones
//          with strict FP64 `r < cutoff` (equality is inactive);
//   scan   prefix-sums the active flags (64-bit flattened offsets) and the
//          per-receiver active counts;
//   fill   re-evaluates each active candidate once, in ascending candidate
//          order, and writes its compact row. Direction and harmonics are
//          emitted in registers from the FP64 unit direction with the
//          existing dynamic `l_max` 0-6 dispatch; a caller that already holds
//          this evaluation's harmonics (the composition qualification
//          harness) hands them in and only the active rows are copied.
//
// No full-candidate displacement/radius/harmonic array is ever formed for the
// positions routes, and the compact rows are the only edge state forward and
// reverse bind.
//
// Capacity is the prepared candidate count. Buffers are capacity-sized; the
// active extent is `receiver_offsets[num_nodes]` on the device. Every
// edge-flat launch is bounded by that tail, and receiver-based launches walk
// the offsets, so inactive rows are never read.

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace symmetrix::mh1_pipeline {

// How the producer obtains each candidate's displacement and radius.
enum class Mh1PipelineCompactMode {
    explicit_geometry,
    positions,
    segmented_positions,
    cartesian_shifts,
};

template <typename Scalar>
struct Mh1PipelineCompactGraphT {
    using index_view = Kokkos::View<std::int32_t*>;
    using offset_view = Kokkos::View<std::int64_t*>;
    using double_view = Kokkos::View<double*>;
    using scalar_view = Kokkos::View<Scalar*>;
    using diagnostic_view = Kokkos::View<std::uint64_t*>;

    // Candidate capacity of the graph, the node count, and the harmonic
    // geometry (extent = (l_max + 1)^2). These are the ALLOCATED extents: the
    // workspace is growth-only, so after a smaller graph they may exceed the
    // evaluation's own candidate/node counts.
    std::size_t num_nodes = 0;
    std::size_t capacity = 0;
    std::size_t harmonics_extent = 0;
    std::size_t l_max = 0;

    // The logical extents of the last producer run (what the current
    // evaluation's compact rows cover, <= the allocated extents).
    std::size_t evaluated_num_nodes = 0;
    std::size_t evaluated_capacity = 0;
    // The pair-spline species vocabulary of the last producer run: the type
    // segmentation's stride is `evaluated_type_count + 1`. `type_count` is the
    // allocated (growth-only) maximum.
    std::size_t type_count = 0;
    std::size_t evaluated_type_count = 0;

    // Active CSR: `receiver_offsets[num_nodes]` is the device active extent.
    index_view receiver_offsets;
    // Active candidates per receiver.
    index_view active_counts;
    // Per-(receiver, source species) active-edge segmentation, `nodes *
    // (type_count + 1)` entries each: upstream's `seg[n*(T+1)+b]`. Only this
    // evaluation's `evaluated_num_nodes * (evaluated_type_count + 1)` prefix
    // is live. `type_offsets` is the exclusive prefix of `type_counts` over
    // the flattened (receiver, species) slots in receiver-major order. The
    // count pass rejects an active edge whose compact species is outside the
    // vocabulary (on every path, including topology reuse), so the terminal
    // species slot is zero for admitted input and
    // `type_offsets[receiver*stride + evaluated_type_count]` is that
    // receiver's compact end offset. An unexpected row would be bucketed into
    // the terminal slot rather than dropped, keeping terminal offset + count
    // at the receiver end.
    index_view type_offsets;
    index_view type_counts;
    // The type-sorted compact edge stream: `type_edges` is capacity-sized and
    // names the receiver-major compact edge of each type-sorted slot. Inside
    // one (receiver, species) range the edges ascend; concatenating a
    // receiver's species ranges yields that receiver's compact edge set. It is
    // a parallel view beside the unchanged `sources`/`neigh_types` order.
    index_view type_edges;
    // Candidate CSR (the prepared receiver-major candidate list).
    index_view candidate_offsets;
    // 64-bit flattened active prefix per candidate; the compact edge index of
    // a candidate is its own entry.
    offset_view compact_index;
    // Compact edge -> original candidate index (the publish scatter for the
    // caller's per-candidate directed forces).
    offset_view candidate_of_edge;
    // Active candidate flag per candidate (1 active, 0 inactive).
    index_view active_flags;

    // The compact rows, `capacity` entries each (only [0, active) is live).
    index_view sources;
    index_view neigh_types;
    double_view radius;
    scalar_view unit_xyz;
    scalar_view harmonics;
    // The receiving node's pair-spline species (one per node).
    index_view node_types;
    // The original (global) type ids of the compact rows, kept beside the
    // compact species: the ZBL arm indexes the model's atomic-number table by
    // the id, while every MH1 stage consumes the compact species.
    index_view global_node_types;
    index_view global_neigh_types;

    // Directed forces in compact edge order (3 x capacity, FP64), owned here
    // exactly as the staged reverse expects.
    double_view directed_forces;
    // Two diagnostic words, read back together after the fill: `[0]` is the
    // lowest packed (index, code) pair of this evaluation's producer, `[1]`
    // is one when this run published a compact stream different from the
    // previous run's.
    diagnostic_view diagnostic;
    // Per-node minimum-image atom displacements (positions route only).
    double_view atom_displacements;
    // The ZBL arm's FP64 displacement view (3 x capacity). The compact rows
    // store the pipeline-scalar unit direction; the FP64 ZBL reduction
    // reconstructs `radius * unit direction` here on demand.
    double_view zbl_xyz;

    // Static topology validation token: the evaluator bumps it when it has
    // validated this candidate topology's sources/species, so topology reuse
    // skips only that static check.
    std::uint64_t topology_generation = 0;
    // Bumped by every producer run (each evaluation rebuilds geometry).
    std::uint64_t geometry_generation = 0;
    // Packing generation of the published compact rows: the declared node
    // species, the active row sources and declared edge species, and the
    // active extent. It does not cover the candidate identity, the geometry
    // (radius/unit/harmonics), or the derived vocabulary index; those are
    // `geometry_generation` / per-run rebuilds. Bumped only when a run
    // publishes rows that differ from the previous run's (or is the first
    // run after a (re)allocation), so a consumer whose value is a pure
    // function of the declared rows (the factored layer-0 type mapping) can
    // key on it instead of the run count. Never zero after a publish, so zero
    // is not a valid key.
    std::uint64_t row_generation = 1;
    bool row_generation_published = false;
    // The previous run's published rows, compared before a run overwrites the
    // live rows. `previous_sources`/`previous_neigh_types` hold the published
    // compact rows' sources and declared (graph-local) species, not the
    // derived vocabulary index. Capacity-sized; only the active prefix (plus
    // the stored active tail) is meaningful.
    index_view previous_node_types;
    index_view previous_sources;
    index_view previous_neigh_types;
    offset_view previous_active_edges;
    bool ready = false;

    // Growth-only sizing (the workspace's only allocation point).
    void ensure(std::size_t nodes, std::size_t candidate_capacity,
        std::size_t harmonic_extent, std::size_t type_count);

    bool sized_for(std::size_t nodes, std::size_t candidate_capacity,
        std::size_t harmonic_extent, std::size_t type_count) const;
};

// The candidate topology the producer reads. The arrays are the prepared
// graph's own: `num_neigh` is the receiver-major candidate CSR, `sources` and
// `neigh_types` are the candidate source/global-type arrays, and
// `global_types` is the pair-spline species vocabulary (the compact species
// id is the vocabulary index).
template <typename Scalar>
struct Mh1PipelineCompactTopologyT {
    std::size_t num_nodes = 0;
    std::size_t capacity = 0;
    const std::int32_t* node_types = nullptr;
    const std::int32_t* num_neigh = nullptr;
    const std::int32_t* sources = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* global_types = nullptr;
    std::size_t global_type_count = 0;
    double cutoff = 0.0;
    std::size_t num_feature_nodes = 0;

    std::size_t source_count() const {
        return num_feature_nodes ? num_feature_nodes : num_nodes;
    }
};

// The geometry input of one producer run; only the fields of `mode` are read.
template <typename Scalar>
struct Mh1PipelineCompactGeometryT {
    Mh1PipelineCompactMode mode = Mh1PipelineCompactMode::explicit_geometry;

    // explicit_geometry: one displacement triple and one FP64 radius per
    // candidate. When `harmonics` is set the caller owns this evaluation's
    // harmonic table (the composition qualification harness) and only the
    // active rows are copied; otherwise the fill emits them from the unit
    // direction in registers.
    const double* xyz = nullptr;
    const double* radius = nullptr;
    const Scalar* harmonics = nullptr;

    // positions: current positions, the prepared reference positions and
    // minimum-image reference vectors, and the cell/pbc of the prepared
    // geometry.
    const double* positions = nullptr;
    const double* reference_positions = nullptr;
    // In cartesian_shifts mode this holds shift @ cell, without positions.
    const double* reference_xyz = nullptr;
    const double* cell = nullptr;
    const double* inverse_cell = nullptr;
    const std::int32_t* pbc = nullptr;

    // segmented_positions: current positions, each edge's lattice shift, and
    // the per-segment cells with their edge offsets.
    const std::int32_t* edge_shifts = nullptr;
    const double* segment_cells = nullptr;
    const std::int64_t* segment_offsets = nullptr;
    std::int64_t segment_count = 0;
    bool images_aligned = false;
};

// Run count -> scan -> fill for one evaluation. `validate_topology` selects
// the static source/species validation (new topology); the geometry,
// harmonics, and compaction work always run.
//
// The candidate topology is host-described (extents and pointers) but its
// arrays are read on the launch side; no candidate array is copied to the
// host. The only host readback is the post-fill diagnostic pair: the
// invalid-geometry word, which refuses with a descriptive error naming the
// offending candidate, and the row-changed word that advances
// `row_generation`. Rejects descriptively when an extent disagrees with the
// workspace, the harmonic extent is not an `l_max` 0-6 square, the cutoff is
// not finite and positive, or a candidate's geometry is invalid.
template <typename Scalar>
void compact_mh1_pipeline_graph(Mh1PipelineCompactGraphT<Scalar>& graph,
    const Mh1PipelineCompactTopologyT<Scalar>& topology,
    const Mh1PipelineCompactGeometryT<Scalar>& geometry,
    bool validate_topology);

// Fill the ZBL arm's FP64 displacement rows from the compact radius and unit
// direction (`radius * unit`). One edge-flat launch guarded by the device
// active tail; used by the evaluator only when the model declares ZBL.
template <typename Scalar>
void fill_mh1_pipeline_zbl_displacements(
    const Mh1PipelineCompactGraphT<Scalar>& graph);

} // namespace symmetrix::mh1_pipeline
