#pragma once

#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
#else
#include <stdint.h>
#endif

// Separate packet: never reinterpret the node-major R0/R1 ABIs as slabs.
// ABI 8: the slab origin (slab_row_begin, slab_rows, slab_edge_begin). The
// rendered bodies localize the row slabs by `row - slab_row_begin` with
// stride `slab_rows` and the per-edge stream by `edge - slab_edge_begin`,
// so one indexing rule serves the tiled walk's tile-sized slabs and the
// regular route's whole-graph slabs alike; the bounds guards stay on the
// window fields below.
// The version-7 tile window (row_begin, row_count, edge_begin, edge_count):
// every stage body derives its bounds from the window instead of the whole
// graph; a full window (all rows, all active compact edges) reproduces the
// untiled arithmetic and launch order bitwise. The four fields are resolved
// (non-negative) values validated when the packet is built.
// ABI 6: scalar-typed arena slots. Every slot whose declared type was a
// float spelling is declared `void*` and typed by `scalar_size` (4 or 8)
// when a stage source is generated; precision-independent tables stay typed.
// ABI 5: nullable alchemical edge/node weight pointers (null means unity).
// ABI 4: independent R0/R1 compact spline knot streams.
// ABI 3: foundation-active compact edge stream with FP32 density fields.
// The packet C type name is retained for source stability; the numeric ABI
// and exported module identity moved to 4 so cached ABI-3 artifacts reject,
// the ABI number alone moved to 5 for the same reason (the operator kind is a
// module family shared with mace_jit_operator_module_abi.h), to 6 when the
// arena slots became scalar-typed, to 7 when the tile window joined, and
// to 8 when the slab origin did.
#define SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1 8u
#ifndef SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1
#define SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1 4u
#endif
#define SYMMETRIX_FOUNDATION_STAGE_DESCRIPTOR_V1 1u

// Compact-edge contract (edges are indexed 0..active_count-1 by the device
// producer; `edges` is the retained candidate capacity and the device-only
// active count bounds every consumer):
//   receiver_offsets[N+1]        absolute compact-edge offsets per pipeline row
//   neighbor_offsets[N*(T+1)]    row-major species sub-offsets; the segment of
//                                (row r, species t) is
//                                [neighbor_offsets[r*(T+1)+t],
//                                 neighbor_offsets[r*(T+1)+t+1]) and
//                                neighbor_offsets[r*(T+1)+T] ==
//                                receiver_offsets[r+1]
//   source_rows[e]               feature row of the original source node
//   neigh_indices[e]             original source node index
//   pair_types[e]                symmetric triangular pair index
//   original_edges[e]            original candidate edge ID
//   geometry[4e:4e+4]            scalar (ux, uy, uz, r), physical Cartesian
//                                order, 16-byte aligned records
//   r0_spline_intervals[e]     interaction-0 knot (double-selected pre-cast)
//   r0_spline_coordinates[e]   interaction-0 scalar local distance
//   r1_spline_intervals[e]     interaction-1 knot (double-selected pre-cast)
//   r1_spline_coordinates[e]   interaction-1 scalar local distance
//   directed_forces[3e:3e+3]     scalar directed edge force, compact-indexed
//   edge_weights[e]             double alchemical weight of original_edges[e];
//                                null means unity (unweighted evaluation)
// No persistent double radius/coordinates/harmonics packet fields remain;
// consumers compute harmonics and gradients from the packed geometry.
// Every arena slot below is `void*`/`const void*`: a generated stage source
// spells them `float*`/`const float*` or `double*`/`const double*` for the
// scalar width the packet declares, so one packet layout carries both
// precisions.
typedef struct SymmetrixFoundationPipelineArgsV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t nodes;
    int64_t edges;
    int32_t types;
    int32_t active_types;
    int32_t basis_width;
    int32_t r0_intervals;
    int32_t r1_intervals;
    // Scalar width in bytes (4 or 8) of every scalar-typed arena slot. It
    // occupies the ABI-5 alignment hole, so the packet size and every slot
    // offset are unchanged from ABI 5 for both widths.
    uint32_t scalar_size;
    const int32_t* row_to_node;
    const int32_t* node_to_row;
    const int32_t* node_types;
    const int32_t* type_to_active;
    const int32_t* receiver_offsets;
    const int32_t* neighbor_offsets;
    const int32_t* source_rows;
    const int32_t* neigh_indices;
    const int32_t* pair_types;
    const int32_t* original_edges;
    const void* geometry;
    const int32_t* r0_spline_intervals;
    const void* r0_spline_coordinates;
    const int32_t* r1_spline_intervals;
    const void* r1_spline_coordinates;
    const int32_t* phi_offsets;
    const int32_t* phi_paths;
    const int32_t* r1_term_offsets;
    const int32_t* r1_term_lm1;
    const int32_t* r1_term_lm2;
    const int32_t* r1_term_path;
    const void* r1_term_coefficients;
    const void* r0_basis_coefficients;
    const void* r1_coefficients;
    double r0_h;
    double r0_min;
    double r1_h;
    double r1_min;
    double cutoff;
    const void* inverse_density0;
    const void* inverse_density1;
    const void* m0_weights;
    const void* m1_weights;
    const void* readout_m0;
    const void* readout_m1;
    const void* readout_hidden_m0;
    const double* readout_linear;
    const double* readout_bias;
    const double* readout_last;
    const double* atomic_energies;
    double readout_scale;
    void* phi0;
    void* a0;
    void* m0;
    void* h1;
    void* phi1;
    void* a1;
    void* m1;
    void* phi0_adj;
    void* a0_adj;
    void* m0_adj;
    void* h1_adj;
    void* phi1_adj;
    void* a1_adj;
    void* m1_adj;
    void* m0_scalar_adj;
    void* density_dot0;
    void* density_dot1;
    double* node_energies;
    void* directed_forces;
    // Nullable alchemical weights: one per compact edge and one per pipeline
    // row, both null for an unweighted evaluation.
    const double* edge_weights;
    const double* node_weights;
    // Tile window (the version-7 fields): the rows [row_begin,
    // the compact edges [edge_begin, edge_begin + edge_count) this packet
    // covers. A stage body loops the window's rows (a loop that ran over
    // the packet's node count runs over the window's rows; an edge loop
    // runs over the window's edges). The values are resolved against the
    // graph extents and validated when the packet is built; the full
    // window is row_begin == edge_begin == 0 with row_count == nodes and
    // edge_count == the active compact edge count.
    int64_t row_begin;
    int64_t row_count;
    int64_t edge_begin;
    int64_t edge_count;
    // Slab origin (ABI 8): the row-slab origin and extent and the edge
    // stream origin the rendered bodies localize by. A tiled-walk launch
    // carries its tile's window here; every other launch carries
    // (0, nodes, 0), so the full regular route is unchanged and a declared
    // window indexes the whole-graph slabs and stream at global positions.
    // slab_rows resolves to the node count when negative. The bounds
    // guards stay on the window fields above.
    int64_t slab_row_begin;
    int64_t slab_rows;
    int64_t slab_edge_begin;
} SymmetrixFoundationPipelineArgsV1;
