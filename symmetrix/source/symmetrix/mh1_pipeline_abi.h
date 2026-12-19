#pragma once

#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
#else
#include <stdint.h>
#endif

// MH1 pipeline stage ABI (M2 Task 3). Separate from the MH0 foundation
// pipeline ABI (foundation_pipeline_abi.h, ABI 4): MH1 stages carry their own
// operator kind, their own packet struct, and their own pipeline tag, so no
// MH0 artifact, cache key, or stage order is touched by anything here.
//
// The stage vocabulary follows the algebraic convention of the framework spec
// (:294-309): a stage is named by its kind, its interaction-layer index, and
// its direction. `r` is the per-interaction projected radial spline, `m` the
// UVU tensor-product message contraction; both repeat over the contract's two
// interaction layers and both run forward and reverse, so sequence v1 has the
// eight stage artifacts r0_forward, m0_forward, r1_forward, m1_forward,
// m1_reverse, r1_reverse, m0_reverse, r0_reverse. The remaining sequence
// kinds (e / c / h / readout) execute as native interludes in this milestone
// and have no stage ABI yet.
//
// This header is the single source of the enum values, the direction
// vocabulary, the layer count, and the packet struct text: the native
// sequence, the C++ stage renderers, and the Python registry all read it, and
// symmetrix/test/test_mh1_pipeline_stages.py pins the Python mirror to these
// macros the same way test_abi_header_equivalence.py pins the RTC text.

// Pipeline identity of the MH1 packet and stage family. The Python side
// single-sources the same string (mh1_pipeline_topology.MH1_PIPELINE_ABI_TAG)
// and fails closed on drift.
#define SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1 2u

// Operator-module kind of an MH1 stage artifact. Distinct from the MH0
// values (M0 = 1, R0 = 2, foundation stage = 4) so a loader expectation can
// never accept a module of another family.
#ifndef SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1
#define SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1 5u
#endif

// Descriptor schema version of one MH1 stage artifact. Version 2 made the
// radial-forward edge_block_size field semantic; version 1 artifacts ignored
// that reserved field and must not accept the whole-graph launch contract.
// Version 3 makes the reverse execution receiver-owned in BOTH execution
// spaces: the radial and message reverse launch structs carry
// `receiver_offsets` and no source schedule. Version 4 adds the mesh
// pair-type segmentation (`type_offsets` / `type_counts` /
// `type_edges`, sized `nodes*(active_type_count+1)`) to both radial launch
// structs, so an artifact built against descriptor 3 would index the new
// fields past its struct. Old artifacts are refused; there is no mixed
// descriptor 2 / 3 / 4 / 5 route.
#define SYMMETRIX_MH1_STAGE_DESCRIPTOR_V1 5u

// The v4 node contract fixes exactly two interaction layers. Declared here so
// the packet struct below, the native sequence, and the Python registry read
// one value.
#define SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1 2u
#define SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2 3u
#define SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V2 4u

// Closed stage-kind vocabulary. The values are the ABI's, not an
// implementation detail: a compiled stage artifact embeds its kind, and the
// loader compares it against the bundle manifest.
#define SYMMETRIX_MH1_STAGE_KIND_EMBEDDING_V1 0u
#define SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1 1u
#define SYMMETRIX_MH1_STAGE_KIND_CONDITIONING_V1 2u
#define SYMMETRIX_MH1_STAGE_KIND_MESSAGE_V1 3u
#define SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1 4u
#define SYMMETRIX_MH1_STAGE_KIND_READOUT_V1 5u

// Direction of a stage slot within the sequence walk.
#define SYMMETRIX_MH1_STAGE_DIRECTION_FORWARD_V1 0u
#define SYMMETRIX_MH1_STAGE_DIRECTION_REVERSE_V1 1u

// Stage code: kind, layer index, and direction packed into one integer, which
// is exactly the naming convention of the spec's stage table. Two directions
// per layer, layer-major within a kind:
//
//     code = (kind * layer_count + layer) * 2 + direction
//
// The packed code is what a stage artifact embeds and what the bundle
// admission compares, so a stage rendered for layer 0 can never be launched
// as layer 1 and a forward artifact can never be launched as an adjoint.
#define SYMMETRIX_MH1_STAGE_CODE_V1(kind,layer,direction)               \
    ((((uint32_t)(kind) * SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1        \
       + (uint32_t)(layer))                                            \
      * 2u)                                                            \
     + (uint32_t)(direction))

// Launch packet of one MH1 stage. The per-layer pointer slots mirror the
// packet's dynamic-field table exactly (mh1_pipeline_packet.hpp); extents ride
// on the declared topology axes as fixed-width scalars. C-compatible layout,
// self-contained under __CUDACC_RTC__, so a rendered device translation unit
// includes it unchanged.
//
// The packet is pipeline-scoped, not stage-scoped: every slot of a model
// pipeline launches with the same packet, exactly like the MH0 foundation
// packet. Which stage a module is (kind / layer / direction, i.e. the packed
// stage code above) is the module's own embedded identity — the
// `symmetrix_operator_*` descriptor symbols — never a packet field, so a
// packet cannot be paired with the wrong module and a module cannot be
// launched as the wrong slot.
typedef struct SymmetrixMh1PipelineArgsV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t layers;
    int32_t types;
    int32_t channels;
    int32_t l_max;
    int32_t radial;
    int32_t edge_channels;
    int32_t product_correlation[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    // Per-layer node-program arenas.
    const float* node_embedding; // layer-0 runtime type-embedding table
    const float* linear_up[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* linear_res[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* skip[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* linear_1[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* linear_2[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* product_linear[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* folded_correlation_coefficients
        [SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    // Raw native product tree weights `[species][num_m][channels]` the
    // forward product phase reads (descriptor 5). The folded arena above stays
    // for the reverse until its tree_adjoint lands.
    const float* product_tree_weights
        [SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* normalization_alpha_beta[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* gate_scalars[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* gate_channels[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* readout[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    // Per-layer conditioning tables.
    const float* conditioned_mlp[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const float* density_mlp[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    // Read-only evaluator tables and scalars.
    const double* radial_basis;
    const double* atomic_energies;
    double cutoff;
    double scale;
    double shift;
} SymmetrixMh1PipelineArgsV1;

// Variable-depth packet. Slots past layers must remain empty.
typedef struct SymmetrixMh1PipelineArgsV2 {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t layers;
    int32_t types;
    int32_t channels;
    int32_t l_max;
    int32_t radial;
    int32_t edge_channels;
    int32_t product_correlation[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    // Per-layer node-program arenas.
    const float* node_embedding; // layer-0 runtime type-embedding table
    const float* linear_up[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* linear_res[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* skip[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* linear_1[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* linear_2[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* product_linear[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* folded_correlation_coefficients
        [SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    // Raw native product tree weights `[species][num_m][channels]` the
    // forward product phase reads (descriptor 5). The folded arena above stays
    // for the reverse until its tree_adjoint lands.
    const float* product_tree_weights
        [SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* normalization_alpha_beta[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* gate_scalars[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* gate_channels[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* readout[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    // Per-layer conditioning tables.
    const float* conditioned_mlp[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const float* density_mlp[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    // Read-only evaluator tables and scalars.
    const double* radial_basis;
    const double* atomic_energies;
    double cutoff;
    double scale;
    double shift;
} SymmetrixMh1PipelineArgsV2;

// ---------------------------------------------------------------------------
// Radial (`r`) stage launch structs (M2 Task 4).
//
// The packet above is parameter-tables-only: the r stage's state and graph are
// the executor's, so a rendered r stage artifact takes a stage-scoped launch
// struct beside the packet instead of reading state from the packet. The
// structs mirror the field vocabulary the rendered kernels address
// (`args->radial`, `args->first_neigh`, `args->neighbor_features`, ...) so the
// C++ renderer emits one owner body per target and only the entry points
// differ.
//
// Layout and addressing contract (all tensors contiguous, float32 unless the
// field says otherwise, ir_mul feature layout):
//
//   - The pair-spline packet addresses the evaluator's fitted radial function
//     set exactly like the whole-module spline_r plugin: coefficient row
//     `((pair * intervals + interval) * 4 + coefficient) * functions +
//     function`, pair = source_type * type_count + receiver_type over the
//     compact spline type vocabulary, `functions` = convolution weight
//     functions + 1 trailing density function.
//   - Node features are ir_mul: flat = (node * source_harmonics + harmonic)
//     * channels + channel; messages are (node * output_component + lme)
//     * channels + channel. `source_harmonics` and `output_component` counts
//     are baked into the rendered source from the stage contract.
//   - Forward reads the receiver CSR (`first_neigh`/`num_neigh`) and writes
//     messages + densities. The reverse is receiver-owned on BOTH targets
//     (descriptor 3 and later): it walks the receiver CSR
//     (`receiver_offsets`, the prefix sum of the receivers' contiguous edge
//     ranges) and has no source schedule. It reads the message and density
//     adjoints and writes the ir_mul input adjoint plus per-edge directed
//     forces (double, one xyz triple per edge, accumulated with `-=` into a
//     zero-filled buffer, exactly like the whole-module spline reverse). The
//     host adds source rows serially; the device adds them atomically across
//     receiver blocks.
// ---------------------------------------------------------------------------

typedef struct SymmetrixMh1RadialSplineV1 {
    uint32_t struct_size;
    uint32_t edge_types;
    uint32_t intervals;
    uint32_t functions;
    double h;
    double x0;
    const void* coefficients;
} SymmetrixMh1RadialSplineV1;

typedef struct SymmetrixMh1RadialForwardArgsV1 {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t num_nodes;
    int64_t num_edges;
    uint32_t active_type_count;
    uint32_t edge_block_size;
    SymmetrixMh1RadialSplineV1 radial;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const double* radius;
    const void* harmonics_values;
    const void* neighbor_features;
    const void* output_mask;
    void* node_density;
    void* output;
    // Pair-type segmentation, additive beside the receiver-major CSR above:
    // `type_offsets` / `type_counts` are `num_nodes*(active_type_count+1)`
    // int32 entries in receiver-major, source-species-minor order; the
    // terminal species slot of each receiver is zero and marks its compact
    // end offset (upstream's `seg[n*(T+1)+b]`). `type_edges` is
    // `num_edges`-capacity int32 and names the receiver-major compact edge of
    // each type-sorted slot, ascending inside one (receiver, species) range.
    // The receiver-major `first_neigh`/`neigh_indices`/`neigh_types` order is
    // unchanged.
    const int32_t* type_offsets;
    const int32_t* type_counts;
    const int32_t* type_edges;
} SymmetrixMh1RadialForwardArgsV1;

typedef struct SymmetrixMh1RadialSourceArgsV1 {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t num_nodes;
    int64_t num_edges;
    uint32_t active_type_count;
    uint32_t reserved2;
    SymmetrixMh1RadialSplineV1 radial;
    const int32_t* node_types;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const double* radius;
    const void* output_adjoint;
    const void* output_mask;
    const void* node_density_adjoint;
    void* source_adjoint;
    const int32_t* receiver_offsets;
    // Pair-type segmentation (descriptor 4): the same additive
    // `nodes*(active_type_count+1)` offsets/counts and the type-sorted compact
    // edge stream the forward launch carries. The reverse can key a group by
    // source species without changing the receiver-major CSR order.
    const int32_t* type_offsets;
    const int32_t* type_counts;
    const int32_t* type_edges;
    // Task 6: the receiver-slice contract of a tiled radial reverse. An
    // untiled launch leaves all four fields zero and the body walks
    // `[0, num_nodes)`. A tiled launch names the tile's first receiver row
    // and the FULL node count: the resident l-major tensors (`output_adjoint`,
    // `source_adjoint`, `neighbor_features`) are prefix-major, so their index
    // uses `N*prefix + (tile_first + receiver)*rows + ...` while `num_nodes`
    // is the tile's row count. The caller offsets `node_types`,
    // `node_density_adjoint`, `receiver_offsets` and `type_offsets`/
    // `type_counts` (`tile_first*(active_type_count+1)`) to the tile's first
    // receiver, and keeps `neighbor_features` at its full-N base (R10: `up`
    // is source-indexed and shared across tiles).
    int64_t tile_first;
    int64_t tile_node_stride;
    uint32_t reserved3;
    uint32_t reserved4;
} SymmetrixMh1RadialSourceArgsV1;

typedef struct SymmetrixMh1RadialEdgeArgsV1 {
    uint32_t struct_size;
    uint32_t reserved;
    uint32_t coordinate_scalar_size;
    uint32_t coordinates_are_unit;
    int64_t num_nodes;
    int64_t num_edges;
    const void* xyz;
    const double* radius;
    SymmetrixMh1RadialSplineV1 radial;
    const void* harmonics_values;
    const void* harmonics_gradients;
    const void* neighbor_features;
    const void* output_adjoint;
    double* directed_forces;
} SymmetrixMh1RadialEdgeArgsV1;

// ---------------------------------------------------------------------------
// Message (`m`) stage launch structs (M2 Task 5).
//
// The UVU tensor-product message contraction, stage-scoped like the radial
// family: the stage consumes the B-conditioned per-edge weights (the `c`
// stage's product in the full sequence) rather than evaluating a radial
// function, so it needs no evaluator tables, node types, or geometry. What it
// contracts is exactly the monolith's `interaction.convolution.evaluate`:
// `width(0) = 4*CN` ir_mul node blocks, un-normalized messages, and the
// sparse-Wigner term table of each path multiplied by
// `path_weight * weight[edge, weight_offset + channel]`.
//
// Layout and addressing contract (all tensors contiguous float32, ir_mul
// feature layout):
//
//   - input_1 (`up`) is `node * input_1_dimension`; a term's input slot is
//     `input_1.offset + a * channels + channel`.
//   - input_2 (edge harmonics) is `edge * input_2_dimension`; a term's
//     harmonic slot is `input_2.offset + b`.
//   - weights are `edge * weight_size`; a path's slot is
//     `path.weight_offset + channel`, the B-conditioned weight the `c` stage
//     produces.
//   - output (messages) and output_mask are `node * output_dimension` /
//     `output_dimension`; a term's slot is
//     `output.offset + c * channels + channel`.
//   - Forward is receiver-owned: one owner per (node, channel) walks the
//     receiver CSR and writes its whole output block. Reverse is
//     receiver-owned on BOTH targets (descriptor 3 and later): it walks the
//     receiver CSR and accumulates the input adjoint directly onto the source
//     rows (atomically on a device) and the two per-edge adjoints on their
//     single edge owner (`+=` into zero-filled buffers, no atomics). The
//     reverse carries no source schedule and no reduction order.
// ---------------------------------------------------------------------------

typedef struct SymmetrixMh1MessageForwardArgsV1 {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const void* input_1;
    const void* input_2;
    const void* weights;
    const void* output_mask;
    void* output;
} SymmetrixMh1MessageForwardArgsV1;

typedef struct SymmetrixMh1MessageReverseArgsV1 {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* neigh_indices;
    const void* input_1;
    const void* input_2;
    const void* weights;
    const void* output_mask;
    const void* output_adjoint;
    void* source_adjoint;
    void* weight_adjoint;
    void* harmonics_adjoint;
    const int32_t* receiver_offsets;
} SymmetrixMh1MessageReverseArgsV1;

// ---------------------------------------------------------------------------
// Conditioning (`c`) stage launch structs (M3 Task 2).
//
// The stage is the monolith's per-edge conditioner pair
// (`launch_generated_conditioning_forward`, mace_nonlinear_kokkos_impl.tpp
// :4280-4363, and its reverse :6181-6264): the conditioned-prefix MLP that
// produces the per-edge phi the `m` stage contracts, plus the density MLP
// whose `tanh(raw * raw)` output accumulates into the node densities. Both
// networks are AffineMLPs whose packed runtime parameters (§
// AffineMLPKokkosT::packed_runtime_parameters) are launch tensors here, and
// both stage structs are stage-scoped exactly like the radial and message
// families: the graph, the adjoints, and the per-walk scratch belong to the
// executor, never to the packet.
//
// Layout and addressing contract (all tensors contiguous, float32 unless the
// field says otherwise):
//
//   - `radial` is `edge * radial_dimension`, the per-edge radial/embedding
//     block the conditioner differentiates (`evaluate_conditioned`'s
//     dynamic input);
//   - `convolution_source_contributions` / `convolution_target_contributions`
//     are `type * contribution_dimension` tables added into the FIRST linear
//     layer's output (`value += source[row] + target[row]`), indexed by
//     `source_types[edge]` and by `node_types[target_indices[edge]]`. They are
//     forward-only constants of the model — the reverse computes no adjoint
//     for them, exactly like the oracle;
//   - `density_source_contributions` / `density_target_contributions` are the
//     same construction for the density network;
//   - `convolution_parameters` / `density_parameters` are the packed runtime
//     parameter arrays: per layer in program order, a linear layer stores its
//     row-major `[output, input]` weight then its bias, a layer norm its gamma
//     then its beta, a SiLU nothing (the monolith's
//     `packed_runtime_parameters` order, which the emitted body indexes with
//     literals);
//   - `edge_phi` is `edge * phi_dimension`: the conditioned prefix's output,
//     which the `m` stage consumes as the per-edge weights;
//   - `receiver_offsets` is the node-indexed CSR bounds array; the receivers a
//     launch owns are `active_receivers[0 .. active_receiver_count)`, and a
//     zero `active_receiver_count` means the receivers are the node ids (the
//     whole-graph launch), the same convention the message reverse uses for
//     its source-owner schedule;
//   - `edge_cutoff_scale` is the per-edge envelope the density term is scaled
//     by when the flags request it;
//   - forward overwrites `edge_phi` (one owner per edge) and accumulates into
//     `node_density` (executor zero-filled); reverse accumulates into
//     `radial_adjoint` and `edge_cutoff_scale_adjoint` (both zero-filled), and
//     RECOMPUTES the density network forward — there is no cross-stage tape
//     (ledger Ruling 15).
// ---------------------------------------------------------------------------

// Stage-argument flag bit 0: scale the density term by `edge_cutoff_scale`.
// The value is the plugin ABI's `APPLY_EDGE_CUTOFF_V3` bit, so a caller that
// already computes the plugin flags can pass them through unchanged.
#define SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1 1u

typedef struct SymmetrixMh1ConditioningForwardArgsV1 {
    uint32_t struct_size;
    uint32_t flags;
    int64_t num_nodes;
    int64_t num_edges;
    uint32_t active_receiver_count;
    uint32_t reserved;
    const int32_t* source_types;
    const int32_t* target_indices;
    const int32_t* node_types;
    const int32_t* active_receivers;
    const int32_t* receiver_offsets;
    const void* radial;
    const void* edge_cutoff_scale;
    const void* convolution_source_contributions;
    const void* convolution_target_contributions;
    const void* density_source_contributions;
    const void* density_target_contributions;
    const void* convolution_parameters;
    const void* density_parameters;
    void* edge_phi;
    void* node_density;
} SymmetrixMh1ConditioningForwardArgsV1;

typedef struct SymmetrixMh1ConditioningReverseArgsV1 {
    uint32_t struct_size;
    uint32_t flags;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* source_types;
    const int32_t* target_indices;
    const int32_t* node_types;
    const void* radial;
    const void* edge_cutoff_scale;
    const void* convolution_source_contributions;
    const void* convolution_target_contributions;
    const void* density_source_contributions;
    const void* density_target_contributions;
    const void* convolution_parameters;
    const void* density_parameters;
    const void* edge_phi_adjoint;
    const void* node_density_adjoint;
    void* radial_adjoint;
    void* edge_cutoff_scale_adjoint;
} SymmetrixMh1ConditioningReverseArgsV1;

// ---------------------------------------------------------------------------
// Node-program (`h`) stage launch structs (M3 Task 3).
//
// The stage is the monolith's per-layer node program tail — the v4 generated
// plugin's pre_forward + post_forward fused into one launch (mh1_jit_codegen
// `_render_node_phase_helpers`), and its post_reverse + pre_reverse likewise:
// linear_up + skip + the residual/linear_1 normalization seam + gate +
// linear_2 + the agnostic correlation-three product with its output linear.
// All six ir_mul linears are IN-SLOT inline path programs (M3 ledger Ruling
// 22): the v4 oracle computes them inside the node phases, the reverse
// adjoints flow through every one of them, and none is a library GEMM an
// executor interlude could own.
//
// Layout and addressing contract (all tensors contiguous, float32; per-node
// rows of the ir_mul feature layout, `offset + component * multiplicity +
// channel`):
//
//   - `layer_input` is `num_nodes * layer_input_width`: the layer's input
//     features (the skip linear's input and linear_up's input; the previous
//     layer's output, or the `e` interlude's embedding at layer 0);
//   - `messages` is `num_nodes * message_width` (linear_1's input, the `m`
//     stage's output);
//   - `node_density` is `num_nodes`: the densities the `c` stage accumulated;
//   - `linear_parameters` is one packed array per layer, offsets computed by
//     the renderer from the projected descriptors in the order [linear_up,
//     linear_res, skip, linear_1, linear_2, product_linear, alpha,
//     density_scale] (Ruling 23): per linear, its path weights row-major
//     (path order, `[input_multiplicity, output_multiplicity]`), then its
//     bias and output_mask in the v4 generated-helper parameter layout
//     (mul_ir per output block), then two runtime scalars. `linear_1`'s
//     weights and bias arrive pre-scaled by `1/alpha` and the second scalar
//     is the derived `beta/alpha` (M2.4 Task 4), so the body normalizes by
//     `1 + density_scale*density` and never loads beta;
//   - forward overwrites `layer_output` (`num_nodes * layer_output_width`,
//     the next layer's features / the readout input) and writes the retained
//     stage tensors `up` (`num_nodes * up_width`), `pre_gate`
//     (`num_nodes * linear_res_output_width`), and `interaction_output`
//     (`num_nodes * linear_2_output_width`) — executor chaining state, every
//     element has exactly one owner lane;
//   - `residual_output` is `num_nodes * linear_res_output_width`, the layer-1
//     forward's own residual GEMM row: `linear_res_gemm` stores its whole-node
//     product there while `pre_gate` still holds the bare `linear_1` product,
//     and the register-resident gate adds it last, unscaled, in the position
//     the old accumulate held. Layer 0 leaves it unused (its residual is the
//     reduced `h0_residual` slab) and binds null on every route;
//   - reverse consumes the seed `layer_output_adjoint` (the readout
//     artifact's seeding, scale applied by the seeder) plus the forward
//     seam state through `retained_pre_gate` and `retained_interaction_output`
//     (read-only rows of the widths above): the upstream A/X/Tg reuse. It
//     does NOT recompute the normalization seam, the gate, or linear_2; the
//     forward launch is the h stage's own tape. The reverse's adjoint rows
//     are node-major global storage on both targets; only the block-local
//     tiles and density path-value precompute are device-only. Because a
//     gated model has `beta == 0` (hence `density_scale == 0`), the
//     density-adjoint dot (and the device path-value precompute) runs only
//     when `density_scale != 0`; otherwise `density_adjoint` is written as
//     exact zero;
//     it overwrites `message_adjoint` (`num_nodes * message_width`) and
//     `density_adjoint` (`num_nodes`, consumed by the `c` reverse);
//     `previous_layer_adjoint` (`num_nodes * layer_input_width`, the skip
//     linear's input dimension — the adjoint wrt this layer's input, the
//     previous layer's output, Ruling 26) is the
//     v4 pre-reverse write: skip_reverse zeroes-then-accumulates it and
//     linear_up_reverse accumulates onto that, in that order; `up_adjoint`
//     (`num_nodes * up_width`) is the linear_res transpose's output. At
//     layer 0 the body neither reads nor writes `previous_layer_adjoint` nor
//     `up_adjoint` — the oracle computes no layer-0 up adjoint (both fields
//     exist in every struct so one shape serves all four stages).
// ---------------------------------------------------------------------------

typedef struct SymmetrixMh1NodeProgramForwardArgsV1 {
    uint32_t struct_size;
    uint32_t flags;
    int64_t num_nodes;
    uint32_t layer;
    uint32_t reserved;
    const void* layer_input;
    const void* messages;
    const void* node_density;
    const void* linear_parameters;
    // The exported species row for every node (both layers' product tree),
    // and the M2.1 layer-0 reduced residual slab. Layer 1 leaves only the
    // residual unused (the launcher requires it for layer 0 only).
    const int32_t* node_species;
    const void* h0_residual;
    int32_t h0_residual_width;
    int32_t reserved2;
    void* up;
    void* pre_gate;
    void* interaction_output;
    void* layer_output;
    void* gated;
    void* skip_block;
    void* contracted;
    void* residual_output;
    // Native product tree (descriptor 5): the raw `[species][num_m][channels]`
    // monomial weights the forward product phase reads, plus the shape the
    // launcher validates. The products/coefficients/basis plan and
    // `num_values` are compile-time in the rendered body. `node_species` is
    // the species row index for both layers on this route.
    const void* product_weights;
    int32_t product_num_m;
    int32_t product_channels;
    int32_t product_species;
    // Tiled forward rows (Task 3). The staged node tensors are l-major:
    // element (l, node, m, j) of a resident tensor lives at
    // `N*prefix_elems + (node*rows_per_node + m)*row_width + j`, so a tile of
    // rows [first, first + num_nodes) cannot be reached by offsetting the
    // base pointer alone. A tiled launch therefore passes the resident base
    // pointers unchanged and sets:
    //   tile_first        the tile's first row in every resident tensor,
    //   tile_node_stride  the resident tensors' prefix stride (the full
    //                     node count N; 0 in an untiled launch),
    //   tile_resident     bit 0: `pre_gate` and bit 1: `interaction_output`
    //                     are resident full-N (the node-state policy kept
    //                     them); a clear bit addresses the tile-sized
    //                     forward scratch at row 0 with `num_nodes` as the
    //                     stride.
    // An untiled launch leaves all three zero (the `{}` initializer), which
    // addresses every tensor at row 0 with `num_nodes` as the stride.
    int64_t tile_first;
    int64_t tile_node_stride;
    uint32_t tile_resident;
    uint32_t reserved3;
} SymmetrixMh1NodeProgramForwardArgsV1;

typedef struct SymmetrixMh1NodeProgramReverseArgsV1 {
    uint32_t struct_size;
    uint32_t flags;
    int64_t num_nodes;
    uint32_t layer;
    uint32_t reserved;
    const void* up;
    const void* messages;
    const void* node_density;
    const void* layer_output_adjoint;
    const void* linear_parameters;
    // The forward species row for every node. The product tree reads
    // `product_weights[species]` on both layers; `h0_residual` is the M2.1
    // layer-0 table (unused on layer 1).
    const int32_t* node_species;
    const void* h0_residual;
    int32_t h0_residual_width;
    int32_t reserved2;
    void* previous_layer_adjoint;
    void* message_adjoint;
    void* up_adjoint;
    void* density_adjoint;
    void* pre_gate_row;
    void* gated;
    void* interaction_row;
    void* pre_gate_adjoint;
    void* gated_adjoint;
    void* interaction_adjoint;
    void* contracted_adjoint;
    void* up_input_adjoint;
    void* density_path_values;
    // Read-only forward-retained seam state (the upstream A/X/Tg reuse). The
    // forward launch's `pre_gate` (residual + inverse-scaled linear_1) and
    // `interaction_output` (linear_2 of the gated pre_gate), each with the
    // forward ABI's row extent. The reverse consumes them instead of
    // recomputing the normalization seam, the gate, and linear_2; both are
    // required on every target.
    const void* retained_pre_gate;
    const void* retained_interaction_output;
    // Model-resident masked-transposed panels for the device reverse GEMMs.
    // Linear/path/component blocks follow the renderer's pack order; each
    // block is row-major [output_multiplicity][input_multiplicity]. Host
    // bodies do not read this trailing pointer.
    const void* prepared_reverse_weights;
    // The same raw `[species][num_m][channels]` monomial weights the forward
    // product phase reads. The reverse rebuilds the forward value tree from
    // the retained interaction row and then runs `tree_adjoint` into the
    // input adjoint; `node_species` selects the row.
    const void* product_weights;
    // Tiled reverse (Task 4). The tile's first receiver row and the resident
    // l-major tensors' full-N prefix stride; bit 0 `pre_gate` and bit 1
    // `interaction_output` are resident full-N (the node-state policy kept
    // them) and are read in place, while a clear bit recomputes that field
    // into the matching `tile_*` destination below. All zero in an untiled
    // launch, which addresses every tensor at row 0 with `num_nodes`.
    //
    // Tiled fold (Task 5): the h1 reverse artifact's fold twin takes the same
    // packet. `tile_first`/`tile_node_stride` name the tile's row span of the
    // resident fold tensors (the transpose's source and the correction, both
    // full-N prefix-major), and `tile_resident` stays zero because the fold's
    // join reads no seam. The transpose binds `up_adjoint` (the r reverse's
    // source adjoint) and `up_input_adjoint` (the correction); the join binds
    // `layer_output_adjoint` (the readout's layer-0 seeding),
    // `full_previous_layer_adjoint` (layer 1's previous-layer adjoint) and
    // `previous_layer_adjoint` (the seed layer 0 consumes), which it writes
    // as `(layer_output_adjoint + full_previous_layer_adjoint) +
    // up_input_adjoint` for the tile's rows.
    int64_t tile_first;
    int64_t tile_node_stride;
    uint32_t tile_resident;
    uint32_t reserved3;
    // Tile-local recompute destinations (mutable), bound when the matching
    // `tile_resident` bit is clear and null when the field is resident:
    // `tile_pre_gate` receives the rebuilt raw pre-gate row before the gate
    // rebuilds its scaled value there, `tile_interaction_output` the
    // `linear_2` replay, and `tile_residual_output` layer 1's `linear_res`
    // replay row.
    void* tile_pre_gate;
    void* tile_interaction_output;
    void* tile_residual_output;
    // The full-N resident adjoints increment 1's untiled fold
    // (`previous_layer_adjoint` for layer 1) and r reverse
    // (`message_adjoint`, `density_adjoint`) consume. A tiled launch produces
    // each tile's adjoints in tile scratch and gathers them here at the
    // tile's rows, so the downstream stages still see the full-N arrays they
    // read today. Null in an untiled launch.
    void* full_previous_layer_adjoint;
    void* full_message_adjoint;
    void* full_density_adjoint;
} SymmetrixMh1NodeProgramReverseArgsV1;

// ---------------------------------------------------------------------------
// Readout stage launch struct (M3 Task 4).
//
// The stage is the monolith's model-wide readout tail — per layer, the final
// linear (layer 0: `LinearReadoutBlock`; layer 1: the `NonLinearReadoutBlock`
// linear_1 -> silu -> linear_2 chain) evaluated over that layer's node state,
// the per-node contribution accumulated into the double energy accumulator
// (`mh1_seam_readout_accumulate`), and the adjoint seeding that starts the
// backward walk (`Readout::reverse`, mace_nonlinear_kokkos_impl.tpp:1239-1247,
// generated-helper spelling `_render_node_readout_helpers`). It is ONE
// artifact covering both layers' readout blocks plus the adjoint seeding —
// the sequence carries a single forward slot for it (M3 ledger Ruling 3) — so
// one struct serves the whole launch, with per-layer arrays sized by the
// declared layer count.
//
// Layout and addressing contract (all tensors contiguous, float32 unless the
// field says otherwise):
//
//   - `layer_output[l]` is `num_nodes * layer_output_width_l`: layer l's node
//     state (the h_l forward's output, the readout linear's input);
//   - `readout_parameters[l]` is layer l's packed COMPOSED table (M2.2):
//     layer 0 carries `q = readout_1_weights_for_M0` `[CN]`; layer 1 carries
//     `U^T` `[CN][H]`, `V^T` `[CN][H]`, `B` `[T][H]`, `w2` `[H]`, and the bare
//     SiLU constant `c` `[1]`, in that order. Every evaluation reads these
//     once; no composed table is rebuilt per evaluation;
//   - `node_species` is the exported species row for every node (int32), the
//     index into `B[species]`; required on every target;
//   - `energy_scale` is retained for ABI stability but the composed tables
//     already carry the model `scale` (in `q` and `w2`), so the forward
//     accumulates the UNSCALED per-node contribution and the seeding writes
//     the composed adjoint directly: `M0_adj_l0 += q + U^T g_z`,
//     `M1_adj = V^T g_z`;
//   - forward accumulates `+=` into `node_energies` (double, executor
//     zero-filled) and accumulates `+=` into `layer_output_adjoint[0]` (the
//     untouched M0 levels stay zero because the executor zero-fills the whole
//     arena) and assigns `layer_output_adjoint[1]` — every element has
//     exactly one owner lane, no atomics.
// ---------------------------------------------------------------------------

typedef struct SymmetrixMh1ReadoutArgsV1 {
    uint32_t struct_size;
    uint32_t flags; // reserved; must be zero
    int64_t num_nodes;
    uint32_t layer_count;
    uint32_t reserved;
    double energy_scale;
    const void* layer_output[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const void* readout_parameters[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    void* layer_output_adjoint[SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1];
    const int32_t* node_species;
    void* node_energies;
} SymmetrixMh1ReadoutArgsV1;

// The V2 readout binds only the first layer_count slots of the packet.
// V1 remains binary-compatible for two-interaction bundles.
typedef struct SymmetrixMh1ReadoutArgsV2 {
    uint32_t struct_size;
    uint32_t flags; // reserved; must be zero
    int64_t num_nodes;
    uint32_t layer_count;
    uint32_t reserved;
    double energy_scale;
    const void* layer_output[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const void* readout_parameters[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    void* layer_output_adjoint[SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2];
    const int32_t* node_species;
    void* node_energies;
} SymmetrixMh1ReadoutArgsV2;
