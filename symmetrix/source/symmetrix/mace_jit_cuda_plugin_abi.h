#pragma once

#include <stdint.h>

#define SYMMETRIX_JIT_CUDA_PLUGIN_ABI_VERSION 3u
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define SYMMETRIX_JIT_CUDA_PLUGIN_BYTE_ORDER 0x04030201u
#else
#define SYMMETRIX_JIT_CUDA_PLUGIN_BYTE_ORDER 0x01020304u
#endif
#define SYMMETRIX_JIT_CUDA_PLUGIN_ABI_TAG \
    "symmetrix.jit.cuda-plugin/3"
#define SYMMETRIX_JIT_CUDA_PLUGIN_QUERY_SYMBOL \
    "symmetrix_jit_cuda_plugin_query_v1"
#define SYMMETRIX_JIT_CUDA_PLUGIN_ABI_VERSION_V2 4u
#define SYMMETRIX_JIT_CUDA_PLUGIN_ABI_TAG_V2 \
    "symmetrix.jit.cuda-plugin/4"
#define SYMMETRIX_JIT_CUDA_PLUGIN_QUERY_SYMBOL_V2 \
    "symmetrix_jit_cuda_plugin_query_v2"
#if defined(__unix__) || defined(__APPLE__)
#define SYMMETRIX_JIT_CUDA_PLUGIN_EXPORT \
    __attribute__((visibility("default")))
#else
#define SYMMETRIX_JIT_CUDA_PLUGIN_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum SymmetrixJitCudaPluginCapabilityV1 {
    SYMMETRIX_JIT_CUDA_R1_FORWARD_LAUNCH_V1 = 1u << 0,
    SYMMETRIX_JIT_CUDA_R1_COORDINATE_REVERSE_LAUNCH_V1 = 1u << 1,
};

typedef struct SymmetrixJitCudaRadialSplineV1 {
    uint32_t struct_size;
    uint32_t edge_types;
    uint32_t intervals;
    uint32_t functions;
    double h;
    double x0;
    const float* coefficients;
} SymmetrixJitCudaRadialSplineV1;

// Tensor pointers address contiguous row-major CUDA device storage. The
// argument structures themselves reside in host memory and are copied by value
// into each asynchronous kernel launch.
typedef struct SymmetrixJitCudaR1ForwardArgsV1 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV1 radial;
    const float* harmonics_values;
    const float* neighbor_features;
    float* output;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1ForwardArgsV1;

typedef struct SymmetrixJitCudaR1SourceArgsV1 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_types;
    const int32_t* source_offsets;
    const int32_t* source_edges;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV1 radial;
    const float* harmonics_values;
    const float* output_adjoint;
    float* source_adjoint;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1SourceArgsV1;

typedef struct SymmetrixJitCudaR1EdgeArgsV1 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const double* xyz;
    const double* radius;
    SymmetrixJitCudaRadialSplineV1 radial;
    const float* harmonics_values;
    const float* harmonics_gradients;
    const float* neighbor_features;
    const float* output_adjoint;
    double* directed_forces;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1EdgeArgsV1;

// `stream` is the opaque cudaStream_t used by the owning evaluator.
// Launch functions enqueue work, return the immediate numeric cudaError_t, and
// must not retain any argument or stream pointer.
typedef int32_t (*SymmetrixJitCudaR1ForwardLaunchV1)(
    const SymmetrixJitCudaR1ForwardArgsV1*, void*, int32_t);
typedef int32_t (*SymmetrixJitCudaR1CoordinateReverseLaunchV1)(
    const SymmetrixJitCudaR1SourceArgsV1*,
    const SymmetrixJitCudaR1EdgeArgsV1*,
    void*,
    int32_t);

typedef struct SymmetrixJitCudaPluginV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t pointer_size;
    uint32_t byte_order;
    uint32_t capabilities;
    uint32_t reserved;
    const char* abi_tag;
    const char* artifact_id;
    const char* contract_fingerprint;
    const char* semantic_fingerprint;
    const char* structure_fingerprint;
    int32_t channels;
    int32_t embedding;
    int32_t edge_l_max;
    int32_t source_l_max;
    int32_t target_compute_capability;
    int32_t forward_threads_per_block;
    int32_t source_threads_per_block;
    int32_t edge_threads_per_block;
    SymmetrixJitCudaR1ForwardLaunchV1 r1_forward_launch;
    SymmetrixJitCudaR1CoordinateReverseLaunchV1
        r1_coordinate_reverse_launch;
} SymmetrixJitCudaPluginV1;

typedef const SymmetrixJitCudaPluginV1*
    (*SymmetrixJitCudaPluginQueryV1)(void);

SYMMETRIX_JIT_CUDA_PLUGIN_EXPORT
const SymmetrixJitCudaPluginV1* symmetrix_jit_cuda_plugin_query_v1(void);

enum SymmetrixJitCudaScalarKindV2 {
    SYMMETRIX_JIT_CUDA_SCALAR_FLOAT32_V2 = 1u,
    SYMMETRIX_JIT_CUDA_SCALAR_FLOAT64_V2 = 2u,
};

enum SymmetrixJitCudaPluginCapabilityV2 {
    SYMMETRIX_JIT_CUDA_R1_FORWARD_LAUNCH_V2 = 1u << 0,
    SYMMETRIX_JIT_CUDA_R1_COORDINATE_REVERSE_LAUNCH_V2 = 1u << 1,
    SYMMETRIX_JIT_CUDA_R1_FUSED_REVERSE_LAUNCH_V2 = 1u << 2,
};

typedef struct SymmetrixJitCudaRadialSplineV2 {
    uint32_t struct_size;
    uint32_t edge_types;
    uint32_t intervals;
    uint32_t functions;
    double h;
    double x0;
    const void* coefficients;
} SymmetrixJitCudaRadialSplineV2;

// Additive prepared-edge packet.  V2 remains the generic launch contract;
// this packet is intentionally not accepted by a V2 launcher.  A loader may
// advertise the capability only after validating the complete prepared-edge
// schema and its schedule/contract identity.
enum SymmetrixJitCudaPreparedEdgeModeV3 {
    SYMMETRIX_JIT_CUDA_PREPARED_EDGE_NONE_V3 = 0u,
    SYMMETRIX_JIT_CUDA_PREPARED_EDGE_STAGED_REVERSE_V3 = 1u,
};

enum SymmetrixJitCudaPreparedReverseGradientModeV3 {
    SYMMETRIX_JIT_CUDA_PREPARED_REVERSE_RECOMPUTE_GRADIENTS_V3 = 0u,
    SYMMETRIX_JIT_CUDA_PREPARED_REVERSE_SUPPLIED_GRADIENTS_V3 = 1u,
};

typedef struct SymmetrixJitCudaR1PreparedEdgeMetaV3 {
    uint32_t struct_size;
    uint32_t mode;
    uint32_t tile_size;
    uint32_t subgroup_count;
    int64_t num_edges;
    const int32_t* active;
    const int32_t* pair_types;
    const int32_t* spline_intervals;
    const void* local_coordinates;
    const void* compact_direction;
    const void* harmonic_gradients;
    const char* contract_fingerprint;
    const char* schedule_identity;
} SymmetrixJitCudaR1PreparedEdgeMetaV3;

// Additive prepared standard-MACE R1 reverse packet.  The prepared pair IDs
// use the unordered lower-triangular convention: pair_types[e] is indexed by
// min(receiver_type, neighbor_type) and max(receiver_type, neighbor_type).
// This packet is a schema contract only; no V2 launcher accepts it.
typedef struct SymmetrixJitCudaR1PreparedReverseArgsV3 {
    uint32_t struct_size;
    uint32_t mode;
    uint32_t tile_size;
    uint32_t subgroup_count;
    uint32_t active_type_count;
    uint32_t coordinate_scalar_size;
    uint32_t coordinates_are_unit;
    uint32_t gradient_mode;
    int64_t num_nodes;
    int64_t num_edges;
    SymmetrixJitCudaRadialSplineV2 radial;
    const double* radius;
    const int32_t* source_offsets;
    const int32_t* source_edges;
    const int32_t* edge_receivers;
    const int32_t* active;
    const int32_t* prepared_pair_types;
    const int32_t* spline_intervals;
    const void* local_coordinates;
    const void* compact_direction;
    const void* harmonics_values;
    const void* harmonic_gradients;
    const void* neighbor_features;
    const void* output_adjoint;
    void* source_adjoint;
    double* directed_forces;
    const int32_t* edge_sources;
    const int32_t* receiver_pair_offsets;
    const int32_t* receiver_pair_edges;
    const char* contract_fingerprint;
    const char* schedule_identity;
} SymmetrixJitCudaR1PreparedReverseArgsV3;

typedef SymmetrixJitCudaR1PreparedReverseArgsV3
    SymmetrixJitCudaR1PreparedReversePacketV3;

enum SymmetrixJitCudaPluginCapabilityV3 {
    SYMMETRIX_JIT_CUDA_R1_PREPARED_EDGE_REVERSE_V3 = 1u << 3,
};

typedef struct SymmetrixJitCudaR1ForwardArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* neighbor_features;
    void* output;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1ForwardArgsV2;

typedef struct SymmetrixJitCudaR1SourceArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_types;
    const int32_t* source_offsets;
    const int32_t* source_edges;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* output_adjoint;
    void* source_adjoint;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1SourceArgsV2;

// Module-only experimental packets. They do not alter the shared-plugin ABI.
typedef struct SymmetrixJitCudaR1TiledForwardArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    uint32_t channel_begin;
    uint32_t channel_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* neighbor_features;
    void* output;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1TiledForwardArgsV2;

typedef struct SymmetrixJitCudaR1TiledSourceArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    uint32_t channel_begin;
    uint32_t channel_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_types;
    const int32_t* source_offsets;
    const int32_t* source_edges;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* output_adjoint;
    void* source_adjoint;
    double cutoff;
    int64_t source_owner_count;
    const int32_t* source_ids;
    const double* edge_weights;
} SymmetrixJitCudaR1TiledSourceArgsV2;

typedef struct SymmetrixJitCudaR1TiledEdgeArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    uint32_t coordinate_scalar_size;
    uint32_t coordinates_are_unit;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const void* xyz;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* harmonics_gradients;
    const void* neighbor_features;
    const void* output_adjoint;
    double* directed_forces;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1TiledEdgeArgsV2;

typedef struct SymmetrixJitCudaR1ProjectedForwardArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* type_to_active;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* neighbor_features;
    const void* projection_weights;
    void* output;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1ProjectedForwardArgsV2;

typedef struct SymmetrixJitCudaR1ProjectedReverseArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    uint32_t coordinate_scalar_size;
    uint32_t coordinates_are_unit;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* num_neigh;
    const int32_t* first_neigh;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* type_to_active;
    const void* xyz;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* harmonics_gradients;
    const void* neighbor_features;
    const void* output_adjoint;
    void* source_adjoint;
    double* directed_forces;
    const void* projection_weights;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1ProjectedReverseArgsV2;

typedef struct SymmetrixJitCudaR1EdgeArgsV2 {
    uint32_t struct_size;
    uint32_t active_type_count;
    uint32_t coordinate_scalar_size;
    uint32_t coordinates_are_unit;
    int64_t num_nodes;
    int64_t num_edges;
    const int32_t* node_types;
    const int32_t* neigh_indices;
    const int32_t* neigh_types;
    const int32_t* edge_receivers;
    const int32_t* type_to_active;
    const void* xyz;
    const double* radius;
    SymmetrixJitCudaRadialSplineV2 radial;
    const void* harmonics_values;
    const void* harmonics_gradients;
    const void* neighbor_features;
    const void* output_adjoint;
    double* directed_forces;
    double cutoff;
    const double* edge_weights;
} SymmetrixJitCudaR1EdgeArgsV2;

typedef int32_t (*SymmetrixJitCudaR1ForwardLaunchV2)(
    const SymmetrixJitCudaR1ForwardArgsV2*, void*, int32_t);
typedef int32_t (*SymmetrixJitCudaR1CoordinateReverseLaunchV2)(
    const SymmetrixJitCudaR1SourceArgsV2*,
    const SymmetrixJitCudaR1EdgeArgsV2*,
    void*,
    int32_t);

typedef struct SymmetrixJitCudaPluginV2 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t pointer_size;
    uint32_t byte_order;
    uint32_t capabilities;
    uint32_t scalar_kind;
    uint32_t scalar_size;
    uint32_t reserved;
    const char* abi_tag;
    const char* artifact_id;
    const char* contract_fingerprint;
    const char* semantic_fingerprint;
    const char* structure_fingerprint;
    int32_t channels;
    int32_t embedding;
    int32_t edge_l_max;
    int32_t source_l_max;
    int32_t target_compute_capability;
    int32_t forward_threads_per_block;
    int32_t source_threads_per_block;
    int32_t edge_threads_per_block;
    SymmetrixJitCudaR1ForwardLaunchV2 r1_forward_launch;
    SymmetrixJitCudaR1CoordinateReverseLaunchV2
        r1_coordinate_reverse_launch;
} SymmetrixJitCudaPluginV2;

typedef const SymmetrixJitCudaPluginV2*
    (*SymmetrixJitCudaPluginQueryV2)(void);

SYMMETRIX_JIT_CUDA_PLUGIN_EXPORT
const SymmetrixJitCudaPluginV2* symmetrix_jit_cuda_plugin_query_v2(void);

#ifdef __cplusplus
}
#endif
