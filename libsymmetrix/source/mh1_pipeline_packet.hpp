#pragma once

// MH1 pipeline packet V1 (M2 Task 1): the per-pipeline launch packet for
// the MH-1 (MACE_Nonlinear UVU) model pipeline. It carries the per-layer
// node-program arenas (up/res/skip/linear_1/linear_2 weights, the alpha and
// derived beta/alpha normalization pair, gates) and the per-layer
// conditioning tables
// (conditioned_mlp / density_mlp factorizations) with extents declared by
// the v4 node-contract projection, never by literals. Storage semantics
// mirror the foundation packet: production fills data[] from member
// views, replay fills it from owned guarded allocations, and no native
// pointer is ever serialized.
//
// MH0 is untouched: this packet is separately versioned (V1) with its own
// identity, and no foundation ABI-4 identity, packet, cache key, or stage
// order is read or affected here.

#include "mh1_pipeline_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <variant>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace symmetrix::mh1_pipeline {

// Single native source of the MH1 pipeline packet identity. The Python
// side single-sources the same literal (symmetrix/mh1_pipeline_topology.py)
// and admission fails closed on drift, mirroring the ABI-4
// Python<->native literal enforcement.
inline constexpr std::string_view mh1_pipeline_identity_v1 =
    "symmetrix.mh1-pipeline/3";
inline constexpr std::uint32_t mh1_pipeline_abi_version_v1 =
    SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1;

// The v4 node contract fixes exactly two interaction layers; the count is
// a declared, admitted axis instead of a silent literal in extent
// arithmetic. It is the stage ABI's layer count: the packet's per-layer
// arrays and the stage-code packing must agree, or a stage artifact would
// address a layer the packet cannot hold.
inline constexpr std::size_t mh1_pipeline_layer_count =
    SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1;

inline constexpr std::size_t mh1_pipeline_layer_capacity =
    SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2;

inline constexpr std::string_view mh1_pipeline_identity_for(std::size_t layers)
{
    if (!layers || layers > mh1_pipeline_layer_capacity)
        throw std::invalid_argument("MH1 packet layers must be in [1, 3]");
    return layers == mh1_pipeline_layer_count ? mh1_pipeline_identity_v1
        : "symmetrix.mh1-pipeline/4";
}

static_assert(sizeof(SymmetrixMh1PipelineArgsV1::product_correlation)
        / sizeof(std::int32_t) == mh1_pipeline_layer_count,
    "MH1 packet per-layer arrays must hold the declared layer count.");

// Scalar width of the packet's arenas. The declared field table below is the
// float32 default (the FP32 pipeline's identity); a double-precision pipeline
// declares `float64` once for the whole packet in its storage record, because
// every arena of one pipeline carries the model's precision. The two never
// alias: the field type is part of the packet's validation and of the
// workspace's declared scalar width.
enum class Mh1PipelineFieldType { float32, float64 };

// Every named topology axis behind packet extents. Scalar axes are
// model-wide; the rest are per-layer arenas addressed by (axis, layer).
enum class Mh1PipelineAxis {
    layers = 0,
    types,
    channels,
    l_max,
    radial,
    edge_channels,
    product_tree_species,
    product_correlation,
    node_embedding,
    linear_up,
    linear_res,
    skip,
    linear_1,
    linear_2,
    product_linear,
    folded_correlation_coefficients,
    product_tree_weights,
    normalization_alpha_beta,
    gate_scalars,
    gate_channels,
    readout,
    conditioned_mlp,
    density_mlp,
};

// Dynamic packet fields owned or referenced by Mh1PipelinePacketStorage:
// one arena per node-program runtime pack segment and one per
// conditioning table. The layer-1 node embedding does not exist (the
// runtime embedding table is a layer-0 input), so the field list omits
// it; every other axis appears once per layer.
enum class Mh1PipelineDynamicField : std::size_t {
    layer_0_node_embedding = 0,
    layer_0_linear_up,
    layer_0_linear_res,
    layer_0_skip,
    layer_0_linear_1,
    layer_0_linear_2,
    layer_0_product_linear,
    layer_0_folded_correlation_coefficients,
    layer_0_product_tree_weights,
    layer_0_normalization_alpha_beta,
    layer_0_gate_scalars,
    layer_0_gate_channels,
    layer_0_readout,
    layer_0_conditioned_mlp,
    layer_0_density_mlp,
    layer_1_linear_up,
    layer_1_linear_res,
    layer_1_skip,
    layer_1_linear_1,
    layer_1_linear_2,
    layer_1_product_linear,
    layer_1_folded_correlation_coefficients,
    layer_1_product_tree_weights,
    layer_1_normalization_alpha_beta,
    layer_1_gate_scalars,
    layer_1_gate_channels,
    layer_1_readout,
    layer_1_conditioned_mlp,
    layer_1_density_mlp,
    layer_2_linear_up,
    layer_2_linear_res,
    layer_2_skip,
    layer_2_linear_1,
    layer_2_linear_2,
    layer_2_product_linear,
    layer_2_folded_correlation_coefficients,
    layer_2_product_tree_weights,
    layer_2_normalization_alpha_beta,
    layer_2_gate_scalars,
    layer_2_gate_channels,
    layer_2_readout,
    layer_2_conditioned_mlp,
    layer_2_density_mlp,
    count
};

struct Mh1PipelineFieldSpec {
    Mh1PipelineDynamicField field;
    const char* name;
    Mh1PipelineFieldType type;
    Mh1PipelineAxis axis;
    std::size_t layer;
};

inline constexpr std::array<Mh1PipelineFieldSpec, 43> mh1_pipeline_field_specs = {{
    {Mh1PipelineDynamicField::layer_0_node_embedding, "layer_0.node_embedding",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::node_embedding, 0},
    {Mh1PipelineDynamicField::layer_0_linear_up, "layer_0.linear_up",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_up, 0},
    {Mh1PipelineDynamicField::layer_0_linear_res, "layer_0.linear_res",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_res, 0},
    {Mh1PipelineDynamicField::layer_0_skip, "layer_0.skip",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::skip, 0},
    {Mh1PipelineDynamicField::layer_0_linear_1, "layer_0.linear_1",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_1, 0},
    {Mh1PipelineDynamicField::layer_0_linear_2, "layer_0.linear_2",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_2, 0},
    {Mh1PipelineDynamicField::layer_0_product_linear, "layer_0.product_linear",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::product_linear, 0},
    {Mh1PipelineDynamicField::layer_0_folded_correlation_coefficients,
     "layer_0.folded_correlation_coefficients", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::folded_correlation_coefficients, 0},
    {Mh1PipelineDynamicField::layer_0_product_tree_weights,
     "layer_0.product_tree_weights", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::product_tree_weights, 0},
    {Mh1PipelineDynamicField::layer_0_normalization_alpha_beta,
     "layer_0.normalization_alpha_beta", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::normalization_alpha_beta, 0},
    {Mh1PipelineDynamicField::layer_0_gate_scalars, "layer_0.gate_scalars",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_scalars, 0},
    {Mh1PipelineDynamicField::layer_0_gate_channels, "layer_0.gate_channels",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_channels, 0},
    {Mh1PipelineDynamicField::layer_0_readout, "layer_0.readout",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::readout, 0},
    {Mh1PipelineDynamicField::layer_0_conditioned_mlp, "layer_0.conditioned_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::conditioned_mlp, 0},
    {Mh1PipelineDynamicField::layer_0_density_mlp, "layer_0.density_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::density_mlp, 0},
    {Mh1PipelineDynamicField::layer_1_linear_up, "layer_1.linear_up",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_up, 1},
    {Mh1PipelineDynamicField::layer_1_linear_res, "layer_1.linear_res",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_res, 1},
    {Mh1PipelineDynamicField::layer_1_skip, "layer_1.skip",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::skip, 1},
    {Mh1PipelineDynamicField::layer_1_linear_1, "layer_1.linear_1",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_1, 1},
    {Mh1PipelineDynamicField::layer_1_linear_2, "layer_1.linear_2",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_2, 1},
    {Mh1PipelineDynamicField::layer_1_product_linear, "layer_1.product_linear",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::product_linear, 1},
    {Mh1PipelineDynamicField::layer_1_folded_correlation_coefficients,
     "layer_1.folded_correlation_coefficients", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::folded_correlation_coefficients, 1},
    {Mh1PipelineDynamicField::layer_1_product_tree_weights,
     "layer_1.product_tree_weights", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::product_tree_weights, 1},
    {Mh1PipelineDynamicField::layer_1_normalization_alpha_beta,
     "layer_1.normalization_alpha_beta", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::normalization_alpha_beta, 1},
    {Mh1PipelineDynamicField::layer_1_gate_scalars, "layer_1.gate_scalars",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_scalars, 1},
    {Mh1PipelineDynamicField::layer_1_gate_channels, "layer_1.gate_channels",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_channels, 1},
    {Mh1PipelineDynamicField::layer_1_readout, "layer_1.readout",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::readout, 1},
    {Mh1PipelineDynamicField::layer_1_conditioned_mlp, "layer_1.conditioned_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::conditioned_mlp, 1},
    {Mh1PipelineDynamicField::layer_1_density_mlp, "layer_1.density_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::density_mlp, 1},
    {Mh1PipelineDynamicField::layer_2_linear_up, "layer_2.linear_up",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_up, 2},
    {Mh1PipelineDynamicField::layer_2_linear_res, "layer_2.linear_res",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_res, 2},
    {Mh1PipelineDynamicField::layer_2_skip, "layer_2.skip",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::skip, 2},
    {Mh1PipelineDynamicField::layer_2_linear_1, "layer_2.linear_1",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_1, 2},
    {Mh1PipelineDynamicField::layer_2_linear_2, "layer_2.linear_2",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::linear_2, 2},
    {Mh1PipelineDynamicField::layer_2_product_linear, "layer_2.product_linear",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::product_linear, 2},
    {Mh1PipelineDynamicField::layer_2_folded_correlation_coefficients,
     "layer_2.folded_correlation_coefficients", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::folded_correlation_coefficients, 2},
    {Mh1PipelineDynamicField::layer_2_product_tree_weights,
     "layer_2.product_tree_weights", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::product_tree_weights, 2},
    {Mh1PipelineDynamicField::layer_2_normalization_alpha_beta,
     "layer_2.normalization_alpha_beta", Mh1PipelineFieldType::float32,
     Mh1PipelineAxis::normalization_alpha_beta, 2},
    {Mh1PipelineDynamicField::layer_2_gate_scalars, "layer_2.gate_scalars",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_scalars, 2},
    {Mh1PipelineDynamicField::layer_2_gate_channels, "layer_2.gate_channels",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::gate_channels, 2},
    {Mh1PipelineDynamicField::layer_2_readout, "layer_2.readout",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::readout, 2},
    {Mh1PipelineDynamicField::layer_2_conditioned_mlp, "layer_2.conditioned_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::conditioned_mlp, 2},
    {Mh1PipelineDynamicField::layer_2_density_mlp, "layer_2.density_mlp",
     Mh1PipelineFieldType::float32, Mh1PipelineAxis::density_mlp, 2},
}};

inline std::span<const Mh1PipelineFieldSpec> mh1_pipeline_fields(std::size_t layers)
{
    mh1_pipeline_identity_for(layers);
    return {mh1_pipeline_field_specs.data(), 1 + 14 * layers};
}

// Declared packet topology: every axis the v4 contract projection (or a
// bundle / loaded-model topology) declares. Admission compares three of
// these parameter by parameter and names the first mismatch with both
// values; storage validation resolves every field extent through here.
struct Mh1PipelineTopology {
    std::size_t layers = 0;
    std::size_t types = 0;
    // Node width (the layer's linear-up input) and UVU message width, per
    // layer. The packet's ABI struct keeps scalar maxima for the same axes;
    // these arrays are the declared per-layer values those maxima bound.
    std::array<std::size_t, mh1_pipeline_layer_capacity> channels{};
    std::size_t l_max = 0;
    std::size_t radial = 0;
    // Per-layer UVU message width. The declared packet JSON carries a scalar
    // maximum of this array; the array is what admission compares per layer.
    std::array<std::size_t, mh1_pipeline_layer_capacity> edge_channels{};
    // Species count of the raw product tree (descriptor 5). It sizes each
    // layer's `product_tree_weights` arena and is packet-global, not per-layer.
    std::size_t product_tree_species = 0;
    std::array<std::size_t, mh1_pipeline_layer_capacity> product_correlation{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> node_embedding{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> linear_up{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> linear_res{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> skip{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> linear_1{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> linear_2{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> product_linear{};
    std::array<std::size_t, mh1_pipeline_layer_capacity>
        folded_correlation_coefficients{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> product_tree_weights{};
    // alpha and the M2.4 fold's derived beta/alpha per layer: the
    // runtime-scalar pair of the linear-over-density normalization
    // (M2.4 Task 4; the axis keeps its historical name).
    std::array<std::size_t, mh1_pipeline_layer_capacity> normalization_alpha_beta{
        2, 2};
    std::array<std::size_t, mh1_pipeline_layer_capacity> gate_scalars{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> gate_channels{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> readout{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> conditioned_mlp{};
    std::array<std::size_t, mh1_pipeline_layer_capacity> density_mlp{};
};

const Mh1PipelineFieldSpec* mh1_pipeline_field_spec(std::string_view name);
std::size_t mh1_pipeline_field_index(std::string_view name);
const char* mh1_pipeline_field_name(std::size_t index);
std::size_t mh1_pipeline_field_type_size(Mh1PipelineFieldType type);
const char* mh1_pipeline_field_type_name(Mh1PipelineFieldType type);
const char* mh1_pipeline_axis_name(Mh1PipelineAxis axis);
bool mh1_pipeline_axis_is_scalar(Mh1PipelineAxis axis);

// Per-layer axis array of a topology (scalar axes have none).
const std::array<std::size_t, mh1_pipeline_layer_capacity>&
mh1_pipeline_layer_axis(
    const Mh1PipelineTopology& topology, Mh1PipelineAxis axis);

// Logical element count for a dynamic field at the declared topology.
// The extents come from the declared topology (packet storage scalars /
// projection), never from literals.
std::size_t mh1_pipeline_field_logical_elements(
    const Mh1PipelineFieldSpec& spec, const Mh1PipelineTopology& topology);

// Every dynamic packet arena behind one launch packet: production fills
// data[] from member views, replay from owned guarded allocations. No
// native pointer is ever serialized; capture records backing identity and
// offsets only. MH1 arenas are new capture surfaces: capture/replay stays
// disabled for them until the versioned semantic/physical contract
// controls land (angular-slabs-v1 semantics remain frozen to MH0).
struct Mh1PipelinePacketStorage {
    Mh1PipelineTopology topology;
    // Scalar width of every arena below. One pipeline is one precision; the
    // declared field table's `float32` is the FP32 default and a double
    // pipeline declares `float64` here, so a packet can never be read as the
    // other precision. The packaged ABI header keeps the FP32 `const float*`
    // spelling (the pinned FP32 generated bytes); an FP64 stage source
    // includes the precision-widened header, where these slots are
    // `const void*`, so both precisions address the same offsets.
    Mh1PipelineFieldType field_type = Mh1PipelineFieldType::float32;
    std::array<void*, static_cast<std::size_t>(Mh1PipelineDynamicField::count)>
        data{};
    std::array<std::size_t,
        static_cast<std::size_t>(Mh1PipelineDynamicField::count)>
        allocation_elements{};
};

// Scalar width of one storage record's arenas, from its declared field type.
std::size_t mh1_pipeline_storage_scalar_size(
    const Mh1PipelinePacketStorage& storage);

// Evaluator-owned fixed tables and scalars: the Bessel radial basis, the
// selected atomic energies, and the readout scale/shift. Replay
// revalidates identity and references the matching model's current views
// at every launch.
struct Mh1PipelineReadOnlyTables {
    const double* radial_basis = nullptr;
    const double* atomic_energies = nullptr;
    // Execution-space mirror of `atomic_energies` for a device walk's energy
    // tail (M7-A Task 7A); null on a host build, where the host pointer is the
    // launch-side pointer.
    const double* atomic_energies_device = nullptr;
    double cutoff = 0.0;
    double scale = 1.0;
    double shift = 0.0;
};

// `SymmetrixMh1PipelineArgsV1` itself lives in the packaged
// `mh1_pipeline_abi.h` (Task 3 relocation): the MH1 stage renderers inline
// that header into their rendered translation units, and the ABI header is
// the one place a C-compatible struct can be single-sourced for RTC
// inclusion. This packet owns the single mapping into it
// (`build_mh1_pipeline_packet`) and the extent arithmetic behind it.

// Validate storage extents against the declared topology: every field's
// allocation_elements must equal its logical extent at that topology and
// every non-empty arena must be backed by a pointer. Rejects
// descriptively, naming the field and both counts.
void validate_mh1_pipeline_storage(const Mh1PipelinePacketStorage& storage);

// The single packet-field mapping used by production and replay; every
// production packet flows through here after storage validation.
using Mh1PipelinePacket = std::variant<SymmetrixMh1PipelineArgsV1,
    SymmetrixMh1PipelineArgsV2>;
Mh1PipelinePacket build_mh1_pipeline_packet(
    const Mh1PipelinePacketStorage& storage,
    const Mh1PipelineReadOnlyTables& read_only_tables);

// Parse one declared topology (packet extents, bundle topology, or loaded
// model) from its projection JSON. The source name labels rejections.
// Fails closed on a missing/foreign identity literal.
Mh1PipelineTopology mh1_pipeline_topology_from_json(
    const nlohmann::json& declared, const std::string& source);

// Admission: validate packet extents against bundle topology and loaded
// model, parameter by parameter. Any mismatch — or a missing/foreign
// identity on any side — rejects with the parameter named and both
// values. Returns the admitted topology.
Mh1PipelineTopology admit_mh1_pipeline_packet(
    const nlohmann::json& packet_extents,
    const nlohmann::json& bundle_topology,
    const nlohmann::json& model_topology);

} // namespace symmetrix::mh1_pipeline
