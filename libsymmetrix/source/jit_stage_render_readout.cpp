// C++ port of the foundation readout renderers (M1 Tasks 6 + 10),
// mirroring symmetrix.foundation_pipeline_codegen.py:
//   _READOUT_BASELINE_TEMPLATE  (:323-377)   -> baseline device kernel
//   _READOUT_WARP_FLOAT_TEMPLATE (:552-618)  -> warp_float device kernel
//   _READOUT_WARP_DOUBLE_TEMPLATE (:465-550) -> warp_double device kernel
//   _READOUT_HOST_TEMPLATE      (:394-462)   -> baseline host body
//   _fill_readout_shape         (:282-316)   -> topology token fill
// The Python renderer was deleted at the M1 cutover; these digests are
// parity-pinned against its recorded output.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_m.hpp"

#include <string>

namespace symmetrix::render {
namespace {

// foundation_pipeline_codegen.py:282-316 (_fill_readout_shape). Token order
// matters: @@HIDDEN1@@ must resolve before @@HIDDEN@@ (substring).
std::string fill_readout_shape(
    const std::string& text, long long channels, long long hidden)
{
    long long tree;
    std::string tree_fill;
    long long warps;
    if (channels == 128) {
        tree = 128;
        warps = 4;
    } else {
        long long value = 1;
        // 1 << (channels-1).bit_length(): next power of two >= channels.
        while (value < channels)
            value <<= 1;
        tree = value;
        tree_fill = "    if (channel == 0)\n"
            "        for (int lane = " + std::to_string(channels)
            + "; lane < " + std::to_string(tree) + "; ++lane)\n"
            "            values[lane] = 0.0;\n";
        warps = (channels + 31) / 32;
    }
    // Each active lane handles one or more hidden activations, independent
    // of the number of channel warps contributing partial sums.
    std::string out = text;
    if (hidden > channels)
        out = replace_all(out, "if (channel < @@HIDDEN@@) {",
            "for (int channel = threadIdx.x; channel < @@HIDDEN@@; "
            "channel += @@CHANNELS@@) {");
    out = replace_all(out, "@@CHANNELS@@", std::to_string(channels));
    out = replace_all(out, "@@THREADS@@", channel_launch_bound(channels));
    out = replace_all(out, "@@TREEFILL@@", tree_fill);
    out = replace_all(out, "@@TREEWIDTH@@", std::to_string(tree >> 1));
    out = replace_all(out, "@@TREE@@", std::to_string(tree));
    out = replace_all(out, "@@WARPS@@", std::to_string(warps));
    out = replace_all(out, "@@HIDDEN1@@", std::to_string(hidden + 1));
    out = replace_all(out, "@@HIDDEN@@", std::to_string(hidden));
    return out;
}

constexpr const char* kReadoutBaselineTemplate = R"SOURCE(
extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_readout(SymmetrixFoundationPipelineArgsV1 packet)
{
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);
    if (row >= packet.row_begin + packet.row_count
        || channel >= @@CHANNELS@@) return;
    const int node = packet.row_to_node[row];
    const int species = packet.node_types[node];
    // Alchemical node weight (a null field binds unity): scales the
    // complete node energy and both adjoint seeds, as whole-module
    // compute_readout_2 does.
    const double node_weight = packet.node_weights != nullptr
        ? packet.node_weights[row] : 1.0;
    // Folded H2 / first readout map: [hidden, input-channel].
    // Hidden preactivation is a channel dot, not an elementwise activation.
    __shared__ double values[@@TREE@@];
    __shared__ double derivatives[@@HIDDEN@@];
    values[channel] = packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@ + channel]
        * static_cast<double>(packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
@@TREEFILL@@    __syncthreads();
    for (int width = @@TREEWIDTH@@; width > 0; width >>= 1) {
        if (channel < width) values[channel] += values[channel + width];
        __syncthreads();
    }
    double energy = channel == 0 ? values[0] : 0.0;
    __syncthreads();
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden) {
        values[channel] = static_cast<double>(packet.readout_m1[hidden * @@CHANNELS@@ + channel])
            * packet.m1[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]
            + static_cast<double>(packet.readout_hidden_m0[
                (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel])
            * packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel];
        __syncthreads();
        for (int width = @@TREEWIDTH@@; width > 0; width >>= 1) {
            if (channel < width) values[channel] += values[channel + width];
            __syncthreads();
        }
        if (channel == 0) {
            const double preactivation = values[0] + packet.readout_bias[hidden];
            const double sigmoid = 1.0 / (1.0 + exp(-preactivation));
            const double weight = packet.readout_scale * packet.readout_last[hidden];
            energy += weight * preactivation * sigmoid;
            derivatives[hidden] = weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid));
        }
        __syncthreads();
    }
    double adjoint = 0.0;
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        adjoint += derivatives[hidden] * packet.readout_m1[hidden * @@CHANNELS@@ + channel];
    packet.m1_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = static_cast<float>(node_weight*adjoint);
    double scalar_adjoint = packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@ + channel];
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        scalar_adjoint += derivatives[hidden] * packet.readout_hidden_m0[
            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel];
    packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = static_cast<float>(node_weight*scalar_adjoint);
    if (channel == 0) {
        packet.node_energies[node] += energy + packet.atomic_energies[species];
        if (packet.node_weights != nullptr)
            packet.node_energies[node] *= node_weight;
    }
}
)SOURCE";

constexpr const char* kReadoutWarpFloatTemplate = R"SOURCE(
__device__ __forceinline__ float pipeline_warp_sum(float value)
{
    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(mask, value, offset);
    return value;
}

extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_readout(SymmetrixFoundationPipelineArgsV1 packet)
{
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);
    if (row >= packet.row_begin + packet.row_count
        || channel >= @@CHANNELS@@) return;
    const int node = packet.row_to_node[row];
    const int species = packet.node_types[node];
@@WEIGHT@@    __shared__ float part[@@HIDDEN1@@][@@WARPS@@];
    __shared__ float derivatives[@@HIDDEN@@];
    const float h1 = static_cast<float>(packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
    const float m1 = static_cast<float>(packet.m1[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
    for (int hidden = 0; hidden <= @@HIDDEN@@; ++hidden) {
        float contribution;
        if (hidden < @@HIDDEN@@) {
            contribution = h1 * static_cast<float>(packet.readout_hidden_m0[
                (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel])
                + m1 * static_cast<float>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
        } else {
            contribution = h1 * static_cast<float>(packet.readout_m0[
                static_cast<long long>(species) * @@CHANNELS@@ + channel]);
        }
        const float total = pipeline_warp_sum(contribution);
        if ((channel & 31) == 0) part[hidden][channel >> 5] = total;
    }
    __syncthreads();
    if (channel < @@HIDDEN@@) {
        const float scale = static_cast<float>(packet.readout_scale);
        float preactivation = static_cast<float>(packet.readout_bias[channel]);
        for (int q = 0; q < @@WARPS@@; ++q) preactivation += part[channel][q];
        const float sigmoid = 1.0f / (1.0f + expf(-preactivation));
        part[channel][0] = scale * preactivation * sigmoid;
        derivatives[channel] = static_cast<float>(packet.readout_last[channel])
            * scale * sigmoid * (1.0f + preactivation * (1.0f - sigmoid));
    }
    __syncthreads();
    if (channel == 0) {
@@ENERGY@@        packet.node_energies[node] += energy;
        if (packet.node_weights != nullptr)
            packet.node_energies[node] *= node_weight;
    }
    float adjoint = 0.0f;
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        adjoint += derivatives[hidden] * static_cast<float>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
    packet.m1_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = @@ADJOINT@@;
    float scalar_adjoint = static_cast<float>(packet.readout_m0[
        static_cast<long long>(species) * @@CHANNELS@@ + channel]);
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        scalar_adjoint += derivatives[hidden] * static_cast<float>(packet.readout_hidden_m0[
            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel]);
    packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = @@SCALAR_ADJOINT@@;
}
)SOURCE";

constexpr const char* kReadoutWarpDoubleTemplate = R"SOURCE(
__device__ __forceinline__ double pipeline_warp_sum(double value)
{
    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(mask, value, offset);
    return value;
}

extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_readout(SymmetrixFoundationPipelineArgsV1 packet)
{
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);
    if (row >= packet.row_begin + packet.row_count
        || channel >= @@CHANNELS@@) return;
    const int node = packet.row_to_node[row];
    const int species = packet.node_types[node];
    const double node_weight = packet.node_weights != nullptr
        ? packet.node_weights[row] : 1.0;
    // One row per block with four warps: each of the 17 reductions owns a
    // disjoint part[hidden][warp] slot, so one barrier orders every reduction
    // before the activation distribution and a second orders the activation
    // writes before the energy/adjoint readers.
    __shared__ double part[@@HIDDEN1@@][@@WARPS@@];
    __shared__ double derivatives[@@HIDDEN@@];
    const double h1 = static_cast<double>(packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
    const double m1 = static_cast<double>(packet.m1[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
    for (int hidden = 0; hidden <= @@HIDDEN@@; ++hidden) {
        double contribution;
        if (hidden < @@HIDDEN@@) {
            contribution = h1 * static_cast<double>(packet.readout_hidden_m0[
                (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel])
                + m1 * static_cast<double>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
        } else {
            contribution = h1 * static_cast<double>(packet.readout_m0[
                static_cast<long long>(species) * @@CHANNELS@@ + channel]);
        }
        const double total = pipeline_warp_sum(contribution);
        if ((channel & 31) == 0) part[hidden][channel >> 5] = total;
    }
    __syncthreads();
    if (channel < @@HIDDEN@@) {
        double preactivation = packet.readout_bias[channel];
        for (int q = 0; q < @@WARPS@@; ++q) preactivation += part[channel][q];
        const double sigmoid = 1.0 / (1.0 + exp(-preactivation));
        const double weight = packet.readout_scale * packet.readout_last[channel];
        part[channel][0] = weight * preactivation * sigmoid;
        derivatives[channel] = weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid));
    }
    __syncthreads();
    if (channel == 0) {
        double energy = 0.0;
        for (int q = 0; q < @@WARPS@@; ++q) energy += part[@@HIDDEN@@][q];
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden) energy += part[hidden][0];
        packet.node_energies[node] += energy + packet.atomic_energies[species];
        if (packet.node_weights != nullptr)
            packet.node_energies[node] *= node_weight;
    }
    double adjoint = 0.0;
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        adjoint += derivatives[hidden] * packet.readout_m1[hidden * @@CHANNELS@@ + channel];
    packet.m1_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = static_cast<float>(node_weight*adjoint);
    double scalar_adjoint = packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@ + channel];
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        scalar_adjoint += derivatives[hidden] * packet.readout_hidden_m0[
            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel];
    packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = static_cast<float>(node_weight*scalar_adjoint);
}
)SOURCE";

constexpr const char* kReadoutHostTemplate = R"SOURCE(
#include <cmath>

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    #pragma omp parallel for schedule(static)
    for (int row = packet.row_begin;
        row < packet.row_begin + packet.row_count; ++row) {
        const int node = packet.row_to_node[row];
        const int species = packet.node_types[node];
        const double node_weight = packet.node_weights != nullptr
            ? packet.node_weights[row] : 1.0;
        double values[@@CHANNELS@@];
        double derivatives[@@HIDDEN@@];
        for (int channel = 0; channel < @@CHANNELS@@; ++channel)
            values[channel] = static_cast<double>(
                packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@ + channel])
                * static_cast<double>(
                    packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
        double energy = 0.0;
        for (int channel = 0; channel < @@CHANNELS@@; ++channel)
            energy += values[channel];
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden) {
            for (int channel = 0; channel < @@CHANNELS@@; ++channel)
                values[channel]
                    = static_cast<double>(packet.readout_m1[hidden * @@CHANNELS@@ + channel])
                        * static_cast<double>(
                            packet.m1[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel])
                        + static_cast<double>(packet.readout_hidden_m0[
                            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@
                                + channel])
                            * static_cast<double>(
                                packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@
                                    + channel]);
            double sum = 0.0;
            for (int channel = 0; channel < @@CHANNELS@@; ++channel)
                sum += values[channel];
            const double preactivation = sum + packet.readout_bias[hidden];
            const double sigmoid = 1.0 / (1.0 + exp(-preactivation));
            const double weight
                = packet.readout_scale * packet.readout_last[hidden];
            energy += weight * preactivation * sigmoid;
            derivatives[hidden]
                = weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid));
        }
        for (int channel = 0; channel < @@CHANNELS@@; ++channel) {
            double adjoint = 0.0;
            for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
                adjoint += derivatives[hidden]
                    * static_cast<double>(
                        packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
            packet.m1_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]
                = static_cast<float>(node_weight*adjoint);
        }
        for (int channel = 0; channel < @@CHANNELS@@; ++channel) {
            double scalar_adjoint = static_cast<double>(
                packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@
                    + channel]);
            for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
                scalar_adjoint += derivatives[hidden]
                    * static_cast<double>(packet.readout_hidden_m0[
                        (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@
                            + channel]);
            packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]
                = static_cast<float>(node_weight*scalar_adjoint);
        }
        packet.node_energies[node] += energy + packet.atomic_energies[species];
        if (packet.node_weights != nullptr)
            packet.node_energies[node] *= node_weight;
    }
}
)SOURCE";

} // namespace

// Python: render_foundation_pipeline_readout_kernel(variant, channels,
// hidden) (foundation_pipeline_codegen.py:855-876) plus the hidden guard.
std::string render_readout_kernel(
    const std::string& variant, long long channels, long long hidden,
    bool soft_fp64)
{
    if (hidden < 1)
        reject(
            "readout hidden must be a positive integer, got "
            + std::to_string(hidden));
    validate_stage_channels(channels, variant);
    if (variant == "baseline")
        return fill_readout_shape(
            kReadoutBaselineTemplate, channels, hidden);
    if (variant == "warp_double")
        return fill_readout_shape(
            kReadoutWarpDoubleTemplate, channels, hidden);
    if (variant == "warp_float") {
        // Keep the original double weight and accumulation on targets
        // with native FP64, including CUDA.
        std::string source = replace_all(kReadoutWarpFloatTemplate, "@@WEIGHT@@",
            soft_fp64 ? R"SOURCE(    const float node_weight_f = packet.node_weights != nullptr
        ? static_cast<float>(packet.node_weights[row]) : 1.0f;
)SOURCE" : R"SOURCE(    const double node_weight = packet.node_weights != nullptr
        ? packet.node_weights[row] : 1.0;
)SOURCE");
        source = replace_all(source, "@@ENERGY@@",
            soft_fp64 ? R"SOURCE(        const double node_weight = packet.node_weights != nullptr
            ? packet.node_weights[row] : 1.0;
        float delta_energy = 0.0f;
        for (int q = 0; q < @@WARPS@@; ++q)
            delta_energy += part[@@HIDDEN@@][q];
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
            delta_energy += static_cast<float>(packet.readout_last[hidden])
                * part[hidden][0];
        const double energy = packet.atomic_energies[species]
            + static_cast<double>(delta_energy);
)SOURCE" : R"SOURCE(        double energy = packet.atomic_energies[species];
        for (int q = 0; q < @@WARPS@@; ++q)
            energy += static_cast<double>(part[@@HIDDEN@@][q]);
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
            energy += static_cast<double>(
                static_cast<float>(packet.readout_last[hidden]))
                * static_cast<double>(part[hidden][0]);
)SOURCE");
        source = replace_all(source, "@@ADJOINT@@", soft_fp64
            ? "node_weight_f * adjoint" : "static_cast<float>(node_weight*adjoint)");
        source = replace_all(source, "@@SCALAR_ADJOINT@@", soft_fp64
            ? "node_weight_f * scalar_adjoint"
            : "static_cast<float>(node_weight*scalar_adjoint)");
        return fill_readout_shape(source, channels, hidden);
    }
    reject("unknown readout variant '" + variant + "'");
}

// Python: render_foundation_pipeline_readout_host(channels, hidden)
// (foundation_pipeline_codegen.py:380-391).
std::string render_readout_host(long long channels, long long hidden)
{
    return fill_readout_shape(kReadoutHostTemplate, channels, hidden);
}

std::string render_single_layer_readout_kernel(
    const nlohmann::json& model, const std::string& variant,
    long long channels, long long hidden, bool fp64)
{
    if (variant != "warp_float")
        reject("single-layer device readout requires the warp_float variant");
    const auto arithmetic = render_m1_readout_arithmetic(model, "    ", fp64);
    constexpr const char* source_template = R"SOURCE(
__device__ __forceinline__ float pipeline_warp_sum(float value)
{
    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(mask, value, offset);
    return value;
}

extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_readout(SymmetrixFoundationPipelineArgsV1 packet)
{
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);
    if (row >= packet.row_begin + packet.row_count
        || channel >= @@CHANNELS@@) return;
    const int node = packet.row_to_node[row];
    const int species = packet.node_types[node];
    const float* weights = packet.m1_weights;
    float values[@@VALUES@@] = {};
    float adjoints[@@VALUES@@] = {};
    for (int component = 0; component < @@INPUTS@@; ++component)
        values[component] = static_cast<float>(packet.h1[
            pipeline_component_offset_v1(packet, row, component, channel)]);
@@FORWARD@@
    float result[@@OUTPUTS@@] = {};
@@WEIGHTED_FORWARD@@
    const float m1 = result[0];
    __shared__ float part[@@HIDDEN1@@][@@WARPS@@];
    __shared__ float derivatives[@@HIDDEN@@];
    const float h1 = static_cast<float>(packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
    for (int hidden = 0; hidden <= @@HIDDEN@@; ++hidden) {
        float contribution;
        if (hidden < @@HIDDEN@@) {
            contribution = h1 * static_cast<float>(packet.readout_hidden_m0[
                (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel])
                + m1 * static_cast<float>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
        } else {
            contribution = h1 * static_cast<float>(packet.readout_m0[
                static_cast<long long>(species) * @@CHANNELS@@ + channel]);
        }
        const float total = pipeline_warp_sum(contribution);
        if ((channel & 31) == 0) part[hidden][channel >> 5] = total;
    }
    __syncthreads();
    if (channel < @@HIDDEN@@) {
        const float scale = static_cast<float>(packet.readout_scale);
        float preactivation = static_cast<float>(packet.readout_bias[channel]);
        for (int q = 0; q < @@WARPS@@; ++q) preactivation += part[channel][q];
        const float sigmoid = 1.0f / (1.0f + expf(-preactivation));
        part[channel][0] = scale * preactivation * sigmoid;
        derivatives[channel] = static_cast<float>(packet.readout_last[channel])
            * scale * sigmoid * (1.0f + preactivation * (1.0f - sigmoid));
    }
    __syncthreads();
    if (channel == 0) {
        double energy = packet.atomic_energies[species];
        for (int q = 0; q < @@WARPS@@; ++q)
            energy += static_cast<double>(part[@@HIDDEN@@][q]);
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
            energy += static_cast<double>(
                static_cast<float>(packet.readout_last[hidden]))
                * static_cast<double>(part[hidden][0]);
        packet.node_energies[node] += energy;
    }
    float adjoint = 0.0f;
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        adjoint += derivatives[hidden] * static_cast<float>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
    float result_adj[@@OUTPUTS@@] = {};
    result_adj[0] = adjoint;
@@WEIGHTED_REVERSE@@
@@REVERSE@@
    for (int component = 0; component < @@INPUTS@@; ++component)
        packet.h1_adj[pipeline_component_offset_v1(packet, row, component, channel)]
            = adjoints[component];
    float scalar_adjoint = static_cast<float>(packet.readout_m0[
        static_cast<long long>(species) * @@CHANNELS@@ + channel]);
    for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
        scalar_adjoint += derivatives[hidden] * static_cast<float>(packet.readout_hidden_m0[
            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@ + channel]);
    packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel] = scalar_adjoint;
}
)SOURCE";
    std::string out = fill_readout_shape(source_template, channels, hidden);
    out = replace_all(out, "@@VALUES@@", std::to_string(arithmetic.value_count));
    out = replace_all(out, "@@INPUTS@@", std::to_string(arithmetic.input_components));
    out = replace_all(out, "@@OUTPUTS@@", std::to_string(arithmetic.output_components));
    out = replace_all(out, "@@FORWARD@@", arithmetic.forward);
    out = replace_all(out, "@@WEIGHTED_FORWARD@@", arithmetic.weighted_forward);
    out = replace_all(out, "@@WEIGHTED_REVERSE@@", arithmetic.weighted_reverse);
    out = replace_all(out, "@@REVERSE@@", arithmetic.reverse);
    return out;
}

std::string render_single_layer_readout_host(
    const nlohmann::json& model, long long channels, long long hidden, bool fp64)
{
    const auto arithmetic = render_m1_readout_arithmetic(model, "                ", fp64);
    constexpr const char* source_template = R"SOURCE(
#include <cmath>

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    #pragma omp parallel for schedule(static)
    for (int row = packet.row_begin;
        row < packet.row_begin + packet.row_count; ++row) {
        const int node = packet.row_to_node[row];
        const int species = packet.node_types[node];
        float m1_values[@@CHANNELS@@];
        for (int channel = 0; channel < @@CHANNELS@@; ++channel) {
            const float* weights = packet.m1_weights;
            float values[@@VALUES@@] = {};
            for (int component = 0; component < @@INPUTS@@; ++component)
                values[component] = static_cast<float>(packet.h1[
                    pipeline_component_offset_v1(packet, row, component, channel)]);
@@FORWARD@@
            float result[@@OUTPUTS@@] = {};
@@WEIGHTED_FORWARD@@
            m1_values[channel] = result[0];
        }
        double readout_values[@@CHANNELS@@];
        double derivatives[@@HIDDEN@@];
        for (int channel = 0; channel < @@CHANNELS@@; ++channel)
            readout_values[channel] = static_cast<double>(
                packet.readout_m0[static_cast<long long>(species) * @@CHANNELS@@ + channel])
                * static_cast<double>(
                    packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
        double energy = 0.0;
        for (int channel = 0; channel < @@CHANNELS@@; ++channel)
            energy += readout_values[channel];
        for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden) {
            for (int channel = 0; channel < @@CHANNELS@@; ++channel)
                readout_values[channel]
                    = static_cast<double>(packet.readout_m1[hidden * @@CHANNELS@@ + channel])
                        * static_cast<double>(m1_values[channel])
                        + static_cast<double>(packet.readout_hidden_m0[
                            (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@
                                + channel])
                            * static_cast<double>(
                                packet.m0[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]);
            double sum = 0.0;
            for (int channel = 0; channel < @@CHANNELS@@; ++channel)
                sum += readout_values[channel];
            const double preactivation = sum + packet.readout_bias[hidden];
            const double sigmoid = 1.0 / (1.0 + exp(-preactivation));
            const double weight = packet.readout_scale * packet.readout_last[hidden];
            energy += weight * preactivation * sigmoid;
            derivatives[hidden]
                = weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid));
        }
        for (int channel = 0; channel < @@CHANNELS@@; ++channel) {
            const float* weights = packet.m1_weights;
            float values[@@VALUES@@] = {};
            float adjoints[@@VALUES@@] = {};
            for (int component = 0; component < @@INPUTS@@; ++component)
                values[component] = static_cast<float>(packet.h1[
                    pipeline_component_offset_v1(packet, row, component, channel)]);
@@FORWARD@@
            double adjoint = 0.0;
            for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
                adjoint += derivatives[hidden]
                    * static_cast<double>(packet.readout_m1[hidden * @@CHANNELS@@ + channel]);
            float result_adj[@@OUTPUTS@@] = {};
            result_adj[0] = static_cast<float>(adjoint);
@@WEIGHTED_REVERSE@@
@@REVERSE@@
            for (int component = 0; component < @@INPUTS@@; ++component)
                packet.h1_adj[pipeline_component_offset_v1(packet, row, component, channel)]
                    = adjoints[component];
            double scalar_adjoint = static_cast<double>(packet.readout_m0[
                static_cast<long long>(species) * @@CHANNELS@@ + channel]);
            for (int hidden = 0; hidden < @@HIDDEN@@; ++hidden)
                scalar_adjoint += derivatives[hidden]
                    * static_cast<double>(packet.readout_hidden_m0[
                        (static_cast<long long>(species) * @@HIDDEN@@ + hidden) * @@CHANNELS@@
                            + channel]);
            packet.m0_scalar_adj[static_cast<long long>(row - packet.slab_row_begin) * @@CHANNELS@@ + channel]
                = static_cast<float>(scalar_adjoint);
        }
        packet.node_energies[node] += energy + packet.atomic_energies[species];
    }
}
)SOURCE";
    std::string out = fill_readout_shape(source_template, channels, hidden);
    out = replace_all(out, "@@VALUES@@", std::to_string(arithmetic.value_count));
    out = replace_all(out, "@@INPUTS@@", std::to_string(arithmetic.input_components));
    out = replace_all(out, "@@OUTPUTS@@", std::to_string(arithmetic.output_components));
    out = replace_all(out, "@@FORWARD@@", arithmetic.forward);
    out = replace_all(out, "@@WEIGHTED_FORWARD@@", arithmetic.weighted_forward);
    out = replace_all(out, "@@WEIGHTED_REVERSE@@", arithmetic.weighted_reverse);
    out = replace_all(out, "@@REVERSE@@", arithmetic.reverse);
    return out;
}

} // namespace symmetrix::render
