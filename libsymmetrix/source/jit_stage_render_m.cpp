// C++ port of the M stages of symmetrix.foundation_pipeline_codegen
// (M1 Task 7). Mirrors the Python renderer exactly: the same straight-line
// product order (forward order, reversed pairs for the adjoints), the same
// weight-row mixes, the same variant-dependent reduction staging (including
// the Task-3 pad-to-next-pow2 zero-filled trees and one-slot-per-live-warp
// warp sums away from C128), and the same %.9g coefficient literals. The
// Python renderer stays the production path and the numerical oracle; this
// port exists for the unified C++ render stage (Task 10 cutover).
//
// Ported source: foundation_pipeline_codegen.py:10-17 (_float_literal),
// :54-158 (_m_reverse_reduction), :161-279 (_render_stage),
// :621-643 (render_pipeline_addressing), :675-708 (render_m_stage_kernels),
// :711-852 (render_m_stage_kernels_host).
//
// Products/coefficients/basis come from the foundation payload exactly as
// the Python renderer reads them from the validated payload tables (the
// model embeds them as plain JSON lists; the full contract validation
// stays on the Python admission path, mirroring the Task-6 readout port).

#include "jit_stage_render_m.hpp"

#include "jit_stage_render_common.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace symmetrix::render {
namespace {

// foundation_pipeline_codegen.py:10-17 (_float_literal).
std::string float_literal(double number, bool fp64)
{
    if (!std::isfinite(number))
        reject("foundation coefficient must be finite");
    char buffer[64];
    // Scalar spelling can strip a suffix, but cannot restore digits
    // lost when the product coefficient was printed.
    std::snprintf(buffer, sizeof(buffer), fp64 ? "%.17g" : "%.9g", number);
    std::string text(buffer);
    if (text.find('.') == std::string::npos
        && text.find('e') == std::string::npos)
        text += ".0";
    return text + "f";
}

// Python float() over a JSON value (numbers convert, booleans are ints in
// Python, strings parse when fully consumed).
double python_float(const nlohmann::json& value)
{
    if (value.is_number())
        return value.get<double>();
    if (value.is_boolean())
        return value.get<bool>() ? 1.0 : 0.0;
    if (value.is_string()) {
        const std::string& text = value.get_ref<const std::string&>();
        errno = 0;
        char* end = nullptr;
        const double parsed = std::strtod(text.c_str(), &end);
        if (!text.empty() && static_cast<std::size_t>(end - text.c_str())
                == text.size())
            return parsed;
        reject("could not convert string to float: " + text);
    }
    reject(
        "float() argument must be a string or a real number, not "
        + value.dump());
}

struct MStagePart {
    std::string label; // "M0" / "M1" (payload stage key)
    std::string name; // "m0" / "m1" (kernel/table suffix)
    long long density = 0;
    std::string direction; // "forward" / "reverse"
};

// foundation_pipeline_codegen.py:675-680 (_M_STAGE_PARTS) plus the two
// unknown-stage rejections (:693-695, :728-731).
MStagePart m_stage_part(const std::string& stage)
{
    if (stage == "m0_forward")
        return {"M0", "m0", 0, "forward"};
    if (stage == "m0_reverse")
        return {"M0", "m0", 0, "reverse"};
    if (stage == "m1_forward")
        return {"M1", "m1", 1, "forward"};
    if (stage == "m1_reverse")
        return {"M1", "m1", 1, "reverse"};
    reject("unknown M stage '" + stage + "'");
}

// One stage's payload tables (products/coefficients/basis), read with the
// same int()/float() coercions the Python renderer applies to the
// validated payload.
struct MStageData {
    long long ninput = 0;
    long long noutput = 0;
    long long nvalues = 0;
    std::vector<std::array<long long, 3>> products;
    std::vector<double> coefficients;
    std::vector<std::array<long long, 3>> basis;
};

MStageData m_stage_data(const nlohmann::json& stage, const std::string& label)
{
    MStageData data;
    data.ninput = python_int(stage.at("input_components"));
    data.noutput = python_int(stage.at("output_components"));
    data.nvalues = python_int(stage.at("value_count"));
    const auto& products = stage.at("products");
    const auto& coefficients = stage.at("coefficients");
    if (!products.is_array() || !coefficients.is_array())
        reject(label + ".products and coefficients must be lists");
    // foundation_pipeline_contract.py:102-103 rejects the size mismatch by
    // name before any entry is read; the renderer's zip(..., strict=True)
    // would otherwise surface a non-ValueError failure.
    if (products.size() != coefficients.size())
        reject(
            label + ".products and coefficients must have equal lengths");
    data.products.reserve(products.size());
    for (const auto& product : products) {
        if (!product.is_array() || product.size() != 3)
            reject(
                label + ".products[i] must be [destination, left, right]");
        data.products.push_back(
            {python_int(product[0]), python_int(product[1]),
             python_int(product[2])});
    }
    data.coefficients.reserve(coefficients.size());
    for (const auto& coefficient : coefficients)
        data.coefficients.push_back(python_float(coefficient));
    const auto& basis = stage.at("basis");
    if (!basis.is_array() || basis.empty())
        reject(label + ".basis must be a non-empty list");
    data.basis.reserve(basis.size());
    for (const auto& entry : basis) {
        if (!entry.is_array() || entry.size() != 3)
            reject(label + ".basis[i] must be [output_start, value_start, width]");
        data.basis.push_back(
            {python_int(entry[0]), python_int(entry[1]),
             python_int(entry[2])});
    }
    return data;
}

// The foundation payload of the build request, with the channel topology
// (Python: _validated_payload -> payload["channels"]).
struct MPayload {
    const nlohmann::json* payload = nullptr;
    long long channels = 128;
};

MPayload m_payload(const nlohmann::json& model)
{
    MPayload result;
    result.payload = foundation_payload(model);
    if (result.payload == nullptr)
        reject("foundation_pipeline must be an object");
    const auto channels = result.payload->find("channels");
    if (channels == result.payload->end())
        reject("foundation_pipeline payload is missing channels");
    result.channels = python_int(*channels);
    return result;
}

M1ReadoutArithmetic m_arithmetic(
    const MStageData& data, long long channels, const std::string& indent, bool fp64)
{
    M1ReadoutArithmetic arithmetic;
    arithmetic.input_components = data.ninput;
    arithmetic.output_components = data.noutput;
    arithmetic.value_count = data.nvalues;
    std::vector<std::string> forward_lines;
    for (std::size_t index = 0; index < data.products.size(); ++index) {
        const auto& product = data.products[index];
        forward_lines.push_back(
            indent + "values[" + std::to_string(product[0]) + "] += "
            + float_literal(data.coefficients[index], fp64) + " * values["
            + std::to_string(product[1]) + "] * values["
            + std::to_string(product[2]) + "];");
    }
    std::vector<std::string> reverse_lines;
    for (std::size_t index = data.products.size(); index-- > 0;) {
        const auto& product = data.products[index];
        reverse_lines.push_back(
            indent + "adjoints[" + std::to_string(product[1]) + "] += "
            + float_literal(data.coefficients[index], fp64) + " * adjoints["
            + std::to_string(product[0]) + "] * values["
            + std::to_string(product[2]) + "];\n"
            + indent + "adjoints[" + std::to_string(product[2]) + "] += "
            + float_literal(data.coefficients[index], fp64) + " * adjoints["
            + std::to_string(product[0]) + "] * values["
            + std::to_string(product[1]) + "];");
    }
    arithmetic.forward = join(forward_lines, "\n");
    arithmetic.reverse = join(reverse_lines, "\n");

    std::vector<std::string> weighted_forward;
    std::vector<std::string> weighted_reverse;
    for (std::size_t index = 0; index < data.basis.size(); ++index) {
        const auto& entry = data.basis[index];
        const std::string weight =
            "weights[(static_cast<long long>(species) * "
            + std::to_string(data.basis.size()) + " + "
            + std::to_string(index) + ") * " + std::to_string(channels)
            + " + channel]";
        for (long long component = 0; component < entry[2]; ++component) {
            weighted_forward.push_back(
                indent + "result[" + std::to_string(entry[0] + component)
                + "] += " + weight + " * values["
                + std::to_string(entry[1] + component) + "];");
            weighted_reverse.push_back(
                indent + "adjoints[" + std::to_string(entry[1] + component)
                + "] += " + weight + " * result_adj["
                + std::to_string(entry[0] + component) + "];");
        }
    }
    arithmetic.weighted_forward = join(weighted_forward, "\n");
    arithmetic.weighted_reverse = join(weighted_reverse, "\n");
    return arithmetic;
}

// foundation_pipeline_codegen.py:54-158 (_m_reverse_reduction).
std::string m_reverse_reduction(
    long long density, const std::string& input_name, long long ninput,
    const std::string& variant, long long channels)
{
    const bool fp32 = !(variant == "baseline" || variant == "warp_reduce");
    const std::string staging = fp32 ? "float" : "double";
    const std::string suffix = fp32 ? "f" : "";
    const std::string dot = "density_dot" + std::to_string(density);
    std::string prologue =
        "    " + staging + " density_dot = 0.0" + suffix + ";\n"
        "    // The raw inputs were captured before the forward DAG: input and\n"
        "    // adjoint slabs may alias, so the adjoint stores stay after the reads.\n"
        "    for (int component = 0; component < "
        + std::to_string(ninput) + "; ++component) {\n"
        "        const long long offset = pipeline_component_offset_v1(packet, row, component, channel);\n"
        "        density_dot += static_cast<" + staging + ">(raw_inputs[component]) * adjoints[component];\n"
        "        packet." + input_name
        + "_adj[offset] = static_cast<float>(adjoints[component] * inverse);\n"
        "    }\n";
    if (variant == "baseline" || variant == "fp32_accum") {
        std::string staging_text;
        if (channels == 128) {
            staging_text =
                "    __shared__ " + staging + " reductions[128];\n"
                "    reductions[channel] = density_dot;\n"
                "    __syncthreads();\n"
                "    for (int width = 64; width > 0; width >>= 1) {\n"
                "        if (channel < width) reductions[channel] += reductions[channel + width];\n"
                "        __syncthreads();\n"
                "    }\n";
        } else {
            long long pad = 1;
            while (pad < channels)
                pad <<= 1;
            staging_text =
                "    __shared__ " + staging + " reductions["
                + std::to_string(pad) + "];\n"
                "    if (channel < " + std::to_string(channels)
                + ") reductions[channel] = density_dot;\n"
                "    if (channel == 0) {\n"
                "        for (int lane = " + std::to_string(channels)
                + "; lane < " + std::to_string(pad) + "; ++lane)\n"
                "            reductions[lane] = 0.0" + suffix + ";\n"
                "    }\n"
                "    __syncthreads();\n"
                "    for (int width = " + std::to_string(pad >> 1)
                + "; width > 0; width >>= 1) {\n"
                "        if (channel < width) reductions[channel] += reductions[channel + width];\n"
                "        __syncthreads();\n"
                "    }\n";
        }
        std::string store;
        if (!fp32)
            store =
                "    if (channel == 0)\n"
                "        packet." + dot
                + "[node] = static_cast<float>(reductions[0]);\n";
        else
            store =
                "    if (channel == 0)\n"
                "        packet." + dot + "[node] = reductions[0];\n";
        return prologue + staging_text + store;
    }

    // Warp variants: one staging slot per live warp; the C128 emission
    // keeps its historical four-term sum verbatim.
    const long long warps = (channels + 31) / 32;
    std::string store;
    if (channels == 128) {
        if (!fp32)
            store =
                "    if (channel == 0)\n"
                "        packet." + dot
                + "[node] = static_cast<float>(\n"
                "            reductions[0] + reductions[1] + reductions[2] + reductions[3]);\n";
        else
            store =
                "    if (channel == 0)\n"
                "        packet." + dot
                + "[node] = reductions[0] + reductions[1]\n"
                "            + reductions[2] + reductions[3];\n";
    } else {
        std::vector<std::string> slots;
        for (long long slot = 0; slot < warps; ++slot)
            slots.push_back("reductions[" + std::to_string(slot) + "]");
        const std::string sums = join(slots, " + ");
        if (!fp32)
            store =
                "    if (channel == 0)\n"
                "        packet." + dot
                + "[node] = static_cast<float>(\n"
                "            " + sums + ");\n";
        else
            store =
                "    if (channel == 0)\n"
                "        packet." + dot + "[node] = " + sums + ";\n";
    }
    return prologue
        + "    __shared__ " + staging + " reductions["
        + std::to_string(warps) + "];\n"
        + "    " + staging + " partial = density_dot;\n"
        "    for (int offset = 16; offset > 0; offset >>= 1)\n"
        "        partial += __shfl_down_sync(0xffffffffu, partial, offset);\n"
        "    if ((channel & 31) == 0) reductions[channel >> 5] = partial;\n"
        "    __syncthreads();\n"
        + store;
}

} // namespace

// Python: render_pipeline_addressing(target, channels=...)
// (foundation_pipeline_codegen.py:621-643).
std::string render_pipeline_addressing(
    const std::string& target, std::optional<long long> channels)
{
    const long long width = channels.value_or(128);
    const std::string qualifier =
        is_device_target(target) ? "__device__ __forceinline__" : "inline";
    return qualifier
        + " long long pipeline_component_offset_v1(\n"
        "    const SymmetrixFoundationPipelineArgsV1 packet, const int row,\n"
        "    const int component, const int channel)\n"
        "{\n"
        "    int l = 0;\n"
        "    while ((l + 1) * (l + 1) <= component) ++l;\n"
        "    const int m = component - l * l;\n"
        "    const long long slab_row =\n"
        "        static_cast<long long>(row) - packet.slab_row_begin;\n"
        "    return static_cast<long long>(packet.slab_rows) * l * l * "
        + std::to_string(width)
        + "\n"
        "        + (slab_row * (2 * l + 1) + m) * "
        + std::to_string(width) + " + channel;\n"
        "}\n";
}

namespace {

// foundation_pipeline_codegen.py:161-279 (_render_stage) for the device
// target, with the forward/reverse filtering (:269-278).
std::string render_m_stage_device(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, bool fp64)
{
    const MStagePart part = m_stage_part(stage);
    const MPayload payload = m_payload(model);
    const MStageData data =
        m_stage_data(payload.payload->at("stages").at(part.label), part.label);
    const long long channels = payload.channels;

    const auto arithmetic = m_arithmetic(data, channels, "    ", fp64);
    const std::string& forward = arithmetic.forward;
    const std::string& reverse = arithmetic.reverse;
    const std::string& weighted_forward = arithmetic.weighted_forward;
    const std::string& weighted_reverse = arithmetic.weighted_reverse;
    const std::string input_name = part.name == "m0" ? "a0" : "a1";
    const std::string extra =
        part.name == "m0"
        ? "    result_adj[0] += packet.m0_scalar_adj[static_cast<long long>(\n"
            "        row - packet.slab_row_begin) * "
            + std::to_string(channels) + " + channel];"
        : "";
    const bool known_variant =
        variant == "baseline" || variant == "warp_reduce"
        || variant == "fp32_accum" || variant == "warp_reduce_fp32";
    if (!known_variant)
        reject("unknown M variant '" + variant + "'");
    if (part.direction == "forward" && variant != "baseline")
        reject("M forward stages only support the baseline variant");
    const bool fp32_inverse =
        variant == "fp32_accum" || variant == "warp_reduce_fp32";
    const std::string reverse_inverse = fp32_inverse ? "float" : "double";
    validate_stage_channels(channels, variant);
    const std::string reduction = m_reverse_reduction(
        part.density, input_name, data.ninput, variant, channels);

    const std::string name = part.name;
    const std::string density = std::to_string(part.density);
    std::string source =
        "\nextern \"C\" __global__ __launch_bounds__(" + channel_launch_bound(channels) + ")\n"
        "void symmetrix_foundation_" + name
        + "_forward(SymmetrixFoundationPipelineArgsV1 packet)\n"
        "{\n"
        "    const int row = static_cast<int>(packet.row_begin)\n"
        "        + static_cast<int>(blockIdx.x);\n"
        "    const int channel = static_cast<int>(threadIdx.x);\n"
        "    if (row >= packet.row_begin + packet.row_count\n"
        "        || channel >= " + std::to_string(channels)
        + ") return;\n"
        "    const int node = packet.row_to_node[row];\n"
        "    const int species = packet.node_types[node];\n"
        "    const float* weights = packet." + name + "_weights;\n"
        "    const float inverse = packet.inverse_density" + density
        + "[node];\n"
        "    float values[" + std::to_string(data.nvalues) + "] = {};\n"
        "    for (int component = 0; component < "
        + std::to_string(data.ninput) + "; ++component)\n"
        "        values[component] = static_cast<float>(packet." + input_name
        + "[\n"
        "            pipeline_component_offset_v1(packet, row, component, channel)] * inverse);\n"
        + forward + "\n"
        "    float result[" + std::to_string(data.noutput) + "] = {};\n"
        + weighted_forward + "\n"
        "    for (int component = 0; component < "
        + std::to_string(data.noutput) + "; ++component)\n"
        "        packet." + name
        + "[pipeline_component_offset_v1(packet, row, component, channel)] = result[component];\n"
        "}\n"
        "\n"
        "extern \"C\" __global__ __launch_bounds__(" + channel_launch_bound(channels) + ")\n"
        "void symmetrix_foundation_" + name
        + "_reverse(SymmetrixFoundationPipelineArgsV1 packet)\n"
        "{\n"
        "    const int row = static_cast<int>(packet.row_begin)\n"
        "        + static_cast<int>(blockIdx.x);\n"
        "    const int channel = static_cast<int>(threadIdx.x);\n"
        "    if (row >= packet.row_begin + packet.row_count\n"
        "        || channel >= " + std::to_string(channels)
        + ") return;\n"
        "    const int node = packet.row_to_node[row];\n"
        "    const int species = packet.node_types[node];\n"
        "    const float* weights = packet." + name + "_weights;\n"
        "    const " + reverse_inverse + " inverse = packet.inverse_density"
        + density + "[node];\n"
        "    float values[" + std::to_string(data.nvalues) + "] = {};\n"
        "    float adjoints[" + std::to_string(data.nvalues) + "] = {};\n"
        "    float raw_inputs[" + std::to_string(data.ninput) + "];\n"
        "    for (int component = 0; component < "
        + std::to_string(data.ninput) + "; ++component) {\n"
        "        const long long offset = pipeline_component_offset_v1(\n"
        "            packet, row, component, channel);\n"
        "        raw_inputs[component] = packet." + input_name + "[offset];\n"
        "        values[component] = static_cast<float>(raw_inputs[component]\n"
        "            * inverse);\n"
        "    }\n"
        + forward + "\n"
        "    float result_adj[" + std::to_string(data.noutput) + "];\n"
        "    for (int component = 0; component < "
        + std::to_string(data.noutput) + "; ++component)\n"
        "        result_adj[component] = packet." + name + "_adj[\n"
        "            pipeline_component_offset_v1(packet, row, component, channel)];\n"
        + extra + "\n"
        + weighted_reverse + "\n"
        + reverse + "\n"
        + reduction + "}\n";

    // Python's mechanical filtering (:271-278): slice the combined emission
    // at each kernel's extern "C" marker.
    const std::string forward_signature =
        "void symmetrix_foundation_" + name + "_forward(";
    const std::string reverse_signature =
        "void symmetrix_foundation_" + name + "_reverse(";
    const std::size_t forward_body = source.find(forward_signature);
    const std::size_t reverse_body = source.find(reverse_signature);
    if (forward_body == std::string::npos
        || reverse_body == std::string::npos)
        throw std::runtime_error(
            "M renderer emitted an unexpected structure");
    const std::size_t forward_start =
        source.rfind("extern \"C\"", forward_body);
    const std::size_t reverse_start =
        source.rfind("extern \"C\"", reverse_body);
    if (part.direction == "forward")
        return source.substr(forward_start, reverse_start - forward_start);
    return source.substr(reverse_start);
}

} // namespace

M1ReadoutArithmetic render_m1_readout_arithmetic(
    const nlohmann::json& model, const std::string& indent, bool fp64)
{
    const MPayload payload = m_payload(model);
    const MStageData data =
        m_stage_data(payload.payload->at("stages").at("M1"), "M1");
    return m_arithmetic(data, payload.channels, indent, fp64);
}

// Python: render_m_stage_kernels (foundation_pipeline_codegen.py:683-708).
std::string render_m_stage_source(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, bool fp64)
{
    return render_m_stage_device(model, stage, variant, fp64);
}

// Python: render_m_stage_kernels_host (foundation_pipeline_codegen.py:711-852).
std::string render_m_stage_source_host(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, bool fp64)
{
    const MStagePart part = m_stage_part(stage);
    if (variant != "baseline")
        reject(
            "M host stages only support the baseline variant, not '"
            + variant + "'");
    const MPayload payload = m_payload(model);
    const nlohmann::json& stage_data =
        payload.payload->at("stages").at(part.label);
    const MStageData data = m_stage_data(stage_data, part.label);
    const long long channels = payload.channels;
    const bool vectorize = part.name == "m0" || part.direction == "reverse";

    const auto arithmetic = m_arithmetic(data, channels, "            ", fp64);
    const std::string& forward = arithmetic.forward;
    const std::string& reverse = arithmetic.reverse;
    const std::string& weighted_forward = arithmetic.weighted_forward;
    const std::string& weighted_reverse = arithmetic.weighted_reverse;
    const std::string input_name = part.name == "m0" ? "a0" : "a1";
    const std::string extra =
        part.name == "m0"
        ? "            result_adj[0] += packet.m0_scalar_adj["
            "static_cast<long long>(row - packet.slab_row_begin) * "
            + std::to_string(channels) + " + channel];"
        : "";
    std::vector<std::string> offset_declarations;
    if (vectorize) {
        for (long long component = 0; component < data.ninput; ++component)
            offset_declarations.push_back(
                "        const long long input_base_" + std::to_string(component)
                + " = pipeline_component_offset_v1(packet, row, "
                + std::to_string(component) + ", 0);");
        for (long long component = 0; component < data.noutput; ++component)
            offset_declarations.push_back(
                "        const long long output_base_" + std::to_string(component)
                + " = pipeline_component_offset_v1(packet, row, "
                + std::to_string(component) + ", 0);");
    }
    std::vector<std::string> input_loads;
    for (long long component = 0; component < data.ninput; ++component)
        input_loads.push_back(
            "            values[" + std::to_string(component)
            + "] = static_cast<float>(packet." + input_name
            + (vectorize
                ? "[input_base_" + std::to_string(component) + " + channel]"
                : "[pipeline_component_offset_v1(packet, row, "
                    + std::to_string(component) + ", channel)]")
            + " * inverse);");
    std::vector<std::string> forward_stores;
    for (long long component = 0; component < data.noutput; ++component)
        forward_stores.push_back(
            "            packet." + part.name
            + (vectorize
                ? "[output_base_" + std::to_string(component) + " + channel]"
                : "[pipeline_component_offset_v1(packet, row, "
                    + std::to_string(component) + ", channel)]")
            + " = result[" + std::to_string(component) + "];");
    std::vector<std::string> result_adj_loads;
    for (long long component = 0; component < data.noutput; ++component)
        result_adj_loads.push_back(
            "            result_adj[" + std::to_string(component)
            + "] = packet." + part.name + "_adj[output_base_"
            + std::to_string(component) + " + channel];");
    std::vector<std::string> reduction_loads;
    for (long long component = 0; component < data.ninput; ++component) {
        reduction_loads.push_back(
            "            density_dot += static_cast<double>(packet."
            + input_name + "[input_base_" + std::to_string(component)
            + " + channel]) * channel_adjoints["
            + std::to_string(component * channels) + " + channel];\n"
            "            packet." + input_name + "_adj[input_base_"
            + std::to_string(component) + " + channel]"
            " = static_cast<float>(channel_adjoints["
            + std::to_string(component * channels) + " + channel]"
            " * inverse);");
    }
    std::vector<std::string> adjoint_stores;
    for (long long component = 0; component < data.ninput; ++component)
        adjoint_stores.push_back(
            "            channel_adjoints["
            + std::to_string(component * channels)
            + " + channel] = adjoints[" + std::to_string(component) + "];");

    std::string channel_body;
    if (part.direction == "forward") {
        channel_body =
            "            float values[" + std::to_string(data.nvalues)
            + "] = {};\n"
            + join(input_loads, "\n") + "\n"
            + forward + "\n"
            "            float result[" + std::to_string(data.noutput)
            + "] = {};\n"
            + weighted_forward + "\n"
            + join(forward_stores, "\n");
    } else {
        channel_body =
            "            float values[" + std::to_string(data.nvalues)
            + "] = {};\n"
            "            float adjoints[" + std::to_string(data.nvalues)
            + "] = {};\n"
            + join(input_loads, "\n") + "\n"
            + forward + "\n"
            "            float result_adj[" + std::to_string(data.noutput)
            + "];\n"
            + join(result_adj_loads, "\n") + "\n"
            + extra + "\n"
            + weighted_reverse + "\n"
            + reverse + "\n"
            + join(adjoint_stores, "\n");
    }
    const std::string inverse_declaration =
        part.direction == "forward" ? "const float inverse"
                                    : "const double inverse";
    const std::string density_store =
        part.direction == "forward"
        ? ""
        : "\n        packet.density_dot" + std::to_string(part.density)
            + "[node] = static_cast<float>(density_dot);";
    return "#include <cmath>\n"
        "\n"
        "extern \"C\" void symmetrix_foundation_stage_launch_v1(\n"
        "    const SymmetrixFoundationPipelineArgsV1* packet_ptr)\n"
        "{\n"
        "    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;\n"
        "    #pragma omp parallel for schedule(static)\n"
        "    for (int row = packet.row_begin;\n"
        "        row < packet.row_begin + packet.row_count; ++row) {\n"
        "        const int node = packet.row_to_node[row];\n"
        "        const int species = packet.node_types[node];\n"
        "        const float* weights = packet." + part.name + "_weights;\n"
        "        " + inverse_declaration
        + " = packet.inverse_density" + std::to_string(part.density)
        + "[node];\n"
        + (vectorize ? join(offset_declarations, "\n") + "\n" : "")
        + (part.direction == "reverse"
            ? "        float channel_adjoints["
                + std::to_string(channels * data.ninput) + "];\n"
            : "")
        + "        double density_dot = 0.0;\n"
        + (vectorize ? "        #pragma omp simd\n" : "")
        + "        for (int channel = 0; channel < "
        + std::to_string(channels) + "; ++channel) {\n"
        + channel_body + "\n"
        + "        }"
        + (part.direction == "reverse"
            ? "\n        // The vectorised loop loaded every DAG input before filling channel_adjoints;\n"
                "        // Input and adjoint slabs may alias; all loads precede these adjoint writes.\n"
                "        for (int channel = 0; channel < "
                + std::to_string(channels) + "; ++channel) {\n"
                + join(reduction_loads, "\n") + "\n        }"
            : "")
        + density_store + "\n"
        "    }\n"
        "}\n";
}

} // namespace symmetrix::render
