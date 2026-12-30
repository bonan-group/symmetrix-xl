#include "jit_mh1_stage_projector.hpp"

#include "jit_artifact_prepare.hpp"
#include "jit_codegen_core.hpp"
#include "jit_host_policy.hpp"
#include "jit_stage_bundle.hpp"
#include "jit_stage_render_common.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_packet.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace symmetrix::mh1 {

namespace {

using nlohmann::json;
using mh1_pipeline::Mh1StageKind;
using mh1_pipeline::Mh1StageSlot;

constexpr long long kAbiVersion = 2;
constexpr std::string_view kLayout = "angular-slabs-v1";
constexpr const char* kRuntimeLayoutTag =
    "symmetrix.execution.mh1.node-runtime-layout/2";

std::string text(const json& value, const char* key, const std::string& fallback = "")
{
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string())
        return fallback;
    return value.at(key).get<std::string>();
}

std::string lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool truthy_json(const json& value)
{
    if (value.is_null() || (value.is_boolean() && !value.get<bool>()))
        return false;
    if (value.is_object() || value.is_array())
        return !value.empty();
    if (value.is_string()) {
        const std::string lowered = lower(value.get<std::string>());
        return !lowered.empty() && lowered != "none" && lowered != "off"
            && lowered != "false";
    }
    return true;
}

std::string canonical_fingerprint(const json& value)
{
    return codegen::sha256_hex(codegen::canonical_json(value));
}

std::string prefixed_fingerprint(const json& value)
{
    return "sha256:" + codegen::sha256_hex(codegen::canonical_json(value));
}

std::string read_text_file(const std::filesystem::path& path, const char* label)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::invalid_argument(
            std::string(label) + " is missing at " + path.string());
    return std::string(
        (std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

const json& require_member(const json& parent, const char* key, const char* label)
{
    if (!parent.is_object() || !parent.contains(key))
        throw std::invalid_argument(std::string(label) + " is missing '" + key + "'");
    return parent.at(key);
}

const json& require_object(const json& parent, const char* key, const char* label)
{
    const json& value = require_member(parent, key, label);
    if (!value.is_object())
        throw std::invalid_argument(
            std::string(label) + " field '" + key + "' must be an object");
    return value;
}

const json& require_array(const json& parent, const char* key, const char* label)
{
    const json& value = require_member(parent, key, label);
    if (!value.is_array() || value.empty())
        throw std::invalid_argument(
            std::string(label) + " field '" + key + "' must be a nonempty array");
    return value;
}

long long integer_value(const json& value, const char* label, long long minimum = 0)
{
    if (!value.is_number_integer() || value.is_boolean())
        throw std::invalid_argument(
            std::string(label) + " must be an integer >= " + std::to_string(minimum));
    const long long result = value.get<long long>();
    if (result < minimum)
        throw std::invalid_argument(
            std::string(label) + " must be an integer >= " + std::to_string(minimum));
    return result;
}

long long integer_field(
    const json& parent, const char* key, const char* label, long long minimum = 0)
{
    return integer_value(require_member(parent, key, label), key, minimum);
}

double number_value(const json& value, const char* label)
{
    if (!value.is_number() || value.is_boolean())
        throw std::invalid_argument(std::string(label) + " must be numeric");
    const double result = value.get<double>();
    if (!std::isfinite(result))
        throw std::invalid_argument(std::string(label) + " must be finite");
    return result;
}

// ---------------------------------------------------------------------------
// Irrep and tensor descriptors
// ---------------------------------------------------------------------------

struct IrrepBlock {
    long long index = 0;
    long long multiplicity = 0;
    long long l = 0;
    std::string parity;
    long long components = 0;
    long long offset = 0;
};

json block_json(const IrrepBlock& block)
{
    return {{"index", block.index},
            {"multiplicity", block.multiplicity},
            {"l", block.l},
            {"parity", block.parity},
            {"components", block.components},
            {"offset", block.offset}};
}

std::pair<std::string, std::vector<IrrepBlock>> irrep_blocks(
    const json& signature, const std::string& name)
{
    if (!signature.is_string())
        throw std::invalid_argument(name + " must be an irrep signature");
    std::string compact = signature.get<std::string>();
    compact.erase(
        std::remove_if(compact.begin(), compact.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        }),
        compact.end());
    std::vector<std::string> parts;
    if (!compact.empty()) {
        std::string current;
        for (const char c : compact) {
            if (c == '+') {
                parts.push_back(current);
                current.clear();
            } else {
                current.push_back(c);
            }
        }
        parts.push_back(current);
    }
    std::vector<IrrepBlock> blocks;
    long long offset = 0;
    for (const auto& part : parts) {
        std::size_t position = 0;
        long long multiplicity = 0;
        bool digit = false;
        while (position < part.size() && std::isdigit(static_cast<unsigned char>(part[position]))) {
            multiplicity = multiplicity * 10 + (part[position] - '0');
            ++position;
            digit = true;
        }
        if (!digit || position + 3 != part.size() || part[position] != 'x')
            throw std::invalid_argument(
                name + " contains an unsupported irrep block");
        const char l_character = part[position + 1];
        const char parity = part[position + 2];
        if (l_character < '0' || l_character > '9'
            || (parity != 'e' && parity != 'o'))
            throw std::invalid_argument(
                name + " contains an unsupported irrep block");
        if (multiplicity <= 0)
            throw std::invalid_argument(name + " multiplicities must be positive");
        IrrepBlock block;
        block.index = static_cast<long long>(blocks.size());
        block.multiplicity = multiplicity;
        block.l = l_character - '0';
        block.parity = std::string(1, parity);
        block.components = 2 * block.l + 1;
        block.offset = offset;
        offset += block.multiplicity * block.components;
        blocks.push_back(block);
    }
    if (blocks.empty())
        throw std::invalid_argument(name + " must not be empty");
    std::string canonical;
    for (const auto& block : blocks) {
        if (!canonical.empty())
            canonical += "+";
        canonical += std::to_string(block.multiplicity) + "x"
            + std::to_string(block.l) + block.parity;
    }
    return {canonical, blocks};
}

json blocks_json(const std::vector<IrrepBlock>& blocks)
{
    json result = json::array();
    for (const auto& block : blocks)
        result.push_back(block_json(block));
    return result;
}

long long irrep_dimension(const std::vector<IrrepBlock>& blocks)
{
    long long dimension = 0;
    for (const auto& block : blocks)
        dimension += block.multiplicity * block.components;
    return dimension;
}

long long product_of(const std::vector<long long>& shape)
{
    long long result = 1;
    for (const auto value : shape)
        result *= value;
    return result;
}

std::vector<long long> tensor_shape(
    const json& definition, const char* name, long long rank)
{
    const json& tensor = require_member(definition, name, "serialized tensor");
    if (!tensor.is_object())
        throw std::invalid_argument(std::string(name) + " must be a serialized tensor");
    const json& shape = require_member(tensor, "shape", name);
    if (!shape.is_array() || static_cast<long long>(shape.size()) != rank)
        throw std::invalid_argument(
            std::string(name) + ".shape must be a rank-" + std::to_string(rank)
            + " tensor shape");
    std::vector<long long> result;
    for (const auto& item : shape)
        result.push_back(integer_value(item, name));
    const json& values = require_member(tensor, "values", name);
    if (!values.is_array()
        || static_cast<long long>(values.size()) != product_of(result))
        throw std::invalid_argument(
            std::string(name) + ".values are inconsistent with its shape");
    return result;
}

std::vector<double> tensor_numbers(
    const json& definition, const char* name, long long rank)
{
    (void)tensor_shape(definition, name, rank);
    std::vector<double> result;
    for (const auto& item : definition.at(name).at("values"))
        result.push_back(number_value(item, name));
    return result;
}

// The mask and bias classification must name an offending non-finite value
// instead of refusing the whole tensor, so read those two tensors without the
// finiteness check `number_value` applies.
std::vector<double> tensor_raw_numbers(
    const json& definition, const char* name, long long rank)
{
    (void)tensor_shape(definition, name, rank);
    std::vector<double> result;
    for (const auto& item : definition.at(name).at("values")) {
        if (!item.is_number() || item.is_boolean())
            throw std::invalid_argument(
                std::string(name) + " values must be numeric");
        result.push_back(item.get<double>());
    }
    return result;
}

std::string number_text(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer);
}

std::pair<std::string, std::vector<IrrepBlock>> irrep_pair(
    const json& definition, const char* key, const std::string& name)
{
    return irrep_blocks(require_member(definition, key, "irrep signature"), name);
}

// ---------------------------------------------------------------------------
// Linear, gate, product, and readout descriptors
// ---------------------------------------------------------------------------

// The generation-time output-mask resolution (steering F). Each output block
// is either written by some instruction (every element's mask must be exactly
// 1.0, so the generated code drops the multiply) or unwritten (no instruction
// targets it, so its `(bias * mask)` output must be exactly zero). Anything
// else is refused here, naming the linear, block, and offending value.
json linear_descriptor(
    const json& definition, const std::string& name,
    bool resolve_output = false)
{
    if (!definition.is_object())
        throw std::invalid_argument(name + " must be a serialized e3nn linear");
    auto [irreps_in, input_blocks] = irrep_pair(definition, "irreps_in", name + ".irreps_in");
    auto [irreps_out, output_blocks] = irrep_pair(definition, "irreps_out", name + ".irreps_out");
    const long long input_dimension = irrep_dimension(input_blocks);
    const long long output_dimension = irrep_dimension(output_blocks);
    const json& instructions = require_member(definition, "instructions", name.c_str());
    if (!instructions.is_array())
        throw std::invalid_argument(name + ".instructions must be a list");

    json paths = json::array();
    long long weight_count = 0;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const json& instruction = instructions[index];
        if (!instruction.is_object())
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index) + "] must be an object");
        const long long input_index = integer_field(
            instruction, "i_in",
            (name + ".instructions[" + std::to_string(index) + "].i_in").c_str());
        const long long output_index = integer_field(
            instruction, "i_out",
            (name + ".instructions[" + std::to_string(index) + "].i_out").c_str());
        if (input_index >= static_cast<long long>(input_blocks.size())
            || output_index >= static_cast<long long>(output_blocks.size()))
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index)
                + "] irrep index is invalid");
        const IrrepBlock& input_block = input_blocks[input_index];
        const IrrepBlock& output_block = output_blocks[output_index];
        if (input_block.l != output_block.l
            || input_block.parity != output_block.parity)
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index)
                + "] is not equivariant");
        const json& path_shape_value =
            require_member(instruction, "path_shape", name.c_str());
        if (!path_shape_value.is_array() || path_shape_value.size() != 2)
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index)
                + "] path shape is inconsistent");
        const long long path_first = integer_value(path_shape_value.at(0), "path_shape");
        const long long path_second = integer_value(path_shape_value.at(1), "path_shape");
        if (path_first != input_block.multiplicity
            || path_second != output_block.multiplicity)
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index)
                + "] path shape is inconsistent");
        if (instruction.contains("has_weight")
            && !(instruction.at("has_weight").is_boolean()
                 && instruction.at("has_weight").get<bool>()))
            throw std::invalid_argument(
                name + ".instructions[" + std::to_string(index) + "] must have a weight");
        const double path_weight = instruction.contains("path_weight")
            ? number_value(instruction.at("path_weight"), "path_weight")
            : 1.0;
        const long long count = path_first * path_second;
        paths.push_back({{"index", static_cast<long long>(index)},
                         {"input_block", input_index},
                         {"output_block", output_index},
                         {"l", input_block.l},
                         {"parity", input_block.parity},
                         {"path_shape", {path_first, path_second}},
                         {"path_weight", path_weight},
                         {"weight_offset", weight_count},
                         {"weight_count", count}});
        weight_count += count;
    }
    const auto weight_shape = tensor_shape(definition, "weight", 1);
    const auto bias_shape = tensor_shape(definition, "bias", 1);
    const auto mask_shape = tensor_shape(definition, "output_mask", 1);
    if (weight_shape.size() != 1 || weight_shape[0] != weight_count)
        throw std::invalid_argument(name + ".weight shape is inconsistent");
    long long scalar_outputs = 0;
    for (const auto& block : output_blocks)
        if (block.l == 0)
            scalar_outputs += block.multiplicity;
    if (!(bias_shape.size() == 1
          && (bias_shape[0] == 0 || bias_shape[0] == scalar_outputs)))
        throw std::invalid_argument(name + ".bias shape is inconsistent");
    if (mask_shape.size() != 1 || mask_shape[0] != output_dimension)
        throw std::invalid_argument(name + ".output_mask shape is inconsistent");
    const long long bias_count = bias_shape[0];
    json runtime_segments = json::array();
    runtime_segments.push_back(
        {{"name", "weight"}, {"offset", 0}, {"count", weight_count}});
    runtime_segments.push_back(
        {{"name", "bias"}, {"offset", weight_count}, {"count", bias_count}});
    runtime_segments.push_back(
        {{"name", "output_mask"},
         {"offset", weight_count + bias_count},
         {"count", output_dimension}});
    json output_written = json::array();
    if (resolve_output) {
        std::vector<bool> written(output_blocks.size(), false);
        for (const auto& path : paths)
            written[static_cast<std::size_t>(
                path.at("output_block").get<long long>())] = true;
        const std::vector<double> masks =
            tensor_raw_numbers(definition, "output_mask", 1);
        const std::vector<double> biases = bias_count != 0
            ? tensor_raw_numbers(definition, "bias", 1)
            : std::vector<double>();
        for (std::size_t index = 0; index < output_blocks.size(); ++index) {
            const IrrepBlock& block = output_blocks[index];
            const long long extent = block.multiplicity * block.components;
            if (written[index]) {
                for (long long element = 0; element < extent; ++element) {
                    const double value =
                        masks[static_cast<std::size_t>(block.offset + element)];
                    if (value != 1.0)
                        throw std::invalid_argument(
                            name + ".output_mask block "
                            + std::to_string(index) + " element "
                            + std::to_string(block.offset + element) + " is "
                            + number_text(value)
                            + ", but an instruction writes that block and "
                              "generated code applies no mask");
                }
                output_written.push_back(true);
                continue;
            }
            for (long long element = 0; element < extent; ++element) {
                const std::size_t position =
                    static_cast<std::size_t>(block.offset + element);
                const double mask_value = masks[position];
                const double bias_value =
                    block.l == 0 && bias_count != 0 ? biases[position] : 0.0;
                const double value = bias_value * mask_value;
                if (!(value == 0.0))
                    throw std::invalid_argument(
                        name + ".output_mask block " + std::to_string(index)
                        + " element " + std::to_string(block.offset + element)
                        + " leaves an unwritten output at "
                        + number_text(value) + " (bias "
                        + number_text(bias_value) + ", mask "
                        + number_text(mask_value) + ")");
            }
            output_written.push_back(false);
        }
    }
    json descriptor = {
        {"irreps", {{"input", irreps_in}, {"output", irreps_out}}},
        {"blocks", {{"input", blocks_json(input_blocks)},
                    {"output", blocks_json(output_blocks)}}},
        {"dimensions", {{"input", input_dimension}, {"output", output_dimension}}},
        {"instructions", std::move(paths)},
        {"runtime_parameters",
         {{"scalar_type", "runtime_precision"},
          {"order", {"instruction_weights_row_major", "bias", "output_mask_ir_mul"}},
          {"segments", runtime_segments},
          {"parameter_count", weight_count + bias_count + output_dimension}}}};
    if (resolve_output)
        descriptor["output_written"] = std::move(output_written);
    return descriptor;
}

json gate_descriptor(const json& definition, const std::string& name)
{
    if (!definition.is_object())
        throw std::invalid_argument(name + " must be a serialized gate");
    const std::array<std::pair<const char*, std::string>, 5> keys = {{
        {"irreps_in", "irreps_in"},
        {"irreps_out", "irreps_out"},
        {"irreps_scalars", "irreps_scalars"},
        {"irreps_gates", "irreps_gates"},
        {"irreps_gated", "irreps_gated"},
    }};
    std::map<std::string, std::string> parsed;
    std::map<std::string, std::vector<IrrepBlock>> blocks;
    for (const auto& [key, label] : keys) {
        auto [canonical, parsed_blocks] =
            irrep_pair(definition, key, name + "." + label);
        parsed[label] = canonical;
        blocks[label] = std::move(parsed_blocks);
    }
    if (text(definition, "scalar_activation") != "silu")
        throw std::invalid_argument(name + ".scalar_activation must be 'silu'");
    if (text(definition, "gate_activation") != "sigmoid")
        throw std::invalid_argument(name + ".gate_activation must be 'sigmoid'");
    const auto constants = [&definition](const char* key, const std::string& label) {
        const json& value = require_member(definition, key, label.c_str());
        if (!value.is_array())
            throw std::invalid_argument(label + " must be a list");
        json result = json::array();
        for (const auto& item : value)
            result.push_back(number_value(item, label.c_str()));
        return result;
    };
    const json scalar_constants = constants(
        "scalar_activation_constants", name + ".scalar_activation_constants");
    const json gate_constants =
        constants("gate_activation_constants", name + ".gate_activation_constants");
    if (scalar_constants.size() != blocks["irreps_scalars"].size())
        throw std::invalid_argument(name + " scalar activation count is inconsistent");
    if (gate_constants.size() != blocks["irreps_gated"].size())
        throw std::invalid_argument(name + " gate activation count is inconsistent");
    for (const auto& block : blocks["irreps_scalars"])
        if (block.l != 0 || block.parity != "e")
            throw std::invalid_argument(name + " scalars and gates must be even scalars");
    for (const auto& block : blocks["irreps_gates"])
        if (block.l != 0 || block.parity != "e")
            throw std::invalid_argument(name + " scalars and gates must be even scalars");

    std::map<std::string, long long> dimensions;
    for (const auto& [label, value] : blocks)
        dimensions[label] = irrep_dimension(value);
    long long planned_gate_count = 0;
    for (const auto& block : blocks["irreps_gated"])
        planned_gate_count += block.multiplicity;
    if (dimensions["irreps_in"]
            != dimensions["irreps_scalars"] + dimensions["irreps_gates"]
                + dimensions["irreps_gated"]
        || dimensions["irreps_out"]
            != dimensions["irreps_scalars"] + dimensions["irreps_gated"]
        || dimensions["irreps_gates"] != planned_gate_count)
        throw std::invalid_argument(name + " irrep dimensions are inconsistent");
    std::vector<IrrepBlock> expected_output;
    for (const auto& block : blocks["irreps_scalars"])
        expected_output.push_back(block);
    for (const auto& block : blocks["irreps_gated"])
        expected_output.push_back(block);
    bool output_ok = blocks["irreps_out"].size() == expected_output.size();
    for (std::size_t index = 0;
         output_ok && index < blocks["irreps_out"].size(); ++index)
        output_ok = blocks["irreps_out"][index].multiplicity
                == expected_output[index].multiplicity
            && blocks["irreps_out"][index].l == expected_output[index].l
            && blocks["irreps_out"][index].parity
                == expected_output[index].parity;
    if (!output_ok)
        throw std::invalid_argument(name + ".irreps_out is inconsistent");

    long long gate_offset = dimensions["irreps_scalars"];
    long long gated_offset = gate_offset + dimensions["irreps_gates"];
    long long output_offset = dimensions["irreps_scalars"];
    json pairing = json::array();
    for (std::size_t index = 0; index < blocks["irreps_gated"].size(); ++index) {
        const IrrepBlock& block = blocks["irreps_gated"][index];
        pairing.push_back({{"gated_block", static_cast<long long>(index)},
                           {"multiplicity", block.multiplicity},
                           {"l", block.l},
                           {"parity", block.parity},
                           {"gate_offset", gate_offset},
                           {"gated_offset", gated_offset},
                           {"output_offset", output_offset},
                           {"component_width", block.components}});
        gate_offset += block.multiplicity;
        gated_offset += block.multiplicity * block.components;
        output_offset += block.multiplicity * block.components;
    }
    return {
        {"irreps", {{"irreps_in", parsed["irreps_in"]},
                    {"irreps_out", parsed["irreps_out"]},
                    {"irreps_scalars", parsed["irreps_scalars"]},
                    {"irreps_gates", parsed["irreps_gates"]},
                    {"irreps_gated", parsed["irreps_gated"]}}},
        {"blocks", {{"irreps_in", blocks_json(blocks["irreps_in"])},
                    {"irreps_out", blocks_json(blocks["irreps_out"])},
                    {"irreps_scalars", blocks_json(blocks["irreps_scalars"])},
                    {"irreps_gates", blocks_json(blocks["irreps_gates"])},
                    {"irreps_gated", blocks_json(blocks["irreps_gated"])}}},
        {"dimensions", {{"irreps_in", dimensions["irreps_in"]},
                        {"irreps_out", dimensions["irreps_out"]},
                        {"irreps_scalars", dimensions["irreps_scalars"]},
                        {"irreps_gates", dimensions["irreps_gates"]},
                        {"irreps_gated", dimensions["irreps_gated"]}}},
        {"scalar_activation",
         {{"name", "silu"}, {"constants", scalar_constants}}},
        {"gate_activation", {{"name", "sigmoid"}, {"constants", gate_constants}}},
        {"pairing", std::move(pairing)}};
}

json product_descriptor(
    long long index, const json& definition, bool last, bool keep_last)
{
    const std::string name = "products[" + std::to_string(index) + "]";
    if (!definition.is_object())
        throw std::invalid_argument(name + " must be an object");
    if (!(definition.contains("use_sc") && definition.at("use_sc").is_boolean()
          && definition.at("use_sc").get<bool>()))
        throw std::invalid_argument(name + " must use a skip connection");
    if (!(definition.contains("use_agnostic_product")
          && definition.at("use_agnostic_product").is_boolean()
          && definition.at("use_agnostic_product").get<bool>()))
        throw std::invalid_argument(name + " must use an agnostic product");
    const json& symmetric =
        require_object(definition, "symmetric_contractions", name.c_str());
    auto [irreps_in, input_blocks] = irrep_pair(
        symmetric, "irreps_in", name + ".symmetric_contractions.irreps_in");
    auto [irreps_out, output_blocks] = irrep_pair(
        symmetric, "irreps_out", name + ".symmetric_contractions.irreps_out");
    const long long channels = input_blocks.empty() ? 0 : input_blocks[0].multiplicity;
    bool input_ok = input_blocks.size() == 3 || input_blocks.size() == 4;
    for (std::size_t block_index = 0; block_index < input_blocks.size(); ++block_index) {
        const auto& block = input_blocks[block_index];
        input_ok = input_ok && block.multiplicity == channels
            && block.l == static_cast<long long>(block_index)
            && block.parity == (block_index % 2 == 0 ? "e" : "o");
    }
    if (!input_ok)
        throw std::invalid_argument(name + " input irreps are outside the MH-1 support matrix");
    // Admissible product-output patterns. Interior MH-1 layers keep the l=0/1
    // node features; the final MH-1 layer collapses them to one even scalar;
    // the Polar policy retains every product through l=1 (optionally
    // l=2) except for its single scalar layer — the same policy
    // the whole-module node program applies (`MaceMH1FinalOutputPolicy`).
    std::vector<std::vector<std::pair<long long, long long>>> admissible;
    if (keep_last && !(last && index == 0)) {
        admissible.push_back({{channels, 0}, {channels, 1}});
        admissible.push_back({{channels, 0}, {channels, 1}, {channels, 2}});
    } else if (last) {
        admissible.push_back({{channels, 0}});
    } else {
        admissible.push_back({{channels, 0}, {channels, 1}});
    }
    bool output_ok = false;
    for (const auto& expected_output : admissible) {
        bool match = output_blocks.size() == expected_output.size();
        for (std::size_t block_index = 0;
             match && block_index < output_blocks.size(); ++block_index) {
            match = block_index < expected_output.size()
                && output_blocks[block_index].multiplicity
                    == expected_output[block_index].first
                && output_blocks[block_index].l
                    == expected_output[block_index].second
                && output_blocks[block_index].parity
                    == (output_blocks[block_index].l % 2 == 0 ? "e" : "o");
        }
        output_ok = output_ok || match;
    }
    if (!output_ok)
        throw std::invalid_argument(name + " output irreps are outside the MH-1 support matrix");
    for (const char* field : {"node_feats_irreps", "target_irreps"}) {
        auto [declared, unused] =
            irrep_pair(definition, field, name + "." + field);
        (void)unused;
        if (declared != irreps_out)
            throw std::invalid_argument(name + "." + field + " is inconsistent");
    }
    const json linear = linear_descriptor(
        require_object(definition, "linear", name.c_str()), name + ".linear",
        true);
    if (linear.at("irreps").at("input") != irreps_out
        || linear.at("irreps").at("output") != irreps_out)
        throw std::invalid_argument(name + ".linear irreps are inconsistent");

    const json& contractions = require_array(symmetric, "contractions", name.c_str());
    if (contractions.size() != output_blocks.size())
        throw std::invalid_argument(name + " contraction outputs are inconsistent");
    long long angular_dimension = 0;
    for (const auto& block : input_blocks)
        angular_dimension += block.components;

    json block_programs = json::array();
    json flat_terms = json::array();
    json components = json::array();
    long long coefficient_offset = 0;
    long long angular_offset = 0;
    const json coefficient_order = {"block", "output_component",
                                    "degree_then_lexicographic_term", "element",
                                    "channel"};
    for (std::size_t block_index = 0; block_index < output_blocks.size(); ++block_index) {
        const json& raw = contractions[block_index];
        if (!raw.is_object())
            throw std::invalid_argument(
                name + ".contractions[" + std::to_string(block_index)
                + "] must be an object");
        const long long correlation =
            integer_field(raw, "correlation", "correlation", 1);
        if (correlation != 3)
            throw std::invalid_argument(name + " requires correlation-three contractions");
        const json& weights = require_array(raw, "weights", name.c_str());
        const json& u_tensors = require_array(raw, "u_tensors", name.c_str());
        if (static_cast<long long>(weights.size()) != correlation - 1)
            throw std::invalid_argument(name + " contraction weights are inconsistent");
        if (static_cast<long long>(u_tensors.size()) != correlation)
            throw std::invalid_argument(name + " U tensors are inconsistent");

        const IrrepBlock& output_block = output_blocks[block_index];
        const long long width = output_block.components;
        std::vector<std::set<std::pair<long long, std::vector<long long>>>> component_terms(
            static_cast<std::size_t>(width));
        json degree_programs = json::array();
        long long element_count = -1;
        for (long long degree = 1; degree <= correlation; ++degree) {
            const long long output_axes = output_block.l == 0 ? 0 : 1;
            const json wrapper = {{"u", u_tensors[degree - 1]}};
            const auto u_shape =
                tensor_shape(wrapper, "u", degree + output_axes + 1);
            const auto u_values =
                tensor_numbers(wrapper, "u", degree + output_axes + 1);
            if (output_axes != 0 && u_shape[0] != width)
                throw std::invalid_argument(name + " U output shape is inconsistent");
            for (long long axis = 0; axis < degree; ++axis)
                if (u_shape[static_cast<std::size_t>(output_axes + axis)]
                    != angular_dimension)
                    throw std::invalid_argument(
                        name + " U angular shape is inconsistent");
            const long long parameters = u_shape.back();
            if (parameters <= 0)
                throw std::invalid_argument(name + " U parameter count must be positive");
            const json& selected_weights = degree == correlation
                ? require_member(raw, "weights_max", name.c_str())
                : weights[weights.size() - static_cast<std::size_t>(degree)];
            const json weight_wrapper = {{"weights", selected_weights}};
            const auto weight_shape = tensor_shape(weight_wrapper, "weights", 3);
            if (weight_shape.size() != 3 || weight_shape[0] != 1
                || weight_shape[1] != parameters || weight_shape[2] != channels)
                throw std::invalid_argument(
                    name + " contraction weight shape is inconsistent");
            if (element_count < 0)
                element_count = weight_shape[0];
            else if (element_count != weight_shape[0])
                throw std::invalid_argument(
                    name + " element dimensions are inconsistent");
            long long tuple_count = 1;
            for (long long axis = 0; axis < degree; ++axis)
                tuple_count *= angular_dimension;
            for (long long component = 0; component < width; ++component) {
                const long long component_base = output_axes != 0
                    ? component * tuple_count * parameters
                    : 0;
                for (long long tuple_index = 0; tuple_index < tuple_count; ++tuple_index) {
                    const long long value_base = component_base + tuple_index * parameters;
                    bool nonzero = false;
                    for (long long parameter = 0; parameter < parameters; ++parameter) {
                        if (u_values[static_cast<std::size_t>(value_base + parameter)]
                            != 0.0) {
                            nonzero = true;
                            break;
                        }
                    }
                    if (!nonzero)
                        continue;
                    long long remainder = tuple_index;
                    std::vector<long long> angular_indices(
                        static_cast<std::size_t>(degree), 0);
                    for (long long axis = degree - 1; axis >= 0; --axis) {
                        angular_indices[static_cast<std::size_t>(axis)] =
                            remainder % angular_dimension;
                        remainder /= angular_dimension;
                    }
                    std::sort(angular_indices.begin(), angular_indices.end());
                    component_terms[static_cast<std::size_t>(component)].insert(
                        {degree, angular_indices});
                }
            }
            json u_shape_json = json::array();
            for (const auto extent : u_shape)
                u_shape_json.push_back(extent);
            json weight_shape_json = json::array();
            for (const auto extent : weight_shape)
                weight_shape_json.push_back(extent);
            degree_programs.push_back({{"degree", degree},
                                       {"parameters", parameters},
                                       {"u_shape", std::move(u_shape_json)},
                                       {"weight_shape", std::move(weight_shape_json)}});
        }
        const std::size_t block_term_begin = flat_terms.size();
        for (long long component = 0; component < width; ++component) {
            const std::size_t term_begin = flat_terms.size();
            for (const auto& [degree, angular_indices] :
                 component_terms[static_cast<std::size_t>(component)]) {
                json indices_json = json::array();
                for (const auto value : angular_indices)
                    indices_json.push_back(value);
                flat_terms.push_back(
                    {{"index", static_cast<long long>(flat_terms.size())},
                     {"output_block", static_cast<long long>(block_index)},
                     {"block_component", component},
                     {"degree", degree},
                     {"angular_indices", std::move(indices_json)}});
            }
            components.push_back(
                {{"output_block", static_cast<long long>(block_index)},
                 {"block_component", component},
                 {"output_component_offset", output_block.offset + component * channels},
                 {"output_channel_stride", 1},
                 {"term_begin", static_cast<long long>(term_begin)},
                 {"term_end", static_cast<long long>(flat_terms.size())}});
        }
        const long long term_count =
            static_cast<long long>(flat_terms.size() - block_term_begin);
        const long long coefficient_count = term_count * element_count * channels;
        block_programs.push_back(
            {{"index", static_cast<long long>(block_index)},
             {"l", output_block.l},
             {"parity", output_block.parity},
             {"width", width},
             {"angular_offset", angular_offset},
             {"term_begin", static_cast<long long>(block_term_begin)},
             {"term_end", static_cast<long long>(flat_terms.size())},
             {"degree_programs", std::move(degree_programs)},
             {"runtime_coefficients",
              {{"element_count", element_count},
               {"channel_count", channels},
               {"offset", coefficient_offset},
               {"count", coefficient_count},
               {"order", coefficient_order},
               {"source", "runtime_folded_u_times_contraction_weights"}}}});
        coefficient_offset += coefficient_count;
        angular_offset += width;
    }
    if (flat_terms.empty())
        throw std::invalid_argument(name + " compiled product topology is empty");
    json angular_layout = json::array();
    for (const auto& block : input_blocks) {
        for (long long component = 0; component < block.components; ++component) {
            angular_layout.push_back(
                {{"angular_index", static_cast<long long>(angular_layout.size())},
                 {"component_offset", block.offset + component * channels},
                 {"channel_stride", 1}});
        }
    }
    json input_blocks_json = blocks_json(input_blocks);
    json output_blocks_json = blocks_json(output_blocks);
    return {
        {"index", index},
        {"irreps", {{"input", irreps_in}, {"output", irreps_out}}},
        {"blocks", {{"input", std::move(input_blocks_json)},
                    {"output", std::move(output_blocks_json)}}},
        {"dimensions",
         {{"channels", channels},
          {"angular", angular_dimension},
          {"input", irrep_dimension(input_blocks)},
          {"output", irrep_dimension(output_blocks)}}},
        {"correlation", 3},
        {"use_sc", true},
        {"use_agnostic_product", true},
        {"feature_layout", "ir_mul"},
        {"angular_layout", std::move(angular_layout)},
        {"blocks_program", std::move(block_programs)},
        {"components", std::move(components)},
        {"terms", std::move(flat_terms)},
        {"runtime_coefficient_count", coefficient_offset},
        {"linear", linear}};
}

json readout_descriptor(long long index, const json& definition, bool last)
{
    const std::string name = "readouts[" + std::to_string(index) + "]";
    if (!definition.is_object())
        throw std::invalid_argument(name + " must be an object");
    const std::string readout_class = text(definition, "class");
    if (!last) {
        if (readout_class != "LinearReadoutBlock")
            throw std::invalid_argument(
                "MH-1 node generation requires a linear readout for every layer "
                "but the last, and a nonlinear readout for the last");
        const json linear = linear_descriptor(
            require_object(definition, "linear", name.c_str()), name + ".linear");
        if (linear.at("irreps").at("output") != "1x0e")
            throw std::invalid_argument(name + " must produce one even scalar");
        return {{"index", index}, {"class", readout_class}, {"linear", linear}};
    }
    if (readout_class != "NonLinearReadoutBlock"
        && readout_class != "NonLinearBiasReadoutBlock")
        throw std::invalid_argument(
            "MH-1 node generation requires a linear readout for every layer but "
            "the last, and a nonlinear readout for the last");
    const json linear_1 = linear_descriptor(
        require_object(definition, "linear_1", name.c_str()), name + ".linear_1");
    const json linear_2 = linear_descriptor(
        require_object(definition, "linear_2", name.c_str()), name + ".linear_2");
    if (linear_1.at("irreps").at("output") != linear_2.at("irreps").at("input"))
        throw std::invalid_argument(name + " hidden irreps are inconsistent");
    if (linear_2.at("irreps").at("output") != "1x0e")
        throw std::invalid_argument(name + " must produce one even scalar");
    for (const auto& block : linear_1.at("blocks").at("output"))
        if (block.at("l").get<long long>() != 0 || block.at("parity") != "e")
            throw std::invalid_argument(name + " hidden irreps must be even scalars");
    if (text(definition, "activation") != "silu")
        throw std::invalid_argument(name + ".activation must be 'silu'");
    const json& constants_value =
        require_member(definition, "activation_constants", name.c_str());
    if (!constants_value.is_array()
        || constants_value.size() != linear_1.at("blocks").at("output").size())
        throw std::invalid_argument(name + " activation count is inconsistent");
    json constants = json::array();
    for (const auto& item : constants_value)
        constants.push_back(number_value(item, "activation_constant"));
    json descriptor = {{"index", index}, {"class", readout_class},
                       {"linear_1", linear_1},
                       {"activation", {{"name", "silu"}, {"constants", constants}}},
                       {"linear_2", linear_2}};
    // The bias variant inserts one square hidden linear between the two
    // activated linears (MACE's `NonLinearBiasReadoutBlock`); the stage
    // renders it as the same generated linear primitive, packed between
    // linear_1 and linear_2 so the forward order is the pack order.
    if (readout_class == "NonLinearBiasReadoutBlock") {
        const json linear_mid = linear_descriptor(
            require_object(definition, "linear_mid", name.c_str()),
            name + ".linear_mid");
        if (linear_mid.at("irreps").at("input") != linear_1.at("irreps").at("output")
            || linear_mid.at("irreps").at("output")
                != linear_2.at("irreps").at("input"))
            throw std::invalid_argument(
                name + " linear_mid irreps are inconsistent");
        descriptor["linear_mid"] = linear_mid;
    }
    return descriptor;
}

struct RuntimeEntry {
    std::string name;
    std::string kind;
    json descriptor;
    long long count = 0;
    bool has_layout = false;
};

json runtime_parameter_pack(const std::string& role, const std::vector<RuntimeEntry>& entries)
{
    json segments = json::array();
    long long offset = 0;
    for (const auto& entry : entries) {
        json segment = {{"name", entry.name}, {"kind", entry.kind}, {"offset", offset}};
        if (entry.kind == "e3_linear" || entry.kind == "affine_mlp") {
            segment["count"] = entry.count;
            segment["layout"] = entry.descriptor.at("runtime_parameters");
        } else {
            segment["count"] = entry.count;
        }
        if (entry.count <= 0)
            throw std::invalid_argument("runtime scalar/coefficient counts must be positive");
        segments.push_back(std::move(segment));
        offset += entry.count;
    }
    json pack = {{"tag", kRuntimeLayoutTag},
                 {"role", role},
                 {"scalar_type", "float32"},
                 {"segments", std::move(segments)},
                 {"parameter_count", offset}};
    pack["fingerprint"] = prefixed_fingerprint(pack);
    return pack;
}

RuntimeEntry linear_runtime_entry(const std::string& name, const json& descriptor)
{
    RuntimeEntry entry;
    entry.name = name;
    entry.kind = "e3_linear";
    entry.descriptor = descriptor;
    entry.count = descriptor.at("runtime_parameters").at("parameter_count").get<long long>();
    entry.has_layout = true;
    return entry;
}

std::vector<RuntimeEntry> readout_runtime_entries(const json& descriptor)
{
    std::vector<RuntimeEntry> entries;
    if (descriptor.at("class") == "LinearReadoutBlock") {
        entries.push_back(linear_runtime_entry("linear", descriptor.at("linear")));
        return entries;
    }
    entries.push_back(linear_runtime_entry("linear_1", descriptor.at("linear_1")));
    if (descriptor.contains("linear_mid"))
        entries.push_back(linear_runtime_entry("linear_mid", descriptor.at("linear_mid")));
    entries.push_back(linear_runtime_entry("linear_2", descriptor.at("linear_2")));
    return entries;
}

// ---------------------------------------------------------------------------
// MH1 projected model: embedded v3 contract interactions plus the native v4
// node-program/readout descriptors the stage bodies consume.
// ---------------------------------------------------------------------------

json channel_block(const json& block)
{
    return {{"multiplicity", integer_field(block, "multiplicity", "block multiplicity", 1)},
            {"l", integer_field(block, "l", "block l")},
            {"parity", text(block, "parity")}};
}

struct NodeLayer {
    json linears;
    json gate;
    json product;
    json readout;
};

struct Mh1Projection {
    json interactions;
    json radial;
    json embedding;
    std::vector<NodeLayer> layers;
    json packet_extents;
};

Mh1Projection project_mh1_model(const json& model)
{
    if (!model.is_object())
        throw std::invalid_argument("MH1 stage resolution requires a model object");
    const std::string model_type = text(model, "model_type");
    if (model_type != "MACE_Nonlinear" && model_type != "MACE_Polar")
        throw std::invalid_argument(
            "MH1 stage projection requires a MACE_Nonlinear or MACE_Polar model, "
            "got '" + model_type + "'");
    // The polar family's keep-last policy, gated on the family identity exactly
    // as the shared backbone schema gates it: the last layer retains its node
    // features and the final readout maps them to a scalar.
    const bool keep_last = model_type == "MACE_Polar"
        && model.contains("polar") && model.at("polar").is_object()
        && model.at("polar").contains("keep_last_layer_irreps")
        && model.at("polar").at("keep_last_layer_irreps").is_boolean()
        && model.at("polar").at("keep_last_layer_irreps").get<bool>();
    if (model.contains("first_interaction_residual")
        && truthy_json(model.at("first_interaction_residual")))
        throw std::invalid_argument(
            "first-interaction residual MH1 models are unsupported by the staged "
            "pipeline; use whole-module execution");
    if ((model.contains("has_field_coupling")
         && truthy_json(model.at("has_field_coupling")))
        || (model.contains("field_couplings")
            && model.at("field_couplings").is_array()
            && !model.at("field_couplings").empty()))
        throw std::invalid_argument(
            "field-coupled MH1 models are unsupported by the staged pipeline; "
            "use whole-module execution");

    if (!model.contains("execution_contracts")
        || !model.at("execution_contracts").is_object())
        throw std::invalid_argument(
            "MH1 stage projection requires the model's embedded MH1_UVU execution "
            "contract; re-export the checkpoint");
    const json& contracts = model.at("execution_contracts");
    if (!contracts.contains("MH1_UVU") || !contracts.at("MH1_UVU").is_object())
        throw std::invalid_argument(
            "MH1 stage projection requires the model's embedded MH1_UVU execution "
            "contract; re-export the checkpoint");
    const json& contract = contracts.at("MH1_UVU");
    const json& interactions = require_array(contract, "interactions", "MH1_UVU");
    const json& radial = require_object(contract, "radial", "MH1_UVU");
    const long long radial_dimension = integer_field(radial, "embedding_dimension",
        "MH1_UVU radial embedding dimension", 1);
    if (interactions.empty() || interactions.size() > 3)
        throw std::invalid_argument("MH1 stage bundles require one to three interactions");
    const json& raw_interactions = require_array(model, "interactions", "MH1 model");
    const json& products = require_array(model, "products", "MH1 model");
    const json& readouts = require_array(model, "readouts", "MH1 model");
    const std::size_t count = raw_interactions.size();
    if (products.size() != count || readouts.size() != count
        || interactions.size() != count)
        throw std::invalid_argument(
            "MH-1 node generation requires one product and readout per interaction");

    Mh1Projection projection;
    projection.interactions = interactions;
    projection.radial = radial;
    projection.embedding = linear_descriptor(
        require_object(model, "node_embedding", "MH1 model"), "node_embedding");
    for (const auto& block :
         projection.embedding.at("blocks").at("input")) {
        if (block.at("l").get<long long>() != 0 || block.at("parity") != "e")
            throw std::invalid_argument(
                "MH-1 node embedding must contain only even scalars");
    }
    for (const auto& block :
         projection.embedding.at("blocks").at("output")) {
        if (block.at("l").get<long long>() != 0 || block.at("parity") != "e")
            throw std::invalid_argument(
                "MH-1 node embedding must contain only even scalars");
    }
    if (projection.embedding.at("blocks").at("input").size() != 1
        || projection.embedding.at("blocks").at("output").size() != 1
        || projection.embedding.at("instructions").size() != 1
        || projection.embedding.at("instructions").at(0).at("input_block")
               .get<long long>() != 0
        || projection.embedding.at("instructions").at(0).at("output_block")
               .get<long long>() != 0)
        throw std::invalid_argument(
            "MH-1 node embedding must be one direct scalar table lookup");
    // M2.1 composes the layer-0 input away into per-element tables, which is
    // exact only when that input is the one-hot species vector over the
    // model's element domain. A wider or reordered embedding input has no
    // per-element table representation, so refuse by item name.
    const json& model_indices = require_array(model, "model_indices", "MH1 model");
    if (static_cast<std::size_t>(projection.embedding.at("blocks").at("input")
            .at(0).at("multiplicity").get<long long>())
        != model_indices.size())
        throw std::invalid_argument(
            "MH-1 node_embedding.irreps_in must be the one-hot species input ("
            + std::to_string(model_indices.size()) + "x0e); got "
            + projection.embedding.at("irreps").at("input").get<std::string>());

    std::string input_irreps = projection.embedding.at("irreps").at("output")
        .get<std::string>();
    for (std::size_t index = 0; index < count; ++index) {
        const bool last = index + 1 == count;
        const std::string label = "interactions[" + std::to_string(index) + "]";
        const json& interaction = raw_interactions[index];
        if (!interaction.is_object())
            throw std::invalid_argument(label + " must be an object");
        const json& tensor_irreps = require_object(
            interactions[index], "irreps", "MH1_UVU interaction");
        const json product = product_descriptor(
            static_cast<long long>(index), products[index], last, keep_last);
        const json readout = readout_descriptor(
            static_cast<long long>(index), readouts[index], last && count > 1);

        NodeLayer layer;
        layer.product = product;
        layer.readout = readout;
        layer.gate = gate_descriptor(
            require_object(interaction, "gate", label.c_str()), label + ".gate");
        const std::array<std::pair<const char*, const char*>, 5> linear_keys = {{
            {"linear_up", "linear_up"},
            {"linear_res", "linear_res"},
            {"skip_tp", "skip"},
            {"linear_1", "linear_1"},
            {"linear_2", "linear_2"},
        }};
        for (const auto& [key, payload_key] : linear_keys) {
            layer.linears[payload_key] = linear_descriptor(
                require_object(interaction, key, label.c_str()),
                label + "." + key, true);
        }
        if (layer.linears.at("linear_up").at("irreps").at("input")
                != input_irreps)
            throw std::invalid_argument(label + ".linear_up input is inconsistent");
        if (layer.linears.at("skip").at("irreps").at("input") != input_irreps)
            throw std::invalid_argument(label + ".skip_tp input is inconsistent");
        if (layer.linears.at("linear_up").at("irreps").at("output")
            != tensor_irreps.at("irreps_in1"))
            throw std::invalid_argument(label + ".linear_up output is inconsistent");
        if (layer.linears.at("linear_res").at("irreps").at("input")
                != layer.linears.at("linear_up").at("irreps").at("output")
            || layer.linears.at("linear_res").at("irreps").at("output")
                != layer.gate.at("irreps").at("irreps_in"))
            throw std::invalid_argument(label + ".linear_res is inconsistent");
        if (layer.linears.at("linear_1").at("irreps").at("input")
                != tensor_irreps.at("irreps_out")
            || layer.linears.at("linear_1").at("irreps").at("output")
                != layer.gate.at("irreps").at("irreps_in"))
            throw std::invalid_argument(label + ".linear_1 is inconsistent");
        if (layer.linears.at("linear_2").at("irreps").at("input")
                != layer.gate.at("irreps").at("irreps_out")
            || layer.linears.at("linear_2").at("irreps").at("output")
                != product.at("irreps").at("input"))
            throw std::invalid_argument(label + ".linear_2 is inconsistent");
        if (layer.linears.at("skip").at("irreps").at("output")
            != product.at("irreps").at("output"))
            throw std::invalid_argument(label + ".skip_tp output is inconsistent");
        const json& readout_input = readout.at("class") == "LinearReadoutBlock"
            ? readout.at("linear").at("irreps").at("input")
            : readout.at("linear_1").at("irreps").at("input");
        if (readout_input != product.at("irreps").at("output"))
            throw std::invalid_argument(
                "readouts[" + std::to_string(index) + "] input is inconsistent");
        for (const char* scalar : {"alpha", "beta"})
            (void)number_value(
                require_member(interaction, scalar, label.c_str()),
                (label + "." + scalar).c_str());
        input_irreps = product.at("irreps").at("output").get<std::string>();
        projection.layers.push_back(std::move(layer));
    }

    const long long layer_count_v4 = static_cast<long long>(projection.layers.size());
    const json embedding_parameters =
        projection.embedding.at("runtime_parameters").at("parameter_count");
    // The packet carries both width axes per layer, so a model whose layers
    // disagree resolves: each layer keeps its own node and edge width and the
    // packet-global pair is the maximum the arenas are sized from. A layer's
    // edge width is only expressible when every one of its tensor-product
    // paths shares it, which is the tie the Python packet projection enforces.
    std::vector<long long> layer_node;
    std::vector<long long> layer_edge;
    layer_node.reserve(projection.layers.size());
    layer_edge.reserve(projection.layers.size());
    for (std::size_t index = 0; index < projection.layers.size(); ++index) {
        const NodeLayer& layer = projection.layers[index];
        layer_node.push_back(layer.linears.at("linear_up").at("dimensions")
            .at("input").get<long long>());
        const json& interaction = interactions.at(index);
        long long path_channels = -1;
        for (const auto& path : interaction.at("paths")) {
            const long long multiplicity = integer_field(
                require_object(path, "input_1", "MH1_UVU interaction path"),
                "multiplicity", "MH1_UVU interaction path multiplicity", 1);
            if (path_channels < 0)
                path_channels = multiplicity;
            else if (multiplicity != path_channels)
                throw std::invalid_argument(
                    "MH1 pipeline packets require a tied channel width within "
                    "each interaction layer");
        }
        const long long declared_edge = integer_field(
            require_object(interaction, "dimensions", "MH1_UVU interaction"),
            "channels", "MH1_UVU interaction channels", 1);
        // The declared width must be the tie itself, so a hand-edited contract
        // carrying one number in `dimensions` and another in its paths is
        // refused here exactly as the Python projection refuses it. Without
        // this the packet would size the layer's arenas from a width no path
        // uses: the paths are what the rendered kernels dereference.
        if (declared_edge != path_channels)
            throw std::invalid_argument(
                "MH1 pipeline packets require a tied channel width within "
                "each interaction layer");
        layer_edge.push_back(declared_edge);
    }
    long long l_max = 0;
    const auto scan_blocks = [&l_max](const json& blocks) {
        for (const auto& block : blocks)
            l_max = std::max(l_max, block.at("l").get<long long>());
    };
    scan_blocks(projection.embedding.at("blocks").at("input"));
    scan_blocks(projection.embedding.at("blocks").at("output"));
    for (const auto& layer : projection.layers) {
        for (const auto& item : layer.linears.items()) {
            scan_blocks(item.value().at("blocks").at("input"));
            scan_blocks(item.value().at("blocks").at("output"));
        }
        for (const auto& item : layer.gate.at("blocks").items())
            scan_blocks(item.value());
        scan_blocks(layer.product.at("blocks").at("input"));
        scan_blocks(layer.product.at("blocks").at("output"));
        scan_blocks(layer.product.at("linear").at("blocks").at("input"));
        scan_blocks(layer.product.at("linear").at("blocks").at("output"));
        for (const char* key : {"linear", "linear_1", "linear_mid", "linear_2"})
            if (layer.readout.contains(key)) {
                scan_blocks(layer.readout.at(key).at("blocks").at("input"));
                scan_blocks(layer.readout.at(key).at("blocks").at("output"));
            }
    }
    for (const auto& interaction : interactions)
        for (const auto& path : interaction.at("paths")) {
            for (const char* key : {"input_1", "input_2", "output"}) {
                const json block = channel_block(path.at(key));
                l_max = std::max(l_max, block.at("l").get<long long>());
            }
        }
    const long long channels = *std::max_element(layer_node.begin(), layer_node.end());
    const long long edge_channels =
        *std::max_element(layer_edge.begin(), layer_edge.end());
    const long long tree_species = static_cast<long long>(model_indices.size());
    projection.packet_extents = {
        {"identity", mh1_pipeline::mh1_pipeline_identity_for(count)},
        {"layers", layer_count_v4},
        {"types", projection.embedding.at("dimensions").at("input")},
        {"channels", channels},
        {"l_max", l_max},
        {"radial", radial_dimension},
        {"edge_channels", edge_channels},
        {"product_tree_species", tree_species}};
    for (std::size_t index = 0; index < projection.layers.size(); ++index) {
        const NodeLayer& layer = projection.layers[index];
        const json& readout = layer.readout;
        // M2.2 composed readout arenas (must match mh1_packet_extents):
        // layer 0 carries `q` [CN]; layer 1 carries U^T, V^T [CN][H],
        // B [T][H], w2 [H], and c [1], plus Wmid [H][H] and bmid [H] when
        // the readout class has the mid linear. CN is the single l = 0
        // readout input block's multiplicity and H the first nonlinear
        // readout linear's output width, T the exported species count.
        const json& readout_linear0 = readout.contains("linear")
            ? readout.at("linear")
            : readout.at("linear_1");
        long long readout_cn = 0;
        bool readout_cn_seen = false;
        for (const auto& block : readout_linear0.at("blocks").at("input")) {
            if (block.at("l").get<long long>() != 0)
                continue;
            if (readout_cn_seen)
                throw std::invalid_argument(
                    "MH1 composed readout needs exactly one l = 0 readout "
                    "input block per layer");
            readout_cn_seen = true;
            readout_cn = block.at("multiplicity").get<long long>();
        }
        if (!readout_cn_seen)
            throw std::invalid_argument(
                "MH1 composed readout needs exactly one l = 0 readout "
                "input block per layer");
        long long readout_parameters = readout_cn;
        if (!readout.contains("linear")) {
            const long long hidden =
                readout_linear0.at("dimensions").at("output").get<long long>();
            const long long species =
                projection.embedding.at("dimensions").at("input").get<long long>();
            // The class, not the tensors, selects the mid linear: the
            // descriptor carries `linear_mid` only for the bias class.
            const bool has_mid =
                readout.value("class", std::string())
                == "NonLinearBiasReadoutBlock";
            readout_parameters = layer_count_v4 * readout_cn * hidden + species * hidden
                + (has_mid ? hidden * hidden + hidden : 0) + hidden + 1;
        }
        const json& interaction = interactions[index];
        const auto mlp_parameters = [&interaction](const char* key) {
            long long total = 0;
            for (const auto& mlp_layer : interaction.at(key).at("layers")) {
                const std::string type = text(mlp_layer, "type");
                if (type == "linear")
                    total += mlp_layer.at("output_dimension").get<long long>()
                        * mlp_layer.at("input_dimension").get<long long>()
                        + mlp_layer.at("output_dimension").get<long long>();
                else if (type == "layer_norm")
                    total += 2 * mlp_layer.at("dimension").get<long long>();
            }
            return total;
        };
        projection.packet_extents["layer_" + std::to_string(index)] = {
            {"channels", layer_node[index]},
            {"edge_channels", layer_edge[index]},
            {"product_correlation", layer.product.at("correlation")},
            {"node_embedding", index == 0 ? embedding_parameters : json(0)},
            {"linear_up", layer.linears.at("linear_up").at("runtime_parameters")
                              .at("parameter_count")},
            {"linear_res", layer.linears.at("linear_res").at("runtime_parameters")
                               .at("parameter_count")},
            {"skip", layer.linears.at("skip").at("runtime_parameters")
                         .at("parameter_count")},
            {"linear_1", layer.linears.at("linear_1").at("runtime_parameters")
                             .at("parameter_count")},
            {"linear_2", layer.linears.at("linear_2").at("runtime_parameters")
                             .at("parameter_count")},
            {"product_linear", layer.product.at("linear").at("runtime_parameters")
                                   .at("parameter_count")},
            {"folded_correlation_coefficients",
             layer.product.at("runtime_coefficient_count")},
            {"product_tree_weights",
             [&]() -> long long {
                 if (!model.contains("native_tree_stage"))
                     return tree_species * (index == 0 ? 29 : 13)
                         * layer.product.at("dimensions")
                               .at("channels").get<long long>();
                 const json& stage = model.at("native_tree_stage")
                     .at("stages").at("M" + std::to_string(index));
                 const json& weights = stage.at("weights");
                 return tree_species
                     * stage.at("num_m").get<long long>()
                     * static_cast<long long>(
                         weights.at(0).at(0).size());
             }()},
            {"normalization_alpha_beta", 2},
            {"gate_scalars", layer.gate.at("dimensions").at("irreps_scalars")},
            {"gate_channels", layer.gate.at("dimensions").at("irreps_gates")},
            {"readout", readout_parameters},
            {"conditioned_mlp", mlp_parameters("conditioned_mlp")},
            {"density_mlp", mlp_parameters("density_mlp")}};
    }
    return projection;
}

// ---------------------------------------------------------------------------
// Access contracts
// ---------------------------------------------------------------------------

struct AccessEntry {
    std::string kind;
    bool nonzero = false;
    bool atomic = false;
};

using AccessMap = std::map<std::string, AccessEntry>;

void add_read_only(
    AccessMap& table, const std::string& prefix,
    std::initializer_list<const char*> fields, bool nonzero = false)
{
    for (const char* field : fields)
        table[prefix + field] = {"read_only", nonzero, false};
}

void add_kind(
    AccessMap& table, const std::string& prefix,
    std::initializer_list<const char*> fields, const char* kind)
{
    for (const char* field : fields)
        table[prefix + field] = {kind, false, false};
}

AccessMap radial_access()
{
    AccessMap table;
    add_read_only(table, "forward_args.",
        {"radial", "node_types", "num_neigh", "first_neigh", "neigh_indices",
         "neigh_types", "radius", "harmonics_values", "neighbor_features",
         "output_mask"});
    add_read_only(table, "forward_args.",
        {"radial", "harmonics_values", "neighbor_features", "output_mask"}, true);
    add_kind(table, "forward_args.", {"node_density"}, "read_modify_write");
    add_kind(table, "forward_args.", {"output"}, "overwrite");
    add_read_only(table, "source_args.",
        {"radial", "node_types", "neigh_indices", "neigh_types",
         "receiver_offsets", "radius", "output_adjoint", "output_mask",
         "node_density_adjoint"});
    add_read_only(table, "source_args.",
        {"radial", "output_adjoint", "output_mask", "node_density_adjoint"}, true);
    // The reverse is receiver-owned in both execution spaces: every receiver
    // block scatters its edges' source contributions, so a source row is
    // shared across blocks; the host adds ordinarily, the device atomically.
    table["source_args.source_adjoint"] = {"read_modify_write", false, true};
    add_read_only(table, "edge_args.",
        {"xyz", "radius", "radial", "harmonics_values", "harmonics_gradients",
         "neighbor_features", "output_adjoint"});
    add_read_only(table, "edge_args.",
        {"radial", "harmonics_values", "neighbor_features", "output_adjoint"}, true);
    add_kind(table, "edge_args.", {"directed_forces"}, "read_modify_write");
    return table;
}

AccessMap message_access()
{
    AccessMap table;
    add_read_only(table, "forward_args.",
        {"num_neigh", "first_neigh", "neigh_indices", "input_1", "input_2",
         "weights", "output_mask"});
    add_read_only(table, "forward_args.",
        {"input_1", "input_2", "weights", "output_mask"}, true);
    add_kind(table, "forward_args.", {"output"}, "overwrite");
    // The message reverse is receiver-owned in both execution spaces: every
    // receiver block scatters its edges' source contributions, so a source
    // row is shared across blocks; the host adds ordinarily, the device
    // atomically.
    add_read_only(table, "reverse_args.",
        {"neigh_indices", "receiver_offsets",
         "input_1", "input_2", "weights", "output_mask", "output_adjoint"});
    add_read_only(table, "reverse_args.",
        {"input_1", "input_2", "weights", "output_mask", "output_adjoint"}, true);
    table["reverse_args.source_adjoint"] = {"read_modify_write", false, true};
    add_kind(table, "reverse_args.",
        {"weight_adjoint", "harmonics_adjoint"}, "read_modify_write");
    return table;
}

AccessMap conditioning_access()
{
    AccessMap table;
    add_read_only(table, "forward_args.",
        {"source_types", "target_indices", "node_types", "active_receivers",
         "receiver_offsets", "edge_cutoff_scale"});
    add_read_only(table, "forward_args.",
        {"radial", "convolution_source_contributions",
         "convolution_target_contributions", "density_source_contributions",
         "density_target_contributions", "convolution_parameters",
         "density_parameters"}, true);
    add_kind(table, "forward_args.", {"edge_phi"}, "overwrite");
    add_kind(table, "forward_args.", {"node_density"}, "read_modify_write");
    add_read_only(table, "reverse_args.",
        {"source_types", "target_indices", "node_types", "edge_cutoff_scale"});
    add_read_only(table, "reverse_args.",
        {"radial", "convolution_source_contributions",
         "convolution_target_contributions", "density_source_contributions",
         "density_target_contributions", "convolution_parameters",
         "density_parameters", "edge_phi_adjoint", "node_density_adjoint"}, true);
    add_kind(table, "reverse_args.",
        {"radial_adjoint", "edge_cutoff_scale_adjoint"}, "read_modify_write");
    return table;
}

AccessMap node_program_access()
{
    AccessMap table;
    add_read_only(table, "forward_args.", {"node_density"});
    add_read_only(table, "forward_args.",
        {"layer_input", "messages", "linear_parameters", "product_tree_weights"},
        true);
    add_kind(table, "forward_args.",
        {"up", "pre_gate", "interaction_output", "layer_output",
         "residual_output"}, "overwrite");
    add_read_only(table, "reverse_args.",
        {"node_density", "prepared_reverse_weights"});
    add_read_only(table, "reverse_args.",
        {"messages", "layer_output_adjoint", "linear_parameters",
         "product_tree_weights", "retained_pre_gate",
         "retained_interaction_output"}, true);
    add_kind(table, "reverse_args.",
        {"previous_layer_adjoint", "message_adjoint", "up_adjoint",
         "density_adjoint"}, "overwrite");
    return table;
}

AccessMap readout_access()
{
    AccessMap table;
    add_read_only(table, "args.", {"layer_output", "readout_parameters"}, true);
    add_kind(table, "args.", {"node_energies", "layer_output_adjoint"},
        "read_modify_write");
    return table;
}

json access_table(const AccessMap& table)
{
    json result = json::object();
    for (const auto& [field, entry] : table)
        result[field] = {{"kind", entry.kind},
                         {"aliases", json::array()},
                         {"atomic", entry.atomic},
                         {"nonzero", entry.nonzero}};
    return result;
}

const std::vector<std::string>& declared_variants()
{
    static const std::vector<std::string> variants = {"baseline"};
    return variants;
}

struct StageSpec {
    std::string name;
    std::vector<std::string> variants;
    std::string kind;
    long long layer = 0;
    std::string direction;
    long long stage_code = 0;
    long long launch_id = 0;
    std::string access;
    std::string access_sha256;
};

const AccessMap& access_for(const std::string& kind)
{
    static const std::map<std::string, AccessMap> tables = {
        {"radial", radial_access()},
        {"conditioning", conditioning_access()},
        {"message", message_access()},
        {"node_program", node_program_access()},
        {"readout", readout_access()}};
    const auto found = tables.find(kind);
    if (found == tables.end())
        throw std::invalid_argument("unknown MH1 stage kind '" + kind + "'");
    return found->second;
}

json family_topology(const std::string& kind)
{
    // Only true ABI/family constants live here. Every model-derived axis
    // (layers, types, channels, l_max, radial, edge_channels) must come from
    // the packet projection, so a missing axis is a rejection rather than a
    // silent fallback to an unrelated family literal.
    if (kind == "radial")
        return {{"kind", "mh1_radial_receiver_channel"}};
    if (kind == "conditioning")
        return {{"kind", "mh1_conditioning_edge_network"},
                {"phi", 128}, {"density_output", 1}};
    if (kind == "message")
        return {{"kind", "mh1_message_node_channel"}};
    if (kind == "node_program")
        return {{"kind", "mh1_node_program_node_channel"}};
    if (kind == "readout")
        return {{"kind", "mh1_readout_node_scalar"}};
    throw std::invalid_argument("unknown MH1 stage kind '" + kind + "'");
}

json layer_topology(const json& packet, long long layer)
{
    json slice = json::object();
    for (const char* axis : {"layers", "types", "channels", "l_max", "radial",
             "edge_channels", "product_tree_species"})
        if (packet.contains(axis))
            slice[axis] = integer_value(packet.at(axis), axis);
    const std::string key = "layer_" + std::to_string(layer);
    if (packet.contains(key) && packet.at(key).is_object())
        for (const auto& item : packet.at(key).items())
            slice[item.key()] = integer_value(item.value(), item.key().c_str());
    return slice;
}

void validate_native_tree_plan(
    const json& tree, const std::string& plan_order, long long layer)
{
    const auto require_integer = [&](const char* key) -> long long {
        if (!tree.contains(key) || !tree.at(key).is_number_integer())
            throw std::invalid_argument(
                "native_tree_stage.stages.M" + std::to_string(layer)
                + " requires integer '" + key + "'");
        return tree.at(key).get<long long>();
    };
    if (plan_order != "upstream-tables-v1")
        throw std::invalid_argument(
            "native_tree_stage must declare plan_order 'upstream-tables-v1'");
    const long long num_b = require_integer("num_b");
    const long long num_m = require_integer("num_m");
    const long long num_values = require_integer("num_values");
    const long long input_components = require_integer("input_components");
    const long long output_components = require_integer("output_components");
    const long long channels = require_integer("channels");
    if (num_values <= 0 || num_values > 4096 || input_components <= 0
        || input_components > num_values || output_components <= 0
        || channels <= 0 || num_m <= 0 || num_b <= 0)
        throw std::invalid_argument(
            "native_tree_stage.stages.M" + std::to_string(layer)
            + " declares invalid tree extents");
    for (const char* key : {"products", "coefficients", "basis"})
        if (!tree.contains(key) || !tree.at(key).is_array())
            throw std::invalid_argument(
                "native_tree_stage.stages.M" + std::to_string(layer)
                + " requires array '" + key + "'");
    if (static_cast<long long>(tree.at("products").size()) != num_b
        || static_cast<long long>(tree.at("coefficients").size()) != num_b
        || static_cast<long long>(tree.at("basis").size()) != num_m)
        throw std::invalid_argument(
            "native_tree_stage.stages.M" + std::to_string(layer)
            + " array extents do not match its declared counts");
    std::vector<bool> produced(static_cast<std::size_t>(num_values), false);
    for (long long index = 0; index < input_components; ++index)
        produced[static_cast<std::size_t>(index)] = true;
    for (const auto& row : tree.at("products")) {
        if (!row.is_array() || row.size() != 3)
            throw std::invalid_argument(
                "native_tree_stage products must be [destination,left,right]");
        const long long destination = row.at(0).get<long long>();
        const long long left = row.at(1).get<long long>();
        const long long right = row.at(2).get<long long>();
        if (destination < input_components || destination >= num_values
            || left < 0 || left >= destination || right < 0
            || right >= destination)
            throw std::invalid_argument(
                "native_tree_stage products are not in upstream plan order");
        produced[static_cast<std::size_t>(destination)] = true;
    }
    if (std::find(produced.begin(), produced.end(), false) != produced.end())
        throw std::invalid_argument(
            "native_tree_stage has an unreachable value slot");
    std::vector<bool> written(static_cast<std::size_t>(output_components),
                              false);
    for (const auto& row : tree.at("basis")) {
        if (!row.is_array() || row.size() != 3)
            throw std::invalid_argument(
                "native_tree_stage basis must be [output_start,value_start,width]");
        const long long output_start = row.at(0).get<long long>();
        const long long value_start = row.at(1).get<long long>();
        const long long width = row.at(2).get<long long>();
        if (output_start < 0 || value_start < 0 || width <= 0
            || output_start + width > output_components
            || value_start + width > num_values)
            throw std::invalid_argument(
                "native_tree_stage basis exceeds its declared extents");
        for (long long offset = 0; offset < width; ++offset)
            written[static_cast<std::size_t>(output_start + offset)] = true;
    }
    if (std::find(written.begin(), written.end(), false) != written.end())
        throw std::invalid_argument(
            "native_tree_stage basis leaves an output component unwritten");
    for (const auto& value : tree.at("coefficients"))
        if (!value.is_number() || !std::isfinite(value.get<double>()))
            throw std::invalid_argument(
                "native_tree_stage coefficients must be finite numbers");
}

json stage_topology(
    const StageSpec& spec, const json& packet)
{
    if (!packet.is_object())
        throw std::invalid_argument("MH1 packet extents must be an object");
    static const std::array<const char*, 7> packet_axes = {"layers", "types",
        "channels", "l_max", "radial", "edge_channels", "product_tree_species"};
    for (const char* axis : packet_axes)
        if (!packet.contains(axis))
            throw std::invalid_argument(
                std::string("MH1 packet extents are missing '") + axis + "'");
    const std::string layer_key = "layer_" + std::to_string(spec.layer);
    if (!packet.contains(layer_key) || !packet.at(layer_key).is_object())
        throw std::invalid_argument(
            "MH1 packet extents are missing '" + layer_key + "'");
    json topology = family_topology(spec.kind);
    json slice = layer_topology(packet, spec.layer);
    // The native tree arena belongs to the node-program stage family; the
    // packet carries it for every layer, but a radial/message/readout stage
    // topology must not declare an axis its access contract does not read.
    if (spec.kind != "node_program")
        slice.erase("product_tree_weights");
    for (const auto& item : slice.items())
        topology[item.key()] = item.value();
    topology["kind"] = family_topology(spec.kind).at("kind");
    topology["stage"] = spec.name;
    topology["layer"] = spec.layer;
    topology["direction"] = spec.direction;
    std::set<std::string> axes;
    for (const auto& item : slice.items())
        axes.insert(item.key());
    for (const char* axis : {"layers", "types", "channels", "l_max", "radial",
             "edge_channels", "product_tree_species"})
        axes.insert(axis);
    for (const char* axis : {"kind", "stage", "layer", "direction"})
        axes.insert(axis);
    json filtered = json::object();
    for (const auto& item : topology.items())
        if (axes.count(item.key()) != 0)
            filtered[item.key()] = item.value();
    return filtered;
}

json stage_model_identity(const json& model, const StageSpec& spec)
{
    json identity = json::object();
    const bool model_wide = spec.kind == "readout";
    std::vector<std::string> keys;
    if (spec.kind == "readout")
        keys = {"readouts"};
    else if (spec.kind == "node_program")
        keys = {"interactions", "products"};
    else
        keys = {"interactions"};
    for (const auto& key : keys) {
        if (!model.contains(key))
            throw std::invalid_argument(
                "MH1 stage model identity requires '" + key + "'");
        const json& value = model.at(key);
        if (!model_wide && value.is_array())
            identity[key] = value.at(static_cast<std::size_t>(spec.layer));
        else
            identity[key] = value;
    }
    return identity;
}

json compile_identity(const mh0::StageSetPolicy& policy)
{
    json identity = {{"target", policy.target},
                     {"abi", policy.abi},
                     {"precision", policy.precision},
                     {"jit_generation_version", policy.generation},
                     {"build", policy.build_base}};
    if (policy.target == "host") {
        if (!policy.host_policy.is_object() || policy.host_policy.empty())
            throw std::invalid_argument(
                "host MH1 resolution requires the resolved host JIT policy");
        identity["host_policy"] = policy.host_policy;
        const std::string portability =
            hostpolicy::host_policy_portability(policy.host_policy);
        identity["portability"] = portability;
        if (portability != "portable")
            identity["cpu"] = policy.cpu.is_object() && !policy.cpu.empty()
                ? policy.cpu
                : hostpolicy::detect_cpu_identity();
        identity["cxx_flags"] = policy.cxx_flags;
    } else if (stageidentity::is_cuda_target(policy.target)) {
        if (!policy.compute_capability.is_object()
            || policy.compute_capability.empty())
            throw std::invalid_argument(
                "CUDA MH1 resolution requires the compute-capability record");
        identity["compute_capability"] = policy.compute_capability;
        identity["nvrtc_options"] = artifactprepare::precision_nvrtc_options(
            policy.nvrtc_options, policy.precision);
    } else {
        const auto hip_target = codegen::hip_target_metadata(policy.runtime_target);
        if (hip_target.at("target_architecture").get<std::string>()
            != policy.target)
            throw std::invalid_argument(
                "gfx MH1 resolution requires the matching runtime HIP target");
        identity["hiprtc_target"] = {
            {"architecture", hip_target.at("target_architecture")},
            {"target_features", hip_target.at("target_features")}};
        identity["hiprtc_options"] = artifactprepare::precision_hiprtc_options(
            policy.hiprtc_options, policy.precision);
    }
    return identity;
}

json metadata_for_policy(const mh0::StageSetPolicy& policy)
{
    json metadata = json::object();
    const auto scalar = [&metadata](const char* key, const std::string& value) {
        if (!value.empty())
            metadata[key] = value;
    };
    scalar("source_content_sha256", policy.source_content_sha256);
    scalar("native_source_content_sha256", policy.native_source_content_sha256);
    scalar("generator_closure_sha256", policy.generator_closure_sha256);
    if (policy.git_provenance.is_object()) {
        const auto revision = policy.git_provenance.find("revision");
        if (revision != policy.git_provenance.end() && revision->is_string())
            scalar("source_revision", revision->get<std::string>());
    }
    return metadata;
}

std::string join_lines(const std::vector<std::string>& fragments)
{
    std::string joined;
    for (std::size_t index = 0; index < fragments.size(); ++index) {
        if (index != 0)
            joined += "\n";
        joined += fragments[index];
    }
    return joined;
}

} // namespace

nlohmann::json projected_stage_topology_json(
    const std::string& stage, const nlohmann::json& packet_extents)
{
    const Mh1StageSlot* slot = mh1_pipeline::mh1_pipeline_stage_slot(stage);
    if (slot == nullptr)
        throw std::invalid_argument("unknown MH1 stage '" + stage + "'");
    if (!slot->artifact)
        throw std::invalid_argument(
            "MH1 stage '" + stage + "' is not a stage artifact");
    StageSpec spec;
    spec.name = stage;
    spec.kind = mh1_pipeline::mh1_stage_kind_name(slot->kind);
    spec.layer = static_cast<long long>(slot->layer);
    spec.direction = slot->reverse ? "reverse" : "forward";
    spec.stage_code = static_cast<long long>(
        mh1_pipeline::mh1_stage_slot_code(*slot));
    return stage_topology(spec, packet_extents);
}

mh0::StageSetResolution resolve_mh1_stage_set(
    std::shared_ptr<const json> model, const mh0::StageSetPolicy& policy)
{
    if (!model)
        throw std::invalid_argument("MH1 resolution requires a model object");
    if (!stageidentity::is_supported_target(policy.target))
        throw std::invalid_argument(
            "unsupported MH1 stage-set target '" + policy.target + "'");
    if (policy.profile != "generic_abi3")
        throw std::invalid_argument(
            "MH1 stage projection has no profile tier; got '" + policy.profile + "'");
    if (policy.precision != "float32" && policy.precision != "float64")
        throw std::invalid_argument(
            "MH1 stage projection requires float32 or float64 precision; got '"
            + policy.precision + "'");
    if (policy.abi_header_path.empty())
        throw std::invalid_argument("MH1 resolution requires the ABI header path");
    const std::string header = render::mh1_stage_abi_header(
        read_text_file(policy.abi_header_path, "MH1 stage ABI header"),
        policy.precision);
    const Mh1Projection projection = project_mh1_model(*model);
    const auto depth = projection.layers.size();
    const auto abi_version = depth == 2 ? kAbiVersion : 4LL;
    const std::string identity(mh1_pipeline::mh1_pipeline_identity_for(depth));
    const json compile = compile_identity(policy);
    const json metadata = metadata_for_policy(policy);

    mh0::StageSetResolution resolution;
    resolution.pipeline = "mh1";
    resolution.layout = std::string(kLayout);
    resolution.target = policy.target;
    resolution.precision = policy.precision;
    resolution.profile = policy.profile;
    resolution.sequence_version =
        std::string(mh1_pipeline::mh1_pipeline_sequence_version_for(depth));
    resolution.model_sha256 = policy.model_sha256;
    resolution.model_file_sha256 = policy.model_file_sha256;
    resolution.packet_extents = projection.packet_extents;

    // The model slice a stage row carries is a function of (kind, layer)
    // alone; both node-program directions now carry the same product tree, so
    // the render payload is direction-independent too. Canonicalizing a
    // model-wide identity is the dominant cost of a resolve, so each model
    // slice is digested once and each payload once per (kind, layer,
    // direction); the caches remain separate because the key names direction.
    // Test: `test_cpp_stage_prepare.py::
    // test_mh1_resolution_digests_depend_on_kind_and_layer`.
    std::map<std::pair<std::string, long long>, std::string> model_digest_cache;
    std::map<std::tuple<std::string, long long, std::string>, std::string>
        payload_digest_cache;

    const auto& slots = mh1_pipeline::mh1_pipeline_artifact_stages(depth);
    for (std::size_t index = 0; index < slots.size(); ++index) {
        const Mh1StageSlot& slot = *slots[index];
        StageSpec spec;
        spec.name = slot.name;
        spec.kind = mh1_pipeline::mh1_stage_kind_name(slot.kind);
        spec.layer = static_cast<long long>(slot.layer);
        spec.direction = slot.reverse ? "reverse" : "forward";
        spec.stage_code = static_cast<long long>(mh1_pipeline::mh1_stage_slot_code(slot));
        spec.launch_id = static_cast<long long>(index);
        spec.variants = declared_variants();
        const json access = access_table(access_for(spec.kind));
        spec.access = codegen::canonical_json(access);
        spec.access_sha256 = codegen::sha256_hex(spec.access);

        const auto variant_found = policy.variants.find(spec.name);
        const std::string variant = variant_found != policy.variants.end()
            ? variant_found->second
            : spec.variants.front();
        if (std::find(spec.variants.begin(), spec.variants.end(), variant)
            == spec.variants.end()) {
            std::string declared;
            for (const auto& item : spec.variants) {
                if (!declared.empty())
                    declared += ", ";
                declared += "'" + item + "'";
            }
            throw std::invalid_argument(
                "MH1 stage " + spec.name + " does not support variant '" + variant
                + "'; declared variants are [" + declared + "]");
        }

        json payload;
        if (spec.kind == "radial" || spec.kind == "conditioning"
            || spec.kind == "message") {
            const json& interaction =
                projection.interactions.at(static_cast<std::size_t>(spec.layer));
            payload = {{"identity", identity},
                       {"layer", spec.layer},
                       {"interaction", interaction}};
        } else if (spec.kind == "node_program") {
            const NodeLayer& layer =
                projection.layers.at(static_cast<std::size_t>(spec.layer));
            payload = {{"identity", identity},
                       {"layer", spec.layer},
                       {"node_program",
                        {{"linears", layer.linears},
                         {"gate", layer.gate},
                         {"product", layer.product}}}};
            {
                if (!model->contains("native_tree_stage"))
                    throw std::invalid_argument(
                        "MH1 node-program stage '" + spec.name
                        + "' requires the model's native_tree_stage block");
                const json& declaration = model->at("native_tree_stage");
                if (!declaration.contains("plan_order")
                    || !declaration.at("plan_order").is_string())
                    throw std::invalid_argument(
                        "MH1 native_tree_stage requires string 'plan_order'");
                const json& stages = declaration.at("stages");
                const json& tree = stages.at(
                    "M" + std::to_string(spec.layer));
                validate_native_tree_plan(
                    tree, declaration.at("plan_order").get<std::string>(),
                    spec.layer);
                json coefficients = json::array();
                for (const auto& value : tree.at("coefficients")) {
                    const double coefficient = value.get<double>();
                    coefficients.push_back(
                        policy.precision == "float64"
                            ? coefficient
                            : static_cast<double>(static_cast<float>(coefficient)));
                }
                payload["product_tree"] = {
                    {"identity", "symmetrix.mh1-product-tree/1"},
                    {"version", 1},
                    {"plan_order", "upstream-tables-v1"},
                    {"layer", spec.layer},
                    {"num_b", tree.at("num_b")},
                    {"num_m", tree.at("num_m")},
                    {"num_values", tree.at("num_values")},
                    {"input_components", tree.at("input_components")},
                    {"output_components", tree.at("output_components")},
                    {"channels", tree.at("channels")},
                    {"products", tree.at("products")},
                    {"coefficients", coefficients},
                    {"basis", tree.at("basis")}};
            }
        } else if (spec.kind == "readout") {
            json readouts = json::array();
            for (std::size_t layer_index = 0; layer_index < projection.layers.size();
                 ++layer_index) {
                const NodeLayer& layer = projection.layers[layer_index];
                readouts.push_back(
                    {{"descriptor", layer.readout},
                     {"pack",
                      runtime_parameter_pack(
                          "layer_" + std::to_string(layer_index) + ".readout",
                          readout_runtime_entries(layer.readout))}});
            }
            payload = {{"identity", identity},
                       {"layer_count",
                        depth},
                       // The composed readout's B table is indexed by the
                       // exported species row; the renderer sizes its packed
                       // layout from this count, exactly as the Python
                       // projection (`len(model_data["model_indices"])`).
                       {"species", static_cast<long long>(
                           model->at("model_indices").size())},
                       {"readouts", std::move(readouts)}};
        } else {
            throw std::invalid_argument(
                "MH1 stage " + spec.name + " has no native projection path");
        }

        const json topology = stage_topology(spec, projection.packet_extents);
        // The cache is keyed on exactly what the digests read, so a hit cannot
        // mask a per-stage input. The identity itself is built only on a miss:
        // on this export a layer slice is ~54 MB of model text.
        auto model_cached = model_digest_cache.find({spec.kind, spec.layer});
        if (model_cached == model_digest_cache.end())
            model_cached =
                model_digest_cache
                    .emplace(std::make_pair(spec.kind, spec.layer),
                             canonical_fingerprint(
                                 stage_model_identity(*model, spec)))
                    .first;
        const auto payload_key =
            std::make_tuple(spec.kind, spec.layer, spec.direction);
        auto payload_cached = payload_digest_cache.find(payload_key);
        if (payload_cached == payload_digest_cache.end())
            payload_cached =
                payload_digest_cache
                    .emplace(payload_key,
                             codegen::sha256_hex(
                                 codegen::canonical_json(payload)))
                    .first;
        const std::string& model_digest = model_cached->second;
        const std::string& render_payload_digest = payload_cached->second;
        const json fingerprint_payload = {
            {"stage", spec.name}, {"variant", variant},
            {"abi", identity}, {"abi_version", abi_version},
            {"stage_code", spec.stage_code}, {"kind", spec.kind},
            {"layer", spec.layer}, {"direction", spec.direction},
            {"layout", std::string(kLayout)}, {"topology", topology},
            {"target", policy.target}, {"model", model_digest}};
        const std::string stage_fingerprint =
            canonical_fingerprint(fingerprint_payload);

        stagebundle::StageSymbolRequest symbols;
        symbols.pipeline = "mh1";
        symbols.stage = spec.name;
        symbols.kind = spec.kind;
        symbols.direction = spec.direction;
        symbols.variant = variant;
        symbols.artifact_id = spec.name + ":" + variant;
        symbols.stage_fingerprint = stage_fingerprint;
        symbols.target = policy.target;
        symbols.layout = std::string(kLayout);
        symbols.abi = identity;
        symbols.launch_id = spec.launch_id;
        symbols.layer = spec.layer;
        symbols.stage_code = spec.stage_code;
        symbols.abi_version = abi_version;
        // The retained native whole-walk uses the legacy body. The factored
        // export remains available to the explicit focused launch helper.
        symbols.entry_points = {
            spec.name == "r0_forward" || spec.name == "h0_forward"
                || spec.name == "r0_reverse" || spec.name == "h0_reverse"
                ? "symmetrix_mh1_" + spec.name + "_unfactored"
                : "symmetrix_mh1_" + spec.name};
        symbols.topology = topology;
        symbols.sequence_version = resolution.sequence_version;
        symbols.compile_identity = compile;
        // The scalar width the rendered body's `Scalar` alias and its arena
        // reads use. The kind-5 loader compares these symbols against the
        // evaluator's expectation, so an FP64 stage cannot be loaded by an
        // FP32 pipeline (or the reverse) even if their paths were swapped.
        symbols.scalar_kind = policy.precision == "float64" ? 2u : 1u;
        symbols.scalar_size = policy.precision == "float64"
            ? static_cast<unsigned int>(sizeof(double))
            : static_cast<unsigned int>(sizeof(float));

        const std::string render_body = render::render_mh1_stage_source(
            spec.name, variant, payload, policy.target, policy.precision);
        const std::string semantic =
            join_lines({header, stagebundle::stage_symbols_text(symbols)})
            + "\n" + render_body;
        const std::string full = stageidentity::append_stage_metadata(
            semantic, metadata, policy.target);

        mh0::ResolvedStage stage;
        stage.spec.name = spec.name;
        stage.spec.launch_id = spec.launch_id;
        stage.spec.variants = spec.variants;
        stage.spec.entry_points = symbols.entry_points;
        stage.spec.topology = topology;
        stage.spec.abi = identity;
        stage.spec.layout = std::string(kLayout);
        stage.spec.launch = json::object();
        stage.spec.access = spec.access;
        stage.spec.access_sha256 = spec.access_sha256;
        stage.variant = variant;
        stage.kind = spec.kind;
        stage.direction = spec.direction;
        stage.layout = std::string(kLayout);
        stage.artifact_id = symbols.artifact_id;
        stage.launch_id = spec.launch_id;
        stage.edge_tile = 64;
        stage.profile = std::string();
        stage.entry_points = symbols.entry_points;
        stage.topology = topology;
        stage.launch = json::object();
        // The row carries the model digest, never the slice it digests: the
        // slice repeats the weight set once per slot (913.8 MB across the 17
        // MH1 slots of the 5,000-atom export) and nothing reads it back.
        stage.model_digest = model_digest;
        stage.stage_fingerprint = stage_fingerprint;
        stage.model_sha256 = policy.model_sha256;
        stage.model_file_sha256 = policy.model_file_sha256;
        stage.artifact_name = "mh1_stage_" + spec.name + "_" + variant
            + (policy.target == "host" ? "_host" : "");
        stage.source = full;
        stage.identity = stageidentity::source_identity(full);
        stage.render_body = render_body;
        stage.access = spec.access;
        stage.access_sha256 = spec.access_sha256;
        stage.render_payload_digest = render_payload_digest;
        resolution.stages.push_back(std::move(stage));
        ++resolution.render_count;
    }
    return resolution;
}

mh0::StageSetResolution retarget_mh1_stage_set(
    const mh0::StageSetResolution& resolution,
    const mh0::StageSetPolicy& policy)
{
    if (resolution.pipeline != "mh1")
        throw std::invalid_argument(
            "MH1 retarget requires an MH1 stage-set resolution");
    if (resolution.target != policy.target)
        throw std::invalid_argument(
            "stage-set retarget must keep the resolved target");
    if (policy.target != "host")
        throw std::invalid_argument(
            "stage-set retarget is a CPU portability candidate only");
    if (resolution.stages.empty())
        throw std::invalid_argument("stage-set retarget requires stages");
    if (policy.abi_header_path.empty())
        throw std::invalid_argument("MH1 retarget requires the ABI header path");
    const std::string header = render::mh1_stage_abi_header(
        read_text_file(policy.abi_header_path, "MH1 stage ABI header"),
        policy.precision);
    const json compile = compile_identity(policy);
    const json metadata = metadata_for_policy(policy);

    mh0::StageSetResolution retargeted = resolution;
    retargeted.precision = policy.precision;
    retargeted.profile = policy.profile;
    retargeted.sequence_version = policy.sequence_version;

    retargeted.body_reuse_count = 0;
    for (mh0::ResolvedStage& stage : retargeted.stages) {
        if (stage.render_body.empty())
            throw std::invalid_argument(
                "stage-set resolution has no retained render body; it cannot "
                "be retargeted without rerendering");
        const Mh1StageSlot* slot =
            mh1_pipeline::mh1_pipeline_stage_slot(stage.spec.name);
        if (slot == nullptr)
            throw std::invalid_argument(
                "resolved MH1 stage '" + stage.spec.name
                + "' is absent from the sequence");
        stagebundle::StageSymbolRequest symbols;
        symbols.pipeline = "mh1";
        symbols.stage = stage.spec.name;
        symbols.kind = stage.kind;
        symbols.direction = stage.direction;
        symbols.variant = stage.variant;
        symbols.artifact_id = stage.artifact_id;
        symbols.stage_fingerprint = stage.stage_fingerprint;
        symbols.target = policy.target;
        symbols.layout = stage.layout;
        const auto depth =
            resolution.packet_extents.at("layers").get<std::size_t>();
        symbols.abi = stage.spec.abi.empty()
            ? std::string(mh1_pipeline::mh1_pipeline_identity_for(depth))
            : stage.spec.abi;
        symbols.launch_id = stage.launch_id;
        symbols.layer = static_cast<long long>(slot->layer);
        symbols.stage_code = static_cast<long long>(
            mh1_pipeline::mh1_stage_slot_code(*slot));
        symbols.abi_version = depth == 2 ? kAbiVersion : 4LL;
        symbols.entry_points = stage.entry_points;
        symbols.topology = stage.topology;
        symbols.sequence_version = retargeted.sequence_version;
        symbols.compile_identity = compile;
        symbols.scalar_kind = policy.precision == "float64" ? 2u : 1u;
        symbols.scalar_size = policy.precision == "float64"
            ? static_cast<unsigned int>(sizeof(double))
            : static_cast<unsigned int>(sizeof(float));
        const std::string semantic =
            join_lines({header, stagebundle::stage_symbols_text(symbols)})
            + "\n" + stage.render_body;
        stage.source = stageidentity::append_stage_metadata(
            semantic, metadata, policy.target);
        stage.identity = stageidentity::source_identity(stage.source);
        ++retargeted.body_reuse_count;
    }
    return retargeted;
}

nlohmann::json resolution_json(const mh0::StageSetResolution& resolution)
{
    json stages = json::array();
    for (const auto& stage : resolution.stages) {
        const Mh1StageSlot* slot =
            mh1_pipeline::mh1_pipeline_stage_slot(stage.spec.name);
        if (slot == nullptr)
            throw std::invalid_argument(
                "resolved MH1 stage '" + stage.spec.name + "' is absent from "
                "the sequence");
        stages.push_back({
            {"stage", stage.spec.name},
            {"variant", stage.variant},
            {"kind", stage.kind},
            {"direction", stage.direction},
            {"layout", stage.layout},
            {"artifact_id", stage.artifact_id},
            {"launch_id", stage.launch_id},
            {"layer", static_cast<long long>(slot->layer)},
            {"stage_code",
             static_cast<long long>(mh1_pipeline::mh1_stage_slot_code(*slot))},
            {"abi", stage.spec.abi},
            {"abi_version", resolution.packet_extents.at("layers") == 2 ? kAbiVersion : 4LL},
            {"profile", stage.profile},
            {"entry_points", stage.entry_points},
            {"topology", stage.topology},
            {"launch", stage.launch},
            {"edge_tile", stage.edge_tile},
            // `model_digest` is the row's model identity; the admitted
            // scheduler row format keeps its `model_identity` field optional.
            {"model_digest", stage.model_digest},
            {"stage_fingerprint", stage.stage_fingerprint},
            {"model_sha256", stage.model_sha256},
            {"model_file_sha256", stage.model_file_sha256},
            {"artifact_name", stage.artifact_name},
            {"access", stage.access},
            {"access_sha256", stage.access_sha256},
            {"registry_origin", kRegistryOrigin},
            {"render_payload_digest", stage.render_payload_digest},
            {"source", stage.source},
            {"render_body", stage.render_body},
            {"stage_key", stage.identity.stage_key},
            {"semantic_size", stage.identity.semantic_size},
            {"full_sha256", stage.identity.full_sha256}});
    }
    return {{"pipeline", resolution.pipeline},
            {"layout", resolution.layout},
            {"target", resolution.target},
            {"precision", resolution.precision},
            {"profile", resolution.profile},
            {"sequence_version", resolution.sequence_version},
            {"model_sha256", resolution.model_sha256},
            {"model_file_sha256", resolution.model_file_sha256},
            {"parse_count", resolution.parse_count},
            {"render_count", resolution.render_count},
            {"body_reuse_count", resolution.body_reuse_count},
            {"packet_extents", resolution.packet_extents},
            {"stages", std::move(stages)}};
}

} // namespace symmetrix::mh1
