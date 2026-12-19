// MH1 readout stage renderer body (M3 Task 4, M2.2 composed tables): the
// single model-wide `readout` slot whose artifact covers both layers' readout
// contribution plus the adjoint seeding (M3 ledger Ruling 3).
//
// M2.2 replaces the whole-module `linear_1 -> silu -> linear_2` chain with the
// load-time composed tables (upstream `extract_mace_nonlinear.py`):
//
//   z_h          = B[species]_h + sum_k U^T[k,h] M0_l0[k] + sum_k V^T[k,h] M1[k]
//   E           += sum_k q[k] M0_l0[k] + sum_h w2[h] * c * z_h * sigmoid(z_h)
//   g_z[h]       = w2[h] * c * sigmoid(z_h) * (1 + z_h * (1 - sigmoid(z_h)))
//   M0_adj_l0[k]+= q[k] + sum_h U^T[k,h] g_z[h]
//   M1_adj[k]    = sum_h V^T[k,h] g_z[h]
//
// `q` (`readout_1_weights_for_M0`) and `w2` (`readout_2_weights_2`) each carry
// the model `scale` once, so the accumulated energy (and the adjoint seeding)
// is UNSCALED: the energy tail is `atomic + atomic_energy_shift + node_energy`.
//
// Packed parameter layout (the executor's per-layer readout arenas):
//   layer 0: [q: CN]
//   layer 1: [U^T: CN*H][V^T: CN*H][B: T*H][w2: H][c: 1]
// `U^T[k*H + h]` is the transposed composed table; `B[species*H + h]` is
// indexed by the exported species row (`node_species`, int32).
//
// Host-side code only: no Kokkos headers. The device source compiles under
// NVRTC; the host source compiles as a plain C++ shared library. The exported
// stage entry point sits at global scope with C linkage; every helper lives
// in the anonymous namespace.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_mh1_readout.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::render {
namespace {

// ---------------------------------------------------------------------------
// Contract extraction: the two readout descriptors' dimensions and the l-major
// placement of the layer outputs the composed tables read.
// ---------------------------------------------------------------------------

struct Mh1ReadoutLinearBlock {
    int offset = 0;
    int multiplicity = 0;
    int components = 0;
};

enum class Mh1ReadoutClass {
    linear,
    non_linear,
};

// Where one input block sits in the l-major node layout of the staged layer
// output: `N*prefix + (node*components + m)*width + within + channel`.
struct Mh1ReadoutLmajorBlock {
    long long prefix = 0;
    long long width = 0;
    long long within = 0;
};

struct Mh1ReadoutLinear {
    int input_dimension = 0;
    int output_dimension = 0;
    std::vector<Mh1ReadoutLinearBlock> input_blocks;
    std::vector<Mh1ReadoutLinearBlock> output_blocks;
    std::vector<Mh1ReadoutLmajorBlock> input_lmajor;
};

// The composed contract. `cn` is the product l = 0 slab width (one channel
// per M0/M1 element), `hidden` the readout hidden width H, `species` the
// exported species count T.
//
// When `has_mid` is true the layer-1 readout is a NonLinearBiasReadoutBlock:
// an additional square linear (Wmid [HxH] with bias bmid [H]) maps z -> h
// before the SiLU tail. The arena then carries Wmid and bmid between B and w2.
struct Mh1ReadoutContract {
    Mh1ReadoutClass layer0_class = Mh1ReadoutClass::linear;
    Mh1ReadoutClass layer1_class = Mh1ReadoutClass::non_linear;
    Mh1ReadoutLinear layer0_linear;
    Mh1ReadoutLinear layer1_linear;
    int cn = 0;
    int hidden = 0;
    int species = 0;
    bool has_mid = false;
    int layer0_l0_block = -1;
    int layer1_l0_block = -1;
    double silu_constant = 0.0;
    // Packed parameter offsets (layer 0's q is at 0 in its own arena).
    int u_offset = 0;
    int v_offset = 0;
    int b_offset = 0;
    // Bias class only: Wmid [HxH] in `[input][output]` order (already folded
    // by its `path_weight`) then bmid [H] between B and w2.
    int wmid_offset = 0;
    int bmid_offset = 0;
    int w2_offset = 0;
    int c_offset = 0;
    int layer0_parameter_count = 0;
    int layer1_parameter_count = 0;
};

const nlohmann::json& mh1_readout_member(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const auto entry = parent.find(key);
    if (entry == parent.end())
        reject(
            std::string("MH1 readout ") + role + " is missing '" + key + "'");
    return *entry;
}

long long mh1_readout_int(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const nlohmann::json& value = mh1_readout_member(parent, key, role);
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            std::string("MH1 readout ") + role + " field '" + key
            + "' must be an integer");
    return value.get<long long>();
}

double mh1_readout_number(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const nlohmann::json& value = mh1_readout_member(parent, key, role);
    if (!value.is_number())
        reject(
            std::string("MH1 readout ") + role + " field '" + key
            + "' must be numeric");
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 readout ") + role + " field '" + key
            + "' must be finite");
    return number;
}

double mh1_readout_value_number(const nlohmann::json& value, const char* role)
{
    if (!value.is_number())
        reject(std::string("MH1 readout ") + role + " must be numeric");
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(std::string("MH1 readout ") + role + " must be finite");
    return number;
}

Mh1ReadoutLinearBlock mh1_readout_block(
    const nlohmann::json& value, const char* role, int index)
{
    if (!value.is_object())
        reject(
            std::string("MH1 readout ") + role + " block "
            + std::to_string(index) + " is not an object");
    Mh1ReadoutLinearBlock block;
    block.offset = static_cast<int>(mh1_readout_int(value, "offset", role));
    block.multiplicity =
        static_cast<int>(mh1_readout_int(value, "multiplicity", role));
    block.components =
        static_cast<int>(mh1_readout_int(value, "components", role));
    if (block.multiplicity <= 0 || block.components <= 0)
        reject(
            std::string("MH1 readout ") + role + " block "
            + std::to_string(index) + " extents must be positive");
    return block;
}

Mh1ReadoutLinear mh1_readout_linear(
    const nlohmann::json& descriptor, const char* role)
{
    if (!descriptor.is_object())
        reject(
            std::string("MH1 readout ") + role
            + " must be a projected e3nn linear descriptor");
    const nlohmann::json& blocks = mh1_readout_member(descriptor, "blocks", role);
    const nlohmann::json& input_blocks_value =
        mh1_readout_member(blocks, "input", role);
    const nlohmann::json& output_blocks_value =
        mh1_readout_member(blocks, "output", role);
    const nlohmann::json& dimensions =
        mh1_readout_member(descriptor, "dimensions", role);
    if (!input_blocks_value.is_array() || !output_blocks_value.is_array())
        reject(
            std::string("MH1 readout ") + role
            + " must list its input and output blocks");
    if (!dimensions.is_object())
        reject(std::string("MH1 readout ") + role + " dimensions must be an object");

    Mh1ReadoutLinear linear;
    linear.input_dimension =
        static_cast<int>(mh1_readout_int(dimensions, "input", role));
    linear.output_dimension =
        static_cast<int>(mh1_readout_int(dimensions, "output", role));
    if (linear.input_dimension <= 0 || linear.output_dimension <= 0)
        reject(
            std::string("MH1 readout ") + role + " dimensions must be positive");
    long long declared_input = 0;
    for (std::size_t index = 0; index < input_blocks_value.size(); ++index) {
        const Mh1ReadoutLinearBlock block = mh1_readout_block(
            input_blocks_value[index], role, static_cast<int>(index));
        declared_input +=
            static_cast<long long>(block.multiplicity) * block.components;
        linear.input_blocks.push_back(block);
    }
    long long declared_output = 0;
    for (std::size_t index = 0; index < output_blocks_value.size(); ++index) {
        const Mh1ReadoutLinearBlock block = mh1_readout_block(
            output_blocks_value[index], role, static_cast<int>(index));
        declared_output +=
            static_cast<long long>(block.multiplicity) * block.components;
        linear.output_blocks.push_back(block);
    }
    if (declared_input != linear.input_dimension
        || declared_output != linear.output_dimension)
        reject(
            std::string("MH1 readout ") + role
            + " block extents disagree with its declared dimensions");
    return linear;
}

// The l-major placement of a linear's input blocks; the grouping (consecutive
// same-l blocks form one level, levels ascend in l) is the h stage's
// `mh1_node_program_lmajor_levels`.
void mh1_readout_assign_lmajor_input(Mh1ReadoutLinear& linear, const char* role)
{
    linear.input_lmajor.assign(linear.input_blocks.size(), {});
    long long expected = 0;
    long long level_l = -1;
    std::size_t level_first = 0;
    for (std::size_t index = 0; index < linear.input_blocks.size(); ++index) {
        const Mh1ReadoutLinearBlock& block = linear.input_blocks[index];
        if (block.offset != expected || block.components % 2 != 1)
            reject(std::string("MH1 readout ") + role
                + " input blocks must tile the layer output with odd extents");
        const long long l = (block.components - 1) / 2;
        if (index == 0 || l != level_l) {
            if (index != 0 && l < level_l)
                reject(std::string("MH1 readout ") + role
                    + " l-major input blocks are not ascending in l");
            level_l = l;
            level_first = index;
        }
        Mh1ReadoutLmajorBlock& slot = linear.input_lmajor[index];
        slot.prefix = linear.input_blocks[level_first].offset;
        slot.within = index == level_first
            ? 0
            : linear.input_lmajor[index - 1].within
                + linear.input_blocks[index - 1].multiplicity;
        for (std::size_t member = level_first; member <= index; ++member)
            linear.input_lmajor[member].width = slot.within + block.multiplicity;
        expected += static_cast<long long>(block.multiplicity) * block.components;
    }
}

// The l-major address of an input element (`component`, `source`) of a block.
std::string mh1_readout_lmajor_input_index(const Mh1ReadoutLinear& linear,
    int block_index, const std::string& component, const std::string& source)
{
    const Mh1ReadoutLinearBlock& block =
        linear.input_blocks[static_cast<std::size_t>(block_index)];
    const Mh1ReadoutLmajorBlock& slot =
        linear.input_lmajor[static_cast<std::size_t>(block_index)];
    std::string text;
    if (slot.prefix != 0)
        text += "static_cast<std::size_t>(nodes) * " + std::to_string(slot.prefix)
            + " + ";
    text += "(static_cast<std::size_t>(node) * " + std::to_string(block.components)
        + " + " + component + ") * " + std::to_string(slot.width);
    if (slot.within != 0)
        text += " + " + std::to_string(slot.within);
    return text + " + " + source;
}

// The l = 0 (scalar) slab of one layer output: the single block with
// `components == 1`, whose l-major slot gives the composed tables' channel
// extent. The composed readout reads only that slab.
int mh1_readout_l0_block(const Mh1ReadoutLinear& linear, const char* role)
{
    int found = -1;
    for (std::size_t index = 0; index < linear.input_blocks.size(); ++index) {
        if (linear.input_blocks[index].components != 1)
            continue;
        if (found != -1)
            reject(std::string("MH1 readout ") + role
                + " declares more than one l = 0 input block");
        found = static_cast<int>(index);
    }
    if (found == -1)
        reject(std::string("MH1 readout ") + role
            + " declares no l = 0 input block; the composed tables read it");
    return found;
}

Mh1ReadoutContract mh1_readout_contract(const nlohmann::json& model)
{
    const auto readouts_entry = model.find("readouts");
    if (readouts_entry == model.end() || !readouts_entry->is_array())
        reject("MH1 readout payload must list both layers' readouts");
    if (readouts_entry->size() != 2)
        reject(
            "MH1 readout payload must carry exactly two layers, got "
            + std::to_string(readouts_entry->size()));

    const nlohmann::json& first = (*readouts_entry)[0u];
    const nlohmann::json& second = (*readouts_entry)[1u];
    if (!first.is_object() || !second.is_object())
        reject("MH1 readout layers must be objects");
    const nlohmann::json& descriptor0 =
        mh1_readout_member(first, "descriptor", "layer 0");
    const nlohmann::json& descriptor1 =
        mh1_readout_member(second, "descriptor", "layer 1");
    const std::string class0 =
        mh1_readout_member(descriptor0, "class", "descriptor").get<std::string>();
    const std::string class1 =
        mh1_readout_member(descriptor1, "class", "descriptor").get<std::string>();
    if (class0 != "LinearReadoutBlock")
        reject("MH1 readout layer 0 must be the LinearReadoutBlock, got '"
            + class0 + "'");
    if (class1 != "NonLinearReadoutBlock" && class1 != "NonLinearBiasReadoutBlock")
        reject(
            "MH1 readout layer 1 must be the NonLinearReadoutBlock or "
            "NonLinearBiasReadoutBlock, got '" + class1 + "'");
    const bool has_mid = class1 == "NonLinearBiasReadoutBlock";

    Mh1ReadoutContract contract;
    contract.layer0_linear = mh1_readout_linear(
        mh1_readout_member(descriptor0, "linear", "descriptor"), "layer 0 linear");
    contract.layer1_linear = mh1_readout_linear(
        mh1_readout_member(descriptor1, "linear_1", "descriptor"),
        "layer 1 linear_1");
    // linear_mid (bias class only) must be square HxH; it maps z -> h before
    // the SiLU tail. linear_2 must consume whichever of linear_mid / linear_1
    // is the penultimate output.
    int mid_input_dim = contract.layer1_linear.output_dimension;
    if (has_mid) {
        const nlohmann::json& linear_mid = mh1_readout_member(
            descriptor1, "linear_mid", "descriptor");
        const nlohmann::json& mid_dims = mh1_readout_member(
            mh1_readout_member(linear_mid, "dimensions", "linear_mid"),
            "input", "linear_mid");
        const long long mid_in = mid_dims.get<long long>();
        if (mid_in != contract.layer1_linear.output_dimension)
            reject("MH1 readout bias class linear_mid input disagrees with linear_1's output");
        mid_input_dim = static_cast<int>(
            mh1_readout_member(
                mh1_readout_member(linear_mid, "dimensions", "linear_mid"),
                "output", "linear_mid").get<long long>());
        if (mid_input_dim != contract.layer1_linear.output_dimension)
            reject("MH1 readout bias class linear_mid must be square (H x H)");
    }
    const nlohmann::json& linear_2 = mh1_readout_member(
        descriptor1, "linear_2", "descriptor");
    if (static_cast<long long>(mh1_readout_member(
            mh1_readout_member(linear_2, "dimensions", "linear_2"),
            "input", "linear_2")
            .get<long long>())
        != static_cast<long long>(mid_input_dim))
        reject(
            "MH1 readout layer 1 linear_2 input dimension disagrees with "
            "the penultimate layer output");
    mh1_readout_assign_lmajor_input(
        contract.layer0_linear, "layer 0 linear");
    mh1_readout_assign_lmajor_input(
        contract.layer1_linear, "layer 1 linear_1");

    contract.layer0_l0_block = mh1_readout_l0_block(
        contract.layer0_linear, "layer 0 linear");
    contract.layer1_l0_block = mh1_readout_l0_block(
        contract.layer1_linear, "layer 1 linear_1");
    contract.cn = contract.layer0_linear
        .input_blocks[static_cast<std::size_t>(contract.layer0_l0_block)]
        .multiplicity;
    if (contract.layer1_linear
            .input_blocks[static_cast<std::size_t>(contract.layer1_l0_block)]
            .multiplicity
        != contract.cn)
        reject(
            "MH1 readout layer 1 l = 0 slab width disagrees with layer 0's");
    contract.hidden = contract.layer1_linear.output_dimension;
    contract.has_mid = has_mid;

    const nlohmann::json& activation = mh1_readout_member(
        descriptor1, "activation", "descriptor");
    const std::string activation_name =
        mh1_readout_member(activation, "name", "activation").get<std::string>();
    if (activation_name != "silu")
        reject("MH1 readout layer 1 activation must be silu, got '"
            + activation_name + "'");
    const nlohmann::json& constants =
        mh1_readout_member(activation, "constants", "activation");
    if (!constants.is_array() || constants.size() != 1)
        reject(
            "MH1 readout's composed SiLU needs exactly one activation "
            "constant (the upstream `act.cst`), got "
            + std::to_string(constants.is_array() ? constants.size() : 0));
    contract.silu_constant = mh1_readout_value_number(constants[0u], "activation");

    contract.species = static_cast<int>(mh1_readout_int(model, "species", "payload"));
    if (contract.species <= 0)
        reject("MH1 readout payload must declare a positive species count");

    // Packed composed layout. Bias class inserts Wmid [HxH] and bmid [H]
    // between B and w2 so the arena stays a single contiguous block.
    contract.u_offset = 0;
    contract.v_offset = contract.cn * contract.hidden;
    contract.b_offset = 2 * contract.cn * contract.hidden;
    const int after_b = contract.b_offset + contract.species * contract.hidden;
    if (has_mid) {
        contract.wmid_offset = after_b;
        contract.bmid_offset = contract.wmid_offset + contract.hidden * contract.hidden;
        contract.w2_offset = contract.bmid_offset + contract.hidden;
    } else {
        contract.w2_offset = after_b;
    }
    contract.c_offset = contract.w2_offset + contract.hidden;
    contract.layer0_parameter_count = contract.cn;
    contract.layer1_parameter_count = contract.c_offset + 1;
    return contract;
}

// ---------------------------------------------------------------------------
// Emitted bodies (literals from the contract; Scalar = float).
// ---------------------------------------------------------------------------

std::string mh1_readout_scalar(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string("Scalar(") + buffer + ")";
}

// The emitted silu sigmoid, guarded for the fast-math host policy: the
// reciprocal's Newton refinement evaluates 0 * inf once `expf` overflows
// (|value| > ~87), so an unguarded sigmoid turns a large activation into NaN
// and poisons the whole readout (M5 Task 9 item C). The finite-bound guard is
// bit-identical for every exponent below 1e38 and saturates the underflowing
// tail to zero -- the value the sigmoid has to float32 precision there.
std::string mh1_readout_sigmoid_declaration(
    const std::string& value_expression, const std::string& name,
    const std::string& indent = "        ")
{
    return indent + "const Scalar " + name + "_exponent = expf(-"
        + value_expression + ");\n"
        + indent + "const Scalar " + name + " = " + name + "_exponent"
        + " <= Scalar(1.0e38f)\n"
        + indent + "    ? Scalar(1) / (Scalar(1) + " + name + "_exponent)\n"
        + indent + "    : Scalar(0);\n";
}

// The four l-major element addresses the composed tables read and seed. The
// host body and the warp-staged device body share them so both spell every
// element identically; only the ownership of the loops differs.
struct Mh1ReadoutAddresses {
    const Mh1ReadoutContract* contract = nullptr;

    std::string m0(const std::string& channel) const
    {
        return "layer_output_0[" + mh1_readout_lmajor_input_index(
            contract->layer0_linear, contract->layer0_l0_block, "0", channel)
            + "]";
    }

    std::string m1(const std::string& channel) const
    {
        return "layer_output_1[" + mh1_readout_lmajor_input_index(
            contract->layer1_linear, contract->layer1_l0_block, "0", channel)
            + "]";
    }

    std::string m0_adjoint(const std::string& channel) const
    {
        return "layer_output_adjoint_0[" + mh1_readout_lmajor_input_index(
            contract->layer0_linear, contract->layer0_l0_block, "0", channel)
            + "]";
    }

    std::string m1_adjoint(const std::string& channel) const
    {
        return "layer_output_adjoint_1[" + mh1_readout_lmajor_input_index(
            contract->layer1_linear, contract->layer1_l0_block, "0", channel)
            + "]";
    }
};

// The composed forward contribution plus the composed adjoint seeding, one
// node per owner lane (the host entry's serial body).
std::string mh1_readout_node_body(const Mh1ReadoutContract& contract)
{
    const std::string cn = std::to_string(contract.cn);
    const std::string hidden = std::to_string(contract.hidden);
    const std::string u_offset = std::to_string(contract.u_offset);
    const std::string v_offset = std::to_string(contract.v_offset);
    const std::string b_offset = std::to_string(contract.b_offset);
    const std::string wmid_offset = std::to_string(contract.wmid_offset);
    const std::string bmid_offset = std::to_string(contract.bmid_offset);
    const std::string w2_offset = std::to_string(contract.w2_offset);
    const std::string constant = mh1_readout_scalar(contract.silu_constant);
    const Mh1ReadoutAddresses at{&contract};

    std::string text;
    text += "        const std::int32_t species = node_species[node];\n";
    text += "        Scalar z[" + hidden + "];\n";
    text += "        for (std::int32_t index = 0; index < " + hidden
        + "; ++index)\n";
    text += "            z[index] = readout_parameters_1[" + b_offset
        + " + species * " + hidden + " + index];\n";
    text += "        for (std::int32_t index = 0; index < " + cn + "; ++index) {\n";
    text += "            const Scalar m0 = " + at.m0("index") + ";\n";
    text += "            const Scalar m1 = " + at.m1("index") + ";\n";
    text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "                z[h] += readout_parameters_1[" + u_offset
        + " + index * " + hidden + " + h] * m0\n";
    text += "                    + readout_parameters_1[" + v_offset
        + " + index * " + hidden + " + h] * m1;\n";
    text += "        }\n";
    // Bias class: MACE's `NonLinearBiasReadoutBlock` activates twice --
    // `silu(linear_1(x))`, then `silu(linear_mid(.) + bmid)`, then
    // `linear_2(.)` -- so the mid linear consumes the ACTIVATED first linear
    // output, not the raw arena value. Collapsing the two activations into one
    // evaluates a different function. The arena stores Wmid in the reducer's
    // `[input][output]` order, so `h[i] = sum_j Wmid[j][i] za[j]`.
    if (contract.has_mid) {
        text += "        Scalar za[" + hidden + "];\n";
        text += "        for (std::int32_t j = 0; j < " + hidden + "; ++j) {\n";
        text += mh1_readout_sigmoid_declaration("z[j]", "sigmoid_in");
        text += "            za[j] = " + constant + " * z[j] * sigmoid_in;\n";
        text += "        }\n";
        text += "        Scalar mid_h[" + hidden + "];\n";
        text += "        for (std::int32_t i = 0; i < " + hidden + "; ++i) {\n";
        text += "            Scalar s = readout_parameters_1[" + bmid_offset + " + i];\n";
        text += "            for (std::int32_t j = 0; j < " + hidden + "; ++j)\n";
        text += "                s += readout_parameters_1[" + wmid_offset
            + " + j * " + hidden + " + i] * za[j];\n";
        text += "            mid_h[i] = s;\n";
        text += "        }\n";
    }
    // Forward: the unscaled energy contribution (q and w2 carry scale).
    text += "        Scalar contribution = Scalar(0);\n";
    text += "        for (std::int32_t index = 0; index < " + cn + "; ++index)\n";
    text += "            contribution += readout_parameters_0[index] * "
        + at.m0("index") + ";\n";
    text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
    if (contract.has_mid) {
        text += "            const Scalar value = mid_h[h];\n";
    } else {
        text += "            const Scalar value = z[h];\n";
    }
    text += mh1_readout_sigmoid_declaration("value", "sigmoid");
    text += "            contribution += readout_parameters_1[" + w2_offset
        + " + h] * " + constant + " * value * sigmoid;\n";
    text += "        }\n";
    text += "        node_energies[node] += static_cast<double>(contribution);\n";
    // Reverse: the composed adjoint seeding (no extra model scale).
    text += "        Scalar gz[" + hidden + "];\n";
    if (contract.has_mid) {
        // Through the second activation, then back through the mid linear, then
        // through the first activation: the bias class costs one extra
        // activation and one transposed mid product per node.
        text += "        Scalar gz_h[" + hidden + "];\n";
        text += "        for (std::int32_t i = 0; i < " + hidden + "; ++i) {\n";
        text += mh1_readout_sigmoid_declaration("mid_h[i]", "sigmoid_b");
        text += "            gz_h[i] = readout_parameters_1[" + w2_offset + " + i] * "
            + constant + "\n";
        text += "                * sigmoid_b\n";
        text += "                * (Scalar(1) + mid_h[i] * (Scalar(1) - sigmoid_b));\n";
        text += "        }\n";
        text += "        for (std::int32_t j = 0; j < " + hidden + "; ++j) {\n";
        text += "            Scalar s = Scalar(0);\n";
        text += "            for (std::int32_t i = 0; i < " + hidden + "; ++i)\n";
        text += "                s += readout_parameters_1[" + wmid_offset
            + " + j * " + hidden + " + i] * gz_h[i];\n";
        text += mh1_readout_sigmoid_declaration("z[j]", "sigmoid_in");
        text += "            gz[j] = s * " + constant + " * sigmoid_in\n";
        text += "                * (Scalar(1) + z[j] * (Scalar(1) - sigmoid_in));\n";
        text += "        }\n";
    } else {
        text += "        for (std::int32_t h_idx = 0; h_idx < " + hidden + "; ++h_idx) {\n";
        text += "            const Scalar value = z[h_idx];\n";
        text += mh1_readout_sigmoid_declaration("value", "sigmoid");
        text += "            gz[h_idx] = readout_parameters_1[" + w2_offset + " + h_idx] * "
            + constant + "\n";
        text += "                * sigmoid\n";
        text += "                * (Scalar(1) + value * (Scalar(1) - sigmoid));\n";
        text += "        }\n";
    }
    // Adjoint seeding: M0 += q + U^T gz, M1 = V^T gz.
    text += "        for (std::int32_t index = 0; index < " + cn + "; ++index) {\n";
    text += "            Scalar value = readout_parameters_0[index];\n";
    text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "                value += readout_parameters_1[" + u_offset
        + " + index * " + hidden + " + h] * gz[h];\n";
    text += "            " + at.m0_adjoint("index") + " += value;\n";
    text += "        }\n";
    text += "        for (std::int32_t index = 0; index < " + cn + "; ++index) {\n";
    text += "            Scalar value = Scalar(0);\n";
    text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "                value += readout_parameters_1[" + v_offset
        + " + index * " + hidden + " + h] * gz[h];\n";
    text += "            " + at.m1_adjoint("index") + " = value;\n";
    text += "        }\n";
    return text;
}

// The staging phase of the per-node body, one node per 16-lane group: lanes
// own individual `h` outputs (h = group_lane mod 16) whose writes and
// accumulations are independent, so each element is accumulated over the same
// terms in the same order by the same lane as the serial body. This phase
// writes only the group's `lane_z`/`lane_gz` shared segments; the renderer's
// tile loop places a block barrier between this phase and the reduction
// phase below, and one after it before the next tile reuses the segments.
std::string mh1_readout_warp_stage_body(const Mh1ReadoutContract& contract)
{
    const std::string cn = std::to_string(contract.cn);
    const std::string hidden = std::to_string(contract.hidden);
    const std::string u_offset = std::to_string(contract.u_offset);
    const std::string v_offset = std::to_string(contract.v_offset);
    const std::string b_offset = std::to_string(contract.b_offset);
    const std::string w2_offset = std::to_string(contract.w2_offset);
    const std::string constant = mh1_readout_scalar(contract.silu_constant);
    const Mh1ReadoutAddresses at{&contract};
    const bool single_pass = contract.cn <= mh1_readout_threads_per_block;

    std::string text;
    text += "        const std::int32_t species = node_species[node];\n";
    text += "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n";
    text += "        const std::int32_t rd_threads = static_cast<std::int32_t>(blockDim.x);\n";
    text += "        const std::int32_t rd_lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n";
    text += "        const std::int32_t rd_warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n";
    text += "        const std::int32_t rd_nwarps = (rd_threads + 31) >> 5;\n";
    text += "        __shared__ Scalar mh1_rd_part["
        + std::to_string(contract.hidden + 1) + "][32];\n";
    if (single_pass) {
        // Upstream `k_readouts` 1-pass schedule when blockDim.x >= cn: 1 thread
        // per channel k loads U^T[k, 0..H-1] and V^T[k, 0..H-1] ONCE into
        // registers `f1`/`f2` and reuses them for forward z and reverse adjoints.
        // Falls back cleanly to strided loop if a caller launches fewer than `cn`
        // threads (e.g., 128-thread test/Python launchers on wide models).
        text += "        const bool fast_single = rd_threads >= " + cn + ";\n";
        text += "        const bool has_k = fast_single && group_lane < " + cn + ";\n";
        text += "        Scalar f1[" + hidden + "];\n";
        text += "        Scalar f2[" + hidden + "];\n";
        text += "        Scalar q_k = Scalar(0);\n";
        text += "        Scalar m0_k = Scalar(0);\n";
        text += "        Scalar m1_k = Scalar(0);\n";
        text += "        if (fast_single) {\n";
        text += "            if (has_k) {\n";
        text += "                m0_k = " + at.m0("group_lane") + ";\n";
        text += "                m1_k = " + at.m1("group_lane") + ";\n";
        text += "                q_k = readout_parameters_0[group_lane];\n";
        text += "                const Scalar* const u_row = readout_parameters_1 + "
            + u_offset + " + group_lane * " + hidden + ";\n";
        text += "                const Scalar* const v_row = readout_parameters_1 + "
            + v_offset + " + group_lane * " + hidden + ";\n";
        if (contract.hidden % 4 == 0 && contract.u_offset % 4 == 0 && contract.v_offset % 4 == 0) {
            text += "                if constexpr (sizeof(Scalar) == 4) {\n";
            text += "                    if (((reinterpret_cast<std::size_t>(u_row) | reinterpret_cast<std::size_t>(v_row)) & 15u) == 0u) {\n";
            text += "                        const float4* const u4 = reinterpret_cast<const float4*>(u_row);\n";
            text += "                        const float4* const v4 = reinterpret_cast<const float4*>(v_row);\n";
            text += "                        for (std::int32_t q = 0; q < "
                + std::to_string(contract.hidden / 4) + "; ++q) {\n";
            text += "                            const float4 uv = u4[q];\n";
            text += "                            const float4 vv = v4[q];\n";
            text += "                            f1[4 * q] = uv.x; f1[4 * q + 1] = uv.y;\n";
            text += "                            f1[4 * q + 2] = uv.z; f1[4 * q + 3] = uv.w;\n";
            text += "                            f2[4 * q] = vv.x; f2[4 * q + 1] = vv.y;\n";
            text += "                            f2[4 * q + 2] = vv.z; f2[4 * q + 3] = vv.w;\n";
            text += "                        }\n";
            text += "                    } else {\n";
            text += "                        for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
            text += "                            f1[h] = u_row[h];\n";
            text += "                            f2[h] = v_row[h];\n";
            text += "                        }\n";
            text += "                    }\n";
            text += "                } else {\n";
            text += "                    for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
            text += "                        f1[h] = u_row[h];\n";
            text += "                        f2[h] = v_row[h];\n";
            text += "                    }\n";
            text += "                }\n";
        } else {
            text += "                for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
            text += "                    f1[h] = u_row[h];\n";
            text += "                    f2[h] = v_row[h];\n";
            text += "                }\n";
        }
        text += "            }\n";
        if (contract.hidden % 4 == 0) {
            text += "            for (std::int32_t h = 0; h < " + hidden + "; h += 4) {\n";
            text += "                Scalar v0 = has_k ? (f1[h] * m0_k + f2[h] * m1_k) : Scalar(0);\n";
            text += "                Scalar v1 = has_k ? (f1[h + 1] * m0_k + f2[h + 1] * m1_k) : Scalar(0);\n";
            text += "                Scalar v2 = has_k ? (f1[h + 2] * m0_k + f2[h + 2] * m1_k) : Scalar(0);\n";
            text += "                Scalar v3 = has_k ? (f1[h + 3] * m0_k + f2[h + 3] * m1_k) : Scalar(0);\n";
            text += "                for (std::int32_t off = 16; off > 0; off >>= 1) {\n";
            text += "                    v0 += __shfl_down_sync(0xffffffffu, v0, off);\n";
            text += "                    v1 += __shfl_down_sync(0xffffffffu, v1, off);\n";
            text += "                    v2 += __shfl_down_sync(0xffffffffu, v2, off);\n";
            text += "                    v3 += __shfl_down_sync(0xffffffffu, v3, off);\n";
            text += "                }\n";
            text += "                if (rd_lane == 0) {\n";
            text += "                    mh1_rd_part[h][rd_warp] = v0;\n";
            text += "                    mh1_rd_part[h + 1][rd_warp] = v1;\n";
            text += "                    mh1_rd_part[h + 2][rd_warp] = v2;\n";
            text += "                    mh1_rd_part[h + 3][rd_warp] = v3;\n";
            text += "                }\n";
            text += "            }\n";
        } else {
            text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
            text += "                Scalar v = has_k ? (f1[h] * m0_k + f2[h] * m1_k) : Scalar(0);\n";
            text += "                for (std::int32_t off = 16; off > 0; off >>= 1)\n";
            text += "                    v += __shfl_down_sync(0xffffffffu, v, off);\n";
            text += "                if (rd_lane == 0) mh1_rd_part[h][rd_warp] = v;\n";
            text += "            }\n";
        }
        if (!contract.has_mid) {
            text += "            Scalar lin_acc = has_k ? (q_k * m0_k) : Scalar(0);\n";
            text += "            for (std::int32_t off = 16; off > 0; off >>= 1)\n";
            text += "                lin_acc += __shfl_down_sync(0xffffffffu, lin_acc, off);\n";
            text += "            if (rd_lane == 0) mh1_rd_part[" + hidden + "][rd_warp] = lin_acc;\n";
        }
        text += "        } else {\n";
        text += "            Scalar z_acc[" + hidden + "];\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "                z_acc[h] = Scalar(0);\n";
        text += "            Scalar lin_acc = Scalar(0);\n";
        text += "            for (std::int32_t index = group_lane; index < " + cn
            + "; index += rd_threads) {\n";
        text += "                const Scalar m0 = " + at.m0("index") + ";\n";
        text += "                const Scalar m1 = " + at.m1("index") + ";\n";
        if (!contract.has_mid)
            text += "                lin_acc += readout_parameters_0[index] * m0;\n";
        text += "                const Scalar* const u_row = readout_parameters_1 + "
            + u_offset + " + index * " + hidden + ";\n";
        text += "                const Scalar* const v_row = readout_parameters_1 + "
            + v_offset + " + index * " + hidden + ";\n";
        text += "                for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "                    z_acc[h] += u_row[h] * m0 + v_row[h] * m1;\n";
        text += "            }\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
        text += "                Scalar v = z_acc[h];\n";
        text += "                for (std::int32_t off = 16; off > 0; off >>= 1)\n";
        text += "                    v += __shfl_down_sync(0xffffffffu, v, off);\n";
        text += "                if (rd_lane == 0) mh1_rd_part[h][rd_warp] = v;\n";
        text += "            }\n";
        if (!contract.has_mid) {
            text += "            for (std::int32_t off = 16; off > 0; off >>= 1)\n";
            text += "                lin_acc += __shfl_down_sync(0xffffffffu, lin_acc, off);\n";
            text += "            if (rd_lane == 0) mh1_rd_part[" + hidden + "][rd_warp] = lin_acc;\n";
        }
        text += "        }\n";
    } else {
        text += "        Scalar z_acc[" + hidden + "];\n";
        text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "            z_acc[h] = Scalar(0);\n";
        text += "        Scalar lin_acc = Scalar(0);\n";
        text += "        for (std::int32_t index = group_lane; index < " + cn
            + "; index += rd_threads) {\n";
        text += "            const Scalar m0 = " + at.m0("index") + ";\n";
        text += "            const Scalar m1 = " + at.m1("index") + ";\n";
        if (!contract.has_mid)
            text += "            lin_acc += readout_parameters_0[index] * m0;\n";
        text += "            const Scalar* const u_row = readout_parameters_1 + "
            + u_offset + " + index * " + hidden + ";\n";
        text += "            const Scalar* const v_row = readout_parameters_1 + "
            + v_offset + " + index * " + hidden + ";\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "                z_acc[h] += u_row[h] * m0 + v_row[h] * m1;\n";
        text += "        }\n";
        text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
        text += "            Scalar v = z_acc[h];\n";
        text += "            for (std::int32_t off = 16; off > 0; off >>= 1)\n";
        text += "                v += __shfl_down_sync(0xffffffffu, v, off);\n";
        text += "            if (rd_lane == 0) mh1_rd_part[h][rd_warp] = v;\n";
        text += "        }\n";
        if (!contract.has_mid) {
            text += "        for (std::int32_t off = 16; off > 0; off >>= 1)\n";
            text += "            lin_acc += __shfl_down_sync(0xffffffffu, lin_acc, off);\n";
            text += "        if (rd_lane == 0) mh1_rd_part[" + hidden + "][rd_warp] = lin_acc;\n";
        }
    }
    text += "        __syncthreads();\n";
    text += "        for (std::int32_t h = group_lane; h < " + hidden
        + "; h += rd_threads) {\n";
    text += "            Scalar value = readout_parameters_1[" + b_offset
        + " + species * " + hidden + " + h];\n";
    text += "            for (std::int32_t w = 0; w < rd_nwarps; ++w)\n";
    text += "                value += mh1_rd_part[h][w];\n";
    text += "            lane_z[h] = value;\n";
    if (!contract.has_mid) {
        text += mh1_readout_sigmoid_declaration("value", "sigmoid", "            ");
        text += "            lane_gz[h] = readout_parameters_1[" + w2_offset
            + " + h] * " + constant + "\n";
        text += "                * sigmoid\n";
        text += "                * (Scalar(1) + value * (Scalar(1) - sigmoid));\n";
        text += "            lane_silu[h] = readout_parameters_1[" + w2_offset
            + " + h] * " + constant + " * value * sigmoid;\n";
    }
    text += "        }\n";
    if (!contract.has_mid) {
        text += "        if (group_lane == 0) {\n";
        text += "            Scalar lin_total = Scalar(0);\n";
        text += "            for (std::int32_t w = 0; w < rd_nwarps; ++w)\n";
        text += "                lin_total += mh1_rd_part[" + hidden + "][w];\n";
        text += "            lane_lin = lin_total;\n";
        text += "        }\n";
    }
    text += "#else\n";
    // HIP and the host shim share this block-wide reduction.
    text += "        constexpr std::int32_t shim_lanes = "
        + std::to_string(mh1_readout_shared_threads) + ";\n";
    text += "        Scalar z_acc[" + hidden + "];\n";
    text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "            z_acc[h] = Scalar(0);\n";
    text += "        Scalar lin_acc = Scalar(0);\n";
    text += "        for (std::int32_t index = group_lane; index < " + cn
        + "; index += shim_lanes) {\n";
    text += "            const Scalar m0 = " + at.m0("index") + ";\n";
    text += "            const Scalar m1 = " + at.m1("index") + ";\n";
    if (!contract.has_mid)
        text += "            lin_acc += readout_parameters_0[index] * m0;\n";
    text += "            const Scalar* const u_row = readout_parameters_1 + "
        + u_offset + " + index * " + hidden + ";\n";
    text += "            const Scalar* const v_row = readout_parameters_1 + "
        + v_offset + " + index * " + hidden + ";\n";
    text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "                z_acc[h] += u_row[h] * m0 + v_row[h] * m1;\n";
    text += "        }\n";
    text += "        __shared__ Scalar mh1_rd_all["
        + std::to_string(contract.hidden + 1) + "][shim_lanes];\n";
    text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "            mh1_rd_all[h][group_lane] = z_acc[h];\n";
    if (!contract.has_mid)
        text += "        mh1_rd_all[" + hidden + "][group_lane] = lin_acc;\n";
    text += "        __syncthreads();\n";
    text += "        for (std::int32_t h = group_lane; h < " + hidden
        + "; h += shim_lanes) {\n";
    text += "            Scalar value = readout_parameters_1[" + b_offset
        + " + species * " + hidden + " + h];\n";
    text += "            for (std::int32_t t = 0; t < shim_lanes; ++t)\n";
    text += "                value += mh1_rd_all[h][t];\n";
    text += "            lane_z[h] = value;\n";
    if (!contract.has_mid) {
        text += mh1_readout_sigmoid_declaration("value", "sigmoid", "            ");
        text += "            lane_gz[h] = readout_parameters_1[" + w2_offset
            + " + h] * " + constant + "\n";
        text += "                * sigmoid\n";
        text += "                * (Scalar(1) + value * (Scalar(1) - sigmoid));\n";
        text += "            lane_silu[h] = readout_parameters_1[" + w2_offset
            + " + h] * " + constant + " * value * sigmoid;\n";
    }
    text += "        }\n";
    if (!contract.has_mid) {
        text += "        if (group_lane == 0) {\n";
        text += "            Scalar lin_total = Scalar(0);\n";
        text += "            for (std::int32_t t = 0; t < shim_lanes; ++t)\n";
        text += "                lin_total += mh1_rd_all[" + hidden + "][t];\n";
        text += "            lane_lin = lin_total;\n";
        text += "        }\n";
    }
    text += "#endif\n";
    return text;
}

// The bias class's mid phase: after the staging barrier every lane's z is
// visible, and the node's owner lane (``group_lane == 0``) runs the extra
// linear in the same serial order the host body uses, writing the node's gz
// segment so the reduction phase's lane-spread adjoint seeding reads the same
// per-node values. The mid linear is a square HxH product whose every output
// consumes every activated z, so it cannot be split over lanes without a
// second staging barrier; the block barrier after this phase is that barrier
// for the gz segment. Emits nothing for the non-bias class.
std::string mh1_readout_warp_mid_body(const Mh1ReadoutContract& contract)
{
    if (!contract.has_mid)
        return "";
    const std::string cn = std::to_string(contract.cn);
    const std::string hidden = std::to_string(contract.hidden);
    const std::string wmid_offset = std::to_string(contract.wmid_offset);
    const std::string bmid_offset = std::to_string(contract.bmid_offset);
    const std::string w2_offset = std::to_string(contract.w2_offset);
    const std::string constant = mh1_readout_scalar(contract.silu_constant);
    const Mh1ReadoutAddresses at{&contract};

    std::string text;
    text += "        if (group_lane == 0) {\n";
    text += "            Scalar za[" + hidden + "];\n";
    text += "            for (std::int32_t j = 0; j < " + hidden + "; ++j) {\n";
    text += mh1_readout_sigmoid_declaration(
        "lane_z[j]", "sigmoid_in", "                ");
    text += "                za[j] = " + constant + " * lane_z[j] * sigmoid_in;\n";
    text += "            }\n";
    text += "            Scalar mid_h[" + hidden + "];\n";
    text += "            for (std::int32_t i = 0; i < " + hidden + "; ++i) {\n";
    text += "                Scalar s = readout_parameters_1[" + bmid_offset
        + " + i];\n";
    text += "                for (std::int32_t j = 0; j < " + hidden + "; ++j)\n";
    text += "                    s += readout_parameters_1[" + wmid_offset
        + " + j * " + hidden + " + i] * za[j];\n";
    text += "                mid_h[i] = s;\n";
    text += "            }\n";
    text += "            Scalar contribution = Scalar(0);\n";
    text += "            for (std::int32_t index = 0; index < " + cn
        + "; ++index)\n";
    text += "                contribution += readout_parameters_0[index] * "
        + at.m0("index") + ";\n";
    text += "            for (std::int32_t i = 0; i < " + hidden + "; ++i) {\n";
    text += "                const Scalar value = mid_h[i];\n";
    text += mh1_readout_sigmoid_declaration("value", "sigmoid", "                ");
    text += "                contribution += readout_parameters_1[" + w2_offset
        + " + i] * " + constant + " * value * sigmoid;\n";
    text += "            }\n";
    text += "            node_energies[node] += "
        "static_cast<double>(contribution);\n";
    text += "            Scalar gz_h[" + hidden + "];\n";
    text += "            for (std::int32_t i = 0; i < " + hidden + "; ++i) {\n";
    text += mh1_readout_sigmoid_declaration(
        "mid_h[i]", "sigmoid_b", "                ");
    text += "                gz_h[i] = readout_parameters_1[" + w2_offset
        + " + i] * " + constant + "\n";
    text += "                    * sigmoid_b\n";
    text += "                    * (Scalar(1) + mid_h[i] * (Scalar(1) - sigmoid_b));\n";
    text += "            }\n";
    text += "            for (std::int32_t j = 0; j < " + hidden + "; ++j) {\n";
    text += "                Scalar s = Scalar(0);\n";
    text += "                for (std::int32_t i = 0; i < " + hidden + "; ++i)\n";
    text += "                    s += readout_parameters_1[" + wmid_offset
        + " + j * " + hidden + " + i] * gz_h[i];\n";
    text += mh1_readout_sigmoid_declaration(
        "lane_z[j]", "sigmoid_in", "                ");
    text += "                lane_gz[j] = s * " + constant + " * sigmoid_in\n";
    text += "                    * (Scalar(1) + lane_z[j] * (Scalar(1) - sigmoid_in));\n";
    text += "            }\n";
    text += "        }\n";
    return text;
}

// The reduction phase of the per-node body: the two reductions over `index`
// and over `h` keep their exact serial order on the node's owner lane
// (`group_lane == 0`), and the adjoint loops spread their `index` outputs
// over the group's lanes (`index = group_lane mod 16`), so every element is
// accumulated over the same terms in the same order and the device result is
// the serial result: grouping nodes never reassociates arithmetic. Reads the
// staged segments the barrier after the staging phase made visible.
std::string mh1_readout_warp_reduce_body(const Mh1ReadoutContract& contract)
{
    const std::string cn = std::to_string(contract.cn);
    const std::string hidden = std::to_string(contract.hidden);
    const std::string u_offset = std::to_string(contract.u_offset);
    const std::string v_offset = std::to_string(contract.v_offset);
    const std::string w2_offset = std::to_string(contract.w2_offset);
    const std::string constant = mh1_readout_scalar(contract.silu_constant);
    const Mh1ReadoutAddresses at{&contract};

    const bool single_pass = contract.cn <= mh1_readout_threads_per_block;
    std::string text;
    if (!contract.has_mid) {
        text += "        if (group_lane == 0) {\n";
        text += "            Scalar contribution = lane_lin;\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "                contribution += lane_silu[h];\n";
        text += "            node_energies[node] += "
            "static_cast<double>(contribution);\n";
        text += "        }\n";
    }
    text += "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n";
    if (single_pass) {
        text += "        if (fast_single) {\n";
        text += "            if (has_k) {\n";
        text += "                Scalar v0 = q_k;\n";
        text += "                Scalar v1 = Scalar(0);\n";
        text += "                for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
        text += "                    const Scalar g = lane_gz[h];\n";
        text += "                    v0 += f1[h] * g;\n";
        text += "                    v1 += f2[h] * g;\n";
        text += "                }\n";
        text += "                " + at.m0_adjoint("group_lane") + " += v0;\n";
        text += "                " + at.m1_adjoint("group_lane") + " = v1;\n";
        text += "            }\n";
        text += "        } else {\n";
        text += "            Scalar gz_reg[" + hidden + "];\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "                gz_reg[h] = lane_gz[h];\n";
        text += "            for (std::int32_t index = group_lane; index < " + cn
            + "; index += rd_threads) {\n";
        text += "                Scalar v0 = readout_parameters_0[index];\n";
        text += "                Scalar v1 = Scalar(0);\n";
        text += "                const Scalar* const u_row = readout_parameters_1 + "
            + u_offset + " + index * " + hidden + ";\n";
        text += "                const Scalar* const v_row = readout_parameters_1 + "
            + v_offset + " + index * " + hidden + ";\n";
        text += "                for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
        text += "                    const Scalar g = gz_reg[h];\n";
        text += "                    v0 += u_row[h] * g;\n";
        text += "                    v1 += v_row[h] * g;\n";
        text += "                }\n";
        text += "                " + at.m0_adjoint("index") + " += v0;\n";
        text += "                " + at.m1_adjoint("index") + " = v1;\n";
        text += "            }\n";
        text += "        }\n";
    } else {
        text += "        Scalar gz_reg[" + hidden + "];\n";
        text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
        text += "            gz_reg[h] = lane_gz[h];\n";
        text += "        for (std::int32_t index = group_lane; index < " + cn
            + "; index += rd_threads) {\n";
        text += "            Scalar v0 = readout_parameters_0[index];\n";
        text += "            Scalar v1 = Scalar(0);\n";
        text += "            const Scalar* const u_row = readout_parameters_1 + "
            + u_offset + " + index * " + hidden + ";\n";
        text += "            const Scalar* const v_row = readout_parameters_1 + "
            + v_offset + " + index * " + hidden + ";\n";
        text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
        text += "                const Scalar g = gz_reg[h];\n";
        text += "                v0 += u_row[h] * g;\n";
        text += "                v1 += v_row[h] * g;\n";
        text += "            }\n";
        text += "            " + at.m0_adjoint("index") + " += v0;\n";
        text += "            " + at.m1_adjoint("index") + " = v1;\n";
        text += "        }\n";
    }
    text += "#else\n";
    text += "        Scalar gz_reg[" + hidden + "];\n";
    text += "        for (std::int32_t h = 0; h < " + hidden + "; ++h)\n";
    text += "            gz_reg[h] = lane_gz[h];\n";
    text += "        for (std::int32_t index = group_lane; index < " + cn
        + "; index += shim_lanes) {\n";
    text += "            Scalar v0 = readout_parameters_0[index];\n";
    text += "            Scalar v1 = Scalar(0);\n";
    text += "            const Scalar* const u_row = readout_parameters_1 + "
        + u_offset + " + index * " + hidden + ";\n";
    text += "            const Scalar* const v_row = readout_parameters_1 + "
        + v_offset + " + index * " + hidden + ";\n";
    text += "            for (std::int32_t h = 0; h < " + hidden + "; ++h) {\n";
    text += "                const Scalar g = gz_reg[h];\n";
    text += "                v0 += u_row[h] * g;\n";
    text += "                v1 += v_row[h] * g;\n";
    text += "            }\n";
    text += "            " + at.m0_adjoint("index") + " += v0;\n";
    text += "            " + at.m1_adjoint("index") + " = v1;\n";
    text += "        }\n";
    text += "#endif\n";
    return text;
}

// V2 uses one independent node per worker. The scalar band leads every
// l-major source, including a retained l=2 final product. The caller clears
// the other bands before launching the readout.
std::string render_depth_readout(const nlohmann::json& model, bool device)
{
    const auto& readouts = model.at("readouts");
    const auto depth = readouts.size();
    if (!readouts.is_array() || (depth != 1 && depth != 3)
        || model.at("layer_count") != depth)
        reject("MH1 V2 readout expects one or three source layers");
    int channels = 0;
    for (std::size_t layer = 0; layer < depth; ++layer) {
        const auto& descriptor = readouts[layer].at("descriptor");
        const bool linear = layer == 0 || layer + 1 < depth;
        if (linear && descriptor.at("class") != "LinearReadoutBlock")
            reject("MH1 V2 readout needs a linear head on every prefix");
        auto input = mh1_readout_linear(
            descriptor.at(linear ? "linear" : "linear_1"), "source");
        mh1_readout_assign_lmajor_input(input, "source");
        if (mh1_readout_l0_block(input, "source") != 0
            || (linear && input.output_dimension != 1))
            reject("MH1 V2 readout needs a leading scalar block");
        const int width = input.input_blocks.front().multiplicity;
        if (layer && width != channels)
            reject("MH1 V2 readout needs equal scalar widths");
        channels = width;
    }

    std::ostringstream text;
    text << R"MH1(
#if !defined(__CUDACC_RTC__) && !defined(__HIPCC_RTC__)
#include <cmath>
#include <cstdint>
#endif
using Scalar = float;
)MH1";
    if (device)
        text << R"MH1(
extern "C" __global__ void symmetrix_mh1_readout(SymmetrixMh1ReadoutArgsV2 value)
{
    const auto* args = &value;
    const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
)MH1";
    else
        text << R"MH1(
extern "C" void symmetrix_mh1_readout(const SymmetrixMh1ReadoutArgsV2* args)
{
    const int64_t first = 0, stride = 1;
)MH1";
    text << "    constexpr int C = " << channels << ", D = " << depth << ";\n";
    text << R"MH1(
    if (args->struct_size != sizeof(*args) || args->layer_count != D) return;
    for (int64_t node = first; node < args->num_nodes; node += stride) {
        Scalar energy = 0;
        for (int layer = 0; layer < (D == 1 ? 1 : D-1); ++layer) {
            const Scalar* x = static_cast<const Scalar*>(args->layer_output[layer]) + node*C;
            const Scalar* q = static_cast<const Scalar*>(args->readout_parameters[layer]);
            Scalar* seed = static_cast<Scalar*>(args->layer_output_adjoint[layer]) + node*C;
            for (int i=0; i<C; ++i) {
                energy += x[i] * q[i];
                seed[i] = q[i];
            }
        }
)MH1";
    if (depth == 3) {
        // Reuse the same validation of the nonlinear scalar tail and the
        // activation constants as in V1. All three input widths were checked.
        const auto tail = mh1_readout_contract({
            {"readouts", nlohmann::json::array({readouts.front(), readouts.back()})},
            {"species", model.at("species")}});
        text << "        constexpr int H = " << tail.hidden << ", T = "
             << tail.species << ";\n"
             << "        constexpr bool mid = " << (tail.has_mid ? "true" : "false")
             << ";\n";
        text << R"MH1(
        const auto* weights = static_cast<const Scalar*>(args->readout_parameters[D-1]);
        const auto* bias = weights + D*C*H;
        const auto* wmid = bias + T*H;
        const auto* bmid = wmid + (mid ? H*H : 0);
        const auto* last = bmid + (mid ? H : 0);
        const Scalar scale = last[H];
        Scalar z[H], dz[H], act[H], derivative[H];
        for (int h=0; h<H; ++h)
            z[h] = bias[args->node_species[node]*H + h];
        for (int l=0; l<D; ++l) {
            const auto* x = static_cast<const Scalar*>(args->layer_output[l]) + node*C;
            for (int i=0; i<C; ++i)
                for (int h=0; h<H; ++h)
                    z[h] += x[i] * weights[(l*C+i)*H+h];
        }
        for (int h=0; h<H; ++h) {
            const Scalar exponent = expf(-z[h]);
            const Scalar sig = exponent <= Scalar(1.0e38f)
                ? Scalar(1) / (Scalar(1) + exponent) : Scalar(0);
            act[h] = scale * z[h] * sig;
            derivative[h] = scale * sig * (Scalar(1) + z[h] * (Scalar(1)-sig));
            dz[h] = mid ? Scalar(0) : last[h];
        }
        if (mid) {
            for (int j=0; j<H; ++j) {
                Scalar value = bmid[j];
                for (int h=0; h<H; ++h)
                    value += act[h] * wmid[h*H+j];
                const Scalar exponent = expf(-value);
                const Scalar sig = exponent <= Scalar(1.0e38f)
                    ? Scalar(1) / (Scalar(1) + exponent) : Scalar(0);
                energy += last[j] * scale * value * sig;
                const Scalar g = last[j] * scale * sig * (Scalar(1)+value*(Scalar(1)-sig));
                for (int h=0; h<H; ++h)
                    dz[h] += g * wmid[h*H+j];
            }
        } else {
            for (int h=0; h<H; ++h)
                energy += act[h] * last[h];
        }
        for (int h=0; h<H; ++h)
            dz[h] *= derivative[h];
        for (int l=0; l<D; ++l) {
            auto* seed = static_cast<Scalar*>(args->layer_output_adjoint[l]) + node*C;
            for (int i=0; i<C; ++i) {
                Scalar correction = 0;
                for (int h=0; h<H; ++h)
                    correction += dz[h] * weights[(l*C+i)*H+h];
                seed[i] += correction;
            }
        }
)MH1";
    }
    text << R"MH1(
        static_cast<double*>(args->node_energies)[node] = static_cast<double>(energy);
    }
}
)MH1";
    return text.str();
}

// ---------------------------------------------------------------------------
// Source assembly (global scope: the exported entry has C linkage).
// ---------------------------------------------------------------------------

} // namespace

std::string render_mh1_readout_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target)
{
    if (stage != "readout")
        reject(
            "MH1 readout renderer renders the model-wide 'readout' slot, got "
            "'" + stage + "'");
    if (reverse)
        reject(
            "MH1 readout stage 'readout' declares the reverse direction but "
            "the sequence has no readout reverse slot: the single forward "
            "artifact covers both layers' blocks plus the adjoint seeding "
            "(M3 ledger Ruling 3)");
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    const bool device = is_device_target(target);
    if (model.contains("layer_count") && model.at("layer_count") != 2)
        return render_depth_readout(model, device);
    const Mh1ReadoutContract contract = mh1_readout_contract(model);
    // One block handles one node. NVRTC needs the launch width to budget
    // registers for wide FP64 readouts, including the Polar-M head.
    constexpr int threads_per_block = mh1_readout_threads_per_block;
    const std::string body = mh1_readout_node_body(contract);
    const std::string stage_body = mh1_readout_warp_stage_body(contract);
    const std::string mid_body = mh1_readout_warp_mid_body(contract);
    const std::string reduce_body = mh1_readout_warp_reduce_body(contract);

    std::ostringstream text;
    text << "// MH1 readout stage body (M3 Task 4, M2.2 composed tables).\n"
            "// Rendered by the C++ readout stage renderer from the projected\n"
            "// MH1 contract; the registry emits the ABI header, identity\n"
            "// symbols, and the entry point around this body. No whole-module\n"
            "// generator identity appears here.\n"
            "\n"
         << (is_gfx_target(target)
                 ? "#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)\n"
                 : "#if defined(__CUDACC_RTC__)\n")
         << "namespace std {\n"
            "using ::int32_t;\n"
            "using ::uint32_t;\n"
            "using ::int64_t;\n"
            "using size_t = decltype(sizeof(0));\n"
            "}\n"
            "#else\n"
            "#include <cmath>\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#endif\n"
            "\n"
            "namespace {\n"
            "\n"
            "using Scalar = float;\n"
            "\n"
            "} // namespace\n\n";

    const std::string bases =
        "        const std::int64_t nodes = args->num_nodes;\n"
        "        const Scalar* const layer_output_0 =\n"
        "            static_cast<const Scalar*>(args->layer_output[0]);\n"
        "        const Scalar* const layer_output_1 =\n"
        "            static_cast<const Scalar*>(args->layer_output[1]);\n"
        "        Scalar* const layer_output_adjoint_0 =\n"
        "            static_cast<Scalar*>(args->layer_output_adjoint[0]);\n"
        "        Scalar* const layer_output_adjoint_1 =\n"
        "            static_cast<Scalar*>(args->layer_output_adjoint[1]);\n"
        "        const std::int32_t* const node_species = args->node_species;\n";
    // The bias class needs one extra block barrier between the staged z and
    // the mid linear's gz segment. The non-bias class empties this phase, so
    // its loop stays the two-phase staging/reduction structure the warp body
    // has always emitted.
    const std::string mid_phase =
        mid_body.empty()
        ? std::string()
        : mid_body + "        __syncthreads();\n";
    if (device) {
        text << "extern \"C\" __global__ void\n"
                "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n"
                "__launch_bounds__(" << threads_per_block << ")\n"
                "#endif\n"
                "symmetrix_mh1_readout(\n"
                "    const SymmetrixMh1ReadoutArgsV1 args_value)\n"
                "{\n"
                "    const SymmetrixMh1ReadoutArgsV1* const args =\n"
                "        &args_value;\n"
                "    const Scalar* const readout_parameters_0 =\n"
                "        static_cast<const Scalar*>(args->"
                "readout_parameters[0]);\n"
                "    const Scalar* const readout_parameters_1 =\n"
                "        static_cast<const Scalar*>(args->"
                "readout_parameters[1]);\n"
                "    double* const node_energies =\n"
                "        static_cast<double*>(args->node_energies);\n"
             << "    __shared__ Scalar lane_z[" << contract.hidden << "];\n"
                "    __shared__ Scalar lane_gz[" << contract.hidden << "];\n"
                "    __shared__ Scalar lane_silu[" << contract.hidden << "];\n"
                "    __shared__ Scalar lane_lin;\n"
                "    const std::int32_t group_lane =\n"
                "        static_cast<std::int32_t>(threadIdx.x);\n"
                "    const std::int64_t node_count = args->num_nodes;\n"
                "    for (std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
                "         node < node_count;\n"
                "         node += static_cast<std::int64_t>(gridDim.x)) {\n"
             << bases << stage_body
             << "        __syncthreads();\n"
             << mid_phase
             << reduce_body
             << "        __syncthreads();\n"
                "    }\n"
                "}\n";
    } else {
        text << "extern \"C\" void symmetrix_mh1_readout(\n"
                "    const SymmetrixMh1ReadoutArgsV1* args)\n"
                "{\n"
                "    const Scalar* const readout_parameters_0 =\n"
                "        static_cast<const Scalar*>(args->"
                "readout_parameters[0]);\n"
                "    const Scalar* const readout_parameters_1 =\n"
                "        static_cast<const Scalar*>(args->"
                "readout_parameters[1]);\n"
                "    double* const node_energies =\n"
                "        static_cast<double*>(args->node_energies);\n"
                "    for (std::int64_t node = 0; node < args->num_nodes; "
                "++node) {\n"
             << bases << body
             << "    }\n"
                "}\n";
    }
    return text.str();
}

} // namespace symmetrix::render
