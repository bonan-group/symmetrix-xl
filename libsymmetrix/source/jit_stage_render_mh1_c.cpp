// MH1 conditioning (`c`) stage renderer bodies (M3 Task 2): c0_forward,
// c1_forward, c0_reverse, and c1_reverse.
//
// These are the C++ emitters for the per-layer pair conditioner the MH1
// monolith executes as its graph-wide conditioning owners: the conditioned
// prefix MLP that produces the per-edge phi the `m` stage contracts, and the
// density MLP whose `tanh(raw * raw)` output accumulates into the node
// densities (`launch_generated_conditioning_forward`,
// mace_nonlinear_kokkos_impl.tpp:4280-4363, and the reverse launch at
// :6181-6264). The whole-module path keeps rendering the same owners from
// Python (`mh1_jit_codegen._render_conditioner_network_helpers` +
// `_render_conditioning_owners`); this renderer composes the same primitives
// in C++ for the stage artifact path, so a stage artifact and the whole-module
// owner are the same algebra emitted twice.
//
// Faithfulness rules (mirroring the radial and message families):
//   - every parameter offset and layer extent is COMPUTED text from the
//     projected contract (never transcribed): the packed runtime parameter
//     array is the monolith's `packed_runtime_parameters` order — a linear
//     layer stores its row-major `[output, input]` weight then its bias, a
//     layer norm its gamma then its beta, a SiLU nothing — and the emitted
//     body indexes it with the literal offsets that packing produces;
//   - the emitted statement order inside each accumulator is the Python
//     emitter's, so the float32 accumulation sequence per (edge, row) is the
//     monolith's;
//   - the conditioned first linear layer multiplies only the first
//     `dynamic_input_dimension` columns of its weight row (the folded
//     conditioned columns are supplied as the per-edge contribution tables),
//     exactly like the emitted plugin helper;
//   - the forward is receiver-owned: one owner walks a receiver's whole CSR
//     range and stores one density sum, so every output element has exactly
//     one owner and the stage carries no atomics and no reduction order. The
//     monolith's device owner reduces the same edge range across a block; the
//     stage lane keeps the host accumulation order on both targets, which is
//     the tighter of the two and the one the reference mirrors;
//   - the reverse is edge-owned and RECOMPUTES the networks (no cross-stage
//     tape, ledger Ruling 15): every edge's radial adjoint and cutoff-scale
//     adjoint element is computed once, in edge order, and accumulated with
//     `+=` into executor-zero-filled buffers. The monolith's host owner
//     recomputes the density network twice per edge (once for the forward
//     value, once inside its reverse helper); the stage folds the seeding into
//     the single reverse helper, which changes no value and no accumulation
//     order — the emitters differ only in how often the same deterministic
//     forward is evaluated.
//
// Host-side code only: no Kokkos headers. The device source compiles under
// NVRTC; the host source compiles as a plain C++ shared library. The exported
// stage entry points sit at global scope with C linkage; every helper lives in
// the anonymous namespace.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_mh1_c.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::render {
namespace {

// ---------------------------------------------------------------------------
// Contract extraction: the two AffineMLP networks of one interaction, packed
// exactly like mh1_jit_codegen._conditioner_network_layout (the layout the
// whole-module owners are rendered from).
// ---------------------------------------------------------------------------

enum class Mh1ConditionerLayerType {
    linear,
    layer_norm,
    silu,
};

struct Mh1ConditionerLayer {
    int program_index = 0;
    Mh1ConditionerLayerType type = Mh1ConditionerLayerType::linear;
    int input_dimension = 0;
    int output_dimension = 0;
    int dimension = 0;
    double eps = 0.0;
    int weight_offset = 0;
    int bias_offset = 0;
    int gamma_offset = 0;
    int beta_offset = 0;
};

struct Mh1ConditionerNetwork {
    long long dynamic_input_dimension = 0;
    long long output_dimension = 0;
    long long first_layer_contribution_dimension = 0;
    std::vector<Mh1ConditionerLayer> layers;
};

struct Mh1ConditioningProgram {
    long long radial_dimension = 0;
    long long phi_dimension = 0;
    Mh1ConditionerNetwork conditioned_prefix;
    Mh1ConditionerNetwork density;
};

const nlohmann::json& mh1_conditioning_member(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const auto entry = parent.find(key);
    if (entry == parent.end())
        reject(
            std::string("MH1 conditioning ") + role
            + " contract is missing '" + key + "'");
    return *entry;
}

long long mh1_conditioning_int(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const nlohmann::json& value = mh1_conditioning_member(parent, key, role);
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            std::string("MH1 conditioning ") + role + " field '" + key
            + "' must be an integer");
    return value.get<long long>();
}

double mh1_conditioning_number(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const nlohmann::json& value = mh1_conditioning_member(parent, key, role);
    if (!value.is_number())
        reject(
            std::string("MH1 conditioning ") + role + " field '" + key
            + "' must be numeric");
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 conditioning ") + role + " field '" + key
            + "' must be finite");
    return number;
}

// Scalar(<%.17g>) in the emitted text — round-trip-precise, like the sibling
// families' scalar literals.
std::string mh1_conditioning_scalar(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string("Scalar(") + buffer + ")";
}

// One network's packed layout. `layer_count` is the number of program layers
// this network's emitter evaluates: the prefix factorization stops before the
// final affine (the UVU program owns it), the density network evaluates all of
// its layers.
Mh1ConditionerNetwork mh1_conditioner_network(
    const nlohmann::json& descriptor, const char* role, long long layer_count)
{
    const nlohmann::json& layers_value = mh1_conditioning_member(
        descriptor, "layers", role);
    if (!layers_value.is_array())
        reject(
            std::string("MH1 conditioning ") + role
            + " descriptor must list its layers");
    const long long declared = static_cast<long long>(layers_value.size());
    if (layer_count < 0 || layer_count > declared)
        reject(
            std::string("MH1 conditioning ") + role + " prefix layer count "
            + std::to_string(layer_count) + " is outside the network's "
            + std::to_string(declared) + " layers");

    Mh1ConditionerNetwork network;
    network.dynamic_input_dimension =
        mh1_conditioning_int(descriptor, "dynamic_input_dimension", role);
    if (network.dynamic_input_dimension <= 0)
        reject(
            std::string("MH1 conditioning ") + role
            + " dynamic input dimension must be positive, got "
            + std::to_string(network.dynamic_input_dimension));

    long long parameter_offset = 0;
    long long previous_output = -1;
    for (long long index = 0; index < layer_count; ++index) {
        const nlohmann::json& layer = layers_value[static_cast<std::size_t>(index)];
        if (!layer.is_object())
            reject(
                std::string("MH1 conditioning ") + role + " layer "
                + std::to_string(index) + " is not an object");
        const nlohmann::json& type_value =
            mh1_conditioning_member(layer, "type", role);
        if (!type_value.is_string())
            reject(
                std::string("MH1 conditioning ") + role + " layer "
                + std::to_string(index) + " type must be a string");
        const std::string type = type_value.get<std::string>();
        Mh1ConditionerLayer packed;
        packed.program_index = static_cast<int>(index);
        if (type == "linear") {
            packed.type = Mh1ConditionerLayerType::linear;
            packed.input_dimension =
                static_cast<int>(mh1_conditioning_int(layer, "input_dimension", role));
            packed.output_dimension =
                static_cast<int>(mh1_conditioning_int(layer, "output_dimension", role));
            if (packed.input_dimension <= 0 || packed.output_dimension <= 0)
                reject(
                    std::string("MH1 conditioning ") + role + " linear layer "
                    + std::to_string(index) + " dimensions must be positive");
            if (packed.input_dimension < network.dynamic_input_dimension
                && index == 0)
                reject(
                    std::string("MH1 conditioning ") + role + " first linear "
                    "layer input dimension "
                    + std::to_string(packed.input_dimension)
                    + " is narrower than its dynamic input dimension "
                    + std::to_string(network.dynamic_input_dimension));
            const long long weight_count = static_cast<long long>(
                packed.input_dimension) * packed.output_dimension;
            packed.weight_offset = static_cast<int>(parameter_offset);
            packed.bias_offset = static_cast<int>(parameter_offset + weight_count);
            parameter_offset += weight_count + packed.output_dimension;
        } else if (type == "layer_norm") {
            packed.type = Mh1ConditionerLayerType::layer_norm;
            packed.dimension =
                static_cast<int>(mh1_conditioning_int(layer, "dimension", role));
            if (packed.dimension <= 0)
                reject(
                    std::string("MH1 conditioning ") + role
                    + " layer norm dimension must be positive, layer "
                    + std::to_string(index));
            packed.input_dimension = packed.dimension;
            packed.output_dimension = packed.dimension;
            packed.eps = mh1_conditioning_number(layer, "eps", role);
            packed.gamma_offset = static_cast<int>(parameter_offset);
            packed.beta_offset =
                static_cast<int>(parameter_offset + packed.dimension);
            parameter_offset += 2 * packed.dimension;
        } else if (type == "silu") {
            packed.type = Mh1ConditionerLayerType::silu;
            packed.dimension =
                static_cast<int>(mh1_conditioning_int(layer, "dimension", role));
            if (packed.dimension <= 0)
                reject(
                    std::string("MH1 conditioning ") + role
                    + " SiLU dimension must be positive, layer "
                    + std::to_string(index));
            packed.input_dimension = packed.dimension;
            packed.output_dimension = packed.dimension;
        } else {
            reject(
                std::string("MH1 conditioning ") + role + " layer "
                + std::to_string(index) + " has type '" + type
                + "'; the stage renderer emits linear, layer_norm, and silu "
                  "programs");
        }
        if (previous_output >= 0 && packed.input_dimension != previous_output)
            reject(
                std::string("MH1 conditioning ") + role + " layer "
                + std::to_string(index) + " input dimension "
                + std::to_string(packed.input_dimension)
                + " does not continue the previous layer's output dimension "
                + std::to_string(previous_output));
        previous_output = packed.output_dimension;
        network.layers.push_back(packed);
    }
    if (!network.layers.empty()) {
        network.output_dimension = network.layers.back().output_dimension;
        network.first_layer_contribution_dimension =
            network.layers.front().output_dimension;
    } else {
        network.output_dimension = network.dynamic_input_dimension;
        network.first_layer_contribution_dimension = 0;
    }
    return network;
}

Mh1ConditioningProgram mh1_conditioning_program(const nlohmann::json& model)
{
    const auto interaction_entry = model.find("interaction");
    if (interaction_entry == model.end() || !interaction_entry->is_object())
        reject(
            "MH1 conditioning render requires a projected contract payload "
            "with an 'interaction' descriptor");
    const nlohmann::json& interaction = *interaction_entry;
    const nlohmann::json& conditioned = mh1_conditioning_member(
        interaction, "conditioned_mlp", "conditioned_prefix");
    const nlohmann::json& density =
        mh1_conditioning_member(interaction, "density_mlp", "density");
    const nlohmann::json& factorization =
        mh1_conditioning_member(conditioned, "factorization", "conditioned_prefix");
    const long long prefix_layer_count =
        mh1_conditioning_int(factorization, "prefix_layer_count", "conditioned_prefix");
    // A zero layer count is the IDENTITY conditioned prefix (MACE folds the
    // whole conditioned MLP into the final affine a later stage owns): the
    // rendered phi IS the radial feature block, so phi_dimension is the
    // radial dimension, the contribution dimension is zero, and the emitted
    // forward copies the radial block through. The per-edge condition is
    // therefore folded into the density network's first affine only -- the
    // conditioned columns belong to that downstream final affine. This is
    // the same empty-network convention `mh1_conditioner_network` and the
    // whole-module `conditioner_network_layout` already model, so the stage
    // and oracle renders agree for the identity case.
    if (prefix_layer_count < 0)
        reject(
            "MH1 conditioning conditioned-prefix layer count must be "
            "non-negative; got " + std::to_string(prefix_layer_count));

    Mh1ConditioningProgram program;
    program.conditioned_prefix = mh1_conditioner_network(
        conditioned, "conditioned_prefix", prefix_layer_count);
    const nlohmann::json& density_layers_value =
        mh1_conditioning_member(density, "layers", "density");
    if (!density_layers_value.is_array())
        reject("MH1 conditioning density descriptor must list its layers");
    program.density = mh1_conditioner_network(
        density, "density",
        static_cast<long long>(density_layers_value.size()));

    if (program.density.dynamic_input_dimension
        != program.conditioned_prefix.dynamic_input_dimension)
        reject(
            "MH1 conditioning networks must share one radial dimension: "
            "conditioned prefix "
            + std::to_string(program.conditioned_prefix.dynamic_input_dimension)
            + ", density "
            + std::to_string(program.density.dynamic_input_dimension));
    if (program.density.output_dimension != 1)
        reject(
            "MH1 conditioning density program must produce one scalar, got "
            + std::to_string(program.density.output_dimension));
    // The conditioned columns are folded into the conditioned prefix's first
    // affine, so that layer must be the linear the contribution tables add
    // into; anything else would silently drop the per-edge condition. An
    // EMPTY prefix has no first affine to fold into: the condition enters
    // only the density network's first affine (`first_layer_contribution_
    // dimension` is zero for the prefix, so its tables are not consulted).
    if (!program.conditioned_prefix.layers.empty()
        && program.conditioned_prefix.layers.front().type
            != Mh1ConditionerLayerType::linear)
        reject(
            "MH1 conditioning conditioned-prefix program must start with a "
            "linear layer: the folded per-edge condition enters its output");
    if (!program.density.layers.empty()
        && program.density.layers.front().type
            != Mh1ConditionerLayerType::linear)
        reject(
            "MH1 conditioning density program must start with a linear layer: "
            "the folded per-edge condition enters its output");
    program.radial_dimension = program.conditioned_prefix.dynamic_input_dimension;
    program.phi_dimension = program.conditioned_prefix.output_dimension;
    return program;
}

// ---------------------------------------------------------------------------
// Emitted helpers: one forward and one reverse evaluation per network, with
// the packed parameter offsets as literals (mh1_jit_codegen's
// _render_conditioner_forward_evaluation / _render_conditioner_network_helpers
// spelled for a stage artifact).
// ---------------------------------------------------------------------------

// The emitted sigmoid declaration, guarded for the host fast-math policy:
// `Scalar(1) / (Scalar(1) + expf(-value))` becomes an approximate reciprocal
// plus a Newton refinement, and once `expf` overflows to +inf (|value| > ~87)
// the refinement evaluates 0 * inf and yields NaN (M5 Task 9 item C: NaN
// energies on dense small graphs). The finite-bound guard is bit-identical
// for every exponent below 1e38 and saturates the underflowing tail to zero
// -- the value the sigmoid has to float32 precision there. A positive
// comparison over a finite bound is the fast-math rule's sanctioned shape
// (R-M5.3): no NaN/Inf probe, preserved under -ffast-math.
std::string mh1_conditioner_sigmoid_declaration(
    const std::string& indent, const std::string& value_expression,
    const std::string& name)
{
    return indent + "const Scalar " + name + "_exponent = expf(-"
        + value_expression + ");\n"
        + indent + "const Scalar " + name + " = " + name
        + "_exponent <= Scalar(1.0e38f)\n"
        + indent + "    ? Scalar(1) / (Scalar(1) + " + name
        + "_exponent) : Scalar(0);\n";
}

std::string mh1_conditioner_forward_body(const Mh1ConditionerNetwork& network)
{
    std::string text;
    bool first = true;
    for (const Mh1ConditionerLayer& layer : network.layers) {
        const std::string index = std::to_string(layer.program_index);
        const std::string output_name = "activation_" + std::to_string(
            layer.program_index + 1);
        const std::string input_name =
            first ? "radial" : "activation_" + index;
        text += "    Scalar " + output_name + "["
            + std::to_string(layer.output_dimension) + "];\n";
        if (layer.type == Mh1ConditionerLayerType::linear) {
            const std::string active_input = std::to_string(
                first ? network.dynamic_input_dimension : layer.input_dimension);
            text += "    for (std::int32_t row = 0; row < "
                + std::to_string(layer.output_dimension) + "; ++row) {\n";
            text += "        Scalar value = parameters["
                + std::to_string(layer.bias_offset) + " + row];\n";
            if (first)
                text += "        value += source_first_layer[row]"
                        " + target_first_layer[row];\n";
            text += "        for (std::int32_t column = 0; column < " + active_input
                + "; ++column) {\n";
            text += "            value += parameters["
                + std::to_string(layer.weight_offset) + " + row * "
                + std::to_string(layer.input_dimension) + " + column] * "
                + input_name + "[column];\n";
            text += "        }\n";
            text += "        " + output_name + "[row] = value;\n";
            text += "    }\n";
        } else if (layer.type == Mh1ConditionerLayerType::layer_norm) {
            const std::string dimension = std::to_string(layer.dimension);
            const std::string mean = "mean_" + index;
            const std::string variance = "variance_" + index;
            const std::string inverse_stddev = "inverse_stddev_" + index;
            text += "    Scalar " + mean + " = Scalar(0);\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        " + mean + " += " + input_name + "[column];\n";
            text += "    }\n";
            text += "    " + mean + " /= "
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + ";\n";
            text += "    Scalar " + variance + " = Scalar(0);\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        const Scalar centered = " + input_name
                + "[column] - " + mean + ";\n";
            text += "        " + variance + " += centered * centered;\n";
            text += "    }\n";
            text += "    " + variance + " /= "
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + ";\n";
            text += "    const Scalar " + inverse_stddev
                + " = Scalar(1) / sqrtf(" + variance + " + "
                + mh1_conditioning_scalar(layer.eps) + ");\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        " + output_name + "[column] = (" + input_name
                + "[column] - " + mean + ") * " + inverse_stddev
                + " * parameters[" + std::to_string(layer.gamma_offset)
                + " + column] + parameters["
                + std::to_string(layer.beta_offset) + " + column];\n";
            text += "    }\n";
        } else {
            const std::string dimension = std::to_string(layer.dimension);
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        const Scalar value = " + input_name + "[column];\n";
            text += mh1_conditioner_sigmoid_declaration(
                "        ", "value", "sigmoid");
            text += "        " + output_name + "[column] = value * sigmoid;\n";
            text += "    }\n";
        }
        first = false;
    }
    return text;
}

// The reverse chain of one network: the forward recompute (ledger Ruling 15 —
// no cross-stage tape, the network is recomputed from its inputs), then the
// layer adjoints in reverse program order, then the dynamic-input adjoint the
// caller adds into the per-edge radial adjoint. `output_adjoint` names the
// incoming adjoint array, `radial_adjoint` the destination.
std::string mh1_conditioner_reverse_body(
    const Mh1ConditionerNetwork& network, const std::string& output_adjoint,
    const std::string& radial_adjoint,
    const std::string& seed_lines = "")
{
    std::string text = mh1_conditioner_forward_body(network);
    const std::size_t layer_count = network.layers.size();
    const std::string top = std::to_string(layer_count);
    text += seed_lines;
    text += "    Scalar adjoint_" + top + "["
        + std::to_string(network.output_dimension) + "];\n";
    text += "    for (std::int32_t column = 0; column < "
        + std::to_string(network.output_dimension) + "; ++column) {\n";
    text += "        adjoint_" + top + "[column] = " + output_adjoint
        + "[column];\n";
    text += "    }\n";
    for (std::size_t position = layer_count; position > 0; --position) {
        const Mh1ConditionerLayer& layer = network.layers[position - 1];
        const std::string index = std::to_string(layer.program_index);
        const std::string next = std::to_string(layer.program_index + 1);
        const std::string input_name = "activation_" + index;
        const long long input_dimension = layer.program_index == 0
            ? network.dynamic_input_dimension : layer.input_dimension;
        text += "    Scalar adjoint_" + index + "["
            + std::to_string(input_dimension) + "];\n";
        if (layer.type == Mh1ConditionerLayerType::linear) {
            text += "    for (std::int32_t column = 0; column < "
                + std::to_string(input_dimension) + "; ++column) {\n";
            text += "        Scalar value = Scalar(0);\n";
            text += "        for (std::int32_t row = 0; row < "
                + std::to_string(layer.output_dimension) + "; ++row) {\n";
            text += "            value += adjoint_" + next + "[row]"
                    " * parameters["
                + std::to_string(layer.weight_offset) + " + row * "
                + std::to_string(layer.input_dimension) + " + column];\n";
            text += "        }\n";
            text += "        adjoint_" + index + "[column] = value;\n";
            text += "    }\n";
        } else if (layer.type == Mh1ConditionerLayerType::layer_norm) {
            const std::string dimension = std::to_string(layer.dimension);
            const std::string mean = "reverse_mean_" + index;
            const std::string variance = "reverse_variance_" + index;
            const std::string inverse_stddev = "reverse_inverse_stddev_" + index;
            const std::string normalized = "normalized_" + index;
            const std::string scaled = "scaled_adjoint_" + index;
            const std::string sum_scaled = "sum_scaled_" + index;
            const std::string sum_scaled_normalized =
                "sum_scaled_normalized_" + index;
            text += "    Scalar " + mean + " = Scalar(0);\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        " + mean + " += " + input_name + "[column];\n";
            text += "    }\n";
            text += "    " + mean + " /= "
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + ";\n";
            text += "    Scalar " + variance + " = Scalar(0);\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        const Scalar centered = " + input_name
                + "[column] - " + mean + ";\n";
            text += "        " + variance + " += centered * centered;\n";
            text += "    }\n";
            text += "    " + variance + " /= "
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + ";\n";
            text += "    const Scalar " + inverse_stddev
                + " = Scalar(1) / sqrtf(" + variance + " + "
                + mh1_conditioning_scalar(layer.eps) + ");\n";
            text += "    Scalar " + normalized + "[" + dimension + "];\n";
            text += "    Scalar " + scaled + "[" + dimension + "];\n";
            text += "    Scalar " + sum_scaled + " = Scalar(0);\n";
            text += "    Scalar " + sum_scaled_normalized + " = Scalar(0);\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        " + normalized + "[column] = (" + input_name
                + "[column] - " + mean + ") * " + inverse_stddev + ";\n";
            text += "        " + scaled + "[column] = adjoint_" + next
                + "[column] * parameters["
                + std::to_string(layer.gamma_offset) + " + column];\n";
            text += "        " + sum_scaled + " += " + scaled + "[column];\n";
            text += "        " + sum_scaled_normalized + " += " + scaled
                + "[column] * " + normalized + "[column];\n";
            text += "    }\n";
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        adjoint_" + index + "[column] = "
                + inverse_stddev + " * ("
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + " * " + scaled + "[column] - " + sum_scaled + " - "
                + normalized + "[column] * " + sum_scaled_normalized + ") / "
                + mh1_conditioning_scalar(static_cast<double>(layer.dimension))
                + ";\n";
            text += "    }\n";
        } else {
            const std::string dimension = std::to_string(layer.dimension);
            text += "    for (std::int32_t column = 0; column < " + dimension
                + "; ++column) {\n";
            text += "        const Scalar value = " + input_name + "[column];\n";
            text += mh1_conditioner_sigmoid_declaration(
                "        ", "value", "sigmoid");
            text += "        adjoint_" + index + "[column] = adjoint_" + next
                + "[column] * (sigmoid + value * sigmoid"
                  " * (Scalar(1) - sigmoid));\n";
            text += "    }\n";
        }
    }
    text += "    for (std::int32_t column = 0; column < "
        + std::to_string(network.dynamic_input_dimension) + "; ++column) {\n";
    text += "        " + radial_adjoint + "[column] = adjoint_0[column];\n";
    text += "    }\n";
    return text;
}

// The name the emitted terminal copy loop reads: the last activation, or the
// radial block itself for an empty (identity) network -- `mh1_jit_codegen`'s
// `_render_conditioner_forward_evaluation` convention, so an identity
// conditioned prefix copies the radial features through unchanged.
std::string mh1_conditioner_output_name(const Mh1ConditionerNetwork& network)
{
    return network.layers.empty()
        ? std::string("radial")
        : "activation_" + std::to_string(network.layers.size());
}

std::string mh1_conditioner_network_helpers(
    const Mh1ConditioningProgram& program, bool reverse,
    const std::string& qualifier)
{
    const std::string prefix_unused = program.conditioned_prefix.layers.empty()
        ? "    (void)source_first_layer;\n"
          "    (void)target_first_layer;\n"
          "    (void)parameters;\n"
        : "";
    const std::string density_unused = program.density.layers.empty()
        ? "    (void)source_first_layer;\n"
          "    (void)target_first_layer;\n"
          "    (void)parameters;\n"
        : "";

    std::string text;
    if (!reverse) {
        text += qualifier + "void mh1_conditioning_conditioned_prefix_forward(\n"
            "    const Scalar* radial,\n"
            "    const Scalar* source_first_layer,\n"
            "    const Scalar* target_first_layer,\n"
            "    const Scalar* parameters,\n"
            "    Scalar* output)\n"
            "{\n"
            + prefix_unused
            + mh1_conditioner_forward_body(program.conditioned_prefix)
            + "    for (std::int32_t column = 0; column < "
            + std::to_string(program.phi_dimension) + "; ++column) {\n"
              "        output[column] = "
            + mh1_conditioner_output_name(program.conditioned_prefix)
            + "[column];\n"
              "    }\n"
              "}\n\n";
        text += qualifier + "void mh1_conditioning_density_forward(\n"
            "    const Scalar* radial,\n"
            "    const Scalar* source_first_layer,\n"
            "    const Scalar* target_first_layer,\n"
            "    const Scalar* parameters,\n"
            "    Scalar* output)\n"
            "{\n"
            + density_unused
            + mh1_conditioner_forward_body(program.density)
            + "    for (std::int32_t column = 0; column < "
            + std::to_string(program.density.output_dimension) + "; ++column) {\n"
              "        output[column] = "
            + mh1_conditioner_output_name(program.density)
            + "[column];\n"
              "    }\n"
              "}\n";
        return text;
    }

    text += qualifier + "void mh1_conditioning_conditioned_prefix_radial_reverse(\n"
        "    const Scalar* radial,\n"
        "    const Scalar* source_first_layer,\n"
        "    const Scalar* target_first_layer,\n"
        "    const Scalar* parameters,\n"
        "    const Scalar* output_adjoint,\n"
        "    Scalar* radial_adjoint)\n"
        "{\n"
        + prefix_unused
        + mh1_conditioner_reverse_body(
              program.conditioned_prefix, "output_adjoint", "radial_adjoint")
        + "}\n\n";
    // The density seeding is folded in: the network is recomputed once (the
    // reverse body's own forward recompute), the tanh(raw * raw) adjoint is
    // seeded from the node-density adjoint, and the cutoff-scale arm adds its
    // adjoint before scaling — the monolith's conditioning_reverse_density
    // verbatim, minus its duplicate recompute.
    const std::string density_raw =
        mh1_conditioner_output_name(program.density) + "[0]";
    const std::string density_seed_lines =
        "    const Scalar raw = " + density_raw + ";\n"
        "    const Scalar density_base = tanhf(raw * raw);\n"
        "    Scalar density_output_adjoint[1];\n"
        "    density_output_adjoint[0] = node_adjoint * (Scalar(1)"
        " - density_base * density_base) * Scalar(2) * raw;\n"
        "    if (apply_cutoff != 0) {\n"
        "        *edge_cutoff_scale_adjoint += node_adjoint * density_base;\n"
        "        density_output_adjoint[0] *= edge_cutoff_scale;\n"
        "    }\n";
    text += qualifier + "void mh1_conditioning_density_radial_reverse(\n"
        "    const Scalar* radial,\n"
        "    const Scalar* source_first_layer,\n"
        "    const Scalar* target_first_layer,\n"
        "    const Scalar* parameters,\n"
        "    Scalar node_adjoint,\n"
        "    std::int32_t apply_cutoff,\n"
        "    Scalar edge_cutoff_scale,\n"
        "    Scalar* edge_cutoff_scale_adjoint,\n"
        "    Scalar* radial_adjoint)\n"
        "{\n"
        + density_unused
        + mh1_conditioner_reverse_body(
              program.density, "density_output_adjoint", "radial_adjoint",
              density_seed_lines)
        + "}\n";
    return text;
}

// The per-edge conditioner body shared by both directions' entry points: the
// type lookups and the two contribution-table pointers of one edge.
std::string mh1_conditioning_edge_prelude(
    const Mh1ConditioningProgram& program, const std::string& edge)
{
    const std::string radial = "radial + static_cast<std::int64_t>(" + edge
        + ") * " + std::to_string(program.radial_dimension);
    std::string text;
    text += "            const std::int32_t source_type = args->source_types["
        + edge + "];\n";
    text += "            const std::int32_t target = args->target_indices["
        + edge + "];\n";
    text += "            const std::int32_t target_type = args->node_types[target];\n";
    text += "            const Scalar* const edge_radial = " + radial + ";\n";
    for (const auto& entry :
         {std::make_pair("convolution", program.conditioned_prefix),
          std::make_pair("density", program.density)}) {
        const char* role = entry.first;
        const long long contribution =
            entry.second.first_layer_contribution_dimension;
        if (contribution > 0) {
            text += std::string("            const Scalar* const ")
                + role + "_source = "
                + std::string("static_cast<const Scalar*>(args->")
                + role
                + "_source_contributions) + static_cast<std::int64_t>"
                  "(source_type) * "
                + std::to_string(contribution) + ";\n";
            text += std::string("            const Scalar* const ")
                + role + "_target = "
                + std::string("static_cast<const Scalar*>(args->")
                + role
                + "_target_contributions) + static_cast<std::int64_t>"
                  "(target_type) * "
                + std::to_string(contribution) + ";\n";
        } else {
            text += std::string("            const Scalar* const ")
                + role + "_source = nullptr;\n";
            text += std::string("            const Scalar* const ")
                + role + "_target = nullptr;\n";
        }
    }
    return text;
}

} // namespace

// ---------------------------------------------------------------------------
// Source assembly (global scope: the exported entries have C linkage).
// ---------------------------------------------------------------------------

std::string render_mh1_conditioning_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target)
{
    const bool named_reverse = stage.find("_reverse") != std::string::npos;
    const bool named_forward = stage.find("_forward") != std::string::npos;
    if (named_forward == named_reverse)
        reject(
            "MH1 conditioning renderer renders only forward and reverse "
            "stages, got '" + stage + "'");
    if (named_reverse != reverse)
        reject(
            "MH1 conditioning stage '" + stage + "' declares the "
            + (reverse ? "reverse" : "forward") + " direction but its name says '"
            + (named_reverse ? "reverse" : "forward") + "'");
    if (stage.find("c0_") != 0 && stage.find("c1_") != 0
        && stage.find("c2_") != 0)
        reject(
            "MH1 conditioning renderer renders the conditioning slots "
            "c0_forward, c0_reverse, c1_forward, c1_reverse, got '" + stage
            + "'");
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    const bool device = is_device_target(target);
    const Mh1ConditioningProgram program = mh1_conditioning_program(model);
    const std::string qualifier =
        device ? "__device__ __attribute__((always_inline)) inline\n" : "";

    std::ostringstream text;
    text << "// MH1 " << stage
         << " stage body (M3 Task 2). Rendered by the C++ conditioning stage\n"
            "// renderer from the projected MH1 contract; the registry emits\n"
            "// the ABI header, identity symbols, and entry points around this\n"
            "// body. No whole-module generator identity appears here.\n"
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
         << mh1_conditioner_network_helpers(program, reverse, qualifier)
         << "\n} // namespace\n\n";

    const std::string radial_width = std::to_string(program.radial_dimension);
    const std::string phi_width = std::to_string(program.phi_dimension);

    if (!reverse) {
        if (device) {
            text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1ConditioningForwardArgsV1 args_value)\n"
                    "{\n"
                    "    const SymmetrixMh1ConditioningForwardArgsV1* const args =\n"
                    "        &args_value;\n"
                    "    const Scalar* const radial =\n"
                    "        static_cast<const Scalar*>(args->radial);\n"
                    "    const Scalar* const edge_cutoff_scale =\n"
                    "        static_cast<const Scalar*>(args->edge_cutoff_scale);\n"
                    "    const Scalar* const convolution_parameters =\n"
                    "        static_cast<const Scalar*>(args->convolution_parameters);\n"
                    "    const Scalar* const density_parameters =\n"
                    "        static_cast<const Scalar*>(args->density_parameters);\n"
                    "    Scalar* const edge_phi =\n"
                    "        static_cast<Scalar*>(args->edge_phi);\n"
                    "    Scalar* const node_density =\n"
                    "        static_cast<Scalar*>(args->node_density);\n"
                    "    const std::int32_t apply_cutoff =\n"
                    "        (args->flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1)\n"
                    "            != 0u ? 1 : 0;\n"
                    "    const std::int64_t receivers = args->active_receiver_count > 0\n"
                    "        ? args->active_receiver_count : args->num_nodes;\n"
                    "    const std::int64_t stride =\n"
                    "        static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n"
                    "    for (std::int64_t owner =\n"
                    "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
                    "                 + threadIdx.x;\n"
                    "         owner < receivers; owner += stride) {\n"
                    "        const std::int32_t receiver =\n"
                    "            args->active_receiver_count > 0\n"
                    "                ? args->active_receivers[owner]\n"
                    "                : static_cast<std::int32_t>(owner);\n"
                    "        Scalar density_sum = Scalar(0);\n"
                    "        for (std::int32_t edge = args->receiver_offsets[receiver];\n"
                    "             edge < args->receiver_offsets[receiver + 1]; ++edge) {\n"
                 << mh1_conditioning_edge_prelude(program, "edge")
                 << "            mh1_conditioning_conditioned_prefix_forward(\n"
                    "                edge_radial, convolution_source,\n"
                    "                convolution_target, convolution_parameters,\n"
                    "                edge_phi + static_cast<std::int64_t>(edge)\n"
                    "                    * "
                 << phi_width
                 << ");\n"
                    "            Scalar density_output[1];\n"
                    "            mh1_conditioning_density_forward(\n"
                    "                edge_radial, density_source, density_target,\n"
                    "                density_parameters, density_output);\n"
                    "            const Scalar raw = density_output[0];\n"
                    "            const Scalar density_base = tanhf(raw * raw);\n"
                    "            density_sum += density_base * (apply_cutoff != 0\n"
                    "                ? edge_cutoff_scale[edge] : Scalar(1));\n"
                    "        }\n"
                    "        node_density[receiver] += density_sum;\n"
                    "    }\n"
                    "}\n";
        } else {
            text << "extern \"C\" void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1ConditioningForwardArgsV1* args)\n"
                    "{\n"
                    "    const Scalar* const radial =\n"
                    "        static_cast<const Scalar*>(args->radial);\n"
                    "    const Scalar* const edge_cutoff_scale =\n"
                    "        static_cast<const Scalar*>(args->edge_cutoff_scale);\n"
                    "    const Scalar* const convolution_parameters =\n"
                    "        static_cast<const Scalar*>(args->convolution_parameters);\n"
                    "    const Scalar* const density_parameters =\n"
                    "        static_cast<const Scalar*>(args->density_parameters);\n"
                    "    Scalar* const edge_phi =\n"
                    "        static_cast<Scalar*>(args->edge_phi);\n"
                    "    Scalar* const node_density =\n"
                    "        static_cast<Scalar*>(args->node_density);\n"
                    "    const std::int32_t apply_cutoff =\n"
                    "        (args->flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1)\n"
                    "            != 0u ? 1 : 0;\n"
                    "    const std::int64_t receivers = args->active_receiver_count > 0\n"
                    "        ? args->active_receiver_count : args->num_nodes;\n"
                    "    for (std::int64_t owner = 0; owner < receivers; ++owner) {\n"
                    "        const std::int32_t receiver =\n"
                    "            args->active_receiver_count > 0\n"
                    "                ? args->active_receivers[owner]\n"
                    "                : static_cast<std::int32_t>(owner);\n"
                    "        Scalar density_sum = Scalar(0);\n"
                    "        for (std::int32_t edge = args->receiver_offsets[receiver];\n"
                    "             edge < args->receiver_offsets[receiver + 1]; ++edge) {\n"
                 << mh1_conditioning_edge_prelude(program, "edge")
                 << "            mh1_conditioning_conditioned_prefix_forward(\n"
                    "                edge_radial, convolution_source,\n"
                    "                convolution_target, convolution_parameters,\n"
                    "                edge_phi + static_cast<std::int64_t>(edge)\n"
                    "                    * "
                 << phi_width
                 << ");\n"
                    "            Scalar density_output[1];\n"
                    "            mh1_conditioning_density_forward(\n"
                    "                edge_radial, density_source, density_target,\n"
                    "                density_parameters, density_output);\n"
                    "            const Scalar raw = density_output[0];\n"
                    "            const Scalar density_base = tanhf(raw * raw);\n"
                    "            density_sum += density_base * (apply_cutoff != 0\n"
                    "                ? edge_cutoff_scale[edge] : Scalar(1));\n"
                    "        }\n"
                    "        node_density[receiver] += density_sum;\n"
                    "    }\n"
                    "}\n";
        }
    } else {
        const std::string edge_comment =
            "// The reverse is edge-owned and recomputes both networks: no\n"
            "// cross-stage tape (ledger Ruling 15). Both adjoints are\n"
            "// accumulated with `+=` into executor-zero-filled buffers.\n";
        text << edge_comment;
        if (device) {
            text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1ConditioningReverseArgsV1 args_value)\n"
                    "{\n"
                    "    const SymmetrixMh1ConditioningReverseArgsV1* const args =\n"
                    "        &args_value;\n"
                    "    const Scalar* const radial =\n"
                    "        static_cast<const Scalar*>(args->radial);\n"
                    "    const Scalar* const edge_cutoff_scale =\n"
                    "        static_cast<const Scalar*>(args->edge_cutoff_scale);\n"
                    "    const Scalar* const convolution_parameters =\n"
                    "        static_cast<const Scalar*>(args->convolution_parameters);\n"
                    "    const Scalar* const density_parameters =\n"
                    "        static_cast<const Scalar*>(args->density_parameters);\n"
                    "    const Scalar* const edge_phi_adjoint =\n"
                    "        static_cast<const Scalar*>(args->edge_phi_adjoint);\n"
                    "    const Scalar* const node_density_adjoint =\n"
                    "        static_cast<const Scalar*>(args->node_density_adjoint);\n"
                    "    Scalar* const radial_adjoint =\n"
                    "        static_cast<Scalar*>(args->radial_adjoint);\n"
                    "    Scalar* const edge_cutoff_scale_adjoint =\n"
                    "        static_cast<Scalar*>(args->edge_cutoff_scale_adjoint);\n"
                    "    const std::int32_t apply_cutoff =\n"
                    "        (args->flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1)\n"
                    "            != 0u ? 1 : 0;\n"
                    "    const std::int64_t stride =\n"
                    "        static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n"
                    "    for (std::int64_t edge_index =\n"
                    "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
                    "                 + threadIdx.x;\n"
                    "         edge_index < args->num_edges; edge_index += stride) {\n"
                    "        const std::int32_t edge =\n"
                    "            static_cast<std::int32_t>(edge_index);\n"
                 << mh1_conditioning_edge_prelude(program, "edge")
                 << "        Scalar convolution_radial_adjoint["
                 << radial_width
                 << "];\n"
                    "        mh1_conditioning_conditioned_prefix_radial_reverse(\n"
                    "            edge_radial, convolution_source, convolution_target,\n"
                    "            convolution_parameters,\n"
                    "            edge_phi_adjoint + static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << phi_width
                 << ",\n"
                    "            convolution_radial_adjoint);\n"
                    "        for (std::int32_t radial_index = 0; radial_index < "
                 << radial_width
                 << ";\n"
                    "             ++radial_index)\n"
                    "            radial_adjoint[static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << radial_width
                 << " + radial_index] +=\n"
                    "                convolution_radial_adjoint[radial_index];\n"
                    "        Scalar density_radial_adjoint["
                 << radial_width
                 << "];\n"
                    "        mh1_conditioning_density_radial_reverse(\n"
                    "            edge_radial, density_source, density_target,\n"
                    "            density_parameters, node_density_adjoint[target],\n"
                    "            apply_cutoff, edge_cutoff_scale[edge],\n"
                    "            edge_cutoff_scale_adjoint + edge,\n"
                    "            density_radial_adjoint);\n"
                    "        for (std::int32_t radial_index = 0; radial_index < "
                 << radial_width
                 << ";\n"
                    "             ++radial_index)\n"
                    "            radial_adjoint[static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << radial_width
                 << " + radial_index] +=\n"
                    "                density_radial_adjoint[radial_index];\n"
                    "    }\n"
                    "}\n";
        } else {
            text << "extern \"C\" void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1ConditioningReverseArgsV1* args)\n"
                    "{\n"
                    "    const Scalar* const radial =\n"
                    "        static_cast<const Scalar*>(args->radial);\n"
                    "    const Scalar* const edge_cutoff_scale =\n"
                    "        static_cast<const Scalar*>(args->edge_cutoff_scale);\n"
                    "    const Scalar* const convolution_parameters =\n"
                    "        static_cast<const Scalar*>(args->convolution_parameters);\n"
                    "    const Scalar* const density_parameters =\n"
                    "        static_cast<const Scalar*>(args->density_parameters);\n"
                    "    const Scalar* const edge_phi_adjoint =\n"
                    "        static_cast<const Scalar*>(args->edge_phi_adjoint);\n"
                    "    const Scalar* const node_density_adjoint =\n"
                    "        static_cast<const Scalar*>(args->node_density_adjoint);\n"
                    "    Scalar* const radial_adjoint =\n"
                    "        static_cast<Scalar*>(args->radial_adjoint);\n"
                    "    Scalar* const edge_cutoff_scale_adjoint =\n"
                    "        static_cast<Scalar*>(args->edge_cutoff_scale_adjoint);\n"
                    "    const std::int32_t apply_cutoff =\n"
                    "        (args->flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1)\n"
                    "            != 0u ? 1 : 0;\n"
                    "    for (std::int64_t edge_index = 0;\n"
                    "         edge_index < args->num_edges; ++edge_index) {\n"
                    "        const std::int32_t edge =\n"
                    "            static_cast<std::int32_t>(edge_index);\n"
                 << mh1_conditioning_edge_prelude(program, "edge")
                 << "        Scalar convolution_radial_adjoint["
                 << radial_width
                 << "];\n"
                    "        mh1_conditioning_conditioned_prefix_radial_reverse(\n"
                    "            edge_radial, convolution_source, convolution_target,\n"
                    "            convolution_parameters,\n"
                    "            edge_phi_adjoint + static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << phi_width
                 << ",\n"
                    "            convolution_radial_adjoint);\n"
                    "        for (std::int32_t radial_index = 0; radial_index < "
                 << radial_width
                 << ";\n"
                    "             ++radial_index)\n"
                    "            radial_adjoint[static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << radial_width
                 << " + radial_index] +=\n"
                    "                convolution_radial_adjoint[radial_index];\n"
                    "        Scalar density_radial_adjoint["
                 << radial_width
                 << "];\n"
                    "        mh1_conditioning_density_radial_reverse(\n"
                    "            edge_radial, density_source, density_target,\n"
                    "            density_parameters, node_density_adjoint[target],\n"
                    "            apply_cutoff, edge_cutoff_scale[edge],\n"
                    "            edge_cutoff_scale_adjoint + edge,\n"
                    "            density_radial_adjoint);\n"
                    "        for (std::int32_t radial_index = 0; radial_index < "
                 << radial_width
                 << ";\n"
                    "             ++radial_index)\n"
                    "            radial_adjoint[static_cast<std::int64_t>(edge)\n"
                    "                * "
                 << radial_width
                 << " + radial_index] +=\n"
                    "                density_radial_adjoint[radial_index];\n"
                    "    }\n"
                    "}\n";
        }
    }

    return text.str();
}

} // namespace symmetrix::render
