// MH1 message (`m`) stage renderer bodies (M2 Task 5): m0_forward,
// m1_forward, m0_reverse, and m1_reverse.
//
// These are the C++ emitters for the per-layer UVU tensor-product message
// contraction the MH1 monolith executes as
// `interaction.convolution.evaluate(state.edge_up, edge_harmonics,
// state.weights, state.edge_messages)` plus the receiver gather
// (mace_nonlinear_kokkos_impl.tpp:5035-5045), and its reverse
// (`interaction.convolution.reverse(...)`, :6679-6684). The stage specializes
// to one interaction's projected instruction table (paths, weight offsets,
// sparse-Wigner terms, ir_mul block offsets) exactly like the radial family
// specializes to its spline projection; the whole-module spline_r/graphwide
// programs keep their own emitters untouched.
//
// The stage takes the B-conditioned per-edge weights as an input tensor (the
// `c` stage's output in the full sequence), which is what the monolith's
// contraction consumes: `width(0) = 4*CN` ir_mul blocks, un-normalized
// messages, one `path_weight * weight[edge, weight_offset + channel]` scale
// per instruction (spec :317-341).
//
// Faithfulness rules (mirroring the radial family):
//   - every coefficient literal is COMPUTED text from the projected contract
//     (never transcribed), formatted round-trip-precise;
//   - the emitted statement order matches the monolith's fast-path contraction
//     (`scale = path_weight * weight`; per output component the sparse-term
//     sum, then `value += scale * result * mask`), so the float32 accumulation
//     sequence per (node, channel) is the monolith's;
//   - the forward is receiver-owned: one owner per (node, channel) writes its
//     whole output block, no atomics;
//   - the reverse owns every output element of its three adjoints exactly
//     once — source-owned for the input adjoint (accumulated over the source
//     schedule into a per-owner local block, then `+=` into the
//     executor-zero-filled buffer), edge-owned for the weight and harmonics
//     adjoints — so it carries no reduction order either. The per-element
//     accumulation order is the forward's.
//
// Host-side code only: no Kokkos headers. The device source compiles under
// NVRTC; the host source compiles as a plain C++ shared library. The exported
// stage entry points sit at global scope with C linkage; every helper lives in
// the anonymous namespace.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_mh1_m.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::render {
namespace {

// ---------------------------------------------------------------------------
// Contract extraction: the instruction table of one UVU interaction
// (execution_mh1_contract's projected paths, the same payload the monolith's
// contraction instruction plan is built from).
// ---------------------------------------------------------------------------

struct Mh1MessageTerm {
    int a;
    int b;
    int c;
    double coefficient;
};

struct Mh1MessagePath {
    int index;
    int weight_offset;
    int source_offset;
    double path_weight;
    int output_offset;
    // Components of the path's output block, ascending: the sparse-Wigner
    // terms of one path cover a contiguous instruction, and the forward
    // accumulator per component is the monolith's `component` loop.
    std::vector<int> components;
    std::map<int, std::vector<Mh1MessageTerm>> terms_by_component;
};

struct Mh1MessageProgram {
    long long channels = 0;
    long long input_1_dimension = 0;
    long long input_2_dimension = 0;
    long long output_dimension = 0;
    long long weight_size = 0;
    std::vector<Mh1MessagePath> paths;
    // (output offset, component) in first-appearance order, exactly the
    // monolith's `_output_variables` accumulator table.
    std::vector<std::pair<int, int>> output_variables;
};

const nlohmann::json& mh1_message_member(
    const nlohmann::json& parent, const char* key)
{
    const auto entry = parent.find(key);
    if (entry == parent.end())
        reject(std::string("MH1 message contract is missing '") + key + "'");
    return *entry;
}

long long mh1_message_int(const nlohmann::json& parent, const char* key)
{
    const nlohmann::json& value = mh1_message_member(parent, key);
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            std::string("MH1 message contract field '") + key
            + "' must be an integer");
    return value.get<long long>();
}

double mh1_message_number(const nlohmann::json& parent, const char* key)
{
    const nlohmann::json& value = mh1_message_member(parent, key);
    if (!value.is_number())
        reject(
            std::string("MH1 message contract field '") + key
            + "' must be numeric");
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 message contract field '") + key
            + "' must be finite");
    return number;
}

// Scalar({value!r}) in the emitted text — round-trip-precise.
std::string mh1_message_scalar(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string("Scalar(") + buffer + ")";
}

Mh1MessageProgram mh1_message_program(const nlohmann::json& model)
{
    const auto interaction_entry = model.find("interaction");
    if (interaction_entry == model.end() || !interaction_entry->is_object())
        reject(
            "MH1 message render requires a projected contract payload with an "
            "'interaction' descriptor");
    const nlohmann::json& interaction = *interaction_entry;
    const nlohmann::json& dimensions = mh1_message_member(interaction, "dimensions");
    Mh1MessageProgram program;
    program.channels = mh1_message_int(dimensions, "channels");
    program.input_1_dimension = mh1_message_int(dimensions, "input_1");
    program.input_2_dimension = mh1_message_int(dimensions, "input_2");
    program.output_dimension = mh1_message_int(dimensions, "output");
    program.weight_size = mh1_message_int(dimensions, "weight");
    if (program.channels <= 0)
        reject(
            "MH1 message contract channels must be positive, got "
            + std::to_string(program.channels));
    if (program.input_1_dimension <= 0 || program.input_2_dimension <= 0
        || program.output_dimension <= 0 || program.weight_size <= 0)
        reject(
            "MH1 message contract extents must be positive: input_1 "
            + std::to_string(program.input_1_dimension) + ", input_2 "
            + std::to_string(program.input_2_dimension) + ", output "
            + std::to_string(program.output_dimension) + ", weight "
            + std::to_string(program.weight_size));

    const nlohmann::json& paths_value = mh1_message_member(interaction, "paths");
    if (!paths_value.is_array() || paths_value.empty())
        reject("MH1 message contract must define tensor-product paths");

    std::map<std::pair<int, int>, std::size_t> variable_slots;
    for (std::size_t path_index = 0; path_index < paths_value.size();
         ++path_index) {
        const nlohmann::json& path = paths_value[path_index];
        if (!path.is_object())
            reject(
                "MH1 message contract path " + std::to_string(path_index)
                + " is not an object");
        const nlohmann::json& source = mh1_message_member(path, "input_1");
        const nlohmann::json& edge = mh1_message_member(path, "input_2");
        const nlohmann::json& output_block = mh1_message_member(path, "output");
        const long long source_multiplicity =
            mh1_message_int(source, "multiplicity");
        const long long output_multiplicity =
            mh1_message_int(output_block, "multiplicity");
        if (source_multiplicity != program.channels
            || output_multiplicity != program.channels)
            reject(
                "MH1 message render requires tied UVU channels: path "
                + std::to_string(path_index) + " source multiplicity "
                + std::to_string(source_multiplicity) + ", output multiplicity "
                + std::to_string(output_multiplicity) + ", channels "
                + std::to_string(program.channels));
        const long long source_offset = mh1_message_int(source, "offset");
        const long long edge_offset = mh1_message_int(edge, "offset");
        const long long output_offset = mh1_message_int(output_block, "offset");
        const long long source_components = mh1_message_int(source, "components");
        const long long output_components =
            mh1_message_int(output_block, "components");
        if (source_components <= 0 || output_components <= 0)
            reject(
                "MH1 message contract path " + std::to_string(path_index)
                + " declares no components: source "
                + std::to_string(source_components) + ", output "
                + std::to_string(output_components));
        if (source_offset < 0 || output_offset < 0 || edge_offset < 0
            || edge_offset + program.input_2_dimension < 0)
            reject(
                "MH1 message contract path " + std::to_string(path_index)
                + " declares negative block offsets");
        Mh1MessagePath message_path;
        message_path.index = mh1_message_int(path, "index");
        message_path.weight_offset =
            static_cast<int>(mh1_message_int(path, "weight_offset"));
        message_path.path_weight = mh1_message_number(path, "path_weight");
        message_path.source_offset = static_cast<int>(source_offset);
        message_path.output_offset = static_cast<int>(output_offset);
        if (message_path.weight_offset < 0
            || message_path.weight_offset + program.channels > program.weight_size)
            reject(
                "MH1 message contract path " + std::to_string(path_index)
                + " weight block [" + std::to_string(message_path.weight_offset)
                + ", " + std::to_string(
                    message_path.weight_offset + program.channels)
                + ") runs outside weight extent "
                + std::to_string(program.weight_size));
        const nlohmann::json& wigner = mh1_message_member(path, "sparse_wigner");
        const nlohmann::json& terms = mh1_message_member(wigner, "terms");
        if (!terms.is_array() || terms.empty())
            reject(
                "MH1 message contract path " + std::to_string(path_index)
                + " must carry sparse Wigner terms");
        std::map<int, bool> components;
        for (std::size_t term_index = 0; term_index < terms.size();
             ++term_index) {
            const nlohmann::json& term = terms[term_index];
            if (!term.is_object())
                reject(
                    "MH1 message contract path " + std::to_string(path_index)
                    + " term " + std::to_string(term_index)
                    + " is not an object");
            const long long a = mh1_message_int(term, "a");
            const long long b = mh1_message_int(term, "b");
            const long long c = mh1_message_int(term, "c");
            const double coefficient = mh1_message_number(term, "coefficient");
            if (a < 0 || a >= source_components)
                reject(
                    "MH1 message contract path " + std::to_string(path_index)
                    + " term " + std::to_string(term_index)
                    + " addresses source component " + std::to_string(a)
                    + " of " + std::to_string(source_components));
            if (c < 0 || c >= output_components)
                reject(
                    "MH1 message contract path " + std::to_string(path_index)
                    + " term " + std::to_string(term_index)
                    + " addresses output component " + std::to_string(c)
                    + " of " + std::to_string(output_components));
            if (edge_offset + b >= program.input_2_dimension)
                reject(
                    "MH1 message contract path " + std::to_string(path_index)
                    + " term " + std::to_string(term_index)
                    + " addresses harmonic " + std::to_string(edge_offset + b)
                    + " of " + std::to_string(program.input_2_dimension));
            components[static_cast<int>(c)] = true;
            message_path.terms_by_component[static_cast<int>(c)].push_back(
                {static_cast<int>(a), static_cast<int>(edge_offset + b),
                 static_cast<int>(c), coefficient});
            const auto key = std::make_pair(
                static_cast<int>(output_offset), static_cast<int>(c));
            if (variable_slots.find(key) == variable_slots.end()) {
                variable_slots.emplace(key, program.output_variables.size());
                program.output_variables.push_back(key);
            }
        }
        for (const auto& component : components)
            message_path.components.push_back(component.first);
        program.paths.push_back(std::move(message_path));
    }
    return program;
}

// Index texts of the emitted code (all extents are literals). Every emitted
// body reaches the launch struct through a pointer named `args`: the entries
// that receive it by value (device kernels) alias it first, so one body
// emitter serves both targets.
std::string mh1_message_input_index(
    const Mh1MessageProgram& program, const Mh1MessagePath& path,
    const Mh1MessageTerm& term, const std::string& source,
    const std::string& channel)
{
    return "static_cast<const Scalar*>(args->input_1)["
           + source + " * " + std::to_string(program.input_1_dimension)
           + " + " + std::to_string(path.source_offset) + " + "
           + std::to_string(term.a) + " * "
           + std::to_string(program.channels) + " + " + channel + "]";
}

std::string mh1_message_harmonic_index(
    const Mh1MessageProgram& program, const std::string& edge,
    const Mh1MessageTerm& term)
{
    return "static_cast<const Scalar*>(args->input_2)["
           + edge + " * " + std::to_string(program.input_2_dimension)
           + " + " + std::to_string(term.b) + "]";
}

std::string mh1_message_output_index(
    const Mh1MessageProgram& program, int output_offset, int component,
    const std::string& channel)
{
    return "(" + std::to_string(output_offset) + " + "
           + std::to_string(component) + " * "
           + std::to_string(program.channels) + " + " + channel + ")";
}

std::string mh1_message_weight_index(
    const Mh1MessageProgram& program, const std::string& edge,
    const Mh1MessagePath& path, const std::string& channel)
{
    return "static_cast<const Scalar*>(args->weights)[" + edge + " * "
           + std::to_string(program.weight_size) + " + "
           + std::to_string(path.weight_offset) + " + " + channel + "]";
}

// ---------------------------------------------------------------------------
// Forward owner (receiver x channel): per path the monolith's fast-path
// contraction — scale = path_weight * weight, the sparse-term sum per output
// component, then `value += scale * result * mask`.
// ---------------------------------------------------------------------------

std::string mh1_message_forward_owner_source(
    const Mh1MessageProgram& program, const std::string& qualifier)
{
    std::string declarations;
    for (std::size_t index = 0; index < program.output_variables.size(); ++index)
        declarations +=
            "    Scalar value_" + std::to_string(index) + " = Scalar(0);\n";

    std::string blocks;
    for (const Mh1MessagePath& path : program.paths) {
        for (int component : path.components) {
            const auto terms = path.terms_by_component.find(component);
            if (terms == path.terms_by_component.end())
                continue;
            const std::string result =
                "result_" + std::to_string(path.index) + "_"
                + std::to_string(component);
            std::string statements =
                "        Scalar " + result + " = Scalar(0);\n";
            for (const Mh1MessageTerm& term : terms->second)
                statements += "        " + result + " += "
                    + mh1_message_scalar(term.coefficient) + " * "
                    + mh1_message_input_index(
                          program, path, term, "source", "channel")
                    + " * " + mh1_message_harmonic_index(program, "edge", term)
                    + ";\n";
            const std::size_t variable = [&] {
                const auto key = std::make_pair(path.output_offset, component);
                for (std::size_t index = 0;
                     index < program.output_variables.size(); ++index)
                    if (program.output_variables[index] == key)
                        return index;
                return program.output_variables.size();
            }();
            if (variable >= program.output_variables.size())
                reject("MH1 message contract lost its accumulator table");
            statements += "        value_" + std::to_string(variable)
                + " += scale_" + std::to_string(path.index) + " * " + result
                + " * static_cast<const Scalar*>(args->output_mask)["
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + "];\n";
            blocks += "        {\n"
                "        const Scalar scale_" + std::to_string(path.index)
                + " = " + mh1_message_scalar(path.path_weight) + " * "
                + mh1_message_weight_index(program, "edge", path, "channel")
                + ";\n" + statements + "        }\n";
        }
    }

    std::string stores;
    for (std::size_t index = 0; index < program.output_variables.size(); ++index) {
        const auto [offset, component] = program.output_variables[index];
        // `output` is the owner's row (the entry points hand it
        // `base + receiver * output_dimension`), exactly like the radial
        // forward owner's row pointer.
        stores += "    output["
            + mh1_message_output_index(program, offset, component, "channel")
            + "] = value_" + std::to_string(index) + ";\n";
    }

    std::ostringstream text;
    text << qualifier << "void mh1_message_forward_owner(\n"
         << "    const SymmetrixMh1MessageForwardArgsV1* args,\n"
         << "    std::int32_t receiver,\n"
         << "    std::int32_t channel,\n"
         << "    Scalar* output)\n"
         << "{\n"
         << declarations
         << "    const std::int32_t edge_begin = args->first_neigh[receiver];\n"
            "    const std::int32_t edge_end =\n"
            "        edge_begin + args->num_neigh[receiver];\n"
            "    for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n"
            "        const std::int32_t source = args->neigh_indices[edge];\n"
         << blocks << "    }\n"
         << stores
         << "}\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Reverse bodies. Every output element of the three adjoints is owned exactly
// once: the input adjoint per (source schedule owner, input slot), the weight
// adjoint per (edge, weight slot), the harmonics adjoint per (edge, harmonic).
// Each body references the names its callers declare: args, the four input
// pointers, the three adjoint pointers, and (host) `source_values`.
// ---------------------------------------------------------------------------

// The emitted per-(edge, channel) contribution to the input adjoint: the
// forward's term sum weighted by the output adjoint and mask. `match` is the
// device predicate that keeps only the slot this thread owns (`index`), and is
// empty on the host, whose block is indexed directly. The target is the
// shared source row: the host adds ordinarily (serial in receiver order), the
// device accumulates per (edge, slot) and atomicAdds once.
std::string mh1_message_up_adjoint_edge_body(
    const Mh1MessageProgram& program, bool device)
{
    std::string text;
    text += "            for (std::int32_t channel = 0; channel < "
        + std::to_string(program.channels) + ";\n"
          "                 ++channel) {\n";
    for (const Mh1MessagePath& path : program.paths) {
        const std::string path_index = std::to_string(path.index);
        text += "                {\n"
                "                const Scalar scale_" + path_index + " = "
            + mh1_message_scalar(path.path_weight) + " * "
            + mh1_message_weight_index(program, "edge", path, "channel")
            + ";\n";
        for (int component : path.components) {
            const auto terms = path.terms_by_component.find(component);
            if (terms == path.terms_by_component.end())
                continue;
            text += "                {\n"
                    "                const Scalar message_adjoint_"
                + path_index + "_" + std::to_string(component) + " =\n"
                    "                    static_cast<const Scalar*>(args->output_adjoint)[\n"
                    "                        (receiver * "
                + std::to_string(program.output_dimension) + " + "
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + ")]\n"
                    "                    * static_cast<const Scalar*>(args->output_mask)["
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + "];\n";
            for (const Mh1MessageTerm& term : terms->second) {
                const std::string slot = std::to_string(path.source_offset)
                    + " + " + std::to_string(term.a) + " * "
                    + std::to_string(program.channels) + " + channel";
                if (device) {
                    text += "                if (index == " + slot + ")\n"
                            "                    accumulated += scale_"
                        + path_index + " * "
                        + mh1_message_scalar(term.coefficient)
                        + " * message_adjoint_" + path_index + "_"
                        + std::to_string(component) + "\n"
                        "                        * "
                        + mh1_message_harmonic_index(program, "edge", term)
                        + ";\n";
                } else {
                    text += "                source_adjoint[\n"
                            "                    static_cast<std::size_t>(source) * "
                        + std::to_string(program.input_1_dimension) + " + "
                        + slot + "] +=\n"
                            "                    scale_" + path_index + " * "
                        + mh1_message_scalar(term.coefficient)
                        + " * message_adjoint_" + path_index + "_"
                        + std::to_string(component) + "\n"
                        "                    * "
                        + mh1_message_harmonic_index(program, "edge", term)
                        + ";\n";
                }
            }
            text += "                }\n";
        }
        text += "                }\n";
    }
    text += "            }\n";
    return text;
}

// Weight adjoint: d/d(weight) of the forward's `scale * result * mask`.
std::string mh1_message_weight_adjoint_body(const Mh1MessageProgram& program)
{
    std::string text;
    for (const Mh1MessagePath& path : program.paths) {
        const std::string path_index = std::to_string(path.index);
        text += "        if (weight_index >= " + std::to_string(path.weight_offset)
            + " && weight_index < "
            + std::to_string(path.weight_offset + program.channels) + ") {\n"
              "            const std::int32_t channel =\n"
              "                weight_index - "
            + std::to_string(path.weight_offset) + ";\n";
        for (int component : path.components) {
            const auto terms = path.terms_by_component.find(component);
            if (terms == path.terms_by_component.end())
                continue;
            const std::string result = "inner_" + path_index + "_"
                + std::to_string(component);
            text += "            {\n"
                    "            Scalar " + result + " = Scalar(0);\n";
            for (const Mh1MessageTerm& term : terms->second)
                text += "            " + result + " += "
                    + mh1_message_scalar(term.coefficient) + " * "
                    + mh1_message_input_index(
                          program, path, term, "source", "channel")
                    + " * " + mh1_message_harmonic_index(program, "edge", term)
                    + ";\n";
            text += "            result +=\n"
                    "                " + mh1_message_scalar(path.path_weight)
                + " * " + result + "\n"
                    "                * static_cast<const Scalar*>(args->output_adjoint)[\n"
                    "                    (receiver * "
                + std::to_string(program.output_dimension) + " + "
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + ")]\n"
                    "                * static_cast<const Scalar*>(args->output_mask)["
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + "];\n"
                    "            }\n";
        }
        text += "        }\n";
    }
    return text;
}

// Harmonics adjoint: d/d(input_2[edge, b]); `harmonic` is the owned slot.
std::string mh1_message_harmonics_adjoint_body(const Mh1MessageProgram& program)
{
    std::string text;
    for (const Mh1MessagePath& path : program.paths) {
        const std::string path_index = std::to_string(path.index);
        text += "        {\n"
                "        const Scalar scale_" + path_index + "\n"
                "            = ";
        text += mh1_message_scalar(path.path_weight) + " * "
            + mh1_message_weight_index(program, "edge", path, "channel") + ";\n";
        for (int component : path.components) {
            const auto terms = path.terms_by_component.find(component);
            if (terms == path.terms_by_component.end())
                continue;
            text += "        {\n"
                    "        const Scalar message_adjoint_"
                + path_index + "_" + std::to_string(component) + " =\n"
                    "            static_cast<const Scalar*>(args->output_adjoint)[\n"
                    "                (receiver * "
                + std::to_string(program.output_dimension) + " + "
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + ")]\n"
                    "            * static_cast<const Scalar*>(args->output_mask)["
                + mh1_message_output_index(
                      program, path.output_offset, component, "channel")
                + "];\n";
            for (const Mh1MessageTerm& term : terms->second) {
                text += "        if (harmonic == " + std::to_string(term.b)
                    + ")\n"
                      "            result += scale_" + path_index + " * "
                    + mh1_message_scalar(term.coefficient) + "\n"
                      "                * "
                    + mh1_message_input_index(
                          program, path, term, "source", "channel") + "\n"
                      "                * message_adjoint_" + path_index + "_"
                    + std::to_string(component) + ";\n";
            }
            text += "        }\n";
        }
        text += "        }\n";
    }
    return text;
}

// Sum of the two per-edge adjoints' `channel` loop bounds is the multiplicity;
// every reverse body walks channels inside its owned element, so no reduction
// is needed and the accumulation order is per-element stable.

// ---------------------------------------------------------------------------
// Source assembly (global scope: the exported entries have C linkage).
// ---------------------------------------------------------------------------

} // namespace

std::string render_mh1_message_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target)
{
    const bool named_reverse = stage.find("_reverse") != std::string::npos;
    const bool named_forward = stage.find("_forward") != std::string::npos;
    if (named_reverse == named_forward)
        reject(
            "MH1 message renderer renders only forward and reverse stages, got '"
            + stage + "'");
    if (named_reverse != reverse)
        reject(
            "MH1 message stage '" + stage + "' declares the "
            + (reverse ? "reverse" : "forward") + " direction but its name says '"
            + (named_reverse ? "reverse" : "forward") + "'");
    if (stage.find("m0_") != 0 && stage.find("m1_") != 0
        && stage.find("m2_") != 0)
        reject(
            "MH1 message renderer renders the message slots m0_forward, "
            "m0_reverse, m1_forward, m1_reverse, got '" + stage + "'");
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    const bool device = is_device_target(target);
    const Mh1MessageProgram program = mh1_message_program(model);
    const std::string qualifier =
        device ? "__device__ __attribute__((always_inline)) inline\n" : "";

    std::ostringstream text;
    text << "// MH1 " << stage
         << " stage body (M2 Task 5). Rendered by the C++ message stage\n"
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
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#endif\n"
            "\n"
            "namespace {\n"
            "\n"
            "using Scalar = float;\n"
            "\n";

    if (!reverse) {
        text << mh1_message_forward_owner_source(program, qualifier) << "\n";
    }

    text << "} // namespace\n\n";

    if (!reverse) {
        if (device) {
            text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1MessageForwardArgsV1 args)\n"
                    "{\n"
                    "    Scalar* output = static_cast<Scalar*>(args.output);\n"
                    "    const std::int64_t owners = args.num_nodes * "
                 << program.channels
                 << ";\n"
                    "    const std::int64_t stride =\n"
                    "        static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n"
                    "    for (std::int64_t owner =\n"
                    "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
                    "                 + threadIdx.x;\n"
                    "         owner < owners; owner += stride) {\n"
                    "        const std::int32_t receiver =\n"
                    "            static_cast<std::int32_t>(owner / "
                 << program.channels
                 << ");\n"
                    "        const std::int32_t channel =\n"
                    "            static_cast<std::int32_t>(owner % "
                 << program.channels
                 << ");\n"
                    "        mh1_message_forward_owner(&args, receiver, channel,\n"
                    "            output + static_cast<std::size_t>(receiver)\n"
                    "                * "
                 << program.output_dimension
                 << ");\n"
                    "    }\n"
                    "}\n";
        } else {
            text << "extern \"C\" void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1MessageForwardArgsV1* args)\n"
                    "{\n"
                    "    Scalar* output = static_cast<Scalar*>(args->output);\n"
                    "    for (std::int32_t receiver = 0;\n"
                    "         receiver < static_cast<std::int32_t>(args->num_nodes);\n"
                    "         ++receiver)\n"
                    "        for (std::int32_t channel = 0; channel < "
                 << program.channels
                 << ";\n"
                    "             ++channel)\n"
                    "            mh1_message_forward_owner(\n"
                    "                args, receiver, channel,\n"
                    "                output + static_cast<std::size_t>(receiver)\n"
                    "                    * "
                 << program.output_dimension
                 << ");\n"
                    "}\n";
        }
    } else {
        const auto source_slots = std::to_string(program.input_1_dimension);
        const auto weight_slots = std::to_string(program.weight_size);
        const auto harmonic_slots = std::to_string(program.input_2_dimension);
        if (device) {
            text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1MessageReverseArgsV1 args_value)\n"
                    "{\n"
                    "    const SymmetrixMh1MessageReverseArgsV1* const args =\n"
                    "        &args_value;\n"
                    "    Scalar* const source_adjoint =\n"
                    "        static_cast<Scalar*>(args->source_adjoint);\n"
                    "    Scalar* const weight_adjoint =\n"
                    "        static_cast<Scalar*>(args->weight_adjoint);\n"
                    "    Scalar* const harmonics_adjoint =\n"
                    "        static_cast<Scalar*>(args->harmonics_adjoint);\n"
                    "    for (std::int64_t receiver_index = blockIdx.x;\n"
                    "         receiver_index < args->num_nodes;\n"
                    "         receiver_index += gridDim.x) {\n"
                    "        const std::int32_t receiver =\n"
                    "            static_cast<std::int32_t>(receiver_index);\n"
                    "        const std::int32_t edge_begin = args->receiver_offsets[receiver];\n"
                    "        const std::int32_t edge_end = args->receiver_offsets[receiver + 1];\n"
                    "        const std::int64_t edge_count = edge_end - edge_begin;\n"
                    // Zero-adjoint guard: every contribution to the three
                    // adjoints below carries the receiver's output-adjoint
                    // entry as a multiplicative factor, so an all-zero block
                    // contributes exactly +-0 into zero-filled outputs. The
                    // scan is block-cooperative with a uniform trip bound and
                    // the count barrier makes the skip decision block-uniform
                    // (the receiver loop is a grid-stride over a uniform
                    // num_nodes), so no thread can be left at a barrier.
                    "        bool saw_nonzero_adjoint = false;\n"
                    "        for (std::int32_t slot =\n"
                    "                 static_cast<std::int32_t>(threadIdx.x);\n"
                    "             slot < "
                 << program.output_dimension
                 << ";\n"
                    "             slot += static_cast<std::int32_t>(blockDim.x)) {\n"
                    "            if (saw_nonzero_adjoint) {\n"
                    "                break;\n"
                    "            }\n"
                    "            saw_nonzero_adjoint =\n"
                    "                static_cast<const Scalar*>(args->output_adjoint)\n"
                    "                    [receiver * "
                 << program.output_dimension
                 << " + slot] != Scalar(0);\n"
                    "        }\n"
                    "        if (__syncthreads_count(saw_nonzero_adjoint) == 0) {\n"
                    "            continue;\n"
                    "        }\n"
                    "        for (std::int64_t owner =\n"
                    "                 static_cast<std::int64_t>(threadIdx.x);\n"
                    "             owner < edge_count * "
                 << source_slots
                 << ";\n"
                    "             owner += static_cast<std::int64_t>(blockDim.x)) {\n"
                    "            const std::int32_t edge = edge_begin\n"
                    "                + static_cast<std::int32_t>(owner / "
                 << source_slots
                 << ");\n"
                    "            const std::int32_t index =\n"
                    "                static_cast<std::int32_t>(owner % "
                 << source_slots
                 << ");\n"
                    "            const std::int32_t source = args->neigh_indices[edge];\n"
                    "            Scalar accumulated = Scalar(0);\n"
                 << mh1_message_up_adjoint_edge_body(program, true)
                 << "            atomicAdd(source_adjoint\n"
                    "                + static_cast<std::size_t>(source) * "
                 << source_slots
                 << " + index, accumulated);\n"
                    "        }\n"
                    "        for (std::int64_t owner =\n"
                    "                 static_cast<std::int64_t>(threadIdx.x);\n"
                    "             owner < edge_count * "
                 << weight_slots
                 << ";\n"
                    "             owner += static_cast<std::int64_t>(blockDim.x)) {\n"
                    "            const std::int32_t edge = edge_begin\n"
                    "                + static_cast<std::int32_t>(owner / "
                 << weight_slots
                 << ");\n"
                    "            const std::int32_t weight_index =\n"
                    "                static_cast<std::int32_t>(owner % "
                 << weight_slots
                 << ");\n"
                    "            const std::int32_t source = args->neigh_indices[edge];\n"
                    "            Scalar result = Scalar(0);\n"
                 << mh1_message_weight_adjoint_body(program)
                 << "            weight_adjoint[static_cast<std::size_t>(edge)\n"
                    "                * "
                 << weight_slots
                 << " + weight_index] += result;\n"
                    "        }\n"
                    "        for (std::int64_t owner =\n"
                    "                 static_cast<std::int64_t>(threadIdx.x);\n"
                    "             owner < edge_count * "
                 << harmonic_slots
                 << ";\n"
                    "             owner += static_cast<std::int64_t>(blockDim.x)) {\n"
                    "            const std::int32_t edge = edge_begin\n"
                    "                + static_cast<std::int32_t>(owner / "
                 << harmonic_slots
                 << ");\n"
                    "            const std::int32_t harmonic =\n"
                    "                static_cast<std::int32_t>(owner % "
                 << harmonic_slots
                 << ");\n"
                    "            const std::int32_t source = args->neigh_indices[edge];\n"
                    "            Scalar result = Scalar(0);\n"
                    "            for (std::int32_t channel = 0; channel < "
                 << program.channels
                 << ";\n"
                    "                 ++channel) {\n"
                 << mh1_message_harmonics_adjoint_body(program)
                 << "            }\n"
                    "            harmonics_adjoint[static_cast<std::size_t>(edge)\n"
                    "                * "
                 << harmonic_slots
                 << " + harmonic] += result;\n"
                    "        }\n"
                    "    }\n"
                    "}\n";
        } else {
            text << "extern \"C\" void symmetrix_mh1_" << stage
                 << "(\n"
                    "    const SymmetrixMh1MessageReverseArgsV1* args)\n"
                    "{\n"
                    "    Scalar* const source_adjoint =\n"
                    "        static_cast<Scalar*>(args->source_adjoint);\n"
                    "    Scalar* const weight_adjoint =\n"
                    "        static_cast<Scalar*>(args->weight_adjoint);\n"
                    "    Scalar* const harmonics_adjoint =\n"
                    "        static_cast<Scalar*>(args->harmonics_adjoint);\n"
                    "    for (std::int32_t receiver = 0;\n"
                    "         receiver < static_cast<std::int32_t>(args->num_nodes);\n"
                    "         ++receiver) {\n"
                    "        const std::int32_t edge_begin = args->receiver_offsets[receiver];\n"
                    "        const std::int32_t edge_end = args->receiver_offsets[receiver + 1];\n"
                    "        bool saw_nonzero_adjoint = false;\n"
                    "        for (std::int32_t slot = 0; slot < "
                 << program.output_dimension
                 << ";\n"
                    "             ++slot) {\n"
                    "            if (static_cast<const Scalar*>(\n"
                    "                    args->output_adjoint)\n"
                    "                    [receiver * "
                 << program.output_dimension
                 << " + slot] != Scalar(0)) {\n"
                    "                saw_nonzero_adjoint = true;\n"
                    "                break;\n"
                    "            }\n"
                    "        }\n"
                    // Same zero-adjoint guard as the device entry: a
                    // receiver whose output-adjoint block is exactly zero
                    // contributes exactly zero to all three adjoints, so the
                    // serial arm skips its edge/weight/harmonic loops.
                    "        if (!saw_nonzero_adjoint) {\n"
                    "            continue;\n"
                    "        }\n"
                    "        for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n"
                    "            const std::int32_t source = args->neigh_indices[edge];\n"
                 << mh1_message_up_adjoint_edge_body(program, false)
                 << "            for (std::int32_t weight_index = 0;\n"
                    "                 weight_index < "
                 << weight_slots
                 << "; ++weight_index) {\n"
                    "                Scalar result = Scalar(0);\n"
                 << mh1_message_weight_adjoint_body(program)
                 << "                weight_adjoint[static_cast<std::size_t>(edge)\n"
                    "                    * "
                 << weight_slots
                 << " + weight_index] += result;\n"
                    "            }\n"
                    "            for (std::int32_t harmonic = 0;\n"
                    "                 harmonic < "
                 << harmonic_slots
                 << "; ++harmonic) {\n"
                    "                Scalar result = Scalar(0);\n"
                    "                for (std::int32_t channel = 0; channel < "
                 << program.channels
                 << ";\n"
                    "                     ++channel) {\n"
                 << mh1_message_harmonics_adjoint_body(program)
                 << "                }\n"
                    "                harmonics_adjoint[static_cast<std::size_t>(edge)\n"
                    "                    * "
                 << harmonic_slots
                 << " + harmonic] += result;\n"
                    "            }\n"
                    "        }\n"
                    "    }\n"
                    "}\n";
        }
    }

    return text.str();
}

} // namespace symmetrix::render
