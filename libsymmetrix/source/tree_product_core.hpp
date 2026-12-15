#pragma once
// Shared, backend-agnostic product-tree core for the upstream symmetric
// contraction: the payload plan, the weight layout, the literal packaging, and
// the `tree_eval` statement sequence, with the family's slab addressing supplied
// by the caller.
//
// Host-side statement generation only: no Kokkos headers, no device arithmetic.
// The emitted body is backend-agnostic: the register `values` array has a
// compile-time extent, the basis weights are runtime reads, and nothing in the
// emitted device code allocates. The caller owns the channel preamble/loop,
// the input/output slab expressions, the species scalar, and the launch.
//
// Axis resolution, pinned here so both emissions agree:
//   - path: `products[i] = {q, a, b}` writes value slot `q` from slots `a`/`b`;
//     the plan is consumed in the order supplied (`upstream-tables-v1`, a
//     topological path order), never re-sorted.
//   - element: `basis[i] = {o, q, n}` names the monomial element `i` and reads
//     `n` consecutive value slots from `q` into output components from `o`.
//   - species: the runtime weights are `[species][element][channel]`, so the
//     element index is the inner axis and the channel is contiguous; the
//     address is `(species*num_m + element)*channels + channel`.
// The fold / multiset order is the plan order for both the path products and
// each output component's basis sum; the caller must not reorder either.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace symmetrix::render::tree_product {

// One contraction plan, in upstream `Tables` order.
struct Plan {
    long long num_b = 0;
    long long num_m = 0;
    long long num_values = 0;
    long long input_components = 0;
    long long output_components = 0;
    long long channels = 0;
    std::string plan_order;
    std::vector<std::array<long long, 3>> products;
    std::vector<std::array<long long, 3>> basis;
    std::vector<double> coefficients;
};

// How the caller maps channels onto execution lanes.
enum class Channel { PerThread, BlockStride, Serial };

// The caller's addressing contract: names and slab expressions only. The core
// owns table traversal, the statement sequence, literals, and the per-output
// sums; the caller owns the input/output slab base expressions (without the
// `[channel]` suffix) and the surrounding pre/post statements.
struct Emission {
    Channel channel = Channel::Serial;
    std::string scalar = "Scalar";
    std::string weights = "product_weights";
    std::string species = "species";
    std::string channel_name = "channel";
    // One slab base per angular input component / contracted output
    // component, in plan component order. The forward writes `output_bases`
    // and reads `input_bases`; the adjoint reads `input_bases` (to rebuild the
    // forward value tree), reads the output tensor's adjoint through
    // `output_bases`, and writes the input adjoint through
    // `input_adjoint_bases`.
    std::vector<std::string> input_bases;
    std::vector<std::string> output_bases;
    std::vector<std::string> input_adjoint_bases;
};

[[noreturn]] inline void reject(const std::string& message)
{
    // The renderers raise ValueError for every shape/variant rejection;
    // std::invalid_argument surfaces as Python ValueError through pybind11.
    throw std::invalid_argument(message);
}

// Scalar(<%.17g>) preserves the payload's precision in both artifact arms.
inline std::string literal(double value, const std::string& scalar)
{
    if (!std::isfinite(value))
        reject("MH1 product tree coefficient must be finite");
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return scalar + "(" + buffer + ")";
}

namespace detail {

inline long long integer_value(const nlohmann::json& value)
{
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            "MH1 node_program contract value must be an integer, got "
            + value.dump());
    return value.get<long long>();
}

inline double number_value(const nlohmann::json& value, const char* role)
{
    if (!value.is_number())
        reject(
            std::string("MH1 node_program ") + role
            + " contract value must be numeric, got " + value.dump());
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 node_program ") + role
            + " contract value must be finite");
    return number;
}

inline const nlohmann::json& member(
    const nlohmann::json& object, const char* key)
{
    const auto entry = object.find(key);
    if (entry == object.end())
        reject(std::string("MH1 product tree is missing '") + key + "'");
    return *entry;
}

// The tree's own arithmetic is the sequential fp32 tree: multiply, multiply,
// add, each rounded once. NVCC/NVRTC contract `a*b+c` into FMA by default,
// which is a different (also valid) reassociation and one ULP away from the
// raw-tree reference. Pin the tree's own arithmetic to round-to-nearest so the
// device, the host JIT's IEEE mode, and the reference agree bitwise; every
// other phase keeps the compiler default. Forward and adjoint share the pins.
inline std::string tree_pinning(const std::string& indent)
{
    return indent + "#ifndef SYMMETRIX_MH1_TREE_MUL\n"
        + indent + "#if defined(__CUDACC_RTC__) || defined(__CUDACC__)\n"
        + indent + "#define SYMMETRIX_MH1_TREE_MUL(a, b) __fmul_rn((a), (b))\n"
        + indent + "#define SYMMETRIX_MH1_TREE_ADD(a, b) __fadd_rn((a), (b))\n"
        + indent + "#else\n"
        + indent + "#define SYMMETRIX_MH1_TREE_MUL(a, b) ((a) * (b))\n"
        + indent + "#define SYMMETRIX_MH1_TREE_ADD(a, b) ((a) + (b))\n"
        + indent + "#endif\n"
        + indent + "#endif\n";
}

// The channel lane mapping shared by both directions.
inline void emit_channel_open(
    const Plan& plan, const Emission& emission, const std::string& indent,
    std::string& text)
{
    const long long channels = plan.channels;
    if (emission.channel == Channel::PerThread) {
        text += indent
            + "const std::int32_t channel = "
              "static_cast<std::int32_t>(threadIdx.x);\n";
        text += indent + "if (channel >= " + std::to_string(channels)
            + ")\n" + indent + "    return;\n";
    } else if (emission.channel == Channel::BlockStride) {
        text += indent + "for (std::int32_t channel = "
            "static_cast<std::int32_t>(threadIdx.x);\n"
            + indent + "     channel < " + std::to_string(channels) + ";\n"
            + indent + "     channel += static_cast<std::int32_t>(blockDim.x)) {\n";
    } else {
        text += indent + "for (std::int32_t channel = 0; channel < "
            + std::to_string(channels) + "; ++channel) {\n";
    }
}

// Upstream `tree_eval`'s `values` register tree. The forward consumes it for
// the basis sums; the adjoint rebuilds it from the same input, in the same
// order, before running the reverse pass. One spelling so both directions
// start from the identical forward value tree.
inline void emit_values(
    const Plan& plan, const Emission& emission, const std::string& body_indent,
    std::string& text)
{
    const std::string& scalar = emission.scalar;
    text += body_indent + scalar + " values["
        + std::to_string(plan.num_values) + "];\n";
    for (long long index = 0; index < plan.input_components; ++index) {
        text += body_indent + "values[" + std::to_string(index) + "] = "
            + emission.input_bases[std::size_t(index)] + "[channel];\n";
    }
    text += body_indent + "for (std::int32_t index = "
        + std::to_string(plan.input_components) + "; index < "
        + std::to_string(plan.num_values) + "; ++index)\n"
        + body_indent + "    values[index] = " + scalar + "(0);\n";
    for (std::size_t index = 0; index < plan.products.size(); ++index) {
        const auto& term = plan.products[index];
        text += body_indent + "values[" + std::to_string(term[0])
            + "] = SYMMETRIX_MH1_TREE_ADD(values["
            + std::to_string(term[0]) + "], SYMMETRIX_MH1_TREE_MUL("
            + "SYMMETRIX_MH1_TREE_MUL(" + literal(plan.coefficients[index], scalar)
            + ", values[" + std::to_string(term[1]) + "]), values["
            + std::to_string(term[2]) + "]));\n";
    }
}

} // namespace detail

// The weight element address for one basis entry at one channel.
inline std::string weight_expression(
    const Plan& plan, std::size_t element, const Emission& emission)
{
    return emission.weights + "[(static_cast<long long>(" + emission.species
        + ") * " + std::to_string(plan.num_m) + " + "
        + std::to_string(element) + ") * " + std::to_string(plan.channels)
        + " + " + emission.channel_name + "]";
}

// Parse and validate the bound native-tree payload (`model["product_tree"]`).
inline Plan parse(const nlohmann::json& model)
{
    const auto entry = model.find("product_tree");
    if (entry == model.end() || !entry->is_object())
        reject(
            "the MH1 forward product phase requires the bound native tree "
            "payload ('product_tree')");
    const nlohmann::json& tree = *entry;
    Plan plan;
    plan.plan_order = tree.at("plan_order").get<std::string>();
    if (plan.plan_order != "upstream-tables-v1")
        reject(
            "MH1 product tree plan_order must be 'upstream-tables-v1', got '"
            + plan.plan_order + "'");
    plan.num_b = detail::integer_value(detail::member(tree, "num_b"));
    plan.num_m = detail::integer_value(detail::member(tree, "num_m"));
    plan.num_values =
        detail::integer_value(detail::member(tree, "num_values"));
    plan.input_components =
        detail::integer_value(detail::member(tree, "input_components"));
    plan.output_components =
        detail::integer_value(detail::member(tree, "output_components"));
    plan.channels = detail::integer_value(detail::member(tree, "channels"));
    if (plan.num_b <= 0 || plan.num_m <= 0 || plan.num_values <= 0
        || plan.input_components <= 0 || plan.output_components <= 0
        || plan.channels <= 0)
        reject("MH1 product tree extents must be positive");
    const auto& products = detail::member(tree, "products");
    const auto& coefficients = detail::member(tree, "coefficients");
    const auto& basis = detail::member(tree, "basis");
    if (!products.is_array() || products.size() != std::size_t(plan.num_b))
        reject("MH1 product tree 'products' must list num_b entries");
    if (!coefficients.is_array()
        || coefficients.size() != std::size_t(plan.num_b))
        reject("MH1 product tree coefficients must match its products");
    if (!basis.is_array() || basis.size() != std::size_t(plan.num_m))
        reject("MH1 product tree 'basis' must list num_m entries");
    for (std::size_t index = 0; index < products.size(); ++index) {
        const auto& row = products[index];
        if (!row.is_array() || row.size() != 3)
            reject("MH1 product tree products[i] must be [q, a, b]");
        const long long q = detail::integer_value(row[0]);
        const long long a = detail::integer_value(row[1]);
        const long long b = detail::integer_value(row[2]);
        if (q < plan.input_components || q >= plan.num_values
            || a < 0 || a >= q || b < 0 || b >= q)
            reject("MH1 product tree product is not in topological order");
        plan.products.push_back({q, a, b});
        const auto& coefficient = coefficients[index];
        if (!coefficient.is_number())
            reject("MH1 product tree coefficient must be a number");
        plan.coefficients.push_back(
            detail::number_value(coefficient, "product_tree"));
    }
    for (std::size_t index = 0; index < basis.size(); ++index) {
        const auto& row = basis[index];
        if (!row.is_array() || row.size() != 3)
            reject("MH1 product tree basis[i] must be [o, q, n]");
        const long long o = detail::integer_value(row[0]);
        const long long q = detail::integer_value(row[1]);
        const long long n = detail::integer_value(row[2]);
        if (o < 0 || q < 0 || n <= 0
            || o + n > plan.output_components
            || q + n > plan.num_values)
            reject("MH1 product tree basis entry exceeds its declared extents");
        plan.basis.push_back({o, q, n});
    }
    // Every computed value has at least one producer, and every output
    // component receives at least one basis term: the emitted body reads no
    // uninitialised slot and writes every output element.
    std::vector<bool> produced(std::size_t(plan.num_values), false);
    for (long long index = 0; index < plan.input_components; ++index)
        produced[std::size_t(index)] = true;
    for (const auto& product : plan.products)
        produced[std::size_t(product[0])] = true;
    for (long long index = plan.input_components; index < plan.num_values;
         ++index)
        if (!produced[std::size_t(index)])
            reject("MH1 product tree has an unreachable value slot");
    std::vector<bool> written(std::size_t(plan.output_components), false);
    for (const auto& term : plan.basis)
        for (long long offset = 0; offset < term[2]; ++offset)
            written[std::size_t(term[0] + offset)] = true;
    for (bool value : written)
        if (!value)
            reject("MH1 product tree basis leaves an output component unwritten");
    return plan;
}

// Upstream `tree_eval`: `values` is the register tree, the basis reads the
// species weights, and each output component is the plan-order sum of its
// basis terms. Matches upstream's `real out[NO] = {}` by starting every
// component at `Scalar(0)` and accumulating all terms, which keeps an
// all-zero basis sum at +0 instead of the first term's signed zero. The
// destination plane is still fully overwritten (no dead destination
// zero-init); `values` beyond the input components keeps upstream's zero
// because a value slot has more than one producer.
inline std::string emit_forward(
    const Plan& plan, const Emission& emission, const std::string& indent)
{
    if (emission.input_bases.size()
            != std::size_t(plan.input_components)
        || emission.output_bases.size()
            != std::size_t(plan.output_components))
        reject(
            "tree product emission must supply one slab base per input and "
            "output component");
    const std::string& scalar = emission.scalar;
    std::string text;
    const std::string body_indent = indent + "    ";
    text += detail::tree_pinning(indent);
    detail::emit_channel_open(plan, emission, indent, text);
    detail::emit_values(plan, emission, body_indent, text);
    std::vector<std::vector<std::string>> sums(
        std::size_t(plan.output_components));
    for (std::size_t index = 0; index < plan.basis.size(); ++index) {
        const auto& term = plan.basis[index];
        const std::string weight = weight_expression(plan, index, emission);
        for (long long offset = 0; offset < term[2]; ++offset)
            sums[std::size_t(term[0] + offset)].push_back(
                "SYMMETRIX_MH1_TREE_MUL(" + weight + ", values["
                + std::to_string(term[1] + offset) + "])");
    }
    for (long long component = 0; component < plan.output_components;
         ++component) {
        const auto& contributions = sums[std::size_t(component)];
        const std::string name = "result_" + std::to_string(component);
        text += body_indent + scalar + " " + name + " = Scalar(0);\n";
        for (std::size_t index = 0; index < contributions.size(); ++index)
            text += body_indent + name + " = SYMMETRIX_MH1_TREE_ADD(" + name
                + ", " + contributions[index] + ");\n";
        text += body_indent + emission.output_bases[std::size_t(component)]
            + "[channel] = " + name + ";\n";
    }
    if (emission.channel != Channel::PerThread)
        text += indent + "}\n";
    return text;
}

// Upstream `tree_adjoint`: rebuild the forward `values` tree from the input,
// then reverse the tree (monomial weight pass in basis order, products in
// reverse index order) into the input adjoint. This is the exact statement
// order of mace_foundation_cuda.hpp:508; the monomial `values` evaluation is
// the same spelling the forward emits, so the adjoint differentiates the same
// value tree it would have produced forward. The output adjoint is read
// through `output_bases`; the input adjoint is written through
// `input_adjoint_bases` for every declared input component.
inline std::string emit_adjoint(
    const Plan& plan, const Emission& emission, const std::string& indent)
{
    if (emission.input_bases.size()
            != std::size_t(plan.input_components)
        || emission.output_bases.size()
            != std::size_t(plan.output_components)
        || emission.input_adjoint_bases.size()
            != std::size_t(plan.input_components))
        reject(
            "tree adjoint emission must supply one slab base per input, "
            "output, and input-adjoint component");
    const std::string& scalar = emission.scalar;
    std::string text;
    const std::string body_indent = indent + "    ";
    text += detail::tree_pinning(indent);
    detail::emit_channel_open(plan, emission, indent, text);
    detail::emit_values(plan, emission, body_indent, text);
    text += body_indent + scalar + " gv[" + std::to_string(plan.num_values)
        + "] = {};\n";
    // Monomial adjoint: `gv[t.q + j] += w[e] * g[t.o + j]` in basis order.
    for (std::size_t index = 0; index < plan.basis.size(); ++index) {
        const auto& term = plan.basis[index];
        const std::string weight = weight_expression(plan, index, emission);
        for (long long offset = 0; offset < term[2]; ++offset) {
            const std::string slot = std::to_string(term[1] + offset);
            text += body_indent + "gv[" + slot
                + "] = SYMMETRIX_MH1_TREE_ADD(gv[" + slot
                + "], SYMMETRIX_MH1_TREE_MUL(" + weight + ", "
                + emission.output_bases[std::size_t(term[0] + offset)]
                + "[channel]));\n";
        }
    }
    // Product adjoint: `s = c*gv[t.q]; gv[t.a] += s*v[t.b];
    // gv[t.b] += s*v[t.a]` over the products in reverse index order.
    for (std::size_t offset = plan.products.size(); offset > 0; --offset) {
        const std::size_t index = offset - 1;
        const auto& term = plan.products[index];
        const std::string suffix = std::to_string(index);
        const std::string left = std::to_string(term[1]);
        const std::string right = std::to_string(term[2]);
        text += body_indent + "const " + scalar + " s_" + suffix
            + " = SYMMETRIX_MH1_TREE_MUL("
            + literal(plan.coefficients[index], scalar) + ", gv["
            + std::to_string(term[0]) + "]);\n";
        text += body_indent + "gv[" + left + "] = SYMMETRIX_MH1_TREE_ADD(gv["
            + left + "], SYMMETRIX_MH1_TREE_MUL(s_" + suffix + ", values["
            + right + "]));\n";
        text += body_indent + "gv[" + right + "] = SYMMETRIX_MH1_TREE_ADD(gv["
            + right + "], SYMMETRIX_MH1_TREE_MUL(s_" + suffix + ", values["
            + left + "]));\n";
    }
    for (long long index = 0; index < plan.input_components; ++index) {
        text += body_indent + emission.input_adjoint_bases[std::size_t(index)]
            + "[channel] = gv[" + std::to_string(index) + "];\n";
    }
    if (emission.channel != Channel::PerThread)
        text += indent + "}\n";
    return text;
}

} // namespace symmetrix::render::tree_product
