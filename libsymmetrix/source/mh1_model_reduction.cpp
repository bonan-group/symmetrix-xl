#include "mh1_model_reduction.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sha256.hpp"

namespace {

using nlohmann::json;

[[noreturn]] void reject(const std::string& item, const std::string& reason)
{
    throw std::invalid_argument("MH1 model " + item + " " + reason);
}

const json& member(const json& value, const char* key,
    const std::string& item)
{
    if (!value.is_object())
        reject(item, "must be an object");
    const auto found = value.find(key);
    if (found == value.end())
        reject(item + "." + key, "is missing");
    return *found;
}

const json& array_member(const json& value, const char* key,
    const std::string& item)
{
    const auto& result = member(value, key, item);
    if (!result.is_array())
        reject(item + "." + key, "must be an array");
    return result;
}

double finite_number(const json& value, const std::string& item)
{
    if (!value.is_number())
        reject(item, "must be a finite scalar number");
    double result = 0.0;
    try {
        result = value.get<double>();
    } catch (const json::exception& error) {
        reject(item, "must be a finite scalar number: "
            + std::string(error.what()));
    }
    // The native build permits finite-math-only optimization, which can
    // fold std::isfinite to true. Inspect the IEEE-754 exponent explicitly.
    const auto bits = std::bit_cast<std::uint64_t>(result);
    if ((bits & UINT64_C(0x7ff0000000000000))
        == UINT64_C(0x7ff0000000000000))
        reject(item, "contains a non-finite value");
    return result;
}

std::vector<double> tensor_values(const json& linear,
    const std::string& item)
{
    const auto& weight = member(linear, "weight", item);
    const auto& values = array_member(weight, "values", item + ".weight");
    std::vector<double> result;
    result.reserve(values.size());
    for (std::size_t index = 0; index < values.size(); ++index)
        result.push_back(finite_number(values[index],
            item + ".weight.values[" + std::to_string(index) + "]"));
    return result;
}

void fold_linear(const json& linear, const std::string& item,
    std::vector<double>& destination)
{
    destination = tensor_values(linear, item);
    const auto& instructions = array_member(linear, "instructions", item);
    std::size_t offset = 0;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const auto& instruction = instructions[index];
        const auto instruction_item =
            item + ".instructions[" + std::to_string(index) + "]";
        const auto& shape = array_member(
            instruction, "path_shape", instruction_item);
        if (shape.size() != 2)
            reject(instruction_item + ".path_shape",
                "must have arity 2 [input_multiplicity, output_multiplicity]");
        std::size_t count = 1;
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            const auto& extent = shape[axis];
            if (!extent.is_number_integer() && !extent.is_number_unsigned())
                reject(instruction_item + ".path_shape["
                    + std::to_string(axis) + "]", "must be a positive integer");
            const auto value = extent.get<long long>();
            if (value <= 0)
                reject(instruction_item + ".path_shape["
                    + std::to_string(axis) + "]", "must be a positive integer");
            const auto unsigned_value = static_cast<std::size_t>(value);
            if (count > std::numeric_limits<std::size_t>::max()
                    / unsigned_value)
                reject(instruction_item + ".path_shape", "extent overflows");
            count *= unsigned_value;
        }
        const auto path_weight = instruction.contains("path_weight")
            ? finite_number(instruction.at("path_weight"),
                instruction_item + ".path_weight")
            : 1.0;
        if (instruction.contains("path_weight")
            && !instruction.at("path_weight").is_number())
            reject(instruction_item + ".path_weight",
                "must have scalar arity, not an array or object");
        if (offset > destination.size()
            || count > destination.size() - offset)
            reject(instruction_item + ".path_shape",
                "declares weights beyond " + item + ".weight.values");
        for (std::size_t index_in_path = 0; index_in_path < count;
             ++index_in_path)
            destination[offset + index_in_path] *= path_weight;
        offset += count;
    }
    if (offset != destination.size())
        reject(item + ".weight.values",
            "arity does not match the instructions' path_shape products");
}

// ---------------------------------------------------------------------------
// Layer-0 per-element tables (M2.1). The reducer evaluates the one-hot
// embedding and the three layer-0 linears that consume it, exactly as
// upstream symmetrix `extract_mace_nonlinear.py` does (`H0 = node_embedding(eye)`,
// `Hup0 = linear_up(H0)`, `sc0 = skip_tp(H0)[:, :N]`,
// `res0 = linear_res(Hup0)`). These are load-time FP64 constants; the stage
// never sees the one-hot attributes for layer 0.
// ---------------------------------------------------------------------------

long long integer_value(const json& value, const std::string& item)
{
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(item, "must be an integer");
    return value.get<long long>();
}

long long member_index(
    const json& value, const char* key, const std::string& item)
{
    return integer_value(member(value, key, item), item + "." + key);
}

struct IrrepBlock {
    long long multiplicity = 0;
    long long l = 0;
    long long components = 0;
    long long offset = 0;
    bool even = true;
};

std::vector<IrrepBlock> parse_irreps(const json& value, const std::string& item)
{
    if (!value.is_string())
        reject(item, "must be an irrep signature");
    std::string compact = value.get<std::string>();
    compact.erase(
        std::remove_if(compact.begin(), compact.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        }),
        compact.end());
    std::vector<std::string> parts;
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
    std::vector<IrrepBlock> blocks;
    long long offset = 0;
    for (const auto& part : parts) {
        std::size_t position = 0;
        long long multiplicity = 0;
        bool digit = false;
        while (position < part.size()
            && std::isdigit(static_cast<unsigned char>(part[position]))) {
            multiplicity = multiplicity * 10 + (part[position] - '0');
            ++position;
            digit = true;
        }
        if (!digit || position + 3 != part.size() || part[position] != 'x')
            reject(item, "contains an unsupported irrep block");
        const char l_character = part[position + 1];
        const char parity = part[position + 2];
        if (l_character < '0' || l_character > '9'
            || (parity != 'e' && parity != 'o'))
            reject(item, "contains an unsupported irrep block");
        if (multiplicity <= 0)
            reject(item, "multiplicities must be positive");
        IrrepBlock block;
        block.multiplicity = multiplicity;
        block.l = l_character - '0';
        block.components = 2 * block.l + 1;
        block.offset = offset;
        block.even = parity == 'e';
        offset += block.multiplicity * block.components;
        blocks.push_back(block);
    }
    if (blocks.empty())
        reject(item, "must not be empty");
    return blocks;
}

// A linear's folded weights and the path list that indexes them. `apply`
// evaluates one mul-ir input vector with the monolith's association: one
// output element per (component, target), sources accumulated in ascending
// order, each path's folded weight applied once.
struct LinearTensor {
    struct Path {
        long long i_in = 0;
        long long i_out = 0;
        long long input_multiplicity = 0;
        long long output_multiplicity = 0;
        std::size_t weight_offset = 0;
    };

    std::vector<IrrepBlock> inputs;
    std::vector<IrrepBlock> outputs;
    std::vector<Path> paths;
    std::vector<double> weights;
    long long input_dimension = 0;
    long long output_dimension = 0;

    std::vector<double> apply(const std::vector<double>& input) const
    {
        if (static_cast<long long>(input.size()) != input_dimension)
            throw std::logic_error("MH1 reduction internal input width");
        std::vector<double> output(
            static_cast<std::size_t>(output_dimension), 0.0);
        for (const auto& path : paths) {
            const IrrepBlock& in = inputs[static_cast<std::size_t>(path.i_in)];
            const IrrepBlock& out =
                outputs[static_cast<std::size_t>(path.i_out)];
            for (long long component = 0; component < in.components;
                 ++component) {
                for (long long target = 0; target < path.output_multiplicity;
                     ++target) {
                    double value = 0.0;
                    for (long long source = 0;
                         source < path.input_multiplicity; ++source) {
                        value += input[static_cast<std::size_t>(
                            in.offset + component * path.input_multiplicity
                            + source)]
                            * weights[path.weight_offset
                                + static_cast<std::size_t>(
                                    source * path.output_multiplicity + target)];
                    }
                    output[static_cast<std::size_t>(
                        out.offset + component * path.output_multiplicity
                        + target)] += value;
                }
            }
        }
        return output;
    }
};

// The serialized `output_mask` is the runtime's last linear step. A non-unit
// mask on an output block the instructions write would rescale or zero a
// reduced table that has no place to carry it, so refuse it by name; the e3nn
// runtime draws the same line (`active_output_mask_is_identity_` in
// e3nn_kokkos.cpp). A zero on a block no path writes is the extractor's own
// spelling of an always-zero block (e.g. the layer-0 skip_tp/linear_res) and
// finalizes to zero with the zero bias the tables already require, so it
// reduces to the same values and is admitted.
void require_unmasked_written_outputs(const json& linear,
    const std::string& item, const LinearTensor& tensor)
{
    const auto found = linear.find("output_mask");
    if (found == linear.end())
        return;
    const auto& values = array_member(*found, "values", item + ".output_mask");
    if (static_cast<long long>(values.size()) != tensor.output_dimension)
        reject(item + ".output_mask",
            "must have one entry per output element");
    std::vector<bool> written(
        static_cast<std::size_t>(tensor.outputs.size()), false);
    for (const auto& path : tensor.paths)
        written[static_cast<std::size_t>(path.i_out)] = true;
    std::size_t index = 0;
    for (std::size_t block = 0; block < tensor.outputs.size(); ++block) {
        const IrrepBlock& output = tensor.outputs[block];
        const auto count = static_cast<std::size_t>(
            output.multiplicity * output.components);
        for (std::size_t entry = 0; entry < count; ++entry, ++index) {
            double value = 0.0;
            if (values[index].is_boolean())
                value = values[index].get<bool>() ? 1.0 : 0.0;
            else if (values[index].is_number())
                value = values[index].get<double>();
            else
                reject(item + ".output_mask", "must be 0 or 1");
            if (value == 1.0)
                continue;
            if (value != 0.0)
                reject(item + ".output_mask",
                    "must be 0 or 1; a fractional mask would rescale the "
                    "reduced table");
            if (written[block])
                reject(item + ".output_mask",
                    "masks an output block the serialized weights write; the "
                    "reduced table cannot carry the mask");
        }
    }
}

void require_zero_bias(const json& linear, const std::string& item)
{
    const auto found = linear.find("bias");
    if (found == linear.end())
        return;
    const auto& values = array_member(*found, "values", item + ".bias");
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (finite_number(values[index],
                item + ".bias.values[" + std::to_string(index) + "]")
            != 0.0)
            reject(item + ".bias",
                "is nonzero; the reduced MH1 tables do not carry it");
    }
}

// `allow_bias` marks the linear whose bias the caller folds itself, outside the
// composed tables: the nonlinear readout's `linear_2` bias is a per-node
// constant, so it belongs in the per-species atomic energy shift rather than in
// the readout arena. Every other linear's bias has no home and is refused.
LinearTensor load_linear(
    const json& linear, const std::string& item, bool allow_bias = false)
{
    if (!linear.is_object())
        reject(item, "must be an object");
    LinearTensor result;
    result.inputs = parse_irreps(member(linear, "irreps_in", item),
        item + ".irreps_in");
    result.outputs = parse_irreps(member(linear, "irreps_out", item),
        item + ".irreps_out");
    result.input_dimension =
        result.inputs.back().offset + result.inputs.back().multiplicity
            * result.inputs.back().components;
    result.output_dimension =
        result.outputs.back().offset + result.outputs.back().multiplicity
            * result.outputs.back().components;
    if (!allow_bias)
        require_zero_bias(linear, item);
    fold_linear(linear, item, result.weights);
    const auto& instructions = array_member(linear, "instructions", item);
    std::size_t offset = 0;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const auto& instruction = instructions[index];
        const auto instruction_item =
            item + ".instructions[" + std::to_string(index) + "]";
        const auto& shape =
            array_member(instruction, "path_shape", instruction_item);
        if (shape.size() != 2)
            reject(instruction_item + ".path_shape",
                "must have arity 2 [input_multiplicity, output_multiplicity]");
        LinearTensor::Path path;
        path.i_in = member_index(instruction, "i_in", instruction_item);
        path.i_out = member_index(instruction, "i_out", instruction_item);
        if (path.i_in < 0
            || path.i_in >= static_cast<long long>(result.inputs.size())
            || path.i_out < 0
            || path.i_out >= static_cast<long long>(result.outputs.size()))
            reject(instruction_item, "indexes an undeclared irrep block");
        path.input_multiplicity =
            result.inputs[static_cast<std::size_t>(path.i_in)].multiplicity;
        path.output_multiplicity =
            result.outputs[static_cast<std::size_t>(path.i_out)].multiplicity;
        const auto declared_input = integer_value(
            shape[0], instruction_item + ".path_shape[0]");
        const auto declared_output = integer_value(
            shape[1], instruction_item + ".path_shape[1]");
        if (declared_input != path.input_multiplicity
            || declared_output != path.output_multiplicity)
            reject(instruction_item + ".path_shape",
                "does not match its irrep blocks");
        path.weight_offset = offset;
        offset += static_cast<std::size_t>(
            path.input_multiplicity * path.output_multiplicity);
        result.paths.push_back(path);
    }
    if (offset != result.weights.size())
        reject(item + ".weight.values",
            "arity does not match the instructions' path_shape products");
    // Every consumer of a loaded linear composes or folds its weights into a
    // table, so a mask on a written output would be silently dropped.
    require_unmasked_written_outputs(linear, item, result);
    return result;
}

long long first_scalar_multiplicity(
    const std::vector<IrrepBlock>& blocks, const std::string& item)
{
    for (const auto& block : blocks)
        if (block.l == 0)
            return block.multiplicity;
    reject(item, "declares no 0e block");
}

std::vector<double> one_hot(long long index, long long dimension)
{
    std::vector<double> value(static_cast<std::size_t>(dimension), 0.0);
    value[static_cast<std::size_t>(index)] = 1.0;
    return value;
}

// ---------------------------------------------------------------------------
// M2.2 composition arithmetic. Every serialized mul-ir path is a row-major
// `[input][output]` matrix (the runtime reads `weight[source*out + target]`),
// so a composed table is a plain product of those blocks. Its rows index the
// pre-product-linear features (`M0`/`M1`) and its columns the next linear's
// input, which is what lets the product linears never run again.
// ---------------------------------------------------------------------------

struct DenseMatrix {
    long long rows = 0;
    long long columns = 0;
    std::vector<double> values;
};

DenseMatrix block_matrix(
    const LinearTensor& linear, const LinearTensor::Path& path)
{
    DenseMatrix result;
    result.rows = path.input_multiplicity;
    result.columns = path.output_multiplicity;
    const auto count = static_cast<std::size_t>(result.rows * result.columns);
    result.values.assign(
        linear.weights.begin()
            + static_cast<std::ptrdiff_t>(path.weight_offset),
        linear.weights.begin()
            + static_cast<std::ptrdiff_t>(path.weight_offset + count));
    return result;
}

DenseMatrix transpose(const DenseMatrix& matrix)
{
    DenseMatrix result;
    result.rows = matrix.columns;
    result.columns = matrix.rows;
    result.values.resize(matrix.values.size());
    for (long long row = 0; row < matrix.rows; ++row)
        for (long long column = 0; column < matrix.columns; ++column)
            result.values[static_cast<std::size_t>(
                column * result.columns + row)] = matrix.values[
                static_cast<std::size_t>(row * matrix.columns + column)];
    return result;
}

DenseMatrix multiply(const DenseMatrix& left, const DenseMatrix& right)
{
    // Operand widths are validated where the blocks are selected; a mismatch
    // here is an internal invariant, never a model defect.
    if (left.columns != right.rows)
        throw std::logic_error("MH1 reduction internal composition width");
    DenseMatrix result;
    result.rows = left.rows;
    result.columns = right.columns;
    result.values.assign(
        static_cast<std::size_t>(result.rows * result.columns), 0.0);
    for (long long row = 0; row < result.rows; ++row)
        for (long long column = 0; column < result.columns; ++column) {
            double value = 0.0;
            for (long long inner = 0; inner < left.columns; ++inner)
                value += left.values[static_cast<std::size_t>(
                             row * left.columns + inner)]
                    * right.values[static_cast<std::size_t>(
                        inner * right.columns + column)];
            result.values[static_cast<std::size_t>(
                row * result.columns + column)] = value;
        }
    return result;
}

// A row vector times a [input][output] matrix: one path's output block.
std::vector<double> apply_row(
    const std::vector<double>& row, const DenseMatrix& matrix)
{
    if (static_cast<long long>(row.size()) != matrix.rows)
        throw std::logic_error("MH1 reduction internal row width");
    std::vector<double> result(static_cast<std::size_t>(matrix.columns), 0.0);
    for (long long column = 0; column < matrix.columns; ++column) {
        double value = 0.0;
        for (long long inner = 0; inner < matrix.rows; ++inner)
            value += row[static_cast<std::size_t>(inner)]
                * matrix.values[static_cast<std::size_t>(
                    inner * matrix.columns + column)];
        result[static_cast<std::size_t>(column)] = value;
    }
    return result;
}

// A [input][output] matrix times a column vector.
std::vector<double> apply_column(
    const DenseMatrix& matrix, const std::vector<double>& column)
{
    if (static_cast<long long>(column.size()) != matrix.columns)
        throw std::logic_error("MH1 reduction internal column width");
    std::vector<double> result(static_cast<std::size_t>(matrix.rows), 0.0);
    for (long long row = 0; row < matrix.rows; ++row) {
        double value = 0.0;
        for (long long inner = 0; inner < matrix.columns; ++inner)
            value += matrix.values[static_cast<std::size_t>(
                         row * matrix.columns + inner)]
                * column[static_cast<std::size_t>(inner)];
        result[static_cast<std::size_t>(row)] = value;
    }
    return result;
}

// The serialized 0e -> 0e block of a linear, checked against the composed
// table's channel widths (`-1` skips a width that is read from the result).
DenseMatrix scalar_block(const LinearTensor& linear,
    const std::string& item, long long rows, long long columns)
{
    const LinearTensor::Path* matched = nullptr;
    for (const auto& path : linear.paths) {
        if (path.i_in != 0 || path.i_out != 0)
            continue;
        if (matched != nullptr)
            reject(item + ".instructions",
                "declares more than one 0e -> 0e path; the composed table "
                "needs exactly one");
        matched = &path;
    }
    if (matched == nullptr)
        reject(item + ".instructions",
            "declares no 0e -> 0e path; the composed table applies to the "
            "scalar block");
    if (linear.inputs[static_cast<std::size_t>(matched->i_in)].l != 0)
        reject(item + ".irreps_in", "must start with the 0e block");
    if (linear.outputs[static_cast<std::size_t>(matched->i_out)].l != 0)
        reject(item + ".irreps_out", "must start with the 0e block");
    if (rows >= 0 && matched->input_multiplicity != rows)
        reject(item + ".irreps_in",
            "must declare " + std::to_string(rows)
                + " scalar channels for the composed table, not "
                + std::to_string(matched->input_multiplicity));
    if (columns >= 0 && matched->output_multiplicity != columns)
        reject(item + ".irreps_out",
            "must declare " + std::to_string(columns)
                + " scalar channels for the composed table, not "
                + std::to_string(matched->output_multiplicity));
    return block_matrix(linear, *matched);
}

std::uint64_t source_identity(const json& model)
{
    sha256::Digest digest;
    digest.update(model.dump());
    const auto text = digest.finish();
    // sha256:<64 hex>; the reducer's public identity is the leading 64 bits.
    return std::stoull(text.substr(7, 16), nullptr, 16);
}

} // namespace

Mh1ReducedModel reduce_mh1_model(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("model", "must be an object");
    const auto& interactions = array_member(model, "interactions", "model");
    const auto& products = array_member(model, "products", "model");
    const std::size_t depth = interactions.size();
    if (depth < 1 || depth > 3)
        reject("interactions", "must contain one to three h blocks");
    if (products.size() != interactions.size())
        reject("products", "must have one product block per interaction");

    Mh1ReducedModel result;
    static constexpr std::array<std::string_view, 5> interaction_linears = {
        "linear_up", "linear_res", "skip_tp", "linear_1", "linear_2"};
    for (std::size_t layer = 0; layer < interactions.size(); ++layer) {
        const auto layer_item = "interactions[" + std::to_string(layer) + "]";
        // The density normalization's exact fold: 1/(alpha + beta*rho) =
        // (1/alpha) * 1/(1 + (beta/alpha)*rho). `alpha` divides only the
        // linear_1 term (the residual and skip are added outside the divide),
        // and `beta/alpha` is the one derived scalar the runtime consumes.
        const double alpha = finite_number(
            member(interactions[layer], "alpha", layer_item),
            layer_item + ".alpha");
        if (alpha == 0.0)
            reject(layer_item + ".alpha",
                "must be nonzero for the linear_1 normalization fold");
        const double beta = finite_number(
            member(interactions[layer], "beta", layer_item),
            layer_item + ".beta");
        const double inverse_alpha = 1.0 / alpha;
        const auto layer_prefix = "h" + std::to_string(layer) + ".";
        result.arrays[layer_prefix + "density_scale"] = {beta / alpha};
        for (const auto name : interaction_linears) {
            const auto key = std::string(name);
            const auto item = layer_item + "." + key;
            auto& folded = result.arrays[layer_prefix + key + ".weights"];
            const auto& linear_json =
                member(interactions[layer], key.c_str(), layer_item);
            // The composition formulas below carry no interaction-linear
            // bias; a nonzero one would be silently dropped.
            require_zero_bias(linear_json, item);
            fold_linear(linear_json, item, folded);
            if (name == "linear_1")
                for (double& value : folded)
                    value *= inverse_alpha;
        }
        const auto product_item = "products[" + std::to_string(layer) + "]";
        {
            const auto& product_linear_json =
                member(products[layer], "linear", product_item);
            require_zero_bias(product_linear_json, product_item + ".linear");
            fold_linear(product_linear_json, product_item + ".linear",
                result.arrays["h" + std::to_string(layer)
                    + ".product_linear.weights"]);
        }
    }

    // ------------------------------------------------------------------
    // M2.1 layer-0 per-element tables. The layer-0 node input is the one-hot
    // species embedding, so every quantity layer 0 derives from it is a
    // per-species constant computed once here in FP64 (upstream
    // `extract_mace_nonlinear.py`: H0_weights, sc0, residual_0, and the
    // sc0 readout constant in the atomic energies).
    // ------------------------------------------------------------------
    const std::string embedding_item = "node_embedding";
    const auto& embedding_json = member(model, "node_embedding", "model");
    const auto& model_indices =
        array_member(model, "model_indices", "model");
    const auto& atomic_numbers = array_member(model, "atomic_numbers", "model");
    if (model_indices.size() != atomic_numbers.size())
        reject("model_indices",
            "must have one entry per exported atomic number");
    // The one-hot node input spans the model's element domain, and the
    // nonlinear schema exports that whole domain (`atomic_numbers` holds one
    // entry per model element). `model_indices[t]` is exported row t's model
    // element, so it can permute the rows but never widen the domain.
    const auto model_atomic_numbers = model.find("model_atomic_numbers");
    if (model_atomic_numbers != model.end()
        && array_member(model, "model_atomic_numbers", "model").size()
            != model_indices.size())
        reject("model_atomic_numbers",
            "must list exactly the model element domain model_indices maps");
    const long long model_element_count =
        static_cast<long long>(model_indices.size());
    // Structural refusal first, before the path list is validated against
    // the mutated irreps: the offending item is the input signature itself.
    const auto embedding_inputs = parse_irreps(
        member(embedding_json, "irreps_in", embedding_item),
        "node_embedding.irreps_in");
    if (embedding_inputs.size() != 1 || embedding_inputs.front().l != 0
        || embedding_inputs.front().multiplicity != model_element_count)
        reject("node_embedding.irreps_in",
            "must be the one-hot species input (" + std::to_string(
                model_element_count) + "x0e); the layer-0 per-element "
            "tables cannot compose a general node input");
    const auto& embedding_linear = load_linear(embedding_json, embedding_item);
    const auto scalar_channels = first_scalar_multiplicity(
        embedding_linear.outputs, "node_embedding.irreps_out");

    const auto& layer_zero = interactions.front();
    const auto& up_linear = load_linear(
        member(layer_zero, "linear_up", "interactions[0]"),
        "interactions[0].linear_up");
    const auto& skip_linear = load_linear(
        member(layer_zero, "skip_tp", "interactions[0]"),
        "interactions[0].skip_tp");
    const auto& residual_linear = load_linear(
        member(layer_zero, "linear_res", "interactions[0]"),
        "interactions[0].linear_res");
    const auto& skip_output = skip_linear.outputs.front();
    if (skip_output.l != 0 || !skip_output.even
        || skip_output.multiplicity < scalar_channels)
        reject("interactions[0].skip_tp",
            "must lead with at least N even-scalar outputs for h0_skip");
    const long long residual_extent = 4 * scalar_channels;
    const auto& residual_output = residual_linear.outputs.front();
    if (residual_output.l != 0
        || residual_linear.output_dimension < residual_extent)
        reject("interactions[0].linear_res",
            "must lead with scalars and have at least 4*N total outputs for "
            "h0_residual");
    const long long residual_consumed =
        std::min(residual_output.multiplicity, residual_extent);

    const auto& readouts = array_member(model, "readouts", "model");
    if (readouts.size() != depth)
        reject("readouts", "must have one readout per interaction");
    const std::string readout_item = "readouts[0]";
    const auto& readout_linear_json =
        member(readouts.front(), "linear", readout_item);
    if (readout_linear_json.is_null())
        reject(readout_item + ".linear",
            "is absent; the atomic-energy shift needs a linear layer-0 "
            "readout");
    const auto& readout_linear = load_linear(
        readout_linear_json, readout_item + ".linear");
    const LinearTensor::Path* readout_path = nullptr;
    for (const auto& path : readout_linear.paths)
        if (path.i_in == 0 && path.i_out == 0) {
            readout_path = &path;
            break;
        }
    if (readout_path == nullptr)
        reject(readout_item + ".linear.instructions",
            "declares no 0e -> 0e readout path");
    if (readout_path->input_multiplicity != scalar_channels
        || readout_path->output_multiplicity != 1)
        reject(readout_item + ".linear.irreps_in",
            "does not consume the node embedding's scalar channels");

    const auto& scale_shift = member(model, "scale_shift", "model");
    const auto& scale_values =
        array_member(member(scale_shift, "scale", "scale_shift"), "values",
            "scale_shift.scale");
    const auto& shift_values =
        array_member(member(scale_shift, "shift", "scale_shift"), "values",
            "scale_shift.shift");
    if (scale_values.size() != 1 || shift_values.size() != 1)
        reject("scale_shift",
            "must carry scalar (not per-element or per-head) scale and shift");
    const double scale = finite_number(
        scale_values[0], "scale_shift.scale.values[0]");
    const double shift = finite_number(
        shift_values[0], "scale_shift.shift.values[0]");

    std::vector<std::vector<double>> up_rows(
        static_cast<std::size_t>(model_element_count));
    std::vector<std::vector<double>> skip_rows(
        static_cast<std::size_t>(model_element_count));
    std::vector<std::vector<double>> residual_rows(
        static_cast<std::size_t>(model_element_count));
    const auto require_zero_omitted = [](const std::vector<double>& row,
                                         long long retained,
                                         const std::string& item) {
        for (std::size_t index = static_cast<std::size_t>(retained);
             index < row.size(); ++index) {
            const auto bits = std::bit_cast<std::uint64_t>(row[index]);
            const bool nonfinite = (bits & UINT64_C(0x7ff0000000000000))
                == UINT64_C(0x7ff0000000000000);
            if (nonfinite || row[index] != 0.0)
                reject(item,
                    "has nonzero or nonfinite values beyond the retained "
                    "h0 prefix");
        }
    };
    for (long long element = 0; element < model_element_count; ++element) {
        const auto embedded = embedding_linear.apply(
            one_hot(element, embedding_linear.input_dimension));
        const auto index = static_cast<std::size_t>(element);
        up_rows[index] = up_linear.apply(embedded);
        skip_rows[index] = skip_linear.apply(embedded);
        residual_rows[index] = residual_linear.apply(up_rows[index]);
        require_zero_omitted(
            skip_rows[index], scalar_channels, "interactions[0].skip_tp");
        require_zero_omitted(residual_rows[index], residual_consumed,
            "interactions[0].linear_res");
    }

    const auto exported = atomic_numbers.size();
    auto& up_table = result.arrays["h0_up"];
    auto& skip_table = result.arrays["h0_skip"];
    auto& residual_table = result.arrays["h0_residual"];
    auto& energy_shift = result.arrays["atomic_energy_shift"];
    up_table.reserve(exported
        * static_cast<std::size_t>(up_linear.output_dimension));
    skip_table.reserve(exported * static_cast<std::size_t>(scalar_channels));
    residual_table.reserve(
        exported * static_cast<std::size_t>(residual_extent));
    energy_shift.reserve(exported);
    // M2.2's species biases consume the same `sc0` rows M2.1 exports, so keep
    // one copy in the exported species order.
    std::vector<std::vector<double>> sc0_by_species;
    sc0_by_species.reserve(exported);
    for (std::size_t species = 0; species < exported; ++species) {
        const auto model_index = integer_value(model_indices[species],
            "model_indices[" + std::to_string(species) + "]");
        if (model_index < 0 || model_index >= model_element_count)
            reject("model_indices[" + std::to_string(species) + "]",
                "is outside the model element range");
        const auto index = static_cast<std::size_t>(model_index);
        up_table.insert(up_table.end(), up_rows[index].begin(),
            up_rows[index].end());
        const auto& skip = skip_rows[index];
        skip_table.insert(skip_table.end(), skip.begin(),
            skip.begin() + static_cast<std::ptrdiff_t>(scalar_channels));
        sc0_by_species.emplace_back(skip.begin(),
            skip.begin() + static_cast<std::ptrdiff_t>(scalar_channels));
        const auto& residual = residual_rows[index];
        residual_table.insert(residual_table.end(), residual.begin(),
            residual.begin() + static_cast<std::ptrdiff_t>(residual_extent));
        double readout_constant = 0.0;
        for (long long channel = 0; channel < scalar_channels; ++channel)
            readout_constant += skip[static_cast<std::size_t>(channel)]
                * readout_linear.weights[readout_path->weight_offset
                    + static_cast<std::size_t>(channel
                        * readout_path->output_multiplicity)];
        energy_shift.push_back(shift + scale * readout_constant);
    }

    // ------------------------------------------------------------------
    // M2.2 composed tables (upstream `extract_mace_nonlinear.py`). The
    // product linears are folded into their consumers, so evaluation-time
    // `M0`/`M1` are the product-contract outputs and the composed tables act
    // on them directly:
    //   H1_weights[L]            = W_lin0[L] @ W_up1[L]
    //   H1_bias[T]               = sc0[T] @ W_up1[0]
    //   H2_weights_for_M0        = W_lin0[0] @ W_skip1   (T-invariant)
    //   H2_bias[T]               = sc0[T] @ W_skip1
    //   H2_weights_for_M1        = W_lin1[0]
    //   readout_1_weights_for_M0 = scale*(W_lin0[0] @ readout_1)[:,0]
    //   U = readout_2_w_1 @ H2_weights_for_M0^T,
    //   V = readout_2_w_1 @ H2_weights_for_M1^T,
    //   B[T] = readout_2_w_1 @ H2_bias[T]
    // `W_up1[0]` is the layer-1 linear_up block that consumes the 0e M0
    // block; `W_skip1` is interactions[1].skip_tp's 0e -> 0e block (already
    // two-dimensional; it takes no extra level index). `sc0` is the layer-0
    // skip row M2.1 exports, so every species bias uses the same table.
    // ------------------------------------------------------------------
    const auto& product_zero = load_linear(
        member(products[0], "linear", "products[0]"), "products[0].linear");
    const auto lin_zero = scalar_block(
        product_zero, "products[0].linear", scalar_channels, scalar_channels);
    const auto readout_zero = scalar_block(
        readout_linear, readout_item + ".linear", scalar_channels, 1);
    auto q = multiply(lin_zero, readout_zero).values;
    for (auto& value : q)
        value *= scale;
    if (depth == 1) {
        result.arrays["readout_1_weights_for_M0"] = q;
        result.arrays["layer_0.readout"] = std::move(q);
        result.source_sha = source_identity(model);
        return result;
    }

    const std::string layer_one_item = "interactions[1]";
    const auto& layer_one = interactions[1];
    const auto& composed_up = load_linear(
        member(layer_one, "linear_up", layer_one_item),
        layer_one_item + ".linear_up");
    const auto& composed_skip = load_linear(
        member(layer_one, "skip_tp", layer_one_item),
        layer_one_item + ".skip_tp");
    const auto& product_one = load_linear(
        member(products[1], "linear", "products[1]"), "products[1].linear");

    const std::string readout_one_item =
        "readouts[" + std::to_string(depth - 1) + "]";
    const auto& readout_one = readouts.back();
    if (!readout_one.is_object())
        reject(readout_one_item, "must be an object");
    const bool readout_has_mid = readout_one.contains("linear_mid");
    const auto class_entry = readout_one.find("class");
    if (class_entry != readout_one.end()) {
        if (!class_entry->is_string())
            reject(readout_one_item + ".class", "must be a string");
        const auto& cls = class_entry->get<std::string>();
        if (cls != "NonLinearReadoutBlock" && cls != "NonLinearBiasReadoutBlock")
            reject(readout_one_item + ".class",
                "M2.2 composes only NonLinearReadoutBlock or "
                "NonLinearBiasReadoutBlock");
        if (cls == "NonLinearReadoutBlock" && readout_has_mid)
            reject(readout_one_item + ".linear_mid",
                "NonLinearReadoutBlock carries no linear_mid; "
                "did you mean NonLinearBiasReadoutBlock?");
    }
    const auto activation_entry = readout_one.find("activation");
    if (activation_entry != readout_one.end()) {
        if (!activation_entry->is_string()
            || activation_entry->get<std::string>() != "silu")
            reject(readout_one_item + ".activation",
                "must be silu; the composed readout carries one SiLU tail");
    }
    const auto& readout_constants =
        array_member(readout_one, "activation_constants", readout_one_item);
    if (readout_constants.size() != 1)
        reject(readout_one_item + ".activation_constants",
            "must carry the single SiLU constant the composed readout uses");
    const double readout_constant = finite_number(
        readout_constants[0], readout_one_item + ".activation_constants[0]");
    const auto& readout_one_linear = load_linear(
        member(readout_one, "linear_1", readout_one_item),
        readout_one_item + ".linear_1");
    // linear_2's bias is a per-node constant: it is the one readout term the
    // arena cannot carry, because it does not depend on the node features at
    // all. It folds into the per-species atomic energy shift below, scaled like
    // the readout weight it accompanies. Shipped PolarMACE checkpoints carry a
    // nonzero value here, so refusing it makes their whole family unloadable.
    const auto& readout_one_linear_2_json =
        member(readout_one, "linear_2", readout_one_item);
    const auto& readout_one_linear_2 = load_linear(
        readout_one_linear_2_json, readout_one_item + ".linear_2", true);
    double readout_two_bias = 0.0;
    {
        // A linear exported without a bias carries `values: []`, and the writer
        // that does carry one writes exactly the single even scalar linear_2
        // produces.
        const auto bias_entry = readout_one_linear_2_json.find("bias");
        if (bias_entry != readout_one_linear_2_json.end()) {
            const auto& bias_values = array_member(
                *bias_entry, "values", readout_one_item + ".linear_2.bias");
            if (bias_values.size() > 1)
                reject(readout_one_item + ".linear_2.bias",
                    "must carry at most one scalar; linear_2 writes one even "
                    "scalar");
            if (bias_values.size() == 1)
                readout_two_bias = finite_number(bias_values[0],
                    readout_one_item + ".linear_2.bias.values[0]");
        }
    }
    // The readout writes `scale*(linear_2(h) + b2)`, so the constant folds into
    // every species' atomic energy shift with the same `scale`. It cancels out
    // of every derivative, so no force or stress term depends on it.
    if (readout_two_bias != 0.0)
        for (auto& value : energy_shift)
            value += scale * readout_two_bias;

    // Bias class: the mid linear is the dense scalar 0e -> 0e block between the
    // two activations. Its weight follows the same `[input][output]` mul-ir
    // order and the same `path_weight` fold as every other serialized linear,
    // so the arena carries a plain matrix the stage can multiply rather than
    // the raw e3nn pack (whose unapplied `path_weight` would rescale the whole
    // mid product).
    std::vector<double> readout_mid_weights;
    std::vector<double> readout_mid_bias;
    if (readout_has_mid) {
        const auto mid_item = readout_one_item + ".linear_mid";
        const auto& mid_desc = readout_one.at("linear_mid");
        const auto mid_linear = load_linear(mid_desc, mid_item, true);
        const auto mid_block = scalar_block(mid_linear, mid_item,
            readout_one_linear.output_dimension,
            readout_one_linear.output_dimension);
        readout_mid_weights = mid_block.values;
        const auto& mid_bias_values =
            array_member(mid_desc.at("bias"), "values", mid_item + ".bias");
        if (static_cast<long long>(mid_bias_values.size())
            != readout_one_linear.output_dimension)
            reject(mid_item + ".bias",
                "must carry one bias per hidden channel");
        readout_mid_bias.reserve(mid_bias_values.size());
        for (std::size_t index = 0; index < mid_bias_values.size(); ++index)
            readout_mid_bias.push_back(finite_number(mid_bias_values[index],
                mid_item + ".bias.values[" + std::to_string(index) + "]"));
    }

    // H1_weights: one composed block per layer-1 linear_up path, in that
    // linear_up's own pack order, so it replaces the block in place.
    std::vector<double> h1_weights;
    for (std::size_t index = 0; index < composed_up.paths.size(); ++index) {
        const auto& up_path = composed_up.paths[index];
        const auto up_item = layer_one_item + ".linear_up.instructions["
            + std::to_string(index) + "]";
        const LinearTensor::Path* product_path = nullptr;
        for (const auto& path : product_zero.paths)
            if (path.i_out == up_path.i_in) {
                if (product_path != nullptr)
                    reject(up_item,
                        "composes an input block that products[0].linear "
                        "writes more than once");
                product_path = &path;
            }
        if (product_path == nullptr)
            reject(up_item,
                "declares an input block that products[0].linear does not "
                "produce; the composed H1 table cannot be formed");
        if (product_path->input_multiplicity != up_path.input_multiplicity
            || product_path->output_multiplicity
                != up_path.input_multiplicity)
            reject(up_item,
                "composes " + std::to_string(product_path->input_multiplicity)
                    + " scalar channels through a "
                    + std::to_string(up_path.input_multiplicity)
                    + "-channel M0 block; the composed H1 block cannot "
                      "replace this linear_up block in place");
        const auto input_l = composed_up.inputs[static_cast<std::size_t>(
            up_path.i_in)].l;
        if (product_zero.inputs[static_cast<std::size_t>(
                product_path->i_in)].l != input_l
            || product_zero.outputs[static_cast<std::size_t>(
                product_path->i_out)].l != input_l)
            reject(up_item,
                "does not pair matching irrep levels with products[0].linear");
        const auto composed = multiply(block_matrix(product_zero, *product_path),
            block_matrix(composed_up, up_path));
        h1_weights.insert(
            h1_weights.end(), composed.values.begin(), composed.values.end());
    }

    // H1_bias: the layer-1 linear_up block that consumes the 0e M0 channels.
    const LinearTensor::Path* up_scalar_path = nullptr;
    for (const auto& path : composed_up.paths)
        if (composed_up.inputs[static_cast<std::size_t>(path.i_in)].l == 0) {
            if (up_scalar_path != nullptr)
                reject(layer_one_item + ".linear_up.instructions",
                    "declares more than one 0e input path; the composed "
                    "H1_bias needs exactly one");
            up_scalar_path = &path;
        }
    if (up_scalar_path == nullptr)
        reject(layer_one_item + ".linear_up.instructions",
            "declares no 0e input path; the composed H1_bias needs one");
    if (up_scalar_path->input_multiplicity != scalar_channels)
        reject(layer_one_item + ".linear_up.irreps_in",
            "must take the " + std::to_string(scalar_channels)
                + " scalar channels of sc0, not "
                + std::to_string(up_scalar_path->input_multiplicity));
    if (composed_up.outputs[static_cast<std::size_t>(
            up_scalar_path->i_out)].l != 0)
        reject(layer_one_item + ".linear_up.irreps_out",
            "does not produce a 0e block from the 0e input");
    const auto up_scalar = block_matrix(composed_up, *up_scalar_path);
    std::vector<double> h1_bias;
    h1_bias.reserve(exported * static_cast<std::size_t>(up_scalar.columns));
    for (const auto& sc0 : sc0_by_species) {
        const auto row = apply_row(sc0, up_scalar);
        h1_bias.insert(h1_bias.end(), row.begin(), row.end());
    }

    // H2 composition: the product-0 linear and the layer-1 skip.
    const auto skip_one = scalar_block(composed_skip,
        layer_one_item + ".skip_tp", scalar_channels, scalar_channels);
    const auto h2_weights_for_m0 = multiply(lin_zero, skip_one);
    const auto h2_weights_for_m1 = scalar_block(product_one,
        "products[1].linear", scalar_channels, scalar_channels);
    std::vector<double> h2_bias;
    h2_bias.reserve(exported * static_cast<std::size_t>(scalar_channels));
    for (const auto& sc0 : sc0_by_species) {
        const auto row = apply_row(sc0, skip_one);
        h2_bias.insert(h2_bias.end(), row.begin(), row.end());
    }

    // Carry each source's matrix separately so the reverse can seed all
    // products directly. H2 = M0 P0 S1 + M1 P1 + sc0 S1. A third interaction
    // reads the middle linear head on H2 and the nonlinear head on
    // H3 = H2 S2 + M2 P2. The order of the skip products matters.
    std::vector<DenseMatrix> sources{h2_weights_for_m0, h2_weights_for_m1};
    DenseMatrix bias{static_cast<long long>(exported), scalar_channels, h2_bias};
    if (depth == 3) {
        const auto middle = load_linear(
            member(readouts[1], "linear", "readouts[1]"), "readouts[1].linear");
        const auto head = scalar_block(
            middle, "readouts[1].linear", scalar_channels, 1);
        const auto from_zero = multiply(sources[0], head);
        auto from_one = multiply(sources[1], head).values;
        const auto from_bias = multiply(bias, head);
        for (std::size_t i = 0; i < q.size(); ++i) {
            q[i] += scale * from_zero.values[i];
            from_one[i] *= scale;
        }
        for (std::size_t i = 0; i < exported; ++i)
            energy_shift[i] += scale * from_bias.values[i];
        result.arrays["layer_1.readout"] = std::move(from_one);
        const auto skip = load_linear(
            member(interactions[2], "skip_tp", "interactions[2]"),
            "interactions[2].skip_tp");
        const auto skip_two = scalar_block(
            skip, "interactions[2].skip_tp", scalar_channels, scalar_channels);
        for (auto& source : sources)
            source = multiply(source, skip_two);
        bias = multiply(bias, skip_two);
        const auto product_two = load_linear(
            member(products[2], "linear", "products[2]"), "products[2].linear");
        sources.push_back(scalar_block(
            product_two, "products[2].linear", scalar_channels, scalar_channels));
    }

    const auto readout_two_linear = scalar_block(readout_one_linear,
        readout_one_item + ".linear_1", scalar_channels, -1);
    const auto readout_two_linear_2 = scalar_block(readout_one_linear_2,
        readout_one_item + ".linear_2", readout_two_linear.columns, 1);
    DenseMatrix readout_two_weights_1;
    readout_two_weights_1.rows = readout_two_linear.columns;
    readout_two_weights_1.columns = readout_two_linear.rows;
    readout_two_weights_1.values.assign(
        static_cast<std::size_t>(
            readout_two_weights_1.rows * readout_two_weights_1.columns),
        0.0);
    for (long long row = 0; row < readout_two_weights_1.rows; ++row)
        for (long long column = 0; column < readout_two_weights_1.columns;
             ++column)
            readout_two_weights_1.values[static_cast<std::size_t>(
                row * readout_two_weights_1.columns + column)] =
                readout_two_linear.values[static_cast<std::size_t>(
                    column * readout_two_linear.columns + row)];
    std::vector<double> readout_two_weights_2(
        static_cast<std::size_t>(readout_two_linear_2.rows), 0.0);
    for (long long hidden = 0; hidden < readout_two_linear_2.rows; ++hidden)
        readout_two_weights_2[static_cast<std::size_t>(hidden)] = scale
            * readout_two_linear_2.values[static_cast<std::size_t>(hidden)];

    // Each source contributes M_i @ (source_i @ W1) to the same
    // pre-activation. The diagnostic arrays carry its transpose.
    for (auto& source : sources)
        source = multiply(readout_two_weights_1, transpose(source));
    std::vector<double> readout_two_b;
    readout_two_b.reserve(
        exported * static_cast<std::size_t>(readout_two_weights_1.rows));
    for (std::size_t species = 0; species < exported; ++species) {
        const auto begin = bias.values.begin()
            + static_cast<std::ptrdiff_t>(species
                * static_cast<std::size_t>(scalar_channels));
        const std::vector<double> species_bias(
            begin, begin + static_cast<std::ptrdiff_t>(scalar_channels));
        const auto row = apply_column(readout_two_weights_1, species_bias);
        readout_two_b.insert(readout_two_b.end(), row.begin(), row.end());
    }

    result.arrays["H1_weights"] = std::move(h1_weights);
    result.arrays["H1_bias"] = std::move(h1_bias);
    result.arrays["H2_weights_for_M0"] = h2_weights_for_m0.values;
    result.arrays["H2_bias"] = std::move(h2_bias);
    result.arrays["H2_weights_for_M1"] = h2_weights_for_m1.values;
    result.arrays["readout_1_weights_for_M0"] = std::move(q);
    result.arrays["readout_2_weights_1"] = readout_two_weights_1.values;
    result.arrays["readout_2_weights_2"] = std::move(readout_two_weights_2);
    result.arrays["readout_2_scale_factor"] = {readout_constant};
    result.arrays["U"] = sources[0].values;
    result.arrays["V"] = sources[1].values;
    if (depth == 3)
        result.arrays["W"] = sources[2].values;
    result.arrays["B"] = std::move(readout_two_b);

    // Each linear head slot holds the accumulated q for that source.
    // The final nonlinear slot holds one transposed matrix per source
    // (`[CN][H]` each), then `B` `[T][H]`, `w2` `[H]` and the bare SiLU
    // constant `c` `[1]`. The named arrays above stay the Python oracle's
    // inputs; this is the same model data serialized once, at reduction time,
    // so no walk ever re-packs the raw linears (weights + biases) instead.
    const long long flat_channels = readout_two_weights_1.columns;
    const long long flat_hidden = readout_two_weights_1.rows;
    result.arrays["layer_0.readout"] =
        result.arrays.at("readout_1_weights_for_M0");
    std::vector<double> flat_readout;
    flat_readout.reserve(static_cast<std::size_t>(
        depth * flat_channels * flat_hidden
        + static_cast<long long>(exported) * flat_hidden
        + (readout_has_mid
            ? flat_hidden * flat_hidden + flat_hidden
            : 0LL)
        + flat_hidden + 1));
    for (const auto& table : sources)
        for (long long channel = 0; channel < flat_channels; ++channel)
            for (long long hidden = 0; hidden < flat_hidden; ++hidden)
                flat_readout.push_back(table.values[static_cast<std::size_t>(
                    hidden * flat_channels + channel)]);
    {
        const auto& values = result.arrays.at("B");
        flat_readout.insert(flat_readout.end(), values.begin(), values.end());
    }
    if (readout_has_mid) {
        flat_readout.insert(flat_readout.end(),
            readout_mid_weights.begin(), readout_mid_weights.end());
        flat_readout.insert(flat_readout.end(),
            readout_mid_bias.begin(), readout_mid_bias.end());
    }
    {
        const auto& values = result.arrays.at("readout_2_weights_2");
        flat_readout.insert(flat_readout.end(), values.begin(), values.end());
    }
    flat_readout.push_back(readout_constant);
    result.arrays["layer_" + std::to_string(depth - 1) + ".readout"] =
        std::move(flat_readout);

    result.source_sha = source_identity(model);
    return result;
}
