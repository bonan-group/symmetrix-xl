#include "mh1_l0_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "affine_mlp.hpp"
#include "affine_mlp_kokkos.hpp"
#include "e3nn.hpp"
#include "mh1_model_reduction.hpp"

namespace {

using Matrix = Kokkos::View<double**, Kokkos::LayoutRight>;

struct NamedUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void unavailable(const std::string& reason)
{
    throw NamedUnavailable(reason);
}

void require(bool condition, const std::string& reason)
{
    if (!condition) unavailable("unsupported_shape: " + reason);
}

// The model contains millions of scalar weights. Build a diagnostic path
// only for the first bad value, retaining the array indices on unwind.
bool nonfinite_path(const nlohmann::json& value, std::string& path)
{
    if (value.is_number_float())
        return !std::isfinite(value.get<double>());
    if (value.is_array()) {
        for (std::size_t index = 0; index < value.size(); ++index)
            if (nonfinite_path(value[index], path)) {
                path = "[" + std::to_string(index) + "]" + path;
                return true;
            }
    } else if (value.is_object()) {
        for (auto item = value.begin(); item != value.end(); ++item)
            if (nonfinite_path(item.value(), path)) {
                path = "." + item.key() + path;
                return true;
            }
    }
    return false;
}

Matrix matrix_from_host(const std::vector<double>& values, int rows, int columns)
{
    Matrix result("MH1 L0 preparation matrix", rows, columns);
    auto host = Kokkos::create_mirror_view(result);
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column)
            host(row, column) = values[static_cast<std::size_t>(row) * columns
                + column];
    Kokkos::deep_copy(result, host);
    return result;
}

template<typename View>
auto host_copy(const View& value)
{
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), value);
}

struct RadialPoint {
    std::vector<double> value;
    std::vector<double> derivative;
    double cutoff = 0.0;
    double cutoff_derivative = 0.0;
};

RadialPoint radial_point(
    const nlohmann::json& radial, double cutoff, int source_z, int target_z,
    double distance)
{
    const auto bessel = radial.at("basis").at("weights").at("values")
        .get<std::vector<double>>();
    const double prefactor = radial.at("basis").at("prefactor").get<double>();
    const int degree = radial.at("cutoff").at("p").get<int>();
    const bool embedded_cutoff = radial.at("apply_cutoff").get<bool>();
    const auto& transform = radial.at("distance_transform");
    const bool agnesi = transform.at("type").get<std::string>() == "agnesi";
    require(agnesi || transform.at("type").get<std::string>() == "none",
        "radial distance transform must be none or Agnesi");

    double envelope = 0.0;
    double envelope_derivative = 0.0;
    if (distance < cutoff) {
        const double x = distance / cutoff;
        envelope = 1.0
            - 0.5 * (degree + 1) * (degree + 2) * std::pow(x, degree)
            + degree * (degree + 2) * std::pow(x, degree + 1)
            - 0.5 * degree * (degree + 1) * std::pow(x, degree + 2);
        envelope_derivative = (
            -0.5 * degree * (degree + 1) * (degree + 2)
                * std::pow(x, degree - 1)
            + degree * (degree + 1) * (degree + 2) * std::pow(x, degree)
            - 0.5 * degree * (degree + 1) * (degree + 2)
                * std::pow(x, degree + 1)) / cutoff;
    }

    double transformed = distance;
    double transform_derivative = 1.0;
    if (agnesi) {
        const auto radii = transform.at("covalent_radii").get<std::vector<double>>();
        require(source_z >= 0 && target_z >= 0
                && static_cast<std::size_t>(source_z) < radii.size()
                && static_cast<std::size_t>(target_z) < radii.size(),
            "Agnesi covalent radii do not cover the active pair");
        const double a = transform.at("a").get<double>();
        const double q = transform.at("q").get<double>();
        const double p = transform.at("p").get<double>();
        const double r0 = 0.5 * (radii[source_z] + radii[target_z]);
        require(r0 > 0.0, "Agnesi pair radius must be positive");
        const double ratio = distance / r0;
        const double ratio_power = std::pow(ratio, q - p);
        const double denominator = 1.0 + ratio_power;
        const double g = a * std::pow(ratio, q) / denominator;
        const double dgdx = a * (q * std::pow(ratio, q - 1.0) * denominator
            - (q - p) * std::pow(ratio, 2.0 * q - p - 1.0))
            / (denominator * denominator);
        transformed = 1.0 / (1.0 + g);
        transform_derivative = -dgdx / (r0 * (1.0 + g) * (1.0 + g));
    }

    RadialPoint result;
    result.value.resize(bessel.size());
    result.derivative.resize(bessel.size());
    for (std::size_t index = 0; index < bessel.size(); ++index) {
        const double base = prefactor * std::sin(bessel[index] * transformed)
            / transformed;
        const double base_derivative = prefactor
            * (bessel[index] * std::cos(bessel[index] * transformed) * transformed
                - std::sin(bessel[index] * transformed))
            / (transformed * transformed) * transform_derivative;
        result.value[index] = embedded_cutoff ? base * envelope : base;
        result.derivative[index] = embedded_cutoff
            ? base_derivative * envelope + base * envelope_derivative
            : base_derivative;
    }
    result.cutoff = embedded_cutoff ? 1.0 : envelope;
    result.cutoff_derivative = embedded_cutoff ? 0.0 : envelope_derivative;
    return result;
}

void accumulate_residual(
    const std::vector<double>& design, const std::vector<double>& targets,
    const std::vector<double>& coefficients, int row_begin, int row_end,
    int columns, int outputs, long double& error, long double& reference)
{
    std::vector<double> prediction(outputs);
    for (int row = row_begin; row < row_end; ++row) {
        std::fill(prediction.begin(), prediction.end(), 0.0);
        for (int column = 0; column < columns; ++column) {
            const double x = design[static_cast<std::size_t>(row) * columns + column];
            const auto* weights = coefficients.data()
                + static_cast<std::size_t>(column) * outputs;
            for (int output = 0; output < outputs; ++output)
                prediction[output] += x * weights[output];
        }
        for (int output = 0; output < outputs; ++output) {
            const double expected = targets[static_cast<std::size_t>(row) * outputs
                + output];
            const long double difference = prediction[output] - expected;
            error += difference * difference;
            reference += static_cast<long double>(expected) * expected;
        }
    }
}

void build_q(
    const nlohmann::json& model, const nlohmann::json& interaction,
    const Mh1ReducedModel& reduced, const E3TensorProduct& convolution,
    const E3Linear& linear_1, const std::vector<int>& active,
    const std::vector<double>& final_weight,
    const std::vector<double>& final_bias, int hidden, int basis_width,
    Mh1L0Tables& tables)
{
    const auto& up = reduced.arrays.at("h0_up");
    const auto& linear_weights = reduced.arrays.at("h0.linear_1.weights");
    require(linear_weights.size() == linear_1.weights.size(),
        "reduced linear_1 weight count does not match its descriptor");
    const auto exported = model.at("model_indices").get<std::vector<int>>();
    const std::size_t exported_count = model.at("atomic_numbers").size();
    require(exported_count != 0 && up.size() % exported_count == 0,
        "h0_up has no complete exported rows");
    const int up_width = static_cast<int>(up.size() / exported_count);
    std::vector<int> exported_for_model(model.at("model_atomic_numbers").size(), -1);
    for (std::size_t row = 0; row < exported.size(); ++row) {
        require(exported[row] >= 0
                && static_cast<std::size_t>(exported[row]) < exported_for_model.size(),
            "model_indices contains an out-of-range model index");
        exported_for_model[exported[row]] = static_cast<int>(row);
    }

    int maximum_level = -1;
    for (const auto& block : linear_1.output.blocks)
        maximum_level = std::max(maximum_level, block.l);
    require(maximum_level >= 0, "linear_1 has no output levels");
    tables.level_widths.assign(static_cast<std::size_t>(maximum_level) + 1, 0);
    for (const auto& block : linear_1.output.blocks)
        tables.level_widths[block.l] += block.multiplicity;
    const int source_count = static_cast<int>(active.size());
    const int k0 = source_count * basis_width;
    tables.Q.resize(tables.level_widths.size());
    for (std::size_t level = 0; level < tables.Q.size(); ++level)
        tables.Q[level].assign(static_cast<std::size_t>(k0)
            * tables.level_widths[level], 0.0);

    for (const auto& linear_path : linear_1.instructions) {
        const auto& input = linear_1.input.blocks[linear_path.input_1];
        const auto& output = linear_1.output.blocks[linear_path.output];
        require(input.l == output.l && input.offset < convolution.output.dimension()
                && linear_path.input_1
                    < static_cast<int>(convolution.output.blocks.size()),
            "linear_1 input does not name a convolution output block");
        const auto& convolution_output = convolution.output.blocks[
            linear_path.input_1];
        require(input.l == convolution_output.l
                && input.multiplicity == convolution_output.multiplicity,
            "linear_1 and convolution output blocks disagree");
        int output_column = 0;
        for (const auto& block : linear_1.output.blocks) {
            if (block.offset == output.offset) break;
            if (block.l == output.l) output_column += block.multiplicity;
        }
        bool matched = false;
        for (const auto& radial_path : convolution.instructions) {
            if (radial_path.output != linear_path.input_1) continue;
            matched = true;
            require(radial_path.mode == "uvu" && radial_path.has_weight
                    && radial_path.path_shape.size() == 2
                    && radial_path.path_shape[1] == 1,
                "layer-0 convolution is not tied-channel uvu");
            const int components = 2 * output.l + 1;
            require(radial_path.wigner_shape.size() == 3
                    && radial_path.wigner_shape[0] == 1
                    && radial_path.wigner_shape[1] == components
                    && radial_path.wigner_shape[2] == components,
                "layer-0 convolution has an incompatible Wigner shape");
            const double angular = radial_path.wigner_3j[0];
            for (int edge_component = 0; edge_component < components;
                 ++edge_component)
                for (int output_component = 0; output_component < components;
                     ++output_component) {
                    const double value = radial_path.wigner_3j[
                        edge_component * components + output_component];
                    const double expected = edge_component == output_component
                        ? angular : 0.0;
                    require(std::abs(value - expected) <= 1e-12,
                        "factored Q requires a uniform diagonal Wigner tensor");
                }
            const auto& source_block = convolution.input_1.blocks[
                radial_path.input_1];
            require(source_block.l == 0,
                "layer-0 h0_up radial source must be scalar");
            for (int source_channel = 0;
                 source_channel < source_block.multiplicity; ++source_channel) {
                const int radial = radial_path.weight_offset + source_channel;
                require(radial >= 0 && radial < tables.weight_count,
                    "radial path exceeds the final affine output");
                for (int target_channel = 0;
                     target_channel < output.multiplicity; ++target_channel) {
                    const double reduced_weight = linear_weights[
                        linear_path.weight_offset
                        + source_channel * output.multiplicity + target_channel];
                    for (int compact = 0; compact < source_count; ++compact) {
                        const int exported_row = exported_for_model[active[compact]];
                        require(exported_row >= 0,
                            "active model element has no exported h0_up row");
                        require(source_block.offset + source_channel < up_width,
                            "h0_up row does not cover the radial source path");
                        const double common = up[static_cast<std::size_t>(
                            exported_row) * up_width + source_block.offset
                            + source_channel] * radial_path.path_weight
                            * angular * reduced_weight;
                        for (int column = 0; column < hidden; ++column)
                            tables.Q[output.l][static_cast<std::size_t>(
                                compact * basis_width + column)
                                    * tables.level_widths[output.l]
                                + output_column + target_channel]
                                += common * final_weight[static_cast<std::size_t>(
                                    radial) * hidden + column];
                        tables.Q[output.l][static_cast<std::size_t>(
                            compact * basis_width + hidden)
                                * tables.level_widths[output.l]
                            + output_column + target_channel]
                            += common * final_bias[radial];
                    }
                }
            }
        }
        require(matched, "linear_1 input block has no radial path descriptor");
    }
    tables.Q_transpose.resize(tables.Q.size());
    for (std::size_t level = 0; level < tables.Q.size(); ++level) {
        const int width = tables.level_widths[level];
        tables.Q_transpose[level].resize(tables.Q[level].size());
        for (int row = 0; row < k0; ++row)
            for (int column = 0; column < width; ++column)
                tables.Q_transpose[level][static_cast<std::size_t>(column) * k0
                    + row] = tables.Q[level][static_cast<std::size_t>(row) * width
                        + column];
    }
}

Mh1L0TablePreparation prepare_impl(
    const nlohmann::json& model, const std::vector<int>& active,
    const Mh1ReducedModel* reduced)
{
    std::string path;
    if (nonfinite_path(model, path))
        unavailable("nonfinite_model_value: model" + path);
    require(!active.empty(), "active model set must not be empty");
    const auto model_atomic_numbers = model.at("model_atomic_numbers")
        .get<std::vector<int>>();
    for (std::size_t index = 0; index < active.size(); ++index) {
        require(active[index] >= 0
                && static_cast<std::size_t>(active[index]) < model_atomic_numbers.size(),
            "active model index is outside the model domain");
        for (std::size_t previous = 0; previous < index; ++previous)
            require(active[previous] != active[index],
                "active model indices must be unique");
    }

    const auto& interaction = model.at("interactions").at(0);
    const auto& radial = model.at("radial_embedding");
    const int radial_size = radial.at("basis").at("weights").at("values").size();
    AffineMLPKokkosT<double> conditioned(interaction.at("conv_tp_weights"));
    AffineMLP conditioned_host(interaction.at("conv_tp_weights"));
    AffineMLP density_host(interaction.at("density_fn"));
    require(conditioned.supports_final_linear_factorization(radial_size),
        "layer-0 conv_tp_weights does not support conditioned final-linear factoring");
    require(conditioned_host.supports_conditioned_input(radial_size)
            && density_host.supports_conditioned_input(radial_size)
            && density_host.output_size() == 1,
        "conditioned radial or density input is unsupported");

    Mh1L0Tables tables;
    tables.active_type_count = static_cast<int>(active.size());
    tables.hidden_width = conditioned.prefix_output_size(radial_size);
    tables.weight_count = conditioned.output_size();
    const int required_columns = tables.hidden_width + 1;
    if (required_columns > 96)
        unavailable("nb_above_96: NB=" + std::to_string(required_columns)
            + " before padding exceeds 96");
    tables.basis_width = ((required_columns + 31) / 32) * 32;
    const int nodes = radial.value("num_spline_points", 256);
    require(nodes >= 4, "radial spline requires at least four nodes");
    tables.interval_count = nodes - 1;
    tables.x0 = 1.0e-12;
    const double cutoff = radial.at("cutoff").at("r_max").get<double>();
    require(cutoff > tables.x0, "radial cutoff must exceed spline x0");
    tables.h = (cutoff - tables.x0) / tables.interval_count;
    tables.sorted_active_model_indices = active;
    tables.model_index_to_compact.assign(model_atomic_numbers.size(), -1);
    for (std::size_t index = 0; index < active.size(); ++index)
        tables.model_index_to_compact[active[index]] = static_cast<int>(index);
    tables.grid.resize(nodes);
    for (int node = 0; node < nodes; ++node)
        tables.grid[node] = tables.x0 + tables.h * node;

    E3Linear source_linear(interaction.at("source_embedding"));
    E3Linear target_linear(interaction.at("target_embedding"));
    E3TensorProduct convolution(interaction.at("conv_tp"));
    E3Linear linear_1(interaction.at("linear_1"));
    require(convolution.weight_numel == tables.weight_count,
        "convolution path weights and conditioned MLP outputs differ");
    require(source_linear.input_dimension()
            == static_cast<int>(model_atomic_numbers.size())
            && target_linear.input_dimension()
                == static_cast<int>(model_atomic_numbers.size()),
        "conditioning embeddings do not span the model element domain");
    const int first_width = interaction.at("conv_tp_weights").at("layers").at(0)
        .at("weight").at("shape").at(0).get<int>();
    const int target_offset = radial_size + source_linear.output_dimension();

    auto final_weight_view = host_copy(
        conditioned.final_linear_weight(radial_size));
    auto final_bias_view = host_copy(conditioned.final_linear_bias());
    require(final_weight_view.extent_int(0) == tables.weight_count
            && final_weight_view.extent_int(1) == tables.hidden_width
            && final_bias_view.extent_int(0) == tables.weight_count,
        "final affine dimensions are inconsistent");
    std::vector<double> final_weight(
        static_cast<std::size_t>(tables.weight_count) * tables.hidden_width);
    std::vector<double> final_bias(tables.weight_count);
    for (int output = 0; output < tables.weight_count; ++output) {
        final_bias[output] = final_bias_view(output);
        for (int hidden = 0; hidden < tables.hidden_width; ++hidden)
            final_weight[static_cast<std::size_t>(output) * tables.hidden_width
                + hidden] = final_weight_view(output, hidden);
    }

    const int functions = tables.basis_width + 1;
    std::vector<double> nodal_values(static_cast<std::size_t>(nodes) * functions);
    std::vector<double> nodal_derivatives(nodal_values.size());
    tables.basis.assign(static_cast<std::size_t>(tables.active_type_count)
        * tables.active_type_count * tables.interval_count * 4 * functions, 0.0);
    long double value_error = 0.0, value_reference = 0.0;
    long double derivative_error = 0.0, derivative_reference = 0.0;
    long double affine_error = 0.0, affine_reference = 0.0;
    const auto normalized = [](long double error, long double reference) {
        return std::sqrt(static_cast<double>(error / std::max(
            reference, std::numeric_limits<long double>::min())));
    };
    double worst_value_pair = -1.0, worst_derivative_pair = -1.0;
    double worst_affine_pair = -1.0;
    int worst_value_source = -1, worst_value_target = -1;
    int worst_derivative_source = -1, worst_derivative_target = -1;
    int worst_affine_source = -1, worst_affine_target = -1;

    for (int source = 0; source < tables.active_type_count; ++source) {
        std::vector<double> source_one_hot(model_atomic_numbers.size(), 0.0);
        source_one_hot[active[source]] = 1.0;
        const auto source_value = source_linear.evaluate(source_one_hot);
        const auto convolution_source = conditioned_host.first_layer_contribution(
            radial_size, source_value);
        const auto density_source = density_host.first_layer_contribution(
            radial_size, source_value);
        for (int target = 0; target < tables.active_type_count; ++target) {
            std::vector<double> target_one_hot(model_atomic_numbers.size(), 0.0);
            target_one_hot[active[target]] = 1.0;
            const auto target_value = target_linear.evaluate(target_one_hot);
            const auto convolution_target = conditioned_host.first_layer_contribution(
                target_offset, target_value);
            const auto density_target = density_host.first_layer_contribution(
                target_offset, target_value);
            std::vector<double> row_contributions(first_width);
            for (int row = 0; row < first_width; ++row)
                row_contributions[row] = convolution_source[row]
                    + convolution_target[row];

            std::vector<double> radial_values(static_cast<std::size_t>(nodes)
                * radial_size);
            std::vector<double> radial_derivatives(radial_values.size());
            std::vector<double> design(static_cast<std::size_t>(2 * nodes)
                * required_columns);
            std::vector<double> targets(static_cast<std::size_t>(2 * nodes)
                * tables.weight_count);
            std::vector<double> cutoff_values(nodes);
            std::vector<double> cutoff_derivatives(nodes);
            const int source_z = model_atomic_numbers[active[source]];
            const int target_z = model_atomic_numbers[active[target]];
            for (int node = 0; node < nodes; ++node) {
                const auto point = radial_point(radial, cutoff, source_z, target_z,
                    tables.grid[node]);
                cutoff_values[node] = point.cutoff;
                cutoff_derivatives[node] = point.cutoff_derivative;
                for (int index = 0; index < radial_size; ++index) {
                    radial_values[static_cast<std::size_t>(node) * radial_size
                        + index] = point.value[index];
                    radial_derivatives[static_cast<std::size_t>(node) * radial_size
                        + index] = point.derivative[index];
                }
                std::vector<double> output, output_derivative;
                conditioned_host.evaluate_conditioned_with_directional_derivative(
                    point.value, point.derivative, convolution_source,
                    convolution_target, output, output_derivative);
                for (int output_index = 0; output_index < tables.weight_count;
                     ++output_index) {
                    targets[static_cast<std::size_t>(node) * tables.weight_count
                        + output_index] = output[output_index] * point.cutoff;
                    targets[static_cast<std::size_t>(nodes + node)
                        * tables.weight_count + output_index]
                        = output_derivative[output_index] * point.cutoff
                            + output[output_index] * point.cutoff_derivative;
                }
                std::vector<double> density, density_derivative;
                density_host.evaluate_conditioned_with_directional_derivative(
                    point.value, point.derivative, density_source, density_target,
                    density, density_derivative);
                const double density_base = std::tanh(density[0] * density[0]);
                const double density_base_derivative = (1.0 - density_base
                    * density_base) * 2.0 * density[0] * density_derivative[0];
                nodal_values[static_cast<std::size_t>(node) * functions
                    + tables.basis_width] = density_base * point.cutoff;
                nodal_derivatives[static_cast<std::size_t>(node) * functions
                    + tables.basis_width] = density_base_derivative * point.cutoff
                        + density_base * point.cutoff_derivative;
            }

            auto input = matrix_from_host(radial_values, nodes, radial_size);
            Matrix contributions("MH1 L0 conditioned contributions", nodes,
                first_width);
            auto contributions_host = Kokkos::create_mirror_view(contributions);
            for (int node = 0; node < nodes; ++node)
                for (int row = 0; row < first_width; ++row)
                    contributions_host(node, row) = row_contributions[row];
            Kokkos::deep_copy(contributions, contributions_host);
            Matrix prefix("MH1 L0 conditioned prefix", nodes, tables.hidden_width);
            conditioned.evaluate_conditioned_prefix(input, contributions, prefix);
            const auto prefix_host = host_copy(prefix);

            Matrix prefix_adjoint("MH1 L0 prefix adjoint", nodes,
                tables.hidden_width);
            Matrix input_adjoint("MH1 L0 radial adjoint", nodes, radial_size);
            for (int hidden = 0; hidden < tables.hidden_width; ++hidden) {
                auto adjoint_host = Kokkos::create_mirror_view(prefix_adjoint);
                for (int node = 0; node < nodes; ++node)
                    for (int column = 0; column < tables.hidden_width; ++column)
                        adjoint_host(node, column) = column == hidden ? 1.0 : 0.0;
                Kokkos::deep_copy(prefix_adjoint, adjoint_host);
                conditioned.reverse_prefix_from_tape(prefix_adjoint, input_adjoint);
                const auto input_adjoint_host = host_copy(input_adjoint);
                for (int node = 0; node < nodes; ++node) {
                    double derivative = 0.0;
                    for (int radial_index = 0; radial_index < radial_size;
                         ++radial_index)
                        derivative += input_adjoint_host(node, radial_index)
                            * radial_derivatives[static_cast<std::size_t>(node)
                                * radial_size + radial_index];
                    const double prefix_value = prefix_host(node, hidden);
                    design[static_cast<std::size_t>(node) * required_columns
                        + hidden] = prefix_value * cutoff_values[node];
                    design[static_cast<std::size_t>(nodes + node)
                        * required_columns + hidden]
                        = derivative * cutoff_values[node]
                            + prefix_value * cutoff_derivatives[node];
                }
            }
            for (int node = 0; node < nodes; ++node) {
                design[static_cast<std::size_t>(node) * required_columns
                    + tables.hidden_width] = cutoff_values[node];
                design[static_cast<std::size_t>(nodes + node) * required_columns
                    + tables.hidden_width] = cutoff_derivatives[node];
                for (int column = 0; column < required_columns; ++column) {
                    nodal_values[static_cast<std::size_t>(node) * functions + column]
                        = design[static_cast<std::size_t>(node) * required_columns
                            + column];
                    nodal_derivatives[static_cast<std::size_t>(node) * functions
                        + column] = design[static_cast<std::size_t>(nodes + node)
                            * required_columns + column];
                }
            }

            // The tables store per-node conditioned-prefix and density spline
            // functions, and Q applies the final affine map to them. That map
            // is known exactly; recovering it through a free least-squares
            // solve is ill-posed. For the official checkpoint the node design
            // is numerically rank-deficient (condition ~1e17) even though
            // design * [final_weight; final_bias] reproduces the targets, so
            // the solve's null-space noise destroys the affine identity.
            // Evaluate the identity directly with the known coefficients.
            std::vector<double> affine(static_cast<std::size_t>(required_columns)
                * tables.weight_count);
            for (int column = 0; column < required_columns; ++column) {
                for (int output = 0; output < tables.weight_count; ++output) {
                    affine[static_cast<std::size_t>(column)
                        * tables.weight_count + output]
                        = column < tables.hidden_width
                        ? final_weight[static_cast<std::size_t>(output)
                            * tables.hidden_width + column]
                        : final_bias[output];
                }
            }
            long double pair_value_error = 0.0, pair_value_reference = 0.0;
            long double pair_derivative_error = 0.0;
            long double pair_derivative_reference = 0.0;
            long double pair_affine_reference = 0.0;
            accumulate_residual(design, targets, affine, 0, nodes,
                required_columns, tables.weight_count, pair_value_error,
                pair_value_reference);
            accumulate_residual(design, targets, affine, nodes, 2 * nodes,
                required_columns, tables.weight_count, pair_derivative_error,
                pair_derivative_reference);
            for (const double expected : affine)
                pair_affine_reference += static_cast<long double>(expected)
                    * expected;
            value_error += pair_value_error;
            value_reference += pair_value_reference;
            derivative_error += pair_derivative_error;
            derivative_reference += pair_derivative_reference;
            affine_reference += pair_affine_reference;
            const double pair_value = normalized(
                pair_value_error, pair_value_reference);
            const double pair_derivative = normalized(
                pair_derivative_error, pair_derivative_reference);
            // The coefficients are the final affine weights by construction,
            // so the affine residual has no fitting error left to report.
            const double pair_affine = normalized(0.0L, pair_affine_reference);
            if (pair_value > worst_value_pair) {
                worst_value_pair = pair_value;
                worst_value_source = source;
                worst_value_target = target;
            }
            if (pair_derivative > worst_derivative_pair) {
                worst_derivative_pair = pair_derivative;
                worst_derivative_source = source;
                worst_derivative_target = target;
            }
            if (pair_affine > worst_affine_pair) {
                worst_affine_pair = pair_affine;
                worst_affine_source = source;
                worst_affine_target = target;
            }

            for (int interval = 0; interval < tables.interval_count; ++interval) {
                for (int order = 0; order < 4; ++order) {
                    for (int function = 0; function < functions; ++function) {
                        const auto at = [&](int node) {
                            return nodal_values[static_cast<std::size_t>(node)
                                * functions + function];
                        };
                        const auto derivative_at = [&](int node) {
                            return nodal_derivatives[static_cast<std::size_t>(node)
                                * functions + function];
                        };
                        double coefficient = 0.0;
                        if (order == 0) coefficient = at(interval);
                        if (order == 1) coefficient = derivative_at(interval);
                        if (order == 2) coefficient = (-3.0 * at(interval)
                            - 2.0 * tables.h * derivative_at(interval)
                            + 3.0 * at(interval + 1)
                            - tables.h * derivative_at(interval + 1))
                            / (tables.h * tables.h);
                        if (order == 3) coefficient = (2.0 * at(interval)
                            + tables.h * derivative_at(interval)
                            - 2.0 * at(interval + 1)
                            + tables.h * derivative_at(interval + 1))
                            / (tables.h * tables.h * tables.h);
                        const std::size_t index = (((static_cast<std::size_t>(source)
                            * tables.active_type_count + target)
                            * tables.interval_count + interval) * 4 + order)
                            * functions + function;
                        tables.basis[index] = coefficient;
                    }
                }
            }
        }
    }

    tables.proof_value_residual = normalized(value_error, value_reference);
    tables.proof_derivative_residual = normalized(
        derivative_error, derivative_reference);
    tables.proof_final_affine_residual = normalized(affine_error, affine_reference);
    if (!(tables.proof_value_residual <= 1.0e-10)
        || !(tables.proof_derivative_residual <= 1.0e-10)
        || !(tables.proof_final_affine_residual <= 1.0e-10)) {
        const auto residual = [](double value) {
            std::ostringstream text;
            text << std::scientific << std::setprecision(6) << value;
            return text.str();
        };
        const auto pair = [&tables](int source, int target) {
            if (source < 0 || target < 0) return std::string("(none)");
            return "(" + std::to_string(
                tables.sorted_active_model_indices[source])
                + "," + std::to_string(
                    tables.sorted_active_model_indices[target]) + ")";
        };
        unavailable("proof_failed: value, derivative, or final affine residual"
            " exceeds 1e-10 [value=" + residual(tables.proof_value_residual)
            + " max pair " + pair(worst_value_source, worst_value_target)
            + "; derivative=" + residual(tables.proof_derivative_residual)
            + " max pair " + pair(worst_derivative_source, worst_derivative_target)
            + "; final_affine=" + residual(tables.proof_final_affine_residual)
            + " max pair " + pair(worst_affine_source, worst_affine_target) + "]");
    }
    for (double value : tables.basis)
        if (!std::isfinite(value))
            unavailable("nonfinite_table_value: basis spline coefficient");

    std::optional<Mh1ReducedModel> local_reduction;
    if (!reduced)
        reduced = &local_reduction.emplace(reduce_mh1_model(model));
    build_q(model, interaction, *reduced, convolution, linear_1, active,
        final_weight, final_bias, tables.hidden_width, tables.basis_width, tables);
    for (const auto& level : tables.Q)
        for (double value : level)
            if (!std::isfinite(value))
                unavailable("nonfinite_table_value: Q projection");
    return {std::move(tables), {}};
}

} // namespace

Mh1L0Source make_mh1_l0_source(nlohmann::json model, Mh1ReducedModel reduced)
{
    Mh1L0Source source;
    // Check the entire input before dropping the unrelated model tensors.
    std::string path;
    if (nonfinite_path(model, path)) {
        source.unavailable_reason = "nonfinite_model_value: model" + path;
        return source;
    }
    for (const auto* name : {"model_atomic_numbers", "atomic_numbers",
             "model_indices", "radial_embedding"})
        if (model.contains(name))
            source.model[name] = std::move(model.at(name));
    // Both layers need the conditioned radial networks. Only the L0 proof
    // needs the convolution descriptor and the post-convolution linear map.
    if (model.contains("interactions") && model.at("interactions").is_array()) {
        auto& layers = model.at("interactions");
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto& layer = layers.at(i);
            auto& retained = source.model["interactions"][i];
            for (const auto* name : {"conv_tp_weights", "density_fn",
                     "source_embedding", "target_embedding"})
                if (layer.contains(name))
                    retained[name] = std::move(layer.at(name));
            if (i == 0)
                for (const auto* name : {"conv_tp", "linear_1"})
                    if (layer.contains(name))
                        retained[name] = std::move(layer.at(name));
        }
    }
    source.reduced.source_sha = reduced.source_sha;
    for (const auto* name : {"h0_up", "h0.linear_1.weights"})
        if (auto entry = reduced.arrays.extract(name); !entry.empty())
            source.reduced.arrays.insert(std::move(entry));
    return source;
}

Mh1L0TablePreparation prepare_mh1_l0_tables(
    const nlohmann::json& model,
    const std::vector<int>& sorted_active_model_indices,
    const Mh1ReducedModel* reduced)
{
    try {
        return prepare_impl(model, sorted_active_model_indices, reduced);
    } catch (const NamedUnavailable& error) {
        return {std::nullopt, error.what()};
    } catch (const std::bad_alloc&) {
        return {std::nullopt, "allocation_failure: MH1 layer-0 table preparation"};
    } catch (const std::exception& error) {
        return {std::nullopt, "unsupported_model: " + std::string(error.what())};
    }
}

std::size_t mh1_l0_table_bytes(const Mh1L0Tables& tables)
{
    std::size_t bytes = sizeof(Mh1L0Tables);
    const auto add = [&bytes](std::size_t count, std::size_t width) {
        if (count > (std::numeric_limits<std::size_t>::max() - bytes) / width)
            throw std::overflow_error("MH1 layer-0 cache byte accounting overflows");
        bytes += count * width;
    };
    add(tables.sorted_active_model_indices.size(), sizeof(int));
    add(tables.model_index_to_compact.size(), sizeof(int));
    add(tables.level_widths.size(), sizeof(int));
    add(tables.grid.size(), sizeof(double));
    add(tables.basis.size(), sizeof(double));
    for (const auto* levels : {&tables.Q, &tables.Q_transpose}) {
        add(levels->size(), sizeof(std::vector<double>));
        for (const auto& level : *levels) add(level.size(), sizeof(double));
    }
    return bytes;
}

Mh1L0TableCache& mh1_l0_table_cache()
{
    static Mh1L0TableCache cache;
    return cache;
}

std::shared_ptr<Mh1L0CacheEntry> Mh1L0TableCache::find(
    const Mh1L0CacheKey& key)
{
    std::lock_guard lock(mutex_);
    const auto found = std::find_if(entries_.begin(), entries_.end(),
        [&key](const auto& entry) { return entry->key == key; });
    if (found == entries_.end()) {
        ++misses_;
        return nullptr;
    }
    ++hits_;
    entries_.splice(entries_.begin(), entries_, found);
    return *found;
}

std::shared_ptr<Mh1L0CacheEntry> Mh1L0TableCache::insert(
    const Mh1L0CacheKey& key, std::shared_ptr<const Mh1L0Tables> tables)
{
    if (!tables) throw std::invalid_argument("cannot cache null MH1 layer-0 tables");
    std::lock_guard lock(mutex_);
    if (const auto found = std::find_if(entries_.begin(), entries_.end(),
            [&key](const auto& entry) { return entry->key == key; });
        found != entries_.end()) {
        entries_.splice(entries_.begin(), entries_, found);
        return *found;
    }
    auto entry = std::make_shared<Mh1L0CacheEntry>();
    entry->key = key;
    entry->tables = std::move(tables);
    entry->bytes = mh1_l0_table_bytes(*entry->tables);
    const auto mapping_bytes = [&entry](const auto& values) {
        if (values.size() > (std::numeric_limits<std::size_t>::max()
                - entry->bytes) / sizeof(int))
            throw std::overflow_error("MH1 layer-0 cache key bytes overflow");
        entry->bytes += values.size() * sizeof(int);
    };
    mapping_bytes(key.local_to_model);
    mapping_bytes(key.sorted_active_model_indices);
    entries_.push_front(entry);
    bytes_ += entry->bytes;
    ++preparations_;
    evict_locked();
    return entry;
}

void Mh1L0TableCache::acquire(
    const std::shared_ptr<Mh1L0CacheEntry>& entry)
{
    if (!entry) throw std::invalid_argument("cannot pin a null MH1 layer-0 entry");
    std::lock_guard lock(mutex_);
    ++entry->in_use;
}

void Mh1L0TableCache::release(
    const std::shared_ptr<Mh1L0CacheEntry>& entry)
{
    if (!entry) throw std::invalid_argument("cannot unpin a null MH1 layer-0 entry");
    std::lock_guard lock(mutex_);
    --entry->in_use;
}

void Mh1L0TableCache::evict()
{
    std::lock_guard lock(mutex_);
    evict_locked();
}

void Mh1L0TableCache::evict_locked()
{
    while (entries_.size() > max_entries_ || bytes_ > max_bytes_) {
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            // The list's owner is the only unpinned owner. External prepared
            // selections and active calls therefore survive every trim.
            if (it->use_count() == 1 && (*it)->in_use == 0) victim = it;
        }
        if (victim == entries_.end()) break;
        bytes_ -= (*victim)->bytes;
        entries_.erase(victim);
        ++evictions_;
    }
}

void Mh1L0TableCache::evict_for_testing()
{
    std::lock_guard lock(mutex_);
    test_cache_only_eviction_observed_ = false;
    test_cache_only_eviction_in_use_ = 0;
    test_cache_only_eviction_entries_ = 0;
    test_cache_only_eviction_delta_ = 0;
    Mh1L0CacheEntry* cache_only = nullptr;
    for (auto& entry : entries_) {
        if (entry.use_count() == 1 && entry->in_use == 0) {
            cache_only = entry.get();
            break;
        }
    }
    if (cache_only) {
        ++cache_only->in_use;
        const auto before = evictions_;
        evict_locked();
        test_cache_only_eviction_observed_ = true;
        test_cache_only_eviction_in_use_ = cache_only->in_use;
        test_cache_only_eviction_entries_ = entries_.size();
        test_cache_only_eviction_delta_ = evictions_ - before;
        --cache_only->in_use;
    }
    evict_locked();
}

void Mh1L0TableCache::configure(
    const std::size_t max_entries, const std::size_t max_bytes,
    const bool clear)
{
    if (max_entries == 0) throw std::invalid_argument("MH1 L0 cache needs one entry");
    std::lock_guard lock(mutex_);
    max_entries_ = max_entries;
    max_bytes_ = max_bytes;
    if (clear) {
        entries_.clear();
        bytes_ = 0;
        hits_ = misses_ = preparations_ = evictions_ = 0;
    }
    evict_locked();
}

Mh1L0CacheDiagnostics Mh1L0TableCache::diagnostics() const
{
    std::lock_guard lock(mutex_);
    Mh1L0CacheDiagnostics result;
    result.hits = hits_;
    result.misses = misses_;
    result.preparations = preparations_;
    result.entries = entries_.size();
    result.bytes = bytes_;
    result.evictions = evictions_;
    result.max_entries = max_entries_;
    result.max_bytes = max_bytes_;
    result.test_cache_only_eviction_observed =
        test_cache_only_eviction_observed_;
    result.test_cache_only_eviction_in_use = test_cache_only_eviction_in_use_;
    result.test_cache_only_eviction_entries = test_cache_only_eviction_entries_;
    result.test_cache_only_eviction_delta = test_cache_only_eviction_delta_;
    for (const auto& entry : entries_) result.in_use += entry->in_use;
    return result;
}
