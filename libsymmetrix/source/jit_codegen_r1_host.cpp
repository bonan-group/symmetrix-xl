// C++ port of the standard R1 host-plugin generator (M4 Task 2).
//
// Section-by-section mirror of symmetrix/jit_codegen.py:
//   jit_r1_host_plugin_metadata        -> r1_host_plugin_metadata
//   render_jit_r1_host_plugin          -> render_r1_host_plugin
//     _render_row_loaders              -> r1_detail::row_loaders
//     _render_tiled_host_forward_owner -> render_tiled_host_forward_owner
//     _render_tiled_host_source_owner  -> render_tiled_host_source_owner
//     _render_edge_owner               -> r1_detail::edge_owner
//     _render_direct_harmonic_gradient_helper
//                                      -> r1_detail::direct_harmonic_gradient_helper
//     _render_precision_v2_source      -> codegen::convert_precision_v2_source
// row_loaders/edge_owner/... are shared with the device generators (M4 Task
// 3) through jit_codegen_r1_kernels.hpp; the host defaults reproduce this
// call exactly.
// The V1 source is assembled first and then rewritten to the V2 packet names
// and Scalar type by the shared precision transform, exactly as the Python
// entry does: the transform is byte-sensitive about that order (the
// `\bfloat\b` -> Scalar pass runs after the opaque-pointer replacements), so
// the two-stage shape is part of the parity contract, not an implementation
// detail.
//
// Every table below is transcribed verbatim from the Python template text;
// the numeric literals are the upstream precontracted SH constants, never
// recomputed here.

#include "jit_codegen_core.hpp"
#include "jit_codegen_r1_host.hpp"
#include "jit_codegen_r1_kernels.hpp"
#include "jit_generation_version.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::codegen {
namespace r1_detail {

// jit_codegen.py:19-21.
constexpr long long kSourceChannelTile = 32;
constexpr long long kForwardChannelTile = 16;
constexpr long long kSourceReversePrefetchDistance = 2;

long long int_field(const nlohmann::json& object, const char* key)
{
    const auto found = object.find(key);
    if (found == object.end() || !found->is_number_integer())
        throw std::invalid_argument(
            std::string("R1 codegen requires an integer ") + key);
    return found->get<long long>();
}

std::string number(long long value)
{
    return std::to_string(value);
}

// Python repr text of a contract coefficient: ints keep their integral
// spelling, floats the float.__repr__ spelling (so Scalar(1) and Scalar(1.0)
// stay distinct exactly as `f"{coefficient!r}"` renders them).
std::string number_literal(const nlohmann::json& value)
{
    if (value.is_number_integer())
        return std::to_string(value.get<long long>());
    if (value.is_number_unsigned())
        return std::to_string(value.get<unsigned long long>());
    if (value.is_number_float())
        return python_float_repr(value.get<double>());
    throw std::invalid_argument("R1 codegen coefficient must be numeric");
}

std::string join_lines(
    const std::vector<std::string>& blocks, const std::string& separator)
{
    std::string out;
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        if (index)
            out += separator;
        out += blocks[index];
    }
    return out;
}

// jit_codegen._render_row_loaders. path_rows carries the _fixed_weight_path_rows
// shape; the host form (inline, float, dense pointers) is the default, the
// device form passes the GPU packet types, the device qualifier, "Scalar", and
// opaque pointers.
std::string row_loaders(
    const nlohmann::json& path_rows, long long channels,
    long long output_components, const std::string& source_args_type,
    const std::string& edge_args_type, const std::string& qualifier,
    const std::string& scalar_type, bool opaque_pointers)
{
    const std::string output_adjoint =
        scalar_pointer("args->output_adjoint", scalar_type, opaque_pointers);
    std::vector<std::string> loaders;
    for (const auto& rows : path_rows) {
        for (const auto& row : rows) {
            std::string terms;
            for (const auto& term : row.at("terms")) {
                if (!terms.empty())
                    terms += "\n        + ";
                terms += cpp_scalar(
                             number_literal(term.at("coefficient")), scalar_type)
                    + " * " + output_adjoint
                    + "[(static_cast<std::size_t>(receiver) * "
                    + number(output_components) + " + "
                    + number(int_field(term, "lme")) + ") * "
                    + number(channels) + " + channel]";
            }
            const std::string row_index = number(int_field(row, "row"));
            for (const auto& args_type : {source_args_type, edge_args_type}) {
                loaders.push_back(
                    qualifier + " " + scalar_type + " load_row_" + row_index
                    + "(\n"
                    "    const " + args_type + "* args,\n"
                    "    std::int32_t receiver,\n"
                    "    std::int32_t channel)\n"
                    "{\n"
                    "    return " + terms + ";\n"
                    "}");
            }
        }
    }
    return join_lines(loaders, "\n\n");
}

// jit_codegen._render_tiled_host_forward_owner.
std::string render_tiled_host_forward_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long channel_tile)
{
    if (channel_tile <= 0)
        throw std::invalid_argument("host forward channel tile must be positive");
    const std::string args_type = "SymmetrixJitHostR1ForwardArgsV1";
    const std::string scalar_type = "float";
    const std::string harmonics =
        scalar_pointer("args->harmonics_values", scalar_type, false);
    const std::string neighbors =
        scalar_pointer("args->neighbor_features", scalar_type, false);
    const std::string output =
        mutable_scalar_pointer("args->output", scalar_type, false);
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        std::vector<std::string> statements{
            "        for (std::int32_t lane = 0; lane < channel_count; ++lane) {",
            "            const std::int32_t lane_channel = channel + lane;",
            "            const " + scalar_type + " radial_" + number(path_index)
                + " = evaluate_radial(",
            "                args->radial, edge_type, point, "
                + number(path_index) + " * " + number(channels)
                + " + lane_channel);",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            statements.push_back(
                "            const " + scalar_type + " product_" + row_index
                + " = radial_" + number(path_index));
            statements.push_back(
                "                * " + harmonics + "[edge_offset + "
                + number(int_field(row, "lm1")) + "]");
            statements.push_back(
                "                * " + neighbors + "[(source_offset + "
                + number(int_field(row, "lm2")) + ") * " + number(channels)
                + " + lane_channel];");
            for (const auto& term : row.at("terms"))
                statements.push_back(
                    "            values["
                    + number(int_field(term, "lme")) + "][lane] += "
                    + cpp_scalar(number_literal(term.at("coefficient")), scalar_type)
                    + " * product_" + row_index + ";");
        }
        statements.push_back("        }");
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    std::vector<std::string> stores;
    for (long long lme = 0; lme < output_components; ++lme)
        stores.push_back(
            "        " + output + "[(receiver_offset + " + number(lme)
            + ") * " + number(channels)
            + " + lane_channel] = values[" + number(lme) + "][lane];");
    const std::string block_text = join_lines(blocks, "\n");
    const std::string store_text = join_lines(stores, "\n");
    std::string out;
    out += "void r1_forward_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t receiver,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    constexpr std::int32_t channel_tile = " + number(channel_tile) + ";\n";
    out += "    if (channel % channel_tile != 0)\n";
    out += "        return;\n";
    out += "    const std::int32_t channel_count =\n";
    out += "        channel + channel_tile <= " + number(channels)
        + " ? channel_tile : " + number(channels) + " - channel;\n";
    out += "    " + scalar_type + " values[" + number(output_components)
        + "][channel_tile] = {};\n";
    out += "    const std::size_t receiver_offset =\n";
    out += "        static_cast<std::size_t>(receiver) * "
        + number(output_components) + ";\n";
    out += "    const std::int32_t receiver_type =\n";
    out += "        args->type_to_active[args->node_types[receiver]];\n";
    out += "    const std::int32_t edge_begin = args->first_neigh[receiver];\n";
    out += "    const std::int32_t edge_end = edge_begin + args->num_neigh[receiver];\n";
    out += "    for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n";
    out += "        if (!edge_is_active(args->cutoff, args->radius[edge]))\n";
    out += "            continue;\n";
    out += "        const std::int32_t source = args->neigh_indices[edge];\n";
    out += "        const std::size_t edge_offset =\n";
    out += "            static_cast<std::size_t>(edge) * "
        + number(edge_harmonics) + ";\n";
    out += "        const std::size_t source_offset =\n";
    out += "            static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    out += "        const std::int32_t source_type =\n";
    out += "            args->type_to_active[args->neigh_types[edge]];\n";
    out += "        const std::int32_t edge_type = pair_type(\n";
    out += "            receiver_type, source_type,\n";
    out += "            static_cast<std::int32_t>(args->active_type_count));\n";
    out += "        const EvaluationPoint point = evaluation_point(\n";
    out += "            args->radial, args->radius[edge]);\n";
    out += block_text + "\n";
    out += "    }\n";
    out += "    for (std::int32_t lane = 0; lane < channel_count; ++lane) {\n";
    out += "        const std::int32_t lane_channel = channel + lane;\n";
    out += store_text + "\n";
    out += "    }\n";
    out += "}";
    return out;
}

// jit_codegen._render_tiled_host_source_owner.
std::string render_tiled_host_source_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long channel_tile)
{
    if (channel_tile <= 0)
        throw std::invalid_argument("host source channel tile must be positive");
    const std::string args_type = "SymmetrixJitHostR1SourceArgsV1";
    const std::string scalar_type = "float";
    const std::string harmonics =
        scalar_pointer("args->harmonics_values", scalar_type, false);
    const std::string source_adjoint =
        mutable_scalar_pointer("args->source_adjoint", scalar_type, false);
    const std::string output_adjoint =
        scalar_pointer("args->output_adjoint", scalar_type, false);
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        std::vector<std::string> statements{
            "        for (std::int32_t lane = 0; lane < channel_count; ++lane) {",
            "            const std::int32_t lane_channel = channel + lane;",
            "            const " + scalar_type + " radial_" + number(path_index)
                + " = evaluate_radial(",
            "                args->radial, edge_type, point, "
                + number(path_index) + " * " + number(channels)
                + " + lane_channel);",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            const std::string lm2 = number(int_field(row, "lm2"));
            statements.push_back(
                "            const " + scalar_type + " contribution_" + row_index
                + " = radial_" + number(path_index));
            statements.push_back(
                "                * " + harmonics + "[edge_offset + "
                + number(int_field(row, "lm1")) + "]");
            statements.push_back(
                "                * load_row_" + row_index
                + "(args, receiver, lane_channel);");
            statements.push_back("            if constexpr (Compensated) {");
            statements.push_back(
                "                const " + scalar_type + " corrected_"
                + row_index + " = contribution_" + row_index
                + " - compensation[" + lm2 + "][lane];");
            statements.push_back(
                "                const " + scalar_type + " updated_" + row_index
                + " = values[" + lm2 + "][lane] + corrected_" + row_index + ";");
            statements.push_back(
                "                compensation[" + lm2 + "][lane] = (updated_"
                + row_index + " - values[" + lm2 + "][lane]) - corrected_"
                + row_index + ";");
            statements.push_back(
                "                values[" + lm2 + "][lane] = updated_"
                + row_index + ";");
            statements.push_back("            } else {");
            statements.push_back(
                "                values[" + lm2 + "][lane] += contribution_"
                + row_index + ";");
            statements.push_back("            }");
        }
        statements.push_back("        }");
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    std::vector<std::string> stores;
    for (long long lm = 0; lm < source_harmonics; ++lm)
        stores.push_back(
            "        " + source_adjoint + "[(source_offset + " + number(lm)
            + ") * " + number(channels) + " + lane_channel] += values["
            + number(lm) + "][lane];");
    const std::string block_text = join_lines(blocks, "\n");
    const std::string store_text = join_lines(stores, "\n");
    std::string out;
    out += "template <bool Compensated>\n";
    out += "void r1_source_owner_impl(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    constexpr std::int32_t channel_tile = " + number(channel_tile) + ";\n";
    out += "    if (channel % channel_tile != 0)\n";
    out += "        return;\n";
    out += "    const std::int32_t channel_count =\n";
    out += "        channel + channel_tile <= " + number(channels)
        + " ? channel_tile : " + number(channels) + " - channel;\n";
    out += "    const std::size_t source_offset =\n";
    out += "        static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    out += "    " + scalar_type + " values[" + number(source_harmonics)
        + "][channel_tile] = {};\n";
    out += "    " + scalar_type + " compensation[" + number(source_harmonics)
        + "][channel_tile] = {};\n";
    out += "    for (std::int32_t scheduled = args->source_offsets[source];\n";
    out += "         scheduled < args->source_offsets[source + 1]; ++scheduled) {\n";
    out += "        if (scheduled + " + number(kSourceReversePrefetchDistance) + "\n";
    out += "                < args->source_offsets[source + 1]) {\n";
    out += "            const std::int32_t prefetch_edge = args->source_edges[\n";
    out += "                scheduled + " + number(kSourceReversePrefetchDistance) + "];\n";
    out += "            const std::int32_t prefetch_receiver =\n";
    out += "                args->edge_receivers[prefetch_edge];\n";
    out += "            prefetch_read(&" + harmonics + "[\n";
    out += "                static_cast<std::size_t>(prefetch_edge) * "
        + number(edge_harmonics) + "]);\n";
    out += "            prefetch_read(&" + output_adjoint + "[\n";
    out += "                static_cast<std::size_t>(prefetch_receiver)\n";
    out += "                    * " + number(output_components * channels)
        + " + channel]);\n";
    out += "        }\n";
    out += "        const std::int32_t edge = args->source_edges[scheduled];\n";
    out += "        if (!edge_is_active(args->cutoff, args->radius[edge]))\n";
    out += "            continue;\n";
    out += "        const std::size_t edge_offset =\n";
    out += "            static_cast<std::size_t>(edge) * "
        + number(edge_harmonics) + ";\n";
    out += "        const std::int32_t receiver = args->edge_receivers[edge];\n";
    out += "        const std::int32_t receiver_type =\n";
    out += "            args->type_to_active[args->node_types[receiver]];\n";
    out += "        const std::int32_t source_type =\n";
    out += "            args->type_to_active[args->neigh_types[edge]];\n";
    out += "        const std::int32_t edge_type = pair_type(\n";
    out += "            receiver_type, source_type,\n";
    out += "            static_cast<std::int32_t>(args->active_type_count));\n";
    out += "        const EvaluationPoint point = evaluation_point(\n";
    out += "            args->radial, args->radius[edge]);\n";
    out += block_text + "\n";
    out += "    }\n";
    out += "    for (std::int32_t lane = 0; lane < channel_count; ++lane) {\n";
    out += "        const std::int32_t lane_channel = channel + lane;\n";
    out += store_text + "\n";
    out += "    }\n";
    out += "}\n";
    out += "\n";
    out += "void r1_source_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    r1_source_owner_impl<false>(args, source, channel);\n";
    out += "}\n";
    out += "\n";
    out += "void r1_compensated_source_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    r1_source_owner_impl<true>(args, source, channel);\n";
    out += "}";
    return out;
}

// jit_codegen._render_edge_owner.
std::string edge_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    const std::string& args_type, const std::string& qualifier,
    const std::string& scalar_type, bool opaque_pointers)
{
    const std::string neighbors =
        scalar_pointer("args->neighbor_features", scalar_type, opaque_pointers);
    const std::string harmonics =
        scalar_pointer("args->harmonics_values", scalar_type, opaque_pointers);
    const std::string gradient_pointer =
        "static_cast<const " + scalar_type + "*>(args->harmonics_gradients)";
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::string path = number(path_index);
        std::vector<std::string> statements{
            "        {",
            "        " + scalar_type + " radial_value_" + path + " = "
                + scalar_type + "(0);",
            "        " + scalar_type + " radial_derivative_" + path + " = "
                + scalar_type + "(0);",
            "        evaluate_radial(",
            "            args->radial, edge_type, point, " + path + " * "
                + number(channels) + " + channel,",
            "            radial_value_" + path + ", radial_derivative_" + path
                + ");",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            const std::string lm1 = number(int_field(row, "lm1"));
            statements.push_back("        {");
            statements.push_back(
                "        const " + scalar_type + " weighted_" + row_index + " =");
            statements.push_back(
                "            " + neighbors + "[(source_offset + "
                + number(int_field(row, "lm2")) + ") * " + number(channels)
                + " + channel]");
            statements.push_back(
                "            * load_row_" + row_index
                + "(args, receiver, channel);");
            statements.push_back(
                "        const " + scalar_type + " radial_force_" + row_index
                + " = radial_derivative_" + path);
            statements.push_back(
                "            * weighted_" + row_index + " * " + harmonics
                + "[edge_offset + " + lm1 + "];");
            statements.push_back(
                "        const " + scalar_type + " angular_force_" + row_index
                + " = radial_value_" + path + " * weighted_" + row_index + ";");
            statements.push_back(
                "        local_force_x += radial_force_" + row_index
                + " * x_over_r");
            statements.push_back(
                "            + angular_force_" + row_index + " * gradients["
                + lm1 + "];");
            statements.push_back(
                "        local_force_y += radial_force_" + row_index
                + " * y_over_r");
            statements.push_back(
                "            + angular_force_" + row_index + " * gradients["
                + number(edge_harmonics + int_field(row, "lm1")) + "];");
            statements.push_back(
                "        local_force_z += radial_force_" + row_index
                + " * z_over_r");
            statements.push_back(
                "            + angular_force_" + row_index + " * gradients["
                + number(2 * edge_harmonics + int_field(row, "lm1")) + "];");
            statements.push_back("        }");
        }
        statements.push_back("        }");
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    const std::string block_text = join_lines(blocks, "\n");
    std::string out;
    const std::string function_prefix =
        qualifier.empty() ? std::string() : qualifier + " ";
    out += function_prefix + "void r1_edge_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t edge)\n";
    out += "{\n";
    out += "    if (!edge_is_active(args->cutoff, args->radius[edge]))\n";
    out += "        return;\n";
    out += "    const std::int32_t receiver = args->edge_receivers[edge];\n";
    out += "    const std::int32_t source = args->neigh_indices[edge];\n";
    out += "    const std::size_t coordinate_offset =\n";
    out += "        static_cast<std::size_t>(3) * edge;\n";
    out += "    const std::size_t edge_offset =\n";
    out += "        static_cast<std::size_t>(edge) * " + number(edge_harmonics) + ";\n";
    out += "    const std::size_t gradient_offset =\n";
    out += "        static_cast<std::size_t>(3) * edge_offset;\n";
    out += "    const std::size_t source_offset =\n";
    out += "        static_cast<std::size_t>(source) * " + number(source_harmonics) + ";\n";
    out += "    const std::int32_t receiver_type =\n";
    out += "        args->type_to_active[args->node_types[receiver]];\n";
    out += "    const std::int32_t source_type =\n";
    out += "        args->type_to_active[args->neigh_types[edge]];\n";
    out += "    const std::int32_t edge_type = pair_type(\n";
    out += "        receiver_type, source_type,\n";
    out += "        static_cast<std::int32_t>(args->active_type_count));\n";
    out += "    const EvaluationPoint point = evaluation_point(\n";
    out += "        args->radial, args->radius[edge]);\n";
    for (const char* axis : {"x", "y", "z"}) {
        out += "    const " + scalar_type + " " + axis + "_over_r = "
            "args->coordinates_are_unit != 0\n";
        out += "        ? static_cast<" + scalar_type
            + ">(reinterpret_cast<const float*>(args->xyz)[coordinate_offset"
            + (std::string(axis) == "x"
                   ? std::string()
                   : " + " + number(std::string(axis) == "y" ? 1 : 2))
            + "])\n";
        out += "        : static_cast<" + scalar_type
            + ">(reinterpret_cast<const double*>(args->xyz)[coordinate_offset"
            + (std::string(axis) == "x"
                   ? std::string()
                   : " + " + number(std::string(axis) == "y" ? 1 : 2))
            + "] / args->radius[edge]);\n";
    }
    out += "    const " + scalar_type + "* gradients = " + gradient_pointer + ";\n";
    out += "    " + scalar_type + " direct_gradients[3 * "
        + number(edge_harmonics) + "];\n";
    out += "    if (gradients == nullptr) {\n";
    out += "        direct_harmonic_gradients(\n";
    out += "            args->xyz, args->coordinate_scalar_size,\n";
    out += "            args->coordinates_are_unit, coordinate_offset, "
        "args->radius[edge],\n";
    out += "            direct_gradients);\n";
    out += "        gradients = direct_gradients;\n";
    out += "    } else {\n";
    out += "        gradients += gradient_offset;\n";
    out += "    }\n";
    out += "    " + scalar_type + " local_force_x = " + scalar_type + "(0);\n";
    out += "    " + scalar_type + " local_force_y = " + scalar_type + "(0);\n";
    out += "    " + scalar_type + " local_force_z = " + scalar_type + "(0);\n";
    out += "    for (std::int32_t channel = 0; channel < " + number(channels)
        + "; ++channel) {\n";
    out += block_text + "\n";
    out += "    }\n";
    out += "    args->directed_forces[coordinate_offset] -= "
        "static_cast<double>(local_force_x);\n";
    out += "    args->directed_forces[coordinate_offset + 1] -= "
        "static_cast<double>(local_force_y);\n";
    out += "    args->directed_forces[coordinate_offset + 2] -= "
        "static_cast<double>(local_force_z);\n";
    out += "}";
    return out;
}

// jit_codegen._render_direct_harmonic_gradient_helper.
std::string direct_harmonic_gradient_helper(
    const std::string& device_qualifier, long long edge_harmonics,
    const std::string& index_type)
{
    if (edge_harmonics != 1 && edge_harmonics != 4 && edge_harmonics != 9
        && edge_harmonics != 16)
        throw std::invalid_argument(
            "direct harmonic gradients require l_max from 0 through 3");
    const std::string lm = number(edge_harmonics);
    const std::string lm2 = number(2 * edge_harmonics);
    std::string out;
    out += device_qualifier + " void direct_harmonic_gradients(\n";
    out += "    const void* coordinates,\n";
    out += "    unsigned int coordinate_scalar_size,\n";
    out += "    unsigned int coordinates_are_unit,\n";
    out += "    std::size_t coordinate_offset,\n";
    out += "    double radius,\n";
    out += "    Scalar* gradients)\n";
    out += "{\n";
    out += "    Scalar ux;\n";
    out += "    Scalar uy;\n";
    out += "    Scalar uz;\n";
    out += "    if (coordinates_are_unit != 0) {\n";
    out += "        using CoordinateFloat = decltype(0.0f);\n";
    out += "        if (coordinate_scalar_size == sizeof(CoordinateFloat)) {\n";
    out += "            const auto* values = static_cast<const CoordinateFloat*>(coordinates);\n";
    out += "            ux = static_cast<Scalar>(values[coordinate_offset]);\n";
    out += "            uy = static_cast<Scalar>(values[coordinate_offset + 1]);\n";
    out += "            uz = static_cast<Scalar>(values[coordinate_offset + 2]);\n";
    out += "        } else {\n";
    out += "            const auto* values = static_cast<const double*>(coordinates);\n";
    out += "            ux = static_cast<Scalar>(values[coordinate_offset]);\n";
    out += "            uy = static_cast<Scalar>(values[coordinate_offset + 1]);\n";
    out += "            uz = static_cast<Scalar>(values[coordinate_offset + 2]);\n";
    out += "        }\n";
    out += "    } else {\n";
    out += "        const auto* values = static_cast<const double*>(coordinates);\n";
    out += "        const Scalar inverse_radius = Scalar(1)/static_cast<Scalar>(radius);\n";
    out += "        ux = static_cast<Scalar>(values[coordinate_offset])*inverse_radius;\n";
    out += "        uy = static_cast<Scalar>(values[coordinate_offset + 1])*inverse_radius;\n";
    out += "        uz = static_cast<Scalar>(values[coordinate_offset + 2])*inverse_radius;\n";
    out += "    }\n";
    out += "    const Scalar inverse_norm = Scalar(1)/sqrt(ux*ux + uy*uy + uz*uz);\n";
    out += "    const Scalar x = uz*inverse_norm;\n";
    out += "    const Scalar y = ux*inverse_norm;\n";
    out += "    const Scalar z = uy*inverse_norm;\n";
    out += "    const Scalar x2 = x*x;\n";
    out += "    const Scalar y2 = y*y;\n";
    out += "    const Scalar z2 = z*z;\n";
    out += "    Scalar sph[16];\n";
    out += "    Scalar dx[16];\n";
    out += "    Scalar dy[16];\n";
    out += "    Scalar dz[16];\n";
    out += "    sph[0] = Scalar(0.282094791773878);\n";
    out += "    sph[1] = Scalar(0.48860251190292)*y;\n";
    out += "    sph[2] = Scalar(0.48860251190292)*z;\n";
    out += "    sph[3] = Scalar(0.48860251190292)*x;\n";
    out += "    const Scalar l2_tmp = Scalar(2.23606797749979)*x;\n";
    out += "    sph[4] = l2_tmp*sph[1];\n";
    out += "    sph[7] = l2_tmp*sph[2];\n";
    out += "    sph[5] = Scalar(2.23606797749979)*z*sph[1];\n";
    out += "    sph[6] = -Scalar(0.315391565252520)*(x2+y2-Scalar(2)*z2);\n";
    out += "    sph[8] = Scalar(0.54627421529604)*(x2-y2);\n";
    out += "    sph[9] = -Scalar(0.59004358992664)*y*(y2-Scalar(3)*x2);\n";
    out += "    sph[10] = Scalar(2.64575131106459)*z*sph[4];\n";
    out += "    const Scalar l3_tmp =\n";
    out += "        -Scalar(0.457045799464466)*(x2+y2-Scalar(4)*z2);\n";
    out += "    sph[11] = y*l3_tmp;\n";
    out += "    sph[13] = x*l3_tmp;\n";
    out += "    sph[12] = -Scalar(1.49270533036046)*z\n";
    out += "        *(z2-Scalar(2.37799637856361)*sph[6]);\n";
    out += "    sph[14] = Scalar(1.44530572132028)*z*(x2-y2);\n";
    out += "    sph[15] = Scalar(0.59004358992664)*x*(x2-Scalar(3)*y2);\n";
    out += "    dx[0] = dy[0] = dz[0] = Scalar(0);\n";
    out += "    dx[1] = dx[2] = Scalar(0);\n";
    out += "    dx[3] = Scalar(0.48860251190292);\n";
    out += "    dy[1] = Scalar(0.48860251190292);\n";
    out += "    dy[2] = dy[3] = Scalar(0);\n";
    out += "    dz[1] = Scalar(0);\n";
    out += "    dz[2] = Scalar(0.48860251190292);\n";
    out += "    dz[3] = Scalar(0);\n";
    out += "    dx[4] = Scalar(2.23606797749979)*sph[1];\n";
    out += "    dx[5] = Scalar(0);\n";
    out += "    dx[6] = -Scalar(1.29099444873581)*sph[3];\n";
    out += "    dx[7] = Scalar(2.23606797749979)*sph[2];\n";
    out += "    dx[8] = Scalar(2.23606797749979)*sph[3];\n";
    out += "    dy[4] = -Scalar(1.73205080756888)*dx[6];\n";
    out += "    dy[5] = dx[7];\n";
    out += "    dy[6] = -Scalar(0.577350269189626)*dx[4];\n";
    out += "    dy[7] = Scalar(0);\n";
    out += "    dy[8] = -dx[4];\n";
    out += "    dz[4] = dz[8] = Scalar(0);\n";
    out += "    dz[5] = dx[4];\n";
    out += "    dz[6] = Scalar(1.15470053837925)*dx[7];\n";
    out += "    dz[7] = dy[4];\n";
    out += "    dx[9] = Scalar(3.24037034920393)*sph[4];\n";
    out += "    dx[10] = Scalar(2.64575131106459)*sph[5];\n";
    out += "    dx[11] = -Scalar(0.83666002653408)*sph[4];\n";
    out += "    dx[12] = -Scalar(2.04939015319192)*sph[7];\n";
    out += "    dx[13] = Scalar(0.91409159892893)\n";
    out += "        *(y2-z2+Scalar(4.75599275712721)*sph[6]);\n";
    out += "    dx[14] = Scalar(2.64575131106459)*sph[7];\n";
    out += "    dx[15] = Scalar(3.24037034920393)*sph[8];\n";
    out += "    dy[9] = dx[15];\n";
    out += "    dy[10] = dx[14];\n";
    out += "    dy[11] = -Scalar(0.91409159892893)\n";
    out += "        *(y2-z2-Scalar(1.58533091904240)*sph[6]);\n";
    out += "    dy[12] = -Scalar(2.04939015319192)*sph[5];\n";
    out += "    dy[13] = -Scalar(0.83666002653408)*sph[4];\n";
    out += "    dy[14] = -dx[10];\n";
    out += "    dy[15] = -dx[9];\n";
    out += "    dz[9] = Scalar(0);\n";
    out += "    dz[10] = Scalar(2.64575131106459)*sph[4];\n";
    out += "    dz[11] = Scalar(3.34664010613630)*sph[5];\n";
    out += "    dz[12] = Scalar(3.54964786985977)*sph[6];\n";
    out += "    dz[13] = Scalar(3.34664010613630)*sph[7];\n";
    out += "    dz[14] = Scalar(2.64575131106459)*sph[8];\n";
    out += "    dz[15] = Scalar(0);\n";
    out += "    const Scalar scale = Scalar(3.5449077018110318)\n";
    out += "        *inverse_norm/static_cast<Scalar>(radius);\n";
    out += "    for (" + index_type + " lm = 0; lm < " + lm + "; ++lm) {\n";
    out += "        const Scalar radial = dx[lm]*x + dy[lm]*y + dz[lm]*z;\n";
    out += "        const Scalar gx = (dx[lm]-x*radial)*scale;\n";
    out += "        const Scalar gy = (dy[lm]-y*radial)*scale;\n";
    out += "        const Scalar gz = (dz[lm]-z*radial)*scale;\n";
    out += "        gradients[lm] = gy;\n";
    out += "        gradients[" + lm + "+lm] = gz;\n";
    out += "        gradients[" + lm2 + "+lm] = gx;\n";
    out += "    }\n";
    out += "}";
    return out;
}

std::string generation_digest(const std::string& fingerprint)
{
    static const std::string prefix = "sha256:";
    const bool prefixed =
        fingerprint.compare(0, prefix.size(), prefix) == 0;
    return fingerprint.substr(prefixed ? prefix.size() : 0);
}

} // namespace r1_detail

// The host-plugin renderer body reads these internal helpers by their short
// names below; the device renderers reach the same definitions through
// jit_codegen_r1_kernels.hpp.
using r1_detail::kForwardChannelTile;
using r1_detail::kSourceChannelTile;
using r1_detail::number;
using r1_detail::render_tiled_host_forward_owner;
using r1_detail::render_tiled_host_source_owner;

nlohmann::json r1_host_plugin_metadata(
    const nlohmann::json& normalized_contract,
    const std::optional<std::string>& artifact_id,
    const std::string& precision)
{
    const nlohmann::json spec = precision_spec(precision);
    const nlohmann::json groups = contract_groups(normalized_contract);
    const auto& edge_harmonics = normalized_contract.at("edge_harmonics");
    const long long edge_l_max = r1_detail::int_field(edge_harmonics, "l_max");
    if (edge_l_max > 3)
        throw std::invalid_argument(
            "Execution R1 specialization coordinate reverse supports edge "
            "l_max <= 3");
    const std::string generation =
        normalized_contract.at("generation_fingerprint").get<std::string>();
    long long output_components = 0;
    for (const auto& group : groups)
        output_components += group.at(1).get<long long>()
            * group.at(2).get<long long>();
    std::string resolved_id;
    if (artifact_id.has_value() && !artifact_id->empty()) {
        resolved_id = *artifact_id;
    } else {
        resolved_id = "jit-r1-gen"
            + std::to_string(jit_generation_version) + "-"
            + spec.at("suffix").get<std::string>() + "-"
            + r1_detail::generation_digest(generation).substr(0, 16);
    }
    nlohmann::json metadata = nlohmann::json::object();
    metadata["abi"] = "symmetrix.jit.host-plugin/2";
    metadata["abi_version"] = 2;
    metadata["artifact_id"] = resolved_id;
    metadata["contract_fingerprint"] = generation;
    metadata["semantic_fingerprint"] =
        normalized_contract.at("fingerprint").get<std::string>();
    metadata["structure_fingerprint"] =
        normalized_contract.at("structure_fingerprint").get<std::string>();
    metadata["channels"] = r1_detail::int_field(normalized_contract, "channels");
    metadata["embedding"] =
        r1_detail::int_field(normalized_contract, "radial_embedding");
    metadata["edge_l_max"] = edge_l_max;
    metadata["source_l_max"] =
        r1_detail::int_field(normalized_contract.at("source_harmonics"), "l_max");
    metadata["output_components"] = output_components;
    metadata["precision"] = precision;
    metadata["scalar_kind"] = spec.at("scalar_kind");
    metadata["scalar_size"] = spec.at("scalar_size");
    return metadata;
}

std::string render_r1_host_plugin(
    const nlohmann::json& normalized_contract,
    const std::optional<std::string>& artifact_id,
    const std::string& precision,
    const std::string& abi_header)
{
    const nlohmann::json metadata =
        r1_host_plugin_metadata(normalized_contract, artifact_id, precision);
    const nlohmann::json path_rows = fixed_weight_path_rows(normalized_contract);
    const long long channels = metadata.at("channels").get<long long>();
    const long long edge_harmonics =
        (metadata.at("edge_l_max").get<long long>() + 1)
        * (metadata.at("edge_l_max").get<long long>() + 1);
    const long long source_harmonics =
        (metadata.at("source_l_max").get<long long>() + 1)
        * (metadata.at("source_l_max").get<long long>() + 1);
    const long long output_components =
        metadata.at("output_components").get<long long>();
    const std::string row_loaders =
        r1_detail::row_loaders(path_rows, channels, output_components);
    const std::string forward_owner = render_tiled_host_forward_owner(
        path_rows, channels, edge_harmonics, source_harmonics,
        output_components, kForwardChannelTile);
    const std::string source_owner = render_tiled_host_source_owner(
        path_rows, channels, edge_harmonics, source_harmonics,
        output_components, kSourceChannelTile);
    const std::string edge_owner = r1_detail::edge_owner(
        path_rows, channels, edge_harmonics, source_harmonics);

    std::string out;
    out += "// Generated by symmetrix.jit_codegen. Do not edit.\n";
    out += abi_header;
    out += "\n\n#include <cmath>\n";
    out += "#include <cstddef>\n";
    out += "#include <cstdint>\n";
    out += "\n";
    out += "namespace {\n";
    out += "\n";
    out += "struct EvaluationPoint {\n";
    out += "    std::int32_t interval;\n";
    out += "    double x;\n";
    out += "    double xx;\n";
    out += "    double xxx;\n";
    out += "};\n";
    out += "\n";
    out += "inline bool edge_is_active(double cutoff, double radius)\n";
    out += "{\n";
    out += "    return radius < cutoff;\n";
    out += "}\n";
    out += "\n";
    out += "inline EvaluationPoint evaluation_point(\n";
    out += "    const SymmetrixJitHostRadialSplineV1& radial, double radius)\n";
    out += "{\n";
    out += "    std::int32_t interval = static_cast<std::int32_t>(\n";
    out += "        std::floor((radius - radial.x0) / radial.h));\n";
    out += "    double x = radius - radial.x0 - radial.h * interval;\n";
    out += "    if (interval < 0) {\n";
    out += "        interval = 0;\n";
    out += "        x = 0.0;\n";
    out += "    } else if (interval >= static_cast<std::int32_t>(radial.intervals)) {\n";
    out += "        interval = static_cast<std::int32_t>(radial.intervals) - 1;\n";
    out += "        x = radial.h;\n";
    out += "    }\n";
    out += "    const double xx = x * x;\n";
    out += "    return {interval, x, xx, xx * x};\n";
    out += "}\n";
    out += "\n";
    out += "inline std::size_t radial_index(\n";
    out += "    const SymmetrixJitHostRadialSplineV1& radial,\n";
    out += "    std::int32_t edge_type,\n";
    out += "    std::int32_t interval,\n";
    out += "    std::int32_t coefficient,\n";
    out += "    std::int32_t function)\n";
    out += "{\n";
    out += "    return (((static_cast<std::size_t>(edge_type) * radial.intervals + interval)\n";
    out += "        * 4u + coefficient) * radial.functions + function);\n";
    out += "}\n";
    out += "\n";
    out += "inline float evaluate_radial(\n";
    out += "    const SymmetrixJitHostRadialSplineV1& radial,\n";
    out += "    std::int32_t edge_type,\n";
    out += "    const EvaluationPoint& point,\n";
    out += "    std::int32_t function)\n";
    out += "{\n";
    out += "    const float c0 = radial.coefficients[radial_index(radial, edge_type, point.interval, 0, function)];\n";
    out += "    const float c1 = radial.coefficients[radial_index(radial, edge_type, point.interval, 1, function)];\n";
    out += "    const float c2 = radial.coefficients[radial_index(radial, edge_type, point.interval, 2, function)];\n";
    out += "    const float c3 = radial.coefficients[radial_index(radial, edge_type, point.interval, 3, function)];\n";
    out += "    return c0 + c1 * static_cast<float>(point.x)\n";
    out += "        + c2 * static_cast<float>(point.xx)\n";
    out += "        + c3 * static_cast<float>(point.xxx);\n";
    out += "}\n";
    out += "\n";
    out += "inline void evaluate_radial(\n";
    out += "    const SymmetrixJitHostRadialSplineV1& radial,\n";
    out += "    std::int32_t edge_type,\n";
    out += "    const EvaluationPoint& point,\n";
    out += "    std::int32_t function,\n";
    out += "    float& value,\n";
    out += "    float& derivative)\n";
    out += "{\n";
    out += "    const float c0 = radial.coefficients[radial_index(radial, edge_type, point.interval, 0, function)];\n";
    out += "    const float c1 = radial.coefficients[radial_index(radial, edge_type, point.interval, 1, function)];\n";
    out += "    const float c2 = radial.coefficients[radial_index(radial, edge_type, point.interval, 2, function)];\n";
    out += "    const float c3 = radial.coefficients[radial_index(radial, edge_type, point.interval, 3, function)];\n";
    out += "    value = c0 + c1 * static_cast<float>(point.x)\n";
    out += "        + c2 * static_cast<float>(point.xx)\n";
    out += "        + c3 * static_cast<float>(point.xxx);\n";
    out += "    derivative = c1 + c2 * static_cast<float>(2.0 * point.x)\n";
    out += "        + c3 * static_cast<float>(3.0 * point.xx);\n";
    out += "}\n";
    out += "\n";
    out += "inline std::int32_t pair_type(\n";
    out += "    std::int32_t left, std::int32_t right, std::int32_t type_count)\n";
    out += "{\n";
    out += "    return left <= right\n";
    out += "        ? left * (2 * type_count - left - 1) / 2 + right\n";
    out += "        : right * (2 * type_count - right - 1) / 2 + left;\n";
    out += "}\n";
    out += "\n";
    out += "inline void prefetch_read(const void* address) noexcept\n";
    out += "{\n";
    out += "#if defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)\n";
    out += "    __builtin_prefetch(address, 0, 1);\n";
    out += "#else\n";
    out += "    (void)address;\n";
    out += "#endif\n";
    out += "}\n";
    out += "\n";
    out += row_loaders + "\n";
    out += "\n";
    out += r1_detail::direct_harmonic_gradient_helper("inline", edge_harmonics)
        + "\n";
    out += "\n";
    out += forward_owner + "\n";
    out += "\n";
    out += source_owner + "\n";
    out += "\n";
    out += edge_owner + "\n";
    out += "\n";
    out += "const SymmetrixJitHostPluginV1 plugin = {\n";
    out += "    SYMMETRIX_JIT_HOST_PLUGIN_ABI_VERSION,\n";
    out += "    sizeof(SymmetrixJitHostPluginV1),\n";
    out += "    sizeof(void*),\n";
    out += "    SYMMETRIX_JIT_HOST_PLUGIN_BYTE_ORDER,\n";
    out += "    SYMMETRIX_JIT_HOST_R1_FORWARD_OWNER_V1\n";
    out += "        | SYMMETRIX_JIT_HOST_R1_SOURCE_OWNER_V1\n";
    out += "        | SYMMETRIX_JIT_HOST_R1_COMPENSATED_SOURCE_OWNER_V1\n";
    out += "        | SYMMETRIX_JIT_HOST_R1_EDGE_OWNER_V1,\n";
    out += "    0u,\n";
    out += "    " + c_string(metadata.at("abi").get<std::string>()) + ",\n";
    out += "    " + c_string(metadata.at("artifact_id").get<std::string>()) + ",\n";
    out += "    " + c_string(metadata.at("contract_fingerprint").get<std::string>())
        + ",\n";
    out += "    " + c_string(metadata.at("semantic_fingerprint").get<std::string>())
        + ",\n";
    out += "    " + c_string(metadata.at("structure_fingerprint").get<std::string>())
        + ",\n";
    out += "    " + number(channels) + ",\n";
    out += "    " + number(metadata.at("embedding").get<long long>()) + ",\n";
    out += "    " + number(metadata.at("edge_l_max").get<long long>()) + ",\n";
    out += "    " + number(metadata.at("source_l_max").get<long long>()) + ",\n";
    out += "    &r1_forward_owner,\n";
    out += "    &r1_source_owner,\n";
    out += "    &r1_compensated_source_owner,\n";
    out += "    &r1_edge_owner,\n";
    out += "};\n";
    out += "\n";
    out += "} // namespace\n";
    out += "\n";
    out += "extern \"C\" SYMMETRIX_JIT_HOST_PLUGIN_EXPORT\n";
    out += "const SymmetrixJitHostPluginV1* symmetrix_jit_host_plugin_query_v1()\n";
    out += "{\n";
    out += "    return &plugin;\n";
    out += "}\n";
    return convert_precision_v2_source(out, "host", precision);
}

} // namespace symmetrix::codegen
