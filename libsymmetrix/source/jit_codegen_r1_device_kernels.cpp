// Device kernel-body renderers for the standard R1 CUDA/HIP artifacts
// (M4 Task 3). Section-by-section mirror of symmetrix/jit_codegen.py:
//   _render_gpu_spline_helpers          -> gpu_spline_helpers
//   _render_forward_owner               -> forward_owner
//   _render_source_owner                -> source_owner
//   _render_wave_edge_owner             -> wave_edge_owner
//   _render_r1_edge_kernel              -> r1_edge_kernel
//   _render_r1_fused_reverse_kernel     -> r1_fused_reverse_kernel
//   _render_r1_plugin_descriptor        -> r1_plugin_descriptor
//   _render_tiled_forward_kernel        -> tiled_forward_kernel
//   _render_projected_forward_kernel    -> projected_forward_kernel
//   _render_projected_reverse_kernel    -> projected_reverse_kernel
//   _render_prepared_r1_reverse_kernel  -> prepared_r1_reverse_kernel
// The artifact assembly itself (and the metadata) lives in
// jit_codegen_r1_device.cpp.
//
// Only the surface the artifact renderer exercises is ported: the Python
// fused-reverse arm for prepared reverse-edge staging is unreachable from
// every caller (the V3 packet renders through prepared_r1_reverse_kernel),
// and the ordered-pair/density/mask/tiled-host switches are never set by the
// device path, so they are not restated here.

#include "jit_codegen_core.hpp"
#include "jit_codegen_r1_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::codegen::r1_detail {
namespace {

// A path's rows grouped by lm1, insertion-ordered like the Python dict the
// harmonic-band renderer iterates.
using RowsByLm1 = std::vector<std::pair<long long, std::vector<nlohmann::json>>>;

RowsByLm1 group_by_lm1(const nlohmann::json& rows)
{
    RowsByLm1 grouped;
    for (const auto& row : rows) {
        const long long lm1 = int_field(row, "lm1");
        auto found = std::find_if(
            grouped.begin(), grouped.end(),
            [lm1](const auto& entry) { return entry.first == lm1; });
        if (found == grouped.end()) {
            grouped.emplace_back(lm1, std::vector<nlohmann::json>{row});
        } else {
            found->second.push_back(row);
        }
    }
    return grouped;
}

std::vector<long long> sorted_lm1(const nlohmann::json& rows)
{
    std::set<long long> seen;
    for (const auto& row : rows)
        seen.insert(int_field(row, "lm1"));
    return {seen.begin(), seen.end()};
}

std::vector<long long> used_lm2(const nlohmann::json& path_rows)
{
    std::set<long long> seen;
    for (const auto& rows : path_rows)
        for (const auto& row : rows)
            seen.insert(int_field(row, "lm2"));
    return {seen.begin(), seen.end()};
}

} // namespace

const GpuDialectSpec& cuda_dialect()
{
    static const GpuDialectSpec dialect{
        "cuda",
        "SymmetrixJitCuda",
        2,
        "symmetrix.jit.cuda-plugin/2",
        2,
        "cuda_runtime.h",
        "cuda",
        "symmetrix_jit_cuda_plugin_query_v2",
        "SYMMETRIX_JIT_CUDA_PLUGIN_EXPORT",
        "__shfl_down_sync(0xffffffffu, {value}, {offset}, {width})",
    };
    return dialect;
}

const GpuDialectSpec& hip_dialect()
{
    static const GpuDialectSpec dialect{
        "hip",
        "SymmetrixJitHip",
        1,
        "symmetrix.jit.hip-plugin/1",
        1,
        "hip/hip_runtime.h",
        "hip",
        "symmetrix_jit_hip_plugin_query_v1",
        "SYMMETRIX_JIT_HIP_PLUGIN_EXPORT",
        "__shfl_down({value}, {offset}, {width})",
    };
    return dialect;
}

std::string shuffle_down(
    const GpuDialectSpec& dialect, const std::string& value,
    const std::string& offset, const std::string& width)
{
    std::string out = dialect.shuffle_down_template;
    for (const auto& [key, replacement] :
         {std::pair<std::string, std::string>{"{value}", value},
          std::pair<std::string, std::string>{"{offset}", offset},
          std::pair<std::string, std::string>{"{width}", width}}) {
        const std::size_t at = out.find(key);
        if (at != std::string::npos)
            out.replace(at, key.size(), replacement);
    }
    return out;
}

std::string gpu_spline_helpers(
    const std::string& radial_type, const std::string& device_qualifier,
    bool precision_matched_coordinates, bool include_active_edge_helper)
{
    const std::string evaluation_scalar_cpp =
        precision_matched_coordinates ? "Scalar" : "double";
    std::string evaluation_point_body;
    if (precision_matched_coordinates) {
        evaluation_point_body =
            "    const Scalar local_radius =\n"
            "        static_cast<Scalar>(radius);\n"
            "    const Scalar x0 = static_cast<Scalar>(radial.x0);\n"
            "    const Scalar h = static_cast<Scalar>(radial.h);\n"
            "    if (!(radius < radial.x0 + radial.h * static_cast<double>(radial.intervals)))\n"
            "        return {-1, Scalar(0), Scalar(0), Scalar(0)};\n"
            "    std::int32_t interval = static_cast<std::int32_t>(\n"
            "        floor((local_radius - x0) / h));\n"
            "    // A radius rounding to just under the upper bound can floor to the\n"
            "    // interval count itself (R68); the -1 sentinel marks the sample so no\n"
            "    // read indexes one row past the table.\n"
            "    if (interval >= static_cast<std::int32_t>(radial.intervals))\n"
            "        return {-1, Scalar(0), Scalar(0), Scalar(0)};\n"
            "    Scalar x = local_radius - x0 - h * interval;\n"
            "    if (interval < 0) {\n"
            "        interval = 0;\n"
            "        x = Scalar(0);\n"
            "    }\n"
            "    const Scalar xx = x * x;\n"
            "    return {interval, x, xx, xx * x};";
    } else {
        evaluation_point_body =
            "    if (!(radius < radial.x0 + radial.h * static_cast<double>(radial.intervals)))\n"
            "        return {-1, 0.0, 0.0, 0.0};\n"
            "    std::int32_t interval = static_cast<std::int32_t>(\n"
            "        floor((radius - radial.x0) / radial.h));\n"
            "    // A radius rounding to just under the upper bound can floor to the\n"
            "    // interval count itself (R68); the -1 sentinel marks the sample so no\n"
            "    // read indexes one row past the table.\n"
            "    if (interval >= static_cast<std::int32_t>(radial.intervals))\n"
            "        return {-1, 0.0, 0.0, 0.0};\n"
            "    double x = radius - radial.x0 - radial.h * interval;\n"
            "    if (interval < 0) {\n"
            "        interval = 0;\n"
            "        x = 0.0;\n"
            "    }\n"
            "    const double xx = x * x;\n"
            "    return {interval, x, xx, xx * x};";
    }
    std::string active_edge_helper;
    if (include_active_edge_helper) {
        active_edge_helper = device_qualifier
            + " bool edge_is_active(double cutoff, double radius)\n"
              "{\n"
              "    return radius < cutoff;\n"
              "}";
    }
    return "struct EvaluationPoint {\n"
           "    std::int32_t interval;\n"
           "    "
        + evaluation_scalar_cpp
        + " x;\n"
          "    "
        + evaluation_scalar_cpp
        + " xx;\n"
          "    "
        + evaluation_scalar_cpp
        + " xxx;\n"
          "};\n"
          "\n"
        + active_edge_helper
        + "\n"
          + device_qualifier
        + " EvaluationPoint evaluation_point(\n"
          "    const "
        + radial_type
        + "& radial, double radius)\n"
          "{\n"
          "    // r >= cutoff is not a model edge (the model's neighbor list is strictly\n"
          "    // inside it), so the sample is marked with interval -1 and every radial\n"
          "    // read returns zero instead of the end-knot value the clamp used to\n"
          "    // produce for a retained skin-padded candidate (R68). The bound is the\n"
          "    // table's own upper bound, the expression the native CubicSpline range\n"
          "    // check uses.\n"
        + evaluation_point_body
        + "\n"
          "}\n"
          "\n"
        + device_qualifier
        + " std::size_t radial_index(\n"
          "    const "
        + radial_type
        + "& radial,\n"
          "    std::int32_t edge_type,\n"
          "    std::int32_t interval,\n"
          "    std::int32_t coefficient,\n"
          "    std::int32_t function)\n"
          "{\n"
          "    return (((static_cast<std::size_t>(edge_type) * radial.intervals + interval)\n"
          "        * 4u + coefficient) * radial.functions + function);\n"
          "}\n"
          "\n"
        + device_qualifier
        + " Scalar evaluate_radial(\n"
          "    const "
        + radial_type
        + "& radial,\n"
          "    std::int32_t edge_type,\n"
          "    const EvaluationPoint& point,\n"
          "    std::int32_t function)\n"
          "{\n"
          "    if (point.interval < 0) return Scalar(0);\n"
          "    const Scalar c0 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 0, function)];\n"
          "    const Scalar c1 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 1, function)];\n"
          "    const Scalar c2 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 2, function)];\n"
          "    const Scalar c3 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 3, function)];\n"
          "    return c0 + c1 * static_cast<Scalar>(point.x)\n"
          "        + c2 * static_cast<Scalar>(point.xx)\n"
          "        + c3 * static_cast<Scalar>(point.xxx);\n"
          "}\n"
          "\n"
        + device_qualifier
        + " void evaluate_radial(\n"
          "    const "
        + radial_type
        + "& radial,\n"
          "    std::int32_t edge_type,\n"
          "    const EvaluationPoint& point,\n"
          "    std::int32_t function,\n"
          "    Scalar& value,\n"
          "    Scalar& derivative)\n"
          "{\n"
          "    if (point.interval < 0) {\n"
          "        value = Scalar(0);\n"
          "        derivative = Scalar(0);\n"
          "        return;\n"
          "    }\n"
          "    const Scalar c0 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 0, function)];\n"
          "    const Scalar c1 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 1, function)];\n"
          "    const Scalar c2 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 2, function)];\n"
          "    const Scalar c3 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 3, function)];\n"
          "    value = c0 + c1 * static_cast<Scalar>(point.x)\n"
          "        + c2 * static_cast<Scalar>(point.xx)\n"
          "        + c3 * static_cast<Scalar>(point.xxx);\n"
          "    derivative = c1 + c2 * static_cast<Scalar>(2.0 * point.x)\n"
          "        + c3 * static_cast<Scalar>(3.0 * point.xx);\n"
          "}\n"
          "\n"
          + device_qualifier
        + " std::int32_t pair_type(\n"
          "    std::int32_t left, std::int32_t right, std::int32_t type_count)\n"
          "{\n"
          "    return left <= right\n"
          "        ? left * (2 * type_count - left - 1) / 2 + right\n"
          "        : right * (2 * type_count - right - 1) / 2 + left;\n"
          "}";
}

std::string forward_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, const std::string& args_type,
    const std::string& qualifier, const std::string& scalar_type,
    bool opaque_pointers, const std::string& function_name,
    const std::string& output_channel_stride,
    const std::string& output_channel_index)
{
    const std::string harmonics =
        scalar_pointer("args->harmonics_values", scalar_type, opaque_pointers);
    const std::string neighbors =
        scalar_pointer("args->neighbor_features", scalar_type, opaque_pointers);
    std::string declarations;
    for (long long lme = 0; lme < output_components; ++lme) {
        if (!declarations.empty())
            declarations += "\n";
        declarations += "    " + scalar_type + " value_" + number(lme) + " = "
            + scalar_type + "(0);";
    }
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::string path = number(path_index);
        const std::string radial_offset =
            number(path_index * channels) + " + channel";
        std::vector<std::string> statements{
            "        const " + scalar_type + " radial_" + path
                + " = evaluate_radial(",
            "            args->radial, edge_type, point, " + radial_offset + ");",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            statements.push_back(
                "        const " + scalar_type + " product_" + row_index
                + " = radial_" + path);
            statements.push_back(
                "            * " + harmonics + "[edge_offset + "
                + number(int_field(row, "lm1")) + "]");
            statements.push_back(
                "            * " + neighbors + "[(source_offset + "
                + number(int_field(row, "lm2")) + ") * " + number(channels)
                + " + channel];");
            for (const auto& term : row.at("terms")) {
                statements.push_back(
                    "        value_" + number(int_field(term, "lme")) + " += "
                    + cpp_scalar(number_literal(term.at("coefficient")), scalar_type)
                    + " * product_" + row_index + ";");
            }
        }
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    const std::string output_stride =
        output_channel_stride.empty() ? number(channels) : output_channel_stride;
    std::vector<std::string> stores;
    for (long long lme = 0; lme < output_components; ++lme) {
        stores.push_back(
            "    output[" + number(lme) + " * (" + output_stride + ") + ("
            + output_channel_index + ")] = value_" + number(lme) + ";");
    }
    const std::string receiver_type =
        "args->type_to_active[args->node_types[receiver]]";
    const std::string source_type = "args->type_to_active[args->neigh_types[edge]]";
    const std::string edge_type =
        "pair_type(\n            receiver_type, source_type,\n"
        "            static_cast<std::int32_t>(args->active_type_count))";
    const std::string function_prefix =
        qualifier.empty() ? std::string() : qualifier + " ";
    const std::string active_edge_guard =
        "        if (!edge_is_active(args->cutoff, args->radius[edge]))\n"
        "            continue;";

    std::string out;
    out += function_prefix + "void " + function_name + "(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t receiver,\n";
    out += "    std::int32_t channel,\n";
    out += "    " + scalar_type + "* output)\n";
    out += "{\n";
    out += declarations + "\n";
    out += "    const std::int32_t receiver_type = " + receiver_type + ";\n";
    out += "    const std::int32_t edge_begin = args->first_neigh[receiver];\n";
    out +=
        "    const std::int32_t edge_end = edge_begin + args->num_neigh[receiver];\n";
    out += "    for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n";
    out += active_edge_guard + "\n";
    out += "        const std::int32_t source = args->neigh_indices[edge];\n";
    out += "        const std::size_t edge_offset =\n";
    out += "            static_cast<std::size_t>(edge) * " + number(edge_harmonics)
        + ";\n";
    out += "        const std::size_t source_offset =\n";
    out += "            static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    out += "        const std::int32_t source_type = " + source_type + ";\n";
    out += "        const std::int32_t edge_type = " + edge_type + ";\n";
    out += "        const EvaluationPoint point = evaluation_point(\n";
    out += "            args->radial, args->radius[edge]);\n";
    out += join_lines(blocks, "\n") + "\n";
    out += "    }\n";
    out += join_lines(stores, "\n");
    out += "\n}";
    return out;
}

std::string source_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    const std::string& args_type, const std::string& qualifier,
    const std::string& scalar_type, bool opaque_pointers)
{
    const std::string harmonics =
        scalar_pointer("args->harmonics_values", scalar_type, opaque_pointers);
    const std::string source_adjoint =
        mutable_scalar_pointer("args->source_adjoint", scalar_type, opaque_pointers);
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::string path = number(path_index);
        std::vector<std::string> statements{
            "        const " + scalar_type + " radial_" + path
                + " = evaluate_radial(",
            "            args->radial, edge_type, point, "
                + number(path_index) + " * " + number(channels) + " + channel);",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            const std::string lm2 = number(int_field(row, "lm2"));
            statements.push_back(
                "        const " + scalar_type + " contribution_" + row_index
                + " = radial_" + path);
            statements.push_back(
                "            * " + harmonics + "[edge_offset + "
                + number(int_field(row, "lm1")) + "]");
            statements.push_back(
                "            * load_row_" + row_index
                + "(args, receiver, channel);");
            statements.push_back("        if constexpr (Compensated) {");
            statements.push_back(
                "            const " + scalar_type + " corrected_" + row_index
                + " = contribution_" + row_index + " - compensation[" + lm2 + "];");
            statements.push_back(
                "            const " + scalar_type + " updated_" + row_index
                + " = values[" + lm2 + "] + corrected_" + row_index + ";");
            statements.push_back(
                "            compensation[" + lm2 + "] = (updated_" + row_index
                + " - values[" + lm2 + "]) - corrected_" + row_index + ";");
            statements.push_back(
                "            values[" + lm2 + "] = updated_" + row_index + ";");
            statements.push_back("        } else {");
            statements.push_back(
                "            values[" + lm2 + "] += contribution_" + row_index + ";");
            statements.push_back("        }");
        }
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    std::vector<std::string> stores;
    for (long long lm = 0; lm < source_harmonics; ++lm) {
        stores.push_back(
            "    " + source_adjoint + "[(source_offset + " + number(lm) + ") * "
            + number(channels) + " + channel] += values[" + number(lm) + "];");
    }
    const std::string function_prefix =
        qualifier.empty() ? std::string() : qualifier + " ";

    std::string out;
    out += "template <bool Compensated>\n";
    out += function_prefix + "void r1_source_owner_impl(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    const std::size_t source_offset =\n";
    out += "        static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    out += "    " + scalar_type + " values[" + number(source_harmonics) + "] = {};\n";
    out += "    " + scalar_type + " compensation[" + number(source_harmonics)
        + "] = {};\n";
    out += "    for (std::int32_t scheduled = args->source_offsets[source];\n";
    out += "         scheduled < args->source_offsets[source + 1]; ++scheduled) {\n";
    out += "        const std::int32_t edge = args->source_edges[scheduled];\n";
    out += "        if (!edge_is_active(args->cutoff, args->radius[edge]))\n";
    out += "            continue;\n";
    out += "        const std::size_t edge_offset =\n";
    out += "            static_cast<std::size_t>(edge) * " + number(edge_harmonics)
        + ";\n";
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
    out += join_lines(blocks, "\n") + "\n";
    out += "    }\n";
    out += join_lines(stores, "\n");
    out += "\n}\n";
    out += "\n";
    out += function_prefix + "void r1_source_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    r1_source_owner_impl<false>(args, source, channel);\n";
    out += "}\n";
    out += "\n";
    out += function_prefix + "void r1_compensated_source_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t source,\n";
    out += "    std::int32_t channel)\n";
    out += "{\n";
    out += "    r1_source_owner_impl<true>(args, source, channel);\n";
    out += "}";
    return out;
}

std::string wave_edge_owner(
    const nlohmann::json& path_rows, const std::string& args_type,
    long long channels, long long edge_harmonics, long long source_harmonics,
    long long subgroup_width, const GpuDialectSpec& dialect,
    const std::string& qualifier)
{
    std::vector<std::string> blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::string path = number(path_index);
        std::vector<std::string> statements{
            "        {",
            "        Scalar radial_value_" + path + " = Scalar(0);",
            "        Scalar radial_derivative_" + path + " = Scalar(0);",
            "        evaluate_radial(",
            "            args->radial, edge_type, point, " + number(path_index)
                + " * " + number(channels) + " + channel,",
            "            radial_value_" + path + ", radial_derivative_" + path
                + ");",
        };
        for (const auto& row : rows) {
            const std::string row_index = number(int_field(row, "row"));
            const std::string lm1 = number(int_field(row, "lm1"));
            statements.push_back("        {");
            statements.push_back(
                "        const Scalar weighted_" + row_index + " =");
            statements.push_back(
                "            static_cast<const Scalar*>(args->neighbor_features)[(source_offset + "
                + number(int_field(row, "lm2")) + ") * " + number(channels)
                + " + channel]");
            statements.push_back(
                "            * load_row_" + row_index
                + "(args, receiver, channel);");
            statements.push_back(
                "        const Scalar radial_force_" + row_index
                + " = radial_derivative_" + path);
            statements.push_back(
                "            * weighted_" + row_index
                + " * static_cast<const Scalar*>(args->harmonics_values)[edge_offset + "
                + lm1 + "];");
            statements.push_back(
                "        const Scalar angular_force_" + row_index
                + " = radial_value_" + path + " * weighted_" + row_index + ";");
            statements.push_back(
                "        local_force_x += radial_force_" + row_index
                + " * x_over_r");
            statements.push_back(
                "            + angular_force_" + row_index
                + " * static_cast<const Scalar*>(args->harmonics_gradients)[gradient_offset + "
                + lm1 + "];");
            statements.push_back(
                "        local_force_y += radial_force_" + row_index
                + " * y_over_r");
            statements.push_back(
                "            + angular_force_" + row_index
                + " * static_cast<const Scalar*>(args->harmonics_gradients)[gradient_offset + "
                + number(edge_harmonics + int_field(row, "lm1")) + "];");
            statements.push_back(
                "        local_force_z += radial_force_" + row_index
                + " * z_over_r");
            statements.push_back(
                "            + angular_force_" + row_index
                + " * static_cast<const Scalar*>(args->harmonics_gradients)[gradient_offset + "
                + number(2 * edge_harmonics + int_field(row, "lm1")) + "];");
            statements.push_back("        }");
        }
        statements.push_back("        }");
        blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }
    const std::string width = number(subgroup_width);
    const std::string shuffle_x = shuffle_down(dialect, "local_force_x", "offset", width);
    const std::string shuffle_y = shuffle_down(dialect, "local_force_y", "offset", width);
    const std::string shuffle_z = shuffle_down(dialect, "local_force_z", "offset", width);

    std::string out;
    out += qualifier + " void r1_edge_owner(\n";
    out += "    const " + args_type + "* args,\n";
    out += "    std::int32_t edge,\n";
    out += "    std::int32_t lane)\n";
    out += "{\n";
    out += "    if (!edge_is_active(args->cutoff, args->radius[edge]))\n";
    out += "        return;\n";
    out += "    const std::int32_t receiver = args->edge_receivers[edge];\n";
    out += "    const std::int32_t source = args->neigh_indices[edge];\n";
    out += "    const std::size_t coordinate_offset =\n";
    out += "        static_cast<std::size_t>(3) * edge;\n";
    out += "    const std::size_t edge_offset =\n";
    out += "        static_cast<std::size_t>(edge) * " + number(edge_harmonics)
        + ";\n";
    out += "    const std::size_t gradient_offset =\n";
    out += "        static_cast<std::size_t>(3) * edge_offset;\n";
    out += "    const std::size_t source_offset =\n";
    out += "        static_cast<std::size_t>(source) * " + number(source_harmonics)
        + ";\n";
    out += "    const std::int32_t receiver_type =\n";
    out += "        args->type_to_active[args->node_types[receiver]];\n";
    out += "    const std::int32_t source_type =\n";
    out += "        args->type_to_active[args->neigh_types[edge]];\n";
    out += "    const std::int32_t edge_type = pair_type(\n";
    out += "        receiver_type, source_type,\n";
    out += "        static_cast<std::int32_t>(args->active_type_count));\n";
    out += "    const EvaluationPoint point = evaluation_point(\n";
    out += "        args->radial, args->radius[edge]);\n";
    for (const std::string axis : {"x", "y", "z"}) {
        const std::string suffix = axis == "x" ? std::string()
            : " + " + number(axis == "y" ? 1 : 2);
        out += "    const Scalar " + axis + "_over_r = args->coordinates_are_unit != 0\n";
        out += "        ? static_cast<Scalar>(reinterpret_cast<const float*>(args->xyz)[coordinate_offset"
            + suffix + "])\n";
        out += "        : static_cast<Scalar>(reinterpret_cast<const double*>(args->xyz)[coordinate_offset"
            + suffix + "]\n";
        out += "            / args->radius[edge]);\n";
    }
    out += "    Scalar local_force_x = Scalar(0);\n";
    out += "    Scalar local_force_y = Scalar(0);\n";
    out += "    Scalar local_force_z = Scalar(0);\n";
    out += "    for (std::int32_t channel = lane; channel < " + number(channels)
        + ";\n";
    out += "         channel += " + width + ") {\n";
    out += join_lines(blocks, "\n") + "\n";
    out += "    }\n";
    out += "    for (std::int32_t offset = " + number(subgroup_width / 2)
        + "; offset > 0; offset /= 2) {\n";
    out += "        local_force_x += " + shuffle_x + ";\n";
    out += "        local_force_y += " + shuffle_y + ";\n";
    out += "        local_force_z += " + shuffle_z + ";\n";
    out += "    }\n";
    out += "    if (lane == 0) {\n";
    out += "        args->directed_forces[coordinate_offset] -= static_cast<double>(local_force_x);\n";
    out += "        args->directed_forces[coordinate_offset + 1] -= static_cast<double>(local_force_y);\n";
    out += "        args->directed_forces[coordinate_offset + 2] -= static_cast<double>(local_force_z);\n";
    out += "    }\n";
    out += "}";
    return out;
}

std::string r1_edge_kernel(
    const std::string& edge_type, const nlohmann::json& schedule,
    const std::string& kernel_name, bool exported)
{
    const std::string prefix =
        exported ? "extern \"C\" __global__" : "__global__";
    if (schedule.at("edge_strategy").get<std::string>() == "wave") {
        const std::string width =
            number(schedule.at("edge_logical_subgroup_width").get<long long>());
        return prefix
            + " __launch_bounds__(edge_threads_per_block)\n"
              "void "
            + kernel_name + "(" + edge_type
            + R"( args)
{
    const std::int64_t linear_thread =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t lane = threadIdx.x % )"
            + width
            + R"(;
    const std::int64_t wave = linear_thread / )"
            + width
            + R"(;
    const std::int64_t wave_stride =
        static_cast<std::int64_t>(blockDim.x) * gridDim.x / )"
            + width
            + R"(;
    for (std::int64_t edge = wave; edge < args.num_edges;
         edge += wave_stride)
        r1_edge_owner(&args, static_cast<std::int32_t>(edge), lane);
})";
    }
    return prefix + " void " + kernel_name + "(" + edge_type
        + R"( args)
{
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t edge =
             static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         edge < args.num_edges; edge += stride)
        r1_edge_owner(&args, static_cast<std::int32_t>(edge));
})";
}

std::string r1_fused_reverse_kernel(
    const nlohmann::json& path_rows, const FusedReverseRequest& request,
    const GpuDialectSpec& dialect)
{
    const long long channels = request.channels;
    const long long edge_harmonics = request.edge_harmonics;
    const long long source_harmonics = request.source_harmonics;
    const long long output_components = request.output_components;
    const long long subgroup_width = request.subgroup_width;
    if (request.channel_tiled && request.channel_tile_size <= 0)
        throw std::invalid_argument(
            "channel-tiled reverse requires a positive tile size");
    if (request.compact_source_ids && !request.compact_source_owners)
        throw std::invalid_argument(
            "compact source IDs require compact source owners");
    if (request.force_reduction == "warp_atomic" && dialect.backend != "cuda")
        throw std::invalid_argument(
            "warp-atomic force reduction requires CUDA");
    const std::string prefix =
        request.exported ? "extern \"C\" __global__" : "__global__";
    const long long reverse_threads = 64;
    if (reverse_threads % subgroup_width)
        throw std::invalid_argument(
            "fused reverse block must be a native-subgroup multiple");
    const long long subgroup_count = reverse_threads / subgroup_width;

    std::vector<RowsByLm1> grouped_paths;
    for (const auto& rows : path_rows)
        grouped_paths.push_back(group_by_lm1(rows));

    // Apply each harmonic force basis once across all radial paths that expose
    // the same harmonic set.
    struct Band {
        std::vector<long long> signature;
        std::vector<std::pair<long long, const RowsByLm1*>> paths;
    };
    std::vector<Band> bands;
    for (std::size_t path = 0; path < grouped_paths.size(); ++path) {
        std::vector<long long> signature;
        for (const auto& entry : grouped_paths[path])
            signature.push_back(entry.first);
        auto found = std::find_if(
            bands.begin(), bands.end(),
            [&signature](const Band& band) { return band.signature == signature; });
        if (found == bands.end()) {
            bands.push_back(Band{signature, {{static_cast<long long>(path),
                &grouped_paths[path]}}});
        } else {
            found->paths.emplace_back(
                static_cast<long long>(path), &grouped_paths[path]);
        }
    }

    const std::string output_stride = request.channel_tiled
        ? number(request.channel_tile_size)
        : number(channels);
    const std::string output_channel =
        request.channel_tiled ? "local_channel" : "channel";
    std::vector<std::string> blocks;
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        const Band& band = bands[band_index];
        const std::string index = number(static_cast<long long>(band_index));
        std::vector<std::string> statements{
            "                {",
            "                Scalar radial_force_" + index + " = Scalar(0);",
        };
        for (const long long lm1 : band.signature) {
            statements.push_back(
                "                Scalar angular_force_" + index + "_"
                + number(lm1) + " = Scalar(0);");
        }
        std::set<long long> band_output;
        for (const auto& [path, rows_by_lm1] : band.paths)
            for (const auto& entry : *rows_by_lm1)
                for (const auto& row : entry.second)
                    for (const auto& term : row.at("terms"))
                        band_output.insert(int_field(term, "lme"));
        for (const long long lme : band_output) {
            statements.push_back(
                "                const Scalar output_adjoint_" + index + "_"
                + number(lme) + " =");
            statements.push_back(
                "                    static_cast<const Scalar*>(source_args.output_adjoint)[");
            statements.push_back(
                "                        (static_cast<std::size_t>(receiver) * "
                + number(output_components) + " + " + number(lme) + ") * ("
                + output_stride + ") + " + output_channel + "];");
        }
        for (const auto& [path, rows_by_lm1] : band.paths) {
            const std::string path_index = number(path);
            const std::string radial_offset = number(path * channels);
            statements.push_back("                {");
            statements.push_back(
                "                Scalar radial_value_" + path_index
                + " = Scalar(0);");
            statements.push_back(
                "                Scalar radial_derivative_" + path_index
                + " = Scalar(0);");
            statements.push_back("                evaluate_radial(");
            statements.push_back(
                "                    edge_args.radial, edge_type, point, "
                + radial_offset + " + channel,");
            statements.push_back(
                "                    radial_value_" + path_index
                + ", radial_derivative_" + path_index + ");");
            for (const auto& entry : *rows_by_lm1) {
                const std::string lm1 = number(entry.first);
                statements.push_back("                {");
                statements.push_back(
                    "                const Scalar harmonic_value_" + path_index
                    + "_" + lm1 + " =");
                statements.push_back(
                    "                    harmonics_values[edge_offset + " + lm1
                    + "];");
                statements.push_back(
                    "                Scalar weighted_" + path_index + "_" + lm1
                    + " = Scalar(0);");
                for (const auto& row : entry.second) {
                    std::string row_adjoint;
                    for (const auto& term : row.at("terms")) {
                        if (!row_adjoint.empty())
                            row_adjoint += "\n                        + ";
                        row_adjoint += "Scalar("
                            + number_literal(term.at("coefficient"))
                            + ") * output_adjoint_" + index + "_"
                            + number(int_field(term, "lme"));
                    }
                    const std::string row_index = number(int_field(row, "row"));
                    statements.push_back("                {");
                    statements.push_back(
                        "                const Scalar row_adjoint_" + row_index
                        + " =");
                    statements.push_back("                    " + row_adjoint + ";");
                    statements.push_back(
                        "                source_values["
                        + number(int_field(row, "lm2")) + " * "
                        + number(channels) + " + channel] +=");
                    statements.push_back(
                        "                    radial_value_" + path_index);
                    statements.push_back(
                        "                    * harmonic_value_" + path_index + "_"
                        + lm1);
                    statements.push_back(
                        "                    * row_adjoint_" + row_index + ";");
                    statements.push_back(
                        "                weighted_" + path_index + "_" + lm1
                        + " +=");
                    statements.push_back(
                        request.shared_source_features
                            ? "                    source_features["
                                  + number(int_field(row, "lm2")) + " * "
                                  + number(channels) + " + channel]"
                            : "                    neighbor_features[(source_offset + "
                                  + number(int_field(row, "lm2")) + ") * "
                                  + number(channels) + " + channel]");
                    statements.push_back(
                        "                    * row_adjoint_" + row_index + ";");
                    statements.push_back("                }");
                }
                statements.push_back(
                    "                radial_force_" + index + " +=");
                statements.push_back(
                    "                    radial_derivative_" + path_index);
                statements.push_back(
                    "                    * weighted_" + path_index + "_" + lm1);
                statements.push_back(
                    "                    * harmonic_value_" + path_index + "_"
                    + lm1 + ";");
                statements.push_back(
                    "                angular_force_" + index + "_" + lm1 + " +=");
                statements.push_back(
                    "                    radial_value_" + path_index);
                statements.push_back(
                    "                    * weighted_" + path_index + "_" + lm1
                    + ";");
                statements.push_back("                }");
            }
            statements.push_back("                }");
        }
        statements.push_back(
            "                local_force_x += radial_force_" + index
            + " * x_over_r;");
        statements.push_back(
            "                local_force_y += radial_force_" + index
            + " * y_over_r;");
        statements.push_back(
            "                local_force_z += radial_force_" + index
            + " * z_over_r;");
        for (const long long lm1 : band.signature) {
            statements.push_back(
                "                local_force_x += angular_force_" + index + "_"
                + number(lm1));
            statements.push_back(
                "                    * edge_gradients[" + number(lm1) + "];");
            statements.push_back(
                "                local_force_y += angular_force_" + index + "_"
                + number(lm1));
            statements.push_back(
                "                    * edge_gradients["
                + number(edge_harmonics + lm1) + "];");
            statements.push_back(
                "                local_force_z += angular_force_" + index + "_"
                + number(lm1));
            statements.push_back(
                "                    * edge_gradients["
                + number(2 * edge_harmonics + lm1) + "];");
        }
        statements.push_back("                }");
        blocks.push_back(join_lines(statements, "\n"));
    }

    // A bounded runtime dispatcher prevents RTC compilers from extending live
    // ranges across the complete unrolled reverse contraction.
    const long long reverse_path_group_size = 5;
    std::vector<std::vector<std::string>> path_groups;
    for (std::size_t index = 0; index < blocks.size();
         index += reverse_path_group_size) {
        const std::size_t last = std::min(
            blocks.size(), index + static_cast<std::size_t>(reverse_path_group_size));
        path_groups.emplace_back(blocks.begin() + index, blocks.begin() + last);
    }
    std::vector<std::string> dispatch_parts{
        "                #pragma unroll 1",
        "                for (std::int32_t reverse_path = 0; reverse_path < "
            + number(static_cast<long long>(path_groups.size())) + ";",
        "                     ++reverse_path) {",
        "                    switch (reverse_path) {",
    };
    for (std::size_t index = 0; index < path_groups.size(); ++index) {
        dispatch_parts.push_back("                    case " + number(
            static_cast<long long>(index)) + ":");
        dispatch_parts.push_back(join_lines(path_groups[index], "\n"));
        dispatch_parts.push_back("                        break;");
    }
    dispatch_parts.push_back("                    }");
    dispatch_parts.push_back("                }");
    const std::string path_dispatch = join_lines(dispatch_parts, "\n");

    const std::string width = number(subgroup_width);
    const std::string shuffle_x = shuffle_down(dialect, "local_force_x", "offset", width);
    const std::string shuffle_y = shuffle_down(dialect, "local_force_y", "offset", width);
    const std::string shuffle_z = shuffle_down(dialect, "local_force_z", "offset", width);
    const std::string block_shuffle_x =
        shuffle_down(dialect, "block_force_x", "offset", width);
    const std::string block_shuffle_y =
        shuffle_down(dialect, "block_force_y", "offset", width);
    const std::string block_shuffle_z =
        shuffle_down(dialect, "block_force_z", "offset", width);
    const std::string source_extent = request.compact_source_owners
        ? "(source_args.source_owner_count > 0"
          " ? source_args.source_owner_count : source_args.num_nodes)"
        : "source_args.num_nodes";
    const std::string compact_source = request.compact_source_ids
        ? "source_args.source_ids[source_index]"
        : "source_args.neigh_indices[source_args.source_edges[first_scheduled]]";
    const std::string source_setup = request.compact_source_owners
        ? "const bool compact_source_schedule =\n"
          "            source_args.source_owner_count > 0;\n"
          "        const std::int32_t schedule_owner =\n"
          "            static_cast<std::int32_t>(source_index);\n"
          "        const std::int32_t first_scheduled =\n"
          "            source_args.source_offsets[schedule_owner];\n"
          "        const std::int32_t scheduled_end =\n"
          "            source_args.source_offsets[schedule_owner + 1];\n"
          "        if (first_scheduled == scheduled_end) continue;\n"
          "        const std::int32_t source = compact_source_schedule\n"
          "            ? " + compact_source + "\n"
          "            : static_cast<std::int32_t>(source_index);"
        : "const std::int32_t source = static_cast<std::int32_t>(source_index);\n"
          "        const std::int32_t first_scheduled = source_args.source_offsets[source];\n"
          "        const std::int32_t scheduled_end = source_args.source_offsets[source + 1];";
    const std::string receiver_type =
        "source_args.type_to_active[source_args.node_types[receiver]]";
    const std::string source_type_value =
        "source_args.type_to_active[source_args.neigh_types[edge]]";
    const std::string edge_type_value =
        "pair_type(\n                receiver_type, source_type_value,\n"
        "                static_cast<std::int32_t>(source_args.active_type_count))";
    const std::string source_zero = request.channel_tiled
        ? "for (std::int32_t index = threadIdx.x;\n"
          "             index < " + number(source_harmonics * request.channel_tile_size)
            + ";\n"
              "             index += blockDim.x) {\n"
              "            const std::int32_t harmonic =\n"
              "                index / " + number(request.channel_tile_size) + ";\n"
              "            const std::int32_t local =\n"
              "                index % " + number(request.channel_tile_size) + ";\n"
              "            source_values[harmonic * " + number(channels) + "\n"
              "                + static_cast<std::int32_t>(source_args.channel_begin) + local] = Scalar(0);\n"
              "        }"
        : "for (std::int32_t index = threadIdx.x;\n"
          "             index < " + number(source_harmonics * channels)
            + "; index += blockDim.x)\n"
              "            source_values[index] = Scalar(0);";
    const std::string channel_loop = request.channel_tiled
        ? "for (std::int32_t local_channel = threadIdx.x;\n"
          "                 local_channel < " + number(request.channel_tile_size) + ";\n"
              "                 local_channel += blockDim.x) {\n"
              "                const std::int32_t channel =\n"
              "                    static_cast<std::int32_t>(source_args.channel_begin) + local_channel;"
        : "for (std::int32_t channel = threadIdx.x; channel < "
            + number(channels) + ";\n"
              "                 channel += blockDim.x) {";
    const std::string source_store = request.channel_tiled
        ? "for (std::int32_t index = threadIdx.x;\n"
          "             index < " + number(source_harmonics * request.channel_tile_size)
            + ";\n"
              "             index += blockDim.x) {\n"
              "            const std::int32_t harmonic =\n"
              "                index / " + number(request.channel_tile_size) + ";\n"
              "            const std::int32_t local =\n"
              "                index % " + number(request.channel_tile_size) + ";\n"
              "            const std::int32_t channel =\n"
              "                static_cast<std::int32_t>(source_args.channel_begin) + local;\n"
              "            const std::size_t target =\n"
              "                (static_cast<std::size_t>(source) * "
            + number(source_harmonics) + " + harmonic)\n"
              "                    * " + number(channels)
            + " + channel;\n"
              "            source_adjoint[target] += source_values[harmonic * "
            + number(channels) + " + channel];\n"
              "        }"
        : "for (std::int32_t index = threadIdx.x;\n"
          "             index < " + number(source_harmonics * channels)
            + "; index += blockDim.x) {\n"
              "            const std::size_t target =\n"
              "                static_cast<std::size_t>(source) * "
            + number(source_harmonics * channels) + "\n"
              "                + index;\n"
              "            source_adjoint[target] += source_values[index];\n"
              "        }";
    const std::string source_feature_declaration = request.shared_source_features
        ? "    __shared__ Scalar source_features["
            + number(source_harmonics * channels) + "];"
        : "";
    const std::string source_feature_load = request.shared_source_features
        ? "for (std::int32_t index = threadIdx.x;\n"
          "             index < " + number(source_harmonics * channels)
            + "; index += blockDim.x) {\n"
              "            const std::size_t source_feature_offset =\n"
              "                static_cast<std::size_t>(source) * "
            + number(source_harmonics * channels) + ";\n"
              "            source_features[index] =\n"
              "                neighbor_features[source_feature_offset + index];\n"
              "        }"
        : "";
    const std::string force_declaration =
        request.force_reduction == "warp_atomic"
        ? ""
        : "    __shared__ Scalar force_x_partials[" + number(subgroup_count) + "];\n"
          "    __shared__ Scalar force_y_partials[" + number(subgroup_count) + "];\n"
          "    __shared__ Scalar force_z_partials[" + number(subgroup_count) + "];";
    const std::string force_reduction_body =
        request.force_reduction == "warp_atomic"
        ? "            if (lane == 0) {\n"
          "                atomicAdd(edge_args.directed_forces + coordinate_offset,\n"
          "                    -static_cast<double>(local_force_x));\n"
          "                atomicAdd(edge_args.directed_forces + coordinate_offset + 1,\n"
          "                    -static_cast<double>(local_force_y));\n"
          "                atomicAdd(edge_args.directed_forces + coordinate_offset + 2,\n"
          "                    -static_cast<double>(local_force_z));\n"
          "            }"
        : "            if (lane == 0) {\n"
          "                force_x_partials[subgroup] = local_force_x;\n"
          "                force_y_partials[subgroup] = local_force_y;\n"
          "                force_z_partials[subgroup] = local_force_z;\n"
          "            }\n"
          "            __syncthreads();\n"
          "            if (subgroup == 0) {\n"
          "                Scalar block_force_x =\n"
          "                    lane < " + number(subgroup_count)
            + " ? force_x_partials[lane] : Scalar(0);\n"
              "                Scalar block_force_y =\n"
              "                    lane < " + number(subgroup_count)
            + " ? force_y_partials[lane] : Scalar(0);\n"
              "                Scalar block_force_z =\n"
              "                    lane < " + number(subgroup_count)
            + " ? force_z_partials[lane] : Scalar(0);\n"
              "                for (std::int32_t offset = " + number(subgroup_width / 2)
            + "; offset > 0;\n"
              "                     offset /= 2) {\n"
              "                    block_force_x += " + block_shuffle_x + ";\n"
              "                    block_force_y += " + block_shuffle_y + ";\n"
              "                    block_force_z += " + block_shuffle_z + ";\n"
              "                }\n"
              "                if (lane == 0) {\n"
              "                    edge_args.directed_forces[coordinate_offset] -=\n"
              "                        static_cast<double>(block_force_x);\n"
              "                    edge_args.directed_forces[coordinate_offset + 1] -=\n"
              "                        static_cast<double>(block_force_y);\n"
              "                    edge_args.directed_forces[coordinate_offset + 2] -=\n"
              "                        static_cast<double>(block_force_z);\n"
              "                }\n"
              "            }\n"
              "            __syncthreads();";
    // filter_inactive_edges is always on for the artifact renderer's calls.
    const std::string edge_setup =
        "const bool edge_active = edge_is_active(\n"
        "                source_args.cutoff, source_args.radius[edge]);\n"
        "            const std::int32_t receiver = edge_active\n"
        "                ? source_args.edge_receivers[edge] : 0;\n"
        "            const std::int32_t receiver_type = edge_active\n"
        "                ? " + receiver_type + " : 0;\n"
        "            const std::int32_t source_type_value = edge_active\n"
        "                ? " + source_type_value + " : 0;\n"
        "            const std::int32_t edge_type = edge_active\n"
        "                ? " + edge_type_value + " : 0;\n"
        "            const EvaluationPoint point = edge_active\n"
        "                ? evaluation_point(source_args.radial, source_args.radius[edge])\n"
        "                : EvaluationPoint{0, 0, 0, 0};";
    const std::string coordinate_guard = "!edge_active ? Scalar(0)\n                : ";

    std::string out;
    out += prefix + " __launch_bounds__(reverse_threads_per_block)\n";
    out += "void " + request.kernel_name + "(" + request.source_type
        + " source_args, " + request.edge_type + " edge_args)\n";
    out += "{\n";
    out += "    __shared__ Scalar source_values["
        + number(source_harmonics * channels) + "];\n";
    out += source_feature_declaration + "\n";
    out += force_declaration + "\n";
    out += "\n";
    out += "    __shared__ Scalar direct_gradients["
        + number(3 * edge_harmonics) + "];\n";
    out += "    const std::int32_t lane = threadIdx.x % " + width + ";\n";
    out += "    const std::int32_t subgroup = threadIdx.x / " + width + ";\n";
    out += "    const auto* harmonics_values =\n";
    out += "        static_cast<const Scalar*>(edge_args.harmonics_values);\n";
    out += "    const auto* harmonics_gradients =\n";
    out += "        static_cast<const Scalar*>(edge_args.harmonics_gradients);\n";
    out += "    const auto* neighbor_features =\n";
    out += "        static_cast<const Scalar*>(edge_args.neighbor_features);\n";
    out += "    auto* source_adjoint = static_cast<Scalar*>(source_args.source_adjoint);\n";
    out += "    for (std::int64_t source_index = blockIdx.x;\n";
    out += "         source_index < " + source_extent + "; source_index += gridDim.x) {\n";
    out += "        " + source_setup + "\n";
    out += "        " + source_feature_load + "\n";
    out += "        " + source_zero + "\n";
    out += "        __syncthreads();\n";
    out += "        for (std::int32_t scheduled = first_scheduled;\n";
    out += "             scheduled < scheduled_end; ++scheduled) {\n";
    out += "            const std::int32_t edge = source_args.source_edges[scheduled];\n";
    out += "            " + edge_setup + "\n";
    out += "            const std::size_t coordinate_offset =\n";
    out += "                static_cast<std::size_t>(3) * edge;\n";
    out += "            const std::size_t edge_offset =\n";
    out += "                static_cast<std::size_t>(edge) * " + number(edge_harmonics)
        + ";\n";
    out += "            const std::size_t gradient_offset =\n";
    out += "                static_cast<std::size_t>(3) * edge_offset;\n";
    out += "            const std::size_t source_offset =\n";
    out += "                static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    for (const std::string axis : {"x", "y", "z"}) {
        const std::string suffix = axis == "x" ? std::string()
            : " + " + number(axis == "y" ? 1 : 2);
        out += "            const Scalar " + axis + "_over_r = " + coordinate_guard
            + "edge_args.coordinates_are_unit != 0\n";
        out += "                ? static_cast<const Scalar*>(edge_args.xyz)[coordinate_offset"
            + suffix + "]\n";
        out += "                : static_cast<Scalar>(reinterpret_cast<const double*>(edge_args.xyz)[coordinate_offset"
            + suffix + "]\n";
        out += "                    / edge_args.radius[edge]);\n";
    }
    out += "            const Scalar* edge_gradients;\n";
    out += "            if (harmonics_gradients == nullptr) {\n";
    out += "                if (threadIdx.x == 0 && edge_active)\n";
    out += "                    direct_harmonic_gradients(\n";
    out += "                        edge_args.xyz, edge_args.coordinate_scalar_size,\n";
    out += "                        edge_args.coordinates_are_unit, coordinate_offset,\n";
    out += "                        edge_args.radius[edge], direct_gradients);\n";
    out += "                __syncthreads();\n";
    out += "                edge_gradients = direct_gradients;\n";
    out += "            } else {\n";
    out += "                edge_gradients = harmonics_gradients + gradient_offset;\n";
    out += "            }\n";
    out += "            Scalar local_force_x = Scalar(0);\n";
    out += "            Scalar local_force_y = Scalar(0);\n";
    out += "            Scalar local_force_z = Scalar(0);\n";
    out += "            if (edge_active) {\n";
    out += "            " + channel_loop + "\n";
    out += path_dispatch + "\n";
    out += "            }\n";
    out += "            }\n";
    out += "            for (std::int32_t offset = " + number(subgroup_width / 2)
        + "; offset > 0;\n";
    out += "                 offset /= 2) {\n";
    out += "                local_force_x += " + shuffle_x + ";\n";
    out += "                local_force_y += " + shuffle_y + ";\n";
    out += "                local_force_z += " + shuffle_z + ";\n";
    out += "            }\n";
    out += force_reduction_body + "\n";
    out += "        }\n";
    out += "        " + source_store + "\n";
    out += "        __syncthreads();\n";
    out += "    }\n";
    out += "}";
    return out;
}

std::string r1_plugin_descriptor(
    const nlohmann::json& metadata, const nlohmann::json& schedule,
    const GpuDialectSpec& dialect, const std::string& plugin_type,
    const std::string& macro)
{
    const std::string precision = metadata.at("precision").get<std::string>();
    const nlohmann::json spec = precision_spec(precision);
    // Python uppercases the precision: float32 -> FLOAT32.
    std::string upper_precision = precision;
    for (char& letter : upper_precision)
        letter = static_cast<char>(std::toupper(static_cast<unsigned char>(letter)));
    const std::string scalar_macro = dialect.backend == "cuda"
        ? spec.at("cuda_scalar_macro").get<std::string>()
        : "SYMMETRIX_JIT_HIP_SCALAR_" + upper_precision + "_V1";
    std::string target_fields;
    if (dialect.backend == "cuda") {
        target_fields = "    "
            + number(metadata.at("target_compute_capability").get<long long>())
            + ",\n";
    } else {
        target_fields = "    "
            + c_string(metadata.at("target_architecture").get<std::string>()) + ",\n";
        target_fields += "    "
            + c_string(metadata.at("target_features").get<std::string>()) + ",\n";
        target_fields += "    "
            + number(metadata.at("native_subgroup_width").get<long long>()) + ",\n";
    }
    const std::string persistent_field = dialect.backend == "cuda"
        ? std::string()
        : "    "
            + number(
                schedule.at("persistent_blocks_per_compute_unit").get<long long>())
            + ",\n";
    const std::string version = std::to_string(dialect.packet_version);

    return "const " + plugin_type + " plugin = {\n"
        "    " + macro + "_PLUGIN_ABI_VERSION_V" + version + ",\n"
        "    sizeof(" + plugin_type + "),\n"
        "    sizeof(void*),\n"
        "    " + macro + "_PLUGIN_BYTE_ORDER,\n"
        "    " + macro + "_R1_FORWARD_LAUNCH_V" + version + "\n"
        "        | " + macro + "_R1_COORDINATE_REVERSE_LAUNCH_V" + version + "\n"
        "        | " + macro + "_R1_FUSED_REVERSE_LAUNCH_V" + version + ",\n"
        "    " + scalar_macro + ",\n"
        "    sizeof(Scalar),\n"
        "    0u,\n"
        "    " + c_string(dialect.plugin_abi) + ",\n"
        "    " + c_string(metadata.at("artifact_id").get<std::string>()) + ",\n"
        "    " + c_string(metadata.at("contract_fingerprint").get<std::string>()) + ",\n"
        "    " + c_string(metadata.at("semantic_fingerprint").get<std::string>()) + ",\n"
        "    " + c_string(metadata.at("structure_fingerprint").get<std::string>()) + ",\n"
        "    " + number(metadata.at("channels").get<long long>()) + ",\n"
        "    " + number(metadata.at("embedding").get<long long>()) + ",\n"
        "    " + number(metadata.at("edge_l_max").get<long long>()) + ",\n"
        "    " + number(metadata.at("source_l_max").get<long long>()) + ",\n"
        + target_fields
        + "    forward_threads_per_block,\n"
          "    source_threads_per_block,\n"
          "    edge_threads_per_block,\n"
        + persistent_field
        + "    &r1_forward_launch,\n"
          "    &r1_coordinate_reverse_launch,\n"
          "};";
}

std::string tiled_forward_kernel(
    const std::string& args_type, const std::string& kernel_name,
    long long output_components, const std::string& owner_function,
    long long channel_tile_size, bool exported)
{
    const std::string prefix =
        exported ? "extern \"C\" __global__" : "__global__";
    const std::string tile = number(channel_tile_size);
    std::string out;
    out += prefix + " __launch_bounds__(forward_threads_per_block)\n";
    out += "void " + kernel_name + "(" + args_type + " args)\n";
    out += "{\n";
    out += "    auto* output = static_cast<Scalar*>(args.output);\n";
    out += "    const std::int64_t owners =\n";
    out += "        args.num_nodes * static_cast<std::int64_t>(" + tile + ");\n";
    out += "    const std::int64_t stride =\n";
    out += "        static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n";
    out += "    for (std::int64_t owner =\n";
    out += "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    out += "         owner < owners; owner += stride) {\n";
    out += "        const std::int32_t receiver = static_cast<std::int32_t>(\n";
    out += "            owner / static_cast<std::int64_t>(" + tile + "));\n";
    out += "        const std::int32_t local_channel = static_cast<std::int32_t>(\n";
    out += "            owner % static_cast<std::int64_t>(" + tile + "));\n";
    out += "        const std::int32_t channel =\n";
    out += "            static_cast<std::int32_t>(args.channel_begin) + local_channel;\n";
    out += "        " + owner_function + "(\n";
    out += "            &args, receiver, channel,\n";
    out += "            output + static_cast<std::size_t>(receiver)\n";
    out += "                * " + number(output_components * channel_tile_size) + ");\n";
    out += "    }\n";
    out += "}";
    return out;
}

std::string projected_forward_kernel(
    const nlohmann::json& groups, const std::string& args_type,
    const std::string& kernel_name, long long channels,
    long long projected_harmonics, long long output_components, bool exported)
{
    const std::string prefix =
        exported ? "extern \"C\" __global__" : "__global__";
    std::vector<std::string> projections;
    long long lme_offset = 0;
    long long weight_offset = 0;
    for (const auto& group : groups) {
        const long long l = group.at(0).get<long long>();
        const long long components = group.at(1).get<long long>();
        const long long multiplicity = group.at(2).get<long long>();
        projections.push_back(
            "        for (std::int32_t index = threadIdx.x;\n"
            "             index < "
            + number(components * channels)
            + R"(; index += blockDim.x) {
            const std::int32_t component = index / )"
            + number(channels)
            + R"(;
            const std::int32_t output_channel = index % )"
            + number(channels)
            + R"(;
            Scalar value = Scalar(0);
            for (std::int32_t eta = 0; eta < )"
            + number(multiplicity)
            + R"(; ++eta)
                for (std::int32_t input_channel = 0;
                     input_channel < )"
            + number(channels)
            + R"(; ++input_channel)
                    value += phi[
                        ()"
            + number(lme_offset)
            + " + component * " + number(multiplicity) + " + eta)\n"
            + "                            * " + number(channels)
            + R"( + input_channel]
                        * projection_weights[
                            )"
            + number(weight_offset)
            + "\n"
              "                            + (eta * "
            + number(channels) + " + input_channel) * " + number(channels)
            + "\n"
              "                            + output_channel];\n"
              "            output[(receiver * "
            + number(projected_harmonics) + " + " + number(l * l)
            + " + component)\n"
              "                * "
            + number(channels)
            + R"( + output_channel] = value;
        })");
        lme_offset += components * multiplicity;
        weight_offset += multiplicity * channels * channels;
    }
    return prefix
        + " __launch_bounds__(128)\n"
          "void "
        + kernel_name + "(" + args_type
        + R"( args)
{
    extern __shared__ unsigned char shared_bytes[];
    auto* phi = reinterpret_cast<Scalar*>(shared_bytes);
    const auto* projection_weights =
        static_cast<const Scalar*>(args.projection_weights);
    auto* output = static_cast<Scalar*>(args.output);
    for (std::int64_t receiver = blockIdx.x;
         receiver < args.num_nodes; receiver += gridDim.x) {
        for (std::int32_t channel = threadIdx.x; channel < )"
        + number(channels)
        + R"(;
             channel += blockDim.x)
            r1_projected_forward_owner(
                &args, static_cast<std::int32_t>(receiver), channel, phi);
        __syncthreads();
)"
        + join_lines(projections, "\n")
        + R"(
        __syncthreads();
    }
})";
}

std::string projected_reverse_kernel(
    const nlohmann::json& path_rows, const nlohmann::json& groups,
    const std::string& args_type, const std::string& kernel_name,
    long long channels, long long edge_harmonics, long long source_harmonics,
    long long projected_harmonics, long long output_components,
    long long subgroup_width, const GpuDialectSpec& dialect, bool exported)
{
    (void)output_components;
    const std::string prefix =
        exported ? "extern \"C\" __global__" : "__global__";
    const long long reverse_threads = 128;
    const long long subgroup_count = reverse_threads / subgroup_width;

    std::vector<std::string> reconstruction;
    long long lme_offset = 0;
    long long weight_offset = 0;
    for (const auto& group : groups) {
        const long long l = group.at(0).get<long long>();
        const long long components = group.at(1).get<long long>();
        const long long multiplicity = group.at(2).get<long long>();
        reconstruction.push_back(
            "        for (std::int32_t index = threadIdx.x;\n"
            "             index < "
            + number(components * multiplicity * channels)
            + ";\n"
              "             index += blockDim.x) {\n"
              "            const std::int32_t component =\n"
              "                index / "
            + number(multiplicity * channels)
            + ";\n"
              "            const std::int32_t remainder =\n"
              "                index % "
            + number(multiplicity * channels)
            + ";\n"
              "            const std::int32_t eta = remainder / "
            + number(channels)
            + ";\n"
              "            const std::int32_t input_channel = remainder % "
            + number(channels)
            + ";\n"
              "            Scalar value = Scalar(0);\n"
              "            for (std::int32_t output_channel = 0;\n"
              "                 output_channel < "
            + number(channels)
            + "; ++output_channel)\n"
              "                value += output_adjoint[\n"
              "                    (receiver * "
            + number(projected_harmonics) + " + " + number(l * l)
            + " + component)\n"
              "                        * "
            + number(channels)
            + " + output_channel]\n"
              "                    * projection_weights[\n"
              "                        "
            + number(weight_offset)
            + "\n"
              "                        + (eta * "
            + number(channels) + " + input_channel) * " + number(channels)
            + "\n"
              "                        + output_channel];\n"
              "            phi_adjoint[\n"
              "                ("
            + number(lme_offset) + " + component * " + number(multiplicity)
            + " + eta)\n"
              "                    * "
            + number(channels)
            + " + input_channel] = value;\n"
              "        }");
        lme_offset += components * multiplicity;
        weight_offset += multiplicity * channels * channels;
    }

    std::vector<std::string> path_blocks;
    const std::vector<long long> lm2_values = used_lm2(path_rows);
    std::string source_declarations;
    std::string source_stores;
    for (const long long lm2 : lm2_values) {
        if (!source_declarations.empty())
            source_declarations += "\n";
        source_declarations += "                Scalar source_value_"
            + number(lm2) + " = Scalar(0);";
        if (!source_stores.empty())
            source_stores += "\n";
        source_stores += "                if (source_value_" + number(lm2)
            + " != Scalar(0))\n"
              "                    atomicAdd(&source_adjoint[(static_cast<std::size_t>(source) * "
            + number(source_harmonics) + " + " + number(lm2) + ") * "
            + number(channels) + " + channel], source_value_" + number(lm2)
            + ");";
    }
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::string path = number(path_index);
        const RowsByLm1 rows_by_lm1 = group_by_lm1(rows);
        std::vector<std::string> statements{
            "                {",
            "                Scalar radial_value_" + path + " = Scalar(0);",
            "                Scalar radial_derivative_" + path + " = Scalar(0);",
            "                evaluate_radial(",
            "                    args.radial, edge_type, point, "
                + number(path_index * channels) + " + channel,",
            "                    radial_value_" + path + ", radial_derivative_"
                + path + ");",
        };
        for (const auto& [lm1_index, harmonic_rows] : rows_by_lm1) {
            const std::string lm1 = number(lm1_index);
            statements.push_back("                {");
            statements.push_back(
                "                const Scalar harmonic_value_" + path + "_" + lm1
                + " =");
            statements.push_back(
                "                    harmonics_values[edge_offset + " + lm1 + "];");
            statements.push_back(
                "                Scalar weighted_" + path + "_" + lm1
                + " = Scalar(0);");
            for (const auto& row : harmonic_rows) {
                std::string row_adjoint;
                for (const auto& term : row.at("terms")) {
                    if (!row_adjoint.empty())
                        row_adjoint += "\n                        + ";
                    row_adjoint += "Scalar("
                        + number_literal(term.at("coefficient")) + ") * phi_adjoint["
                        + number(int_field(term, "lme")) + " * " + number(channels)
                        + " + channel]";
                }
                const std::string row_index = number(int_field(row, "row"));
                statements.push_back("                {");
                statements.push_back(
                    "                const Scalar row_adjoint_" + row_index + " =");
                statements.push_back("                    " + row_adjoint + ";");
                statements.push_back(
                    "                source_value_" + number(int_field(row, "lm2"))
                    + " +=");
                statements.push_back("                    radial_value_" + path);
                statements.push_back(
                    "                    * harmonic_value_" + path + "_" + lm1);
                statements.push_back(
                    "                    * row_adjoint_" + row_index + ";");
                statements.push_back(
                    "                weighted_" + path + "_" + lm1 + " +=");
                statements.push_back(
                    "                    neighbor_features[(source_offset + "
                    + number(int_field(row, "lm2")) + ") * " + number(channels)
                    + " + channel] * row_adjoint_" + row_index + ";");
                statements.push_back("                }");
            }
            statements.push_back(
                "                local_force_x += radial_derivative_" + path);
            statements.push_back(
                "                    * weighted_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonic_value_" + path + "_" + lm1
                + " * x_over_r;");
            statements.push_back(
                "                local_force_y += radial_derivative_" + path);
            statements.push_back(
                "                    * weighted_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonic_value_" + path + "_" + lm1
                + " * y_over_r;");
            statements.push_back(
                "                local_force_z += radial_derivative_" + path);
            statements.push_back(
                "                    * weighted_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonic_value_" + path + "_" + lm1
                + " * z_over_r;");
            statements.push_back(
                "                const Scalar angular_" + path + "_" + lm1 + " =");
            statements.push_back(
                "                    radial_value_" + path + " * weighted_" + path
                + "_" + lm1 + ";");
            statements.push_back(
                "                local_force_x += angular_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonics_gradients[gradient_offset + " + lm1
                + "];");
            statements.push_back(
                "                local_force_y += angular_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonics_gradients[gradient_offset + "
                + number(edge_harmonics + lm1_index) + "];");
            statements.push_back(
                "                local_force_z += angular_" + path + "_" + lm1);
            statements.push_back(
                "                    * harmonics_gradients[gradient_offset + "
                + number(2 * edge_harmonics + lm1_index) + "];");
            statements.push_back("                }");
        }
        statements.push_back("                }");
        path_blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }

    const std::string width = number(subgroup_width);
    const std::string shuffle_x =
        shuffle_down(dialect, "local_force_x", "offset", width);
    const std::string shuffle_y =
        shuffle_down(dialect, "local_force_y", "offset", width);
    const std::string shuffle_z =
        shuffle_down(dialect, "local_force_z", "offset", width);
    const std::string block_shuffle_x =
        shuffle_down(dialect, "block_force_x", "offset", width);
    const std::string block_shuffle_y =
        shuffle_down(dialect, "block_force_y", "offset", width);
    const std::string block_shuffle_z =
        shuffle_down(dialect, "block_force_z", "offset", width);

    std::string out;
    out += prefix + " __launch_bounds__(128)\n";
    out += "void " + kernel_name + "(" + args_type + " args)\n";
    out += "{\n";
    out += "    extern __shared__ unsigned char shared_bytes[];\n";
    out += "    auto* phi_adjoint = reinterpret_cast<Scalar*>(shared_bytes);\n";
    out += "    __shared__ Scalar force_x_partials[" + number(subgroup_count) + "];\n";
    out += "    __shared__ Scalar force_y_partials[" + number(subgroup_count) + "];\n";
    out += "    __shared__ Scalar force_z_partials[" + number(subgroup_count) + "];\n";
    out += "    const std::int32_t lane = threadIdx.x % " + width + ";\n";
    out += "    const std::int32_t subgroup = threadIdx.x / " + width + ";\n";
    out += "    const auto* projection_weights =\n";
    out += "        static_cast<const Scalar*>(args.projection_weights);\n";
    out += "    const auto* output_adjoint =\n";
    out += "        static_cast<const Scalar*>(args.output_adjoint);\n";
    out += "    const auto* harmonics_values =\n";
    out += "        static_cast<const Scalar*>(args.harmonics_values);\n";
    out += "    const auto* harmonics_gradients =\n";
    out += "        static_cast<const Scalar*>(args.harmonics_gradients);\n";
    out += "    const auto* neighbor_features =\n";
    out += "        static_cast<const Scalar*>(args.neighbor_features);\n";
    out += "    auto* source_adjoint = static_cast<Scalar*>(args.source_adjoint);\n";
    out += "    for (std::int64_t receiver = blockIdx.x;\n";
    out += "         receiver < args.num_nodes; receiver += gridDim.x) {\n";
    out += join_lines(reconstruction, "\n") + "\n";
    out += "        __syncthreads();\n";
    out += "        const std::int32_t receiver_type =\n";
    out += "            args.type_to_active[args.node_types[receiver]];\n";
    out += "        const std::int32_t edge_begin = args.first_neigh[receiver];\n";
    out +=
        "        const std::int32_t edge_end = edge_begin + args.num_neigh[receiver];\n";
    out += "        for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n";
    out += "            const bool edge_active = edge_is_active(\n";
    out += "                args.cutoff, args.radius[edge]);\n";
    out += "            const std::int32_t source = edge_active\n";
    out += "                ? args.neigh_indices[edge] : 0;\n";
    out += "            const std::int32_t source_type = edge_active\n";
    out += "                ? args.type_to_active[args.neigh_types[edge]] : 0;\n";
    out += "            const std::int32_t edge_type = edge_active\n";
    out += "                ? pair_type(receiver_type, source_type,\n";
    out += "                    static_cast<std::int32_t>(args.active_type_count))\n";
    out += "                : 0;\n";
    out += "            const EvaluationPoint point = edge_active\n";
    out += "                ? evaluation_point(args.radial, args.radius[edge])\n";
    out += "                : EvaluationPoint{0, 0, 0, 0};\n";
    out +=
        "            const std::size_t coordinate_offset = static_cast<std::size_t>(3) * edge;\n";
    out += "            const std::size_t edge_offset = static_cast<std::size_t>(edge) * "
        + number(edge_harmonics) + ";\n";
    out +=
        "            const std::size_t gradient_offset = static_cast<std::size_t>(3) * edge_offset;\n";
    out += "            const std::size_t source_offset = static_cast<std::size_t>(source) * "
        + number(source_harmonics) + ";\n";
    for (const std::string axis : {"x", "y", "z"}) {
        const std::string suffix = axis == "x" ? std::string()
            : " + " + number(axis == "y" ? 1 : 2);
        out += "            const Scalar " + axis
            + "_over_r = !edge_active ? Scalar(0)\n";
        out += "                : args.coordinates_are_unit != 0\n";
        out += "                ? static_cast<Scalar>(reinterpret_cast<const float*>(args.xyz)[coordinate_offset"
            + suffix + "])\n";
        out += "                : static_cast<Scalar>(reinterpret_cast<const double*>(args.xyz)[coordinate_offset"
            + suffix + "]\n";
        out += "                    / args.radius[edge]);\n";
    }
    out += "            Scalar local_force_x = Scalar(0);\n";
    out += "            Scalar local_force_y = Scalar(0);\n";
    out += "            Scalar local_force_z = Scalar(0);\n";
    out += "            if (edge_active) {\n";
    out += "            for (std::int32_t channel = threadIdx.x; channel < "
        + number(channels) + ";\n";
    out += "                 channel += blockDim.x) {\n";
    out += source_declarations + "\n";
    out += join_lines(path_blocks, "\n") + "\n";
    out += source_stores + "\n";
    out += "            }\n";
    out += "            }\n";
    out += "            for (std::int32_t offset = " + number(subgroup_width / 2)
        + "; offset > 0;\n";
    out += "                 offset /= 2) {\n";
    out += "                local_force_x += " + shuffle_x + ";\n";
    out += "                local_force_y += " + shuffle_y + ";\n";
    out += "                local_force_z += " + shuffle_z + ";\n";
    out += "            }\n";
    out += "            if (lane == 0) {\n";
    out += "                force_x_partials[subgroup] = local_force_x;\n";
    out += "                force_y_partials[subgroup] = local_force_y;\n";
    out += "                force_z_partials[subgroup] = local_force_z;\n";
    out += "            }\n";
    out += "            __syncthreads();\n";
    out += "            if (subgroup == 0) {\n";
    out += "                Scalar block_force_x = lane < " + number(subgroup_count)
        + "\n";
    out += "                    ? force_x_partials[lane] : Scalar(0);\n";
    out += "                Scalar block_force_y = lane < " + number(subgroup_count)
        + "\n";
    out += "                    ? force_y_partials[lane] : Scalar(0);\n";
    out += "                Scalar block_force_z = lane < " + number(subgroup_count)
        + "\n";
    out += "                    ? force_z_partials[lane] : Scalar(0);\n";
    out += "                for (std::int32_t offset = " + number(subgroup_width / 2)
        + "; offset > 0;\n";
    out += "                     offset /= 2) {\n";
    out += "                    block_force_x += " + block_shuffle_x + ";\n";
    out += "                    block_force_y += " + block_shuffle_y + ";\n";
    out += "                    block_force_z += " + block_shuffle_z + ";\n";
    out += "                }\n";
    out += "                if (lane == 0) {\n";
    out += "                    args.directed_forces[coordinate_offset] -=\n";
    out += "                        static_cast<double>(block_force_x);\n";
    out += "                    args.directed_forces[coordinate_offset + 1] -=\n";
    out += "                        static_cast<double>(block_force_y);\n";
    out += "                    args.directed_forces[coordinate_offset + 2] -=\n";
    out += "                        static_cast<double>(block_force_z);\n";
    out += "                }\n";
    out += "            }\n";
    out += "            __syncthreads();\n";
    out += "        }\n";
    out += "        __syncthreads();\n";
    out += "    }\n";
    out += "}";
    return out;
}

std::string prepared_r1_reverse_kernel(
    const nlohmann::json& path_rows, const std::string& packet_type,
    const std::string& kernel_name, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long subgroup_width, long long tile_size,
    const GpuDialectSpec& dialect)
{
    if (dialect.backend != "cuda")
        throw std::invalid_argument("prepared R1 reverse is CUDA-only");
    if (tile_size != 32 && tile_size != 64)
        throw std::invalid_argument("prepared R1 reverse tile must be 32 or 64");
    if (subgroup_width != 32)
        throw std::invalid_argument(
            "prepared R1 reverse requires CUDA warp width 32");

    const std::vector<long long> lm2_values = used_lm2(path_rows);
    std::string receiver_adjoint_loads;
    for (long long lme = 0; lme < output_components; ++lme) {
        if (!receiver_adjoint_loads.empty())
            receiver_adjoint_loads += "\n";
        receiver_adjoint_loads += "        receiver_adjoint_shared[" + number(lme)
            + " * " + number(channels)
            + " + threadIdx.x] = output_adjoint["
              "(static_cast<std::size_t>(receiver) * "
            + number(output_components) + " + " + number(lme) + ") * "
            + number(channels) + " + threadIdx.x];";
    }
    std::string source_registers;
    std::string source_neighbors;
    std::string source_stores;
    for (const long long lm2 : lm2_values) {
        if (!source_registers.empty())
            source_registers += "\n";
        source_registers +=
            "                Scalar source_adjoint_" + number(lm2) + " = Scalar(0);";
        if (!source_neighbors.empty())
            source_neighbors += "\n";
        source_neighbors += "                const Scalar neighbor_" + number(lm2)
            + " = features[("
              "static_cast<std::size_t>(source) * "
            + number(source_harmonics) + " + " + number(lm2) + ") * "
            + number(channels) + " + channel];";
        if (!source_stores.empty())
            source_stores += "\n";
        source_stores += "                if (source_adjoint_" + number(lm2)
            + " != Scalar(0))\n"
              "                    atomicAdd(&source_adjoint[(static_cast<std::size_t>(source)"
              " * "
            + number(source_harmonics) + " + " + number(lm2) + ") * "
            + number(channels) + " + channel], source_adjoint_" + number(lm2)
            + ");";
    }
    std::vector<std::string> path_blocks;
    long long path_index = 0;
    for (const auto& rows : path_rows) {
        const std::vector<long long> lm1_values = sorted_lm1(rows);
        std::vector<std::string> statements{
            "                {",
            "                Scalar radial_value = Scalar(0);",
            "                Scalar radial_derivative = Scalar(0);",
            "                Scalar radial_force = Scalar(0);",
        };
        for (const long long lm : lm1_values) {
            statements.push_back(
                "                Scalar angular_force_" + number(lm)
                + " = Scalar(0);");
        }
        statements.push_back("                evaluate_radial(");
        statements.push_back(
            "                    args.radial, edge_pair, point, "
            + number(path_index * channels) + " + channel,");
        statements.push_back(
            "                    radial_value, radial_derivative);");
        for (const auto& row : rows) {
            std::string row_adjoint;
            for (const auto& term : row.at("terms")) {
                if (!row_adjoint.empty())
                    row_adjoint += "\n                        + ";
                row_adjoint += "Scalar("
                    + number_literal(term.at("coefficient"))
                    + ") * receiver_adjoint_shared[" + number(int_field(term, "lme"))
                    + " * " + number(channels) + " + channel]";
            }
            const std::string lm1 = number(int_field(row, "lm1"));
            const std::string lm2 = number(int_field(row, "lm2"));
            statements.push_back("                {");
            statements.push_back("                const Scalar row_adjoint = " + row_adjoint + ";");
            statements.push_back(
                "                const Scalar product = neighbor_" + lm2
                + " * row_adjoint;");
            statements.push_back(
                "                source_adjoint_" + lm2
                + " += radial_value * harmonics[" + lm1 + "] * row_adjoint;");
            statements.push_back(
                "                radial_force += radial_derivative * product"
                " * harmonics[" + lm1 + "];");
            statements.push_back(
                "                angular_force_" + lm1
                + " += radial_value * product;");
            statements.push_back("                }");
        }
        statements.push_back(
            "                local_force_x += radial_force * x_over_r;");
        statements.push_back(
            "                local_force_y += radial_force * y_over_r;");
        statements.push_back(
            "                local_force_z += radial_force * z_over_r;");
        for (const long long lm : lm1_values) {
            statements.push_back(
                "                local_force_x += angular_force_" + number(lm)
                + " * gradients[" + number(lm) + "];");
        }
        for (const long long lm : lm1_values) {
            statements.push_back(
                "                local_force_y += angular_force_" + number(lm)
                + " * gradients[" + number(edge_harmonics) + " + " + number(lm)
                + "];");
        }
        for (const long long lm : lm1_values) {
            statements.push_back(
                "                local_force_z += angular_force_" + number(lm)
                + " * gradients[" + number(2 * edge_harmonics) + " + "
                + number(lm) + "];");
        }
        statements.push_back("                }");
        path_blocks.push_back(join_lines(statements, "\n"));
        ++path_index;
    }

    const std::string width = number(subgroup_width);
    const std::string force_x =
        shuffle_down(dialect, "local_force_x", "offset", width);
    const std::string force_y =
        shuffle_down(dialect, "local_force_y", "offset", width);
    const std::string force_z =
        shuffle_down(dialect, "local_force_z", "offset", width);
    const long long scalar_size = 4;
    long long shared_bytes = staged_reverse_shared_memory_bytes(
        tile_size, edge_harmonics, source_harmonics, channels, scalar_size);
    shared_bytes += output_components * channels * scalar_size;
    if (shared_bytes > 48 * 1024)
        throw std::invalid_argument(
            "prepared R1 reverse exceeds the CUDA shared-memory limit");

    const std::string tile = number(tile_size);
    std::string out;
    out += "extern \"C\" __global__ __launch_bounds__(128)\n";
    out += "void " + kernel_name + "(" + packet_type + " args)\n";
    out += "{\n";
    out += "    using Scalar = float;\n";
    out += "    __shared__ int staged_edges[" + tile + "];\n";
    out += "    __shared__ int staged_sources[" + tile + "];\n";
    out += "    __shared__ int staged_active[" + tile + "];\n";
    out += "    __shared__ int staged_intervals[" + tile + "];\n";
    out += "    __shared__ Scalar staged_x[" + tile + "];\n";
    out += "    __shared__ Scalar staged_direction[" + number(tile_size * 3)
        + "];\n";
    out += "    __shared__ Scalar staged_harmonics["
        + number(tile_size * edge_harmonics) + "];\n";
    out += "    __shared__ Scalar staged_gradients["
        + number(tile_size * 3 * edge_harmonics) + "];\n";
    out += "    __shared__ Scalar receiver_adjoint_shared["
        + number(output_components * channels) + "];\n";
    out += "    const int lane = threadIdx.x % " + width + ";\n";
    out += "    const auto* radius = args.radius;\n";
    out += "    const auto* harmonics_values = static_cast<const Scalar*>(args.harmonics_values);\n";
    out += "    const auto* supplied_gradients = static_cast<const Scalar*>(args.harmonic_gradients);\n";
    out += "    const auto* features = static_cast<const Scalar*>(args.neighbor_features);\n";
    out += "    const auto* output_adjoint = static_cast<const Scalar*>(args.output_adjoint);\n";
    out += "    auto* source_adjoint = static_cast<Scalar*>(args.source_adjoint);\n";
    out += "    for (long long receiver = blockIdx.x; receiver < args.num_nodes; receiver += gridDim.x) {\n";
    out += receiver_adjoint_loads + "\n";
    out += "        __syncthreads();\n";
    out += "        const int receiver_segment_base =\n";
    out += "            static_cast<int>(receiver) * (static_cast<int>(args.active_type_count) + 1);\n";
    out += "        for (int segment = 0; segment < static_cast<int>(args.active_type_count); ++segment) {\n";
    out += "            const int first = args.receiver_pair_offsets[receiver_segment_base + segment];\n";
    out += "            const int last = args.receiver_pair_offsets[receiver_segment_base + segment + 1];\n";
    out += "            if (first >= last) continue;\n";
    out += "            const int edge_pair = args.prepared_pair_types[\n";
    out += "                args.receiver_pair_edges[first]];\n";
    out += "            for (int tile_begin = first; tile_begin < last; tile_begin += "
        + tile + ") {\n";
    out += "                const int tile_count = min(" + tile
        + ", last - tile_begin);\n";
    out += "            if (threadIdx.x < tile_count) {\n";
    out += "                const int slot = threadIdx.x;\n";
    out += "                const int edge = args.receiver_pair_edges[tile_begin + slot];\n";
    out += "                staged_edges[slot] = edge;\n";
    out += "                staged_sources[slot] = args.edge_sources[edge];\n";
    out += "                staged_active[slot] = args.active[edge];\n";
    out += "                staged_intervals[slot] = args.spline_intervals[edge];\n";
    out += "                staged_x[slot] = static_cast<const Scalar*>(args.local_coordinates)[edge];\n";
    out += "                const std::size_t coordinate = static_cast<std::size_t>(3) * edge;\n";
    out += "                const auto* direction = static_cast<const Scalar*>(args.compact_direction);\n";
    out += "                for (int component = 0; component < 3; ++component)\n";
    out += "                    staged_direction[slot * 3 + component] = direction[coordinate + component];\n";
    out += "                for (int lm = 0; lm < " + number(edge_harmonics)
        + "; ++lm)\n";
    out += "                    staged_harmonics[slot * " + number(edge_harmonics)
        + " + lm] =\n";
    out += "                        harmonics_values[static_cast<std::size_t>(edge) * "
        + number(edge_harmonics) + " + lm];\n";
    out += "                if (supplied_gradients != nullptr) {\n";
    out += "                    for (int value = 0; value < "
        + number(3 * edge_harmonics) + "; ++value)\n";
    out += "                        staged_gradients[slot * "
        + number(3 * edge_harmonics) + " + value] =\n";
    out += "                            supplied_gradients[static_cast<std::size_t>(edge) * "
        + number(3 * edge_harmonics) + " + value];\n";
    out += "                } else {\n";
    out += "                    direct_harmonic_gradients(\n";
    out += "                        args.compact_direction, args.coordinate_scalar_size, 1,\n";
    out += "                        coordinate, radius[edge],\n";
    out += "                        staged_gradients + slot * "
        + number(3 * edge_harmonics) + ");\n";
    out += "                }\n";
    out += "            }\n";
    out += "            __syncthreads();\n";
    out += "            for (int slot = 0; slot < tile_count; ++slot) {\n";
    out += "                if (staged_active[slot] == 0) continue;\n";
    out += "                const int edge = staged_edges[slot];\n";
    out += "                const int source = staged_sources[slot];\n";
    out += "                const EvaluationPoint point = {\n";
    out += "                    staged_intervals[slot], staged_x[slot],\n";
    out += "                    staged_x[slot] * staged_x[slot],\n";
    out += "                    staged_x[slot] * staged_x[slot] * staged_x[slot]};\n";
    out += "                const Scalar* harmonics = staged_harmonics + slot * "
        + number(edge_harmonics) + ";\n";
    out += "                const Scalar* gradients = staged_gradients + slot * "
        + number(3 * edge_harmonics) + ";\n";
    out += "                const Scalar x_over_r = staged_direction[slot * 3];\n";
    out += "                const Scalar y_over_r = staged_direction[slot * 3 + 1];\n";
    out += "                const Scalar z_over_r = staged_direction[slot * 3 + 2];\n";
    out += "                Scalar local_force_x = Scalar(0);\n";
    out += "                Scalar local_force_y = Scalar(0);\n";
    out += "                Scalar local_force_z = Scalar(0);\n";
    out += "                const int channel = threadIdx.x;\n";
    out += source_registers + "\n";
    out += source_neighbors + "\n";
    out += join_lines(path_blocks, "\n") + "\n";
    out += source_stores + "\n";
    out += "                for (int offset = " + number(subgroup_width / 2)
        + "; offset > 0; offset /= 2) {\n";
    out += "                    local_force_x += " + force_x + ";\n";
    out += "                    local_force_y += " + force_y + ";\n";
    out += "                    local_force_z += " + force_z + ";\n";
    out += "                }\n";
    out += "                if (lane == 0) {\n";
    out += "                    atomicAdd(args.directed_forces + 3 * edge,\n";
    out += "                        -static_cast<double>(local_force_x));\n";
    out += "                    atomicAdd(args.directed_forces + 3 * edge + 1,\n";
    out += "                        -static_cast<double>(local_force_y));\n";
    out += "                    atomicAdd(args.directed_forces + 3 * edge + 2,\n";
    out += "                        -static_cast<double>(local_force_z));\n";
    out += "                }\n";
    out += "            }\n";
    out += "            __syncthreads();\n";
    out += "        }\n";
    out += "        }\n";
    out += "    }\n";
    out += "}";
    return out;
}

} // namespace symmetrix::codegen::r1_detail
