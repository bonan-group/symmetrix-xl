// Standard R1 CUDA/HIP device artifact generators (M4 Task 3).
//
// Section-by-section mirror of symmetrix/jit_codegen.py:
//   _cuda_codegen_inputs / _hip_codegen_inputs -> cuda_inputs / hip_inputs
//   jit_r1_cuda_plugin_metadata                -> r1_cuda_plugin_metadata
//   factorized_hip_plugin_metadata             -> factorized_hip_plugin_metadata
//   render_jit_r1_cuda_plugin/_module          -> render_r1_cuda_plugin/_module
//   render_jit_r1_hip_plugin/_module           -> render_r1_hip_plugin/_module
//   _render_jit_r1_gpu_artifact                -> render_gpu_artifact
// The kernel bodies are in jit_codegen_r1_device_kernels.cpp; the leaf
// literals and identity components come from jit_codegen_core.
//
// The generation-version literal reaches the rendered identity through the
// artifact id only (jit-r1-gen<N>-...), exactly as it does for the host
// plugin: generation 15 was set once at Task 2 (R-M4.2) and this port
// inherits it, so no golden re-record is implied here.

#include "jit_codegen_core.hpp"
#include "jit_codegen_r1_device.hpp"
#include "jit_codegen_r1_host.hpp"
#include "jit_codegen_r1_kernels.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::codegen {
namespace {

using nlohmann::json;

// Python: R1Program.for_contract / asdict(R1Program). Contract
// normalization stays Python-side (R-M4.9), so the program is assembled from
// the already-normalized contract exactly as from_contract does.
json program_object(
    const json& normalized_contract, const std::string& precision,
    int packet_layout_version)
{
    precision_spec(precision);
    contract_groups(normalized_contract);
    json program = json::object();
    program["schema_version"] = 1;
    program["contract_json"] = canonical_json(normalized_contract);
    program["precision"] = precision;
    program["packet_layout_version"] = packet_layout_version;
    program["kernel_phases"] = json::array({"forward", "source", "edge"});
    return program;
}

json kernel_schedule(
    const std::string& edge_strategy, long long edge_logical_subgroup_width,
    long long edge_threads_per_block, long long persistent_blocks,
    const std::string& force_reduction, long long reverse_edge_tile)
{
    json schedule = json::object();
    schedule["schema_version"] = 1;
    schedule["edge_strategy"] = edge_strategy;
    schedule["edge_logical_subgroup_width"] = edge_logical_subgroup_width;
    schedule["forward_threads_per_block"] = 256;
    schedule["source_threads_per_block"] = 256;
    schedule["edge_threads_per_block"] = edge_threads_per_block;
    schedule["persistent_blocks_per_compute_unit"] = persistent_blocks;
    schedule["dynamic_shared_memory"] = 0;
    schedule["force_reduction"] = force_reduction;
    schedule["reverse_edge_tile"] = reverse_edge_tile;
    return schedule;
}

json cuda_target(long long compute_capability)
{
    json target = json::object();
    target["schema_version"] = 1;
    target["backend"] = "cuda";
    target["architecture"] = "sm_" + std::to_string(compute_capability);
    target["target_features"] = "";
    target["native_subgroup_width"] = 32;
    target["compiler_target"] = "compute_" + std::to_string(compute_capability);
    return target;
}

json hip_target(const json& target_metadata)
{
    json target = json::object();
    target["schema_version"] = 1;
    target["backend"] = "hip";
    target["architecture"] =
        target_metadata.at("target_architecture").get<std::string>();
    target["target_features"] =
        target_metadata.at("target_features").get<std::string>();
    target["native_subgroup_width"] =
        target_metadata.at("native_subgroup_width").get<long long>();
    target["compiler_target"] =
        target_metadata.at("raw_agent_target").get<std::string>();
    return target;
}

struct CodegenInputs {
    json program;
    json target;
    json schedule;
    json launch_plan;
};

// Python: jit_codegen._cuda_codegen_inputs.
CodegenInputs cuda_inputs(
    const json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options, const std::string& artifact_kind)
{
    if (options.reverse_edge_tile && artifact_kind != "module")
        throw std::invalid_argument(
            "prepared CUDA reverse staging requires a module artifact");
    if (options.reverse_edge_tile && options.precision != "float32")
        throw std::invalid_argument(
            "prepared CUDA reverse staging requires float32");
    if (options.reverse_edge_tile && options.force_reduction != "shared")
        throw std::invalid_argument(
            "prepared CUDA reverse staging requires shared force reduction");
    CodegenInputs inputs;
    inputs.program =
        program_object(normalized_contract, options.precision, 2);
    inputs.target = cuda_target(compute_capability);
    if (options.edge_strategy == "serial"
        && options.edge_logical_subgroup_width.has_value()
        && options.edge_logical_subgroup_width.value() != 1)
        throw std::invalid_argument(
            "serial edge schedules require logical subgroup width 1");
    const long long logical_width = options.edge_strategy == "serial"
        ? 1
        : !options.edge_logical_subgroup_width.has_value()
        ? 32
        : options.edge_logical_subgroup_width.value();
    inputs.schedule = kernel_schedule(
        options.edge_strategy, logical_width, options.edge_threads_per_block,
        options.persistent_blocks_per_compute_unit, options.force_reduction,
        options.reverse_edge_tile);
    inputs.launch_plan = gpu_launch_plan("cuda", artifact_kind);
    return inputs;
}

// Python: jit_codegen._hip_codegen_inputs.
CodegenInputs hip_inputs(
    const json& normalized_contract, const json& target_metadata,
    const R1HipDeviceOptions& options, const std::string& artifact_kind)
{
    CodegenInputs inputs;
    inputs.program =
        program_object(normalized_contract, options.precision, 1);
    inputs.target = hip_target(target_metadata);
    const long long native =
        target_metadata.at("native_subgroup_width").get<long long>();
    inputs.schedule = kernel_schedule(
        options.edge_strategy, options.edge_strategy == "wave" ? native : 1,
        options.edge_threads_per_block,
        options.persistent_blocks_per_compute_unit, "shared", 0);
    inputs.launch_plan = gpu_launch_plan("hip", artifact_kind);
    return inputs;
}

std::string upper_ascii(std::string text)
{
    for (char& letter : text)
        letter = static_cast<char>(std::toupper(static_cast<unsigned char>(letter)));
    return text;
}

// Python: the source text after _CUDA_PLUGIN_ABI_HEADER's removeprefix.
std::string plugin_preamble(const std::string& abi_header_text)
{
    static const std::string prefix = "#pragma once\n\n";
    if (abi_header_text.compare(0, prefix.size(), prefix) == 0)
        return abi_header_text.substr(prefix.size());
    return abi_header_text;
}

long long harmonic_count(long long l_max)
{
    return (l_max + 1) * (l_max + 1);
}

std::string number_field(const json& object, const char* key)
{
    return std::to_string(object.at(key).get<long long>());
}

// Python: jit_codegen._render_jit_r1_gpu_artifact.
std::string render_gpu_artifact(
    const json& normalized_contract, const json& metadata, const json& schedule,
    const r1_detail::GpuDialectSpec& dialect, const std::string& artifact_kind,
    const json& launch_plan, const std::string& abi_header_text)
{
    using r1_detail::number;
    const json path_rows = fixed_weight_path_rows(normalized_contract);
    const json groups = contract_groups(normalized_contract);
    const long long channels = metadata.at("channels").get<long long>();
    const long long edge_harmonics =
        harmonic_count(metadata.at("edge_l_max").get<long long>());
    const long long source_harmonics =
        harmonic_count(metadata.at("source_l_max").get<long long>());
    long long max_l = 0;
    for (const auto& group : groups)
        max_l = std::max(max_l, group.at(0).get<long long>());
    const long long projected_harmonics = harmonic_count(max_l);
    const long long output_components =
        metadata.at("output_components").get<long long>();
    const std::string precision = metadata.at("precision").get<std::string>();
    const std::string scalar_cpp =
        precision_spec(precision).at("cpp").get<std::string>();
    const bool shared_source_features = dialect.backend == "cuda"
        && precision == "float32" && channels == 128
        && source_harmonics == 4 && edge_harmonics == 16;
    const std::string device_qualifier =
        "__device__ __attribute__((always_inline)) inline";
    const std::string packet = dialect.packet_prefix;
    const std::string version = std::to_string(dialect.packet_version);
    const std::string radial_type = packet + "RadialSplineV" + version;
    const std::string forward_type = packet + "R1ForwardArgsV" + version;
    const std::string source_type = packet + "R1SourceArgsV" + version;
    const std::string edge_type = packet + "R1EdgeArgsV" + version;
    const std::string tiled_forward_type =
        packet + "R1TiledForwardArgsV" + version;
    const std::string tiled_source_type = packet + "R1TiledSourceArgsV" + version;
    const std::string tiled_edge_type = packet + "R1TiledEdgeArgsV" + version;
    const std::string projected_forward_type =
        packet + "R1ProjectedForwardArgsV" + version;
    const std::string projected_reverse_type =
        packet + "R1ProjectedReverseArgsV" + version;
    const std::string plugin_type = packet + "PluginV" + version;
    const std::string macro = "SYMMETRIX_JIT_" + upper_ascii(dialect.backend);
    const bool exported = artifact_kind == "module";

    std::string preamble;
    std::string forward_kernel;
    std::string source_kernel;
    std::string edge_kernel;
    std::string fused_reverse_kernel;
    std::string tiled_forward_kernel_name;
    std::string tiled_reverse_kernel_name;
    std::string projected_forward_kernel_name;
    std::string projected_reverse_kernel_name;
    std::string prepared_reverse_kernel_name;
    std::string kernel_namespace_end;
    if (exported) {
        if (!launch_plan.is_object())
            throw std::invalid_argument(
                "module rendering requires a launch plan");
        preamble = rtc_include_text(abi_header_text);
        const auto& symbols = launch_plan.at("exported_symbols");
        forward_kernel = symbols.at(0).get<std::string>();
        source_kernel = symbols.at(1).get<std::string>();
        edge_kernel = symbols.at(2).get<std::string>();
        fused_reverse_kernel =
            launch_plan.at("fused_reverse_symbol").get<std::string>();
        tiled_forward_kernel_name =
            "symmetrix_factorized_tiled_forward_v" + version;
        tiled_reverse_kernel_name =
            "symmetrix_factorized_tiled_reverse_v" + version;
        projected_forward_kernel_name =
            "symmetrix_factorized_projected_forward_v" + version;
        projected_reverse_kernel_name =
            "symmetrix_factorized_projected_reverse_v" + version;
        prepared_reverse_kernel_name = "symmetrix_factorized_prepared_reverse_v3";
        kernel_namespace_end = "\n} // namespace\n";
    } else {
        preamble = plugin_preamble(abi_header_text) + "\n\n#include <"
            + dialect.runtime_header
            + ">\n\n#include <cmath>\n#include <cstddef>\n#include <cstdint>";
        forward_kernel = "r1_forward_kernel";
        source_kernel = "r1_source_kernel";
        edge_kernel = "r1_edge_kernel";
        fused_reverse_kernel = "r1_reverse_fused_kernel";
    }
    const std::string row_loaders = r1_detail::row_loaders(
        path_rows, channels, output_components, source_type, edge_type,
        device_qualifier, "Scalar", true);
    const std::string forward_owner = r1_detail::forward_owner(
        path_rows, channels, edge_harmonics, source_harmonics,
        output_components, forward_type, device_qualifier, "Scalar", true,
        "r1_forward_owner", "", "channel");
    std::string tiled_forward_owner;
    std::string projected_forward_owner;
    if (exported) {
        tiled_forward_owner = r1_detail::forward_owner(
            path_rows, channels, edge_harmonics, source_harmonics,
            output_components, tiled_forward_type, device_qualifier, "Scalar",
            true, "r1_tiled_forward_owner", "64",
            "channel - static_cast<std::int32_t>(args->channel_begin)");
        projected_forward_owner = r1_detail::forward_owner(
            path_rows, channels, edge_harmonics, source_harmonics,
            output_components, projected_forward_type, device_qualifier,
            "Scalar", true, "r1_projected_forward_owner", "", "channel");
    }
    const std::string source_owner = r1_detail::source_owner(
        path_rows, channels, edge_harmonics, source_harmonics, source_type,
        device_qualifier, "Scalar", true);
    std::string edge_owner;
    if (schedule.at("edge_strategy").get<std::string>() == "wave") {
        edge_owner = r1_detail::wave_edge_owner(
            path_rows, edge_type, channels, edge_harmonics, source_harmonics,
            schedule.at("edge_logical_subgroup_width").get<long long>(),
            dialect, device_qualifier);
    } else {
        edge_owner = r1_detail::edge_owner(
            path_rows, channels, edge_harmonics, source_harmonics, edge_type,
            device_qualifier, "Scalar", true);
    }

    const std::string spline_helpers = r1_detail::gpu_spline_helpers(
        radial_type, device_qualifier, precision == "float32");
    const std::string harmonic_helpers =
        r1_detail::direct_harmonic_gradient_helper(
            device_qualifier, edge_harmonics);

    std::string out;
    out += "// Generated by symmetrix.jit_codegen. Do not edit.\n";
    out += preamble + "\n\n";
    out += "namespace {\n\n";
    out += "using Scalar = " + scalar_cpp + ";\n\n";
    out += "constexpr std::int32_t forward_threads_per_block =\n    "
        + number_field(schedule, "forward_threads_per_block") + ";\n";
    out += "constexpr std::int32_t source_threads_per_block =\n    "
        + number_field(schedule, "source_threads_per_block") + ";\n";
    out += "constexpr std::int32_t edge_threads_per_block =\n    "
        + number_field(schedule, "edge_threads_per_block") + ";\n";
    out += "constexpr std::int32_t reverse_threads_per_block =\n    64;\n\n";
    out += spline_helpers + "\n\n";
    out += harmonic_helpers + "\n\n";
    out += row_loaders + "\n\n";
    out += forward_owner + "\n\n";
    out += tiled_forward_owner + "\n\n";
    out += projected_forward_owner + "\n\n";
    out += source_owner + "\n\n";
    out += edge_owner + "\n\n";
    out += kernel_namespace_end;
    out += exported ? "extern \"C\" " : "";
    out += "__global__ void " + forward_kernel + "(" + forward_type + " args)\n";
    out += "{\n";
    out += "    const std::int64_t owner_count = args.num_nodes * "
        + number(channels) + ";\n";
    out +=
        "    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n";
    out += "    for (std::int64_t owner =\n";
    out +=
        "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    out += "         owner < owner_count; owner += stride) {\n";
    out += "        r1_forward_owner(\n";
    out += "            &args,\n";
    out += "            static_cast<std::int32_t>(owner / " + number(channels)
        + "),\n";
    out += "            static_cast<std::int32_t>(owner % " + number(channels)
        + "),\n";
    out += "            static_cast<Scalar*>(args.output)\n";
    out += "                + (owner / " + number(channels) + ") * "
        + number(output_components * channels) + ");\n";
    out += "    }\n";
    out += "}\n\n";
    out += exported ? "extern \"C\" " : "";
    out += "__global__ void " + source_kernel + "(" + source_type + " args)\n";
    out += "{\n";
    out += "    const std::int64_t owner_count = args.num_nodes * "
        + number(channels) + ";\n";
    out +=
        "    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;\n";
    out += "    for (std::int64_t owner =\n";
    out +=
        "             static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    out += "         owner < owner_count; owner += stride) {\n";
    out += "        r1_compensated_source_owner(\n";
    out += "            &args,\n";
    out += "            static_cast<std::int32_t>(owner / " + number(channels)
        + "),\n";
    out += "            static_cast<std::int32_t>(owner % " + number(channels)
        + "));\n";
    out += "    }\n";
    out += "}\n\n";
    out += r1_detail::r1_edge_kernel(edge_type, schedule, edge_kernel, exported);
    out += "\n\n";

    r1_detail::FusedReverseRequest reverse_request;
    reverse_request.source_type = source_type;
    reverse_request.edge_type = edge_type;
    reverse_request.kernel_name = fused_reverse_kernel;
    reverse_request.channels = channels;
    reverse_request.edge_harmonics = edge_harmonics;
    reverse_request.source_harmonics = source_harmonics;
    reverse_request.output_components = output_components;
    reverse_request.subgroup_width =
        metadata.value("native_subgroup_width", 32LL);
    reverse_request.exported = exported;
    reverse_request.shared_source_features = shared_source_features;
    reverse_request.force_reduction =
        schedule.at("force_reduction").get<std::string>();
    out += r1_detail::r1_fused_reverse_kernel(
        path_rows, reverse_request, dialect);
    out += "\n";
    const long long reverse_edge_tile =
        schedule.at("reverse_edge_tile").get<long long>();
    if (exported && reverse_edge_tile) {
        out += r1_detail::prepared_r1_reverse_kernel(
            path_rows, packet + "R1PreparedReverseArgsV3",
            prepared_reverse_kernel_name, channels, edge_harmonics,
            source_harmonics, output_components,
            metadata.value("native_subgroup_width", 32LL), reverse_edge_tile,
            dialect);
    }
    out += "\n";
    if (exported) {
        r1_detail::FusedReverseRequest tiled_request;
        tiled_request.source_type = tiled_source_type;
        tiled_request.edge_type = tiled_edge_type;
        tiled_request.kernel_name = tiled_reverse_kernel_name;
        tiled_request.channels = channels;
        tiled_request.edge_harmonics = edge_harmonics;
        tiled_request.source_harmonics = source_harmonics;
        tiled_request.output_components = output_components;
        tiled_request.subgroup_width =
            metadata.value("native_subgroup_width", 32LL);
        tiled_request.exported = true;
        tiled_request.channel_tiled = true;
        tiled_request.channel_tile_size = 64;
        tiled_request.compact_source_owners = true;
        tiled_request.compact_source_ids = true;
        tiled_request.shared_source_features = shared_source_features;
        out += r1_detail::tiled_forward_kernel(
            tiled_forward_type, tiled_forward_kernel_name, output_components,
            "r1_tiled_forward_owner", 64, true);
        out += "\n\n";
        out += r1_detail::r1_fused_reverse_kernel(
            path_rows, tiled_request, dialect);
    }
    out += "\n";
    if (exported) {
        out += r1_detail::projected_forward_kernel(
            groups, projected_forward_type, projected_forward_kernel_name,
            channels, projected_harmonics, output_components, true);
        out += "\n";
        out += r1_detail::projected_reverse_kernel(
            path_rows, groups, projected_reverse_type,
            projected_reverse_kernel_name, channels, edge_harmonics,
            source_harmonics, projected_harmonics, output_components,
            metadata.value("native_subgroup_width", 32LL), dialect, true);
    }
    out += "\n";

    if (exported) {
        out += "\n";
        out += "extern \"C\" __device__ __constant__ char\n";
        out += "symmetrix_factorized_contract_fingerprint[] =\n";
        out += "    "
            + c_string(
                metadata.at("contract_fingerprint").get<std::string>())
            + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_packet_abi_version = 4;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_forward_threads_per_block =\n";
        out += "    " + number_field(schedule, "forward_threads_per_block") + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_source_threads_per_block =\n";
        out += "    " + number_field(schedule, "source_threads_per_block") + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_edge_threads_per_block =\n";
        out += "    " + number_field(schedule, "edge_threads_per_block") + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_reverse_threads_per_block =\n";
        out += "    64;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_prepared_reverse_threads_per_block =\n";
        out += "    128;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_reverse_physical_launch_count = 1;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_tiled_forward_threads_per_block =\n";
        out += "    " + number_field(schedule, "forward_threads_per_block") + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_tiled_reverse_threads_per_block = 64;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_projected_threads_per_block = 128;\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_projected_shared_memory_bytes =\n";
        out += "    "
            + number(
                output_components * channels
                * metadata.at("scalar_size").get<long long>())
            + ";\n";
        out += "extern \"C\" __device__ __constant__ int\n";
        out += "symmetrix_factorized_persistent_blocks_per_compute_unit =\n";
        out += "    "
            + number_field(schedule, "persistent_blocks_per_compute_unit")
            + ";\n";
        if (dialect.backend == "hip") {
            out += "extern \"C\" __device__ __constant__ int\n";
            out += "symmetrix_factorized_edge_logical_subgroup_width =\n";
            out += "    "
                + number_field(schedule, "edge_logical_subgroup_width") + ";\n";
        }
        return out;
    }

    const std::string error_prefix = dialect.error_prefix;
    out += "\n\n";
    out += "inline std::int32_t launch_blocks(\n";
    out += "    std::int64_t work_items,\n";
    out += "    std::int32_t threads_per_block,\n";
    out += "    std::int32_t persistent_blocks)\n";
    out += "{\n";
    out += "    const std::int64_t required =\n";
    out += "        work_items / threads_per_block\n";
    out += "        + (work_items % threads_per_block != 0);\n";
    out += "    return static_cast<std::int32_t>(\n";
    out += "        required < persistent_blocks ? required : persistent_blocks);\n";
    out += "}\n";
    out += "\n";
    out += "std::int32_t r1_forward_launch(\n";
    out += "    const " + forward_type + "* args,\n";
    out += "    void* stream,\n";
    out += "    std::int32_t persistent_blocks)\n";
    out += "{\n";
    out += "    if (args == nullptr\n";
    out += "        || args->struct_size < sizeof(" + forward_type + ")\n";
    out += "        || args->radial.struct_size < sizeof(" + radial_type + ")\n";
    out +=
        "        || args->num_nodes < 0 || args->num_nodes > INT32_MAX\n";
    out +=
        "        || args->num_edges < 0 || args->num_edges > INT32_MAX\n";
    out +=
        "        || !std::isfinite(args->cutoff) || args->cutoff <= 0.0\n";
    out +=
        "        || args->active_type_count == 0 || persistent_blocks <= 0)\n";
    out += "        return static_cast<std::int32_t>(" + error_prefix
        + "ErrorInvalidValue);\n";
    out += "    if (args->num_nodes == 0)\n";
    out += "        return static_cast<std::int32_t>(" + error_prefix
        + "Success);\n";
    out += "    const std::int64_t owner_count = args->num_nodes * "
        + number(channels) + ";\n";
    out += "    const std::int32_t blocks = launch_blocks(\n";
    out += "        owner_count, forward_threads_per_block, persistent_blocks);\n";
    out += "    const " + forward_type + " launch_args = *args;\n";
    out += "    r1_forward_kernel<<<\n";
    out += "        blocks, forward_threads_per_block, 0,\n";
    out += "        reinterpret_cast<" + error_prefix + "Stream_t>(stream)>>>("
        "launch_args);\n";
    out += "    return static_cast<std::int32_t>(" + error_prefix
        + "PeekAtLastError());\n";
    out += "}\n";
    out += "\n";
    out += "std::int32_t r1_coordinate_reverse_launch(\n";
    out += "    const " + source_type + "* source_args,\n";
    out += "    const " + edge_type + "* edge_args,\n";
    out += "    void* stream,\n";
    out += "    std::int32_t persistent_blocks)\n";
    out += "{\n";
    out += "    if (source_args == nullptr || edge_args == nullptr\n";
    out += "        || source_args->struct_size < sizeof(" + source_type + ")\n";
    out += "        || edge_args->struct_size < sizeof(" + edge_type + ")\n";
    out += "        || source_args->radial.struct_size\n";
    out += "            < sizeof(" + radial_type + ")\n";
    out += "        || edge_args->radial.struct_size\n";
    out += "            < sizeof(" + radial_type + ")\n";
    out +=
        "        || source_args->num_nodes < 0 || source_args->num_nodes > INT32_MAX\n";
    out +=
        "        || source_args->num_edges < 0 || source_args->num_edges > INT32_MAX\n";
    out += "        || source_args->num_edges != edge_args->num_edges\n";
    out +=
        "        || source_args->active_type_count != edge_args->active_type_count\n";
    out += "        || source_args->cutoff != edge_args->cutoff\n";
    out +=
        "        || !std::isfinite(source_args->cutoff) || source_args->cutoff <= 0.0\n";
    out +=
        "        || source_args->active_type_count == 0 || persistent_blocks <= 0)\n";
    out += "        return static_cast<std::int32_t>(" + error_prefix
        + "ErrorInvalidValue);\n";
    out += "    if (source_args->num_nodes == 0 || source_args->num_edges == 0)\n";
    out += "        return static_cast<std::int32_t>(" + error_prefix
        + "Success);\n";
    out += "\n";
    out += "    const auto gpu_stream = reinterpret_cast<" + error_prefix
        + "Stream_t>(stream);\n";
    out += "    const std::int32_t reverse_blocks = static_cast<std::int32_t>(\n";
    out += "        source_args->num_nodes < persistent_blocks\n";
    out += "            ? source_args->num_nodes : persistent_blocks);\n";
    out += "    const " + source_type + " source_launch_args = *source_args;\n";
    out += "    const " + edge_type + " edge_launch_args = *edge_args;\n";
    out += "    r1_reverse_fused_kernel<<<\n";
    out += "        reverse_blocks, reverse_threads_per_block, 0, gpu_stream>>>(\n";
    out += "            source_launch_args, edge_launch_args);\n";
    out += "    return static_cast<std::int32_t>(" + error_prefix
        + "PeekAtLastError());\n";
    out += "}\n";
    out += "\n";
    out += r1_detail::r1_plugin_descriptor(
        metadata, schedule, dialect, plugin_type, macro);
    out += "\n\n";
    out += "} // namespace\n";
    out += "\n";
    out += "extern \"C\" " + dialect.export_macro + "\n";
    out += "const " + plugin_type + "* " + dialect.query_symbol + "()\n";
    out += "{\n";
    out += "    return &plugin;\n";
    out += "}\n";
    return out;
}

// Python: jit_codegen.jit_r1_cuda_plugin_metadata.
json cuda_metadata(
    const json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options)
{
    if (compute_capability <= 0 || compute_capability > 999)
        throw std::invalid_argument(
            "CUDA compute capability must be an integer in [1, 999]");
    const CodegenInputs inputs = cuda_inputs(
        normalized_contract, compute_capability, options,
        options.reverse_edge_tile ? "module" : "plugin");
    json metadata = r1_host_plugin_metadata(
        normalized_contract, options.artifact_id, options.precision);
    if (options.reverse_edge_tile) {
        const json& schedule = inputs.schedule;
        const std::string suffix = "-fr-"
            + schedule.at("force_reduction").get<std::string>() + "-rt-"
            + number_field(schedule, "reverse_edge_tile");
        std::string artifact_id = metadata.at("artifact_id").get<std::string>();
        if (artifact_id.size() < suffix.size()
            || artifact_id.compare(
                   artifact_id.size() - suffix.size(), suffix.size(), suffix)
                != 0) {
            artifact_id += suffix;
            metadata["artifact_id"] = artifact_id;
        }
    }
    const long long source_l_max = metadata.at("source_l_max").get<long long>();
    const json& schedule = inputs.schedule;
    metadata["abi"] = "symmetrix.jit.cuda-plugin/2";
    metadata["abi_version"] = 2;
    metadata["target_compute_capability"] = compute_capability;
    metadata["forward_threads_per_block"] =
        schedule.at("forward_threads_per_block").get<long long>();
    metadata["source_threads_per_block"] =
        schedule.at("source_threads_per_block").get<long long>();
    metadata["edge_threads_per_block"] =
        schedule.at("edge_threads_per_block").get<long long>();
    metadata["reverse_threads_per_block"] = 64;
    metadata["reverse_shared_memory_bytes"] = (source_l_max + 1)
            * (source_l_max + 1) * metadata.at("channels").get<long long>()
        * metadata.at("scalar_size").get<long long>();
    metadata["persistent_blocks_per_compute_unit"] =
        schedule.at("persistent_blocks_per_compute_unit").get<long long>();
    metadata["reverse_strategy"] = "fused_source_edge";
    metadata["edge_strategy"] = schedule.at("edge_strategy");
    metadata["edge_logical_subgroup_width"] =
        schedule.at("edge_logical_subgroup_width").get<long long>();
    metadata["force_reduction"] = schedule.at("force_reduction");
    metadata["reverse_edge_tile"] = schedule.at("reverse_edge_tile");
    metadata["prepared_edge_mode"] =
        options.reverse_edge_tile ? "staged_reverse_v3" : "none";
    metadata["prepared_edge_schema_version"] = 3;
    metadata["prepared_edge_schema_identity"] =
        "symmetrix.jit.cuda.r1-prepared-reverse/3";
    metadata["prepared_pair_convention"] = "unordered-lower-triangular";
    metadata["prepared_gradient_modes"] =
        json{{"recomputed", 0}, {"supplied", 1}};
    metadata["prepared_edge_capability"] = options.reverse_edge_tile != 0;
    metadata["reverse_subgroup_count"] = 128
        / schedule.at("edge_logical_subgroup_width").get<long long>();
    metadata["staged_reverse_shared_memory_limit"] = 48 * 1024;
    metadata["staged_reverse_admission"] =
        options.reverse_edge_tile ? "admitted-v3" : "rejected-until-v3";
    metadata["gpu_codegen"] = json::parse(gpu_codegen_identity(
        inputs.program, inputs.target, inputs.schedule, inputs.launch_plan));
    return metadata;
}

// Python: jit_codegen.factorized_hip_plugin_metadata.
json hip_metadata(
    const json& normalized_contract, const json& target,
    const R1HipDeviceOptions& options)
{
    const json target_metadata = hip_target_metadata(target);
    json metadata = r1_host_plugin_metadata(
        normalized_contract, options.artifact_id, options.precision);
    for (const char* key :
         {"raw_agent_target", "target_architecture", "target_features",
          "native_subgroup_width"})
        metadata[key] = target_metadata.at(key);
    if (options.edge_strategy != "wave" && options.edge_strategy != "serial")
        throw std::invalid_argument(
            "HIP R1 edge strategy must be 'wave' or 'serial'");
    const long long subgroup_width =
        metadata.at("native_subgroup_width").get<long long>();
    const long long threads = options.edge_threads_per_block;
    if (threads < 64 || threads > 1024 || (threads & (threads - 1)) != 0)
        throw std::invalid_argument(
            "HIP R1 edge threads per block must be a power of two in [64, "
            "1024]");
    if (threads % subgroup_width)
        throw std::invalid_argument(
            "HIP R1 edge threads per block must be a subgroup multiple");
    const long long blocks = options.persistent_blocks_per_compute_unit;
    if (blocks < 1 || blocks > 32)
        throw std::invalid_argument(
            "HIP R1 persistent blocks per compute unit must be in [1, 32]");
    if (options.edge_strategy == "wave"
        && (subgroup_width > 64 || (subgroup_width & (subgroup_width - 1)) != 0))
        throw std::invalid_argument(
            "HIP R1 wave edge strategy requires a power-of-two subgroup up to "
            "64");
    const long long source_l_max = metadata.at("source_l_max").get<long long>();
    metadata["abi"] = "symmetrix.jit.hip-plugin/1";
    metadata["abi_version"] = 1;
    metadata["forward_threads_per_block"] = 256;
    metadata["source_threads_per_block"] = 256;
    metadata["edge_threads_per_block"] = threads;
    metadata["reverse_threads_per_block"] = 64;
    metadata["reverse_shared_memory_bytes"] = (source_l_max + 1)
            * (source_l_max + 1) * metadata.at("channels").get<long long>()
        * metadata.at("scalar_size").get<long long>();
    metadata["persistent_blocks_per_compute_unit"] = blocks;
    metadata["reverse_strategy"] = "fused_source_edge";
    metadata["edge_strategy"] = options.edge_strategy;
    metadata["edge_logical_subgroup_width"] =
        options.edge_strategy == "wave" ? subgroup_width : 1;
    const CodegenInputs inputs = hip_inputs(
        normalized_contract, metadata, options, "plugin");
    metadata["gpu_codegen"] = json::parse(gpu_codegen_identity(
        inputs.program, inputs.target, inputs.schedule, inputs.launch_plan));
    return metadata;
}

} // namespace

nlohmann::json r1_cuda_plugin_metadata(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options)
{
    return cuda_metadata(normalized_contract, compute_capability, options);
}

std::string render_r1_cuda_plugin(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options, const std::string& abi_header_text)
{
    const nlohmann::json metadata =
        cuda_metadata(normalized_contract, compute_capability, options);
    const CodegenInputs inputs =
        cuda_inputs(normalized_contract, compute_capability, options, "plugin");
    return render_gpu_artifact(
        normalized_contract, metadata, inputs.schedule, r1_detail::cuda_dialect(),
        "plugin", nlohmann::json(), abi_header_text);
}

std::string render_r1_cuda_module(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options, const std::string& abi_header_text)
{
    const nlohmann::json metadata =
        cuda_metadata(normalized_contract, compute_capability, options);
    const CodegenInputs inputs =
        cuda_inputs(normalized_contract, compute_capability, options, "module");
    return render_gpu_artifact(
        normalized_contract, metadata, inputs.schedule, r1_detail::cuda_dialect(),
        "module", inputs.launch_plan, abi_header_text);
}

nlohmann::json factorized_hip_plugin_metadata(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options)
{
    return hip_metadata(normalized_contract, target, options);
}

std::string render_r1_hip_plugin(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options, const std::string& abi_header_text)
{
    const nlohmann::json metadata =
        hip_metadata(normalized_contract, target, options);
    const CodegenInputs inputs = hip_inputs(
        normalized_contract, metadata, options, "plugin");
    return render_gpu_artifact(
        normalized_contract, metadata, inputs.schedule, r1_detail::hip_dialect(),
        "plugin", nlohmann::json(), abi_header_text);
}

std::string render_r1_hip_module(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options, const std::string& abi_header_text)
{
    const nlohmann::json metadata =
        hip_metadata(normalized_contract, target, options);
    const CodegenInputs inputs = hip_inputs(
        normalized_contract, metadata, options, "module");
    return render_gpu_artifact(
        normalized_contract, metadata, inputs.schedule, r1_detail::hip_dialect(),
        "module", inputs.launch_plan, abi_header_text);
}

} // namespace symmetrix::codegen
