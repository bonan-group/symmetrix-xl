#pragma once

// Internal kernel-body renderers shared by the two standard R1 generators:
// the host plugin (jit_codegen_r1_host.cpp) and the CUDA/HIP device artifacts
// (jit_codegen_r1_device.cpp).
//
// Python sources (symmetrix/jit_codegen.py):
//   _render_row_loaders                  -> row_loaders
//   _render_edge_owner                   -> edge_owner
//   _render_direct_harmonic_gradient_helper
//                                        -> direct_harmonic_gradient_helper
// Each of these renders the same text for both families; only the packet type
// names, the scalar type, and the opaque-pointer spelling differ, so the
// parameters mirror the Python keyword surface and the host defaults
// reproduce the host plugin's call exactly.
//
// Not installed and not part of the public codegen surface: these are the
// generator-internal string builders. The byte-parity contracts live in
// test_cpp_jit_r1_host_plugin.py (host form) and test_cpp_jit_r1_device.py
// (device form), as recorded source digests captured while the Python
// generator was still the live oracle.

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace symmetrix::codegen::r1_detail {

// Small JSON/str helpers the R1 renderers share (Python: repr/template
// formatting). `number_literal` renders a contract coefficient as Python
// repr text: ints keep their integral spelling, floats the float.__repr__
// spelling, so Scalar(1) and Scalar(1.0) stay distinct.
long long int_field(const nlohmann::json& object, const char* key);
std::string number(long long value);
std::string number_literal(const nlohmann::json& value);
std::string join_lines(
    const std::vector<std::string>& blocks, const std::string& separator);

// Python: jit_codegen._render_row_loaders.
std::string row_loaders(
    const nlohmann::json& path_rows, long long channels,
    long long output_components,
    const std::string& source_args_type = "SymmetrixJitHostR1SourceArgsV1",
    const std::string& edge_args_type = "SymmetrixJitHostR1EdgeArgsV1",
    const std::string& qualifier = "inline",
    const std::string& scalar_type = "float", bool opaque_pointers = false);

// Python: jit_codegen._render_edge_owner (the serial edge owner; the wave
// form is device-only and lives with the device renderers).
std::string edge_owner(
    const nlohmann::json& path_rows, long long channels, long long edge_harmonics,
    long long source_harmonics,
    const std::string& args_type = "SymmetrixJitHostR1EdgeArgsV1",
    const std::string& qualifier = "", const std::string& scalar_type = "float",
    bool opaque_pointers = false);

// Python: jit_codegen._render_tiled_host_forward_owner / _source_owner. The
// host-plugin assembler (jit_codegen_r1_host.cpp) owns the definitions; the
// Metal generator (jit_codegen_metal.cpp) consumes them with single-channel
// tiles so the MSL kernels reuse the host owners. Host defaults only: both
// call sites ask for the SymmetrixJitHostR1*ArgsV1 packets and float scalars.
std::string render_tiled_host_forward_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long channel_tile);

std::string render_tiled_host_source_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long channel_tile);

// Python: jit_codegen._render_direct_harmonic_gradient_helper. `index_type`
// types the emitted gradient loop only; the R0 operator module passes "int"
// where the R1 artifacts keep the default, exactly as the Python call sites
// do.
std::string direct_harmonic_gradient_helper(
    const std::string& device_qualifier, long long edge_harmonics,
    const std::string& index_type = "std::int32_t");

// ---------------------------------------------------------------------------
// Device kernel bodies (jit_codegen_r1_device_kernels.cpp). The device
// artifact renderer owns the assembly; these are its sections, each a
// section-by-section mirror of the Python template.
// ---------------------------------------------------------------------------

// Python: jit_codegen.GpuDialect (CUDA_DIALECT / HIP_DIALECT).
struct GpuDialectSpec {
    std::string backend;
    std::string packet_prefix;
    int packet_version = 0;
    std::string plugin_abi;
    int plugin_abi_version = 0;
    std::string runtime_header;
    std::string error_prefix;
    std::string query_symbol;
    std::string export_macro;
    std::string shuffle_down_template;
};

const GpuDialectSpec& cuda_dialect();
const GpuDialectSpec& hip_dialect();

// Python: GpuDialect.shuffle_down.
std::string shuffle_down(
    const GpuDialectSpec& dialect, const std::string& value,
    const std::string& offset, const std::string& width);

// Python: jit_codegen._render_gpu_spline_helpers. Shared with the MH1 device
// path (mh1_jit_codegen), so both families render it from here.
std::string gpu_spline_helpers(
    const std::string& radial_type, const std::string& device_qualifier,
    bool precision_matched_coordinates, bool include_active_edge_helper = true);

// Python: jit_codegen._render_forward_owner.
std::string forward_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, const std::string& args_type,
    const std::string& qualifier, const std::string& scalar_type,
    bool opaque_pointers, const std::string& function_name,
    const std::string& output_channel_stride,
    const std::string& output_channel_index);

// Python: jit_codegen._render_source_owner.
std::string source_owner(
    const nlohmann::json& path_rows, long long channels,
    long long edge_harmonics, long long source_harmonics,
    const std::string& args_type, const std::string& qualifier,
    const std::string& scalar_type, bool opaque_pointers);

// Python: jit_codegen._render_wave_edge_owner.
std::string wave_edge_owner(
    const nlohmann::json& path_rows, const std::string& args_type,
    long long channels, long long edge_harmonics, long long source_harmonics,
    long long subgroup_width, const GpuDialectSpec& dialect,
    const std::string& qualifier);

// Python: jit_codegen._render_r1_edge_kernel.
std::string r1_edge_kernel(
    const std::string& edge_type, const nlohmann::json& schedule,
    const std::string& kernel_name, bool exported);

// Python: jit_codegen._render_r1_fused_reverse_kernel, restricted to the
// argument surface the artifact renderer exercises (the staged-tile arm is
// owned by the prepared V3 renderer and is unreachable here).
struct FusedReverseRequest {
    std::string source_type;
    std::string edge_type;
    std::string kernel_name;
    long long channels = 0;
    long long edge_harmonics = 0;
    long long source_harmonics = 0;
    long long output_components = 0;
    long long subgroup_width = 32;
    bool exported = false;
    bool channel_tiled = false;
    long long channel_tile_size = 0;
    bool compact_source_owners = false;
    bool compact_source_ids = false;
    bool shared_source_features = false;
    std::string force_reduction = "shared";
};

std::string r1_fused_reverse_kernel(
    const nlohmann::json& path_rows, const FusedReverseRequest& request,
    const GpuDialectSpec& dialect);

// Python: jit_codegen._render_r1_plugin_descriptor.
std::string r1_plugin_descriptor(
    const nlohmann::json& metadata, const nlohmann::json& schedule,
    const GpuDialectSpec& dialect, const std::string& plugin_type,
    const std::string& macro);

// Python: jit_codegen._render_tiled_forward_kernel.
std::string tiled_forward_kernel(
    const std::string& args_type, const std::string& kernel_name,
    long long output_components, const std::string& owner_function,
    long long channel_tile_size, bool exported);

// Python: jit_codegen._render_projected_forward_kernel.
std::string projected_forward_kernel(
    const nlohmann::json& groups, const std::string& args_type,
    const std::string& kernel_name, long long channels,
    long long projected_harmonics, long long output_components, bool exported);

// Python: jit_codegen._render_projected_reverse_kernel.
std::string projected_reverse_kernel(
    const nlohmann::json& path_rows, const nlohmann::json& groups,
    const std::string& args_type, const std::string& kernel_name,
    long long channels, long long edge_harmonics, long long source_harmonics,
    long long projected_harmonics, long long output_components,
    long long subgroup_width, const GpuDialectSpec& dialect, bool exported);

// Python: jit_codegen._render_prepared_r1_reverse_kernel.
std::string prepared_r1_reverse_kernel(
    const nlohmann::json& path_rows, const std::string& packet_type,
    const std::string& kernel_name, long long channels,
    long long edge_harmonics, long long source_harmonics,
    long long output_components, long long subgroup_width, long long tile_size,
    const GpuDialectSpec& dialect);


} // namespace symmetrix::codegen::r1_detail
