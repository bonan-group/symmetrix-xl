#pragma once

// C++ port of the standard R1 CUDA/HIP device generators (M4 Task 3):
// symmetrix.jit_codegen.jit_r1_cuda_plugin_metadata /
// render_jit_r1_cuda_plugin / render_jit_r1_cuda_module /
// factorized_hip_plugin_metadata / render_jit_r1_hip_plugin /
// render_jit_r1_hip_module, i.e. the SymmetrixJitCudaPluginV2 and
// SymmetrixJitHipPluginV1 families emitted for an ordinary R1 contract.
//
// The kernel bodies live in jit_codegen_r1_device_kernels.cpp; this TU owns
// the codegen inputs (program/target/schedule/launch plan), the metadata, and
// the artifact assembly. Byte-parity contract: identical inputs -> identical
// source and metadata, pinned by recorded source digests in
// symmetrix/test/test_cpp_jit_r1_device.py (captured while the Python
// generator was still the live oracle, before the M4 Task 12 deletion), plus
// the real NVRTC compile-and-run gate on CUDA hosts.
//
// Contract normalization (execution_contract.normalize_jit_r1_contract) and
// R1Program.from_contract stay Python-side with the rest of the contract
// machinery (R-M4.9), so these entries take an already-normalized contract.
// The ABI header text is a caller argument (R-M4.6): the assembler derives
// both rendered forms from it exactly as the Python module does (the plugin
// preamble drops the "#pragma once" prologue, the RTC module packet header is
// the rtc_include_text transform of the same file).

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace symmetrix::codegen {

// Python: jit_codegen.render_jit_r1_cuda_plugin/_module keyword surface.
struct R1CudaDeviceOptions {
    std::optional<std::string> artifact_id;
    std::string precision = "float32";
    std::string edge_strategy = "wave";
    std::optional<long long> edge_logical_subgroup_width = 32;
    long long edge_threads_per_block = 32;
    long long persistent_blocks_per_compute_unit = 8;
    std::string force_reduction = "shared";
    long long reverse_edge_tile = 0;
};

// Python: jit_codegen.render_jit_r1_hip_plugin/_module keyword surface.
struct R1HipDeviceOptions {
    std::optional<std::string> artifact_id;
    std::string precision = "float32";
    std::string edge_strategy = "wave";
    long long edge_threads_per_block = 64;
    long long persistent_blocks_per_compute_unit = 8;
};

// Python: jit_codegen.jit_r1_cuda_plugin_metadata.
nlohmann::json r1_cuda_plugin_metadata(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options);

// Python: jit_codegen.render_jit_r1_cuda_plugin. `abi_header_text` is the
// text of jit_cuda_plugin_abi.h.
std::string render_r1_cuda_plugin(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options, const std::string& abi_header_text);

// Python: jit_codegen.render_jit_r1_cuda_module.
std::string render_r1_cuda_module(
    const nlohmann::json& normalized_contract, long long compute_capability,
    const R1CudaDeviceOptions& options, const std::string& abi_header_text);

// Python: jit_codegen.factorized_hip_plugin_metadata. `target` is an HIP
// agent string or a mapping (jit_codegen._hip_target_metadata surface).
nlohmann::json factorized_hip_plugin_metadata(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options);

// Python: jit_codegen.render_jit_r1_hip_plugin. `abi_header_text` is the text
// of jit_hip_plugin_abi.h.
std::string render_r1_hip_plugin(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options, const std::string& abi_header_text);

// Python: jit_codegen.render_jit_r1_hip_module.
std::string render_r1_hip_module(
    const nlohmann::json& normalized_contract, const nlohmann::json& target,
    const R1HipDeviceOptions& options, const std::string& abi_header_text);

} // namespace symmetrix::codegen
