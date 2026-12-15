#pragma once

// C++ port of the state-free M0 operator generators (M4 Task 4):
// symmetrix.jit_operator_codegen.jit_m0_device_metadata /
// render_jit_m0_device_module / jit_m0_host_metadata /
// render_jit_m0_host_plugin.
//
// Two artifact families share one identity builder:
//   * the RTC device module (CUDA/HIP, schedule chunk32 or table),
//   * the standalone host plugin (chunk32 only), whose artifact id is the
//     "jit-m0-host-gen{version}-..." specialization.
// The identity mirrors what the native loader builds in
// mace_kokkos_runtime.cpp (load_m0_device_module / load_m0_host_plugin):
//   jit-m0-gen{V}-{f32|f64}-{structure[:16]}-c{channels}-{schedule}-{target}
//   jit-m0-host-gen{V}-{f32|f64}-{structure[:16]}-c{channels}-chunk32
//
// Byte-parity contract: identical inputs -> byte-identical source and
// identical metadata, pinned by recorded source digests in
// symmetrix/test/test_cpp_jit_operator_m0.py (captured while the Python
// generator was still the live oracle, before the M4 Task 12 deletion) plus
// the native-identity cross-checks.
//
// Contract normalization (execution_contract.normalize_standard_m0_contract:
// validation and the semantic/generation/structure fingerprints) stays
// Python-side with the rest of the contract machinery, so these entry points
// take an already-normalized contract. The ABI header texts are likewise
// caller arguments (R-M4.6: the headers are include-path-only until the
// Task 7 prepare path assembles the include set in C++); the device module
// renders its include text through codegen::rtc_include_text, exactly as
// jit_operator_codegen._OPERATOR_MODULE_ABI_INCLUDE does.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::codegen {

// Python: jit_operator_codegen.render_jit_m0_device_module(contract,
// precision=..., target=..., schedule=...) keyword surface.
struct M0OperatorOptions {
    std::string precision = "float32";
    std::string target;
    std::string schedule = "chunk32";
};

// Python: jit_operator_codegen.jit_m0_device_metadata. `contract` must
// already be normalized. Throws std::invalid_argument for an unsupported
// precision or schedule, correlation > 4, or an empty target.
nlohmann::json m0_device_metadata(
    const nlohmann::json& normalized_contract, const M0OperatorOptions& options);

// Python: jit_operator_codegen.jit_m0_host_metadata (device identity with
// target "host", then the host-plugin schema/abi/artifact-id overrides).
nlohmann::json m0_host_metadata(
    const nlohmann::json& normalized_contract, const std::string& precision,
    const std::string& schedule = "chunk32");

struct M0Artifact {
    std::string source;
    nlohmann::json metadata;
};

// Python: jit_operator_codegen.render_jit_m0_device_module. `abi_header` is
// the text of jit_operator_module_abi.h; the include text is derived from it
// inside the renderer. Throws std::invalid_argument for the metadata
// rejections above.
M0Artifact render_m0_device_module(
    const nlohmann::json& normalized_contract, const M0OperatorOptions& options,
    const std::string& abi_header);

// Python: jit_operator_codegen.render_jit_m0_host_plugin. `abi_header` is
// the text of jit_m0_host_plugin_abi.h. Rejects schedules other than
// chunk32.
M0Artifact render_m0_host_plugin(
    const nlohmann::json& normalized_contract, const std::string& precision,
    const std::string& schedule, const std::string& abi_header);

} // namespace symmetrix::codegen
