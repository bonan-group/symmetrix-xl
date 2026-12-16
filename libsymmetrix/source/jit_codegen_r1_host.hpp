#pragma once

// C++ port of the standard R1 host-plugin generator (M4 Task 2):
// symmetrix.jit_codegen.jit_r1_host_plugin_metadata /
// render_jit_r1_host_plugin, i.e. the SymmetrixJitHostPluginV2 family
// emitted for an ordinary (non-operator, non-MH1) R1 contract.
//
// This is NOT the foundation pipeline renderer (jit_stage_render_r1.{hpp,cpp}
// emits SymmetrixFoundationPipelineArgsV1 stage packets); the two families
// only share the leaf literals and the precision rewrite, which both reach
// through jit_codegen_core.
//
// Byte-parity contract: identical inputs -> byte-identical source and
// identical metadata, pinned by recorded source digests in
// symmetrix/test/test_cpp_jit_r1_host_plugin.py (captured while the Python
// generator was still the live oracle, before the M4 Task 12 deletion) plus
// the descriptor/identity assertions.
//
// Contract normalization (execution_contract.normalize_jit_r1_contract:
// validation, generation/semantic/structure fingerprints) stays Python-side
// with the rest of the contract machinery, so these entry points take an
// already-normalized contract. The ABI header text is likewise a caller
// argument (R-M4.6: the headers are include-path-only until the Task 7
// prepare path assembles the include set in C++).

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace symmetrix::codegen {

// Python: jit_codegen.jit_r1_host_plugin_metadata(contract, artifact_id,
// precision=...). `contract` must already be normalized. Raises
// std::invalid_argument for an unsupported precision or edge l_max > 3 and
// for the non-uvu path layout _contract_groups rejects.
nlohmann::json r1_host_plugin_metadata(
    const nlohmann::json& normalized_contract,
    const std::optional<std::string>& artifact_id = std::nullopt,
    const std::string& precision = "float32");

// Python: jit_codegen.render_jit_r1_host_plugin(contract, artifact_id,
// precision=...). `abi_header` is the text of jit_host_plugin_abi.h.
std::string render_r1_host_plugin(
    const nlohmann::json& normalized_contract,
    const std::optional<std::string>& artifact_id,
    const std::string& precision,
    const std::string& abi_header);

} // namespace symmetrix::codegen
