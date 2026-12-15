#pragma once

// C++ port of the state-free R0 operator generators (M4 Task 5):
// symmetrix.jit_operator_codegen.jit_r0_device_metadata /
// r0_device_artifact_id / render_jit_r0_device_module.
//
// One artifact family: the OMAT-0 scalar-source RTC device module, rendered
// once per (precision, geometry mode, density mode, prepared schedule,
// channel tile, target). Both schedules live in the same module text:
//   * "receiver-csr-ordered-pair-v1"  (legacy per-edge gather kernels)
//   * "receiver-csr-ordered-pair-v2"  (prepared receiver-CSR tile kernels)
// and both geometry/density modes are emitted as compile-time predicates
// (`compact_geometry`, `density_scaling`) rather than separate texts.
//
// Identity: the artifact id mirrors the native loader identity in
// jit_r0_identity.hpp / mace_kokkos_runtime.cpp (load_r0_device_module):
//   jit-r0-gen{V}-{f32|f64}-{structure[:16]}-c128-l3-h16-ct32-
//       scalar-uvu-l0-l3-identity-v1-{geometry}-{density}-{schedule}-{target}
// The numeric extents (channels, edge l_max, harmonic count, channel tile)
// and the path/schedule identities are consumed from jit_r0_identity.hpp so
// the renderer and the loader cannot drift.
//
// Byte-parity contract: identical inputs -> byte-identical source and
// identical metadata, pinned by recorded source and metadata digests in
// test_cpp_jit_operator_r0.py (captured while the Python generator was still
// the live oracle, before the M4 Task 12 deletion).
//
// Contract normalization (execution_contract.normalize_standard_r0_contract:
// schema validation, path/group/sparse-coupling validation, and the
// fingerprint computation) stays Python-side with the rest of the contract
// machinery, so these entry points take an already-normalized contract. The
// operator-module ABI header text is a caller argument for the same reason as
// the M0 port (R-M4.6): the include text is derived C++-side with
// codegen::rtc_include_text, exactly as jit_operator_codegen does.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::codegen {

// Python: jit_operator_codegen.R0_CAPABILITIES_V1 /
// R0_PREPARED_CSR_V2 / R0_CAPABILITIES_V2 (the density-prepare, forward,
// reverse-prepare, coordinate-reverse, compact-geometry, precomputed-scale
// and receiver-batch bits of jit_operator_module_abi.h).
inline constexpr unsigned int r0_capabilities_v1 = 0x7Fu << 8;
inline constexpr unsigned int r0_prepared_csr_v2 = 1u << 15;
inline constexpr unsigned int r0_capabilities_v2 =
    r0_capabilities_v1 | r0_prepared_csr_v2;

// Python: jit_operator_codegen.render_jit_r0_device_module(contract,
// precision=..., target=..., geometry_mode=..., density_mode=...,
// prepared_schedule=..., channel_tile=...) keyword surface.
struct R0OperatorOptions {
    std::string precision = "float32";
    std::string target;
    std::string artifact_id;
    std::string geometry_mode = "raw-f64";
    std::string density_mode = "unscaled";
    std::string prepared_schedule = "receiver-csr-ordered-pair-v1";
    long long channel_tile = 32;
};

// Python: jit_operator_codegen.jit_r0_device_metadata. `normalized_contract`
// must already be normalized. Throws std::invalid_argument for a contract
// that is not the OMAT-0 scalar-source topology (one scalar uvu path per
// angular order, dense output groups, identity sparse coupling), for channels
// other than the native extent, for edge l_max other than the native extent,
// for an unsupported precision, geometry mode, density mode, prepared
// schedule, or channel tile, and for an empty target.
nlohmann::json r0_device_metadata(
    const nlohmann::json& normalized_contract, const R0OperatorOptions& options);

// Python: jit_operator_codegen.r0_device_artifact_id. Validates the channel
// tile and the prepared schedule only (the precision spelling and the
// geometry/density spellings are data; metadata validates those).
std::string r0_device_artifact_id(
    const std::string& structure_fingerprint, const R0OperatorOptions& options);

struct R0Artifact {
    std::string source;
    nlohmann::json metadata;
};

// Python: jit_operator_codegen.render_jit_r0_device_module. `abi_header` is
// the text of jit_operator_module_abi.h; the include text is derived from it
// inside the renderer, and the direct-harmonic-gradient helper comes from the
// shared R1 kernel port exactly as the Python renderer calls
// _render_direct_harmonic_gradient_helper. Throws std::invalid_argument for
// the metadata rejections above.
R0Artifact render_r0_device_module(
    const nlohmann::json& normalized_contract, const R0OperatorOptions& options,
    const std::string& abi_header);

} // namespace symmetrix::codegen
