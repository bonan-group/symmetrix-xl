#pragma once

// C++-resident codegen core (M1 Task 4): canonical JSON emission, C string
// and C float literals, SHA-256 text hashing, JIT cache-key derivation, and
// the JIT artifact-manifest schema (construction + validation).
//
// Byte-parity contract: every function reproduces the Python implementation it
// mirrors byte for byte on identical inputs:
//   canonical_json        -> symmetrix.jit._canonical_json (and, for finite
//                            inputs, jit_codegen_core.canonical_json)
//   c_string / c_float    -> jit_codegen_core.c_string / c_float
//   build_key_inputs      -> symmetrix.jit._key_inputs
//   jit_cache_key         -> symmetrix.jit.jit_cache_key
//   build_manifest        -> the manifest dict built by
//                            symmetrix.jit._prepare_compiled_artifact
//   validate_manifest     -> symmetrix.jit.validate_jit_manifest
// The Python constants stay authoritative until cutover; parity is pinned by
// symmetrix/test/test_cpp_codegen_core.py.
//
// Host-side only: no Kokkos headers, no kernel arithmetic, and no dependency
// on the evaluator's Kokkos-gated sources. SHA-256 comes from the target's
// own sha256.hpp digest; its "sha256:<hex>" spelling is narrowed to bare
// lowercase hex here, because every cache/codegen identity in this file is a
// bare 64-character digest.

#include "jit_generation_version.hpp"
#include "sha256.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::codegen {

// Pinned schema identity (Python: jit.CACHE_SCHEMA / jit.MANIFEST_SCHEMA /
// jit.SCHEMA_VERSION). The generation version reads the shared native
// constant; the schema strings cannot share storage with Python until
// cutover, so tests pin the equality.
inline constexpr std::string_view cache_schema = "symmetrix.jit.cache-key";
inline constexpr std::string_view manifest_schema = "symmetrix.jit.artifact";
inline constexpr int schema_version = 3;
inline constexpr int jit_generation_version =
    static_cast<int>(symmetrix::execution::required_jit_generation_version);

// Exact manifest/key-input field sets (Python: jit._MANIFEST_FIELDS /
// jit._KEY_INPUT_FIELDS). Validation requires exact set equality: this target
// publishes the twelve cache-identity fields and no provenance block.
inline constexpr std::array<std::string_view, 12> manifest_fields = {
    "schema",
    "version",
    "cache_key",
    "publication_id",
    "key_inputs",
    "source",
    "source_sha256",
    "artifact",
    "artifact_sha256",
    "artifact_size",
    "compiler_command",
    "compiler_options",
};
inline constexpr std::array<std::string_view, 11> key_input_fields = {
    "schema",
    "version",
    "source_content_sha256",
    "source_sha256",
    "abi",
    "build",
    "compiler",
    "cpu",
    "cxx_flags",
    "jit_generation_version",
    "artifact",
};

// Canonical metadata JSON: sorted keys, ","/":" separators, ASCII-only output
// (non-ASCII escaped as \uXXXX with surrogate pairs for astral characters,
// DEL escaped like Python's encoder), non-finite doubles rejected
// (allow_nan=false semantics). Throws std::invalid_argument on non-finite
// values.
std::string canonical_json(const nlohmann::json& value);

// The same canonical text rendered with the retired `snprintf`+`strtod`
// digit probe. Test-only oracle: `test_cpp_codegen_core.py` compares it
// against `canonical_json` so a digit-source regression cannot change a
// cache key silently.
std::string canonical_json_reference(const nlohmann::json& value);

// Python: jit.JitManifestError. validate_manifest throws exactly this class
// for every schema/validation rejection, so cache re-check paths can catch
// it selectively like jit.py's `except JitManifestError` arms. Genuine
// filesystem read failures on the cached source/artifact files (Python:
// OSError from _sha256_file / Path.stat, which propagate out of
// validate_jit_manifest uncaught) surface as plain std::runtime_error and
// are NOT manifest errors: the entry is left in place and the caller falls
// back.
struct JitManifestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// C literals. c_string renders a double-quoted, JSON-escaped ASCII literal.
// c_float renders the round-trip %.17g literal with an "f" suffix and the
// ".0" fixup for integral values, byte-identical to jit_codegen_core.c_float.
std::string c_string(const std::string& value);
std::string c_float(double value);

// Python float.__repr__ text for a finite double: the shortest decimal that
// round-trips, fixed notation for 1e-4 <= |x| < 1e16 and two-digit-exponent
// exponential notation otherwise. This is the same rendering json.dumps uses,
// exported so value-taking renderers can reproduce a Python `repr(...)`.
std::string python_float_repr(double value);

// SHA-256 over bytes, bare 64-character lowercase hex. The shared sha256
// digest reports "sha256:<hex>"; this helper strips the prefix so cache keys,
// manifest digests, and artifact names keep the bare spelling jit.py uses.
std::string sha256_hex(const std::string& bytes);

// Python json.dumps(value, sort_keys=True, ensure_ascii=True) byte-parity,
// with json.dumps(..., indent=N) layout when indent >= 0 (compact ", "/": "
// separators otherwise). Mirrors jit._write_json / _posix_key_lock owner
// emission; the trailing newline is the caller's.
std::string python_json_dumps(const nlohmann::json& value, int indent = -1);

// Rejects non-finite doubles anywhere in the tree; mirrors jit._json_value's
// finiteness rule (object keys are strings and only JSON-typed values exist
// by construction in C++).
void validate_json_value(const nlohmann::json& value);

// Cache-key inputs and derivation (Python: jit._key_inputs /
// jit.jit_cache_key). abi/build/compiler/cpu must already be JSON trees;
// validate_json_value enforces the finiteness rule on them.
struct CacheKeyRequest {
    std::string source;
    std::optional<std::string> source_content_sha256;
    nlohmann::json abi;
    nlohmann::json build;
    nlohmann::json compiler;
    nlohmann::json cpu;
    std::vector<std::string> cxx_flags;
    std::string artifact_name = "execution_plugin";
    // Explicit artifact extension (".cubin" for the in-process compiler
    // adapters). Empty selects the platform shared-library suffix, which is
    // the Python default (_artifact_filename's suffix=None arm).
    std::string artifact_suffix;
};

// Python: jit.versioned_jit_artifact_name (validates the digest).
std::string versioned_artifact_name(
    const std::string& name, const std::optional<std::string>& source_content_sha256);

// Python: jit._artifact_filename (validates the basename, appends the
// platform shared-library suffix unless already present).
std::string artifact_filename(const std::string& name);

// Python: jit._artifact_filename(name, suffix) — the explicit-extension arm.
std::string artifact_filename(const std::string& name, const std::string& suffix);

// Assembles and validates the 11-field key-inputs object.
nlohmann::json build_key_inputs(const CacheKeyRequest& request);

// SHA-256 over the canonical key-inputs JSON.
std::string jit_cache_key(const CacheKeyRequest& request);

// Random 32-hex publication id in the uuid4().hex shape (version-4 and
// RFC-4122-variant bits set). Entropy comes from a per-call
// std::random_device (getrandom-backed on glibc/Linux), not from a shared
// PRNG: no mutable static state, safe to call concurrently from any thread.
// Treated as a uniqueness tag, not a security token.
std::string generate_publication_id();

struct ManifestRequest {
    nlohmann::json key_inputs;
    std::string cache_key;
    std::string publication_id;
    std::string source_name;
    std::string artifact_name;
    std::string artifact_sha256;
    long long artifact_size;
    std::vector<std::string> compiler_command;
    std::vector<std::string> compiler_options;
};

// Constructs the manifest dict exactly as the Python publisher does.
nlohmann::json build_manifest(const ManifestRequest& request);

// Full load-and-validate of a published JIT cache entry, mirroring
// jit.validate_jit_manifest including the file-level digest/size checks.
// Throws JitManifestError for every malformed/inconsistent entry; genuine
// read failures of the cached source/artifact files throw plain
// std::runtime_error (the Python OSError analog - see JitManifestError).
nlohmann::json validate_manifest(
    const std::filesystem::path& entry,
    const std::optional<std::string>& expected_key = std::nullopt,
    const std::optional<nlohmann::json>& expected_inputs = std::nullopt);

// ---------------------------------------------------------------------------
// M4 Task 1 — shared codegen primitives (byte-neutral ports of the Python
// generators' leaf helpers; renderers themselves land with Tasks 2-9).
// Byte-parity contract, mirrored Python source:
//   precision_spec / gpu_launch_plan / staged_reverse_shared_memory_bytes /
//   contract_groups / fixed_weight_path_rows / convert_precision_v2_source /
//   gpu_target|kernel_schedule|launch_plan canonical_json / gpu_codegen_identity
//       -> symmetrix.jit_codegen
//   convert_gpu_module_precision / convert_host_spline_precision /
//   gpu_scalar_size / mh1_cpp_float
//       -> symmetrix.mh1_jit_codegen
//   rtc_include_text (header text -> RTC-safe inline text)
//       -> symmetrix.jit_codegen_core.rtc_include_text
//   m0_terms  -> symmetrix.jit_operator_codegen._m0_terms
// cpp_float (jit_codegen._cpp_float, identical to metal_codegen._msl_float)
// and cpp_scalar (_cpp_scalar) take pre-rendered repr text so the binding can
// preserve Python int-vs-float repr distinctions.
// ---------------------------------------------------------------------------

// Python: jit_codegen._precision_spec. Returns the six-field spec object;
// throws std::invalid_argument for any precision other than float32/float64.
nlohmann::json precision_spec(const std::string& precision);

// Python: jit_codegen._cpp_float/_msl_float ("float(<repr>)") and
// _cpp_scalar ("<type>(<repr>)"). `repr` must already be the Python repr of
// the value.
std::string cpp_float(const std::string& repr);
std::string cpp_scalar(const std::string& repr, const std::string& scalar_type);

// Python: mh1_jit_codegen._cpp_float ("static_cast<float>(<repr>)").
std::string mh1_cpp_float(const std::string& repr);

// Python: jit_codegen._scalar_pointer / _mutable_scalar_pointer.
std::string scalar_pointer(
    const std::string& field, const std::string& scalar_type, bool opaque);
std::string mutable_scalar_pointer(
    const std::string& field, const std::string& scalar_type, bool opaque);

// Python: jit_codegen._staged_reverse_shared_memory_bytes.
long long staged_reverse_shared_memory_bytes(
    long long tile, long long edge_harmonics, long long source_harmonics,
    long long channels, long long scalar_size);

// Python: mh1_jit_codegen._gpu_scalar_size.
int gpu_scalar_size(const std::string& precision);

// Python: jit_codegen._gpu_launch_plan(dialect, artifact_kind) with the
// dialect selected by backend ("cuda"/"hip"). Returns the validated
// launch-plan object (schema 2, five fields).
nlohmann::json gpu_launch_plan(
    const std::string& backend, const std::string& artifact_kind);

// Validate (+ normalize, exactly like the frozen dataclass __post_init__) and
// canonicalize one identity component given its field object.
// Python: GpuTarget/KernelSchedule/LaunchPlan.canonical_json.
std::string gpu_target_canonical_json(const nlohmann::json& target);
std::string kernel_schedule_canonical_json(const nlohmann::json& schedule);
std::string launch_plan_canonical_json(const nlohmann::json& launch_plan);

// Python: jit_codegen.gpu_codegen_identity. The four components must already
// be the canonical objects (program as asdict(R1Program)); target/schedule/
// launch_plan are re-validated/normalized here. R1Program construction from a
// contract (normalize_jit_r1_contract) stays Python until the Task 2 port.
std::string gpu_codegen_identity(
    const nlohmann::json& program, const nlohmann::json& target,
    const nlohmann::json& schedule, const nlohmann::json& launch_plan);

// Python: jit_codegen._hip_target_metadata. `target` is an agent string or a
// mapping with raw_agent_target/architecture, target_features, and
// native_subgroup_width keys.
nlohmann::json hip_target_metadata(const nlohmann::json& target);

// Python: jit_codegen._contract_groups / _fixed_weight_path_rows (the full
// term objects are echoed unchanged inside each row).
nlohmann::json contract_groups(const nlohmann::json& contract);
nlohmann::json fixed_weight_path_rows(const nlohmann::json& contract);

// Python: jit_operator_codegen._m0_terms (as a JSON array of pairs).
nlohmann::json m0_terms(const nlohmann::json& contract);

// Python: jit_codegen_core.rtc_include_text applied to already-read header
// text: drop "#pragma once\n\n", swap <stdint.h> for the fixed-width shim,
// drop host-only export declaration blocks, strip(). Header file location
// stays Python-side (headers are include-path-only today; Task 7 revisits).
std::string rtc_include_text(const std::string& header_text);

// Python: jit_codegen._render_precision_v2_source (the full V1->V2 precision
// source rewrite), backend in {"host", "cuda"}.
std::string convert_precision_v2_source(
    const std::string& source, const std::string& backend,
    const std::string& precision);

// Python: mh1_jit_codegen._convert_gpu_module_precision /
// _convert_host_spline_precision (ordered whole-string rewrites).
std::string convert_gpu_module_precision(
    const std::string& source, const std::string& precision);
std::string convert_host_spline_precision(
    const std::string& source, const std::string& precision);

} // namespace symmetrix::codegen
