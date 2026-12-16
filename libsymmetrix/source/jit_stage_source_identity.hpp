#pragma once

// Semantic stage-source identity (M7-A Task 1).
//
// A generated stage source is semantic generated code plus at most one
// explicitly delimited metadata block. The stage key is the SHA-256 of the
// exact full source bytes with that complete block removed; no other comment,
// whitespace, or formatting is normalized away. The metadata block is
// query-only: it may carry package version, compilation date, compiler
// identity, paths, and source revisions, but never anything executable code
// references or anything that selects an artifact.
//
// This translation unit is the one native implementation of the rule shared by
// runtime JIT preparation, standalone prebuild, and local-cache admission.
// The block format is:
//
//   // SYMMETRIX_STAGE_METADATA_BEGIN
//   extern "C" char symmetrix_stage_metadata_v1[] = "<canonical JSON>";
//   ... one queryable constant per scalar metadata entry ...
//   // SYMMETRIX_STAGE_METADATA_END
//
// The block occupies whole lines at the end of the generated source. Nested,
// unterminated, multiple, or misplaced blocks are generation errors.

#include "jit_codegen_core.hpp"

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::stageidentity {

inline constexpr std::string_view metadata_begin =
    "// SYMMETRIX_STAGE_METADATA_BEGIN";
inline constexpr std::string_view metadata_end =
    "// SYMMETRIX_STAGE_METADATA_END";
inline constexpr std::string_view metadata_symbol = "symmetrix_stage_metadata_v1";

// Per-stage local cache record. The source identity is kept separate from the
// artifact and provenance fields so cache admission can recompute it without
// trusting an artifact- or request-derived digest.
inline constexpr std::string_view source_manifest_format =
    "symmetrix-stage-source-manifest/1";
inline constexpr std::string_view source_manifest_filename = "manifest.json";

// Generated-source target identities. The render common header aliases these
// so one spelling names the host/device split everywhere. `target_device` is
// the qualified reference CUDA architecture, not the only admitted spelling:
// CUDA targets accept any "sm_<major><minor>" and HIP targets accept any
// "gfx<arch>", because the stage target follows the loaded device.
inline constexpr std::string_view target_host = "host";
inline constexpr std::string_view target_device = "sm_120";

inline bool is_gfx_target(std::string_view target)
{
    constexpr std::string_view prefix = "gfx";
    if (target.size() < prefix.size() + 3
        || target.substr(0, prefix.size()) != prefix
        || target[prefix.size()] == '0')
        return false;
    for (const char digit : target.substr(prefix.size())) {
        const bool is_digit = digit >= '0' && digit <= '9';
        const bool is_lower_hex = digit >= 'a' && digit <= 'f';
        if (!is_digit && !is_lower_hex)
            return false;
    }
    return true;
}

inline bool is_cuda_target(std::string_view target)
{
    constexpr std::string_view prefix = "sm_";
    if (target.size() < prefix.size() + 2
        || target.substr(0, prefix.size()) != prefix
        || target[prefix.size()] == '0')
        return false;
    for (const char digit : target.substr(prefix.size()))
        if (digit < '0' || digit > '9')
            return false;
    return true;
}

inline bool is_device_target(std::string_view target)
{
    return is_cuda_target(target) || is_gfx_target(target);
}

inline bool is_supported_target(std::string_view target)
{
    return target == target_host || is_device_target(target);
}

struct SourceIdentity {
    // SHA-256 of the semantic source bytes, lowercase hex.
    std::string stage_key;
    // Size in bytes of the semantic source (metadata excluded).
    std::uint64_t semantic_size = 0;
    // SHA-256 of the complete generated source, metadata block included.
    std::string full_sha256;
};

// The semantic bytes of one generated source: the full source with its single
// metadata block (markers included) removed. Throws std::invalid_argument for
// a malformed, nested, unterminated, multiple, or misplaced block.
std::string semantic_source(const std::string& full_source);

// SourceIdentity of one generated full source.
SourceIdentity source_identity(const std::string& full_source);

// Append exactly one metadata block to a semantic source. `metadata` must be a
// JSON object of scalar values (string, integer, unsigned integer, finite
// double, or boolean) with C-identifier keys. `target` is "host" or "sm_120";
// the CUDA block declares the constants with
// `extern "C" __device__ __constant__`. The source must already end at a line
// boundary so removing the appended block restores the semantic bytes
// exactly. Throws std::invalid_argument on any violation.
std::string append_stage_metadata(
    const std::string& source, const nlohmann::json& metadata,
    const std::string& target);

// Construct the per-stage local manifest. `provenance` is free-form object
// data (stage/variant/model/compiler records) and is never an identity input.
// `access_sha256`, when non-empty, is recorded as the top-level access
// contract digest an installed package must carry and verify at admission.
nlohmann::json build_source_manifest(
    const SourceIdentity& identity, const std::string& source_name,
    const std::string& artifact_name, const std::string& artifact_sha256,
    std::uint64_t artifact_size,
    const std::vector<std::string>& compiler_command,
    const std::vector<std::string>& compiler_options,
    const nlohmann::json& provenance,
    const std::string& access_sha256 = std::string());

// Validate the exact manifest structure and digest spellings. Throws
// codegen::JitManifestError for every malformed record.
void validate_source_manifest(const nlohmann::json& manifest);

struct LocalEntry {
    nlohmann::json manifest;
    SourceIdentity identity;
    std::filesystem::path entry_path;
    std::filesystem::path manifest_path;
    std::filesystem::path source_path;
    std::filesystem::path artifact_path;
};

// Verify one local hash-addressed entry: the directory name is the recorded
// stage key, the stored source recomputes the recorded source identity, and
// the artifact digest and size match the manifest. `expected_stage_key`, when
// non-empty, must equal the recorded key. Throws codegen::JitManifestError for
// every invalid, stale, or tampered entry; genuine filesystem read failures
// surface as std::runtime_error.
LocalEntry validate_local_entry(
    const std::filesystem::path& entry_path,
    const std::string& expected_stage_key = std::string(),
    const std::string& expected_target = std::string());

// The same checks for a staging directory whose name is not the stage key yet.
LocalEntry validate_local_entry_contents(
    const std::filesystem::path& directory,
    const std::string& expected_stage_key,
    const std::string& expected_target = std::string());

// One installed (package) entry: artifact + per-stage manifest only. Installed
// entries carry no generated source, so their recorded source identity is
// trusted release provenance and cannot be recomputed; every other admission
// rule is identical to the local-entry path.
struct InstalledEntry {
    nlohmann::json manifest;
    SourceIdentity identity;
    std::filesystem::path entry_path;
    std::filesystem::path manifest_path;
    std::filesystem::path artifact_path;
};

// Verify one installed hash-addressed entry without retained source: the
// directory name is the recorded stage key, the record is a well-formed
// symmetrix-stage-source-manifest/1 document, and the artifact name, size, and
// digest match it. The generated source is never opened, so this path must
// only be used for read-only installed roots; local and requested entries keep
// validate_local_entry. Throws codegen::JitManifestError for every invalid or
// tampered entry.
InstalledEntry validate_installed_entry(
    const std::filesystem::path& entry_path,
    const std::string& expected_stage_key = std::string(),
    const std::string& expected_target = std::string());

} // namespace symmetrix::stageidentity
