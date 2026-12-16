#pragma once

// C++ stage cache path: the jit.py one-entry cache orchestration (locks,
// staging, publication, quarantine) reimplemented host-side on top of the
// codegen core. Every mirrored behavior cites its Python anchor:
//   stage_cache_prepare   -> symmetrix.jit._prepare_compiled_artifact
//   POSIX key lock        -> jit._posix_key_lock / _cache_key_lock
//   staging layout        -> jit._create_staging_directory
//   no-replace publication-> jit._publish_directory_no_replace, plus the
//                            explicit lock-fallback mode
//                            jit._publish_directory_with_lock_file
//   root trust            -> jit._ensure_reusable_cache_root /
//                            jit._ensure_cache_root /
//                            jit._validate_existing_cache_path
//   quarantine            -> jit._quarantine_invalid_entry /
//                            quarantine_jit_artifact
// Cross-language interoperability is test-pinned: a C++-written entry must
// validate under Python validate_jit_manifest and vice versa, on one root,
// including concurrent publication.
//
// Host-side only: no Kokkos headers, no kernel arithmetic. The engine takes
// the artifact bytes the caller compiled (the jit.py compile_source shape);
// spawning compilers stays with the callers.

#include "jit_codegen_core.hpp"
#include "jit_stage_source_identity.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace symmetrix::stagecache {

struct PrepareRequest {
    // Explicit cache root; resolution (SYMMETRIX_JIT_CACHE/XDG) stays with
    // the Python caller, matching jit.jit_cache_root's role.
    std::filesystem::path cache_root;

    // Key derivation inputs (jit._key_inputs): source text, optional
    // source-content digest, abi/build/compiler/cpu identities, flags, and
    // the artifact name the caller versions.
    codegen::CacheKeyRequest key_request;

    // Compiled artifact contents to publish (jit.py compile_source result).
    std::string artifact_bytes;

    // Manifest compiler records.
    std::vector<std::string> compiler_command;
    std::vector<std::string> compiler_options;

    // Source basename published with the entry (Python: the
    // _CompileConfiguration.source_name the prepare flow admits; plugin.cpp
    // for host standalone plugins, module.cu for the NVRTC adapter).
    std::string source_name = "plugin.cpp";

    // Labels diagnostics exactly like jit's configuration.compiler_label.
    std::string compiler_label = "JIT";

    // Python's jit.JIT_GENERATION_VERSION, when the caller supplies it. The
    // engine refuses to reuse or publish anything unless it matches the
    // native required_jit_generation_version: a mixed-generation cache would
    // hand one side code the other cannot consume.
    std::optional<long long> expected_generation_version;

    double lock_timeout = 120.0;
    double stale_lock_age = 600.0;
};

struct PrepareResult {
    // "built" | "cached" | "fallback", mirroring jit.JitResult.status.
    std::string status;
    // Empty until the key inputs have been derived (Python: None).
    std::string cache_key;
    std::optional<std::filesystem::path> entry_path;
    std::optional<std::filesystem::path> artifact_path;
    std::optional<std::filesystem::path> manifest_path;
    // Parsed, fully validated manifest; null when unavailable (fallback).
    nlohmann::json manifest;
    std::vector<std::string> diagnostics;
    // Exception text on fallback (Python: JitResult.reason).
    std::optional<std::string> reason;
};

// Prepare one stage entry on the cache root: reuse-or-publish with the exact
// jit.py orchestration. Never throws: failures return status "fallback" with
// diagnostics and reason, like jit._prepare_compiled_artifact's except arm.
PrepareResult stage_cache_prepare(const PrepareRequest& request);

// Reuse-only probe of the same reuse arm: derive the key and validate an
// existing entry, without staging, compiling, or publishing anything. The
// compile step sits between this probe and stage_cache_prepare, so a cache
// hit never spawns a compiler. `artifact_bytes` is ignored. Returns nullopt
// when no valid entry exists (missing, or invalid: the Python arm diagnoses
// only when the path exists).
std::optional<PrepareResult> stage_cache_probe(const PrepareRequest& request);

// ---------------------------------------------------------------------------
// Source-keyed per-stage cache (M7-A Task 1)
//
// A stage artifact is addressed by stageidentity::SourceIdentity::stage_key:
// the SHA-256 of the semantic generated source. The entry stores the complete
// generated source, the artifact, and one symmetrix-stage-source-manifest/1
// record. Admission recomputes the stage key from the stored source and
// verifies the artifact digest; there is no request key, key-inputs block, or
// bundle-level manifest/key in this path. The request-keyed engine above stays
// for the temporary migration consumers until their later cutover.
// ---------------------------------------------------------------------------

struct SourcePrepareRequest {
    std::filesystem::path cache_root;
    // Complete generated source (semantic source plus at most one metadata
    // block). It is stored verbatim and hashed with the metadata excluded.
    std::string source;
    std::string artifact_bytes;
    std::string source_name = "plugin.cpp";
    std::string artifact_name = "stage_artifact";
    // Empty selects the platform shared-library suffix. `.cubin` for the
    // in-process NVRTC/HIPRTC adapters.
    std::string artifact_suffix;
    std::vector<std::string> compiler_command;
    std::vector<std::string> compiler_options;
    std::string compiler_label = "JIT";
    // Free-form non-identity provenance (stage, variant, model, compiler,
    // target policy records) stored beside the source identity.
    nlohmann::json provenance = nlohmann::json::object();
    std::optional<long long> expected_generation_version;
    double lock_timeout = 120.0;
    double stale_lock_age = 600.0;
};

struct SourcePrepareResult {
    // "built" | "cached" | "fallback".
    std::string status;
    // True only for an installed package hit admitted from artifact + manifest
    // bytes without retained generated source. Requested roots, the user
    // cache, and compiled entries always carry (and recompute) their source.
    bool source_free = false;
    stageidentity::SourceIdentity identity;
    std::optional<std::filesystem::path> entry_path;
    std::optional<std::filesystem::path> artifact_path;
    std::optional<std::filesystem::path> manifest_path;
    nlohmann::json manifest;
    std::vector<std::string> diagnostics;
    std::optional<std::string> reason;
};

// Reuse-or-publish one source-keyed stage entry. Never throws: every failure
// becomes status "fallback" with diagnostics + reason.
SourcePrepareResult source_cache_prepare(const SourcePrepareRequest& request);

// Reuse-only probe: recompute the identity, validate the hash-addressed entry
// (stored source identity + artifact digest) and return it. Nullopt when no
// valid entry exists. Invalid generated source itself is a caller error and
// throws std::invalid_argument.
std::optional<SourcePrepareResult> source_cache_probe(
    const std::filesystem::path& cache_root, const std::string& source,
    double lock_timeout = 120.0, double stale_lock_age = 600.0,
    std::optional<long long> expected_generation_version = std::nullopt,
    const std::string& expected_target = std::string());

// Probe one hash-addressed entry installed under a read-only root:
// `<root>/<stage_key>/{manifest.json,artifact}`. The entry location must equal
// the recorded stage key and the artifact digest/size must match. Installed
// package entries carry no generated source, so their recorded source hash is
// trusted release provenance; local/requested entries pass require_source to
// recompute the identity from the retained source. Nullopt when the entry is
// absent or invalid.
std::optional<SourcePrepareResult> installed_cache_probe(
    const std::filesystem::path& root, const std::string& stage_key,
    bool require_source = false,
    const std::string& expected_target = std::string());

struct QuarantineResult {
    // Quarantined entry path (.invalid/<key>-<uuid4hex>); nullopt when the
    // entry was absent or a newer publication skipped the quarantine.
    std::optional<std::filesystem::path> quarantine_path;
    std::vector<std::string> diagnostics;
};

// Mirror of jit.quarantine_jit_artifact: atomically remove a load-broken
// entry from the reusable cache under the key lock, skipping when a newer
// publication won the key, and cleaning older quarantines.
QuarantineResult stage_cache_quarantine(
    const std::filesystem::path& cache_root,
    const std::string& cache_key,
    const nlohmann::json& expected_manifest,
    const std::string& reason,
    double lock_timeout = 120.0,
    double stale_lock_age = 600.0);

// Classification of one failed atomic no-replace rename, exposed so the
// recoverable/refuse split is testable without a filesystem that lacks the
// atomic rename. `kind` is "published" | "exists" | "unsupported-recoverable"
// | "unsupported-permanent" | "failed".
struct RenameFailureReport {
    std::string kind;
    std::string message;
    bool lock_fallback_supported = false;
};

RenameFailureReport rename_failure_report(int error);

// Python: jit._prepare_compiled_artifact's publication-exception arm, as one
// decision: "fallback" (lock-fallback mode accepts a recoverable failure),
// "refuse-with-lock-fallback-hint" (atomic mode refuses but names the opt-in),
// or "refuse".
std::string publication_action(
    const std::string& mode, bool lock_fallback_supported);

struct LockProbeResult {
    bool acquired = false;
    // Python exception text when acquisition timed out (JitLockTimeout) or
    // failed; empty on success.
    std::string error;
    std::vector<std::string> diagnostics;
};

// Test seam for cross-language mutual-exclusion tests: acquire the POSIX key
// lock (jit._posix_key_lock semantics) on locks/<key>.lock and hold it for
// hold_seconds. Not used by the production prepare path.
LockProbeResult stage_cache_lock_probe(
    const std::filesystem::path& cache_root,
    const std::string& cache_key,
    double timeout,
    double stale_lock_age,
    double hold_seconds);

} // namespace symmetrix::stagecache
