#pragma once

// Shared native MH0/MH1 stage preparation. The native stage-set resolver
// renders and identifies every stage row; the scheduler transports those rows,
// probes the source-keyed lookup order, and publishes only to the user cache.

#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "mh1_pipeline_sequence.hpp"

namespace symmetrix::mh0 {
struct StageSetResolution;
}

namespace symmetrix::stagebundle {

struct StageSymbolRequest {
    std::string pipeline = "mh1";
    std::string stage;
    std::string kind;
    std::string direction;
    std::string variant;
    std::string artifact_id;
    std::string stage_fingerprint;
    std::string target = "host";
    std::string layout;
    std::string abi;
    nlohmann::json launch_id;
    std::string profile;
    long long layer = 0;
    long long stage_code = 0;
    long long abi_version = 1;
    std::vector<std::string> entry_points;
    nlohmann::json topology = nlohmann::json::object();
    nlohmann::json launch = nlohmann::json::object();
    // The optional MH0 descriptor key ``source_row_index``: the rendered
    // kernel takes the evaluator's source-row index as two kernel
    // arguments after the packet (the deterministic r1_reverse device
    // variant). False emits nothing, so existing module bytes do not move.
    bool source_row_index = false;
    // Scalar width the rendered body's `Scalar` alias and its arena reads
    // use. Both MH0 and MH1 take the pair from the stage-set policy
    // (float32 -> 1 / 4, float64 -> 2 / 8), so the kind-4/kind-5 loader
    // compares the width the body actually uses instead of assuming float.
    unsigned int scalar_kind = 1;
    unsigned int scalar_size = 4;
    // Ordinary semantic generated identity: target, ABI, precision, JIT
    // generation, and the effective compile policy/options. Emitted outside
    // the excluded metadata block when non-null. Null (the Python emitter
    // default) emits nothing so the Python/native symbol parity is unchanged.
    nlohmann::json compile_identity;
    std::string sequence_version =
        std::string(mh1_pipeline::mh1_pipeline_sequence_version);
};

std::string stage_symbols_text(const StageSymbolRequest& request);

// ---------------------------------------------------------------------------
// Bounded process-local stage scheduler (M7-A Task 4)
//
// Consumes the native per-stage resolution (already rendered source plus Task 1
// identity) and prepares each source-keyed stage artifact independently. Cache
// probes happen in the coordinator before any worker slot is occupied; distinct
// missing stage keys are compiled by min(stage_jobs, missing_keys) workers;
// identical keys share one compile/publish; outcomes are returned in canonical
// index order. The coordinator joins every worker and publishes each entry
// atomically through the source-keyed cache. The scheduler owns no
// process-wide thread pool, compiler, or cache state.
//
// CPU/memory pressure: the worker count is the only compile-concurrency bound
// and is never exceeded by nested workers; each worker owns exactly one source
// string, compiler subprocess (or in-process NVRTC program), staging
// directory, and result slot. Cache/package hits never consume a slot. Peak
// memory is the immutable resolution plus worker-local compilation state, not
// one model copy per stage.
// ---------------------------------------------------------------------------

struct StagePrepareOptions {
    std::filesystem::path cache_root;
    // Read-only hash-addressed entry roots probed before the user cache, in
    // this order: explicitly requested entries (source retained, identity
    // recomputed) then installed package entries (artifact + manifest only;
    // the recorded source hash is trusted release provenance). Compilation
    // always writes to cache_root, never into these roots.
    std::vector<std::filesystem::path> requested_roots;
    std::vector<std::filesystem::path> package_roots;
    // Compile identity inputs the resolution rows do not carry. They are
    // ordinary semantic inputs to the generated source (which is already
    // rendered) and to the manifest provenance; stage_jobs is scheduling
    // policy and never enters identity.
    std::string precision = "float32";
    long long generation = 20;
    std::string sequence_version;
    nlohmann::json abi = nlohmann::json::object();
    nlohmann::json build_base = nlohmann::json::object();
    std::string source_content_sha256;
    std::string native_source_content_sha256;
    std::string generator_closure_sha256;
    nlohmann::json git_provenance = nlohmann::json::object();
    std::optional<std::string> cxx;
    std::optional<std::vector<std::string>> cxx_command;
    std::optional<nlohmann::json> cpu;
    // Explicit cxx flags select the explicit-flags arm; otherwise host_target/
    // host_flags resolve the policy, or host_policy carries an already
    // resolved {flags, identity} pair exactly like jit.prepare_jit_artifact.
    std::optional<std::vector<std::string>> cxx_flags;
    std::optional<std::string> host_target;
    std::optional<std::string> host_flags;
    std::optional<nlohmann::json> host_policy;
    std::vector<std::string> extra_flags = {"-fopenmp"};
    std::optional<nlohmann::json> compute_capability;
    std::optional<nlohmann::json> runtime_target;
    std::vector<std::string> nvrtc_options;
    std::optional<nlohmann::json> nvrtc_information;
    std::vector<std::string> hiprtc_options;
    std::optional<nlohmann::json> hiprtc_information;
    // 0 = cache probes only (no compilation); 1 = sequential; the default is
    // four, bounded by the number of distinct missing stages.
    int stage_jobs = 4;
    bool compile_on_miss = true;
    // Misses keep the existing non-compiled outcome instead of failing when
    // compilation is off or a node is outside the artifact membership.
    bool allow_uncompiled_fallback = true;
    // Optional compile-order declaration: stage name -> prerequisite stage
    // names. Every prerequisite must be a strict earlier canonical stage, so
    // the canonical order is a topological order and forward/self/cyclic
    // edges are refused before any compiler probe.
    std::map<std::string, std::vector<std::string>> dependencies;
    std::optional<long long> expected_generation_version;
    double compile_timeout = 600.0;
    double lock_timeout = 120.0;
    double stale_lock_age = 600.0;
    double probe_timeout = 30.0;
};

struct StageOutcome {
    std::size_t canonical_index = 0;
    std::string stage;
    // The ordered stage identity: SHA-256 of the semantic generated source.
    std::string source_sha256;
    // "requested" | "package" | "user-cache" | "compiled" | "none".
    std::string source;
    // Explicit result origin: true only when the artifact came from an
    // installed package entry admitted without retained generated source.
    // Requested entries, the user cache, and compiled stages are always
    // source-retaining; the loaders use this field, never a path, to choose
    // their admission arm.
    bool source_free = false;
    // "built" | "cached" | "pending" | "fallback".
    std::string status;
    nlohmann::json record = nlohmann::json::object();
    std::vector<std::string> diagnostics;
    bool failed = false;
    std::string reason;
};

struct StageSetPrepareResult {
    // "ready" (every stage has an artifact) | "pending" (some stages keep the
    // non-compiled fallback) | "failed" (at least one stage failed).
    std::string status;
    std::string pipeline;
    std::string layout;
    std::string target;
    std::string precision;
    std::string sequence_version;
    std::string reason;
    std::optional<std::size_t> failed_index;
    std::string failed_stage;
    long long stage_jobs = 0;
    long long stages = 0;
    long long distinct_keys = 0;
    // Distinct source keys served from the cache, plus the canonical rows they
    // covered (identical rows share one key and one hit).
    long long cache_hits = 0;
    long long row_cache_hits = 0;
    // Hits from the requested/installed-package roots, by distinct key and by
    // canonical row.
    long long requested_hits = 0;
    long long row_requested_hits = 0;
    long long package_hits = 0;
    long long row_package_hits = 0;
    long long missing_keys = 0;
    long long workers = 0;
    long long peak_active = 0;
    long long compiled = 0;
    long long pending = 0;
    long long failed = 0;
    std::vector<StageOutcome> outcomes;
    std::vector<std::string> diagnostics;
    nlohmann::json report = nlohmann::json::object();
};

// Compile every unresolved stage of one native resolution within the bound.
// Never throws: invalid options or a coordinator-level failure produce a
// failed result; per-stage failures are recorded in canonical order.
StageSetPrepareResult prepare_stage_set(
    const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options);

// Build-embedded provenance and ABI-header location of the linked stage
// runtime. Consumers that resolve or load stage artifacts read these instead
// of re-deriving identity from their own translation unit, so the library that
// validates an artifact is the library that names it. A build that embedded no
// provenance throws: staged execution never runs against "unknown".
std::string build_source_content_sha256();
std::string build_native_source_content_sha256();
// `<abi-header-root>/foundation_pipeline_abi.h` (mh0) or
// `mh1_pipeline_abi.h` (mh1). Throws when this build embedded no header root.
std::string stage_abi_header_path(const std::string& pipeline);

// JSON seams for the pybind and CLI callers; the typed API stays authoritative.
mh0::StageSetResolution stage_set_resolution_from_json(
    const nlohmann::json& value);
StagePrepareOptions stage_prepare_options_from_json(const nlohmann::json& value);
nlohmann::json stage_prepare_result_json(const StageSetPrepareResult& result);

std::vector<std::string> artifact_stages(const std::string& pipeline = "mh1");

} // namespace symmetrix::stagebundle
