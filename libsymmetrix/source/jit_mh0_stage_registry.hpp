#pragma once

// Native MH0 stage registry and one-time shared-model resolution (M7-A Task 2).
//
// One resolver derives the nine foundation stage rows from one immutable model
// object and the high-level target policy. Rows carry the exact stage spec,
// generated semantic/full source, Task 1 SourceIdentity, model-dependent
// identity, and the canonical access declaration/digest. The registry is a
// value object: it is never cached process-wide, written user-wide, or shared
// between tasks. Prepared rows are admitted against the common
// symmetrix-stage-source-manifest/1 entry written by the stage cache.

#include "jit_stage_source_identity.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace symmetrix::mh0 {

// Renderer specialisation bounds for the staged MH0 hidden widths: one
// constant per bound, pinned equal to foundation_pipeline_contract.py by
// test_foundation_pipeline_width_matrix. 256 caps compile time and register
// pressure; it is a feasibility bound, not a qualification claim.
inline constexpr long long kR0BasisMax = 256;
inline constexpr long long kReadoutHiddenMax = 256;

// High-level target/precision policy for one resolution. Per-stage registry
// fields (variants, topology, launch, access, entry points) are derived here,
// never supplied by Python.
struct StageSetPolicy {
    std::string target = "host";
    std::string precision = "float32";
    std::string profile = "generic_abi3";
    long long edge_tile = 64;
    // Concrete variant per stage. Missing entries use the closed default for
    // the target (host baseline / device production defaults).
    std::map<std::string, std::string> variants;
    std::filesystem::path abi_header_path;
    nlohmann::json abi = nlohmann::json::object();
    nlohmann::json build_base = nlohmann::json::object();
    long long generation = 20;
    std::string sequence_version = "angular-slabs-v1";
    std::string source_content_sha256;
    std::string native_source_content_sha256;
    std::string generator_closure_sha256;
    nlohmann::json git_provenance = nlohmann::json::object();
    std::string model_sha256;
    std::string model_file_sha256;
    // Resolved compile policy for the target: host policy identity/CPU/cxx
    // flags, or the fixed SM120 capability/NVRTC options. Resolution performs
    // no compiler executable/version probe; consumers hand these in.
    nlohmann::json host_policy;
    nlohmann::json cpu = nlohmann::json::object();
    std::vector<std::string> cxx_flags;
    nlohmann::json compute_capability;
    nlohmann::json runtime_target;
    std::vector<std::string> nvrtc_options;
    std::vector<std::string> hiprtc_options;
};

StageSetPolicy stage_set_policy_from_json(const nlohmann::json& value);

struct StageSpec {
    std::string name;
    long long launch_id = 0;
    std::vector<std::string> variants;
    std::vector<std::string> entry_points;
    nlohmann::json topology = nlohmann::json::object();
    std::string abi;
    std::string layout = "angular-slabs-v1";
    nlohmann::json launch = nlohmann::json::object();
    std::string access;
    std::string access_sha256;
};

struct ResolvedStage {
    StageSpec spec;
    std::string variant;
    std::string kind = "foundation";
    std::string direction = "forward";
    std::string layout = "angular-slabs-v1";
    std::string artifact_id;
    long long launch_id = 0;
    long long edge_tile = 64;
    std::string profile = "generic_abi3";
    std::vector<std::string> entry_points;
    nlohmann::json topology = nlohmann::json::object();
    nlohmann::json launch = nlohmann::json::object();
    nlohmann::json model_identity = nlohmann::json::object();
    std::string model_digest;
    std::string stage_fingerprint;
    std::string model_sha256;
    std::string model_file_sha256;
    std::string artifact_name;
    // Complete generated source (semantic body plus at most one metadata
    // block) and its Task 1 identity.
    std::string source;
    stageidentity::SourceIdentity identity;
    // Model-dependent rendered body (addressing plus the rendered stage
    // source), retained setup-only. A CPU portability candidate reuses these
    // bytes and changes only the semantic target-policy block, so fallback
    // never reparses or rerenders the model. It is carried in
    // resolution_json for the retarget round-trip, but never emitted in
    // prepare/outcome reports.
    std::string render_body;
    std::string access;
    std::string access_sha256;
    // Request/model/variant identity used by registry admission: canonical
    // model-dependent fields plus both model hashes and the stage variant.
    nlohmann::json registry_identity = nlohmann::json::object();
    std::string registry_digest;
    // Canonical digest of the projected per-family render payload. The
    // payload itself never crosses the resolver boundary; MH0 leaves this
    // empty because its payload is the borrowed model.
    std::string render_payload_digest;
};

struct StageSetResolution {
    std::string pipeline = "mh0";
    std::string layout = "angular-slabs-v1";
    std::string target = "host";
    std::string precision = "float32";
    std::string profile = "generic_abi3";
    std::string sequence_version = "angular-slabs-v1";
    std::string model_sha256;
    std::string model_file_sha256;
    // MH1 packet extents (empty for MH0). The request's manifest metadata and
    // the Python-side publication path consume this model projection.
    nlohmann::json packet_extents = nlohmann::json::object();
    // Declared invariant, not a measurement: the caller owns the single
    // parsed immutable model this resolver borrows. Resolution performs one
    // admission/render pass and never reparses or copies the model payload
    // into per-stage rows.
    long long parse_count = 1;
    long long render_count = 0;
    // Rows served from retained render bodies by retarget_stage_set; these
    // never reparse or rerender the model.
    long long body_reuse_count = 0;
    std::vector<ResolvedStage> stages;
};

// Derive and render all nine stages from one borrowed immutable model. Throws
// std::invalid_argument for unsupported model graphs, target/variant/profile
// combinations, D3, and unsafe access declarations.
StageSetResolution resolve_mh0_stage_set(
    std::shared_ptr<const nlohmann::json> model, const StageSetPolicy& policy);

// Produce another CPU policy candidate for one already-resolved stage set.
// The model-dependent rendered bodies are reused verbatim; only the semantic
// target-policy block (effective flags, portability tag, CPU identity) and the
// excluded metadata block are re-emitted. This is the no-rerender fallback
// path: it never needs the model again. Throws std::invalid_argument when the
// target changes or the resolution predates body retention.
StageSetResolution retarget_mh0_stage_set(
    const StageSetResolution& resolution, const StageSetPolicy& policy);

nlohmann::json resolution_json(const StageSetResolution& resolution);

// The nine canonical stage names in launch order.
const std::vector<std::string>& stage_order();

// The declared five-stage single-layer sequence or the historical nine-stage
// sequence. Stable launch IDs remain registry properties; sequence identity is
// carried separately by StageSetPolicy::sequence_version.
const std::vector<std::string>& stage_order_for_model(const nlohmann::json& model);

// Admit one prepared row against its common StageCache source manifest.
// Requires the stage and access digests recorded in that manifest, a positive
// artifact size, the exact source schema, and the existing access policy.
// Throws codegen::JitManifestError or std::invalid_argument on any mismatch.
struct RegistryEntry {
    ResolvedStage stage;
    nlohmann::json manifest;
    std::filesystem::path entry_path;
    std::filesystem::path source_path;
    std::filesystem::path artifact_path;
    std::uint64_t artifact_size = 0;
    std::string artifact_sha256;
};

RegistryEntry admit_stage_cache_entry(
    const ResolvedStage& stage, const nlohmann::json& manifest,
    const std::filesystem::path& entry_path,
    bool require_source = true);

// Reject a non-native registry row before resolution. A row is native only
// when it is marked by this resolver and carries the canonical stage/variant
// and both model hashes; Python-supplied per-stage registry fields are refused.
void admit_native_registry_row(
    const nlohmann::json& row, const StageSetPolicy& policy);

} // namespace symmetrix::mh0
