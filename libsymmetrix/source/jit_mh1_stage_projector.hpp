#pragma once

// Native MH1 stage registry and per-stage payload projection (M7-A Task 3).
//
// One resolver derives the canonical seventeen MH1 stage rows from one
// immutable model and the high-level target policy: stage spec, default
// variant, emitted topology, per-family render payload, access contract,
// generated semantic/full source, stage fingerprint, model-dependent
// identity, Task 1 SourceIdentity, and the compile identity that travels in
// the generated source. Every stage body is produced by the existing native
// MH1 renderer; Python no longer projects a payload, topology, or symbol row.
//
// The request built from this resolution owns only validated model-dependent
// identity (stage, variant, topology, model identity, emitted source) plus the
// target policy. Expanded stage payloads, family shape, compiler command, and
// cache key stay native.

#include "jit_mh0_stage_registry.hpp"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace symmetrix::mh1 {

// Registry origin marker of resolved MH1 rows.
inline constexpr const char* kRegistryOrigin = "native-mh1";

// The MH1 pipeline ABI tag embedded in every stage descriptor.
inline constexpr const char* kPipelineAbiTag = "symmetrix.mh1-pipeline/3";

// Derive and render all seventeen MH1 artifact stages from one borrowed
// immutable model. Throws std::invalid_argument for unsupported model graphs
// (missing embedded MH1 contract, residual first interaction, field coupling,
// D3/dispersion), target/variant/profile combinations, and readout paths the
// generated bodies cannot represent. Resolution writes no files.
mh0::StageSetResolution resolve_mh1_stage_set(
    std::shared_ptr<const nlohmann::json> model,
    const mh0::StageSetPolicy& policy);

// Produce another CPU policy candidate for one already-resolved MH1 stage set.
// The rendered stage bodies are reused verbatim; only the semantic
// target-policy block and the excluded metadata block change. The model is not
// needed, reparsed, or rerendered.
mh0::StageSetResolution retarget_mh1_stage_set(
    const mh0::StageSetResolution& resolution,
    const mh0::StageSetPolicy& policy);

// Resolution rows as JSON. Each row carries the shared ResolvedStage fields,
// the MH1 layer/stage-code/ABI-version identity, the projected payload digest
// (identity, never the expanded payload), and the Task 1 source identity.
// `packet_extents` is the model's own v4 packet projection.
nlohmann::json resolution_json(const mh0::StageSetResolution& resolution);

// Emit one stage's topology from a packet-extents projection. This is the
// same derivation resolution uses; it is exposed so projection admission can
// be exercised directly (a packet missing any model-derived axis is refused).
nlohmann::json projected_stage_topology_json(
    const std::string& stage, const nlohmann::json& packet_extents);

} // namespace symmetrix::mh1
