#pragma once

// One native entry point for source-keyed stage-set resolution and
// preparation (M7-A Task 7B).
//
// The standalone prebuild CLI and the LAMMPS pair style share this path: the
// native MH0 registry or MH1 projector derives every stage row from one model
// and the high-level target policy, and the source-keyed scheduler resolves
// requested roots, installed package roots, the user cache, and finally
// compile-on-miss. There is no request JSON, bundle manifest, or bundle key.

#include "jit_mh0_stage_registry.hpp"
#include "jit_stage_bundle.hpp"

#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace symmetrix::stagebundle {

struct NativeStageSetRequest {
    std::filesystem::path model_path;
    // "mh0" (foundation stages) or "mh1" (the seventeen MH1 stage slots).
    std::string pipeline;
    // "host" or "sm_120".
    std::string target = "host";
    std::string precision = "float32";
    std::string profile = "generic_abi3";
    long long edge_tile = 64;
    std::map<std::string, std::string> variants;
    // The staged route's deterministic selection: overlay the `deterministic`
    // variant of every reverse radial stage the model's stage order declares
    // (r0_reverse, and r1_reverse for a two-layer model), overriding the
    // `variants` entries for those stages. `false` (the default) selects
    // nothing.
    bool deterministic = false;
    // 0 probes caches only; the default is four bounded workers.
    int stage_jobs = 4;
    bool compile_on_miss = true;
    // A miss must never fall back silently for a staged request.
    bool allow_uncompiled_fallback = false;
    std::optional<long long> generation;
    std::optional<std::string> generator_closure_sha256;
    std::optional<std::string> host_target;
    std::optional<std::string> host_flags;
    // Empty selects this build's embedded ABI-header location.
    std::optional<std::filesystem::path> abi_header_path;
    // Required for target "sm_120": the CUDA compute-capability record the
    // runtime reported ({available, compute_capability, ...}).
    nlohmann::json compute_capability;
    std::filesystem::path cache_root;
    // Read-only source-retaining entries (identity recomputed).
    std::vector<std::filesystem::path> requested_roots;
    // Installed package entries: artifact + per-stage manifest only.
    std::vector<std::filesystem::path> package_roots;
    // Empty selects this build's embedded provenance.
    std::string source_content_sha256;
    std::string native_source_content_sha256;
};

struct NativeStageSet {
    mh0::StageSetResolution resolution;
    StageSetPrepareResult prepared;
    // Raw model-file SHA-256 the resolution was derived from and the canonical
    // model digest; the loader boundary compares them with the loaded model.
    std::string model_file_sha256;
    std::string model_sha256;
    nlohmann::json provenance = nlohmann::json::object();
};

// Resolve and prepare one stage set. Throws std::invalid_argument for a
// rejected model/policy and codegen errors for unreadable inputs; a stage
// compilation failure is reported by `prepared.status`, never thrown.
NativeStageSet prepare_native_stage_set(const NativeStageSetRequest& request);

} // namespace symmetrix::stagebundle
