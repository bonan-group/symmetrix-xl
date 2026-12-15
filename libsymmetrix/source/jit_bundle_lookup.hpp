#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "jit_stage_bundle.hpp"

namespace symmetrix::jitbundle {

inline bool compile_policy_from_literal(const std::string& text, std::string& policy)
{
    if (text == "yes" || text == "on" || text == "true" || text == "1"
        || text == "prepare-on-miss") {
        policy = "prepare-on-miss";
        return true;
    }
    if (text == "package-only") {
        policy = "package-only";
        return true;
    }
    if (text == "no" || text == "off" || text == "false" || text == "0"
        || text == "none") {
        policy = "none";
        return true;
    }
    return false;
}

// Source-keyed per-stage lookup (the calculator's runtime contract): one
// ordered stage-key vector is resolved stage-by-stage in requested ->
// installed package -> user cache -> compile-on-miss order. Compiler probes
// happen only after all three probes miss. No request, bundle, or model-file
// key participates.
stagebundle::StageSetPrepareResult resolve_source_keyed_stage_set(
    const mh0::StageSetResolution& resolution,
    const stagebundle::StagePrepareOptions& options);

std::string user_cache_root_from_environment();
std::vector<std::filesystem::path> package_roots_from_environment();

} // namespace symmetrix::jitbundle
