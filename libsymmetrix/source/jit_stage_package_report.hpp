#pragma once

// Read-only report of one installed source-free stage package root.
//
// The report consumes the recorded per-stage keys and provenance; it never
// recomputes a source identity, derives a bundle key, or invents a second
// identity. `_backend_build_info` uses it to state the actual installed
// per-stage counts, bytes, and provenance of the extension's sibling
// `_stage_artifacts` root.

#include <filesystem>
#include <nlohmann/json.hpp>

namespace symmetrix::stagepackage {

inline constexpr const char* installed_directory_name = "_stage_artifacts";

// Report one root. An absent root yields `present=false`; a present root with
// invalid or stray entries reports diagnostics instead of throwing.
nlohmann::json stage_package_report(const std::filesystem::path& root);

// Report the `_stage_artifacts` directory beside the loaded extension. An
// unresolvable module path yields an absent report.
nlohmann::json loaded_stage_package_report();

} // namespace symmetrix::stagepackage
