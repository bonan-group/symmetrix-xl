#include "jit_bundle_lookup.hpp"

#include <cstdlib>
#include <sstream>

namespace symmetrix::jitbundle {

namespace {

std::vector<std::filesystem::path> split_path_list(const char* raw)
{
    std::vector<std::filesystem::path> roots;
    if (raw == nullptr)
        return roots;
    std::istringstream stream(raw);
    std::string item;
    while (std::getline(stream, item, ':'))
        if (!item.empty())
            roots.emplace_back(item);
    return roots;
}

} // namespace

stagebundle::StageSetPrepareResult resolve_source_keyed_stage_set(
    const mh0::StageSetResolution& resolution,
    const stagebundle::StagePrepareOptions& options)
{
    return stagebundle::prepare_stage_set(resolution, options);
}

std::string user_cache_root_from_environment()
{
    if (const char* override_path = std::getenv("SYMMETRIX_JIT_CACHE");
        override_path != nullptr && *override_path != '\0')
        return override_path;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg != '\0')
        return std::string(xdg) + "/symmetrix/execution-jit";
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        return std::string(home) + "/.cache/symmetrix/execution-jit";
    return "";
}

std::vector<std::filesystem::path> package_roots_from_environment()
{
    // Only the current source-keyed spelling is honored. The retired
    // MH1-bundle environment variables are not aliases: an operator that
    // exports one must be migrated, not silently accepted.
    return split_path_list(std::getenv("SYMMETRIX_STAGE_PACKAGE_ROOTS"));
}

} // namespace symmetrix::jitbundle
