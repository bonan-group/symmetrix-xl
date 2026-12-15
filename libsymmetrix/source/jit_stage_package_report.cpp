#include "jit_stage_package_report.hpp"

#include "jit_stage_bundle.hpp"
#include "jit_stage_source_identity.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace symmetrix::stagepackage {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kProvenanceFields[] = {
    "source_content_sha256",
    "native_source_content_sha256",
    "generator_closure_sha256",
    "model_sha256",
    "model_file_sha256",
    "target",
};

bool is_digest_name(const std::string& name)
{
    return name.size() == 64
        && std::all_of(name.begin(), name.end(), [](unsigned char byte) {
               return (byte >= '0' && byte <= '9')
                   || (byte >= 'a' && byte <= 'f');
           });
}

nlohmann::json empty_report()
{
    return {
        {"layout", std::string(installed_directory_name)},
        {"present", false},
        {"artifact_count", 0},
        {"installed_bytes", 0},
        {"pipeline_counts", {{"mh0", 0}, {"mh1", 0}}},
        {"pipeline_bytes", {{"mh0", 0}, {"mh1", 0}}},
        {"stages", nlohmann::json::array()},
        {"provenance", nlohmann::json::object()},
        {"diagnostics", nlohmann::json::array()},
    };
}

class PipelineIndex {
public:
    PipelineIndex()
    {
        for (const std::string pipeline : {"mh0", "mh1"})
            for (const auto& stage : stagebundle::artifact_stages(pipeline))
                pipeline_by_stage.emplace(stage, pipeline);
    }

    std::string operator()(const std::string& stage) const
    {
        const auto found = pipeline_by_stage.find(stage);
        return found == pipeline_by_stage.end() ? std::string() : found->second;
    }

private:
    std::map<std::string, std::string> pipeline_by_stage;
};

fs::path module_directory()
{
    static const fs::path directory = [] {
        Dl_info information{};
        if (::dladdr(
                reinterpret_cast<void*>(
                    &stage_package_report),
                &information)
                == 0
            || information.dli_fname == nullptr
            || *information.dli_fname == '\0')
            return fs::path();
        return fs::path(information.dli_fname).parent_path();
    }();
    return directory;
}

} // namespace

nlohmann::json stage_package_report(const fs::path& root)
{
    nlohmann::json report = empty_report();
    if (root.empty())
        return report;
    std::error_code error;
    if (!fs::is_directory(root, error) || error)
        return report;
    report["present"] = true;

    const PipelineIndex pipeline_of;
    std::vector<std::string> entries;
    for (fs::directory_iterator iterator(root, error), end;
         !error && iterator != end; iterator.increment(error))
        entries.push_back(iterator->path().filename().string());
    if (error) {
        report["diagnostics"].push_back(
            "could not inspect installed stage root: " + error.message());
        return report;
    }
    std::sort(entries.begin(), entries.end());

    std::set<std::string> provenance_targets;
    // The first recorded value of each shared provenance field, with the entry
    // that recorded it. A later disagreement is reported instead of silently
    // presenting the first value as the whole root's provenance.
    std::map<std::string, std::pair<std::string, std::string>>
        first_provenance;
    std::pair<std::string, std::string> first_git;
    for (const auto& name : entries) {
        const fs::path entry_path = root / name;
        if (!is_digest_name(name)) {
            report["diagnostics"].push_back(
                "unexpected package entry '" + name + "'");
            continue;
        }
        try {
            const auto entry =
                stageidentity::validate_installed_entry(entry_path, name);
            const std::uint64_t bytes =
                static_cast<std::uint64_t>(fs::file_size(
                    entry.artifact_path, error));
            if (error) {
                report["diagnostics"].push_back(
                    name + ": could not read artifact size");
                continue;
            }
            const auto& provenance = entry.manifest.at("provenance");
            const std::string stage = provenance.value("stage", std::string());
            // MH0 and MH1 share stage names (``r0_forward`` ...), so a stage
            // name alone cannot place a combined root. Entries written since
            // the pipeline was recorded carry it; older entries keep the
            // stage-name fallback.
            std::string pipeline = provenance.value("pipeline", std::string());
            if (pipeline != "mh0" && pipeline != "mh1")
                pipeline = pipeline_of(stage);
            report["artifact_count"] =
                report["artifact_count"].get<std::uint64_t>() + 1;
            report["installed_bytes"] =
                report["installed_bytes"].get<std::uint64_t>() + bytes;
            if (!pipeline.empty()) {
                report["pipeline_counts"][pipeline] =
                    report["pipeline_counts"][pipeline].get<std::uint64_t>() + 1;
                report["pipeline_bytes"][pipeline] =
                    report["pipeline_bytes"][pipeline].get<std::uint64_t>()
                    + bytes;
            }
            report["stages"].push_back({
                {"stage", stage},
                {"pipeline", pipeline},
                {"stage_key", name},
                {"artifact_bytes", bytes},
                {"target", provenance.value("target", std::string())},
            });
            for (const std::string_view field : kProvenanceFields) {
                const auto found = provenance.find(std::string(field));
                if (found == provenance.end() || !found->is_string()
                    || found->get<std::string>().empty())
                    continue;
                if (std::string(field) == "target") {
                    provenance_targets.insert(found->get<std::string>());
                    continue;
                }
                const std::string value = found->get<std::string>();
                const auto [position, inserted] = first_provenance.emplace(
                    std::string(field), std::make_pair(value, name));
                if (!inserted && position->second.first != value)
                    report["diagnostics"].push_back(
                        "stage package entries disagree on provenance "
                        + std::string(field) + ": " + position->second.second
                        + " has " + position->second.first + ", " + name
                        + " has " + value);
                if (!report["provenance"].contains(std::string(field)))
                    report["provenance"][std::string(field)] = value;
            }
            if (provenance.contains("git") && provenance.at("git").is_object()) {
                const std::string git_dump = provenance.at("git").dump();
                if (first_git.first.empty()) {
                    first_git = {git_dump, name};
                    report["provenance"]["git"] = provenance.at("git");
                } else if (first_git.first != git_dump) {
                    report["diagnostics"].push_back(
                        "stage package entries disagree on provenance git: "
                        + first_git.second + " has " + first_git.first + ", "
                        + name + " has " + git_dump);
                }
            }
        } catch (const std::exception& failure) {
            report["diagnostics"].push_back(name + ": " + failure.what());
        }
    }
    nlohmann::json targets = nlohmann::json::array();
    for (const auto& target : provenance_targets)
        targets.push_back(target);
    report["provenance"]["targets"] = std::move(targets);
    return report;
}

nlohmann::json loaded_stage_package_report()
{
    const fs::path directory = module_directory();
    if (directory.empty())
        return empty_report();
    return stage_package_report(directory / installed_directory_name);
}

} // namespace symmetrix::stagepackage
