// Native standalone stage prebuild and package publisher (M7-A revision).
//
// One model path, one pipeline, one target/policy, one output root, one cache
// root, and a bounded worker count. The executable runs exactly the runtime
// path: the native MH0 registry or MH1 projector resolves and hashes every
// stage source, and the shared source-keyed scheduler resolves/compiles each
// stage independently. There is no request JSON, no bundle key, no expanded
// per-stage request payload, no Python, no network, and no torch.
//
// Output is a package root of hash-addressed per-stage entries only:
//
//   <output-root>/<stage_key>/manifest.json
//   <output-root>/<stage_key>/<recorded artifact name>
//
// The entry matches the installed-package lookup layout exactly (artifact +
// per-stage manifest, no generated-source payload). The local cache root keeps
// the source-retaining entries the scheduler writes, so a repeated invocation
// reuses identical source keys and compiles nothing.
//
// Exit codes: 0 package ready, 1 prepare/publication failure, 2 rejected input
// before compilation, 64 usage error.

#include "jit_codegen_core.hpp"
#include "jit_stage_bundle.hpp"
#include "jit_stage_cache.hpp"
#include "jit_stage_set_native.hpp"
#include "mh1_pipeline_sequence.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

namespace {

constexpr const char* kResultFormat =
    "symmetrix.prepare-stage-package-result/1";

constexpr int kExitReady = 0;
constexpr int kExitFailed = 1;
constexpr int kExitRejected = 2;
constexpr int kExitUsage = 64;

namespace fs = std::filesystem;

std::string read_bytes(const fs::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("could not read " + path.string());
    return std::string(
        (std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

// New cache/package roots are private (0700); an existing root is hardened to
// the same mode so a warm arm cannot inherit a group/world-writable tree.
void ensure_private_directory(const fs::path& path)
{
    std::error_code error;
    fs::create_directories(path, error);
    if (error)
        throw std::runtime_error(
            "could not create " + path.string() + ": " + error.message());
    fs::permissions(
        path, fs::perms::owner_all, fs::perm_options::replace, error);
    if (error)
        throw std::runtime_error(
            "could not restrict " + path.string() + ": " + error.message());
}

void emit(const nlohmann::json& value)
{
    std::cout << value.dump(2) << '\n';
    std::cout.flush();
}

struct Arguments {
    fs::path model;
    std::string pipeline;
    std::string target = "host";
    std::optional<std::string> host_target;
    std::optional<std::string> host_flags;
    std::string precision = "float32";
    std::string profile = "generic_abi3";
    long long edge_tile = 64;
    fs::path output_root;
    fs::path cache_root;
    bool cache_root_explicit = false;
    int stage_jobs = 4;
    fs::path abi_header;
    long long generation = 0;
    std::optional<std::string> expected_model_file_sha256;
    std::optional<std::string> expected_model_sha256;
    std::optional<std::string> generator_closure_sha256;
    std::optional<nlohmann::json> compute_capability;
    std::optional<long long> compute_capability_code;
};

nlohmann::json base_result()
{
    return nlohmann::json{
        {"schema", kResultFormat},
        {"status", "failed"},
        {"pipeline", ""},
        {"layout", ""},
        {"target", ""},
        {"precision", ""},
        {"sequence_version", ""},
        {"model", ""},
        {"model_sha256", ""},
        {"model_file_sha256", ""},
        {"output_root", ""},
        {"cache_root", ""},
        {"stage_jobs", 0},
        {"distinct_keys", 0},
        {"stages", nlohmann::json::array()},
        {"artifact_count", 0},
        {"compiled", 0},
        {"cache_hits", 0},
        {"row_cache_hits", 0},
        {"package_hits", 0},
        {"reason", ""},
        {"failed_stage", ""},
        {"diagnostics", nlohmann::json::array()},
        {"provenance", nlohmann::json::object()}};
}

std::string usage_text()
{
    return "usage: symmetrix-stage-bundle-prepare <model.json> "
           "--pipeline mh0|mh1 --output-root <dir> [--target host|sm_120|gfx<arch>] "
           "[--host-target <policy>] [--host-flags <flags>] "
           "[--precision float32|float64] [--profile <name>] "
           "[--edge-tile 64|128] [--cache-root <dir>] [--stage-jobs N] "
           "[--abi-header <path>] [--generation N] "
           "[--compute-capability-code N] [--compute-capability-json <json>] "
           "[--generator-closure-sha256 <hex>] "
           "[--expect-model-file-sha256 <hex>] [--expect-model-sha256 <hex>]";
}

bool is_digest(const std::string& text)
{
    return text.size() == 64
        && std::all_of(text.begin(), text.end(), [](unsigned char byte) {
               return (byte >= '0' && byte <= '9')
                   || (byte >= 'a' && byte <= 'f');
           });
}

nlohmann::json rejected(const std::string& reason, int& exit_code)
{
    exit_code = kExitRejected;
    nlohmann::json result = base_result();
    result["status"] = "rejected";
    result["reason"] = reason;
    result["diagnostics"] = nlohmann::json::array({reason});
    return result;
}

std::string require_value(
    const std::vector<std::string>& arguments, std::size_t& index,
    const std::string& flag)
{
    if (index + 1 >= arguments.size())
        throw std::invalid_argument("option " + flag + " requires a value");
    return arguments[++index];
}

long long parse_integer(const std::string& text, const std::string& flag)
{
    try {
        std::size_t consumed = 0;
        const long long value = std::stoll(text, &consumed);
        if (consumed != text.size())
            throw std::invalid_argument("trailing text");
        return value;
    } catch (const std::exception&) {
        throw std::invalid_argument("option " + flag + " requires an integer");
    }
}

Arguments parse_arguments(const std::vector<std::string>& arguments)
{
    Arguments parsed;
    std::vector<std::string> positional;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        const std::string& argument = arguments[index];
        if (argument == "--pipeline") {
            parsed.pipeline = require_value(arguments, index, argument);
        } else if (argument == "--target") {
            parsed.target = require_value(arguments, index, argument);
        } else if (argument == "--host-target") {
            parsed.host_target = require_value(arguments, index, argument);
        } else if (argument == "--host-flags") {
            parsed.host_flags = require_value(arguments, index, argument);
        } else if (argument == "--precision") {
            parsed.precision = require_value(arguments, index, argument);
        } else if (argument == "--profile") {
            parsed.profile = require_value(arguments, index, argument);
        } else if (argument == "--edge-tile") {
            parsed.edge_tile = parse_integer(
                require_value(arguments, index, argument), argument);
        } else if (argument == "--output-root") {
            parsed.output_root = require_value(arguments, index, argument);
        } else if (argument == "--cache-root") {
            parsed.cache_root = require_value(arguments, index, argument);
            parsed.cache_root_explicit = true;
        } else if (argument == "--stage-jobs") {
            parsed.stage_jobs = static_cast<int>(parse_integer(
                require_value(arguments, index, argument), argument));
        } else if (argument == "--abi-header") {
            parsed.abi_header = require_value(arguments, index, argument);
        } else if (argument == "--generation") {
            parsed.generation = parse_integer(
                require_value(arguments, index, argument), argument);
        } else if (argument == "--compute-capability-code") {
            parsed.compute_capability_code = parse_integer(
                require_value(arguments, index, argument), argument);
        } else if (argument == "--compute-capability-json") {
            const std::string text =
                require_value(arguments, index, argument);
            try {
                parsed.compute_capability = nlohmann::json::parse(text);
            } catch (const std::exception&) {
                throw std::invalid_argument(
                    "option --compute-capability-json is not valid JSON");
            }
        } else if (argument == "--generator-closure-sha256") {
            parsed.generator_closure_sha256 =
                require_value(arguments, index, argument);
        } else if (argument == "--expect-model-file-sha256") {
            parsed.expected_model_file_sha256 =
                require_value(arguments, index, argument);
        } else if (argument == "--expect-model-sha256") {
            parsed.expected_model_sha256 =
                require_value(arguments, index, argument);
        } else if (argument == "--help" || argument == "-h") {
            throw std::invalid_argument(usage_text());
        } else if (!argument.empty() && argument.front() == '-') {
            throw std::invalid_argument("unknown option " + argument);
        } else {
            positional.push_back(argument);
        }
    }
    if (positional.size() != 1)
        throw std::invalid_argument(
            "exactly one model path must be supplied\n" + usage_text());
    parsed.model = positional.front();
    if (parsed.pipeline != "mh0" && parsed.pipeline != "mh1")
        throw std::invalid_argument("--pipeline must be mh0 or mh1");
    if (!symmetrix::stageidentity::is_supported_target(parsed.target))
        throw std::invalid_argument("unsupported --target '" + parsed.target + "'");
    if (parsed.precision != "float32" && parsed.precision != "float64")
        throw std::invalid_argument("--precision must be float32 or float64");
    if (parsed.edge_tile != 64 && parsed.edge_tile != 128)
        throw std::invalid_argument("--edge-tile must be 64 or 128");
    if (parsed.output_root.empty())
        throw std::invalid_argument("--output-root is required");
    if (parsed.stage_jobs <= 0)
        throw std::invalid_argument("--stage-jobs must be a positive integer");
    if (parsed.generation < 0)
        throw std::invalid_argument("--generation must be nonnegative");
    if (parsed.generator_closure_sha256.has_value()
        && !is_digest(*parsed.generator_closure_sha256))
        throw std::invalid_argument(
            "--generator-closure-sha256 must be a lowercase SHA-256 digest");
    if (parsed.expected_model_file_sha256.has_value()
        && !is_digest(*parsed.expected_model_file_sha256))
        throw std::invalid_argument(
            "--expect-model-file-sha256 must be a lowercase SHA-256 digest");
    if (parsed.expected_model_sha256.has_value()
        && !is_digest(*parsed.expected_model_sha256))
        throw std::invalid_argument(
            "--expect-model-sha256 must be a lowercase SHA-256 digest");
    return parsed;
}

// Atomically-ish publish one package entry: manifest + artifact only. An
// existing valid entry is reused; an existing invalid entry is a failure so a
// stale package can never be silently accepted.
bool publish_package_entry(
    const symmetrix::stagebundle::StageOutcome& outcome,
    const fs::path& output_root, std::string& detail)
{
    const std::string key = outcome.source_sha256;
    const fs::path entry_path = outcome.record.value("entry_path", std::string());
    if (!is_digest(key) || entry_path.empty()) {
        detail = "stage '" + outcome.stage + "' has no hash-addressed entry";
        return false;
    }
    const auto existing = symmetrix::stagecache::installed_cache_probe(
        output_root, key, false, outcome.record.value("target", std::string()));
    const auto access_record = outcome.record.find("access_sha256");
    const std::string expected_access =
        access_record != outcome.record.end() && access_record->is_string()
        ? access_record->get<std::string>() : std::string();
    if (existing.has_value()) {
        const std::string existing_digest =
            existing->manifest.at("artifact").value("sha256", std::string());
        const std::string wanted =
            outcome.record.value("so_sha256", std::string()).empty()
            ? outcome.record.value("cubin_sha256", std::string())
            : outcome.record.value("so_sha256", std::string());
        if (!wanted.empty() && existing_digest != wanted) {
            detail = "package entry " + key
                + " exists with different artifact bytes";
            return false;
        }
        if (!expected_access.empty()
            && (!existing->manifest.contains("access_sha256")
                || !existing->manifest.at("access_sha256").is_string()
                || existing->manifest.at("access_sha256").get<std::string>()
                    != expected_access)) {
            detail = "existing package entry " + key
                + " does not record the stage access contract";
            return false;
        }
        detail = "reused";
        return true;
    }

    const fs::path source_manifest =
        entry_path / std::string(symmetrix::stageidentity::source_manifest_filename);
    const std::string manifest_text = read_bytes(source_manifest);
    nlohmann::json manifest;
    try {
        manifest = nlohmann::json::parse(manifest_text);
        symmetrix::stageidentity::validate_source_manifest(manifest);
    } catch (const std::exception& error) {
        detail = std::string("package manifest is invalid: ") + error.what();
        return false;
    }
    bool manifest_updated = false;
    if (!expected_access.empty()) {
        if (!manifest.contains("access_sha256")) {
            manifest["access_sha256"] = expected_access;
            try {
                symmetrix::stageidentity::validate_source_manifest(manifest);
            } catch (const std::exception& error) {
                detail = std::string("package manifest access digest is invalid: ")
                    + error.what();
                return false;
            }
            manifest_updated = true;
        } else if (!manifest.at("access_sha256").is_string()
                   || manifest.at("access_sha256").get<std::string>()
                       != expected_access) {
            detail = "package manifest does not record the stage access contract";
            return false;
        }
    }
    const std::string artifact_name =
        manifest.at("artifact").at("name").get<std::string>();
    const fs::path source_artifact = entry_path / artifact_name;
    if (!fs::is_regular_file(source_artifact)) {
        detail = "cached artifact is missing for stage '" + outcome.stage + "'";
        return false;
    }

    const fs::path destination = output_root / key;
    std::error_code error;
    if (fs::exists(destination, error)) {
        detail = "package entry " + key + " exists but is not a valid entry";
        return false;
    }
    const fs::path staging =
        output_root / (".staging-" + key + "-" + std::to_string(::getpid()));
    fs::remove_all(staging, error);
    fs::create_directories(staging, error);
    if (error) {
        detail = "could not create package staging directory: " + error.message();
        return false;
    }
    try {
        if (manifest_updated) {
            const std::string updated =
                symmetrix::codegen::python_json_dumps(manifest, 2) + "\n";
            std::ofstream stream(
                staging / "manifest.json",
                std::ios::binary | std::ios::trunc);
            if (!stream)
                throw std::runtime_error("could not write package manifest");
            stream.write(
                updated.data(), static_cast<std::streamsize>(updated.size()));
            if (!stream)
                throw std::runtime_error("could not write package manifest");
        } else {
            fs::copy_file(
                source_manifest, staging / "manifest.json",
                fs::copy_options::overwrite_existing);
        }
        fs::copy_file(
            source_artifact, staging / artifact_name,
            fs::copy_options::overwrite_existing);
    } catch (const std::exception& error_text) {
        fs::remove_all(staging, error);
        detail = std::string("could not copy package entry: ") + error_text.what();
        return false;
    }
    fs::rename(staging, destination, error);
    if (error) {
        fs::remove_all(staging, error);
        detail = "could not publish package entry " + key + ": " + error.message();
        return false;
    }
    const auto probe = symmetrix::stagecache::installed_cache_probe(
        output_root, key, false, outcome.record.value("target", std::string()));
    if (!probe.has_value()) {
        detail = "published package entry " + key + " does not verify";
        return false;
    }
    detail = "published";
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    Arguments parsed;
    try {
        parsed = parse_arguments(arguments);
    } catch (const std::invalid_argument& error) {
        nlohmann::json result = base_result();
        result["status"] = "usage";
        result["reason"] = error.what();
        emit(result);
        return kExitUsage;
    }

    int exit_code = kExitRejected;
    nlohmann::json result = base_result();
    nlohmann::json model;
    std::string model_file_sha256;
    std::string model_sha256;
    try {
        if (!fs::is_regular_file(parsed.model))
            throw std::invalid_argument(
                "model path is not a readable regular file: "
                + parsed.model.string());
        const std::string model_text = read_bytes(parsed.model);
        model_file_sha256 = symmetrix::codegen::sha256_hex(model_text);
        model = nlohmann::json::parse(model_text);
        if (!model.is_object())
            throw std::invalid_argument("the model JSON must be an object");
        model_sha256 = symmetrix::codegen::sha256_hex(
            symmetrix::codegen::canonical_json(model));
        if (parsed.expected_model_file_sha256.has_value()
            && *parsed.expected_model_file_sha256 != model_file_sha256)
            throw std::invalid_argument(
                "the model file raw SHA-256 does not match "
                "--expect-model-file-sha256");
        if (parsed.expected_model_sha256.has_value()
            && *parsed.expected_model_sha256 != model_sha256)
            throw std::invalid_argument(
                "the canonical model SHA-256 does not match "
                "--expect-model-sha256");
    } catch (const nlohmann::json::parse_error& error) {
        emit(rejected(
            std::string("malformed model JSON: ") + error.what(), exit_code));
        return exit_code;
    } catch (const std::invalid_argument& error) {
        emit(rejected(error.what(), exit_code));
        return exit_code;
    } catch (const std::exception& error) {
        emit(rejected(error.what(), exit_code));
        return exit_code;
    }

    fs::path output_root = fs::absolute(parsed.output_root).lexically_normal();
    fs::path cache_root;
    if (parsed.cache_root_explicit) {
        cache_root = fs::absolute(parsed.cache_root).lexically_normal();
        const fs::path relative = cache_root.lexically_relative(output_root);
        const bool inside_or_equal = !relative.empty()
            && *relative.begin() != fs::path("..");
        if (inside_or_equal) {
            int rejected_code = kExitRejected;
            nlohmann::json rejected_result = rejected(
                "the cache root must not be the package output root or inside it",
                rejected_code);
            rejected_result["output_root"] = output_root.string();
            rejected_result["cache_root"] = cache_root.string();
            emit(rejected_result);
            return rejected_code;
        }
    } else {
        const std::string name = output_root.filename().string();
        cache_root = output_root.parent_path()
            / (name.empty() ? ".stage-cache" : name + ".stage-cache");
    }
    const fs::path abi_header = parsed.abi_header.empty()
        ? fs::path(SYMMETRIX_STAGE_ABI_HEADER_ROOT)
              / (parsed.pipeline == "mh1" ? "mh1_pipeline_abi.h"
                                         : "foundation_pipeline_abi.h")
        : fs::absolute(parsed.abi_header);
    const std::string sequence_version =
        parsed.pipeline == "mh1"
        ? std::string(symmetrix::mh1_pipeline::mh1_pipeline_sequence_version_for(
            model.at("interactions").size()))
        : model.value("num_interactions", 2LL) == 1
        ? std::string("angular-slabs-single-layer-v1")
        : std::string("angular-slabs-v1");
    result["pipeline"] = parsed.pipeline;
    result["target"] = parsed.target;
    result["precision"] = parsed.precision;
    result["sequence_version"] = sequence_version;
    result["model"] = parsed.model.string();
    result["model_sha256"] = model_sha256;
    result["model_file_sha256"] = model_file_sha256;
    result["output_root"] = output_root.string();
    result["cache_root"] = cache_root.string();
    result["stage_jobs"] = parsed.stage_jobs;

    try {
        // One shared native path: the same resolution/prepare entry the
        // LAMMPS pair style runs. Provenance and the ABI-header location come
        // from this build, never from a re-derived local copy.
        symmetrix::stagebundle::NativeStageSetRequest native;
        native.model_path = parsed.model;
        native.pipeline = parsed.pipeline;
        native.target = parsed.target;
        native.precision = parsed.precision;
        native.profile = parsed.profile;
        native.edge_tile = parsed.edge_tile;
        native.stage_jobs = parsed.stage_jobs;
        native.compile_on_miss = true;
        native.allow_uncompiled_fallback = false;
        if (parsed.generation > 0)
            native.generation = parsed.generation;
        native.generator_closure_sha256 = parsed.generator_closure_sha256;
        native.host_target = parsed.host_target;
        native.host_flags = parsed.host_flags;
        native.abi_header_path = abi_header;
        native.cache_root = cache_root;
        if (symmetrix::stageidentity::is_cuda_target(parsed.target)) {
            const long long target_code = std::stoll(parsed.target.substr(3));
            if (parsed.compute_capability.has_value()) {
                native.compute_capability = *parsed.compute_capability;
            } else {
                if (parsed.compute_capability_code.has_value()
                    && *parsed.compute_capability_code != target_code)
                    throw std::invalid_argument(
                        "--compute-capability-code "
                        + std::to_string(*parsed.compute_capability_code)
                        + " disagrees with --target '" + parsed.target + "'");
                const long long code =
                    parsed.compute_capability_code.value_or(target_code);
                native.compute_capability = {
                    {"available", true},
                    {"compute_capability",
                     std::to_string(code / 10) + "." + std::to_string(code % 10)},
                    {"compute_capability_code", code}};
            }
        }
        result["provenance"] = nlohmann::json::object();

        const auto native_set =
            symmetrix::stagebundle::prepare_native_stage_set(native);
        ensure_private_directory(output_root);
        ensure_private_directory(cache_root);
        result["provenance"] = native_set.provenance;
        if (native_set.model_file_sha256 != model_file_sha256
            || native_set.model_sha256 != model_sha256)
            throw std::invalid_argument(
                "the model changed while the stage set was resolved");
        result["layout"] = native_set.resolution.layout;

        const auto& prepared = native_set.prepared;
        result["distinct_keys"] = prepared.distinct_keys;
        result["compiled"] = prepared.compiled;
        result["cache_hits"] = prepared.cache_hits;
        result["row_cache_hits"] = prepared.row_cache_hits;
        result["package_hits"] = prepared.package_hits;
        for (const auto& diagnostic : prepared.diagnostics)
            result["diagnostics"].push_back(diagnostic);
        result["reason"] = prepared.reason;
        result["failed_stage"] = prepared.failed_stage;
        if (prepared.status != "ready") {
            result["status"] =
                prepared.status.empty() ? "failed" : prepared.status;
            nlohmann::json stages = nlohmann::json::array();
            for (const auto& outcome : prepared.outcomes) {
                stages.push_back({
                    {"stage", outcome.stage},
                    {"stage_key", outcome.source_sha256},
                    {"source", outcome.source},
                    {"status", outcome.status},
                    {"failed", outcome.failed},
                    {"reason", outcome.reason}});
            }
            result["stages"] = std::move(stages);
            emit(result);
            return kExitFailed;
        }

        nlohmann::json stages = nlohmann::json::array();
        std::vector<std::string> publication_details;
        for (const auto& outcome : prepared.outcomes) {
            std::string detail;
            if (!publish_package_entry(outcome, output_root, detail)) {
                result["status"] = "failed";
                result["reason"] =
                    "stage '" + outcome.stage + "': " + detail;
                result["failed_stage"] = outcome.stage;
                result["diagnostics"].push_back(result["reason"]);
                emit(result);
                return kExitFailed;
            }
            const fs::path entry_path =
                output_root / outcome.source_sha256;
            nlohmann::json stage = {
                {"stage", outcome.stage},
                {"stage_key", outcome.source_sha256},
                {"source", outcome.source},
                {"status", outcome.status},
                {"publication", detail},
                {"manifest", (entry_path / "manifest.json").string()},
                {"artifact",
                 outcome.record.value("so_sha256", std::string()).empty()
                     ? outcome.record.value("cubin_sha256", std::string())
                     : outcome.record.value("so_sha256", std::string())}};
            if (outcome.record.contains("artifact_size"))
                stage["artifact_size"] =
                    outcome.record.at("artifact_size");
            if (outcome.record.contains("variant"))
                stage["variant"] = outcome.record.at("variant");
            if (outcome.record.contains("stage_fingerprint"))
                stage["stage_fingerprint"] =
                    outcome.record.at("stage_fingerprint");
            stages.push_back(std::move(stage));
        }
        result["stages"] = std::move(stages);
        result["artifact_count"] =
            static_cast<long long>(prepared.outcomes.size());
        result["status"] = "ready";
        emit(result);
        return kExitReady;
    } catch (const std::invalid_argument& error) {
        emit(rejected(error.what(), exit_code));
        return exit_code;
    } catch (const std::exception& error) {
        result["status"] = "failed";
        result["reason"] = error.what();
        result["diagnostics"].push_back(error.what());
        emit(result);
        return kExitFailed;
    }
}
