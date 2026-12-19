#include "jit_stage_bundle.hpp"

#include "foundation_stage_access.hpp"
#include "jit_artifact_prepare.hpp"
#include "jit_codegen_core.hpp"
#include "jit_host_policy.hpp"
#include "jit_mh0_stage_registry.hpp"
#include "jit_stage_cache.hpp"
#include "jit_stage_source_identity.hpp"

#include <algorithm>
#include <condition_variable>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace symmetrix::stagebundle {

// The build that validates an artifact must be the build that names it: these
// constants come from the same configure step as the loader guards in
// mace_kokkos_foundation_pipeline.cpp and the MH1 stage loader.
#ifndef SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256 ""
#endif
#ifndef SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256
#define SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256 "unknown"
#endif
#ifndef SYMMETRIX_STAGE_ABI_HEADER_ROOT
#define SYMMETRIX_STAGE_ABI_HEADER_ROOT ""
#endif

namespace {

std::string require_provenance(
    const char* value, const char* name)
{
    const std::string text(value);
    if (text.empty() || text == "unknown")
        throw std::invalid_argument(
            std::string("this build embeds no ") + name
            + "; staged execution requires source provenance (rebuild with "
              "the install/CMake provenance variables)");
    return text;
}

} // namespace

std::string build_source_content_sha256()
{
    return require_provenance(
        SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256, "source content identity");
}

std::string build_native_source_content_sha256()
{
    return require_provenance(
        SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256,
        "native source content identity");
}

std::string stage_abi_header_path(const std::string& pipeline)
{
    const std::string root = SYMMETRIX_STAGE_ABI_HEADER_ROOT;
    if (root.empty())
        throw std::invalid_argument(
            "this build embeds no stage ABI header root; staged execution "
            "requires the install/CMake header location");
    if (pipeline != "mh0" && pipeline != "mh1")
        throw std::invalid_argument(
            "stage ABI header pipeline must be mh0 or mh1");
    return (std::filesystem::path(root)
            / (pipeline == "mh1" ? "mh1_pipeline_abi.h"
                                 : "foundation_pipeline_abi.h")).string();
}

namespace {

constexpr long long descriptor_limit = 512;

bool digest_text(const std::string& value)
{
    return value.size() == 64
        && std::all_of(value.begin(), value.end(), [](unsigned char c) {
               return std::isxdigit(c) != 0;
           });
}

} // namespace

std::string stage_symbols_text(const StageSymbolRequest& request)
{
    if (!stageidentity::is_supported_target(request.target))
        throw std::invalid_argument(
            "unsupported stage target '" + request.target + "'");
    if (request.artifact_id.empty())
        throw std::invalid_argument("stage requires artifact identity");
    const std::string linkage = stageidentity::is_device_target(request.target)
        ? "extern \"C\" __device__ __constant__ "
        : "extern \"C\" ";
    nlohmann::json descriptor;
    if (request.pipeline == "mh0") {
        descriptor = {
            {"version", 1}, {"abi", request.abi}, {"layout", request.layout},
            {"launch_id", request.launch_id}, {"stage", request.stage},
            {"variant", request.variant}, {"entry_points", request.entry_points},
            {"launch", request.launch}};
        if (request.profile == "v3_segmented_fp32")
            descriptor["profile"] = request.profile;
        if (request.source_row_index)
            descriptor["source_row_index"] = true;
    } else {
        descriptor = {
            {"version", SYMMETRIX_MH1_STAGE_DESCRIPTOR_V1}, {"abi", request.abi}, {"abi_version", request.abi_version},
            {"layout", request.layout}, {"stage", request.stage}, {"kind", request.kind},
            {"layer", request.layer}, {"direction", request.direction},
            {"stage_code", request.stage_code}, {"sequence", request.sequence_version},
            {"variant", request.variant}, {"entry_points", request.entry_points},
            {"target", request.target}};
    }
    const std::string text = codegen::canonical_json(descriptor);
    if (static_cast<long long>(text.size()) >= descriptor_limit)
        throw std::invalid_argument(
            request.pipeline + " stage descriptor is " + std::to_string(text.size())
            + " bytes; limit is " + std::to_string(descriptor_limit));
    const std::string topology_text = codegen::canonical_json(request.topology);
    const std::string prefix = request.pipeline == "mh0"
        ? "symmetrix_foundation_stage_"
        : "symmetrix_mh1_stage_";
    std::string symbols = linkage + "char " + prefix + "descriptor_v1[] = "
        + codegen::c_string(text) + ";\n" + linkage + "char " + prefix
        + "topology_v1[] = " + codegen::c_string(topology_text) + ";\n";
    symbols += linkage + "unsigned int symmetrix_operator_kind_v1 = "
        + std::string(request.pipeline == "mh0"
                          ? "SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1"
                          : "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1")
        + ";\n";
    symbols += linkage + "unsigned int symmetrix_operator_abi_version_v1 = "
        + std::string(request.pipeline == "mh0"
                          ? "SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1"
                          : request.abi_version == 4 ? "SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V2" : "SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1")
        + ";\n";
    symbols += linkage + "unsigned int symmetrix_operator_scalar_kind_v1 = "
        + std::to_string(request.scalar_kind) + ";\n";
    symbols += linkage + "unsigned int symmetrix_operator_scalar_size_v1 = "
        + std::to_string(request.scalar_size) + ";\n";
    if (request.pipeline == "mh1")
        symbols += linkage + "unsigned int symmetrix_operator_stage_code_v1 = "
            + std::to_string(request.stage_code) + "u;\n";
    symbols += linkage + "char symmetrix_operator_artifact_id_v1[] = "
        + codegen::c_string(request.artifact_id) + ";\n";
    symbols += linkage + "char symmetrix_operator_structure_fingerprint_v1[] = "
        + codegen::c_string(request.stage_fingerprint) + ";\n";
    symbols += linkage + "char symmetrix_operator_target_v1[] = "
        + codegen::c_string(request.target) + ";\n";
    if (!request.compile_identity.is_null()) {
        if (!request.compile_identity.is_object())
            throw std::invalid_argument(
                "stage compile identity must be a JSON object");
        symbols += linkage + "char symmetrix_stage_compile_identity_v1[] = "
            + codegen::c_string(
                codegen::canonical_json(request.compile_identity))
            + ";\n";
    }
    return symbols;
}

std::vector<std::string> artifact_stages(const std::string& pipeline, std::size_t layers)
{
    if (pipeline == "mh0")
        return {"r0_forward", "m0_forward", "r1_forward", "m1_forward",
                "readout", "m1_reverse", "r1_reverse", "m0_reverse",
                "r0_reverse"};
    if (pipeline == "mh1") {
        std::vector<std::string> stages;
        for (const auto* slot : mh1_pipeline::mh1_pipeline_artifact_stages(layers))
            stages.push_back(slot->name);
        return stages;
    }
    throw std::invalid_argument("stage set pipeline must be mh0 or mh1");
}

std::vector<std::string> artifact_stages(const std::string& pipeline)
{
    return artifact_stages(pipeline, 2);
}



} // namespace symmetrix::stagebundle

namespace symmetrix::stagebundle {

namespace {

using SchedulerJson = nlohmann::json;

constexpr std::size_t kNoIndex = static_cast<std::size_t>(-1);

std::string scheduler_exception_text(const std::exception& error)
{
    if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
        return std::string("ValueError: ") + error.what();
    if (dynamic_cast<const codegen::JitManifestError*>(&error) != nullptr)
        return std::string("JitManifestError: ") + error.what();
    return std::string("RuntimeError: ") + error.what();
}

void require_option(bool condition, const std::string& message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

std::filesystem::path normalized_root(const std::filesystem::path& path)
{
    std::error_code error;
    const auto canonical = std::filesystem::weakly_canonical(path, error);
    return error ? path.lexically_normal() : canonical;
}

bool path_is_within(
    const std::filesystem::path& path, const std::filesystem::path& root)
{
    if (root.empty())
        return false;
    const auto relative =
        normalized_root(path).lexically_relative(normalized_root(root));
    return !relative.empty() && *relative.begin() != std::filesystem::path("..");
}

// Cache/package roots are a security boundary: compilation writes only to the
// user cache, so a cache root equal to or inside a read-only requested or
// installed package root is refused before any probe or compiler runs.
void require_writable_cache_root(
    const StagePrepareOptions& options, const std::string& target)
{
    const auto cache_root = target.empty()
        ? options.cache_root : options.cache_root / "targets" / target;
    const auto reject = [&cache_root](
                            const std::filesystem::path& root,
                            const char* label) {
        if (!path_is_within(cache_root, root))
            return;
        throw std::invalid_argument(
            "the stage cache root '" + cache_root.string()
            + "' is inside the read-only " + label + " '"
            + root.string() + "'; compilation writes only to a user cache");
    };
    for (const auto& root : options.requested_roots)
        reject(root, "requested root");
    for (const auto& root : options.package_roots)
        reject(root, "package root");
}

// Admit one resolved row before any compiler probe. The row already carries
// the exact generated source and Task 1 identity; the scheduler transports and
// publishes it, never renders or reparses the model.
stageidentity::SourceIdentity admit_resolved_stage(
    const mh0::StageSetResolution& resolution, const mh0::ResolvedStage& stage)
{
    if (stage.source.empty())
        throw std::invalid_argument(
            "native stage resolution carries no generated source; legacy "
            "compiled-request sources are not accepted");
    const stageidentity::SourceIdentity identity =
        stageidentity::source_identity(stage.source);
    if (identity.stage_key != stage.identity.stage_key
        || identity.full_sha256 != stage.identity.full_sha256
        || identity.semantic_size != stage.identity.semantic_size)
        throw std::invalid_argument(
            "native stage source identity does not match its source bytes");
    if (identity.semantic_size == 0)
        throw std::invalid_argument("native stage semantic source is empty");
    if (stage.access.empty() || !digest_text(stage.access_sha256))
        throw std::invalid_argument(
            "native stage access digest is missing or malformed");
    if (codegen::sha256_hex(stage.access) != stage.access_sha256)
        throw std::invalid_argument(
            "native stage access digest does not match its declaration");
    SchedulerJson access_json;
    try {
        access_json = SchedulerJson::parse(stage.access);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "native stage access declaration is not valid JSON");
    }
    (void)symmetrix::foundation_pipeline::parse_stage_access(access_json);
    if (codegen::canonical_json(access_json) != stage.access)
        throw std::invalid_argument(
            "native stage access declaration is not canonical");
    if (!digest_text(stage.stage_fingerprint))
        throw std::invalid_argument(
            "native stage fingerprint is missing or malformed");
    if (!resolution.model_sha256.empty()
        && stage.model_sha256 != resolution.model_sha256)
        throw std::invalid_argument(
            "native stage model hash does not match the resolution");
    if (!resolution.model_file_sha256.empty()
        && stage.model_file_sha256 != resolution.model_file_sha256)
        throw std::invalid_argument(
            "native stage model-file hash does not match the resolution");
    return identity;
}

struct StageMetadata {
    long long layer = 0;
    long long stage_code = 0;
};

StageMetadata resolved_stage_metadata(
    const mh0::StageSetResolution& resolution, const mh0::ResolvedStage& stage)
{
    StageMetadata metadata;
    if (resolution.pipeline != "mh1")
        return metadata;
    const auto* slot = mh1_pipeline::mh1_pipeline_stage_slot(stage.spec.name);
    if (slot == nullptr)
        return metadata;
    metadata.layer = static_cast<long long>(slot->layer);
    metadata.stage_code =
        static_cast<long long>(mh1_pipeline::mh1_stage_slot_code(*slot));
    return metadata;
}

SchedulerJson stage_provenance(
    const mh0::StageSetResolution& resolution, const mh0::ResolvedStage& stage,
    const StagePrepareOptions& options)
{
    SchedulerJson provenance = {
        {"pipeline", resolution.pipeline},
        {"target", resolution.target},
        {"git", options.git_provenance},
        {"generator_closure_sha256", options.generator_closure_sha256},
        {"source_content_sha256", options.source_content_sha256},
        {"native_source_content_sha256", options.native_source_content_sha256},
        {"model", stage.model_digest},
        {"stage", stage.spec.name},
        {"variant", stage.variant},
        {"model_sha256", stage.model_sha256},
        {"model_file_sha256", stage.model_file_sha256},
        {"access", stage.access},
        {"access_sha256", stage.access_sha256}};
    if (!stage.profile.empty())
        provenance["profile"] = stage.profile;
    return provenance;
}

SchedulerJson stage_record_header(
    const mh0::StageSetResolution& resolution, const mh0::ResolvedStage& stage,
    const StagePrepareOptions& options, const std::string& build_status)
{
    const StageMetadata metadata =
        resolved_stage_metadata(resolution, stage);
    SchedulerJson record = {
        {"stage", stage.spec.name},
        {"kind", stage.kind},
        {"layer", metadata.layer},
        {"direction", stage.direction},
        {"stage_code", metadata.stage_code},
        {"variant", stage.variant},
        {"artifact_id", stage.artifact_id},
        {"stage_fingerprint", stage.stage_fingerprint},
        {"generator_closure_sha256", options.generator_closure_sha256},
        {"native_source_content_sha256", options.native_source_content_sha256},
        {"layout", stage.layout},
        {"target", resolution.target},
        {"model_sha256", stage.model_sha256},
        {"model_file_sha256", stage.model_file_sha256},
        {"stage_key", stage.identity.stage_key},
        {"semantic_size", stage.identity.semantic_size},
        {"full_sha256", stage.identity.full_sha256},
        {"topology", stage.topology},
        {"launch", stage.launch},
        {"access", stage.access},
        {"access_sha256", stage.access_sha256},
        {"build_status", build_status}};
    if (!stage.profile.empty())
        record["profile"] = stage.profile;
    return record;
}

// The compile identity policy is immutable after coordinator setup; workers
// read it and never mutate it.
struct CompileContext {
    std::string target;
    artifactprepare::HostIdentity host;
    artifactprepare::NvrtcIdentity nvrtc;
    artifactprepare::HiprtcIdentity hiprtc;
    SchedulerJson host_policy_identity = SchedulerJson();
    std::vector<std::string> diagnostics;
};

CompileContext make_compile_context(
    const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options)
{
    CompileContext context;
    context.target = resolution.target;
    if (resolution.target == "host") {
        std::optional<SchedulerJson> policy_for_host;
        if (options.host_policy.has_value()) {
            const SchedulerJson& policy = *options.host_policy;
            if (!policy.is_object())
                throw std::invalid_argument(
                    "host_policy must be a JSON object");
            if (policy.contains("flags") && policy.contains("identity")) {
                policy_for_host = policy;
                context.host_policy_identity = policy.at("identity");
            } else {
                context.host_policy_identity = policy;
                if (!options.cxx_flags.has_value())
                    throw std::invalid_argument(
                        "host_policy must carry a flags list or explicit "
                        "cxx_flags");
            }
        }
        context.host = artifactprepare::host_prepare_identity(
            options.cxx, options.build_base, options.cpu, options.cxx_flags,
            options.host_target, options.host_flags, options.probe_timeout,
            policy_for_host, options.cxx_command);
        if (context.host_policy_identity.is_null()
            && context.host.build.contains("host_jit_policy")) {
            context.host_policy_identity =
                context.host.build.at("host_jit_policy");
        }
        context.host.flags.insert(
            context.host.flags.end(), options.extra_flags.begin(),
            options.extra_flags.end());
        context.host.options.insert(
            context.host.options.end(), options.extra_flags.begin(),
            options.extra_flags.end());
        context.diagnostics = context.host.diagnostics;
        return context;
    }
    if (stageidentity::is_cuda_target(resolution.target)) {
        const SchedulerJson compute_capability =
            options.compute_capability.has_value()
            ? *options.compute_capability
            : artifactprepare::native_device_environment();
        const std::optional<SchedulerJson> runtime_target =
            options.runtime_target.has_value()
            ? options.runtime_target
            : std::optional<SchedulerJson>(
                  artifactprepare::native_device_environment());
        context.nvrtc = artifactprepare::nvrtc_prepare_identity(
            options.build_base, compute_capability, runtime_target,
            artifactprepare::precision_nvrtc_options(
                options.nvrtc_options, resolution.precision),
            options.nvrtc_information);
        context.diagnostics = context.nvrtc.diagnostics;
        context.diagnostics.push_back(
            "NVRTC compilation is in-process; compile_timeout is not an "
            "interrupt deadline");
        return context;
    }
    if (stageidentity::is_gfx_target(resolution.target)) {
        const std::optional<SchedulerJson> runtime_target =
            options.runtime_target.has_value()
            ? options.runtime_target
            : std::optional<SchedulerJson>(
                  artifactprepare::native_device_environment());
        context.hiprtc = artifactprepare::hiprtc_prepare_identity(
            options.build_base, runtime_target,
            artifactprepare::precision_hiprtc_options(
                options.hiprtc_options, resolution.precision),
            options.hiprtc_information);
        if (context.hiprtc.architecture != resolution.target)
            throw std::invalid_argument(
                "stage target '" + resolution.target
                + "' does not match the loaded HIP architecture '"
                + context.hiprtc.architecture + "'");
        context.diagnostics = context.hiprtc.diagnostics;
        context.diagnostics.push_back(
            "hipRTC compilation is in-process; compile_timeout is not an "
            "interrupt deadline");
        return context;
    }
    throw std::invalid_argument(
        "unsupported stage target '" + resolution.target + "'");
}

struct PreparedArtifact {
    std::string status;
    bool source_free = false;
    std::optional<std::string> cache_key;
    std::optional<std::filesystem::path> entry_path;
    std::optional<std::filesystem::path> artifact_path;
    SchedulerJson manifest;
    std::vector<std::string> diagnostics;
    std::optional<std::string> reason;
};

PreparedArtifact from_prepare_result(artifactprepare::PrepareResult result)
{
    PreparedArtifact prepared;
    prepared.status = std::move(result.status);
    prepared.cache_key = std::move(result.cache_key);
    prepared.entry_path = std::move(result.entry_path);
    prepared.artifact_path = std::move(result.artifact_path);
    prepared.manifest = std::move(result.manifest);
    prepared.diagnostics = std::move(result.diagnostics);
    prepared.reason = std::move(result.reason);
    return prepared;
}

PreparedArtifact from_source_result(stagecache::SourcePrepareResult result)
{
    PreparedArtifact prepared;
    prepared.status = std::move(result.status);
    prepared.cache_key = result.identity.stage_key;
    prepared.source_free = result.source_free;
    prepared.entry_path = std::move(result.entry_path);
    prepared.artifact_path = std::move(result.artifact_path);
    prepared.manifest = std::move(result.manifest);
    prepared.diagnostics = std::move(result.diagnostics);
    prepared.reason = std::move(result.reason);
    return prepared;
}

struct TaskResult {
    bool ok = false;
    artifactprepare::PrepareResult prepared;
    std::string reason;
    std::vector<std::string> diagnostics;
};

TaskResult compile_stage_task(
    const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options, const CompileContext& context,
    const mh0::ResolvedStage& stage, const std::string& source,
    const std::string& artifact_name)
{
    TaskResult result;
    try {
        artifactprepare::PrepareRequest prepare;
        prepare.cache_root = options.cache_root;
        prepare.source = source;
        prepare.key.source = source;
        prepare.key.abi = options.abi;
        prepare.key.artifact_name = artifact_name;
        prepare.stage_source_keyed = true;
        prepare.lock_timeout = options.lock_timeout;
        prepare.stale_lock_age = options.stale_lock_age;
        prepare.expected_generation_version = options.expected_generation_version;
        prepare.provenance = stage_provenance(resolution, stage, options);
        if (context.target == "host") {
            prepare.key.build = context.host.build;
            prepare.key.compiler = context.host.compiler;
            prepare.key.cpu = context.host.cpu;
            prepare.key.cxx_flags = context.host.flags;
            prepare.key.artifact_name = artifact_name;
            prepare.key.artifact_suffix.clear();
            prepare.source_name = "plugin.cpp";
            prepare.compile.kind = "subprocess";
            prepare.compile.command = context.host.command;
            prepare.compile.options = context.host.options;
            prepare.compile.timeout = options.compile_timeout;
            prepare.compiler_command = context.host.command;
            prepare.compiler_options = context.host.options;
            prepare.compiler_label = "CXX";
            if (!context.host_policy_identity.is_null()) {
                prepare.provenance["host_jit_policy"] =
                    context.host_policy_identity;
                const std::string selected =
                    context.host_policy_identity.value("selected", std::string());
                if (!selected.empty()) {
                    const std::string tier =
                        selected == "portable"
                        ? std::string("x86-64-v3")
                        : selected.rfind("target:", 0) == 0
                            ? selected.substr(std::string("target:").size())
                            : selected;
                    prepare.provenance["host_tier"] = tier;
                }
            }
            prepare.provenance["compiler"] = context.host.compiler;
            prepare.provenance["cpu"] = context.host.cpu;
            prepare.provenance["cxx_flags"] = context.host.flags;
        } else {
            const auto& identity = stageidentity::is_cuda_target(context.target)
                ? context.nvrtc : context.hiprtc;
            SchedulerJson build = identity.build;
            build["stage_fingerprint"] = stage.stage_fingerprint;
            prepare.key.build = build;
            prepare.key.compiler = identity.compiler;
            prepare.key.cpu = identity.target;
            prepare.key.cxx_flags = identity.options;
            prepare.key.artifact_name = artifact_name;
            prepare.key.artifact_suffix = identity.artifact_suffix;
            prepare.source_name = identity.source_name;
            prepare.compile.kind = stageidentity::is_cuda_target(context.target)
                ? "nvrtc" : "hiprtc";
            prepare.compile.command = identity.command;
            prepare.compile.options = identity.options;
            prepare.compile.timeout = options.compile_timeout;
            prepare.compiler_command = identity.command;
            prepare.compiler_options = identity.options;
            prepare.compiler_label = identity.compiler_label;
        }
        result.prepared = artifactprepare::prepare_artifact(prepare);
        if (result.prepared.status == "fallback") {
            result.reason = result.prepared.reason.value_or(
                "stage compilation failed");
        } else {
            result.ok = true;
        }
    } catch (const std::exception& error) {
        result.reason = error.what();
        result.diagnostics.push_back(scheduler_exception_text(error));
    } catch (...) {
        result.reason = "stage compilation failed with an unknown exception";
        result.diagnostics.push_back(
            "RuntimeError: unknown non-standard stage compilation exception");
    }
    return result;
}

StageOutcome make_compiled_outcome(
    std::size_t index, const mh0::StageSetResolution& resolution,
    const mh0::ResolvedStage& stage, const StagePrepareOptions& options,
    PreparedArtifact prepared, const std::string& source)
{
    StageOutcome outcome;
    outcome.canonical_index = index;
    outcome.stage = stage.spec.name;
    outcome.source_sha256 = stage.identity.stage_key;
    outcome.source = source;
    outcome.source_free = prepared.source_free;
    outcome.status = prepared.status;
    outcome.record =
        stage_record_header(resolution, stage, options, prepared.status);
    outcome.record["source"] = source;
    outcome.record["source_free"] = prepared.source_free;
    outcome.record["origin"] = source;
    outcome.record["path"] = prepared.artifact_path.has_value()
        ? prepared.artifact_path->string()
        : std::string();
    outcome.record["entry_path"] = prepared.entry_path.has_value()
        ? prepared.entry_path->string()
        : std::string();
    outcome.record["cache_key"] = prepared.cache_key.value_or(std::string());
    outcome.record["provenance"] = stage_provenance(resolution, stage, options);
    if (prepared.entry_path.has_value()) {
        try {
            const auto admitted = mh0::admit_stage_cache_entry(
                stage, prepared.manifest, *prepared.entry_path,
                !prepared.source_free);
            outcome.record["artifact_size"] = admitted.artifact_size;
            outcome.record[resolution.target == "host" ? "so_sha256"
                                                       : "cubin_sha256"] =
                admitted.artifact_sha256;
        } catch (const std::exception& error) {
            outcome.failed = true;
            outcome.status = "fallback";
            outcome.reason = error.what();
            outcome.diagnostics.push_back(scheduler_exception_text(error));
            outcome.record["build_status"] = outcome.status;
            return outcome;
        }
    }
    for (const auto& diagnostic : prepared.diagnostics)
        outcome.diagnostics.push_back(stage.spec.name + ": " + diagnostic);
    return outcome;
}

StageOutcome make_uncompiled_outcome(
    std::size_t index, const mh0::StageSetResolution& resolution,
    const mh0::ResolvedStage& stage, const StagePrepareOptions& options,
    const std::string& status, const std::string& reason,
    std::vector<std::string> diagnostics)
{
    StageOutcome outcome;
    outcome.canonical_index = index;
    outcome.stage = stage.spec.name;
    outcome.source_sha256 = stage.identity.stage_key;
    outcome.source = "none";
    outcome.status = status;
    outcome.failed = status != "pending";
    outcome.reason = reason;
    outcome.diagnostics = std::move(diagnostics);
    outcome.record = stage_record_header(resolution, stage, options, status);
    outcome.record["source"] = "none";
    return outcome;
}

struct DependencyGraph {
    std::vector<std::vector<std::size_t>> prerequisites;
    std::vector<long long> heights;
    std::map<std::string, std::size_t> name_to_row;
};

DependencyGraph build_dependency_graph(
    const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options)
{
    DependencyGraph graph;
    graph.prerequisites.assign(resolution.stages.size(), {});
    graph.heights.assign(resolution.stages.size(), 1);
    for (std::size_t index = 0; index < resolution.stages.size(); ++index) {
        const std::string& name = resolution.stages[index].spec.name;
        if (name.empty())
            throw std::invalid_argument(
                "stage resolution row has no stage name");
        graph.name_to_row.emplace(name, index);
    }
    if (options.dependencies.empty())
        return graph;
    if (graph.name_to_row.size() != resolution.stages.size())
        throw std::invalid_argument(
            "stage dependencies require unique canonical stage names");
    for (const auto& [name, prerequisites] : options.dependencies) {
        const auto node = graph.name_to_row.find(name);
        if (node == graph.name_to_row.end())
            throw std::invalid_argument(
                "stage dependency names unknown stage '" + name + "'");
        std::set<std::size_t> seen;
        for (const auto& prerequisite : prerequisites) {
            const auto dependency = graph.name_to_row.find(prerequisite);
            if (dependency == graph.name_to_row.end())
                throw std::invalid_argument(
                    "stage dependency names unknown stage '" + prerequisite
                    + "'");
            if (dependency->second >= node->second)
                throw std::invalid_argument(
                    "stage dependency '" + prerequisite
                    + "' is not a proper predecessor of '" + name + "'");
            if (!seen.insert(dependency->second).second)
                throw std::invalid_argument(
                    "stage dependency '" + prerequisite + "' is listed twice "
                    "for '" + name + "'");
            graph.prerequisites[node->second].push_back(dependency->second);
        }
    }
    // Longest path to a sink. Every edge points to a strictly earlier index,
    // so the reverse walk sees each successor before its prerequisites.
    for (std::size_t index = resolution.stages.size(); index-- > 0;) {
        for (const std::size_t prerequisite : graph.prerequisites[index])
            graph.heights[prerequisite] = std::max(
                graph.heights[prerequisite], graph.heights[index] + 1);
    }
    return graph;
}

enum class RowPlan { Miss, Hit, Pending, Failed, Cancelled };

struct SchedulerRow {
    const mh0::ResolvedStage* stage = nullptr;
    RowPlan plan = RowPlan::Miss;
    std::size_t group = kNoIndex;
    std::size_t task = kNoIndex;
    stagecache::SourcePrepareResult cached;
    std::string source;
    std::string reason;
    std::vector<std::string> diagnostics;
};

struct SchedulerGroup {
    std::string key;
    std::string source;
    std::vector<std::size_t> rows;
    bool hit = false;
    std::string hit_source;
    stagecache::SourcePrepareResult cached;
    std::size_t task = kNoIndex;
};

struct SchedulerTask {
    std::vector<std::size_t> rows;
    std::vector<std::size_t> prerequisites;
    std::string source;
    std::string artifact_name;
    std::string stage_name;
    std::size_t stage_index = 0;
    std::size_t first_row = 0;
    long long height = 1;
};

struct SchedulerShared {
    std::mutex mutex;
    std::condition_variable condition;
    const std::vector<SchedulerTask>* tasks = nullptr;
    // 0 pending, 1 running, 2 done, 3 failed, 4 cancelled.
    std::vector<int> states;
    std::vector<TaskResult> results;
    std::size_t remaining = 0;
    long long active = 0;
    long long peak = 0;
    long long started = 0;
};

std::string task_stage_name(
    const SchedulerShared& shared, std::size_t task)
{
    return shared.tasks->at(task).stage_name;
}

bool cancel_blocked_locked(SchedulerShared& shared)
{
    bool changed = false;
    for (std::size_t index = 0; index < shared.states.size(); ++index) {
        if (shared.states[index] != 0)
            continue;
        for (const std::size_t prerequisite :
             shared.tasks->at(index).prerequisites) {
            const int state = shared.states[prerequisite];
            if (state != 3 && state != 4)
                continue;
            shared.states[index] = 4;
            shared.results[index].ok = false;
            shared.results[index].reason =
                "cancelled after prerequisite stage '" +
                task_stage_name(shared, prerequisite) + "' failed";
            --shared.remaining;
            changed = true;
            break;
        }
    }
    return changed;
}

std::size_t ready_task_locked(const SchedulerShared& shared)
{
    std::size_t best = kNoIndex;
    for (std::size_t index = 0; index < shared.states.size(); ++index) {
        if (shared.states[index] != 0)
            continue;
        bool ready = true;
        for (const std::size_t prerequisite :
             shared.tasks->at(index).prerequisites) {
            if (shared.states[prerequisite] != 2) {
                ready = false;
                break;
            }
        }
        if (!ready)
            continue;
        if (best == kNoIndex)
            best = index;
        else {
            const SchedulerTask& candidate = shared.tasks->at(index);
            const SchedulerTask& current = shared.tasks->at(best);
            if (candidate.height > current.height
                || (candidate.height == current.height
                    && candidate.first_row < current.first_row))
                best = index;
        }
    }
    return best;
}

void cancel_pending_locked(SchedulerShared& shared, const std::string& reason)
{
    for (std::size_t index = 0; index < shared.states.size(); ++index) {
        if (shared.states[index] != 0)
            continue;
        shared.states[index] = 4;
        shared.results[index].ok = false;
        shared.results[index].reason = reason;
        --shared.remaining;
    }
}

void worker_loop(
    SchedulerShared& shared, const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options, const CompileContext& context)
{
    for (;;) {
        std::size_t task_index = kNoIndex;
        {
            std::unique_lock<std::mutex> lock(shared.mutex);
            for (;;) {
                while (cancel_blocked_locked(shared)) {
                }
                if (shared.remaining == 0)
                    return;
                task_index = ready_task_locked(shared);
                if (task_index != kNoIndex) {
                    shared.states[task_index] = 1;
                    ++shared.active;
                    ++shared.started;
                    shared.peak = std::max(shared.peak, shared.active);
                    break;
                }
                if (shared.active == 0) {
                    // A validated DAG always makes progress; keep the
                    // scheduler terminal if one is ever blocked.
                    cancel_pending_locked(
                        shared,
                        "stage scheduler stopped before this stage became "
                        "ready");
                    return;
                }
                shared.condition.wait(lock);
            }
        }
        const SchedulerTask& task = shared.tasks->at(task_index);
        TaskResult result;
        try {
            result = compile_stage_task(
                resolution, options, context,
                resolution.stages[task.stage_index], task.source,
                task.artifact_name);
        } catch (...) {
            result.ok = false;
            result.reason =
                "stage compilation failed with an unknown exception";
            result.diagnostics.push_back(
                "RuntimeError: unknown non-standard stage compilation "
                "exception");
        }
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.results[task_index] = std::move(result);
            shared.states[task_index] =
                shared.results[task_index].ok ? 2 : 3;
            --shared.active;
            --shared.remaining;
        }
        shared.condition.notify_all();
    }
}

SchedulerJson prepare_result_report(const StageSetPrepareResult& result)
{
    return SchedulerJson{
        {"stage_jobs", result.stage_jobs},
        {"stages", result.stages},
        {"distinct_keys", result.distinct_keys},
        {"cache_hits", result.cache_hits},
        {"row_cache_hits", result.row_cache_hits},
        {"requested_hits", result.requested_hits},
        {"row_requested_hits", result.row_requested_hits},
        {"package_hits", result.package_hits},
        {"row_package_hits", result.row_package_hits},
        {"missing_keys", result.missing_keys},
        {"workers", result.workers},
        {"peak_active", result.peak_active},
        {"compiled", result.compiled},
        {"pending", result.pending},
        {"failed", result.failed}};
}

std::string text_field(const SchedulerJson& value, const char* key)
{
    const auto found = value.find(key);
    if (found == value.end() || found->is_null())
        return std::string();
    if (!found->is_string())
        throw std::invalid_argument(
            std::string("stage scheduler field '") + key
            + "' must be a string");
    return found->get<std::string>();
}

std::vector<std::string> string_array_field(
    const SchedulerJson& value, const char* key)
{
    std::vector<std::string> result;
    const auto found = value.find(key);
    if (found == value.end() || found->is_null())
        return result;
    if (!found->is_array())
        throw std::invalid_argument(
            std::string("stage scheduler field '") + key
            + "' must be an array of strings");
    for (const auto& item : *found) {
        if (!item.is_string())
            throw std::invalid_argument(
                std::string("stage scheduler field '") + key
                + "' must contain strings");
        result.push_back(item.get<std::string>());
    }
    return result;
}

} // namespace

mh0::StageSetResolution stage_set_resolution_from_json(
    const SchedulerJson& value)
{
    if (!value.is_object())
        throw std::invalid_argument(
            "stage set resolution must be a JSON object");
    mh0::StageSetResolution resolution;
    resolution.pipeline = text_field(value, "pipeline");
    resolution.layout = text_field(value, "layout");
    resolution.target = text_field(value, "target");
    resolution.precision = text_field(value, "precision");
    resolution.profile = text_field(value, "profile");
    resolution.sequence_version = text_field(value, "sequence_version");
    resolution.model_sha256 = text_field(value, "model_sha256");
    resolution.model_file_sha256 = text_field(value, "model_file_sha256");
    const auto stages = value.find("stages");
    if (stages == value.end() || !stages->is_array())
        throw std::invalid_argument(
            "stage set resolution must carry a stages array");
    for (const auto& row : *stages) {
        if (!row.is_object())
            throw std::invalid_argument(
                "stage set resolution rows must be objects");
        mh0::ResolvedStage stage;
        stage.spec.name = text_field(row, "stage");
        stage.spec.launch_id = row.value("launch_id", 0LL);
        stage.spec.layout = text_field(row, "layout");
        stage.variant = text_field(row, "variant");
        stage.kind = row.value("kind", std::string("foundation"));
        stage.direction = row.value("direction", std::string("forward"));
        stage.layout = stage.spec.layout;
        stage.artifact_id = text_field(row, "artifact_id");
        stage.launch_id = stage.spec.launch_id;
        stage.edge_tile = row.value("edge_tile", 64LL);
        stage.profile = text_field(row, "profile");
        stage.entry_points = string_array_field(row, "entry_points");
        stage.topology = row.value("topology", SchedulerJson::object());
        stage.launch = row.value("launch", SchedulerJson::object());
        stage.model_identity =
            row.value("model_identity", SchedulerJson::object());
        stage.model_digest = text_field(row, "model_digest");
        stage.stage_fingerprint = text_field(row, "stage_fingerprint");
        stage.model_sha256 = text_field(row, "model_sha256");
        stage.model_file_sha256 = text_field(row, "model_file_sha256");
        stage.artifact_name = text_field(row, "artifact_name");
        stage.access = text_field(row, "access");
        stage.access_sha256 = text_field(row, "access_sha256");
        stage.registry_identity =
            row.value("registry_identity", SchedulerJson::object());
        stage.registry_digest = text_field(row, "registry_digest");
        stage.render_payload_digest =
            text_field(row, "render_payload_digest");
        stage.source = text_field(row, "source");
        stage.render_body = text_field(row, "render_body");
        stage.spec.abi = text_field(row, "abi");
        stage.identity.stage_key = text_field(row, "stage_key");
        stage.identity.semantic_size =
            row.value("semantic_size", std::uint64_t{0});
        stage.identity.full_sha256 = text_field(row, "full_sha256");
        stage.spec.access = stage.access;
        stage.spec.access_sha256 = stage.access_sha256;
        stage.spec.entry_points = stage.entry_points;
        stage.spec.topology = stage.topology;
        stage.spec.launch = stage.launch;
        resolution.stages.push_back(std::move(stage));
    }
    resolution.packet_extents =
        value.value("packet_extents", SchedulerJson::object());
    resolution.parse_count = value.value("parse_count", 1LL);
    resolution.render_count = value.value("render_count", 0LL);
    resolution.body_reuse_count =
        value.value("body_reuse_count", 0LL);
    return resolution;
}

StagePrepareOptions stage_prepare_options_from_json(const SchedulerJson& value)
{
    if (!value.is_object())
        throw std::invalid_argument(
            "stage prepare options must be a JSON object");
    StagePrepareOptions options;
    options.cache_root = text_field(value, "cache_root");
    if (value.contains("precision") && !value.at("precision").is_null())
        options.precision = text_field(value, "precision");
    options.generation = value.value("generation", 20LL);
    options.sequence_version = text_field(value, "sequence_version");
    options.abi = value.value("abi", SchedulerJson::object());
    options.build_base = value.value("build_base", SchedulerJson::object());
    options.source_content_sha256 = text_field(value, "source_content_sha256");
    options.native_source_content_sha256 =
        text_field(value, "native_source_content_sha256");
    options.generator_closure_sha256 =
        text_field(value, "generator_closure_sha256");
    options.git_provenance =
        value.value("git_provenance", SchedulerJson::object());
    const std::string cxx = text_field(value, "cxx");
    if (!cxx.empty())
        options.cxx = cxx;
    const auto cxx_command = string_array_field(value, "cxx_command");
    if (!cxx_command.empty())
        options.cxx_command = cxx_command;
    const auto cxx_flags = string_array_field(value, "cxx_flags");
    if (!cxx_flags.empty() || value.contains("cxx_flags"))
        options.cxx_flags = cxx_flags;
    const std::string host_target = text_field(value, "host_target");
    if (!host_target.empty())
        options.host_target = host_target;
    const std::string host_flags = text_field(value, "host_flags");
    if (!host_flags.empty())
        options.host_flags = host_flags;
    if (value.contains("host_policy") && !value.at("host_policy").is_null())
        options.host_policy = value.at("host_policy");
    if (value.contains("extra_flags"))
        options.extra_flags = string_array_field(value, "extra_flags");
    if (value.contains("compute_capability")
        && !value.at("compute_capability").is_null())
        options.compute_capability = value.at("compute_capability");
    if (value.contains("runtime_target") && !value.at("runtime_target").is_null())
        options.runtime_target = value.at("runtime_target");
    options.nvrtc_options = string_array_field(value, "nvrtc_options");
    if (value.contains("nvrtc_information")
        && !value.at("nvrtc_information").is_null())
        options.nvrtc_information = value.at("nvrtc_information");
    options.hiprtc_options = string_array_field(value, "hiprtc_options");
    if (value.contains("hiprtc_information")
        && !value.at("hiprtc_information").is_null())
        options.hiprtc_information = value.at("hiprtc_information");
    const auto path_roots = [&value](const char* key) {
        std::vector<std::filesystem::path> roots;
        const auto found = value.find(key);
        if (found == value.end() || found->is_null())
            return roots;
        if (!found->is_array())
            throw std::invalid_argument(
                std::string("stage scheduler field '") + key
                + "' must be an array of paths");
        for (const auto& item : *found) {
            if (!item.is_string())
                throw std::invalid_argument(
                    std::string("stage scheduler field '") + key
                    + "' must contain paths");
            roots.emplace_back(item.get<std::string>());
        }
        return roots;
    };
    options.requested_roots = path_roots("requested_roots");
    options.package_roots = path_roots("package_roots");
    long long stage_jobs = 4;
    if (value.contains("stage_jobs") && !value.at("stage_jobs").is_null())
        stage_jobs = value.at("stage_jobs").get<long long>();
    if (stage_jobs < std::numeric_limits<int>::min()
        || stage_jobs > std::numeric_limits<int>::max())
        throw std::invalid_argument("stage_jobs is outside the 32-bit range");
    options.stage_jobs = static_cast<int>(stage_jobs);
    if (value.contains("compile_on_miss") && value.at("compile_on_miss").is_boolean())
        options.compile_on_miss = value.at("compile_on_miss").get<bool>();
    if (value.contains("allow_uncompiled_fallback")
        && value.at("allow_uncompiled_fallback").is_boolean())
        options.allow_uncompiled_fallback =
            value.at("allow_uncompiled_fallback").get<bool>();
    if (value.contains("dependencies") && !value.at("dependencies").is_null()) {
        if (!value.at("dependencies").is_object())
            throw std::invalid_argument(
                "stage dependencies must be a JSON object");
        for (const auto& item : value.at("dependencies").items()) {
            if (!item.value().is_array())
                throw std::invalid_argument(
                    "stage dependencies must map stages to arrays");
            std::vector<std::string> prerequisites;
            for (const auto& prerequisite : item.value()) {
                if (!prerequisite.is_string())
                    throw std::invalid_argument(
                        "stage dependencies must name stages");
                prerequisites.push_back(prerequisite.get<std::string>());
            }
            options.dependencies[item.key()] = std::move(prerequisites);
        }
    }
    if (value.contains("expected_generation_version")
        && !value.at("expected_generation_version").is_null())
        options.expected_generation_version =
            value.at("expected_generation_version").get<long long>();
    options.compile_timeout =
        value.value("compile_timeout", options.compile_timeout);
    options.lock_timeout = value.value("lock_timeout", options.lock_timeout);
    options.stale_lock_age =
        value.value("stale_lock_age", options.stale_lock_age);
    options.probe_timeout =
        value.value("probe_timeout", options.probe_timeout);
    return options;
}

StageSetPrepareResult prepare_stage_set(
    const mh0::StageSetResolution& resolution,
    const StagePrepareOptions& options)
{
    StageSetPrepareResult result;
    result.pipeline = resolution.pipeline;
    result.layout = resolution.layout;
    result.target = resolution.target;
    result.precision = resolution.precision;
    result.sequence_version = resolution.sequence_version;
    result.stage_jobs = options.stage_jobs;
    result.stages = static_cast<long long>(resolution.stages.size());

    std::vector<std::string> coordinator_diagnostics;
    const auto fail_options = [&result, &coordinator_diagnostics](
                                  const std::string& reason) {
        result.status = "failed";
        result.reason = reason;
        coordinator_diagnostics.push_back(reason);
        result.diagnostics = coordinator_diagnostics;
        result.report = prepare_result_report(result);
        return result;
    };

    try {
        require_option(
            resolution.pipeline == "mh0" || resolution.pipeline == "mh1",
            "stage set pipeline must be mh0 or mh1");
        require_option(!resolution.stages.empty(),
                       "stage set resolution has no stages");
        require_option(stageidentity::is_supported_target(resolution.target),
                       "unsupported stage target '" + resolution.target + "'");
        require_option(!options.cache_root.empty(),
                       "stage prepare requires a cache root");
        require_option(options.stage_jobs >= 0,
                       "stage_jobs must be nonnegative");
        require_option(options.compile_timeout > 0,
                       "compile_timeout must be positive");
        require_option(options.lock_timeout >= 0,
                       "lock_timeout must be nonnegative");
        require_option(options.stale_lock_age > 0,
                       "stale_lock_age must be positive");
        require_writable_cache_root(options, resolution.target);

        const auto order = artifact_stages(resolution.pipeline,
            resolution.pipeline == "mh1" ? resolution.packet_extents.value("layers", 2) : 2);
        const std::set<std::string> artifact_membership(
            order.begin(), order.end());
        const DependencyGraph graph =
            build_dependency_graph(resolution, options);

        const std::size_t count = resolution.stages.size();
        std::vector<SchedulerRow> rows(count);
        std::vector<SchedulerGroup> groups;
        std::map<std::string, std::size_t> group_by_key;
        for (std::size_t index = 0; index < count; ++index) {
            rows[index].stage = &resolution.stages[index];
            const mh0::ResolvedStage& stage = *rows[index].stage;
            if (!artifact_membership.contains(stage.spec.name)) {
                rows[index].plan = options.allow_uncompiled_fallback
                    ? RowPlan::Pending
                    : RowPlan::Failed;
                rows[index].reason =
                    "stage '" + stage.spec.name
                    + "' is not an artifact stage for pipeline "
                    + resolution.pipeline;
                continue;
            }
            try {
                (void)admit_resolved_stage(resolution, stage);
            } catch (const std::exception& error) {
                rows[index].plan = RowPlan::Failed;
                rows[index].reason = error.what();
                rows[index].diagnostics.push_back(
                    stage.spec.name + ": " + scheduler_exception_text(error));
                continue;
            }
            const auto found = group_by_key.find(stage.identity.stage_key);
            if (found == group_by_key.end()) {
                SchedulerGroup group;
                group.key = stage.identity.stage_key;
                group.source = stage.source;
                group.rows.push_back(index);
                group_by_key.emplace(group.key, groups.size());
                rows[index].group = groups.size();
                groups.push_back(std::move(group));
            } else {
                groups[found->second].rows.push_back(index);
                rows[index].group = found->second;
            }
        }

        // Coordinator cache probes happen before any worker slot exists and
        // follow the source-keyed lookup order: explicitly requested entries,
        // installed package entries, then the user cache. Compilation (and
        // therefore every compiler probe) happens only after all of them miss.
        for (SchedulerGroup& group : groups) {
            try {
                std::optional<stagecache::SourcePrepareResult> cached;
                std::string source;
                for (const auto& root : options.requested_roots) {
                    cached = stagecache::installed_cache_probe(
                        root, group.key, true, resolution.target);
                    if (cached.has_value()) {
                        source = "requested";
                        break;
                    }
                }
                if (!cached.has_value()) {
                    for (const auto& root : options.package_roots) {
                        cached = stagecache::installed_cache_probe(
                            root, group.key, false, resolution.target);
                        if (cached.has_value()) {
                            source = "package";
                            break;
                        }
                    }
                }
                if (!cached.has_value()) {
                    cached = stagecache::source_cache_probe(
                        options.cache_root, group.source, options.lock_timeout,
                        options.stale_lock_age,
                        options.expected_generation_version, resolution.target);
                    if (cached.has_value())
                        source = "user-cache";
                }
                if (cached.has_value()) {
                    group.hit = true;
                    group.hit_source = source;
                    group.cached = *cached;
                    if (source == "requested") {
                        ++result.requested_hits;
                    } else if (source == "package") {
                        ++result.package_hits;
                    } else {
                        ++result.cache_hits;
                    }
                    for (const std::size_t index : group.rows) {
                        rows[index].plan = RowPlan::Hit;
                        rows[index].cached = *cached;
                        rows[index].source = source;
                        if (source == "requested") {
                            ++result.row_requested_hits;
                        } else if (source == "package") {
                            ++result.row_package_hits;
                        } else {
                            ++result.row_cache_hits;
                        }
                    }
                } else {
                    ++result.missing_keys;
                }
            } catch (const std::exception& error) {
                for (const std::size_t index : group.rows) {
                    rows[index].plan = RowPlan::Failed;
                    rows[index].reason = error.what();
                    rows[index].diagnostics.push_back(
                        resolution.stages[index].spec.name + ": "
                        + scheduler_exception_text(error));
                }
            }
        }
        result.distinct_keys = static_cast<long long>(groups.size());

        const bool compilation_enabled =
            options.compile_on_miss && options.stage_jobs > 0;
        for (SchedulerGroup& group : groups) {
            if (group.hit)
                continue;
            for (const std::size_t index : group.rows) {
                if (rows[index].plan != RowPlan::Miss)
                    continue;
                if (compilation_enabled)
                    continue;
                rows[index].plan =
                    options.allow_uncompiled_fallback ? RowPlan::Pending
                                                      : RowPlan::Failed;
                rows[index].reason = options.compile_on_miss
                    ? "stage was not compiled: stage_jobs=0"
                    : "stage was not compiled: compile_on_miss=false";
            }
        }

        if (!options.dependencies.empty()) {
            bool changed = true;
            std::size_t rounds = 0;
            while (changed && rounds++ <= count) {
                changed = false;
                for (std::size_t index = 0; index < count; ++index) {
                    if (rows[index].plan != RowPlan::Miss)
                        continue;
                    const auto configured = options.dependencies.find(
                        resolution.stages[index].spec.name);
                    if (configured == options.dependencies.end())
                        continue;
                    for (const auto& prerequisite : configured->second) {
                        const std::size_t dependency =
                            graph.name_to_row.at(prerequisite);
                        if (rows[dependency].plan == RowPlan::Failed
                            || rows[dependency].plan == RowPlan::Cancelled) {
                            rows[index].plan = RowPlan::Cancelled;
                            rows[index].reason =
                                "cancelled after prerequisite stage '"
                                + prerequisite + "' failed";
                            changed = true;
                            break;
                        }
                        if (rows[dependency].plan == RowPlan::Pending) {
                            rows[index].plan = RowPlan::Pending;
                            rows[index].reason =
                                "stage was not compiled because prerequisite "
                                "stage '" + prerequisite + "' is pending";
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        std::vector<SchedulerTask> tasks;
        for (SchedulerGroup& group : groups) {
            std::vector<std::size_t> missing_rows;
            for (const std::size_t index : group.rows) {
                if (rows[index].plan == RowPlan::Miss)
                    missing_rows.push_back(index);
            }
            if (missing_rows.empty())
                continue;
            SchedulerTask task;
            task.rows = missing_rows;
            task.stage_index = missing_rows.front();
            task.first_row = missing_rows.front();
            task.source = group.source;
            task.artifact_name =
                resolution.stages[missing_rows.front()].artifact_name;
            task.stage_name = resolution.stages[missing_rows.front()].spec.name;
            task.height = 1;
            for (const std::size_t index : missing_rows)
                task.height = std::max(task.height, graph.heights[index]);
            group.task = tasks.size();
            for (const std::size_t index : missing_rows)
                rows[index].task = tasks.size();
            tasks.push_back(std::move(task));
        }

        for (SchedulerTask& task : tasks) {
            std::set<std::size_t> prerequisites;
            for (const std::size_t index : task.rows) {
                const auto configured = options.dependencies.find(
                    resolution.stages[index].spec.name);
                if (configured == options.dependencies.end())
                    continue;
                for (const auto& prerequisite : configured->second) {
                    const std::size_t dependency =
                        graph.name_to_row.at(prerequisite);
                    if (rows[dependency].plan != RowPlan::Miss)
                        continue;
                    if (rows[dependency].task != kNoIndex)
                        prerequisites.insert(rows[dependency].task);
                }
            }
            task.prerequisites.assign(
                prerequisites.begin(), prerequisites.end());
        }

        CompileContext context;
        bool context_ready = true;
        std::string context_reason;
        if (!tasks.empty()) {
            try {
                context = make_compile_context(resolution, options);
                coordinator_diagnostics.insert(
                    coordinator_diagnostics.end(),
                    context.diagnostics.begin(),
                    context.diagnostics.end());
            } catch (const std::exception& error) {
                context_ready = false;
                context_reason = error.what();
                coordinator_diagnostics.push_back(
                    scheduler_exception_text(error));
            }
        }

        std::vector<TaskResult> task_results(tasks.size());
        long long peak_active = 0;
        long long worker_count = 0;
        if (!tasks.empty()) {
            if (context_ready) {
                SchedulerShared shared;
                shared.tasks = &tasks;
                shared.states.assign(tasks.size(), 0);
                shared.results.assign(tasks.size(), TaskResult());
                shared.remaining = tasks.size();
                worker_count = std::min<long long>(
                    static_cast<long long>(options.stage_jobs),
                    static_cast<long long>(tasks.size()));
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(worker_count));
                bool all_workers_started = true;
                try {
                    for (long long worker = 0; worker < worker_count; ++worker) {
                        workers.emplace_back([&shared, &resolution, &options,
                                              &context] {
                            worker_loop(shared, resolution, options, context);
                        });
                    }
                } catch (const std::exception& error) {
                    all_workers_started = false;
                    {
                        std::lock_guard<std::mutex> lock(shared.mutex);
                        cancel_pending_locked(
                            shared,
                            std::string(
                                "stage scheduler could not start all workers: ")
                                + error.what());
                    }
                    shared.condition.notify_all();
                }
                for (auto& worker : workers)
                    worker.join();
                task_results = std::move(shared.results);
                peak_active = shared.peak;
                result.compiled = shared.started;
                if (!all_workers_started)
                    result.reason = "stage scheduler could not start all workers";
            } else {
                for (TaskResult& task_result : task_results) {
                    task_result.ok = false;
                    task_result.reason = context_reason;
                }
            }
        }

        std::vector<StageOutcome> outcomes;
        outcomes.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const mh0::ResolvedStage& stage = resolution.stages[index];
            switch (rows[index].plan) {
                case RowPlan::Hit:
                    outcomes.push_back(make_compiled_outcome(
                        index, resolution, stage, options,
                        from_source_result(rows[index].cached),
                        rows[index].source));
                    break;
                case RowPlan::Miss: {
                    const std::size_t task = rows[index].task;
                    if (task == kNoIndex) {
                        outcomes.push_back(make_uncompiled_outcome(
                            index, resolution, stage, options, "fallback",
                            "stage was not scheduled for compilation",
                            rows[index].diagnostics));
                    } else if (task_results[task].ok) {
                        outcomes.push_back(make_compiled_outcome(
                            index, resolution, stage, options,
                            from_prepare_result(task_results[task].prepared),
                            "compiled"));
                    } else {
                        std::vector<std::string> diagnostics;
                        for (const auto& diagnostic :
                             task_results[task].diagnostics)
                            diagnostics.push_back(
                                stage.spec.name + ": " + diagnostic);
                        for (const auto& diagnostic :
                             task_results[task].prepared.diagnostics)
                            diagnostics.push_back(
                                stage.spec.name + ": " + diagnostic);
                        const std::string reason =
                            task_results[task].reason.empty()
                            ? std::string("stage compilation failed")
                            : task_results[task].reason;
                        outcomes.push_back(make_uncompiled_outcome(
                            index, resolution, stage, options, "fallback",
                            reason, std::move(diagnostics)));
                    }
                    break;
                }
                case RowPlan::Pending:
                    outcomes.push_back(make_uncompiled_outcome(
                        index, resolution, stage, options, "pending",
                        rows[index].reason, rows[index].diagnostics));
                    break;
                case RowPlan::Failed:
                case RowPlan::Cancelled:
                    outcomes.push_back(make_uncompiled_outcome(
                        index, resolution, stage, options, "fallback",
                        rows[index].reason, rows[index].diagnostics));
                    break;
            }
        }

        // A failed compile can also surface through the post-publish
        // admission; count and index the outcomes, not the plans.
        for (const StageOutcome& outcome : outcomes) {
            if (outcome.failed) {
                ++result.failed;
                if (!result.failed_index.has_value()
                    || *result.failed_index > outcome.canonical_index) {
                    result.failed_index = outcome.canonical_index;
                    result.failed_stage = outcome.stage;
                    result.reason =
                        "stage '" + outcome.stage + "': " + outcome.reason;
                }
            } else if (outcome.status == "pending") {
                ++result.pending;
            }
        }
        result.outcomes = std::move(outcomes);
        result.workers = worker_count;
        result.peak_active = peak_active;
        result.status = result.failed > 0
            ? "failed"
            : result.pending > 0 ? "pending" : "ready";
        result.diagnostics = std::move(coordinator_diagnostics);
        result.diagnostics.push_back(
            "stage scheduler: stage_jobs=" + std::to_string(options.stage_jobs)
            + " stages=" + std::to_string(result.stages)
            + " distinct_keys=" + std::to_string(result.distinct_keys)
            + " cache_hits=" + std::to_string(result.cache_hits)
            + " row_hits=" + std::to_string(result.row_cache_hits)
            + " requested_hits=" + std::to_string(result.requested_hits)
            + " package_hits=" + std::to_string(result.package_hits)
            + " missing=" + std::to_string(result.missing_keys)
            + " workers=" + std::to_string(result.workers)
            + " peak_active=" + std::to_string(result.peak_active)
            + " compiled=" + std::to_string(result.compiled)
            + " pending=" + std::to_string(result.pending)
            + " failed=" + std::to_string(result.failed));
        for (const StageOutcome& outcome : result.outcomes) {
            for (const auto& diagnostic : outcome.diagnostics)
                result.diagnostics.push_back(diagnostic);
        }
        result.report = prepare_result_report(result);
        return result;
    } catch (const std::exception& error) {
        return fail_options(error.what());
    }
}

SchedulerJson stage_prepare_result_json(const StageSetPrepareResult& result)
{
    SchedulerJson outcomes = SchedulerJson::array();
    for (const StageOutcome& outcome : result.outcomes) {
        outcomes.push_back(
            {{"canonical_index", outcome.canonical_index},
             {"stage", outcome.stage},
             {"source_sha256", outcome.source_sha256},
             {"source", outcome.source},
             {"source_free", outcome.source_free},
             {"status", outcome.status},
             {"record", outcome.record},
             {"diagnostics", outcome.diagnostics},
             {"failed", outcome.failed},
             {"reason", outcome.reason}});
    }
    return SchedulerJson{
        {"status", result.status},
        {"pipeline", result.pipeline},
        {"layout", result.layout},
        {"target", result.target},
        {"precision", result.precision},
        {"sequence_version", result.sequence_version},
        {"reason", result.reason},
        {"failed_index", result.failed_index.has_value()
             ? SchedulerJson(static_cast<unsigned long long>(*result.failed_index))
             : SchedulerJson()},
        {"failed_stage", result.failed_stage},
        {"stage_jobs", result.stage_jobs},
        {"stages", result.stages},
        {"distinct_keys", result.distinct_keys},
        {"cache_hits", result.cache_hits},
        {"row_cache_hits", result.row_cache_hits},
        {"requested_hits", result.requested_hits},
        {"row_requested_hits", result.row_requested_hits},
        {"package_hits", result.package_hits},
        {"row_package_hits", result.row_package_hits},
        {"missing_keys", result.missing_keys},
        {"workers", result.workers},
        {"peak_active", result.peak_active},
        {"compiled", result.compiled},
        {"pending", result.pending},
        {"failed", result.failed},
        {"diagnostics", result.diagnostics},
        {"report", result.report},
        {"outcomes", std::move(outcomes)}};
}

} // namespace symmetrix::stagebundle
