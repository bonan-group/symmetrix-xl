#include "jit_stage_set_native.hpp"

#include "jit_artifact_prepare.hpp"
#include "jit_codegen_core.hpp"
#include "jit_host_policy.hpp"
#include "jit_mh1_stage_projector.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_packet.hpp"

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

namespace symmetrix::stagebundle {

namespace {

namespace fs = std::filesystem;

std::string read_model_file(const fs::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::invalid_argument(
            "model path is not a readable regular file: " + path.string());
    return std::string(
        (std::istreambuf_iterator<char>(stream)),
        std::istreambuf_iterator<char>());
}

nlohmann::json build_abi(const std::string& pipeline)
{
    if (pipeline == "mh1")
        return nlohmann::json{
            {"tag", "symmetrix.mh1-pipeline/3"}, {"version", 2}};
    return nlohmann::json{
        {"tag", "symmetrix.foundation-pipeline/8"}, {"version", 8}};
}

nlohmann::json build_base(
    const std::string& pipeline, const std::string& precision,
    const std::string& sequence_version, const std::string& profile)
{
    nlohmann::json value;
    if (pipeline == "mh1") {
        value = {
            {"schema", "symmetrix.mh1-stage-build/1"},
            {"version", 1},
            {"generator", "symmetrix.mh1-stage"},
            {"pipeline", "symmetrix.mh1-pipeline/3"},
            {"sequence", sequence_version},
            {"layout", "angular-slabs-v1"},
            {"precision", precision}};
    } else {
        value = {
            {"schema", "symmetrix.foundation-stage-build/1"},
            {"version", 1},
            {"generator", "symmetrix.foundation-stage"},
            {"layout", sequence_version},
            {"precision", precision}};
    }
    if (profile != "generic_abi3")
        value["profile"] = profile;
    return value;
}

std::string sequence_version_for(
    const std::string& pipeline, const nlohmann::json& model)
{
    if (pipeline == "mh1")
        return std::string(mh1_pipeline::mh1_pipeline_sequence_version_for(
            model.at("interactions").size()));
    return model.value("num_interactions", 2LL) == 1
        ? std::string("angular-slabs-single-layer-v1")
        : std::string("angular-slabs-v1");
}

} // namespace

NativeStageSet prepare_native_stage_set(const NativeStageSetRequest& request)
{
    if (request.pipeline != "mh0" && request.pipeline != "mh1")
        throw std::invalid_argument("stage pipeline must be mh0 or mh1");
    if (!stageidentity::is_supported_target(request.target))
        throw std::invalid_argument(
            "unsupported stage target '" + request.target + "'");
    if (request.precision != "float32" && request.precision != "float64")
        throw std::invalid_argument("stage precision must be float32 or float64");
    if (request.edge_tile != 64 && request.edge_tile != 128)
        throw std::invalid_argument("stage edge tile must be 64 or 128");
    if (request.stage_jobs < 0)
        throw std::invalid_argument("stage jobs must be nonnegative");
    // The resolved ABI header is one more input: an explicit --abi-header or
    // this build's embedded location must name a regular file before any
    // codegen or compile starts. A bad path is an input rejection (exit 2),
    // never a late compiler failure.
    const std::filesystem::path abi_header = request.abi_header_path.has_value()
        ? *request.abi_header_path
        : std::filesystem::path(stage_abi_header_path(request.pipeline));
    if (abi_header.empty() || !fs::is_regular_file(abi_header))
        throw std::invalid_argument(
            "ABI header is not a readable regular file: "
            + abi_header.string());
    if (request.model_path.empty()
        || !fs::is_regular_file(request.model_path))
        throw std::invalid_argument(
            "model path is not a readable regular file: "
            + request.model_path.string());

    NativeStageSet native;
    const std::string model_text = read_model_file(request.model_path);
    native.model_file_sha256 = codegen::sha256_hex(model_text);
    nlohmann::json model;
    try {
        model = nlohmann::json::parse(model_text);
    } catch (const nlohmann::json::parse_error& error) {
        throw std::invalid_argument(
            std::string("malformed model JSON: ") + error.what());
    }
    if (!model.is_object())
        throw std::invalid_argument("the model JSON must be an object");
    native.model_sha256 =
        codegen::sha256_hex(codegen::canonical_json(model));

    const std::string sequence_version =
        sequence_version_for(request.pipeline, model);
    const std::string source_content_sha256 =
        request.source_content_sha256.empty()
        ? build_source_content_sha256()
        : request.source_content_sha256;
    const std::string native_source_content_sha256 =
        request.native_source_content_sha256.empty()
        ? build_native_source_content_sha256()
        : request.native_source_content_sha256;

    mh0::StageSetPolicy policy;
    policy.target = request.target;
    policy.precision = request.precision;
    policy.profile = request.profile;
    policy.edge_tile = request.edge_tile;
    policy.variants = request.variants;
    if (request.deterministic) {
        if (request.pipeline == "mh1")
            throw std::invalid_argument(
                "execution_deterministic is not available for the mh1 "
                "pipeline: the MH-1 stage set has no deterministic stage "
                "variants in this release");
        // The overlay names only stages the model's stage order declares,
        // so a single-layer model selects r0_reverse alone; the recipe's
        // other variants stay.
        for (const std::string& stage : mh0::stage_order_for_model(model))
            if (stage == "r0_reverse" || stage == "r1_reverse")
                policy.variants[stage] = "deterministic";
    }
    policy.abi_header_path = abi_header;
    policy.abi = build_abi(request.pipeline);
    policy.build_base = build_base(
        request.pipeline, request.precision, sequence_version, request.profile);
    if (request.pipeline == "mh1") {
        const std::string identity(mh1_pipeline::mh1_pipeline_identity_for(
            model.at("interactions").size()));
        policy.abi["tag"] = identity;
        if (model.at("interactions").size() != 2) policy.abi["version"] = 4;
        policy.build_base["pipeline"] = identity;
    }
    policy.generation = request.generation.value_or(
        static_cast<long long>(codegen::jit_generation_version));
    policy.sequence_version = sequence_version;
    policy.source_content_sha256 = source_content_sha256;
    policy.native_source_content_sha256 = native_source_content_sha256;
    policy.generator_closure_sha256 =
        request.generator_closure_sha256.value_or(std::string());
    policy.model_sha256 = native.model_sha256;
    policy.model_file_sha256 = native.model_file_sha256;

    StagePrepareOptions options;
    options.cache_root = request.cache_root;
    options.requested_roots = request.requested_roots;
    options.package_roots = request.package_roots;
    options.precision = request.precision;
    options.generation = policy.generation;
    options.sequence_version = sequence_version;
    options.abi = policy.abi;
    options.build_base = policy.build_base;
    options.source_content_sha256 = source_content_sha256;
    options.native_source_content_sha256 = native_source_content_sha256;
    options.generator_closure_sha256 = policy.generator_closure_sha256;
    options.extra_flags = {"-fopenmp"};
    options.stage_jobs = request.stage_jobs;
    options.compile_on_miss = request.compile_on_miss;
    options.allow_uncompiled_fallback = request.allow_uncompiled_fallback;
    options.expected_generation_version = policy.generation;

    if (request.target == "host") {
        const auto candidates = hostpolicy::host_policy_candidates(
            request.host_target, request.host_flags);
        if (candidates.empty())
            throw std::invalid_argument(
                "the host target policy produced no CPU source candidate");
        const auto& candidate = candidates.front();
        policy.host_policy = candidate.identity();
        policy.cxx_flags = candidate.flags;
        policy.cxx_flags.push_back("-fopenmp");
        options.host_policy = nlohmann::json{
            {"flags", candidate.flags},
            {"identity", candidate.identity()}};
    } else if (stageidentity::is_cuda_target(request.target)) {
        if (!request.compute_capability.is_object()
            || request.compute_capability.empty())
            throw std::invalid_argument(
                "CUDA stage target '" + request.target
                + "' requires the runtime compute capability record");
        policy.compute_capability = request.compute_capability;
        policy.runtime_target = request.compute_capability;
        // An FP64 device stage compiles strict IEEE: the CLI has no option
        // vector of its own, so the precision policy supplies it here and the
        // compile identity records the same set the compiler receives.
        policy.nvrtc_options = artifactprepare::precision_nvrtc_options(
            policy.nvrtc_options, request.precision);
        options.compute_capability = request.compute_capability;
        options.runtime_target = request.compute_capability;
        options.nvrtc_options = policy.nvrtc_options;
    } else {
#ifndef SYMMETRIX_HIP_DEVICE_TARGET
#define SYMMETRIX_HIP_DEVICE_TARGET ""
#endif
        const std::string build_target = SYMMETRIX_HIP_DEVICE_TARGET;
        if (build_target != request.target)
            throw std::invalid_argument(
                "stage target '" + request.target
                + "' does not match this HIP build's architecture '"
                + build_target + "'");
        const auto runtime = artifactprepare::native_device_environment();
        nlohmann::json hip_target = request.target;
        if (runtime.value("available", false)) {
            if (runtime.value("architecture", std::string()) != request.target)
                throw std::invalid_argument(
                    "stage target '" + request.target
                    + "' does not match the loaded HIP architecture '"
                    + runtime.value("architecture", std::string()) + "'");
            hip_target = runtime;
        }
        policy.runtime_target = hip_target;
        policy.hiprtc_options = artifactprepare::precision_hiprtc_options(
            policy.hiprtc_options, request.precision);
        options.runtime_target = hip_target;
        options.hiprtc_options = policy.hiprtc_options;
    }

    auto borrowed = std::make_shared<const nlohmann::json>(std::move(model));
    native.resolution = request.pipeline == "mh1"
        ? mh1::resolve_mh1_stage_set(borrowed, policy)
        : mh0::resolve_mh0_stage_set(borrowed, policy);
    native.prepared = prepare_stage_set(native.resolution, options);
    native.provenance = {
        {"model_file_sha256", native.model_file_sha256},
        {"model_sha256", native.model_sha256},
        {"source_content_sha256", source_content_sha256},
        {"native_source_content_sha256", native_source_content_sha256},
        {"generator_closure_sha256", policy.generator_closure_sha256},
        {"sequence_version", sequence_version},
        {"target", request.target},
        {"precision", request.precision},
        {"profile", request.profile},
        {"edge_tile", request.edge_tile},
        {"generation", policy.generation},
    };
    return native;
}

} // namespace symmetrix::stagebundle
