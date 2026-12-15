#include "jit_artifact_prepare.hpp"

#include "device_backend.hpp"
#include "jit_hiprtc.hpp"
#include "jit_stage_source_identity.hpp"
#include "jit_host_policy.hpp"
#include "jit_nvrtc.hpp"
#include "jit_process.hpp"
#include "jit_stage_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string_view>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace symmetrix::artifactprepare {

namespace {

// Python exception spellings that the fallback diagnostic preserves:
// "<TypeName>: <message>" (jit._prepare_compiled_artifact's except arm).
struct OSError : std::runtime_error {
    explicit OSError(const std::string& message)
        : std::runtime_error(message)
    {
    }
};

std::string python_type_name(const std::exception& error)
{
    if (dynamic_cast<const hostpolicy::JitError*>(&error) != nullptr)
        return "JitError";
    if (dynamic_cast<const JitError*>(&error) != nullptr)
        return "JitError";
    if (dynamic_cast<const OSError*>(&error) != nullptr)
        return "OSError";
    if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
        return "ValueError";
    return "RuntimeError";
}

std::string rstrip(const std::string& value)
{
    std::size_t end = value.size();
    while (end > 0
           && (value[end - 1] == ' ' || value[end - 1] == '\t'
               || value[end - 1] == '\n' || value[end - 1] == '\r'
               || value[end - 1] == '\v' || value[end - 1] == '\f'))
        --end;
    return value.substr(0, end);
}

// Python: f"{value:g}" for the compile deadline in timeout diagnostics.
std::string format_general(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%g", value);
    return buffer;
}

std::string read_text_file(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw OSError("could not read " + path.string());
    std::string text(
        (std::istreambuf_iterator<char>(stream)),
        std::istreambuf_iterator<char>());
    return text;
}

void write_binary_file(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream)
        throw OSError("could not write " + path.string());
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream)
        throw OSError("could not write " + path.string());
}

std::string hex_suffix()
{
    static const char* digits = "0123456789abcdef";
    std::string text;
    text.reserve(16);
    // std::random_device is getrandom-backed: no shared mutable state, so
    // concurrent prepares cannot collide on a staging directory.
    std::random_device device;
    for (int index = 0; index < 16; ++index)
        text.push_back(digits[device() & 0x0f]);
    return text;
}

// Component-wise private mkdir (jit._ensure_cache_root's
// path.mkdir(mode=0o700, parents=True)): std::filesystem::create_directories
// would use 0777 & ~umask here, and the cache root must stay private.
void make_private_directories(const std::filesystem::path& path)
{
    std::filesystem::path partial;
    for (const auto& part : path) {
        partial = partial.empty() ? part : partial / part;
        if (partial == "/")
            continue;
#if defined(_WIN32)
        std::error_code created;
        std::filesystem::create_directory(partial, created);
        if (created && created != std::errc::file_exists)
            throw OSError(
                "could not create JIT cache directory " + partial.string()
                + ": " + created.message());
#else
        if (::mkdir(partial.c_str(), 0700) == 0 || errno == EEXIST)
            continue;
        throw OSError(
            "could not create JIT cache directory " + partial.string() + ": "
            + std::strerror(errno));
#endif
    }
}

// Python: jit._sanitized_host_cxx_environment. Ambient include paths are
// removed before any host compile so an environment variable cannot change
// what a generated artifact is compiled against; each removal is reported.
std::optional<std::vector<std::string>> sanitized_host_cxx_environment(
    std::vector<std::string>& diagnostics)
{
    static constexpr std::string_view ambient[] = {
        "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"};
#if defined(_WIN32)
    // Inherit the ambient environment; the native prepare path reports the
    // unsupported platform before any child process is spawned.
    (void)diagnostics;
    return std::nullopt;
#else
    std::vector<std::string> environment;
    for (char** entry = ::environ; entry != nullptr && *entry != nullptr;
         ++entry) {
        const std::string_view variable(*entry);
        const std::string name(variable.substr(0, variable.find('=')));
        bool dropped = false;
        for (const auto candidate : ambient) {
            if (name != candidate)
                continue;
            dropped = true;
            diagnostics.push_back(
                "ignored ambient " + std::string(candidate)
                + " for deterministic host C++ compilation");
        }
        if (!dropped)
            environment.emplace_back(variable);
    }
    return environment;
#endif
}

std::filesystem::path make_staging_directory(
    const std::filesystem::path& root, const std::string& cache_key)
{
    const std::filesystem::path staging = root / ".staging";
    make_private_directories(staging);
    const std::filesystem::path directory =
        staging / (cache_key + "-" + hex_suffix());
    make_private_directories(directory);
    return directory;
}

stagecache::PrepareRequest stage_request(
    const PrepareRequest& request, std::string artifact_bytes)
{
    stagecache::PrepareRequest staged;
    staged.cache_root = request.cache_root;
    staged.key_request = request.key;
    // The metadata block is excluded from the legacy request-derived key too:
    // it is non-semantic and must never force a recompilation. The complete
    // source remains what the caller compiles and what the artifact carries.
    staged.key_request.source =
        stageidentity::semantic_source(request.key.source);
    staged.artifact_bytes = std::move(artifact_bytes);
    staged.source_name = request.source_name;
    staged.compiler_command = request.compiler_command;
    staged.compiler_options = request.compiler_options;
    staged.compiler_label = request.compiler_label;
    staged.expected_generation_version = request.expected_generation_version;
    staged.lock_timeout = request.lock_timeout;
    staged.stale_lock_age = request.stale_lock_age;
    return staged;
}

// ---------------------------------------------------------------------------
// Compute-capability and CUDA target identity (jit.py:928-1023)
// ---------------------------------------------------------------------------

int integer_field(const nlohmann::json& value, const char* label)
{
    if (value.is_boolean() || !value.is_number_integer())
        throw std::invalid_argument(std::string(label) + " must be an integer");
    return value.get<int>();
}

std::pair<int, int> normalize_compute_capability(const nlohmann::json& value);

std::pair<int, int> capability_pair(int major, int minor)
{
    if (major <= 0)
        throw std::invalid_argument(
            "compute_capability major must be positive and minor must be 0..9");
    if (minor < 0 || minor > 9)
        throw std::invalid_argument(
            "compute_capability major must be positive and minor must be 0..9");
    return {major, minor};
}

std::pair<int, int> capability_from_string(const std::string& text)
{
    // ^([1-9][0-9]*)\.([0-9])$
    const std::size_t dot = text.find('.');
    if (dot != std::string::npos && dot + 2 == text.size()
        && text[0] >= '1' && text[0] <= '9'
        && std::all_of(
            text.begin(), text.begin() + static_cast<std::ptrdiff_t>(dot),
            [](char c) { return c >= '0' && c <= '9'; })
        && text[dot + 1] >= '0' && text[dot + 1] <= '9')
        return capability_pair(
            std::stoi(text.substr(0, dot)), text[dot + 1] - '0');
    // ^(?:sm|compute)_([1-9][0-9]*)$
    std::string digits;
    for (const std::string_view prefix : {"sm_", "compute_"})
        if (text.rfind(prefix, 0) == 0)
            digits = text.substr(prefix.size());
    if (digits.size() >= 2 && digits[0] >= '1' && digits[0] <= '9'
        && std::all_of(digits.begin(), digits.end(), [](char c) {
               return c >= '0' && c <= '9';
           }))
        return capability_pair(
            std::stoi(digits.substr(0, digits.size() - 1)),
            digits.back() - '0');
    throw std::invalid_argument(
        "compute_capability must look like '12.0' or 'sm_120'");
}

std::pair<int, int> normalize_compute_capability(const nlohmann::json& value)
{
    std::pair<int, int> representation{0, 0};
    bool have_representation = false;
    if (value.is_object()) {
        const bool has_major = value.contains("major");
        const bool has_minor = value.contains("minor");
        if (has_major || has_minor) {
            if (!has_major || !has_minor)
                throw std::invalid_argument(
                    "compute_capability mapping must contain major and minor");
            representation = {integer_field(value.at("major"), "compute_capability"),
                              integer_field(value.at("minor"), "compute_capability")};
            have_representation = true;
        }
        if (value.contains("compute_capability")) {
            const auto nested =
                normalize_compute_capability(value.at("compute_capability"));
            if (have_representation && nested != representation)
                throw std::invalid_argument(
                    "compute_capability mapping representations disagree");
            representation = nested;
            have_representation = true;
        }
        if (value.contains("compute_capability_code")) {
            const nlohmann::json& code = value.at("compute_capability_code");
            if (code.is_boolean() || !code.is_number_integer()
                || code.get<long long>() < 10)
                throw std::invalid_argument(
                    "compute_capability_code must be a positive integer");
            const auto nested = normalize_compute_capability(
                nlohmann::json("sm_" + std::to_string(code.get<long long>())));
            if (have_representation && nested != representation)
                throw std::invalid_argument(
                    "compute_capability mapping representations disagree");
            representation = nested;
            have_representation = true;
        }
        if (!have_representation)
            throw std::invalid_argument(
                "compute_capability mapping must contain major/minor or "
                "compute_capability/compute_capability_code");
        return representation;
    }
    if (value.is_string())
        return capability_from_string(value.get<std::string>());
    if (value.is_array() && value.size() == 2)
        return capability_pair(
            integer_field(value[0], "compute_capability major"),
            integer_field(value[1], "compute_capability minor"));
    throw std::invalid_argument("compute_capability must contain major and minor");
}

nlohmann::json cuda_target_identity(
    const nlohmann::json& compute_capability,
    const std::optional<nlohmann::json>& runtime_target)
{
    const auto [major, minor] = normalize_compute_capability(compute_capability);
    const std::string architecture =
        "sm_" + std::to_string(major) + std::to_string(minor);
    const nlohmann::json platform_identity = hostpolicy::detect_cpu_identity();
    nlohmann::json identity = {
        {"backend", "cuda"},
        {"system", platform_identity.at("system")},
        {"machine", platform_identity.at("machine")},
        {"pointer_bits", static_cast<long long>(8 * sizeof(void*))},
        {"byteorder",
         [] {
             const std::uint16_t probe = 1;
             return *reinterpret_cast<const unsigned char*>(&probe) == 1
                 ? "little"
                 : "big";
         }()},
        {"compute_capability", nlohmann::json::array({major, minor})},
        {"architecture", architecture}};
    if (runtime_target.has_value()) {
        identity["runtime"] = *runtime_target;
        return identity;
    }
    if (compute_capability.is_object()) {
        static constexpr std::string_view runtime_fields[] = {
            "runtime_version", "cudart_version", "runtime_build_version"};
        nlohmann::json runtime = nlohmann::json::object();
        for (const auto field : runtime_fields)
            if (compute_capability.contains(field))
                runtime[std::string(field)] = compute_capability.at(field);
        if (compute_capability.contains("runtime")
            && compute_capability.at("runtime").is_object())
            for (const auto field : runtime_fields)
                if (compute_capability.at("runtime").contains(field))
                    runtime[std::string(field)] =
                        compute_capability.at("runtime").at(field);
        if (!runtime.empty())
            identity["runtime"] = std::move(runtime);
    }
    return identity;
}

nlohmann::json rtc_information_json(const nlohmann::json* information)
{
    if (information != nullptr)
        return *information;
    const auto queried = symmetrix::execution::nvrtc_information();
    return {
        {"available", queried.available},
        {"library", queried.library},
        {"reason", queried.reason},
        {"major", queried.major},
        {"minor", queried.minor},
        {"supported_architectures", queried.supported_architectures}};
}

} // namespace

nlohmann::json native_device_environment()
{
    const auto environment = execution_device_execution_environment();
    return {
        {"available", environment.available},
        {"backend", environment.backend},
        {"execution_space", environment.execution_space},
        {"memory_space", environment.memory_space},
        {"device_memory", environment.device_memory},
        {"device_ordinal", environment.device_ordinal},
        {"device_name", environment.device_name},
        {"raw_agent_target", environment.raw_agent_target},
        {"architecture", environment.architecture},
        {"target_features", environment.target_features},
        {"compiler_offload_target", environment.compiler_offload_target},
        {"native_subgroup_width", environment.native_subgroup_width},
        {"warp_width", environment.native_subgroup_width},
        {"compute_unit_count", environment.compute_unit_count},
        {"multiprocessor_count", environment.compute_unit_count},
        {"max_team_size", environment.max_team_size},
        {"max_shared_memory_per_block",
         static_cast<long long>(environment.max_shared_memory_per_block)},
        {"compute_capability_code", environment.compute_capability},
        {"runtime_version", environment.runtime_version},
        {"driver_version", environment.driver_version},
        {"compiler_version", environment.compiler_version},
        {"aot_available", environment.aot_available},
        {"jit_available", environment.jit_available},
        {"batched_blas_available", environment.batched_blas_available}};
}

std::vector<std::string> precision_nvrtc_options(
    const std::vector<std::string>& options, const std::string& precision)
{
    if (precision != "float64")
        return options;
    std::vector<std::string> strict;
    strict.reserve(options.size() + 4);
    for (const auto& flag : options)
        if (flag != "--use_fast_math")
            strict.push_back(flag);
    for (const char* required :
         {"--fmad=false", "--prec-div=true", "--prec-sqrt=true",
          "--ftz=false"}) {
        if (std::find(strict.begin(), strict.end(), required) == strict.end())
            strict.emplace_back(required);
    }
    return strict;
}

std::vector<std::string> precision_hiprtc_options(
    const std::vector<std::string>& options, const std::string& precision)
{
    if (precision != "float64")
        return options;
    std::vector<std::string> strict;
    strict.reserve(options.size() + 2);
    for (const auto& flag : options)
        if (flag != "--use_fast_math" && flag != "-ffast-math")
            strict.push_back(flag);
    for (const char* required : {"-ffp-model=strict", "-ffp-contract=off"})
        if (std::find(strict.begin(), strict.end(), required) == strict.end())
            strict.emplace_back(required);
    return strict;
}

NvrtcIdentity nvrtc_prepare_identity(
    const nlohmann::json& build, const nlohmann::json& compute_capability,
    const std::optional<nlohmann::json>& runtime_target,
    const std::vector<std::string>& nvrtc_options,
    const std::optional<nlohmann::json>& information)
{
    NvrtcIdentity identity;
    identity.target = cuda_target_identity(compute_capability, runtime_target);
    const auto [major, minor] = normalize_compute_capability(compute_capability);
    identity.architecture =
        "sm_" + std::to_string(major) + std::to_string(minor);

    const nlohmann::json reported = rtc_information_json(
        information.has_value() ? &*information : nullptr);
    if (!reported.value("available", false))
        throw JitError(
            std::string("NVRTC is unavailable: ")
            + reported.value("reason", std::string("library not found")));
    const nlohmann::json& major_version = reported.contains("major")
        ? reported.at("major")
        : nlohmann::json();
    const nlohmann::json& minor_version = reported.contains("minor")
        ? reported.at("minor")
        : nlohmann::json();
    if (major_version.is_null() || minor_version.is_null()
        || major_version.is_boolean() || !major_version.is_number_integer()
        || minor_version.is_boolean() || !minor_version.is_number_integer()
        || major_version.get<int>() < 0 || minor_version.get<int>() < 0)
        throw JitError("NVRTC reported an invalid compiler version");
    identity.major = major_version.get<int>();
    identity.minor = minor_version.get<int>();

    const nlohmann::json supported = reported.contains(
                                         "supported_architectures")
        ? reported.at("supported_architectures")
        : nlohmann::json();
    if (!supported.is_array()
        || std::any_of(
            supported.begin(), supported.end(), [](const nlohmann::json& item) {
                return item.is_boolean() || !item.is_number_integer();
            }))
        throw JitError("NVRTC reported an invalid architecture list");
    const int capability_code = 10 * major + minor;
    bool architecture_supported = false;
    for (const auto& item : supported)
        if (item.get<int>() == capability_code)
            architecture_supported = true;
    if (!architecture_supported)
        throw JitError(
            "NVRTC " + std::to_string(identity.major) + "."
            + std::to_string(identity.minor) + " does not support "
            + identity.architecture);

    for (const auto& flag : nvrtc_options) {
        if (flag.empty())
            throw std::invalid_argument(
                "nvrtc_options must not contain empty arguments");
        const std::string option = flag.substr(0, flag.find('='));
        if (option == "--gpu-architecture" || option == "-arch"
            || option == "--device-debug" || option == "-G")
            throw std::invalid_argument(
                "nvrtc_options must not override the target architecture or "
                "enable device debug");
    }

    // Python: jit._configure_nvrtc_adapter. NVRTC 13.2 split compilation
    // emits invalid dotted identifiers when scalarizing shared arrays on
    // sm_120. Serial compilation preserves the same math, so the option is
    // rewritten before it enters the artifact key.
    std::vector<std::string> flags = nvrtc_options;
    if (identity.major == 13 && identity.minor == 2 && capability_code == 120) {
        std::vector<std::string> safe_flags;
        safe_flags.reserve(flags.size());
        for (const auto& flag : flags) {
            const std::string option = flag.substr(0, flag.find('='));
            safe_flags.push_back(
                option == "--split-compile" || option == "-split-compile"
                    ? "--split-compile=1"
                    : flag);
        }
        if (safe_flags != flags)
            identity.diagnostics.push_back(
                "NVRTC 13.2 sm_120 requires --split-compile=1 to avoid "
                "invalid shared-symbol PTX identifiers");
        flags = std::move(safe_flags);
    }

    identity.options = {"--std=c++20", "--gpu-architecture=" + identity.architecture};
    identity.options.insert(
        identity.options.end(), flags.begin(), flags.end());
    identity.compiler = {
        {"kind", "nvrtc"},
        {"version", nlohmann::json::array({identity.major, identity.minor})},
        {"library", reported.value("library", std::string())}};
    identity.build = {
        {"schema", "symmetrix.jit.cuda-module-build"},
        {"version", 1},
        {"backend", "nvrtc"},
        {"translation_unit", "module.cu"},
        {"compute_capability", nlohmann::json::array({major, minor})},
        {"architecture", identity.architecture},
        {"request", build}};
    identity.command = {
        "NVRTC-" + std::to_string(identity.major) + "."
        + std::to_string(identity.minor)};
    return identity;
}
HiprtcIdentity hiprtc_prepare_identity(
    const nlohmann::json& build,
    const std::optional<nlohmann::json>& runtime_target,
    const std::vector<std::string>& hiprtc_options,
    const std::optional<nlohmann::json>& information)
{
    HiprtcIdentity identity;
    identity.source_name = "module.hip";
    identity.artifact_suffix = ".hsaco";
    identity.compiler_label = "hipRTC";

    const nlohmann::json requested_target = runtime_target.has_value()
        ? *runtime_target : native_device_environment();
    const auto metadata = codegen::hip_target_metadata(requested_target);
    identity.architecture =
        metadata.at("target_architecture").get<std::string>();
    if (!stageidentity::is_gfx_target(identity.architecture))
        throw std::invalid_argument(
            "unsupported hipRTC stage target '" + identity.architecture + "'");
    if (requested_target.is_object()
        && requested_target.contains("backend")
        && (!requested_target.at("backend").is_string()
            || requested_target.at("backend").get<std::string>() != "hip"))
        throw std::invalid_argument(
            "hipRTC stage target requires the HIP runtime backend");
    identity.target = requested_target.is_string()
        ? nlohmann::json::object() : requested_target;
    identity.target["backend"] = "hip";
    identity.target["architecture"] = identity.architecture;
    identity.target["raw_agent_target"] = metadata.at("raw_agent_target");
    identity.target["target_features"] = metadata.at("target_features");
    identity.target["native_subgroup_width"] =
        metadata.at("native_subgroup_width");
    identity.target["compiler_offload_target"] = identity.architecture;

    nlohmann::json reported;
    if (information.has_value()) {
        reported = *information;
    } else {
        const auto queried = symmetrix::execution::hiprtc_information();
        reported = {
            {"available", queried.available}, {"library", queried.library},
            {"reason", queried.reason}, {"major", queried.major},
            {"minor", queried.minor}};
    }
    if (!reported.value("available", false))
        throw JitError(
            std::string("hipRTC is unavailable: ")
            + reported.value("reason", std::string("library not found")));
    if (!reported.contains("major") || !reported.contains("minor")
        || !reported.at("major").is_number_integer()
        || !reported.at("minor").is_number_integer()
        || reported.at("major").get<int>() < 0
        || reported.at("minor").get<int>() < 0)
        throw JitError("hipRTC reported an invalid compiler version");
    identity.major = reported.at("major").get<int>();
    identity.minor = reported.at("minor").get<int>();

    for (const auto& flag : hiprtc_options) {
        if (flag.empty())
            throw std::invalid_argument(
                "hiprtc_options must not contain empty arguments");
        const std::string option = flag.substr(0, flag.find('='));
        if (option == "--gpu-architecture" || option == "--offload-arch"
            || option == "-g")
            throw std::invalid_argument(
                "hiprtc_options must not override the target architecture or "
                "enable device debug");
    }
    identity.options = {
        "--std=c++20", "-O3", "--gpu-architecture=" + identity.architecture};
    identity.options.insert(
        identity.options.end(), hiprtc_options.begin(), hiprtc_options.end());
    identity.compiler = {
        {"kind", "hiprtc"},
        {"version", nlohmann::json::array({identity.major, identity.minor})},
        {"library", reported.value("library", std::string())}};
    identity.build = {
        {"schema", "symmetrix.jit.hip-module-build"},
        {"version", 1},
        {"backend", "hiprtc"},
        {"translation_unit", "module.hip"},
        {"architecture", identity.architecture},
        {"target_features", metadata.at("target_features")},
        {"request", build}};
    identity.command = {
        "hipRTC-" + std::to_string(identity.major) + "."
        + std::to_string(identity.minor)};
    return identity;
}


HostIdentity host_prepare_identity(
    const std::optional<std::string>& cxx, const nlohmann::json& build,
    const std::optional<nlohmann::json>& cpu,
    const std::optional<std::vector<std::string>>& cxx_flags,
    const std::optional<std::string>& host_target,
    const std::optional<std::string>& host_flags, double probe_timeout,
    const std::optional<nlohmann::json>& host_policy,
    const std::optional<std::vector<std::string>>& cxx_command)
{
    HostIdentity identity;
    const auto compiler = hostpolicy::probe_compiler_identity(cxx, cxx_command);
    identity.command = compiler.command;
    identity.compiler = compiler.identity;
    identity.cpu = cpu.has_value() ? *cpu : hostpolicy::detect_cpu_identity();
    if (host_policy.has_value()) {
        // jit.prepare_jit_artifact's host_policy arm: a policy resolved by the
        // caller supplies both the flags and the keyed identity, so this engine
        // must not re-run the resolver.
        if (cxx_flags.has_value() || host_target.has_value()
            || host_flags.has_value())
            throw std::invalid_argument(
                "host_policy requires cxx_flags=None and no "
                "host_target/host_flags");
        if (!host_policy->is_object() || !host_policy->contains("flags")
            || !(*host_policy)["flags"].is_array()
            || !host_policy->contains("identity")
            || !(*host_policy)["identity"].is_object())
            throw std::invalid_argument(
                "host_policy must carry a flags list and a policy identity");
        std::vector<std::string> policy_flags;
        for (const auto& flag : (*host_policy)["flags"]) {
            if (!flag.is_string())
                throw std::invalid_argument(
                    "host_policy flags must be strings");
            policy_flags.push_back(flag.get<std::string>());
        }
        identity.flags = std::move(policy_flags);
        identity.build = build.is_object()
            ? [&] {
                  nlohmann::json merged = build;
                  merged["host_jit_policy"] = (*host_policy)["identity"];
                  return merged;
              }()
            : nlohmann::json{
                  {"request", build},
                  {"host_jit_policy", (*host_policy)["identity"]}};
        if (host_policy->contains("diagnostics")
            && (*host_policy)["diagnostics"].is_array())
            for (const auto& line : (*host_policy)["diagnostics"])
                if (line.is_string())
                    identity.diagnostics.push_back(line.get<std::string>());
    } else if (!cxx_flags.has_value()) {
        const auto policy = hostpolicy::resolve_host_jit_policy(
            compiler.command, host_target, host_flags, probe_timeout);
        identity.flags = policy.flags;
        identity.diagnostics = policy.diagnostics;
        identity.build = build.is_object()
            ? [&] {
                  nlohmann::json merged = build;
                  merged["host_jit_policy"] = policy.identity();
                  return merged;
              }()
            : nlohmann::json{
                  {"request", build},
                  {"host_jit_policy", policy.identity()}};
    } else {
        if (host_target.has_value() || host_flags.has_value())
            throw std::invalid_argument(
                "host_target and host_flags require cxx_flags=None");
        identity.flags = *cxx_flags;
        identity.build = build;
    }
    identity.options = {"-std=c++20", "-O3", "-fPIC", "-shared"};
    identity.options.insert(
        identity.options.end(), identity.flags.begin(), identity.flags.end());
    return identity;
}

PrepareResult prepare_artifact(const PrepareRequest& request)
{
    PrepareResult result;
    std::vector<std::string> diagnostics;
    std::vector<std::string> command;
    std::optional<std::string> cache_key;
    std::filesystem::path staging_directory;
    bool staging_created = false;

    try {
        if (request.lock_timeout < 0)
            throw std::invalid_argument("lock_timeout must be nonnegative");
        if (request.stale_lock_age <= 0)
            throw std::invalid_argument("stale_lock_age must be positive");
        if (!(request.compile.timeout > 0))
            throw std::invalid_argument("compile_timeout must be positive");

        static constexpr std::string_view allowed_source_names[] = {
            "plugin.cpp", "plugin.cu", "module.cu", "module.hip"};
        if (std::find(
                std::begin(allowed_source_names), std::end(allowed_source_names),
                request.source_name)
            == std::end(allowed_source_names))
            throw JitError("JIT compiler source name is unsupported");

        const bool source_keyed = request.stage_source_keyed;
        std::optional<stageidentity::SourceIdentity> source_identity;
        nlohmann::json inputs;
        if (source_keyed) {
            source_identity = stageidentity::source_identity(request.source);
            cache_key = source_identity->stage_key;
        } else {
            // Reject a malformed metadata block before compiling, then derive
            // the legacy request key from the semantic bytes only.
            (void)stageidentity::semantic_source(request.source);
            codegen::CacheKeyRequest key_request = request.key;
            key_request.source =
                stageidentity::semantic_source(request.key.source);
            inputs = codegen::build_key_inputs(key_request);
            cache_key = codegen::sha256_hex(codegen::canonical_json(inputs));
        }
        if (request.expected_generation_version.has_value()
            && *request.expected_generation_version
                != static_cast<long long>(codegen::jit_generation_version))
            throw JitError(
                "JIT generation mismatch: the caller requires generation "
                + std::to_string(*request.expected_generation_version)
                + " but this native build publishes generation "
                + std::to_string(codegen::jit_generation_version));
        const std::string artifact_name = source_keyed
            ? (request.key.artifact_suffix.empty()
                   ? codegen::artifact_filename(request.key.artifact_name)
                   : codegen::artifact_filename(
                         request.key.artifact_name,
                         request.key.artifact_suffix))
            : inputs.at("artifact").get<std::string>();
        command = request.compiler_command;

        // Reuse-only arm first: a cache hit never spawns a compiler.
        if (source_keyed) {
            const auto cached = stagecache::source_cache_probe(
                request.cache_root, request.source, request.lock_timeout,
                request.stale_lock_age, request.expected_generation_version,
                request.provenance.value("target", std::string()));
            if (cached.has_value()) {
                result.status = cached->status;
                result.cache_key = cached->identity.stage_key;
                result.stage_key = cached->identity.stage_key;
                result.entry_path = cached->entry_path;
                result.artifact_path = cached->artifact_path;
                result.manifest_path = cached->manifest_path;
                result.manifest = cached->manifest;
                result.diagnostics = diagnostics;
                result.command = request.compiler_command;
                return result;
            }
        } else {
            const auto cached = stagecache::stage_cache_probe(
                stage_request(request, std::string()));
            if (cached.has_value()) {
                result.status = cached->status;
                result.cache_key = cached->cache_key;
                result.entry_path = cached->entry_path;
                result.artifact_path = cached->artifact_path;
                result.manifest_path = cached->manifest_path;
                result.manifest = cached->manifest;
                result.diagnostics = diagnostics;
                result.command = request.compiler_command;
                return result;
            }
        }

        staging_directory =
            make_staging_directory(request.cache_root, *cache_key);
        staging_created = true;
        const std::filesystem::path source_path =
            staging_directory / request.source_name;
        const std::filesystem::path artifact_path =
            staging_directory / artifact_name;
        write_binary_file(source_path, request.source);

        std::string artifact_bytes;
        if (request.compile.kind == "subprocess") {
            if (request.compile.command.empty())
                throw JitError("JIT compiler command is empty");
            std::vector<std::string> invocation = request.compile.command;
            invocation.insert(
                invocation.end(), request.compile.options.begin(),
                request.compile.options.end());
            invocation.push_back(source_path.string());
            invocation.push_back("-o");
            invocation.push_back(artifact_path.string());
            command = invocation;
            diagnostics.push_back(
                "compiler command: " + hostpolicy::shlex_join(invocation));
            std::optional<std::vector<std::string>> environment =
                request.compile.environment;
            if (!environment.has_value())
                environment = sanitized_host_cxx_environment(diagnostics);
            const auto completed = process::run(
                {invocation, std::nullopt, environment,
                 request.compile.timeout});
            if (!completed.started)
                throw OSError(
                    "could not start " + request.compiler_label
                    + " compiler: " + completed.error);
            const auto describe_output = [&diagnostics, &completed](
                                             std::string_view label) {
                const std::string& text = label == "stdout"
                    ? completed.stdout_text
                    : completed.stderr_text;
                if (!text.empty())
                    diagnostics.push_back(
                        "compiler " + std::string(label) + ":\n"
                        + rstrip(text));
            };
            if (completed.timed_out) {
                describe_output("stdout");
                describe_output("stderr");
                throw JitError(
                    request.compiler_label + " compilation timed out after "
                    + format_general(request.compile.timeout) + " seconds");
            }
            describe_output("stdout");
            describe_output("stderr");
            if (completed.exit_status != 0)
                throw JitError(
                    request.compiler_label + " compilation exited with status "
                    + std::to_string(completed.exit_status));
            if (!std::filesystem::is_regular_file(artifact_path)
                || std::filesystem::file_size(artifact_path) <= 0)
                throw JitError(
                    request.compiler_label
                    + " did not produce a non-empty artifact");
            artifact_bytes = read_text_file(artifact_path);
        } else if (
            request.compile.kind == "nvrtc"
            || request.compile.kind == "hiprtc") {
            command = request.compiler_command;
            command.insert(
                command.end(), request.compile.options.begin(),
                request.compile.options.end());
            diagnostics.push_back(
                "compiler invocation: " + hostpolicy::shlex_join(command));
            std::string log;
            std::vector<std::uint8_t> compiled;
            if (request.compile.kind == "nvrtc") {
                const auto compilation =
                    symmetrix::execution::compile_cuda_with_nvrtc(
                        request.source, request.compile.options);
                compiled = compilation.cubin;
                log = compilation.log;
            } else {
                const auto compilation =
                    symmetrix::execution::compile_hip_with_hiprtc(
                        request.source, request.compile.options);
                compiled = compilation.code;
                log = compilation.log;
            }
            artifact_bytes.assign(
                compiled.begin(), compiled.end());
            write_binary_file(artifact_path, artifact_bytes);
            if (!log.empty())
                diagnostics.push_back("compiler log:\n" + rstrip(log));
        } else {
            throw JitError(
                "unknown JIT compiler kind '" + request.compile.kind + "'");
        }
        if (artifact_bytes.empty())
            throw JitError(
                request.compiler_label
                + " did not produce a non-empty artifact");

        if (source_keyed) {
            stagecache::SourcePrepareRequest source_request;
            source_request.cache_root = request.cache_root;
            source_request.source = request.source;
            source_request.artifact_bytes = artifact_bytes;
            source_request.source_name = request.source_name;
            source_request.artifact_name = request.key.artifact_name;
            source_request.artifact_suffix = request.key.artifact_suffix;
            source_request.compiler_command = request.compiler_command;
            source_request.compiler_options = request.compiler_options;
            source_request.compiler_label = request.compiler_label;
            source_request.provenance = request.provenance;
            source_request.expected_generation_version =
                request.expected_generation_version;
            source_request.lock_timeout = request.lock_timeout;
            source_request.stale_lock_age = request.stale_lock_age;
            const auto prepared =
                stagecache::source_cache_prepare(source_request);
            result.status = prepared.status;
            result.cache_key = prepared.identity.stage_key;
            result.stage_key = prepared.identity.stage_key;
            result.entry_path = prepared.entry_path;
            result.artifact_path = prepared.artifact_path;
            result.manifest_path = prepared.manifest_path;
            result.manifest = prepared.manifest;
            result.reason = prepared.reason;
            result.diagnostics = diagnostics;
            for (const auto& diagnostic : prepared.diagnostics)
                result.diagnostics.push_back(diagnostic);
            result.command = command;
            if (staging_created) {
                std::error_code ignored;
                std::filesystem::remove_all(staging_directory, ignored);
            }
            return result;
        }
        const auto prepared =
            stagecache::stage_cache_prepare(stage_request(request, artifact_bytes));
        result.status = prepared.status;
        result.cache_key = prepared.cache_key;
        result.entry_path = prepared.entry_path;
        result.artifact_path = prepared.artifact_path;
        result.manifest_path = prepared.manifest_path;
        result.manifest = prepared.manifest;
        result.reason = prepared.reason;
        result.diagnostics = diagnostics;
        for (const auto& diagnostic : prepared.diagnostics)
            result.diagnostics.push_back(diagnostic);
        result.command = command;
        if (staging_created) {
            std::error_code ignored;
            std::filesystem::remove_all(staging_directory, ignored);
        }
        return result;
    } catch (const std::exception& error) {
        diagnostics.push_back(
            std::string(python_type_name(error)) + ": " + error.what());
        if (staging_created) {
            std::error_code ignored;
            std::filesystem::remove_all(staging_directory, ignored);
        }
        PrepareResult fallback;
        fallback.status = "fallback";
        fallback.cache_key = cache_key;
        fallback.command = command;
        fallback.diagnostics = diagnostics;
        fallback.reason = error.what();
        return fallback;
    }
}

PrepareResult prepare_artifact_with_identity(const IdentityRequest& request)
{
    std::vector<std::string> diagnostics;
    std::vector<std::string> command;
    try {
        PrepareRequest prepare;
        prepare.cache_root = request.cache_root;
        prepare.source = request.source;
        prepare.key.source = request.source;
        prepare.key.source_content_sha256 = request.source_content_sha256;
        prepare.key.abi = request.abi;
        prepare.key.artifact_name = request.artifact_name;
        prepare.expected_generation_version =
            request.expected_generation_version;
        prepare.lock_timeout = request.lock_timeout;
        prepare.stale_lock_age = request.stale_lock_age;
        prepare.compile.timeout = request.compile_timeout;

        if (request.kind == "nvrtc") {
            const auto identity = nvrtc_prepare_identity(
                request.build, request.compute_capability,
                request.runtime_target, request.nvrtc_options,
                request.nvrtc_information);
            // jit._configure_nvrtc_adapter's diagnostic, emitted before any
            // compilation.
            diagnostics.push_back(
                "NVRTC compilation is in-process; compile_timeout is not an "
                "interrupt deadline");
            diagnostics.insert(
                diagnostics.end(), identity.diagnostics.begin(),
                identity.diagnostics.end());
            prepare.key.build = identity.build;
            prepare.key.compiler = identity.compiler;
            prepare.key.cpu = identity.target;
            prepare.key.cxx_flags = identity.options;
            prepare.key.artifact_suffix = identity.artifact_suffix;
            prepare.source_name = identity.source_name;
            prepare.compile.kind = "nvrtc";
            prepare.compile.command = identity.command;
            prepare.compile.options = identity.options;
            prepare.compiler_command = identity.command;
            prepare.compiler_options = identity.options;
            prepare.compiler_label = identity.compiler_label;
            command = identity.command;
        } else if (request.kind == "hiprtc") {
            const auto identity = hiprtc_prepare_identity(
                request.build, request.runtime_target, request.hiprtc_options,
                request.hiprtc_information);
            diagnostics.push_back(
                "hipRTC compilation is in-process; compile_timeout is not an "
                "interrupt deadline");
            diagnostics.insert(
                diagnostics.end(), identity.diagnostics.begin(),
                identity.diagnostics.end());
            prepare.key.build = identity.build;
            prepare.key.compiler = identity.compiler;
            prepare.key.cpu = identity.target;
            prepare.key.cxx_flags = identity.options;
            prepare.key.artifact_suffix = identity.artifact_suffix;
            prepare.source_name = identity.source_name;
            prepare.compile.kind = "hiprtc";
            prepare.compile.command = identity.command;
            prepare.compile.options = identity.options;
            prepare.compiler_command = identity.command;
            prepare.compiler_options = identity.options;
            prepare.compiler_label = identity.compiler_label;
            command = identity.command;
        } else if (request.kind == "host") {
            const auto identity = host_prepare_identity(
                request.cxx, request.build, request.cpu, request.cxx_flags,
                request.host_target, request.host_flags, request.probe_timeout,
                request.host_policy, request.cxx_command);
            diagnostics = identity.diagnostics;
            prepare.key.build = identity.build;
            prepare.key.compiler = identity.compiler;
            prepare.key.cpu = identity.cpu;
            prepare.key.cxx_flags = identity.flags;
            prepare.source_name = identity.source_name;
            prepare.compile.kind = "subprocess";
            prepare.compile.command = identity.command;
            prepare.compile.options = identity.options;
            prepare.compiler_command = identity.command;
            prepare.compiler_options = identity.options;
            prepare.compiler_label = identity.compiler_label;
            command = identity.command;
        } else {
            throw std::invalid_argument(
                "unsupported native prepare kind '" + request.kind
                + "'; the native path supports host, nvrtc, and hiprtc");
        }

        PrepareResult result = prepare_artifact(prepare);
        // The engine owns its own diagnostics; the identity-time lines precede
        // them exactly as the Python configure arm appends before compiling.
        result.diagnostics.insert(
            result.diagnostics.begin(), diagnostics.begin(), diagnostics.end());
        return result;
    } catch (const std::exception& error) {
        diagnostics.push_back(
            std::string(python_type_name(error)) + ": " + error.what());
        PrepareResult fallback;
        fallback.status = "fallback";
        fallback.command = command;
        fallback.diagnostics = diagnostics;
        fallback.reason = error.what();
        return fallback;
    }
}

} // namespace symmetrix::artifactprepare
