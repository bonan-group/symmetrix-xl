#pragma once

// Native artifact prepare path: the jit.py compile step in C++.
//
// Port targets (symmetrix/source/symmetrix/jit.py):
//   prepare_artifact      -> jit._prepare_compiled_artifact with the compiler
//                            spawn in-process here instead of a Python
//                            subprocess.run
//   nvrtc_prepare_identity-> jit._configure_nvrtc_adapter,
//                            jit._cuda_target_identity,
//                            jit._normalize_compute_capability,
//                            jit._rtc_information
//   host_prepare_identity -> jit.prepare_jit_artifact's configure arm over
//                            jit.probe_compiler_identity,
//                            jit.detect_cpu_identity,
//                            jit.resolve_host_jit_policy, and an already
//                            resolved jit.HostJitPolicy when the caller holds
//                            one
// The host compile is a posix_spawn of the resolved compiler (see
// jit_process.hpp for the mechanism ruling); the RTC paths call the
// in-process NVRTC/HIPRTC engines the native extension already links.
//
// Result shape: the returned `status` is "built"/"cached"/"fallback" and a
// failure carries diagnostics + reason exactly like jit.JitResult, so the
// Python seam can construct the dataclass without re-implementing error
// conversion. Python still resolves the cache root (jit.jit_cache_root and
// its private-ancestor rules), because that is path policy, not compilation.

#include "jit_codegen_core.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace symmetrix::artifactprepare {

// Exception naming convention: hostpolicy::JitError reports "JitError",
// std::invalid_argument "ValueError", everything else "RuntimeError"; the
// fallback diagnostic is "<PythonTypeName>: <message>".
struct JitError : std::runtime_error {
    explicit JitError(const std::string& message)
        : std::runtime_error(message)
    {
    }
};

struct CompileStep {
    // "subprocess": argv = command + options + <source> -o <artifact>
    // "nvrtc" | "hiprtc": in-process compiler API over the source text.
    std::string kind = "subprocess";
    std::vector<std::string> command;
    std::vector<std::string> options;
    // Full environment replacement ("KEY=VALUE"); nullopt inherits.
    std::optional<std::vector<std::string>> environment;
    double timeout = 600.0;
};

struct PrepareRequest {
    std::filesystem::path cache_root;
    std::string source;
    codegen::CacheKeyRequest key;
    // jit.py admits exactly plugin.cpp/plugin.cu/module.cu/module.hip.
    std::string source_name = "plugin.cpp";
    CompileStep compile;
    // Manifest fields (jit: compiler_command / compiler_options).
    std::vector<std::string> compiler_command;
    std::vector<std::string> compiler_options;
    std::string compiler_label = "JIT";
    // Source-keyed stage publication: identity is the semantic stage key and
    // the entry is a symmetrix-stage-source-manifest/1 record. The migration
    // consumers keep the default request-keyed behavior until their cutover.
    bool stage_source_keyed = false;
    nlohmann::json provenance = nlohmann::json::object();
    // jit.JIT_GENERATION_VERSION as the caller knows it; the engine refuses to
    // publish or reuse any entry when it disagrees with the native constant.
    std::optional<long long> expected_generation_version;
    double lock_timeout = 120.0;
    double stale_lock_age = 600.0;
};

struct PrepareResult {
    std::string status;
    std::optional<std::string> cache_key;
    // Set for a source-keyed stage publication; equals cache_key then.
    std::optional<std::string> stage_key;
    std::optional<std::filesystem::path> entry_path;
    std::optional<std::filesystem::path> artifact_path;
    std::optional<std::filesystem::path> manifest_path;
    nlohmann::json manifest;
    std::vector<std::string> command;
    std::vector<std::string> diagnostics;
    std::optional<std::string> reason;
};

// Compile and publish one artifact through the native path. Never throws:
// every failure becomes status "fallback" with diagnostics + reason.
PrepareResult prepare_artifact(const PrepareRequest& request);

// The NVRTC option vector of one stage precision. The FP32 route returns the
// caller's options verbatim (its bytes and cache key are pinned). The FP64
// route forbids fast-math: it drops `--use_fast_math` and appends the strict
// IEEE set when absent, so an FP64 device stage can never inherit the FP32
// fast-math vocabulary. Idempotent, so the identity recorded by a resolution
// and the compile command agree.
std::vector<std::string> precision_nvrtc_options(
    const std::vector<std::string>& options, const std::string& precision);

std::vector<std::string> precision_hiprtc_options(
    const std::vector<std::string>& options, const std::string& precision);

// Identity of one NVRTC compilation: the target/compiler/build key inputs, the
// compiler options, and the artifact spelling. `compute_capability` accepts
// every shape jit._normalize_compute_capability accepts (mapping, "sm_120",
// "12.0", [major, minor]). `runtime_target` is the CUDA device environment
// projection the caller already holds; when nullopt it is projected from the
// native device backend, which is the same source the Python evaluator's
// `device_cuda_environment` reports.
struct NvrtcIdentity {
    nlohmann::json target;
    nlohmann::json compiler;
    nlohmann::json build;
    std::vector<std::string> options;
    std::vector<std::string> command;
    std::string source_name = "module.cu";
    std::string artifact_suffix = ".cubin";
    std::string compiler_label = "NVRTC";
    std::string architecture;
    int major = 0;
    int minor = 0;
    // Identity-time diagnostics (jit._configure_nvrtc_adapter's list): they
    // precede the engine's compile diagnostics in the JitResult, exactly as
    // the Python configure arm appends them before compiling.
    std::vector<std::string> diagnostics;
};

NvrtcIdentity nvrtc_prepare_identity(
    const nlohmann::json& build, const nlohmann::json& compute_capability,
    const std::optional<nlohmann::json>& runtime_target,
    const std::vector<std::string>& nvrtc_options,
    const std::optional<nlohmann::json>& information);
using HiprtcIdentity = NvrtcIdentity;

HiprtcIdentity hiprtc_prepare_identity(
    const nlohmann::json& build,
    const std::optional<nlohmann::json>& runtime_target,
    const std::vector<std::string>& hiprtc_options,
    const std::optional<nlohmann::json>& information);


// Identity of one host compilation: compiler identity, CPU identity, policy
// flags, and the compile options. `cpu` overrides detect_cpu_identity;
// `cxx_flags` engaged (has_value) selects the explicit-flags arm, exactly like
// jit.prepare_jit_artifact's cxx_flags/host_target/host_flags contract.
struct HostIdentity {
    nlohmann::json compiler;
    nlohmann::json cpu;
    nlohmann::json build;
    std::vector<std::string> flags;
    std::vector<std::string> options;
    std::vector<std::string> command;
    std::string source_name = "plugin.cpp";
    std::string compiler_label = "CXX";
    std::vector<std::string> diagnostics;
};

// `host_policy`, when engaged, is an already resolved jit.HostJitPolicy
// ("flags" plus its cache-key "identity"): the caller decided the compiler
// target elsewhere (generated metadata carries it), so the resolver is not
// re-run and cxx_flags/host_target/host_flags must stay unset, exactly like
// jit.prepare_jit_artifact's host_policy parameter.
HostIdentity host_prepare_identity(
    const std::optional<std::string>& cxx, const nlohmann::json& build,
    const std::optional<nlohmann::json>& cpu,
    const std::optional<std::vector<std::string>>& cxx_flags,
    const std::optional<std::string>& host_target,
    const std::optional<std::string>& host_flags,
    double probe_timeout = 30.0,
    const std::optional<nlohmann::json>& host_policy = std::nullopt,
    const std::optional<std::vector<std::string>>& cxx_command = std::nullopt);

// One prepare call that resolves its own compile identity: the shape the
// Python seam uses for jit.prepare_jit_artifact (kind "host": flow A, where
// cxx_flags=nullopt selects the policy flags and the policy identity merges
// into the build key) and jit.prepare_nvrtc_jit_artifact (kind "nvrtc").
struct IdentityRequest {
    std::filesystem::path cache_root;
    std::string source;
    nlohmann::json abi;
    nlohmann::json build;
    std::optional<std::string> source_content_sha256;
    std::string artifact_name = "execution_plugin";
    std::optional<long long> expected_generation_version;
    double compile_timeout = 600.0;
    double lock_timeout = 120.0;
    double stale_lock_age = 600.0;
    double probe_timeout = 30.0;
    // "host" | "nvrtc" | "hiprtc"
    std::string kind = "host";
    std::optional<std::string> cxx;
    // Already-split CXX argument vector (a path-like CXX is one element, an
    // argument sequence passes through); nullopt resolves `cxx` or the
    // ambient CXX.
    std::optional<std::vector<std::string>> cxx_command;
    std::optional<nlohmann::json> cpu;
    std::optional<std::vector<std::string>> cxx_flags;
    std::optional<std::string> host_target;
    std::optional<std::string> host_flags;
    std::optional<nlohmann::json> host_policy;
    nlohmann::json compute_capability;
    std::optional<nlohmann::json> runtime_target;
    std::vector<std::string> nvrtc_options;
    std::optional<nlohmann::json> nvrtc_information;
    std::vector<std::string> hiprtc_options;
    std::optional<nlohmann::json> hiprtc_information;
};

// Identity resolution + compile + publish in one call; never throws (the same
// fallback contract as prepare_artifact).
PrepareResult prepare_artifact_with_identity(const IdentityRequest& request);

// Native device environment projection (the C++ side of the Python
// evaluator's `device_cuda_environment`), used when a caller has no live
// evaluator. Empty object when the build has no device backend.
nlohmann::json native_device_environment();

} // namespace symmetrix::artifactprepare
