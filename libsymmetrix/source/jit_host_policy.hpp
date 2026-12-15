#pragma once

// Host JIT policy, compiler identity, and CPU identity in C++.
//
// Port targets (symmetrix/source/symmetrix/jit.py):
//   compiler_argv / probe_compiler_identity -> jit._compiler_argv
//                                              jit.probe_compiler_identity
//   detect_cpu_identity                    -> jit.detect_cpu_identity
//   resolve_host_jit_policy                -> jit.resolve_host_jit_policy with
//                                              _parse_host_jit_flags,
//                                              _probe_host_compiler_flags,
//                                              _has_host_arch_argument,
//                                              _has_host_target_arguments,
//                                              _require_x86_64_v3_host, and
//                                              _host_fp_flags
//   host_jit_effective_target              -> jit._host_jit_effective_target
//                                              over _host_target_options and
//                                              _canonical_x86_compiler_feature
// Every value the resolver reports feeds the JIT cache key (jit._key_inputs),
// so the emission order, the host-policy schema, and the effective-target
// spelling are part of the byte contract: the cross-language parity suite
// prepares the same artifact through both paths and requires one cache key.
//
// Host-side only: no Kokkos headers, no kernel arithmetic.

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace symmetrix::hostpolicy {

// Python: jit.JitError. The artifact-prepare engine maps a thrown instance to
// a fallback result whose first diagnostic is "JitError: <message>", exactly
// like jit._prepare_compiled_artifact's except arm.
struct JitError : std::runtime_error {
    explicit JitError(const std::string& message)
        : std::runtime_error(message)
    {
    }
    virtual const char* python_name() const noexcept { return "JitError"; }
};

// Pinned environment variable names (jit.HOST_*_ENVIRONMENT_VARIABLE).
inline constexpr std::string_view host_target_environment_variable =
    "SYMMETRIX_JIT_HOST_TARGET";
inline constexpr std::string_view host_flags_environment_variable =
    "SYMMETRIX_JIT_HOST_FLAGS";
inline constexpr std::string_view host_fp_mode_environment_variable =
    "SYMMETRIX_JIT_HOST_FP_MODE";

// Pinned host-policy identity schema (jit.HostJitPolicy.identity).
inline constexpr std::string_view host_policy_schema =
    "symmetrix.jit.host-policy/2";

// Python: jit._compiler_argv. `cxx` is CXX's string form (shlex-split),
// `command` is an already-split argument vector (a path-like CXX is a
// one-element vector, an argument sequence passes through), and neither means
// the ambient CXX/"c++". Throws JitError on an empty command.
std::vector<std::string> compiler_argv(
    const std::optional<std::string>& cxx,
    const std::optional<std::vector<std::string>>& command = std::nullopt);

// Compiler probes and builds ignore ambient include paths.
std::optional<std::vector<std::string>> sanitized_host_cxx_environment(
    std::vector<std::string>* diagnostics);

struct CompilerIdentity {
    std::vector<std::string> command; // resolved, argv[0]-first
    nlohmann::json identity;          // cache-key compiler identity object
};

// Python: jit.probe_compiler_identity. Resolves through PATH, queries
// --version, and reports command/resolved_executable/version/size/mtime_ns.
// `command` overrides argv resolution when the caller already split CXX.
CompilerIdentity probe_compiler_identity(
    const std::optional<std::string>& cxx,
    const std::optional<std::vector<std::string>>& command = std::nullopt,
    double timeout = 10.0);

// Python: jit.detect_cpu_identity. Stable CPU/platform inputs: uname-derived
// system/machine/processor, pointer bits, byte order, and the first
// /proc/cpuinfo processor block's wanted keys (flags/Features sorted-unique).
nlohmann::json detect_cpu_identity();

struct HostJitPolicy {
    std::string requested;
    std::string selected;
    // Python: jit._host_jit_effective_target(flags) — the canonical ISA
    // namespace the resolved flags actually require.
    std::string effective_target;
    std::vector<std::string> flags;
    std::vector<std::string> diagnostics;

    // jit.HostJitPolicy.identity
    nlohmann::json identity() const;
};

// One compiler-free CPU source candidate. Resolution enumerates candidates
// without probing a compiler; probes happen only after requested/package/cache
// misses. `portability` is the semantic "portable"/"nonportable" tag:
//   portable    = the supported x86-64-v3 baseline, no local CPU identity
//   nonportable = -march=native or any other architecture-specific target
// The tag is part of the generated-source identity even when two targets
// happen to produce similar machine code.
struct HostPolicyCandidate {
    std::string requested;
    std::string selected;
    std::string effective_target;
    std::vector<std::string> flags;
    std::string portability;
    std::string schema = std::string(host_policy_schema);

    nlohmann::json identity() const;
};

// Semantic portability tag of one resolved host-policy identity JSON:
// "portable" exactly for the supported x86-64-v3 baseline (selected portable,
// or explicit flags / target:x86-64-v3 whose effective target is that
// baseline), "nonportable" otherwise. CUDA identities have no tag and callers
// must not ask.
std::string host_policy_portability(const nlohmann::json& identity);

// Compiler-free candidate order. `target`/`flags` override the ambient
// environment when engaged (nullopt reads the pinned environment variables).
// Host automatic policy returns native then portable (the portable candidate
// is skipped when the host lacks the baseline). Explicit native, portable,
// target:<isa>, and explicit flags return exactly one candidate. Throws
// JitError for unverifiable spellings and unsupported explicit targets.
std::vector<HostPolicyCandidate> host_policy_candidates(
    const std::optional<std::string>& target = std::nullopt,
    const std::optional<std::string>& flags = std::nullopt);

// Python: jit.resolve_host_jit_policy. `target`/`flags` override the ambient
// environment when engaged (nullopt reads SYMMETRIX_JIT_HOST_TARGET /
// SYMMETRIX_JIT_HOST_FLAGS); `flags` is the string form (shlex-split).
HostJitPolicy resolve_host_jit_policy(
    const std::vector<std::string>& compiler_command,
    const std::optional<std::string>& target = std::nullopt,
    const std::optional<std::string>& flags = std::nullopt,
    double probe_timeout = 30.0);

// Python: jit._host_jit_effective_target. Canonical identity of the ISA one
// flag list requires: an ISA-level or -march=native namespace, the
// CPU-identity digest for -march=native / -mtune=native, and a full
// flags-sha256 suffix whenever mtune or per-feature switches narrow it.
// Throws JitError for an unverifiable target or feature spelling.
std::string host_jit_effective_target(const std::vector<std::string>& flags);

// Python: jit._host_fp_flags — the (mode, flags) pair selected by
// SYMMETRIX_JIT_HOST_FP_MODE.
std::pair<std::string, std::vector<std::string>> host_fp_flags();

// Python: jit._has_host_target_arguments / jit._has_host_arch_argument. The
// explicit-flags arm prepends "-march=x86-64" when a caller supplies target
// arguments without any architecture selector.
bool has_host_target_arguments(const std::vector<std::string>& flags);
bool has_host_arch_argument(const std::vector<std::string>& flags);

// Python: shlex.join — the diagnostic spelling of an argument vector.
std::string shlex_join(const std::vector<std::string>& arguments);

} // namespace symmetrix::hostpolicy
