#include "jit_host_policy.hpp"

#include "jit_codegen_core.hpp"
#include "jit_process.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

#if defined(_WIN32)
// The native prepare path is a POSIX component: it spawns host compilers and
// probes POSIX process/CPU state. On other platforms every entry point still
// answers with the same shapes, but the identity probes report the
// unsupported platform explicitly instead of inventing CPU or compiler data.
#else
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace symmetrix::hostpolicy {

// Python: jit._HOST_CXX_AMBIENT_INCLUDE_VARIABLES. The host compile and its
// flag probes run without these so an ambient include path cannot change what
// a probe or a generated artifact compiles against.
std::optional<std::vector<std::string>> sanitized_host_cxx_environment(
    std::vector<std::string>* diagnostics)
{
    static constexpr std::string_view ambient[] = {
        "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"};
#if defined(_WIN32)
    // Inherit the ambient environment: the native prepare path reports the
    // unsupported platform before any child is spawned.
    (void)diagnostics;
    return std::nullopt;
#else
    std::vector<std::string> environment;
    for (char** entry = process::current_environment();
         entry != nullptr && *entry != nullptr; ++entry) {
        const std::string_view variable(*entry);
        const std::size_t separator = variable.find('=');
        const std::string name(variable.substr(0, separator));
        bool dropped = false;
        for (const auto candidate : ambient) {
            if (name != candidate)
                continue;
            dropped = true;
            if (diagnostics != nullptr)
                diagnostics->push_back(
                    "ignored ambient " + std::string(candidate)
                    + " for deterministic host C++ compilation");
        }
        if (!dropped)
            environment.emplace_back(variable);
    }
    return environment;
#endif
}

namespace {

std::string trim(const std::string& value)
{
    const auto is_space = [](char character) {
        return character == ' ' || character == '\t' || character == '\n'
            || character == '\r' || character == '\v' || character == '\f';
    };
    std::size_t begin = 0;
    std::size_t end = value.size();
    while (begin < end && is_space(value[begin]))
        ++begin;
    while (end > begin && is_space(value[end - 1]))
        --end;
    return value.substr(begin, end - begin);
}

// Python: "\n".join(part.strip() for part in parts if part.strip()). The
// probe/version outputs are joined in (stdout, stderr) order.
std::string join_stripped(const std::vector<std::string>& parts)
{
    std::string joined;
    bool first = true;
    for (const auto& part : parts) {
        const std::string stripped = trim(part);
        if (stripped.empty())
            continue;
        if (!first)
            joined += "\n";
        joined += stripped;
        first = false;
    }
    return joined;
}

// Python: platform.system() / platform.machine() over uname(2). A platform
// without uname reports empty fields, exactly like an unreadable one.
std::string uname_field(int which)
{
#if defined(_WIN32)
    (void)which;
    return "";
#else
    struct utsname name;
    if (::uname(&name) != 0)
        return "";
    switch (which) {
        case 0:
            return name.sysname;
        case 1:
            return name.machine;
        default:
            return name.release;
    }
#endif
}

// Python: Path(executable).stat() size/mtime_ns. POSIX reads the inode
// timestamps Python reads; other platforms fall back to the filesystem
// library so the identity stays well formed.
struct FileIdentity {
    long long size = 0;
    long long mtime_ns = 0;
};

std::optional<FileIdentity> file_identity(const std::string& path)
{
#if defined(_WIN32)
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error)
        return std::nullopt;
    const auto stamp = std::filesystem::last_write_time(path, error);
    if (error)
        return std::nullopt;
    const auto since_epoch =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            stamp.time_since_epoch());
    return FileIdentity{
        static_cast<long long>(size),
        static_cast<long long>(since_epoch.count())};
#else
    struct stat metadata;
    if (::stat(path.c_str(), &metadata) != 0)
        return std::nullopt;
#if defined(__APPLE__)
    const auto& mtime = metadata.st_mtimespec;
#else
    const auto& mtime = metadata.st_mtim;
#endif
    return FileIdentity{
        static_cast<long long>(metadata.st_size),
        static_cast<long long>(mtime.tv_sec) * 1000000000LL
            + static_cast<long long>(mtime.tv_nsec)};
#endif
}

// Python: platform.processor() — `uname -p`, with platform._unknown_as_blank
// mapping ""/"unknown" to "".
std::string platform_processor()
{
    const auto located = process::which("uname");
    if (!located)
        return "";
    const auto completed = process::run(
        {{*located, "-p"}, std::nullopt, std::nullopt, 10.0});
    if (!completed.started || completed.exit_status != 0)
        return "";
    std::string value = trim(completed.stdout_text);
    if (value == "unknown")
        return "";
    return value;
}

// Python: jit._HOST_TARGET = ^[A-Za-z0-9][A-Za-z0-9_.+-]*$ (full match).
bool safe_host_target_literal(const std::string& value)
{
    if (value.empty())
        return false;
    const auto is_alnum = [](char character) {
        return (character >= 'A' && character <= 'Z')
            || (character >= 'a' && character <= 'z')
            || (character >= '0' && character <= '9');
    };
    if (!is_alnum(value.front()))
        return false;
    return std::all_of(value.begin() + 1, value.end(), [&](char character) {
        return is_alnum(character) || character == '_' || character == '.'
            || character == '+' || character == '-';
    });
}

std::string lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return value;
}

// Python: jit._parse_host_jit_flags.
std::vector<std::string> parse_host_jit_flags(const std::string& value)
{
    std::vector<std::string> flags;
    try {
        flags = process::shell_split(value);
    } catch (const std::invalid_argument& error) {
        throw JitError(
            std::string(host_flags_environment_variable)
            + " is not a valid argument list: " + error.what());
    }
    if (flags.empty()
        || std::any_of(flags.begin(), flags.end(), [](const std::string& flag) {
               return flag.empty();
           }))
        throw JitError(
            std::string(host_flags_environment_variable)
            + " must not be empty");
    return flags;
}

// The real, symlink-resolved absolute spelling of a path
// (Python: Path(...).resolve()).
std::string resolved_path(const std::string& path)
{
    std::error_code ignored;
    const auto canonical = std::filesystem::weakly_canonical(path, ignored);
    return ignored ? path : canonical.string();
}

// x86-64 microarchitecture level feature tables (jit._X86_64_V3_FEATURES,
// _X86_64_V2_FEATURES, _X86_64_V4_FEATURES, _X86_64_LEVEL_FEATURES). The
// order of each required list is the order the diagnostic reports.
using RequiredFeatures =
    std::vector<std::pair<std::string, std::vector<std::string>>>;

const RequiredFeatures& x86_64_v3_features()
{
    static const RequiredFeatures features = {
        {"avx", {"avx"}},
        {"avx2", {"avx2"}},
        {"bmi1", {"bmi1"}},
        {"bmi2", {"bmi2"}},
        {"cmpxchg16b", {"cx16", "cmpxchg16b"}},
        {"f16c", {"f16c"}},
        {"fma", {"fma"}},
        {"lahf_sahf", {"lahf_lm", "lahf_sahf"}},
        {"lzcnt", {"lzcnt", "abm"}},
        {"movbe", {"movbe"}},
        {"popcnt", {"popcnt"}},
        {"sse3", {"sse3", "pni"}},
        {"ssse3", {"ssse3"}},
        {"sse4.1", {"sse4_1", "sse4.1"}},
        {"sse4.2", {"sse4_2", "sse4.2"}},
        {"xsave", {"xsave"}},
    };
    return features;
}

const RequiredFeatures& x86_64_v2_features()
{
    static const RequiredFeatures features = {
        {"cmpxchg16b", {"cx16", "cmpxchg16b"}},
        {"lahf_sahf", {"lahf_lm", "lahf_sahf"}},
        {"popcnt", {"popcnt"}},
        {"sse3", {"sse3", "pni"}},
        {"ssse3", {"ssse3"}},
        {"sse4.1", {"sse4_1", "sse4.1"}},
        {"sse4.2", {"sse4_2", "sse4.2"}},
    };
    return features;
}

const RequiredFeatures& x86_64_v4_features()
{
    static const RequiredFeatures features = [] {
        RequiredFeatures extended = x86_64_v3_features();
        for (const char* name :
             {"avx512bw", "avx512cd", "avx512dq", "avx512f", "avx512vl"})
            extended.push_back({name, {name}});
        return extended;
    }();
    return features;
}

// Python: _X86_64_LEVEL_FEATURES (level name -> required feature table).
const RequiredFeatures* level_features(const std::string& level)
{
    static const RequiredFeatures empty = {};
    if (level == "x86-64")
        return &empty;
    if (level == "x86-64-v2")
        return &x86_64_v2_features();
    if (level == "x86-64-v3")
        return &x86_64_v3_features();
    if (level == "x86-64-v4")
        return &x86_64_v4_features();
    return nullptr;
}

// Python: _X86_64_COMPILER_FEATURES — every accepted compiler spelling of a
// canonical feature name.
const std::map<std::string, std::string>& x86_64_compiler_features()
{
    static const std::map<std::string, std::string> features = [] {
        std::map<std::string, std::string> table;
        for (const auto& [name, aliases] : x86_64_v4_features()) {
            table[name] = name;
            for (const auto& alias : aliases)
                table[alias] = name;
        }
        table["bmi"] = "bmi1";
        table["lahf-sahf"] = "lahf_sahf";
        table["lahf_sahf"] = "lahf_sahf";
        return table;
    }();
    return features;
}

// Python: jit._canonical_x86_compiler_feature.
std::string canonical_x86_compiler_feature(
    std::string value, const std::string& argument)
{
    std::replace(value.begin(), value.end(), '_', '-');
    const auto& table = x86_64_compiler_features();
    const auto found = table.find(value);
    if (found == table.end())
        throw JitError(
            "host JIT flag '" + argument
            + "' has an unknown or unverifiable required ISA");
    return found->second;
}

struct TargetOptions {
    std::optional<std::string> march;
    std::optional<std::string> mtune;
    // Canonical feature name -> enabled. std::map keeps the sorted order the
    // canonical identity renders.
    std::map<std::string, bool> features;
};

// Python: jit._host_target_options. Every Clang/GCC spelling of an
// architecture, tuning target, or feature switch is folded into the one
// canonical (march, mtune, features) triple the effective target hashes.
// Unverifiable spellings are rejected instead of ignored: a flag the native
// identity cannot name must not reach a cache key.
TargetOptions host_target_options(const std::vector<std::string>& flags)
{
    std::vector<std::string> lowered;
    lowered.reserve(flags.size());
    for (const auto& flag : flags)
        lowered.push_back(lower(flag));

    TargetOptions options;
    const auto apply_clang_option = [&options](
                                        const std::string& option,
                                        const std::string& value) {
        if (option == "-target-cpu") {
            options.march = value;
            return;
        }
        if (value.size() < 2 || (value.front() != '+' && value.front() != '-'))
            throw JitError(
                "host JIT Clang target feature '" + value + "' is malformed");
        const std::string feature =
            canonical_x86_compiler_feature(value.substr(1), value);
        options.features[feature] = value.front() == '+';
    };

    std::size_t index = 0;
    while (index < lowered.size()) {
        const std::string& flag = lowered[index];
        if (flag.rfind("-march=", 0) == 0) {
            options.march = flag.substr(7);
        } else if (flag.rfind("-mtune=", 0) == 0) {
            options.mtune = flag.substr(7);
        } else if (flag.rfind("-m", 0) == 0) {
            const bool disabled = flag.rfind("-mno-", 0) == 0;
            const std::string spelling =
                flag.substr(disabled ? 5 : 2);
            const std::string feature =
                canonical_x86_compiler_feature(spelling, flag);
            options.features[feature] = !disabled;
        } else if (
            flag.rfind("--target=", 0) == 0 || flag == "--target"
            || flag == "-target" || flag == "-arch") {
            throw JitError(
                "host JIT flag '" + flag
                + "' has an unknown or unverifiable target architecture");
        } else if (flag == "-xclang" && index + 1 < lowered.size()) {
            const std::string& option = lowered[index + 1];
            if (option == "-target-feature" || option == "-target-cpu") {
                if (index + 3 >= lowered.size()
                    || lowered[index + 2] != "-xclang")
                    throw JitError(
                        "host JIT Clang option '" + option
                        + "' is incomplete");
                apply_clang_option(option, lowered[index + 3]);
                index += 3;
            } else if (option.rfind("-target-", 0) == 0) {
                throw JitError(
                    "host JIT Clang option '" + option
                    + "' has an unknown or unverifiable target architecture");
            }
        } else if (
            flag == "-xclang=-target-feature" || flag == "-xclang=-target-cpu") {
            if (index + 1 >= lowered.size()
                || lowered[index + 1].rfind("-xclang=", 0) != 0)
                throw JitError(
                    "host JIT Clang option '" + flag + "' is incomplete");
            apply_clang_option(
                flag.substr(8), lowered[index + 1].substr(8));
            index += 1;
        } else if (flag == "-target-feature" || flag == "-target-cpu") {
            if (index + 1 >= lowered.size())
                throw JitError(
                    "host JIT Clang option '" + flag + "' is incomplete");
            apply_clang_option(flag, lowered[index + 1]);
            index += 1;
        } else if (flag.rfind("-xclang=-target-", 0) == 0) {
            throw JitError(
                "host JIT Clang option '" + flag
                + "' has an unknown or unverifiable target architecture");
        }
        ++index;
    }
    return options;
}

} // namespace

bool has_host_target_arguments(const std::vector<std::string>& flags)
{
    std::vector<std::string> lowered;
    lowered.reserve(flags.size());
    for (const auto& flag : flags)
        lowered.push_back(lower(flag));
    for (std::size_t index = 0; index < lowered.size(); ++index) {
        const std::string& flag = lowered[index];
        if (flag.rfind("-m", 0) == 0 || flag.rfind("--target=", 0) == 0
            || flag == "--target" || flag == "-target" || flag == "-arch")
            return true;
        if (flag == "-target-feature" || flag == "-target-cpu"
            || flag.rfind("-xclang=-target-feature", 0) == 0
            || flag.rfind("-xclang=-target-cpu", 0) == 0)
            return true;
        if (flag == "-xclang" && index + 1 < lowered.size()
            && (lowered[index + 1] == "-target-feature"
                || lowered[index + 1] == "-target-cpu"))
            return true;
    }
    return false;
}

bool has_host_arch_argument(const std::vector<std::string>& flags)
{
    std::vector<std::string> lowered;
    lowered.reserve(flags.size());
    for (const auto& flag : flags)
        lowered.push_back(lower(flag));
    for (std::size_t index = 0; index < lowered.size(); ++index) {
        const std::string& flag = lowered[index];
        if (flag.rfind("-march=", 0) == 0)
            return true;
        if (flag == "-target-cpu" || flag == "-xclang=-target-cpu")
            return true;
        if (flag == "-xclang" && index + 1 < lowered.size()
            && lowered[index + 1] == "-target-cpu")
            return true;
    }
    return false;
}

std::string host_jit_effective_target(const std::vector<std::string>& flags)
{
    const TargetOptions options = host_target_options(flags);
    std::vector<std::string> positive_features;
    for (const auto& [name, enabled] : options.features)
        if (enabled)
            positive_features.push_back(name);
    const auto requirements =
        [&positive_features](const std::vector<std::string>& selected) {
            if (selected.empty())
                return std::string();
            std::string text = "-requires-";
            for (std::size_t index = 0; index < selected.size(); ++index) {
                if (index != 0)
                    text += "+";
                text += selected[index];
            }
            return text;
        };

    if (options.march && *options.march != "native"
        && level_features(*options.march) == nullptr)
        throw JitError(
            "host JIT target '" + *options.march
            + "' has an unknown or unverifiable ISA");

    nlohmann::json canonical_options;
    canonical_options["features"] = nlohmann::json::object();
    for (const auto& [name, enabled] : options.features)
        canonical_options["features"][name] = enabled;
    canonical_options["march"] = options.march
        ? nlohmann::json(*options.march)
        : nlohmann::json();
    canonical_options["mtune"] = options.mtune
        ? nlohmann::json(*options.mtune)
        : nlohmann::json();
    const std::string flags_digest =
        codegen::sha256_hex(codegen::canonical_json(canonical_options));

    const bool native_march = options.march && *options.march == "native";
    const bool native_mtune = options.mtune && *options.mtune == "native";
    if (native_march || native_mtune) {
        const std::string base =
            "host-native-sha256-"
            + codegen::sha256_hex(codegen::canonical_json(detect_cpu_identity()));
        if (native_march && !options.mtune && options.features.empty())
            return base;
        return base + requirements(positive_features) + "-flags-sha256-"
            + flags_digest;
    }
    if (options.march) {
        const std::string base = "host-isa-" + *options.march;
        if (!options.mtune && options.features.empty())
            return base;
        const RequiredFeatures* level = level_features(*options.march);
        std::vector<std::string> level_names;
        for (const auto& [name, aliases] : *level)
            level_names.push_back(name);
        std::vector<std::string> extra;
        for (const auto& feature : positive_features) {
            if (std::find(level_names.begin(), level_names.end(), feature)
                == level_names.end())
                extra.push_back(feature);
        }
        return base + requirements(extra) + "-flags-sha256-" + flags_digest;
    }
    if (options.mtune || !options.features.empty())
        return "host-isa-x86-64" + requirements(positive_features)
            + "-flags-sha256-" + flags_digest;

    nlohmann::json payload;
    payload["flags"] = flags;
    for (const auto& flag : flags) {
        if (flag == "-march=native" || flag == "-mcpu=native"
            || flag == "-mtune=native") {
            payload["cpu"] = detect_cpu_identity();
            break;
        }
    }
    return "host-sha256-"
        + codegen::sha256_hex(codegen::canonical_json(payload));
}

std::string shlex_join(const std::vector<std::string>& arguments)
{
    std::string joined;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        if (index != 0)
            joined += " ";
        const std::string& argument = arguments[index];
        const bool plain =
            !argument.empty()
            && std::all_of(
                argument.begin(), argument.end(), [](char character) {
                    const bool alnum = (character >= 'A' && character <= 'Z')
                        || (character >= 'a' && character <= 'z')
                        || (character >= '0' && character <= '9');
                    return alnum
                        || std::string_view("@%+=:,./-_").find(character)
                            != std::string_view::npos;
                });
        if (plain) {
            joined += argument;
            continue;
        }
        joined += "'";
        for (const char character : argument) {
            if (character == '\'')
                joined += "'\"'\"'";
            else
                joined += character;
        }
        joined += "'";
    }
    return joined;
}

std::vector<std::string> compiler_argv(
    const std::optional<std::string>& cxx,
    const std::optional<std::vector<std::string>>& command)
{
    std::vector<std::string> selected;
    if (command) {
        selected = *command;
    } else {
        std::string text;
        if (cxx.has_value()) {
            text = *cxx;
        } else {
            const char* ambient = std::getenv("CXX");
            text = (ambient != nullptr && *ambient != '\0') ? ambient : "c++";
        }
        try {
            selected = process::shell_split(text);
        } catch (const std::invalid_argument& error) {
            throw JitError(
                std::string("CXX is not a valid argument list: ")
                + error.what());
        }
    }
    if (selected.empty()
        || std::any_of(selected.begin(), selected.end(), [](const std::string& part) {
               return part.empty();
           }))
        throw JitError("CXX does not name a compiler command");
    return selected;
}

CompilerIdentity probe_compiler_identity(
    const std::optional<std::string>& cxx,
    const std::optional<std::vector<std::string>>& command, double timeout)
{
    std::vector<std::string> unresolved = compiler_argv(cxx, command);
    if (unresolved.empty())
        throw JitError("CXX does not name a compiler command");

    std::optional<std::string> executable = process::which(unresolved.front());
    if (!executable.has_value()) {
        // Python expands a literal path when PATH lookup misses.
        std::string expanded = unresolved.front();
        if (expanded.rfind("~/", 0) == 0) {
            const char* home = std::getenv("HOME");
            if (home != nullptr)
                expanded = std::string(home) + expanded.substr(1);
        }
        if (std::filesystem::is_regular_file(expanded))
            executable = resolved_path(expanded);
    }
    if (!executable.has_value())
        throw JitError(
            "CXX compiler executable was not found: " + unresolved.front());

    std::vector<std::string> resolved_command = {*executable};
    resolved_command.insert(
        resolved_command.end(), unresolved.begin() + 1, unresolved.end());

    std::vector<std::string> version_command = resolved_command;
    version_command.push_back("--version");
    const auto completed =
        process::run({version_command, std::nullopt, std::nullopt, timeout});
    if (!completed.started || completed.timed_out)
        throw JitError(
            "could not query CXX compiler identity: "
            + (completed.timed_out ? std::string("timed out")
                                   : completed.error));
    const std::string version =
        join_stripped({completed.stdout_text, completed.stderr_text});
    if (completed.exit_status != 0)
        throw JitError(
            "CXX --version exited with "
            + std::to_string(completed.exit_status) + ": " + version);

    const auto metadata = file_identity(*executable);
    if (!metadata.has_value())
        throw JitError("could not stat the CXX compiler: " + *executable);

    CompilerIdentity identity;
    identity.command = resolved_command;
    identity.identity = {
        {"command", resolved_command},
        {"resolved_executable", resolved_path(*executable)},
        {"version", version},
        {"size", metadata->size},
        {"mtime_ns", metadata->mtime_ns}};
    return identity;
}

nlohmann::json detect_cpu_identity()
{
    nlohmann::json identity = {
        {"system", uname_field(0)},
        {"machine", uname_field(1)},
        {"processor", platform_processor()},
        {"pointer_bits", static_cast<long long>(8 * sizeof(void*))},
        {"byteorder",
         [] {
             const std::uint16_t probe = 1;
             return *reinterpret_cast<const unsigned char*>(&probe) == 1
                 ? "little"
                 : "big";
         }()}};

    const std::filesystem::path cpuinfo = "/proc/cpuinfo";
    if (std::filesystem::is_regular_file(cpuinfo)) {
        const std::set<std::string> wanted = {
            "vendor_id", "cpu family", "model", "model name", "stepping",
            "flags", "Features"};
        nlohmann::json first_processor = nlohmann::json::object();
        // Narrow bytes keep the stream openable on every platform; the file
        // only exists where the kernel exposes it.
        std::ifstream stream(cpuinfo.string());
        std::string line;
        while (std::getline(stream, line)) {
            if (trim(line).empty())
                break;
            const std::size_t separator = line.find(':');
            if (separator == std::string::npos)
                continue;
            const std::string key = trim(line.substr(0, separator));
            if (wanted.find(key) == wanted.end())
                continue;
            const std::string raw = trim(line.substr(separator + 1));
            if (key == "flags" || key == "Features") {
                std::set<std::string> unique;
                std::size_t begin = 0;
                while (begin <= raw.size()) {
                    std::size_t end = raw.find_first_of(" \t\n\r\v\f", begin);
                    if (end == std::string::npos)
                        end = raw.size();
                    if (end > begin)
                        unique.insert(raw.substr(begin, end - begin));
                    if (end == raw.size())
                        break;
                    begin = end + 1;
                    while (begin < raw.size()
                           && std::isspace(
                                  static_cast<unsigned char>(raw[begin])))
                        ++begin;
                }
                first_processor[key] =
                    std::vector<std::string>(unique.begin(), unique.end());
            } else {
                first_processor[key] = raw;
            }
        }
        if (!first_processor.empty())
            identity["cpuinfo"] = std::move(first_processor);
    }
    // Python emits the object in insertion order of the literal; the cache
    // key is canonical JSON (sorted), so ordering here is diagnostic only.
    return identity;
}

std::pair<std::string, std::vector<std::string>> host_fp_flags()
{
    const char* raw = std::getenv(
        std::string(host_fp_mode_environment_variable).c_str());
    std::string mode = raw == nullptr ? std::string("fast") : lower(raw);
    if (mode == "fast")
        return {mode, {"-ffast-math"}};
    if (mode == "ieee")
        return {mode, {"-fno-fast-math", "-ffp-contract=off"}};
    throw JitError(
        std::string(host_fp_mode_environment_variable)
        + " must be 'fast' or 'ieee'");
}

nlohmann::json HostJitPolicy::identity() const
{
    return {
        {"schema", std::string(host_policy_schema)},
        {"requested", requested},
        {"selected", selected},
        {"effective_target", effective_target},
        {"flags", flags}};
}

nlohmann::json HostPolicyCandidate::identity() const
{
    return {
        {"schema", schema},
        {"requested", requested},
        {"selected", selected},
        {"effective_target", effective_target},
        {"flags", flags}};
}

std::string host_policy_portability(const nlohmann::json& identity)
{
    if (!identity.is_object())
        return "nonportable";
    const std::string selected = identity.value("selected", std::string());
    const std::string effective =
        identity.value("effective_target", std::string());
    if (selected == "portable")
        return "portable";
    if ((selected == "explicit-flags" || selected.rfind("target:", 0) == 0)
        && effective == "host-isa-x86-64-v3")
        return "portable";
    return "nonportable";
}

namespace {

// Python: jit._require_x86_64_host over detect_cpu_identity.
void require_x86_64_host(const std::string& isa)
{
    const RequiredFeatures* level = level_features(isa);
    if (level == nullptr)
        throw JitError(
            "active host cannot verify unknown required ISA '" + isa + "'");
    const nlohmann::json identity = detect_cpu_identity();
    const std::string machine = lower(identity.value("machine", std::string()));
    if (machine != "x86_64" && machine != "amd64")
        throw JitError(
            "host JIT target requires an " + isa + " CPU; detected "
            "architecture '"
            + (machine.empty() ? std::string("unknown") : machine) + "'");

    std::set<std::string> features;
    if (identity.contains("cpuinfo") && identity["cpuinfo"].is_object()) {
        const auto& cpuinfo = identity["cpuinfo"];
        if (cpuinfo.contains("flags") && cpuinfo["flags"].is_array())
            for (const auto& feature : cpuinfo["flags"])
                features.insert(lower(feature.get<std::string>()));
    }
    if (!level->empty() && features.empty())
        throw JitError(
            "host JIT target could not verify " + isa + " CPU features");
    std::string missing;
    for (const auto& [name, aliases] : *level) {
        bool present = false;
        for (const auto& alias : aliases)
            if (features.find(alias) != features.end())
                present = true;
        if (present)
            continue;
        if (!missing.empty())
            missing += ", ";
        missing += name;
    }
    if (!missing.empty())
        throw JitError(
            "host JIT target requires " + isa + "; missing CPU features: "
            + missing);
}

// Mirror jit._hygon_native_flags. GCC may infer i386 for Hygon, while
// -march=znver1 would enable instructions the C86 need not support.
std::vector<std::string> hygon_native_flags()
{
    const auto identity = detect_cpu_identity();
    if (!identity.contains("cpuinfo"))
        return {};
    const auto& cpu = identity.at("cpuinfo");
    if (cpu.value("vendor_id", "") != "HygonGenuine"
        || cpu.value("cpu family", "") != "24")
        return {};
    try {
        require_x86_64_host("x86-64-v3");
    } catch (const JitError&) {
        return {};
    }
    return {"-march=x86-64-v3", "-mtune=znver1"};
}

// Python: jit._probe_host_compiler_flags. The probe compiles the same trivial
// translation unit with the sanitized host environment the real compile uses.
std::pair<bool, std::string> probe_host_compiler_flags(
    const std::vector<std::string>& compiler_command,
    const std::vector<std::string>& flags, double timeout)
{
    std::vector<std::string> command = compiler_command;
    command.emplace_back("-std=c++20");
    command.emplace_back("-Werror");
    command.insert(command.end(), flags.begin(), flags.end());
    command.emplace_back("-x");
    command.emplace_back("c++");
    command.emplace_back("-fsyntax-only");
    command.emplace_back("-");
    const auto completed = process::run(
        {command, std::string("int main() { return 0; }\n"),
         sanitized_host_cxx_environment(nullptr), timeout});
    if (!completed.started || completed.timed_out)
        throw JitError(
            "could not probe host JIT compiler flags: "
            + (completed.timed_out ? std::string("timed out")
                                   : completed.error));
    return {completed.exit_status == 0,
            join_stripped({completed.stdout_text, completed.stderr_text})};
}

} // namespace

HostJitPolicy resolve_host_jit_policy(
    const std::vector<std::string>& compiler_command,
    const std::optional<std::string>& target,
    const std::optional<std::string>& flags, double probe_timeout)
{
    std::string requested = "automatic";
    if (target.has_value()) {
        requested = *target;
    } else {
        const char* ambient = std::getenv(
            std::string(host_target_environment_variable).c_str());
        if (ambient != nullptr)
            requested = ambient;
    }

    std::optional<std::string> explicit_flags = flags;
    if (!explicit_flags.has_value()) {
        const char* ambient = std::getenv(
            std::string(host_flags_environment_variable).c_str());
        if (ambient != nullptr)
            explicit_flags = std::string(ambient);
    }
    if (explicit_flags.has_value()) {
        HostJitPolicy policy;
        policy.requested = requested;
        policy.selected = "explicit-flags";
        policy.flags = parse_host_jit_flags(*explicit_flags);
        // jit.py: a caller's target arguments without any architecture
        // selector are completed to the baseline x86-64 ISA so the effective
        // target names a real requirement.
        if (has_host_target_arguments(policy.flags)
            && !has_host_arch_argument(policy.flags))
            policy.flags.insert(policy.flags.begin(), "-march=x86-64");
        policy.effective_target = host_jit_effective_target(policy.flags);
        policy.diagnostics = {
            "host JIT policy: explicit-flags (target request: " + requested
                + ")",
            "host JIT flags: " + shlex_join(policy.flags)};
        return policy;
    }

    const auto [fp_mode, fp_flags] = host_fp_flags();
    static const std::vector<std::string> portable_arch_flags = {
        "-march=x86-64-v3"};

    HostJitPolicy policy;
    policy.requested = requested;
    std::vector<std::string> selected_flags;
    std::optional<std::string> native_probe_diagnostic;

    if (requested == "portable") {
        require_x86_64_host("x86-64-v3");
        policy.selected = "portable";
        selected_flags = fp_flags;
        selected_flags.insert(
            selected_flags.end(), portable_arch_flags.begin(),
            portable_arch_flags.end());
        const auto [accepted, diagnostic] = probe_host_compiler_flags(
            compiler_command, selected_flags, probe_timeout);
        if (!accepted)
            throw JitError(
                "host JIT portable x86-64-v3 target probe failed"
                + (diagnostic.empty() ? std::string() : ": " + diagnostic));
    } else if (requested == "automatic" || requested == "native") {
        selected_flags = fp_flags;
        selected_flags.push_back("-march=native");
        auto [accepted, diagnostic] = probe_host_compiler_flags(
            compiler_command, selected_flags, probe_timeout);
        if (!accepted) {
            const auto arch = hygon_native_flags();
            if (!arch.empty()) {
                auto tuned = fp_flags;
                tuned.insert(tuned.end(), arch.begin(), arch.end());
                accepted = probe_host_compiler_flags(
                    compiler_command, tuned, probe_timeout).first;
                if (accepted)
                    selected_flags = std::move(tuned);
            }
        }
        if (!accepted) {
            if (requested == "native")
                throw JitError(
                    "host JIT native target probe failed"
                    + (diagnostic.empty() ? std::string()
                                          : ": " + diagnostic));
            native_probe_diagnostic = diagnostic;
            require_x86_64_host("x86-64-v3");
            policy.selected = "portable";
            selected_flags = fp_flags;
            selected_flags.insert(
                selected_flags.end(), portable_arch_flags.begin(),
                portable_arch_flags.end());
            const auto [portable_accepted, portable_diagnostic] =
                probe_host_compiler_flags(
                    compiler_command, selected_flags, probe_timeout);
            if (!portable_accepted)
                throw JitError(
                    "host JIT automatic policy rejected both -march=native "
                    "and the portable x86-64-v3 target"
                    + (portable_diagnostic.empty()
                           ? std::string()
                           : ": " + portable_diagnostic));
        } else {
            policy.selected = "native";
        }
    } else if (safe_host_target_literal(requested)) {
        policy.selected = "target:" + requested;
        selected_flags = fp_flags;
        selected_flags.push_back("-march=" + requested);
        const auto [accepted, diagnostic] = probe_host_compiler_flags(
            compiler_command, selected_flags, probe_timeout);
        if (!accepted)
            throw JitError(
                "host JIT target '" + requested + "' probe failed"
                + (diagnostic.empty() ? std::string() : ": " + diagnostic));
    } else {
        throw JitError(
            std::string(host_target_environment_variable)
            + " must be automatic, native, portable, or a safe compiler "
              "target name");
    }

    policy.flags = selected_flags;
    policy.effective_target = host_jit_effective_target(policy.flags);
    policy.diagnostics = {
        "host JIT policy: " + requested + " -> " + policy.selected,
        "host JIT floating-point mode: " + fp_mode};
    if (policy.selected == "native" && selected_flags.back() == "-mtune=znver1")
        policy.diagnostics.push_back(
            "host JIT -march=native probe failed, using Hygon C86 tuning");
    if (requested == "automatic" && policy.selected == "portable") {
        std::string message =
            "host JIT -march=native probe was rejected; using portable "
            "x86-64-v3 target";
        if (native_probe_diagnostic.has_value()
            && !native_probe_diagnostic->empty())
            message += ": " + *native_probe_diagnostic;
        policy.diagnostics.push_back(message);
    }
    policy.diagnostics.push_back(
        "host JIT flags: " + shlex_join(policy.flags));
    return policy;
}

namespace {

HostPolicyCandidate portable_candidate(
    const std::string& requested, const std::vector<std::string>& fp_flags)
{
    HostPolicyCandidate candidate;
    candidate.requested = requested;
    candidate.selected = "portable";
    candidate.flags = fp_flags;
    candidate.flags.push_back("-march=x86-64-v3");
    candidate.effective_target =
        host_jit_effective_target(candidate.flags);
    candidate.portability = "portable";
    return candidate;
}

bool host_supports_portable_baseline()
{
    try {
        require_x86_64_host("x86-64-v3");
        return true;
    } catch (const JitError&) {
        return false;
    }
}

std::string candidate_portability(const std::string& effective_target)
{
    return effective_target == "host-isa-x86-64-v3" ? "portable"
                                                    : "nonportable";
}

} // namespace

std::vector<HostPolicyCandidate> host_policy_candidates(
    const std::optional<std::string>& target,
    const std::optional<std::string>& flags)
{
    std::string requested = "automatic";
    if (target.has_value()) {
        requested = *target;
    } else {
        const char* ambient = std::getenv(
            std::string(host_target_environment_variable).c_str());
        if (ambient != nullptr)
            requested = ambient;
    }

    std::optional<std::string> explicit_flags = flags;
    if (!explicit_flags.has_value()) {
        const char* ambient = std::getenv(
            std::string(host_flags_environment_variable).c_str());
        if (ambient != nullptr)
            explicit_flags = std::string(ambient);
    }
    std::vector<HostPolicyCandidate> candidates;
    if (explicit_flags.has_value()) {
        // Explicit flags are exactly one candidate; their effective target
        // decides the semantic tag. No compiler probe happens here.
        HostPolicyCandidate candidate;
        candidate.requested = requested;
        candidate.selected = "explicit-flags";
        candidate.flags = parse_host_jit_flags(*explicit_flags);
        if (has_host_target_arguments(candidate.flags)
            && !has_host_arch_argument(candidate.flags))
            candidate.flags.insert(candidate.flags.begin(), "-march=x86-64");
        candidate.effective_target =
            host_jit_effective_target(candidate.flags);
        candidate.portability = candidate_portability(
            candidate.effective_target);
        candidates.push_back(std::move(candidate));
        return candidates;
    }

    const auto [fp_mode, fp_flags] = host_fp_flags();
    (void)fp_mode;
    if (requested == "portable") {
        require_x86_64_host("x86-64-v3");
        candidates.push_back(portable_candidate(requested, fp_flags));
        return candidates;
    }
    if (requested == "native" || requested == "automatic") {
        auto add_native = [&](const std::vector<std::string>& arch) {
            HostPolicyCandidate candidate;
            candidate.requested = requested;
            candidate.selected = "native";
            candidate.flags = fp_flags;
            candidate.flags.insert(candidate.flags.end(), arch.begin(), arch.end());
            candidate.effective_target = host_jit_effective_target(candidate.flags);
            candidate.portability = "nonportable";
            candidates.push_back(std::move(candidate));
        };
        add_native({"-march=native"});
        const auto tuned = hygon_native_flags();
        if (!tuned.empty())
            add_native(tuned);
        if (requested == "automatic" && host_supports_portable_baseline())
            candidates.push_back(portable_candidate(requested, fp_flags));
        return candidates;
    }
    if (requested.rfind("target:", 0) == 0)
        throw JitError(
            std::string(host_target_environment_variable)
            + " must name the target as a bare ISA literal, not '"
            + requested + "'");
    if (safe_host_target_literal(requested)) {
        HostPolicyCandidate candidate;
        candidate.requested = requested;
        candidate.selected = "target:" + requested;
        candidate.flags = fp_flags;
        candidate.flags.push_back("-march=" + requested);
        candidate.effective_target =
            host_jit_effective_target(candidate.flags);
        candidate.portability = candidate_portability(
            candidate.effective_target);
        if (candidate.portability == "portable")
            require_x86_64_host("x86-64-v3");
        candidates.push_back(std::move(candidate));
        return candidates;
    }
    throw JitError(
        std::string(host_target_environment_variable)
        + " must be automatic, native, portable, or a safe compiler "
          "target name");
}

} // namespace symmetrix::hostpolicy
