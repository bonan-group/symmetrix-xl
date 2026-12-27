#include "jit_hiprtc.hpp"

#include "hip_target_capabilities.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if __has_include(<Kokkos_Macros.hpp>)
#include <Kokkos_Macros.hpp>
#endif

namespace symmetrix::execution {
namespace {

bool is_ident_char(char ch) noexcept
{
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
        || (ch >= '0' && ch <= '9') || ch == '_';
}

bool is_ascii_space(char ch) noexcept
{
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'
        || ch == '\f' || ch == '\v';
}

bool read_msgpack_uint(
    const std::vector<std::uint8_t>& code, std::size_t pos,
    std::uint64_t& value) noexcept
{
    if (pos >= code.size())
        return false;
    const std::uint8_t tag = code[pos];
    if (tag <= 0x7fu) {
        value = tag;
        return true;
    }
    if (tag == 0xccu) {
        if (pos + 1u >= code.size())
            return false;
        value = code[pos + 1u];
        return true;
    }
    if (tag == 0xcdu) {
        if (pos + 2u >= code.size())
            return false;
        value = (static_cast<std::uint64_t>(code[pos + 1u]) << 8u)
            | static_cast<std::uint64_t>(code[pos + 2u]);
        return true;
    }
    if (tag == 0xceu) {
        if (pos + 4u >= code.size())
            return false;
        value = (static_cast<std::uint64_t>(code[pos + 1u]) << 24u)
            | (static_cast<std::uint64_t>(code[pos + 2u]) << 16u)
            | (static_cast<std::uint64_t>(code[pos + 3u]) << 8u)
            | static_cast<std::uint64_t>(code[pos + 4u]);
        return true;
    }
    if (tag == 0xcfu) {
        if (pos + 8u >= code.size())
            return false;
        value = 0;
        for (std::size_t byte = 0; byte < 8u; ++byte)
            value = (value << 8u)
                | static_cast<std::uint64_t>(code[pos + 1u + byte]);
        return true;
    }
    return false;
}

std::uint64_t max_msgpack_uint_for_key(
    const std::vector<std::uint8_t>& code, const std::uint8_t* key,
    std::size_t key_len) noexcept
{
    std::uint64_t maximum = 0;
    if (code.size() <= key_len)
        return maximum;
    const std::size_t limit = code.size() - key_len;
    for (std::size_t pos = 0; pos < limit; ++pos) {
        if (code[pos] == key[0]
            && std::memcmp(code.data() + pos, key, key_len) == 0) {
            std::uint64_t value = 0;
            if (read_msgpack_uint(code, pos + key_len, value))
                maximum = std::max(maximum, value);
        }
    }
    return maximum;
}

bool skip_comment_or_literal(
    std::string_view source, std::size_t& pos, std::string* out)
{
    const std::size_t n = source.size();
    if (pos + 1u < n && source[pos] == '/' && source[pos + 1u] == '/') {
        const std::size_t start = pos;
        pos += 2u;
        while (pos < n && source[pos] != '\n')
            ++pos;
        if (out != nullptr)
            out->append(source.substr(start, pos - start));
        return true;
    }
    if (pos + 1u < n && source[pos] == '/' && source[pos + 1u] == '*') {
        const std::size_t start = pos;
        pos += 2u;
        while (pos + 1u < n
               && !(source[pos] == '*' && source[pos + 1u] == '/'))
            ++pos;
        pos = (pos + 1u < n) ? pos + 2u : n;
        if (out != nullptr)
            out->append(source.substr(start, pos - start));
        return true;
    }
    if (source[pos] == '"' || source[pos] == '\'') {
        const char quote = source[pos];
        const std::size_t start = pos;
        ++pos;
        while (pos < n) {
            if (source[pos] == '\\' && pos + 1u < n) {
                pos += 2u;
                continue;
            }
            if (source[pos] == quote) {
                ++pos;
                break;
            }
            ++pos;
        }
        if (out != nullptr)
            out->append(source.substr(start, pos - start));
        return true;
    }
    return false;
}

}  // namespace

HsacoSpillMetrics hsaco_register_spill_metrics(
    const std::vector<std::uint8_t>& code)
{
    // AMDGPU Code Object v3/v4/v5 embeds kernel metadata as a MsgPack ELF note.
    // MsgPack fixstr prefix is 0xa0 | length:
    //   ".vgpr_spill_count" (17 bytes) -> 0xb1
    //   ".private_segment_fixed_size" (27 bytes) -> 0xbb
    static constexpr std::uint8_t kVgprSpillKey[18] = {
        0xb1, '.', 'v', 'g', 'p', 'r', '_', 's', 'p', 'i', 'l', 'l',
        '_', 'c', 'o', 'u', 'n', 't'};
    static constexpr std::uint8_t kPrivateSegmentKey[28] = {
        0xbb, '.', 'p', 'r', 'i', 'v', 'a', 't', 'e', '_', 's', 'e', 'g', 'm',
        'e', 'n', 't', '_', 'f', 'i', 'x', 'e', 'd', '_', 's', 'i', 'z', 'e'};
    HsacoSpillMetrics metrics;
    metrics.max_vgpr_spill_count = max_msgpack_uint_for_key(
        code, kVgprSpillKey, sizeof(kVgprSpillKey));
    metrics.max_private_segment_bytes = max_msgpack_uint_for_key(
        code, kPrivateSegmentKey, sizeof(kPrivateSegmentKey));
    return metrics;
}

std::pair<std::string, bool> relax_hip_launch_bounds(std::string_view source)
{
    constexpr std::string_view kAttr = "__launch_bounds__";
    std::string out;
    out.reserve(source.size());
    bool changed = false;
    const std::size_t n = source.size();
    std::size_t pos = 0;
    while (pos < n) {
        if (skip_comment_or_literal(source, pos, &out))
            continue;
        if (pos + kAttr.size() <= n
            && source.compare(pos, kAttr.size(), kAttr) == 0
            && (pos == 0 || !is_ident_char(source[pos - 1u]))
            && (pos + kAttr.size() == n
                || !is_ident_char(source[pos + kAttr.size()]))) {
            std::size_t scan = pos + kAttr.size();
            while (scan < n && is_ascii_space(source[scan]))
                ++scan;
            if (scan < n && source[scan] == '(') {
                const std::size_t open_paren = scan;
                std::size_t cur = open_paren + 1u;
                int depth = 1;
                std::size_t first_comma = std::string_view::npos;
                std::size_t close_paren = std::string_view::npos;
                while (cur < n && depth > 0) {
                    if (skip_comment_or_literal(source, cur, nullptr))
                        continue;
                    if (source[cur] == '(') {
                        ++depth;
                    } else if (source[cur] == ')') {
                        --depth;
                        if (depth == 0) {
                            close_paren = cur;
                            break;
                        }
                    } else if (source[cur] == ',' && depth == 1
                               && first_comma == std::string_view::npos) {
                        first_comma = cur;
                    }
                    ++cur;
                }
                if (close_paren != std::string_view::npos
                    && first_comma != std::string_view::npos) {
                    std::size_t first_end = first_comma;
                    while (first_end > open_paren + 1u
                           && is_ascii_space(source[first_end - 1u]))
                        --first_end;
                    out.append(source.substr(pos, first_end - pos));
                    out.push_back(')');
                    pos = close_paren + 1u;
                    changed = true;
                    continue;
                }
            }
        }
        out.push_back(source[pos]);
        ++pos;
    }
    return {std::move(out), changed};
}

}  // namespace symmetrix::execution

#if defined(KOKKOS_ENABLE_HIP) && (defined(__unix__) || defined(__APPLE__))
#include <dlfcn.h>
#include <hip/hiprtc.h>

namespace symmetrix::execution {
namespace {

class HiprtcApi {
public:
    HiprtcApi()
    {
        if (const char* explicit_library =
                std::getenv("SYMMETRIX_JIT_HIPRTC_LIBRARY");
            explicit_library != nullptr && explicit_library[0] != '\0') {
            handle_ = dlopen(explicit_library, RTLD_NOW | RTLD_LOCAL);
            if (handle_ != nullptr)
                library_ = explicit_library;
        }
        constexpr std::array candidates {
            "libhiprtc.so",
            "libhiprtc.so.7",
            "/opt/rocm/lib/libhiprtc.so",
            "/opt/dtk/lib/libhiprtc.so",
        };
        for (const char* candidate : candidates) {
            if (handle_ != nullptr)
                break;
            handle_ = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
            if (handle_ != nullptr) {
                library_ = candidate;
                break;
            }
        }
        if (handle_ == nullptr) {
            const char* error = dlerror();
            reason_ = error == nullptr
                ? "hipRTC shared library was not found" : error;
            return;
        }
        try {
            version = symbol<decltype(&hiprtcVersion)>("hiprtcVersion");
            create_program = symbol<decltype(&hiprtcCreateProgram)>(
                "hiprtcCreateProgram");
            destroy_program = symbol<decltype(&hiprtcDestroyProgram)>(
                "hiprtcDestroyProgram");
            compile_program = symbol<decltype(&hiprtcCompileProgram)>(
                "hiprtcCompileProgram");
            get_program_log_size = symbol<decltype(&hiprtcGetProgramLogSize)>(
                "hiprtcGetProgramLogSize");
            get_program_log = symbol<decltype(&hiprtcGetProgramLog)>(
                "hiprtcGetProgramLog");
            get_code_size = symbol<decltype(&hiprtcGetCodeSize)>(
                "hiprtcGetCodeSize");
            get_code = symbol<decltype(&hiprtcGetCode)>("hiprtcGetCode");
            get_error_string = symbol<decltype(&hiprtcGetErrorString)>(
                "hiprtcGetErrorString");
        } catch (const std::exception& error) {
            reason_ = error.what();
            dlclose(handle_);
            handle_ = nullptr;
        }
    }

    ~HiprtcApi()
    {
        if (handle_ != nullptr)
            dlclose(handle_);
    }

    HiprtcApi(const HiprtcApi&) = delete;
    HiprtcApi& operator=(const HiprtcApi&) = delete;

    bool available() const noexcept { return handle_ != nullptr; }
    const std::string& library() const noexcept { return library_; }
    const std::string& reason() const noexcept { return reason_; }

    decltype(&hiprtcVersion) version = nullptr;
    decltype(&hiprtcCreateProgram) create_program = nullptr;
    decltype(&hiprtcDestroyProgram) destroy_program = nullptr;
    decltype(&hiprtcCompileProgram) compile_program = nullptr;
    decltype(&hiprtcGetProgramLogSize) get_program_log_size = nullptr;
    decltype(&hiprtcGetProgramLog) get_program_log = nullptr;
    decltype(&hiprtcGetCodeSize) get_code_size = nullptr;
    decltype(&hiprtcGetCode) get_code = nullptr;
    decltype(&hiprtcGetErrorString) get_error_string = nullptr;

private:
    template<typename Function>
    Function symbol(const char* name)
    {
        dlerror();
        void* address = dlsym(handle_, name);
        const char* error = dlerror();
        if (error != nullptr || address == nullptr)
            throw std::runtime_error(
                std::string("Could not resolve hipRTC symbol ") + name + ": "
                + (error == nullptr ? "symbol is null" : error));
        return reinterpret_cast<Function>(address);
    }

    void* handle_ = nullptr;
    std::string library_;
    std::string reason_;
};

HiprtcApi& api()
{
    static HiprtcApi instance;
    return instance;
}

std::runtime_error hiprtc_error(
    const HiprtcApi& value, hiprtcResult status, std::string_view operation)
{
    const char* message = value.get_error_string == nullptr
        ? nullptr : value.get_error_string(status);
    return std::runtime_error(
        std::string(operation) + " failed: "
        + (message == nullptr ? "unknown hipRTC error" : message));
}

class Program {
public:
    Program(HiprtcApi& api, std::string_view source) : api_(api)
    {
        const std::string owned_source(source);
        const auto status = api_.create_program(
            &program_, owned_source.c_str(), "execution_module.hip", 0, nullptr, nullptr);
        if (status != HIPRTC_SUCCESS)
            throw hiprtc_error(api_, status, "hiprtcCreateProgram");
    }

    ~Program()
    {
        if (program_ != nullptr)
            api_.destroy_program(&program_);
    }

    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    hiprtcProgram get() const noexcept { return program_; }

private:
    HiprtcApi& api_;
    hiprtcProgram program_ = nullptr;
};

std::string program_log(HiprtcApi& value, hiprtcProgram program)
{
    std::size_t size = 0;
    auto status = value.get_program_log_size(program, &size);
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcGetProgramLogSize");
    if (size <= 1)
        return {};
    std::string log(size, '\0');
    status = value.get_program_log(program, log.data());
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcGetProgramLog");
    while (!log.empty() && log.back() == '\0')
        log.pop_back();
    return log;
}

std::string_view extract_gpu_architecture(
    const std::vector<std::string>& options) noexcept
{
    constexpr std::string_view prefix = "--gpu-architecture=";
    for (const auto& option : options) {
        if (option.size() > prefix.size()
            && option.compare(0, prefix.size(), prefix) == 0) {
            std::string_view arch =
                std::string_view(option).substr(prefix.size());
            const auto colon = arch.find(':');
            if (colon != std::string_view::npos)
                arch = arch.substr(0, colon);
            return arch;
        }
    }
    return {};
}

bool spill_relaxation_enabled() noexcept
{
    const char* env = std::getenv("SYMMETRIX_HIPRTC_RELAX_SPILLS");
    return env == nullptr || std::string_view(env) != "0";
}

bool strictly_fewer_spills(
    const HsacoSpillMetrics& candidate,
    const HsacoSpillMetrics& baseline) noexcept
{
    if (candidate.max_vgpr_spill_count != baseline.max_vgpr_spill_count)
        return candidate.max_vgpr_spill_count < baseline.max_vgpr_spill_count;
    return candidate.max_private_segment_bytes
        < baseline.max_private_segment_bytes;
}

void compile_hiprtc_once(
    HiprtcApi& value, std::string_view source,
    std::vector<const char*>& option_pointers,
    std::vector<std::uint8_t>& code_out, std::string& log_out)
{
    Program program(value, source);
    auto status = value.compile_program(
        program.get(), static_cast<int>(option_pointers.size()),
        option_pointers.data());
    log_out = program_log(value, program.get());
    if (status != HIPRTC_SUCCESS)
        throw std::runtime_error(
            std::string("hiprtcCompileProgram failed: ")
            + value.get_error_string(status)
            + (log_out.empty()
                ? std::string() : std::string("\n") + log_out));

    std::size_t code_size = 0;
    status = value.get_code_size(program.get(), &code_size);
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcGetCodeSize");
    if (code_size == 0)
        throw std::runtime_error("hipRTC produced an empty code object");
    code_out.resize(code_size);
    status = value.get_code(
        program.get(), reinterpret_cast<char*>(code_out.data()));
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcGetCode");
}

}  // namespace

HiprtcInformation hiprtc_information()
{
    auto& value = api();
    HiprtcInformation result;
    result.available = value.available();
    result.library = value.library();
    result.reason = value.reason();
    if (!value.available())
        return result;
    const auto status = value.version(&result.major, &result.minor);
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcVersion");
    return result;
}

HiprtcCompilation compile_hip_with_hiprtc(
    std::string_view source,
    const std::vector<std::string>& options)
{
    auto& value = api();
    if (!value.available())
        throw std::runtime_error(
            "hipRTC is unavailable: "
            + (value.reason().empty()
                ? std::string("library not found") : value.reason()));
    if (source.empty())
        throw std::invalid_argument("hipRTC source must not be empty");

    HiprtcCompilation result;
    const auto status = value.version(&result.major, &result.minor);
    if (status != HIPRTC_SUCCESS)
        throw hiprtc_error(value, status, "hiprtcVersion");
    // DTK hipRTC has only the unmasked shuffle intrinsics. Symmetrix uses
    // full masks and an explicit width for the two logical warps per wave.
    std::string dcu_source;
    const std::string_view target_arch = extract_gpu_architecture(options);
#if defined(SYMMETRIX_DTK_HIP)
    const bool use_dtk_unmasked_shuffles = true;
#else
    const bool use_dtk_unmasked_shuffles = hip_isa_is_hygon_dcu(target_arch);
#endif
    if (use_dtk_unmasked_shuffles) {
        dcu_source = R"hip(
#define __shfl_sync(mask, value, lane, width) __shfl(value, lane, width)
#define __shfl_down_sync(mask, value, offset, width) __shfl_down(value, offset, width)
#define __shfl_xor_sync(mask, value, offset, width) __shfl_xor(value, offset, width)
)hip";
        dcu_source.append(source);
        // DTK hipRTC lacks stdint.h. Select the built-in fixed-width
        // typedefs only for the embedded packet header, keeping the
        // shared ABI bytes and non-DTK stage identities unchanged.
        constexpr std::string_view guard = "#if defined(__CUDACC_RTC__)";
        const auto header = dcu_source.find(
            "#if defined(__CUDACC_RTC__)\ntypedef unsigned int uint32_t;");
        if (header != std::string::npos)
            dcu_source.replace(header, guard.size(), "#if defined(__HIPCC_RTC__)");
        source = dcu_source;
    }
    std::vector<const char*> option_pointers;
    option_pointers.reserve(options.size());
    for (const auto& option : options) {
        if (option.empty())
            throw std::invalid_argument(
                "hipRTC options must not contain empty strings");
        option_pointers.push_back(option.c_str());
    }
    compile_hiprtc_once(
        value, source, option_pointers, result.code, result.log);

    // Automatic spill-free launch-bound relaxation: if the compiled code object
    // reports VGPR spills or private scratch memory and the source specifies a
    // min-blocks-per-CU hint (__launch_bounds__(T, B)), recompile once without
    // the min-blocks cap and keep the relaxed binary when it strictly reduces
    // spilling.
    if (spill_relaxation_enabled()) {
        const auto initial_spills = hsaco_register_spill_metrics(result.code);
        if (initial_spills.max_vgpr_spill_count > 0
            || initial_spills.max_private_segment_bytes > 0) {
            const auto [relaxed_source, changed] =
                relax_hip_launch_bounds(source);
            if (changed) {
                std::vector<std::uint8_t> relaxed_code;
                std::string relaxed_log;
                compile_hiprtc_once(
                    value, relaxed_source, option_pointers,
                    relaxed_code, relaxed_log);
                const auto relaxed_spills =
                    hsaco_register_spill_metrics(relaxed_code);
                if (strictly_fewer_spills(relaxed_spills, initial_spills)) {
                    result.code = std::move(relaxed_code);
                    result.log = std::move(relaxed_log);
                }
            }
        }
    }
    return result;
}

}  // namespace symmetrix::execution

#else

namespace symmetrix::execution {

HiprtcInformation hiprtc_information()
{
    return {
        false, {}, "this Symmetrix build does not enable Kokkos HIP", 0, 0};
}

HiprtcCompilation compile_hip_with_hiprtc(
    std::string_view,
    const std::vector<std::string>&)
{
    throw std::runtime_error(
        "hipRTC compilation requires a Kokkos-HIP Symmetrix build");
}

}  // namespace symmetrix::execution

#endif
