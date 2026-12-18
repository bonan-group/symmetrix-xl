#pragma once
#include <cmath>
#include <vector>

// C++ stage renderers (M1 Tasks 6-8, sole residence since the Task-10
// cutover): shared renderer context for the foundation-pipeline stage
// source generation. The Python renderers were deleted at cutover after
// byte-identity was proven per cell; the recorded oracle digests in
// symmetrix/test/test_cpp_stage_render_*.py (source commit 7a4e9f64) are
// the pinned regression net, and byte-identical emission to those
// recordings IS the contract.
//
// Host-side only: no Kokkos headers, no kernel arithmetic. The renderer
// translation units link wherever jit_codegen_core.cpp links.

#include "jit_codegen_core.hpp"
#include "jit_stage_source_identity.hpp"

#include <nlohmann/json.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::render {

// ---------------------------------------------------------------------------
// Targets and stage identity
// ---------------------------------------------------------------------------

// Python: render target identity ("sm_120" device NVRTC bodies vs "host"
// OpenMP bodies; foundation_pipeline_artifact.prepare_foundation_stage_artifact).
// The canonical spellings live beside the source-identity rule so metadata
// emission and every renderer agree on the host/device split.
inline constexpr std::string_view target_device = stageidentity::target_device;
inline constexpr std::string_view target_host = stageidentity::target_host;
inline bool is_gfx_target(std::string_view target)
{
    return stageidentity::is_gfx_target(target);
}

inline bool is_device_target(std::string_view target)
{
    return stageidentity::is_device_target(target);
}

inline bool is_supported_target(std::string_view target)
{
    return stageidentity::is_supported_target(target);
}


[[noreturn]] inline void reject(
    std::string_view message)
{
    // Python renderers raise ValueError for every shape/variant rejection;
    // std::invalid_argument surfaces as Python ValueError through pybind11.
    throw std::invalid_argument(std::string(message));
}

// ---------------------------------------------------------------------------
// Topology extraction (mirrors foundation_pipeline_stages._derived_topology
// and the per-renderer shape helpers)
// ---------------------------------------------------------------------------

// Narrow blocks retain the original bound so R1 can stage up to 128
// edges. Wider blocks add channel workers without growing the edge tile.
inline std::string channel_launch_bound(long long channels)
{
    return std::to_string(channels > 128 ? channels : 128);
}

inline void validate_stage_channels(long long channels, std::string_view variant)
{
    constexpr std::string_view warp_variants[] = {
        "warp_reduce", "warp_reduce_fp32", "warp_double", "warp_float"};
    bool warp = false;
    for (const auto candidate : warp_variants)
        if (variant == candidate)
            warp = true;
    if (channels < 1)
        reject(
            "foundation stage channels must be >= 1, got channels: "
            + std::to_string(channels));
    if (channels > 256)
        reject(
            "foundation stage channels: " + std::to_string(channels)
            + " exceeds the 256-thread stage launch bound "
              "(one channel per thread)");
    if (!warp && channels % 32 != 0)
        reject("foundation stage channels: " + std::to_string(channels)
            + " must be a multiple of 32");
    if (warp && channels % 32 != 0)
        reject(
            "foundation stage channels: " + std::to_string(channels)
            + " must be a multiple of 32 for the " + std::string(variant)
            + " warp schedule (full-mask shuffles require complete warps)");
}

// Python int() coercion over a JSON value: booleans are excluded (Python's
// isinstance(x, bool) guards), integers pass through, and floats/strings
// convert like Python's int() (truncation / base-10 parsing). Anything else
// is a ValueError, matching int().
inline long long python_int(const nlohmann::json& value)
{
    if (value.is_number_integer() || value.is_number_unsigned())
        return value.get<long long>();
    if (value.is_number_float()) {
        const double number = value.get<double>();
        if (!std::isfinite(number))
            reject("cannot convert float " + value.dump() + " to integer");
        if (number >= 0)
            return static_cast<long long>(number);
        return -static_cast<long long>(-number);
    }
    if (value.is_string()) {
        // Python int() base-10 string semantics for the ASCII range:
        // optional surrounding whitespace, optional sign, then digits
        // with single underscores separating digit groups (never leading,
        // trailing, or doubled). std::stoll alone diverges ('1_2'
        // rejected, trailing garbage position vs Python's literal).
        const std::string& text = value.get_ref<const std::string&>();
        auto is_space = [](char c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r'
                || c == '\v' || c == '\f';
        };
        std::size_t begin = 0;
        std::size_t end = text.size();
        while (begin < end && is_space(text[begin]))
            ++begin;
        while (end > begin && is_space(text[end - 1]))
            --end;
        std::size_t position = begin;
        if (position < end && (text[position] == '+' || text[position] == '-'))
            ++position;
        bool digits = false;
        bool last_underscore = false;
        bool valid = position < end;
        for (std::size_t index = position; index < end; ++index) {
            const char c = text[index];
            if (c == '_') {
                // Underscore is legal only between two digits.
                if (!digits || last_underscore || index + 1 >= end
                    || text[index + 1] < '0' || text[index + 1] > '9') {
                    valid = false;
                    break;
                }
                last_underscore = true;
                continue;
            }
            if (c < '0' || c > '9') {
                valid = false;
                break;
            }
            digits = true;
            last_underscore = false;
        }
        valid = valid && digits && !last_underscore;
        if (valid) {
            const bool negative = text[begin] == '-';
            unsigned long long magnitude = 0;
            const unsigned long long ceiling = negative
                ? static_cast<unsigned long long>(
                      std::numeric_limits<long long>::max()) + 1
                : static_cast<unsigned long long>(
                      std::numeric_limits<long long>::max());
            for (std::size_t index = position; index < end; ++index) {
                const char c = text[index];
                if (c == '_')
                    continue;
                if (magnitude > (ceiling - static_cast<unsigned>(c - '0'))
                                        / 10) {
                    valid = false;
                    break;
                }
                magnitude = magnitude * 10 + static_cast<unsigned>(c - '0');
            }
            if (valid) {
                if (negative)
                    // -1 - (magnitude - 1) avoids converting 2^63 to a
                    // positive long long on the way to LLONG_MIN.
                    return -1 - static_cast<long long>(magnitude - 1);
                return static_cast<long long>(magnitude);
            }
        }
        reject("invalid literal for int() with base 10: " + text);
    }
    reject("cannot convert value to integer: " + value.dump());
}

// The validated foundation payload of a model mapping, if present and an
// object (Python: model_data.get("foundation_pipeline") with the Mapping
// guard; full contract validation stays on the Python admission path).
inline const nlohmann::json* foundation_payload(const nlohmann::json& model)
{
    if (!model.is_object())
        return nullptr;
    const auto entry = model.find("foundation_pipeline");
    if (entry == model.end() || !entry->is_object())
        return nullptr;
    return &*entry;
}

// Readout topology (Python: _derived_topology(_READOUT_TOPOLOGY, model_data)
// — both fields are model-derived: "channels" is overlaid from the
// foundation payload, the hidden width from the payload's readout_hidden
// (the exporter repeats the model key) or from the model's
// readout_2_hidden_size.
struct ReadoutTopology {
    long long channels = 128;
    long long hidden = 16;
};

inline ReadoutTopology readout_topology(const nlohmann::json& model)
{
    ReadoutTopology topology;
    const nlohmann::json* payload = foundation_payload(model);
    if (payload != nullptr && payload->contains("channels")) {
        const nlohmann::json& channels = (*payload)["channels"];
        if (!channels.is_boolean())
            topology.channels = python_int(channels);
    }
    const nlohmann::json* hidden = nullptr;
    if (payload != nullptr && payload->contains("readout_hidden"))
        hidden = &(*payload)["readout_hidden"];
    else if (model.is_object() && model.contains("readout_2_hidden_size"))
        hidden = &model["readout_2_hidden_size"];
    if (hidden != nullptr && !hidden->is_boolean() && !hidden->is_null())
        topology.hidden = python_int(*hidden);
    return topology;
}

// ---------------------------------------------------------------------------
// Emit helpers
// ---------------------------------------------------------------------------

// Python str.join over a list of rendered fragments.
inline std::string join(
    const std::vector<std::string>& parts, std::string_view separator)
{
    std::string out;
    for (std::size_t index = 0; index < parts.size(); ++index) {
        if (index != 0)
            out += separator;
        out += parts[index];
    }
    return out;
}

// Replace every occurrence of a token (Python str.replace).
inline std::string replace_all(
    std::string text, std::string_view token, std::string_view replacement)
{
    std::string::size_type position = 0;
    while ((position = text.find(token, position)) != std::string::npos) {
        text.replace(position, token.size(), replacement);
        position += replacement.size();
    }
    return text;
}

// Unified dispatch for one stage body: "kind" is the stage name
// (r0_forward / r0_reverse / readout today), "variant" the stage variant,
// "model" the model-tensor JSON from the build request, "target"
// "sm_120" (device kernels) or "host" (OpenMP bodies), and "edge_tile"
// the caller's effective launch tile (the registry seam passes the
// effective_launch_topology result; only the R1 device emission reads it,
// exactly as the Python renderers do). Throws std::invalid_argument
// mirroring the Python renderers' ValueError.
//
// "scalar_kind"/"scalar_size" are the packet's ABI-6 scalar declaration
// (1/4 float32, 2/8 float64). The bodies are emitted in the FP32 spelling
// and that spelling is the byte-pinned contract for (1, 4); the FP64
// declaration routes the same body through mh0_scalar_spelling below, the
// same post-pass shape the MH1 seam uses. Every body leaves through this
// dispatch, so no stage family can escape the seam.
std::string render_stage_source(
    const std::string& kind, const std::string& variant,
    const nlohmann::json& model, const std::string& target,
    long long edge_tile = 64, unsigned scalar_kind = 1u,
    unsigned scalar_size = 4u);

// Rewrite one rendered MH0 stage body into the FP64 spelling: the scalar
// type names, the `f`-suffixed literal vocabulary, and the float math
// intrinsics. The FP32 declaration returns the body untouched -- its bytes
// are the pinned contract. `device` selects the target's intrinsic spelling
// (`std::exp` on the host, the unqualified CUDA overload under NVRTC).
// Rejects, naming the token, if a future body emits a float spelling the
// table does not know, rather than compiling a float-only statement into an
// FP64 stage.
std::string mh0_scalar_spelling(
    const std::string& body, bool device, unsigned scalar_kind,
    unsigned scalar_size);

// ---------------------------------------------------------------------------
// MH1 pipeline stages (M2 Task 3 seam; renderer bodies are Tasks 4-5)
// ---------------------------------------------------------------------------

// Stage-body dispatch for one MH1 pipeline stage artifact. Implemented beside
// this dispatch in jit_stage_render_mh1.cpp and registered here so both
// families answer one binding surface. `stage` is a sequence-v1 slot name
// (r0_forward, ..., r0_reverse); the model JSON carries the MH1 contract the
// renderer specializes to, exactly like the foundation renderers read their
// payload. Rejects with std::invalid_argument — naming the parameter — for an
// unknown stage, a non-artifact slot, an unknown variant, or a stage whose
// renderer has not landed yet.
std::string render_mh1_stage_source(
    const std::string& stage, const std::string& variant,
    const nlohmann::json& model, const std::string& target,
    const std::string& precision = "float32");

// The packaged MH1 stage ABI header in the spelling a rendered stage needs.
// The header's arena pointers are `const float*` (the FP32 contract, and the
// exact bytes the FP32 generated sources pin); an FP64 stage casts them to
// `const double*`, so its copy of the header declares the same slots
// `const void*`. Only the arena declarations widen: the layout, the
// stage-scoped structs, and every offset stay exactly the FP32 ones.
std::string mh1_stage_abi_header(
    const std::string& header, const std::string& precision);

// Whether a stage's renderer exists yet. The prepare side consults this
// before fingerprinting so an unrenderable stage is refused by the native
// renderer table (single source) instead of a Python list that could drift.
// `stage` follows the same sequence-v1 vocabulary; an unknown name rejects.
bool mh1_stage_renderer_available(const std::string& stage);

// The renderable MH1 stages in sequence order, as the native table sees them.
std::vector<std::string> mh1_renderable_stages();

} // namespace symmetrix::render
