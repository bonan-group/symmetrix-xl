#pragma once

// The environment override of the foundation R1 adaptive-angular dispatch
// threshold, read once when a foundation stage module is loaded: an absolute
// node count. `0` forces the single-group launch shape (grid-Y 1); a huge
// value forces the four-group shape (grid-Y == groups). An invalid spelling
// refuses by name at load. Mirrors the MH-1 GEMM tile threshold override
// (mh1_batched_gemm.hpp) for the foundation R1 pair.

#include <array>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::execution {

inline std::optional<long long> foundation_row_threshold_override(
    std::string_view stage, const char* name)
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0')
        return std::nullopt;
    long long value = 0;
    for (const char* character = text; *character != '\0'; ++character) {
        if (*character < '0' || *character > '9')
            throw std::invalid_argument(
                "Foundation stage '" + std::string(stage)
                + "' cannot read " + name + "='"
                + text + "': it must be a nonnegative integer node count");
        if (value > (9223372036854775807LL - (*character - '0')) / 10)
            throw std::invalid_argument(
                "Foundation stage '" + std::string(stage)
                + "' cannot read " + name + "='"
                + text + "': the node count overflows");
        value = value * 10 + (*character - '0');
    }
    return value;
}

inline std::optional<long long> foundation_angular_group_threshold_override(
    std::string_view stage)
{
    return foundation_row_threshold_override(
        stage, "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD");
}

// R0 candidates preserve the launch geometry and differ only in the number
// of edges staged at once. The primary retains the exact baseline kernel.
struct FoundationR0Schedule {
    struct Kernel {
        const char* symbol;
        int staging_edges;
    };

    static constexpr std::array<Kernel, 4> kernels{{
        {"", 32},
        {"r0_t16", 16},
        {"r0_t8", 8},
        {"r0_t64", 64},
    }};

    static std::string entry(std::string_view primary, unsigned index)
    {
        return index == 0 ? std::string(primary) : kernels[index].symbol;
    }

    unsigned entry_count() const
    {
        return autotune ? kernels.size() : 1;
    }

    bool autotune = false;

    static FoundationR0Schedule derive(std::string_view variant)
    {
        return {variant == "autotune"};
    }
};

// Generation and loading agree on the physical ownership of the primary
// entry. Two-entry modules put the block entry first and warp second.
struct FoundationR1Schedule {
    // Keep the additional C symbols short enough for the 512-byte stage
    // descriptor, including segmented profiles. The first two entries are
    // also the original adaptive pair. Zero leaves the compiler default.
    struct Kernel {
        const char* symbol;
        bool warp;
        int tile;
        int unroll;

        int staging_edges(bool forward, int channels) const
        {
            if (tile != 0)
                return tile;
            if (warp)
                return forward ? 4 : 3;
            return channels < 64 ? channels : 64;
        }
    };

    static constexpr std::array<Kernel, 7> kernels{{
        {"", false, 0, 0},
        {"_warp", true, 0, 0},
        {"r1_b16", false, 16, 0},
        {"r1_w2", true, 2, 0},
        {"r1_w8", true, 8, 0},
        {"r1_wu2", true, 0, 2},
        {"r1_bu2", false, 0, 2},
    }};
    static std::string entry(std::string_view primary, unsigned index)
    {
        if (index < 2)
            return std::string(primary) + kernels[index].symbol;
        return kernels[index].symbol;
    }

    unsigned entry_count() const
    {
        return autotune ? kernels.size() : multiple_entries ? 2 : 1;
    }

    bool enabled = false;
    bool multiple_entries = false;
    bool autotune = false;
    bool explicit_choice = false;
    bool default_warp = false;
    std::optional<long long> warp_min_rows;

    bool use_warp(long long rows) const noexcept
    {
        return warp_min_rows ? rows >= *warp_min_rows : default_warp;
    }

    static bool multiple_entries_variant(std::string_view variant)
    {
        return variant == "adaptive_rows" || variant == "autotune_rows";
    }

    static bool row_variant(std::string_view variant)
    {
        return variant == "block_rows" || variant == "warp_rows"
            || multiple_entries_variant(variant);
    }

    static FoundationR1Schedule derive(bool forward, std::string_view variant,
        std::string_view target, long long edge_tile)
    {
        FoundationR1Schedule result;
        result.multiple_entries = multiple_entries_variant(variant);
        result.autotune = variant == "autotune_rows";
        result.explicit_choice = !result.multiple_entries && row_variant(variant);
        result.enabled = row_variant(variant)
            || (forward ? variant == "baseline" && edge_tile == 64
                        : variant == "packed_edge");
        result.default_warp = result.explicit_choice
            ? variant == "warp_rows" : forward || target == "sm_120";
        return result;
    }

};

} // namespace symmetrix::execution
