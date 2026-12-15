#pragma once

// The environment override of the foundation R1 adaptive-angular dispatch
// threshold, read once when a foundation stage module is loaded: an absolute
// node count. `0` forces the single-group launch shape (grid-Y 1); a huge
// value forces the four-group shape (grid-Y == groups). An invalid spelling
// refuses by name at load. Mirrors the MH-1 GEMM tile threshold override
// (mh1_batched_gemm.hpp) for the foundation R1 pair.

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::execution {

inline std::optional<long long> foundation_angular_group_threshold_override(
    std::string_view stage)
{
    constexpr const char* name =
        "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD";
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0')
        return std::nullopt;
    long long value = 0;
    for (const char* character = text; *character != '\0'; ++character) {
        if (*character < '0' || *character > '9')
            throw std::invalid_argument(
                "Foundation stage '" + std::string(stage)
                + "' cannot read SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD='"
                + text + "': it must be a nonnegative integer node count");
        if (value > (9223372036854775807LL - (*character - '0')) / 10)
            throw std::invalid_argument(
                "Foundation stage '" + std::string(stage)
                + "' cannot read SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD='"
                + text + "': the node count overflows");
        value = value * 10 + (*character - '0');
    }
    return value;
}

} // namespace symmetrix::execution
