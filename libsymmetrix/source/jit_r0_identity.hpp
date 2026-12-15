#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::execution {

inline constexpr std::int32_t jit_r0_omat0_channels = 128;
inline constexpr std::int32_t jit_r0_omat0_edge_l_max = 3;
inline constexpr std::int32_t jit_r0_omat0_harmonic_count = 16;
inline constexpr std::int32_t jit_r0_omat0_channel_tile = 32;
inline constexpr std::string_view jit_r0_path_identity =
    "scalar-uvu-l0-l3-identity-v1";
inline constexpr std::string_view jit_r0_legacy_schedule_identity =
    "receiver-csr-ordered-pair-v1";
inline constexpr std::string_view jit_r0_prepared_schedule_identity =
    "receiver-csr-ordered-pair-v2";

inline std::string jit_r0_omat0_artifact_id(
    const std::uint32_t generation,
    const std::string_view precision,
    const std::string_view structure_fingerprint,
    const std::string_view target,
    const std::string_view geometry_mode,
    const std::string_view density_mode,
    const std::string_view schedule_identity =
        jit_r0_legacy_schedule_identity)
{
    constexpr std::string_view prefix = "sha256:";
    if (!structure_fingerprint.starts_with(prefix)
        || structure_fingerprint.size() < prefix.size()+16)
        throw std::invalid_argument("R0 structure fingerprint is malformed");
    if (schedule_identity != jit_r0_legacy_schedule_identity
        && schedule_identity != jit_r0_prepared_schedule_identity)
        throw std::invalid_argument("R0 schedule identity is unsupported");
    return "jit-r0-gen"+std::to_string(generation)+"-"
        +std::string(precision)+"-"
        +std::string(structure_fingerprint.substr(prefix.size(), 16))
        +"-c"+std::to_string(jit_r0_omat0_channels)
        +"-l"+std::to_string(jit_r0_omat0_edge_l_max)
        +"-h"+std::to_string(jit_r0_omat0_harmonic_count)
        +"-ct"+std::to_string(jit_r0_omat0_channel_tile)
        +"-"+std::string(jit_r0_path_identity)
        +"-"+std::string(geometry_mode)
        +"-"+std::string(density_mode)
        +"-"+std::string(schedule_identity)
        +"-"+std::string(target);
}

} // namespace symmetrix::execution
