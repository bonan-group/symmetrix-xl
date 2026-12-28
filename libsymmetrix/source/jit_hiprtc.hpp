#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace symmetrix::execution {

struct HiprtcInformation {
    bool available = false;
    std::string library;
    std::string reason;
    int major = 0;
    int minor = 0;
};

struct HiprtcCompilation {
    std::vector<std::uint8_t> code;
    std::string log;
    int major = 0;
    int minor = 0;
};

struct HsacoSpillMetrics {
    std::uint64_t max_vgpr_spill_count = 0;
    std::uint64_t max_private_segment_bytes = 0;
};

HsacoSpillMetrics hsaco_register_spill_metrics(
    const std::vector<std::uint8_t>& code);

std::pair<std::string, bool> relax_hip_launch_bounds(std::string_view source);

HiprtcInformation hiprtc_information();

HiprtcCompilation compile_hip_with_hiprtc(
    std::string_view source,
    const std::vector<std::string>& options);

}  // namespace symmetrix::execution
