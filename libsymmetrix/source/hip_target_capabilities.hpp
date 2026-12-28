#pragma once

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <string_view>

namespace symmetrix::execution {

// Central capability table for HIP / Hygon DCU GPU targets.
//
// Target-specific tuning decisions live here rather than being scattered
// across individual kernels and CMake/JIT call sites:
//   - is_hygon_dcu: target runs under Hygon DTK (wave64 executing two logical
//     32-lane groups and unmasked shuffle intrinsics).
//   - has_native_fp64: target executes FP64 in hardware rather than
//     compiler-emulated software FP64 (-fsoftfloat-f64).
//   - prefer_wave64_f32_edges: target has hardware wave64 (__ballot / 64-lane
//     warp-wide edge compaction), enabling the FP32 wave64 edge path.
//   - l1_data_cache_bytes: per-CU L1 data cache size (bytes) used by the
//     analytic working-set rule in should_use_r1_packed_bp8() to choose
//     between 8-byte quantized (21/21/13/9) and uncompressed float4
//     r1_coefficients.
inline bool hip_isa_is_hygon_dcu(std::string_view base_isa) noexcept
{
    return base_isa == "gfx928" || base_isa == "gfx936";
}

inline bool hip_isa_lacks_native_fp64(std::string_view base_isa) noexcept
{
    return base_isa == "gfx928";
}

// Keep this renderer decision tied to the requested ISA, even when
// cross-rendering from a backend compiled with soft FP64 enabled.
inline bool hip_isa_prefers_r1_bp8_prefetch(
    std::string_view base_isa, std::size_t channels, std::size_t paths) noexcept
{
    // A second edge costs two VGPRs per path. Bound the extra live state
    // to the spill-free 128-channel packed reverse schedule.
    return base_isa == "gfx928" && channels == 128 && paths <= 10;
}

// AMDGPU introduced hardware global FP32 atomic add (global_atomic_add_f32)
// starting with gfx908 (CDNA1). Earlier gfx906 (Vega 20 / Hygon Z100/Z200)
// emulates atomicAdd(float*) via a 32-bit CAS spin-loop.
inline bool hip_isa_lacks_native_fp32_atomics(
    std::string_view base_isa) noexcept
{
    return base_isa == "gfx906";
}

// AMDGPU introduced hardware global FP64 atomic add (global_atomic_add_f64)
// starting with gfx90a (CDNA2) and Hygon BW (gfx936). Earlier gfx906/gfx908
// and soft-FP64 gfx928 emulate atomicAdd(double*) via a 64-bit CAS loop.
inline bool hip_isa_lacks_native_fp64_atomics(
    std::string_view base_isa) noexcept
{
    return base_isa == "gfx906" || base_isa == "gfx908"
        || base_isa == "gfx928";
}

inline std::size_t hip_isa_l1_data_cache_bytes(
    std::string_view base_isa) noexcept
{
    // Vega20/Z100/Z200 (gfx906), CDNA1/CDNA2 (gfx908, gfx90a), and Hygon
    // K100 AI (gfx928) have 16 KB L1D/CU.
    // CDNA3+ (gfx940, gfx942, gfx950) and Hygon BW (gfx936) have 32 KB L1D/CU.
    if (base_isa == "gfx906" || base_isa == "gfx928" || base_isa == "gfx908"
        || base_isa == "gfx90a")
        return 16384u;
    if (base_isa == "gfx936" || base_isa == "gfx940" || base_isa == "gfx942"
        || base_isa == "gfx950")
        return 32768u;
    return 0u;
}

// Analytic L1-working-set rule for 8-byte quantized (21/21/13/9) R1 radial
// spline coefficients on HIP float32 targets.
//
// A single (pair, interval) radial block occupies:
//   float4_block_bytes = r1_paths * channels * 16
//   bp8_block_bytes    = align64(r1_paths * 16) + r1_paths * channels * 8
//
// Enable bp8 when the uncompressed float4 block exceeds the per-CU L1D cache
// (avoiding L1 thrashing on tight-L1 cards or large-channel models while
// keeping uncompressed float4 when the block already fits in L1).
// Overridable via SYMMETRIX_R1_PACKED_BP8=auto|0|1.
inline bool should_use_r1_packed_bp8(
    std::string_view base_isa,
    std::size_t channels,
    std::size_t r1_paths) noexcept
{
    if (channels == 0u || r1_paths == 0u)
        return false;
    if (const char* env = std::getenv("SYMMETRIX_R1_PACKED_BP8");
        env != nullptr && env[0] != '\0') {
        std::string mode;
        for (const char* p = env; *p != '\0'; ++p)
            mode.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(*p))));
        if (mode == "1" || mode == "true" || mode == "on" || mode == "yes")
            return true;
        if (mode == "0" || mode == "false" || mode == "off" || mode == "no")
            return false;
        // "auto" or unrecognized -> fall through to analytic L1 rule.
    }
    const std::size_t l1_bytes = hip_isa_l1_data_cache_bytes(base_isa);
    if (l1_bytes == 0u)
        return false;
    const std::size_t float4_block_bytes = r1_paths * channels * 16u;
    return float4_block_bytes > l1_bytes;
}

struct HipTargetCapabilities {
    std::string base_isa;
    int warp_size = 64;
    bool is_hygon_dcu = false;
    bool has_native_fp64 = true;
    bool has_native_fp32_atomics = true;
    bool has_native_fp64_atomics = true;
    bool prefer_wave64_f32_edges = false;
    std::size_t l1_data_cache_bytes = 0u;

    bool should_pack_r1_bp8(
        std::size_t channels, std::size_t r1_paths) const noexcept
    {
        return should_use_r1_packed_bp8(base_isa, channels, r1_paths);
    }
};

inline HipTargetCapabilities hip_target_capabilities(
    std::string_view base_isa, int warp_size = 64)
{
    HipTargetCapabilities caps;
    caps.base_isa = std::string(base_isa);
    caps.warp_size = warp_size;
#if defined(SYMMETRIX_DTK_HIP)
    caps.is_hygon_dcu = true;
#else
    caps.is_hygon_dcu = hip_isa_is_hygon_dcu(base_isa);
#endif
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    caps.has_native_fp64 = false;
#else
    caps.has_native_fp64 = !hip_isa_lacks_native_fp64(base_isa);
#endif
    caps.has_native_fp32_atomics =
        !hip_isa_lacks_native_fp32_atomics(base_isa);
    caps.has_native_fp64_atomics =
        caps.has_native_fp64 && !hip_isa_lacks_native_fp64_atomics(base_isa);
    caps.prefer_wave64_f32_edges = (warp_size == 64);
    caps.l1_data_cache_bytes = hip_isa_l1_data_cache_bytes(base_isa);
    return caps;
}

}  // namespace symmetrix::execution
