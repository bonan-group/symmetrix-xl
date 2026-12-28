#pragma once

// Declarations for the C++ readout stage renderers (M1 Task 6). The
// definitions live in jit_stage_render_readout.cpp; the Python renderer in
// foundation_pipeline_codegen.py stays the numerical oracle.

#include <string>
#include <nlohmann/json.hpp>

namespace symmetrix::render {

// Python: render_foundation_pipeline_readout_kernel(variant, channels,
// hidden). Serves the baseline, warp_float, and warp_double variants.
std::string render_readout_kernel(
    const std::string& variant, long long channels, long long hidden,
    bool soft_fp64);

// Python: render_foundation_pipeline_readout_host(channels, hidden).
std::string render_readout_host(long long channels, long long hidden);

std::string render_single_layer_readout_kernel(
    const nlohmann::json& model, const std::string& variant,
    long long channels, long long hidden, bool fp64);

std::string render_single_layer_readout_host(
    const nlohmann::json& model, long long channels, long long hidden, bool fp64);

} // namespace symmetrix::render
