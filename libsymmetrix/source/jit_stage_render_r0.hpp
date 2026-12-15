#pragma once

// Declarations for the C++ R0 stage renderers (M1 Task 6). The definitions
// live in jit_stage_render_r0.cpp; the Python renderer in
// foundation_pipeline_r0_codegen.py stays the numerical oracle.

#include <nlohmann/json.hpp>
#include <string>

namespace symmetrix::render {

// Python: render_r0_stage_kernels(model_data, stage=..., variant=...).
// Serves the baseline variant; "stage" is "r0_forward" or "r0_reverse".
std::string render_r0_stage_kernels(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant);

// Python: render_foundation_pipeline_r0_forward_host / ..._reverse_host.
std::string render_r0_forward_host(const nlohmann::json& model);
std::string render_r0_reverse_host(const nlohmann::json& model);
// The opt-in deterministic r0_reverse host body: the host schedule is
// receiver-serial per row, so it keeps the baseline host body. The device
// deterministic body is served through render_r0_stage_kernels above.
std::string render_r0_reverse_deterministic_host(const nlohmann::json& model);

} // namespace symmetrix::render
