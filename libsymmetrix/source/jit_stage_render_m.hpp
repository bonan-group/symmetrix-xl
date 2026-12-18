#pragma once

// C++ port of the M stages of symmetrix.foundation_pipeline_codegen
// (M1 Task 7): m0_forward / m0_reverse / m1_forward / m1_reverse device
// kernels, the host baseline bodies, and the shared
// pipeline_component_offset_v1 addressing helper.

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace symmetrix::render {

// Python: render_m_stage_kernels(model_data, stage=..., variant=...)
// (foundation_pipeline_codegen.py:683-708). Serves the sm_120 device
// target; the Python renderer stays the production path and oracle.
std::string render_m_stage_source(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, bool fp64);

// Python: render_m_stage_kernels_host(model_data, stage=..., variant=...)
// (foundation_pipeline_codegen.py:711-852). Baseline-only host bodies.
std::string render_m_stage_source_host(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, bool fp64);

struct M1ReadoutArithmetic {
    long long input_components = 0;
    long long output_components = 0;
    long long value_count = 0;
    std::string forward;
    std::string weighted_forward;
    std::string weighted_reverse;
    std::string reverse;
};

// Canonical M1 value/basis DAG lines shared by the standalone M stages and
// the single-layer fused readout. The caller supplies the desired indentation.
M1ReadoutArithmetic render_m1_readout_arithmetic(
    const nlohmann::json& model, const std::string& indent, bool fp64);

// Python: render_pipeline_addressing(target, channels=...)
// (foundation_pipeline_codegen.py:621-643). ``channels`` absent encodes
// the Python None default (the qualified 128 literal).
std::string render_pipeline_addressing(
    const std::string& target, std::optional<long long> channels);

} // namespace symmetrix::render
