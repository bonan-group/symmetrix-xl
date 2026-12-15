#pragma once

// Renderer bodies for the MH1 `r` stage family (M2 Task 4): the per-layer
// projected radial spline stages r0_forward / r0_reverse / r1_forward /
// r1_reverse. The dispatch, stage identity, and the renderable-stage table
// stay in jit_stage_render_mh1.cpp; this TU owns only the radial emission,
// keeping the m-family body (Task 5) a sibling rather than a second dispatch
// arm inside the seam TU.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::render {

// One rendered MH1 radial stage translation unit. `stage` is a sequence-v1
// radial slot name (r0_forward .. r1_reverse); `reverse` is the slot
// direction the sequence declares (the family rejects a name whose suffix
// disagrees); `model` carries the projected MH1 contract payload the registry
// builds ({"interaction": ...}, the same interaction descriptor the
// whole-module spline_r renderer consumes); `target` is "sm_120" (device
// kernels) or "host" (sequential C++ bodies behind the same entry points).
// Rejects with std::invalid_argument, naming the parameter, for a non-radial
// stage, an unknown target, or a contract payload that is not a tied-channel
// UVU interaction.
std::string render_mh1_radial_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target);

} // namespace symmetrix::render
