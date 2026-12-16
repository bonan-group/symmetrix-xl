#pragma once

// Renderer bodies for the MH1 `m` stage family (M2 Task 5): the per-layer UVU
// tensor-product message contraction stages m0_forward / m0_reverse /
// m1_forward / m1_reverse. The dispatch, stage identity, and the renderable
// table stay in jit_stage_render_mh1.cpp; this TU owns only the message
// emission, the sibling of the radial family body in
// jit_stage_render_mh1_r.cpp.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::render {

// One rendered MH1 message stage translation unit. `stage` is a sequence-v1
// message slot name (m0_forward .. m1_reverse); `reverse` is the slot
// direction the sequence declares (the family rejects a name whose suffix
// disagrees); `model` carries the projected MH1 contract payload the registry
// builds ({"interaction": ...}); `target` is "sm_120" (device kernels) or
// "host" (sequential C++ bodies behind the same entry points). Rejects with
// std::invalid_argument, naming the parameter, for a non-message stage, an
// unknown target, or a contract payload whose paths are not channel-tied UVU
// instructions.
std::string render_mh1_message_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target);

} // namespace symmetrix::render
