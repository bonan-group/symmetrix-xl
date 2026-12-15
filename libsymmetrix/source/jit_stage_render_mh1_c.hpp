#pragma once

// Renderer bodies for the MH1 `c` stage family (M3 Task 2): the per-layer
// pair-conditioning stages c0_forward / c0_reverse / c1_forward / c1_reverse.
// The dispatch, stage identity, and the renderable-stage table stay in
// jit_stage_render_mh1.cpp; this TU owns only the conditioning emission, the
// sibling of the radial and message family bodies.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::render {

// One rendered MH1 conditioning stage translation unit. `stage` is a
// sequence-v2 conditioning slot name (c0_forward .. c1_reverse); `reverse` is
// the slot direction the sequence declares (the family rejects a name whose
// suffix disagrees); `model` carries the projected MH1 interaction
// descriptor the registry builds ({"conditioned_prefix": ..., "density":
// ...} — the same per-layer
// projected interaction entry the radial and message families consume,
// carrying the conditioner networks' layout metadata); `target` is "sm_120"
// (device kernels) or "host"
// (sequential C++ bodies behind the same entry points). Rejects with
// std::invalid_argument, naming the parameter, for a non-conditioning stage,
// an unknown target, or a payload whose networks are not the scalar-density +
// phi-prefix pair the stage ABI encodes.
std::string render_mh1_conditioning_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target);

} // namespace symmetrix::render
