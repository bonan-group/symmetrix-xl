#pragma once

// Renderer bodies for the MH1 `h` stage family (M3 Task 3): the per-layer
// node-program stages h0_forward / h0_reverse / h1_forward / h1_reverse.
// The dispatch, stage identity, and the renderable-stage table stay in
// jit_stage_render_mh1.cpp; this TU owns only the node-program emission, the
// sibling of the radial, message, and conditioning family bodies.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::render {

// One rendered MH1 node-program stage translation unit. `stage` is a
// sequence-v2 node-program slot name (h0_forward .. h1_reverse); `reverse`
// is the slot direction the sequence declares (the family rejects a name
// whose suffix disagrees); `model` carries the projected MH1 contract payload
// the registry builds ({"node_program": {"linears", "gate", "product"}}, the
// per-layer node-program descriptors the whole-module v4 node emitters
// consume); `target` is "sm_120" (device kernels) or "host" (sequential C++
// bodies behind the same entry points). Rejects with std::invalid_argument,
// naming the parameter, for a non-node-program stage, an unknown target, or a
// payload whose linears/gate/product are not the gated-residual node program
// the stage ABI encodes.
std::string render_mh1_node_program_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target);

} // namespace symmetrix::render
