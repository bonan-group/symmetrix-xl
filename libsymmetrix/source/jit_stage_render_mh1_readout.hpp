#pragma once

// Renderer body for the MH1 `readout` stage family (M3 Task 4): the
// model-wide readout slot whose single artifact covers both layers' readout
// blocks plus the adjoint seeding (M3 ledger Ruling 3). The dispatch, stage
// identity, and the renderable-stage table stay in jit_stage_render_mh1.cpp;
// this TU owns only the readout emission, the last sibling of the radial,
// message, conditioning, and node-program family bodies.

#include <nlohmann/json.hpp>

#include <string>

namespace symmetrix::render {

// The readout launch geometry. The renderer emits these as source literals and
// the operator-module launcher must dispatch exactly this shape, so both sides
// read the same constants instead of restating them: one node per 16-lane
// group of the block, the groups keyed off `threadIdx.x` alone, so the node
// ownership is independent of the hardware lane width (CUDA's 32-lane warps
// and AMD's 64-lane wavefronts both own the same node per group), for
// `mh1_readout_nodes_per_block` nodes per block.
inline constexpr int mh1_readout_threads_per_block = 128;
inline constexpr int mh1_readout_lanes_per_node = 16;
inline constexpr int mh1_readout_nodes_per_block =
    mh1_readout_threads_per_block / mh1_readout_lanes_per_node;

// One rendered MH1 readout stage translation unit. `stage` must be the
// sequence-v2 model-wide slot name "readout" and `reverse` must be false
// (the family has no reverse slot: the adjoint seeding is part of the one
// artifact); `model` carries the projected MH1 contract payload the registry
// builds ({"readouts": [...]}, both layers' readout descriptors plus their
// packed parameter layouts); `target` is "sm_120" (device kernels) or "host"
// (sequential C++ bodies behind the same entry point). Rejects with
// std::invalid_argument, naming the parameter, for anything else.
std::string render_mh1_readout_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target);

} // namespace symmetrix::render
