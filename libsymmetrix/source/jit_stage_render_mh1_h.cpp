// MH1 node-program (`h`) stage renderer bodies (M3 Task 3): h0_forward,
// h1_forward, h0_reverse, and h1_reverse.
//
// These are the C++ emitters for the per-layer node program the MH1 monolith
// executes as the tail of every layer's forward walk and the head of every
// reverse walk: the residual (linear_res) and skip (skip_tp) linears, the
// message linear (linear_1), the linear-over-density normalization, the
// multi-block silu/sigmoid gate, the interaction linear (linear_2), and the
// agnostic correlation-three symmetric-contraction product with its output
// linear (mace_nonlinear_kokkos_impl.tpp, the `h` block of the per-layer
// forward loop and its unfused reverse chain, plus the pre-reverse
// previous-layer writes). The whole-module path keeps rendering the same
// owners from Python (mh1_jit_codegen's node linear/gate/product/
// normalization emitters over the v4 contract's node_program descriptor);
// this renderer composes the same primitives in C++ for the stage artifact
// path, so a stage artifact and the whole-module owner are the same algebra
// emitted twice.
//
// Faithfulness rules (mirroring the radial, message, and conditioning
// families, plus the Task-3 ledger rulings):
//   - every parameter offset and layer extent is COMPUTED text from the
//     projected node-program descriptors (never transcribed). The packed
//     runtime parameter array is the renderer's own single-source layout
//     (Ruling 23): [linear_up, linear_res, skip, linear_1, linear_2,
//     product_linear, alpha, density_scale] — the monolith v4 runtime order
//     minus the node embedding, whose only consumer is the `e` interlude.
//     Per linear: path weights row-major in path order, then bias and the
//     (declared but unread) output_mask segment in the v4 generated-helper
//     parameter layout (mul_ir per output block); the two runtime scalars
//     close the array. The projector resolves every output block's mask at
//     generation time: written blocks carry no mask multiply, unwritten
//     blocks are provably zero and emit no work at all, so no emitted body
//     loads the mask segment. Product coefficients are the agnostic
//     folded-correlation pack (term-major x channels, one element). The two
//     runtime scalars are the model's alpha and the M2.4 fold's derived
//     beta/alpha (`density_scale`) — the projected contract stays
//     parameter-free, so the emitted body indexes them, never inlines them.
//   - `linear_1` and its bias are pre-scaled by 1/alpha at load time (M2.4
//     Task 4), and every normalization is the exact identity
//     `1/(alpha + beta*density) = (1/alpha) / (1 + density_scale*density)`.
//     The emitted bodies therefore divide by `1 + density_scale*density`,
//     read `density_scale`, and never load beta; the density adjoint is
//     `-density_scale * value / normalization^2` in the same derived
//     variable. The residual and skip terms are added outside the divide, so
//     their weights and biases stay unscaled.
//   - the linears are IN-SLOT per-node path programs (Ruling 22): one owner
//     lane per node computes the whole serial chain, in the emitted
//     statement order — linear_up first, the normalization seam (the
//     linear_res forward, then linear_1 through the inverse-scaled
//     `_forward_add_scaled`: multiply by the precomputed inverse of
//     `1 + density_scale*density`, then the residual is already in place),
//     gate,
//     linear_2, skip, and the product (contract + output linear + skip
//     add) — so every output element has exactly one owner, no atomics,
//     and no reduction order. The forward's `contracted` stack buffer is
//     sized from product.output_dimension — the width the product body
//     writes and its output linear reads (the monolith arena sizing), not
//     the angular input width.
//   - the reverse is the monolith's unfused adjoint chain in the emitted
//     statement order, consuming the forward-retained seam state (the
//     upstream A/X/Tg reuse): `retained_pre_gate` and
//     `retained_interaction_output` replace the normalization/gate/linear_2
//     recompute, so the forward launch is the h stage's own tape. The Host
//     body runs the chain over the FULL node range — product reverse ->
//     linear_2 reverse -> gate reverse from the retained pre_gate into the
//     distinct global `pre_gate_adjoint` -> linear_res reverse BEFORE the
//     density dot -> the density-adjoint dot accumulated into one
//     `density_value` scalar (bias part first, then per-path dots,
//     the linear_1 forward value recomputed bit-identically from
//     `messages`), written once as
//     `-density_scale*density_value/(norm*norm)` ->
//     `pre_gate_adjoint /= norm` -> linear_1 reverse, then the pre-reverse
//     previous-layer writes: skip zero-then-accumulate first, then linear_up
//     adds onto that through the `up_input_adjoint` scratch (the reference
//     association; Ruling 24). Running each phase over the whole range is
//     bitwise: every node's arithmetic is unchanged, and the phase state is
//     the ABI's global adjoint arenas, so each linear's transposed panel pack
//     is paid once per stage instead of once per six-node block. The
//     Host density-adjoint dot and the fused device density reduction are
//     guarded on `density_scale != 0` (a gated model has beta == 0, hence
//     density_scale == 0, so the dot is dead work);
//     that branch writes `density_adjoint` as exact zero. At layer 0 the
//     body never touches `up_adjoint` or `previous_layer_adjoint` — the
//     oracle computes no layer-0 up adjoint and no previous layer exists.
//   - `previous_layer_adjoint` is an overwrite output: skip_reverse
//     zeroes-then-accumulates it and linear_up_reverse adds onto that, in
//     that order (the caller's buffer content is discarded); its rows are
//     the layer input width (Ruling 26);
//     `message_adjoint` / `up_adjoint` / `density_adjoint` are single-owner
//     overwrite outputs with the linear-reverse zero-init semantics.
//   - the device artifacts launch exactly one node per 128-thread block (the
//     native launcher's geometry), so their helpers spread a node's
//     independent output/source elements, gate channels, and product
//     channels over the block via `threadIdx.x`/`blockDim.x`; every element
//     keeps its serial source/target association, every path keeps its
//     order, every zero-init/accumulation pair and every produced row is
//     separated by `__syncthreads()`. The device density reuses each raw
//     weight across angular components and combines target-strided partials
//     in a fixed 128-slot shared tree. M2.4 moved the bias-free layer-1
//     (retained-seam) density dot into the normalize phase, after the divide,
//     so a bias-free layer 1 emits no density phase; only the direct arm
//     (layer 0, or a layer-1 residual that carries a bias) still does, and it
//     runs the same 128-slot tree. The host artifacts keep the serial
//     bodies byte for byte, and the grid-stride
//     one-thread-per-node up interlude calls its own serial linear_up helper
//     so its arithmetic is unchanged.
//
// Host-side code only: no Kokkos headers. The device source compiles under
// NVRTC; the host source compiles as a plain C++ shared library. The exported
// stage entry points sit at global scope with C linkage; every helper lives in
// the anonymous namespace.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_mh1_h.hpp"
#include "mh1_pipeline_abi.h"
#include "tree_product_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace symmetrix::render {
namespace {

constexpr int mh1_node_program_launch_threads = 128;

// ---------------------------------------------------------------------------
// Contract extraction: the five node linears, the gate, and the product of
// one layer, exactly as mh1_jit_codegen's v4 node emitters read them from
// normalize_execution_mh1_v4_contract(contract)["node_program"]["layers"][L].
// ---------------------------------------------------------------------------

struct Mh1NodeLinearBlock {
    int offset = 0;
    int multiplicity = 0;
    int components = 0;
    int l = 0;
    int parity = 0;  // 0 = even, 1 = odd; only used by l-major validation.
};

// One l-major slab of a linear's input or output tensor:
//   addr(l, node, m, j) = N*prefix_elems + (node*rows_per_node + m)*row_width + j
// with 64-bit products in the emitted kernels. `blocks` indexes the tensor's
// projected block list; same-l blocks must be contiguous and ascending in the
// projected order, and each block's components must equal rows_per_node.
struct Mh1LmajorLevel {
    int l = 0;
    int rows_per_node = 0;
    int row_width = 0;
    int prefix_elems = 0;
    std::vector<int> blocks;
};

struct Mh1NodeLinearPath {
    int input_block = 0;
    int output_block = 0;
    int input_multiplicity = 0;
    int output_multiplicity = 0;
    int width = 0;
    int input_base = 0;
    int output_base = 0;
    double path_weight = 1.0;
    int weight_offset = 0;
    int weight_count = 0;
};

struct Mh1NodeLinear {
    int input_dimension = 0;
    int output_dimension = 0;
    std::vector<Mh1NodeLinearBlock> input_blocks;
    std::vector<Mh1NodeLinearBlock> output_blocks;
    std::vector<Mh1LmajorLevel> input_levels;
    std::vector<Mh1LmajorLevel> output_levels;
    std::vector<Mh1NodeLinearPath> paths;
    // Per-output-block resolution exported by the projector: true when an
    // instruction writes the block (its mask is exactly 1.0, so generated
    // code applies none), false when the block is provably zero (no GEMM and
    // no epilogue). The packed output_mask segment stays declared so the
    // parameter layout is unchanged; generated code never reads it.
    std::vector<bool> output_written;
    int weight_offset = 0;
    int bias_offset = 0;
    int bias_count = 0;
    int parameter_count = 0;
    // The linear's base offset inside the stage's packed linear_parameters
    // array (Ruling 23 packing order), assigned after all extraction.
    int pack_offset = 0;
    // Base of this linear's transposed [target][source] panels.
    int panel_offset = 0;
};

struct Mh1GateScalarBlock {
    int multiplicity = 0;
    // Block position inside the scalars section (input and output share it).
    int offset = 0;
    double constant = 0.0;
};

struct Mh1GatePairing {
    int multiplicity = 0;
    int width = 0;
    int gate_offset = 0;
    int gated_offset = 0;
    int output_offset = 0;
    double constant = 0.0;
};

struct Mh1NodeGate {
    int input_dimension = 0;
    int scalar_dimension = 0;
    int gate_dimension = 0;
    int gated_dimension = 0;
    int output_dimension = 0;
    std::vector<Mh1GateScalarBlock> scalar_blocks;
    std::vector<Mh1GatePairing> pairings;
};

struct Mh1ProductTerm {
    int degree = 0;
    std::vector<int> angular_indices;
};

struct Mh1ProductComponent {
    int output_component_offset = 0;
    int term_begin = 0;
    int term_end = 0;
};

struct Mh1NodeProduct {
    int channels = 0;
    int input_dimension = 0;
    int output_dimension = 0;
    std::vector<int> angular_layout;
    std::vector<Mh1ProductTerm> terms;
    std::vector<Mh1ProductComponent> components;
    Mh1NodeLinear linear;
    // l-major slabs of the three tensors the product touches: the angular
    // input (linear_2's output), the contracted row (product linear's input)
    // and the product output (product linear's output).
    std::vector<Mh1LmajorLevel> input_levels;
    std::vector<Mh1LmajorLevel> contracted_levels;
    std::vector<Mh1LmajorLevel> output_levels;
};

// Upstream's raw product tree (`Tables<L>`), bound at render time. The shared
// core owns the plan payload, the weight layout, and the `tree_eval`
// statement sequence; this renderer supplies only the l-major slab addresses.
using Mh1ProductTree = tree_product::Plan;
using Mh1ProductTreeChannel = tree_product::Channel;


int mh1_node_program_reverse_panel_elements(const Mh1NodeLinear& linear);

struct Mh1NodeProgram {
    Mh1NodeLinear linear_up;
    Mh1NodeLinear linear_res;
    Mh1NodeLinear skip;
    Mh1NodeLinear linear_1;
    Mh1NodeLinear linear_2;
    Mh1NodeGate gate;
    Mh1NodeProduct product;
    Mh1ProductTree product_tree;
    // Offsets of the two runtime scalars inside the packed linear_parameters.
    int normalization_offset = 0;
    int normalization_parameter_count = 0;
};

std::string mh1_node_program_h0_residual_add_body(
    const Mh1NodeProgram& contract, const std::string& indent,
    bool block_parallel);

const nlohmann::json& mh1_node_program_member(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const auto entry = parent.find(key);
    if (entry == parent.end())
        reject(
            std::string("MH1 node_program ") + role + " contract is missing '"
            + key + "'");
    return *entry;
}

long long mh1_node_program_int(
    const nlohmann::json& parent, const char* key, const char* role)
{
    const nlohmann::json& value = mh1_node_program_member(parent, key, role);
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            std::string("MH1 node_program ") + role + " field '" + key
            + "' must be an integer");
    return value.get<long long>();
}

long long mh1_node_program_value_int(const nlohmann::json& value)
{
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            "MH1 node_program contract value must be an integer, got "
            + value.dump());
    return value.get<long long>();
}

double mh1_node_program_value_number(
    const nlohmann::json& value, const char* role)
{
    if (!value.is_number())
        reject(
            std::string("MH1 node_program ") + role
            + " contract value must be numeric, got " + value.dump());
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 node_program ") + role
            + " contract value must be finite");
    return number;
}

// Scalar(<%.17g>) in the emitted text — round-trip-precise, like the sibling
// families' scalar literals.
std::string mh1_node_program_scalar(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string("Scalar(") + buffer + ")";
}

Mh1NodeLinearBlock mh1_node_program_block(
    const nlohmann::json& value, const char* role, int index)
{
    if (!value.is_object())
        reject(
            std::string("MH1 node_program ") + role + " block "
            + std::to_string(index) + " is not an object");
    Mh1NodeLinearBlock block;
    block.offset = static_cast<int>(mh1_node_program_int(value, "offset", role));
    block.multiplicity = static_cast<int>(
        mh1_node_program_int(value, "multiplicity", role));
    block.components = static_cast<int>(
        mh1_node_program_int(value, "components", role));
    block.l = static_cast<int>(mh1_node_program_int(value, "l", role));
    const nlohmann::json& parity =
        mh1_node_program_member(value, "parity", role);
    if (!parity.is_string()
        || (parity.get<std::string>() != "e"
            && parity.get<std::string>() != "o"))
        reject(
            std::string("MH1 node_program ") + role + " block "
            + std::to_string(index) + " parity must be 'e' or 'o'");
    block.parity = parity.get<std::string>() == "o" ? 1 : 0;
    if (block.multiplicity <= 0 || block.components <= 0)
        reject(
            std::string("MH1 node_program ") + role + " block "
            + std::to_string(index) + " extents must be positive");
    if (block.l < 0 || block.components != 2 * block.l + 1)
        reject(
            std::string("MH1 node_program ") + role + " block "
            + std::to_string(index)
            + " must have components == 2*l+1 for the l-major layout");
    return block;
}

// Group a projected block list into l-major slabs. Same-l blocks must be
// contiguous and ascending in the projected order (the contract guarantees
// this; a reordered projection would silently produce the wrong prefixes).
std::vector<Mh1LmajorLevel> mh1_node_program_lmajor_levels(
    const std::vector<Mh1NodeLinearBlock>& blocks, const char* role)
{
    std::vector<Mh1LmajorLevel> levels;
    int prefix = 0;
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        const Mh1NodeLinearBlock& block = blocks[index];
        if (levels.empty() || levels.back().l != block.l) {
            if (!levels.empty() && block.l < levels.back().l)
                reject(
                    std::string("MH1 node_program ") + role
                    + " l-major blocks are not ascending in l");
            Mh1LmajorLevel level;
            level.l = block.l;
            level.rows_per_node = 2 * block.l + 1;
            level.prefix_elems = prefix;
            levels.push_back(level);
        }
        Mh1LmajorLevel& level = levels.back();
        level.blocks.push_back(static_cast<int>(index));
        level.row_width += block.multiplicity;
        prefix += (2 * block.l + 1) * block.multiplicity;
    }
    return levels;
}

// The within-row base of `block_index` inside its l-major slab.
int mh1_node_program_lmajor_within(
    const std::vector<Mh1NodeLinearBlock>& blocks,
    const std::vector<Mh1LmajorLevel>& levels, int block_index)
{
    for (const Mh1LmajorLevel& level : levels) {
        int within = 0;
        for (int candidate : level.blocks) {
            if (candidate == block_index)
                return within;
            within += blocks[static_cast<std::size_t>(candidate)].multiplicity;
        }
    }
    reject(
        "MH1 node_program l-major block is missing from its slab levels");
}

// A node-major element offset decomposed into its l-major slab position:
// the level, the angular component m and the column within the level row.
// The projected tensor keeps ascending-l block order, so the level prefix is
// also the node-major offset of the level's first component.
struct Mh1LmajorSlot {
    int l = 0;
    int rows_per_node = 0;
    int row_width = 0;
    int prefix = 0;
    int m = 0;
    int within = 0;
};

Mh1LmajorSlot mh1_node_program_lmajor_slot(
    const std::vector<Mh1LmajorLevel>& levels, int offset, const char* role)
{
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        if (offset >= level.prefix_elems
            && offset < level.prefix_elems + extent) {
            const int local = offset - level.prefix_elems;
            Mh1LmajorSlot slot;
            slot.l = level.l;
            slot.rows_per_node = level.rows_per_node;
            slot.row_width = level.row_width;
            slot.prefix = level.prefix_elems;
            slot.m = local / level.row_width;
            slot.within = local % level.row_width;
            return slot;
        }
    }
    reject(
        std::string("MH1 node_program ") + role
        + " offset is outside every l-major slab");
}

// One projected block's l-major slab position. A block owns every component
// of its level rows, so its emitted address always takes the component from
// the caller's loop variable and only the level plus the block's channel base
// inside the level row are fixed. Deriving that base from `block.offset` is
// wrong whenever a level holds several blocks: node-major order is
// block-major (all components of one block, then the next block) while the
// l-major row is channel-major across the level's blocks.
Mh1LmajorSlot mh1_node_program_lmajor_block_slot(
    const std::vector<Mh1NodeLinearBlock>& blocks,
    const std::vector<Mh1LmajorLevel>& levels, int block_index,
    const char* role)
{
    for (const Mh1LmajorLevel& level : levels) {
        for (int candidate : level.blocks) {
            if (candidate != block_index)
                continue;
            Mh1LmajorSlot slot;
            slot.l = level.l;
            slot.rows_per_node = level.rows_per_node;
            slot.row_width = level.row_width;
            slot.prefix = level.prefix_elems;
            slot.m = 0;
            slot.within = mh1_node_program_lmajor_within(
                blocks, levels, block_index);
            return slot;
        }
    }
    reject(
        std::string("MH1 node_program ") + role
        + " block is missing from its l-major slab levels");
}

// `tensor + N*prefix + (node*rows_per_node + m)*row_width + within`, the
// 64-bit l-major address of the slot's row base.
std::string mh1_node_program_lmajor_base_m(
    const Mh1LmajorSlot& slot, const std::string& tensor,
    const std::string& node, const std::string& nodes,
    const std::string& component)
{
    std::string text = tensor + " + static_cast<std::int64_t>(" + nodes
        + ") * " + std::to_string(slot.prefix)
        + " + (static_cast<std::int64_t>(" + node + ") * "
        + std::to_string(slot.rows_per_node) + " + " + component + ") * "
        + std::to_string(slot.row_width);
    if (slot.within != 0)
        text += " + " + std::to_string(slot.within);
    return "(" + text + ")";
}

std::string mh1_node_program_lmajor_base(
    const Mh1LmajorSlot& slot, const std::string& tensor,
    const std::string& node, const std::string& nodes)
{
    return mh1_node_program_lmajor_base_m(
        slot, tensor, node, nodes, std::to_string(slot.m));
}

// Zero every element of a tensor's l-major slabs for one node range. The
// caller's `node` expression must be a loop variable over [0, nodes).
std::string mh1_node_program_lmajor_add_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& target,
    const std::string& source, const std::string& node,
    const std::string& nodes, const std::string& index,
    const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += indent + "for (std::int32_t " + index + " = 0; " + index
            + " < " + std::to_string(extent) + "; ++" + index + ") {\n";
        text += indent + "    const std::int64_t offset = static_cast<std::int64_t>("
            + nodes + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + node + ") * "
            + std::to_string(extent) + " + " + index + ";\n";
        text += indent + "    " + target + "[offset] += " + source + "[offset];\n";
        text += indent + "}\n";
    }
    return text;
}

std::string mh1_node_program_lmajor_zero_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& tensor,
    const std::string& node, const std::string& nodes,
    const std::string& index, const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += indent + "for (std::int32_t " + index + " = 0; " + index
            + " < " + std::to_string(extent) + "; ++" + index + ")\n";
        text += indent + "    " + tensor + "[static_cast<std::int64_t>(" + nodes
            + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + node + ") * "
            + std::to_string(extent) + " + " + index + "] = Scalar(0);\n";
    }
    return text;
}

// Overwrite every element of a tensor's l-major slabs from `source` for one
// node range. M2.2's `add_previous` uses this instead of accumulate: with the
// h1 skip phases deleted the previous-layer arena is not zeroed, so the
// linear_up transpose's result must be copied, never added.
std::string mh1_node_program_lmajor_copy_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& target,
    const std::string& source, const std::string& node,
    const std::string& nodes, const std::string& index,
    const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += indent + "for (std::int32_t " + index + " = 0; " + index
            + " < " + std::to_string(extent) + "; ++" + index + ") {\n";
        text += indent + "    const std::int64_t offset = static_cast<std::int64_t>("
            + nodes + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + node + ") * "
            + std::to_string(extent) + " + " + index + ";\n";
        text += indent + "    " + target + "[offset] = " + source + "[offset];\n";
        text += indent + "}\n";
    }
    return text;
}

// Copy one node's l-major slab rows from a tile-sized source (prefix stride
// `source_nodes`) into the full-N resident array (prefix stride
// `target_nodes`) at `target_node`. Task 4's tiled reverse uses this to gather
// a tile's adjoints back into the full-N arrays the untiled downstream stages
// still consume.
std::string mh1_node_program_lmajor_gather_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& target,
    const std::string& source, const std::string& node,
    const std::string& source_nodes, const std::string& target_node,
    const std::string& target_nodes, const std::string& index,
    const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += indent + "for (std::int32_t " + index + " = 0; " + index
            + " < " + std::to_string(extent) + "; ++" + index + ") {\n";
        text += indent + "    const std::int64_t source_offset =\n"
            + indent + "        static_cast<std::int64_t>(" + source_nodes
            + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + node + ") * "
            + std::to_string(extent) + " + " + index + ";\n";
        text += indent + "    const std::int64_t target_offset =\n"
            + indent + "        static_cast<std::int64_t>(" + target_nodes
            + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + target_node + ") * "
            + std::to_string(extent) + " + " + index + ";\n";
        text += indent + "    " + target + "[target_offset] =\n"
            + indent + "        " + source + "[source_offset];\n";
        text += indent + "}\n";
    }
    return text;
}

// One e3nn linear's projected descriptor, packed exactly like the v4
// generated-helper parameter layout the whole-module emitters consume: path
// weights row-major in path order, then bias and the unread output_mask
// segment in mul_ir order per output block (packed position
// `previous_blocks + channel * components + component`).
Mh1NodeLinear mh1_node_program_linear(
    const nlohmann::json& descriptor, const char* role)
{
    if (!descriptor.is_object())
        reject(
            std::string("MH1 node_program ") + role
            + " must be a projected e3nn linear descriptor");
    const nlohmann::json& blocks =
        mh1_node_program_member(descriptor, "blocks", role);
    const nlohmann::json& input_blocks_value =
        mh1_node_program_member(blocks, "input", role);
    const nlohmann::json& output_blocks_value =
        mh1_node_program_member(blocks, "output", role);
    const nlohmann::json& dimensions =
        mh1_node_program_member(descriptor, "dimensions", role);
    if (!input_blocks_value.is_array() || !output_blocks_value.is_array())
        reject(
            std::string("MH1 node_program ") + role
            + " must list its input and output blocks");
    if (!dimensions.is_object())
        reject(
            std::string("MH1 node_program ") + role
            + " dimensions must be an object");

    Mh1NodeLinear linear;
    linear.input_dimension =
        static_cast<int>(mh1_node_program_int(dimensions, "input", role));
    linear.output_dimension =
        static_cast<int>(mh1_node_program_int(dimensions, "output", role));
    if (linear.input_dimension <= 0 || linear.output_dimension <= 0)
        reject(
            std::string("MH1 node_program ") + role
            + " dimensions must be positive");
    long long declared_input = 0;
    for (std::size_t index = 0; index < input_blocks_value.size(); ++index) {
        const Mh1NodeLinearBlock block = mh1_node_program_block(
            input_blocks_value[index], role, static_cast<int>(index));
        declared_input +=
            static_cast<long long>(block.multiplicity) * block.components;
        linear.input_blocks.push_back(block);
    }
    long long declared_output = 0;
    for (std::size_t index = 0; index < output_blocks_value.size(); ++index) {
        const Mh1NodeLinearBlock block = mh1_node_program_block(
            output_blocks_value[index], role, static_cast<int>(index));
        declared_output +=
            static_cast<long long>(block.multiplicity) * block.components;
        linear.output_blocks.push_back(block);
    }
    if (declared_input != linear.input_dimension
        || declared_output != linear.output_dimension)
        reject(
            std::string("MH1 node_program ") + role
            + " block extents disagree with its declared dimensions");

    const nlohmann::json& instructions =
        mh1_node_program_member(descriptor, "instructions", role);
    if (!instructions.is_array())
        reject(
            std::string("MH1 node_program ") + role
            + " must list its instructions");
    int weight_count = 0;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const nlohmann::json& raw = instructions[index];
        if (!raw.is_object())
            reject(
                std::string("MH1 node_program ") + role + " instruction "
                + std::to_string(index) + " is not an object");
        const long long input_index =
            mh1_node_program_int(raw, "input_block", role);
        const long long output_index =
            mh1_node_program_int(raw, "output_block", role);
        if (input_index < 0
            || input_index
                >= static_cast<long long>(linear.input_blocks.size())
            || output_index < 0
            || output_index
                >= static_cast<long long>(linear.output_blocks.size()))
            reject(
                std::string("MH1 node_program ") + role + " instruction "
                + std::to_string(index) + " names an out-of-range block");
        const nlohmann::json& path_shape_value =
            mh1_node_program_member(raw, "path_shape", role);
        if (!path_shape_value.is_array() || path_shape_value.size() != 2)
            reject(
                std::string("MH1 node_program ") + role + " instruction "
                + std::to_string(index) + " path_shape must be a pair");
        Mh1NodeLinearPath path;
        path.input_block = static_cast<int>(input_index);
        path.output_block = static_cast<int>(output_index);
        path.input_multiplicity =
            linear.input_blocks[path.input_block].multiplicity;
        path.output_multiplicity =
            linear.output_blocks[path.output_block].multiplicity;
        path.width = linear.input_blocks[path.input_block].components;
        path.input_base = linear.input_blocks[path.input_block].offset;
        path.output_base = linear.output_blocks[path.output_block].offset;
        if (mh1_node_program_value_int(path_shape_value[0])
                != path.input_multiplicity
            || mh1_node_program_value_int(path_shape_value[1])
                != path.output_multiplicity)
            reject(
                std::string("MH1 node_program ") + role + " instruction "
                + std::to_string(index)
                + " path_shape is inconsistent with its blocks");
        const auto path_weight_entry = raw.find("path_weight");
        if (path_weight_entry != raw.end())
            (void)mh1_node_program_value_number(*path_weight_entry, role);
        // Load-time reduction folds the raw path weight into this linear's
        // packed weights. Every emitted scale, including cuBLAS alpha, is 1.
        path.path_weight = 1.0;
        path.weight_offset = weight_count;
        path.weight_count = path.input_multiplicity * path.output_multiplicity;
        weight_count += path.weight_count;
        linear.paths.push_back(path);
    }

    const nlohmann::json& runtime_parameters =
        mh1_node_program_member(descriptor, "runtime_parameters", role);
    const nlohmann::json& segments =
        mh1_node_program_member(runtime_parameters, "segments", role);
    if (!segments.is_array() || segments.size() != 3)
        reject(
            std::string("MH1 node_program ") + role
            + " runtime_parameters must declare weight, bias, and output_mask "
              "segments");
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const nlohmann::json& segment = segments[index];
        if (!segment.is_object())
            reject(
                std::string("MH1 node_program ") + role + " segment "
                + std::to_string(index) + " is not an object");
        const auto name_entry = segment.find("name");
        if (name_entry == segment.end() || !name_entry->is_string())
            reject(
                std::string("MH1 node_program ") + role + " segment "
                + std::to_string(index) + " must name its role");
        const std::string name = name_entry->get<std::string>();
        const long long offset = mh1_node_program_int(segment, "offset", role);
        const long long count = mh1_node_program_int(segment, "count", role);
        if (name == "weight") {
            if (offset != 0 || count != weight_count)
                reject(
                    std::string("MH1 node_program ") + role
                    + " weight segment must cover every path weight");
            linear.weight_offset = static_cast<int>(offset);
        } else if (name == "bias") {
            long long scalar_outputs = 0;
            for (const Mh1NodeLinearBlock& block : linear.output_blocks)
                if (block.l == 0)
                    scalar_outputs += block.multiplicity;
            if (count != 0 && count != scalar_outputs)
                reject(
                    std::string("MH1 node_program ") + role
                    + " bias segment must be empty or cover the scalar "
                      "outputs");
            linear.bias_offset = static_cast<int>(offset);
            linear.bias_count = static_cast<int>(count);
        } else if (name == "output_mask") {
            if (count != linear.output_dimension)
                reject(
                    std::string("MH1 node_program ") + role
                    + " output_mask segment must be output-wide");
            // Declared (the packed layout is unchanged) but never read: the
            // projector resolved every output element at generation time.
        } else {
            reject(
                std::string("MH1 node_program ") + role
                + " has an unknown runtime parameter segment '" + name + "'");
        }
    }
    linear.parameter_count = static_cast<int>(
        mh1_node_program_int(runtime_parameters, "parameter_count", role));

    // The generation-time output-mask resolution the projector exported. A
    // bundle without it predates the resolution and fails closed here.
    const auto written_entry = descriptor.find("output_written");
    if (written_entry == descriptor.end() || !written_entry->is_array())
        reject(
            std::string("MH1 node_program ") + role
            + " must declare its output_written resolution");
    if (written_entry->size() != linear.output_blocks.size())
        reject(
            std::string("MH1 node_program ") + role
            + " output_written must resolve every output block");
    for (std::size_t index = 0; index < written_entry->size(); ++index) {
        const nlohmann::json& value = (*written_entry)[index];
        if (!value.is_boolean())
            reject(
                std::string("MH1 node_program ") + role + " output_written["
                + std::to_string(index) + "] must be a boolean");
        linear.output_written.push_back(value.get<bool>());
    }
    for (const Mh1NodeLinearPath& path : linear.paths)
        if (!linear.output_written[static_cast<std::size_t>(path.output_block)])
            reject(
                std::string("MH1 node_program ") + role + " output block "
                + std::to_string(path.output_block)
                + " is written by a path but resolved as unwritten");

    linear.input_levels =
        mh1_node_program_lmajor_levels(linear.input_blocks, role);
    linear.output_levels =
        mh1_node_program_lmajor_levels(linear.output_blocks, role);
    // The l-major K concatenation is only defined when each l's paths appear
    // in the projected block order, cover its whole row width, and carry one
    // uniform path weight (one descriptor per l has one scalar).
    for (const Mh1LmajorLevel& level : linear.input_levels) {
        int covered = 0;
        int path_count = 0;
        int target_block = -1;
        double path_weight = 1.0;
        bool have_weight = false;
        std::size_t block_cursor = 0;
        for (const Mh1NodeLinearPath& path : linear.paths) {
            if (linear.input_blocks[static_cast<std::size_t>(path.input_block)]
                    .l
                != level.l)
                continue;
            const Mh1NodeLinearBlock& block = linear.input_blocks[
                static_cast<std::size_t>(path.input_block)];
            if (block_cursor >= level.blocks.size()
                || level.blocks[block_cursor] != path.input_block)
                reject(
                    std::string("MH1 node_program ") + role
                    + " multi-path l=" + std::to_string(level.l)
                    + " instructions are not grouped in projected block order");
            ++block_cursor;
            if (linear.output_blocks[
                    static_cast<std::size_t>(path.output_block)]
                    .l
                != level.l)
                reject(
                    std::string("MH1 node_program ") + role
                    + " instruction crosses l-major slabs");
            if (target_block >= 0 && target_block != path.output_block)
                reject(
                    std::string("MH1 node_program ") + role + " l="
                    + std::to_string(level.l)
                    + " paths target different output blocks; the fused "
                      "KxN descriptor carries one output block per l");
            target_block = path.output_block;
            covered += path.input_multiplicity;
            ++path_count;
            if (!have_weight) {
                path_weight = path.path_weight;
                have_weight = true;
            } else if (path.path_weight != path_weight)
                reject(
                    std::string("MH1 node_program ") + role
                    + " multi-path l=" + std::to_string(level.l)
                    + " has nonuniform path_weight; the l-major descriptor "
                      "carries one scalar per l");
        }
        if (covered == 0)
            continue;
        if (covered != level.row_width
            || block_cursor != level.blocks.size())
            reject(
                std::string("MH1 node_program ") + role + " l="
                + std::to_string(level.l)
                + " paths do not cover the l-major row width");
        const Mh1LmajorLevel* output_level = nullptr;
        for (const Mh1LmajorLevel& candidate : linear.output_levels)
            if (candidate.l == level.l)
                output_level = &candidate;
        if (output_level == nullptr || output_level->blocks.size() != 1
            || output_level->blocks.front() != target_block)
            reject(
                std::string("MH1 node_program ") + role + " l="
                + std::to_string(level.l)
                + " must target exactly one output block; inactive output "
                  "levels keep no GEMM descriptor");
    }
    return linear;
}

// The mul_ir packed parameter base of one output block: the sum of the
// preceding blocks' `multiplicity * components`.
int mh1_node_program_packed_base(
    const std::vector<Mh1NodeLinearBlock>& blocks, int block_index)
{
    int packed_base = 0;
    for (int index = 0; index < block_index; ++index)
        packed_base += blocks[static_cast<std::size_t>(index)].multiplicity
            * blocks[static_cast<std::size_t>(index)].components;
    return packed_base;
}

// The mul_ir packed parameter index of one output block, as emitted text: the
// v4 generated-helper layout, `packed_base + channel * components +
// component`
// (test_mh1_v4_generated_ir_mul_linear_uses_mul_ir_parameter_layout).
std::string mh1_node_program_parameter_index(
    const std::vector<Mh1NodeLinearBlock>& blocks, int block_index,
    const std::string& channel, const std::string& component)
{
    return "std::int32_t("
        + std::to_string(mh1_node_program_packed_base(blocks, block_index))
        + " + " + channel + " * "
        + std::to_string(
            blocks[static_cast<std::size_t>(block_index)].components)
        + " + " + component + ")";
}

// The projector's per-block output resolution: written blocks carry the
// instruction sum (plus a scalar-output bias), unwritten blocks are exact zero.
bool mh1_node_program_written(const Mh1NodeLinear& linear, int block_index)
{
    return linear.output_written[static_cast<std::size_t>(block_index)];
}

// Bias exists only on scalar (l=0) outputs, whose mul_ir packed index is the
// block's element index; higher-l blocks never read the bias segment.
bool mh1_node_program_block_has_bias(
    const Mh1NodeLinear& linear, const Mh1NodeLinearBlock& block)
{
    return linear.bias_count != 0 && block.l == 0;
}

Mh1NodeGate mh1_node_program_gate(const nlohmann::json& descriptor)
{
    if (!descriptor.is_object())
        reject("MH1 node_program gate must be a projected gate descriptor");
    const nlohmann::json& dimensions =
        mh1_node_program_member(descriptor, "dimensions", "gate");
    Mh1NodeGate gate;
    gate.input_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "irreps_in", "gate"));
    gate.scalar_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "irreps_scalars", "gate"));
    gate.gate_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "irreps_gates", "gate"));
    gate.gated_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "irreps_gated", "gate"));
    gate.output_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "irreps_out", "gate"));
    if (gate.input_dimension
        != gate.scalar_dimension + gate.gate_dimension + gate.gated_dimension)
        reject(
            "MH1 node_program gate input dimension must be the scalars, "
            "gates, and gated blocks' sum");
    if (gate.output_dimension != gate.scalar_dimension + gate.gated_dimension)
        reject(
            "MH1 node_program gate output dimension must be the scalars and "
            "gated blocks' sum");

    const nlohmann::json& scalar_constants = mh1_node_program_member(
        mh1_node_program_member(descriptor, "scalar_activation", "gate"),
        "constants", "gate");
    const nlohmann::json& scalar_blocks_value = mh1_node_program_member(
        mh1_node_program_member(descriptor, "blocks", "gate"),
        "irreps_scalars", "gate");
    if (!scalar_constants.is_array() || !scalar_blocks_value.is_array()
        || scalar_constants.size() != scalar_blocks_value.size())
        reject(
            "MH1 node_program gate scalar activation constants must pair "
            "with its scalar blocks");
    int scalar_offset = 0;
    for (std::size_t index = 0; index < scalar_blocks_value.size(); ++index) {
        Mh1GateScalarBlock block;
        block.multiplicity = static_cast<int>(mh1_node_program_int(
            scalar_blocks_value[index], "multiplicity", "gate"));
        block.offset = static_cast<int>(mh1_node_program_int(
            scalar_blocks_value[index], "offset", "gate"));
        block.constant = mh1_node_program_value_number(
            scalar_constants[index], "gate");
        if (block.offset != scalar_offset
            || block.offset + block.multiplicity > gate.scalar_dimension)
            reject(
                "MH1 node_program gate scalar blocks must tile the scalars "
                "section exactly");
        scalar_offset += block.multiplicity;
        gate.scalar_blocks.push_back(block);
    }
    if (scalar_offset != gate.scalar_dimension)
        reject(
            "MH1 node_program gate scalar blocks must tile the scalars "
            "section exactly");

    const nlohmann::json& gate_constants = mh1_node_program_member(
        mh1_node_program_member(descriptor, "gate_activation", "gate"),
        "constants", "gate");
    const nlohmann::json& pairings_value =
        mh1_node_program_member(descriptor, "pairing", "gate");
    if (!gate_constants.is_array() || !pairings_value.is_array()
        || gate_constants.size() != pairings_value.size())
        reject(
            "MH1 node_program gate activation constants must pair with its "
            "gated blocks");
    for (std::size_t index = 0; index < pairings_value.size(); ++index) {
        const nlohmann::json& raw = pairings_value[index];
        if (!raw.is_object())
            reject(
                "MH1 node_program gate pairing " + std::to_string(index)
                + " is not an object");
        Mh1GatePairing pairing;
        pairing.multiplicity = static_cast<int>(
            mh1_node_program_int(raw, "multiplicity", "gate"));
        pairing.width = static_cast<int>(
            mh1_node_program_int(raw, "component_width", "gate"));
        pairing.gate_offset = static_cast<int>(
            mh1_node_program_int(raw, "gate_offset", "gate"));
        pairing.gated_offset = static_cast<int>(
            mh1_node_program_int(raw, "gated_offset", "gate"));
        pairing.output_offset = static_cast<int>(
            mh1_node_program_int(raw, "output_offset", "gate"));
        pairing.constant =
            mh1_node_program_value_number(gate_constants[index], "gate");
        gate.pairings.push_back(pairing);
    }
    // The pairing offsets are absolute positions in the input and output
    // vectors (the contract projects them that way, mirroring the
    // whole-module gate plan): gate features live after the scalars, gated
    // features after the gates, and the gated outputs after the scalars.
    int gates = 0;
    int gated = 0;
    int output = gate.scalar_dimension;
    for (const Mh1GatePairing& pairing : gate.pairings) {
        gates += pairing.multiplicity;
        gated += pairing.multiplicity * pairing.width;
        output += pairing.multiplicity * pairing.width;
        if (pairing.gate_offset < gate.scalar_dimension
            || pairing.gate_offset + pairing.multiplicity
                > gate.scalar_dimension + gate.gate_dimension
            || pairing.gated_offset
                < gate.scalar_dimension + gate.gate_dimension
            || pairing.gated_offset
                    + pairing.multiplicity * pairing.width
                > gate.input_dimension
            || pairing.output_offset < gate.scalar_dimension
            || pairing.output_offset
                    + pairing.multiplicity * pairing.width
                > gate.output_dimension)
            reject(
                "MH1 node_program gate pairing exceeds its declared block "
                "extents");
    }
    if (gates != gate.gate_dimension || gated != gate.gated_dimension
        || output != gate.output_dimension)
        reject(
            "MH1 node_program gate pairings must cover the gates and gated "
            "blocks exactly");
    return gate;
}

Mh1NodeProduct mh1_node_program_product(const nlohmann::json& product_value)
{
    if (!product_value.is_object())
        reject("MH1 node_program product must be a projected descriptor");
    const nlohmann::json& dimensions =
        mh1_node_program_member(product_value, "dimensions", "product");
    Mh1NodeProduct product;
    product.channels = static_cast<int>(
        mh1_node_program_int(dimensions, "channels", "product"));
    product.input_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "input", "product"));
    product.output_dimension = static_cast<int>(
        mh1_node_program_int(dimensions, "output", "product"));
    if (product.channels <= 0 || product.input_dimension <= 0
        || product.output_dimension <= 0)
        reject("MH1 node_program product dimensions must be positive");

    const nlohmann::json& angular_layout_value =
        mh1_node_program_member(product_value, "angular_layout", "product");
    if (!angular_layout_value.is_array() || angular_layout_value.empty())
        reject("MH1 node_program product must declare its angular layout");
    for (std::size_t index = 0; index < angular_layout_value.size(); ++index)
        product.angular_layout.push_back(static_cast<int>(mh1_node_program_int(
            angular_layout_value[index], "component_offset", "product")));
    if (static_cast<long long>(product.angular_layout.size())
            * product.channels
        != product.input_dimension)
        reject(
            "MH1 node_program product angular layout must cover its input "
            "dimension");

    const nlohmann::json& terms_value =
        mh1_node_program_member(product_value, "terms", "product");
    const nlohmann::json& components_value =
        mh1_node_program_member(product_value, "components", "product");
    if (!terms_value.is_array() || terms_value.empty())
        reject("MH1 node_program product must list its compiled terms");
    if (!components_value.is_array())
        reject("MH1 node_program product must list its output components");
    for (std::size_t index = 0; index < terms_value.size(); ++index) {
        const nlohmann::json& raw = terms_value[index];
        if (!raw.is_object())
            reject(
                "MH1 node_program product term " + std::to_string(index)
                + " is not an object");
        Mh1ProductTerm term;
        term.degree = static_cast<int>(
            mh1_node_program_int(raw, "degree", "product"));
        if (term.degree <= 0)
            reject("MH1 node_program product term degrees must be positive");
        const nlohmann::json& angular_indices_value =
            mh1_node_program_member(raw, "angular_indices", "product");
        if (!angular_indices_value.is_array()
            || static_cast<long long>(angular_indices_value.size())
                != term.degree)
            reject(
                "MH1 node_program product term " + std::to_string(index)
                + " must carry one angular index per degree");
        for (std::size_t axis = 0; axis < angular_indices_value.size();
             ++axis) {
            const long long angular_index =
                mh1_node_program_value_int(angular_indices_value[axis]);
            if (angular_index < 0
                || angular_index
                    >= static_cast<long long>(product.angular_layout.size()))
                reject(
                    "MH1 node_program product term names an out-of-range "
                    "angular index");
            term.angular_indices.push_back(static_cast<int>(angular_index));
        }
        product.terms.push_back(term);
    }
    for (std::size_t index = 0; index < components_value.size(); ++index) {
        const nlohmann::json& raw = components_value[index];
        if (!raw.is_object())
            reject(
                "MH1 node_program product component " + std::to_string(index)
                + " is not an object");
        Mh1ProductComponent component;
        component.output_component_offset = static_cast<int>(
            mh1_node_program_int(raw, "output_component_offset", "product"));
        component.term_begin = static_cast<int>(
            mh1_node_program_int(raw, "term_begin", "product"));
        component.term_end = static_cast<int>(
            mh1_node_program_int(raw, "term_end", "product"));
        if (component.term_begin < 0
            || component.term_end
                > static_cast<int>(product.terms.size())
            || component.term_begin > component.term_end)
            reject(
                "MH1 node_program product component term range is "
                "inconsistent");
        if (component.output_component_offset < 0
            || component.output_component_offset + product.channels
                > product.output_dimension)
            reject(
                "MH1 node_program product component exceeds the output "
                "dimension");
        product.components.push_back(component);
    }

    product.linear = mh1_node_program_linear(
        mh1_node_program_member(product_value, "linear", "product"),
        "product_linear");
    if (product.linear.input_dimension != product.output_dimension
        || product.linear.output_dimension != product.output_dimension)
        reject(
            "MH1 node_program product_linear must map the product's output "
            "width onto itself");
    return product;
}

Mh1ProductTree mh1_product_tree(const nlohmann::json& model)
{
    return tree_product::parse(model);
}

Mh1NodeProgram mh1_node_program_contract(const nlohmann::json& model)
{
    const auto program_entry = model.find("node_program");
    if (program_entry == model.end() || !program_entry->is_object())
        reject(
            "MH1 node_program render requires a projected contract payload "
            "with a 'node_program' descriptor");
    const nlohmann::json& program = *program_entry;
    const nlohmann::json& linears =
        mh1_node_program_member(program, "linears", "node_program");
    if (!linears.is_object())
        reject(
            "MH1 node_program payload must carry the five linear "
            "descriptors");

    Mh1NodeProgram contract;
    contract.linear_up = mh1_node_program_linear(
        mh1_node_program_member(linears, "linear_up", "node_program"),
        "linear_up");
    contract.linear_res = mh1_node_program_linear(
        mh1_node_program_member(linears, "linear_res", "node_program"),
        "linear_res");
    contract.skip = mh1_node_program_linear(
        mh1_node_program_member(linears, "skip", "node_program"), "skip");
    contract.linear_1 = mh1_node_program_linear(
        mh1_node_program_member(linears, "linear_1", "node_program"),
        "linear_1");
    contract.linear_2 = mh1_node_program_linear(
        mh1_node_program_member(linears, "linear_2", "node_program"),
        "linear_2");
    contract.gate = mh1_node_program_gate(
        mh1_node_program_member(program, "gate", "node_program"));
    contract.product = mh1_node_program_product(
        mh1_node_program_member(program, "product", "node_program"));
    contract.product.input_levels = contract.linear_2.output_levels;
    contract.product.contracted_levels = contract.product.linear.input_levels;
    contract.product.output_levels = contract.product.linear.output_levels;
    if (model.find("product_tree") != model.end()) {
        contract.product_tree = mh1_product_tree(model);
        const Mh1ProductTree& tree = contract.product_tree;
        if (tree.channels != contract.product.channels
            || tree.input_components
                != static_cast<long long>(contract.product.angular_layout.size())
            || tree.output_components * tree.channels
                != contract.product.output_dimension
            || static_cast<long long>(contract.product.components.size())
                != tree.output_components)
            reject(
                "MH1 product tree extents do not match the node_program "
                "product contract");
    }

    // The gated-residual chain the stage ABI encodes: every consumer's input
    // is exactly the producer's output, else the emitted body would read
    // widths no launch supplies.
    if (contract.linear_res.input_dimension
        != contract.linear_up.output_dimension)
        reject(
            "MH1 node_program linear_res must consume linear_up's output "
            "width");
    if (contract.linear_1.output_dimension
            != contract.linear_res.output_dimension
        || contract.linear_res.output_dimension != contract.gate.input_dimension)
        reject(
            "MH1 node_program linear_res and linear_1 must produce the gate's "
            "input width (the normalized residual chain)");
    if (contract.linear_2.input_dimension != contract.gate.output_dimension)
        reject(
            "MH1 node_program linear_2 must consume the gate's output width");
    if (contract.product.input_dimension
        != contract.linear_2.output_dimension)
        reject(
            "MH1 node_program linear_2 output must be the product's angular "
            "input");
    if (contract.skip.output_dimension != contract.product.output_dimension)
        reject(
            "MH1 node_program skip must produce the product's output width "
            "(the skip connection)");
    if (contract.skip.input_dimension
        != contract.linear_up.input_dimension)
        reject(
            "MH1 node_program skip must consume the same layer input width "
            "as linear_up (the previous-layer adjoint row width, Ruling 26)");
    // product.linear's input/output checks above pin the contracted arena
    // stride to product.output_dimension; its angular input width is distinct.

    // Accumulating/finalizing GEMMs require path coverage. The residual and
    // skip linears may have implicit zero outputs; explicit node initialization
    // and full-width finalize phases own those columns. linear_up is not a
    // forward GEMM phase.
    for (const Mh1NodeLinear* linear :
         {&contract.linear_1, &contract.linear_2, &contract.product.linear}) {
        std::vector<bool> covered(
            static_cast<std::size_t>(linear->output_dimension), false);
        for (const Mh1NodeLinearPath& path : linear->paths)
            for (int component = 0; component < path.width; ++component)
                for (int target = 0; target < path.output_multiplicity; ++target) {
                    const int output = path.output_base
                        + component * path.output_multiplicity + target;
                    if (output >= 0 && output < linear->output_dimension)
                        covered[static_cast<std::size_t>(output)] = true;
                }
        if (std::find(covered.begin(), covered.end(), false) != covered.end())
            reject("MH1 node_program linear output is not covered by its paths");
    }

    // Ruling 23 packing order: the monolith v4 runtime order minus the node
    // embedding, closed by the two runtime scalars (alpha, then the M2.4
    // fold's derived density_scale).
    int pack_offset = 0;
    int panel_offset = 0;
    for (Mh1NodeLinear* linear :
         {&contract.linear_up, &contract.linear_res, &contract.skip,
          &contract.linear_1, &contract.linear_2, &contract.product.linear}) {
        linear->pack_offset = pack_offset;
        pack_offset += linear->parameter_count;
        linear->panel_offset = panel_offset;
        panel_offset += mh1_node_program_reverse_panel_elements(*linear);
    }
    contract.normalization_offset = pack_offset;
    contract.normalization_parameter_count = 2;
    return contract;
}

// ---------------------------------------------------------------------------
// Emitted helpers: the v4 generated node-emitter bodies spelled for a stage
// artifact (row pointers, Scalar, packed offsets as literals). The serial
// linear forward is the device grid-stride up interlude's arithmetic; the
// gate and the product's elementwise terms are per node in both paths, and
// the Host node-block path below carries the register-tiled contractions.
// ---------------------------------------------------------------------------

// The v4 `_render_node_normalization_helpers` forward: the residual forward
// seeds the row, then linear_1 accumulates its scaled paths scaled by the
// density's inverse normalization. The M2.4 fold makes that
// `1/(1 + density_scale*density)`: linear_1's packed weights and bias already
// carry `1/alpha`, so the body reads the one derived scalar and never alpha
// or beta.
std::string mh1_node_program_normalization_forward_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_normalization_forward(\n"
        "    const Scalar* up,\n"
        "    const Scalar* messages,\n"
        "    Scalar density,\n"
        "    const Scalar* parameters,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar* pre_gate)\n"
        "{\n"
        "    mh1_node_program_linear_res_forward(\n"
        "        up, parameters + "
        + std::to_string(contract.linear_res.pack_offset)
        + ", pre_gate, node, nodes);\n"
        "    const Scalar density_scale = parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        "    const Scalar inverse_normalization = Scalar(1)\n"
        "        / (Scalar(1) + density_scale * density);\n"
        "    mh1_node_program_linear_1_forward_add_scaled(\n"
        "        messages, parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ", inverse_normalization, pre_gate, node, nodes);\n"
        "}\n\n";
}

std::string mh1_node_program_gate_forward_body(const Mh1NodeGate& gate);
std::string mh1_node_program_gate_reverse_body(const Mh1NodeGate& gate);

std::string mh1_node_program_gate_forward_helper(
    const Mh1NodeGate& gate, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_forward(\n"
        "    const Scalar* input,\n"
        "    Scalar* output)\n"
        "{\n"
        + mh1_node_program_gate_forward_body(gate) + "}\n\n";
}

std::string mh1_node_program_gate_reverse_helper(
    const Mh1NodeGate& gate, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_reverse(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    Scalar* input_adjoint)\n"
        "{\n"
        + mh1_node_program_gate_reverse_body(gate) + "}\n\n";
}

// The emitted sigmoid declaration. Host artifacts compile under the fast-math
// policy, where `Scalar(1) / (Scalar(1) + expf(-value))` becomes an
// approximate reciprocal plus a Newton refinement: once `expf` overflows to
// +inf (|value| > ~87) the refinement evaluates 0 * inf and yields NaN, so a
// high-density activation silently poisoned every downstream value (M5 Task 9
// item C: NaN energies on small graphs whose per-node edge counts are large).
// The finite-bound guard keeps the emitted arithmetic bit-identical for every
// exponent below 1e38 and saturates the underflowing tail to zero — the value
// the sigmoid has to float32 precision there (`expf(-value)` is at most
// ~1.7e38 at float32's `-FLT_MAX`, where `1/(1+e)` is already a denormal,
// and every larger magnitude overflows to the same zero). A positive
// comparison over a finite bound is the fast-math rule's sanctioned shape
// (R-M5.3, T0): no NaN/Inf probe, and the comparison is preserved under
// -ffast-math.
std::string mh1_node_program_sigmoid_declaration(
    const std::string& value_expression, const std::string& name)
{
    return "        const Scalar " + name + "_exponent = expf(-"
        + value_expression + ");\n"
          "        const Scalar " + name + " = " + name + "_exponent"
        + " <= Scalar(1.0e38f)\n"
          "            ? Scalar(1) / (Scalar(1) + " + name + "_exponent)\n"
          "            : Scalar(0);\n";
}

std::string mh1_node_program_gate_forward_body(const Mh1NodeGate& gate)
{
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string offset = std::to_string(scalar_offset);
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += "    for (std::int32_t channel = 0; channel < " + multiplicity
            + "; ++channel) {\n";
        text += "        const Scalar value = input[" + offset + " + channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        output[" + offset + " + channel] = " + constant
            + " * value * sigmoid;\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const std::string multiplicity = std::to_string(pairing.multiplicity);
        const std::string width = std::to_string(pairing.width);
        const std::string gate_offset = std::to_string(pairing.gate_offset);
        const std::string gated_offset = std::to_string(pairing.gated_offset);
        const std::string output_offset =
            std::to_string(pairing.output_offset);
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += "    for (std::int32_t channel = 0; channel < " + multiplicity
            + "; ++channel) {\n";
        text += "        const Scalar gate_input = input[" + gate_offset
            + " + channel];\n";
        text += mh1_node_program_sigmoid_declaration(
            "gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        for (std::int32_t component = 0; component < " + width
            + "; ++component)\n";
        text += "            output[" + output_offset + " + component * "
            + multiplicity + " + channel] = input[" + gated_offset
            + " + component * " + multiplicity + " + channel]"
              " * gate_value;\n";
        text += "    }\n";
    }
    return text;
}

std::string mh1_node_program_gate_reverse_body(const Mh1NodeGate& gate)
{
    // No zero-fill: the reverse is consumed in place (input aliases
    // input_adjoint, the recomputed pre_gate) and every element is written —
    // the v4 `reverse_inplace` spelling.
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string offset = std::to_string(scalar_offset);
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += "    for (std::int32_t channel = 0; channel < " + multiplicity
            + "; ++channel) {\n";
        text += "        const Scalar value = input[" + offset + " + channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        input_adjoint[" + offset + " + channel] = "
                "output_adjoint[" + offset + " + channel] * " + constant
            + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid));\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const std::string multiplicity = std::to_string(pairing.multiplicity);
        const std::string width = std::to_string(pairing.width);
        const std::string gate_offset = std::to_string(pairing.gate_offset);
        const std::string gated_offset = std::to_string(pairing.gated_offset);
        const std::string output_offset =
            std::to_string(pairing.output_offset);
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += "    for (std::int32_t channel = 0; channel < " + multiplicity
            + "; ++channel) {\n";
        text += "        const Scalar gate_input = input[" + gate_offset
            + " + channel];\n";
        text += mh1_node_program_sigmoid_declaration(
            "gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        Scalar gate_adjoint = Scalar(0);\n";
        text += "        for (std::int32_t component = 0; component < " + width
            + "; ++component) {\n";
        text += "            const std::int32_t input_index = " + gated_offset
            + " + component * " + multiplicity + " + channel;\n";
        text += "            const std::int32_t output_index = " + output_offset
            + " + component * " + multiplicity + " + channel;\n";
        text += "            const Scalar adjoint = "
                "output_adjoint[output_index];\n";
        text += "            const Scalar gated_value = input[input_index];\n";
        text += "            input_adjoint[input_index] = adjoint"
                " * gate_value;\n";
        text += "            gate_adjoint += adjoint * gated_value;\n";
        text += "        }\n";
        text += "        input_adjoint[" + gate_offset + " + channel] = "
                "gate_adjoint * " + constant + " * sigmoid * (Scalar(1)"
                " - sigmoid);\n";
        text += "    }\n";
    }
    return text;
}

// ---------------------------------------------------------------------------
// l-major gate bodies: the emitted offsets are decomposed into their slab
// (level, component, within) so the gate reads and writes the same l-major
// tensors the linears consume and produce. Channel order and the per-channel
// component loop are unchanged.
std::string mh1_node_program_gate_forward_body_lmajor(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& input, const std::string& output)
{
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            input_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            output_levels, scalar_offset, "a gate scalar block");
        const std::string in = mh1_node_program_lmajor_base(
            slot_in, input, "node", "nodes");
        const std::string out = mh1_node_program_lmajor_base(
            slot_out, output, "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += "    for (std::int32_t channel = 0; channel < "
            + std::to_string(block.multiplicity) + "; ++channel) {\n";
        text += "        const Scalar value = " + in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        " + out + "[channel] = " + constant
            + " * value * sigmoid;\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            output_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_base = mh1_node_program_lmajor_base(
            gate_slot, input, "node", "nodes");
        const std::string gated_base = mh1_node_program_lmajor_base_m(
            gated_slot, input, "node", "nodes", "component");
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, output, "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += "    for (std::int32_t channel = 0; channel < "
            + std::to_string(pairing.multiplicity) + "; ++channel) {\n";
        text += "        const Scalar gate_input = " + gate_base
            + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component)\n";
        text += "            " + output_base + "[channel] = " + gated_base
            + "[channel] * gate_value;\n";
        text += "    }\n";
    }
    return text;
}

std::string mh1_node_program_gate_reverse_body_lmajor(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& input, const std::string& output_adjoint,
    const std::string& input_adjoint,
    const std::string& input_node = "node",
    const std::string& input_nodes = "nodes")
{
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            input_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            output_levels, scalar_offset, "a gate scalar block");
        const std::string in = mh1_node_program_lmajor_base(
            slot_in, input, input_node, input_nodes);
        const std::string adj = mh1_node_program_lmajor_base(
            slot_out, output_adjoint, "node", "nodes");
        const std::string out = mh1_node_program_lmajor_base(
            slot_in, input_adjoint, "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += "    for (std::int32_t channel = 0; channel < "
            + std::to_string(block.multiplicity) + "; ++channel) {\n";
        text += "        const Scalar value = " + in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        " + out + "[channel] = " + adj + "[channel] * "
            + constant + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid));\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            output_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_base = mh1_node_program_lmajor_base(
            gate_slot, input, input_node, input_nodes);
        const std::string gate_adj = mh1_node_program_lmajor_base(
            gate_slot, input_adjoint, "node", "nodes");
        const std::string gated_base = mh1_node_program_lmajor_base_m(
            gated_slot, input, input_node, input_nodes, "component");
        const std::string gated_adj = mh1_node_program_lmajor_base_m(
            gated_slot, input_adjoint, "node", "nodes", "component");
        const std::string output_adj = mh1_node_program_lmajor_base_m(
            output_slot, output_adjoint, "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += "    for (std::int32_t channel = 0; channel < "
            + std::to_string(pairing.multiplicity) + "; ++channel) {\n";
        text += "        const Scalar gate_input = " + gate_base
            + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        Scalar gate_adjoint = Scalar(0);\n";
        text += "        for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        text += "            const Scalar adjoint = " + output_adj
            + "[channel];\n";
        text += "            const Scalar gated_value = " + gated_base
            + "[channel];\n";
        text += "            " + gated_adj + "[channel] = adjoint * gate_value;\n";
        text += "            gate_adjoint += adjoint * gated_value;\n";
        text += "        }\n";
        text += "        " + gate_adj + "[channel] = gate_adjoint * " + constant
            + " * sigmoid * (Scalar(1) - sigmoid);\n";
        text += "    }\n";
    }
    return text;
}

// The MH1 adapter: resolve each angular component's l-major slab base and let
// the shared core emit upstream `tree_eval` in the same plan order.
std::string mh1_node_program_product_tree_forward_body(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    Mh1ProductTreeChannel mode, const std::string& input,
    const std::string& output, const std::string& indent,
    const std::string& input_node = "node",
    const std::string& input_nodes = "nodes",
    const std::string& output_node = "node",
    const std::string& output_nodes = "nodes")
{
    tree_product::Emission emission;
    emission.channel = mode;
    emission.input_bases.reserve(
        static_cast<std::size_t>(tree.input_components));
    for (long long index = 0; index < tree.input_components; ++index) {
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_slot(
            product.input_levels,
            product.angular_layout[static_cast<std::size_t>(index)],
            "a product angular component");
        emission.input_bases.push_back(
            mh1_node_program_lmajor_base(
                slot, input, input_node, input_nodes));
    }
    emission.output_bases.reserve(
        static_cast<std::size_t>(tree.output_components));
    for (long long component = 0; component < tree.output_components;
         ++component) {
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_slot(
            product.contracted_levels,
            product.components[static_cast<std::size_t>(component)]
                .output_component_offset,
            "a product component");
        emission.output_bases.push_back(
            mh1_node_program_lmajor_base(
                slot, output, output_node, output_nodes));
    }
    return tree_product::emit_forward(tree, emission, indent);
}

// The MH1 reverse adapter: the forward input reads, the output adjoint reads,
// and the input adjoint writes all resolve to the product's l-major slabs; the
// shared core owns the `tree_adjoint` statement order.
std::string mh1_node_program_product_tree_reverse_body(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    Mh1ProductTreeChannel mode, const std::string& input,
    const std::string& output_adjoint, const std::string& input_adjoint,
    const std::string& indent,
    const std::string& input_node = "node",
    const std::string& input_nodes = "nodes",
    const std::string& output_node = "node",
    const std::string& output_nodes = "nodes")
{
    tree_product::Emission emission;
    emission.channel = mode;
    emission.input_bases.reserve(
        static_cast<std::size_t>(tree.input_components));
    emission.input_adjoint_bases.reserve(
        static_cast<std::size_t>(tree.input_components));
    for (long long index = 0; index < tree.input_components; ++index) {
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_slot(
            product.input_levels,
            product.angular_layout[static_cast<std::size_t>(index)],
            "a product angular component");
        emission.input_bases.push_back(
            mh1_node_program_lmajor_base(
                slot, input, input_node, input_nodes));
        emission.input_adjoint_bases.push_back(
            mh1_node_program_lmajor_base(slot, input_adjoint, "node", "nodes"));
    }
    emission.output_bases.reserve(
        static_cast<std::size_t>(tree.output_components));
    for (long long component = 0; component < tree.output_components;
         ++component) {
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_slot(
            product.contracted_levels,
            product.components[static_cast<std::size_t>(component)]
                .output_component_offset,
            "a product component");
        emission.output_bases.push_back(
            mh1_node_program_lmajor_base(
                slot, output_adjoint, output_node, output_nodes));
    }
    return tree_product::emit_adjoint(tree, emission, indent);
}

std::string mh1_node_program_product_reverse_contract_body_lmajor(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& input, const std::string& output_adjoint,
    const std::string& input_adjoint,
    const std::string& input_node = "node",
    const std::string& input_nodes = "nodes",
    const std::string& output_node = "node",
    const std::string& output_nodes = "nodes")
{
    return mh1_node_program_product_tree_reverse_body(
        product, tree, Mh1ProductTreeChannel::Serial, input, output_adjoint,
        input_adjoint, "    ", input_node, input_nodes, output_node,
        output_nodes);
}

// Host node-block path.
//
// The Host artifacts execute one register-tiled micro-GEMM per phase block
// instead of a per-node serial emitter: the upstream
// `MACEFoundation::products()` schedule (six rows x 16 columns in FP32, three
// rows in FP64 via the precision rewrite, scalar column tails for the
// synthetic shapes). A block is at most `mh1_tile_rows` consecutive nodes, so
// every node still runs the same phase order and every output element still
// reduces its source/target axis ascending with the emitted association
// (`((pw * W) * x)` forward, `((pw * W) * adjoint)` reverse). One
// weight panel per (path, component, panel) is loaded once and reused by
// every row of the block forward; the reverse packs the transposed
// panel once per (path, component, panel) for the WHOLE stage and accumulates
// every row block from it, so neither direction re-reads the weight matrix
// per row — the per-row emitter paid one full weight pass per node. The
// reverse entry runs
// its phases over the full node range and addresses rows as
// `base + node * stride` (the upstream prepacked-weight shape): the phase
// state lives in the ABI's global adjoint arenas, so the pack hoists clear
// out of the row-block loop and the entry needs no num_nodes-sized
// row-pointer set. The forward keeps its per-block stack scratch; both keep
// `mh1_tile_rows` register rows and do no per-element allocation.
// ---------------------------------------------------------------------------

std::string mh1_node_program_host_tile_helpers()
{
    return
        "constexpr std::int32_t mh1_tile_rows = 6;\n"
        "constexpr std::int32_t mh1_tile_lanes = 16;\n"
        "\n"
        "// One 16-column weight panel of a forward path, accumulated over the\n"
        "// ascending source axis into `mh1_tile_rows` register rows: the panel\n"
        "// is loaded once per (row block, panel) and reused by every row, the\n"
        "// upstream ~4.4-FMA-per-load shape.\n"
        "inline void mh1_node_program_tile_forward(\n"
        "    const Scalar* const* __restrict__ rows,\n"
        "    const Scalar* __restrict__ weight, std::int32_t source_count,\n"
        "    std::int32_t target_count, std::int32_t target_base,\n"
        "    Scalar path_weight,\n"
        "    Scalar (&tile)[mh1_tile_rows][mh1_tile_lanes])\n"
        "{\n"
        "    MH1_TILE_FORWARD_PANEL();\n"
        "    for (std::int32_t source = 0; source < source_count; ++source) {\n"
        "        const Scalar* const panel = weight\n"
        "            + static_cast<std::int64_t>(source) * target_count\n"
        "            + target_base;\n"
        "        for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
        "            const Scalar value = rows[row][source];\n"
        "#pragma omp simd\n"
        "            for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
        "                 ++lane)\n"
        "                tile[row][lane] += path_weight * panel[lane] * value;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// The reverse path's transposed weight panel, packed once per\n"
        "// (level, source panel) for every row of the stage. Layout:\n"
        "// `panel[target][mh1_tile_lanes]`; the path weight rides in the\n"
        "// panel in the emitted serial order `(pw*W)`, so the tile and the\n"
        "// scalar tail associate their adjoint products identically.\n"
        "inline void mh1_node_program_tile_reverse_pack(\n"
        "    const Scalar* __restrict__ weight, std::int32_t target_count,\n"
        "    std::int32_t source_base, Scalar path_weight,\n"
        "    std::int32_t target_total, Scalar* __restrict__ panel)\n"
        "{\n"
        "    MH1_TILE_REVERSE_PACK();\n"
        "    for (std::int32_t target = 0; target < target_total; ++target) {\n"
        "        Scalar* const packed = panel\n"
        "            + static_cast<std::int64_t>(target) * mh1_tile_lanes;\n"
        "        for (std::int32_t lane = 0; lane < mh1_tile_lanes; ++lane)\n"
        "            packed[lane] = path_weight\n"
        "                * weight[static_cast<std::int64_t>(source_base + lane)\n"
        "                    * target_count + target];\n"
        "    }\n"
        "}\n"
        "\n"
        "// The reverse tile: `mh1_tile_rows` adjoint rows accumulate their\n"
        "// column block from the packed panel over the ascending target axis.\n"
        "inline void mh1_node_program_tile_reverse(\n"
        "    const Scalar* const* __restrict__ rows,\n"
        "    const Scalar* __restrict__ panel, std::int32_t target_total,\n"
        "    Scalar (&tile)[mh1_tile_rows][mh1_tile_lanes])\n"
        "{\n"
        "    for (std::int32_t target = 0; target < target_total; ++target) {\n"
        "        const Scalar* const packed = panel\n"
        "            + static_cast<std::int64_t>(target) * mh1_tile_lanes;\n"
        "        for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
        "            const Scalar value = rows[row][target];\n"
        "#pragma omp simd\n"
        "            for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
        "                 ++lane)\n"
        "                tile[row][lane] += packed[lane] * value;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n";
}

// One output block of one l-major level: every path routed to the block
// accumulates into one register tile (the level's paths concatenate along
// the reduction axis), then a single store writes the block's row segments.
// `post_scale` is the normalization seam's approved linear_1 arm: the
// level's one uniform path weight and the per-node inverse normalization
// ride after the reduction. The `tail_base` remainder columns stay a scalar
// loop in the emitted path order.
std::string mh1_node_program_host_forward_level_tiles(
    const Mh1NodeLinear& linear,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& input, const std::string& output,
    const std::string& parameter_base, bool post_scale,
    bool scale_at_store, const std::string& scale_expression,
    const std::string& input_node = "node",
    const std::string& input_nodes = "node_count",
    const std::string& output_node = "node",
    const std::string& output_nodes = "node_count")
{
    std::string text;
    for (const Mh1LmajorLevel& level : output_levels) {
        bool has_path = false;
        for (const Mh1NodeLinearPath& path : linear.paths)
            if (linear.input_blocks[static_cast<std::size_t>(path.input_block)].l
                == level.l)
                has_path = true;
        if (!has_path)
            continue;
        const std::string components_per_node =
            std::to_string(level.rows_per_node);
        for (int block_index : level.blocks) {
            const Mh1NodeLinearBlock& block =
                linear.output_blocks[static_cast<std::size_t>(block_index)];
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                linear.output_blocks, output_levels, block_index,
                "a linear output block");
            const std::string multiplicity = std::to_string(block.multiplicity);
            std::string level_weight = "Scalar(1)";
            if (post_scale) {
                for (const Mh1NodeLinearPath& path : linear.paths) {
                    if (path.output_block != block_index)
                        continue;
                    if (linear.input_blocks[
                            static_cast<std::size_t>(path.input_block)]
                            .l != level.l)
                        continue;
                    level_weight = mh1_node_program_scalar(path.path_weight);
                    break;
                }
            }
            // A post-reduction path weight joins the store's scale; the
            // per-source spelling has already folded it into `tile`.
            const std::string scale_factor =
                post_scale ? level_weight + " * " : std::string();
            text += "    for (std::int32_t component = 0; component < "
                + components_per_node + "; ++component) {\n";
            text += "        std::int32_t tail_base = 0;\n";
            text += "        for (; tail_base + mh1_tile_lanes <= "
                + multiplicity + ";\n             tail_base += mh1_tile_lanes) {\n";
            text += "            for (std::int32_t node_base = 0; node_base < node_count;\n"
                    "                 node_base += mh1_tile_rows) {\n";
            text += "                const std::int32_t active_rows =\n"
                    "                    node_count - node_base < mh1_tile_rows\n"
                    "                    ? node_count - node_base : mh1_tile_rows;\n";
            text += "                const Scalar* rows[mh1_tile_rows];\n";
            text += "                Scalar tile[mh1_tile_rows][mh1_tile_lanes];\n";
            text += "                for (std::int32_t row = 0; row < mh1_tile_rows; ++row)\n"
                    "                    for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
                    "                         ++lane)\n"
                    "                        tile[row][lane] = Scalar(0);\n";
            for (const Mh1NodeLinearPath& path : linear.paths) {
                if (path.output_block != block_index)
                    continue;
                if (linear.input_blocks[static_cast<std::size_t>(path.input_block)]
                        .l != level.l)
                    continue;
                const Mh1LmajorSlot input_slot =
                    mh1_node_program_lmajor_block_slot(
                        linear.input_blocks, input_levels, path.input_block,
                        "a linear input block");
                const std::string input_base = mh1_node_program_lmajor_base_m(
                    input_slot, input, input_node, input_nodes, "component");
                const std::string weight_offset = std::to_string(
                    linear.weight_offset + path.weight_offset);
                const std::string path_weight = post_scale
                    ? "Scalar(1)" : mh1_node_program_scalar(path.path_weight);
                text += "                for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                        "                    const std::int32_t node = node_base\n"
                        "                        + (row < active_rows ? row : active_rows - 1);\n"
                        "                    rows[row] = " + input_base + ";\n"
                        "                }\n";
                text += "                mh1_node_program_tile_forward(\n"
                        "                    rows, " + parameter_base + " + "
                        + weight_offset + ", " + std::to_string(path.input_multiplicity)
                        + ", " + std::to_string(path.output_multiplicity)
                        + ",\n                    tail_base, " + path_weight
                        + ", tile);\n";
            }
            const std::string output_base = mh1_node_program_lmajor_base_m(
                slot, output, output_node, output_nodes, "component");
            text += "                for (std::int32_t row = 0; row < active_rows; ++row) {\n"
                    "                    const std::int32_t node = node_base + row;\n";
            if (scale_at_store)
                text += "                    const Scalar scale = " + scale_expression
                        + ";\n";
            text += "                    for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
                    "                         ++lane) {\n";
            text += "                        Scalar* const column = "
                + output_base + " + tail_base;\n";
            if (scale_at_store) {
                text += "                        column[lane] +=\n"
                        "                            scale * " + scale_factor
                    + "tile[row][lane];\n";
            } else {
                text += "                        column[lane] += tile[row][lane];\n";
            }
            text += "                    }\n";
            text += "                }\n";
            text += "            }\n";
            text += "        }\n";
            text += "        for (std::int32_t target = tail_base; target < "
                + multiplicity + ";\n             ++target) {\n";
            const std::string target_base = mh1_node_program_lmajor_base_m(
                slot, output, output_node, output_nodes, "component");
            text += "            for (std::int32_t node = 0; node < node_count; ++node) {\n";
            text += "                Scalar value = Scalar(0);\n";
            for (const Mh1NodeLinearPath& path : linear.paths) {
                if (path.output_block != block_index)
                    continue;
                if (linear.input_blocks[static_cast<std::size_t>(path.input_block)]
                        .l != level.l)
                    continue;
                const Mh1LmajorSlot input_slot =
                    mh1_node_program_lmajor_block_slot(
                        linear.input_blocks, input_levels, path.input_block,
                        "a linear input block");
                const std::string input_base = mh1_node_program_lmajor_base_m(
                    input_slot, input, input_node, input_nodes, "component");
                const std::string weight_offset = std::to_string(
                    linear.weight_offset + path.weight_offset);
                const std::string path_weight = post_scale
                    ? "Scalar(1)" : mh1_node_program_scalar(path.path_weight);
                text += "                for (std::int32_t source = 0; source < "
                    + std::to_string(path.input_multiplicity) + "; ++source)\n";
                text += "                    value += " + path_weight
                    + " * " + parameter_base + "[" + weight_offset
                    + " + source * " + std::to_string(path.output_multiplicity)
                    + " + target]\n";
                text += "                        * (" + input_base + ")[source];\n";
            }
            text += "                Scalar* const target_pointer = "
                + target_base + " + target;\n";
            if (scale_at_store) {
                text += "                target_pointer[0] +=\n                    "
                    + scale_expression + " * " + scale_factor + "value;\n";
            } else {
                text += "                target_pointer[0] += value;\n";
            }
            text += "            }\n";
            text += "        }\n";
            text += "    }\n";
        }
    }
    return text;
}

// The Host forward linear over the whole node range: zero every l-major slab,
// run the level tiles, then add the scalar-output bias to each written block.
// Unwritten blocks keep the zero the slab initialization gave them. The
// per-element reduction order is the serial body's.
//
// `add_bias = false` is the bare product the register-resident gate rebuilds
// its scaled, biased pre-gate value from: the gate owns the bias term so the
// stored row carries only what the whole-node GEMM leaves (the device arm's
// `finalize = 0` forward wave), and both targets store the same array.
std::string mh1_node_program_host_linear_forward_rows_helper(
    const Mh1NodeLinear& linear, const std::string& name,
    const std::string& qualifier, bool add_bias = true, bool tiled = false)
{
    // The tiled twin (`_tile`) addresses a row tile of the resident l-major
    // tensors: `input_first`/`output_first` are the tile's first row and
    // `input_stride`/`output_stride` their full-N prefix stride. The untiled
    // helper keeps its original name, signature, and body text byte for byte
    // (R4: the untiled artifact must compile to the pinned numerics).
    const std::string suffix = tiled ? "_tile" : "";
    const std::string input_node = tiled ? "node + input_first" : "node";
    const std::string input_nodes = tiled ? "input_stride" : "node_count";
    const std::string output_node = tiled ? "node + output_first" : "node";
    const std::string output_nodes = tiled ? "output_stride" : "node_count";
    const std::string local_nodes = tiled ? "output_stride" : "nodes";
    std::string text = qualifier + "void mh1_node_program_" + name
        + "_forward_rows" + suffix + "(\n"
          "    const Scalar* input,\n"
          "    std::int32_t node_count,\n"
          "    const Scalar* parameters,\n"
          "    Scalar* output"
        + (tiled ? ",\n    std::int64_t input_first,\n"
                   "    std::int64_t input_stride,\n"
                   "    std::int64_t output_first,\n"
                   "    std::int64_t output_stride" : std::string())
        + ")\n"
          "{\n"
          "    const std::int32_t nodes = node_count;\n"
          "    for (std::int32_t node = 0; node < node_count; ++node) {\n"
        + mh1_node_program_lmajor_zero_loop(
              linear.output_levels, "output", output_node, local_nodes,
              "element", "        ")
        + "    }\n";
    text += mh1_node_program_host_forward_level_tiles(
        linear, linear.input_levels, linear.output_levels, "input", "output",
        "parameters", false, false, "", input_node, input_nodes, output_node,
        output_nodes);
    for (std::size_t block_index = 0;
         add_bias && block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (!mh1_node_program_written(linear, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(linear, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels,
            static_cast<int>(block_index), "a linear output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string components_per_node =
            std::to_string(slot.rows_per_node);
        const std::string packed_base = std::to_string(
            mh1_node_program_packed_base(
                linear.output_blocks, static_cast<int>(block_index)));
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "output", output_node, local_nodes, "component");
        const std::string parameter_index = "(" + packed_base + " + channel * "
            + components + " + component)";
        text += "    for (std::int32_t node = 0; node < node_count; ++node)\n";
        text += "        for (std::int32_t component = 0; component < "
            + components_per_node + "; ++component)\n";
        text += "            for (std::int32_t channel = 0; channel < "
            + multiplicity + "; ++channel) {\n";
        text += "                (" + base + ")[channel] += parameters["
            + std::to_string(linear.bias_offset) + " + " + parameter_index
            + "];\n";
        text += "            }\n";
    }
    text += "}\n\n";
    return text;
}

// The Host reverse linear over the whole stage: zero every input-adjoint
// slab, then per path and level component pack the transposed weight panel
// once per 16-source panel (the path weight rides in the panel) and
// accumulate the ascending-target dots for every row block of the stage. The
// `tail_base` remainder sources stay a scalar loop in the emitted source
// order.
std::string mh1_node_program_host_linear_reverse_rows_helper(
    const Mh1NodeLinear& linear, const std::string& name,
    const std::string& qualifier, bool tiled = false)
{
    int panel_targets = 1;
    for (const Mh1NodeLinearPath& path : linear.paths)
        if (path.output_multiplicity > panel_targets)
            panel_targets = path.output_multiplicity;
    // The `_tile` twin addresses the tile's rows of the resident l-major
    // tensors: `output_adjoint_first`/`output_adjoint_stride` are the
    // transposed source's row pair, `input_adjoint_first`/
    // `input_adjoint_stride` the produced adjoint's. The untiled helper keeps
    // its original name, signature and text byte for byte (R4/R15).
    const std::string output_node = tiled ? "node + output_adjoint_first" : "node";
    const std::string output_nodes =
        tiled ? "output_adjoint_stride" : "node_count";
    const std::string input_node = tiled ? "node + input_adjoint_first" : "node";
    const std::string input_nodes =
        tiled ? "input_adjoint_stride" : "node_count";
    std::string text = qualifier + "void mh1_node_program_" + name
        + "_reverse_rows" + (tiled ? "_tile" : "") + "(\n"
          "    const Scalar* output_adjoint,\n"
          "    std::int32_t node_count,\n"
          "    const Scalar* parameters,\n"
          "    Scalar* input_adjoint"
        + (tiled ? ",\n    std::int64_t output_adjoint_first,\n"
                   "    std::int64_t output_adjoint_stride,\n"
                   "    std::int64_t input_adjoint_first,\n"
                   "    std::int64_t input_adjoint_stride" : std::string())
        + ")\n"
          "{\n"
        + (tiled ? std::string()
                 : std::string("    const std::int32_t nodes = node_count;\n"))
        + "    Scalar panel[mh1_tile_lanes * " + std::to_string(panel_targets)
        + "];\n"
          "    for (std::int32_t node = 0; node < node_count; ++node) {\n"
        + mh1_node_program_lmajor_zero_loop(
              linear.input_levels, "input_adjoint", input_node, input_nodes,
              "element", "        ")
        + "    }\n";
    for (const Mh1NodeLinearPath& path : linear.paths) {
        const std::string input_multiplicity =
            std::to_string(path.input_multiplicity);
        const std::string output_multiplicity =
            std::to_string(path.output_multiplicity);
        const std::string components_count = std::to_string(path.width);
        const Mh1NodeLinearBlock& input_block =
            linear.input_blocks[static_cast<std::size_t>(path.input_block)];
        const Mh1LmajorSlot input_slot = mh1_node_program_lmajor_block_slot(
            linear.input_blocks, linear.input_levels, path.input_block,
            "a linear input block");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels, path.output_block,
            "a linear output block");
        const std::string weight_offset =
            std::to_string(linear.weight_offset + path.weight_offset);
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, "output_adjoint", output_node, output_nodes,
            "component");
        const std::string input_base = mh1_node_program_lmajor_base_m(
            input_slot, "input_adjoint", input_node, input_nodes, "component");
        text += "    {\n";
        text += "    const Scalar* const weight = parameters + "
            + weight_offset + ";\n";
        text += "    const Scalar path_weight = "
            + mh1_node_program_scalar(path.path_weight) + ";\n";
        text += "    for (std::int32_t component = 0; component < "
            + components_count + "; ++component) {\n";
        text += "        std::int32_t tail_base = 0;\n";
        text += "        for (; tail_base + mh1_tile_lanes <= "
            + input_multiplicity
            + ";\n             tail_base += mh1_tile_lanes) {\n";
        text += "            mh1_node_program_tile_reverse_pack(\n"
                "                weight, " + output_multiplicity
            + ", tail_base,\n                path_weight, " + output_multiplicity
            + ", panel);\n";
        text += "            for (std::int32_t node_base = 0; node_base < node_count;\n"
                "                 node_base += mh1_tile_rows) {\n";
        text += "                const std::int32_t active_rows =\n"
                "                    node_count - node_base < mh1_tile_rows\n"
                "                    ? node_count - node_base : mh1_tile_rows;\n";
        text += "                const Scalar* rows[mh1_tile_rows];\n"
                "                Scalar* columns[mh1_tile_rows];\n";
        text += "                for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                "                    const std::int32_t node = node_base\n"
                "                        + (row < active_rows ? row : active_rows - 1);\n"
                "                    rows[row] = " + output_base + ";\n"
                "                    columns[row] = " + input_base
            + " + tail_base;\n"
                "                }\n";
        text += "                Scalar tile[mh1_tile_rows][mh1_tile_lanes];\n"
                "                for (std::int32_t row = 0; row < mh1_tile_rows; ++row)\n"
                "                    for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
                "                         ++lane)\n"
                "                        tile[row][lane] = Scalar(0);\n";
        text += "                mh1_node_program_tile_reverse(\n"
                "                    rows, panel, " + output_multiplicity
            + ", tile);\n";
        text += "                for (std::int32_t row = 0; row < active_rows; ++row)\n"
                "                    for (std::int32_t lane = 0; lane < mh1_tile_lanes;\n"
                "                         ++lane)\n"
                "                        columns[row][lane] += tile[row][lane];\n";
        text += "            }\n";
        text += "        }\n";
        text += "        for (std::int32_t source = tail_base; source < "
            + input_multiplicity + ";\n             ++source) {\n";
        text += "            for (std::int32_t node = 0; node < node_count; ++node) {\n";
        text += "                Scalar value = Scalar(0);\n";
        text += "                for (std::int32_t target = 0; target < "
            + output_multiplicity + "; ++target)\n";
        text += "                    value += path_weight\n"
                "                        * weight[static_cast<std::int64_t>(source) * "
            + output_multiplicity + "\n"
                "                            + target]\n"
                "                        * (" + output_base + ")[target];\n";
        text += "                (" + input_base + ")[source] += value;\n";
        text += "            }\n";
        text += "        }\n";
        text += "    }\n";
        text += "    }\n";
    }
    text += "}\n\n";
    return text;
}

// The density-adjoint dot: the scalar-output bias contributions then the
// per-path forward recomputes, addressed through the l-major slabs exactly
// like the forward level tiles (the dot's arithmetic order is unchanged).
std::string mh1_node_program_density_adjoint_body_lmajor(
    const Mh1NodeLinear& linear_1, const std::string& parameter_base,
    const std::string& pre_gate_adjoint, const std::string& messages,
    const std::string& indent,
    const std::string& message_node = "node",
    const std::string& message_nodes = "nodes")
{
    const std::string pad1 = indent + "    ";
    const std::string pad2 = pad1 + "    ";
    const std::string pad3 = pad2 + "    ";
    const std::string pad4 = pad3 + "    ";
    std::string text;
    text += indent + "Scalar density_value = Scalar(0);\n";
    if (linear_1.bias_count != 0) {
        for (std::size_t block_index = 0;
             block_index < linear_1.output_blocks.size(); ++block_index) {
            const Mh1NodeLinearBlock& block =
                linear_1.output_blocks[block_index];
            if (!mh1_node_program_written(linear_1, static_cast<int>(block_index))
                || !mh1_node_program_block_has_bias(linear_1, block))
                continue;
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                linear_1.output_blocks, linear_1.output_levels,
                static_cast<int>(block_index), "a linear output block");
            const std::string base = mh1_node_program_lmajor_base_m(
                slot, pre_gate_adjoint, "node", "nodes", "component");
            const std::string parameter_index =
                "(" + std::to_string(mh1_node_program_packed_base(
                    linear_1.output_blocks, static_cast<int>(block_index)))
                + " + channel * " + std::to_string(block.components)
                + " + component)";
            text += indent + "for (std::int32_t component = 0; component < "
                + std::to_string(slot.rows_per_node) + "; ++component)\n";
            text += pad1 + "for (std::int32_t channel = 0; channel < "
                + std::to_string(block.multiplicity) + "; ++channel) {\n";
            text += pad2 + "density_value += " + base + "[channel]\n"
                + pad3 + "* " + parameter_base + "["
                + std::to_string(linear_1.bias_offset) + " + "
                + parameter_index + "];\n";
            text += pad1 + "}\n";
        }
    }
    for (const Mh1NodeLinearPath& path : linear_1.paths) {
        const std::string suffix = std::to_string(path.weight_offset);
        const Mh1LmajorSlot input_slot = mh1_node_program_lmajor_block_slot(
            linear_1.input_blocks, linear_1.input_levels, path.input_block,
            "a linear input block");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
            linear_1.output_blocks, linear_1.output_levels, path.output_block,
            "a linear output block");
        const std::string input_base = mh1_node_program_lmajor_base_m(
            input_slot, messages, message_node, message_nodes, "component");
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, pre_gate_adjoint, "node", "nodes", "component");
        text += indent + "for (std::int32_t component = 0; component < "
            + std::to_string(path.width) + "; ++component)\n";
        text += pad1 + "for (std::int32_t target = 0; target < "
            + std::to_string(path.output_multiplicity) + "; ++target) {\n";
        text += pad2 + "Scalar linear_value_" + suffix + " = Scalar(0);\n";
        text += pad2 + "for (std::int32_t source = 0; source < "
            + std::to_string(path.input_multiplicity) + "; ++source)\n";
        text += pad3 + "linear_value_" + suffix + " += "
            + mh1_node_program_scalar(path.path_weight) + " * "
            + parameter_base + "["
            + std::to_string(linear_1.weight_offset + path.weight_offset)
            + " + source * " + std::to_string(path.output_multiplicity)
            + " + target]\n";
        text += pad4 + "* " + input_base + "[source];\n";
        text += pad2 + "density_value += " + output_base + "[target]\n";
        text += pad3 + "* linear_value_" + suffix + ";\n";
        text += pad1 + "}\n";
    }
    return text;
}

std::string mh1_node_program_host_density_adjoint_rows_helper(
    const Mh1NodeLinear& linear_1, const std::string& qualifier)
{
    // Bit-exact 6-node x 16-target SIMD-tiled version of
    // `mh1_node_program_density_adjoint`: evaluates the exact same
    // (bias, path, component, target, source) IEEE-754 accumulation order per
    // node while keeping weight accesses contiguous along `target` and reusing
    // each weight panel across `mh1_tile_rows` nodes.
    std::string text = qualifier + "void mh1_node_program_density_adjoint_rows(\n"
        "    const Scalar* __restrict__ pre_gate_adjoint,\n"
        "    const Scalar* __restrict__ messages,\n"
        "    const Scalar* __restrict__ density,\n"
        "    Scalar density_scale,\n"
        "    std::int32_t nodes,\n"
        "    const Scalar* __restrict__ parameters,\n"
        "    Scalar* __restrict__ density_adjoint)\n"
        "{\n"
        "    for (std::int32_t node = 0; node < nodes; ++node)\n"
        "        density_adjoint[node] = Scalar(0);\n";
    if (linear_1.bias_count != 0) {
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
                "        Scalar bias_sum = Scalar(0);\n";
        for (std::size_t block_index = 0;
             block_index < linear_1.output_blocks.size(); ++block_index) {
            const Mh1NodeLinearBlock& block =
                linear_1.output_blocks[block_index];
            if (!mh1_node_program_written(linear_1, static_cast<int>(block_index))
                || !mh1_node_program_block_has_bias(linear_1, block))
                continue;
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                linear_1.output_blocks, linear_1.output_levels,
                static_cast<int>(block_index), "a linear output block");
            const std::string base = mh1_node_program_lmajor_base_m(
                slot, "pre_gate_adjoint", "node", "nodes", "component");
            const std::string parameter_index =
                "(" + std::to_string(mh1_node_program_packed_base(
                    linear_1.output_blocks, static_cast<int>(block_index)))
                + " + channel * " + std::to_string(block.components)
                + " + component)";
            text += "        for (std::int32_t component = 0; component < "
                + std::to_string(slot.rows_per_node) + "; ++component)\n"
                "            for (std::int32_t channel = 0; channel < "
                + std::to_string(block.multiplicity) + "; ++channel)\n"
                "                bias_sum += " + base + "[channel]\n"
                "                    * parameters["
                + std::to_string(linear_1.bias_offset) + " + "
                + parameter_index + "];\n";
        }
        text += "        density_adjoint[node] = bias_sum;\n"
                "    }\n";
    }
    for (const Mh1NodeLinearPath& path : linear_1.paths) {
        const Mh1LmajorSlot input_slot = mh1_node_program_lmajor_block_slot(
            linear_1.input_blocks, linear_1.input_levels, path.input_block,
            "a linear input block");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
            linear_1.output_blocks, linear_1.output_levels, path.output_block,
            "a linear output block");
        const std::string pw = mh1_node_program_scalar(path.path_weight);
        const std::string w_off = std::to_string(
            linear_1.weight_offset + path.weight_offset);
        const std::string in_m = std::to_string(path.input_multiplicity);
        const std::string out_m = std::to_string(path.output_multiplicity);
        const std::string width_s = std::to_string(path.width);
        const int tiled_targets = (path.output_multiplicity / 16) * 16;
        text += "    {\n"
                "        const Scalar* const __restrict__ weight = parameters + "
            + w_off + ";\n"
                "        std::int32_t base_node = 0;\n";
        if (tiled_targets > 0) {
            text += "        for (; base_node + mh1_tile_rows <= nodes;\n"
                    "             base_node += mh1_tile_rows) {\n"
                    "            for (std::int32_t component = 0; component < "
                + width_s + "; ++component) {\n"
                    "                const Scalar* in_rows[mh1_tile_rows];\n"
                    "                const Scalar* out_rows[mh1_tile_rows];\n"
                    "                for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                    "                    const std::int32_t node = base_node + row;\n"
                    "                    in_rows[row] = "
                + mh1_node_program_lmajor_base_m(
                    input_slot, "messages", "node", "nodes", "component")
                + ";\n"
                    "                    out_rows[row] = "
                + mh1_node_program_lmajor_base_m(
                    output_slot, "pre_gate_adjoint", "node", "nodes", "component")
                + ";\n"
                    "                }\n"
                    "                for (std::int32_t target_base = 0; target_base < "
                + std::to_string(tiled_targets) + "; target_base += mh1_tile_lanes) {\n"
                "                    Scalar tile[mh1_tile_rows][mh1_tile_lanes];\n"
                "                    for (std::int32_t row = 0; row < mh1_tile_rows; ++row)\n"
                "                        for (std::int32_t lane = 0; lane < mh1_tile_lanes; ++lane)\n"
                "                            tile[row][lane] = Scalar(0);\n"
                "                    for (std::int32_t source = 0; source < "
                + in_m + "; ++source) {\n"
                "                        const Scalar* const panel = weight\n"
                "                            + static_cast<std::int64_t>(source) * "
                + out_m + " + target_base;\n"
                "                        for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                "                            const Scalar value = in_rows[row][source];\n"
                "#pragma omp simd\n"
                "                            for (std::int32_t lane = 0; lane < mh1_tile_lanes; ++lane)\n"
                "                                tile[row][lane] += " + pw + " * panel[lane] * value;\n"
                "                        }\n"
                "                    }\n"
                "                    for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                "                        Scalar acc = density_adjoint[base_node + row];\n"
                "                        const Scalar* const out_row = out_rows[row] + target_base;\n"
                "                        for (std::int32_t lane = 0; lane < mh1_tile_lanes; ++lane)\n"
                "                            acc += out_row[lane] * tile[row][lane];\n"
                "                        density_adjoint[base_node + row] = acc;\n"
                "                    }\n"
                "                }\n";
            if (tiled_targets < path.output_multiplicity) {
                text += "                for (std::int32_t target = "
                    + std::to_string(tiled_targets) + "; target < " + out_m + "; ++target) {\n"
                    "                    for (std::int32_t row = 0; row < mh1_tile_rows; ++row) {\n"
                    "                        Scalar lv = Scalar(0);\n"
                    "                        for (std::int32_t source = 0; source < "
                    + in_m + "; ++source)\n"
                    "                            lv += " + pw + " * weight[source * "
                    + out_m + " + target] * in_rows[row][source];\n"
                    "                        density_adjoint[base_node + row] += out_rows[row][target] * lv;\n"
                    "                    }\n"
                    "                }\n";
            }
            text += "            }\n"
                    "        }\n";
        }
        text += "        for (std::int32_t node = base_node; node < nodes; ++node) {\n"
                "            Scalar acc = density_adjoint[node];\n"
                "            for (std::int32_t component = 0; component < "
            + width_s + "; ++component) {\n"
                "                const Scalar* const in_row = "
            + mh1_node_program_lmajor_base_m(
                input_slot, "messages", "node", "nodes", "component")
            + ";\n"
                "                const Scalar* const out_row = "
            + mh1_node_program_lmajor_base_m(
                output_slot, "pre_gate_adjoint", "node", "nodes", "component")
            + ";\n"
                "                for (std::int32_t target = 0; target < "
            + out_m + "; ++target) {\n"
                "                    Scalar lv = Scalar(0);\n"
                "                    for (std::int32_t source = 0; source < "
            + in_m + "; ++source)\n"
                "                        lv += " + pw + " * weight[source * "
            + out_m + " + target] * in_row[source];\n"
                "                    acc += out_row[target] * lv;\n"
                "                }\n"
                "            }\n"
                "            density_adjoint[node] = acc;\n"
                "        }\n"
                "    }\n";
    }
    text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            "        const Scalar normalization = Scalar(1) + density_scale * density[node];\n"
            "        density_adjoint[node] = -density_scale * density_adjoint[node]\n"
            "            / (normalization * normalization);\n"
            "    }\n"
            "}\n\n";
    return text;
}

std::string mh1_node_program_host_density_adjoint_helper(
    const Mh1NodeLinear& linear_1, const std::string& qualifier,
    bool tiled = false)
{
    return qualifier + "Scalar mh1_node_program_density_adjoint"
        + (tiled ? "_tile" : "") + "(\n"
        "    const Scalar* pre_gate_adjoint,\n"
        "    const Scalar* messages,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    const Scalar* parameters"
        + (tiled ? ",\n    std::int64_t message_first,\n"
                   "    std::int64_t message_stride" : std::string())
        + ")\n"
        "{\n"
        + mh1_node_program_density_adjoint_body_lmajor(
            linear_1, "parameters", "pre_gate_adjoint", "messages", "    ",
            tiled ? "node + message_first" : "node",
            tiled ? "message_stride" : "nodes")
        + "    return density_value;\n"
          "}\n\n";
}

std::string mh1_node_program_host_product_forward_rows_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier, bool tiled = false)
{
    // Same rule as the linear twin: the untiled helper is byte-identical; the
    // `_tile` twin takes the input/output row pairs.
    return qualifier + "void mh1_node_program_product_forward_rows"
        + (tiled ? "_tile" : "") + "(\n"
        "    const Scalar* input,\n"
        "    const Scalar* product_weights,\n"
        "    const std::int32_t* species_rows,\n"
        "    std::int32_t nodes,\n"
        "    Scalar* output"
        + (tiled ? ",\n    std::int64_t input_first,\n"
                   "    std::int64_t input_stride,\n"
                   "    std::int64_t output_first,\n"
                   "    std::int64_t output_stride" : std::string())
        + ")\n"
        "{\n"
        "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
        "        const std::int32_t species = species_rows[node];\n"
        + mh1_node_program_product_tree_forward_body(
              product, tree, Mh1ProductTreeChannel::Serial,
              "input", "output", "        ",
              tiled ? "node + input_first" : "node",
              tiled ? "input_stride" : "nodes",
              tiled ? "node + output_first" : "node",
              tiled ? "output_stride" : "nodes")
        + "    }\n"
          "}\n\n";
}

std::string mh1_node_program_host_product_reverse_rows_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier, bool tiled = false)
{
    return qualifier + "void mh1_node_program_product_reverse_rows"
        + (tiled ? "_tile" : "") + "(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    const Scalar* product_weights,\n"
        "    const std::int32_t* species_rows,\n"
        "    std::int32_t nodes,\n"
        "    Scalar* input_adjoint"
        + (tiled ? ",\n    std::int64_t input_first,\n"
                   "    std::int64_t input_stride,\n"
                   "    std::int64_t adjoint_first,\n"
                   "    std::int64_t adjoint_stride" : std::string())
        + ")\n"
        "{\n"
        "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
        "        const std::int32_t species = species_rows[node];\n"
        + mh1_node_program_product_reverse_contract_body_lmajor(
            product, tree, "input", "output_adjoint", "input_adjoint",
            tiled ? "node + input_first" : "node",
            tiled ? "input_stride" : "nodes",
            tiled ? "node + adjoint_first" : "node",
            tiled ? "adjoint_stride" : "nodes")
        + "    }\n"
          "}\n\n";
}
// The host artifacts reuse the device register-resident gate bodies with a
// serial element walk, so these emitters and the pre-gate recipe they call are
// declared here and defined below with the device emitters.
//
// Which residual term the rebuild adds after `scale * linear_1 bias`: layer
// 0's reduced slab, or layer 1's unscaled `linear_res` bias followed by the
// residual GEMM's own stored row.
enum class Mh1PregateResidual { LevelZeroSlab, LayerOneRow };
std::string mh1_node_program_pregate_register_value(
    const Mh1NodeProgram& contract, const Mh1LmajorSlot& slot,
    const std::string& component, const std::string& channel,
    const std::string& tensor, const std::string& target,
    const std::string& indent,
    Mh1PregateResidual residual = Mh1PregateResidual::LevelZeroSlab,
    const std::string& retain = "",
    const std::string& node_expression = "node",
    const std::string& nodes_expression = "nodes");
Mh1LmajorSlot mh1_node_program_pregate_level_slot(const Mh1LmajorLevel& level);
const Mh1LmajorLevel* mh1_node_program_level(
    const std::vector<Mh1LmajorLevel>& levels, int l);
const Mh1NodeLinearPath* mh1_node_program_level_path(
    const Mh1NodeLinear& linear, int level_l);
std::string mh1_node_program_gate_forward_register_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool serial, bool layer_zero = true, bool tiled = false);
std::string mh1_node_program_gate_reverse_register_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool serial);
std::string mh1_node_program_host_reverse_tile_helpers(
    const Mh1NodeProgram& contract, bool layer_zero,
    const std::string& qualifier);

std::string mh1_node_program_host_helpers(
    const Mh1NodeProgram& contract, bool reverse, bool layer_zero,
    const std::string& qualifier)
{
    std::string text = mh1_node_program_host_tile_helpers();
    if (!reverse) {
        if (!layer_zero) {
            // Layer 1 stores linear_1's bare product and linear_res' whole-node
            // product in a row of its own; the gate rebuilds the seam's scaled
            // row in registers and stores it back for the reverse, so the host
            // leaves the same pre_gate array the device does.
            text += mh1_node_program_host_linear_forward_rows_helper(
                contract.linear_1, "linear_1", qualifier, false);
            text += mh1_node_program_host_linear_forward_rows_helper(
                contract.linear_res, "linear_res", qualifier, false);
            text += mh1_node_program_gate_forward_register_helper(
                contract, qualifier, true, false);
        } else {
            // Layer 0 stores the bare product and rebuilds the scaled row in
            // the gate, so both targets leave the same pre_gate array.
            text += mh1_node_program_host_linear_forward_rows_helper(
                contract.linear_1, "linear_1", qualifier, false);
            text += mh1_node_program_gate_forward_register_helper(
                contract, qualifier, true);
        }
        if (!layer_zero) {
            text += mh1_node_program_host_linear_forward_rows_helper(
                contract.linear_up, "linear_up", qualifier);
        }
        text += mh1_node_program_host_linear_forward_rows_helper(
            contract.linear_2, "linear_2", qualifier);
        text += mh1_node_program_host_product_forward_rows_helper(
            contract.product, contract.product_tree, qualifier);
        // Task 3's tiled twins: the same bodies addressing a row tile of the
        // resident l-major tensors. Only the host forward entry selects them,
        // and only when the launch packet names a tile; the untiled helpers
        // above stay byte-identical (R4).
        text += mh1_node_program_host_linear_forward_rows_helper(
            contract.linear_1, "linear_1", qualifier, false, true);
        if (!layer_zero) {
            text += mh1_node_program_host_linear_forward_rows_helper(
                contract.linear_res, "linear_res", qualifier, false, true);
        }
        text += mh1_node_program_gate_forward_register_helper(
            contract, qualifier, true, layer_zero, true);
        text += mh1_node_program_host_linear_forward_rows_helper(
            contract.linear_2, "linear_2", qualifier, true, true);
        text += mh1_node_program_host_product_forward_rows_helper(
            contract.product, contract.product_tree, qualifier, true);
        return text;
    }
    text += mh1_node_program_host_product_reverse_rows_helper(
        contract.product, contract.product_tree, qualifier);
    text += mh1_node_program_host_linear_reverse_rows_helper(
        contract.linear_2, "linear_2", qualifier);
    if (layer_zero) {
        text += mh1_node_program_gate_reverse_register_helper(
            contract, qualifier, true);
    } else {
        text += qualifier + "void mh1_node_program_gate_reverse(\n"
            "    const Scalar* input,\n"
            "    const Scalar* output_adjoint,\n"
            "    std::int32_t node,\n"
            "    std::int32_t nodes,\n"
            "    Scalar* input_adjoint)\n"
            "{\n"
            + mh1_node_program_gate_reverse_body_lmajor(
                contract.gate, contract.linear_res.output_levels,
                contract.linear_2.input_levels, "input", "output_adjoint",
                "input_adjoint")
            + "}\n\n";
    }
    text += mh1_node_program_host_density_adjoint_helper(
        contract.linear_1, qualifier);
    text += mh1_node_program_host_density_adjoint_rows_helper(
        contract.linear_1, qualifier);
    text += mh1_node_program_host_linear_reverse_rows_helper(
        contract.linear_1, "linear_1", qualifier);
    if (layer_zero) {
        text += mh1_node_program_host_reverse_tile_helpers(
            contract, layer_zero, qualifier);
        return text;
    }
    text += mh1_node_program_host_linear_reverse_rows_helper(
        contract.linear_res, "linear_res", qualifier);
    text += mh1_node_program_host_linear_reverse_rows_helper(
        contract.linear_up, "linear_up", qualifier);
    // Task 4's tiled reverse twins: the conditional forward seam replay and
    // the row-addressed reverse phases. Host-only, selected by the `_tile`
    // entry below; the untiled helpers above stay byte-identical (R4/R15).
    text += mh1_node_program_host_reverse_tile_helpers(
        contract, layer_zero, qualifier);
    return text;
}

std::string mh1_node_program_host_node_forward_body(
    const Mh1NodeProgram& contract, const bool layer_zero,
    const bool factored = false, bool tiled = false)
{
    if (factored && layer_zero) {
        std::string text = "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
            "    const Scalar* const density =\n"
            "        static_cast<const Scalar*>(args->node_density);\n"
            "    Scalar* const pre_gate = static_cast<Scalar*>(args->pre_gate);\n"
            "    Scalar* const gated = static_cast<Scalar*>(args->gated);\n"
            "    Scalar* const interaction_output =\n"
            "        static_cast<Scalar*>(args->interaction_output);\n"
            "    Scalar* const layer_output = static_cast<Scalar*>(args->layer_output);\n"
            "    const Scalar* const product_weights =\n"
            "        static_cast<const Scalar*>(args->product_weights);\n"
            "    const std::int32_t* const species_rows =\n"
            "        static_cast<const std::int32_t*>(args->node_species);\n"
            "    const Scalar density_scale = linear_parameters["
            + std::to_string(contract.normalization_offset + 1) + "];\n";
        text += "    (void)density_scale;\n"
            "    for (std::int32_t node = 0; node < nodes; ++node)\n"
            "        mh1_node_program_gate_forward_register(\n"
            "            args, pre_gate, gated, node, nodes, density[node],\n"
            "            linear_parameters);\n";
        text += "    mh1_node_program_linear_2_forward_rows(\n"
            "        gated, nodes, linear_parameters + "
            + std::to_string(contract.linear_2.pack_offset)
            + ", interaction_output);\n"
            "    mh1_node_program_product_forward_rows(\n"
            "        interaction_output, product_weights, species_rows,\n"
            "        nodes, layer_output);\n";
        return text;
    }
    if (tiled) {
        // Task 3's tile body: the same statements as the untiled body, with
        // the resident l-major tensors addressed at `tile_first` with the
        // full-N prefix stride and the tile scratch from row 0. The untiled
        // body below is untouched byte for byte.
        std::string text =
            "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
            "    const Scalar* const messages =\n"
            "        static_cast<const Scalar*>(args->messages);\n"
            "    const Scalar* const density =\n"
            "        static_cast<const Scalar*>(args->node_density);\n"
            "    const Scalar* const up =\n"
            "        static_cast<const Scalar*>(args->up);\n"
            "    Scalar* const pre_gate =\n"
            "        static_cast<Scalar*>(args->pre_gate);\n"
            "    Scalar* const gated =\n"
            "        static_cast<Scalar*>(args->gated);\n"
            "    Scalar* const interaction_output =\n"
            "        static_cast<Scalar*>(args->interaction_output);\n"
            "    Scalar* const layer_output =\n"
            "        static_cast<Scalar*>(args->layer_output);\n"
            "    const Scalar* const product_weights =\n"
            "        static_cast<const Scalar*>(args->product_weights);\n"
            "    const std::int32_t* const species_rows =\n"
            "        static_cast<const std::int32_t*>(args->node_species);\n"
            "    const std::int64_t tile_first = args->tile_first;\n"
            "    const std::int64_t resident_stride = args->tile_node_stride;\n"
            "    const std::int64_t seam_first =\n"
            "        (args->tile_resident & 1u) != 0 ? tile_first : 0;\n"
            "    const std::int64_t seam_stride =\n"
            "        (args->tile_resident & 1u) != 0 ? resident_stride\n"
            "        : static_cast<std::int64_t>(nodes);\n"
            "    const std::int64_t interaction_first =\n"
            "        (args->tile_resident & 2u) != 0 ? tile_first : 0;\n"
            "    const std::int64_t interaction_stride =\n"
            "        (args->tile_resident & 2u) != 0 ? resident_stride\n"
            "        : static_cast<std::int64_t>(nodes);\n";
        if (layer_zero) {
            text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
                + mh1_node_program_lmajor_zero_loop(
                      contract.linear_res.output_levels, "pre_gate",
                      "node + seam_first", "seam_stride", "index", "        ")
                + "    }\n";
            text += "    mh1_node_program_linear_1_forward_rows_tile(\n"
                    "        messages, nodes, linear_parameters + "
                + std::to_string(contract.linear_1.pack_offset)
                + ", pre_gate, tile_first, resident_stride, seam_first,"
                  " seam_stride);\n";
            text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                    "        mh1_node_program_gate_forward_register_tile(\n"
                    "            args, pre_gate, gated, node, nodes, density[node],\n"
                    "            linear_parameters);\n";
        } else {
            text += "    Scalar* const residual_output =\n"
                    "        static_cast<Scalar*>(args->residual_output);\n";
            text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
                + mh1_node_program_lmajor_zero_loop(
                      contract.linear_res.output_levels, "pre_gate",
                      "node + seam_first", "seam_stride", "index", "        ")
                + "    }\n";
            text += "    mh1_node_program_linear_1_forward_rows_tile(\n"
                    "        messages, nodes, linear_parameters + "
                + std::to_string(contract.linear_1.pack_offset)
                + ", pre_gate, tile_first, resident_stride, seam_first,"
                  " seam_stride);\n";
            text += "    mh1_node_program_linear_res_forward_rows_tile(\n"
                    "        up, nodes, linear_parameters + "
                + std::to_string(contract.linear_res.pack_offset)
                + ", residual_output, tile_first, resident_stride, 0, nodes);\n";
            text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                    "        mh1_node_program_gate_forward_register_tile(\n"
                    "            args, pre_gate, gated, node, nodes, density[node],\n"
                    "            linear_parameters);\n";
        }
        text += "    mh1_node_program_linear_2_forward_rows_tile(\n"
                "        gated, nodes, linear_parameters + "
            + std::to_string(contract.linear_2.pack_offset)
            + ", interaction_output, 0, nodes, interaction_first,"
              " interaction_stride);\n";
        text += "    mh1_node_program_product_forward_rows_tile(\n"
                "        interaction_output, product_weights, species_rows,\n"
                "        nodes, layer_output, interaction_first,"
                " interaction_stride,\n"
                "        tile_first, resident_stride);\n";
        return text;
    }
    std::string text;
    text += "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n";
    text += "    const Scalar* const messages =\n"
            "        static_cast<const Scalar*>(args->messages);\n";
    text += "    const Scalar* const density =\n"
            "        static_cast<const Scalar*>(args->node_density);\n";
    text += "    const Scalar* const up =\n"
            "        static_cast<const Scalar*>(args->up);\n";
    text += "    Scalar* const pre_gate =\n"
            "        static_cast<Scalar*>(args->pre_gate);\n";
    text += "    Scalar* const gated =\n"
            "        static_cast<Scalar*>(args->gated);\n";
    text += "    Scalar* const interaction_output =\n"
            "        static_cast<Scalar*>(args->interaction_output);\n";
    text += "    Scalar* const layer_output =\n"
            "        static_cast<Scalar*>(args->layer_output);\n";
    text += "    const Scalar* const product_weights =\n"
            "        static_cast<const Scalar*>(args->product_weights);\n";
    text += "    const std::int32_t* const species_rows =\n"
            "        static_cast<const std::int32_t*>(args->node_species);\n";
    if (layer_zero) {
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            + mh1_node_program_lmajor_zero_loop(
                  contract.linear_res.output_levels, "pre_gate", "node",
                  "nodes", "index", "        ")
            + "    }\n";
        // The bare product lands in pre_gate; the gate rebuilds the scaled,
        // biased, residual-carrying value in registers (R1).
        text += "    mh1_node_program_linear_1_forward_rows(\n"
                "        messages, nodes, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ", pre_gate);\n";
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_forward_register(\n"
                "            args, pre_gate, gated, node, nodes, density[node],\n"
                "            linear_parameters);\n";
    } else {
        // `pre_gate` starts zeroed and `linear_res`' row likewise: nothing
        // accumulates into either, so every element is written once before any
        // read. The gate rebuilds the seam's scaled row in registers and
        // stores it back for the reverse (R1 on layer 1).
        text += "    Scalar* const residual_output =\n"
                "        static_cast<Scalar*>(args->residual_output);\n";
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            + mh1_node_program_lmajor_zero_loop(
                  contract.linear_res.output_levels, "pre_gate", "node",
                  "nodes", "index", "        ")
            + "    }\n";
        text += "    mh1_node_program_linear_1_forward_rows(\n"
                "        messages, nodes, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ", pre_gate);\n";
        text += "    mh1_node_program_linear_res_forward_rows(\n"
                "        up, nodes, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ", residual_output);\n";
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_forward_register(\n"
                "            args, pre_gate, gated, node, nodes, density[node],\n"
                "            linear_parameters);\n";
    }
    text += "    mh1_node_program_linear_2_forward_rows(\n"
            "        gated, nodes, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ", interaction_output);\n";
    text += "    mh1_node_program_product_forward_rows(\n"
            "        interaction_output, product_weights, species_rows,\n"
            "        nodes, layer_output);\n";
    return text;
}

std::string mh1_node_program_host_node_reverse_body(
    const Mh1NodeProgram& contract, bool layer_zero, bool factored = false)
{
    std::string text;
    text += "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n";
    text += "    const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n";
    text += "    const Scalar* const output_adjoint =\n"
            "        static_cast<const Scalar*>(args->layer_output_adjoint);\n";
    text += "    const Scalar* const messages =\n"
            "        static_cast<const Scalar*>(args->messages);\n";
    text += "    const Scalar* const density =\n"
            "        static_cast<const Scalar*>(args->node_density);\n";
    text += "    const Scalar* const interaction =\n"
            "        static_cast<const Scalar*>(args->retained_interaction_output);\n";
    text += "    const Scalar* const retained_pre_gate =\n"
            "        static_cast<const Scalar*>(args->retained_pre_gate);\n";
    text += "    const Scalar* const product_weights =\n"
            "        static_cast<const Scalar*>(args->product_weights);\n";
    text += "    const std::int32_t* const species_rows =\n"
            "        static_cast<const std::int32_t*>(args->node_species);\n";
    text += "    Scalar* const interaction_adjoint =\n"
            "        static_cast<Scalar*>(args->interaction_adjoint);\n";
    text += "    Scalar* const gated_adjoint =\n"
            "        static_cast<Scalar*>(args->gated_adjoint);\n";
    text += "    Scalar* const pre_gate_adjoint =\n"
            "        static_cast<Scalar*>(args->pre_gate_adjoint);\n";
    if (!factored)
        text += "    Scalar* const message_adjoint =\n"
                "        static_cast<Scalar*>(args->message_adjoint);\n";
    text += "    Scalar* const density_adjoint =\n"
            "        static_cast<Scalar*>(args->density_adjoint);\n";
    if (!layer_zero)
        text += "    Scalar* const up_adjoint =\n"
                "        static_cast<Scalar*>(args->up_adjoint);\n"
                "    Scalar* const previous =\n"
                "        static_cast<Scalar*>(args->previous_layer_adjoint);\n"
                "    Scalar* const up_input_adjoint =\n"
                "        static_cast<Scalar*>(args->up_input_adjoint);\n";
    text += "    mh1_node_program_product_reverse_rows(\n"
            "        interaction, output_adjoint, product_weights,\n"
            "        species_rows, nodes, interaction_adjoint);\n";
    text += "    mh1_node_program_linear_2_reverse_rows(\n"
            "        interaction_adjoint, nodes, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ", gated_adjoint);\n";
    if (layer_zero)
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_reverse_register(\n"
                "            args, retained_pre_gate, gated_adjoint,\n"
                "            pre_gate_adjoint, node, nodes, density[node],\n"
                "            linear_parameters);\n";
    else
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_reverse(\n"
                "            retained_pre_gate, gated_adjoint, node, nodes,\n"
                "            pre_gate_adjoint);\n";
    if (!layer_zero)
        text += "    mh1_node_program_linear_res_reverse_rows(\n"
                "        pre_gate_adjoint, nodes, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ", up_adjoint);\n";
    if (factored) {
        // The retained row is the raw product, so the dot rebuilds the scaled
        // value with the forward's register recipe before subtracting the
        // residual slab (the seam identity read `stored - slab`).
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
                "        const Scalar normalization = Scalar(1)\n"
                "            + density_scale * density[node];\n"
                "        const Scalar scale = Scalar(1)\n"
                "            / (Scalar(1) + density_scale * density[node]);\n"
                "        const Scalar* const h0_residual_row =\n"
                "            static_cast<const Scalar*>(args->h0_residual)\n"
                "            + static_cast<std::int64_t>(args->node_species[node])\n"
                "                * args->h0_residual_width;\n"
                "        Scalar dot_sum = Scalar(0);\n";
        for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            const Mh1LmajorSlot slot =
                mh1_node_program_pregate_level_slot(level);
            text += "        for (std::int32_t component = 0; component < "
                + std::to_string(level.rows_per_node) + "; ++component)\n"
                "            for (std::int32_t channel = 0; channel < "
                + std::to_string(level.row_width) + "; ++channel) {\n"
                + mh1_node_program_pregate_register_value(
                      contract, slot, "component", "channel",
                      "retained_pre_gate", "pre_gate_value", "                ")
                + "                const std::int64_t offset =\n"
                "                    static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems) + "\n"
                "                    + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + "\n"
                "                    + static_cast<std::int64_t>(component) * "
                + std::to_string(level.row_width) + " + channel;\n"
                "                dot_sum += (pre_gate_adjoint[offset]\n"
                "                    / normalization) * pre_gate_value;\n"
                "            }\n";
        }
        const int residual_extent = contract.linear_res.output_levels.front().row_width;
        text += "        for (std::int32_t index = 0; index < "
            + std::to_string(residual_extent) + "; ++index)\n"
                "            dot_sum -= (pre_gate_adjoint[node * "
            + std::to_string(residual_extent) + " + index] / normalization)\n"
                "                * h0_residual_row[index];\n"
                "        density_adjoint[node] = density_scale != Scalar(0)\n"
                "            ? -density_scale * dot_sum : Scalar(0);\n"
                "    }\n";
    } else {
        text += "    if (density_scale != Scalar(0)) {\n";
        text += "        mh1_node_program_density_adjoint_rows(\n"
                "            pre_gate_adjoint, messages, density, density_scale,\n"
                "            nodes, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ", density_adjoint);\n";
        text += "    } else {\n";
        text += "        for (std::int32_t node = 0; node < nodes; ++node)\n"
                "            density_adjoint[node] = Scalar(0);\n";
        text += "    }\n";
    }
    text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n";
    text += "        const Scalar normalization = Scalar(1)\n"
            "            + density_scale * density[node];\n";
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += "        for (std::int32_t index = 0; index < "
            + std::to_string(extent) + "; ++index) {\n";
        text += "            const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * " + std::to_string(extent)
            + " + index;\n";
        text += "            pre_gate_adjoint[offset] /= normalization;\n";
        text += "        }\n";
    }
    text += "    }\n";
    if (!factored)
        text += "    mh1_node_program_linear_1_reverse_rows(\n"
                "        pre_gate_adjoint, nodes, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ", message_adjoint);\n";
    if (!layer_zero) {
        text += "    mh1_node_program_linear_up_reverse_rows(\n"
                "        up_adjoint, nodes, linear_parameters + "
            + std::to_string(contract.linear_up.pack_offset)
            + ", up_input_adjoint);\n";
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            + mh1_node_program_lmajor_copy_loop(
                  contract.skip.input_levels, "previous", "up_input_adjoint",
                  "node", "nodes", "index", "        ")
            + "    }\n";
    }
    return text;
}

// Block-parallel device path.
//
// The device entry kernels launch exactly one node per block, so a node's
// per-node helpers may spread the node's independent elements over the block:
// thread `threadIdx.x` owns every `blockDim.x`-th element of the loop the
// serial emission runs, while the element's own source/target loop stays
// serial and the paths (and the gate's per-channel terms, the product's
// per-channel terms) stay in the serial emission's order. Every helper closes
// with `__syncthreads()`, so once it returns its rows are complete and
// visible to the whole block; the node bodies therefore only need their own
// barriers around the cooperative density reduction and scaling. The host
// artifacts emit the Host helpers above instead.
// ---------------------------------------------------------------------------

// `indent + for (<index> = threadIdx.x; <index> < extent; += blockDim.x)`.
std::string mh1_node_program_block_loop_header(
    const std::string& indent, const std::string& index,
    const std::string& extent)
{
    const std::string continuation = indent + "     ";
    return indent + "for (std::int32_t " + index
        + " = static_cast<std::int32_t>(threadIdx.x);\n" + continuation
        + index + " < " + extent + ";\n" + continuation + index
        + " += static_cast<std::int32_t>(blockDim.x)) {\n";
}

// The same walk without a block: a host artifact's gate helpers are called
// once per node from a serial entry, so every element is one thread's.
std::string mh1_node_program_gate_loop_header(
    bool serial, const std::string& indent, const std::string& index,
    const std::string& extent)
{
    if (!serial)
        return mh1_node_program_block_loop_header(indent, index, extent);
    return indent + "for (std::int32_t " + index + " = 0; " + index
        + " < " + extent + "; ++" + index + ") {\n";
}

// Device l-major slab traversal: the kernel owns one node per block, so a
// level's `rows_per_node * row_width` elements start at
// `nodes * prefix + node * extent`, with 64-bit products. Threads stride the
// whole level, exactly like the serial emitter's per-element loop.
std::string mh1_node_program_block_zero_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& tensor,
    const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += indent + "    " + tensor + "[static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index] = Scalar(0);\n";
        text += indent + "}\n";
    }
    return text;
}

std::string mh1_node_program_block_add_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& target,
    const std::string& source, const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += indent + "    const std::int64_t offset = "
            + "static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += indent + "    " + target + "[offset] += " + source
            + "[offset];\n";
        text += indent + "}\n";
    }
    return text;
}

std::string mh1_node_program_block_copy_loop(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& target,
    const std::string& source, const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += indent + "    const std::int64_t offset = "
            + "static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += indent + "    " + target + "[offset] = " + source
            + "[offset];\n";
        text += indent + "}\n";
    }
    return text;
}

// Linear forward: the zero-init is block-parallel (and barrier'd before the
// accumulation reads it), then each path's (component, target) elements are
// block-parallel with the source sum serial per element; a barrier after each
// path keeps a later path's `+=` ordered behind an earlier one's.
std::string mh1_node_program_linear_forward_block_body(
    const Mh1NodeLinear& linear, bool add_bias = true)
{
    std::string text;
    text += mh1_node_program_block_zero_loop(
        linear.output_levels, "output", "    ");
    text += "    __syncthreads();\n";
    for (const Mh1LmajorLevel& level : linear.output_levels) {
        for (int block_index : level.blocks) {
            const Mh1NodeLinearBlock& block =
                linear.output_blocks[static_cast<std::size_t>(block_index)];
            const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
                linear.output_blocks, linear.output_levels, block_index,
                "a linear output block");
            const std::string output_base = mh1_node_program_lmajor_base_m(
                output_slot, "output", "node", "nodes", "component");
            bool has_path = false;
            for (const Mh1NodeLinearPath& path : linear.paths)
                if (path.output_block == block_index
                    && linear.input_blocks[static_cast<std::size_t>(
                           path.input_block)]
                           .l == level.l)
                    has_path = true;
            if (!has_path)
                continue;
            text += "    for (std::int32_t component = 0; component < "
                + std::to_string(level.rows_per_node) + "; ++component) {\n";
            text += mh1_node_program_block_loop_header(
                "        ", "channel", std::to_string(block.multiplicity));
            text += "            Scalar value = Scalar(0);\n";
            for (const Mh1NodeLinearPath& path : linear.paths) {
                if (path.output_block != block_index)
                    continue;
                if (linear.input_blocks[static_cast<std::size_t>(
                        path.input_block)]
                        .l != level.l)
                    continue;
                const Mh1LmajorSlot input_slot =
                    mh1_node_program_lmajor_block_slot(
                        linear.input_blocks, linear.input_levels,
                        path.input_block, "a linear input block");
                const std::string input_base = mh1_node_program_lmajor_base_m(
                    input_slot, "input", "node", "nodes", "component");
                text += "            for (std::int32_t source = 0; source < "
                    + std::to_string(path.input_multiplicity) + "; ++source)\n";
                text += "                value += "
                    + mh1_node_program_scalar(path.path_weight)
                    + " * parameters["
                    + std::to_string(linear.weight_offset + path.weight_offset)
                    + " + source * " + std::to_string(path.output_multiplicity)
                    + " + channel]\n";
                text += "                    * (" + input_base + ")[source];\n";
            }
            text += "            (" + output_base + ")[channel] += value;\n";
            text += "        }\n";
            text += "    }\n";
        }
    }
    for (std::size_t block_index = 0;
         add_bias && block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (!mh1_node_program_written(linear, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(linear, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels,
            static_cast<int>(block_index), "a linear output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "output", "node", "nodes", "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  linear.output_blocks, static_cast<int>(block_index)))
            + " + channel * " + components + " + component)";
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", multiplicity);
        text += "            (" + base + ")[channel] += parameters["
            + std::to_string(linear.bias_offset) + " + " + parameter_index
            + "];\n";
        text += "        }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Linear reverse: the zero-init is block-parallel (and barrier'd), then each
// path's (component, source) elements are block-parallel with the target sum
// serial per element; a barrier after each path keeps the adjoint `+=`s
// ordered.
std::string mh1_node_program_linear_reverse_block_body(
    const Mh1NodeLinear& linear)
{
    std::string text;
    text += mh1_node_program_block_zero_loop(
        linear.input_levels, "input_adjoint", "    ");
    text += "    __syncthreads();\n";
    for (const Mh1NodeLinearPath& path : linear.paths) {
        const Mh1LmajorSlot input_slot = mh1_node_program_lmajor_block_slot(
            linear.input_blocks, linear.input_levels, path.input_block,
            "a linear input block");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels, path.output_block,
            "a linear output block");
        const std::string input_base = mh1_node_program_lmajor_base_m(
            input_slot, "input_adjoint", "node", "nodes", "component");
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, "output_adjoint", "node", "nodes", "component");
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(path.width) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "source", std::to_string(path.input_multiplicity));
        text += "            Scalar value = Scalar(0);\n";
        text += "            for (std::int32_t target = 0; target < "
            + std::to_string(path.output_multiplicity) + "; ++target)\n";
        text += "                value += "
            + mh1_node_program_scalar(path.path_weight) + " * parameters["
            + std::to_string(linear.weight_offset + path.weight_offset)
            + " + source * " + std::to_string(path.output_multiplicity)
            + " + target]\n";
        text += "                    * (" + output_base + ")[target];\n";
        text += "            (" + input_base + ")[source] += value;\n";
        text += "        }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Linear forward-add-scaled: the bias arm is block-parallel over
// (component, channel), then the paths' (component, target) elements are
// block-parallel with the source sum serial per element. The bias-then-path
// order and the path order are the serial emission's.
std::string mh1_node_program_linear_add_scaled_block_body(
    const Mh1NodeLinear& linear, bool post_scale)
{
    std::string text;
    if (linear.bias_count != 0) {
        for (std::size_t block_index = 0;
             block_index < linear.output_blocks.size(); ++block_index) {
            const Mh1NodeLinearBlock& block =
                linear.output_blocks[block_index];
            if (!mh1_node_program_written(linear, static_cast<int>(block_index))
                || !mh1_node_program_block_has_bias(linear, block))
                continue;
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                linear.output_blocks, linear.output_levels,
                static_cast<int>(block_index), "a linear output block");
            const std::string multiplicity =
                std::to_string(block.multiplicity);
            const std::string components = std::to_string(block.components);
            const std::string base = mh1_node_program_lmajor_base_m(
                slot, "output", "node", "nodes", "component");
            const std::string parameter_index =
                "std::int32_t("
                + std::to_string(mh1_node_program_packed_base(
                      linear.output_blocks, static_cast<int>(block_index)))
                + " + channel * " + components + " + component)";
            text += "    for (std::int32_t component = 0; component < "
                + std::to_string(slot.rows_per_node) + "; ++component)\n";
            text += mh1_node_program_block_loop_header(
                "        ", "channel", multiplicity);
            text += "            (" + base + ")[channel] += scale * parameters["
                + std::to_string(linear.bias_offset) + " + "
                + parameter_index + "];\n";
            text += "        }\n";
        }
        text += "    __syncthreads();\n";
    }
    for (const Mh1LmajorLevel& level : linear.output_levels) {
        for (int block_index : level.blocks) {
            const Mh1NodeLinearBlock& block =
                linear.output_blocks[static_cast<std::size_t>(block_index)];
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                linear.output_blocks, linear.output_levels, block_index,
                "a linear output block");
            const std::string base = mh1_node_program_lmajor_base_m(
                slot, "output", "node", "nodes", "component");
            bool has_path = false;
            for (const Mh1NodeLinearPath& path : linear.paths)
                if (path.output_block == block_index
                    && linear.input_blocks[static_cast<std::size_t>(
                           path.input_block)]
                           .l == level.l)
                    has_path = true;
            if (!has_path)
                continue;
            std::string level_weight = "Scalar(1)";
            if (post_scale) {
                for (const Mh1NodeLinearPath& path : linear.paths) {
                    if (path.output_block != block_index)
                        continue;
                    if (linear.input_blocks[static_cast<std::size_t>(
                            path.input_block)]
                            .l != level.l)
                        continue;
                    level_weight = mh1_node_program_scalar(path.path_weight);
                    break;
                }
            }
            text += "    for (std::int32_t component = 0; component < "
                + std::to_string(level.rows_per_node) + "; ++component) {\n";
            text += mh1_node_program_block_loop_header(
                "        ", "channel", std::to_string(block.multiplicity));
            text += "            Scalar value = Scalar(0);\n";
            for (const Mh1NodeLinearPath& path : linear.paths) {
                if (path.output_block != block_index)
                    continue;
                if (linear.input_blocks[static_cast<std::size_t>(
                        path.input_block)]
                        .l != level.l)
                    continue;
                const Mh1LmajorSlot input_slot =
                    mh1_node_program_lmajor_block_slot(
                        linear.input_blocks, linear.input_levels,
                        path.input_block, "a linear input block");
                const std::string input_base = mh1_node_program_lmajor_base_m(
                    input_slot, "input", "node", "nodes", "component");
                const std::string path_weight = post_scale
                    ? "Scalar(1)" : mh1_node_program_scalar(path.path_weight);
                text += "            for (std::int32_t source = 0; source < "
                    + std::to_string(path.input_multiplicity) + "; ++source)\n";
                text += "                value += " + path_weight
                    + " * parameters["
                    + std::to_string(linear.weight_offset + path.weight_offset)
                    + " + source * " + std::to_string(path.output_multiplicity)
                    + " + channel]\n";
                text += "                    * (" + input_base + ")[source];\n";
            }
            text += "            (" + base + ")[channel] += scale * "
                + (post_scale ? level_weight + " * " : std::string())
                + "value;\n";
            text += "        }\n";
            text += "    }\n";
        }
    }
    text += "    __syncthreads();\n";
    return text;
}

std::string mh1_node_program_zero_forward_block_body(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& tensor)
{
    std::string text = mh1_node_program_block_zero_loop(levels, tensor, "    ");
    text += "    __syncthreads();\n";
    return text;
}

std::string mh1_node_program_skip_finalize_forward_block_body(
    const Mh1NodeProgram& contract)
{
    std::string text;
    for (std::size_t block_index = 0;
         block_index < contract.skip.output_blocks.size(); ++block_index) {
        const Mh1NodeLinearBlock& block =
            contract.skip.output_blocks[block_index];
        if (!mh1_node_program_written(
                contract.skip, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(contract.skip, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            contract.skip.output_blocks, contract.skip.output_levels,
            static_cast<int>(block_index), "a skip output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "skip_block", "node", "nodes", "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  contract.skip.output_blocks, static_cast<int>(block_index)))
            + " + channel * " + components + " + component)";
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", multiplicity);
        text += "            (" + base + ")[channel] += linear_parameters["
            + std::to_string(contract.skip.pack_offset
                + contract.skip.bias_offset)
            + " + " + parameter_index + "];\n";
        text += "        }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Layer 0's reduced residual slab: the first `h0_residual_width` entries of
// the serialized linear_res output, which are exactly the l=0 pre_gate slab
// (`h0_up` is all-scalar, so the non-scalar residual paths are zero). The
// table row is added after the scaled linear_1 product, in the old
// `linear_res_gemm` accumulate position, so the association is unchanged.
std::string mh1_node_program_h0_residual_add_body(
    const Mh1NodeProgram& contract, const std::string& indent,
    const bool block_parallel)
{
    if (contract.linear_res.output_levels.empty()
        || contract.linear_res.output_levels.front().l != 0)
        reject("MH1 node_program linear_res has no l=0 level for h0_residual");
    const Mh1LmajorLevel& level = contract.linear_res.output_levels.front();
    const int extent = level.rows_per_node * level.row_width;
    const std::string body_indent = indent + "    ";
    const std::string element = "pre_gate[static_cast<std::int64_t>("
        + std::to_string(level.prefix_elems) + ") * nodes + "
        "static_cast<std::int64_t>(node) * " + std::to_string(extent)
        + " + index]";
    std::string text = indent
        + "const int32_t* const h0_species = args->node_species;\n";
    text += indent + "const Scalar* const h0_residual_table =\n"
            + indent + "    static_cast<const Scalar*>(args->h0_residual);\n";
    text += indent + "const Scalar* const h0_residual_row = h0_residual_table\n"
        + indent + "    + static_cast<std::int64_t>(h0_species[node])\n"
        + indent + "        * args->h0_residual_width;\n";
    if (block_parallel)
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
    else
        text += indent + "for (std::int32_t index = 0; index < "
            + std::to_string(extent) + "; ++index) {\n";
    const std::string inner = block_parallel ? body_indent : body_indent;
    text += inner + "if (index < args->h0_residual_width)\n";
    text += inner + "    " + element + " += h0_residual_row[index];\n";
    text += indent + "}\n";
    return text;
}

// The forward device order is linear_1_gemm (zero-init, alpha = the path
// weight) -> seam_finalize. This body turns the raw linear_1 product into
// `s * (W_1 m + b_1)` and starts every pre_gate level linear_1 never writes
// from exact zero. Layer 0 then adds its reduced `h0_residual` slab in the
// old `linear_res_gemm` accumulate position; layer 1 keeps the residual GEMM.
std::string mh1_node_program_seam_finalize_forward_block_body(
    const Mh1NodeProgram& contract, const bool layer_zero,
    const bool factored = false)
{
    std::string text = "    const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        + "    const Scalar scale = Scalar(1)\n"
          "        / (Scalar(1) + density_scale * density);\n";
    for (const Mh1LmajorLevel& level : contract.linear_1.output_levels) {
        bool written = false;
        for (const Mh1NodeLinearPath& path : contract.linear_1.paths)
            if (contract.linear_1
                    .input_blocks[static_cast<std::size_t>(path.input_block)]
                    .l
                == level.l)
                written = true;
        const int extent = level.rows_per_node * level.row_width;
        const std::string element = "pre_gate[static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * " + std::to_string(extent)
            + " + index]";
        text += mh1_node_program_block_loop_header(
            "    ", "index", std::to_string(extent));
        text += "        " + element
            + (written ? " = scale * " + element + ";\n" : " = Scalar(0);\n");
        text += "    }\n";
    }
    text += "    __syncthreads();\n";
    if (!factored && contract.linear_1.bias_count != 0) {
        for (std::size_t block_index = 0;
             block_index < contract.linear_1.output_blocks.size();
             ++block_index) {
            const Mh1NodeLinearBlock& block =
                contract.linear_1.output_blocks[block_index];
            if (!mh1_node_program_written(
                    contract.linear_1, static_cast<int>(block_index))
                || !mh1_node_program_block_has_bias(contract.linear_1, block))
                continue;
            const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
                contract.linear_1.output_blocks,
                contract.linear_1.output_levels,
                static_cast<int>(block_index), "a linear_1 output block");
            const std::string multiplicity =
                std::to_string(block.multiplicity);
            const std::string components = std::to_string(block.components);
            const std::string base = mh1_node_program_lmajor_base_m(
                slot, "pre_gate", "node", "nodes", "component");
            const std::string parameter_index =
                "std::int32_t("
                + std::to_string(mh1_node_program_packed_base(
                      contract.linear_1.output_blocks,
                      static_cast<int>(block_index)))
                + " + channel * " + components + " + component)";
            text += "    for (std::int32_t component = 0; component < "
                + std::to_string(slot.rows_per_node) + "; ++component)\n";
            text += mh1_node_program_block_loop_header(
                "        ", "channel", multiplicity);
            text += "            (" + base + ")[channel] += scale * "
                "linear_parameters["
                + std::to_string(contract.linear_1.pack_offset
                    + contract.linear_1.bias_offset)
                + " + " + parameter_index + "];\n";
            text += "        }\n";
        }
        text += "    __syncthreads();\n";
    }
    if (layer_zero) {
        // The reduced residual slab already carries linear_res' bias.
        text += mh1_node_program_h0_residual_add_body(
            contract, "    ", true);
        text += "    __syncthreads();\n";
        return text;
    }
    for (std::size_t block_index = 0;
         block_index < contract.linear_res.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block =
            contract.linear_res.output_blocks[block_index];
        if (!mh1_node_program_written(
                contract.linear_res, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(contract.linear_res, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            contract.linear_res.output_blocks,
            contract.linear_res.output_levels,
            static_cast<int>(block_index), "a linear_res output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "pre_gate", "node", "nodes", "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  contract.linear_res.output_blocks,
                  static_cast<int>(block_index)))
            + " + channel * " + components + " + component)";
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", multiplicity);
        text += "            (" + base + ")[channel] += linear_parameters["
            + std::to_string(contract.linear_res.pack_offset
                + contract.linear_res.bias_offset)
            + " + " + parameter_index + "];\n";
        text += "        }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Gate forward: the scalar blocks and the pairings are block-parallel over
// the gated channel; each channel's component loop stays serial, so the
// per-channel term order is unchanged. Distinct channels own distinct
// elements, so no intra-body barrier is needed.
std::string mh1_node_program_gate_forward_block_body(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels)
{
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            input_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            output_levels, scalar_offset, "a gate scalar block");
        const std::string in = mh1_node_program_lmajor_base(
            slot_in, "input", "node", "nodes");
        const std::string out = mh1_node_program_lmajor_base(
            slot_out, "output", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_block_loop_header(
            "    ", "channel", std::to_string(block.multiplicity));
        text += "        const Scalar value = " + in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        " + out + "[channel] = " + constant
            + " * value * sigmoid;\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            output_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_base = mh1_node_program_lmajor_base(
            gate_slot, "input", "node", "nodes");
        const std::string gated_base = mh1_node_program_lmajor_base_m(
            gated_slot, "input", "node", "nodes", "component");
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, "output", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_block_loop_header(
            "    ", "channel", std::to_string(pairing.multiplicity));
        text += "        const Scalar gate_input = " + gate_base
            + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration(
            "gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component)\n";
        text += "            " + output_base + "[channel] = " + gated_base
            + "[channel] * gate_value;\n";
        text += "    }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Gate reverse: block-parallel over the channel; the per-channel component
// dot stays serial (per-channel term order). The reverse is in place — each
// channel reads and writes only its own elements — so the channel loop needs
// no intra-body barrier.
std::string mh1_node_program_gate_reverse_block_body(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& input_node = "node",
    const std::string& input_nodes = "nodes")
{
    std::string text;
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            input_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            output_levels, scalar_offset, "a gate scalar block");
        const std::string in = mh1_node_program_lmajor_base(
            slot_in, "input", input_node, input_nodes);
        const std::string adj = mh1_node_program_lmajor_base(
            slot_out, "output_adjoint", "node", "nodes");
        const std::string out = mh1_node_program_lmajor_base(
            slot_in, "input_adjoint", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_block_loop_header(
            "    ", "channel", std::to_string(block.multiplicity));
        text += "        const Scalar value = " + in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        " + out + "[channel] = " + adj + "[channel] * "
            + constant + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid));\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            input_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            output_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_base = mh1_node_program_lmajor_base(
            gate_slot, "input", input_node, input_nodes);
        const std::string gate_adj = mh1_node_program_lmajor_base(
            gate_slot, "input_adjoint", "node", "nodes");
        const std::string gated_base = mh1_node_program_lmajor_base_m(
            gated_slot, "input", input_node, input_nodes, "component");
        const std::string gated_adj = mh1_node_program_lmajor_base_m(
            gated_slot, "input_adjoint", "node", "nodes", "component");
        const std::string output_adj = mh1_node_program_lmajor_base_m(
            output_slot, "output_adjoint", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_block_loop_header(
            "    ", "channel", std::to_string(pairing.multiplicity));
        text += "        const Scalar gate_input = " + gate_base
            + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration(
            "gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant
            + " * sigmoid;\n";
        text += "        Scalar gate_adjoint = Scalar(0);\n";
        text += "        for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        text += "            const Scalar adjoint = " + output_adj
            + "[channel];\n";
        text += "            const Scalar gated_value = " + gated_base
            + "[channel];\n";
        text += "            " + gated_adj + "[channel] = adjoint * gate_value;\n";
        text += "            gate_adjoint += adjoint * gated_value;\n";
        text += "        }\n";
        text += "        " + gate_adj + "[channel] = gate_adjoint * "
            + constant + " * sigmoid * (Scalar(1) - sigmoid);\n";
        text += "    }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

// Register-resident pre-gate values (R1, layer 0). The gate and the reverse
// gate rebuild one pre-gate element in a register instead of reading a stored
// scaled row, following the seam sequence (scale, then `scale * bias`, then the
// reduced slab) on the same operands in the same order.
//
// That ordering is deliberate but it is not a source-level bitwise guarantee:
// the default NVRTC options allow fused multiply-add contraction and a refined
// reciprocal, so a build may round these products and adds differently from the
// seam it replaces. What is measured on the qualified route is the rendered
// SASS (FMUL + FADD, no contraction) and byte-identical phased seam outputs at
// density scales 0, 0.75 and 1.0; recheck both when the toolchain or the
// expression changes.
//
// Measured layout (SYMMETRIX_MH1_DUMP_LAYOUT): the gate's input levels are
// linear_res' output levels, one block per level, prefixes 0/2048/3584/6144 and
// row widths 2048/512/512/512. Level 0 is a single 2048-wide row whose second
// to fourth 512-wide channel groups hold the level-1..3 gate scalars, which is
// why a pairing's slot carries `within` 512/1024/1536 while its block's base is
// 0: `slot.within` is a channel offset inside that one block, not a competing
// block base. The bias parameter is therefore indexed by the block's packed
// base plus the global channel times the block's component count.
struct Mh1PregateBlock {
    const Mh1NodeLinearBlock* block = nullptr;
    int packed_base = 0;
    bool written = false;
};

Mh1PregateBlock mh1_node_program_pregate_block(
    const Mh1NodeLinear& linear, int prefix, const char* role)
{
    for (std::size_t index = 0; index < linear.output_levels.size(); ++index) {
        const Mh1LmajorLevel& level = linear.output_levels[index];
        if (level.prefix_elems != prefix)
            continue;
        if (level.blocks.size() != 1)
            reject(
                std::string("MH1 node_program register-resident gate needs "
                    "exactly one ") + role + " output block per level");
        const int block_index = level.blocks.front();
        Mh1PregateBlock found;
        found.block =
            &linear.output_blocks[static_cast<std::size_t>(block_index)];
        found.packed_base =
            mh1_node_program_packed_base(linear.output_blocks, block_index);
        found.written = mh1_node_program_written(linear, block_index);
        return found;
    }
    reject(std::string("MH1 node_program register-resident gate slot has no ")
        + role + " level");
}

// Whether a linear's whole-node GEMM writes a level's row: one descriptor per
// input level that has a path, against the output level of the same l. A level
// without one keeps the seam's value, so the rebuild adds no product there.
bool mh1_node_program_level_accumulated(const Mh1NodeLinear& linear, int l)
{
    return mh1_node_program_level_path(linear, l) != nullptr
        && mh1_node_program_level(linear.output_levels, l) != nullptr;
}

// A whole-level slot: the retained-seam dot walks a level by its serialized
// index rather than by a gate slot's channel group, so it carries no `within`
// offset and takes the component from the caller's index.
Mh1LmajorSlot mh1_node_program_pregate_level_slot(const Mh1LmajorLevel& level)
{
    Mh1LmajorSlot slot;
    slot.l = level.l;
    slot.rows_per_node = level.rows_per_node;
    slot.row_width = level.row_width;
    slot.prefix = level.prefix_elems;
    slot.m = 0;
    slot.within = 0;
    return slot;
}

// Statements leaving `target` holding one pre-gate element's value. The
// residual slab is linear_res' l = 0 row — `mh1_node_program_h0_residual_add_body`
// adds it there and nowhere else — so only a level-0 slot carries it, at that
// level's serialized position. Layer 1 carries `linear_res`' bias with no
// scale and then the residual GEMM's own row, which is where the accumulate
// used to add it, and `retain` names the tensor the rebuilt value is written
// back to: layer 1 keeps storing the scaled row its reverse reads.
std::string mh1_node_program_pregate_register_value(
    const Mh1NodeProgram& contract, const Mh1LmajorSlot& slot,
    const std::string& component, const std::string& channel,
    const std::string& tensor, const std::string& target,
    const std::string& indent, Mh1PregateResidual residual,
    const std::string& retain, const std::string& node_expression,
    const std::string& nodes_expression)
{
    if (contract.linear_res.output_levels.empty())
        reject("MH1 node_program register-resident gate has no residual level");
    const Mh1PregateBlock owner =
        mh1_node_program_pregate_block(contract.linear_1, slot.prefix, "linear_1");
    const std::string global = slot.within == 0
        ? channel
        : "(" + channel + " + " + std::to_string(slot.within) + ")";
    // Layer 1's rebuild reproduces the two-launch rounding: the scaled product
    // is rounded to `Scalar` before the residual terms join it, exactly as the
    // seam's store to `pre_gate` did. `mh1_node_program_round_mul` is the
    // barrier that keeps float32 device code from contracting the pair into one
    // FMA (float64 compiles with --fmad=false; the host arm with contraction
    // off, so only that arm needs it).
    const bool rounded_mul = residual == Mh1PregateResidual::LayerOneRow;
    const auto scaled = [rounded_mul](const std::string& value) {
        return rounded_mul
            ? "mh1_node_program_round_mul(scale, " + value + ")"
            : "scale * " + value;
    };
    std::string text = indent + "Scalar " + target + " = "
        + (owner.written
               ? scaled(mh1_node_program_lmajor_base_m(
                            slot, tensor, node_expression, nodes_expression,
                            component)
                        + "[" + channel + "]") + ";\n"
               : "Scalar(0);\n");
    if (owner.written
        && mh1_node_program_block_has_bias(contract.linear_1, *owner.block))
        text += indent + target + " += "
            + scaled("linear_parameters["
                  + std::to_string(contract.linear_1.pack_offset
                      + contract.linear_1.bias_offset)
                  + " + " + std::to_string(owner.packed_base) + " + " + global
                  + " * " + std::to_string(owner.block->components) + " + "
                  + component + "]")
            + ";\n";
    if (residual == Mh1PregateResidual::LevelZeroSlab) {
        if (slot.prefix
            == contract.linear_res.output_levels.front().prefix_elems) {
            const std::string flat = "(" + component + ") * "
                + std::to_string(slot.row_width) + " + " + global;
            text += indent + "if (" + flat + " < args->h0_residual_width)\n"
                + indent + "    " + target + " += h0_residual_row[" + flat + "];\n";
        }
        return text;
    }
    const Mh1PregateBlock owner_res = mh1_node_program_pregate_block(
        contract.linear_res, slot.prefix, "linear_res");
    if (owner_res.written
        && mh1_node_program_block_has_bias(
            contract.linear_res, *owner_res.block))
        text += indent + target + " += linear_parameters["
            + std::to_string(contract.linear_res.pack_offset
                + contract.linear_res.bias_offset)
            + " + " + std::to_string(owner_res.packed_base) + " + " + global
            + " * " + std::to_string(owner_res.block->components) + " + "
            + component + "];\n";
    if (mh1_node_program_level_accumulated(contract.linear_res, slot.l))
        text += indent + target + " += "
            + mh1_node_program_lmajor_base_m(
                  slot, "residual_output", "node", "nodes", component)
            + "[" + channel + "];\n";
    if (!retain.empty())
        text += indent
            + mh1_node_program_lmajor_base_m(
                  slot, retain, node_expression, nodes_expression, component)
            + "[" + channel + "] = " + target + ";\n";
    return text;
}

std::string mh1_node_program_gate_forward_register_block_body(
    const Mh1NodeProgram& contract, bool serial = false,
    const std::string& density = "density", bool layer_zero = true,
    const std::string& pre_gate_node = "node",
    const std::string& pre_gate_nodes = "nodes",
    const std::string& residual_source =
        "static_cast<Scalar*>(args->residual_output)")
{
    // Layer 1's gate reads the residual GEMM's own row; it binds that row
    // itself so the helper stands alone in every artifact that calls it. The
    // tiled reverse replays the row from its own tile scratch, so the source
    // expression is a parameter (its default is the forward packet's field).
    std::string text = layer_zero
        ? std::string()
        : std::string("    Scalar* const residual_output =\n"
              "        ") + residual_source + ";\n";
    text += "    const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        + "    const Scalar scale = Scalar(1)\n"
          "        / (Scalar(1) + density_scale * " + density + ");\n";
    if (layer_zero)
        text += "    const int32_t* const h0_species = args->node_species;\n"
            "    const Scalar* const h0_residual_table =\n"
            "        static_cast<const Scalar*>(args->h0_residual);\n"
            "    const Scalar* const h0_residual_row = h0_residual_table\n"
            "        + static_cast<std::int64_t>(h0_species[node])\n"
            "            * args->h0_residual_width;\n";
    const Mh1PregateResidual residual = layer_zero
        ? Mh1PregateResidual::LevelZeroSlab : Mh1PregateResidual::LayerOneRow;
    const std::string retain = layer_zero ? std::string() : "pre_gate";
    if (!layer_zero) {
        // Layer 1 stores the rebuilt scaled row back into `pre_gate` and reads
        // the residual GEMM's row at the same addresses, so both residuals must
        // share `linear_1`'s l-major geometry; every cell is read once and
        // stored once by the thread that owns it.
        const std::vector<Mh1LmajorLevel>& raw = contract.linear_1.output_levels;
        const std::vector<Mh1LmajorLevel>& res = contract.linear_res.output_levels;
        bool aligned = raw.size() == res.size();
        for (std::size_t index = 0;
             aligned && index < raw.size(); ++index)
            aligned = raw[index].l == res[index].l
                && raw[index].prefix_elems == res[index].prefix_elems
                && raw[index].rows_per_node == res[index].rows_per_node
                && raw[index].row_width == res[index].row_width;
        if (!aligned)
            reject(
                "MH1 node_program layer-1 register gate needs linear_1 and "
                "linear_res to share one l-major slab");
    }
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : contract.gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, scalar_offset, "a gate scalar block");
        const std::string out =
            mh1_node_program_lmajor_base(slot_out, "gated", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_gate_loop_header(
            serial, "    ", "channel", std::to_string(block.multiplicity));
        text += mh1_node_program_pregate_register_value(
            contract, slot_in, std::to_string(slot_in.m), "channel",
            "pre_gate", "value", "        ", residual, retain, pre_gate_node,
            pre_gate_nodes);
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "        " + out + "[channel] = " + constant
            + " * value * sigmoid;\n";
        text += "    }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : contract.gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, pairing.output_offset, "a gate pairing");
        const std::string output_base = mh1_node_program_lmajor_base_m(
            output_slot, "gated", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_gate_loop_header(
            serial, "    ", "channel", std::to_string(pairing.multiplicity));
        text += mh1_node_program_pregate_register_value(
            contract, gate_slot, std::to_string(gate_slot.m), "channel",
            "pre_gate", "gate_input", "        ", residual, retain,
            pre_gate_node, pre_gate_nodes);
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += "        const Scalar gate_value = " + constant + " * sigmoid;\n";
        text += "        for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        const std::string component_expression =
            "static_cast<std::int32_t>(" + std::to_string(gated_slot.m)
            + " + component)";
        text += mh1_node_program_pregate_register_value(
            contract, gated_slot, component_expression, "channel",
            "pre_gate", "gated_value", "            ", residual, retain,
            pre_gate_node, pre_gate_nodes);
        text += "            " + output_base + "[channel] = gated_value * gate_value;\n";
        text += "        }\n";
        text += "    }\n";
    }
    if (!serial)
        text += "    __syncthreads();\n";
    return text;
}

std::string mh1_node_program_round_mul_definitions()
{
    // Layer 1's rebuild needs the scale multiply to round on its own; layer 0
    // adds only its reduced slab and keeps its pinned render untouched.
    return
        "// Rounding barrier for the layer-1 rebuild: the two-launch route\n"
        "// stored `scale * raw` to pre_gate between the two roundings, so the\n"
        "// pair is a multiply and an add, never one FMA. The FP32 device route\n"
        "// compiles with fast-math (contraction on) and needs the intrinsic; the\n"
        "// FP64 route drops fast-math and adds --fmad=false, and the host arm\n"
        "// compiles with contraction off, so both keep the plain product.\n"
        "// The HIP device builds (hipRTC and hipcc) take the same device\n"
        "// qualification and the same round-to-nearest multiply.\n"
        "#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || "
        "defined(__HIPCC__) || defined(__HIPCC_RTC__)\n"
        "__host__ __device__\n"
        "#endif\n"
        "static inline float mh1_node_program_round_mul(\n"
        "    float left, float right)\n"
        "{\n"
        "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
        "    return __fmul_rn(left, right);\n"
        "#else\n"
        "    return left * right;\n"
        "#endif\n"
        "}\n"
        "#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || "
        "defined(__HIPCC__) || defined(__HIPCC_RTC__)\n"
        "__host__ __device__\n"
        "#endif\n"
        "static inline double mh1_node_program_round_mul(\n"
        "    double left, double right)\n"
        "{\n"
        "    return left * right;\n"
        "}\n\n";
}

std::string mh1_node_program_gate_forward_register_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool serial, bool layer_zero, bool tiled)
{
    if (tiled) {
        // The `_tile` twin reads the seam row pair from the launch packet and
        // writes the resident full-N rows or the tile scratch accordingly.
        // Emitted after the untiled helper, so layer 1's rounding barrier is
        // already defined in this translation unit.
        return qualifier
            + "void mh1_node_program_gate_forward_register_tile(\n"
            "    const SymmetrixMh1NodeProgramForwardArgsV1* args,\n"
            "    Scalar* pre_gate,\n"
            "    Scalar* gated,\n"
            "    std::int32_t node,\n"
            "    std::int32_t nodes,\n"
            "    Scalar density,\n"
            "    const Scalar* linear_parameters)\n"
            "{\n"
            "    const std::int64_t pre_gate_first =\n"
            "        (args->tile_resident & 1u) != 0 ? args->tile_first : 0;\n"
            "    const std::int64_t pre_gate_stride =\n"
            "        (args->tile_resident & 1u) != 0\n"
            "        ? (args->tile_node_stride != 0\n"
            "            ? args->tile_node_stride\n"
            "            : static_cast<std::int64_t>(nodes))\n"
            "        : static_cast<std::int64_t>(nodes);\n"
            + mh1_node_program_gate_forward_register_block_body(
                  contract, serial, "density", layer_zero,
                  "node + pre_gate_first", "pre_gate_stride")
            + "}\n\n";
    }
    const std::string barrier = layer_zero
        ? std::string() : mh1_node_program_round_mul_definitions();
    return barrier + qualifier + "void mh1_node_program_gate_forward_register(\n"
        "    const SymmetrixMh1NodeProgramForwardArgsV1* args,\n"
        "    Scalar* pre_gate,\n"
        "    Scalar* gated,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar density,\n"
        "    const Scalar* linear_parameters)\n"
        "{\n"
        + mh1_node_program_gate_forward_register_block_body(
              contract, serial, "density", layer_zero)
        + "}\n\n";
}

std::string mh1_node_program_gate_reverse_register_block_body(
    const Mh1NodeProgram& contract, bool serial = false,
    const std::string& density = "density",
    const std::string& pre_gate_node = "node",
    const std::string& pre_gate_nodes = "nodes")
{
    std::string text = "        const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        + "        const Scalar scale = Scalar(1)\n"
          "            / (Scalar(1) + density_scale * " + density + ");\n"
          "        const int32_t* const h0_species = args->node_species;\n"
          "        const Scalar* const h0_residual_table =\n"
          "            static_cast<const Scalar*>(args->h0_residual);\n"
          "        const Scalar* const h0_residual_row = h0_residual_table\n"
          "            + static_cast<std::int64_t>(h0_species[node])\n"
          "                * args->h0_residual_width;\n";
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : contract.gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, scalar_offset, "a gate scalar block");
        const std::string adj =
            mh1_node_program_lmajor_base(slot_out, "gated_adjoint", "node", "nodes");
        const std::string out =
            mh1_node_program_lmajor_base(slot_in, "pre_gate_adjoint", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_gate_loop_header(
            serial, "        ", "channel", std::to_string(block.multiplicity));
        text += mh1_node_program_pregate_register_value(
            contract, slot_in, std::to_string(slot_in.m), "channel",
            "pre_gate", "value", "            ",
            Mh1PregateResidual::LevelZeroSlab, "", pre_gate_node,
            pre_gate_nodes);
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += "            " + out + "[channel] = " + adj + "[channel] * "
            + constant + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid));\n";
        text += "        }\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : contract.gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_adj = mh1_node_program_lmajor_base(
            gate_slot, "pre_gate_adjoint", "node", "nodes");
        const std::string gated_adj = mh1_node_program_lmajor_base_m(
            gated_slot, "pre_gate_adjoint", "node", "nodes", "component");
        const std::string output_adj = mh1_node_program_lmajor_base_m(
            output_slot, "gated_adjoint", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_gate_loop_header(
            serial, "        ", "channel", std::to_string(pairing.multiplicity));
        text += mh1_node_program_pregate_register_value(
            contract, gate_slot, std::to_string(gate_slot.m), "channel",
            "pre_gate", "gate_input", "            ",
            Mh1PregateResidual::LevelZeroSlab, "", pre_gate_node,
            pre_gate_nodes);
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += "            const Scalar gate_value = " + constant + " * sigmoid;\n";
        text += "            Scalar gate_adjoint = Scalar(0);\n";
        text += "            for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        text += "                const Scalar adjoint = " + output_adj + "[channel];\n";
        const std::string component_expression =
            "static_cast<std::int32_t>(" + std::to_string(gated_slot.m)
            + " + component)";
        text += mh1_node_program_pregate_register_value(
            contract, gated_slot, component_expression, "channel",
            "pre_gate", "gated_value", "                ",
            Mh1PregateResidual::LevelZeroSlab, "", pre_gate_node,
            pre_gate_nodes);
        text += "                " + gated_adj + "[channel] = adjoint * gate_value;\n";
        text += "                gate_adjoint += adjoint * gated_value;\n";
        text += "            }\n";
        text += "            " + gate_adj + "[channel] = gate_adjoint * "
            + constant + " * sigmoid * (Scalar(1) - sigmoid);\n";
        text += "        }\n";
    }
    if (!serial)
        text += "        __syncthreads();\n";
    return text;
}

std::string mh1_node_program_gate_reverse_register_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool serial = false)
{
    return qualifier + "void mh1_node_program_gate_reverse_register(\n"
        "    const SymmetrixMh1NodeProgramReverseArgsV1* args,\n"
        "    const Scalar* pre_gate,\n"
        "    const Scalar* gated_adjoint,\n"
        "    Scalar* pre_gate_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar density,\n"
        "    const Scalar* linear_parameters)\n"
        "{\n"
        + mh1_node_program_gate_reverse_register_block_body(contract, serial)
        + "}\n\n";
}

// Task 4: the tiled reverse's conditional seam replay. It mirrors the
// whole-module reference: `pre_gate` is rebuilt only when the node-state
// policy did not retain it, and `interaction_output` (linear_2 of the gated
// row) only when that field was not retained either. The replay writes the
// raw and scaled pre-gate rows into the tile scratch (row 0, the tile's row
// count as prefix stride) while the resident inputs are read at the tile's
// rows.
std::string mh1_node_program_gate_recompute_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool layer_zero, bool serial = true)
{
    return qualifier + "void mh1_node_program_gate_recompute(\n"
        "    const SymmetrixMh1NodeProgramReverseArgsV1* args,\n"
        "    Scalar* residual_row,\n"
        "    Scalar* pre_gate,\n"
        "    Scalar* gated,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar density,\n"
        "    const Scalar* linear_parameters)\n"
        "{\n"
        + mh1_node_program_gate_forward_register_block_body(
              contract, serial, "density", layer_zero, "node", "nodes",
              "residual_row")
        + "}\n\n";
}

// The layer-0 register gate's tiled twin: the raw/scaled pre-gate row pair is
// derived from the packet's residency bit, exactly as the forward tile body
// does, so a resident seam is read in place and a replayed one row-local.
std::string mh1_node_program_gate_reverse_register_tile_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier,
    bool serial = true)
{
    return qualifier + "void mh1_node_program_gate_reverse_register_tile(\n"
        "    const SymmetrixMh1NodeProgramReverseArgsV1* args,\n"
        "    const Scalar* pre_gate,\n"
        "    const Scalar* gated_adjoint,\n"
        "    Scalar* pre_gate_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar density,\n"
        "    const Scalar* linear_parameters)\n"
        "{\n"
        "    const std::int64_t pre_gate_first =\n"
        "        (args->tile_resident & 1u) != 0u ? args->tile_first : 0;\n"
        "    const std::int64_t pre_gate_stride =\n"
        "        (args->tile_resident & 1u) != 0u\n"
        "        ? args->tile_node_stride : static_cast<std::int64_t>(nodes);\n"
        + mh1_node_program_gate_reverse_register_block_body(
              contract, serial, "density", "node + pre_gate_first",
              "pre_gate_stride")
        + "}\n\n";
}

// Layer 1's plain gate reverse over a tile: the input pre-gate row pair is
// explicit (resident full-N or a replayed tile row), the adjoints are
// row-local.
std::string mh1_node_program_gate_reverse_tile_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_reverse_tile(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride)\n"
        "{\n"
        + mh1_node_program_gate_reverse_body_lmajor(
              contract.gate, contract.linear_res.output_levels,
              contract.linear_2.input_levels, "input", "output_adjoint",
              "input_adjoint", "node + input_first", "input_stride")
        + "}\n\n";
}

// The row-addressed reverse twins the tiled entry selects: the conditional
// forward replay helpers plus the `_tile` product/gate/density phases. Only
// the host reverse artifact emits them; the untiled helpers stay byte
// identical (R4/R15).
std::string mh1_node_program_host_reverse_tile_helpers(
    const Mh1NodeProgram& contract, bool layer_zero,
    const std::string& qualifier)
{
    std::string text;
    // Layer 1's replayed register gate keeps the forward's two-rounding
    // recipe, so the emitted artifact needs the same multiply barrier.
    if (!layer_zero)
        text += mh1_node_program_round_mul_definitions();
    // Task 5: the tiled fold reuses the layer-1 `linear_up` reverse over the
    // tile's rows (the fold is that transpose on the r reverse's source
    // adjoint). The `_tile` twin addresses both row pairs; the untiled helper
    // stays byte-identical.
    if (!layer_zero)
        text += mh1_node_program_host_linear_reverse_rows_helper(
            contract.linear_up, "linear_up", qualifier, true);
    text += mh1_node_program_host_linear_forward_rows_helper(
        contract.linear_1, "linear_1", qualifier, false, true);
    if (!layer_zero)
        text += mh1_node_program_host_linear_forward_rows_helper(
            contract.linear_res, "linear_res", qualifier, false, true);
    text += mh1_node_program_gate_recompute_helper(
        contract, qualifier, layer_zero);
    text += mh1_node_program_host_linear_forward_rows_helper(
        contract.linear_2, "linear_2", qualifier, true, true);
    text += mh1_node_program_host_product_reverse_rows_helper(
        contract.product, contract.product_tree, qualifier, true);
    if (layer_zero) {
        text += mh1_node_program_gate_reverse_register_tile_helper(
            contract, qualifier);
    } else {
        text += mh1_node_program_gate_reverse_tile_helper(
            contract, qualifier);
    }
    text += mh1_node_program_host_density_adjoint_helper(
        contract.linear_1, qualifier, true);
    return text;
}

// Task 4: the tiled reverse body. Every adjoint is produced in the tile
// scratch at row 0 with `nodes` as the prefix stride; each phase then gathers
// the boundary rows the still-untiled fold and r reverse consume
// (`previous_layer_adjoint`, `message_adjoint`, `density_adjoint`) into the
// full-N resident arrays at the tile's rows.
std::string mh1_node_program_host_node_reverse_body_tile(
    const Mh1NodeProgram& contract, bool layer_zero)
{
    std::string text;
    text += "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n";
    text += "    const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n";
    text += "    const Scalar* const output_adjoint =\n"
            "        static_cast<const Scalar*>(args->layer_output_adjoint);\n";
    text += "    const Scalar* const messages =\n"
            "        static_cast<const Scalar*>(args->messages);\n";
    text += "    const Scalar* const density =\n"
            "        static_cast<const Scalar*>(args->node_density);\n";
    text += "    const Scalar* const up =\n"
            "        static_cast<const Scalar*>(args->up);\n";
    text += "    const std::int32_t* const species_rows =\n"
            "        static_cast<const std::int32_t*>(args->node_species);\n";
    text += "    const Scalar* const product_weights =\n"
            "        static_cast<const Scalar*>(args->product_weights);\n";
    text += "    const std::int64_t tile_first = args->tile_first;\n"
            "    const std::int64_t resident_stride = args->tile_node_stride;\n";
    text += "    Scalar* const gated = static_cast<Scalar*>(args->gated);\n";
    text += "    Scalar* const interaction_adjoint =\n"
            "        static_cast<Scalar*>(args->interaction_adjoint);\n";
    text += "    Scalar* const gated_adjoint =\n"
            "        static_cast<Scalar*>(args->gated_adjoint);\n";
    text += "    Scalar* const pre_gate_adjoint =\n"
            "        static_cast<Scalar*>(args->pre_gate_adjoint);\n";
    text += "    Scalar* const density_adjoint =\n"
            "        static_cast<Scalar*>(args->density_adjoint);\n";
    text += "    Scalar* const message_adjoint =\n"
            "        static_cast<Scalar*>(args->message_adjoint);\n";
    text += "    Scalar* const up_adjoint =\n"
            "        static_cast<Scalar*>(args->up_adjoint);\n";
    if (!layer_zero)
        text += "    Scalar* const previous =\n"
                "        static_cast<Scalar*>(args->previous_layer_adjoint);\n"
                "    Scalar* const up_input_adjoint =\n"
                "        static_cast<Scalar*>(args->up_input_adjoint);\n";
    text += "    Scalar* const full_previous =\n"
            "        static_cast<Scalar*>(args->full_previous_layer_adjoint);\n";
    text += "    Scalar* const full_message =\n"
            "        static_cast<Scalar*>(args->full_message_adjoint);\n";
    text += "    Scalar* const full_density =\n"
            "        static_cast<Scalar*>(args->full_density_adjoint);\n";
    // The untiled reverse runs on freshly allocated (zero-filled) arenas, and
    // its phases do not write every element of every adjoint. The tile
    // scratch is reused across the grid, so each launch restarts from the
    // same zero state the untiled first run sees.
    const auto zero_tile = [&text](const char* pointer, const int width) {
        text += "    for (std::int64_t index = 0;\n"
                "         index < static_cast<std::int64_t>(nodes) * "
            + std::to_string(width) + "; ++index)\n        "
            + pointer + "[index] = Scalar(0);\n";
    };
    zero_tile("interaction_adjoint", contract.linear_2.output_dimension);
    zero_tile("gated_adjoint", contract.linear_2.input_dimension);
    zero_tile("pre_gate_adjoint", contract.linear_res.output_dimension);
    zero_tile("message_adjoint", contract.linear_1.input_dimension);
    zero_tile("density_adjoint", 1);
    if (!layer_zero) {
        zero_tile("up_adjoint", contract.linear_res.input_dimension);
        zero_tile("up_input_adjoint", contract.linear_up.input_dimension);
        zero_tile("previous", contract.skip.input_dimension);
    }
    // Conditional replay: pre_gate, then interaction_output.
    text += "    if ((args->tile_resident & 1u) == 0u) {\n"
            "        Scalar* const pre_gate =\n"
            "            static_cast<Scalar*>(args->tile_pre_gate);\n";
    if (!layer_zero)
        text += "        Scalar* const residual_row =\n"
                "            static_cast<Scalar*>(args->tile_residual_output);\n";
    text += "        for (std::int32_t node = 0; node < nodes; ++node) {\n"
        + mh1_node_program_lmajor_zero_loop(contract.linear_res.output_levels,
              "pre_gate", "node", "nodes", "index", "            ")
        + "        }\n";
    text += "        mh1_node_program_linear_1_forward_rows_tile(\n"
            "            messages, nodes, linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ",\n            pre_gate, tile_first, resident_stride, 0, nodes);\n";
    if (!layer_zero)
        text += "        mh1_node_program_linear_res_forward_rows_tile(\n"
                "            up, nodes, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n            residual_row, tile_first, resident_stride, 0, nodes);\n";
    text += "        for (std::int32_t node = 0; node < nodes; ++node)\n"
            "            mh1_node_program_gate_recompute(\n"
            "                args, "
        + (layer_zero ? std::string("nullptr") : std::string("residual_row"))
        + ",\n                pre_gate, gated, node, nodes, density[node],\n"
            "                linear_parameters);\n"
            "    }\n";
    text += "    if ((args->tile_resident & 2u) == 0u) {\n"
            "        Scalar* const interaction_tile =\n"
            "            static_cast<Scalar*>(args->tile_interaction_output);\n"
            "        mh1_node_program_linear_2_forward_rows_tile(\n"
            "            gated, nodes, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n            interaction_tile, 0, nodes, 0, nodes);\n"
            "    }\n";
    text += "    const Scalar* const interaction =\n"
            "        (args->tile_resident & 2u) != 0u\n"
            "        ? static_cast<const Scalar*>(args->retained_interaction_output)\n"
            "        : static_cast<const Scalar*>(args->tile_interaction_output);\n"
            "    const std::int64_t interaction_first =\n"
            "        (args->tile_resident & 2u) != 0u ? tile_first : 0;\n"
            "    const std::int64_t interaction_stride =\n"
            "        (args->tile_resident & 2u) != 0u ? resident_stride\n"
            "        : static_cast<std::int64_t>(nodes);\n"
            "    const Scalar* const pre_gate =\n"
            "        (args->tile_resident & 1u) != 0u\n"
            "        ? static_cast<const Scalar*>(args->retained_pre_gate)\n"
            "        : static_cast<const Scalar*>(args->tile_pre_gate);\n"
            "    const std::int64_t pre_gate_first =\n"
            "        (args->tile_resident & 1u) != 0u ? tile_first : 0;\n"
            "    const std::int64_t pre_gate_stride =\n"
            "        (args->tile_resident & 1u) != 0u ? resident_stride\n"
            "        : static_cast<std::int64_t>(nodes);\n";
    text += "    mh1_node_program_product_reverse_rows_tile(\n"
            "        interaction, output_adjoint, product_weights,\n"
            "        species_rows, nodes, interaction_adjoint,\n"
            "        interaction_first, interaction_stride,\n"
            "        tile_first, resident_stride);\n";
    text += "    mh1_node_program_linear_2_reverse_rows(\n"
            "        interaction_adjoint, nodes, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n        gated_adjoint);\n";
    if (layer_zero) {
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_reverse_register_tile(\n"
                "            args, pre_gate, gated_adjoint, pre_gate_adjoint,\n"
                "            node, nodes, density[node], linear_parameters);\n";
    } else {
        text += "    for (std::int32_t node = 0; node < nodes; ++node)\n"
                "        mh1_node_program_gate_reverse_tile(\n"
                "            pre_gate, gated_adjoint, node, nodes,\n"
                "            pre_gate_adjoint, pre_gate_first, pre_gate_stride);\n";
        text += "    mh1_node_program_linear_res_reverse_rows(\n"
                "        pre_gate_adjoint, nodes, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n        up_adjoint);\n";
    }
    // Both layers normalize the message contribution. Differentiate the
    // density before scaling the pre-gate adjoint for linear_1.
    text += "    if (density_scale != Scalar(0)) {\n"
            "        for (std::int32_t node = 0; node < nodes; ++node) {\n"
            "            const Scalar normalization = Scalar(1)\n"
            "                + density_scale * density[node];\n"
            "            const Scalar density_value =\n"
            "                mh1_node_program_density_adjoint_tile(\n"
            "                    pre_gate_adjoint, messages, node, nodes,\n"
            "                    linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ",\n                    tile_first, resident_stride);\n"
            "            density_adjoint[node] = -density_scale * density_value\n"
            "                / (normalization * normalization);\n"
            "        }\n"
            "    } else {\n"
            "        for (std::int32_t node = 0; node < nodes; ++node)\n"
            "            density_adjoint[node] = Scalar(0);\n"
            "    }\n";
    text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            "        const Scalar normalization = Scalar(1)\n"
            "            + density_scale * density[node];\n";
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += "        for (std::int32_t index = 0; index < "
            + std::to_string(extent) + "; ++index) {\n"
            "            const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n"
            "            pre_gate_adjoint[offset] /= normalization;\n"
            "        }\n";
    }
    text += "    }\n";
    text += "    mh1_node_program_linear_1_reverse_rows(\n"
            "        pre_gate_adjoint, nodes, linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ",\n        message_adjoint);\n";
    if (!layer_zero) {
        text += "    mh1_node_program_linear_up_reverse_rows(\n"
                "        up_adjoint, nodes, linear_parameters + "
            + std::to_string(contract.linear_up.pack_offset)
            + ",\n        up_input_adjoint);\n";
        text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
            + mh1_node_program_lmajor_copy_loop(
                  contract.skip.input_levels, "previous", "up_input_adjoint",
                  "node", "nodes", "index", "        ")
            + "    }\n";
    }
    // Gather the tile's boundary adjoints into the full-N resident arrays.
    text += "    for (std::int32_t node = 0; node < nodes; ++node) {\n"
        + mh1_node_program_lmajor_gather_loop(
              contract.linear_1.input_levels, "full_message",
              "message_adjoint", "node", "nodes", "node + tile_first",
              "resident_stride", "index", "        ")
        + "        full_density[node + tile_first] = density_adjoint[node];\n";
    if (!layer_zero)
        text += mh1_node_program_lmajor_gather_loop(
            contract.skip.input_levels, "full_previous", "previous", "node",
            "nodes", "node + tile_first", "resident_stride", "index",
            "        ");
    text += "    }\n";
    return text;
}

// Task 5: the tiled fold body. One tile runs the layer-1 `linear_up`
// transpose of the r reverse's source adjoint into the correction rows, then
// joins the layer's seed -- `(readout_seed + previous) + correction` -- per
// tile on the fixed grid. The fold's buffers stay resident full-N (the
// design's keep set), so both row pairs are `[tile_first, tile_first + rows)`
// with the workspace node count as the prefix stride. The fold shares the h1
// reverse artifact's `linear_up` contract, so its pack offset and l-major
// levels are the h stage's own. Host-only, like its `_tile` helpers.
std::string mh1_node_program_host_fold_tile_body(
    const Mh1NodeProgram& contract)
{
    std::string text;
    text += "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n";
    text += "    const std::int64_t tile_first = args->tile_first;\n"
            "    const std::int64_t resident_stride = args->tile_node_stride;\n";
    text += "    const Scalar* const linear_parameters =\n"
            "        static_cast<const Scalar*>(args->linear_parameters);\n";
    text += "    const Scalar* const source_adjoint =\n"
            "        static_cast<const Scalar*>(args->up_adjoint);\n"
            "    Scalar* const correction =\n"
            "        static_cast<Scalar*>(args->up_input_adjoint);\n";
    text += "    mh1_node_program_linear_up_reverse_rows_tile(\n"
            "        source_adjoint, nodes, linear_parameters + "
        + std::to_string(contract.linear_up.pack_offset)
        + ",\n        correction, tile_first, resident_stride,\n"
          "        tile_first, resident_stride);\n";
    text += "    const Scalar* const readout_seed =\n"
            "        static_cast<const Scalar*>(args->layer_output_adjoint);\n"
            "    const Scalar* const previous =\n"
            "        static_cast<const Scalar*>(args->full_previous_layer_adjoint);\n"
            "    Scalar* const seed =\n"
            "        static_cast<Scalar*>(args->previous_layer_adjoint);\n";
    for (const Mh1LmajorLevel& level : contract.linear_up.input_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += "    for (std::int64_t index = 0;\n"
                "         index < static_cast<std::int64_t>(nodes) * "
            + std::to_string(extent) + "; ++index) {\n"
                "        const std::int64_t offset = resident_stride * "
            + std::to_string(level.prefix_elems)
            + "\n            + tile_first * " + std::to_string(extent)
            + " + index;\n"
                "        seed[offset] = (readout_seed[offset] + previous[offset])\n"
                "            + correction[offset];\n"
                "    }\n";
    }
    return text;
}

// Product reverse: rebuild the forward value tree from the input, then run
// upstream `tree_adjoint` into the input adjoint. One channel per lane, the
// same block-stride mapping the forward product phase uses.
std::string mh1_node_program_product_reverse_block_body(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree)
{
    return mh1_node_program_product_tree_reverse_body(
        product, tree, Mh1ProductTreeChannel::BlockStride, "input",
        "output_adjoint", "input_adjoint", "    ");
}

std::string mh1_node_program_linear_forward_block_helper(
    const Mh1NodeLinear& linear, const std::string& name,
    const std::string& qualifier, bool add_bias = true)
{
    return qualifier + "void mh1_node_program_" + name + "_forward(\n"
        "    const Scalar* input,\n"
        "    const Scalar* parameters,\n"
        "    Scalar* output,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_linear_forward_block_body(linear, add_bias)
        + "}\n\n";
}

std::string mh1_node_program_linear_add_scaled_block_helper(
    const Mh1NodeLinear& linear, const std::string& qualifier,
    bool post_scale)
{
    return qualifier + "void mh1_node_program_linear_1_forward_add_scaled(\n"
        "    const Scalar* input,\n"
        "    const Scalar* parameters,\n"
        "    Scalar scale,\n"
        "    Scalar* output,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_linear_add_scaled_block_body(linear, post_scale)
        + "}\n\n";
}

std::string mh1_node_program_linear_reverse_block_helper(
    const Mh1NodeLinear& linear, const std::string& name,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_" + name + "_reverse(\n"
        "    const Scalar* output_adjoint,\n"
        "    const Scalar* parameters,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_linear_reverse_block_body(linear) + "}\n\n";
}

std::string mh1_node_program_gate_forward_block_helper(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_forward(\n"
        "    const Scalar* input,\n"
        "    Scalar* output,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_gate_forward_block_body(
              gate, input_levels, output_levels) + "}\n\n";
}

std::string mh1_node_program_gate_forward_h0_fused_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_forward_h0_fused(\n"
        "    const SymmetrixMh1NodeProgramForwardArgsV1* args,\n"
        "    Scalar* pre_gate,\n"
        "    Scalar* gated,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    const Scalar density,\n"
        "    const Scalar* linear_parameters)\n"
        "{\n"
        + mh1_node_program_seam_finalize_forward_block_body(
              contract, true, false)
        + "    mh1_node_program_gate_forward(pre_gate, gated, node, nodes);\n"
          "}\n\n";
}

std::string mh1_node_program_gate_reverse_block_helper(
    const Mh1NodeGate& gate,
    const std::vector<Mh1LmajorLevel>& input_levels,
    const std::vector<Mh1LmajorLevel>& output_levels,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_reverse(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_gate_reverse_block_body(
              gate, input_levels, output_levels) + "}\n\n";
}

std::string mh1_node_program_product_forward_block_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_forward(\n"
        "    const Scalar* input,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* output,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species)\n"
        "{\n"
        + mh1_node_program_product_tree_forward_body(
              product, tree, Mh1ProductTreeChannel::BlockStride,
              "input", "output", "    ")
        + "}\n\n";
}

std::string mh1_node_program_product_contract_forward_block_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_contract_forward(\n"
        "    const Scalar* input,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* contracted,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species)\n"
        "{\n"
        + mh1_node_program_product_tree_forward_body(
              product, tree, Mh1ProductTreeChannel::PerThread,
              "input", "contracted", "    ")
        + "}\n\n";
}

std::string mh1_node_program_product_reverse_contract_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_reverse_contract(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species)\n"
        "{\n"
        + mh1_node_program_product_reverse_block_body(product, tree)
        + "}\n\n";
}

// The device artifact's helper set: the same names the node bodies call, with
// the block-parallel bodies (the normalization seam's forward composition is
// unchanged — its two helpers carry their own barriers).
std::string mh1_node_program_block_helpers(
    const Mh1NodeProgram& contract, bool reverse, bool layer_zero,
    const std::string& qualifier)
{
    std::string text;
    if (!reverse) {
        // The seam's forward helpers exist only in the forward artifact: the
        // reverse consumes the forward-retained pre_gate/interaction_output.
        // Layer 1 stores the residual product bare: the seam's bias and the
        // GEMM's own row are added by the register gate, so the helper must
        // not fold a bias into the stored row. Layer 0 keeps its shape (the
        // helper is unused there).
        text += mh1_node_program_linear_forward_block_helper(
            contract.linear_res, "linear_res", qualifier, layer_zero);
        if (layer_zero)
            text += mh1_node_program_linear_add_scaled_block_helper(
                contract.linear_1, qualifier, false);
        if (layer_zero)
            text += mh1_node_program_normalization_forward_helper(
                contract, qualifier);
        // Only layer 0's unfactored entry calls the plain gate body; layer 1
        // gates inside the register-resident rebuild.
        if (layer_zero)
            text += mh1_node_program_gate_forward_block_helper(
                contract.gate, contract.linear_res.output_levels,
                contract.linear_2.input_levels, qualifier);
        if (layer_zero)
            text += mh1_node_program_gate_forward_h0_fused_helper(
                contract, qualifier);
        text += mh1_node_program_gate_forward_register_helper(
            contract, qualifier, false, layer_zero);
        text += mh1_node_program_linear_forward_block_helper(
            contract.linear_1, "linear_1", qualifier, false);
        text += mh1_node_program_linear_forward_block_helper(
            contract.linear_2, "linear_2", qualifier);
        text += mh1_node_program_product_forward_block_helper(
            contract.product, contract.product_tree, qualifier);
        text += mh1_node_program_product_contract_forward_block_helper(
            contract.product, contract.product_tree, qualifier);
        return text;
    }
    text += mh1_node_program_product_reverse_contract_helper(
        contract.product, contract.product_tree, qualifier);
    text += mh1_node_program_linear_reverse_block_helper(
        contract.linear_2, "linear_2", qualifier);
    text += mh1_node_program_gate_reverse_block_helper(
        contract.gate, contract.linear_res.output_levels,
        contract.linear_2.input_levels, qualifier);
    if (layer_zero)
        text += mh1_node_program_gate_reverse_register_helper(
            contract, qualifier);
    text += mh1_node_program_linear_reverse_block_helper(
        contract.linear_1, "linear_1", qualifier);
    // Layer 0 transposes its residual for the retained-seam density dot
    // (M2.4 Task 3). It still writes no previous-layer adjoint.
    text += mh1_node_program_linear_reverse_block_helper(
        contract.linear_res, "linear_res", qualifier);
    if (layer_zero)
        return text;
    text += mh1_node_program_linear_reverse_block_helper(
        contract.linear_up, "linear_up", qualifier);
    return text;
}

// The device kernel's l-major tensor pointers. Every arena is executor-owned
// and addressed as `N*prefix + (node*q+m)*W + within`; the kernels compute the
// per-element offsets, so the preamble only binds the base pointers.
std::string mh1_node_program_device_tensors(
    const Mh1NodeProgram& contract, bool reverse, bool layer_zero)
{
    const auto read = [](const char* pointer, const char* name) {
        return "    const Scalar* const " + std::string(name)
            + " =\n        static_cast<const Scalar*>(args->" + pointer
            + ");\n";
    };
    const auto write = [](const char* pointer, const char* name) {
        return "    Scalar* const " + std::string(name)
            + " =\n        static_cast<Scalar*>(args->" + pointer + ");\n";
    };
    std::string text;
    if (!reverse) {
        text += read("layer_input", "layer_input");
        text += read("messages", "messages");
        text += read("up", "up");
        text += "    const Scalar density =\n"
                "        static_cast<const Scalar*>(args->node_density)[node];\n";
        text += write("pre_gate", "pre_gate");
        text += write("gated", "gated");
        text += write("interaction_output", "interaction_output");
        text += write("skip_block", "skip_block");
        text += write("contracted", "contracted");
        text += write("layer_output", "layer_output");
        text += read("product_weights", "product_weights");
        text += "    const std::int32_t species =\n"
                "        static_cast<const std::int32_t*>(args->node_species)[node];\n";
        return text;
    }
    text += read("layer_output_adjoint", "output_adjoint");
    text += read("messages", "messages");
    text += "    const Scalar density =\n"
            "        static_cast<const Scalar*>(args->node_density)[node];\n";
    text += read("retained_pre_gate", "pre_gate_row");
    text += read("retained_interaction_output", "interaction_row");
    text += read("product_weights", "product_weights");
    text += "    const std::int32_t species =\n"
            "        static_cast<const std::int32_t*>(args->node_species)[node];\n";
    // `up_adjoint` is the linear_res transpose's output, owned by layer 1
    // (feeds the pre-reverse's linear_up). Layer 0 has no residual producer:
    // its retained-seam density dot subtracts the reduced `h0_residual` row,
    // so the arena is neither declared nor written there.
    text += read("up", "up_row");
    if (!layer_zero)
        text += write("up_adjoint", "up_adjoint_row");
    text += write("interaction_adjoint", "interaction_adjoint");
    text += write("gated_adjoint", "gated_adjoint");
    text += write("pre_gate_adjoint", "pre_gate_adjoint");
    text += write("message_adjoint", "message_adjoint");
    text += write("density_adjoint", "density_adjoint");
    if (!layer_zero) {
        text += write("previous_layer_adjoint", "previous");
        text += write("up_input_adjoint", "up_input_adjoint");
    }
    return text;
}

// The block-parallel forward node body: one node per block, every tensor
// addressed through its l-major slabs.
std::string mh1_node_program_node_block_forward_body(
    const Mh1NodeProgram& contract, const bool layer_zero,
    const bool factored = false)
{
    std::string text;
    if (factored && layer_zero) {
        // The factored entry consumes a pre_gate the previous stage filled
        // with the bare linear_1 product; the gate rebuilds the scaled row.
        text += "        mh1_node_program_gate_forward_register(\n"
                "            args, pre_gate, gated, node, nodes, density,\n"
                "            linear_parameters);\n";
    } else if (layer_zero) {
        // The bare whole-node product lands in pre_gate (no bias, no scale);
        // the gate rebuilds the scaled, biased, residual-carrying value.
        text += "        mh1_node_program_linear_1_forward(\n"
                "            messages, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ",\n            pre_gate, node, nodes);\n"
                "        mh1_node_program_gate_forward_register(\n"
                "            args, pre_gate, gated, node, nodes, density,\n"
                "            linear_parameters);\n";
    } else {
        // The bare linear_1 product lands in pre_gate and linear_res' whole-node
        // product in `residual_output`; the gate rebuilds the seam's scaled row
        // in registers, stores it back for the reverse, and gates it (R1).
        text += "        Scalar* const residual_output =\n"
                "            static_cast<Scalar*>(args->residual_output);\n";
        text += "        mh1_node_program_linear_1_forward(\n"
                "            messages, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ",\n            pre_gate, node, nodes);\n"
                "        mh1_node_program_linear_res_forward(\n"
                "            up, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n            residual_output, node, nodes);\n"
                "        mh1_node_program_gate_forward_register(\n"
                "            args, pre_gate, gated, node, nodes, density,\n"
                "            linear_parameters);\n";
    }
    text += "        mh1_node_program_linear_2_forward(\n"
            "            gated, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n            interaction_output, node, nodes);\n";
    text += "        mh1_node_program_product_forward(\n"
            "            interaction_output, product_weights,\n"
            "            layer_output, node, nodes, species);\n";
    return text;
}

// Bias contributions retain their serial block/component order. Channels are
// target-like independent terms owned by the same strided threads as paths.
std::string mh1_node_program_density_bias_body(
    const Mh1NodeLinear& linear_1, const std::string& parameter_base,
    const std::string& indent, const std::string& accumulator)
{
    const std::string channel_indent = indent + "    ";
    const std::string body_indent = channel_indent + "    ";
    std::string text;
    for (std::size_t block_index = 0;
         block_index < linear_1.output_blocks.size(); ++block_index) {
        const Mh1NodeLinearBlock& block = linear_1.output_blocks[block_index];
        if (!mh1_node_program_written(linear_1, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(linear_1, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear_1.output_blocks, linear_1.output_levels,
            static_cast<int>(block_index), "a linear output block");
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "pre_gate_adjoint", "node", "nodes", "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  linear_1.output_blocks, static_cast<int>(block_index)))
            + " + channel * " + std::to_string(block.components)
            + " + component)";
        text += indent + "for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component) {\n";
        text += mh1_node_program_block_loop_header(
            channel_indent, "channel", std::to_string(block.multiplicity));
        text += body_indent + accumulator + " += (" + base + ")[channel]\n"
            + body_indent + "    * " + parameter_base + "["
            + std::to_string(linear_1.bias_offset) + " + "
            + parameter_index + "];\n";
        text += channel_indent + "}\n";
        text += indent + "}\n";
    }
    return text;
}

// Each path recomputes linear_1(messages) at the retained adjoint's l-major
// rows. One weight load per (source, target) feeds a register accumulator per
// component; the contributions then follow in component order.
std::string mh1_node_program_density_path_body(
    const Mh1NodeLinear& linear_1, const std::string& parameter_base,
    std::size_t path_index, const std::string& indent,
    const std::string& accumulator, const std::string& message_node = "node",
    const std::string& message_nodes = "nodes")
{
    const Mh1NodeLinearPath& path = linear_1.paths[path_index];
    const std::string suffix = std::to_string(path_index);
    const std::string body_indent = indent + "    ";
    const std::string source_indent = body_indent + "    ";
    const Mh1LmajorSlot input_slot = mh1_node_program_lmajor_block_slot(
        linear_1.input_blocks, linear_1.input_levels, path.input_block,
        "a linear input block");
    const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
        linear_1.output_blocks, linear_1.output_levels, path.output_block,
        "a linear output block");
    std::string text = mh1_node_program_block_loop_header(
        indent, "target", std::to_string(path.output_multiplicity));
    for (int component = 0; component < path.width; ++component)
        text += body_indent + "Scalar value_" + suffix + "_"
            + std::to_string(component) + " = Scalar(0);\n";
    text += body_indent + "for (std::int32_t source = 0; source < "
        + std::to_string(path.input_multiplicity) + "; ++source) {\n";
    text += source_indent + "const Scalar weighted_" + suffix + " = "
        + mh1_node_program_scalar(path.path_weight) + " * " + parameter_base
        + "[" + std::to_string(linear_1.weight_offset + path.weight_offset)
        + " + source * " + std::to_string(path.output_multiplicity)
        + " + target];\n";
    for (int component = 0; component < path.width; ++component) {
        const std::string m = std::to_string(component);
        text += source_indent + "value_" + suffix + "_" + m + " += weighted_"
            + suffix + "\n" + source_indent + "    * ("
            + mh1_node_program_lmajor_base_m(
                input_slot, "messages", message_node, message_nodes, m)
            + ")[source];\n";
    }
    text += body_indent + "}\n";
    for (int component = 0; component < path.width; ++component) {
        const std::string m = std::to_string(component);
        text += body_indent + accumulator + " += ("
            + mh1_node_program_lmajor_base_m(
                output_slot, "pre_gate_adjoint", "node", "nodes", m)
            + ")[target]\n" + body_indent + "    * value_" + suffix + "_" + m
            + ";\n";
    }
    text += indent + "}\n";
    return text;
}

// Fused device density: layer 0 and residual-biased models reconstruct
// linear_1(messages). Zero-bias models reuse the residual transpose and the
// retained seam: <g, linear_1(messages)>
//   = normalization * (<g, pre_gate> - <W_res^T g, up>).
// Both arms use the fixed 128-lane tree and then normalize pre_gate_adjoint.
// The M2.4 fold puts `1/alpha` in linear_1 and `beta/alpha` in the one
// derived scalar, so this body reads `density_scale`, never beta.
std::string mh1_node_program_density_phase_body(
    const Mh1NodeProgram& contract, const std::string& parameter_base,
    const std::string& indent, bool layer_zero)
{
    const bool direct_density = layer_zero || contract.linear_res.bias_count != 0;
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    std::string text = indent
        + "__shared__ Scalar mh1_density_reduction[128];\n";
    text += indent + "Scalar density_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    if (direct_density) {
        if (contract.linear_1.bias_count != 0)
            text += mh1_node_program_density_bias_body(
                contract.linear_1, parameter_base, body_indent, "density_sum");
        for (std::size_t path_index = 0;
             path_index < contract.linear_1.paths.size(); ++path_index)
            text += mh1_node_program_density_path_body(
                contract.linear_1, parameter_base, path_index, body_indent, "density_sum");
    } else {
        for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                body_indent, "index", std::to_string(extent));
            text += reduction_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "density_sum += pre_gate_adjoint[offset] * pre_gate_row[offset];\n";
            text += body_indent + "}\n";
        }
        for (const Mh1LmajorLevel& level : contract.linear_up.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                body_indent, "index", std::to_string(extent));
            text += reduction_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "density_sum -= up_adjoint_row[offset] * up_row[offset];\n";
            text += body_indent + "}\n";
        }
    }
    text += indent + "}\n";
    text += indent + "mh1_density_reduction[threadIdx.x] = density_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent
        + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent
        + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_density_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_density_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0) {\n";
    text += body_indent + "static_cast<Scalar*>(args->density_adjoint)[node] =\n"
        + reduction_indent + "density_scale != Scalar(0)\n" + reduction_indent
        + (direct_density
            ? "    ? -density_scale * mh1_density_reduction[0]\n" + reduction_indent
                + "        / (normalization * normalization)\n"
            : "    ? -density_scale * mh1_density_reduction[0] / normalization\n");
    text += reduction_indent + "    : Scalar(0);\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += body_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += body_indent + "pre_gate_adjoint[offset] /= normalization;\n";
        text += indent + "}\n";
    }
    return text;
}

// The retained-seam density dot (M2.4): each lane accumulates
// <G/n, pre_gate_row> minus <up_adjoint, up>/n over the linear_res then the
// linear_up output levels, in the same ascending l-major index order the
// fused density phase used, and the same 128-lane tree reduces it; thread 0
// adds -density_scale * dot to density_adjoint[node]. No message_adjoint is
// read: the retained pre_gate row already carries linear_1's bias and path
// contributions together, so the identity is <messages, G>/n^2 with the
// folded normalization n. The callers run it after normalize has divided
// pre_gate_adjoint, which is when the removed density phase used to read it.
// Layer 0's forward no longer stores the scaled row, so its dot rebuilds each
// element from the raw product in the seam's order (the register-resident
// gate's own recipe); layer 1 still consumes the retained scaled row.
// Expects density_scale, density, normalization, up_adjoint_row, up_row,
// pre_gate_adjoint, pre_gate_row, and density_adjoint to be in scope.
std::string mh1_node_program_density_dot_seam_body(
    const Mh1NodeProgram& contract, const std::string& indent,
    const bool layer_zero)
{
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    std::string text = indent + "__shared__ Scalar mh1_density_reduction[128];\n";
    text += indent + "Scalar dot_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    if (layer_zero) {
        text += body_indent + "const Scalar scale = Scalar(1)\n"
            + body_indent + "    / (Scalar(1) + density_scale * density);\n";
        text += body_indent
            + "const int32_t* const h0_species = args->node_species;\n";
        text += body_indent
            + "const Scalar* const h0_residual_table =\n"
            + body_indent + "    static_cast<const Scalar*>(args->h0_residual);\n";
        text += body_indent
            + "const Scalar* const h0_residual_row = h0_residual_table\n"
            + body_indent + "    + static_cast<std::int64_t>(h0_species[node])\n"
            + body_indent + "        * args->h0_residual_width;\n";
    }
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            body_indent, "index", std::to_string(extent));
        text += reduction_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        if (layer_zero) {
            const std::string width = std::to_string(level.row_width);
            const std::string component = level.rows_per_node == 1
                ? "0"
                : "static_cast<std::int32_t>(index / " + width + ")";
            const std::string channel = level.rows_per_node == 1
                ? "index"
                : "static_cast<std::int32_t>(index % " + width + ")";
            text += mh1_node_program_pregate_register_value(
                contract, mh1_node_program_pregate_level_slot(level),
                component, channel, "pre_gate_row", "pre_gate_value",
                reduction_indent);
            text += reduction_indent
                + "dot_sum += pre_gate_adjoint[offset] * pre_gate_value;\n";
        } else {
            text += reduction_indent
                + "dot_sum += pre_gate_adjoint[offset] * pre_gate_row[offset];\n";
        }
        text += body_indent + "}\n";
    }
    if (layer_zero) {
        if (contract.linear_res.output_levels.empty()
            || contract.linear_res.output_levels.front().l != 0)
            reject("MH1 node_program h0 density has no l=0 residual level");
        const Mh1LmajorLevel& level =
            contract.linear_res.output_levels.front();
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            body_indent, "index", std::to_string(extent));
        text += reduction_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += reduction_indent
            + "if (index < args->h0_residual_width)\n";
        text += reduction_indent
            + "    dot_sum -= pre_gate_adjoint[offset] * h0_residual_row[index];\n";
        text += body_indent + "}\n";
    } else {
        for (const Mh1LmajorLevel& level : contract.linear_up.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                body_indent, "index", std::to_string(extent));
            text += reduction_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "dot_sum -= up_adjoint_row[offset] * up_row[offset]"
                + " / normalization;\n";
            text += body_indent + "}\n";
        }
    }
    text += indent + "}\n";
    text += indent + "mh1_density_reduction[threadIdx.x] = dot_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_density_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_density_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0 && density_scale != Scalar(0)) {\n";
    text += body_indent + "density_adjoint[node] +=\n"
        + reduction_indent + "-density_scale * mh1_density_reduction[0];\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    return text;
}

// The normalize phase divides pre_gate_adjoint by normalization. Direct
// density arms (a residual that carries a bias) also write the bias partial
// at -density_scale * bias / normalization^2. The retained-seam arm
// initializes zero instead (its pre_gate_row identity already includes
// linear_1's bias and path contributions together) and, after the divide,
// runs the retained-seam dot M2.4 moved here from the deleted density phase.
// Both layers take that arm when the residual is bias-free: layer 0
// transposes its residual in the preceding phase (M2.4 Task 3), so up_adjoint
// is available here.
// Called by the monolithic body and by the phased normalize node kernel.
// Expects density_scale, density, and normalization to be in scope.
std::string mh1_node_program_gate_reverse_register_fused_body(
    const Mh1NodeProgram& contract, const std::string& indent,
    bool tiled = false)
{
    const std::string i1 = indent;
    const std::string i2 = indent + "    ";
    const std::string i3 = indent + "        ";
    const std::string pg_node = tiled ? "(node + pre_gate_first)" : "node";
    const std::string pg_nodes = tiled ? "pre_gate_stride" : "nodes";
    std::string text = i1 + "const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        + i1 + "const Scalar scale = Scalar(1)\n"
        + i1 + "    / (Scalar(1) + density_scale * density);\n"
        + i1 + "const int32_t* const h0_species = args->node_species;\n"
        + i1 + "const Scalar* const h0_residual_table =\n"
        + i1 + "    static_cast<const Scalar*>(args->h0_residual);\n"
        + i1 + "const Scalar* const h0_residual_row = h0_residual_table\n"
        + i1 + "    + static_cast<std::int64_t>(h0_species[node])\n"
        + i1 + "        * args->h0_residual_width;\n"
        + i1 + "Scalar dot_sum = Scalar(0);\n";
    const auto emit_pregate_split = [&](const Mh1LmajorSlot& slot,
                                        const std::string& component,
                                        const std::string& channel,
                                        const std::string& scaled_name,
                                        const std::string& val_name,
                                        const std::string& pad) {
        const Mh1PregateBlock owner =
            mh1_node_program_pregate_block(contract.linear_1, slot.prefix, "linear_1");
        const std::string global = slot.within == 0
            ? channel
            : "(" + channel + " + " + std::to_string(slot.within) + ")";
        std::string s = pad + "Scalar " + scaled_name + " = "
            + (owner.written
                   ? "scale * " + mh1_node_program_lmajor_base_m(
                         slot, "pre_gate_row", pg_node, pg_nodes, component)
                         + "[" + channel + "];\n"
                   : "Scalar(0);\n");
        if (owner.written
            && mh1_node_program_block_has_bias(contract.linear_1, *owner.block))
            s += pad + scaled_name + " += scale * linear_parameters["
                + std::to_string(contract.linear_1.pack_offset
                    + contract.linear_1.bias_offset)
                + " + " + std::to_string(owner.packed_base) + " + " + global
                + " * " + std::to_string(owner.block->components) + " + "
                + component + "];\n";
        s += pad + "Scalar " + val_name + " = " + scaled_name + ";\n";
        if (slot.prefix == contract.linear_res.output_levels.front().prefix_elems) {
            const std::string flat = "(" + component + ") * "
                + std::to_string(slot.row_width) + " + " + global;
            s += pad + "if (" + flat + " < args->h0_residual_width)\n"
                + pad + "    " + val_name + " += h0_residual_row[" + flat + "];\n";
        }
        return s;
    };
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : contract.gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, scalar_offset, "a gate scalar block");
        const std::string adj =
            mh1_node_program_lmajor_base(slot_out, "gated_adjoint", "node", "nodes");
        const std::string out =
            mh1_node_program_lmajor_base(slot_in, "pre_gate_adjoint", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_block_loop_header(
            i1, "channel", std::to_string(block.multiplicity));
        text += emit_pregate_split(slot_in, std::to_string(slot_in.m), "channel",
            "scaled_val", "value", i2);
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += i2 + "const Scalar ba = " + adj + "[channel] * " + constant
            + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid));\n";
        text += i2 + "const Scalar ba_scaled = ba * scale;\n";
        text += i2 + out + "[channel] = ba_scaled;\n";
        text += i2 + "dot_sum += ba_scaled * scaled_val;\n";
        text += i1 + "}\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : contract.gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_adj = mh1_node_program_lmajor_base(
            gate_slot, "pre_gate_adjoint", "node", "nodes");
        const std::string gated_adj = mh1_node_program_lmajor_base_m(
            gated_slot, "pre_gate_adjoint", "node", "nodes", "component");
        const std::string output_adj = mh1_node_program_lmajor_base_m(
            output_slot, "gated_adjoint", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_block_loop_header(
            i1, "channel", std::to_string(pairing.multiplicity));
        text += emit_pregate_split(gate_slot, std::to_string(gate_slot.m), "channel",
            "scaled_gate", "gate_input", i2);
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += i2 + "const Scalar gate_value = " + constant + " * sigmoid;\n";
        text += i2 + "Scalar gate_adjoint = Scalar(0);\n";
        text += i2 + "for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        text += i3 + "const Scalar adjoint = " + output_adj + "[channel];\n";
        const std::string component_expression =
            "static_cast<std::int32_t>(" + std::to_string(gated_slot.m)
            + " + component)";
        text += emit_pregate_split(gated_slot, component_expression, "channel",
            "scaled_gated", "gated_value", i3);
        text += i3 + "const Scalar ba = adjoint * gate_value;\n";
        text += i3 + "const Scalar ba_scaled = ba * scale;\n";
        text += i3 + gated_adj + "[channel] = ba_scaled;\n";
        text += i3 + "dot_sum += ba_scaled * scaled_gated;\n";
        text += i3 + "gate_adjoint += adjoint * gated_value;\n";
        text += i2 + "}\n";
        text += i2 + "const Scalar gate_ba = gate_adjoint * " + constant
            + " * sigmoid * (Scalar(1) - sigmoid);\n";
        text += i2 + "const Scalar gate_ba_scaled = gate_ba * scale;\n";
        text += i2 + gate_adj + "[channel] = gate_ba_scaled;\n";
        text += i2 + "dot_sum += gate_ba_scaled * scaled_gate;\n";
        text += i1 + "}\n";
    }
    text += i1 + "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n"
        + i1 + "__shared__ Scalar mh1_dot_warps[32];\n"
        + i1 + "const std::int32_t mh1_lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n"
        + i1 + "const std::int32_t mh1_warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
        + i1 + "const std::int32_t mh1_nwarps = (static_cast<std::int32_t>(blockDim.x) + 31) >> 5;\n"
        + i1 + "const unsigned int mh1_warp_mask = __activemask();\n"
        + i1 + "for (std::int32_t off = 16; off > 0; off >>= 1)\n"
        + i2 + "dot_sum += __shfl_down_sync(mh1_warp_mask, dot_sum, off);\n"
        + i1 + "if (mh1_lane == 0) mh1_dot_warps[mh1_warp] = dot_sum;\n"
        + i1 + "__syncthreads();\n"
        + i1 + "if (threadIdx.x == 0) {\n"
        + i2 + "Scalar total_dot = Scalar(0);\n"
        + i2 + "for (std::int32_t w = 0; w < mh1_nwarps; ++w) total_dot += mh1_dot_warps[w];\n"
        + i2 + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
        + i1 + "}\n"
        + i1 + "#else\n"
        + i1 + "__shared__ Scalar mh1_dot_all[1024];\n"
        + i1 + "mh1_dot_all[threadIdx.x] = dot_sum;\n"
        + i1 + "__syncthreads();\n"
        + i1 + "if (threadIdx.x == 0) {\n"
        + i2 + "Scalar total_dot = Scalar(0);\n"
        + i2 + "for (std::int32_t t = 0; t < static_cast<std::int32_t>(blockDim.x); ++t) total_dot += mh1_dot_all[t];\n"
        + i2 + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
        + i1 + "}\n"
        + i1 + "#endif\n"
        + i1 + "__syncthreads();\n";
    return text;
}

std::string mh1_node_program_gate_reverse_fused_l1_body(
    const Mh1NodeProgram& contract, const std::string& indent)
{
    const std::string i1 = indent;
    const std::string i2 = indent + "    ";
    const std::string i3 = indent + "        ";
    std::string text = i1 + "const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n"
        + i1 + "const Scalar inv_norm = Scalar(1)\n"
        + i1 + "    / (Scalar(1) + density_scale * density);\n"
        + i1 + "Scalar dot_sum = Scalar(0);\n";
    int scalar_offset = 0;
    for (const Mh1GateScalarBlock& block : contract.gate.scalar_blocks) {
        const Mh1LmajorSlot slot_in = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, scalar_offset, "a gate scalar block");
        const Mh1LmajorSlot slot_out = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, scalar_offset, "a gate scalar block");
        const std::string in =
            mh1_node_program_lmajor_base(slot_in, "pre_gate_row", "node", "nodes");
        const std::string adj =
            mh1_node_program_lmajor_base(slot_out, "gated_adjoint", "node", "nodes");
        const std::string out =
            mh1_node_program_lmajor_base(slot_in, "pre_gate_adjoint", "node", "nodes");
        const std::string constant = mh1_node_program_scalar(block.constant);
        text += mh1_node_program_block_loop_header(
            i1, "channel", std::to_string(block.multiplicity));
        text += i2 + "const Scalar value = " + in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("value", "sigmoid");
        text += i2 + "const Scalar ba_scaled = (" + adj + "[channel] * " + constant
            + " * (sigmoid + value * sigmoid * (Scalar(1) - sigmoid))) * inv_norm;\n";
        text += i2 + out + "[channel] = ba_scaled;\n";
        text += i2 + "dot_sum += ba_scaled * value;\n";
        text += i1 + "}\n";
        scalar_offset += block.multiplicity;
    }
    for (const Mh1GatePairing& pairing : contract.gate.pairings) {
        const Mh1LmajorSlot gate_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gate_offset, "a gate pairing");
        const Mh1LmajorSlot gated_slot = mh1_node_program_lmajor_slot(
            contract.linear_res.output_levels, pairing.gated_offset, "a gate pairing");
        const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_slot(
            contract.linear_2.input_levels, pairing.output_offset, "a gate pairing");
        const std::string gate_in = mh1_node_program_lmajor_base(
            gate_slot, "pre_gate_row", "node", "nodes");
        const std::string gate_adj = mh1_node_program_lmajor_base(
            gate_slot, "pre_gate_adjoint", "node", "nodes");
        const std::string gated_in = mh1_node_program_lmajor_base_m(
            gated_slot, "pre_gate_row", "node", "nodes", "component");
        const std::string gated_adj = mh1_node_program_lmajor_base_m(
            gated_slot, "pre_gate_adjoint", "node", "nodes", "component");
        const std::string output_adj = mh1_node_program_lmajor_base_m(
            output_slot, "gated_adjoint", "node", "nodes", "component");
        const std::string constant = mh1_node_program_scalar(pairing.constant);
        text += mh1_node_program_block_loop_header(
            i1, "channel", std::to_string(pairing.multiplicity));
        text += i2 + "const Scalar gate_input = " + gate_in + "[channel];\n";
        text += mh1_node_program_sigmoid_declaration("gate_input", "sigmoid");
        text += i2 + "const Scalar gate_value = " + constant + " * sigmoid;\n";
        text += i2 + "Scalar gate_adjoint = Scalar(0);\n";
        text += i2 + "for (std::int32_t component = 0; component < "
            + std::to_string(pairing.width) + "; ++component) {\n";
        text += i3 + "const Scalar adjoint = " + output_adj + "[channel];\n";
        text += i3 + "const Scalar gated_value = " + gated_in + "[channel];\n";
        text += i3 + "const Scalar ba_scaled = (adjoint * gate_value) * inv_norm;\n";
        text += i3 + gated_adj + "[channel] = ba_scaled;\n";
        text += i3 + "dot_sum += ba_scaled * gated_value;\n";
        text += i3 + "gate_adjoint += adjoint * gated_value;\n";
        text += i2 + "}\n";
        text += i2 + "const Scalar gate_ba_scaled = (gate_adjoint * " + constant
            + " * sigmoid * (Scalar(1) - sigmoid)) * inv_norm;\n";
        text += i2 + gate_adj + "[channel] = gate_ba_scaled;\n";
        text += i2 + "dot_sum += gate_ba_scaled * gate_input;\n";
        text += i1 + "}\n";
    }
    text += i1 + "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n"
        + i1 + "__shared__ Scalar mh1_dot_warps[32];\n"
        + i1 + "const std::int32_t mh1_lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n"
        + i1 + "const std::int32_t mh1_warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
        + i1 + "const std::int32_t mh1_nwarps = (static_cast<std::int32_t>(blockDim.x) + 31) >> 5;\n"
        + i1 + "const unsigned int mh1_warp_mask = __activemask();\n"
        + i1 + "for (std::int32_t off = 16; off > 0; off >>= 1)\n"
        + i2 + "dot_sum += __shfl_down_sync(mh1_warp_mask, dot_sum, off);\n"
        + i1 + "if (mh1_lane == 0) mh1_dot_warps[mh1_warp] = dot_sum;\n"
        + i1 + "__syncthreads();\n"
        + i1 + "if (threadIdx.x == 0) {\n"
        + i2 + "Scalar total_dot = Scalar(0);\n"
        + i2 + "for (std::int32_t w = 0; w < mh1_nwarps; ++w) total_dot += mh1_dot_warps[w];\n"
        + i2 + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
        + i1 + "}\n"
        + i1 + "#else\n"
        + i1 + "__shared__ Scalar mh1_dot_all[1024];\n"
        + i1 + "mh1_dot_all[threadIdx.x] = dot_sum;\n"
        + i1 + "__syncthreads();\n"
        + i1 + "if (threadIdx.x == 0) {\n"
        + i2 + "Scalar total_dot = Scalar(0);\n"
        + i2 + "for (std::int32_t t = 0; t < static_cast<std::int32_t>(blockDim.x); ++t) total_dot += mh1_dot_all[t];\n"
        + i2 + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
        + i1 + "}\n"
        + i1 + "#endif\n"
        + i1 + "__syncthreads();\n";
    return text;
}

std::string mh1_node_program_normalize_phase_body(
    const Mh1NodeProgram& contract, const std::string& indent, bool layer_zero,
    bool fused_l1_gate = false)
{
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    const bool direct_density =
        !layer_zero && contract.linear_res.bias_count != 0;
    if (!direct_density && !layer_zero && fused_l1_gate) {
        // Companion to `mh1_node_program_gate_reverse_fused_l1_body`: gate
        // already scaled `pre_gate_adjoint *= inv_norm` and accumulated the
        // pre_gate dot into `density_adjoint[node]`. `linear_res_gemm` then
        // produced `up_adjoint = W_res^T (ba * inv_norm)`. Here we only scan
        // `up_adjoint` and `up` (~9x smaller than `pre_gate_adjoint`), adding
        // `+density_scale * <up_adjoint, up>` to `density_adjoint[node]` and
        // rescaling `up_adjoint *= normalization` before `linear_up_gemm`.
        std::string text = indent + "Scalar up_dot = Scalar(0);\n";
        for (const Mh1LmajorLevel& level : contract.linear_up.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                indent, "index", std::to_string(extent));
            text += body_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += body_indent + "const Scalar u_adj = up_adjoint_row[offset];\n";
            text += body_indent + "up_adjoint_row[offset] = u_adj * normalization;\n";
            text += body_indent + "if (density_scale != Scalar(0))\n";
            text += reduction_indent + "up_dot += u_adj * up_row[offset];\n";
            text += indent + "}\n";
        }
        text += indent + "if (density_scale != Scalar(0)) {\n";
        text += body_indent + "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n"
            + body_indent + "__shared__ Scalar mh1_up_warps[32];\n"
            + body_indent + "const std::int32_t mh1_lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n"
            + body_indent + "const std::int32_t mh1_warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
            + body_indent + "const std::int32_t mh1_nwarps = (static_cast<std::int32_t>(blockDim.x) + 31) >> 5;\n"
            + body_indent + "const unsigned int mh1_warp_mask = __activemask();\n"
            + body_indent + "for (std::int32_t off = 16; off > 0; off >>= 1)\n"
            + reduction_indent + "up_dot += __shfl_down_sync(mh1_warp_mask, up_dot, off);\n"
            + body_indent + "if (mh1_lane == 0) mh1_up_warps[mh1_warp] = up_dot;\n"
            + body_indent + "__syncthreads();\n"
            + body_indent + "if (threadIdx.x == 0) {\n"
            + reduction_indent + "Scalar total_up = Scalar(0);\n"
            + reduction_indent + "for (std::int32_t w = 0; w < mh1_nwarps; ++w) total_up += mh1_up_warps[w];\n"
            + reduction_indent + "density_adjoint[node] += density_scale * total_up;\n"
            + body_indent + "}\n"
            + body_indent + "#else\n"
            + body_indent + "__shared__ Scalar mh1_up_all[1024];\n"
            + body_indent + "mh1_up_all[threadIdx.x] = up_dot;\n"
            + body_indent + "__syncthreads();\n"
            + body_indent + "if (threadIdx.x == 0) {\n"
            + reduction_indent + "Scalar total_up = Scalar(0);\n"
            + reduction_indent + "for (std::int32_t t = 0; t < static_cast<std::int32_t>(blockDim.x); ++t) total_up += mh1_up_all[t];\n"
            + reduction_indent + "density_adjoint[node] += density_scale * total_up;\n"
            + body_indent + "}\n"
            + body_indent + "#endif\n";
        text += indent + "}\n";
        text += indent + "__syncthreads();\n";
        return text;
    }
    if (!direct_density && !layer_zero) {
        // Single-pass fused normalize + retained-seam density dot: reads
        // pre_gate_adjoint once, scales by inv_norm, accumulates dot in
        // registers, then subtracts <up_adjoint, up> * inv_norm and reduces
        // with warp shuffles (eliminates the dead zero reduction, second
        // pre_gate_adjoint pass, and per-element FP32 divisions).
        std::string text = indent + "const Scalar inv_norm = Scalar(1) / normalization;\n";
        text += indent + "Scalar dot_sum = Scalar(0);\n";
        for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                indent, "index", std::to_string(extent));
            text += body_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += body_indent + "const Scalar adj = pre_gate_adjoint[offset] * inv_norm;\n";
            text += body_indent + "pre_gate_adjoint[offset] = adj;\n";
            text += body_indent + "if (density_scale != Scalar(0))\n";
            text += reduction_indent + "dot_sum += adj * pre_gate_row[offset];\n";
            text += indent + "}\n";
        }
        text += indent + "if (density_scale != Scalar(0)) {\n";
        for (const Mh1LmajorLevel& level : contract.linear_up.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                body_indent, "index", std::to_string(extent));
            text += reduction_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "dot_sum -= (up_adjoint_row[offset] * up_row[offset]) * inv_norm;\n";
            text += body_indent + "}\n";
        }
        text += indent + "}\n";
        text += indent + "#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n"
            + indent + "__shared__ Scalar mh1_dot_warps[32];\n"
            + indent + "const std::int32_t mh1_lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n"
            + indent + "const std::int32_t mh1_warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
            + indent + "const std::int32_t mh1_nwarps = (static_cast<std::int32_t>(blockDim.x) + 31) >> 5;\n"
            + indent + "const unsigned int mh1_warp_mask = __activemask();\n"
            + indent + "for (std::int32_t off = 16; off > 0; off >>= 1)\n"
            + body_indent + "dot_sum += __shfl_down_sync(mh1_warp_mask, dot_sum, off);\n"
            + indent + "if (mh1_lane == 0) mh1_dot_warps[mh1_warp] = dot_sum;\n"
            + indent + "__syncthreads();\n"
            + indent + "if (threadIdx.x == 0) {\n"
            + body_indent + "Scalar total_dot = Scalar(0);\n"
            + body_indent + "for (std::int32_t w = 0; w < mh1_nwarps; ++w) total_dot += mh1_dot_warps[w];\n"
            + body_indent + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
            + indent + "}\n"
            + indent + "#else\n"
            + indent + "__shared__ Scalar mh1_dot_all[1024];\n"
            + indent + "mh1_dot_all[threadIdx.x] = dot_sum;\n"
            + indent + "__syncthreads();\n"
            + indent + "if (threadIdx.x == 0) {\n"
            + body_indent + "Scalar total_dot = Scalar(0);\n"
            + body_indent + "for (std::int32_t t = 0; t < static_cast<std::int32_t>(blockDim.x); ++t) total_dot += mh1_dot_all[t];\n"
            + body_indent + "density_adjoint[node] = density_scale != Scalar(0) ? -density_scale * total_dot : Scalar(0);\n"
            + indent + "}\n"
            + indent + "#endif\n"
            + indent + "__syncthreads();\n";
        return text;
    }
    // --- density_adjoint from the bias partial (before pre_gate_adjoint is divided) ---
    std::string text = indent + "__shared__ Scalar mh1_norm_reduction[128];\n";
    text += indent + "Scalar bias_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    const std::string parameter_base = "(linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset) + ")";
    if (direct_density && contract.linear_1.bias_count != 0)
        text += mh1_node_program_density_bias_body(
            contract.linear_1, parameter_base, body_indent, "bias_sum");
    text += indent + "}\n";
    text += indent + "mh1_norm_reduction[threadIdx.x] = bias_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_norm_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_norm_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0) {\n";
    text += body_indent + "density_adjoint[node] =\n"
        + reduction_indent + "density_scale != Scalar(0)\n"
        + reduction_indent + "    ? -density_scale * mh1_norm_reduction[0] / (normalization * normalization)\n"
        + reduction_indent + "    : Scalar(0);\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    // --- divide pre_gate_adjoint by normalization ---
    text += indent + "const Scalar inv_norm = Scalar(1) / normalization;\n";
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += body_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += body_indent + "pre_gate_adjoint[offset] *= inv_norm;\n";
        text += indent + "}\n";
    }
    // --- retained-seam density dot, on the divided pre_gate_adjoint (M2.4) ---
    if (!direct_density)
        text += mh1_node_program_density_dot_seam_body(
            contract, indent, layer_zero);
    return text;
}

// The dot-density phase: the direct arm (a residual that carries a bias on
// either layer) reconstructs linear_1(messages) and dots it with the divided
// pre_gate_adjoint, adding -density_scale * dot / normalization to the bias
// partial already in density_adjoint[node]. The retained-seam arm no longer
// reaches this phase: M2.4 moved its dot into the normalize phase, whose
// identity uses the retained pre_gate row instead of message_adjoint.
// Expects density_scale, density, normalization, messages_row, and
// density_adjoint in scope.
std::string mh1_node_program_dot_density_phase_body(
    const Mh1NodeProgram& contract, const std::string& indent,
    const std::string& message_node = "node",
    const std::string& message_nodes = "nodes")
{
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    std::string text = indent + "__shared__ Scalar mh1_density_reduction[128];\n";
    text += indent + "Scalar dot_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    const std::string parameter_base = "(linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset) + ")";
    for (std::size_t path_index = 0;
         path_index < contract.linear_1.paths.size(); ++path_index)
        text += mh1_node_program_density_path_body(
            contract.linear_1, parameter_base, path_index, body_indent,
            "dot_sum", message_node, message_nodes);
    text += indent + "}\n";
    text += indent + "mh1_density_reduction[threadIdx.x] = dot_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_density_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_density_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0 && density_scale != Scalar(0)) {\n";
    // With G the pre-divide adjoint and A = G / n, the direct arm forms
    // <messages, A>, so it needs the final division by normalization.
    text += body_indent + "density_adjoint[node] +=\n"
        + reduction_indent + "-density_scale * mh1_density_reduction[0] / normalization;\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    return text;
}


// The block-parallel reverse node body: one node per block, every arena
// addressed through its l-major slabs, with one fused cooperative density
// body and barriers between the reduction, adjoint write, and scaling.
std::string mh1_node_program_node_block_reverse_body(
    const Mh1NodeProgram& contract, bool layer_zero, bool factored = false)
{
    std::string text;
    // Gate reverse reads pre_gate_row (retained) directly into pre_gate_adjoint
    // as its writable arena; no copy phase is needed. The retained interaction
    // slabs are read by the product reverse.
    text += "        mh1_node_program_product_reverse_contract(\n"
            "            interaction_row, output_adjoint, product_weights,\n"
            "            interaction_adjoint, node, nodes, species);\n";
    text += "        mh1_node_program_linear_2_reverse(\n"
            "            interaction_adjoint, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ", gated_adjoint, node, nodes);\n";
    // Gate reverse reads pre_gate_row (retained raw) and writes
    // pre_gate_adjoint; layer 0 rebuilds the scaled row in registers.
    if (layer_zero)
        text += "        mh1_node_program_gate_reverse_register(\n"
                "            args, pre_gate_row, gated_adjoint, pre_gate_adjoint,\n"
                "            node, nodes, density, linear_parameters);\n";
    else
        text += "        mh1_node_program_gate_reverse(\n"
                "            pre_gate_row, gated_adjoint, pre_gate_adjoint,\n"
                "            node, nodes);\n";
    text += "        const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n";
    text += "        const Scalar normalization = Scalar(1)\n"
            "            + density_scale * density;\n";
    // Layer 1 keeps the residual transpose for its retained-seam density
    // dot. Layer 0's identity uses the reduced `h0_residual` table directly,
    // so no linear_res producer survives in its reverse.
    if (!layer_zero) {
        text += "        mh1_node_program_linear_res_reverse(\n"
                "            pre_gate_adjoint, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ", up_adjoint_row, node, nodes);\n";
    }
    // normalize: write the bias partial into density_adjoint, divide
    // pre_gate_adjoint, and (retained seam) fold the density dot after it.
    text += mh1_node_program_normalize_phase_body(contract, "        ", layer_zero);
    text += "        __syncthreads();\n";
    if (!factored)
        text += "        mh1_node_program_linear_1_reverse(\n"
                "            pre_gate_adjoint, linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ", message_adjoint, node, nodes);\n";
    // density: the direct arm only. The retained-seam dot lives in normalize
    // (M2.4); a bias-free residual on either layer emits no density work here.
    if (!layer_zero && contract.linear_res.bias_count != 0)
        text += mh1_node_program_dot_density_phase_body(contract, "        ");
    text += "        __syncthreads();\n";
    if (layer_zero) {
        return text;
    }
    // pre_reverse: the composed H1 transpose writes the previous-layer
    // adjoint; with the h1 skip deleted there is no zero phase, so the write
    // is an overwrite of `up_input_adjoint`'s rows (never an accumulate onto
    // unzeroed memory).
    text += "        mh1_node_program_linear_up_reverse(\n"
            "            up_adjoint_row, linear_parameters + "
        + std::to_string(contract.linear_up.pack_offset)
        + ", up_input_adjoint, node, nodes);\n";
    text += mh1_node_program_block_copy_loop(
        contract.skip.input_levels, "previous", "up_input_adjoint", "        ");
    return text;
}

// ---------------------------------------------------------------------------
// Whole-node reverse GEMMs (the upstream k_sgemm tile shape and loop order).
// ---------------------------------------------------------------------------

struct Mh1GemmDescriptor {
    // l-major address metadata. The kernel computes, for the descriptor's l:
    //   A row r, column c: N*a_prefix + r*a_width + a_within + c
    //   C row r, column c: N*c_prefix + r*c_width + c_within + c
    // with r = node*rows_per_node + m and 64-bit products.
    int a_prefix = 0;
    int a_width = 0;
    int a_within = 0;
    int c_prefix = 0;
    int c_width = 0;
    int c_within = 0;
    int rows_per_node = 0;
    int k = 0;
    int n = 0;
    int b_off = 0;
    int accumulate = 0;
    int bias_off = -1;
    int finalize = 0;
    int add_skip = 0;
    double path_weight = 1.0;
};

using Mh1GemmWave = std::vector<Mh1GemmDescriptor>;

const Mh1LmajorLevel* mh1_node_program_level(
    const std::vector<Mh1LmajorLevel>& levels, int l)
{
    for (const Mh1LmajorLevel& level : levels)
        if (level.l == l)
            return &level;
    return nullptr;
}

const Mh1NodeLinearPath* mh1_node_program_level_path(
    const Mh1NodeLinear& linear, int level_l)
{
    for (const Mh1NodeLinearPath& path : linear.paths)
        if (linear.input_blocks[static_cast<std::size_t>(path.input_block)].l
            == level_l)
            return &path;
    return nullptr;
}

// One reverse panel per l, shared by every angular row; the reverse GEMM
// reads the raw linear output adjoint, so the panel stays raw and
// component-free. `panel[l] = W_out(l) * W_in(l)`.
int mh1_node_program_reverse_panel_elements(const Mh1NodeLinear& linear)
{
    int count = 0;
    for (const Mh1LmajorLevel& level : linear.output_levels) {
        if (mh1_node_program_level_path(linear, level.l) == nullptr)
            continue;
        const Mh1LmajorLevel* input = mh1_node_program_level(
            linear.input_levels, level.l);
        if (input == nullptr)
            reject("MH1 node_program reverse l-major slab has no input level");
        count += level.row_width * input->row_width;
    }
    return count;
}

// Reverse phase: one descriptor per l. A is the original linear output's
// adjoint slab (k = W_out(l)); C is the input adjoint slab (n = W_in(l)).
std::vector<Mh1GemmWave> mh1_node_program_reverse_gemm_waves(
    const Mh1NodeLinear& linear)
{
    Mh1GemmWave wave;
    int panel_offset = linear.panel_offset;
    for (const Mh1LmajorLevel& output_level : linear.output_levels) {
        const Mh1NodeLinearPath* path =
            mh1_node_program_level_path(linear, output_level.l);
        if (path == nullptr)
            continue;
        const Mh1LmajorLevel* input_level = mh1_node_program_level(
            linear.input_levels, output_level.l);
        if (input_level == nullptr)
            reject("MH1 node_program reverse l-major slab has no input level");
        Mh1GemmDescriptor descriptor;
        descriptor.a_prefix = output_level.prefix_elems;
        descriptor.a_width = output_level.row_width;
        descriptor.a_within = 0;
        descriptor.c_prefix = input_level->prefix_elems;
        descriptor.c_width = input_level->row_width;
        descriptor.c_within = 0;
        descriptor.rows_per_node = output_level.rows_per_node;
        descriptor.k = output_level.row_width;
        descriptor.n = input_level->row_width;
        descriptor.b_off = panel_offset;
        descriptor.bias_off = -1;
        descriptor.path_weight = path->path_weight;
        panel_offset += descriptor.k * descriptor.n;
        wave.push_back(descriptor);
    }
    std::vector<Mh1GemmWave> waves;
    if (!wave.empty())
        waves.push_back(std::move(wave));
    return waves;
}

// Forward phase: one descriptor per l, paths concatenated along K. A is the
// input slab (k = W_in(l)); C is the output slab (n = W_out(l)). The raw
// parameter pack stays as-is (path-major weights), so B is the level's path
// range and the descriptor's one scalar is the level's uniform path weight.
std::vector<Mh1GemmWave> mh1_node_program_forward_gemm_waves(
    const Mh1NodeLinear& linear, bool zero_init, bool add_skip, bool finalize)
{
    Mh1GemmWave wave;
    for (const Mh1LmajorLevel& input_level : linear.input_levels) {
        const Mh1NodeLinearPath* first =
            mh1_node_program_level_path(linear, input_level.l);
        if (first == nullptr)
            continue;
        const Mh1LmajorLevel* output_level = mh1_node_program_level(
            linear.output_levels, input_level.l);
        if (output_level == nullptr)
            reject("MH1 node_program forward l-major slab has no output level");
        Mh1GemmDescriptor descriptor;
        descriptor.a_prefix = input_level.prefix_elems;
        descriptor.a_width = input_level.row_width;
        descriptor.a_within = 0;
        descriptor.c_prefix = output_level->prefix_elems;
        descriptor.c_width = output_level->row_width;
        descriptor.c_within = 0;
        descriptor.rows_per_node = input_level.rows_per_node;
        descriptor.k = input_level.row_width;
        descriptor.n = output_level->row_width;
        descriptor.b_off = linear.pack_offset + linear.weight_offset
            + first->weight_offset;
        // A linear's structural bias covers only its scalar (l=0) outputs;
        // the GEMM addresses those through the block's packed base.
        const bool bias_in_level = linear.bias_count != 0
            && input_level.l == 0;
        const int packed_base = mh1_node_program_packed_base(
            linear.output_blocks, first->output_block);
        descriptor.bias_off = bias_in_level
            ? linear.pack_offset + linear.bias_offset + packed_base
            : -1;
        descriptor.add_skip = add_skip ? 1 : 0;
        descriptor.finalize =
            finalize && (descriptor.bias_off >= 0 || add_skip) ? 1 : 0;
        descriptor.accumulate = zero_init ? 0 : 1;
        descriptor.path_weight = first->path_weight;
        wave.push_back(descriptor);
    }
    if (!zero_init && wave.empty())
        reject("MH1 node_program accumulating linear has no path");
    std::vector<Mh1GemmWave> waves;
    if (!wave.empty())
        waves.push_back(std::move(wave));
    return waves;
}

// Vectorized l-major loads require 16-byte alignment of every N*prefix base:
// official row widths are multiples of four, and the per-l prefix is a sum of
// rows_per_node*row_width products, so a width multiple of four is enough.
bool mh1_node_program_gemm_vectorizable(const Mh1GemmWave& wave)
{
    for (const Mh1GemmDescriptor& descriptor : wave)
        if (descriptor.k <= 0 || descriptor.n <= 0 || descriptor.b_off % 4 != 0
            || descriptor.k % 16 != 0 || descriptor.n % 32 != 0
            || descriptor.a_width % 4 != 0 || descriptor.c_width % 4 != 0
            || descriptor.a_prefix % 4 != 0 || descriptor.c_prefix % 4 != 0
            || descriptor.a_within % 4 != 0 || descriptor.c_within % 4 != 0)
            return false;
    return true;
}

int mh1_node_program_reverse_panel_count(const Mh1NodeProgram& contract)
{
    int count = 0;
    for (const Mh1NodeLinear* linear :
         {&contract.linear_up, &contract.linear_res, &contract.skip,
          &contract.linear_1, &contract.linear_2, &contract.product.linear})
        count += mh1_node_program_reverse_panel_elements(*linear);
    return count;
}

// Emitted inside the stage's anonymous namespace. Vector=false is the full
// scalar/tail arm; FP64 rewriting sets MH1_GEMM_VECTOR to zero, so no FP32
// load/store spelling is instantiated in a double artifact.
const char* mh1_gemm_support = R"MH1_GEMM(
#define MH1_GEMM_VECTOR 1
#define MH1_GEMM_CUBLAS 1
struct Mh1GemmDesc {
    std::int32_t a_prefix;
    std::int32_t a_width;
    std::int32_t a_within;
    std::int32_t c_prefix;
    std::int32_t c_width;
    std::int32_t c_within;
    std::int32_t rows_per_node;
    std::int32_t k;
    std::int32_t n;
    std::int32_t b_off;
    std::int32_t accumulate;
    std::int32_t bias_off;
    std::int32_t finalize;
    std::int32_t add_skip;
    Scalar path_weight;
};

// `B` is the weight/panel matrix the multiply reads. `P` is the packed
// linear-parameter array every bias and normalization term reads:
// forward binds both to `linear_parameters`; reverse binds `B` to the raw
// `prepared_reverse_weights` panels and `P` to `linear_parameters`, so
// parameter-pack offsets are never interpreted against panel weights.
template <bool Vector>
__device__ __attribute__((always_inline)) inline void mh1_whole_node_gemm(
    const Mh1GemmDesc* descriptors, const std::int32_t descriptor_count,
    const std::int32_t total_tiles, const Scalar* A, Scalar* C,
    const Scalar* B, const Scalar* P, const std::int32_t nodes,
    const Scalar* skip)
{
    constexpr std::int32_t BM = 64;
    constexpr std::int32_t BN = 32;
    constexpr std::int32_t NT = 128;
    constexpr std::int32_t TX = BN / 4;
    constexpr std::int32_t LA = BM * 4 / NT;
    constexpr std::int32_t LB = BN * 4 / NT;
    __shared__ __align__(16) Scalar As[2][16][BM + 4];
    __shared__ __align__(16) Scalar Bs[2][16][BN];
    for (std::int32_t logical_tile = static_cast<std::int32_t>(blockIdx.x);
         logical_tile < total_tiles;
         logical_tile += static_cast<std::int32_t>(gridDim.x)) {
        std::int32_t gi = 0;
        std::int32_t tile = logical_tile;
        while (gi + 1 < descriptor_count) {
            const std::int32_t rows =
                nodes * descriptors[gi].rows_per_node;
            const std::int32_t tiles =
                ((rows + BM - 1) / BM) * ((descriptors[gi].n + BN - 1) / BN);
            if (tile < tiles)
                break;
            tile -= tiles;
            ++gi;
        }
        const Mh1GemmDesc d = descriptors[gi];
        const std::int32_t rows = nodes * d.rows_per_node;
        const std::int32_t n_tiles = (d.n + BN - 1) / BN;
        const std::int32_t m0 = tile / n_tiles * BM;
        const std::int32_t n0 = (tile - tile / n_tiles * n_tiles) * BN;
        const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x) % TX;
        const std::int32_t ty = static_cast<std::int32_t>(threadIdx.x) / TX;
#if MH1_GEMM_VECTOR
        float4 ra[LA], rb[LB];
#endif
        Scalar sa[LA][4], sb[LB][4];
        auto fetch = [&](const std::int32_t k0) {
#if MH1_GEMM_VECTOR
            if constexpr (Vector) {
                for (std::int32_t i = 0; i < LA; ++i) {
                    const std::int32_t c = threadIdx.x + i * NT;
                    const std::int32_t r = m0 + c / 4;
                    ra[i] = r < rows
                        ? *reinterpret_cast<const float4*>(A
                            + static_cast<std::int64_t>(nodes) * d.a_prefix
                            + static_cast<std::int64_t>(r) * d.a_width
                            + d.a_within + k0 + c % 4 * 4)
                        : make_float4(0, 0, 0, 0);
                }
                for (std::int32_t i = 0; i < LB; ++i) {
                    const std::int32_t c = threadIdx.x + i * NT;
                    rb[i] = *reinterpret_cast<const float4*>(B + d.b_off
                        + static_cast<std::int64_t>(k0 + c / TX) * d.n
                        + n0 + c % TX * 4);
                    const Scalar b_scale = d.path_weight;
                    rb[i].x = b_scale * rb[i].x;
                    rb[i].y = b_scale * rb[i].y;
                    rb[i].z = b_scale * rb[i].z;
                    rb[i].w = b_scale * rb[i].w;
                }
            } else
#endif
            {
                for (std::int32_t i = 0; i < LA; ++i) {
                    const std::int32_t c = threadIdx.x + i * NT;
                    const std::int32_t r = m0 + c / 4;
                    for (std::int32_t lane = 0; lane < 4; ++lane) {
                        const std::int32_t k = k0 + c % 4 * 4 + lane;
                        sa[i][lane] = r < rows && k < d.k
                            ? A[static_cast<std::int64_t>(nodes) * d.a_prefix
                                + static_cast<std::int64_t>(r) * d.a_width
                                + d.a_within + k]
                            : Scalar(0);
                    }
                }
                for (std::int32_t i = 0; i < LB; ++i) {
                    const std::int32_t c = threadIdx.x + i * NT;
                    const std::int32_t k = k0 + c / TX;
                    for (std::int32_t lane = 0; lane < 4; ++lane) {
                        const std::int32_t n = n0 + c % TX * 4 + lane;
                        sb[i][lane] = k < d.k && n < d.n
                            ? d.path_weight
                                * B[d.b_off + static_cast<std::int64_t>(k) * d.n + n]
                            : Scalar(0);
                    }
                }
            }
        };
        Scalar acc[4][4] = {};
        fetch(0);
        for (std::int32_t k0 = 0; k0 < d.k; k0 += 16) {
            const std::int32_t s = k0 / 16 % 2;
            for (std::int32_t i = 0; i < LA; ++i) {
                const std::int32_t c = threadIdx.x + i * NT;
                const std::int32_t r = c / 4;
                const std::int32_t k = c % 4 * 4;
#if MH1_GEMM_VECTOR
                if constexpr (Vector) {
                    As[s][k][r] = ra[i].x;
                    As[s][k + 1][r] = ra[i].y;
                    As[s][k + 2][r] = ra[i].z;
                    As[s][k + 3][r] = ra[i].w;
                } else
#endif
                {
                    for (std::int32_t lane = 0; lane < 4; ++lane)
                        As[s][k + lane][r] = sa[i][lane];
                }
            }
            for (std::int32_t i = 0; i < LB; ++i) {
                const std::int32_t c = threadIdx.x + i * NT;
#if MH1_GEMM_VECTOR
                if constexpr (Vector) {
                    *reinterpret_cast<float4*>(&Bs[s][c / TX][c % TX * 4]) = rb[i];
                } else
#endif
                {
                    for (std::int32_t lane = 0; lane < 4; ++lane)
                        Bs[s][c / TX][c % TX * 4 + lane] = sb[i][lane];
                }
            }
            __syncthreads();
            if (k0 + 16 < d.k)
                fetch(k0 + 16);
            for (std::int32_t k = 0; k < 16 && k0 + k < d.k; ++k) {
#if MH1_GEMM_VECTOR
                if constexpr (Vector) {
                    const float4 a = *reinterpret_cast<const float4*>(&As[s][k][4 * ty]);
                    const float4 b = *reinterpret_cast<const float4*>(&Bs[s][k][4 * tx]);
                    const float av[4] = {a.x, a.y, a.z, a.w};
                    const float bv[4] = {b.x, b.y, b.z, b.w};
                    for (std::int32_t i = 0; i < 4; ++i)
                        for (std::int32_t j = 0; j < 4; ++j)
                            acc[i][j] += av[i] * bv[j];
                } else
#endif
                {
                    for (std::int32_t i = 0; i < 4; ++i)
                        for (std::int32_t j = 0; j < 4; ++j)
                            acc[i][j] += As[s][k][4 * ty + i] * Bs[s][k][4 * tx + j];
                }
            }
            __syncthreads();
        }
        for (std::int32_t i = 0; i < 4; ++i) {
            const std::int32_t r = m0 + 4 * ty + i;
            if (r >= rows)
                continue;
            const std::int64_t c_row = static_cast<std::int64_t>(nodes)
                    * d.c_prefix + static_cast<std::int64_t>(r) * d.c_width
                + d.c_within;
#if MH1_GEMM_VECTOR
            if constexpr (Vector) {
                float4 value = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                const std::int32_t column = n0 + 4 * tx;
                float4* const output = reinterpret_cast<float4*>(C + c_row + column);
                const float4 previous = d.accumulate
                    ? *output : make_float4(0, 0, 0, 0);
                const std::int32_t n = n0 + 4 * tx;
                if (d.accumulate) {
                    value.x += previous.x;
                    value.y += previous.y;
                    value.z += previous.z;
                    value.w += previous.w;
                }
                if (d.finalize) {
                    if (d.bias_off >= 0) {
                        value.x += P[d.bias_off + d.c_within + n];
                        value.y += P[d.bias_off + d.c_within + n + 1];
                        value.z += P[d.bias_off + d.c_within + n + 2];
                        value.w += P[d.bias_off + d.c_within + n + 3];
                    }
                    if (d.add_skip) {
                        const float4 extra = *reinterpret_cast<const float4*>(skip
                            + c_row + column);
                        value.x += extra.x;
                        value.y += extra.y;
                        value.z += extra.z;
                        value.w += extra.w;
                    }
                }
                *output = value;
            } else
#endif
            {
                for (std::int32_t j = 0; j < 4; ++j) {
                    const std::int32_t n = n0 + 4 * tx + j;
                    if (n >= d.n)
                        continue;
                    Scalar* const output = C + c_row + n;
                    Scalar value = acc[i][j];
                    if (d.accumulate)
                        value += *output;
                    if (d.finalize) {
                        if (d.bias_off >= 0)
                            value += P[d.bias_off + d.c_within + n];
                        if (d.add_skip)
                            value += skip[c_row + n];
                    }
                    *output = value;
                }
            }
        }
        __syncthreads();
    }
}
)MH1_GEMM";

// Native BLAS arming (FP32 only; the FP64 rewrite clears MH1_GEMM_CUBLAS).
bool mh1_node_program_blas_armed(const std::string& target)
{
#if defined(SYMMETRIX_MH1_ROCBLAS)
    return is_gfx_target(target);
#elif defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
    return stageidentity::is_cuda_target(target);
#else
    static_cast<void>(target);
    return false;
#endif
}

// Returns the phase kind the closed armed suffix set assigns: 2 = native
// SGEMM, 3 = native SGEMM + the `<phase>_epilogue` bias kernel, 1 = the SIMT
// kernel only. Forward linear_2 is kind 3 only for a wave that finalizes a
// bias (its l=0 level); a bias-free wave is a plain kind 2 product. An armed
// wave outside its kind's descriptor contract is a renderer defect, refused
// here rather than at native load.
int mh1_node_program_cublas_kind(
    const std::string& suffix, bool reverse, const Mh1GemmWave& wave,
    bool backend_armed)
{
    if (!backend_armed)
        return 1;
    const std::string base = suffix.substr(0, suffix.find("_wave"));
    int kind = 1;
    if (reverse) {
        if (base == "linear_2_gemm" || base == "linear_1_gemm"
            || base == "linear_res_gemm" || base == "linear_up_gemm")
            kind = 2;
    } else if (base == "linear_1_gemm" || base == "linear_res_gemm") {
        kind = 2;
    } else if (base == "linear_2_gemm") {
        kind = std::any_of(wave.begin(), wave.end(),
            [](const Mh1GemmDescriptor& d) { return d.finalize != 0; })
            ? 3 : 2;
    }
    if (kind == 1)
        return kind;
    bool any_finalize = false;
    for (const Mh1GemmDescriptor& d : wave) {
        if (d.add_skip || (kind == 2 && d.finalize)
            || (d.finalize && d.bias_off < 0) || d.k <= 0 || d.n <= 0
            || d.rows_per_node <= 0 || d.a_within + d.k > d.a_width
            || d.c_within + d.n > d.c_width)
            reject(
                "MH1 node_program armed cuBLAS phase '" + suffix
                + "' has a descriptor outside its kind's contract");
        any_finalize = any_finalize || d.finalize != 0;
    }
    if (kind == 3 && !any_finalize)
        reject(
            "MH1 node_program cuBLAS epilogue phase '" + suffix
            + "' has no bias finalize");
    return kind;
}

// A phase kind spelled for the device source: an armed kind falls back to
// the SIMT kernel wherever MH1_GEMM_CUBLAS is zero (the FP64 rewrite).
std::string mh1_node_program_phase_kind_spelling(int kind)
{
    if (kind < 2)
        return std::to_string(kind);
    return "(MH1_GEMM_CUBLAS ? " + std::to_string(kind) + " : 1)";
}

// Byte offset of a pointer field of the node-program launch struct, from the
// packaged ABI header the native loader and the device both use.
std::size_t mh1_node_program_field_offset(bool reverse, const std::string& field)
{
#define SYMMETRIX_MH1_FIELD(type, name) \
    if (field == #name) \
        return offsetof(type, name);
    if (reverse) {
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, interaction_adjoint)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, gated_adjoint)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, pre_gate_adjoint)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, up_adjoint)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, message_adjoint)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramReverseArgsV1, up_input_adjoint)
        SYMMETRIX_MH1_FIELD(
            SymmetrixMh1NodeProgramReverseArgsV1, prepared_reverse_weights)
    } else {
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramForwardArgsV1, messages)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramForwardArgsV1, up)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramForwardArgsV1, pre_gate)
        SYMMETRIX_MH1_FIELD(SymmetrixMh1NodeProgramForwardArgsV1, gated)
        SYMMETRIX_MH1_FIELD(
            SymmetrixMh1NodeProgramForwardArgsV1, interaction_output)
        SYMMETRIX_MH1_FIELD(
            SymmetrixMh1NodeProgramForwardArgsV1, residual_output)
        SYMMETRIX_MH1_FIELD(
            SymmetrixMh1NodeProgramForwardArgsV1, linear_parameters)
    }
#undef SYMMETRIX_MH1_FIELD
    reject("MH1 node_program cuBLAS operand '" + field
        + "' is not a bindable launch-struct field");
}

std::string mh1_node_program_gemm_kernel(
    const std::string& stage, int phase_index, const std::string& suffix,
    const Mh1GemmWave& wave, bool reverse, const char* activation,
    const char* result, int kind)
{
    const std::string stem = "symmetrix_mh1_" + stage + "_phase"
        + std::to_string(phase_index) + "_" + suffix;
    const std::string descriptor = stem + "_desc_v1";
    const std::string args_type = reverse
        ? "SymmetrixMh1NodeProgramReverseArgsV1"
        : "SymmetrixMh1NodeProgramForwardArgsV1";
    const char* const weights =
        reverse ? "prepared_reverse_weights" : "linear_parameters";
    std::ostringstream text;
    text << "extern \"C\" __device__ __constant__ Mh1GemmDesc "
         << descriptor << "[] = {\n";
    for (const Mh1GemmDescriptor& d : wave) {
        text << "    {" << d.a_prefix << ", " << d.a_width << ", "
             << d.a_within << ", " << d.c_prefix << ", " << d.c_width << ", "
             << d.c_within << ", " << d.rows_per_node << ", " << d.k << ", "
             << d.n << ", " << d.b_off << ", " << d.accumulate << ", "
             << d.bias_off << ", " << d.finalize << ", " << d.add_skip << ", "
             << mh1_node_program_scalar(d.path_weight) << "},\n";
    }
    text << "};\n"
         << "extern \"C\" __global__ void " << stem << "(\n"
         << "    const " << args_type << " args_value)\n"
         << "{\n"
         << "    const " << args_type << "* const args = &args_value;\n"
         << "    std::int32_t total_tiles = 0;\n"
         << "    for (std::int32_t index = 0; index < " << wave.size() << "; ++index)\n"
         << "        total_tiles += ((static_cast<std::int32_t>(args->num_nodes)\n"
         << "                * " << descriptor << "[index].rows_per_node + 63) / 64)\n"
         << "            * ((" << descriptor << "[index].n + 31) / 32);\n"
         << "    mh1_whole_node_gemm<"
         << (mh1_node_program_gemm_vectorizable(wave) ? "true" : "false")
         << ">(" << descriptor << ", " << wave.size() << ", total_tiles,\n"
         << "        static_cast<const Scalar*>(args->" << activation << "),\n"
         << "        static_cast<Scalar*>(args->" << result << "),\n"
         << "        static_cast<const Scalar*>(args->" << weights << "),\n"
         << "        static_cast<const Scalar*>(args->linear_parameters),\n"
         << "        static_cast<std::int32_t>(args->num_nodes),\n"
         << (reverse ? "        nullptr);\n"
                     : "        static_cast<const Scalar*>(args->skip_block));\n")
         << "}\n\n";
    if (kind < 2)
        return text.str();
    // The executor reads A, C and B from the launch struct bytes at these
    // offsets; native load checks them against the armed field table. NVRTC
    // has no offsetof, so the host ABI header's offsets are emitted literally.
    text << "extern \"C\" __device__ __constant__ int " << stem
         << "_bind_v1[3] = {"
         << mh1_node_program_field_offset(reverse, activation) << ", "
         << mh1_node_program_field_offset(reverse, result) << ", "
         << mh1_node_program_field_offset(reverse, weights) << "};\n";
    if (kind == 3) {
        // Grid-stride bias finalize after the cuBLAS product (beta follows
        // the descriptor's accumulate flag, so the product is complete).
        text << "extern \"C\" __global__ void " << stem << "_epilogue(\n"
             << "    const " << args_type << " args_value)\n"
             << "{\n"
             << "    const " << args_type << "* const args = &args_value;\n"
             << "    const std::int64_t nodes = args->num_nodes;\n"
             << "    const Scalar* const P =\n"
             << "        static_cast<const Scalar*>(args->linear_parameters);\n"
             << "    Scalar* const C = static_cast<Scalar*>(args->" << result
             << ");\n"
             << "    const std::int64_t stride =\n"
             << "        static_cast<std::int64_t>(gridDim.x) * blockDim.x;\n"
             << "    for (std::int32_t index = 0; index < " << wave.size()
             << "; ++index) {\n"
             << "        const Mh1GemmDesc d = " << descriptor << "[index];\n"
             << "        if (!d.finalize)\n"
             << "            continue;\n"
             << "        const std::int64_t total =\n"
             << "            nodes * d.rows_per_node * d.n;\n"
             << "        for (std::int64_t element =\n"
             << "                 static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
             << "                 + threadIdx.x;\n"
             << "             element < total; element += stride) {\n"
             << "            const std::int64_t row = element / d.n;\n"
             << "            const std::int32_t column =\n"
             << "                static_cast<std::int32_t>(element - row * d.n);\n"
             << "            C[nodes * d.c_prefix + row * d.c_width + d.c_within\n"
             << "                + column] += P[d.bias_off + d.c_within + column];\n"
             << "        }\n"
             << "    }\n"
             << "}\n\n";
    }
    return text.str();
}

std::string mh1_node_program_up_interlude_node_kernel(
    const std::string& stem, const std::string& suffix,
    const Mh1NodeProgram& contract, const std::string& body)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void " << stem << "_" << suffix << "(\n"
            "    const void* const layer_input,\n"
            "    const void* const linear_parameters,\n"
            "    const void* const h1_bias,\n"
            "    const void* const node_species,\n"
            "    void* const up_pointer,\n"
            "    const std::int32_t num_nodes)\n"
            "{\n"
            "    const std::int32_t nodes = num_nodes;\n"
            "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
            "    if (node >= nodes)\n"
            "        return;\n"
            "    const Scalar* const parameters =\n"
            "        static_cast<const Scalar*>(linear_parameters);\n"
            "    Scalar* const up = static_cast<Scalar*>(up_pointer);\n"
            "    const Scalar* const h1_bias_row_base = static_cast<const Scalar*>(\n"
            "        h1_bias);\n"
            "    const std::int32_t* const species =\n"
            "        static_cast<const std::int32_t*>(node_species);\n"
            "    (void)layer_input;\n"
            "    (void)h1_bias_row_base;\n"
            "    (void)species;\n"
         << body << "}\n\n";
    return text.str();
}

std::string mh1_node_program_up_interlude_gemm_kernel(
    const std::string& stem, const std::string& suffix,
    const Mh1GemmWave& wave)
{
    const std::string phase_stem = stem + "_" + suffix;
    const std::string descriptor = phase_stem + "_desc_v1";
    std::ostringstream text;
    text << "extern \"C\" __device__ __constant__ Mh1GemmDesc "
         << descriptor << "[] = {\n";
    for (const Mh1GemmDescriptor& d : wave) {
        text << "    {" << d.a_prefix << ", " << d.a_width << ", "
             << d.a_within << ", " << d.c_prefix << ", " << d.c_width << ", "
             << d.c_within << ", " << d.rows_per_node << ", " << d.k << ", "
             << d.n << ", " << d.b_off << ", " << d.accumulate << ", "
             << d.bias_off << ", " << d.finalize << ", " << d.add_skip << ", "
             << mh1_node_program_scalar(d.path_weight) << "},\n";
    }
    text << "};\n"
         << "extern \"C\" __global__ void " << phase_stem << "(\n"
            "    const void* const layer_input,\n"
            "    const void* const linear_parameters,\n"
            "    const void* const h1_bias,\n"
            "    const void* const node_species,\n"
            "    void* const up,\n"
            "    const std::int32_t num_nodes)\n"
            "{\n"
            "    (void)h1_bias;\n"
            "    (void)node_species;\n"
            "    std::int32_t total_tiles = 0;\n"
            "    for (std::int32_t index = 0; index < " << wave.size() << "; ++index)\n"
            "        total_tiles += ((num_nodes\n"
            "                * " << descriptor << "[index].rows_per_node + 63) / 64)\n"
            "            * ((" << descriptor << "[index].n + 31) / 32);\n"
         << "    mh1_whole_node_gemm<"
         << (mh1_node_program_gemm_vectorizable(wave) ? "true" : "false")
         << ">(" << descriptor << ", " << wave.size() << ", total_tiles,\n"
            "        static_cast<const Scalar*>(layer_input),\n"
            "        static_cast<Scalar*>(up),\n"
            "        static_cast<const Scalar*>(linear_parameters),\n"
            "        static_cast<const Scalar*>(linear_parameters), num_nodes,\n"
            "        nullptr);\n"
            "}\n\n";
    return text.str();
}

// The composed H1_bias reads the layer-1 up output's l = 0 block; its row
// width is that block's multiplicity and its address is the block's l-major
// slot at component 0.
int mh1_node_program_up_bias_width(const Mh1NodeLinear& linear)
{
    int l0_block = -1;
    int width = 0;
    for (std::size_t block_index = 0; block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (mh1_node_program_written(linear, static_cast<int>(block_index))
            && block.components == 1 && block.offset == 0) {
            if (l0_block != -1)
                reject("MH1 node_program linear_up declares more than one "
                    "l = 0 output block for the composed H1_bias");
            l0_block = static_cast<int>(block_index);
            width = block.multiplicity;
        }
    }
    if (l0_block == -1)
        reject("MH1 node_program linear_up declares no l = 0 output block "
            "for the composed H1_bias");
    return width;
}

// The device kernels name the node count `nodes`; the host up-interlude entry
// takes it as `num_nodes`, so the caller passes the spelling its body has.
std::string mh1_node_program_up_bias_base(
    const Mh1NodeLinear& linear, const std::string& tensor,
    const char* node_count = "nodes")
{
    int l0_block = -1;
    for (std::size_t block_index = 0; block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (mh1_node_program_written(linear, static_cast<int>(block_index))
            && block.components == 1 && block.offset == 0) {
            l0_block = static_cast<int>(block_index);
        }
    }
    if (l0_block == -1)
        reject("MH1 node_program linear_up declares no l = 0 output block "
            "for the composed H1_bias");
    const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
        linear.output_blocks, linear.output_levels, l0_block,
        "a linear_up l = 0 output block");
    return mh1_node_program_lmajor_base_m(
        slot, tensor, "node", node_count, "0");
}

std::string mh1_node_program_up_finalize_forward_block_body(
    const Mh1NodeLinear& linear, const bool add_composed_bias = false)
{
    std::string text;
    for (std::size_t block_index = 0; block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (!mh1_node_program_written(linear, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(linear, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels,
            static_cast<int>(block_index), "a linear_up output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "up", "node", "nodes", "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  linear.output_blocks, static_cast<int>(block_index)))
            + " + channel * " + components + " + component)";
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", multiplicity);
        text += "            (" + base + ")[channel] += parameters["
            + std::to_string(linear.pack_offset + linear.bias_offset)
            + " + " + parameter_index + "];\n";
        text += "        }\n";
    }
    if (add_composed_bias) {
        // M2.2: the layer-1 up interlude is `H1_weights @ M0 + H1_bias[species]`
        // on the l = 0 level only. `h1_bias` is the exported `[T][C_l0]` table;
        // its row width is that level's multiplicity.
        int l0_block = -1;
        for (std::size_t block_index = 0;
             block_index < linear.output_blocks.size(); ++block_index) {
            const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
            if (mh1_node_program_written(linear, static_cast<int>(block_index))
                && block.components == 1 && block.offset == 0) {
                if (l0_block != -1)
                    reject("MH1 node_program linear_up declares more than one "
                        "l = 0 output block for the composed H1_bias");
                l0_block = static_cast<int>(block_index);
            }
        }
        if (l0_block == -1)
            reject("MH1 node_program linear_up declares no l = 0 output block "
                "for the composed H1_bias");
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels, l0_block,
            "a linear_up l = 0 output block");
        const std::string width =
            std::to_string(linear.output_blocks[static_cast<std::size_t>(
                l0_block)].multiplicity);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "up", "node", "nodes", "0");
        text += "    {\n";
        text += "        const std::int32_t species_row = species[node];\n";
        text += "        const Scalar* const h1_bias_row =\n";
        text += "            h1_bias_row_base + static_cast<std::int64_t>(species_row) * "
            + width + ";\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", width);
        text += "            (" + base + ")[channel] += h1_bias_row[channel];\n";
        text += "        }\n";
        text += "    }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

std::string mh1_node_program_up_interlude_kernels(
    const std::string& stage, const Mh1NodeProgram& contract,
    const bool layer_zero, const bool backend_armed)
{
    const std::string stem = "symmetrix_mh1_" + stage + "_up_interlude";
    std::ostringstream text;
    std::vector<std::string> names = {"init"};
    std::vector<int> kinds = {0};
    std::vector<int> desc_counts = {0};
    text << mh1_node_program_up_interlude_node_kernel(
        stem, "init", contract,
        mh1_node_program_zero_forward_block_body(
            contract.linear_up.output_levels, "up"));
    const auto waves = mh1_node_program_forward_gemm_waves(
        contract.linear_up, true, false, false);
    for (std::size_t wave = 0; wave < waves.size(); ++wave) {
        const std::string suffix = wave == 0
            ? "gemm" : "gemm_wave" + std::to_string(wave);
        text << mh1_node_program_up_interlude_gemm_kernel(
            stem, suffix, waves[wave]);
        names.push_back(suffix);
        kinds.push_back(backend_armed ? 2 : 1);
        desc_counts.push_back(static_cast<int>(waves[wave].size()));
    }
    names.push_back("finalize");
    kinds.push_back(0);
    desc_counts.push_back(0);
    text << mh1_node_program_up_interlude_node_kernel(
        stem, "finalize", contract,
        mh1_node_program_up_finalize_forward_block_body(
            contract.linear_up, !layer_zero));
    text << "extern \"C\" __device__ __constant__ int " << stem
         << "_count_v1 = " << names.size() << ";\n"
         << "extern \"C\" __device__ __constant__ int " << stem
         << "_kind_v1[" << kinds.size() << "] = {";
    for (std::size_t index = 0; index < kinds.size(); ++index)
        text << (index == 0 ? "" : ", ")
             << mh1_node_program_phase_kind_spelling(kinds[index]);
    text << "};\n"
         << "extern \"C\" __device__ __constant__ char " << stem
         << "_names_v1[" << names.size() << "][64] = {";
    for (std::size_t index = 0; index < names.size(); ++index)
        text << (index == 0 ? "" : ", ") << '\"' << names[index] << '\"';
    text << "};\n"
         << "extern \"C\" __device__ __constant__ int " << stem
         << "_desc_count_v1[" << desc_counts.size() << "] = {";
    for (std::size_t index = 0; index < desc_counts.size(); ++index)
        text << (index == 0 ? "" : ", ") << desc_counts[index];
    text << "};\n";
    return text.str();
}

std::string mh1_node_program_forward_node_kernel(
    const std::string& stage, int phase_index, const std::string& suffix,
    const Mh1NodeProgram& contract, const std::string& body,
    bool layer_zero = true, int launch_bounds = 0)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void";
    if (launch_bounds > 0)
        text << " __launch_bounds__(" << launch_bounds << ")";
    text << " symmetrix_mh1_" << stage << "_phase"
         << phase_index << "_" << suffix << "(\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_tensors(contract, false, layer_zero)
         << body << "}\n\n";
    return text.str();
}

std::string mh1_node_program_forward_phase_kernels(
    const std::string& stage, const Mh1NodeProgram& contract,
    bool layer_zero, bool backend_armed, bool factored = false)
{
    std::ostringstream text;
    std::vector<std::string> phase_suffixes;
    std::vector<int> phase_kinds;
    std::vector<int> phase_desc_counts;
    std::vector<int> phase_threads;
    const auto append_node = [&](const std::string& suffix,
                                 const std::string& body,
                                 int threads = mh1_node_program_launch_threads) {
        const int index = static_cast<int>(phase_suffixes.size());
        text << mh1_node_program_forward_node_kernel(
            stage, index, suffix, contract, body, layer_zero, threads);
        phase_suffixes.push_back(suffix);
        phase_kinds.push_back(0);
        phase_desc_counts.push_back(0);
        phase_threads.push_back(threads);
    };
    const auto append_gemm = [&](const std::string& suffix,
                                 const Mh1NodeLinear& linear, bool zero_init,
                                 bool add_skip, bool finalize,
                                 const char* activation, const char* result) {
        const auto waves = mh1_node_program_forward_gemm_waves(
            linear, zero_init, add_skip, finalize);
        for (std::size_t wave = 0; wave < waves.size(); ++wave) {
            const int index = static_cast<int>(phase_suffixes.size());
            const std::string wave_suffix = wave == 0
                ? suffix : suffix + "_wave" + std::to_string(wave);
            const int kind = mh1_node_program_cublas_kind(
                wave_suffix, false, waves[wave], backend_armed);
            text << mh1_node_program_gemm_kernel(
                stage, index, wave_suffix, waves[wave], false, activation, result,
                kind);
            phase_suffixes.push_back(wave_suffix);
            phase_kinds.push_back(kind);
            phase_desc_counts.push_back(
                static_cast<int>(waves[wave].size()));
            phase_threads.push_back(mh1_node_program_launch_threads);
        }
    };

    // linear_1 first. Layer 0 keeps only the bare whole-node product in
    // pre_gate and the gate rebuilds the scaled, biased, residual-carrying
    // value in registers, so no seam-finalize phase runs there; layer 1 keeps
    // its residual GEMM, which now owns a row of its own, and the same
    // register gate (it stores the scaled row back for the reverse).
    const int gate_threads = 32 * ((std::min(
        1024, std::max(mh1_node_program_launch_threads,
            static_cast<int>(contract.product.channels))) + 31) / 32);
    if (!factored)
        append_gemm("linear_1_gemm", contract.linear_1, true, false, false,
            "messages", "pre_gate");
    if (layer_zero) {
        append_node("gate",
            "    mh1_node_program_gate_forward_register(\n"
            "        args, pre_gate, gated, node, nodes, density, linear_parameters);\n",
            gate_threads);
    } else {
        append_gemm("linear_res_gemm", contract.linear_res, true, false,
            false, "up", "residual_output");
        append_node("gate",
            "    mh1_node_program_gate_forward_register(\n"
            "        args, pre_gate, gated, node, nodes, density, linear_parameters);\n",
            gate_threads);
    }
    append_gemm("linear_2_gemm", contract.linear_2, true, false, true,
        "gated", "interaction_output");
    append_node("product_contract",
        "    mh1_node_program_product_contract_forward(\n"
        "        interaction_output, product_weights,\n"
        "        layer_output, node, nodes, species);\n",
        static_cast<int>(contract.product.channels));

    const std::string metadata_stem = "symmetrix_mh1_" + stage;
    text << "extern \"C\" __device__ __constant__ int "
         << metadata_stem << "_phase_count_v1 = " << phase_suffixes.size()
         << ";\n"
         << "extern \"C\" __device__ __constant__ int " << metadata_stem
         << "_phase_kind_v1[" << phase_kinds.size() << "] = {";
    for (std::size_t index = 0; index < phase_kinds.size(); ++index)
        text << (index == 0 ? "" : ", ")
             << mh1_node_program_phase_kind_spelling(phase_kinds[index]);
    text << "};\n"
         << "extern \"C\" __device__ __constant__ char " << metadata_stem
         << "_phase_names_v1[" << phase_suffixes.size() << "][64] = {";
    for (std::size_t index = 0; index < phase_suffixes.size(); ++index)
        text << (index == 0 ? "" : ", ") << '\"' << phase_suffixes[index] << '\"';
    text << "};\n"
         << "extern \"C\" __device__ __constant__ int " << metadata_stem
         << "_phase_desc_count_v1[" << phase_desc_counts.size() << "] = {";
    for (std::size_t index = 0; index < phase_desc_counts.size(); ++index)
        text << (index == 0 ? "" : ", ") << phase_desc_counts[index];
    text << "};\n"
         << "extern \"C\" __device__ __constant__ int " << metadata_stem
         << "_phase_threads_v1[" << phase_threads.size() << "] = {";
    for (std::size_t index = 0; index < phase_threads.size(); ++index)
        text << (index == 0 ? "" : ", ") << phase_threads[index];
    text << "};\n\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Task 3d: the device tile twin of the staged h forward.
//
// The untiled device entry and its phase family are emitted byte-for-byte as
// before (R4/R15). A tiled packet is dispatched to a separate `_tile` family:
// one whole-node tile entry plus a tile phase sequence under
// `<stage>_tile`. Every tile kernel calls `_tile` twins of the block helpers
// that take the input and output l-major row pairs separately, because a tile
// addresses the resident tensors at its first row with the full node count as
// the prefix stride while the tile scratch starts at row 0 with the tile's row
// count. Nothing here is reached by the untiled entry.
// ---------------------------------------------------------------------------

// `tensor + stride*prefix + (node + first)*extent + within`, the tile's
// block-parallel zero-init for one tensor.
std::string mh1_node_program_block_zero_loop_tile(
    const std::vector<Mh1LmajorLevel>& levels, const std::string& tensor,
    const std::string& node, const std::string& nodes,
    const std::string& indent)
{
    std::string text;
    for (const Mh1LmajorLevel& level : levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += indent + "    " + tensor + "[static_cast<std::int64_t>("
            + nodes + ") * " + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(" + node + ") * "
            + std::to_string(extent) + " + index] = Scalar(0);\n";
        text += indent + "}\n";
    }
    return text;
}

// The linear forward body's tile twin: the same statements as the untiled
// body, with the input and output addressed through their own row pairs.
std::string mh1_node_program_linear_forward_block_body_tile(
    const Mh1NodeLinear& linear, bool add_bias = true)
{
    std::string text;
    text += mh1_node_program_block_zero_loop_tile(
        linear.output_levels, "output", "node + output_first",
        "output_stride", "    ");
    text += "    __syncthreads();\n";
    for (const Mh1LmajorLevel& level : linear.output_levels) {
        for (int block_index : level.blocks) {
            const Mh1NodeLinearBlock& block =
                linear.output_blocks[static_cast<std::size_t>(block_index)];
            const Mh1LmajorSlot output_slot = mh1_node_program_lmajor_block_slot(
                linear.output_blocks, linear.output_levels, block_index,
                "a linear output block");
            const std::string output_base = mh1_node_program_lmajor_base_m(
                output_slot, "output", "node + output_first", "output_stride",
                "component");
            bool has_path = false;
            for (const Mh1NodeLinearPath& path : linear.paths)
                if (path.output_block == block_index
                    && linear.input_blocks[static_cast<std::size_t>(
                           path.input_block)]
                           .l == level.l)
                    has_path = true;
            if (!has_path)
                continue;
            text += "    for (std::int32_t component = 0; component < "
                + std::to_string(level.rows_per_node) + "; ++component) {\n";
            text += mh1_node_program_block_loop_header(
                "        ", "channel", std::to_string(block.multiplicity));
            text += "            Scalar value = Scalar(0);\n";
            for (const Mh1NodeLinearPath& path : linear.paths) {
                if (path.output_block != block_index)
                    continue;
                if (linear.input_blocks[static_cast<std::size_t>(
                        path.input_block)]
                        .l != level.l)
                    continue;
                const Mh1LmajorSlot input_slot =
                    mh1_node_program_lmajor_block_slot(
                        linear.input_blocks, linear.input_levels,
                        path.input_block, "a linear input block");
                const std::string input_base = mh1_node_program_lmajor_base_m(
                    input_slot, "input", "node + input_first", "input_stride",
                    "component");
                text += "            for (std::int32_t source = 0; source < "
                    + std::to_string(path.input_multiplicity) + "; ++source)\n";
                text += "                value += "
                    + mh1_node_program_scalar(path.path_weight)
                    + " * parameters["
                    + std::to_string(linear.weight_offset + path.weight_offset)
                    + " + source * " + std::to_string(path.output_multiplicity)
                    + " + channel]\n";
                text += "                    * (" + input_base + ")[source];\n";
            }
            text += "            (" + output_base + ")[channel] += value;\n";
            text += "        }\n";
            text += "    }\n";
        }
    }
    for (std::size_t block_index = 0;
         add_bias && block_index < linear.output_blocks.size();
         ++block_index) {
        const Mh1NodeLinearBlock& block = linear.output_blocks[block_index];
        if (!mh1_node_program_written(linear, static_cast<int>(block_index))
            || !mh1_node_program_block_has_bias(linear, block))
            continue;
        const Mh1LmajorSlot slot = mh1_node_program_lmajor_block_slot(
            linear.output_blocks, linear.output_levels,
            static_cast<int>(block_index), "a linear output block");
        const std::string multiplicity = std::to_string(block.multiplicity);
        const std::string components = std::to_string(block.components);
        const std::string base = mh1_node_program_lmajor_base_m(
            slot, "output", "node + output_first", "output_stride",
            "component");
        const std::string parameter_index =
            "std::int32_t("
            + std::to_string(mh1_node_program_packed_base(
                  linear.output_blocks, static_cast<int>(block_index)))
            + " + channel * " + components + " + component)";
        text += "    for (std::int32_t component = 0; component < "
            + std::to_string(slot.rows_per_node) + "; ++component)\n";
        text += mh1_node_program_block_loop_header(
            "        ", "channel", multiplicity);
        text += "            (" + base + ")[channel] += parameters["
            + std::to_string(linear.bias_offset) + " + " + parameter_index
            + "];\n";
        text += "        }\n";
    }
    text += "    __syncthreads();\n";
    return text;
}

std::string mh1_node_program_linear_forward_block_helper_tile(
    const Mh1NodeLinear& linear, const std::string& name,
    const std::string& qualifier, bool add_bias = true)
{
    return qualifier + "void mh1_node_program_" + name + "_forward_tile(\n"
        "    const Scalar* input,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride,\n"
        "    const Scalar* parameters,\n"
        "    Scalar* output,\n"
        "    std::int64_t output_first,\n"
        "    std::int64_t output_stride,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes)\n"
        "{\n"
        + mh1_node_program_linear_forward_block_body_tile(linear, add_bias)
        + "}\n\n";
}

std::string mh1_node_program_product_forward_block_helper_tile(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_forward_tile(\n"
        "    const Scalar* input,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* output,\n"
        "    std::int64_t output_first,\n"
        "    std::int64_t output_stride,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species)\n"
        "{\n"
        + mh1_node_program_product_tree_forward_body(
              product, tree, Mh1ProductTreeChannel::BlockStride,
              "input", "output", "    ", "node + input_first", "input_stride",
              "node + output_first", "output_stride")
        + "}\n\n";
}

std::string mh1_node_program_product_contract_forward_block_helper_tile(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_contract_forward_tile(\n"
        "    const Scalar* input,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* output,\n"
        "    std::int64_t output_first,\n"
        "    std::int64_t output_stride,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species)\n"
        "{\n"
        + mh1_node_program_product_tree_forward_body(
              product, tree, Mh1ProductTreeChannel::PerThread,
              "input", "output", "    ", "node + input_first", "input_stride",
              "node + output_first", "output_stride")
        + "}\n\n";
}

// The tile helper set, emitted beside the untiled device helpers. The gate
// twin is the renderer's existing `_tile` variant; it is emitted after the
// untiled gate helper so layer 1's rounding barrier is already defined.
std::string mh1_node_program_device_tile_helpers(
    const Mh1NodeProgram& contract, const bool layer_zero,
    const std::string& qualifier)
{
    std::string text;
    text += mh1_node_program_linear_forward_block_helper_tile(
        contract.linear_1, "linear_1", qualifier, false);
    if (!layer_zero)
        text += mh1_node_program_linear_forward_block_helper_tile(
            contract.linear_res, "linear_res", qualifier, false);
    text += mh1_node_program_linear_forward_block_helper_tile(
        contract.linear_2, "linear_2", qualifier, true);
    text += mh1_node_program_product_forward_block_helper_tile(
        contract.product, contract.product_tree, qualifier);
    text += mh1_node_program_product_contract_forward_block_helper_tile(
        contract.product, contract.product_tree, qualifier);
    text += mh1_node_program_gate_forward_register_helper(
        contract, qualifier, false, layer_zero, true);
    return text;
}

// The tile kernel's l-major layout locals. `node` is the tile row and `nodes`
// the tile's row count; the resident tensors are addressed at
// `node + tile_first` with `tile_node_stride` (the full node count) and the
// tile-local tensors at `node` with `nodes`.
std::string mh1_node_program_device_tile_tensors(
    const Mh1NodeProgram& contract, const bool layer_zero)
{
    const auto read = [](const char* pointer, const char* name) {
        return "    const Scalar* const " + std::string(name)
            + " =\n        static_cast<const Scalar*>(args->" + pointer
            + ");\n";
    };
    const auto write = [](const char* pointer, const char* name) {
        return "    Scalar* const " + std::string(name)
            + " =\n        static_cast<Scalar*>(args->" + pointer + ");\n";
    };
    std::string text =
        "    const std::int64_t tile_first = args->tile_first;\n"
        "    const std::int64_t resident_stride =\n"
        "        args->tile_node_stride != 0\n"
        "        ? args->tile_node_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n"
        "    const std::int64_t seam_first =\n"
        "        (args->tile_resident & 1u) != 0 ? tile_first : 0;\n"
        "    const std::int64_t seam_stride =\n"
        "        (args->tile_resident & 1u) != 0 ? resident_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n"
        "    const std::int64_t interaction_first =\n"
        "        (args->tile_resident & 2u) != 0 ? tile_first : 0;\n"
        "    const std::int64_t interaction_stride =\n"
        "        (args->tile_resident & 2u) != 0 ? resident_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n";
    text += read("layer_input", "layer_input");
    text += read("messages", "messages");
    text += read("up", "up");
    text += "    const Scalar density =\n"
            "        static_cast<const Scalar*>(args->node_density)[node];\n";
    text += write("pre_gate", "pre_gate");
    text += write("gated", "gated");
    text += write("interaction_output", "interaction_output");
    text += write("layer_output", "layer_output");
    text += read("product_weights", "product_weights");
    text += "    const std::int32_t species =\n"
            "        static_cast<const std::int32_t*>(args->node_species)[node];\n";
    return text;
}

// One tile row's whole-node forward body (the tile twin of
// `mh1_node_program_node_block_forward_body`).
std::string mh1_node_program_node_block_forward_body_tile(
    const Mh1NodeProgram& contract, const bool layer_zero)
{
    std::string text;
    if (layer_zero) {
        text += "        mh1_node_program_linear_1_forward_tile(\n"
                "            messages, tile_first, resident_stride,\n"
                "            linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ",\n            pre_gate, seam_first, seam_stride, node, nodes);\n"
                "        mh1_node_program_gate_forward_register_tile(\n"
                "            args, pre_gate, gated, node, nodes, density,\n"
                "            linear_parameters);\n";
    } else {
        text += "        Scalar* const residual_output =\n"
                "            static_cast<Scalar*>(args->residual_output);\n"
                "        mh1_node_program_linear_1_forward_tile(\n"
                "            messages, tile_first, resident_stride,\n"
                "            linear_parameters + "
            + std::to_string(contract.linear_1.pack_offset)
            + ",\n            pre_gate, seam_first, seam_stride, node, nodes);\n"
                "        mh1_node_program_linear_res_forward_tile(\n"
                "            up, tile_first, resident_stride,\n"
                "            linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n            residual_output, 0,\n"
                "            static_cast<std::int64_t>(nodes), node, nodes);\n"
                "        mh1_node_program_gate_forward_register_tile(\n"
                "            args, pre_gate, gated, node, nodes, density,\n"
                "            linear_parameters);\n";
    }
    text += "        mh1_node_program_linear_2_forward_tile(\n"
            "            gated, 0, static_cast<std::int64_t>(nodes),\n"
            "            linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n            interaction_output, interaction_first,\n"
            "            interaction_stride, node, nodes);\n"
            "        mh1_node_program_product_contract_forward_tile(\n"
            "            interaction_output, interaction_first,\n"
            "            interaction_stride, product_weights,\n"
            "            layer_output, tile_first, resident_stride,\n"
            "            node, nodes, species);\n";
    return text;
}

// One tile phase's node kernel (the twin of
// `mh1_node_program_forward_node_kernel`): the same preamble, the tile layout
// locals, and the phase body.
std::string mh1_node_program_forward_tile_node_kernel(
    const std::string& stem, int phase_index, const std::string& suffix,
    const Mh1NodeProgram& contract, const std::string& body,
    bool layer_zero, int launch_bounds = 0)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void";
    if (launch_bounds > 0)
        text << " __launch_bounds__(" << launch_bounds << ")";
    text << " " << stem << "_phase" << phase_index << "_" << suffix << "(\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_tile_tensors(contract, layer_zero)
         << body << "}\n\n";
    return text.str();
}

// The renderer-side row layout of one GEMM operand field under a tile packet.
// A resident tensor keeps the packet's first row and full node stride; the
// two policy-retained seam tensors switch on their `tile_resident` bit; every
// other l-major tensor is tile scratch.
void mh1_node_program_tile_operand_layout(
    const std::string& field, std::string& first, std::string& nodes)
{
    if (field == "pre_gate" || field == "interaction_output") {
        const char* bit = field == "pre_gate" ? "1u" : "2u";
        first = std::string("((args->tile_resident & ")
            + bit + ") != 0u ? args->tile_first : 0)";
        nodes = std::string("((args->tile_resident & ") + bit + ") != 0u\n"
            "        ? args->tile_node_stride\n"
            "        : static_cast<std::int64_t>(args->num_nodes))";
        return;
    }
    if (field == "gated" || field == "contracted" || field == "residual_output"
        || field == "skip_block") {
        first = "0";
        nodes = "static_cast<std::int64_t>(args->num_nodes)";
        return;
    }
    first = "args->tile_first";
    nodes = "args->tile_node_stride";
}

// One tile GEMM phase: the in-artifact SIMT reference (kind 1 outside an armed
// build) reading the untiled phase's descriptor constant. When the build is
// armed the executor runs the same descriptors through the native BLAS with
// the tile's row pairs and never launches this kernel; it is still resolved
// and compiled like every other phase.
std::string mh1_node_program_gemm_kernel_tile(
    const std::string& tile_stem, const std::string& untiled_stem,
    int phase_index, const std::string& suffix, const Mh1GemmWave& wave,
    const char* activation, const char* result, int kind)
{
    const std::string name = tile_stem + "_phase"
        + std::to_string(phase_index) + "_" + suffix;
    const std::string descriptor = untiled_stem + "_phase"
        + std::to_string(phase_index) + "_" + suffix + "_desc_v1";
    std::string a_first;
    std::string a_nodes;
    std::string c_first;
    std::string c_nodes;
    mh1_node_program_tile_operand_layout(activation, a_first, a_nodes);
    mh1_node_program_tile_operand_layout(result, c_first, c_nodes);
    std::ostringstream text;
    text << "extern \"C\" __global__ void " << name << "(\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1* const args = &args_value;\n"
         << "    const std::int64_t nodes = args->num_nodes;\n"
         << "    const Scalar* const A =\n"
         << "        static_cast<const Scalar*>(args->" << activation << ");\n"
         << "    Scalar* const C =\n"
         << "        static_cast<Scalar*>(args->" << result << ");\n"
         << "    const Scalar* const B =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << "    const Scalar* const P =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << "    const Scalar* const skip =\n"
         << "        static_cast<const Scalar*>(args->skip_block);\n"
         << "    const std::int64_t a_first = " << a_first << ";\n"
         << "    const std::int64_t a_nodes = " << a_nodes << ";\n"
         << "    const std::int64_t c_first = " << c_first << ";\n"
         << "    const std::int64_t c_nodes = " << c_nodes << ";\n"
         << "    const std::int64_t stride =\n"
         << "        static_cast<std::int64_t>(gridDim.x) * blockDim.x;\n"
         << "    for (std::int32_t index = 0; index < " << wave.size()
         << "; ++index) {\n"
         << "        const Mh1GemmDesc d = " << descriptor << "[index];\n"
         << "        const std::int64_t rows = nodes * d.rows_per_node;\n"
         << "        const std::int64_t total = rows * d.n;\n"
         << "        for (std::int64_t element =\n"
         << "                 static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
         << "                 + threadIdx.x;\n"
         << "             element < total; element += stride) {\n"
         << "            const std::int64_t row = element / d.n;\n"
         << "            const std::int32_t column =\n"
         << "                static_cast<std::int32_t>(element - row * d.n);\n"
         << "            Scalar value = Scalar(0);\n"
         << "            for (std::int32_t k = 0; k < d.k; ++k)\n"
         << "                value += A[a_nodes * d.a_prefix\n"
         << "                        + (a_first * d.rows_per_node + row) * d.a_width\n"
         << "                        + d.a_within + k]\n"
         << "                    * (d.path_weight * B[d.b_off\n"
         << "                        + static_cast<std::int64_t>(k) * d.n + column]);\n"
         << "            const std::int64_t offset = c_nodes * d.c_prefix\n"
         << "                + (c_first * d.rows_per_node + row) * d.c_width\n"
         << "                + d.c_within + column;\n"
         << "            if (d.accumulate)\n"
         << "                value += C[offset];\n"
         << "            if (d.finalize) {\n"
         << "                if (d.bias_off >= 0)\n"
         << "                    value += P[d.bias_off + d.c_within + column];\n"
         << "                if (d.add_skip)\n"
         << "                    value += skip[offset];\n"
         << "            }\n"
         << "            C[offset] = value;\n"
         << "        }\n"
         << "    }\n"
         << "}\n\n";
    if (kind != 3)
        return text.str();
    text << "extern \"C\" __global__ void " << name << "_epilogue(\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1* const args = &args_value;\n"
         << "    const std::int64_t nodes = args->num_nodes;\n"
         << "    const Scalar* const P =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << "    Scalar* const C =\n"
         << "        static_cast<Scalar*>(args->" << result << ");\n"
         << "    const std::int64_t c_first = " << c_first << ";\n"
         << "    const std::int64_t c_nodes = " << c_nodes << ";\n"
         << "    const std::int64_t stride =\n"
         << "        static_cast<std::int64_t>(gridDim.x) * blockDim.x;\n"
         << "    for (std::int32_t index = 0; index < " << wave.size()
         << "; ++index) {\n"
         << "        const Mh1GemmDesc d = " << descriptor << "[index];\n"
         << "        if (!d.finalize)\n"
         << "            continue;\n"
         << "        const std::int64_t total = nodes * d.rows_per_node * d.n;\n"
         << "        for (std::int64_t element =\n"
         << "                 static_cast<std::int64_t>(blockIdx.x) * blockDim.x\n"
         << "                 + threadIdx.x;\n"
         << "             element < total; element += stride) {\n"
         << "            const std::int64_t row = element / d.n;\n"
         << "            const std::int32_t column =\n"
         << "                static_cast<std::int32_t>(element - row * d.n);\n"
         << "            C[c_nodes * d.c_prefix\n"
         << "                + (c_first * d.rows_per_node + row) * d.c_width\n"
         << "                + d.c_within + column]\n"
         << "                += P[d.bias_off + d.c_within + column];\n"
         << "        }\n"
         << "    }\n"
         << "}\n\n";
    return text.str();
}

// The whole-node tile entry and the tile phase family. Emitted after the
// untiled legacy phase family, whose descriptor constants the tile GEMM
// phases read; the tile family's phase order and kinds are the untiled
// family's, so the loader can index them in lockstep.
std::string mh1_node_program_forward_tile_entries(
    const std::string& stage, const Mh1NodeProgram& contract,
    const bool layer_zero, const bool backend_armed,
    const std::string& qualifier)
{
    const std::string tile_stem = "symmetrix_mh1_" + stage + "_tile";
    const std::string untiled_stem = "symmetrix_mh1_" + stage;
    std::ostringstream text;
    // The tile helpers live in their own namespace block, beside the entries
    // that call them: the untiled helper namespace above stays byte-identical
    // (R4/R15), so the artifact's existing text and every test that inspects
    // it are untouched.
    text << "namespace {\n\n"
         << mh1_node_program_device_tile_helpers(contract, layer_zero, qualifier)
         << "\n} // namespace\n\n";
    text << "extern \"C\" __global__ void " << tile_stem << "(\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramForwardArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes =\n"
         << "        static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node =\n"
         << "        static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_tile_tensors(contract, layer_zero)
         << mh1_node_program_node_block_forward_body_tile(
                contract, layer_zero)
         << "}\n\n";

    std::vector<std::string> phase_suffixes;
    std::vector<int> phase_kinds;
    std::vector<int> phase_threads;
    const auto append_node = [&](const std::string& suffix,
                                 const std::string& body,
                                 int threads = mh1_node_program_launch_threads) {
        const int index = static_cast<int>(phase_suffixes.size());
        text << mh1_node_program_forward_tile_node_kernel(
            tile_stem, index, suffix, contract, body, layer_zero, threads);
        phase_suffixes.push_back(suffix);
        phase_kinds.push_back(0);
        phase_threads.push_back(threads);
    };
    const auto append_gemm = [&](const std::string& suffix,
                                 const Mh1NodeLinear& linear, bool zero_init,
                                 bool add_skip, bool finalize,
                                 const char* activation, const char* result) {
        const auto waves = mh1_node_program_forward_gemm_waves(
            linear, zero_init, add_skip, finalize);
        for (std::size_t wave = 0; wave < waves.size(); ++wave) {
            const int index = static_cast<int>(phase_suffixes.size());
            const std::string wave_suffix = wave == 0
                ? suffix : suffix + "_wave" + std::to_string(wave);
            const int kind = mh1_node_program_cublas_kind(
                wave_suffix, false, waves[wave], backend_armed);
            text << mh1_node_program_gemm_kernel_tile(
                tile_stem, untiled_stem, index, wave_suffix, waves[wave],
                activation, result, kind);
            phase_suffixes.push_back(wave_suffix);
            phase_kinds.push_back(kind);
            phase_threads.push_back(mh1_node_program_launch_threads);
        }
    };

    append_gemm("linear_1_gemm", contract.linear_1, true, false, false,
        "messages", "pre_gate");
    const std::string gate_body =
        "    mh1_node_program_gate_forward_register_tile(\n"
        "        args, pre_gate, gated, node, nodes, density, linear_parameters);\n";
    if (layer_zero) {
        append_node("gate", gate_body);
    } else {
        append_gemm("linear_res_gemm", contract.linear_res, true, false,
            false, "up", "residual_output");
        append_node("gate", gate_body);
    }
    append_gemm("linear_2_gemm", contract.linear_2, true, false, true,
        "gated", "interaction_output");
    append_node("product_contract",
        "    mh1_node_program_product_contract_forward_tile(\n"
        "        interaction_output, interaction_first, interaction_stride,\n"
        "        product_weights, layer_output, tile_first, resident_stride,\n"
        "        node, nodes, species);\n",
        static_cast<int>(contract.product.channels));

    text << "extern \"C\" __device__ __constant__ int "
         << tile_stem << "_phase_count_v1 = " << phase_suffixes.size()
         << ";\n"
         << "extern \"C\" __device__ __constant__ int " << tile_stem
         << "_phase_kind_v1[" << phase_kinds.size() << "] = {";
    for (std::size_t index = 0; index < phase_kinds.size(); ++index)
        text << (index == 0 ? "" : ", ")
             << mh1_node_program_phase_kind_spelling(phase_kinds[index]);
    text << "};\n"
         << "extern \"C\" __device__ __constant__ char " << tile_stem
         << "_phase_names_v1[" << phase_suffixes.size() << "][64] = {";
    for (std::size_t index = 0; index < phase_suffixes.size(); ++index)
        text << (index == 0 ? "" : ", ") << '\"'
             << phase_suffixes[index] << '\"';
    text << "};\n"
         << "extern \"C\" __device__ __constant__ int " << tile_stem
         << "_phase_threads_v1[" << phase_threads.size() << "] = {";
    for (std::size_t index = 0; index < phase_threads.size(); ++index)
        text << (index == 0 ? "" : ", ") << phase_threads[index];
    text << "};\n\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Task 4d: the device tile twin of the staged h reverse.
//
// The untiled reverse entry, its phase family and every untiled helper are
// emitted byte-for-byte as before (R4/R15). A tiled packet is dispatched to a
// separate `_tile` family: resident full-N tensors are addressed at the tile's
// first row with the full node count as the prefix stride (R11), tile scratch
// tensors at row 0 with the tile's row count, and the boundary adjoints the
// still-untiled fold and r reverse consume are gathered into the full-N arenas
// by a final block-parallel phase. A tiled packet whose seam tensor is not
// retained replays the forward row with the same tile helpers the forward
// artifact uses. Nothing here is reached by the untiled entry.
// ---------------------------------------------------------------------------

// The tile kernel's l-major layout locals and tensor pointers. `node` is the
// tile row and `nodes` the tile's row count; the resident tensors are
// addressed at `node + tile_first` with `tile_node_stride` (the full node
// count), while the tile scratch tensors use row 0 and `nodes`.
std::string mh1_node_program_device_reverse_tile_tensors(
    const Mh1NodeProgram& contract, bool layer_zero)
{
    const auto read = [](const char* pointer, const char* name) {
        return "    const Scalar* const " + std::string(name)
            + " =\n        static_cast<const Scalar*>(args->" + pointer
            + ");\n";
    };
    const auto write = [](const char* pointer, const char* name) {
        return "    Scalar* const " + std::string(name)
            + " =\n        static_cast<Scalar*>(args->" + pointer + ");\n";
    };
    std::string text =
        "    const std::int64_t tile_first = args->tile_first;\n"
        "    const std::int64_t resident_stride =\n"
        "        args->tile_node_stride != 0\n"
        "        ? args->tile_node_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n"
        "    const std::int64_t pre_gate_first =\n"
        "        (args->tile_resident & 1u) != 0u ? tile_first : 0;\n"
        "    const std::int64_t pre_gate_stride =\n"
        "        (args->tile_resident & 1u) != 0u ? resident_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n"
        "    const std::int64_t interaction_first =\n"
        "        (args->tile_resident & 2u) != 0u ? tile_first : 0;\n"
        "    const std::int64_t interaction_stride =\n"
        "        (args->tile_resident & 2u) != 0u ? resident_stride\n"
        "        : static_cast<std::int64_t>(nodes);\n";
    text += read("layer_output_adjoint", "output_adjoint");
    text += read("messages", "messages");
    text += "    const Scalar density =\n"
            "        static_cast<const Scalar*>(args->node_density)[node];\n";
    text += read("retained_pre_gate", "retained_pre_gate_row");
    text += "    const Scalar* const pre_gate_row =\n"
            "        (args->tile_resident & 1u) != 0u ? retained_pre_gate_row\n"
            "        : static_cast<const Scalar*>(args->tile_pre_gate);\n";
    text += read("retained_interaction_output", "retained_interaction_row");
    text += "    const Scalar* const interaction_row =\n"
            "        (args->tile_resident & 2u) != 0u\n"
            "        ? retained_interaction_row\n"
            "        : static_cast<const Scalar*>(args->tile_interaction_output);\n";
    text += read("product_weights", "product_weights");
    text += "    const std::int32_t species =\n"
            "        static_cast<const std::int32_t*>(args->node_species)[node];\n";
    text += read("up", "up_row");
    if (!layer_zero)
        text += write("up_adjoint", "up_adjoint_row");
    text += write("interaction_adjoint", "interaction_adjoint");
    text += write("gated_adjoint", "gated_adjoint");
    text += write("pre_gate_adjoint", "pre_gate_adjoint");
    text += write("message_adjoint", "message_adjoint");
    text += write("density_adjoint", "density_adjoint");
    if (!layer_zero) {
        text += write("previous_layer_adjoint", "previous");
        text += write("up_input_adjoint", "up_input_adjoint");
    }
    // The seam replay's destinations. They are null when the matching
    // `tile_resident` bit is set; the replay body is guarded by that bit.
    text += "    Scalar* const pre_gate_tile =\n"
            "        static_cast<Scalar*>(args->tile_pre_gate);\n"
            "    Scalar* const gated = static_cast<Scalar*>(args->gated);\n"
            "    Scalar* const residual_tile =\n"
            "        static_cast<Scalar*>(args->tile_residual_output);\n";
    text += write("full_message_adjoint", "full_message");
    text += write("full_density_adjoint", "full_density");
    if (!layer_zero)
        text += write("full_previous_layer_adjoint", "full_previous");
    return text;
}

// The conditional seam replay, shared by the product phase and the whole-node
// tile entry. A retained `pre_gate` implies a retained `interaction_output`
// (the packet validator has no other combination), so one bit decides both
// replays; a `retained_interaction_output` without `pre_gate` still needs the
// gated row and therefore the pre-gate replay.
std::string mh1_node_program_reverse_tile_replay_body(
    const Mh1NodeProgram& contract, bool layer_zero)
{
    std::string text;
    text += "        if ((args->tile_resident & 1u) == 0u) {\n";
    text += "            mh1_node_program_linear_1_forward_tile(\n"
            "                messages, tile_first, resident_stride,\n"
            "                linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ",\n                pre_gate_tile, 0,\n"
            "                static_cast<std::int64_t>(nodes), node, nodes);\n";
    if (!layer_zero)
        text += "            mh1_node_program_linear_res_forward_tile(\n"
                "                up_row, tile_first, resident_stride,\n"
                "                linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n                residual_tile, 0,\n"
                "                static_cast<std::int64_t>(nodes), node, nodes);\n";
    text += "            mh1_node_program_gate_recompute(\n"
            "                args, "
        + std::string(layer_zero ? "nullptr" : "residual_tile")
        + ",\n                pre_gate_tile, gated, node, nodes, density,\n"
            "                linear_parameters);\n";
    text += "            if ((args->tile_resident & 2u) == 0u)\n"
            "                mh1_node_program_linear_2_forward_tile(\n"
            "                    gated, 0, static_cast<std::int64_t>(nodes),\n"
            "                    linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n                    static_cast<Scalar*>(args->tile_interaction_output),\n"
            "                    0, static_cast<std::int64_t>(nodes), node, nodes);\n";
    text += "        }\n";
    return text;
}

// The reverse product over an explicit input and output row pair.
std::string mh1_node_program_product_reverse_contract_tile_helper(
    const Mh1NodeProduct& product, const Mh1ProductTree& tree,
    const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_product_reverse_contract_tile(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    const Scalar* product_weights,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    std::int32_t species,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride,\n"
        "    std::int64_t output_first,\n"
        "    std::int64_t output_stride)\n"
        "{\n"
        + mh1_node_program_product_tree_reverse_body(
              product, tree, Mh1ProductTreeChannel::BlockStride, "input",
              "output_adjoint", "input_adjoint", "    ",
              "node + input_first", "input_stride", "node + output_first",
              "output_stride")
        + "}\n\n";
}

// The device layer-1 gate reverse over a tile: the pre-gate row pair is
// explicit, every adjoint is tile scratch.
std::string mh1_node_program_device_gate_reverse_tile_helper(
    const Mh1NodeProgram& contract, const std::string& qualifier)
{
    return qualifier + "void mh1_node_program_gate_reverse_tile(\n"
        "    const Scalar* input,\n"
        "    const Scalar* output_adjoint,\n"
        "    std::int32_t node,\n"
        "    std::int32_t nodes,\n"
        "    Scalar* input_adjoint,\n"
        "    std::int64_t input_first,\n"
        "    std::int64_t input_stride)\n"
        "{\n"
        + mh1_node_program_gate_reverse_block_body(
              contract.gate, contract.linear_res.output_levels,
              contract.linear_2.input_levels, "node + input_first",
              "input_stride")
        + "}\n\n";
}

// The device tile helper set. The forward replay twins are the forward
// artifact's own emitters; the reverse twins take the packet's row pairs.
std::string mh1_node_program_device_reverse_tile_helpers(
    const Mh1NodeProgram& contract, bool layer_zero,
    const std::string& qualifier)
{
    std::string text;
    // Layer 1's replayed register gate keeps the forward's two-rounding
    // recipe, so the emitted artifact needs the same multiply barrier.
    if (!layer_zero)
        text += mh1_node_program_round_mul_definitions();
    text += mh1_node_program_linear_forward_block_helper_tile(
        contract.linear_1, "linear_1", qualifier, false);
    if (!layer_zero)
        text += mh1_node_program_linear_forward_block_helper_tile(
            contract.linear_res, "linear_res", qualifier, false);
    text += mh1_node_program_linear_forward_block_helper_tile(
        contract.linear_2, "linear_2", qualifier, true);
    text += mh1_node_program_gate_recompute_helper(
        contract, qualifier, layer_zero, false);
    text += mh1_node_program_product_reverse_contract_tile_helper(
        contract.product, contract.product_tree, qualifier);
    if (layer_zero) {
        text += mh1_node_program_gate_reverse_register_tile_helper(
            contract, qualifier, false);
    } else {
        text += mh1_node_program_device_gate_reverse_tile_helper(
            contract, qualifier);
    }
    return text;
}

// The retained-seam density dot over a tile: `pre_gate_adjoint` and
// `up_adjoint` are tile scratch, the retained `pre_gate` row switches on the
// packet bit, and `up` stays resident full-N (R10).
std::string mh1_node_program_density_dot_seam_body_tile(
    const Mh1NodeProgram& contract, const std::string& indent,
    bool layer_zero)
{
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    std::string text = indent + "__shared__ Scalar mh1_density_reduction[128];\n";
    text += indent + "Scalar dot_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    if (layer_zero) {
        text += body_indent + "const Scalar scale = Scalar(1)\n"
            + body_indent + "    / (Scalar(1) + density_scale * density);\n";
        text += body_indent
            + "const int32_t* const h0_species = args->node_species;\n";
        text += body_indent
            + "const Scalar* const h0_residual_table =\n"
            + body_indent + "    static_cast<const Scalar*>(args->h0_residual);\n";
        text += body_indent
            + "const Scalar* const h0_residual_row = h0_residual_table\n"
            + body_indent + "    + static_cast<std::int64_t>(h0_species[node])\n"
            + body_indent + "        * args->h0_residual_width;\n";
    }
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            body_indent, "index", std::to_string(extent));
        text += reduction_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        if (layer_zero) {
            const std::string width = std::to_string(level.row_width);
            const std::string component = level.rows_per_node == 1
                ? "0"
                : "static_cast<std::int32_t>(index / " + width + ")";
            const std::string channel = level.rows_per_node == 1
                ? "index"
                : "static_cast<std::int32_t>(index % " + width + ")";
            text += mh1_node_program_pregate_register_value(
                contract, mh1_node_program_pregate_level_slot(level),
                component, channel, "pre_gate_row", "pre_gate_value",
                reduction_indent, Mh1PregateResidual::LevelZeroSlab, "",
                "node + pre_gate_first", "pre_gate_stride");
            text += reduction_indent
                + "dot_sum += pre_gate_adjoint[offset] * pre_gate_value;\n";
        } else {
            text += reduction_indent
                + "const std::int64_t pre_gate_offset =\n"
                + reduction_indent + "    static_cast<std::int64_t>(pre_gate_stride) * "
                + std::to_string(level.prefix_elems)
                + "\n" + reduction_indent + "    + static_cast<std::int64_t>(node + pre_gate_first) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "dot_sum += pre_gate_adjoint[offset] * pre_gate_row[pre_gate_offset];\n";
        }
        text += body_indent + "}\n";
    }
    if (layer_zero) {
        if (contract.linear_res.output_levels.empty()
            || contract.linear_res.output_levels.front().l != 0)
            reject("MH1 node_program h0 density has no l=0 residual level");
        const Mh1LmajorLevel& level =
            contract.linear_res.output_levels.front();
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            body_indent, "index", std::to_string(extent));
        text += reduction_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += reduction_indent
            + "if (index < args->h0_residual_width)\n";
        text += reduction_indent
            + "    dot_sum -= pre_gate_adjoint[offset] * h0_residual_row[index];\n";
        text += body_indent + "}\n";
    } else {
        for (const Mh1LmajorLevel& level : contract.linear_up.output_levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                body_indent, "index", std::to_string(extent));
            text += reduction_indent
                + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems)
                + " + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "const std::int64_t up_offset =\n"
                + reduction_indent + "    static_cast<std::int64_t>(resident_stride) * "
                + std::to_string(level.prefix_elems)
                + "\n" + reduction_indent + "    + static_cast<std::int64_t>(node + tile_first) * "
                + std::to_string(extent) + " + index;\n";
            text += reduction_indent
                + "dot_sum -= up_adjoint_row[offset] * up_row[up_offset]"
                + " / normalization;\n";
            text += body_indent + "}\n";
        }
    }
    text += indent + "}\n";
    text += indent + "mh1_density_reduction[threadIdx.x] = dot_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_density_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_density_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0 && density_scale != Scalar(0)) {\n";
    text += body_indent + "density_adjoint[node] +=\n"
        + reduction_indent + "-density_scale * mh1_density_reduction[0];\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    return text;
}

// The normalize phase over a tile: the same statement order as the untiled
// body, with the retained seam read through the packet's row pair and `up`
// through the resident full-N pair.
std::string mh1_node_program_normalize_phase_body_tile(
    const Mh1NodeProgram& contract, const std::string& indent, bool layer_zero)
{
    const std::string body_indent = indent + "    ";
    const std::string reduction_indent = body_indent + "    ";
    const bool direct_density =
        !layer_zero && contract.linear_res.bias_count != 0;
    std::string text = indent + "__shared__ Scalar mh1_norm_reduction[128];\n";
    text += indent + "Scalar bias_sum = Scalar(0);\n";
    text += indent + "if (density_scale != Scalar(0)) {\n";
    const std::string parameter_base = "(linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset) + ")";
    if (direct_density && contract.linear_1.bias_count != 0)
        text += mh1_node_program_density_bias_body(
            contract.linear_1, parameter_base, body_indent, "bias_sum");
    text += indent + "}\n";
    text += indent + "mh1_norm_reduction[threadIdx.x] = bias_sum;\n";
    text += indent + "__syncthreads();\n";
    text += indent + "for (std::int32_t offset = 64; offset > 0; offset >>= 1) {\n";
    text += body_indent + "if (static_cast<std::int32_t>(threadIdx.x) < offset)\n";
    text += reduction_indent + "mh1_norm_reduction[threadIdx.x] +=\n"
        + reduction_indent + "    mh1_norm_reduction[threadIdx.x + offset];\n";
    text += body_indent + "__syncthreads();\n";
    text += indent + "}\n";
    text += indent + "if (threadIdx.x == 0) {\n";
    text += body_indent + "density_adjoint[node] =\n"
        + reduction_indent + "density_scale != Scalar(0)\n"
        + reduction_indent + "    ? -density_scale * mh1_norm_reduction[0] / (normalization * normalization)\n"
        + reduction_indent + "    : Scalar(0);\n";
    text += indent + "}\n";
    text += indent + "__syncthreads();\n";
    text += indent + "const Scalar inv_norm = Scalar(1) / normalization;\n";
    for (const Mh1LmajorLevel& level : contract.linear_res.output_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text += mh1_node_program_block_loop_header(
            indent, "index", std::to_string(extent));
        text += body_indent
            + "const std::int64_t offset = static_cast<std::int64_t>(nodes) * "
            + std::to_string(level.prefix_elems)
            + " + static_cast<std::int64_t>(node) * "
            + std::to_string(extent) + " + index;\n";
        text += body_indent + "pre_gate_adjoint[offset] *= inv_norm;\n";
        text += indent + "}\n";
    }
    if (!direct_density)
        text += mh1_node_program_density_dot_seam_body_tile(
            contract, indent, layer_zero);
    return text;
}

// The block-parallel full-N boundary gather: the tile's `message_adjoint`,
// `density_adjoint` and previous-layer adjoint are copied into the resident
// arrays the untiled fold and r reverse consume.
std::string mh1_node_program_reverse_tile_gather_body(
    const Mh1NodeProgram& contract, bool layer_zero)
{
    std::string text;
    const auto gather = [&text](const std::vector<Mh1LmajorLevel>& levels,
                             const char* target, const char* source) {
        for (const Mh1LmajorLevel& level : levels) {
            const int extent = level.rows_per_node * level.row_width;
            text += mh1_node_program_block_loop_header(
                "        ", "index", std::to_string(extent));
            text += "            const std::int64_t source_offset =\n"
                "                static_cast<std::int64_t>(nodes) * "
                + std::to_string(level.prefix_elems) + "\n"
                "                + static_cast<std::int64_t>(node) * "
                + std::to_string(extent) + " + index;\n";
            text += "            const std::int64_t target_offset =\n"
                "                static_cast<std::int64_t>(resident_stride) * "
                + std::to_string(level.prefix_elems) + "\n"
                "                + static_cast<std::int64_t>(node + tile_first) * "
                + std::to_string(extent) + " + index;\n";
            text += std::string("            ") + target + "[target_offset] =\n"
                "                " + source + "[source_offset];\n";
            text += "        }\n";
        }
    };
    gather(contract.linear_1.input_levels, "full_message", "message_adjoint");
    text += "        if (threadIdx.x == 0)\n"
            "            full_density[node + tile_first] = density_adjoint[node];\n";
    if (!layer_zero)
        gather(contract.skip.input_levels, "full_previous", "previous");
    return text;
}

// One tile phase's node kernel (the twin of
// `mh1_node_program_reverse_node_kernel`): the same reverse args struct, the
// tile layout locals, and the phase body.
std::string mh1_node_program_reverse_tile_node_kernel(
    const std::string& stem, int phase_index, const std::string& suffix,
    const Mh1NodeProgram& contract, bool layer_zero, const std::string& body,
    int launch_bounds = 0)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void";
    if (launch_bounds > 0)
        text << " __launch_bounds__(" << launch_bounds << ")";
    text << " " << stem << "_phase" << phase_index << "_" << suffix << "(\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_reverse_tile_tensors(contract, layer_zero)
         << body << "}\n\n";
    return text.str();
}

// One tile reverse GEMM phase. Every operand of a reverse GEMM phase is tile
// scratch (the adjoint arenas), so the in-artifact SIMT reference is the
// untiled kernel over the tile's rows: it reads the untiled phase's descriptor
// constant and leaves the armed run to the executor. It is compiled and
// resolved like every other phase; an armed build never launches it.
std::string mh1_node_program_reverse_gemm_kernel_tile(
    const std::string& tile_stem, const std::string& untiled_stem,
    int phase_index, const std::string& suffix, const Mh1GemmWave& wave,
    const char* activation, const char* result)
{
    const std::string name = tile_stem + "_phase"
        + std::to_string(phase_index) + "_" + suffix;
    const std::string descriptor = untiled_stem + "_phase"
        + std::to_string(phase_index) + "_" + suffix + "_desc_v1";
    std::ostringstream text;
    text << "extern \"C\" __global__ void " << name << "(\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
         << "    std::int32_t total_tiles = 0;\n"
         << "    for (std::int32_t index = 0; index < " << wave.size() << "; ++index)\n"
         << "        total_tiles += ((static_cast<std::int32_t>(args->num_nodes)\n"
         << "                * " << descriptor << "[index].rows_per_node + 63) / 64)\n"
         << "            * ((" << descriptor << "[index].n + 31) / 32);\n"
         << "    mh1_whole_node_gemm<"
         << (mh1_node_program_gemm_vectorizable(wave) ? "true" : "false")
         << ">(" << descriptor << ", " << wave.size() << ", total_tiles,\n"
         << "        static_cast<const Scalar*>(args->" << activation << "),\n"
         << "        static_cast<Scalar*>(args->" << result << "),\n"
         << "        static_cast<const Scalar*>(args->prepared_reverse_weights),\n"
         << "        static_cast<const Scalar*>(args->linear_parameters),\n"
         << "        static_cast<std::int32_t>(args->num_nodes),\n"
         << "        nullptr);\n"
         << "}\n\n";
    return text.str();
}

// One tile row's whole-node reverse body (the twin of
// `mh1_node_program_node_block_reverse_body`). The staged route launches the
// phase family below; this entry is the artifact's self-contained tiled
// presence proof, like the forward's `_tile` entry.
std::string mh1_node_program_node_block_reverse_body_tile(
    const Mh1NodeProgram& contract, bool layer_zero)
{
    std::string text;
    text += mh1_node_program_reverse_tile_replay_body(contract, layer_zero);
    text += "        mh1_node_program_product_reverse_contract_tile(\n"
            "            interaction_row, output_adjoint, product_weights,\n"
            "            interaction_adjoint, node, nodes, species,\n"
            "            interaction_first, interaction_stride,\n"
            "            tile_first, resident_stride);\n";
    text += "        mh1_node_program_linear_2_reverse(\n"
            "            interaction_adjoint, linear_parameters + "
        + std::to_string(contract.linear_2.pack_offset)
        + ",\n            gated_adjoint, node, nodes);\n";
    const std::string density_line =
        "        const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n";
    const std::string normalization_line =
        "        const Scalar normalization = Scalar(1)\n"
        "            + density_scale * density;\n";
    if (layer_zero) {
        text += mh1_node_program_gate_reverse_register_fused_body(
            contract, "        ", true);
    } else {
        text += "        mh1_node_program_gate_reverse_tile(\n"
                "            pre_gate_row, gated_adjoint, node, nodes,\n"
                "            pre_gate_adjoint, pre_gate_first, pre_gate_stride);\n";
        text += "        mh1_node_program_linear_res_reverse(\n"
                "            pre_gate_adjoint, linear_parameters + "
            + std::to_string(contract.linear_res.pack_offset)
            + ",\n            up_adjoint_row, node, nodes);\n";
        text += density_line + normalization_line
            + mh1_node_program_normalize_phase_body_tile(
                  contract, "        ", false);
    }
    text += "        mh1_node_program_linear_1_reverse(\n"
            "            pre_gate_adjoint, linear_parameters + "
        + std::to_string(contract.linear_1.pack_offset)
        + ",\n            message_adjoint, node, nodes);\n";
    // The monolithic tile already declared both normalization scalars
    // above. Only the separately launched density phase needs its own.
    if (!layer_zero && contract.linear_res.bias_count != 0)
        text += mh1_node_program_dot_density_phase_body(
            contract, "        ", "node + tile_first", "resident_stride");
    if (!layer_zero) {
        text += "        mh1_node_program_linear_up_reverse(\n"
                "            up_adjoint_row, linear_parameters + "
            + std::to_string(contract.linear_up.pack_offset)
            + ",\n            up_input_adjoint, node, nodes);\n";
        text += mh1_node_program_block_copy_loop(
            contract.skip.input_levels, "previous", "up_input_adjoint",
            "        ");
        text += "        __syncthreads();\n";
    }
    text += mh1_node_program_reverse_tile_gather_body(contract, layer_zero);
    return text;
}

// Task 6e: the device twin of the staged fold's tile entry. The fold shares
// the h1 reverse artifact, whose tile family already carries the `linear_up`
// GEMM phases the fold launches over its resident source adjoint and
// correction rows; this entry adds the per-tile join the artifact must own:
// `(readout_seed + previous) + correction` at the tile's rows. Emitted after
// the untiled text and after the reverse tile family, so no untiled line
// moves (R4/R15). The entry name is the host tile entry's, resolved on a
// device module as this kernel.
std::string mh1_node_program_fold_tile_entry(
    const std::string& stage, const Mh1NodeProgram& contract, bool simt)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
         << (simt ? "_fold_tile_simt" : "_fold_tile") << "(\n"
            "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
            "{\n"
            "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
            "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
            "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
            "    if (node >= nodes)\n"
            "        return;\n"
            "    const std::int64_t tile_first = args->tile_first;\n"
            "    const std::int64_t resident_stride =\n"
            "        args->tile_node_stride != 0\n"
            "        ? args->tile_node_stride\n"
            "        : static_cast<std::int64_t>(nodes);\n"
            "    const Scalar* const readout_seed =\n"
            "        static_cast<const Scalar*>(args->layer_output_adjoint);\n"
            "    const Scalar* const previous =\n"
            "        static_cast<const Scalar*>(args->full_previous_layer_adjoint);\n"
            "    const Scalar* const correction =\n"
            "        static_cast<const Scalar*>(args->up_input_adjoint);\n"
            "    Scalar* const seed =\n"
            "        static_cast<Scalar*>(args->previous_layer_adjoint);\n";
    // The SIMT artifact has no SGEMM executor. Reuse the reverse
    // block helper at the global row of each tile, with the full l-major
    // prefix stride. Its final barrier makes the correction visible to
    // the join below without another launch or a second tile buffer.
    if (simt)
        text << "    mh1_node_program_linear_up_reverse(\n"
                "        static_cast<const Scalar*>(args->up_adjoint),\n"
                "        static_cast<const Scalar*>(args->linear_parameters) + "
             << contract.linear_up.pack_offset << ",\n"
                "        static_cast<Scalar*>(args->up_input_adjoint),\n"
                "        static_cast<std::int32_t>(node + tile_first),\n"
                "        static_cast<std::int32_t>(resident_stride));\n";
    for (const Mh1LmajorLevel& level : contract.linear_up.input_levels) {
        const int extent = level.rows_per_node * level.row_width;
        text << "    for (std::int64_t index = static_cast<std::int64_t>(threadIdx.x);\n"
                "         index < " << extent << "; index += static_cast<std::int64_t>(blockDim.x)) {\n"
                "        const std::int64_t offset = resident_stride * "
             << level.prefix_elems
             << "\n            + (node + tile_first) * " << extent
             << " + index;\n"
                "        seed[offset] = (readout_seed[offset] + previous[offset])\n"
                "            + correction[offset];\n"
                "    }\n";
    }
    text << "}\n";
    return text.str();
}

// The whole-node tile entry and the tile phase family. Emitted after the
// untiled metadata, whose descriptor constants the tile GEMM phases read; the
// tile family's first `n` phases are the untiled family's, and the final
// `tile_gather` phase is tiled-only.
std::string mh1_node_program_reverse_tile_entries(
    const std::string& stage, const Mh1NodeProgram& contract,
    bool layer_zero, bool backend_armed, const std::string& qualifier)
{
    const std::string tile_stem = "symmetrix_mh1_" + stage + "_tile";
    const std::string untiled_stem = "symmetrix_mh1_" + stage;
    std::ostringstream text;
    text << "namespace {\n\n"
         << mh1_node_program_device_reverse_tile_helpers(
                contract, layer_zero, qualifier)
         << "\n} // namespace\n\n";
    text << "extern \"C\" __global__ void " << tile_stem << "(\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_reverse_tile_tensors(contract, layer_zero)
         << mh1_node_program_node_block_reverse_body_tile(contract, layer_zero)
         << "}\n\n";

    std::vector<std::string> phase_suffixes;
    std::vector<int> phase_kinds;
    std::vector<int> phase_threads;
    const auto append_node = [&](const std::string& suffix,
                                 const std::string& body,
                                 int threads = mh1_node_program_launch_threads) {
        const int index = static_cast<int>(phase_suffixes.size());
        text << mh1_node_program_reverse_tile_node_kernel(
            tile_stem, index, suffix, contract, layer_zero, body, threads);
        phase_suffixes.push_back(suffix);
        phase_kinds.push_back(0);
        phase_threads.push_back(threads);
    };
    const auto append_gemm = [&](const std::string& suffix,
                                 const Mh1NodeLinear& linear,
                                 const char* activation, const char* result) {
        const auto waves = mh1_node_program_reverse_gemm_waves(linear);
        for (std::size_t wave = 0; wave < waves.size(); ++wave) {
            const int index = static_cast<int>(phase_suffixes.size());
            const std::string wave_suffix = wave == 0
                ? suffix : suffix + "_wave" + std::to_string(wave);
            const int kind = mh1_node_program_cublas_kind(
                wave_suffix, true, waves[wave], backend_armed);
            text << mh1_node_program_reverse_gemm_kernel_tile(
                tile_stem, untiled_stem, index, wave_suffix, waves[wave],
                activation, result);
            phase_suffixes.push_back(wave_suffix);
            phase_kinds.push_back(kind);
            phase_threads.push_back(mh1_node_program_launch_threads);
        }
    };

    const std::string density_line =
        "        const Scalar density_scale = linear_parameters["
        + std::to_string(contract.normalization_offset + 1) + "];\n";
    const std::string normalization_line =
        "        const Scalar normalization = Scalar(1)\n"
        "            + density_scale * density;\n";

    // The product phase also carries the conditional seam replay, so it runs
    // with at least a full node-program block.
    append_node("product_contract",
        mh1_node_program_reverse_tile_replay_body(contract, layer_zero)
            + "        mh1_node_program_product_reverse_contract_tile(\n"
              "            interaction_row, output_adjoint, product_weights,\n"
              "            interaction_adjoint, node, nodes, species,\n"
              "            interaction_first, interaction_stride,\n"
              "            tile_first, resident_stride);\n",
        std::max<int>(contract.product.channels,
            mh1_node_program_launch_threads));
    append_gemm("linear_2_gemm", contract.linear_2, "interaction_adjoint",
        "gated_adjoint");
    const int gate_threads = 32 * ((std::min(
        1024, std::max(mh1_node_program_launch_threads,
            static_cast<int>(contract.product.channels))) + 31) / 32);
    if (layer_zero) {
        append_node("gate",
            mh1_node_program_gate_reverse_register_fused_body(
                contract, "        ", true),
            gate_threads);
    } else {
        append_node("gate",
            "        mh1_node_program_gate_reverse_tile(\n"
            "            pre_gate_row, gated_adjoint, node, nodes,\n"
            "            pre_gate_adjoint, pre_gate_first, pre_gate_stride);\n");
        append_gemm("linear_res_gemm", contract.linear_res,
            "pre_gate_adjoint", "up_adjoint");
        append_node("normalize", density_line + normalization_line
            + mh1_node_program_normalize_phase_body_tile(
                  contract, "        ", false));
    }
    append_gemm("linear_1_gemm", contract.linear_1, "pre_gate_adjoint",
        "message_adjoint");
    if (!layer_zero && contract.linear_res.bias_count != 0) {
        append_node("density", density_line + normalization_line
            + mh1_node_program_dot_density_phase_body(
                  contract, "        ", "node + tile_first",
                  "resident_stride"));
    }
    if (!layer_zero) {
        append_gemm("linear_up_gemm", contract.linear_up, "up_adjoint",
            "up_input_adjoint");
        append_node("add_previous",
            mh1_node_program_block_copy_loop(
                contract.skip.input_levels, "previous", "up_input_adjoint",
                "        ")
            + "        __syncthreads();\n");
    }
    append_node("tile_gather",
        mh1_node_program_reverse_tile_gather_body(contract, layer_zero));

    text << "extern \"C\" __device__ __constant__ int "
         << tile_stem << "_phase_count_v1 = " << phase_suffixes.size()
         << ";\n"
         << "extern \"C\" __device__ __constant__ int " << tile_stem
         << "_phase_kind_v1[" << phase_kinds.size() << "] = {";
    for (std::size_t index = 0; index < phase_kinds.size(); ++index)
        text << (index == 0 ? "" : ", ")
             << mh1_node_program_phase_kind_spelling(phase_kinds[index]);
    text << "};\n"
         << "extern \"C\" __device__ __constant__ char " << tile_stem
         << "_phase_names_v1[" << phase_suffixes.size() << "][64] = {";
    for (std::size_t index = 0; index < phase_suffixes.size(); ++index)
        text << (index == 0 ? "" : ", ") << '\"'
             << phase_suffixes[index] << '\"';
    text << "};\n"
         << "extern \"C\" __device__ __constant__ int " << tile_stem
         << "_phase_threads_v1[" << phase_threads.size() << "] = {";
    for (std::size_t index = 0; index < phase_threads.size(); ++index)
        text << (index == 0 ? "" : ", ") << phase_threads[index];
    text << "};\n\n";
    return text.str();
}

std::string mh1_node_program_reverse_node_kernel(
    const std::string& stage, int phase_index, const std::string& suffix,
    const Mh1NodeProgram& contract, bool layer_zero, const std::string& body,
    int launch_bounds = 0)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void";
    if (launch_bounds > 0)
        text << " __launch_bounds__(" << launch_bounds << ")";
    text << " symmetrix_mh1_" << stage << "_phase"
         << phase_index << "_" << suffix << "(\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
         << "{\n"
         << "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
         << "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
         << "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
         << "    if (node >= nodes)\n"
         << "        return;\n"
         << "    const Scalar* const linear_parameters =\n"
         << "        static_cast<const Scalar*>(args->linear_parameters);\n"
         << mh1_node_program_device_tensors(contract, true, layer_zero)
         << body << "}\n\n";
    return text.str();
}

std::string mh1_node_program_factored_h0_reverse_source(
    const Mh1NodeProgram& contract, bool backend_armed)
{
    std::ostringstream text;
    text << "extern \"C\" __global__ void symmetrix_mh1_h0_reverse(\n"
            "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
            "{\n"
            "    const SymmetrixMh1NodeProgramReverseArgsV1* const args = &args_value;\n"
            "    const std::int32_t nodes = static_cast<std::int32_t>(args->num_nodes);\n"
            "    const Scalar* const linear_parameters =\n"
            "        static_cast<const Scalar*>(args->linear_parameters);\n"
            "    const std::int64_t node = static_cast<std::int64_t>(blockIdx.x);\n"
            "    if (node >= nodes) return;\n"
         << mh1_node_program_device_tensors(contract, true, true)
         << mh1_node_program_node_block_reverse_body(contract, true, true)
         << "}\n\n";

    std::vector<std::string> names;
    std::vector<int> kinds;
    std::vector<int> counts;
    std::vector<int> threads;
    const auto append_node = [&](const std::string& suffix,
                                 const std::string& body,
                                 int width = mh1_node_program_launch_threads) {
        const int index = static_cast<int>(names.size());
        text << mh1_node_program_reverse_node_kernel(
            "h0_reverse", index, suffix, contract, true, body, width);
        names.push_back(suffix);
        kinds.push_back(0);
        counts.push_back(0);
        threads.push_back(width);
    };
    append_node("product_contract",
        "        mh1_node_program_product_reverse_contract(\n"
        "            interaction_row, output_adjoint, product_weights,\n"
        "            interaction_adjoint, node, nodes, species);\n",
        static_cast<int>(contract.product.channels));
    const auto waves = mh1_node_program_reverse_gemm_waves(contract.linear_2);
    for (std::size_t wave = 0; wave < waves.size(); ++wave) {
        const int index = static_cast<int>(names.size());
        const std::string suffix = wave == 0
            ? "linear_2_gemm" : "linear_2_gemm_wave" + std::to_string(wave);
        const int kind = mh1_node_program_cublas_kind(
            suffix, true, waves[wave], backend_armed);
        text << mh1_node_program_gemm_kernel(
            "h0_reverse", index, suffix, waves[wave], true,
            "interaction_adjoint", "gated_adjoint", kind);
        names.push_back(suffix);
        kinds.push_back(kind);
        counts.push_back(static_cast<int>(waves[wave].size()));
        threads.push_back(mh1_node_program_launch_threads);
    }
    const int gate_threads = 32 * ((std::min(
        1024, std::max(mh1_node_program_launch_threads,
            static_cast<int>(contract.product.channels))) + 31) / 32);
    append_node("gate",
        mh1_node_program_gate_reverse_register_fused_body(contract, "        "),
        gate_threads);
    text << "extern \"C\" __device__ __constant__ int "
            "symmetrix_mh1_h0_reverse_phase_count_v1 = " << names.size() << ";\n"
            "extern \"C\" __device__ __constant__ int "
            "symmetrix_mh1_h0_reverse_phase_kind_v1[" << kinds.size() << "] = {";
    for (std::size_t index = 0; index < kinds.size(); ++index)
        text << (index == 0 ? "" : ", ")
             << mh1_node_program_phase_kind_spelling(kinds[index]);
    text << "};\nextern \"C\" __device__ __constant__ char "
            "symmetrix_mh1_h0_reverse_phase_names_v1[" << names.size() << "][64] = {";
    for (std::size_t index = 0; index < names.size(); ++index)
        text << (index == 0 ? "" : ", ") << '\"' << names[index] << '\"';
    text << "};\nextern \"C\" __device__ __constant__ int "
            "symmetrix_mh1_h0_reverse_phase_desc_count_v1[" << counts.size() << "] = {";
    for (std::size_t index = 0; index < counts.size(); ++index)
        text << (index == 0 ? "" : ", ") << counts[index];
    text << "};\nextern \"C\" __device__ __constant__ int "
            "symmetrix_mh1_h0_reverse_phase_threads_v1[" << threads.size()
         << "] = {";
    for (std::size_t index = 0; index < threads.size(); ++index)
        text << (index == 0 ? "" : ", ") << threads[index];
    text << "};\nextern \"C\" __device__ __constant__ int "
            "symmetrix_mh1_h0_reverse_panel_count_v1 = "
         << mh1_node_program_reverse_panel_count(contract) << ";\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Source assembly (global scope: the exported entries have C linkage).
// ---------------------------------------------------------------------------

} // namespace

std::string render_mh1_node_program_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target)
{
    const bool named_reverse = stage.find("_reverse") != std::string::npos;
    const bool named_forward = stage.find("_forward") != std::string::npos;
    if (named_forward == named_reverse)
        reject(
            "MH1 node_program renderer renders only forward and reverse "
            "stages, got '" + stage + "'");
    if (named_reverse != reverse)
        reject(
            "MH1 node_program stage '" + stage + "' declares the "
            + (reverse ? "reverse" : "forward")
            + " direction but its name says '"
            + (named_reverse ? "reverse" : "forward") + "'");
    if (stage.find("h0_") != 0 && stage.find("h1_") != 0
        && stage.find("h2_") != 0)
        reject(
            "MH1 node_program renderer renders the node-program slots "
            "h0_forward, h0_reverse, h1_forward, h1_reverse, got '" + stage
            + "'");
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    const bool device = is_device_target(target);
    const bool backend_armed = mh1_node_program_blas_armed(target);
    const Mh1NodeProgram contract = mh1_node_program_contract(model);
    const bool layer_zero = stage.find("h0_") == 0;
    const bool reverse_stage = stage.find("_reverse") != std::string::npos;
    if (!reverse_stage) {
        if (contract.product_tree.num_values == 0)
            reject(
                "the MH1 forward product phase requires the bound native tree "
                "payload; the folded coefficient contract is retired");
        if (contract.product.channels > 1024)
            reject(
                "MH1 product tree channels exceed the one-thread-per-channel "
                "launch bound");
    }
    const bool factored_h0 = stage == "h0_forward" || stage == "h0_reverse";
    const std::string qualifier =
        device ? "__device__ __attribute__((always_inline)) inline\n" : "";

    std::ostringstream text;
    text << "// MH1 " << stage
         << " stage body (M3 Task 3). Rendered by the C++ node-program stage\n"
            "// renderer from the projected MH1 contract; the registry emits\n"
            "// the ABI header, identity symbols, and entry points around this\n"
            "// body. No whole-module generator identity appears here.\n"
            "\n"
         << (is_gfx_target(target)
                 ? "#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)\n"
                 : "#if defined(__CUDACC_RTC__)\n")
         << "namespace std {\n"
            "using ::int32_t;\n"
            "using ::uint32_t;\n"
            "using ::int64_t;\n"
            "using size_t = decltype(sizeof(0));\n"
            "}\n"
            "#else\n"
            "#include <cmath>\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#endif\n"
            "\n"
         << (device
                 ? std::string()
                 : std::string(
                       "// Test-only reuse counter for the Host node-block\n"
                       "// schedule: the node-block parity test builds this\n"
                       "// source with -DSYMMETRIX_MH1_TILE_COUNTER and reads\n"
                       "// the two symbols to prove one weight panel serves a\n"
                       "// whole row block (forward) and every row (reverse).\n"
                       "// Production artifacts compile both hooks out.\n"
                       "#if defined(SYMMETRIX_MH1_TILE_COUNTER)\n"
                       "extern \"C\" unsigned long long\n"
                       "    symmetrix_mh1_forward_tile_panels = 0;\n"
                       "extern \"C\" unsigned long long\n"
                       "    symmetrix_mh1_reverse_panel_packs = 0;\n"
                       "#define MH1_TILE_FORWARD_PANEL() \\\n"
                       "    (++symmetrix_mh1_forward_tile_panels)\n"
                       "#define MH1_TILE_REVERSE_PACK() \\\n"
                       "    (++symmetrix_mh1_reverse_panel_packs)\n"
                       "#else\n"
                       "#define MH1_TILE_FORWARD_PANEL() static_cast<void>(0)\n"
                       "#define MH1_TILE_REVERSE_PACK() static_cast<void>(0)\n"
                       "#endif\n"
                       "\n"))
         << "namespace {\n"
            "\n"
            "using Scalar = float;\n"
            "\n"
         << (device ? std::string(mh1_gemm_support) : std::string())
         << (device ? mh1_node_program_block_helpers(
                         contract, reverse, layer_zero, qualifier)
                    : mh1_node_program_host_helpers(
                          contract, reverse, layer_zero, qualifier))
         << "\n} // namespace\n\n";

    if (!reverse) {
        if (device) {
            const std::string legacy_stage = factored_h0
                ? stage + "_unfactored" : stage;
            text << "extern \"C\" __global__ void symmetrix_mh1_" << legacy_stage
                 << "(\n"
                    "    const SymmetrixMh1NodeProgramForwardArgsV1 "
                    "args_value)\n"
                    "{\n"
                    "    const SymmetrixMh1NodeProgramForwardArgsV1* const "
                    "args =\n"
                    "        &args_value;\n"
                    "    const std::int32_t nodes =\n"
                    "        static_cast<std::int32_t>(args->num_nodes);\n"
                    "    const Scalar* const linear_parameters =\n"
                    "        static_cast<const Scalar*>(args->"
                    "linear_parameters);\n"
                 << "    // One node per block: every thread of the block\n"
                    "    // cooperates on this node's independent elements.\n"
                    "    const std::int64_t node =\n"
                    "        static_cast<std::int64_t>(blockIdx.x);\n"
                    "    if (node >= nodes)\n"
                    "        return;\n"
                 << mh1_node_program_device_tensors(
                        contract, false, layer_zero)
                 << mh1_node_program_node_block_forward_body(
                        contract, layer_zero, false)
                 << "}\n\n"
                 << mh1_node_program_forward_phase_kernels(
                        legacy_stage, contract, layer_zero, backend_armed, false)
                 // Task 3d: the tile twin of the entry the legacy route
                 // launches. Emitted after the untiled phase family, whose
                 // descriptor constants it reads; the untiled text above is
                 // unchanged (R4/R15).
                 << mh1_node_program_forward_tile_entries(
                        legacy_stage, contract, layer_zero, backend_armed,
                        qualifier);
            if (factored_h0) {
                text << "extern \"C\" __global__ void symmetrix_mh1_" << stage
                     << "(\n"
                        "    const SymmetrixMh1NodeProgramForwardArgsV1 args_value)\n"
                        "{\n"
                        "    const SymmetrixMh1NodeProgramForwardArgsV1* const args =\n"
                        "        &args_value;\n"
                        "    const std::int32_t nodes =\n"
                        "        static_cast<std::int32_t>(args->num_nodes);\n"
                        "    const Scalar* const linear_parameters =\n"
                        "        static_cast<const Scalar*>(args->linear_parameters);\n"
                        "    const std::int64_t node =\n"
                        "        static_cast<std::int64_t>(blockIdx.x);\n"
                        "    if (node >= nodes)\n"
                        "        return;\n"
                     << mh1_node_program_device_tensors(
                            contract, false, layer_zero)
                     << mh1_node_program_node_block_forward_body(
                            contract, layer_zero, true)
                     << "}\n\n"
                     << mh1_node_program_forward_phase_kernels(
                            stage, contract, layer_zero, backend_armed, true);
            }
            // The external interlude remains one observation over ordered
            // zero-init, raw whole-node GEMM waves, and full-width finalize.
            // Every forward phase consumes args->up read-only on this stream.
            if (!layer_zero)
                text << mh1_node_program_up_interlude_kernels(
                    stage, contract, layer_zero, backend_armed);
        } else {
            const std::string legacy_stage = factored_h0
                ? stage + "_unfactored" : stage;
            text << "extern \"C\" void symmetrix_mh1_" << legacy_stage << "(\n"
                    "    const SymmetrixMh1NodeProgramForwardArgsV1* args)\n"
                    "{\n"
                    "    const Scalar* const linear_parameters =\n"
                    "        static_cast<const Scalar*>(args->"
                    "linear_parameters);\n"
                 << mh1_node_program_host_node_forward_body(
                        contract, layer_zero, false)
                 << "}\n";
            // Task 3: the host-only tiled twin entry. The untiled entry above
            // is byte-identical to the pinned route (R4); the launcher selects
            // this symbol only for a packet with a chosen tile grid, and the
            // module loader resolves it as an optional secondary entry.
            text << "\nextern \"C\" void symmetrix_mh1_" << stage << "_tile(\n"
                    "    const SymmetrixMh1NodeProgramForwardArgsV1* args)\n"
                    "{\n"
                    "    const Scalar* const linear_parameters =\n"
                    "        static_cast<const Scalar*>(args->"
                    "linear_parameters);\n"
                 << mh1_node_program_host_node_forward_body(
                        contract, layer_zero, false, true)
                 << "}\n";
            if (factored_h0) {
                text << "extern \"C\" void symmetrix_mh1_" << stage << "(\n"
                        "    const SymmetrixMh1NodeProgramForwardArgsV1* args)\n"
                        "{\n"
                        "    const Scalar* const linear_parameters =\n"
                        "        static_cast<const Scalar*>(args->linear_parameters);\n"
                     << mh1_node_program_host_node_forward_body(
                            contract, layer_zero, true)
                     << "}\n";
            }
            if (!layer_zero) {
                // The executor's Ruling-40 up interlude: launch the SAME
                // emitted row-batched linear_up helper with the SAME block
                // boundaries the entry body uses, inlined before the r/m
                // slots need `up` (M3 Ruling 40). The stage consumes these
                // rows without writing them; the sentinel probe guards that
                // ownership contract. Layer 0's `up` is its reduced table.
                text << "\n// Ruling-40 up interlude: the stage's own emitted\n"
                        "// linear_up helper at the entry's row-block boundaries,\n"
                        "// exported for the executor's inline launch before the\n"
                        "// radial slots consume `up`. M2.2 adds the composed\n"
                        "// species H1_bias on the l = 0 level.\n"
                        "extern \"C\" void symmetrix_mh1_"
                     << stage
                     << "_up_interlude(\n"
                        "    const void* const layer_input,\n"
                        "    const void* const linear_parameters,\n"
                        "    const void* const h1_bias,\n"
                        "    const void* const node_species,\n"
                        "    void* const up,\n"
                        "    const std::int32_t num_nodes)\n"
                        "{\n"
                        "    const Scalar* const in =\n"
                        "        static_cast<const Scalar*>(layer_input);\n"
                        "    const Scalar* const parameters =\n"
                        "        static_cast<const Scalar*>(linear_parameters);\n"
                        "    Scalar* const out = static_cast<Scalar*>(up);\n"
                        "    const Scalar* const h1_bias_row_base =\n"
                        "        static_cast<const Scalar*>(h1_bias);\n"
                        "    const std::int32_t* const species =\n"
                        "        static_cast<const std::int32_t*>(node_species);\n"
                        "    mh1_node_program_linear_up_forward_rows(\n"
                        "        in, num_nodes, parameters + "
                     << contract.linear_up.pack_offset << ",\n"
                        "        out);\n"
                        "    for (std::int32_t node = 0; node < num_nodes; ++node) {\n"
                        "        const Scalar* const h1_bias_row = h1_bias_row_base\n"
                        "            + static_cast<std::int64_t>(species[node]) * "
                     << mh1_node_program_up_bias_width(contract.linear_up)
                     << ";\n"
                        "        for (std::int32_t channel = 0; channel < "
                     << mh1_node_program_up_bias_width(contract.linear_up)
                     << "; ++channel)\n"
                        "            ("
                     << mh1_node_program_up_bias_base(
                            contract.linear_up, "out", "num_nodes")
                     << ")[channel] += h1_bias_row[channel];\n"
                        "    }\n"
                        "}\n";
            }
        }
        return text.str();
    }

    const std::string reverse_comment =
        layer_zero
        ? "// The layer-0 reverse consumes the retained seam and runs the\n"
          "// adjoint chain; it transposes its residual for the retained-seam\n"
          "// density dot (M2.4 Task 3) and writes no previous layer\n"
          "// (Ruling 24).\n"
        : "// The reverse consumes the forward-retained pre_gate and\n"
          "// interaction_output (no seam recompute), runs the adjoint\n"
          "// chain, then the pre-reverse previous-layer writes: skip first\n"
          "// (zero + accumulate), then linear_up accumulating onto that\n"
          "// (Ruling 24).\n";
    text << reverse_comment;
    const std::string legacy_reverse_stage =
        factored_h0 ? stage + "_unfactored" : stage;
    if (device) {
        text << "extern \"C\" __global__ void symmetrix_mh1_" << legacy_reverse_stage << "(\n"
                "    const SymmetrixMh1NodeProgramReverseArgsV1 args_value)\n"
                "{\n"
                "    const SymmetrixMh1NodeProgramReverseArgsV1* const args =\n"
                "        &args_value;\n"
                "    const std::uint32_t layer = args->layer;\n"
                "    const std::int32_t nodes =\n"
                "        static_cast<std::int32_t>(args->num_nodes);\n"
                "    const Scalar* const linear_parameters =\n"
                "        static_cast<const Scalar*>(args->linear_parameters);\n"
             << "    // One node per block: every thread of the block\n"
                "    // cooperates on this node's independent elements and\n"
                "    // deterministic density reduction.\n"
                "    const std::int64_t node =\n"
                "        static_cast<std::int64_t>(blockIdx.x);\n"
                "    if (node >= nodes)\n"
                "        return;\n"
             << mh1_node_program_device_tensors(
                    contract, true, layer_zero)
             << mh1_node_program_node_block_reverse_body(
                    contract, layer_zero)
             << "}\n\n";

        std::vector<std::string> phase_suffixes;
        std::vector<int> phase_kinds;
        std::vector<int> phase_desc_counts;
        std::vector<int> phase_threads;
        const auto append_node = [&](const std::string& suffix,
                                     const std::string& body,
                                     int width = mh1_node_program_launch_threads) {
            const int index = static_cast<int>(phase_suffixes.size());
            text << mh1_node_program_reverse_node_kernel(
                legacy_reverse_stage, index, suffix, contract, layer_zero, body,
                width);
            phase_suffixes.push_back(suffix);
            phase_kinds.push_back(0);
            phase_desc_counts.push_back(0);
            phase_threads.push_back(width);
        };
        const auto append_gemm = [&](const std::string& suffix,
                                     const Mh1NodeLinear& linear,
                                     const char* activation, const char* result) {
            const auto waves = mh1_node_program_reverse_gemm_waves(linear);
            for (std::size_t wave = 0; wave < waves.size(); ++wave) {
                const int index = static_cast<int>(phase_suffixes.size());
                const std::string wave_suffix = wave == 0
                    ? suffix : suffix + "_wave" + std::to_string(wave);
                const int kind = mh1_node_program_cublas_kind(
                    wave_suffix, true, waves[wave], backend_armed);
                text << mh1_node_program_gemm_kernel(
                    legacy_reverse_stage, index, wave_suffix, waves[wave], true, activation,
                    result, kind);
                phase_suffixes.push_back(wave_suffix);
                phase_kinds.push_back(kind);
                phase_desc_counts.push_back(
                    static_cast<int>(waves[wave].size()));
                phase_threads.push_back(mh1_node_program_launch_threads);
            }
        };

        append_node("product_contract",
            "        mh1_node_program_product_reverse_contract(\n"
            "            interaction_row, output_adjoint, product_weights,\n"
            "            interaction_adjoint, node, nodes, species);\n",
            static_cast<int>(contract.product.channels));
        append_gemm("linear_2_gemm", contract.linear_2,
            "interaction_adjoint", "gated_adjoint");
        const int gate_threads = 32 * ((std::min(
            1024, std::max(mh1_node_program_launch_threads,
                static_cast<int>(contract.product.channels))) + 31) / 32);
        const bool direct_density_l1 =
            !layer_zero && contract.linear_res.bias_count != 0;
        const bool fused_l1_gate = !layer_zero && !direct_density_l1;
        const std::string norm_body =
            "        const Scalar density_scale = linear_parameters["
            + std::to_string(contract.normalization_offset + 1) + "];\n"
            + "        const Scalar normalization = Scalar(1)\n"
            + "            + density_scale * density;\n"
            + mh1_node_program_normalize_phase_body(
                contract, "        ", layer_zero, fused_l1_gate);
        if (layer_zero) {
            append_node("gate",
                mh1_node_program_gate_reverse_register_fused_body(contract, "        "),
                gate_threads);
        } else {
            // Layer 1 keeps the h1 shape: its residual transpose is a whole-
            // node cuBLAS phase before normalize. When linear_res is bias-free,
            // gate scales pre_gate_adjoint by inv_norm and accumulates the
            // pre_gate dot in registers, so normalize only rescales up_adjoint.
            append_node("gate",
                fused_l1_gate
                    ? mh1_node_program_gate_reverse_fused_l1_body(contract, "        ")
                    : std::string(
                        "        mh1_node_program_gate_reverse(\n"
                        "            pre_gate_row, gated_adjoint, pre_gate_adjoint,\n"
                        "            node, nodes);\n"),
                gate_threads);
            append_gemm("linear_res_gemm", contract.linear_res,
                "pre_gate_adjoint", "up_adjoint");
            append_node("normalize", norm_body,
                direct_density_l1 ? mh1_node_program_launch_threads : gate_threads);
        }
        append_gemm("linear_1_gemm", contract.linear_1,
            "pre_gate_adjoint", "message_adjoint");
        // The retained-seam dot moved into normalize (M2.4), so a bias-free
        // residual emits no density phase at all; a residual that carries a
        // bias keeps it, named (the direct arm).
        if (!layer_zero && contract.linear_res.bias_count != 0) {
            const std::string dot_body =
                "        const Scalar density_scale = linear_parameters["
                + std::to_string(contract.normalization_offset + 1) + "];\n"
                + "        const Scalar normalization = Scalar(1)\n"
                + "            + density_scale * density;\n"
                + mh1_node_program_dot_density_phase_body(contract, "        ");
            append_node("density", dot_body);
        }
        if (!layer_zero) {
            append_gemm("linear_up_gemm", contract.linear_up,
                "up_adjoint", "up_input_adjoint");
            // The h1 skip is folded into the composed tables, so `previous`
            // is not seeded by a skip transpose; the linear_up result is
            // copied in, not accumulated onto sentinel memory.
            append_node("add_previous",
                mh1_node_program_block_copy_loop(
                    contract.skip.input_levels, "previous",
                    "up_input_adjoint", "        ")
                + "    __syncthreads();\n");
        }

        const std::string metadata_stem = "symmetrix_mh1_" + legacy_reverse_stage;
        text << "extern \"C\" __device__ __constant__ int "
             << metadata_stem << "_phase_count_v1 = " << phase_suffixes.size()
             << ";\n"
             << "extern \"C\" __device__ __constant__ int " << metadata_stem
             << "_phase_kind_v1[" << phase_kinds.size() << "] = {";
        for (std::size_t index = 0; index < phase_kinds.size(); ++index)
            text << (index == 0 ? "" : ", ")
                 << mh1_node_program_phase_kind_spelling(phase_kinds[index]);
        text << "};\n"
             << "extern \"C\" __device__ __constant__ char " << metadata_stem
             << "_phase_names_v1[" << phase_suffixes.size() << "][64] = {";
        for (std::size_t index = 0; index < phase_suffixes.size(); ++index)
            text << (index == 0 ? "" : ", ") << '\"' << phase_suffixes[index] << '\"';
        text << "};\n"
             << "extern \"C\" __device__ __constant__ int " << metadata_stem
             << "_phase_desc_count_v1[" << phase_desc_counts.size() << "] = {";
        for (std::size_t index = 0; index < phase_desc_counts.size(); ++index)
            text << (index == 0 ? "" : ", ") << phase_desc_counts[index];
        text << "};\n"
             << "extern \"C\" __device__ __constant__ int " << metadata_stem
             << "_phase_threads_v1[" << phase_threads.size() << "] = {";
        for (std::size_t index = 0; index < phase_threads.size(); ++index)
            text << (index == 0 ? "" : ", ") << phase_threads[index];
        text << "};\n"
             << "extern \"C\" __device__ __constant__ int " << metadata_stem
             << "_panel_count_v1 = " << mh1_node_program_reverse_panel_count(contract)
             << ";\n";
        if (factored_h0)
            text << mh1_node_program_factored_h0_reverse_source(
                contract, backend_armed);
        // Task 4d: the tile twin of the entry this route launches. Emitted
        // last so every untiled line keeps its position and text (R4/R15);
        // the tile GEMM phases read the untiled descriptor constants above.
        text << mh1_node_program_reverse_tile_entries(
            legacy_reverse_stage, contract, layer_zero, backend_armed,
            qualifier);
        // Task 6e: the fold shares this artifact, so its tile join kernel is
        // emitted beside the reverse tile family. Layer 1 only; the untiled
        // text above is untouched (R4/R15).
        if (!layer_zero) {
            if (backend_armed)
                text << "#if MH1_GEMM_CUBLAS\n"
                     << mh1_node_program_fold_tile_entry(
                            legacy_reverse_stage, contract, false)
                     << "#else\n";
            text << mh1_node_program_fold_tile_entry(
                legacy_reverse_stage, contract, true);
            if (backend_armed)
                text << "#endif\n";
        }
    } else {
        text << "extern \"C\" void symmetrix_mh1_" << legacy_reverse_stage << "(\n"
                "    const SymmetrixMh1NodeProgramReverseArgsV1* args)\n"
                "{\n"
                "    const std::uint32_t layer = args->layer;\n"
                "    const Scalar* const linear_parameters =\n"
                "        static_cast<const Scalar*>(args->linear_parameters);\n"
             << mh1_node_program_host_node_reverse_body(contract, layer_zero)
             << "}\n";
        if (factored_h0) {
            text << "extern \"C\" void symmetrix_mh1_" << stage << "(\n"
                    "    const SymmetrixMh1NodeProgramReverseArgsV1* args)\n"
                    "{\n"
                    "    const Scalar* const linear_parameters =\n"
                    "        static_cast<const Scalar*>(args->linear_parameters);\n"
                 << mh1_node_program_host_node_reverse_body(contract, true, true)
                 << "}\n";
        }
        // Task 4: the host-only tiled twin entry. The untiled entry above is
        // byte-identical to the pinned route (R4/R15); the launcher selects
        // this symbol only for a packet with a chosen tile grid, and the
        // module loader resolves it as an optional secondary entry.
        text << "\nextern \"C\" void symmetrix_mh1_" << stage << "_tile(\n"
                "    const SymmetrixMh1NodeProgramReverseArgsV1* args)\n"
                "{\n"
                "    const Scalar* const linear_parameters =\n"
                "        static_cast<const Scalar*>(args->linear_parameters);\n"
             << mh1_node_program_host_node_reverse_body_tile(contract, layer_zero)
             << "}\n";
        // Task 5: the host target's tiled fold entry. The fold shares this
        // artifact (its `linear_up` transpose is the h1 artifact's own), so
        // the entry lives beside the reverse twins; the untiled fold arm in
        // the executor is untouched. A device target emits its `_fold_tile`
        // join kernel beside the reverse tile family instead (Task 6e).
        if (!layer_zero) {
            text << "\nextern \"C\" void symmetrix_mh1_" << stage
                 << "_fold_tile(\n"
                    "    const SymmetrixMh1NodeProgramReverseArgsV1* args)\n"
                    "{\n"
                 << mh1_node_program_host_fold_tile_body(contract)
                 << "}\n";
        }
    }
    return text.str();
}

} // namespace symmetrix::render
