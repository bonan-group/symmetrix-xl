#include "mh1_pipeline_workspace.hpp"

#include "mh1_pipeline_forward.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <type_traits>

namespace symmetrix::mh1_pipeline {

namespace {

constexpr std::string_view reject_prefix = "mh1 pipeline workspace";

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(message);
}

std::size_t checked_extent(const std::initializer_list<std::size_t> values,
    const char* name)
{
    std::size_t product = 1;
    for (const std::size_t value : values) {
        if (value != 0
            && product > std::numeric_limits<std::size_t>::max() / value)
            reject(std::string(reject_prefix) + " '"
                + std::string(name) + "' extent overflows");
        product *= value;
    }
    return product;
}

std::size_t require_width(const std::size_t value, const std::size_t layer,
    const char* name)
{
    if (value == 0)
        reject(std::string(reject_prefix) + " layer " + std::to_string(layer)
            + " width '" + std::string(name) + "' is 0 (not a declared stage "
            "dimension)");
    return value;
}

bool same_topology(const Mh1PipelineTopology& left,
    const Mh1PipelineTopology& right)
{
    if (left.layers != right.layers || left.types != right.types
        || left.channels != right.channels || left.l_max != right.l_max
        || left.radial != right.radial
        || left.edge_channels != right.edge_channels)
        return false;
    if (left.product_correlation != right.product_correlation)
        return false;
    // Every remaining per-layer axis appears in the packet's field table
    // exactly once per layer, so that table is the comparison list.
    for (const auto& spec : mh1_pipeline_fields(left.layers)) {
        const auto& axis = mh1_pipeline_layer_axis(left, spec.axis);
        const auto& other = mh1_pipeline_layer_axis(right, spec.axis);
        if (axis != other)
            return false;
    }
    return true;
}

bool same_widths(const Mh1PipelineWalkWidths& left,
    const Mh1PipelineWalkWidths& right)
{
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_capacity; ++layer) {
        const auto& a = left.layers[layer];
        const auto& b = right.layers[layer];
        // The edge-weight width is not a sizing input: no workspace buffer
        // is sized from it. The reverse's one-time message proof still sizes
        // its own arena from it, and reads the declared width from
        // `workspace.widths`, which `ensure` refreshes on every call.
        if (a.layer_input != b.layer_input || a.messages != b.messages
            || a.up != b.up
            || a.pre_gate != b.pre_gate
            || a.interaction_output != b.interaction_output
            || a.layer_output != b.layer_output || a.gated != b.gated
            || a.density_path_values != b.density_path_values)
            return false;
    }
    return true;
}

void validate_widths(const Mh1PipelineWalkWidths& widths, std::size_t depth)
{
    for (std::size_t layer = 0; layer < depth; ++layer) {
        const auto& entry = widths.layers[layer];
        require_width(entry.layer_input, layer, "layer_input");
        require_width(entry.messages, layer, "messages");
        require_width(entry.edge_weights, layer, "edge_weights");
        require_width(entry.up, layer, "up");
        require_width(entry.pre_gate, layer, "pre_gate");
        require_width(entry.interaction_output, layer, "interaction_output");
        require_width(entry.layer_output, layer, "layer_output");
        require_width(entry.gated, layer, "gated");
        require_width(entry.density_path_values, layer, "density_path_values");
    }
}

// The two tile scratch sets (Task 2), by the report field name each buffer is
// published under. The forward set is the `h` stage's retained tensors and the
// forward slab rows the reverse replays; the reverse set is the descending
// mirror's tile-sized adjoints.
constexpr std::array<const char*, 9> tile_forward_fields{"up", "pre_gate",
    "interaction_output", "gated", "skip_block", "contracted",
    "residual_output", "pre_gate_row", "interaction_row"};
constexpr std::array<const char*, 9> tile_reverse_fields{"previous_adjoint",
    "message_adjoint", "up_adjoint", "density_adjoint", "pre_gate_adjoint",
    "gated_adjoint", "interaction_adjoint", "contracted_adjoint",
    "up_input_adjoint"};

// Per-row width of one tile-set field from the declared stage widths, matching
// the extent the untiled branch reserves for the same field. A width of 0
// means the field has no tile buffer at this layer: layer 0's residual row is
// the model-static `h0_residual` table and its launches bind null.
std::size_t tile_field_width(const Mh1PipelineLayerWidths& entry,
    const std::size_t layer, const std::string_view field)
{
    if (field == "up")
        return entry.up;
    if (field == "pre_gate")
        return entry.pre_gate;
    if (field == "interaction_output")
        return entry.interaction_output;
    if (field == "gated")
        return entry.gated;
    if (field == "skip_block" || field == "contracted")
        return entry.layer_output;
    if (field == "residual_output")
        return layer == 0 ? 0 : entry.pre_gate;
    if (field == "pre_gate_row")
        return entry.pre_gate;
    if (field == "interaction_row")
        return entry.interaction_output;
    if (field == "previous_adjoint" || field == "up_input_adjoint")
        return entry.layer_input;
    if (field == "message_adjoint")
        return entry.messages;
    if (field == "up_adjoint")
        return entry.up;
    if (field == "density_adjoint")
        return 1;
    if (field == "pre_gate_adjoint")
        return entry.pre_gate;
    if (field == "gated_adjoint")
        return entry.gated;
    if (field == "interaction_adjoint")
        return entry.interaction_output;
    if (field == "contracted_adjoint")
        return entry.layer_output;
    reject("unknown tile-set field '" + std::string(field) + "'");
}

} // namespace

template <typename Scalar>
Mh1PipelineSlotStateT<Scalar> make_mh1_pipeline_slot_state(
    const Mh1PipelineTopology& topology)
{
    Mh1PipelineSlotStateT<Scalar> state;
    state.topology = topology;
    state.layers.resize(topology.layers);
    return state;
}

template <typename Scalar>
std::size_t Mh1PipelineWorkspaceT<Scalar>::tile_bytes_for_rows(
    const std::size_t rows) const
{
    // The live tile footprint of a `rows`-row grid for the active policy. A
    // field the policy keeps resident is full-`N` in the untiled field set
    // and owns no tile buffer, so it contributes nothing here;
    // `density_path_values` is resident in both modes and is not part of
    // either tile set. The model is analytic (not the current capacities) so
    // the row policy can price every candidate before anything is sized.
    std::size_t total = 0;
    const auto add = [&](const std::size_t layer,
                         const std::string_view field) {
        if (field_is_resident(layer, std::string(field)))
            return;
        // `pre_gate_row`/`interaction_row` are the device rows: the untiled
        // branch sizes them only on a device build, so the tile sets and this
        // model follow the same build gate.
        if constexpr (mh1_pipeline_workspace_is_host_space()) {
            if (field == "pre_gate_row" || field == "interaction_row")
                return;
        }
        const std::size_t width =
            tile_field_width(widths.layers[layer], layer, field);
        if (width == 0)
            return;
        // The device window pays for the launch allocation once. A lazy
        // host mirror, if materialised for inspection, lives outside it.
        const std::size_t bytes =
            checked_extent({rows, width, sizeof(Scalar)}, "tile layer");
        if (total > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::overflow_error(
                "MH-1 live tile byte count exceeds size_t.");
        total += bytes;
    };
    for (std::size_t layer = 0; layer < topology.layers; ++layer) {
        for (const char* field : tile_forward_fields)
            add(layer, field);
        for (const char* field : tile_reverse_fields)
            add(layer, field);
    }
    return total;
}

template <typename Scalar>
bool Mh1PipelineWorkspaceT<Scalar>::field_is_resident(
    const std::size_t layer, const std::string& field) const
{
    if (layer >= topology.layers)
        throw std::out_of_range(
            "MH-1 node-state field layer is outside the walk's layers.");
    // The design's per-policy table: pre_gate is retained by
    // full-retention-v1 alone; interaction_output by that plus
    // retain-interaction-v1. recompute-v1 retains neither.
    const bool retained_pre_gate = node_state_policy == "full-retention-v1";
    const bool retained_interaction =
        retained_pre_gate || node_state_policy == "retain-interaction-v1";
    if (field == "pre_gate")
        return retained_pre_gate;
    if (field == "interaction_output")
        return retained_interaction;
    // The keep set stays resident full-N under every policy, so the tiled
    // path never sizes it (the design's "Keep set").
    if (field == "up" || field == "messages" || field == "densities"
        || field == "layer_input" || field == "layer_output"
        || field == "node_program" || field == "embeddings"
        || field == "node_embeddings" || field == "node_program_adjoint"
        || field == "source_adjoint" || field == "correction"
        || field == "previous_seed" || field == "directed_forces"
        || field == "node_energies" || field == "node_forces"
        || field == "density_path_values")
        return true;
    // Always tile-sized (or recomputed per tile): the forward slab rows and
    // every reverse adjoint.
    if (field == "gated" || field == "skip_block" || field == "contracted"
        || field == "residual_output" || field == "pre_gate_row"
        || field == "interaction_row" || field == "previous_adjoint"
        || field == "message_adjoint" || field == "up_adjoint"
        || field == "density_adjoint" || field == "pre_gate_adjoint"
        || field == "gated_adjoint" || field == "interaction_adjoint"
        || field == "contracted_adjoint" || field == "up_input_adjoint")
        return false;
    throw std::invalid_argument("MH-1 node-state field '" + field
        + "' is outside the tiled field vocabulary.");
}

template <typename Scalar>
void ensure_mh1_pipeline_workspace(Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineTopology& topology,
    const Mh1PipelineWalkWidths& widths, const std::size_t num_nodes,
    const std::size_t num_edges, std::size_t num_feature_nodes)
{
    if (!num_feature_nodes)
        num_feature_nodes = num_nodes;
    if (num_feature_nodes < num_nodes)
        reject("MH1 radial sources must include every owned receiver");
    if (topology.layers == 0 || topology.layers > mh1_pipeline_layer_capacity)
        reject(std::string(reject_prefix) + " topology declares "
            + std::to_string(topology.layers) + " layers but the MH1 packet "
            "contract has " + std::to_string(mh1_pipeline_layer_capacity));
    validate_widths(widths, topology.layers);
    // Growth-only: a request the current capacities already cover allocates
    // nothing, so a walk never moves a buffer (R3). The recorded extents
    // still track the current graph.
    const bool sized = same_topology(workspace.topology, topology)
        && same_widths(workspace.widths, widths)
        && workspace.capacity_nodes >= num_nodes
        && workspace.capacity_feature_nodes >= num_feature_nodes
        && workspace.capacity_edges >= num_edges
        && workspace.sized_tile_mode == workspace.tile_mode
        && workspace.sized_node_state_policy == workspace.node_state_policy
        && !workspace.layer_scratch.empty();
    workspace.topology = topology;
    workspace.widths = widths;
    workspace.num_nodes = num_nodes;
    workspace.num_feature_nodes = num_feature_nodes;
    workspace.num_edges = num_edges;
    // The compact graph is the evaluation's active-edge workspace. It is
    // exact-sized (same graph extents reuse it in place; a growing graph
    // reallocates once) and always covers the current candidate list.
    workspace.compact.ensure(num_feature_nodes, num_edges,
        (topology.l_max + 1) * (topology.l_max + 1), topology.types);
    // The explicit factored layer-0 scratch grows with the graph exactly like
    // the rest of the workspace and is a no-op unless the route was bound.
    ensure_mh1_pipeline_factored_l0_scratch(workspace, num_nodes, num_edges);
    if (sized) {
        workspace.slot->num_nodes = num_nodes;
        workspace.slot->num_edges = num_edges;
        return;
    }
    workspace.capacity_feature_nodes = std::max(
        workspace.capacity_feature_nodes, num_feature_nodes);
    workspace.capacity_nodes = std::max(workspace.capacity_nodes, num_nodes);
    workspace.capacity_edges = std::max(workspace.capacity_edges, num_edges);

    // The payload is re-created only when the layer count changes; its
    // buffers still grow in place, so a Python view taken from a previous
    // walk keeps naming the same allocation after a same-size `ensure`.
    if (workspace.slot->layers.size() != topology.layers) {
        workspace.slot = std::make_shared<Mh1PipelineSlotStateT<Scalar>>(
            make_mh1_pipeline_slot_state<Scalar>(topology));
    }
    workspace.slot->num_nodes = num_nodes;
    workspace.slot->num_edges = num_edges;
    workspace.slot->topology = topology;
    workspace.layer_scratch.resize(topology.layers);
    workspace.tile_scratch.resize(topology.layers);

    const auto layer_extent = [num_nodes](const std::size_t width) {
        return checked_extent({num_nodes, width}, "node layer");
    };
    // The tile sets are sized for the walk's fixed grid. If `begin_walk` has
    // not chosen it yet, choose the candidate it would: selection depends on
    // the live-byte model and the device window, never on the graph size, so a
    // later `begin_walk` on any `num_nodes` selects the same row count.
    const std::size_t tile_rows =
        workspace.tile_mode == Mh1PipelineTileMode::tiled
        ? (workspace.tile_rows != 0
                ? workspace.tile_rows
                : select_mh1_pipeline_tile_rows(workspace, num_nodes,
                      workspace.device_free_bytes,
                      workspace.device_total_bytes))
        : 0;
    for (std::size_t layer = 0; layer < topology.layers; ++layer) {
        const auto& entry = widths.layers[layer];
        auto& state = workspace.slot->layers[layer];
        state.embeddings.reserve(layer_extent(entry.layer_input));
        state.messages.reserve(layer_extent(entry.messages));
        state.densities.reserve(num_nodes);
        state.node_program.reserve(layer_extent(entry.layer_output));
        // The reverse consumes the layer scratch's adjoints
        // (`previous_adjoint`, `message_adjoint`, `density_adjoint`, and
        // `up_input_adjoint`); the payload's three adjoint duplicates are not
        // read by either composition, so they are never sized.
        state.node_program_adjoint.reserve(layer_extent(entry.layer_output));

        auto& scratch = workspace.layer_scratch[layer];
        if (workspace.tile_mode == Mh1PipelineTileMode::untiled) {
            // The untiled route sizes no tile buffer: never both sets.
            auto& tile = workspace.tile_scratch[layer];
            const auto release_tile = [](auto& buffer) { buffer.release(); };
            release_tile(tile.up);
            release_tile(tile.pre_gate);
            release_tile(tile.interaction_output);
            release_tile(tile.gated);
            release_tile(tile.skip_block);
            release_tile(tile.contracted);
            release_tile(tile.residual_output);
            release_tile(tile.pre_gate_row);
            release_tile(tile.interaction_row);
            release_tile(tile.previous_adjoint);
            release_tile(tile.message_adjoint);
            release_tile(tile.up_adjoint);
            release_tile(tile.density_adjoint);
            release_tile(tile.pre_gate_adjoint);
            release_tile(tile.gated_adjoint);
            release_tile(tile.interaction_adjoint);
            release_tile(tile.contracted_adjoint);
            release_tile(tile.up_input_adjoint);
            scratch.up.reserve(checked_extent({num_feature_nodes, entry.up}, "radial sources"));
            scratch.pre_gate.reserve(layer_extent(entry.pre_gate));
            scratch.interaction_output.reserve(
                layer_extent(entry.interaction_output));
            scratch.previous_adjoint.reserve(layer_extent(entry.layer_input));
            scratch.message_adjoint.reserve(layer_extent(entry.messages));
            scratch.up_adjoint.reserve(layer_extent(entry.up));
            scratch.density_adjoint.reserve(num_nodes);
            // The Host reverse schedule runs every phase over the full node
            // range (one transposed-panel pack per stage), so its phase state
            // lives in these global adjoint arenas on both backends. The
            // remaining scratch below is device-only.
            scratch.pre_gate_adjoint.reserve(layer_extent(entry.pre_gate));
            scratch.gated_adjoint.reserve(layer_extent(entry.gated));
            scratch.interaction_adjoint.reserve(
                layer_extent(entry.interaction_output));
            scratch.contracted_adjoint.reserve(
                layer_extent(entry.layer_output));
            scratch.up_input_adjoint.reserve(layer_extent(entry.layer_input));
            // The l-major forward body writes its gate, skip and folded-
            // correlation slabs through these arenas on both backends.
            scratch.gated.reserve(layer_extent(entry.gated));
            scratch.skip_block.reserve(layer_extent(entry.layer_output));
            scratch.contracted.reserve(layer_extent(entry.layer_output));
            // The register-resident gate's residual row: one `linear_res`
            // whole-node product, so it shares `pre_gate`'s width. Only
            // layer 1 has one - layer 0's residual is the reduced
            // `h0_residual` table and its launches bind null - so layer 0
            // reserves nothing.
            if (layer != 0)
                scratch.residual_output.reserve(layer_extent(entry.pre_gate));
            if constexpr (!mh1_pipeline_workspace_is_host_space()) {
                scratch.pre_gate_row.reserve(layer_extent(entry.pre_gate));
                scratch.interaction_row.reserve(
                    layer_extent(entry.interaction_output));
                // `density_path_values` is a loader vestige the fused device
                // phase never reads; the untiled packet requires only a
                // non-null pointer, so one element serves every launch.
                scratch.density_path_values.reserve(1);
            }
        } else {
            // Tiled: keep the resident full-N set and release the fields the
            // tile scratch sets replace. A policy-retained seam stays full-N
            // here and owns no tile buffer; every other field is one tile
            // `tile_rows x width`. `up` is permanently full-N (the r reverse's
            // source-indexed `neighbor_features`).
            const auto retain_full_n = [&](const char* name, auto& buffer,
                                           const std::size_t width) {
                if (workspace.field_is_resident(layer, name))
                    buffer.reserve(layer_extent(width));
                else
                    buffer.release();
            };
            retain_full_n("up", scratch.up, entry.up);
            retain_full_n("pre_gate", scratch.pre_gate, entry.pre_gate);
            retain_full_n("interaction_output", scratch.interaction_output,
                entry.interaction_output);
            // Task 4's increment-1 bridge: the fold still reads
            // `previous_adjoint` and the untiled r reverse still reads
            // `message_adjoint` / `density_adjoint`, so the tiled h reverse
            // gathers each tile's rows into these full-N arrays. Tasks 5 and 6
            // move those consumers onto the tile set and these reserves go
            // away; `up_adjoint` has no downstream reader.
            scratch.previous_adjoint.reserve(layer_extent(entry.layer_input));
            scratch.message_adjoint.reserve(layer_extent(entry.messages));
            scratch.density_adjoint.reserve(num_nodes);
            scratch.up_adjoint.release();
            scratch.pre_gate_adjoint.release();
            scratch.gated_adjoint.release();
            scratch.interaction_adjoint.release();
            scratch.contracted_adjoint.release();
            scratch.up_input_adjoint.release();
            scratch.gated.release();
            scratch.skip_block.release();
            scratch.contracted.release();
            scratch.residual_output.release();
            scratch.pre_gate_row.release();
            scratch.interaction_row.release();
            // `density_path_values` is outside the tile-sized-or-recomputed
            // set: it is the loader vestige the fused device phase never
            // reads, and a tiled packet does not require it at all. One
            // element keeps the bound pointer non-null in both modes, so the
            // arena costs no per-node memory under either.
            if constexpr (!mh1_pipeline_workspace_is_host_space()) {
                scratch.density_path_values.reserve(1);
            } else {
                scratch.density_path_values.release();
            }
            auto& tile = workspace.tile_scratch[layer];
            const auto size_tile = [&](const char* name, auto& buffer) {
                const std::size_t width =
                    tile_field_width(entry, layer, name);
                if (width == 0
                    || workspace.field_is_resident(layer, name)) {
                    buffer.release();
                    return;
                }
                buffer.reserve(
                    checked_extent({tile_rows, width}, "tile layer"));
            };
            size_tile("up", tile.up);
            size_tile("pre_gate", tile.pre_gate);
            size_tile("interaction_output", tile.interaction_output);
            size_tile("gated", tile.gated);
            size_tile("skip_block", tile.skip_block);
            size_tile("contracted", tile.contracted);
            size_tile("residual_output", tile.residual_output);
            if constexpr (mh1_pipeline_workspace_is_host_space()) {
                // The device rows are not sized on a host build, exactly as
                // the untiled branch gates them.
                tile.pre_gate_row.release();
                tile.interaction_row.release();
            } else {
                size_tile("pre_gate_row", tile.pre_gate_row);
                size_tile("interaction_row", tile.interaction_row);
            }
            size_tile("previous_adjoint", tile.previous_adjoint);
            size_tile("message_adjoint", tile.message_adjoint);
            size_tile("up_adjoint", tile.up_adjoint);
            size_tile("density_adjoint", tile.density_adjoint);
            size_tile("pre_gate_adjoint", tile.pre_gate_adjoint);
            size_tile("gated_adjoint", tile.gated_adjoint);
            size_tile("interaction_adjoint", tile.interaction_adjoint);
            size_tile("contracted_adjoint", tile.contracted_adjoint);
            size_tile("up_input_adjoint", tile.up_input_adjoint);
        }
    }
    workspace.slot->node_embeddings.reserve(
        layer_extent(widths.layers[0].layer_input));
    workspace.slot->node_energies.reserve(num_nodes);
    workspace.slot->node_forces.reserve(
        checked_extent({3u, num_feature_nodes}, "node forces"));
    // Edge-extent buffers that a stage binding addresses unconditionally keep
    // at least one element: a zero-edge graph still hands the reverse's r
    // stage a non-null directed-forces pointer (the message/r bindings reject
    // null storage regardless of the extent), and `reserve(0)` is a no-op
    // that would leave the view null.
    workspace.slot->directed_forces.reserve(std::max<std::size_t>(1,
        checked_extent({3u, num_edges}, "directed forces")));

    // Parameter arenas are exact: the packet's storage validation compares
    // each arena's element count against the declared topology, so a model
    // swap re-sizes them instead of keeping a larger predecessor.
    for (const auto& spec : mh1_pipeline_fields(topology.layers)) {
        const std::size_t elements =
            mh1_pipeline_field_logical_elements(spec, topology);
        workspace.parameters[static_cast<std::size_t>(spec.field)].resize(
            elements);
    }
    // The sizing identity now matches the active mode and policy; a later
    // switch re-enters this function instead of early-returning.
    workspace.sized_tile_mode = workspace.tile_mode;
    workspace.sized_node_state_policy = workspace.node_state_policy;
}

const char* mh1_pipeline_tile_mode_name(const Mh1PipelineTileMode mode)
{
    return mode == Mh1PipelineTileMode::tiled ? "tiled" : "untiled";
}

Mh1PipelineTileMode mh1_pipeline_tile_mode_from_name(const std::string& name)
{
    if (name == "untiled")
        return Mh1PipelineTileMode::untiled;
    if (name == "tiled")
        return Mh1PipelineTileMode::tiled;
    reject("tile_mode must be 'untiled' or 'tiled'; got '" + name + "'");
}

template <typename Scalar>
std::size_t select_mh1_pipeline_tile_rows(
    const Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::size_t num_nodes, const std::size_t device_free_bytes,
    const std::size_t device_total_bytes)
{
    // The whole-module returns its default when it cannot read device memory
    // (impl.tpp:2088-2089); a host build has no such information.
    constexpr std::size_t default_capacity_tile_rows = 512;
    if (device_total_bytes == 0)
        return default_capacity_tile_rows;

    constexpr std::size_t minimum_reserve = std::size_t(512) * 1024 * 1024;
    constexpr std::array<std::size_t, 5> candidates{1024, 768, 512, 384, 256};
    const std::size_t reserve =
        std::max(minimum_reserve, device_total_bytes / 20);
    // The staged model counts the live tile bytes only: the bytes the tiled
    // path replaces are credited back because they are not live at the same
    // time (design "Tile-row policy").
    const std::size_t current_bytes =
        workspace.tile_bytes_for_rows(workspace.tile_rows);
    const std::size_t allocated = device_free_bytes >= device_total_bytes
        ? 0 : device_total_bytes - device_free_bytes;
    if (current_bytes > std::numeric_limits<std::size_t>::max()
            - device_free_bytes)
        throw std::overflow_error(
            "MH-1 live tile byte count exceeds size_t.");
    const std::size_t reclaimable = current_bytes > allocated
        ? device_total_bytes : device_free_bytes + current_bytes;
    const std::size_t available_bytes = reclaimable > reserve
        ? reclaimable - reserve : 0;
    // An empty availability window admits no tile, even before Task 2 gives
    // the (currently empty) tile sets a footprint.
    if (available_bytes != 0) {
        for (const std::size_t candidate : candidates) {
            if (workspace.tile_bytes_for_rows(candidate) <= available_bytes)
                return candidate;
        }
    }
    const std::size_t minimum_bytes =
        workspace.tile_bytes_for_rows(candidates.back());
    throw std::runtime_error("MH-1 tile arena requires at least "
        + std::to_string(minimum_bytes) + " bytes for "
        + std::to_string(num_nodes) + " nodes, but only "
        + std::to_string(available_bytes)
        + " bytes are available after the " + std::to_string(reserve)
        + "-byte device reserve (free=" + std::to_string(device_free_bytes)
        + ", total=" + std::to_string(device_total_bytes) + ").");
}

template <typename Scalar>
void begin_mh1_pipeline_walk(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes)
{
    if (workspace.tile_mode == Mh1PipelineTileMode::tiled) {
        // Task 3: an explicit row count pinned before the walk (for example
        // the calculator's `execution_mh1_tile_rows`) survives the freeze;
        // zero selects the widest grid the recorded device window admits.
        if (workspace.tile_rows == 0)
            workspace.tile_rows = select_mh1_pipeline_tile_rows(workspace,
                num_nodes, workspace.device_free_bytes,
                workspace.device_total_bytes);
        workspace.tile_first = 0;
        workspace.tile_count = num_nodes == 0 ? 0
            : (num_nodes + workspace.tile_rows - 1) / workspace.tile_rows;
        workspace.tile_grid_nodes = num_nodes;
    } else {
        workspace.tile_rows = 0;
        workspace.tile_first = 0;
        workspace.tile_count = 0;
        workspace.tile_grid_nodes = 0;
    }
    // The policy is frozen for this evaluator once its first walk chooses a
    // grid, exactly as the whole-module freezes its contract identity when a
    // plugin loads (impl.tpp:2232-2234).
    workspace.node_state_policy_frozen = true;
    // One fence when the grid is chosen: every composition of this walk then
    // reads the same `[first, rows)` tiles.
    Kokkos::fence();
}

template <typename Scalar>
void set_mh1_pipeline_node_state_policy(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::string& policy)
{
    constexpr std::array<const char*, 3> choices{"full-retention-v1",
        "retain-interaction-v1", "recompute-v1"};
    if (std::find(choices.begin(), choices.end(), policy) == choices.end())
        throw std::invalid_argument(
            "node_state_policy must be one of 'full-retention-v1', "
            "'retain-interaction-v1', 'recompute-v1'; got '" + policy + "'. "
            "'reuse-adjoints-v1' names an in-place adjoint alias the staged "
            "buffers never perform; the whole-module route implements it.");
    if (workspace.node_state_policy_frozen
        && policy != workspace.node_state_policy)
        throw std::logic_error(
            "MH-1 node_state_policy cannot change after the walk's grid is "
            "chosen; construct a new evaluator.");
    workspace.node_state_policy = policy;
}

template <typename Scalar>
std::map<std::string, std::size_t> mh1_pipeline_workspace_byte_report(
    const Mh1PipelineWorkspaceT<Scalar>& workspace)
{
    std::map<std::string, std::size_t> report;
    for (std::size_t layer = 0; layer < workspace.layer_scratch.size();
         ++layer) {
        const std::string prefix = "l" + std::to_string(layer);
        const auto& scratch = workspace.layer_scratch[layer];
        const auto scratch_bytes = [&](const char* name, const auto& buffer) {
            report[prefix + ".scratch." + name] = buffer.bytes();
        };
        scratch_bytes("up", scratch.up);
        scratch_bytes("pre_gate", scratch.pre_gate);
        scratch_bytes("interaction_output", scratch.interaction_output);
        scratch_bytes("previous_adjoint", scratch.previous_adjoint);
        scratch_bytes("message_adjoint", scratch.message_adjoint);
        scratch_bytes("up_adjoint", scratch.up_adjoint);
        scratch_bytes("density_adjoint", scratch.density_adjoint);
        scratch_bytes("gated", scratch.gated);
        scratch_bytes("skip_block", scratch.skip_block);
        scratch_bytes("contracted", scratch.contracted);
        scratch_bytes("residual_output", scratch.residual_output);
        scratch_bytes("pre_gate_row", scratch.pre_gate_row);
        scratch_bytes("interaction_row", scratch.interaction_row);
        scratch_bytes("pre_gate_adjoint", scratch.pre_gate_adjoint);
        scratch_bytes("gated_adjoint", scratch.gated_adjoint);
        scratch_bytes("interaction_adjoint", scratch.interaction_adjoint);
        scratch_bytes("contracted_adjoint", scratch.contracted_adjoint);
        scratch_bytes("up_input_adjoint", scratch.up_input_adjoint);
        scratch_bytes("density_path_values", scratch.density_path_values);
        // The tile sets are present (zero) in every mode and policy, so a
        // comparison across them never raises `KeyError`. A resident field
        // reports zero here and its full-N allocation in the scratch set.
        const auto& tile = workspace.tile_scratch[layer];
        const auto tile_bytes = [&](const char* set, const char* name,
                                    const auto& buffer) {
            report[prefix + ".tile." + set + "." + name] = buffer.bytes();
        };
        tile_bytes("fwd", "up", tile.up);
        tile_bytes("fwd", "pre_gate", tile.pre_gate);
        tile_bytes("fwd", "interaction_output", tile.interaction_output);
        tile_bytes("fwd", "gated", tile.gated);
        tile_bytes("fwd", "skip_block", tile.skip_block);
        tile_bytes("fwd", "contracted", tile.contracted);
        tile_bytes("fwd", "residual_output", tile.residual_output);
        tile_bytes("fwd", "pre_gate_row", tile.pre_gate_row);
        tile_bytes("fwd", "interaction_row", tile.interaction_row);
        tile_bytes("rev", "previous_adjoint", tile.previous_adjoint);
        tile_bytes("rev", "message_adjoint", tile.message_adjoint);
        tile_bytes("rev", "up_adjoint", tile.up_adjoint);
        tile_bytes("rev", "density_adjoint", tile.density_adjoint);
        tile_bytes("rev", "pre_gate_adjoint", tile.pre_gate_adjoint);
        tile_bytes("rev", "gated_adjoint", tile.gated_adjoint);
        tile_bytes("rev", "interaction_adjoint", tile.interaction_adjoint);
        tile_bytes("rev", "contracted_adjoint", tile.contracted_adjoint);
        tile_bytes("rev", "up_input_adjoint", tile.up_input_adjoint);
    }
    // The lazy host mirror's live bytes, so a capacity comparison can tell a
    // launch-side layout from a materialised one.
    report["mirror_bytes"] = workspace.mirror_bytes();
    return report;
}

template <typename Scalar>
void fill_mh1_pipeline_parameter_arena(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1PipelineDynamicField field,
    const std::vector<Scalar>& values)
{
    auto& arena = workspace.parameters[static_cast<std::size_t>(field)];
    if (arena.size() != values.size())
        reject(std::string(reject_prefix) + " parameter field '"
            + std::string(mh1_pipeline_field_name(
                static_cast<std::size_t>(field)))
            + "' is sized " + std::to_string(arena.size())
            + " but the reduced model packs " + std::to_string(values.size())
            + " elements.");
    std::copy(values.begin(), values.end(), arena.host_data());
    arena.sync_to_device();
}

template <typename Scalar>
void fill_mh1_pipeline_h0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<Scalar>& up_rows, const std::size_t up_width,
    const std::vector<Scalar>& skip_rows, const std::size_t skip_width,
    const std::vector<Scalar>& residual_rows,
    const std::size_t residual_width,
    const std::vector<std::int32_t>& model_indices)
{
    const auto fail = [](const std::string& message) {
        throw std::invalid_argument(
            std::string("mh1 pipeline workspace h0 tables ") + message);
    };
    if (model_indices.empty())
        fail("need at least one exported species row");
    const std::size_t rows = model_indices.size();
    if (up_width == 0 || skip_width == 0 || residual_width == 0)
        fail("declare a zero-width row");
    const auto whole_rows = [rows, &fail](const std::size_t elements,
                                   const char* name) {
        if (elements % rows != 0)
            fail(std::string(name) + " holds " + std::to_string(elements)
                + " elements, not a whole number of " + std::to_string(rows)
                + " rows");
    };
    whole_rows(up_rows.size(), "h0_up");
    whole_rows(skip_rows.size(), "h0_skip");
    whole_rows(residual_rows.size(), "h0_residual");
    // The composition gathers `up` into the layer-0 scratch verbatim and
    // packs the skip rows into the product output's leading l=0 slab (the
    // reduced row width is that slab's extent), zeroing every higher-level
    // element. Only an over-wide table (or an under-wide up) is a contract
    // violation.
    const auto& widths = workspace.widths.layers[0];
    if (up_width != widths.up)
        fail("h0_up row width " + std::to_string(up_width)
            + " != the declared layer-0 up width "
            + std::to_string(widths.up));
    if (skip_width > widths.layer_output)
        fail("h0_skip row width " + std::to_string(skip_width)
            + " exceeds the declared layer-0 output width "
            + std::to_string(widths.layer_output));
    if (residual_width > widths.pre_gate)
        fail("h0_residual row width " + std::to_string(residual_width)
            + " exceeds the declared layer-0 pre_gate width "
            + std::to_string(widths.pre_gate));

    const auto publish = [](Mh1PipelineBuffer<Scalar>& buffer,
                             const std::vector<Scalar>& values) {
        buffer.resize(values.size());
        std::copy(values.begin(), values.end(), buffer.host_data());
        buffer.sync_to_device();
    };
    publish(workspace.h0_up, up_rows);
    publish(workspace.h0_skip, skip_rows);
    publish(workspace.h0_residual, residual_rows);
    auto& indices = workspace.h0_model_indices;
    // The factored compact-type derivation indexes this model-element table;
    // invalidate it only when the indices (or the row count) actually change,
    // so a prepare path that republishes identical tables keeps a derivation
    // that is already keyed to the current compact stream.
    const bool indices_identical = workspace.h0_table_rows == rows
        && indices.size() == model_indices.size()
        && (model_indices.empty()
            || std::equal(model_indices.begin(), model_indices.end(),
                indices.host_data()));
    indices.resize(model_indices.size());
    std::copy(model_indices.begin(), model_indices.end(),
        indices.host_data());
    indices.sync_to_device();
    workspace.h0_table_rows = rows;
    workspace.h0_up_width = up_width;
    workspace.h0_skip_width = skip_width;
    workspace.h0_residual_width = residual_width;
    if (!indices_identical)
        workspace.factored_l0.compact_type_generation = 0;
}

template <typename Scalar>
void set_mh1_pipeline_factored_l0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1L0Tables tables)
{
    set_mh1_pipeline_factored_l0_tables(workspace,
        std::shared_ptr<const Mh1L0Tables>(
            std::make_shared<Mh1L0Tables>(std::move(tables))));
}

template <typename Scalar>
void set_mh1_pipeline_factored_l0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    std::shared_ptr<const Mh1L0Tables> tables_owner)
{
    if (!tables_owner)
        throw std::invalid_argument(
            "mh1 pipeline workspace factored l0 tables are null");
    const auto& tables = *tables_owner;
    const auto fail = [](const std::string& message) {
        throw std::invalid_argument(
            std::string("mh1 pipeline workspace factored l0 tables ")
            + message);
    };
    if (tables.active_type_count <= 0 || tables.basis_width <= 0
        || tables.interval_count <= 0)
        fail("declare a zero active-type count, basis width, or interval count");
    const std::size_t types =
        static_cast<std::size_t>(tables.active_type_count);
    const std::size_t basis_width =
        static_cast<std::size_t>(tables.basis_width);
    const std::size_t intervals =
        static_cast<std::size_t>(tables.interval_count);
    const std::size_t k0 = types * basis_width;
    const std::size_t functions = basis_width + 1;
    const std::size_t expected_basis =
        checked_extent({types, types, intervals, 4, functions},
            "factored l0 basis");
    if (tables.basis.size() != expected_basis)
        fail("basis holds " + std::to_string(tables.basis.size())
            + " elements, not [T][T][K][4][NB+1] = "
            + std::to_string(expected_basis));
    if (tables.Q.empty() || tables.Q.size() != tables.Q_transpose.size())
        fail("need one Q and Q^T matrix per non-empty level");
    if (!tables.level_widths.empty()
        && tables.level_widths.size() != tables.Q.size())
        fail("declare a different number of level widths than Q matrices");

    std::vector<std::size_t> phi0_prefix(tables.Q.size() + 1, 0);
    std::vector<std::size_t> pre_gate_prefix(tables.Q.size() + 1, 0);
    for (std::size_t level = 0; level < tables.Q.size(); ++level) {
        const std::size_t width = tables.level_widths.empty()
            ? tables.Q[level].size() / k0
            : static_cast<std::size_t>(tables.level_widths[level]);
        if (width == 0 || tables.Q[level].size() != k0 * width)
            fail("level " + std::to_string(level) + " Q holds "
                + std::to_string(tables.Q[level].size())
                + " elements, not K0 x width with K0 = "
                + std::to_string(k0));
        if (tables.Q_transpose[level].size() != k0 * width)
            fail("level " + std::to_string(level) + " Q^T holds "
                + std::to_string(tables.Q_transpose[level].size())
                + " elements, not width x K0");
        const std::size_t rows = 2 * level + 1;
        phi0_prefix[level + 1] = phi0_prefix[level]
            + checked_extent({rows, k0}, "factored l0 Phi0 level");
        pre_gate_prefix[level + 1] = pre_gate_prefix[level]
            + checked_extent({rows, width}, "factored l0 pre-gate level");
    }
    auto level_widths = tables.level_widths;
    if (level_widths.empty()) {
        level_widths.reserve(tables.Q.size());
        for (std::size_t level = 0; level < tables.Q.size(); ++level)
            level_widths.push_back(
                static_cast<int>(tables.Q[level].size() / k0));
    }

    // Replacing (or dropping) the previous table owner and its execution-space
    // mirrors can invalidate pointers an in-flight launch still addresses.
    // Fence the default execution space once here, on the prepare/bind path
    // only; the rebind never happens inside a timed evaluation.
    Kokkos::fence("Replace MH1 factored layer-0 tables");

    auto& state = workspace.factored_l0;
    state.tables = std::move(tables_owner);
    state.phi0_prefix = std::move(phi0_prefix);
    state.pre_gate_prefix = std::move(pre_gate_prefix);
    state.requested = true;
    state.unavailable_reason.clear();
    // A rebind replaces the prepared owner; never keep device mirrors of the
    // previous table set.
    state.basis_device = Mh1PipelineFloatBuffer{};
    state.q_device = Mh1PipelineFloatBuffer{};
    state.projection_descriptors.clear();
    state.transpose_descriptors.clear();
    state.projection_executor.reset();
    // The compact-type derivation consumes the prepared model-element map;
    // keep its execution-space copy beside the tables. A rebind of an
    // identical mapping (the per-evaluation full-forward entry re-binds the
    // same prepared owner) must NOT invalidate a derivation that is already
    // keyed to the current compact stream; only a different mapping or type
    // count does.
    {
        const auto& mapping = state.tables->model_index_to_compact;
        const bool identical = state.model_compact_types.size()
                == mapping.size()
            && state.compact_type_active_types == tables.active_type_count
            && (mapping.empty()
                || std::equal(mapping.begin(), mapping.end(),
                    state.model_compact_types.host_data()));
        if (!identical) {
            state.model_compact_types.resize(mapping.size());
            if (!mapping.empty())
                std::copy(mapping.begin(), mapping.end(),
                    state.model_compact_types.host_data());
            state.model_compact_types.sync_to_device();
            state.compact_type_active_types = tables.active_type_count;
            state.compact_type_generation = 0;
        }
    }

    // Supported route selection (M4.4 5A finding 1): the qualified Host/FP64
    // arm and the device/FP32 arm. Every other precision/build is a named
    // legacy fallback, decided before any launch.
    if constexpr (mh1_pipeline_workspace_is_host_space()) {
        if constexpr (!std::is_same_v<Scalar, double>)
            state.unavailable_reason =
                "factored l0 requires the FP64 pipeline scalar on a host build";
    } else {
        if constexpr (!std::is_same_v<Scalar, float>) {
#if defined(KOKKOS_ENABLE_HIP)
            state.unavailable_reason =
                "factored l0 requires the FP32 pipeline scalar on a HIP build";
#else
            state.unavailable_reason =
                "factored l0 requires the FP32 pipeline scalar on a CUDA build";
#endif
        } else if (!execution::mh1_cublas_available()) {
#if defined(KOKKOS_ENABLE_HIP)
            state.unavailable_reason =
                "factored l0 requires a HIP build linked with rocBLAS";
#else
            state.unavailable_reason =
                "factored l0 requires a CUDA build linked with cuBLAS";
#endif
        } else {
            // FP32 execution-space copies of the FP64 prepared tables, made
            // once at binding time: an evaluation converts and allocates no
            // table.
            const auto& owner = *state.tables;
            std::vector<float> basis(owner.basis.size());
            std::transform(owner.basis.begin(), owner.basis.end(),
                basis.begin(),
                [](const double value) { return static_cast<float>(value); });
            state.basis_device.resize(basis.size());
            std::copy(basis.begin(), basis.end(),
                state.basis_device.host_data());
            state.basis_device.sync_to_device();

            std::vector<float> q_values;
            std::size_t q_offset = 0;
            for (std::size_t level = 0; level < owner.Q.size(); ++level) {
                const std::size_t width = static_cast<std::size_t>(
                    level_widths[level]);
                const auto& matrix = owner.Q[level];
                // The M1 BLAS executor's row-major descriptor: A is this
                // level's Phi0 slab (K0 columns per node), C the pre-gate slab
                // (level width per node), B the level's Q rows.
                state.projection_descriptors.push_back(
                    execution::Mh1CublasDescriptor{
                        static_cast<std::int32_t>(
                            state.phi0_prefix[level]),
                        static_cast<std::int32_t>(k0), 0,
                        static_cast<std::int32_t>(
                            state.pre_gate_prefix[level]),
                        static_cast<std::int32_t>(width), 0,
                        static_cast<std::int32_t>(2 * level + 1),
                        static_cast<std::int32_t>(k0),
                        static_cast<std::int32_t>(width),
                        static_cast<std::int32_t>(q_offset),
                        0, -1, 0, 0, 1.0f});
                // The reverse projection swaps the roles: the pre-gate
                // adjoint slab (width per node) is the input and the Phi0
                // adjoint slab (K0 per node) the output, while Q is read
                // through the executor's transpose entry. Same prepared Q
                // rows, no second table copy.
                state.transpose_descriptors.push_back(
                    execution::Mh1CublasDescriptor{
                        static_cast<std::int32_t>(
                            state.pre_gate_prefix[level]),
                        static_cast<std::int32_t>(width), 0,
                        static_cast<std::int32_t>(
                            state.phi0_prefix[level]),
                        static_cast<std::int32_t>(k0), 0,
                        static_cast<std::int32_t>(2 * level + 1),
                        static_cast<std::int32_t>(width),
                        static_cast<std::int32_t>(k0),
                        static_cast<std::int32_t>(q_offset),
                        0, -1, 0, 0, 1.0f});
                for (const double value : matrix)
                    q_values.push_back(static_cast<float>(value));
                q_offset += matrix.size();
            }
            state.q_device.resize(q_values.size());
            std::copy(q_values.begin(), q_values.end(),
                state.q_device.host_data());
            state.q_device.sync_to_device();
            state.projection_executor =
                std::make_shared<execution::Mh1CublasPhaseExecutor>();
        }
    }
}

template <typename Scalar>
void set_mh1_pipeline_factored_l0_unavailable(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::string reason)
{
    auto& state = workspace.factored_l0;
    state.tables.reset();
    state.phi0_prefix.clear();
    state.pre_gate_prefix.clear();
    state.requested = true;
    state.compact_type_generation = 0;
    state.unavailable_reason = reason.empty()
        ? std::string("factored l0 tables are not prepared")
        : std::move(reason);
}

template <typename Scalar>
void ensure_mh1_pipeline_factored_l0_scratch(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes,
    const std::size_t num_edges)
{
    auto& state = workspace.factored_l0;
    if (!state.requested || state.tables == nullptr
        || !state.unavailable_reason.empty())
        return;
    const std::size_t stride = state.phi0_stride();
    if (stride == 0)
        return;
    const std::size_t elements = checked_extent({num_nodes, stride},
        "factored l0 Phi0");
    // The derived compact types live in growth-only buffers. `reserve` keeps
    // the allocation when the capacity already covers the request and
    // reallocates (zero-filling) otherwise, so a growth after a rebind at a
    // smaller graph would destroy the mapping while the compact stream itself
    // is unchanged. The storage identity is part of the cache key: any
    // reallocation of either derived array invalidates the generation.
    const std::uint64_t node_allocation =
        state.node_compact_types.allocation_generation();
    const std::uint64_t neigh_allocation =
        state.neigh_compact_types.allocation_generation();
    state.phi0.reserve(elements);
    state.dphi0.reserve(elements);
    state.node_compact_types.reserve(num_nodes);
    // Edge-extent scratch keeps one element so a zero-edge graph still hands
    // the factored r0 binding a non-null compact-type pointer.
    state.neigh_compact_types.reserve(std::max<std::size_t>(1, num_edges));
    state.compact_type_diagnostic.reserve(3);
    if (state.node_compact_types.allocation_generation() != node_allocation
        || state.neigh_compact_types.allocation_generation()
            != neigh_allocation)
        state.compact_type_generation = 0;
    state.phi0_capacity_nodes = std::max(state.phi0_capacity_nodes, num_nodes);
    state.neigh_capacity = std::max(state.neigh_capacity, num_edges);
}

template <typename Scalar>
void fill_mh1_pipeline_h1_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<Scalar>& h1_bias_rows, const std::size_t h1_bias_width,
    const std::vector<double>& atomic_energy_shift)
{
    const auto fail = [](const std::string& message) {
        throw std::invalid_argument(
            std::string("mh1 pipeline workspace h1 tables ") + message);
    };
    const std::size_t rows = workspace.h0_table_rows;
    if (rows == 0)
        fail("need the h0 species domain (fill the h0 tables first)");
    if (workspace.topology.layers > 1 && h1_bias_width == 0)
        fail("declare a zero-width H1_bias row");
    if (h1_bias_rows.size() % rows != 0)
        fail("H1_bias holds " + std::to_string(h1_bias_rows.size())
            + " elements, not a whole number of " + std::to_string(rows)
            + " species rows");
    if (h1_bias_rows.size() / rows != h1_bias_width)
        fail("H1_bias row width " + std::to_string(h1_bias_rows.size() / rows)
            + " != the declared " + std::to_string(h1_bias_width));
    if (atomic_energy_shift.size() != rows)
        fail("atomic_energy_shift holds "
            + std::to_string(atomic_energy_shift.size())
            + " elements, not the " + std::to_string(rows)
            + " exported species rows");
    const auto publish = [](auto& buffer, const auto& values) {
        buffer.resize(values.size());
        std::copy(values.begin(), values.end(), buffer.host_data());
        buffer.sync_to_device();
    };
    publish(workspace.h1_bias, h1_bias_rows);
    publish(workspace.atomic_energy_shift, atomic_energy_shift);
    workspace.h1_bias_width = h1_bias_width;
}

template <typename Scalar>
Mh1PipelinePacket build_mh1_pipeline_workspace_packet(
    Mh1PipelineWorkspaceT<Scalar>& workspace)
{
    auto& storage = workspace.packet_storage;
    storage.topology = workspace.topology;
    storage.field_type = std::is_same_v<Scalar, double>
        ? Mh1PipelineFieldType::float64
        : Mh1PipelineFieldType::float32;
    storage.data.fill(nullptr);
    storage.allocation_elements.fill(0);
    // The parameter arenas are host-authored model data; push them so the
    // packet's pointers address current values in the launch space.
    for (const auto& spec : mh1_pipeline_fields(workspace.topology.layers)) {
        const std::size_t index = static_cast<std::size_t>(spec.field);
        auto& arena = workspace.parameters[index];
        if (arena.empty())
            reject(std::string(reject_prefix) + " parameter arena '"
                + std::string(spec.name) + "' is unsized; call "
                "ensure_mh1_pipeline_workspace first");
        arena.sync_to_device();
        storage.data[index] = arena.device_data();
        storage.allocation_elements[index] = arena.size();
    }
    return build_mh1_pipeline_packet(storage, workspace.read_only_tables);
}

template <typename Scalar>
std::size_t mh1_pipeline_workspace_view_count(
    const Mh1PipelineWorkspaceT<Scalar>& workspace)
{
    const std::size_t payload =
        workspace.slot->layers.size() * 8u + 4u;
    constexpr std::size_t host_scratch_views = 12u;
    constexpr std::size_t device_scratch_views = host_scratch_views + 6u;
    const std::size_t scratch = workspace.layer_scratch.size()
        * (mh1_pipeline_workspace_is_host_space() ? host_scratch_views
                                                  : device_scratch_views);
    // The device-compacted graph contributes one view per compact row set
    // (the allocation is always present after `ensure`).
    const std::size_t graph = workspace.compact.capacity != 0 ? 18u : 0u;
    const std::size_t parameters =
        mh1_pipeline_fields(workspace.topology.layers).size();
    return payload + scratch + graph + parameters;
}

template <typename Scalar>
std::size_t Mh1PipelineForwardScratchT<Scalar>::bytes() const
{
    return measure([](const auto& buffer) { return buffer.bytes(); });
}

template <typename Scalar>
std::size_t Mh1PipelineForwardScratchT<Scalar>::mirror_bytes() const
{
    return measure([](const auto& buffer) { return buffer.mirror_bytes(); });
}

template <typename Scalar>
std::size_t Mh1PipelineReverseScratchT<Scalar>::bytes() const
{
    return measure([](const auto& buffer) { return buffer.bytes(); });
}

template <typename Scalar>
std::size_t Mh1PipelineReverseScratchT<Scalar>::mirror_bytes() const
{
    return measure([](const auto& buffer) { return buffer.mirror_bytes(); });
}

namespace {

// Element count of one layer's node-program pack from the shared field table.
std::size_t node_program_pack_elements(
    const Mh1PipelineTopology& topology, const std::size_t layer)
{
    std::size_t total = 0;
    for (const auto field : mh1_pipeline_node_program_pack_fields[layer]) {
        const std::size_t index = static_cast<std::size_t>(field);
        total += mh1_pipeline_field_logical_elements(
            mh1_pipeline_field_specs[index], topology);
    }
    return total;
}

} // namespace

namespace {

template <typename Value>
void poison_if_sized(Mh1PipelineBuffer<Value>& buffer)
{
    if (buffer.empty())
        return;
    Kokkos::deep_copy(
        buffer.view, std::numeric_limits<Value>::quiet_NaN());
}

} // namespace

template <typename Scalar>
void poison_mh1_pipeline_dynamic_buffers(
    Mh1PipelineWorkspaceT<Scalar>& workspace)
{
    // Every dynamic buffer a composition reads, not only the ones the retired
    // `reset` zero block covered: the forward payloads each stage produces,
    // the adjoints and probe scratch, and the factored projection. One quiet
    // NaN over the whole capacity, not just the active extent, so a reader
    // that trusts a previous value cannot hide behind the tail. Two buffers
    // are deliberately left out because they persist by design: the
    // model-derived node-program pack (`forward.layers[*].linear_parameters`,
    // memoized per generation) and the compact graph, whose producer runs once
    // per evaluation from the caller's geometry route.
    auto& payload = *workspace.slot;
    poison_if_sized(payload.node_forces);
    poison_if_sized(payload.directed_forces);
    poison_if_sized(payload.node_embeddings);
    poison_if_sized(payload.node_energies);
    for (std::size_t layer = 0; layer < workspace.topology.layers; ++layer) {
        auto& state = payload.layers[layer];
        poison_if_sized(state.embeddings);
        poison_if_sized(state.messages);
        poison_if_sized(state.densities);
        poison_if_sized(state.node_program);
        poison_if_sized(state.embeddings_adjoint);
        poison_if_sized(state.messages_adjoint);
        poison_if_sized(state.densities_adjoint);
        poison_if_sized(state.node_program_adjoint);
        auto& scratch = workspace.layer_scratch[layer];
        poison_if_sized(scratch.up);
        poison_if_sized(scratch.pre_gate);
        poison_if_sized(scratch.interaction_output);
        poison_if_sized(scratch.previous_adjoint);
        poison_if_sized(scratch.message_adjoint);
        poison_if_sized(scratch.up_adjoint);
        poison_if_sized(scratch.density_adjoint);
        poison_if_sized(scratch.pre_gate_row);
        poison_if_sized(scratch.interaction_row);
        poison_if_sized(scratch.pre_gate_adjoint);
        poison_if_sized(scratch.gated_adjoint);
        poison_if_sized(scratch.interaction_adjoint);
        poison_if_sized(scratch.contracted_adjoint);
        if (layer != 0)
            poison_if_sized(scratch.residual_output);
        poison_if_sized(scratch.up_input_adjoint);
        poison_if_sized(scratch.density_path_values);
        poison_if_sized(scratch.gated);
        poison_if_sized(scratch.skip_block);
        poison_if_sized(scratch.contracted);
        poison_if_sized(workspace.forward.layers[layer].up_probe);
    }
    auto& reverse = workspace.reverse;
    poison_if_sized(reverse.source_adjoint);
    poison_if_sized(reverse.correction);
    poison_if_sized(reverse.previous_seed);
    poison_if_sized(reverse.stress_tensor);
    poison_if_sized(workspace.factored_l0.dphi0);
    poison_if_sized(workspace.forward.attributes);
    poison_if_sized(workspace.factored_l0.phi0);
}

std::size_t mh1_pipeline_node_program_pack_elements(
    const Mh1PipelineTopology& topology, const std::size_t layer)
{
    return node_program_pack_elements(topology, layer);
}

template <typename Scalar>
void ensure_mh1_pipeline_forward_scratch(
    Mh1PipelineForwardScratchT<Scalar>& scratch,
    const Mh1PipelineTopology& topology, const Mh1PipelineWalkWidths& widths,
    const std::size_t num_nodes, const std::size_t num_edges,
    const std::size_t harmonics_extent, const std::size_t attribute_count)
{
    if (topology.layers == 0 || topology.layers > mh1_pipeline_layer_capacity)
        reject(std::string(reject_prefix) + " topology declares "
            + std::to_string(topology.layers) + " layers but the MH1 packet "
            "contract has " + std::to_string(mh1_pipeline_layer_capacity));
    validate_widths(widths, topology.layers);
    if (num_nodes == 0)
        reject(std::string(reject_prefix)
            + " forward scratch needs a non-zero node count");
    if (harmonics_extent == 0)
        reject(std::string(reject_prefix)
            + " forward scratch needs a non-zero harmonic extent");
    if (attribute_count == 0)
        reject(std::string(reject_prefix)
            + " forward scratch needs a non-zero attribute count");
    const auto layer_extent = [num_nodes](const std::size_t width) {
        return checked_extent({num_nodes, width}, "forward scratch layer");
    };
    for (std::size_t layer = 0; layer < topology.layers; ++layer) {
        auto& target = scratch.layers[layer];
        // The h artifact's node-program pack is model-static and consumed
        // every evaluation. The `up` ownership probe is one-time per
        // generation: its buffer is sized inside the probe and released once
        // it passes (see `execute_mh1_pipeline_forward_layer_probe`).
        target.linear_parameters.reserve(
            mh1_pipeline_node_program_pack_elements(topology, layer));
    }
    scratch.attributes.reserve(layer_extent(attribute_count));
    scratch.product_elements.reserve(num_nodes);
    scratch.node_species.reserve(num_nodes);
    scratch.validation.resize(2);
    scratch.validation_bits.resize(1);
}

template <typename Scalar>
void ensure_mh1_pipeline_reverse_scratch(
    Mh1PipelineReverseScratchT<Scalar>& scratch,
    const Mh1PipelineTopology& topology, const Mh1PipelineWalkWidths& widths,
    const std::size_t num_nodes, const std::size_t num_edges,
    const std::size_t message_edge_harmonics,
    const std::size_t message_output)
{
    if (topology.layers == 0 || topology.layers > mh1_pipeline_layer_capacity)
        reject(std::string(reject_prefix) + " topology declares "
            + std::to_string(topology.layers) + " layers but the MH1 packet "
            "contract has " + std::to_string(mh1_pipeline_layer_capacity));
    validate_widths(widths, topology.layers);
    if (num_nodes == 0)
        reject(std::string(reject_prefix)
            + " reverse scratch needs a non-zero node count");
    if (message_edge_harmonics == 0)
        reject(std::string(reject_prefix)
            + " reverse scratch needs a non-zero message harmonic extent");
    if (message_output == 0)
        reject(std::string(reject_prefix)
            + " reverse scratch needs a non-zero message output width");
    // The composition's launch bindings require non-null storage even for a
    // zero-extent graph (an empty block still names its buffers), so every
    // buffer keeps at least one element.
    const auto at_least_one = [](const std::size_t value) {
        return std::max<std::size_t>(1, value);
    };
    const auto extent = [&at_least_one](const std::size_t first,
                            const std::size_t second, const char* name) {
        return at_least_one(checked_extent({first, second}, name));
    };
    std::size_t max_layer_input = 0;
    std::size_t max_messages = 0;
    std::size_t max_up = 0;
    for (std::size_t layer = 0; layer < topology.layers; ++layer) {
        const auto& entry = widths.layers[layer];
        max_layer_input = std::max(max_layer_input, entry.layer_input);
        max_messages = std::max(max_messages, entry.messages);
        max_up = std::max(max_up, entry.up);
    }
    scratch.source_adjoint.reserve(
        extent(num_nodes, max_up, "reverse scratch"));
    scratch.correction.reserve(
        extent(num_nodes, max_layer_input, "reverse scratch"));
    scratch.previous_seed.reserve(
        extent(num_nodes, max_layer_input, "reverse scratch"));
    scratch.stress_tensor.reserve(9);
}

// The pipeline carries exactly two scalar widths: the FP32 route's float and
// the full-FP64 route's double. The evaluator instantiates one of them, and
// the explicit instantiations below are the only ones the link provides, so a
// third width cannot compile into the route unnoticed.
template struct Mh1PipelineWorkspaceT<float>;
template struct Mh1PipelineWorkspaceT<double>;
template struct Mh1PipelineForwardScratchT<float>;
template struct Mh1PipelineForwardScratchT<double>;
template struct Mh1PipelineReverseScratchT<float>;
template struct Mh1PipelineReverseScratchT<double>;

template Mh1PipelineSlotStateT<float> make_mh1_pipeline_slot_state<float>(
    const Mh1PipelineTopology&);
template Mh1PipelineSlotStateT<double> make_mh1_pipeline_slot_state<double>(
    const Mh1PipelineTopology&);

template void ensure_mh1_pipeline_workspace<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t);
template void ensure_mh1_pipeline_workspace<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t);

template std::size_t select_mh1_pipeline_tile_rows<float>(
    const Mh1PipelineWorkspaceT<float>&, std::size_t, std::size_t,
    std::size_t);
template std::size_t select_mh1_pipeline_tile_rows<double>(
    const Mh1PipelineWorkspaceT<double>&, std::size_t, std::size_t,
    std::size_t);

template void begin_mh1_pipeline_walk<float>(
    Mh1PipelineWorkspaceT<float>&, std::size_t);
template void begin_mh1_pipeline_walk<double>(
    Mh1PipelineWorkspaceT<double>&, std::size_t);

template void set_mh1_pipeline_node_state_policy<float>(
    Mh1PipelineWorkspaceT<float>&, const std::string&);
template void set_mh1_pipeline_node_state_policy<double>(
    Mh1PipelineWorkspaceT<double>&, const std::string&);

template std::map<std::string, std::size_t> mh1_pipeline_workspace_byte_report<
    float>(const Mh1PipelineWorkspaceT<float>&);
template std::map<std::string, std::size_t> mh1_pipeline_workspace_byte_report<
    double>(const Mh1PipelineWorkspaceT<double>&);

template void fill_mh1_pipeline_parameter_arena<float>(
    Mh1PipelineWorkspaceT<float>&, Mh1PipelineDynamicField,
    const std::vector<float>&);
template void fill_mh1_pipeline_parameter_arena<double>(
    Mh1PipelineWorkspaceT<double>&, Mh1PipelineDynamicField,
    const std::vector<double>&);

template void fill_mh1_pipeline_h0_tables<float>(
    Mh1PipelineWorkspaceT<float>&, const std::vector<float>&, std::size_t,
    const std::vector<float>&, std::size_t, const std::vector<float>&,
    std::size_t, const std::vector<std::int32_t>&);
template void fill_mh1_pipeline_h0_tables<double>(
    Mh1PipelineWorkspaceT<double>&, const std::vector<double>&, std::size_t,
    const std::vector<double>&, std::size_t, const std::vector<double>&,
    std::size_t, const std::vector<std::int32_t>&);
template void fill_mh1_pipeline_h1_tables<float>(
    Mh1PipelineWorkspaceT<float>&, const std::vector<float>&, std::size_t,
    const std::vector<double>&);
template void fill_mh1_pipeline_h1_tables<double>(
    Mh1PipelineWorkspaceT<double>&, const std::vector<double>&, std::size_t,
    const std::vector<double>&);

template Mh1PipelinePacket build_mh1_pipeline_workspace_packet<float>(
    Mh1PipelineWorkspaceT<float>&);
template Mh1PipelinePacket build_mh1_pipeline_workspace_packet<double>(
    Mh1PipelineWorkspaceT<double>&);

template std::size_t mh1_pipeline_workspace_view_count<float>(
    const Mh1PipelineWorkspaceT<float>&);
template std::size_t mh1_pipeline_workspace_view_count<double>(
    const Mh1PipelineWorkspaceT<double>&);

template void ensure_mh1_pipeline_forward_scratch<float>(
    Mh1PipelineForwardScratchT<float>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t,
    std::size_t);
template void ensure_mh1_pipeline_forward_scratch<double>(
    Mh1PipelineForwardScratchT<double>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t,
    std::size_t);

template void ensure_mh1_pipeline_reverse_scratch<float>(
    Mh1PipelineReverseScratchT<float>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t,
    std::size_t);
template void ensure_mh1_pipeline_reverse_scratch<double>(
    Mh1PipelineReverseScratchT<double>&, const Mh1PipelineTopology&,
    const Mh1PipelineWalkWidths&, std::size_t, std::size_t, std::size_t,
    std::size_t);

template void set_mh1_pipeline_factored_l0_tables<float>(
    Mh1PipelineWorkspaceT<float>&, Mh1L0Tables);
template void set_mh1_pipeline_factored_l0_tables<double>(
    Mh1PipelineWorkspaceT<double>&, Mh1L0Tables);
template void set_mh1_pipeline_factored_l0_tables<float>(
    Mh1PipelineWorkspaceT<float>&, std::shared_ptr<const Mh1L0Tables>);
template void set_mh1_pipeline_factored_l0_tables<double>(
    Mh1PipelineWorkspaceT<double>&, std::shared_ptr<const Mh1L0Tables>);
template void set_mh1_pipeline_factored_l0_unavailable<float>(
    Mh1PipelineWorkspaceT<float>&, std::string);
template void set_mh1_pipeline_factored_l0_unavailable<double>(
    Mh1PipelineWorkspaceT<double>&, std::string);
template void ensure_mh1_pipeline_factored_l0_scratch<float>(
    Mh1PipelineWorkspaceT<float>&, std::size_t, std::size_t);
template void ensure_mh1_pipeline_factored_l0_scratch<double>(
    Mh1PipelineWorkspaceT<double>&, std::size_t, std::size_t);

template void poison_mh1_pipeline_dynamic_buffers<float>(
    Mh1PipelineWorkspaceT<float>&);
template void poison_mh1_pipeline_dynamic_buffers<double>(
    Mh1PipelineWorkspaceT<double>&);

} // namespace symmetrix::mh1_pipeline
