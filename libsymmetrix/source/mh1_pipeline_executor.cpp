#include "mh1_pipeline_executor.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::mh1_pipeline {

namespace {

constexpr std::string_view reject_prefix = "mh1 pipeline bundle";

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(message);
}

std::string in_quotes(const std::string_view value)
{
    return std::string("'")+std::string(value)+"'";
}

bool valid_digest(const std::string& value)
{
    return value.size() == 64
        && std::all_of(value.begin(), value.end(), []( const unsigned char c) {
               return std::isxdigit(c) != 0;
           });
}

// Packet arenas each slot kind consumes: the scalar topology axes and the
// per-layer arenas whose zero extent makes the slot's arithmetic degenerate.
// The axis names are the packet field names of the modules the monolith block
// calls (node_embedding / conditioning tables / density branch / node-program
// linears and gate / readout). `product_correlation` is a declared axis
// without an arena, and every scalar axis is checked once by the Task-1
// three-party admission; these lists are the per-stage restatement of what the
// slot's own kernels dereference. The two widths are per-layer axes now, so a
// slot checks its own layer's width, never a packet-global one.
struct Mh1StageKindArenas {
    Mh1StageKind kind;
    const Mh1PipelineAxis* scalar_axes;
    std::size_t scalar_axis_count;
    const Mh1PipelineAxis* layer_axes;
    std::size_t layer_axis_count;
};

constexpr Mh1PipelineAxis embedding_scalar_axes[] = {Mh1PipelineAxis::types};
constexpr Mh1PipelineAxis embedding_layer_axes[] = {
    Mh1PipelineAxis::node_embedding};
constexpr Mh1PipelineAxis radial_scalar_axes[] = {Mh1PipelineAxis::radial};
constexpr Mh1PipelineAxis radial_layer_axes[] = {Mh1PipelineAxis::channels};
constexpr Mh1PipelineAxis conditioning_layer_axes[] = {
    Mh1PipelineAxis::channels, Mh1PipelineAxis::conditioned_mlp};
constexpr Mh1PipelineAxis message_layer_axes[] = {
    Mh1PipelineAxis::channels, Mh1PipelineAxis::conditioned_mlp,
    Mh1PipelineAxis::density_mlp};
constexpr Mh1PipelineAxis node_program_layer_axes[] = {
    Mh1PipelineAxis::channels, Mh1PipelineAxis::linear_up,
    Mh1PipelineAxis::linear_res, Mh1PipelineAxis::skip,
    Mh1PipelineAxis::linear_1, Mh1PipelineAxis::linear_2,
    Mh1PipelineAxis::product_linear,
    Mh1PipelineAxis::folded_correlation_coefficients,
    Mh1PipelineAxis::product_tree_weights,
    Mh1PipelineAxis::normalization_alpha_beta, Mh1PipelineAxis::gate_scalars,
    Mh1PipelineAxis::gate_channels};
constexpr Mh1PipelineAxis readout_layer_axes[] = {
    Mh1PipelineAxis::channels, Mh1PipelineAxis::readout};

constexpr std::array<Mh1StageKindArenas, 6> mh1_stage_kind_arenas = {{
    {Mh1StageKind::embedding, embedding_scalar_axes,
     std::size(embedding_scalar_axes), embedding_layer_axes,
     std::size(embedding_layer_axes)},
    {Mh1StageKind::radial, radial_scalar_axes, std::size(radial_scalar_axes),
     radial_layer_axes, std::size(radial_layer_axes)},
    {Mh1StageKind::conditioning, nullptr, 0, conditioning_layer_axes,
     std::size(conditioning_layer_axes)},
    {Mh1StageKind::message, nullptr, 0, message_layer_axes,
     std::size(message_layer_axes)},
    {Mh1StageKind::node_program, nullptr, 0, node_program_layer_axes,
     std::size(node_program_layer_axes)},
    {Mh1StageKind::readout, nullptr, 0, readout_layer_axes,
     std::size(readout_layer_axes)},
}};

const Mh1StageKindArenas& mh1_stage_kind_arena_row(const Mh1StageKind kind)
{
    for (const auto& row : mh1_stage_kind_arenas)
        if (row.kind == kind)
            return row;
    throw std::logic_error(
        std::string(reject_prefix)+" stage kind '"+mh1_stage_kind_name(kind)
        +"' has no declared packet arenas.");
}

std::size_t scalar_axis_value(
    const Mh1PipelineTopology& topology, const Mh1PipelineAxis axis)
{
    switch (axis) {
    case Mh1PipelineAxis::layers: return topology.layers;
    case Mh1PipelineAxis::types: return topology.types;
    case Mh1PipelineAxis::l_max: return topology.l_max;
    case Mh1PipelineAxis::radial: return topology.radial;
    default:
        throw std::logic_error(
            std::string(reject_prefix)+" axis '"+mh1_pipeline_axis_name(axis)
            +"' is not a scalar topology axis.");
    }
}

// Per-slot identity against the admitted packet extents: the slot's layer must
// exist in the declared layer count and every arena its kind consumes must be
// non-empty at that layer.
void validate_mh1_stage_packet_identity(const Mh1StageSlot& slot,
    const std::int32_t declared_layer, const Mh1PipelineTopology& topology)
{
    const std::string label = std::string(reject_prefix)+" stage "+in_quotes(
        slot.name);
    if (declared_layer < 0)
        reject(label+" declares no layer but sequence "
            +std::string(mh1_pipeline_sequence_version)
            +" binds it to layer "+std::to_string(slot.layer)+".");
    if (static_cast<std::size_t>(declared_layer) != slot.layer)
        reject(label+" declares layer "+std::to_string(declared_layer)
            +" but sequence "+std::string(mh1_pipeline_sequence_version)
            +" binds it to layer "+std::to_string(slot.layer)+".");
    if (topology.layers <= slot.layer)
        reject(label+" addresses layer "+std::to_string(slot.layer)
            +" but the packet declares layers: "
            +std::to_string(topology.layers)+".");
    const auto& arenas = mh1_stage_kind_arena_row(slot.kind);
    for (std::size_t index = 0; index < arenas.scalar_axis_count; ++index) {
        const auto axis = arenas.scalar_axes[index];
        if (scalar_axis_value(topology, axis) == 0)
            reject(label+" consumes packet axis '"
                +mh1_pipeline_axis_name(axis)+"' but the packet declares "
                +mh1_pipeline_axis_name(axis)+": 0.");
    }
    for (std::size_t index = 0; index < arenas.layer_axis_count; ++index) {
        const auto axis = arenas.layer_axes[index];
        if (mh1_pipeline_layer_axis(topology, axis)[slot.layer] == 0)
            reject(label+" consumes packet arena 'layer_"
                +std::to_string(slot.layer)+"."
                +mh1_pipeline_axis_name(axis)+"' but the packet declares 0 "
                "elements.");
    }
}

std::string required_string(const nlohmann::json& declared,
    const std::string& source, const std::string& key, const std::string& name)
{
    const auto value = declared.find(key);
    if (value == declared.end())
        reject(std::string(reject_prefix)+" "+source+" parameter '"+name
            +"' is missing");
    if (!value->is_string())
        reject(std::string(reject_prefix)+" "+source+" parameter '"+name
            +"' must be a string");
    return value->get<std::string>();
}

std::int32_t declared_layer(const nlohmann::json& declared,
    const std::string& source, const std::string& name)
{
    const auto value = declared.find("layer");
    if (value == declared.end())
        reject(std::string(reject_prefix)+" "+source+" parameter '"+name
            +"' is missing");
    if (!value->is_number_integer())
        reject(std::string(reject_prefix)+" "+source+" parameter '"+name
            +"' must be an integer");
    const auto signed_value = value->get<std::int64_t>();
    return static_cast<std::int32_t>(signed_value);
}

// One declared stage request, validated for shape and artifact identity. An
// artifact slot with no artifact is refused here instead of walking the
// sequence with a no-op launch: the `r` and `m` families ship stage artifacts
// from M2 on, while the sequence's `c`, `h`, and `readout` slots are artifacts
// whose renderers land in M3 Tasks 2-4, so a bundle that names no artifact for
// a slot is a caller error rather than a partially built bundle.
Mh1PipelineStageRequest parse_stage_request(const nlohmann::json& declared,
    const std::size_t position)
{
    const std::string source = "stage " + std::to_string(position);
    if (!declared.is_object())
        reject(std::string(reject_prefix)+" "+source+" must be an object");
    Mh1PipelineStageRequest request;
    request.stage = required_string(declared, source, "stage", "stage");
    request.kind = required_string(declared, source, "kind", "kind");
    request.layer = declared_layer(declared, source, "layer");
    request.variant = required_string(declared, source, "variant", "variant");
    request.artifact_id =
        required_string(declared, source, "artifact_id", "artifact_id");
    request.path = required_string(declared, source, "path", "path");
    request.cache_key = required_string(declared, source, "cache_key", "cache_key");
    request.stage_fingerprint = required_string(
        declared, source, "stage_fingerprint", "stage_fingerprint");
    request.access = required_string(declared, source, "access", "access");
    request.access_sha256 =
        required_string(declared, source, "access_sha256", "access_sha256");
    request.target = required_string(declared, source, "target", "target");
    request.artifact_sha256 = required_string(
        declared, source, "artifact_sha256", "artifact_sha256");
    const std::string label =
        std::string(reject_prefix)+" stage "+in_quotes(request.stage);
    if (const auto declared_free = declared.find("source_free");
        declared_free != declared.end()) {
        if (!declared_free->is_boolean())
            reject(label+" declares a non-boolean source_free");
        request.source_free = declared_free->get<bool>();
    }
    const auto topology = declared.find("topology");
    if (topology == declared.end())
        reject(label+" parameter 'topology' is missing");
    if (!topology->is_object())
        reject(label+" parameter 'topology' must be an object (the emitted "
            "topology the artifact embeds)");
    request.topology = *topology;
    if (request.artifact_id.empty() || request.path.empty())
        reject(label+" is an empty artifact slot: a bundle must name a built "
            "artifact for every artifact slot of sequence "
            +std::string(mh1_pipeline_sequence_version)+".");
    if (request.variant.empty())
        reject(label+" declares an empty variant");
    if (request.access.empty())
        reject(label+" declares an empty access declaration");
    if (request.target.empty())
        reject(label+" declares an empty target");
    if (!valid_digest(request.stage_fingerprint))
        reject(label+" stage_fingerprint is not a 64-digit hexadecimal digest");
    if (!valid_digest(request.cache_key))
        reject(label+" cache_key is not a 64-digit hexadecimal digest");
    if (!valid_digest(request.access_sha256))
        reject(label+" access_sha256 is not a 64-digit hexadecimal digest");
    if (!valid_digest(request.artifact_sha256))
        reject(label+" artifact_sha256 is not a 64-digit hexadecimal digest");
    try {
        if (!nlohmann::json::parse(request.access).is_object())
            reject(label+" access declaration must be a JSON object");
    } catch (const nlohmann::json::exception& error) {
        reject(label+" access declaration is not valid JSON: "
            +std::string(error.what()));
    }
    return request;
}

} // namespace

nlohmann::json mh1_pipeline_sequence_manifest(std::size_t layers)
{
    const auto sequence = mh1_pipeline_sequence_for(layers);
    const auto artifacts = mh1_pipeline_artifact_stages(layers);
    nlohmann::json slots = nlohmann::json::array();
    for (std::size_t index = 0; index < sequence.size(); ++index) {
        const auto& slot = sequence[index];
        slots.push_back({
            {"index", index},
            {"stage", slot.name},
            {"kind", mh1_stage_kind_name(slot.kind)},
            {"layer", slot.layer},
            {"reverse", slot.reverse},
            {"direction", slot.reverse ? "reverse" : "forward"},
            // Packed ABI identity of the slot (kind, layer, direction): the
            // token a stage artifact for this slot must embed. The Python
            // registry reads it from here rather than re-deriving it, so the
            // packing rule has exactly one implementation.
            {"stage_code", mh1_stage_slot_code(slot)},
            {"artifact", slot.artifact},
            // Liveness is metadata the executor honors and reports: a
            // superseded artifact slot is skipped by the walk but stays in
            // the bundle's required order. Python derives the executed order
            // from these fields instead of re-encoding the table.
            {"liveness", mh1_slot_liveness_name(slot.liveness)},
            {"proof_only", slot.proof_only}});
    }
    nlohmann::json artifact_stages = nlohmann::json::array();
    for (const auto* slot : artifacts)
        artifact_stages.push_back(slot->name);
    nlohmann::json interlude_stages = nlohmann::json::array();
    for (const auto* slot : mh1_pipeline_interlude_stages())
        interlude_stages.push_back(slot->name);
    nlohmann::json superseded_stages = nlohmann::json::array();
    for (const auto* slot : artifacts)
        if (!mh1_slot_launches(*slot))
            superseded_stages.push_back(slot->name);
    nlohmann::json executed_stages = nlohmann::json::array();
    for (const auto& slot : sequence)
        if (!slot.artifact || slot.liveness == Mh1SlotLiveness::live)
            executed_stages.push_back(slot.name);
    return {
        {"sequence_version", std::string(mh1_pipeline_sequence_version_for(layers))},
        {"stage_count", sequence.size()},
        {"artifact_stage_count", artifacts.size()},
        {"interlude_stage_count", mh1_pipeline_interlude_stage_count},
        {"live_stage_count", artifacts.size() - superseded_stages.size()},
        {"superseded_stage_count", superseded_stages.size()},
        {"proof_stage_count", mh1_pipeline_proof_stage_count},
        {"layer_count", layers},
        {"artifact_stages", artifact_stages},
        {"interlude_stages", interlude_stages},
        {"superseded_stages", superseded_stages},
        {"executed_stages", executed_stages},
        {"slots", slots}};
}

Mh1PipelineAdmission admit_mh1_pipeline_bundle(const nlohmann::json& bundle,
    const nlohmann::json& packet_extents, const nlohmann::json& model_topology)
{
    if (!bundle.is_object())
        reject(std::string(reject_prefix)+" must be an object");

    // Sequence version: exact equality, never adapted. A bundle prepared for a
    // different sequence keeps its stage artifacts valid as cache entries, but
    // it cannot execute against this executor's order.
    const auto layers = packet_extents.at("layers").get<std::size_t>();
    const auto native_version = mh1_pipeline_sequence_version_for(layers);
    const auto artifact_stages = mh1_pipeline_artifact_stages(layers);
    const auto version = bundle.find("sequence_version");
    if (version == bundle.end() || !version->is_string())
        reject(std::string(reject_prefix)+" is missing the declared "
            "sequence_version literal");
    const std::string declared_version = version->get<std::string>();
    if (declared_version != native_version)
        reject(std::string(reject_prefix)+" sequence_version: "
            +in_quotes(declared_version)+" != "
            +in_quotes(native_version)
            +" (bundle != native sequence; versions are never adapted)");

    // Order: the declared stages must be exactly the sequence's artifact slots
    // in sequence order — no missing, extra, duplicated, or reordered stage.
    const auto stages = bundle.find("stages");
    if (stages == bundle.end() || !stages->is_array())
        reject(std::string(reject_prefix)+" is missing the declared stages "
            "array");
    if (stages->size() != artifact_stages.size())
        reject(std::string(reject_prefix)+" declares "
            +std::to_string(stages->size())+" stages but sequence "
            +std::string(native_version)+" requires "
            +std::to_string(artifact_stages.size())
            +" artifact stages");

    Mh1PipelineAdmission admission;
    admission.sequence_version = declared_version;
    const auto topology = bundle.find("topology");
    if (topology == bundle.end() || !topology->is_object())
        reject(std::string(reject_prefix)+" is missing the declared topology "
            "object (the projection the bundle was prepared for)");
    admission.topology = admit_mh1_pipeline_packet(
        packet_extents, *topology, model_topology);
    admission.stages.reserve(stages->size());

    for (std::size_t position = 0; position < stages->size(); ++position) {
        auto request = parse_stage_request((*stages)[position], position);
        const Mh1StageSlot& expected = *artifact_stages[position];
        if (request.stage != expected.name)
            reject(std::string(reject_prefix)+" stage order: position "
                +std::to_string(position)+" declares "+in_quotes(request.stage)
                +" but sequence "
                +std::string(native_version)+" requires "
                +in_quotes(expected.name));
        validate_mh1_pipeline_stage_identity(
            request.stage, request.kind, request.layer);
        admission.stages.push_back(std::move(request));
    }

    // Per-stage identity against the packet extents. The layer-count
    // consistency check above already refused a packet built for a different
    // layer repetition, which the sequence's own repetition cannot host.
    if (admission.topology.layers != layers)
        reject(std::string(reject_prefix)+" admits layers: "
            +std::to_string(admission.topology.layers)+" but sequence "
            +std::string(native_version)+" repeats "
            +std::to_string(layers)+" layers");
    for (std::size_t position = 0; position < admission.stages.size();
         ++position)
        validate_mh1_stage_packet_identity(*artifact_stages[position],
            admission.stages[position].layer, admission.topology);

    return admission;
}

Mh1PipelineExecution execute_mh1_pipeline(
    const Mh1PipelineAdmission& admission,
    const Mh1PipelineExecutionBindings& bindings,
    Mh1PipelineSlotState& state)
{
    const auto layers = admission.topology.layers;
    const auto native_version = mh1_pipeline_sequence_version_for(layers);
    const auto sequence = mh1_pipeline_sequence_for(layers);
    const auto artifacts = mh1_pipeline_artifact_stages(layers);
    const auto live = static_cast<std::size_t>(
        std::count_if(sequence.begin(), sequence.end(), mh1_slot_launches));
    const auto superseded = artifacts.size() - live;
    if (admission.sequence_version != native_version)
        reject(std::string(reject_prefix)+" sequence_version: "
            +in_quotes(admission.sequence_version)+" != "
            +in_quotes(native_version)
            +" (bundle != native sequence; versions are never adapted)");
    if (admission.stages.size() != artifacts.size())
        reject(std::string(reject_prefix)+" admits "
            +std::to_string(admission.stages.size())+" stages but sequence "
            +std::string(native_version)+" requires "
            +std::to_string(artifacts.size()));

    Mh1PipelineExecution execution;
    execution.order.reserve(
        live + mh1_pipeline_interlude_stage_count);
    execution.superseded.reserve(superseded);
    std::size_t artifact_index = 0;
    for (std::size_t index = 0; index < sequence.size(); ++index) {
        const Mh1StageSlot& slot = sequence[index];
        if (slot.artifact) {
            // Every artifact slot, live or superseded, must have its admitted
            // request at this position: admission guarantees the 17-stage
            // order, and the walk re-asserts it so a hand-built admission
            // cannot silently skip a slot's presence check.
            if (artifact_index >= admission.stages.size())
                reject(std::string(reject_prefix)+" stage "+in_quotes(slot.name)
                    +" has no admitted artifact request");
            const auto& request = admission.stages[artifact_index];
            if (request.stage != slot.name)
                reject(std::string(reject_prefix)+" stage order: position "
                    +std::to_string(artifact_index)+" admits "
                    +in_quotes(request.stage)+" but sequence "
                    +std::string(native_version)+" requires "
                    +in_quotes(slot.name));
            if (!mh1_slot_launches(slot)) {
                // Superseded: present in the bundle, folded into a later
                // slot's body, so the walk reports the skip and does not
                // launch. The skip is accounting, not an execution slot.
                execution.superseded.emplace_back(slot.name);
                ++execution.superseded_skips;
                ++artifact_index;
                continue;
            }
            if (!bindings.launch_stage)
                reject(std::string(reject_prefix)+" stage "+in_quotes(slot.name)
                    +" requires an artifact launch binding but none is "
                    "registered");
            bindings.launch_stage(artifact_index, slot, request, state);
            ++execution.artifact_launches;
            if (slot.proof_only)
                ++execution.proof_launches;
            ++artifact_index;
        } else {
            if (!bindings.dispatch_interlude)
                reject(std::string(reject_prefix)+" stage "+in_quotes(slot.name)
                    +" requires a native interlude binding but none is "
                    "registered");
            bindings.dispatch_interlude(index, slot, state);
            ++execution.interlude_dispatches;
        }
        if (bindings.on_slot)
            bindings.on_slot(index, slot);
        execution.order.emplace_back(slot.name);
    }
    if (execution.artifact_launches != live
        || execution.superseded_skips != superseded)
        reject(std::string(reject_prefix)+" walk launched "
            +std::to_string(execution.artifact_launches)+" and skipped "
            +std::to_string(execution.superseded_skips)
            +" artifact slots but sequence "
            +std::string(native_version)+" declares "
            +std::to_string(live)+" live and "
            +std::to_string(superseded)
            +" superseded");
    return execution;
}

} // namespace symmetrix::mh1_pipeline
