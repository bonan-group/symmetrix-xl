#include "mh1_pipeline_sequence.hpp"

#include <stdexcept>
#include <string>

namespace symmetrix::mh1_pipeline {

namespace {

constexpr std::array<Mh1StageKind, 6> mh1_stage_kinds = {{
    Mh1StageKind::embedding,
    Mh1StageKind::radial,
    Mh1StageKind::conditioning,
    Mh1StageKind::message,
    Mh1StageKind::node_program,
    Mh1StageKind::readout,
}};

constexpr std::array<const char*, 6> mh1_stage_kind_names = {{
    "embedding",
    "radial",
    "conditioning",
    "message",
    "node_program",
    "readout",
}};

std::string quoted(const std::string_view value)
{
    return std::string("'")+std::string(value)+"'";
}

} // namespace

const char* mh1_stage_kind_name(const Mh1StageKind kind)
{
    for (std::size_t index=0; index<mh1_stage_kinds.size(); ++index)
        if (mh1_stage_kinds[index] == kind)
            return mh1_stage_kind_names[index];
    throw std::invalid_argument("MH1 stage kind is outside the closed vocabulary.");
}

bool mh1_stage_kind_from_name(
    const std::string_view name, Mh1StageKind& kind) noexcept
{
    for (std::size_t index=0; index<mh1_stage_kind_names.size(); ++index) {
        if (name == mh1_stage_kind_names[index]) {
            kind = mh1_stage_kinds[index];
            return true;
        }
    }
    return false;
}

std::size_t mh1_pipeline_stage_index(const std::string_view name) noexcept
{
    for (std::size_t index=0; index<mh1_pipeline_sequence.size(); ++index)
        if (name == mh1_pipeline_sequence[index].name)
            return index;
    return mh1_pipeline_stage_count;
}

const Mh1StageSlot* mh1_pipeline_stage_slot(const std::string_view name) noexcept
{
    const std::size_t index=mh1_pipeline_stage_index(name);
    return index == mh1_pipeline_stage_count
        ? nullptr : &mh1_pipeline_sequence[index];
}

const Mh1StageSlot& mh1_pipeline_stage(const std::size_t index)
{
    if (index >= mh1_pipeline_sequence.size())
        throw std::out_of_range(
            "MH1 sequence v3 has no stage at index "
            +std::to_string(index)+".");
    return mh1_pipeline_sequence[index];
}

std::uint32_t mh1_stage_slot_code(const Mh1StageSlot& slot)
{
    return mh1_stage_code(slot.kind, slot.layer, slot.reverse);
}

Mh1StageDirection mh1_stage_slot_direction(const Mh1StageSlot& slot)
{
    return slot.reverse ? Mh1StageDirection::reverse
                        : Mh1StageDirection::forward;
}

const char* mh1_slot_liveness_name(const Mh1SlotLiveness liveness)
{
    switch (liveness) {
    case Mh1SlotLiveness::live:
        return "live";
    case Mh1SlotLiveness::superseded:
        return "superseded";
    }
    throw std::invalid_argument("MH1 slot liveness is outside the closed "
                                "vocabulary.");
}

bool mh1_slot_launches(const Mh1StageSlot& slot)
{
    return slot.artifact && slot.liveness == Mh1SlotLiveness::live;
}

namespace {

template <std::size_t Count>
const std::array<const Mh1StageSlot*, Count>& collect_slots(
    const bool artifact, const char* what)
{
    static const std::array<const Mh1StageSlot*, Count> slots = [artifact, what] {
        std::array<const Mh1StageSlot*, Count> collected{};
        std::size_t count=0;
        for (const auto& slot : mh1_pipeline_sequence) {
            if (slot.artifact != artifact)
                continue;
            if (count >= collected.size())
                throw std::logic_error(
                    "MH1 sequence v3 declares more "+std::string(what)
                    +" slots than its declared count.");
            collected[count++]=&slot;
        }
        if (count != collected.size())
            throw std::logic_error(
                "MH1 sequence v3 declares "+std::to_string(count)+" "
                +std::string(what)+" slots but its declared count is "
                +std::to_string(collected.size())+".");
        return collected;
    }();
    return slots;
}

} // namespace

const std::array<const Mh1StageSlot*, mh1_pipeline_artifact_stage_count>&
mh1_pipeline_artifact_stages()
{
    return collect_slots<mh1_pipeline_artifact_stage_count>(
        true, "artifact");
}

const std::array<const Mh1StageSlot*, mh1_pipeline_interlude_stage_count>&
mh1_pipeline_interlude_stages()
{
    return collect_slots<mh1_pipeline_interlude_stage_count>(
        false, "native interlude");
}

void validate_mh1_pipeline_stage_identity(
    const std::string_view stage, const std::string_view kind,
    const std::int32_t layer)
{
    const Mh1StageSlot* slot=mh1_pipeline_stage_slot(stage);
    if (slot == nullptr)
        throw std::invalid_argument(
            "MH1 bundle stage "+quoted(stage)+" is absent from sequence "
            +std::string(mh1_pipeline_sequence_version)+".");
    if (kind.empty())
        return;
    Mh1StageKind declared{};
    if (!mh1_stage_kind_from_name(kind, declared))
        throw std::invalid_argument(
            "MH1 bundle stage "+quoted(stage)+" declares unknown stage kind "
            +quoted(kind)+"; sequence "
            +std::string(mh1_pipeline_sequence_version)+" admits "
            "embedding, radial, conditioning, message, node_program, readout.");
    if (declared != slot->kind)
        throw std::invalid_argument(
            "MH1 bundle stage "+quoted(stage)+" declares kind "+quoted(kind)
            +" but sequence "
            +std::string(mh1_pipeline_sequence_version)
            +" assigns it kind "+quoted(mh1_stage_kind_name(slot->kind))+".");
    if (layer < 0) {
        if (slot->layer != 0 || slot->kind != Mh1StageKind::embedding)
            throw std::invalid_argument(
                "MH1 bundle stage "+quoted(stage)+" declares no layer but "
                "sequence "+std::string(mh1_pipeline_sequence_version)
                +" assigns it layer "+std::to_string(slot->layer)+".");
        return;
    }
    if (static_cast<std::size_t>(layer) != slot->layer)
        throw std::invalid_argument(
            "MH1 bundle stage "+quoted(stage)+" declares layer "
            +std::to_string(layer)+" but sequence "
            +std::string(mh1_pipeline_sequence_version)+" assigns it layer "
            +std::to_string(slot->layer)+".");
}

} // namespace symmetrix::mh1_pipeline
