#pragma once

// MH1 pipeline stage sequence v3 (M5 Task 2, liveness): the fixed MH1
// execution order as native data. The sequence is
//
//     e, [r_l, c_l, m_l, h_l] x layers, readout, [h_l, m_l, c_l, r_l] x
//     layers in descending layer order
//
// which is the mirror of the MH-1 whole-module monolith's implicit order
// (mace_nonlinear_kokkos_impl.tpp: r_forward :4096, m_forward :5043,
// h :5047-5205, readouts :5225-5237, m_reverse :5345, r_reverse :5622).
//
// Adding a slot kind, reordering, or changing the layer repetition is a
// native change and a sequence-version bump: bundles whose declared
// sequence version is not exactly this literal are rejected as
// incompatible, never tolerated or adapted. The Python side
// (symmetrix/mh1_pipeline_topology.py) single-sources the same literal and
// reads this table through the native binding, mirroring the ABI-4
// Python<->native literal enforcement.
//
// Sequence v2 (M3 Task 1) flips the `c`, `h`, and `readout` slots from
// native interludes to stage artifacts: every slot except `e` executes a
// compiled stage artifact, so the bundle's required stage count is 17 and
// the walk dispatches exactly one native interlude. That is a sequence
// change, hence the version bump from `symmetrix.mh1-sequence/1`; a v1
// bundle is incompatible and is rejected rather than adapted (its artifacts
// remain valid cache entries). `e` stays a permanent native interlude: it
// has no reverse slot and no adjoint consumers, so it never becomes an
// artifact (MH0 precedent: linear work may live out-of-slot).
//
// Sequence v3 (M5 Task 2) adds slot liveness without changing the slot
// order, the artifact set, or the bundle's required 17 stages: the
// production walk launches 11 of them. The six conditioning/message forward
// and conditioning reverse slots are superseded (their work is folded into
// a later slot), so a bundle must still carry their artifacts but the
// executor does not launch them; the two message reverse slots are live but
// proof-only (zero-adjoint proof launches). Liveness is metadata the
// executor reports and honors, never an admission relaxation: the bundle
// still declares exactly the 17 artifact stages in sequence order. The bump
// from `symmetrix.mh1-sequence/2` is required because the executed order
// changed; a v2 bundle is incompatible and is rejected, and the
// compile-on-miss prepare path rebuilds the current version into a fresh
// cache (no cache migration).
//
// MH0 is untouched: this table is separate from the foundation
// `STAGE_ORDER` and carries its own identity.

#include "mh1_pipeline_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>

namespace symmetrix::mh1_pipeline {

// Single native source of the staged launch geometry (M7-A Task 7A). The
// rendered kernels are grid-stride, so these choose the schedule only; the
// base block owns `ceil(owner/threads)` blocks, each node-program block owns
// one node with 128 cooperating threads, and both radial directions own one
// block per receiver (up to the CUDA grid-x limit) with one thread per edge
// channel rounded to whole warps. Warp-sized base blocks distribute the
// high-register one-thread-per-node kernels across SMs instead of
// concentrating eight warps in each of a few 256-thread blocks; each owner's
// arithmetic and write order is unchanged.
inline constexpr std::int32_t mh1_pipeline_launch_threads = 32;
inline constexpr std::int32_t mh1_pipeline_node_program_threads = 128;

// Factored R0 forward assigns one warp per receiver. Its shared edge
// tiles bound the number of resident warps independently of channel width.
inline constexpr std::int32_t mh1_factored_r0_forward_max_threads = 256;

inline constexpr std::int32_t mh1_pipeline_radial_threads(
    const std::int32_t edge_channels)
{
    return 32 * ((edge_channels + 31) / 32);
}

inline constexpr std::int32_t mh1_pipeline_radial_reverse_blocks(
    const std::int64_t num_nodes)
{
    constexpr auto launch_limit =
        static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());
    return num_nodes <= 1
        ? 1
        : static_cast<std::int32_t>(
            num_nodes < launch_limit ? num_nodes : launch_limit);
}

// Single native source of the MH1 sequence version. Bundles declare it;
// admission requires exact equality (see `admit_mh1_pipeline_bundle`).
inline constexpr std::string_view mh1_pipeline_sequence_version =
    "symmetrix.mh1-sequence/3";

// Stage kinds of the MH1 pipeline (spec :294-309). Every kind except
// `embedding` executes a stage artifact in sequence v3: `radial` and
// `message` from M2, `conditioning`, `node_program`, and `readout` from M3.
// `embedding` stays a native interlude (sequence slot `e`).
//
// The numeric values are the stage ABI (`mh1_pipeline_abi.h`): a compiled
// stage artifact embeds its kind code and the loader compares it against the
// bundle manifest, so the enumeration cannot be renumbered without an ABI
// bump. The static assertions below make that a compile error instead of a
// silent artifact misidentification.
enum class Mh1StageKind : std::uint32_t {
    embedding = SYMMETRIX_MH1_STAGE_KIND_EMBEDDING_V1,
    radial = SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1,
    conditioning = SYMMETRIX_MH1_STAGE_KIND_CONDITIONING_V1,
    message = SYMMETRIX_MH1_STAGE_KIND_MESSAGE_V1,
    node_program = SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1,
    readout = SYMMETRIX_MH1_STAGE_KIND_READOUT_V1,
};

enum class Mh1StageDirection : std::uint32_t {
    forward = SYMMETRIX_MH1_STAGE_DIRECTION_FORWARD_V1,
    reverse = SYMMETRIX_MH1_STAGE_DIRECTION_REVERSE_V1,
};

// The layer repetition is declared by the stage ABI, not restated here: the
// sequence must carry exactly one artifact slot per (extracted stage kind,
// layer, direction) or an artifact slot would be missing from the bundle's
// required order. Four kinds repeat per (layer, direction) — radial,
// conditioning, message, node_program — and `readout` is model-wide: one
// forward slot whose artifact covers both layers' readout blocks plus the
// adjoint seeding (M3 ledger Ruling 3). `embedding` repeats per nothing: it
// is one forward native interlude.
inline constexpr std::size_t mh1_pipeline_per_layer_kind_count = 4;
inline constexpr std::size_t mh1_pipeline_readout_stage_count = 1;
inline constexpr std::size_t mh1_pipeline_direction_count = 2;

// Packed stage identity (kind, layer, direction) exactly as the ABI macro
// defines it. This is the token a stage artifact embeds and the token bundle
// admission compares, so the sequence slot and the artifact cannot disagree.
constexpr std::uint32_t mh1_stage_code(
    const Mh1StageKind kind, const std::size_t layer, const bool reverse)
{
    // Codes through layer one are part of the v1 cache identity. A
    // separate high bit prevents layer two from aliasing the next kind.
    return (layer == 2 ? 0x100u : 0u)
        | SYMMETRIX_MH1_STAGE_CODE_V1(kind, layer % 2,
        reverse ? SYMMETRIX_MH1_STAGE_DIRECTION_REVERSE_V1
                : SYMMETRIX_MH1_STAGE_DIRECTION_FORWARD_V1);
}

// When the executor launches a slot. `superseded` slots remain part of the
// bundle's required 17-stage order — a bundle must still declare their
// artifacts — but the production walk skips their launch: the c*/m*_forward
// and c*_reverse bodies are folded into later slots, and the m*_reverse
// bodies exist only to demonstrate that an adjoint is structurally zero.
// That zero-adjoint proof (Ruling 38 amended) runs in CI only, never in
// production. `proof_only` is a qualifier on a live slot, not a third
// liveness value; no slot carries it. Liveness is metadata the executor
// reports and honors; it never relaxes bundle admission.
enum class Mh1SlotLiveness : std::uint8_t {
    live,
    superseded,
};

// One fixed-sequence slot. `layer` is the interaction layer the slot
// addresses; the embedding and readout slots are model-wide and carry 0.
// `reverse` marks an adjoint slot. `artifact` marks slots that execute a
// compiled stage artifact; the one non-artifact slot dispatches to a native
// interlude.
struct Mh1StageSlot {
    const char* name;
    Mh1StageKind kind;
    std::size_t layer;
    bool reverse;
    bool artifact;
    Mh1SlotLiveness liveness;
    bool proof_only;
};

inline constexpr std::size_t mh1_pipeline_stage_count = 18;

// Sequence v3. The per-layer repetition and the reverse mirror are
// explicit table rows rather than generated text so that the order is
// readable, diffable, and version-pinned. Liveness lags the monolith's
// production walk (M5 Task 2): the c*/m*_forward/c*_reverse slot bodies are
// folded into later slots, and the m*_reverse slots are superseded because
// their only launch was the zero-adjoint proof, which is CI-only.
inline constexpr std::array<Mh1StageSlot, mh1_pipeline_stage_count>
    mh1_pipeline_sequence = {{
        {"e", Mh1StageKind::embedding, 0, false, false,
            Mh1SlotLiveness::live, false},
        {"r0_forward", Mh1StageKind::radial, 0, false, true,
            Mh1SlotLiveness::live, false},
        {"c0_forward", Mh1StageKind::conditioning, 0, false, true,
            Mh1SlotLiveness::superseded, false},
        {"m0_forward", Mh1StageKind::message, 0, false, true,
            Mh1SlotLiveness::superseded, false},
        {"h0_forward", Mh1StageKind::node_program, 0, false, true,
            Mh1SlotLiveness::live, false},
        {"r1_forward", Mh1StageKind::radial, 1, false, true,
            Mh1SlotLiveness::live, false},
        {"c1_forward", Mh1StageKind::conditioning, 1, false, true,
            Mh1SlotLiveness::superseded, false},
        {"m1_forward", Mh1StageKind::message, 1, false, true,
            Mh1SlotLiveness::superseded, false},
        {"h1_forward", Mh1StageKind::node_program, 1, false, true,
            Mh1SlotLiveness::live, false},
        {"readout", Mh1StageKind::readout, 0, false, true,
            Mh1SlotLiveness::live, false},
        {"h1_reverse", Mh1StageKind::node_program, 1, true, true,
            Mh1SlotLiveness::live, false},
        {"m1_reverse", Mh1StageKind::message, 1, true, true,
            Mh1SlotLiveness::superseded, false},
        {"c1_reverse", Mh1StageKind::conditioning, 1, true, true,
            Mh1SlotLiveness::superseded, false},
        {"r1_reverse", Mh1StageKind::radial, 1, true, true,
            Mh1SlotLiveness::live, false},
        {"h0_reverse", Mh1StageKind::node_program, 0, true, true,
            Mh1SlotLiveness::live, false},
        {"m0_reverse", Mh1StageKind::message, 0, true, true,
            Mh1SlotLiveness::superseded, false},
        {"c0_reverse", Mh1StageKind::conditioning, 0, true, true,
            Mh1SlotLiveness::superseded, false},
        {"r0_reverse", Mh1StageKind::radial, 0, true, true,
            Mh1SlotLiveness::live, false},
}};

// Slot counts of sequence v3: 17 artifact slots and the one native interlude
// (`e`). Both derive from the ABI's layer count and the two directions, so a
// table edit that changes the cardinality fails to compile.
inline constexpr std::size_t mh1_pipeline_artifact_stage_count =
    mh1_pipeline_per_layer_kind_count * mh1_pipeline_direction_count
        * SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1 + mh1_pipeline_readout_stage_count;
inline constexpr std::size_t mh1_pipeline_interlude_stage_count =
    mh1_pipeline_stage_count - mh1_pipeline_artifact_stage_count;

// Liveness counts over the table. `live` counts every slot the production
// walk launches (nine artifacts), `superseded` the eight the walk skips, and
// `proof_only` the live slots whose launch would demonstrate a zero adjoint.
// They are derived from the table so a liveness edit cannot leave the
// declared counts stale.
inline constexpr std::size_t mh1_pipeline_slot_count_if(
    const Mh1SlotLiveness liveness)
{
    std::size_t count = 0;
    for (const auto& slot : mh1_pipeline_sequence)
        if (slot.artifact && slot.liveness == liveness)
            ++count;
    return count;
}

inline constexpr std::size_t mh1_pipeline_proof_stage_count = [] {
    std::size_t count = 0;
    for (const auto& slot : mh1_pipeline_sequence)
        if (slot.artifact && slot.proof_only)
            ++count;
    return count;
}();

inline constexpr std::size_t mh1_pipeline_live_stage_count =
    mh1_pipeline_slot_count_if(Mh1SlotLiveness::live);
inline constexpr std::size_t mh1_pipeline_superseded_stage_count =
    mh1_pipeline_slot_count_if(Mh1SlotLiveness::superseded);

static_assert(mh1_pipeline_artifact_stage_count == 17,
    "MH1 sequence v3 must carry 17 artifact slots: one per (kind, layer, "
    "direction) for the four per-layer kinds plus the model-wide readout.");
static_assert(mh1_pipeline_interlude_stage_count == 1,
    "MH1 sequence v3 must dispatch exactly one native interlude ('e').");
static_assert(mh1_pipeline_live_stage_count == 9,
    "MH1 sequence v3 must launch 9 artifact slots in production.");
static_assert(mh1_pipeline_proof_stage_count == 0,
    "MH1 sequence v3 must mark no slot proof-only (the zero-adjoint message "
    "proof is CI-only).");
static_assert(mh1_pipeline_superseded_stage_count == 8,
    "MH1 sequence v3 must mark exactly eight artifact slots superseded (the "
    "conditioning forward/reverse pair, both message forwards, and both "
    "message reverses).");
static_assert(mh1_pipeline_live_stage_count
        + mh1_pipeline_superseded_stage_count
        == mh1_pipeline_artifact_stage_count,
    "MH1 sequence v3 liveness must partition the artifact slots: every "
    "artifact slot is either live or superseded.");

// Position of one artifact slot in the sequence's artifact order — the order
// the bundle declares its stages in and therefore the order the loader's
// admitted `OperatorModule` array is indexed by. A kind/layer/direction absent
// from sequence v3 returns `mh1_pipeline_artifact_stage_count`.
//
// The evaluator's fixed-sequence launcher resolves every module it launches
// through this (kind, layer, direction) identity, never through a stage-name
// string: the sequence table and the admitted module array cannot disagree
// about a slot's position.
constexpr std::size_t mh1_pipeline_artifact_slot_index(
    const Mh1StageKind kind, const std::size_t layer,
    const bool reverse) noexcept
{
    std::size_t position = 0;
    for (const auto& slot : mh1_pipeline_sequence) {
        if (!slot.artifact)
            continue;
        if (slot.kind == kind && slot.layer == layer
            && slot.reverse == reverse)
            return position;
        ++position;
    }
    return mh1_pipeline_artifact_stage_count;
}

constexpr bool mh1_pipeline_artifact_slot_present(
    const Mh1StageKind kind, const std::size_t layer,
    const bool reverse) noexcept
{
    return mh1_pipeline_artifact_slot_index(kind, layer, reverse)
        < mh1_pipeline_artifact_stage_count;
}

// Every slot the production launcher indexes by (kind, layer, direction) must
// exist, so a sequence edit cannot silently leave a launch primitive without
// an admitted module.
constexpr bool mh1_pipeline_launcher_slots_present() noexcept
{
    constexpr std::array<Mh1StageKind, 3> per_layer_kinds{
        Mh1StageKind::radial, Mh1StageKind::message,
        Mh1StageKind::node_program};
    constexpr std::array<bool, 2> directions{false, true};
    for (std::size_t layer = 0;
         layer < SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1; ++layer)
        for (const auto kind : per_layer_kinds)
            for (const bool reverse : directions)
                if (!mh1_pipeline_artifact_slot_present(kind, layer, reverse))
                    return false;
    return mh1_pipeline_artifact_slot_present(
        Mh1StageKind::readout, 0, false);
}

static_assert(mh1_pipeline_launcher_slots_present(),
    "MH1 sequence v3 must carry every artifact slot the production launcher "
    "resolves by (kind, layer, direction).");

const char* mh1_stage_kind_name(Mh1StageKind kind);
bool mh1_stage_kind_from_name(
    std::string_view name, Mh1StageKind& kind) noexcept;

// Index of a slot by its stage name, or `mh1_pipeline_stage_count` when the
// name is absent from sequence v3.
std::size_t mh1_pipeline_stage_index(std::string_view name) noexcept;
const Mh1StageSlot* mh1_pipeline_stage_slot(std::string_view name) noexcept;
const Mh1StageSlot& mh1_pipeline_stage(std::size_t index);

// Packed ABI identity (kind, layer, direction) of one sequence slot. This is
// the token a stage artifact for that slot must embed.
std::uint32_t mh1_stage_slot_code(const Mh1StageSlot& slot);

// Direction of a sequence slot in the ABI vocabulary.
Mh1StageDirection mh1_stage_slot_direction(const Mh1StageSlot& slot);

// Liveness vocabulary name ("live" | "superseded") for manifests and reports.
const char* mh1_slot_liveness_name(Mh1SlotLiveness liveness);

// Whether the production walk launches this artifact slot. Superseded slots
// stay in the bundle's required order but are not launched.
bool mh1_slot_launches(const Mh1StageSlot& slot);

// The sequence's artifact slots in order (the bundle's required stage
// order). Callers index it by position; the array is static.
const std::array<const Mh1StageSlot*, mh1_pipeline_artifact_stage_count>&
mh1_pipeline_artifact_stages();

// The sequence's non-artifact slots in order (the native interlude dispatch
// points). Sequence v3 has exactly one: `e`.
const std::array<const Mh1StageSlot*, mh1_pipeline_interlude_stage_count>&
mh1_pipeline_interlude_stages();

// The whole sequence as the JSON manifest the Python registry and the
// qualification harness read: version, counts, ordered slot table with each
// slot's packed stage code, artifact/interlude/superseded/executed orders.
std::span<const Mh1StageSlot> mh1_pipeline_sequence_for(std::size_t layers);
std::span<const Mh1StageSlot* const> mh1_pipeline_artifact_stages(std::size_t layers);
std::string_view mh1_pipeline_sequence_version_for(std::size_t layers);
nlohmann::json mh1_pipeline_sequence_manifest(std::size_t layers = 2);
constexpr std::uint32_t mh1_stage_code_kind(std::uint32_t code)
{
    return (code & 0xffu) / (2u * SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1);
}
constexpr std::uint32_t mh1_stage_code_layer(std::uint32_t code)
{
    return (code & 0x100u) ? 2u : (code/2u)%SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1;
}

// Validate one declared stage name against sequence v3 and, when a bundle
// names a layer/kind, against the slot's own identity. Rejects
// descriptively with the parameter named.
void validate_mh1_pipeline_stage_identity(
    std::string_view stage, std::string_view kind, std::int32_t layer);

} // namespace symmetrix::mh1_pipeline
