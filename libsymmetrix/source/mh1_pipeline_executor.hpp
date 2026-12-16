#pragma once

// MH1 pipeline executor (M2 Task 2, payload-carrying bindings from M3 Task 1,
// liveness from M5 Task 2): bundle admission plus a fixed-sequence walk over
// `mh1_pipeline_sequence.hpp`. It mirrors
// `MACEKokkos::execute_foundation_pipeline` in structure — admit the bundle
// against the packet extents and the loaded model, then launch the artifact
// slots in sequence order and dispatch every other slot to a native interlude
// — but its launches and interlude calls are *injected* callables instead of
// `OperatorModule` entry points. That keeps the sequence walk, admission, and
// dispatch accounting testable - and lets the qualification tests hand in real
// launches of the compiled stage artifacts.
//
// Qualification harness only. MH1 production execution is the evaluator-owned
// fixed launcher: `MaceNonlinearKokkosT::execute_mh1_pipeline_forward/reverse`
// call the typed stage primitives in `mh1_pipeline_forward.hpp` /
// `mh1_pipeline_reverse.hpp` explicitly, in sequence-v3 order, with no injected
// production launcher and no second production walker. This header's walk is
// reached by tests, never by the Python calculator, the CLI, or LAMMPS.
//
// Two properties are load-bearing here:
//
// - Bundle compatibility is exact. A bundle whose declared sequence version
//   is not `mh1_pipeline_sequence_version` is rejected as incompatible,
//   never adapted: adding a slot kind, reordering, or changing the layer
//   repetition is a native change and a sequence-version bump. Sequence v3
//   (M5 Task 2) is the current literal; a v2 bundle is incompatible.
// - Liveness is metadata, never admission relaxation. A bundle must declare
//   all 17 artifact stages in sequence order even though the walk launches
//   11: six superseded slots are skipped (their work is folded into a later
//   slot) and two live proof-only slots launch to demonstrate a zero adjoint.
//   The production launcher honors the same table and the same accounting.
//   MH0 is untouched: no foundation identity, packet, cache key, or stage
//   order is read.
//
// The walk carries one payload (`Mh1PipelineSlotState`) through every slot, so
// a native interlude and the stage that follows it share the same buffers: the
// forward pass fills them in sequence order and the reverse mirror consumes
// them in descending order. The executor does not interpret the payload's
// tensors — it owns the carrier and the dispatch, and each slot writes the
// fields its stage contract declares. The carrier is a host+device Kokkos view
// holder owned by the walk's workspace (`mh1_pipeline_workspace.hpp`), which is
// also the only allocation point and the source of the packet's arenas; this is
// an internal binding signature, not a bundle-ABI change. The carrier is
// process-local and never serialized.
//
// The interlude seams themselves live in `mh1_interlude_seams.hpp` and in the
// monolith: this executor owns the *dispatch points*, and the slots that have
// a seam today (the forward-pass primitives) are the ones a caller can
// register. A slot with no registered handler refuses descriptively instead of
// silently doing nothing.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "mh1_pipeline_packet.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "mh1_pipeline_workspace.hpp"

namespace symmetrix::mh1_pipeline {

// One stage artifact as a bundle declares it. Identity only: the loader (M3
// Task 1) is what materializes a module from `path`; admission validates the
// declaration and never touches the file.
struct Mh1PipelineStageRequest {
    std::string stage;
    std::string kind;
    std::int32_t layer = -1;
    std::string variant;
    std::string artifact_id;
    std::string path;
    std::string cache_key;
    std::string stage_fingerprint;
    std::string access;
    std::string access_sha256;
    // Artifact-local identity the loader verifies: the emitted topology the
    // artifact embeds, the build target, and the artifact bytes' digest.
    nlohmann::json topology;
    std::string target;
    std::string artifact_sha256;
    // True when `path` is an installed package entry (artifact + per-stage
    // manifest, no retained source). The bundle declares it per stage; the
    // module loader then verifies the installed record instead of
    // recomputing a source identity that is not on disk.
    bool source_free = false;
};

// Admitted bundle: the declared topology, the exact sequence version it was
// prepared for, and the artifact requests in sequence order.
struct Mh1PipelineAdmission {
    std::string sequence_version;
    Mh1PipelineTopology topology;
    std::vector<Mh1PipelineStageRequest> stages;
};

// Bundle admission. Rejects descriptively — parameter named, both values —
// when
//
//   * the declared sequence version is absent or not the native literal;
//   * the stage list is not exactly the sequence's artifact slots in order
//     (wrong stage name, missing stage, extra stage, duplicated stage);
//   * a stage's declared kind/layer contradicts the sequence slot;
//   * a stage's layer lies outside the declared packet layer count;
//   * a packet arena the stage kind consumes has zero extent;
//   * the three-party packet/bundle/model admission (Task 1) fails; or
//   * a stage slot is empty: an empty slot is refused with the slot named
//     rather than executed as a no-op, so a partial bundle can never walk the
//     sequence as if it were complete.
//
// `bundle` is the bundle manifest projection: see `mh1_pipeline_bundle_json`
// on the Python side. `packet_extents` and `model_topology` use the Task 1
// declared-topology projection (identity literal included).
Mh1PipelineAdmission admit_mh1_pipeline_bundle(
    const nlohmann::json& bundle, const nlohmann::json& packet_extents,
    const nlohmann::json& model_topology);

// Sequence manifest: sequence version, stage count, artifact-slot count, the
// live/superseded/proof counts, the slot table in execution order (with each
// slot's liveness and proof flag), and the artifact slot names. The Python
// side reads this to single-source the version literal, pin order integrity,
// and derive the executed order without re-encoding liveness.
nlohmann::json mh1_pipeline_sequence_manifest();

// Artifact launch for one slot: `artifact_index` is the position in the
// sequence's artifact-slot order (the bundle's stage order), and `state` is
// the walk's payload, shared with every other slot.
using Mh1StageLauncher = std::function<void(
    std::size_t artifact_index, const Mh1StageSlot& slot,
    const Mh1PipelineStageRequest& request, Mh1PipelineSlotState& state)>;

// Native interlude call for one non-artifact slot.
using Mh1InterludeHandler = std::function<void(std::size_t slot_index,
    const Mh1StageSlot& slot, Mh1PipelineSlotState& state)>;

struct Mh1PipelineExecutionBindings {
    Mh1StageLauncher launch_stage;
    Mh1InterludeHandler dispatch_interlude;
    // Optional capture hook: called once per launched stage and once per
    // dispatched interlude, in sequence order, with the slot's sequence index.
    std::function<void(std::size_t slot_index, const Mh1StageSlot& slot)> on_slot;
};

// What one sequence walk did. `order` is the executed slot names in sequence
// order — every slot the walk actually ran (the launched artifacts plus the
// dispatched interlude), with superseded slots excluded — which is what order
// assertions compare against. `superseded` is the skipped artifact slots in
// sequence order; `proof_launches` is the subset of `artifact_launches` whose
// slot is proof-only.
struct Mh1PipelineExecution {
    std::vector<std::string> order;
    std::vector<std::string> superseded;
    std::size_t artifact_launches = 0;
    std::size_t proof_launches = 0;
    std::size_t superseded_skips = 0;
    std::size_t interlude_dispatches = 0;
};

// Walk sequence v3: live artifact slots launch their admitted stage artifact
// in order, superseded artifact slots are reported and skipped (their
// artifacts must still be present in the admitted bundle), every other slot
// dispatches to the native interlude, and every slot sees the same payload. A
// missing binding for a slot the sequence requires refuses descriptively,
// naming the slot and the binding kind, so a partially wired executor can
// never report a completed sequence.
Mh1PipelineExecution execute_mh1_pipeline(
    const Mh1PipelineAdmission& admission,
    const Mh1PipelineExecutionBindings& bindings,
    Mh1PipelineSlotState& state);

} // namespace symmetrix::mh1_pipeline
