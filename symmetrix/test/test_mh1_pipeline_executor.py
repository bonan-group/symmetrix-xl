"""MH1 stage sequence, bundle admission, and interlude seam parity.

Covers the M2 Task-2 proof obligations as sequence v3 (M5 Task 2, liveness)
restates them:

- the native sequence table is the fixed MH1 execution order: 18 slots, the
  per-layer forward repetition, the descending reverse mirror, seventeen
  artifact slots (11 live, two of them proof-only; six superseded), and the
  one remaining native interlude (`e`);
- the sequence version literal is single-sourced Python<->native with a
  fail-closed cross-check (the ABI-4 pattern the packet identity uses), and a
  v2 bundle is rejected as incompatible rather than adapted;
- bundle admission rejects every incompatible bundle descriptively with the
  parameter named and both values: a different sequence version (never
  adapted), a reordered/missing/extra stage, and a stage whose declared kind,
  layer, or packet arena contradicts the sequence;
- a bundle naming no artifact for a slot is refused with the slot named,
  rather than walked as a no-op;
- the executor walks the sequence with recording bindings and reports the
  executed order, handing every slot the same payload;
- each extracted interlude seam reproduces its documented block against an
  independent NumPy reference.

Ruling 5 (M2 ledger) governs the numerical comparisons: the whole-module
MH1 oracle's node energies are bit-stable across repeated evaluator calls
while its forces are atomically non-deterministic, so the oracle-side test
asserts energies by digest and forces by tolerance, and the per-seam tests
(forward-pass blocks, no atomics) compare against NumPy at float32
precision.
"""

from __future__ import annotations

import copy
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mace_nonlinear_execution_contract import make_execution_mh1_v4_contract
from symmetrix.mh1_pipeline_topology import (
    MH1_SEQUENCE_VERSION,
    admit_mh1_pipeline_bundle,
    execute_mh1_pipeline,
    mh1_model_extents,
    mh1_packet_extents,
    mh1_pipeline_artifact_stages,
    mh1_pipeline_bundle_json,
    mh1_pipeline_executed_stages,
    mh1_pipeline_interlude_stages,
    mh1_pipeline_sequence_manifest,
    mh1_pipeline_stage_request,
    mh1_pipeline_superseded_stages,
)

TEST_DIRECTORY = Path(__file__).resolve().parent

# The qualified shape the sequence tests run on: the same (8, 4, 8, 2, [7, 9])
# fixture Task 1 pins, so packet extents are already known-good there.
QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])

# Recorded whole-module oracle digest for the generic MH1 path on the model
# above. Energies are bit-stable across evaluator calls (Ruling 5); the digest
# was captured before the interlude seam extraction and re-asserts here that
# routing the five monolith blocks through the seams left the oracle's math
# untouched.
# M4 Task 13 close-out re-pin (R-M4.28/R-M4.53): the value is build-state
# dependent and backend-dependent, so it is pinned per execution space on the
# close-out clean build. The CPU token is also the host-domain token
# ``test_mh1_pipeline_boundary.ORACLE_ENERGIES_SHA256_CPU``; the two domains
# are never cross-compared.
# M5 Task 10 close-out re-pin (T9 item B ruling): the token is a deterministic
# function of (source content, build config), so it is re-taken once per
# source revision on the qualified build. CPU acc5141d... and CUDA
# e1f6f08f... were recorded on the close-out tree (source content
# 67497c4c..., native f8a3cf89...; CPU extension 8015dc7f..., CUDA13-sm120
# extension b1584473... at its venv install location). The CUDA value equals
# the M3-era recording; the movement is explained by the source-content
# revision (27 libsymmetrix files since the M4 pin), not by a runtime or
# build-root effect.
ORACLE_ENERGIES_SHA256_CPU = (
    "acc5141d121f3c99a3a6991ec8139c5bb3018c76101186426480c23582ca1a48"
)
ORACLE_ENERGIES_SHA256_CUDA = (
    "e1f6f08faf950877164752727b6d8f678b51ce2dd1d1ab893e049cbbccbdfd6a"
)
ORACLE_ENERGIES_SHA256 = ORACLE_ENERGIES_SHA256_CPU


def oracle_energies_sha256():
    """The whole-module oracle token for the active execution space."""

    backend = str(_native()._backend_build_info()["backend"])
    if backend == "cuda":
        return ORACLE_ENERGIES_SHA256_CUDA
    return ORACLE_ENERGIES_SHA256_CPU


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _digest(values):
    return sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def mh1_artifact():
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    return data, make_execution_mh1_v4_contract(data)


@pytest.fixture(scope="module")
def mh1_extents(mh1_artifact):
    data, contract = mh1_artifact
    return mh1_packet_extents(contract), mh1_model_extents(data)


@pytest.fixture(scope="module")
def artifact_slots():
    return [
        slot for slot in mh1_pipeline_sequence_manifest()["slots"] if slot["artifact"]
    ]


def _stage_requests(artifact_slots):
    return [
        mh1_pipeline_stage_request(slot["stage"], slot["kind"], slot["layer"])
        for slot in artifact_slots
    ]


@pytest.fixture(scope="module")
def qualified_bundle(mh1_extents, artifact_slots):
    packet, model = mh1_extents
    return (
        packet,
        model,
        mh1_pipeline_bundle_json(packet, _stage_requests(artifact_slots)),
    )


# --------------------------------------------------------------------------
# Sequence table integrity
# --------------------------------------------------------------------------


def test_sequence_table_is_the_fixed_eighteen_slot_order():
    manifest = mh1_pipeline_sequence_manifest()
    assert manifest["sequence_version"] == MH1_SEQUENCE_VERSION
    assert manifest["stage_count"] == 18
    assert manifest["layer_count"] == 2
    assert [slot["index"] for slot in manifest["slots"]] == list(range(18))
    assert [slot["stage"] for slot in manifest["slots"]] == [
        "e",
        "r0_forward",
        "c0_forward",
        "m0_forward",
        "h0_forward",
        "r1_forward",
        "c1_forward",
        "m1_forward",
        "h1_forward",
        "readout",
        "h1_reverse",
        "m1_reverse",
        "c1_reverse",
        "r1_reverse",
        "h0_reverse",
        "m0_reverse",
        "c0_reverse",
        "r0_reverse",
    ]


def test_sequence_version_is_single_sourced_python_native():
    # The accessor fails closed on Python<->native drift, so a successful read
    # is the equality proof rather than a coincidence of two literals.
    assert mh1_pipeline_sequence_manifest()["sequence_version"] == (
        MH1_SEQUENCE_VERSION
    )
    assert MH1_SEQUENCE_VERSION == "symmetrix.mh1-sequence/3"


def test_sequence_repeats_the_layer_body_per_layer():
    slots = mh1_pipeline_sequence_manifest()["slots"]
    forward = [slot for slot in slots if not slot["reverse"]]
    # Model-wide slots bracket the per-layer body.
    assert forward[0]["stage"] == "e" and forward[0]["kind"] == "embedding"
    assert forward[-1]["stage"] == "readout"
    body = forward[1:-1]
    assert len(body) == 2 * 4
    expected_kinds = ("radial", "conditioning", "message", "node_program")
    for position, slot in enumerate(body):
        assert slot["layer"] == position // 4, slot["stage"]
        assert slot["kind"] == expected_kinds[position % 4], slot["stage"]


def test_sequence_reverse_is_the_descending_mirror():
    slots = mh1_pipeline_sequence_manifest()["slots"]
    forward = [slot for slot in slots if not slot["reverse"]]
    reverse = [slot for slot in slots if slot["reverse"]]
    body = forward[1:-1]
    assert len(reverse) == len(body)
    assert [slot["stage"] for slot in reverse] == [
        slot["stage"].replace("_forward", "_reverse") for slot in reversed(body)
    ]
    for mirror, original in zip(reverse, reversed(body)):
        assert mirror["kind"] == original["kind"]
        assert mirror["layer"] == original["layer"]


def test_sequence_artifact_slots_are_the_bundle_stage_order():
    manifest = mh1_pipeline_sequence_manifest()
    assert manifest["artifact_stage_count"] == 17
    assert manifest["interlude_stage_count"] == 1
    assert mh1_pipeline_artifact_stages() == [
        "r0_forward",
        "c0_forward",
        "m0_forward",
        "h0_forward",
        "r1_forward",
        "c1_forward",
        "m1_forward",
        "h1_forward",
        "readout",
        "h1_reverse",
        "m1_reverse",
        "c1_reverse",
        "r1_reverse",
        "h0_reverse",
        "m0_reverse",
        "c0_reverse",
        "r0_reverse",
    ]
    # Sequence v2 extracts every slot except the model-wide embedding: `e`
    # stays a permanent native interlude (no reverse slot, no adjoint
    # consumers), and c/h/readout become artifacts.
    assert mh1_pipeline_interlude_stages() == ["e"]
    artifact_mirror = [
        (slot["stage"], slot["kind"], slot["layer"], slot["reverse"])
        for slot in manifest["slots"]
        if slot["artifact"]
    ]
    assert artifact_mirror == [
        ("r0_forward", "radial", 0, False),
        ("c0_forward", "conditioning", 0, False),
        ("m0_forward", "message", 0, False),
        ("h0_forward", "node_program", 0, False),
        ("r1_forward", "radial", 1, False),
        ("c1_forward", "conditioning", 1, False),
        ("m1_forward", "message", 1, False),
        ("h1_forward", "node_program", 1, False),
        ("readout", "readout", 0, False),
        ("h1_reverse", "node_program", 1, True),
        ("m1_reverse", "message", 1, True),
        ("c1_reverse", "conditioning", 1, True),
        ("r1_reverse", "radial", 1, True),
        ("h0_reverse", "node_program", 0, True),
        ("m0_reverse", "message", 0, True),
        ("c0_reverse", "conditioning", 0, True),
        ("r0_reverse", "radial", 0, True),
    ]
    # The artifact slots are exactly the sequence's artifact rows, so a slot
    # flag and the bundle order cannot drift apart.
    assert [slot["stage"] for slot in manifest["slots"] if slot["artifact"]] == (
        mh1_pipeline_artifact_stages()
    )


def test_sequence_liveness_is_pinned_and_partitions_the_artifacts():
    """Sequence v3: nine live launches, eight superseded, no proof-only slot.

    Admission still requires all 17 artifacts, so liveness is reported
    metadata: the eight superseded slots keep their bundle rows and their
    artifacts and the walk skips their launch. The two message reverses are
    among them: their zero-adjoint proof is CI-only.
    """

    manifest = mh1_pipeline_sequence_manifest()
    assert manifest["artifact_stage_count"] == 17
    assert manifest["live_stage_count"] == 9
    assert manifest["superseded_stage_count"] == 8
    assert manifest["proof_stage_count"] == 0
    assert manifest["interlude_stage_count"] == 1
    slots = {slot["stage"]: slot for slot in manifest["slots"]}
    assert [
        stage for stage, slot in slots.items() if slot["liveness"] == "superseded"
    ] == [
        "c0_forward",
        "m0_forward",
        "c1_forward",
        "m1_forward",
        "m1_reverse",
        "c1_reverse",
        "m0_reverse",
        "c0_reverse",
    ]
    assert mh1_pipeline_superseded_stages() == [
        "c0_forward",
        "m0_forward",
        "c1_forward",
        "m1_forward",
        "m1_reverse",
        "c1_reverse",
        "m0_reverse",
        "c0_reverse",
    ]
    assert [stage for stage, slot in slots.items() if slot["proof_only"]] == []
    # Every slot is live or superseded; only artifacts are ever superseded.
    for slot in manifest["slots"]:
        assert slot["liveness"] in ("live", "superseded")
        if not slot["artifact"]:
            assert slot["liveness"] == "live" and slot["proof_only"] is False
    live_artifacts = [
        slot["stage"]
        for slot in manifest["slots"]
        if slot["artifact"] and slot["liveness"] == "live"
    ]
    assert len(live_artifacts) == 9
    assert live_artifacts == (
        [
            stage
            for stage in mh1_pipeline_artifact_stages()
            if stage not in mh1_pipeline_superseded_stages()
        ]
    )
    # The executed order is the sequence minus the superseded artifact slots;
    # it is the order the walk reports.
    assert mh1_pipeline_executed_stages() == [
        slot["stage"]
        for slot in manifest["slots"]
        if not (slot["artifact"] and slot["liveness"] == "superseded")
    ]
    assert mh1_pipeline_executed_stages() == [
        "e",
        "r0_forward",
        "h0_forward",
        "r1_forward",
        "h1_forward",
        "readout",
        "h1_reverse",
        "r1_reverse",
        "h0_reverse",
        "r0_reverse",
    ]


def test_stage_kind_vocabulary_is_closed():
    native = _native()
    for kind in (
        "embedding",
        "radial",
        "conditioning",
        "message",
        "node_program",
        "readout",
    ):
        assert native._mh1_pipeline_stage_kind(kind) == kind
    with pytest.raises(ValueError, match="closed vocabulary"):
        native._mh1_pipeline_stage_kind("graphwide")


# --------------------------------------------------------------------------
# Bundle admission
# --------------------------------------------------------------------------


def test_admission_accepts_the_sequence_ordered_bundle(
    qualified_bundle,
    artifact_slots,
):
    packet, model, bundle = qualified_bundle
    admission = admit_mh1_pipeline_bundle(
        bundle, copy.deepcopy(packet), copy.deepcopy(model)
    )
    assert admission["sequence_version"] == MH1_SEQUENCE_VERSION
    assert [stage["stage"] for stage in admission["stages"]] == (
        mh1_pipeline_artifact_stages()
    )
    assert [stage["kind"] for stage in admission["stages"]] == [
        slot["kind"] for slot in artifact_slots
    ]


def test_admission_rejects_a_v2_bundle_as_incompatible(qualified_bundle):
    # Ruling 1: flipping the slot liveness/executed order is a sequence
    # change, so a bundle prepared for v2 is incompatible and is never adapted.
    packet, model, bundle = qualified_bundle
    foreign = dict(bundle, sequence_version="symmetrix.mh1-sequence/2")
    with pytest.raises(ValueError, match="sequence_version") as error:
        admit_mh1_pipeline_bundle(foreign, copy.deepcopy(packet), copy.deepcopy(model))
    message = str(error.value)
    assert "'symmetrix.mh1-sequence/2' != 'symmetrix.mh1-sequence/3'" in message
    assert "never adapted" in message


def test_admission_rejects_a_missing_sequence_version(qualified_bundle):
    packet, model, bundle = qualified_bundle
    absent = dict(bundle)
    del absent["sequence_version"]
    with pytest.raises(ValueError, match="sequence_version") as error:
        admit_mh1_pipeline_bundle(absent, copy.deepcopy(packet), copy.deepcopy(model))
    assert "is missing the declared sequence_version literal" in str(error.value)


def test_admission_rejects_a_reordered_stage(qualified_bundle):
    packet, model, bundle = qualified_bundle
    reordered = copy.deepcopy(bundle)
    reordered["stages"][0], reordered["stages"][1] = (
        reordered["stages"][1],
        reordered["stages"][0],
    )
    with pytest.raises(ValueError, match="stage order") as error:
        admit_mh1_pipeline_bundle(
            reordered, copy.deepcopy(packet), copy.deepcopy(model)
        )
    message = str(error.value)
    assert "position 0 declares 'c0_forward'" in message
    assert "requires 'r0_forward'" in message


def test_admission_rejects_a_missing_and_an_extra_stage(qualified_bundle):
    packet, model, bundle = qualified_bundle
    required = len(mh1_pipeline_artifact_stages())
    missing = copy.deepcopy(bundle)
    del missing["stages"][-1]
    with pytest.raises(ValueError, match="stages") as missing_error:
        admit_mh1_pipeline_bundle(missing, copy.deepcopy(packet), copy.deepcopy(model))
    assert f"declares {required - 1} stages" in str(missing_error.value)
    assert f"requires {required} artifact stages" in str(missing_error.value)
    extra = copy.deepcopy(bundle)
    extra["stages"].append(copy.deepcopy(extra["stages"][-1]))
    with pytest.raises(ValueError, match="stages") as extra_error:
        admit_mh1_pipeline_bundle(extra, copy.deepcopy(packet), copy.deepcopy(model))
    assert f"declares {required + 1} stages" in str(extra_error.value)


def test_admission_keeps_requiring_superseded_artifacts(qualified_bundle):
    """Liveness is metadata: a superseded slot's artifact is still required.

    Dropping only `c0_forward` (superseded, never launched) must still be
    refused, because the bundle contract is the 17-stage sequence and the
    executor's skip is a runtime decision, not an admission relaxation.
    """

    packet, model, bundle = qualified_bundle
    reduced = copy.deepcopy(bundle)
    superseded_index = mh1_pipeline_artifact_stages().index("c0_forward")
    del reduced["stages"][superseded_index]
    with pytest.raises(ValueError, match="stages") as error:
        admit_mh1_pipeline_bundle(reduced, copy.deepcopy(packet), copy.deepcopy(model))
    message = str(error.value)
    assert "declares 16 stages" in message
    assert "requires 17 artifact stages" in message


def test_admission_rejects_a_stage_whose_layer_contradicts_the_sequence(
    qualified_bundle,
):
    packet, model, bundle = qualified_bundle
    wrong_layer = copy.deepcopy(bundle)
    wrong_layer["stages"][0]["layer"] = 1
    with pytest.raises(ValueError, match="layer") as error:
        admit_mh1_pipeline_bundle(
            wrong_layer, copy.deepcopy(packet), copy.deepcopy(model)
        )
    message = str(error.value)
    assert "'r0_forward' declares layer 1" in message
    assert "assigns it layer 0" in message


def test_admission_rejects_a_stage_whose_kind_contradicts_the_sequence(
    qualified_bundle,
):
    packet, model, bundle = qualified_bundle
    wrong_kind = copy.deepcopy(bundle)
    wrong_kind["stages"][0]["kind"] = "message"
    with pytest.raises(ValueError, match="kind") as error:
        admit_mh1_pipeline_bundle(
            wrong_kind, copy.deepcopy(packet), copy.deepcopy(model)
        )
    message = str(error.value)
    assert "'r0_forward' declares kind 'message'" in message
    assert "assigns it kind 'radial'" in message


def test_admission_rejects_an_unknown_stage_name(qualified_bundle):
    packet, model, bundle = qualified_bundle
    unknown = copy.deepcopy(bundle)
    unknown["stages"][0]["stage"] = "r0_forward_extra"
    with pytest.raises(ValueError, match="stage order") as error:
        admit_mh1_pipeline_bundle(unknown, copy.deepcopy(packet), copy.deepcopy(model))
    assert "declares 'r0_forward_extra'" in str(error.value)


def test_admission_rejects_a_packet_arena_the_stage_consumes_at_zero(
    mh1_extents,
    artifact_slots,
):
    # A consistently-declared packet/bundle/model triple whose layer-1 message
    # arena is zero is refused with the arena named: a message stage would
    # dereference it.
    packet, model = mh1_extents
    zeroed = copy.deepcopy(packet)
    zeroed["layer_1"]["conditioned_mlp"] = 0
    zeroed_model = copy.deepcopy(model)
    zeroed_model["layer_1"]["conditioned_mlp"] = 0
    bundle = mh1_pipeline_bundle_json(zeroed, _stage_requests(artifact_slots))
    with pytest.raises(ValueError, match="layer_1.conditioned_mlp") as error:
        admit_mh1_pipeline_bundle(bundle, zeroed, zeroed_model)
    message = str(error.value)
    assert "layer_1.conditioned_mlp: 0 is not a positive extent" in message


def test_admission_rejects_a_bundle_topology_that_disagrees_with_the_packet(
    qualified_bundle,
):
    packet, model, bundle = qualified_bundle
    drifted = copy.deepcopy(bundle)
    # The top-level width is a declared maximum; a bundle that disagrees with
    # the packet must move a per-layer value (here the lower-width layer, so
    # the maximum itself is unchanged) to reach the three-party comparison.
    drifted["topology"]["layer_0"]["channels"] += 1
    with pytest.raises(ValueError, match="admission failed") as error:
        admit_mh1_pipeline_bundle(drifted, copy.deepcopy(packet), copy.deepcopy(model))
    message = str(error.value)
    # The layer prefix distinguishes a per-layer width mismatch from the
    # packet-global comparison this branch removed.
    assert "layer_0.channels:" in message and "(packet != bundle)" in message


def test_admission_rejects_two_layer_artifacts_for_three_interactions(
    mh1_extents,
    artifact_slots,
):
    packet, model = mh1_extents
    triple = []
    for source in (packet, packet, model):
        widened = copy.deepcopy(source)
        widened["layers"] += 1
        triple.append(widened)
    bundle = mh1_pipeline_bundle_json(triple[1], _stage_requests(artifact_slots))
    with pytest.raises(
        ValueError, match="declares 17 stages.*requires 25 artifact stages"
    ):
        admit_mh1_pipeline_bundle(bundle, triple[0], triple[2])


@pytest.mark.parametrize("field", ["artifact_id", "path"])
def test_admission_refuses_an_empty_artifact_slot(qualified_bundle, field):
    packet, model, bundle = qualified_bundle
    empty = copy.deepcopy(bundle)
    empty["stages"][2][field] = ""
    with pytest.raises(ValueError, match="empty artifact slot") as error:
        admit_mh1_pipeline_bundle(empty, copy.deepcopy(packet), copy.deepcopy(model))
    message = str(error.value)
    assert "'m0_forward' is an empty artifact slot" in message
    assert "must name a built artifact for every artifact slot" in message


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("topology", None, "parameter 'topology' is missing"),
        ("topology", "[1, 2]", "parameter 'topology' must be an object"),
        ("target", None, "parameter 'target' is missing"),
        ("target", "", "declares an empty target"),
        ("artifact_sha256", "", "artifact_sha256 is not a 64-digit hexadecimal digest"),
    ],
)
def test_admission_refuses_a_malformed_artifact_local_identity(
    qualified_bundle, field, value, match
):
    """The M3 loader verifies topology/target/byte identity, so admission
    requires them to be well-formed even though it never opens the artifact."""
    packet, model, bundle = qualified_bundle
    malformed = copy.deepcopy(bundle)
    if value is None:
        del malformed["stages"][1][field]
    else:
        malformed["stages"][1][field] = value
    with pytest.raises(ValueError, match=match) as error:
        admit_mh1_pipeline_bundle(
            malformed, copy.deepcopy(packet), copy.deepcopy(model)
        )
    assert field in str(error.value)


@pytest.mark.parametrize("field", ["cache_key", "stage_fingerprint", "access_sha256"])
def test_admission_refuses_a_digest_that_is_not_hex(qualified_bundle, field):
    packet, model, bundle = qualified_bundle
    malformed = copy.deepcopy(bundle)
    malformed["stages"][1][field] = "not-a-digest"
    with pytest.raises(ValueError, match=field) as error:
        admit_mh1_pipeline_bundle(
            malformed, copy.deepcopy(packet), copy.deepcopy(model)
        )
    assert f"{field} is not a 64-digit hexadecimal digest" in str(error.value)


def test_admission_refuses_an_access_declaration_that_is_not_an_object(
    qualified_bundle,
):
    packet, model, bundle = qualified_bundle
    malformed = copy.deepcopy(bundle)
    malformed["stages"][0]["access"] = "[1, 2, 3]"
    with pytest.raises(ValueError, match="access declaration") as error:
        admit_mh1_pipeline_bundle(
            malformed, copy.deepcopy(packet), copy.deepcopy(model)
        )
    assert "'r0_forward' access declaration must be a JSON object" in str(error.value)


# --------------------------------------------------------------------------
# Executor sequence walk
# --------------------------------------------------------------------------


def test_execution_reports_the_liveness_aware_order(qualified_bundle):
    packet, model, bundle = qualified_bundle
    result = execute_mh1_pipeline(bundle, copy.deepcopy(packet), copy.deepcopy(model))
    manifest = mh1_pipeline_sequence_manifest()
    # The walk runs 10 slots: the nine live artifacts plus the `e` interlude.
    # The eight superseded artifact slots are reported, not launched.
    assert result["order"] == mh1_pipeline_executed_stages()
    assert result["artifact_launches"] == 9
    assert result["proof_launches"] == 0
    assert result["superseded_skips"] == 8
    assert result["interlude_dispatches"] == 1
    assert result["superseded"] == mh1_pipeline_superseded_stages()
    launched_stages = [
        stage
        for stage in mh1_pipeline_artifact_stages()
        if stage not in mh1_pipeline_superseded_stages()
    ]
    assert [entry["stage"] for entry in result["launches"]] == launched_stages
    # Indexes stay the bundle's artifact positions (admission still requires
    # all 17 artifacts in sequence order), so the skipped slots leave holes.
    assert [entry["artifact_index"] for entry in result["launches"]] == [
        index
        for index, stage in enumerate(mh1_pipeline_artifact_stages())
        if stage in launched_stages
    ]
    assert [entry["proof_only"] for entry in result["launches"]] == [False] * len(
        launched_stages
    )
    assert [entry["slot_index"] for entry in result["interludes"]] == [
        slot["index"] for slot in manifest["slots"] if not slot["artifact"]
    ]
    # The launch order interleaves with the one interlude exactly as the
    # sequence says: `e` first, then every live slot from the forward pass,
    # the readout, and the descending mirror (the superseded c/m-forward,
    # c/m-reverse slots are present in the bundle but absent from the walk).
    assert [entry["stage"] for entry in result["launches"]] == [
        "r0_forward",
        "h0_forward",
        "r1_forward",
        "h1_forward",
        "readout",
        "h1_reverse",
        "r1_reverse",
        "h0_reverse",
        "r0_reverse",
    ]


@pytest.mark.parametrize("depth", [1, 3])
def test_execution_uses_the_admitted_depth(depth):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, model = _make_generalized_mh1(QUALIFIED_SHAPE, num_interactions=depth)
    packet = mh1_packet_extents(make_execution_mh1_v4_contract(model))
    manifest = mh1_pipeline_sequence_manifest(depth)
    artifacts = [slot for slot in manifest["slots"] if slot["artifact"]]
    bundle = mh1_pipeline_bundle_json(packet, _stage_requests(artifacts))
    result = execute_mh1_pipeline(bundle, packet, mh1_model_extents(model))
    assert result["payload"].layer_count == depth
    assert result["order"] == manifest["executed_stages"]
    assert len(result["launches"]) == 4 * depth + 1
    assert len(result["interludes"]) == 1


def test_execution_hands_every_slot_the_same_payload(qualified_bundle):
    """One payload per walk: the interlude writes what the next stage reads."""
    packet, model, bundle = qualified_bundle
    seen = []

    def launch(artifact_index, entry, payload):
        seen.append(("launch", entry["stage"], payload))
        if entry["stage"] == "r0_forward":
            # The interlude's write is visible here: same carrier, same
            # buffers, in sequence order.
            assert payload.layer(0).embeddings.tolist() == [1.0, 2.0]
            payload.layer(0).messages = np.array([3.0, 4.0], dtype=np.float32)

    def interlude(slot_index, entry, payload):
        seen.append(("interlude", entry["stage"], payload))
        assert entry["stage"] == "e"
        assert payload.layer_count == 2
        payload.num_nodes = 2
        payload.layer(0).embeddings = np.array([1.0, 2.0], dtype=np.float32)

    result = execute_mh1_pipeline(
        bundle,
        copy.deepcopy(packet),
        copy.deepcopy(model),
        launch_stage=launch,
        dispatch_interlude=interlude,
    )
    payloads = {id(entry[2]) for entry in seen}
    assert len(payloads) == 1
    assert [entry[1] for entry in seen[:2]] == ["e", "r0_forward"]
    payload = result["payload"]
    assert payload is seen[0][2]
    assert payload.num_nodes == 2
    np.testing.assert_array_equal(
        payload.layer(0).messages, np.array([3.0, 4.0], dtype=np.float32)
    )
    # A returned payload continues the same carrier on the next walk.
    again = execute_mh1_pipeline(
        bundle, copy.deepcopy(packet), copy.deepcopy(model), payload=payload
    )
    assert again["payload"] is payload


def test_execution_is_deterministic_across_repeats(qualified_bundle):
    packet, model, bundle = qualified_bundle
    first = execute_mh1_pipeline(bundle, copy.deepcopy(packet), copy.deepcopy(model))
    second = execute_mh1_pipeline(bundle, copy.deepcopy(packet), copy.deepcopy(model))
    assert first["order"] == second["order"]
    assert first["launches"] == second["launches"]
    assert first["interludes"] == second["interludes"]


def test_execution_refuses_a_bundle_it_cannot_admit(qualified_bundle):
    packet, model, bundle = qualified_bundle
    reordered = copy.deepcopy(bundle)
    reordered["stages"][0], reordered["stages"][1] = (
        reordered["stages"][1],
        reordered["stages"][0],
    )
    with pytest.raises(ValueError, match="stage order"):
        execute_mh1_pipeline(reordered, copy.deepcopy(packet), copy.deepcopy(model))


# --------------------------------------------------------------------------
# Per-seam parity against an independent NumPy reference
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kokkos():
    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _seam(kokkos, name):
    binding = getattr(kokkos, name, None)
    if binding is None:
        pytest.skip(f"{name} is a Kokkos qualification binding")
    return binding


def test_seam_embedding_attributes_matches_numpy(kokkos):
    """Monolith :3765-3770: one-hot attrs + product elements."""
    seam = _seam(kokkos, "_mh1_seam_embedding_attributes")
    node_types = np.array([0, 1, 2, 0, 2, 1], dtype=np.int32)
    model_indices = np.array([3, 1, 2, 0], dtype=np.int32)
    attrs = np.zeros((node_types.size, model_indices.size), dtype=np.float32)
    attributes, elements = seam(node_types, model_indices, attrs)
    expected_elements = model_indices[node_types]
    assert np.array_equal(elements, expected_elements)
    expected_attrs = np.zeros_like(attrs)
    for node, element in enumerate(expected_elements):
        expected_attrs[node, element] = 1.0
    assert np.array_equal(attributes, expected_attrs)
    # One-hot: each row sums to exactly one.
    assert np.all(attributes.sum(axis=1) == np.float32(1.0))


def test_seam_density_transform_matches_numpy(kokkos):
    """Monolith :5014-5019: raw density and its tanh-square basis."""
    seam = _seam(kokkos, "_mh1_seam_density_transform")
    raw_values = np.array(
        [[0.0], [0.25], [-0.5], [1.75], [3.0], [-2.25]], dtype=np.float32
    )
    raw, base = seam(raw_values)
    expected_raw = raw_values[:, 0]
    # float32 kernel: tanh is evaluated in the model precision, so the
    # reference computes in float64 and compares at float32 resolution.
    expected_base = np.tanh(raw_values[:, 0].astype(np.float64) ** 2).astype(np.float32)
    assert np.array_equal(raw, expected_raw)
    assert np.allclose(base, expected_base, rtol=0.0, atol=1e-7)
    # The squared argument makes the basis sign-independent.
    flipped, flipped_base = seam(-raw_values)
    assert np.array_equal(flipped, -expected_raw)
    assert np.allclose(flipped_base, base, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("embed_cutoff", [True, False])
def test_seam_density_gather_matches_numpy(kokkos, embed_cutoff):
    """Monolith :5020-5025: per-node gather over the node's edge span."""
    seam = _seam(kokkos, "_mh1_seam_density_gather")
    local_offsets = np.array([0, 3, 3, 7, 8, 8, 11], dtype=np.int32)
    density_base = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
        dtype=np.float32,
    )
    local_cutoffs = np.array(
        [0.5, 0.75, 1.0, 1.25, 1.5, 0.5, 0.75, 1.0, 1.25, 1.5, 0.5],
        dtype=np.float32,
    )
    densities = seam(local_offsets, density_base, local_cutoffs, embed_cutoff)
    num_nodes = local_offsets.size - 1
    expected = np.zeros(num_nodes, dtype=np.float64)
    for node in range(num_nodes):
        first, last = local_offsets[node], local_offsets[node + 1]
        if embed_cutoff:
            expected[node] = density_base[first:last].astype(np.float64).sum()
        else:
            expected[node] = (
                density_base[first:last].astype(np.float64)
                * local_cutoffs[first:last].astype(np.float64)
            ).sum()
    assert np.allclose(densities, expected.astype(np.float32), rtol=0.0, atol=1e-6)
    # Nodes with an empty edge span gather nothing.
    assert densities[1] == np.float32(0.0)
    assert densities[4] == np.float32(0.0)


def test_seam_node_program_normalization_matches_numpy(kokkos):
    """Monolith :5196-5204: linear/(alpha+beta*density) + residual."""
    seam = _seam(kokkos, "_mh1_seam_node_program_normalization")
    num_nodes, width = 5, 6
    rng = np.random.default_rng(20261117)
    linear_value = rng.standard_normal((num_nodes, width)).astype(np.float32)
    residual = rng.standard_normal((num_nodes, width)).astype(np.float32)
    densities = rng.uniform(0.0, 2.0, num_nodes).astype(np.float32)
    alpha, beta = np.float32(1.0), np.float32(0.75)
    pre_gate = seam(linear_value, residual, densities, alpha, beta)
    expected = linear_value.astype(np.float64) / (
        float(alpha) + float(beta) * densities.astype(np.float64)
    )[:, None] + residual.astype(np.float64)
    assert pre_gate.shape == (num_nodes, width)
    assert np.allclose(pre_gate, expected.astype(np.float32), rtol=0.0, atol=1e-6)
    # Reversing the inputs to the seam is not a symmetry, but feeding zero
    # density must reduce to linear/alpha + residual exactly.
    zero_density = seam(
        linear_value,
        residual,
        np.zeros(num_nodes, dtype=np.float32),
        alpha,
        beta,
    )
    assert np.allclose(
        zero_density,
        (
            linear_value.astype(np.float64) / float(alpha) + residual.astype(np.float64)
        ).astype(np.float32),
        rtol=0.0,
        atol=1e-6,
    )


def test_seam_readout_accumulate_matches_numpy(kokkos):
    """Monolith :5227-5230: model-precision contribution into double energy."""
    seam = _seam(kokkos, "_mh1_seam_readout_accumulate")
    contribution = np.array([0.5, -1.25, 3.75, 0.0, 1e-3], dtype=np.float32)
    energies = np.array([1.0, 2.0, -0.5, 0.25, 100.0], dtype=np.float64)
    accumulated = seam(contribution, energies)
    assert accumulated.dtype == np.float64
    assert np.array_equal(accumulated, energies + contribution.astype(np.float64))
    # The accumulator stays double: the float32 contribution is widened, never
    # the reverse, which is the whole point of the seam's two-parameter type.
    huge = np.array([1.0e16, 0.0], dtype=np.float64)
    tiny = np.array([1.0, 1.0], dtype=np.float32)
    assert np.array_equal(seam(tiny, huge), huge + tiny.astype(np.float64))
