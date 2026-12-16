"""Pipeline-scoped stage contract tests for the MH0/MH1 substrate port.

The native sequence manifest is the single source of the MH1 artifact order;
the Python registry must mirror it exactly, and MH0's registry is exactly its
nine ordered stages. The canonical operator ABI header is the single source of
the stage kinds and the prepared-CSR packet the loader admits.
"""

from __future__ import annotations

import json
from pathlib import Path

import symmetrix
from symmetrix import foundation_pipeline_stages, mh1_pipeline_stages

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "libsymmetrix" / "source"

MH1_ARTIFACTS = (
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
)

MH0_STAGES = (
    "r0_forward",
    "m0_forward",
    "r1_forward",
    "m1_forward",
    "readout",
    "m1_reverse",
    "r1_reverse",
    "m0_reverse",
    "r0_reverse",
)


def _sequence() -> dict:
    return json.loads(symmetrix._mh1_pipeline_sequence())


def test_native_mh1_sequence_enumerates_exactly_seventeen_artifacts():
    manifest = _sequence()

    assert manifest["sequence_version"] == "symmetrix.mh1-sequence/3"
    assert manifest["layer_count"] == 2
    assert manifest["stage_count"] == 18
    assert manifest["artifact_stage_count"] == 17
    assert tuple(manifest["artifact_stages"]) == MH1_ARTIFACTS
    assert len(manifest["artifact_stages"]) == len(set(manifest["artifact_stages"]))


def test_native_mh1_sequence_slots_carry_recomputable_stage_identity():
    manifest = _sequence()

    assert [slot["stage"] for slot in manifest["slots"]][0] == "e"
    artifact_slots = [slot for slot in manifest["slots"] if slot["artifact"]]
    assert [slot["stage"] for slot in artifact_slots] == list(MH1_ARTIFACTS)
    layer_count = manifest["layer_count"]
    for slot in artifact_slots:
        if slot["kind"] == "readout":
            # The readout artifact is model-wide and addresses both layers.
            continue
        recomputed = (
            _kind_code(slot["kind"]) * 2 * layer_count
            + slot["layer"] * 2
            + (1 if slot["reverse"] else 0)
        )
        assert slot["stage_code"] == recomputed


def test_python_mh1_registry_matches_the_native_sequence():
    manifest = _sequence()
    registry_names = [
        getattr(spec, "name", spec) for spec in mh1_pipeline_stages.registered_stages()
    ]

    assert registry_names == list(manifest["artifact_stages"])
    assert len(mh1_pipeline_stages.registered_stages()) == 17


def test_mh0_registry_is_exactly_nine_ordered_stages():
    assert tuple(foundation_pipeline_stages.STAGE_ORDER) == MH0_STAGES
    assert len(foundation_pipeline_stages.STAGE_ORDER) == 9
    assert set(foundation_pipeline_stages.STAGES) == set(MH0_STAGES)


def test_stage_renderer_information_matches_the_sequence():
    information = symmetrix._mh1_stage_renderer_information()
    manifest = _sequence()

    assert information["layer_count"] == manifest["layer_count"]
    assert information["artifact_stages"] == manifest["artifact_stages"]
    assert set(information["renderable"]) == set(manifest["artifact_stages"])


def test_canonical_abi_header_owns_the_stage_kinds_and_prepared_packet():
    header = (
        ROOT / "symmetrix/source/symmetrix/mace_jit_operator_module_abi.h"
    ).read_text()
    foundation_abi = (
        ROOT / "symmetrix/source/symmetrix/foundation_pipeline_abi.h"
    ).read_text()
    mh1_abi = (ROOT / "symmetrix/source/symmetrix/mh1_pipeline_abi.h").read_text()

    assert "SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1 4u" in header
    assert "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1 5u" in header
    assert "SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2" in header
    assert "typedef struct SymmetrixJitR0PreparedArgsV2" in header
    prepared = header.split("typedef struct SymmetrixJitR0PreparedArgsV2", 1)[1]
    for field in (
        "receiver_type_offsets",
        "ordered_edges",
        "ordered_pair_ids",
    ):
        assert field in prepared
    assert "SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1" in foundation_abi
    assert "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1" in mh1_abi


def test_loader_keeps_the_single_unified_operator_module_loader():
    sources = {
        path.name
        for path in NATIVE.glob("*.cpp")
        if "OperatorModule OperatorModule::load" in path.read_text()
    }

    assert sources == {"mace_jit_operator_module.cpp"}
    assert not (NATIVE / "jit_operator_module.cpp").exists()


def _kind_code(kind: str) -> int:
    kinds = {
        "radial": 1,
        "conditioning": 2,
        "message": 3,
        "node_program": 4,
        "readout": 5,
    }
    return kinds[kind]
