"""Packet ABI 6 layout and precision-bearing MH0 stage identity.

The staged packet's arena slots are scalar-typed: the packaged ABI header
declares them ``void*`` plus a ``scalar_size`` word, and a generated stage
source spells them with the one scalar its stage-set policy selects. The
FP32 spelling is the historical ``float`` declaration and the ABI-6 packet
layout is the ABI-5 layout, so FP32 stage bodies and their offsets do not
move. The stage key, its fingerprint payload, the registry identity and the
module symbol request all carry the precision, so FP32 and FP64 rows for one
topology can never collide.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import symmetrix
from symmetrix import foundation_pipeline_stages as stages

# The ABI-5 packet layout recorded at the I2 tip (integration tip 406f8765):
# byte size, the alignment hole ABI 6 fills with `scalar_size`, and every
# scalar-typed slot offset. ABI 6 reproduced it for both scalar widths; the
# version-7 append added the four tile-window fields after `node_weights`
# (struct_size 544 -> 576, offsets 544/552/560/568), and the ABI 8 slab
# origin adds three more after `edge_count` (struct_size 600, offsets
# 576/584/592), so every pre-existing slot offset is unchanged and the
# ABI-8 packet layout is the ABI-5 layout plus the window and slab tails.
ABI5_LAYOUT = {
    "struct_size": 600,
    "abi_version": 8,
    "scalar_size_offset": 44,
    "offsets": {
        "row_to_node": 48,
        "geometry": 128,
        "r0_spline_coordinates": 144,
        "r1_spline_coordinates": 160,
        "r1_term_coefficients": 216,
        "r0_basis_coefficients": 224,
        "r1_coefficients": 232,
        "inverse_density0": 280,
        "inverse_density1": 288,
        "m0_weights": 296,
        "m1_weights": 304,
        "readout_m0": 312,
        "readout_m1": 320,
        "readout_hidden_m0": 328,
        "readout_linear": 336,
        "atomic_energies": 360,
        "phi0": 376,
        "a0": 384,
        "m0": 392,
        "h1": 400,
        "phi1": 408,
        "a1": 416,
        "m1": 424,
        "m0_scalar_adj": 488,
        "node_energies": 512,
        "directed_forces": 520,
        "edge_weights": 528,
        "node_weights": 536,
        "row_begin": 544,
        "row_count": 552,
        "edge_begin": 560,
        "edge_count": 568,
        "slab_row_begin": 576,
        "slab_rows": 584,
        "slab_edge_begin": 592,
    },
}


def _abi_header_text() -> str:
    return (
        Path(stages.__file__)
        .with_name("foundation_pipeline_abi.h")
        .read_text(encoding="utf-8")
    )


def test_fp32_packet_layout_matches_abi5():
    fp32 = symmetrix._foundation_pipeline_packet_layout(4)
    assert fp32["struct_size"] == ABI5_LAYOUT["struct_size"]
    assert fp32["scalar_size_offset"] == ABI5_LAYOUT["scalar_size_offset"]
    assert fp32["offsets"] == ABI5_LAYOUT["offsets"]
    assert fp32["scalar_size"] == 4
    assert fp32["abi_version"] == 8
    assert fp32["valid_scalar_size"] is True

    fp64 = symmetrix._foundation_pipeline_packet_layout(8)
    assert fp64["struct_size"] == ABI5_LAYOUT["struct_size"]
    assert fp64["offsets"] == ABI5_LAYOUT["offsets"]
    assert fp64["scalar_size"] == 8
    assert fp64["valid_scalar_size"] is True

    assert symmetrix._foundation_pipeline_packet_layout(5)["valid_scalar_size"] is False


def test_abi_header_declares_scalar_slots_and_the_width_word():
    header = _abi_header_text()
    assert "const void* geometry;" in header
    assert "uint32_t scalar_size;" in header
    assert "SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1 8u" in header
    # Precision-independent typed tables are not scalar slots.
    assert "const double* readout_linear;" in header
    assert "const int32_t* row_to_node;" in header


def test_stage_source_spells_slots_for_the_selected_precision():
    header = _abi_header_text()
    fp32 = stages.foundation_stage_abi_header(header, "float32")
    fp64 = stages.foundation_stage_abi_header(header, "float64")
    for slot in ("geometry", "phi0", "r1_term_coefficients", "m1_weights"):
        assert f"const float* {slot};" in fp32 or f"float* {slot};" in fp32
        assert f"const double* {slot};" in fp64 or f"double* {slot};" in fp64
    assert "const void*" not in fp32
    assert "const void*" not in fp64
    # The fixed double tables keep their declared type in both spellings.
    assert "const double* readout_linear;" in fp32
    assert "const double* readout_linear;" in fp64
    with pytest.raises(ValueError, match="float32 or float64"):
        stages.foundation_stage_abi_header(header, "float16")


def _symbol_request(precision: str) -> dict:
    return {
        "pipeline": "mh0",
        "stage": "r0_forward",
        "kind": "foundation",
        "direction": "forward",
        "variant": "baseline",
        "artifact_id": "r0_forward:baseline",
        "stage_fingerprint": "precision-key-test",
        "target": "host",
        "layout": "angular-slabs-v1",
        "abi": "symmetrix.foundation-pipeline/6",
        "launch_id": 0,
        "entry_points": ["symmetrix_foundation_stage_launch_v1"],
        "precision": precision,
    }


ROOT = Path(__file__).resolve().parents[2]


def test_module_scalar_size_is_checked_against_the_request():
    """Both foundation load arms compare the artifact word to the request."""

    loader = (
        ROOT / "libsymmetrix" / "source" / "mace_jit_operator_module.cpp"
    ).read_text(encoding="utf-8")
    assert loader.count("scalar_kind != expectation.scalar_kind") >= 2
    assert loader.count("scalar_size != expectation.scalar_size") >= 2


def test_module_scalar_symbols_come_from_the_requested_precision():
    fp32 = symmetrix._stage_prepare_symbols(_symbol_request("float32"))
    assert "symmetrix_operator_scalar_kind_v1 = 1;" in fp32
    assert "symmetrix_operator_scalar_size_v1 = 4;" in fp32
    fp64 = symmetrix._stage_prepare_symbols(_symbol_request("float64"))
    assert "symmetrix_operator_scalar_kind_v1 = 2;" in fp64
    assert "symmetrix_operator_scalar_size_v1 = 8;" in fp64
    with pytest.raises(ValueError, match="float32 or float64"):
        symmetrix._stage_prepare_symbols(_symbol_request("float16"))


def test_python_mirror_emits_the_same_scalar_symbols():
    """The Python registry mirror and the native emitter agree byte-for-byte."""

    from test_foundation_pipeline_stages import _compact_model

    model = _compact_model()
    fp32 = stages.render_foundation_pipeline_stage(
        model,
        "r0_forward",
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="precision-key-test",
        target="host",
    )
    fp64 = stages.render_foundation_pipeline_stage(
        model,
        "r0_forward",
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="precision-key-test",
        target="host",
        precision="float64",
    )
    assert "symmetrix_operator_scalar_kind_v1 = 1;" in fp32
    assert "symmetrix_operator_scalar_size_v1 = 4;" in fp32
    assert "const float* geometry;" in fp32
    assert "symmetrix_operator_scalar_kind_v1 = 2;" in fp64
    assert "symmetrix_operator_scalar_size_v1 = 8;" in fp64
    assert "const double* geometry;" in fp64
    # The FP32 header spelling is the frozen ABI-5 declaration text.
    assert "const void*" not in fp32
    # The FP64 body must carry no float spelling: the header above already
    # declares the double scalar pair, so a float body would run float
    # arithmetic over the double buffers. Only the header's own comments
    # may keep the word.
    code = [line for line in fp64.splitlines() if not line.lstrip().startswith("//")]
    assert not any(
        "float" in line for line in code
    ), "the FP64 stage body must spell its scalars double"
    # The FP32 body keeps its float spelling: the byte-pinned contract.
    assert "const float* coefficients" in fp32


WIDTH_GRID = (64, 96)
STAGE_NAMES = stages.STAGE_ORDER


def _resolved(model, precision):
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
    from test_mh0_stage_registry import _policy

    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy["precision"] = precision
    return symmetrix._resolve_mh0_stage_set(model, policy)


def test_fp32_and_fp64_stage_keys_never_collide():
    """Every width-grid point and every stage keeps the two precisions apart."""

    from foundation_stage_test_utils import _pipeline_capture_model

    for channels in WIDTH_GRID:
        model = _pipeline_capture_model(channels=channels)
        fp32 = {row["stage"]: row for row in _resolved(model, "float32")["stages"]}
        fp64 = {row["stage"]: row for row in _resolved(model, "float64")["stages"]}
        assert set(fp32) == set(STAGE_NAMES) == set(fp64)
        for name in STAGE_NAMES:
            assert fp32[name]["stage_key"] != fp64[name]["stage_key"], (
                channels,
                name,
            )
            assert fp32[name]["stage_fingerprint"] != fp64[name]["stage_fingerprint"], (
                channels,
                name,
            )
            assert fp32[name]["registry_digest"] != fp64[name]["registry_digest"], (
                channels,
                name,
            )
            assert fp32[name]["registry_identity"]["scalar_kind"] == 1
            assert fp32[name]["registry_identity"]["scalar_size"] == 4
            assert fp64[name]["registry_identity"]["scalar_kind"] == 2
            assert fp64[name]["registry_identity"]["scalar_size"] == 8
