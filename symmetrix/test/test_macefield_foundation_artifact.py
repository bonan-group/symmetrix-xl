"""Python admission for a staged MACEField foundation bundle.

Two gates run before any stage compile: ``validate_foundation_pipeline_model``
rejects an unsupported graph, and ``prepare_foundation_pipeline_module``
compiles and loads the nine-stage bundle for an admitted one. The first test
here asserts the field graph is admitted to the two-interaction sequence and
that the admitted request produces real stage artifacts in that order, not the
single-layer field coupling, a field model without the v4 basis, a standard
MACE graph that declares field coupling, a first-interaction residual, and the
other families. A D3-configured graph is admitted with backbone-only stage
identity, and ``MACELES`` is a field-free family: a field-coupled graph
relabeled ``MACELES`` is refused by the field-free rule.
``prepare_model`` answers the retained-route question only for a request that
is not staged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def field_model_json(tmp_path_factory, macefield_model_path):
    """The target checkpoint as the compact JSON the staged route consumes."""
    from symmetrix.extract_mace_data import extract_mace_data

    path = tmp_path_factory.mktemp("macefield-artifact-json") / "macefield.json"
    data = extract_mace_data(
        macefield_model_path, species=[7, 13], head="mp-dielectric"
    )
    assert data["model_type"] == "MACEField"
    assert data["has_field_coupling"] is True
    assert data["h1_affine_mode"] == "pre_linear_up"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def field_bundle(field_model_json, tmp_path_factory):
    """Prepare the nine stage artifacts through the bundle-wide gate."""
    from symmetrix import symmetrix as native_symmetrix
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_pipeline_module,
    )
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry

    cache_root = Path(
        os.environ.get("SYMMETRIX_JIT_CACHE")
        or tmp_path_factory.mktemp("macefield-artifact-cache")
    )
    model_data = json.loads(field_model_json.read_text())
    registry = load_foundation_stage_registry(None)
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    # The bundle loader refuses a target that does not match the loaded
    # backend: sm_120 on CUDA, the loaded gfx architecture on HIP, and host
    # on CPU.
    space = native_symmetrix._kokkos_default_execution_space()
    if space == "Cuda":
        target = "sm_120"
    elif space in ("Hip", "HIP"):
        target = str(
            native_symmetrix._execution_device_execution_environment()["architecture"]
        )
    else:
        target = "host"
    evaluator = native_symmetrix.MACEKokkosFloat(str(field_model_json))
    for setter in ("_set_direct_foundation", "_set_direct_foundation_pipeline"):
        getattr(evaluator, setter)(True)
    bundle = prepare_foundation_pipeline_module(
        evaluator,
        model_data,
        cache_root=cache_root,
        target=target,
    )
    return {
        "bundle": bundle,
        "evaluator": evaluator,
        "target": target,
        "order": registry.foundation_stage_order(model_data),
        "sequence_version": registry.foundation_stage_sequence_version(model_data),
    }


def test_field_model_produces_the_two_interaction_stage_bundle(field_bundle):
    """The gate admits the field graph and the bundle is really built.

    The sequence identity is the assertion: the field model takes the
    two-interaction ``angular-slabs-v1`` order, and every one of its nine
    stages is a compiled artifact for the loaded backend on disk. A refusal,
    a single-layer sequence, or a missing artifact all fail here.
    """
    bundle = field_bundle["bundle"]
    assert field_bundle["sequence_version"] == "angular-slabs-v1"
    assert bundle["status"] == "ready"
    assert bundle["pipeline"] == "mh0"
    assert bundle["layout"] == field_bundle["sequence_version"]
    assert set(bundle["stages"]) == set(field_bundle["order"])
    assert len(bundle["stages"]) == 9
    for stage, record in bundle["stages"].items():
        artifact = Path(record["path"])
        assert artifact.is_file(), (stage, artifact)
        assert artifact.stat().st_size > 0
        assert record["stage"] == stage
        assert record["target"] == field_bundle["target"]
    report = dict(field_bundle["evaluator"].foundation_pipeline_report)
    assert report["ready"] == "true"
    assert report["layout"] == "angular-slabs-v1"


def _gate_refusal(model_data):
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    with pytest.raises(ValueError) as caught:
        validate_foundation_pipeline_model(model_data)
    return str(caught.value)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    (
        ("num_interactions", 1, "single-layer MACEField"),
        ("h1_affine_mode", "legacy", "pre_linear_up"),
        ("first_interaction_residual", True, "first-layer residual"),
        ("has_field_coupling", False, "model family requires declared field coupling"),
        ("model_type", "MACE", "model family is field-free"),
        ("model_type", "MACE_Polar", "model family must be standard MACE"),
        ("model_type", "MACELES", "model family is field-free"),
    ),
    ids=(
        "single-layer-field",
        "field-without-v4-basis",
        "first-interaction-residual",
        "field-model-without-field-coupling",
        "standard-mace-with-field-coupling",
        "polar-family",
        "les-family-with-field-coupling",
    ),
)
def test_gate_refuses_unsupported_field_combinations_by_name(
    field_model_json, key, value, reason
):
    model = json.loads(Path(field_model_json).read_text())
    model[key] = value
    assert reason in _gate_refusal(model)


def test_gate_admits_each_family_only_with_its_matching_field_flag(
    field_model_json,
):
    """Field-free MACE and field-coupled MACEField stay admitted.

    The family/field predicate is symmetric: the standard family must be
    field-free and the field family must declare coupling. Neither admission
    changes. ``_pipeline_capture_model`` is the field-free MACE graph the
    field-free staged suites compile, and the checkpoint export is the
    field-coupled two-interaction MACEField graph with the v4 basis.
    """
    from foundation_stage_test_utils import _pipeline_capture_model
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    field_free = _pipeline_capture_model()
    assert field_free["model_type"] == "MACE"
    assert field_free["has_field_coupling"] is False
    assert validate_foundation_pipeline_model(field_free) is None

    field_coupled = json.loads(Path(field_model_json).read_text())
    assert field_coupled["model_type"] == "MACEField"
    assert field_coupled["has_field_coupling"] is True
    assert validate_foundation_pipeline_model(field_coupled) is None


def test_prepare_admits_the_macefield_stage_recipe_then_refuses_fp64(tmp_path):
    """A staged field request is answered by its own bundle recipe.

    The retained-route refusal describes the field family's default route and
    must not stand in for a staged request. ``stages=True`` is admitted by the
    policy's ``macefield-foundation-bundle`` recipe and reaches foundation
    bundle preparation; the default FP64 precision then refuses at the staged
    ABI gate, before any evaluator, compiler, or output.
    """
    from symmetrix import prepare

    recipe, variants = prepare._stage_selection("MACEField", "host")
    assert recipe == "macefield-foundation-bundle"
    assert len(variants) == 9
    model = tmp_path / "field.json"
    model.write_text(json.dumps({"model_type": "MACEField"}))
    with pytest.raises(ValueError, match="generated R1 artifact") as retained:
        prepare.prepare_model(model)
    assert "MACEField" in str(retained.value)
    with pytest.raises(
        ValueError,
        match="MH0 foundation stage bundle requires precision='float32'",
    ) as staged:
        prepare.prepare_model(model, stages=True)
    message = str(staged.value)
    assert "float64" in message
    assert "no admitted stage-bundle recipe" not in message
    assert "retains its existing" not in message
    assert list(tmp_path.iterdir()) == [model]


def _angular_matrix_model(channels, l_max, L_max, **overrides):
    """A two-layer field-free graph at the declared angular cell.

    The stock capture model declares the historical edge l_max 3, so the
    compact R0 projected width and its contract are re-derived from the
    declared cell exactly as extraction derives them from the checkpoint's
    edge l_max.
    """

    from symmetrix.mace_execution_contract import make_standard_r0_contract
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(channels=channels)
    model["l_max"] = l_max
    model["L_max"] = L_max
    # The R0 projected final width spans the edge radial orders, one channels
    # block per order: (l_max + 1) * C (see compact_r1_model and the
    # validator's derived rule). Rebuild the network table and the R0
    # contract at the declared edge harmonics instead of keeping the stale
    # l_max=3 declaration.
    r0 = model["compact_radial"]["networks"]["R0"]
    r0_width = (l_max + 1) * channels
    r0["shape"][-1] = r0_width
    r0["weights"][1] = [
        0.02 * (1 + (hidden + output) % 5) if hidden == output % 64 else 0.0
        for hidden in range(64)
        for output in range(r0_width)
    ]
    output_orders = list(range(l_max + 1))
    model["execution_contracts"]["R0"] = make_standard_r0_contract(
        channels=channels,
        radial_embedding=r0["shape"][-2],
        edge_l_max=l_max,
        source_irreps=f"{channels}x0e",
        edge_irreps=" + ".join(f"1x{l}e" for l in output_orders),
        output_irreps=" + ".join(f"{channels}x{l}e" for l in output_orders),
        output_l=output_orders,
        edge_l=output_orders,
        source_l=[0] * len(output_orders),
        instructions=[
            {
                "connection_mode": "uvu",
                "has_weight": True,
                "path_shape": [channels, 1],
            }
            for _ in output_orders
        ],
    )
    model.update(overrides)
    return model


def test_standard_gate_admits_the_full_qualified_angular_matrix():
    """Every C in (32, 64, 96, 128, 160, 192, 224, 256) x edge l_max 0..3 x hidden L_max 0..1
    two-layer cell passes ``validate_foundation_pipeline_model``."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    for channels in (32, 64, 96, 128, 160, 192, 224, 256):
        for l_max in (0, 1, 2, 3):
            for l_max_hidden in (0, 1):
                model = _angular_matrix_model(channels, l_max, l_max_hidden)
                assert validate_foundation_pipeline_model(model) is None, (
                    channels,
                    l_max,
                    l_max_hidden,
                )


def test_single_layer_gate_admits_the_qualified_angular_cells():
    """Single-layer admission derives M0/M1 dimensions from (l_max, L_max)."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    def single_layer_model(channels, l_max, l_max_hidden):
        edge = (l_max + 1) ** 2
        hidden = (l_max_hidden + 1) ** 2
        return {
            "model_type": "MACE",
            "num_channels": channels,
            "l_max": l_max,
            "L_max": l_max_hidden,
            "num_interactions": 1,
            "single_layer_readout": True,
            "Phi1_l": [],
            "first_interaction_residual": False,
            "h1_affine_mode": "legacy",
            "readout_2_hidden_size": 16,
            "compact_radial": {
                "networks": {"R0": {"shape": [8, 64, (l_max + 1) * channels]}}
            },
            "foundation_pipeline": {
                "channels": channels,
                "stages": {
                    "M0": {
                        "input_components": edge,
                        "output_components": hidden,
                    },
                    "M1": {
                        "input_components": hidden,
                        "output_components": 1,
                    },
                },
            },
        }

    for channels in (32, 64, 96, 128):
        for l_max in (0, 1, 2, 3):
            for l_max_hidden in (0, 1, 2):
                model = single_layer_model(channels, l_max, l_max_hidden)
                assert validate_foundation_pipeline_model(model) is None, (
                    channels,
                    l_max,
                    l_max_hidden,
                )


@pytest.mark.parametrize(
    ("channels", "l_max", "l_max_hidden", "message"),
    (
        (72, 3, 1, "multiple of 32"),
        (100, 3, 1, "multiple of 32"),
        (288, 3, 1, "no greater than 256"),
        (128, 4, 1, "edge l_max in (0, 1, 2, 3)"),
        (128, 3, 3, "hidden L_max in (0, 1, 2)"),
    ),
    ids=("c72", "c100", "c288", "edge4", "hidden3"),
)
def test_standard_gate_rejects_out_of_matrix_cells_by_name(
    channels, l_max, l_max_hidden, message
):
    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    model = _angular_matrix_model(channels, l_max, l_max_hidden)
    with pytest.raises(ValueError) as caught:
        validate_foundation_pipeline_model(model)
    assert " ".join(message.split()) in " ".join(str(caught.value).split())


def test_les_and_field_gates_keep_their_historical_shapes():
    """The family split keeps MACEField/MACELES admission unchanged: an
    LES graph off the qualified C128/L1/edge3 shape still refuses."""

    from symmetrix.foundation_pipeline_artifact import (
        validate_foundation_pipeline_model,
    )

    les = _angular_matrix_model(128, 3, 1, model_type="MACELES")
    assert validate_foundation_pipeline_model(les) is None
    les_off_shape = _angular_matrix_model(128, 2, 1, model_type="MACELES")
    with pytest.raises(ValueError, match="l_max=3"):
        validate_foundation_pipeline_model(les_off_shape)
