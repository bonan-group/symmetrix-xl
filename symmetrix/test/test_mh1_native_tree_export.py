"""The MH1 export attaches the upstream native tree stage.

The MH0 expander never runs for a ``MACE_Nonlinear`` checkpoint, so the
composed ``products[*].symmetric_contractions`` tensors cannot be turned into
the raw tree weights after export. ``extract_mace_nonlinear_data`` therefore
attaches the upstream ``B``/``M`` tables while the contraction modules are
still available. These tests pin the declared carrier, the plan order, the
species-row policy, and the projection round-trip on a small l = 0..3 model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from symmetrix.mh1_pipeline_projection import (
    MH1_NATIVE_TREE_STAGE_CARRIER,
    MH1_NATIVE_TREE_STAGE_SCHEMA,
    MH1_NATIVE_TREE_STAGE_VERSION,
    MH1_PRODUCT_TREE_PLAN_ORDER,
    native_tree_arrays_digest,
    native_tree_source_digest,
    project_product_tree,
)

torch = pytest.importorskip("torch")
pytest.importorskip("mace")

DATA = Path(__file__).resolve().parent / "data"
PLAN = json.loads((DATA / "mh1_product_tree_plan.json").read_text())


def _build_model(*, agnostic: bool):
    # ``mace`` installs the trusted e3nn weights-only policy before e3nn's
    # cached Wigner tensors load.
    import mace  # noqa: F401
    from e3nn import o3
    from mace.modules.blocks import (
        RealAgnosticResidualNonLinearInteractionBlock,
    )
    from mace.modules.models import ScaleShiftMACE

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(1701)
        return ScaleShiftMACE(
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("4x0e+4x1o"),
            MLP_irreps=o3.Irreps("4x0e"),
            atomic_energies=np.zeros((1, 2)),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 2],
            correlation=3,
            gate=torch.nn.functional.silu,
            use_agnostic_product=agnostic,
            edge_irreps=o3.Irreps("2x0e+2x1o"),
            use_edge_irreps_first=True,
            radial_MLP=[],
            heads=["test"],
            apply_cutoff=False,
        )
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.fixture(scope="module", params=[True, False], ids=["agnostic", "species"])
def exported(request):
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    model = _build_model(agnostic=request.param).to(dtype=torch.float64)
    return request.param, model, extract_mace_nonlinear_data(model)


def test_export_declares_the_versioned_native_tree_stage(exported):
    _agnostic, _model, data = exported

    declaration = data["native_tree_stage"]
    assert declaration["schema"] == MH1_NATIVE_TREE_STAGE_SCHEMA
    assert declaration["version"] == MH1_NATIVE_TREE_STAGE_VERSION
    assert declaration["plan_order"] == MH1_PRODUCT_TREE_PLAN_ORDER
    assert declaration["carrier"] == MH1_NATIVE_TREE_STAGE_CARRIER
    assert declaration["source"] == "native_checkpoint"
    assert set(declaration["stages"]) == {"M0", "M1"}


def test_export_emits_the_upstream_plan_in_order(exported):
    _agnostic, _model, data = exported

    for name in ("M0", "M1"):
        stage = data["native_tree_stage"]["stages"][name]
        plan = PLAN["stages"][name]
        assert stage["num_b"] == plan["num_b"]
        assert stage["num_m"] == plan["num_m"]
        assert stage["num_values"] == plan["num_values"]
        assert stage["products"] == plan["products"]
        assert stage["basis"] == plan["basis"]
        assert [np.float32(value) for value in stage["coefficients"]] == [
            np.float32(value) for value in plan["coefficients"]
        ]


def test_export_stage_metadata_and_digests(exported):
    _agnostic, _model, data = exported

    for layer, name in ((0, "M0"), (1, "M1")):
        stage = data["native_tree_stage"]["stages"][name]
        assert stage["channels"] == 4
        assert stage["input_components"] == 16
        assert stage["output_components"] == (4 if layer == 0 else 1)
        assert (
            stage["input_irreps"]
            == data["products"][layer]["symmetric_contractions"]["irreps_in"]
        )
        assert (
            stage["output_irreps"]
            == data["products"][layer]["symmetric_contractions"]["irreps_out"]
        )
        assert stage["source_digest"] == native_tree_source_digest(data, layer)
        assert stage["arrays_digest"] == native_tree_arrays_digest(stage)
        assert len(stage["source_digest"]) == 64
        assert len(stage["arrays_digest"]) == 64


def test_export_species_row_policy(exported):
    agnostic, model, data = exported

    for name in ("M0", "M1"):
        weights = np.asarray(data["native_tree_stage"]["stages"][name]["weights"])
        assert weights.shape[1:] == (
            PLAN["stages"][name]["num_m"],
            4,
        )
        if agnostic:
            assert data["native_tree_stage"]["species_agnostic"] is True
            assert weights.shape[0] == 1
        else:
            assert data["native_tree_stage"]["species_agnostic"] is False
            assert weights.shape[0] == len(model.atomic_numbers) == 2
            assert not np.array_equal(weights[0], weights[1])


def test_export_gate_refuses_a_plan_mismatch():
    from symmetrix.extract_mace_nonlinear import _assert_stage_matches_plan

    plan = PLAN["stages"]["M0"]
    stage = {
        "products": [list(row) for row in plan["products"]],
        "coefficients": list(plan["coefficients"]),
        "basis": [list(row) for row in plan["basis"]],
        "num_b": plan["num_b"],
        "num_m": plan["num_m"],
        "num_values": plan["num_values"],
    }
    _assert_stage_matches_plan(stage, plan, 0)

    stage["products"] = stage["products"][:-1]
    with pytest.raises(RuntimeError, match="products"):
        _assert_stage_matches_plan(stage, plan, 0)


@pytest.mark.parametrize("layer", [0, 1])
def test_export_stage_feeds_the_projection(exported, layer):
    agnostic, _model, data = exported
    name = f"M{layer}"
    source = np.asarray(data["native_tree_stage"]["stages"][name]["weights"])

    payload = project_product_tree(data, layer)

    assert payload["products"] == PLAN["stages"][name]["products"]
    assert payload["basis"] == PLAN["stages"][name]["basis"]
    assert payload["num_values"] == PLAN["stages"][name]["num_values"]
    assert len(payload["weights"]) == 2
    for species in range(2):
        expected = source[0 if agnostic else species]
        assert np.array_equal(
            np.asarray(payload["weights"][species], dtype=np.float32),
            expected.astype(np.float32),
        )
