"""Production-extracted MH0 models through the staged route.

The shape matrix (``test_foundation_pipeline_shape_matrix.py``) qualifies the
staged route against hand-built synthetic tables.  This module keeps that
coverage honest against the real exporter: each admitted shape is built by
upstream MACE-torch, exported through the production extractor (including the
foundation-pipeline payload), and then driven through the same staged
reverse-checkpoint cursor code path the matrix uses, with the whole-module
direct route on the identical extracted file as the control.

Shapes proven here are the ones the staged gates admit on extracted models:
two-layer e3-L0 (C96, the OFF-small shape), two-layer e3-L1 (C128),
and single-layer e3-L1 and e3-L2 (C32). Numerical gates come from the shape
matrix.
"""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest

try:
    import torch

    # e3nn 0.4.4's constants.pt predates the weights-only torch.load default
    # (same allowlist as test_mh1_l0_tables.py and the production extractor).
    torch.serialization.add_safe_globals([slice])
    from e3nn import o3
    from mace import modules
    from mace.modules.blocks import EquivariantProductBasisBlock, NonLinearReadoutBlock

    _TORCH_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - depends on mace-torch
    torch = None
    _TORCH_IMPORT_ERROR = exc

pytestmark = pytest.mark.skipif(
    torch is None,
    reason=(f"torch/mace-torch/e3nn are unavailable: {_TORCH_IMPORT_ERROR}"),
)

# Matrix tolerances and policies, reused verbatim.
from test_foundation_pipeline_shape_matrix import (  # noqa: E402
    ENERGY_ABS,
    ENERGY_REL,
    FORCES_ATOL,
    FORCES_RTOL,
    MATRIX_POLICIES,
    STRESS_ABS_FLOOR,
    STRESS_REL,
)

#: The extracted shapes the staged gates admit, with their fixed construction
#: seeds.  Untrained MACE-torch models fail the extractor's M1 span check for
#: most random seeds; these seeds are verified to export on the recorded
#: construction.
_SHAPE_SEEDS = {
    # Two-layer builder without the nonlinear-readout overrides: with
    # readout_cls=NonLinearReadoutBlock+keep_last_layer_irreps no scanned seed
    # (7, 11, 13, 17, 19) spans the M1 coupling trees for this shape.
    "C96-e3-L0-2l": ("96x0e", 2, False, 7),
    "C128-e3-L1-2l": ("128x0e+128x1o", 2, False, 7),
    # Single-layer builder mirrors test_single_layer_foundation_pipeline.py
    # (nonlinear readout, keep_last_layer_irreps, readout surgery) at its
    # established seed 17.
    "C32-e3-L1-1l": ("32x0e+32x1o", 1, True, 17),
    "C32-e3-L2-1l": ("32x0e+32x1o+32x2e", 1, True, 17),
}
_SHAPE_IDS = tuple(_SHAPE_SEEDS)


def _build_mace_model(shape_id):
    """Build one shape's upstream MACE-torch model.

    The seed is part of the recorded shape table: untrained models export
    only for seeds whose M1 coefficients span the selected coupling trees.
    Only the upstream construction runs here; the production extraction is
    the fixture's responsibility and must propagate as a failure.
    """

    import numpy as np

    hidden_irreps, num_interactions, single_layer, seed = _SHAPE_SEEDS[shape_id]
    torch.manual_seed(seed)
    kwargs = dict(
        r_max=4.0,
        num_bessel=3,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=num_interactions,
        num_elements=2,
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-1.2, -2.3]),
        avg_num_neighbors=10.0,
        atomic_numbers=[1, 8],
        correlation=3,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )
    if single_layer:
        kwargs.update(
            readout_cls=NonLinearReadoutBlock,
            keep_last_layer_irreps=True,
        )
    model = modules.ScaleShiftMACE(**kwargs).eval()
    if single_layer:
        model.readout_products = torch.nn.ModuleList(
            [
                EquivariantProductBasisBlock(
                    model.products[0].linear.irreps_out,
                    o3.Irreps("32x0e"),
                    correlation=2,
                    use_sc=False,
                    num_elements=2,
                )
            ]
        )
        model.readout_reshapes = torch.nn.ModuleList([torch.nn.Identity()])
        model.readouts = torch.nn.ModuleList(
            [
                NonLinearReadoutBlock(
                    model.products[0].linear.irreps_out,
                    o3.Irreps("16x0e"),
                    torch.nn.functional.silu,
                    o3.Irreps("1x0e"),
                    1,
                )
            ]
        )
    return model


@pytest.fixture(scope="module")
def extracted_models(tmp_path_factory):
    """Each shape's production-extracted model JSON, built once per module.

    Only the upstream MACE construction is guarded: its failure skips that
    shape by name.  The production extraction runs outside the guarded
    region, so an extractor failure (for example the M1 span check) is a
    selected-arm preparation failure and fails.
    """

    from symmetrix.extract_mace_data import _extract_single_head_data

    root = tmp_path_factory.mktemp("extracted-shapes")
    models = {}
    for shape_id in _SHAPE_IDS:
        try:
            model = _build_mace_model(shape_id)
        except Exception as exc:
            models[shape_id] = exc
            continue
        data = _extract_single_head_data(model, species=[1, 8], num_spline_points=4)
        path = root / f"{shape_id}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        models[shape_id] = path
    return models


@pytest.fixture(scope="module")
def jit_cache(tmp_path_factory):
    """One shared JIT cache for the module: artifacts are content-addressed."""

    cache = tmp_path_factory.mktemp("extracted-shapes-jit") / "cache"
    cache.mkdir(mode=0o700)
    cache.parent.chmod(0o700)
    return cache


def _model_path(extracted_models, shape_id):
    entry = extracted_models[shape_id]
    if isinstance(entry, Exception):
        pytest.skip(f"upstream MACE cannot construct {shape_id}: {entry}")
    return entry


def _close(calculators):
    for calculator in calculators:
        calculator.evaluator = None
    gc.collect()


# ---------------------------------------------------------------------------
# Extraction-time structural invariants.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_id", _SHAPE_IDS)
def test_extracted_shape_satisfies_the_matrix_invariants(extracted_models, shape_id):
    """The extracted payload declares exactly the shape the matrix expects.

    The hand-built fixtures derive every table from a declared shape; these
    checks prove the production extractor emits the same self-consistent
    tables for a real MACE-torch model: the R0 contract's radial embedding is
    the R0 network's penultimate width, every Phi1 angular degree stays within
    the edge l_max, and the M0 contract's correlation is the maximum monomial
    degree of the expanded payload.
    """

    hidden_irreps, num_interactions, single_layer, _seed = _SHAPE_SEEDS[shape_id]
    path = _model_path(extracted_models, shape_id)
    data = json.loads(path.read_text())

    assert data["num_interactions"] == num_interactions
    assert data["num_channels"] == int(hidden_irreps.split("x")[0])
    assert data["l_max"] == 3
    assert data["L_max"] == o3.Irreps(hidden_irreps).lmax
    if single_layer:
        assert data["single_layer_readout"] is True

    r0 = data["compact_radial"]["networks"]["R0"]
    assert data["execution_contracts"]["R0"]["radial_embedding"] == r0["shape"][-2]

    if single_layer:
        # One interaction: no second-interaction edge harmonics exist.
        assert data["Phi1_l"] == []
    else:
        assert data["Phi1_l"]
        assert max(data["Phi1_l"]) <= data["l_max"]

    m0_max_degree = max(
        len(term) for terms in data["M0_monomials"].values() for term in terms
    )
    assert data["execution_contracts"]["M0"]["correlation"] == m0_max_degree


# ---------------------------------------------------------------------------
# Staged reverse checkpoints through the matrix's cursor code path.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("shape_id", _SHAPE_IDS)
def test_extracted_staged_reverse_checkpoints(
    extracted_models, jit_cache, monkeypatch, shape_id, policy
):
    """Staged reverse cursor checkpoints match retained evaluation."""

    from foundation_stage_test_utils import _calculator, _water_atoms
    from test_foundation_pipeline_cursor import (
        FORWARD_FIELDS,
        RESULT_FIELDS,
        REVERSE_FIELDS,
        SINGLE_LAYER_CHECKPOINTS,
        SINGLE_LAYER_REVERSE_CHECKPOINTS,
        TWO_LAYER_CHECKPOINTS,
        TWO_LAYER_REVERSE_CHECKPOINTS,
        _assert_compare,
        _cursor,
        _evaluate_cursor_reference,
        _final_retained,
        _prepare_graph,
        _stepped_cursor,
    )

    model_path = _model_path(extracted_models, shape_id)
    two_layer = _SHAPE_SEEDS[shape_id][1] == 2
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")

    full = stepped = None
    try:
        atoms = _water_atoms()
        full = _calculator(model_path)
        stepped = _calculator(model_path)
        for calculator in (full, stepped):
            calculator.evaluator._set_mh0_state_policy(policy)
        _evaluate_cursor_reference(full, atoms)
        _prepare_graph(stepped.evaluator, atoms)
        full.get_forces(atoms)
        full.get_stress(atoms)
        reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
        cursor = _stepped_cursor(stepped.evaluator, atoms)
        if two_layer:
            assert tuple(cursor.checkpoints()) == (
                TWO_LAYER_CHECKPOINTS + TWO_LAYER_REVERSE_CHECKPOINTS
            )
            walked_fields = (
                ("reverse_begin", "h1_adj"),
                ("m1_reverse", "a1_adj"),
                ("gemm_a1_reverse", "phi1_adj"),
                ("r1_reverse", "h1_adj"),
                ("gemm_h1_reverse", "m0_adj"),
                ("m0_reverse", "a0_adj"),
                ("gemm_r0_reverse", "phi0_adj"),
                ("r0_reverse", "directed_forces"),
                ("finalize", "directed_forces"),
            )
        else:
            assert tuple(cursor.checkpoints()) == (
                SINGLE_LAYER_CHECKPOINTS + SINGLE_LAYER_REVERSE_CHECKPOINTS
            )
            walked_fields = (
                ("gemm_h1_reverse", "m0_adj"),
                ("m0_reverse", "a0_adj"),
                ("gemm_r0_reverse", "phi0_adj"),
                ("r0_reverse", "directed_forces"),
                ("finalize", "directed_forces"),
            )
        cursor.run_until("readout")
        for checkpoint, field in walked_fields:
            cursor.run_until(checkpoint)
            assert cursor.state_view()["fields"][field]["valid"], (
                checkpoint,
                field,
            )
        result = cursor.reduce_results(float(atoms.get_volume()))
        if two_layer:
            assert np.asarray(result["atom_forces"]).shape == (3 * len(atoms),)
        report = _assert_compare(
            cursor, reference, FORWARD_FIELDS + REVERSE_FIELDS + RESULT_FIELDS
        )
        assert report["ok"] is True
    finally:
        _close([calculator for calculator in (full, stepped) if calculator is not None])


# ---------------------------------------------------------------------------
# Staged versus whole-module direct parity on the identical extracted file.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", MATRIX_POLICIES)
@pytest.mark.parametrize("shape_id", _SHAPE_IDS)
def test_extracted_staged_matches_whole_module(
    extracted_models, jit_cache, monkeypatch, shape_id, policy
):
    """Staged route equals the whole-module route on energy, forces, stress."""

    from foundation_stage_test_utils import _calculator, _water_atoms
    from symmetrix import Symmetrix

    model_path = _model_path(extracted_models, shape_id)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")

    reference = staged = None
    try:
        atoms = _water_atoms()
        reference = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
        reference_energy = reference.get_potential_energy(atoms)
        reference_forces = np.array(reference.get_forces(atoms))
        reference_stress = np.array(reference.get_stress(atoms))
        reference_energies = np.array(reference.results["energies"])

        staged = _calculator(model_path)
        staged.evaluator._set_mh0_state_policy(policy)
        energy = staged.get_potential_energy(atoms)
        forces = np.array(staged.get_forces(atoms))
        stress = np.array(staged.get_stress(atoms))
        energies = np.array(staged.results["energies"])
    finally:
        _close([item for item in (reference, staged) if item is not None])

    assert energy == pytest.approx(reference_energy, rel=ENERGY_REL, abs=ENERGY_ABS)
    assert energies.shape == reference_energies.shape == (len(atoms),)
    np.testing.assert_allclose(
        energies, reference_energies, rtol=FORCES_RTOL, atol=FORCES_ATOL
    )
    np.testing.assert_allclose(
        forces, reference_forces, rtol=FORCES_RTOL, atol=FORCES_ATOL
    )
    stress_gate = STRESS_ABS_FLOOR + STRESS_REL * np.abs(reference_stress)
    assert np.all(np.abs(stress - reference_stress) <= stress_gate)
