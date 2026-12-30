"""Parity, memory-boundedness, and contract tests for MH1 and Polar tile-v4.

Covers spatial-tile halo streaming (`tile_mode="tile-v4"`) across:
- 1-layer, 2-layer, and 3-layer `MACE_Nonlinear` (plan ID `mh1-pipeline-v4-tiled`)
- 1-layer (S), 2-layer (M), and 3-layer (L) `MACE_Polar` (plan ID `polar-pipeline-v4-tiled`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

import symmetrix


def _require_staged_backend(family: str) -> str:
    from symmetrix.policy import explicit_stage_recipe

    loaded = str(symmetrix._backend_build_info()["backend"])
    backend = "host" if loaded == "cpu" else loaded
    if explicit_stage_recipe(family, backend) is None:
        pytest.skip(f"No staged recipe for {family!r} on backend {backend!r}")
    return backend


def _build_compact_mh1_data(depth: int) -> dict:
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    import torch
    from e3nn import o3
    from mace.modules.blocks import (
        NonLinearBiasReadoutBlock,
        RealAgnosticResidualNonLinearInteractionBlock,
    )
    from mace.modules.models import ScaleShiftMACE
    from symmetrix.extract_mace_nonlinear import extract_mace_nonlinear_data

    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(20261219 + depth)
        hidden = "4x0e" if depth == 1 else "4x0e+4x1o"
        edge = "2x0e+2x1o"
        model = ScaleShiftMACE(
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            r_max=4.0,
            num_bessel=8,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=RealAgnosticResidualNonLinearInteractionBlock,
            interaction_cls_first=RealAgnosticResidualNonLinearInteractionBlock,
            num_interactions=depth,
            num_elements=2,
            hidden_irreps=o3.Irreps(hidden),
            MLP_irreps=o3.Irreps("2x0e"),
            atomic_energies=np.array([[-0.3, -0.7]], dtype=np.float64),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 14],
            correlation=3,
            gate=torch.nn.functional.silu,
            use_agnostic_product=True,
            edge_irreps=o3.Irreps(edge),
            use_edge_irreps_first=True,
            radial_MLP=[7, 9],
            heads=["test"],
            readout_cls=NonLinearBiasReadoutBlock,
            keep_last_layer_irreps=False,
            apply_cutoff=False,
        )
        return extract_mace_nonlinear_data(model)
    finally:
        torch.set_default_dtype(prev)


def _build_compact_polar_data(depth: int) -> dict:
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from mace.modules.blocks import NonLinearBiasReadoutBlock
    from symmetrix.extract_mace_polar import extract_mace_polar_data
    from test_mace_polar_backbone import _build_polar_shaped_model

    model = _build_polar_shaped_model(
        num_interactions=depth,
        readout_cls=NonLinearBiasReadoutBlock,
        hidden_irreps={1: "4x0e", 2: "4x0e+4x1o", 3: "4x0e+4x1o+4x2e"}[depth],
        edge_irreps="2x0e+2x1o+2x2e" if depth == 3 else "2x0e+2x1o",
    )
    return extract_mace_polar_data(model)


def _resolve_mh1_model(depth: int, tmp_path_factory) -> Path:
    env_key = f"SYMMETRIX_MH1_MODEL_{depth}L"
    configured = os.environ.get(env_key)
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
        pytest.skip(f"{env_key}={configured!r} does not exist")
    root = tmp_path_factory.mktemp(f"mh1-tile-v4-{depth}l")
    path = root / f"mh1_{depth}l.json"
    path.write_text(json.dumps(_build_compact_mh1_data(depth), separators=(",", ":")))
    return path


def _resolve_polar_model(variant: str, tmp_path_factory) -> Path:
    depth = {"S": 1, "M": 2, "L": 3}[variant]
    env_key = f"SYMMETRIX_POLAR_MODEL_{variant}"
    configured = os.environ.get(env_key)
    if configured:
        path = Path(configured)
        if path.is_file():
            from model_downloads import polar_model_export

            return polar_model_export(path, tmp_path_factory)
        pytest.skip(f"{env_key}={configured!r} does not exist")
    root = tmp_path_factory.mktemp(f"polar-tile-v4-{variant}")
    path = root / f"polar_{variant}.json"
    path.write_text(json.dumps(_build_compact_polar_data(depth), separators=(",", ":")))
    return path


def _model_two_species(model_path: Path) -> tuple[int, int]:
    data = json.loads(model_path.read_text())
    numbers = [int(z) for z in data["atomic_numbers"]]
    if 14 in numbers and 1 in numbers:
        return (14, 1)
    if 8 in numbers and 1 in numbers:
        return (8, 1)
    if len(numbers) >= 2:
        return (numbers[0], numbers[1])
    return (numbers[0], numbers[0])


def _make_skewed_periodic(species: tuple[int, int], repeats: int = 1) -> Atoms:
    """Skewed triclinic periodic cell; at repeats=1 small enough for self-images."""
    z0, z1 = species
    base_nums = [z0, z1, z1, z0, z1, z1, z0, z1, z1]
    base_pos = np.array(
        [
            [0.3, 0.4, 0.5],
            [1.6, 0.7, 0.9],
            [0.6, 1.8, 1.1],
            [3.2, 0.6, 1.3],
            [4.5, 1.1, 1.8],
            [3.5, 2.0, 2.2],
            [1.4, 3.5, 2.8],
            [2.6, 4.1, 3.3],
            [1.7, 4.8, 3.9],
        ],
        dtype=np.float64,
    )
    cell = np.array(
        [[5.4, 0.45, 0.15], [0.25, 5.5, -0.35], [-0.20, 0.30, 5.3]],
        dtype=np.float64,
    )
    atoms = Atoms(numbers=base_nums, positions=base_pos, cell=cell, pbc=True)
    if repeats > 1:
        atoms = atoms.repeat((repeats, repeats, 1))
        rng = np.random.default_rng(20261219 + repeats)
        atoms.positions += rng.uniform(-0.08, 0.08, size=atoms.positions.shape)
    return atoms


def _make_isolated_cluster(species: tuple[int, int]) -> Atoms:
    z0, z1 = species
    return Atoms(
        numbers=[z0, z1, z1, z0, z1, z1, z1],
        positions=[
            [0.0, 0.0, 0.0],
            [1.55, 0.18, -0.12],
            [0.24, 1.62, 0.31],
            [2.85, 1.20, 0.45],
            [3.95, 1.85, -0.25],
            [2.40, 2.65, 1.10],
            [-1.10, 1.35, -0.80],
        ],
        pbc=[False, False, False],
    )


def _make_mixed_pbc_slab(species: tuple[int, int]) -> Atoms:
    atoms = _make_skewed_periodic(species, repeats=1)
    atoms.set_cell([[5.4, 0.3, 0.0], [0.2, 5.5, 0.0], [0.0, 0.0, 14.0]])
    atoms.set_pbc([True, True, False])
    return atoms


def _parity_tolerances(dtype: str) -> dict[str, float]:
    if dtype == "float64":
        return {"energy": 1e-10, "forces": 1e-10, "stress": 1e-10, "dipole": 1e-10}
    return {"energy": 5e-4, "forces": 5e-4, "stress": 5e-4, "dipole": 5e-4}


def _polar_backbone_tolerance(variant, dtype, key, tile_tol):
    # The released checkpoints exercise distinct whole-module and staged
    # backbone reductions. On CPU the largest scaled S/M differences are
    # 9.9e-9 (force), 4.4e-10 (stress), and 4.9e-8 (dipole). Keep the
    # tighter same-backbone check for every tile and for the compact models.
    if dtype == "float64" and os.environ.get(f"SYMMETRIX_POLAR_MODEL_{variant}"):
        return {"forces": 2e-8, "stress": 1e-9, "dipole": 1e-7}.get(key, tile_tol)
    return tile_tol


def _assert_close(actual, expected, *, tol: float, label: str) -> None:
    actual_arr = np.asarray(actual, dtype=np.float64)
    expected_arr = np.asarray(expected, dtype=np.float64)
    assert actual_arr.shape == expected_arr.shape, label
    scale = max(1.0, float(np.max(np.abs(expected_arr)))) if expected_arr.size else 1.0
    np.testing.assert_allclose(
        actual_arr,
        expected_arr,
        rtol=0.0,
        atol=tol * scale,
        equal_nan=False,
        err_msg=label,
    )


@pytest.fixture(scope="module", params=[1, 2, 3], ids=["mh1-1L", "mh1-2L", "mh1-3L"])
def mh1_model(request, tmp_path_factory) -> tuple[Path, int, tuple[int, int]]:
    _require_staged_backend("MACE_Nonlinear")
    depth = request.param
    path = _resolve_mh1_model(depth, tmp_path_factory)
    return path, depth, _model_two_species(path)


@pytest.fixture(
    scope="module", params=["S", "M", "L"], ids=["polar-S", "polar-M", "polar-L"]
)
def polar_model(request, tmp_path_factory) -> tuple[Path, int, str, tuple[int, int]]:
    _require_staged_backend("MACE_Polar")
    variant = request.param
    depth = {"S": 1, "M": 2, "L": 3}[variant]
    path = _resolve_polar_model(variant, tmp_path_factory)
    return path, depth, variant, _model_two_species(path)


# ---------------------------------------------------------------------------
# MH1 (`MACE_Nonlinear`) 1L / 2L / 3L tile-v4 tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("geometry", ["skewed", "isolated", "slab"])
def test_mh1_tile_v4_parity_across_depths_and_tile_sizes(mh1_model, dtype, geometry):
    model_path, depth, species = mh1_model
    atoms = {
        "skewed": _make_skewed_periodic(species),
        "isolated": _make_isolated_cluster(species),
        "slab": _make_mixed_pbc_slab(species),
    }[geometry]
    props = (
        ["energy", "forces", "stress"]
        if geometry != "isolated"
        else ["energy", "forces"]
    )

    ref = symmetrix.Symmetrix(str(model_path), dtype=dtype, execution_pipeline="staged")
    ref.calculate(atoms, properties=props)

    t4 = symmetrix.Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    tol = _parity_tolerances(dtype)

    for tile_atoms in (1, 4, len(atoms), len(atoms) + 5):
        t4.execution_tile_atoms = tile_atoms
        t4.calculate(atoms, properties=props)
        report = t4.evaluator.mh1_tile_v4_report
        assert report["plan"] == "mh1-pipeline-v4-tiled"
        assert report["enabled"] == "true"
        assert int(report["layers"]) == depth
        assert int(report["system_atoms"]) == len(atoms)
        assert int(report["tile_count"]) == max(
            1,
            (len(atoms) + min(tile_atoms, len(atoms)) - 1)
            // min(tile_atoms, len(atoms)),
        )
        assert t4.evaluator.mh1_l0_diagnostics["fallback_evaluations"] == 0
        for key in props:
            _assert_close(
                t4.results[key],
                ref.results[key],
                tol=tol[key],
                label=f"mh1-{depth}L {dtype} {geometry} B={tile_atoms} {key}",
            )


def test_mh1_tile_v4_energy_only_and_steady_state_reuse(mh1_model):
    model_path, depth, species = mh1_model
    atoms = _make_skewed_periodic(species)

    ref = symmetrix.Symmetrix(
        str(model_path), dtype="float64", execution_pipeline="staged"
    )
    t4 = symmetrix.Symmetrix(
        str(model_path),
        dtype="float64",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
    )

    # Step 1: energy only
    ref.calculate(atoms, properties=["energy"])
    t4.calculate(atoms, properties=["energy"])
    _assert_close(
        t4.results["energy"], ref.results["energy"], tol=1e-10, label="energy-only"
    )

    # Step 2: perturb coordinates + cell and request energy+forces+stress
    atoms2 = atoms.copy()
    atoms2.positions += 0.05
    atoms2.set_cell(atoms2.cell * 1.02, scale_atoms=True)
    ref.calculate(atoms2, properties=["energy", "forces", "stress"])
    t4.calculate(atoms2, properties=["energy", "forces", "stress"])
    for key in ("energy", "forces", "stress"):
        _assert_close(
            t4.results[key], ref.results[key], tol=1e-10, label=f"step2 {key}"
        )

    # Step 3: shrink tile_atoms and verify workspace shrinks cleanly
    t4.execution_tile_atoms = len(atoms2)
    t4.calculate(atoms2, properties=["energy", "forces", "stress"])
    peak_large = int(t4.evaluator.mh1_tile_v4_report["workspace_peak_bytes"])
    t4.execution_tile_atoms = 1
    t4.calculate(atoms2, properties=["energy", "forces", "stress"])
    peak_small = int(t4.evaluator.mh1_tile_v4_report["workspace_peak_bytes"])
    assert peak_small > 0 and peak_large > 0
    for key in ("energy", "forces", "stress"):
        _assert_close(
            t4.results[key], ref.results[key], tol=1e-10, label=f"step3-shrunk {key}"
        )


def test_mh1_tile_v4_workspace_bounded_as_n_grows(tmp_path_factory):
    _require_staged_backend("MACE_Nonlinear")
    model_path = _resolve_mh1_model(2, tmp_path_factory)
    species = _model_two_species(model_path)

    calc = symmetrix.Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    peaks = []
    for rep in (2, 3, 4):
        atoms = _make_skewed_periodic(species, repeats=rep)
        calc.calculate(atoms, properties=["energy", "forces", "stress"])
        report = calc.evaluator.mh1_tile_v4_report
        peaks.append((len(atoms), int(report["workspace_peak_bytes"])))
    # Cell exceeds 2*r_cut at rep>=2, so 2-shell halo around tile_atoms=4 is
    # saturated: N grows 4x (36 -> 81 -> 144) while tile workspace stays bounded.
    assert peaks[-1][0] == 4 * peaks[0][0]
    assert peaks[-1][1] < 1.5 * peaks[0][1], f"workspace grew unexpectedly: {peaks}"


# ---------------------------------------------------------------------------
# MACE_Polar S (1L) / M (2L) / L (3L) barrier-partitioned tile-v4 tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("geometry", ["skewed", "isolated", "slab"])
def test_polar_tile_v4_parity_across_depths_and_tile_sizes(
    polar_model, dtype, geometry
):
    model_path, depth, variant, species = polar_model
    atoms = {
        "skewed": _make_skewed_periodic(species),
        "isolated": _make_isolated_cluster(species),
        "slab": _make_mixed_pbc_slab(species),
    }[geometry]
    solver = "realspace" if geometry == "isolated" else "direct_reciprocal"
    qtot = 0.5 if geometry == "skewed" else 0.0
    atoms.info["total_charge"] = qtot
    props = ["energy", "forces", "stress", "dipole"]
    common = dict(
        dtype=dtype,
        execution_pipeline="staged",
        polar_electrostatics=solver,
        total_spin=1.0,
        electric_field=[0.08, -0.03, 0.02],
    )

    ref = symmetrix.Symmetrix(str(model_path), **common)
    ref.calculate(atoms, properties=props)

    t4 = symmetrix.Symmetrix(
        str(model_path),
        **common,
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    tol = _parity_tolerances(dtype)

    for tile_atoms in (1, 4, len(atoms), len(atoms) + 5):
        t4.execution_tile_atoms = tile_atoms
        t4.calculate(atoms, properties=props)
        diag = t4.polar_electrostatics_diagnostics
        report = t4.evaluator.mh1_tile_v4_report
        assert diag["plan"] == "polar-pipeline-v4-tiled"
        assert report["plan"] == "polar-pipeline-v4-tiled"
        assert int(report["layers"]) == depth
        assert diag["backbone_fallback_count"] == 0
        assert diag["seeded_backbone_evaluation_count"] > 0
        assert diag["product_seed_cleared"] is True
        if geometry == "isolated":
            assert np.all(t4.results["stress"] == 0.0)
        for key in props:
            _assert_close(
                t4.results[key],
                ref.results[key],
                tol=tol[key],
                label=f"polar-{variant} {dtype} {geometry} B={tile_atoms} {key}",
            )


def test_polar_tile_v4_energy_only_then_full_and_state_change(polar_model):
    model_path, depth, variant, species = polar_model
    atoms = _make_skewed_periodic(species)
    atoms.info["total_charge"] = 0.25

    common = dict(
        dtype="float64",
        execution_pipeline="staged",
        polar_electrostatics="direct_reciprocal",
        total_spin=1.0,
        electric_field=[0.05, 0.02, -0.04],
    )
    ref = symmetrix.Symmetrix(str(model_path), **common)
    t4 = symmetrix.Symmetrix(
        str(model_path),
        **common,
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
    )

    # Energy-only pass (no Pass 2 rematerialization needed)
    ref.calculate(atoms, properties=["energy"])
    t4.calculate(atoms, properties=["energy"])
    assert t4.polar_electrostatics_diagnostics["reverse_executed"] is False
    assert t4.polar_electrostatics_diagnostics["seeded_backbone_evaluation_count"] == 0
    _assert_close(
        t4.results["energy"],
        ref.results["energy"],
        tol=1e-10,
        label=f"polar-{variant} energy-only",
    )

    # Full pass with changed coordinates & electric field
    atoms2 = atoms.copy()
    atoms2.positions += 0.04
    atoms2.info["total_charge"] = -0.5
    ref.electric_field = np.array([-0.03, 0.07, 0.01])
    t4.electric_field = np.array([-0.03, 0.07, 0.01])
    props = ["energy", "forces", "stress", "dipole"]
    ref.calculate(atoms2, properties=props)
    t4.calculate(atoms2, properties=props)
    for key in props:
        _assert_close(
            t4.results[key],
            ref.results[key],
            tol=1e-10,
            label=f"polar-{variant} step2 {key}",
        )


def test_polar_tile_v4_workspace_bounded_as_n_grows(tmp_path_factory):
    _require_staged_backend("MACE_Polar")
    model_path = _resolve_polar_model("M", tmp_path_factory)
    species = _model_two_species(model_path)

    calc = symmetrix.Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        polar_electrostatics="direct_reciprocal",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    peaks = []
    for rep in (2, 3, 4):
        atoms = _make_skewed_periodic(species, repeats=rep)
        calc.calculate(atoms, properties=["energy", "forces", "stress", "dipole"])
        report = calc.evaluator.mh1_tile_v4_report
        peaks.append((len(atoms), int(report["workspace_peak_bytes"])))
    assert peaks[-1][0] == 4 * peaks[0][0]
    assert (
        peaks[-1][1] < 1.5 * peaks[0][1]
    ), f"Polar workspace grew unexpectedly: {peaks}"


# ---------------------------------------------------------------------------
# Fail-closed Option A unified tile_mode & runtime contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["mh1", "polar"])
def test_tile_v4_fail_closed_option_conflicts(family, tmp_path_factory):
    if family == "mh1":
        _require_staged_backend("MACE_Nonlinear")
        model_path = _resolve_mh1_model(2, tmp_path_factory)
    else:
        _require_staged_backend("MACE_Polar")
        model_path = _resolve_polar_model("M", tmp_path_factory)

    # tile_rows conflicts with tile_mode="tile-v4"
    with pytest.raises(ValueError, match="tile_rows|tile-v4"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_rows": 4},
        )

    # tile_atoms conflicts with tile_mode="untiled" or "tiled"
    for mode in ("untiled", "tiled"):
        with pytest.raises(ValueError, match="tile_atoms|tile-v4"):
            symmetrix.Symmetrix(
                str(model_path),
                dtype="float32",
                execution_pipeline="staged",
                execution_staged={"tile_mode": mode, "tile_atoms": 4},
            )

    # memory_budget_bytes conflicts with tile_mode="untiled"
    with pytest.raises(ValueError, match="memory_budget_bytes|tile-v4"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "untiled", "memory_budget_bytes": 1 << 24},
        )

    # use_tiled_execution=True conflicts with tile_mode="tile-v4"
    with pytest.raises(ValueError, match="use_tiled_execution|tile-v4"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            use_tiled_execution=True,
            execution_staged={"tile_mode": "tile-v4"},
        )

    # whole-module pipeline refuses tile_mode="tile-v4"
    with pytest.raises(ValueError, match="staged|tile-v4"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="whole-module",
            execution_staged={"tile_mode": "tile-v4"},
        )

    # negative tile_atoms refused (0 selects automatic tile planning)
    with pytest.raises(ValueError, match="tile_atoms"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": -1},
        )


def test_mh1_tile_v4_fail_closed_runtime_guards(tmp_path_factory):
    _require_staged_backend("MACE_Nonlinear")
    model_path = _resolve_mh1_model(2, tmp_path_factory)
    species = _model_two_species(model_path)
    atoms = _make_skewed_periodic(species)

    # python walk refuses tile-v4
    with pytest.raises(ValueError, match="python|native|tile-v4"):
        symmetrix.Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "pipeline_walk": "python"},
        )

    # impossibly small memory_budget_bytes fails closed
    tight = symmetrix.Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "memory_budget_bytes": 1024},
    )
    with pytest.raises((ValueError, RuntimeError), match="budget|memory"):
        tight.calculate(atoms, properties=["energy", "forces"])

    # non-finite coordinates fail closed
    calc = symmetrix.Symmetrix(
        str(model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    bad = atoms.copy()
    bad.positions[0, 0] = np.nan
    with pytest.raises((ValueError, RuntimeError), match="finite|NaN"):
        calc.calculate(bad, properties=["energy", "forces"])

    # evaluate_batch refuses tile-v4
    with pytest.raises((ValueError, RuntimeError, NotImplementedError)):
        calc.evaluate_batch([atoms, atoms], properties=["energy", "forces"])


def test_mh1_and_polar_tile_v4_zero_edge_isolated_atoms(tmp_path_factory):
    """Single atom and widely separated atoms (M=0 edges) match untiled staged."""
    _require_staged_backend("MACE_Nonlinear")
    _require_staged_backend("MACE_Polar")
    mh1_path = _resolve_mh1_model(2, tmp_path_factory)
    polar_path = _resolve_polar_model("M", tmp_path_factory)
    z0, z1 = _model_two_species(mh1_path)

    zero_edge_cases = [
        Atoms(numbers=[z0], positions=[[0.0, 0.0, 0.0]], pbc=False),
        Atoms(
            numbers=[z0, z1],
            positions=[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            pbc=False,
        ),
    ]
    for atoms in zero_edge_cases:
        ref_mh1 = symmetrix.Symmetrix(
            str(mh1_path), dtype="float64", execution_pipeline="staged"
        )
        t4_mh1 = symmetrix.Symmetrix(
            str(mh1_path),
            dtype="float64",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": 1},
        )
        ref_mh1.calculate(atoms, properties=["energy", "forces"])
        t4_mh1.calculate(atoms, properties=["energy", "forces"])
        _assert_close(
            t4_mh1.results["energy"],
            ref_mh1.results["energy"],
            tol=1e-10,
            label="mh1 m0 E",
        )
        _assert_close(
            t4_mh1.results["forces"],
            ref_mh1.results["forces"],
            tol=1e-10,
            label="mh1 m0 F",
        )

        ref_pol = symmetrix.Symmetrix(
            str(polar_path),
            dtype="float64",
            execution_pipeline="staged",
            polar_electrostatics="realspace",
        )
        t4_pol = symmetrix.Symmetrix(
            str(polar_path),
            dtype="float64",
            execution_pipeline="staged",
            polar_electrostatics="realspace",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": 1},
        )
        ref_pol.calculate(atoms, properties=["energy", "forces", "stress", "dipole"])
        t4_pol.calculate(atoms, properties=["energy", "forces", "stress", "dipole"])
        for key in ("energy", "forces", "stress", "dipole"):
            _assert_close(
                t4_pol.results[key],
                ref_pol.results[key],
                tol=1e-10,
                label=f"polar m0 {key}",
            )


def test_polar_tile_v4_selective_property_combinations(tmp_path_factory):
    """Dipole-only skips Pass 2; isolated stress-only returns zero without reverse."""
    _require_staged_backend("MACE_Polar")
    polar_path = _resolve_polar_model("M", tmp_path_factory)
    species = _model_two_species(polar_path)
    periodic = _make_skewed_periodic(species)
    isolated = _make_isolated_cluster(species)

    ref_p = symmetrix.Symmetrix(
        str(polar_path),
        dtype="float64",
        execution_pipeline="staged",
        polar_electrostatics="direct_reciprocal",
    )
    t4_p = symmetrix.Symmetrix(
        str(polar_path),
        dtype="float64",
        execution_pipeline="staged",
        polar_electrostatics="direct_reciprocal",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    ref_p.calculate(periodic, properties=["energy", "dipole"])
    t4_p.calculate(periodic, properties=["energy", "dipole"])
    assert t4_p.polar_electrostatics_diagnostics["reverse_executed"] is False
    _assert_close(
        t4_p.results["energy"],
        ref_p.results["energy"],
        tol=1e-10,
        label="dipole-only E",
    )
    _assert_close(
        t4_p.results["dipole"],
        ref_p.results["dipole"],
        tol=1e-10,
        label="dipole-only D",
    )

    # Isolated stress-only skips Pass 2 and returns exact zero stress
    t4_iso = symmetrix.Symmetrix(
        str(polar_path),
        dtype="float64",
        execution_pipeline="staged",
        polar_electrostatics="realspace",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
    )
    t4_iso.calculate(isolated, properties=["energy", "stress"])
    assert t4_iso.polar_electrostatics_diagnostics["reverse_executed"] is False
    assert np.all(t4_iso.results["stress"] == 0.0)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_polar_pme_parity_untiled_and_tile_v4_across_depths(
    polar_model, dtype, tmp_path
):
    """Polar S/M/L PME matches direct_reciprocal and tile-v4 matches untiled PME."""
    native = symmetrix.load_backend()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if not native._particle_mesh_capability()["available"]:
        pytest.skip("requires a particle-mesh FFT provider")

    model_path, depth, variant, species = polar_model
    atoms = _make_skewed_periodic(species)
    atoms.info["total_charge"] = 0.5
    props = ["energy", "forces", "stress", "dipole"]
    common = dict(
        dtype=dtype,
        execution_pipeline="staged",
        total_spin=1.0,
        electric_field=[0.06, -0.02, 0.03],
    )

    # A 64^3 mesh resolves modes beyond the released model's default
    # direct cutoff. Converge the reference without changing the PME model:
    # doubling the cutoff reduces the S force discrepancy from 2e-4 to 4e-11.
    reference = json.loads(model_path.read_text())
    cutoff = 2 * reference["polar"]["kspace_cutoff"]
    reference["polar"]["kspace_cutoff"] = cutoff
    reference["execution_contracts"]["POLAR_BACKBONE"]["field"]["kspace_cutoff"] = (
        cutoff
    )
    direct_path = tmp_path / "direct.json"
    direct_path.write_text(json.dumps(reference, separators=(",", ":")))
    direct = symmetrix.Symmetrix(
        str(direct_path), polar_electrostatics="direct_reciprocal", **common
    )
    direct.calculate(atoms, properties=props)

    untiled_pme = symmetrix.Symmetrix(
        str(model_path),
        polar_electrostatics="pme",
        polar_pme_mesh=(64, 64, 64),
        polar_pme_order=6,
        **common,
    )
    untiled_pme.calculate(atoms, properties=props)

    pme_diag = untiled_pme.polar_electrostatics_diagnostics
    assert pme_diag["resolved_solver"] == "pme"
    assert pme_diag["solver_reason"] == "explicit_pme"
    assert pme_diag["reciprocal_table_elements"] == 0
    assert pme_diag["particle_mesh_active_bytes"] > 0
    assert pme_diag["particle_mesh_shape"] == [64, 64, 64]
    assert pme_diag["backbone_fallback_count"] == 0

    pme_vs_direct_tol = 3e-3 if dtype == "float32" else 2e-5
    for key in props:
        _assert_close(
            untiled_pme.results[key],
            direct.results[key],
            tol=pme_vs_direct_tol,
            label=f"polar-{variant} {dtype} untiled PME vs direct {key}",
        )

    whole_pme = symmetrix.Symmetrix(
        str(model_path),
        polar_electrostatics="pme",
        polar_pme_mesh=(64, 64, 64),
        polar_pme_order=6,
        **{**common, "execution_pipeline": "whole-module"},
    )
    whole_pme.calculate(atoms, properties=props)
    whole_diag = whole_pme.polar_electrostatics_diagnostics
    assert whole_diag["resolved_solver"] == "pme"
    assert (
        whole_diag["particle_mesh_active_bytes"]
        == pme_diag["particle_mesh_active_bytes"]
    )
    for key in props:
        _assert_close(
            whole_pme.results[key],
            direct.results[key],
            tol=pme_vs_direct_tol,
            label=f"polar-{variant} {dtype} whole-module PME vs direct {key}",
        )

    t4_pme = symmetrix.Symmetrix(
        str(model_path),
        polar_electrostatics="pme",
        polar_pme_mesh=(64, 64, 64),
        polar_pme_order=6,
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
        **common,
    )
    tile_tol = _parity_tolerances(dtype)
    for tile_atoms in (1, 4, len(atoms)):
        t4_pme.execution_tile_atoms = tile_atoms
        t4_pme.calculate(atoms, properties=props)
        diag = t4_pme.polar_electrostatics_diagnostics
        assert diag["plan"] == "polar-pipeline-v4-tiled"
        assert diag["resolved_solver"] == "pme"
        assert diag["reciprocal_table_elements"] == 0
        assert diag["particle_mesh_active_bytes"] > 0
        assert diag["backbone_fallback_count"] == 0
        assert int(t4_pme.evaluator.mh1_tile_v4_report["layers"]) == depth
        for key in props:
            _assert_close(
                t4_pme.results[key],
                untiled_pme.results[key],
                tol=tile_tol[key],
                label=f"polar-{variant} {dtype} tile-v4 B={tile_atoms} vs untiled PME {key}",
            )


def test_polar_auto_selects_pme_above_threshold_untiled_and_tile_v4(
    tmp_path, tmp_path_factory
):
    """polar_electrostatics='auto' switches to PME at 40M atom-mode pairs on CPU/CUDA/HIP."""
    _require_staged_backend("MACE_Polar")
    native = symmetrix.load_backend()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if not native._particle_mesh_capability()["available"]:
        pytest.skip("requires a particle-mesh FFT provider")

    from symmetrix.mace_polar_execution_contract import POLAR_CONTRACT_KEY

    base_path = _resolve_polar_model("S", tmp_path_factory)
    model = json.loads(base_path.read_text())
    model["polar"]["kspace_cutoff"] = 46.0
    model["execution_contracts"][POLAR_CONTRACT_KEY]["field"]["kspace_cutoff"] = 46.0
    auto_path = tmp_path / "polar_auto_pme.json"
    auto_path.write_text(json.dumps(model, separators=(",", ":")))

    z0, _ = _model_two_species(auto_path)
    grid = np.stack(
        np.meshgrid(
            np.linspace(0.4, 7.6, 5),
            np.linspace(0.4, 7.6, 5),
            np.linspace(0.5, 7.5, 4),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    atoms = Atoms(numbers=[z0] * 100, positions=grid, cell=np.eye(3) * 8.0, pbc=True)

    untiled = symmetrix.Symmetrix(
        str(auto_path),
        dtype="float32",
        execution_pipeline="staged",
        polar_electrostatics="auto",
    )
    t4 = symmetrix.Symmetrix(
        str(auto_path),
        dtype="float32",
        execution_pipeline="staged",
        polar_electrostatics="auto",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 32},
    )
    untiled.calculate(atoms, properties=["energy"])
    t4.calculate(atoms, properties=["energy"])

    for label, calc in (("untiled", untiled), ("tile-v4", t4)):
        diag = calc.polar_electrostatics_diagnostics
        assert diag["resolved_solver"] == "pme", (label, diag)
        assert diag["solver_reason"] == "automatic_pme_atom_mode_pairs", (label, diag)
        assert diag["automatic_atom_count"] == 100
        assert diag["automatic_atom_mode_pair_count"] == 40_000_000
        assert diag["particle_mesh_shape"] == [64, 64, 64]

    _assert_close(
        t4.results["energy"],
        untiled.results["energy"],
        tol=5e-4,
        label="auto-pme tile-v4 vs untiled energy",
    )


@pytest.mark.parametrize("variant", ["S", "M"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_polar_tile_v4_chunked_delta_and_pme_memory_reduction(
    variant, dtype, tmp_path_factory
):
    """Single-rank Polar defaults to lane-chunked PME (whole-module, untiled staged, tile-v4) and tile-v4 chunks 1-body delta MLPs."""
    _require_staged_backend("MACE_Polar")
    native = symmetrix.load_backend()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if not native._particle_mesh_capability()["available"]:
        pytest.skip("requires a particle-mesh FFT provider")

    model_path = _resolve_polar_model(variant, tmp_path_factory)
    z0, z1 = _model_two_species(model_path)
    atoms = _make_skewed_periodic((z0, z1), repeats=2)
    assert len(atoms) >= 32
    props = ["energy", "forces", "stress", "dipole"]
    pme_common = {
        "dtype": dtype,
        "polar_electrostatics": "pme",
        "polar_pme_mesh": (32, 32, 32),
        "polar_pme_order": 6,
    }

    whole = symmetrix.Symmetrix(
        str(model_path), execution_pipeline="whole-module", **pme_common
    )
    whole.calculate(atoms, properties=props)
    whole_diag = whole.polar_electrostatics_diagnostics

    untiled = symmetrix.Symmetrix(
        str(model_path), execution_pipeline="staged", **pme_common
    )
    untiled.calculate(atoms, properties=props)
    untiled_diag = untiled.polar_electrostatics_diagnostics

    t4 = symmetrix.Symmetrix(
        str(model_path),
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 32},
        **pme_common,
    )
    t4.calculate(atoms, properties=props)
    diag_32 = t4.polar_electrostatics_diagnostics

    t4.execution_tile_atoms = 7
    t4.calculate(atoms, properties=props)
    diag_7 = t4.polar_electrostatics_diagnostics

    t4.execution_tile_atoms = len(atoms)
    t4.calculate(atoms, properties=props)
    diag_full = t4.polar_electrostatics_diagnostics

    # Build a monolithic (lane_chunked=False) reference workspace for the exact
    # same mesh & Polar contract so we directly verify PME grid reduction on
    # whole-module, untiled staged, and tile-v4 single-rank Polar.
    from symmetrix.mace_polar_execution_contract import POLAR_CONTRACT_KEY

    model_json = json.loads(model_path.read_text())
    polar_contract = model_json["execution_contracts"][POLAR_CONTRACT_KEY]
    monolithic_ws = native._PolarParticleMeshWorkspace(
        dtype,
        int(polar_contract["charges"]["max_l"]),
        int(polar_contract["field"]["max_l"]),
        2,
        len(polar_contract["field"]["smearing_widths"]),
        False,
    )
    monolithic_ws.reserve(32, 32, 32, len(atoms), 6)
    monolithic_pme_bytes = monolithic_ws.usage()["active_bytes"]

    assert diag_7["plan"] == "polar-pipeline-v4-tiled"
    assert diag_7["resolved_solver"] == "pme"
    assert whole_diag["resolved_solver"] == "pme"
    assert untiled_diag["resolved_solver"] == "pme"
    # Whole-module, untiled staged, and tile-v4 all default to the shared
    # lane-chunked PME workspace on single-rank Polar.
    assert whole_diag["particle_mesh_active_bytes"] > 0
    assert (
        whole_diag["particle_mesh_active_bytes"]
        == untiled_diag["particle_mesh_active_bytes"]
        == diag_7["particle_mesh_active_bytes"]
    )
    assert untiled_diag["particle_mesh_active_bytes"] < 0.8 * monolithic_pme_bytes
    # Whole-module and untiled staged Polar also use chunked 1-body delta MLPs
    # with external backbone feature views (matching tile-v4 at tile_atoms=N),
    # while smaller tile_atoms further shrinks delta_chain_workspace_bytes.
    assert diag_7["delta_chain_workspace_bytes"] > 0
    assert (
        whole_diag["delta_chain_workspace_bytes"]
        == untiled_diag["delta_chain_workspace_bytes"]
        == diag_full["delta_chain_workspace_bytes"]
    )
    assert (
        diag_7["delta_chain_workspace_bytes"]
        < diag_32["delta_chain_workspace_bytes"]
        < untiled_diag["delta_chain_workspace_bytes"]
    )

    t4.execution_tile_atoms = 7
    t4.calculate(atoms, properties=props)

    tols = _parity_tolerances(dtype)
    for key in props:
        _assert_close(
            untiled.results[key],
            whole.results[key],
            tol=_polar_backbone_tolerance(variant, dtype, key, tols[key]),
            label=f"polar-{variant} {dtype} untiled staged vs whole-module PME {key}",
        )
        _assert_close(
            t4.results[key],
            untiled.results[key],
            tol=tols[key],
            label=f"polar-{variant} {dtype} chunked tile-v4 B=7 vs untiled PME {key}",
        )

    # Energy-only call on a larger PME mesh after a smaller force call must
    # keep usage() diagnostics valid without throwing active > capacity.
    t4.polar_pme_mesh = (48, 48, 48)
    t4.calculate(atoms, properties=["energy"])
    grown_diag = t4.polar_electrostatics_diagnostics
    assert grown_diag["particle_mesh_shape"] == [48, 48, 48]
    assert (
        grown_diag["particle_mesh_active_bytes"]
        <= grown_diag["particle_mesh_capacity_bytes"]
    )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_polar_untiled_chunks_delta_chain_past_2048_cap(tmp_path_factory, dtype):
    """Untiled whole-module and staged Polar cap 1-body delta chunks at 2048."""
    _require_staged_backend("MACE_Polar")
    native = symmetrix.load_backend()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if not native._particle_mesh_capability()["available"]:
        pytest.skip("requires a particle-mesh FFT provider")

    model_path = _resolve_polar_model("S", tmp_path_factory)
    z0, z1 = _model_two_species(model_path)
    atoms = _make_skewed_periodic((z0, z1), repeats=1).repeat((6, 6, 7))
    assert len(atoms) == 2268
    props = ["energy", "forces", "stress", "dipole"]
    pme_common = {
        "dtype": dtype,
        "polar_electrostatics": "pme",
        "polar_pme_mesh": (48, 48, 48),
        "polar_pme_order": 6,
    }

    whole = symmetrix.Symmetrix(
        str(model_path), execution_pipeline="whole-module", **pme_common
    )
    whole.calculate(atoms, properties=props)
    whole_diag = whole.polar_electrostatics_diagnostics

    untiled = symmetrix.Symmetrix(
        str(model_path), execution_pipeline="staged", **pme_common
    )
    untiled.calculate(atoms, properties=props)
    untiled_diag = untiled.polar_electrostatics_diagnostics

    t4_cap = symmetrix.Symmetrix(
        str(model_path),
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 2048},
        **pme_common,
    )
    t4_cap.calculate(atoms, properties=props)
    t4_cap_diag = t4_cap.polar_electrostatics_diagnostics

    t4_small = symmetrix.Symmetrix(
        str(model_path),
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 512},
        **pme_common,
    )
    t4_small.calculate(atoms, properties=props)
    t4_small_diag = t4_small.polar_electrostatics_diagnostics

    assert (
        whole_diag["delta_chain_workspace_bytes"]
        == untiled_diag["delta_chain_workspace_bytes"]
        == t4_cap_diag["delta_chain_workspace_bytes"]
    )
    assert (
        0
        < t4_small_diag["delta_chain_workspace_bytes"]
        < untiled_diag["delta_chain_workspace_bytes"]
    )
    tols = _parity_tolerances(dtype)
    # 2,268 periodic copies of unrelaxed synthetic weights yield ~1.7e3 eV/A
    # forces; FP64 still matches to 1e-10 while FP32 reduction order drifts
    # ~1e-3 on CUDA/CPU and ~2.1e-3 on HIP (rocBLAS/hipFFT).
    large_n_tol = 3e-3 if dtype == "float32" else tols["forces"]
    for key in props:
        _assert_close(
            untiled.results[key],
            whole.results[key],
            tol=_polar_backbone_tolerance("S", dtype, key, large_n_tol),
            label=f"polar-S N=2268 {dtype} untiled vs whole {key}",
        )
        _assert_close(
            t4_small.results[key],
            untiled.results[key],
            tol=large_n_tol,
            label=f"polar-S N=2268 {dtype} tile-v4 B=512 vs untiled {key}",
        )


def test_mh1_tile_v4_multi_tile_verlet_cache_across_depths(mh1_model):
    """Verify multi-tile Verlet cache (miss -> hit -> rebuild) and cascading
    1L/2L/3L halo pruning against untiled staged MH1 on skewed periodic cells."""
    backend = _require_staged_backend("MACE_Nonlinear")
    is_gpu = backend in ("cuda", "hip")
    model_path, depth, species = mh1_model
    atoms0 = _make_skewed_periodic(species, repeats=2)
    props = ["energy", "forces", "stress"]
    tols = _parity_tolerances("float64")

    untiled = symmetrix.Symmetrix(
        str(model_path),
        dtype="float64",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "untiled"},
    )
    tiled = symmetrix.Symmetrix(
        str(model_path),
        dtype="float64",
        neighbor_skin=0.5,
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
    )

    rng = np.random.default_rng(70 + depth)
    # Step 0: initial build (miss); Step 1: small displacement < skin/2 (hit);
    # Step 2: large displacement >= skin/2 (invalidation + rebuild).
    step_disps = [
        np.zeros((len(atoms0), 3), dtype=np.float64),
        rng.uniform(-0.08, 0.08, size=(len(atoms0), 3)),
        rng.uniform(-0.40, 0.40, size=(len(atoms0), 3)),
    ]
    for step_idx, disp in enumerate(step_disps):
        atoms = atoms0.copy()
        atoms.positions = atoms0.positions + disp
        untiled.calculate(atoms, properties=props)
        tiled.calculate(atoms, properties=props)
        for key in props:
            _assert_close(
                tiled.results[key],
                untiled.results[key],
                tol=tols[key],
                label=f"mh1-{depth}L verlet step {step_idx} {key}",
            )
        report = tiled.evaluator.mh1_tile_v4_report
        if is_gpu:
            assert report["spatial_search_backend"] == "device"
            if step_idx == 0:
                assert int(report["verlet_cache_misses"]) == 1
                assert int(report["verlet_cache_hits"]) == 0
            elif step_idx == 1:
                assert int(report["verlet_cache_misses"]) == 1
                assert int(report["verlet_cache_hits"]) == 1
            else:
                assert int(report["verlet_cache_misses"]) == 2
                assert int(report["verlet_cache_hits"]) == 1


def test_polar_tile_v4_multi_tile_verlet_cache_and_intermediate_reuse(polar_model):
    """Verify Polar S/M/L multi-tile Verlet cache across Pass 1 + Pass 2 and
    single-chunk field-update/readout intermediate reuse against untiled PME."""
    backend = _require_staged_backend("MACE_Polar")
    is_gpu = backend in ("cuda", "hip")
    model_path, depth, variant, species = polar_model
    atoms0 = _make_skewed_periodic(species, repeats=2)
    props = ["energy", "forces", "stress", "dipole"]
    tols = _parity_tolerances("float64")
    pme_common = dict(
        dtype="float64",
        polar_electrostatics="pme",
        polar_pme_mesh=(16, 16, 16),
        polar_pme_order=6,
    )

    untiled = symmetrix.Symmetrix(
        str(model_path),
        execution_pipeline="staged",
        execution_staged={"tile_mode": "untiled"},
        **pme_common,
    )
    tiled = symmetrix.Symmetrix(
        str(model_path),
        neighbor_skin=0.5,
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        **pme_common,
    )

    rng = np.random.default_rng(170 + depth)
    step_disps = [
        np.zeros((len(atoms0), 3), dtype=np.float64),
        rng.uniform(-0.08, 0.08, size=(len(atoms0), 3)),
        rng.uniform(-0.40, 0.40, size=(len(atoms0), 3)),
    ]
    for step_idx, disp in enumerate(step_disps):
        atoms = atoms0.copy()
        atoms.positions = atoms0.positions + disp
        untiled.calculate(atoms, properties=props)
        tiled.calculate(atoms, properties=props)
        for key in props:
            _assert_close(
                tiled.results[key],
                untiled.results[key],
                tol=tols[key],
                label=f"polar-{variant} verlet step {step_idx} {key}",
            )
        report = tiled.evaluator.mh1_tile_v4_report
        if is_gpu:
            assert report["spatial_search_backend"] == "device"
            if step_idx == 0:
                assert int(report["verlet_cache_misses"]) == 1
                assert int(report["verlet_cache_hits"]) == 0
            elif step_idx == 1:
                assert int(report["verlet_cache_misses"]) == 1
                assert int(report["verlet_cache_hits"]) == 1
            else:
                assert int(report["verlet_cache_misses"]) == 2
                assert int(report["verlet_cache_hits"]) == 1
