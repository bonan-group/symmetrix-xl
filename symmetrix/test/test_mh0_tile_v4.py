"""Tests for MH0 tile-v4 memory-bounded spatial-tile streaming.

Covers:
- Phase 1: 1-layer and 2-layer standard MACE (with and without ZBL, single- and
  multi-species, periodic orthorhombic, small skewed triclinic cells with
  self-images, mixed PBC slabs, non-periodic finite-box and zero-cell clusters,
  isolated atoms with zero edges, FP32 and FP64 on host/CUDA and FP32 on HIP).
- Phase 2: 2-layer MACELES barrier-partitioned rematerialized streaming
  (periodic explicit Ewald, periodic particle-mesh when available, and
  non-periodic clusters; energy, site energies, forces, stress, les_energy,
  mace_les_energy, and latent_charges parity).
- Tile size sweeps (B=1, B not dividing N, B >= N, automatic tile planning, and
  memory-budgeted tile planning).
- Bounded workspace scaling verification as N grows at fixed B.
- Fail-closed refusals for unsupported modes, options, and families.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from foundation_stage_test_utils import (
    _pipeline_capture_model,
    _sensitive_m0_stage,
)
from symmetrix import Symmetrix
from symmetrix import symmetrix as native
from symmetrix.policy import PolicyAdmissionError
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_les_d3 import _mace_les_model


def _init_kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native._kokkos_default_execution_space()


def _is_hip() -> bool:
    return _init_kokkos() in ("HIP", "Hip")


def _write_model(tmp_path_factory, name: str, model: dict):
    path = tmp_path_factory.mktemp(f"tile_v4-{name}") / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    return path


def _release(calc):
    calc.close()
    calc.evaluator = None
    del calc
    gc.collect()


@pytest.fixture(scope="module")
def single_layer_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory, "single-layer", _executable_single_layer_model()
    )


@pytest.fixture(scope="module")
def two_layer_model_path(tmp_path_factory):
    return _write_model(tmp_path_factory, "two-layer", _pipeline_capture_model())


@pytest.fixture(scope="module")
def two_layer_no_zbl_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory, "two-layer-no-zbl", _pipeline_capture_model(has_zbl=False)
    )


@pytest.fixture(scope="module")
def two_layer_sensitive_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory,
        "two-layer-sensitive",
        _pipeline_capture_model(has_zbl=False, m0_stage=_sensitive_m0_stage(2, 128)),
    )


@pytest.fixture(scope="module")
def two_layer_les_model_path(tmp_path_factory):
    return _write_model(tmp_path_factory, "two-layer-les", _mace_les_model())


@pytest.fixture(scope="module")
def two_layer_les_v4_model_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory,
        "two-layer-les-v4",
        _mace_les_model(affine_basis="m0_composite"),
    )


@pytest.fixture(scope="module")
def two_layer_residual_model_path(tmp_path_factory):
    from test_foundation_pipeline_wide_residual import _residual_model

    return _write_model(
        tmp_path_factory,
        "two-layer-residual",
        _residual_model(128, 2),
    )


@pytest.fixture(scope="module")
def two_layer_field_model_path(tmp_path_factory):
    from test_batch_parity import _synthetic_macefield_v4_model

    return _write_model(
        tmp_path_factory,
        "two-layer-field",
        _synthetic_macefield_v4_model(atomic_numbers=(1, 8)),
    )


def _periodic_water_box(nx=2, ny=2, nz=2):
    """Multi-species periodic box with 3 * nx * ny * nz O/H atoms."""
    water = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=float
    )
    spacing = 3.2
    positions = []
    symbols = []
    rng = np.random.default_rng(20261219)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix * spacing, iy * spacing, iz * spacing])
                jitter = rng.uniform(-0.12, 0.12, size=(3, 3))
                for k, sym in enumerate(("O", "H", "H")):
                    positions.append(water[k] + shift + jitter[k])
                    symbols.append(sym)
    return Atoms(
        symbols=symbols,
        positions=positions,
        cell=[nx * spacing, ny * spacing, nz * spacing],
        pbc=True,
    )


def _skewed_small_periodic_cell():
    """Small triclinic cell with r_cut > L so atoms interact with periodic self-images."""
    cell = np.array(
        [
            [2.6, 0.0, 0.0],
            [0.9, 2.5, 0.0],
            [0.5, 0.7, 2.4],
        ],
        dtype=float,
    )
    frac = np.array(
        [
            [0.10, 0.15, 0.20],
            [0.55, 0.40, 0.30],
            [0.25, 0.75, 0.65],
            [0.80, 0.20, 0.85],
            [0.60, 0.80, 0.10],
        ],
        dtype=float,
    )
    return Atoms(
        symbols=["O", "H", "H", "O", "H"],
        positions=frac @ cell,
        cell=cell,
        pbc=True,
    )


def _single_species_periodic_cell():
    """Single-species periodic crystal (O only)."""
    cell = np.diag([4.2, 4.2, 4.2])
    positions = [
        [0.0, 0.0, 0.0],
        [2.1, 2.1, 0.1],
        [2.0, 0.2, 2.1],
        [0.1, 2.0, 2.2],
        [1.1, 1.0, 1.2],
        [3.1, 3.2, 3.0],
    ]
    return Atoms(
        symbols=["O"] * len(positions), positions=positions, cell=cell, pbc=True
    )


def _nonperiodic_cluster(*, zero_cell=False):
    """Non-periodic water trimer plus one isolated O atom (0 edges)."""
    positions = [
        [0.0, 0.0, 0.0],
        [0.96, 0.0, 0.0],
        [-0.24, 0.93, 0.0],
        [2.6, 0.4, 0.2],
        [3.5, 0.6, 0.1],
        [2.4, 1.3, 0.4],
        [1.2, 2.5, 0.5],
        [2.1, 2.6, 0.7],
        [1.0, 3.4, 0.3],
        [25.0, 25.0, 25.0],  # isolated atom (> r_cut from all others)
    ]
    symbols = ["O", "H", "H", "O", "H", "H", "O", "H", "H", "O"]
    cell = np.zeros((3, 3)) if zero_cell else np.diag([40.0, 40.0, 40.0])
    return Atoms(symbols=symbols, positions=positions, cell=cell, pbc=False)


def _mixed_pbc_slab():
    """2D periodic slab (pbc=(True, True, False)) with skewed in-plane vectors."""
    cell = np.array(
        [
            [3.8, 0.0, 0.0],
            [1.1, 3.6, 0.0],
            [0.0, 0.0, 18.0],
        ],
        dtype=float,
    )
    positions = [
        [0.2, 0.3, 5.0],
        [1.1, 0.5, 5.2],
        [0.4, 1.2, 5.1],
        [2.2, 1.8, 6.4],
        [3.0, 2.1, 6.6],
        [2.0, 2.7, 6.3],
        [1.4, 2.9, 7.8],
        [2.3, 3.0, 7.9],
    ]
    return Atoms(
        symbols=["O", "H", "H", "O", "H", "H", "O", "H"],
        positions=positions,
        cell=cell,
        pbc=[True, True, False],
    )


def _eval_staged(
    model_path,
    atoms,
    *,
    dtype="float32",
    tile_v4=False,
    tile_atoms=0,
    memory_budget_bytes=0,
    properties=("energy", "forces", "stress"),
):
    staged_opts = {}
    if tile_v4:
        staged_opts["tile_mode"] = "tile-v4"
        if tile_atoms:
            staged_opts["tile_atoms"] = tile_atoms
        if memory_budget_bytes:
            staged_opts["memory_budget_bytes"] = memory_budget_bytes
    calc = Symmetrix(
        str(model_path),
        dtype=dtype,
        execution_pipeline="staged",
        execution_staged=staged_opts or None,
    )
    try:
        calc.calculate(atoms, properties=list(properties))
        results = {k: copy.deepcopy(v) for k, v in calc.results.items()}
        report = dict(calc.evaluator.foundation_pipeline_report)
        tile_v4_report = dict(calc.evaluator.tile_v4_report)
        les_ws = (
            dict(calc.evaluator.les_charge_workspace_diagnostics)
            if getattr(calc, "_is_mace_les", False)
            else None
        )
    finally:
        _release(calc)
    return results, report, tile_v4_report, les_ws


def _assert_efs_match(actual, reference, *, dtype, check_stress=True, label=""):
    rtol = 1.0e-10 if dtype == "float64" else 2.0e-4
    atol = 1.0e-10 if dtype == "float64" else 5.0e-4
    np.testing.assert_allclose(
        actual["energy"],
        reference["energy"],
        rtol=rtol,
        atol=atol,
        err_msg=f"energy {label}",
    )
    np.testing.assert_allclose(
        actual["energies"],
        reference["energies"],
        rtol=rtol,
        atol=atol,
        err_msg=f"energies {label}",
    )
    np.testing.assert_allclose(
        actual["forces"],
        reference["forces"],
        rtol=rtol,
        atol=atol,
        err_msg=f"forces {label}",
    )
    if check_stress and "stress" in reference:
        np.testing.assert_allclose(
            actual["stress"],
            reference["stress"],
            rtol=rtol,
            atol=atol,
            err_msg=f"stress {label}",
        )


# ---------------------------------------------------------------------------
# Phase 1: 1-layer and 2-layer standard MACE parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_atoms", [1, 2, 5, 16, 64])
def test_tile_v4_single_layer_matches_untiled_staged(
    single_layer_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 1)  # 12 atoms
    ref, _, _, _ = _eval_staged(single_layer_model_path, atoms, dtype="float32")
    got, report, er_report, _ = _eval_staged(
        single_layer_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=tile_atoms,
    )
    _assert_efs_match(got, ref, dtype="float32", label=f"1L B={tile_atoms}")
    assert report["plan"] == "foundation-pipeline-v4-tiled"
    expected_tiles = -(-len(atoms) // min(tile_atoms, len(atoms)))
    assert int(er_report["tile_count"]) == expected_tiles
    assert int(er_report["max_tile_owned"]) <= tile_atoms
    assert np.abs(got["forces"].sum(axis=0)).max() < 1.0e-5


@pytest.mark.parametrize("tile_atoms", [1, 2, 5, 12, 64])
def test_tile_v4_two_layer_matches_untiled_staged(two_layer_model_path, tile_atoms):
    atoms = _periodic_water_box(2, 2, 1)  # 12 atoms
    ref, _, _, _ = _eval_staged(two_layer_model_path, atoms, dtype="float32")
    got, report, er_report, _ = _eval_staged(
        two_layer_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=tile_atoms,
    )
    _assert_efs_match(got, ref, dtype="float32", label=f"2L B={tile_atoms}")
    assert report["plan"] == "foundation-pipeline-v4-tiled"
    expected_tiles = -(-len(atoms) // min(tile_atoms, len(atoms)))
    assert int(er_report["tile_count"]) == expected_tiles
    assert np.abs(got["forces"].sum(axis=0)).max() < 1.0e-5


@pytest.mark.parametrize("tile_atoms", [1, 3])
def test_tile_v4_two_layer_no_zbl_and_sensitive_m0(
    two_layer_no_zbl_model_path, two_layer_sensitive_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 1)
    for model_path, name in (
        (two_layer_no_zbl_model_path, "no-zbl"),
        (two_layer_sensitive_model_path, "sensitive-m0"),
    ):
        ref, _, _, _ = _eval_staged(model_path, atoms, dtype="float32")
        got, _, _, _ = _eval_staged(
            model_path, atoms, dtype="float32", tile_v4=True, tile_atoms=tile_atoms
        )
        _assert_efs_match(got, ref, dtype="float32", label=f"{name} B={tile_atoms}")
        # Verify at the model's own force scale so tiny learned forces are checked tightly.
        scale = max(1.0e-12, float(np.abs(ref["forces"]).max()))
        np.testing.assert_allclose(
            got["forces"], ref["forces"], rtol=1.0e-4, atol=1.0e-4 * scale
        )


@pytest.mark.parametrize("tile_atoms", [1, 2, 5])
def test_tile_v4_skewed_small_periodic_cell_with_self_images(
    single_layer_model_path, two_layer_model_path, tile_atoms
):
    atoms = _skewed_small_periodic_cell()
    for model_path, label in (
        (single_layer_model_path, "1L-skewed"),
        (two_layer_model_path, "2L-skewed"),
    ):
        ref, _, _, _ = _eval_staged(model_path, atoms, dtype="float32")
        got, _, _, _ = _eval_staged(
            model_path, atoms, dtype="float32", tile_v4=True, tile_atoms=tile_atoms
        )
        _assert_efs_match(got, ref, dtype="float32", label=f"{label} B={tile_atoms}")
        assert np.abs(got["forces"].sum(axis=0)).max() < 1.0e-5


def test_tile_v4_single_species_and_subset_species_tiles(two_layer_model_path):
    # Single species across entire cell
    single_sp = _single_species_periodic_cell()
    ref, _, _, _ = _eval_staged(two_layer_model_path, single_sp, dtype="float32")
    got, _, _, _ = _eval_staged(
        two_layer_model_path, single_sp, dtype="float32", tile_v4=True, tile_atoms=2
    )
    _assert_efs_match(got, ref, dtype="float32", label="single-species B=2")

    # Multi-species system where B=1 tiles each own a single species (strict subset)
    multi_sp = _periodic_water_box(2, 1, 1)
    ref2, _, _, _ = _eval_staged(two_layer_model_path, multi_sp, dtype="float32")
    got2, _, _, _ = _eval_staged(
        two_layer_model_path, multi_sp, dtype="float32", tile_v4=True, tile_atoms=1
    )
    _assert_efs_match(got2, ref2, dtype="float32", label="subset-species B=1")


def test_tile_v4_nonperiodic_and_isolated_atoms(
    single_layer_model_path, two_layer_model_path
):
    # Finite-box non-periodic cluster with an isolated atom (0 edges)
    cluster_box = _nonperiodic_cluster(zero_cell=False)
    for model_path, label in (
        (single_layer_model_path, "1L-nonpbc-box"),
        (two_layer_model_path, "2L-nonpbc-box"),
    ):
        ref, _, _, _ = _eval_staged(
            model_path,
            cluster_box,
            dtype="float32",
            properties=("energy", "forces", "stress"),
        )
        got, _, _, _ = _eval_staged(
            model_path,
            cluster_box,
            dtype="float32",
            tile_v4=True,
            tile_atoms=3,
            properties=("energy", "forces", "stress"),
        )
        _assert_efs_match(got, ref, dtype="float32", label=label)
        np.testing.assert_allclose(got["forces"][-1], 0.0, atol=1.0e-12)
        assert np.abs(got["forces"].sum(axis=0)).max() < 1.0e-5

    # Zero-cell non-periodic cluster (energy and forces only)
    cluster_zero = _nonperiodic_cluster(zero_cell=True)
    ref_z, _, _, _ = _eval_staged(
        two_layer_model_path,
        cluster_zero,
        dtype="float32",
        properties=("energy", "forces"),
    )
    got_z, _, _, _ = _eval_staged(
        two_layer_model_path,
        cluster_zero,
        dtype="float32",
        tile_v4=True,
        tile_atoms=3,
        properties=("energy", "forces"),
    )
    _assert_efs_match(
        got_z, ref_z, dtype="float32", check_stress=False, label="2L-zero-cell"
    )
    np.testing.assert_allclose(got_z["forces"][-1], 0.0, atol=1.0e-12)


def test_tile_v4_mixed_pbc_slab(two_layer_model_path):
    slab = _mixed_pbc_slab()
    ref, _, _, _ = _eval_staged(two_layer_model_path, slab, dtype="float32")
    got, _, _, _ = _eval_staged(
        two_layer_model_path, slab, dtype="float32", tile_v4=True, tile_atoms=3
    )
    _assert_efs_match(got, ref, dtype="float32", label="2L-mixed-pbc")


def test_tile_v4_fp64_parity_on_supported_backends(
    single_layer_model_path, two_layer_model_path
):
    if _is_hip():
        with pytest.raises((ValueError, PolicyAdmissionError), match="float32"):
            _eval_staged(
                two_layer_model_path,
                _skewed_small_periodic_cell(),
                dtype="float64",
                tile_v4=True,
                tile_atoms=2,
            )
        return
    atoms = _skewed_small_periodic_cell()
    for model_path, label in (
        (single_layer_model_path, "1L-fp64"),
        (two_layer_model_path, "2L-fp64"),
    ):
        ref, _, _, _ = _eval_staged(model_path, atoms, dtype="float64")
        got, _, _, _ = _eval_staged(
            model_path, atoms, dtype="float64", tile_v4=True, tile_atoms=2
        )
        _assert_efs_match(got, ref, dtype="float64", label=label)


def test_tile_v4_first_interaction_residual_and_whole_module_parity(
    two_layer_model_path, two_layer_residual_model_path
):
    atoms = _periodic_water_box(2, 2, 1)
    # First-interaction residual (v4 pre_linear_up) staged parity
    ref_res, _, _, _ = _eval_staged(
        two_layer_residual_model_path, atoms, dtype="float32"
    )
    got_res, _, _, _ = _eval_staged(
        two_layer_residual_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=3,
    )
    _assert_efs_match(got_res, ref_res, dtype="float32", label="2L-residual B=3")

    # Whole-module parity on 2-layer MACE
    wm_calc = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="whole-module",
    )
    try:
        wm_calc.calculate(atoms, properties=["energy", "forces", "stress"])
        wm_res = {k: copy.deepcopy(v) for k, v in wm_calc.results.items()}
    finally:
        _release(wm_calc)
    got_er, _, _, _ = _eval_staged(
        two_layer_model_path, atoms, dtype="float32", tile_v4=True, tile_atoms=3
    )
    _assert_efs_match(got_er, wm_res, dtype="float32", label="2L-vs-whole-module")


# ---------------------------------------------------------------------------
# Phase 2: MACELES barrier-partitioned rematerialized tile-v4 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_atoms", [1, 3, 7, 32])
def test_tile_v4_maceles_periodic_matches_untiled_staged(
    two_layer_les_model_path, tile_atoms
):
    atoms = _periodic_water_box(2, 2, 1)  # 12 atoms
    ref, _, _, _ = _eval_staged(
        two_layer_les_model_path,
        atoms,
        dtype="float32",
        properties=("energy", "forces", "stress"),
    )
    got, report, er_report, _ = _eval_staged(
        two_layer_les_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=tile_atoms,
        properties=("energy", "forces", "stress"),
    )
    _assert_efs_match(got, ref, dtype="float32", label=f"LES-periodic B={tile_atoms}")
    np.testing.assert_allclose(
        got["les_energy"], ref["les_energy"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        got["mace_les_energy"], ref["mace_les_energy"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        got["latent_charges"], ref["latent_charges"], rtol=2.0e-4, atol=5.0e-4
    )
    assert report["plan"] == "foundation-pipeline-v4-tiled"
    assert int(er_report["tile_count"]) == -(-len(atoms) // min(tile_atoms, len(atoms)))
    assert np.abs(got["forces"].sum(axis=0)).max() < 1.0e-4


def test_tile_v4_maceles_nonperiodic_and_skewed_periodic(two_layer_les_model_path):
    # Non-periodic cluster (including isolated atom)
    cluster = _nonperiodic_cluster(zero_cell=False)
    ref, _, _, _ = _eval_staged(
        two_layer_les_model_path,
        cluster,
        dtype="float32",
        properties=("energy", "forces"),
    )
    got, _, _, _ = _eval_staged(
        two_layer_les_model_path,
        cluster,
        dtype="float32",
        tile_v4=True,
        tile_atoms=3,
        properties=("energy", "forces"),
    )
    _assert_efs_match(got, ref, dtype="float32", check_stress=False, label="LES-nonpbc")
    np.testing.assert_allclose(
        got["les_energy"], ref["les_energy"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        got["latent_charges"], ref["latent_charges"], rtol=2.0e-4, atol=5.0e-4
    )

    # Skewed small periodic cell with self-images
    skewed = _skewed_small_periodic_cell()
    ref_s, _, _, _ = _eval_staged(
        two_layer_les_model_path,
        skewed,
        dtype="float32",
        properties=("energy", "forces", "stress"),
    )
    got_s, _, _, _ = _eval_staged(
        two_layer_les_model_path,
        skewed,
        dtype="float32",
        tile_v4=True,
        tile_atoms=2,
        properties=("energy", "forces", "stress"),
    )
    _assert_efs_match(got_s, ref_s, dtype="float32", label="LES-skewed")
    np.testing.assert_allclose(
        got_s["les_energy"], ref_s["les_energy"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        got_s["latent_charges"], ref_s["latent_charges"], rtol=2.0e-4, atol=5.0e-4
    )


def test_tile_v4_maceles_v4_basis_and_particle_mesh(
    two_layer_les_model_path, two_layer_les_v4_model_path
):
    atoms = _periodic_water_box(2, 2, 1)
    # Format-4 m0_composite affine basis parity
    ref_v4, _, _, _ = _eval_staged(
        two_layer_les_v4_model_path,
        atoms,
        dtype="float32",
        properties=("energy", "forces", "stress"),
    )
    got_v4, _, _, _ = _eval_staged(
        two_layer_les_v4_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=3,
        properties=("energy", "forces", "stress"),
    )
    _assert_efs_match(got_v4, ref_v4, dtype="float32", label="LES-v4 B=3")
    np.testing.assert_allclose(
        got_v4["les_energy"], ref_v4["les_energy"], rtol=2.0e-4, atol=5.0e-4
    )
    np.testing.assert_allclose(
        got_v4["latent_charges"], ref_v4["latent_charges"], rtol=2.0e-4, atol=5.0e-4
    )

    # Particle-mesh periodic LES arm parity (when KokkosFFT provider is built)
    probe = native.MACELESKokkosFloat._les_particle_mesh_stream_probe_for_testing()
    if probe.get("available"):
        ref_calc = Symmetrix(
            str(two_layer_les_model_path),
            dtype="float32",
            execution_pipeline="staged",
        )
        er_calc = Symmetrix(
            str(two_layer_les_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
        )
        try:
            ref_calc.evaluator._configure_les_particle_mesh_for_testing(16, 16, 16, 4)
            er_calc.evaluator._configure_les_particle_mesh_for_testing(16, 16, 16, 4)
            ref_calc.calculate(atoms, properties=["energy", "forces", "stress"])
            er_calc.calculate(atoms, properties=["energy", "forces", "stress"])
            _assert_efs_match(
                er_calc.results, ref_calc.results, dtype="float32", label="LES-pmesh"
            )
            np.testing.assert_allclose(
                er_calc.results["les_energy"],
                ref_calc.results["les_energy"],
                rtol=2.0e-4,
                atol=5.0e-4,
            )
            np.testing.assert_allclose(
                er_calc.results["latent_charges"],
                ref_calc.results["latent_charges"],
                rtol=2.0e-4,
                atol=5.0e-4,
            )
        finally:
            _release(ref_calc)
            _release(er_calc)


# ---------------------------------------------------------------------------
# Memory scaling & tile planner verification
# ---------------------------------------------------------------------------


def test_tile_v4_workspace_stays_bounded_as_system_grows(two_layer_model_path):
    """Neural activation workspace is bounded by tile size B, independent of N."""
    tile_atoms = 4
    # Elongated periodic supercells wider than 2 * r_cut along x so the 1-hop
    # halo saturates and stays O(1) as N scales 1x -> 2x -> 4x (72 -> 144 -> 288).
    small = _periodic_water_box(6, 2, 2)  # 72 atoms, Lx = 19.2 A
    medium = _periodic_water_box(12, 2, 2)  # 144 atoms, Lx = 38.4 A
    large = _periodic_water_box(24, 2, 2)  # 288 atoms, Lx = 76.8 A

    peaks = []
    max_active_nodes = []
    for atoms in (small, medium, large):
        _, _, er_report, _ = _eval_staged(
            two_layer_model_path,
            atoms,
            dtype="float32",
            tile_v4=True,
            tile_atoms=tile_atoms,
            properties=("energy", "forces"),
        )
        peaks.append(int(er_report["workspace_peak_bytes"]))
        max_active_nodes.append(int(er_report["max_tile_active_nodes"]))
        assert int(er_report["max_tile_owned"]) <= tile_atoms

    # Compare against untiled staged logical workspace at N=288: tile-v4 must
    # stay strictly below whole-graph activation scaling.
    _, untiled_report, _, _ = _eval_staged(
        two_layer_model_path, large, dtype="float32", properties=("energy", "forces")
    )
    untiled_bytes = int(untiled_report["logical_workspace_bytes"])

    assert peaks[2] < untiled_bytes, (peaks, untiled_bytes)
    assert max_active_nodes[2] < len(large), (max_active_nodes, len(large))
    # Once box > 2 * r_cut (medium -> large, 2x more atoms), peak workspace
    # must stay essentially flat (within 25%) rather than scaling with N.
    assert peaks[2] <= 1.25 * peaks[1], f"peaks grew with N: {peaks}"


def test_tile_v4_maceles_charge_workspace_bounded_by_tile_size(
    two_layer_les_model_path,
):
    """MACELES tile charge scratch (staged_h2, readout_2_gradient) stays O(B)."""
    tile_atoms = 4
    small = _periodic_water_box(2, 2, 2)  # 24 atoms
    large = _periodic_water_box(3, 3, 3)  # 81 atoms

    _, _, er_small, ws_small = _eval_staged(
        two_layer_les_model_path,
        small,
        dtype="float32",
        tile_v4=True,
        tile_atoms=tile_atoms,
        properties=("energy", "forces"),
    )
    _, _, er_large, ws_large = _eval_staged(
        two_layer_les_model_path,
        large,
        dtype="float32",
        tile_v4=True,
        tile_atoms=tile_atoms,
        properties=("energy", "forces"),
    )
    # Untiled LES allocates staged_h2 and charge_readout_2_gradient at N*C*8B each.
    _, _, _, ws_untiled = _eval_staged(
        two_layer_les_model_path,
        large,
        dtype="float32",
        properties=("energy", "forces"),
    )
    assert ws_large["capacity_bytes"] < ws_untiled["capacity_bytes"]
    # Between 24 and 81 atoms, LES charge workspace only adds O(N) scalar
    # latent_charges/charge_adjoints (16B/atom), NOT O(N*C) neural buffers.
    delta_bytes = ws_large["capacity_bytes"] - ws_small["capacity_bytes"]
    delta_atoms = len(large) - len(small)
    assert delta_bytes <= delta_atoms * 64, (ws_small, ws_large)
    assert int(er_large["max_tile_owned"]) <= tile_atoms


def test_tile_v4_auto_tile_planner_and_memory_budget(two_layer_model_path):
    atoms = _periodic_water_box(3, 3, 2)  # 54 atoms
    ref, _, _, _ = _eval_staged(two_layer_model_path, atoms, dtype="float32")

    # Auto tile size (tile_atoms=0, no explicit budget)
    got_auto, _, er_auto, _ = _eval_staged(
        two_layer_model_path, atoms, dtype="float32", tile_v4=True, tile_atoms=0
    )
    _assert_efs_match(got_auto, ref, dtype="float32", label="auto-planner")
    assert int(er_auto["tile_atoms"]) >= 1

    # Tight budget selects a smaller B and still matches untiled parity
    tight_budget = int(er_auto["workspace_peak_bytes"])
    got_budget, _, er_budget, _ = _eval_staged(
        two_layer_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=0,
        memory_budget_bytes=max(tight_budget, 256 * 1024 * 1024),
    )
    _assert_efs_match(got_budget, ref, dtype="float32", label="budget-planner")
    assert int(er_budget["tile_atoms"]) >= 1

    # Impossibly tiny budget (< 1-atom tile minimum) refuses by name
    with pytest.raises(ValueError, match="memory_budget_bytes"):
        _eval_staged(
            two_layer_model_path,
            atoms,
            dtype="float32",
            tile_v4=True,
            tile_atoms=0,
            memory_budget_bytes=128,
        )


def test_tile_v4_then_untiled_on_same_evaluator_keeps_parity(two_layer_model_path):
    """Switching between tile-v4 and untiled cursor on one evaluator stays clean."""
    atoms = _periodic_water_box(2, 2, 1)
    ref, _, _, _ = _eval_staged(two_layer_model_path, atoms, dtype="float32")
    calc = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 3},
    )
    try:
        calc.calculate(atoms, properties=["energy", "forces", "stress"])
        first = {k: copy.deepcopy(v) for k, v in calc.results.items()}
        _assert_efs_match(first, ref, dtype="float32", label="tile_v4-first")

        # Run a second geometry on the same calculator (tile count changes)
        smaller = _skewed_small_periodic_cell()
        ref_small, _, _, _ = _eval_staged(
            two_layer_model_path, smaller, dtype="float32"
        )
        calc.calculate(smaller, properties=["energy", "forces", "stress"])
        second = {k: copy.deepcopy(v) for k, v in calc.results.items()}
        _assert_efs_match(second, ref_small, dtype="float32", label="tile_v4-second")
    finally:
        _release(calc)


# ---------------------------------------------------------------------------
# Fail-closed refusals
# ---------------------------------------------------------------------------


def test_tile_v4_fail_closed_refusals(
    two_layer_model_path, two_layer_les_model_path, two_layer_field_model_path
):
    # MACEField refuses FP64 on tile_mode='tile-v4'
    with pytest.raises((ValueError, PolicyAdmissionError)):
        Symmetrix(
            str(two_layer_field_model_path),
            dtype="float64",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
        )

    # Invalid streaming_mode value
    with pytest.raises(ValueError, match="tile_mode"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"tile_mode": "unknown"},
        )

    # tile_atoms / memory_budget_bytes without tile_mode='tile-v4'
    with pytest.raises(ValueError, match="tile_mode='tile-v4'"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"tile_atoms": 8},
        )
    with pytest.raises(ValueError, match="tile_mode='tile-v4'"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"memory_budget_bytes": 1024 * 1024},
        )

    # Negative tile_atoms or boolean
    with pytest.raises(ValueError, match="tile_atoms"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": -1},
        )
    with pytest.raises(ValueError, match="tile_atoms"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": True},
        )

    # Whole-module pipeline refuses tile_mode='tile-v4'
    with pytest.raises(ValueError, match="execution_pipeline='staged'"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="whole-module",
            execution_staged={"tile_mode": "tile-v4"},
        )

    # Conflict with use_tiled_execution=True (foundation-pipeline-v3-tiled)
    with pytest.raises(ValueError, match="conflicts with tile_mode"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_profile="capacity",
            use_tiled_execution=True,
            execution_staged={"tile_mode": "tile-v4"},
        )
    with pytest.raises(ValueError, match="conflicts with tile_mode"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_profile="capacity",
            use_tiled_execution=True,
            execution_staged={"tile_mode": "untiled"},
        )
    # tile_mode='tile-v3' maps to foundation-pipeline-v3-tiled and composes with use_tiled_execution=True
    calc_v3 = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_profile="capacity",
        execution_staged={"tile_mode": "tile-v3"},
    )
    try:
        assert calc_v3.execution_tile_mode == "tile-v3"
        assert calc_v3.use_tiled_execution is True
    finally:
        _release(calc_v3)
    calc_v3_both = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_profile="capacity",
        use_tiled_execution=True,
        execution_staged={"tile_mode": "tile-v3"},
    )
    try:
        assert calc_v3_both.execution_tile_mode == "tile-v3"
        assert calc_v3_both.use_tiled_execution is True
    finally:
        _release(calc_v3_both)

    # Legacy execution_mh1_tile_mode alias remains MH1-only (refused on MH0)
    with pytest.raises(ValueError, match="execution_mh1_tile_mode"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_mh1_tile_mode="tiled",
        )

    # Conflict with execution_deterministic=True
    with pytest.raises(ValueError, match="execution_deterministic"):
        Symmetrix(
            str(two_layer_model_path),
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "deterministic": True},
        )

    # Conflict with reuse-adjoints-v1 on MACELES (standard MACE admits reuse-adjoints-v1)
    with pytest.raises(PolicyAdmissionError, match="full-retention-v1"):
        Symmetrix(
            str(two_layer_les_model_path),
            execution_pipeline="staged",
            execution_staged={
                "tile_mode": "tile-v4",
                "state_policy": "reuse-adjoints-v1",
            },
        )

    # Staged MACELES FP64 refused before compile
    with pytest.raises((ValueError, PolicyAdmissionError), match="float32"):
        Symmetrix(
            str(two_layer_les_model_path),
            dtype="float64",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4"},
        )

    # evaluate_batch refused when tile_mode='tile-v4'
    calc = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    try:
        atoms = _periodic_water_box(1, 1, 1)
        with pytest.raises(ValueError, match="tile-v4"):
            calc.evaluate_batch([atoms, atoms])
    finally:
        _release(calc)

    # Native entry mismatch: calling MACE tile-v4 on a MACELES evaluator refuses
    les_calc = Symmetrix(
        str(two_layer_les_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    try:
        atoms = _periodic_water_box(1, 1, 1)
        with pytest.raises(ValueError, match="compute_tile_v4_les_evaluation"):
            native.compute_tile_v4_foundation_pipeline_evaluation(
                les_calc.evaluator,
                np.ascontiguousarray(atoms.positions, dtype=np.float64).reshape(-1),
                np.zeros(len(atoms), dtype=np.int32),
                np.ascontiguousarray(atoms.cell.array, dtype=np.float64).reshape(-1),
                np.asarray(atoms.pbc, dtype=np.int32),
                4,
                float(atoms.get_volume()),
                0,
            )
    finally:
        _release(les_calc)


def test_tile_v4_intra_tile_adjoint_reuse_parity_and_memory_savings(
    single_layer_model_path, two_layer_model_path, two_layer_residual_model_path
):
    """Intra-tile reuse-adjoints-v1 matches full-retention-v1 and cuts tile VRAM."""

    atoms = _periodic_water_box(2, 2, 2)
    for label, model_path in [
        ("1L", single_layer_model_path),
        ("2L", two_layer_model_path),
        ("2L-residual", two_layer_residual_model_path),
    ]:
        calc_reuse = Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={
                "tile_mode": "tile-v4",
                "tile_atoms": 6,
                "state_policy": "reuse-adjoints-v1",
            },
        )
        calc_full = Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={
                "tile_mode": "tile-v4",
                "tile_atoms": 6,
                "state_policy": "full-retention-v1",
            },
        )
        try:
            calc_reuse.calculate(atoms, ["energy", "forces", "stress"], [])
            calc_full.calculate(atoms, ["energy", "forces", "stress"], [])
            _assert_efs_match(
                calc_reuse.results,
                calc_full.results,
                dtype="float32",
                label=f"{label} reuse-vs-full",
            )
            rep_reuse = calc_reuse.evaluator.tile_v4_report
            rep_full = calc_full.evaluator.tile_v4_report
            assert rep_reuse["state_policy"] == "reuse-adjoints-v1"
            assert rep_full["state_policy"] == "full-retention-v1"
            peak_reuse = int(rep_reuse["workspace_peak_bytes"])
            peak_full = int(rep_full["workspace_peak_bytes"])
            assert peak_reuse < 0.75 * peak_full, (
                f"{label}: expected reuse-adjoints-v1 workspace ({peak_reuse}) "
                f"to be substantially smaller than full-retention-v1 ({peak_full})"
            )
        finally:
            _release(calc_reuse)
            _release(calc_full)


def test_tile_v4_verlet_skin_cache_hits_and_invalidation(two_layer_model_path):
    """Single-tile Verlet-skin topology cache stays exact across MD moves and invalidations."""

    base_atoms = _periodic_water_box(2, 2, 2)
    rng = np.random.default_rng(54)

    calc_er = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 64},
    )
    calc_ref = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
    )
    try:
        # 1. Initial call: cache miss (populates single-tile Verlet skin cache).
        a0 = base_atoms.copy()
        calc_er.calculate(a0, ["energy", "forces", "stress"], [])
        calc_ref.calculate(a0, ["energy", "forces", "stress"], [])
        _assert_efs_match(
            calc_er.results, calc_ref.results, dtype="float32", label="step0"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 1
        assert int(rep["topology_cache_hits"]) == 0

        # 2. Small MD displacement (< skin/2 = 0.2 A): cache HIT and exact parity.
        a1 = base_atoms.copy()
        a1.positions += rng.uniform(-0.08, 0.08, size=a1.positions.shape)
        calc_er.calculate(a1, ["energy", "forces", "stress"], [])
        calc_ref.calculate(a1, ["energy", "forces", "stress"], [])
        _assert_efs_match(
            calc_er.results, calc_ref.results, dtype="float32", label="small-disp"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_hits"]) == 1
        assert int(rep["topology_cache_misses"]) == 1

        # 3. Large displacement (>= skin/2): cache MISS and exact parity.
        a2 = base_atoms.copy()
        a2.positions[0] += np.array([0.45, -0.30, 0.25])
        calc_er.calculate(a2, ["energy", "forces", "stress"], [])
        calc_ref.calculate(a2, ["energy", "forces", "stress"], [])
        _assert_efs_match(
            calc_er.results, calc_ref.results, dtype="float32", label="large-disp"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 2

        # 4. Periodic wrap of one atom by a full lattice vector: cache MISS and
        #    exact periodic translation invariance (matches a2 and fresh reference).
        a3 = a2.copy()
        a3.positions[1] += a3.cell[0]
        calc_er.calculate(a3, ["energy", "forces", "stress"], [])
        _assert_efs_match(
            calc_er.results, calc_ref.results, dtype="float32", label="pbc-wrap"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 3

        # 5. Cell strain change: cache MISS and exact parity.
        a4 = a2.copy()
        a4.set_cell(a4.cell * 1.03, scale_atoms=False)
        calc_er.calculate(a4, ["energy", "forces", "stress"], [])
        ref_a4, _, _, _ = _eval_staged(
            two_layer_model_path, a4, dtype="float32", tile_v4=False
        )
        _assert_efs_match(calc_er.results, ref_a4, dtype="float32", label="cell-change")
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 4

        # 6. Species swap: cache MISS and exact parity.
        a5 = a4.copy()
        nums = a5.numbers.copy()
        nums[0], nums[1] = nums[1], nums[0]
        a5.set_atomic_numbers(nums)
        calc_er.calculate(a5, ["energy", "forces", "stress"], [])
        ref_a5, _, _, _ = _eval_staged(
            two_layer_model_path, a5, dtype="float32", tile_v4=False
        )
        _assert_efs_match(
            calc_er.results, ref_a5, dtype="float32", label="species-swap"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 5

        # 7. PBC toggle: cache MISS and exact parity.
        a6 = a5.copy()
        a6.set_pbc([True, True, False])
        calc_er.calculate(a6, ["energy", "forces", "stress"], [])
        ref_a6, _, _, _ = _eval_staged(
            two_layer_model_path, a6, dtype="float32", tile_v4=False
        )
        _assert_efs_match(calc_er.results, ref_a6, dtype="float32", label="pbc-change")
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 6

        # 8. Atom count change: cache MISS and exact parity.
        a7 = base_atoms[:15].copy()
        calc_er.calculate(a7, ["energy", "forces", "stress"], [])
        ref_a7, _, _, _ = _eval_staged(
            two_layer_model_path, a7, dtype="float32", tile_v4=False
        )
        _assert_efs_match(
            calc_er.results, ref_a7, dtype="float32", label="count-change"
        )
        rep = calc_er.evaluator.tile_v4_report
        assert int(rep["topology_cache_misses"]) == 7
    finally:
        _release(calc_er)
        _release(calc_ref)


def test_tile_v4_steady_state_multitile_reuse_and_les_cache(
    two_layer_model_path, two_layer_les_model_path
):
    """Multi-step steady-state tile-v4 (multi-tile MACE and MACELES) retains parity."""

    base_atoms = _periodic_water_box(2, 2, 2)
    rng = np.random.default_rng(62)

    for label, model_path, tile_atoms in [
        ("2L-MACE-multitile", two_layer_model_path, 5),
        ("2L-MACELES-single", two_layer_les_model_path, 64),
        ("2L-MACELES-multitile", two_layer_les_model_path, 5),
    ]:
        calc_er = Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        )
        calc_ref = Symmetrix(
            str(model_path),
            dtype="float32",
            execution_pipeline="staged",
        )
        try:
            for step in range(4):
                frame = base_atoms.copy()
                if step > 0:
                    frame.positions += rng.uniform(
                        -0.06 * step, 0.06 * step, size=frame.positions.shape
                    )
                calc_er.calculate(frame, ["energy", "forces", "stress"], [])
                calc_ref.calculate(frame, ["energy", "forces", "stress"], [])
                _assert_efs_match(
                    calc_er.results,
                    calc_ref.results,
                    dtype="float32",
                    label=f"{label} step={step}",
                )
        finally:
            _release(calc_er)
            _release(calc_ref)


def test_tile_v4_singular_mixed_pbc_without_stress(two_layer_model_path):
    """Rank-2 slab and rank-1 nanowire with zero non-periodic cell vectors work without stress."""

    slab = _mixed_pbc_slab()
    # Replace z cell vector with zero (singular rank-2 cell)
    slab_cell = slab.cell.array.copy()
    slab_cell[2] = [0.0, 0.0, 0.0]
    slab.set_cell(slab_cell, scale_atoms=False)

    wire = Atoms(
        symbols=["O", "H", "H", "O", "H", "H"],
        positions=[
            [0.2, 0.0, 0.0],
            [1.16, 0.0, 0.0],
            [-0.04, 0.93, 0.0],
            [3.2, 0.3, 0.2],
            [4.16, 0.3, 0.2],
            [2.96, 1.23, 0.2],
        ],
        cell=[[6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, False, False],
    )

    for label, atoms in [("rank2-slab", slab), ("rank1-wire", wire)]:
        got, _, _, _ = _eval_staged(
            two_layer_model_path,
            atoms,
            dtype="float32",
            tile_v4=True,
            tile_atoms=3,
            properties=("energy", "forces"),
        )
        ref, _, _, _ = _eval_staged(
            two_layer_model_path,
            atoms,
            dtype="float32",
            tile_v4=False,
            properties=("energy", "forces"),
        )
        _assert_efs_match(got, ref, dtype="float32", check_stress=False, label=label)


def test_tile_v4_direct_native_calls_and_plan_before_first_eval(two_layer_model_path):
    """Direct native tile-v4 works without _set_tile_v4_options and report plan is set at init."""

    from ase.stress import full_3x3_to_voigt_6_stress

    calc_er = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    try:
        # P2-2: plan is already foundation-pipeline-v4-tiled before first calculate()
        assert (
            calc_er.evaluator.foundation_pipeline_report["plan"]
            == "foundation-pipeline-v4-tiled"
        )
    finally:
        _release(calc_er)

    # P1-2: direct native call on an untiled staged evaluator (tile_v4_plan_active=False)
    calc_untiled = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
    )
    try:
        atoms = _periodic_water_box(2, 2, 2)
        calc_untiled.calculate(atoms, ["energy", "forces", "stress"], [])
        ref = {k: copy.deepcopy(v) for k, v in calc_untiled.results.items()}
        species_map = {
            int(z): i for i, z in enumerate(calc_untiled.evaluator.atomic_numbers)
        }
        node_types = np.asarray(
            [species_map[int(z)] for z in atoms.numbers], dtype=np.int32
        )
        pos = np.ascontiguousarray(atoms.positions, dtype=np.float64).reshape(-1)
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64).reshape(-1)
        pbc = np.ascontiguousarray(atoms.pbc, dtype=np.int32)
        vol = float(atoms.get_volume())
        for call_idx in range(2):
            out = native.compute_tile_v4_foundation_pipeline_evaluation(
                calc_untiled.evaluator, pos, node_types, cell, pbc, 4, vol, 0
            )
            assert calc_untiled.evaluator.tile_v4_report["state_policy"] == (
                "reuse-adjoints-v1"
            )
            got = {
                "energy": float(np.sum(out["node_energies"])),
                "energies": np.asarray(out["node_energies"], dtype=np.float64),
                "forces": np.asarray(out["atom_forces"], dtype=np.float64).reshape(
                    (-1, 3)
                ),
                "stress": full_3x3_to_voigt_6_stress(
                    np.asarray(out["stress"], dtype=np.float64).reshape((3, 3))
                ),
            }
            # P2-3: native stress tensor is symmetric
            s33 = np.asarray(out["stress"], dtype=np.float64).reshape((3, 3))
            np.testing.assert_allclose(s33, s33.T, atol=1e-12)
            _assert_efs_match(
                got, ref, dtype="float32", label=f"direct-native-{call_idx}"
            )
        # Switch back to untiled on the same evaluator and verify parity
        calc_untiled.calculate(atoms, ["energy", "forces", "stress"], [])
        _assert_efs_match(
            calc_untiled.results, ref, dtype="float32", label="back-to-untiled"
        )
    finally:
        _release(calc_untiled)


def test_tile_v4_maceles_readout_exports_and_workspace_diagnostics(
    two_layer_les_model_path,
):
    """Multi-tile and single-tile MACELES expose global-ordered readouts and consistent workspace stats."""

    atoms = _periodic_water_box(2, 2, 2)
    ref_calc = Symmetrix(
        str(two_layer_les_model_path),
        dtype="float32",
        execution_pipeline="staged",
    )
    try:
        ref_calc.calculate(atoms, ["energy", "forces", "stress"], [])
        ref_q1 = np.asarray(ref_calc.evaluator.les_charge_readout_1, dtype=np.float64)
        ref_q2 = np.asarray(ref_calc.evaluator.les_charge_readout_2, dtype=np.float64)
        ref_q = np.asarray(ref_calc.evaluator.latent_charges, dtype=np.float64)
        ref_e_lr = float(ref_calc.evaluator.les_energy)
    finally:
        _release(ref_calc)

    for tile_atoms in (4, 64):
        calc = Symmetrix(
            str(two_layer_les_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": tile_atoms},
        )
        try:
            calc.calculate(atoms, ["energy", "forces", "stress"], [])
            # Second call checks single-tile Verlet cache hit on MACELES
            a_next = atoms.copy()
            a_next.positions += 0.01
            calc.calculate(a_next, ["energy", "forces", "stress"], [])
            if tile_atoms >= len(atoms):
                assert int(calc.evaluator.tile_v4_report["topology_cache_hits"]) >= 1
            # Re-evaluate original geometry for exact readout comparison
            calc.calculate(atoms, ["energy", "forces", "stress"], [])
            got_q1 = np.asarray(calc.evaluator.les_charge_readout_1, dtype=np.float64)
            got_q2 = np.asarray(calc.evaluator.les_charge_readout_2, dtype=np.float64)
            got_q = np.asarray(calc.evaluator.latent_charges, dtype=np.float64)
            np.testing.assert_allclose(got_q1, ref_q1, rtol=1e-4, atol=5e-4)
            np.testing.assert_allclose(got_q2, ref_q2, rtol=1e-4, atol=5e-4)
            np.testing.assert_allclose(got_q, ref_q, rtol=1e-4, atol=5e-4)
            np.testing.assert_allclose(
                float(calc.evaluator.les_energy), ref_e_lr, rtol=1e-4, atol=5e-4
            )
            ws = dict(calc.evaluator.les_charge_workspace_diagnostics)
            assert int(ws["active_bytes"]) <= int(ws["capacity_bytes"])
        finally:
            _release(calc)


def test_tile_v4_tight_budget_forces_multitile_and_empty_atoms(
    single_layer_model_path, two_layer_model_path
):
    """A tight memory budget forces multi-tile splitting; empty structures and 1L/nonperiodic caches work."""

    atoms = _periodic_water_box(3, 3, 3)  # 81 atoms
    _, _, rep_full, _ = _eval_staged(
        single_layer_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=81,
    )
    # Ask for ~35% of the full-system 1L workspace -> must split into multiple tiles
    tight_budget = int(int(rep_full["workspace_peak_bytes"]) * 0.45)
    got, _, rep_split, _ = _eval_staged(
        single_layer_model_path,
        atoms,
        dtype="float32",
        tile_v4=True,
        tile_atoms=0,
        memory_budget_bytes=tight_budget,
    )
    ref, _, _, _ = _eval_staged(
        single_layer_model_path, atoms, dtype="float32", tile_v4=False
    )
    _assert_efs_match(got, ref, dtype="float32", label="tight-budget-split")
    assert int(rep_split["tile_atoms"]) < len(atoms)
    assert int(rep_split["tile_count"]) > 1

    # Non-periodic 1-layer Verlet-skin cache hit
    mol = _periodic_water_box(2, 2, 1)
    mol.set_pbc(False)
    calc_1l = Symmetrix(
        str(single_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 64},
    )
    try:
        calc_1l.calculate(mol, ["energy", "forces"], [])
        mol2 = mol.copy()
        mol2.positions[0] += np.array([0.05, -0.04, 0.03])
        calc_1l.calculate(mol2, ["energy", "forces"], [])
        assert int(calc_1l.evaluator.tile_v4_report["topology_cache_hits"]) == 1
        ref_m2, _, _, _ = _eval_staged(
            single_layer_model_path,
            mol2,
            dtype="float32",
            tile_v4=False,
            properties=("energy", "forces"),
        )
        _assert_efs_match(
            calc_1l.results,
            ref_m2,
            dtype="float32",
            check_stress=False,
            label="1L-nonpbc-hit",
        )
    finally:
        _release(calc_1l)

    # Empty structure returns zero energy and empty arrays cleanly
    calc_empty = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 4},
    )
    try:
        empty = Atoms()
        calc_empty.calculate(empty, ["energy", "forces"], [])
        assert calc_empty.results["energy"] == 0.0
        assert calc_empty.results["forces"].shape == (0, 3)
    finally:
        _release(calc_empty)


def test_tile_v4_host_worker_count_respects_cpu_affinity():
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        pytest.skip("CPU affinity syscalls are unavailable on this platform")
    original = sorted(os.sched_getaffinity(0))
    if not original:
        pytest.skip("process CPU affinity mask is empty")

    def _probe(cpus: list[int], extra_env: dict[str, str] | None = None) -> int:
        env = dict(os.environ)
        env.pop("OMP_NUM_THREADS", None)
        env.pop("KOKKOS_NUM_THREADS", None)
        if extra_env:
            env.update(extra_env)
        # Set affinity after loading the native extension (and any BLAS library
        # constructors such as Debian/Ubuntu libopenblas-pthread that pin the
        # main thread during dlopen) and before the lazy host pool initializes.
        code = (
            "import os\n"
            "from symmetrix import symmetrix as native\n"
            f"os.sched_setaffinity(0, set({cpus!r}))\n"
            "print(native._spatial_tile_host_worker_count())\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(res.stdout.strip().splitlines()[-1])

    assert _probe([original[0]]) == 1
    if len(original) >= 2:
        assert _probe(original[:2]) == 2
        assert _probe(original[:2], {"OMP_NUM_THREADS": "1"}) == 1


def test_tile_v4_device_spatial_search_and_multi_tile_verlet_cache(
    two_layer_model_path, monkeypatch
):
    """Verify Kokkos device spatial search vs. host oracle and multi-tile
    Verlet-skin cache (hits, cutoff crossings, and rebuilds) on GPU, plus
    fail-closed refusal of explicit device search on host CPU builds."""
    space = _init_kokkos()
    is_gpu = space in ("Cuda", "HIP", "Hip")

    # Build a 24-atom periodic box so tile_atoms=8 yields 3 balanced tiles.
    rng = np.random.default_rng(101)
    positions = []
    symbols = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                ox, oy, oz = (ix + 0.3) * 4.5, (iy + 0.3) * 4.5, (iz + 0.3) * 4.5
                s = rng.uniform(-0.1, 0.1, size=3)
                symbols.extend(["O", "H", "H"])
                positions.extend(
                    [
                        [ox + s[0], oy + s[1], oz + s[2]],
                        [ox + s[0] + 0.96, oy + s[1] + 0.10, oz + s[2]],
                        [ox + s[0] - 0.24, oy + s[1] + 0.93, oz + s[2] + 0.08],
                    ]
                )
    atoms = Atoms(symbols=symbols, positions=positions, cell=[9.0, 9.0, 9.0], pbc=True)

    if not is_gpu:
        monkeypatch.setenv("SYMMETRIX_TILE_V4_SPATIAL_SEARCH", "device")
        calc_err = Symmetrix(
            str(two_layer_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        )
        try:
            with pytest.raises(ValueError, match="CUDA or HIP"):
                calc_err.calculate(atoms, ["energy", "forces", "stress"], [])
        finally:
            _release(calc_err)
        monkeypatch.setenv("SYMMETRIX_TILE_V4_SPATIAL_SEARCH", "auto")
        calc_host = Symmetrix(
            str(two_layer_model_path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
        )
        try:
            calc_host.calculate(atoms, ["energy", "forces", "stress"], [])
            assert (
                calc_host.evaluator.tile_v4_report["spatial_search_backend"] == "host"
            )
        finally:
            _release(calc_host)
        return

    # GPU: compare explicit host search vs. default device search (no skin).
    monkeypatch.setenv("SYMMETRIX_TILE_V4_SPATIAL_SEARCH", "host")
    calc_host = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
    )
    try:
        calc_host.calculate(atoms, ["energy", "forces", "stress"], [])
        host_results = {k: copy.deepcopy(v) for k, v in calc_host.results.items()}
        assert calc_host.evaluator.tile_v4_report["spatial_search_backend"] == "host"
    finally:
        _release(calc_host)

    monkeypatch.setenv("SYMMETRIX_TILE_V4_SPATIAL_SEARCH", "auto")
    calc_dev = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
    )
    try:
        calc_dev.calculate(atoms, ["energy", "forces", "stress"], [])
        assert calc_dev.evaluator.tile_v4_report["spatial_search_backend"] == "device"
        _assert_efs_match(
            calc_dev.results,
            host_results,
            dtype="float32",
            check_stress=True,
            label="device-vs-host-spatial-search",
        )
    finally:
        _release(calc_dev)

    # GPU multi-tile Verlet-skin cache (neighbor_skin=0.5, B=8 < N=24):
    # step 0 rebuild -> step 1 hit -> step 2 hit -> step 3 large move rebuild.
    calc_verlet = Symmetrix(
        str(two_layer_model_path),
        dtype="float32",
        neighbor_skin=0.5,
        execution_pipeline="staged",
        execution_staged={"tile_mode": "tile-v4", "tile_atoms": 8},
    )
    try:
        calc_verlet.calculate(atoms, ["energy", "forces", "stress"], [])
        rep0 = calc_verlet.evaluator.tile_v4_report
        assert rep0["spatial_search_backend"] == "device"
        assert int(rep0["tile_count"]) == 3
        assert int(rep0["topology_cache_misses"]) == 1
        assert int(rep0["topology_cache_hits"]) == 0
        _assert_efs_match(
            calc_verlet.results,
            host_results,
            dtype="float32",
            check_stress=True,
            label="multi-tile-verlet-step0",
        )

        # Step 1: small perturbation (< skin/2 = 0.25 A) -> cache hit!
        atoms1 = atoms.copy()
        atoms1.positions += rng.uniform(-0.08, 0.08, size=atoms1.positions.shape)
        calc_verlet.calculate(atoms1, ["energy", "forces", "stress"], [])
        rep1 = calc_verlet.evaluator.tile_v4_report
        assert int(rep1["topology_cache_hits"]) == 1
        assert int(rep1["topology_cache_misses"]) == 1
        ref1, _, _, _ = _eval_staged(
            two_layer_model_path,
            atoms1,
            dtype="float32",
            tile_v4=False,
            properties=("energy", "forces", "stress"),
        )
        _assert_efs_match(
            calc_verlet.results,
            ref1,
            dtype="float32",
            check_stress=True,
            label="multi-tile-verlet-step1-hit",
        )

        # Step 2: larger displacement (> skin/2 = 0.25 A) -> automatic rebuild!
        atoms2 = atoms.copy()
        atoms2.positions[0] += np.array([0.35, 0.0, 0.0])
        calc_verlet.calculate(atoms2, ["energy", "forces", "stress"], [])
        rep2 = calc_verlet.evaluator.tile_v4_report
        assert int(rep2["topology_cache_hits"]) == 1
        assert int(rep2["topology_cache_misses"]) == 2
        ref2, _, _, _ = _eval_staged(
            two_layer_model_path,
            atoms2,
            dtype="float32",
            tile_v4=False,
            properties=("energy", "forces", "stress"),
        )
        _assert_efs_match(
            calc_verlet.results,
            ref2,
            dtype="float32",
            check_stress=True,
            label="multi-tile-verlet-step2-rebuild",
        )
    finally:
        _release(calc_verlet)
