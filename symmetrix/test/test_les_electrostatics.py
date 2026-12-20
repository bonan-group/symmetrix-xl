"""Tests for public MACELES electrostatics policy, auto PME switchover, and O(1) mesh adequacy."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from foundation_stage_test_utils import _pipeline_capture_model
from symmetrix import Symmetrix
from symmetrix import symmetrix as native
from test_staged_les_d3 import _mace_les_model


def _init_kokkos() -> str:
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native._kokkos_default_execution_space()


def _is_hip() -> bool:
    return _init_kokkos() in ("HIP", "Hip")


def _fft_available() -> bool:
    _init_kokkos()
    return bool(native._particle_mesh_capability()["available"])


def _write_model(tmp_path_factory, name: str, data: dict) -> Path:
    path = tmp_path_factory.mktemp(f"les-elec-{name}") / f"{name}.json"
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return path


def _release(calc: Symmetrix) -> None:
    calc.close()
    calc.evaluator = None
    del calc
    gc.collect()


@pytest.fixture(scope="module")
def les_model_path(tmp_path_factory) -> Path:
    return _write_model(tmp_path_factory, "les-default", _mace_les_model())


@pytest.fixture(scope="module")
def les_small_dl_model_path(tmp_path_factory) -> Path:
    model = _mace_les_model()
    model["les"]["ewald"]["dl"] = 0.5
    return _write_model(tmp_path_factory, "les-small-dl", model)


@pytest.fixture(scope="module")
def mh0_model_path(tmp_path_factory) -> Path:
    return _write_model(tmp_path_factory, "mh0-non-les", _pipeline_capture_model())


def _periodic_cubic(repeats: int = 1) -> Atoms:
    base = Atoms(
        numbers=[8, 1, 1, 8, 1, 1, 8, 1, 1],
        positions=[
            [0.3, 0.4, 0.5],
            [1.3, 0.5, 0.7],
            [0.4, 1.4, 0.9],
            [3.2, 0.6, 1.3],
            [4.2, 0.9, 1.5],
            [3.4, 1.7, 1.8],
            [1.4, 3.5, 2.8],
            [2.4, 3.8, 3.1],
            [1.6, 4.5, 3.4],
        ],
        cell=np.diag([6.0, 6.0, 6.0]),
        pbc=True,
    )
    if repeats > 1:
        atoms = base.repeat((repeats, repeats, repeats))
        rng = np.random.default_rng(20261220 + repeats)
        atoms.positions += rng.uniform(-0.05, 0.05, size=atoms.positions.shape)
        return atoms
    return base


def _periodic_skewed() -> Atoms:
    return Atoms(
        numbers=[8, 1, 1, 8, 1, 1, 8, 1, 1],
        positions=[
            [0.3, 0.4, 0.5],
            [1.4, 0.6, 0.8],
            [0.5, 1.5, 1.0],
            [3.1, 0.7, 1.4],
            [4.1, 1.0, 1.7],
            [3.3, 1.8, 2.0],
            [1.5, 3.4, 2.9],
            [2.5, 3.9, 3.3],
            [1.7, 4.6, 3.7],
        ],
        cell=[[6.2, 0.7, 0.25], [0.35, 6.1, -0.55], [-0.30, 0.45, 5.9]],
        pbc=True,
    )


def _nonperiodic_cluster() -> Atoms:
    return Atoms(
        numbers=[8, 1, 1, 8, 1, 1],
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [3.1, 0.4, 0.2],
            [4.0, 0.6, 0.5],
            [2.9, 1.3, 0.4],
        ],
        pbc=False,
    )


def test_les_electrostatics_options_refused_on_non_les_model(mh0_model_path):
    with pytest.raises(ValueError, match="LES-only MACELES option"):
        Symmetrix(str(mh0_model_path), dtype="float32", les_electrostatics="pme")
    with pytest.raises(ValueError, match="LES-only MACELES option"):
        Symmetrix(str(mh0_model_path), dtype="float32", les_pme_mesh=(16, 16, 16))
    with pytest.raises(ValueError, match="LES-only MACELES option"):
        Symmetrix(str(mh0_model_path), dtype="float32", les_pme_order=4)

    calc = Symmetrix(str(mh0_model_path), dtype="float32")
    try:
        with pytest.raises(ValueError, match="LES-only MACELES option"):
            calc.les_electrostatics = "explicit_sum"
        with pytest.raises(ValueError, match="LES-only MACELES option"):
            calc.les_pme_mesh = (16, 16, 16)
        with pytest.raises(ValueError, match="LES-only MACELES option"):
            calc.les_pme_order = 4
    finally:
        _release(calc)


def test_les_electrostatics_invalid_values_and_pbc_fail_closed(les_model_path):
    for bad_mode in ("invalid", [], 123, None):
        with pytest.raises(ValueError, match="les_electrostatics"):
            Symmetrix(str(les_model_path), dtype="float32", les_electrostatics=bad_mode)
    for bad_mesh in ((0, 16, 16), (16, 16), "16x16x16", (True, 16, 16)):
        with pytest.raises(ValueError, match="les_pme_mesh"):
            Symmetrix(str(les_model_path), dtype="float32", les_pme_mesh=bad_mesh)
    for bad_order in (0, 1, 7, True):
        with pytest.raises(ValueError, match="les_pme_order"):
            Symmetrix(str(les_model_path), dtype="float32", les_pme_order=bad_order)

    calc = Symmetrix(str(les_model_path), dtype="float32", les_electrostatics="pme")
    try:
        with pytest.raises(ValueError, match="requires fully periodic"):
            calc.calculate(_nonperiodic_cluster(), properties=["energy", "forces"])
        slab = _periodic_cubic(1)
        slab.set_pbc([True, True, False])
        with pytest.raises(ValueError, match="requires fully periodic"):
            calc.calculate(slab, properties=["energy", "forces"])
    finally:
        _release(calc)


def test_les_electrostatics_unavailable_fft_behavior(
    les_small_dl_model_path, monkeypatch
):
    atoms = _periodic_cubic(3)  # 243 atoms, dl=0.5 -> ~23.74M atom-mode pairs > 2M
    monkeypatch.setattr(
        native,
        "_particle_mesh_capability",
        lambda: {"available": False, "provider": "none", "reason": "test disabled"},
    )
    calc_pme = Symmetrix(
        str(les_small_dl_model_path), dtype="float32", les_electrostatics="pme"
    )
    try:
        with pytest.raises(RuntimeError, match="lacks a particle-mesh FFT provider"):
            calc_pme.calculate(atoms, properties=["energy", "forces"])
    finally:
        _release(calc_pme)

    calc_auto = Symmetrix(
        str(les_small_dl_model_path), dtype="float32", les_electrostatics="auto"
    )
    try:
        calc_auto.calculate(atoms, properties=["energy", "forces"])
        diag = calc_auto.les_diagnostics
        assert diag["requested_solver"] == "auto"
        assert diag["resolved_solver"] == "explicit_sum"
        assert diag["solver_reason"] == "auto_pme_unavailable"
        assert diag["pme_mesh"] is None
    finally:
        _release(calc_auto)


def test_les_electrostatics_nonperiodic_auto_and_explicit(les_model_path):
    atoms = _nonperiodic_cluster()
    for mode in ("auto", "explicit_sum"):
        calc = Symmetrix(str(les_model_path), dtype="float32", les_electrostatics=mode)
        try:
            calc.calculate(atoms, properties=["energy", "forces"])
            diag = calc.les_diagnostics
            assert diag["requested_solver"] == mode
            assert diag["resolved_solver"] == "nonperiodic"
            assert diag["solver_reason"] == "nonperiodic_input"
            assert diag["pme_mesh"] is None
            assert diag["estimated_atom_mode_pairs"] == 0
        finally:
            _release(calc)


@pytest.mark.parametrize(
    ("execution_pipeline", "execution_staged"),
    [
        ("whole-module", None),
        ("staged", None),
        ("staged", {"tile_mode": "tile-v4", "tile_atoms": 32}),
    ],
    ids=["whole-module", "staged-untiled", "staged-tile-v4"],
)
def test_les_electrostatics_auto_switches_across_threshold(
    les_small_dl_model_path, execution_pipeline, execution_staged
):
    if not _fft_available():
        pytest.skip("requires a particle-mesh FFT provider")

    small = _periodic_cubic(1)  # 9 atoms, V=216, dl=0.5 -> ~32k pairs < 2M
    large = _periodic_cubic(3)  # 243 atoms, V=5832, dl=0.5 -> ~23.8M pairs > 2M
    kwargs = {
        "dtype": "float32",
        "execution_pipeline": execution_pipeline,
        "les_electrostatics": "auto",
    }
    if execution_staged is not None:
        kwargs["execution_staged"] = execution_staged

    calc = Symmetrix(str(les_small_dl_model_path), **kwargs)
    try:
        calc.calculate(small, properties=["energy", "forces", "stress"])
        small_diag = dict(calc.les_diagnostics)
        assert small_diag["requested_solver"] == "auto"
        assert small_diag["resolved_solver"] == "explicit_sum"
        assert small_diag["solver_reason"] == "auto_below_threshold"
        assert small_diag["pme_mesh"] is None
        assert (
            small_diag["estimated_atom_mode_pairs"]
            < small_diag["auto_pme_atom_mode_threshold"]
        )

        calc.calculate(large, properties=["energy", "forces", "stress"])
        large_diag = dict(calc.les_diagnostics)
        assert large_diag["requested_solver"] == "auto"
        assert large_diag["resolved_solver"] == "pme"
        assert large_diag["solver_reason"] == "auto_above_threshold"
        assert large_diag["pme_order"] == 6
        assert len(large_diag["pme_mesh"]) == 3
        assert all(m >= 16 and m % 8 == 0 for m in large_diag["pme_mesh"])
        assert (
            large_diag["estimated_atom_mode_pairs"]
            >= large_diag["auto_pme_atom_mode_threshold"]
        )
    finally:
        _release(calc)


@pytest.mark.parametrize("geometry", ["cubic", "skewed"])
@pytest.mark.parametrize(
    ("execution_pipeline", "execution_staged", "dtype"),
    [
        ("whole-module", None, "float64"),
        ("whole-module", None, "float32"),
        ("staged", None, "float32"),
        ("staged", {"tile_mode": "tile-v4", "tile_atoms": 4}, "float32"),
    ],
    ids=[
        "whole-fp64",
        "whole-fp32",
        "staged-untiled-fp32",
        "staged-tile-v4-fp32",
    ],
)
def test_les_electrostatics_pme_matches_explicit_sum(
    les_model_path, geometry, execution_pipeline, execution_staged, dtype
):
    if not _fft_available():
        pytest.skip("requires a particle-mesh FFT provider")

    atoms = _periodic_cubic(1) if geometry == "cubic" else _periodic_skewed()
    props = ["energy", "forces", "stress"]
    common = {"dtype": dtype, "execution_pipeline": execution_pipeline}
    if execution_staged is not None:
        common["execution_staged"] = execution_staged

    exp_calc = Symmetrix(
        str(les_model_path), les_electrostatics="explicit_sum", **common
    )
    pme_auto_calc = Symmetrix(str(les_model_path), les_electrostatics="pme", **common)
    pme_explicit_calc = Symmetrix(
        str(les_model_path),
        les_electrostatics="pme",
        les_pme_mesh=(24, 24, 24),
        les_pme_order=4,
        **common,
    )
    try:
        exp_calc.calculate(atoms, properties=props)
        pme_auto_calc.calculate(atoms, properties=props)
        pme_explicit_calc.calculate(atoms, properties=props)

        assert exp_calc.les_diagnostics["resolved_solver"] == "explicit_sum"
        assert exp_calc.les_diagnostics["solver_reason"] == "explicit_sum_requested"
        assert pme_auto_calc.les_diagnostics["resolved_solver"] == "pme"
        assert pme_auto_calc.les_diagnostics["solver_reason"] == "explicit_pme"
        assert pme_auto_calc.les_diagnostics["pme_order"] == 6
        assert pme_explicit_calc.les_diagnostics["pme_mesh"] == [24, 24, 24]
        assert pme_explicit_calc.les_diagnostics["pme_order"] == 4

        tol = 1e-11 if dtype == "float64" else 1e-5
        for candidate, label in (
            (pme_auto_calc, "auto-mesh-order6"),
            (pme_explicit_calc, "explicit-mesh24-order4"),
        ):
            for key in (
                "energy",
                "les_energy",
                "mace_les_energy",
                "forces",
                "stress",
                "latent_charges",
            ):
                np.testing.assert_allclose(
                    candidate.results[key],
                    exp_calc.results[key],
                    rtol=tol,
                    atol=tol,
                    err_msg=f"{geometry} {execution_pipeline} {dtype} {label} {key}",
                )
    finally:
        _release(exp_calc)
        _release(pme_auto_calc)
        _release(pme_explicit_calc)


def test_les_mesh_adequacy_o1_fast_path_and_tight_mesh_refusal():
    if not _fft_available():
        pytest.skip("requires a particle-mesh FFT provider")

    # Exercise validate_mesh_adequacy directly via _LESMonopoleKokkos so huge
    # >100M-candidate cells run in microseconds without allocating a multi-GiB FFT.
    op = native._LESMonopoleKokkos(1.1, 2.0, True)

    # 1. Tight mesh refusal still executes exact Miller checks on small cells.
    # For dl=2.0 and L=12.0, count=6 -> Nyquist at mesh=12 is rejected.
    op.configure_particle_mesh_for_testing(12, 12, 12, 4)
    with pytest.raises(ValueError, match="Nyquist|omits|aliases"):
        op._prepare_periodic_for_testing(np.diag([12.0, 12.0, 12.0]))

    # 2. Huge orthorhombic cell whose Miller cube exceeds the 100M enumeration cap:
    # dl=2.0, L=1000 -> count=500, width=1001 -> 1,003,003,001 > 100,000,000.
    # With mesh=(1024, 1024, 1024) (> 2*count on every axis), the O(1)
    # Cauchy-Schwarz fast path admits the cell in microseconds.
    op.configure_particle_mesh_for_testing(1024, 1024, 1024, 6)
    op._prepare_periodic_for_testing(np.diag([1000.0, 1000.0, 1000.0]))

    # 3. Skewed triclinic huge cell (>100M candidates) also passes O(1) adequacy.
    skewed_huge = np.array(
        [[1000.0, 120.0, 40.0], [50.0, 1000.0, -90.0], [-60.0, 80.0, 1000.0]],
        dtype=np.float64,
    )
    # Each row norm is ~1008 -> count <= 504 -> mesh=1024 > 2*504.
    op._prepare_periodic_for_testing(skewed_huge)

    # 4. Tight mesh on a huge cell (>100M candidates, mesh <= 2*count) still hits
    # the enumeration cap cleanly rather than silently bypassing validation.
    op.configure_particle_mesh_for_testing(1000, 1000, 1000, 6)
    with pytest.raises(ValueError, match="enumeration limit"):
        op._prepare_periodic_for_testing(np.diag([1000.0, 1000.0, 1000.0]))


def test_les_native_testing_override_and_pending_cancellation(les_model_path):
    if not _fft_available():
        pytest.skip("requires a particle-mesh FFT provider")

    atoms = _periodic_cubic(1)
    calc = Symmetrix(str(les_model_path), dtype="float32")
    try:
        calc.evaluator._configure_les_particle_mesh_for_testing(16, 16, 16, 4)
        calc.calculate(atoms, properties=["energy", "forces"])
        assert calc.les_diagnostics["resolved_solver"] == "pme"
        assert calc.les_diagnostics["solver_reason"] == "native_override"
        assert calc.les_diagnostics["pme_mesh"] == [16, 16, 16]
        assert calc.les_diagnostics["pme_order"] == 4

        # Mutating public les_electrostatics immediately after a pending native
        # testing override (without an intervening periodic calculate) must
        # cancel the override rather than letting it re-activate.
        calc.evaluator._configure_les_particle_mesh_for_testing(24, 24, 24, 4)
        calc.les_electrostatics = "explicit_sum"
        calc.calculate(atoms, properties=["energy", "forces"])
        assert calc.les_diagnostics["resolved_solver"] == "explicit_sum"
        assert calc.les_diagnostics["solver_reason"] == "explicit_sum_requested"
        assert calc.les_diagnostics["pme_mesh"] is None
    finally:
        _release(calc)


def test_les_evaluate_batch_respects_policy_and_resets_stale_pme(les_model_path):
    if not _fft_available():
        pytest.skip("requires a particle-mesh FFT provider")

    s0 = _periodic_cubic(1)
    s1 = _periodic_skewed()

    calc_pme = Symmetrix(str(les_model_path), dtype="float32", les_electrostatics="pme")
    try:
        with pytest.raises(ValueError, match="batched MACELES"):
            calc_pme.evaluate_batch([s0, s1], properties=["energy", "forces"])

        # Activate PME via single-structure calculate, then switch to
        # explicit_sum and run evaluate_batch: stale PME state must not leak.
        calc_pme.calculate(s0, properties=["energy", "forces"])
        assert calc_pme.les_diagnostics["resolved_solver"] == "pme"
        calc_pme.les_electrostatics = "explicit_sum"
        batch_results = calc_pme.evaluate_batch(
            [s0, s1], properties=["energy", "forces"]
        )
        assert len(batch_results) == 2
        assert calc_pme.les_diagnostics["resolved_solver"] == "explicit_sum"
        assert calc_pme.les_diagnostics["solver_reason"] == "batch_explicit_sum"
    finally:
        _release(calc_pme)
