"""Staged MACELES from the ASE calculator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix


def _write_model(directory: Path, model) -> Path:
    path = directory / "mace-les.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def les_path(tmp_path_factory):
    from test_staged_les_d3 import _mace_les_model

    return _write_model(tmp_path_factory.mktemp("staged-les-calc"), _mace_les_model())


def _scaled_les_model(
    atomic_numbers=(1, 8),
    affine_basis="m0_composite",
    les_scale=1.0e3,
    backbone_scale=1.0e5,
):
    """The repo LES fixture with non-negligible readout weights.

    The stock fixture's LES readouts are about 1e-3, so its learned charges
    are about 1e-10 and its learned forces about 5e-10 eV/A; an absolute
    parity tolerance there compares nothing. Scale the LES readouts and the
    backbone readouts the model carries, mirroring the controller probe
    that measured the staged/whole-module mismatch.
    """

    from foundation_stage_test_utils import _pipeline_capture_model
    from test_staged_les_d3 import _mace_les_model

    model = _mace_les_model(atomic_numbers=atomic_numbers, affine_basis=affine_basis)
    base = _pipeline_capture_model(atomic_numbers=atomic_numbers)
    for les_key in ("readout_1_weights", "readout_1_weights_for_M0"):
        if les_key in model["les"]:
            model["les"][les_key] = [
                weight * les_scale for weight in model["les"][les_key]
            ]

    def scale(value):
        if isinstance(value, list):
            return [scale(item) for item in value]
        return value * backbone_scale

    for key, value in base.items():
        if key in (
            "symmetrix_format_version",
            "model_type",
            "les",
            "execution_contracts",
        ):
            continue
        if "readout" in key and key in model and isinstance(value, list):
            model[key] = scale(copy.deepcopy(value))
    return model


@pytest.fixture(scope="module")
def scaled_les_path(tmp_path_factory):
    return _write_model(
        tmp_path_factory.mktemp("staged-les-calc-scaled"), _scaled_les_model()
    )


def _atoms(shift=0.0):
    return Atoms(
        numbers=[1, 8, 1],
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.1, 0.0],
            [1.2, 1.7, 0.2 + shift],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _calculator(path, **kwargs):
    return Symmetrix(
        str(path),
        dtype="float32",
        neighbor_skin=0.0,
        **kwargs,
    )


def test_staged_les_publishes_the_retained_result_keys(les_path):
    calculator = _calculator(les_path, execution_pipeline="staged")
    atoms = _atoms()
    calculator.calculate(
        atoms,
        properties=["energy", "energies", "forces", "stress", "latent_charges"],
    )
    assert calculator.staged_mechanism == "foundation-in-evaluator"
    assert calculator.staged_recipe == "mh0-les-foundation-bundle"
    for name in (
        "energy",
        "energies",
        "forces",
        "stress",
        "les_energy",
        "latent_charges",
    ):
        assert name in calculator.results, name
    assert len(calculator.results["latent_charges"]) == len(atoms)
    assert (
        int(calculator.evaluator.foundation_pipeline_report["stage_launch_count"]) >= 9
    )


def test_staged_les_matches_pinned_retention_route(scaled_les_path):
    """The staged default is retention, so it equals the pinned-retention run.

    The parity runs on the scaled fixture, because the stock fixture's learned
    forces are about 5e-10 eV/A from near-total cancellation: over 300 device
    runs two retained-layout evaluations of it differ by a last-bit 4.2e-17
    eV/A, which is 1.08e-6 relative and so cannot be told apart from a real
    mismatch by a pure relative comparison. The scaled fixture lifts those
    magnitudes, and over the same 300 device runs its largest difference is
    7.5e-8 absolute and 7.7e-7 relative, inside rtol=1e-6 at atol=0; on CPU
    both fixtures are bitwise identical between the two runs. Both sides
    execute the retained layout, so this pins the refusal itself, not a
    numerical coincidence.
    """

    atoms = _atoms()
    properties = ["energy", "energies", "forces", "stress", "latent_charges"]
    retained = _calculator(
        scaled_les_path,
        execution_pipeline="staged",
        execution_mh0_state_policy="full-retention-v1",
    )
    staged = _calculator(scaled_les_path, execution_pipeline="staged")
    retained.calculate(atoms, properties=properties)
    staged.calculate(atoms, properties=properties)

    try:
        assert staged.mh0_state_policy == "full-retention-v1"
        assert staged.mh0_state_policy_reason == (
            "the staged MACELES charge readout is not reuse-safe"
        )
        assert retained.mh0_state_policy == "full-retention-v1"
        assert retained.mh0_state_policy_reason is None
        for name in ("energies", "forces", "stress", "latent_charges"):
            np.testing.assert_allclose(
                staged.results[name],
                retained.results[name],
                rtol=1.0e-6,
                atol=0.0,
                err_msg=name,
            )
        assert staged.results["energy"] == pytest.approx(
            retained.results["energy"], rel=1.0e-6, abs=0.0
        )
        assert staged.results["les_energy"] == pytest.approx(
            retained.results["les_energy"], rel=1.0e-6, abs=0.0
        )
    finally:
        retained.evaluator = None
        staged.evaluator = None


def test_staged_les_rejects_float64(les_path):
    with pytest.raises(
        ValueError, match="MH0 foundation stage bundle requires precision='float32'"
    ):
        Symmetrix(
            str(les_path),
            dtype="float64",
            execution_pipeline="staged",
            neighbor_skin=0.0,
        )


def test_staged_les_repeat_evaluation_reuses_the_bundle(
    les_path, tmp_path, monkeypatch
):
    cache_root = tmp_path / "jit-cache"
    cache_root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))
    calculator = _calculator(les_path, execution_pipeline="staged")
    charges = []
    calculator.calculate(_atoms(0.0), properties=["energy", "latent_charges"])
    files_after_first = {path.name for path in cache_root.rglob("*") if path.is_file()}
    charges.append(np.array(calculator.results["latent_charges"], copy=True))
    for shift in (0.3, 0.6):
        calculator.calculate(_atoms(shift), properties=["energy", "latent_charges"])
        charges.append(np.array(calculator.results["latent_charges"], copy=True))
    files_after_third = {path.name for path in cache_root.rglob("*") if path.is_file()}
    assert files_after_third == files_after_first
    assert np.max(np.abs(charges[0] - charges[1])) > 0.0
    assert np.max(np.abs(charges[1] - charges[2])) > 0.0
    assert (
        int(calculator.evaluator.foundation_pipeline_report["stage_launch_count"]) % 9
        == 0
    )


@pytest.mark.parametrize("backend", ["host", "kokkos"])
def test_les_skin_tunes_only_on_rebuild(scaled_les_path, monkeypatch, backend):
    calc = Symmetrix(str(scaled_les_path), dtype="float32", execution_pipeline="staged")
    fresh = _calculator(scaled_les_path, execution_pipeline="staged")
    fixed = Symmetrix(
        str(scaled_les_path),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.5,
    )
    properties = [
        "energy",
        "forces",
        "stress",
        "energies",
        "les_energy",
        "latent_charges",
    ]
    for shift, builds, width in [
        (0, 1, 0.5),
        (0.1, 1, 0.5),
        (0.3, 2, 1.0),
        (0.6, 2, 1.0),
        (0.9, 3, 1.5),
    ]:
        atoms = _atoms(shift)
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
        fresh.calculate(atoms, properties)
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
        for c in (calc, fixed):
            c.calculate(atoms, properties)
            assert c.neighbor_graph_backend == backend
            for key in properties:
                np.testing.assert_allclose(
                    c.results[key], fresh.results[key], rtol=2e-5, atol=2e-5
                )
        assert calc.neighbor_diagnostics == {
            "adaptive": True,
            "skin": width,
            "builds": builds,
            "candidate_edges": calc._neighbor_cache.num_edges,
            "backend": backend,
        }
        assert calc._neighbor_cache.list_cutoff == calc.cutoff + width
        assert fixed.neighbor_diagnostics["skin"] == 0.5
        assert not fixed.neighbor_diagnostics["adaptive"]
    assert fixed.neighbor_cache_build_count == 4
    for c in (calc, fixed, fresh):
        c.close()


def test_residual_staged_les_device_graph_matches_host(tmp_path, monkeypatch):
    from test_foundation_pipeline_wide_residual import _residual_model
    from test_staged_les_d3 import _mace_les_model

    model = _mace_les_model()
    residual = _residual_model(model["num_channels"], 2)
    for key in (
        "first_interaction_residual",
        "H1_product_weights",
        "H1_linear_up_weights",
        "H1_weights",
        "H1_first_residual_weights",
        "symmetrix_format_version",
        "h1_affine_version",
        "h1_affine_mode",
        "readout_1_weights_for_H1_pre_linear_up",
        "H2_weights_for_H1_pre_linear_up",
    ):
        model[key] = residual[key]
    del model["readout_1_weights"], model["H2_weights_for_H1"]
    path = _write_model(tmp_path, model)
    calc = Symmetrix(str(path), dtype="float32", execution_pipeline="staged")
    assert calc.evaluator.factorized_execution_profile == "factorized_state"
    reference = _calculator(path, execution_pipeline="staged")
    properties = [
        "energy",
        "forces",
        "stress",
        "energies",
        "les_energy",
        "latent_charges",
    ]
    for shift in (0, 0.1, 0.3):
        atoms = _atoms(shift)
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
        reference.calculate(atoms, properties)
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
        calc.calculate(atoms, properties)
        assert calc.neighbor_graph_backend == "kokkos"
        for key in properties:
            np.testing.assert_allclose(
                calc.results[key], reference.results[key], rtol=2e-5, atol=2e-5
            )
    assert calc.neighbor_diagnostics["builds"] == 2
    calc.close()
    reference.close()


def test_staged_les_defaults_to_full_retention(les_path):
    """The staged MACELES route refuses the reuse default.

    The staged LES charge readout is not reuse-safe: under reuse its charges,
    LES energy, force and stress contributions fall to numerical zero. The
    route therefore stays on the retained layout and names the reason.
    Whole-module MACELES keeps its explicit reuse opt-in (tested below).
    """

    calculator = _calculator(les_path, execution_pipeline="staged")
    try:
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy_reason == (
            "the staged MACELES charge readout is not reuse-safe"
        )
        calculator.calculate(_atoms(0.0), properties=["energy", "latent_charges"])
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy_reason == (
            "the staged MACELES charge readout is not reuse-safe"
        )
        assert (
            calculator.evaluator.foundation_pipeline_report["state_policy"]
            == "full-retention-v1"
        )
    finally:
        calculator.evaluator = None


@pytest.mark.usefixtures("unpacked_r1")
def test_staged_les_matches_whole_module_when_les_is_not_negligible(
    scaled_les_path,
):
    """Staged MACELES matches whole-module at a non-negligible LES.

    The atoms are not species-sorted (``[1, 8, 1]``), so the staged graph's
    species-stable row order differs from the node order and the LES
    readouts must reach the row-indexed M0/M1 slabs through the
    node-to-row map. Charges, ``les_energy``, per-atom energies, forces and
    stress agree with whole-module at the LES suite tolerance.
    """

    atoms = _atoms()
    properties = ["energy", "energies", "forces", "stress", "latent_charges"]
    whole_module = _calculator(scaled_les_path)
    staged = _calculator(scaled_les_path, execution_pipeline="staged")
    whole_module.calculate(atoms, properties=properties)
    staged.calculate(atoms, properties=properties)

    try:
        assert staged.mh0_state_policy == "full-retention-v1"
        charge_error = float(
            np.max(
                np.abs(
                    np.asarray(staged.results["latent_charges"])
                    - np.asarray(whole_module.results["latent_charges"])
                )
            )
        )
        np.testing.assert_allclose(
            staged.results["latent_charges"],
            whole_module.results["latent_charges"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg=(
                f"max|dq|={charge_error:.3e}; les_energy staged "
                f"{staged.results['les_energy']:.12e} vs whole-module "
                f"{whole_module.results['les_energy']:.12e}"
            ),
        )
        assert staged.results["les_energy"] == pytest.approx(
            whole_module.results["les_energy"], rel=1.0e-4, abs=0.0
        )
        np.testing.assert_allclose(
            staged.results["energies"],
            whole_module.results["energies"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="energies",
        )
        np.testing.assert_allclose(
            staged.results["forces"],
            whole_module.results["forces"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="forces",
        )
        np.testing.assert_allclose(
            staged.results["stress"],
            whole_module.results["stress"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="stress",
        )
    finally:
        whole_module.evaluator = None
        staged.evaluator = None


def test_whole_module_les_keeps_explicit_reuse(scaled_les_path):
    """Whole-module MACELES keeps the explicit reuse opt-in and stays correct.

    The staged refusal is scoped to the staged route: the whole-module
    evaluator still admits ``reuse-adjoints-v1``, reports the reclaimed
    bytes, and matches the retained layout on the same scaled fixture.
    """

    atoms = _atoms()
    properties = ["energy", "energies", "forces", "stress", "latent_charges"]
    reused = _calculator(
        scaled_les_path,
        execution_mh0_state_policy="reuse-adjoints-v1",
    )
    retained = _calculator(
        scaled_les_path,
        execution_mh0_state_policy="full-retention-v1",
    )
    reused.calculate(atoms, properties=properties)
    retained.calculate(atoms, properties=properties)

    try:
        assert reused.mh0_state_policy == "reuse-adjoints-v1"
        assert reused.mh0_state_policy_reason is None
        assert reused.evaluator.mh0_reused_state_bytes > 0
        assert retained.mh0_state_policy == "full-retention-v1"
        np.testing.assert_allclose(
            reused.results["latent_charges"],
            retained.results["latent_charges"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="latent_charges",
        )
        assert reused.results["les_energy"] == pytest.approx(
            retained.results["les_energy"], rel=1.0e-4, abs=0.0
        )
        np.testing.assert_allclose(
            reused.results["forces"],
            retained.results["forces"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="forces",
        )
        np.testing.assert_allclose(
            reused.results["stress"],
            retained.results["stress"],
            rtol=1.0e-4,
            atol=0.0,
            err_msg="stress",
        )
    finally:
        reused.evaluator = None
        retained.evaluator = None


def test_staged_les_refuses_pinned_reuse(scaled_les_path):
    """A pinned ``reuse-adjoints-v1`` does not move staged MACELES to reuse.

    The refusal belongs to the staged MACELES reuse predicate, not to a
    failed admission condition, so the request is stored and the effective
    policy stays ``full-retention-v1`` with the reason named.
    """

    calculator = _calculator(
        scaled_les_path,
        execution_pipeline="staged",
        execution_mh0_state_policy="reuse-adjoints-v1",
    )
    calculator.calculate(_atoms(), properties=["energy", "forces", "latent_charges"])

    try:
        assert calculator.execution_mh0_state_policy == "reuse-adjoints-v1"
        assert calculator.mh0_state_policy == "full-retention-v1"
        assert calculator.mh0_state_policy_reason == (
            "the staged MACELES charge readout is not reuse-safe"
        )
        assert (
            calculator.evaluator.foundation_pipeline_report["state_policy"]
            == "full-retention-v1"
        )
    finally:
        calculator.evaluator = None
