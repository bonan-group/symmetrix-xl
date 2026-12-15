"""Explicit staged execution parity for MACELES and D3-configured backbones."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from symmetrix import symmetrix as native


def _mace_les_model(*, atomic_numbers=(1, 8), affine_basis="legacy"):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(atomic_numbers=atomic_numbers)
    channels = int(model["num_channels"])
    hidden = 3
    model["model_type"] = "MACELES"
    model["les"] = {
        "schema": "symmetrix.model.mace_les",
        "version": 1,
        "kind": "monopole",
        "periodicity": "geometry",
        "ewald": {
            "sigma": 1.1,
            "dl": 2.0,
            "remove_self_interaction": True,
        },
        "output_scale": 0.25,
        "mace_num_interactions": 2,
        "mace_num_channels": channels,
        "mace_contract_fingerprints": {
            "R0": model["execution_contracts"]["R0"]["fingerprint"],
            "M0": model["execution_contracts"]["M0"]["semantic_fingerprint"],
            "R1": model["execution_contracts"]["R1"]["fingerprint"],
        },
        "readout_1_weights": [
            0.001 * ((channel % 7) - 3) for channel in range(channels)
        ],
        "readout_2_hidden_size": hidden,
        "readout_2_weights_1": [
            0.0001 * ((index % 11) - 5) for index in range(hidden * channels)
        ],
        "readout_2_weights_2": [0.7, -0.4, 0.2],
        "readout_2_scale_factor": 1.5,
    }
    if affine_basis == "m0_composite":
        # Format-4 files keep the readout and H2 skip in the M0 basis and
        # must not carry the legacy keys, so staged LES readouts have to
        # select the skip weights per basis instead of assuming
        # H2_weights_for_H1 exists.
        model["symmetrix_format_version"] = 4
        model["h1_affine_mode"] = "m0_composite"
        model["h1_affine_version"] = 1
        model["H2_weights_for_M0"] = model.pop("H2_weights_for_H1")
        model["readout_1_weights_for_M0"] = model.pop("readout_1_weights")
    elif affine_basis != "legacy":
        raise ValueError(f"unknown affine basis {affine_basis!r}")
    return model


def test_maceles_foundation_admission_precedes_bundle_loading(tmp_path):
    """The family gate admits FP32 LES before any artifact loader or compiler runs."""

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    model_path = tmp_path / "mace-les.json"
    model_path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    evaluator = native.MACELESKokkosFloat(str(model_path))
    evaluator._set_direct_foundation(True)

    evaluator._set_direct_foundation_pipeline(True)

    assert evaluator.direct_foundation_pipeline_requested
    with pytest.raises(ValueError, match="stage|bundle|nine"):
        evaluator._load_foundation_pipeline_bundle([])


def test_maceles_foundation_admission_rejects_fp64_before_bundle_loading(
    tmp_path, monkeypatch
):
    from symmetrix import prepare

    model_path = tmp_path / "mace-les.json"
    model_path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    monkeypatch.setattr(
        prepare,
        "_foundation_evaluator",
        lambda *args, **kwargs: pytest.fail("FP64 must not reach native preparation"),
    )

    with pytest.raises(
        ValueError, match="MH0 foundation stage bundle requires precision='float32'"
    ):
        prepare.prepare_model(model_path, stages=True, precision="float64")


def _mace_d3_model():
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(atomic_numbers=(1, 6, 8))
    model["d3"] = {"enabled": True}
    return model


def _assert_staged_maceles_parity(tmp_path, model, case_name):
    import numpy as np
    from ase import Atoms
    from dataclasses import replace

    from foundation_stage_test_utils import enable_foundation_pipeline
    from reference.mace_les import (
        load_mace_les_cases,
        nonperiodic_monopole_oracle,
        periodic_monopole_oracle,
    )
    from symmetrix import Symmetrix

    case = {item.name: item for item in load_mace_les_cases()}[case_name]
    model_path = tmp_path / "mace-les.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    atoms = Atoms(
        numbers=[1, 8, 1],
        positions=case.positions,
        cell=case.cell,
        pbc=case.boundary == "periodic",
    )
    properties = ["energy", "energies", "forces", "stress", "latent_charges"]

    retained = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        neighbor_skin=0.0,
    )
    retained.calculate(atoms, properties=properties)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in properties
    }
    expected["les_energy"] = float(retained.results["les_energy"])
    retained.evaluator = None
    del retained

    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
        neighbor_skin=0.0,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, model_path
    )
    staged.calculate(atoms, properties=properties)

    report = staged.evaluator.foundation_pipeline_report
    assert int(report["stage_launch_count"]) == 9
    assert staged.evaluator.factorized_fallback_evaluation_count == 0
    for name in ("energies", "forces", "stress", "latent_charges"):
        np.testing.assert_allclose(
            staged.results[name], expected[name], rtol=2.0e-4, atol=5.0e-4
        )
    assert staged.results["energy"] == pytest.approx(
        expected["energy"], rel=2.0e-4, abs=5.0e-4
    )
    assert staged.results["les_energy"] == pytest.approx(
        expected["les_energy"], rel=2.0e-4, abs=5.0e-4
    )

    oracle_case = replace(case, charges=np.asarray(staged.results["latent_charges"]))
    oracle = (
        periodic_monopole_oracle(oracle_case)
        if case.boundary == "periodic"
        else nonperiodic_monopole_oracle(oracle_case)
    )
    assert staged.results["les_energy"] == pytest.approx(
        oracle["energy"], rel=2.0e-4, abs=5.0e-4
    )
    np.testing.assert_allclose(
        staged.evaluator.les_atomic_energies,
        oracle["atomic_energies"],
        rtol=2.0e-4,
        atol=5.0e-4,
    )
    np.testing.assert_allclose(
        staged.evaluator._les_charge_adjoints_for_testing,
        oracle["charge_adjoints"],
        rtol=2.0e-4,
        atol=5.0e-4,
    )


@pytest.mark.parametrize("case_name", ["neutral_cluster", "orthorhombic_cell"])
def test_staged_maceles_matches_retained_evaluation_and_frozen_oracle(
    tmp_path, case_name
):
    _assert_staged_maceles_parity(tmp_path, _mace_les_model(), case_name)


@pytest.mark.parametrize("case_name", ["neutral_cluster", "orthorhombic_cell"])
def test_staged_maceles_m0_composite_basis_matches_retained_evaluation(
    tmp_path, case_name
):
    """Format-4 files omit the legacy H1 skip map; staged LES readouts pick
    the M0 skip map on those models (regression: null-view device fault)."""

    _assert_staged_maceles_parity(
        tmp_path, _mace_les_model(affine_basis="m0_composite"), case_name
    )


def test_staged_d3_matches_retained_evaluation_and_frozen_oracle(tmp_path):
    import numpy as np
    from ase import Atoms
    from foundation_stage_test_utils import enable_foundation_pipeline
    from symmetrix import FourierD3Correction, Symmetrix, load_backend
    from symmetrix.corrections import CorrectionPipeline

    fixture_root = Path(__file__).parent / "reference" / "fixtures"
    reference = json.loads(
        (fixture_root / "fourier_d3_reference_cases.json").read_text()
    )
    matrix = json.loads(
        (fixture_root / "fourier_d3_qualification_matrix.json").read_text()
    )
    case = next(
        item
        for item in reference["cases"]
        if item["name"] == "orthogonal-mixed-species"
    )
    parameters = reference["parameters"]
    configuration = FourierD3Correction(
        functional=parameters["functional"],
        coordination_cutoff=parameters["coordination_cutoff_angstrom"],
        skin=0.0,
        mesh=(72, 72, 72),
        spline_order=4,
        chunk_size=512,
    )
    atoms = Atoms(
        numbers=np.asarray(case["atomic_numbers"], dtype=np.int64),
        positions=np.asarray(case["positions_angstrom"], dtype=np.float64),
        cell=np.asarray(case["cell_angstrom"], dtype=np.float64),
        pbc=True,
    )
    properties = ["energy", "energies", "forces", "stress"]
    native = load_backend()
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    correction = CorrectionPipeline(
        [configuration], native=native, dtype=np.float32
    ).calculate(atoms, properties)
    expected_correction = case["expected"]
    thresholds = matrix["thresholds"]["float32"]
    atom_count = len(atoms)
    assert (
        abs(correction["energy"] - expected_correction["energy_ev"]) / atom_count
        <= thresholds["energy_ev_per_atom"]
    )
    np.testing.assert_allclose(
        correction["forces"],
        expected_correction["forces_ev_per_angstrom"],
        rtol=0.0,
        atol=thresholds["force_ev_per_angstrom"],
    )
    strain = np.asarray(expected_correction["strain_derivative_ev"])
    volume = abs(float(np.linalg.det(atoms.cell)))
    expected_stress = (
        np.asarray(
            [
                strain[0, 0],
                strain[1, 1],
                strain[2, 2],
                strain[1, 2],
                strain[0, 2],
                strain[0, 1],
            ]
        )
        / volume
    )
    np.testing.assert_allclose(
        correction["stress"],
        expected_stress,
        rtol=0.0,
        atol=thresholds["stress_ev_per_angstrom3"],
    )
    assert (
        abs(float(np.sum(correction["energies"])) - correction["energy"])
        <= (thresholds["atomic_sum_ev"])
    )

    model_path = tmp_path / "mace-d3.json"
    model_path.write_text(json.dumps(_mace_d3_model(), separators=(",", ":")))
    retained = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        neighbor_skin=0.0,
        corrections=[configuration],
    )
    retained.calculate(atoms, properties=properties)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in properties
    }
    retained.evaluator = None
    del retained

    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
        neighbor_skin=0.0,
        corrections=[configuration],
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, model_path
    )
    staged.calculate(atoms, properties=properties)

    report = staged.evaluator.foundation_pipeline_report
    assert int(report["stage_launch_count"]) == 9
    assert staged.evaluator.factorized_fallback_evaluation_count == 0
    for name in properties:
        np.testing.assert_allclose(
            staged.results[name], expected[name], rtol=2.0e-4, atol=5.0e-4
        )
    assert all(
        item["backend_fallback_count"] == 0 for item in staged.correction_diagnostics
    )


def test_staged_mh1_d3_matches_whole_module_on_host(tmp_path, monkeypatch):
    if native._kokkos_default_execution_space() != "OpenMP":
        pytest.skip("This case qualifies the host MH1 bundle owner")

    import numpy as np
    from test_mh1 import _generalized_mh1_atoms, _make_generalized_mh1
    from symmetrix import FourierD3Correction, Symmetrix

    _, model = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    model["d3"] = {"enabled": True}
    model_path = tmp_path / "mh1-d3.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    monkeypatch.setenv("SYMMETRIX_JIT_HOST_FP_MODE", "fast")
    correction = FourierD3Correction(
        functional="pbe",
        coordination_cutoff=6.0,
        skin=0.0,
        mesh=(72, 72, 72),
        spline_order=4,
        chunk_size=512,
    )
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    retained = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="whole-module",
        neighbor_skin=0.5,
        corrections=[correction],
    )
    retained.calculate(atoms.copy(), properties=properties)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in properties
    }
    assert not retained._mh1_pipeline_active
    assert not retained.evaluator.mh1_pipeline_bundle_ready
    retained.evaluator = None
    del retained

    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="staged",
        mh1_pipeline_walk="native",
        neighbor_skin=0.5,
        corrections=[correction],
    )
    staged.calculate(atoms.copy(), properties=properties)

    assert staged._mh1_pipeline_active
    assert staged.evaluator.mh1_pipeline_bundle_ready
    assert staged.evaluator.mh1_pipeline_module_count == 17
    assert staged.staged_recipe == "mh1-host-bundle"
    for name in properties:
        actual = np.asarray(staged.results[name], dtype=np.float64)
        expected_values = np.asarray(expected[name], dtype=np.float64)
        tolerance = 4.0e-6 if name in ("energy", "energies") else 5.0e-4
        scale = max(1.0, float(np.abs(expected_values).max()))
        np.testing.assert_allclose(
            actual, expected_values, rtol=0.0, atol=tolerance * scale
        )
    assert all(
        item["backend_fallback_count"] == 0 for item in staged.correction_diagnostics
    )
