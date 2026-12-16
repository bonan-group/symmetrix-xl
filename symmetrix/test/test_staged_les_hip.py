"""Real gfx1151 execution coverage for staged MACELES evaluation.

The cases mirror the CUDA sm_120 MACELES staged qualification
(``test_staged_les_d3.py`` runs the same machinery on whatever backend is
loaded) with HIP-gated admission twins following
``test_foundation_pipeline_hip.py``: staged versus whole-module parity over
the frozen monopole oracle geometries (forces, stress, per-atom energies,
latent charges, and the LES energy itself), the frozen oracle agreement of
the staged LES term, the LES particle-mesh arm through the same KokkosFFT
provider the whole-module HIP route uses, and the provider stream probe.
Every case prepares and launches HIP stage artifacts; none is a source-only
or admission-only substitute for execution.
"""

import json

import numpy as np
import pytest
from ase import Atoms

from foundation_stage_test_utils import (
    _pipeline_capture_model,
    enable_foundation_pipeline,
)
from symmetrix import Symmetrix
from symmetrix import symmetrix as native_symmetrix

pytestmark = [pytest.mark.gpu, pytest.mark.hip]
PROPERTIES = ["energy", "energies", "forces", "stress", "latent_charges"]


def _require_hip_target():
    if not hasattr(native_symmetrix, "MACELESKokkosFloat"):
        pytest.skip("requires the native MACELES evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() not in ("Hip", "HIP"):
        pytest.skip("staged MACELES HIP tests require the HIP execution space")
    architecture = str(native_symmetrix._backend_build_info()["architecture"])
    if not architecture.startswith("gfx"):
        pytest.skip(
            f"staged MACELES HIP tests require a gfx architecture; got {architecture!r}"
        )
    return architecture


def _mace_les_model(*, affine_basis="legacy"):
    model = _pipeline_capture_model(atomic_numbers=(1, 8))
    channels = int(model["num_channels"])
    hidden = 3
    model["model_type"] = "MACELES"
    model["les"] = {
        "schema": "symmetrix.model.mace_les",
        "version": 1,
        "kind": "monopole",
        "periodicity": "geometry",
        "ewald": {"sigma": 1.1, "dl": 2.0, "remove_self_interaction": True},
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
        # omit the legacy maps, so the staged LES H2 reconstruction must
        # select the skip weights per declared basis.
        model["symmetrix_format_version"] = 4
        model["h1_affine_mode"] = "m0_composite"
        model["h1_affine_version"] = 1
        model["H2_weights_for_M0"] = model.pop("H2_weights_for_H1")
        model["readout_1_weights_for_M0"] = model.pop("readout_1_weights")
    elif affine_basis != "legacy":
        raise ValueError(f"unknown affine basis {affine_basis!r}")
    return model


@pytest.fixture(scope="module")
def mace_les_model_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("staged-les-hip")
    path = directory / "mace-les.json"
    path.write_text(json.dumps(_mace_les_model(), separators=(",", ":")))
    return path


def _oracle_case(case_name):
    from reference.mace_les import load_mace_les_cases

    return {item.name: item for item in load_mace_les_cases()}[case_name]


def _staged_calculator(model_path, *, mesh=None):
    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, model_path
    )
    staged.configure_direct_jit()
    if mesh is not None:
        staged.evaluator._configure_les_particle_mesh_for_testing(*mesh)
    return staged


def _retained_calculator(model_path, *, mesh=None):
    retained = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        neighbor_skin=0.0,
    )
    if mesh is not None:
        retained.evaluator._configure_les_particle_mesh_for_testing(*mesh)
    return retained


@pytest.mark.parametrize("case_name", ["neutral_cluster", "orthorhombic_cell"])
def test_staged_maceles_hip_matches_whole_module(mace_les_model_path, case_name):
    """Staged MACELES on gfx1151 matches whole-module forces, stress, and LES."""

    _require_hip_target()
    case = _oracle_case(case_name)
    atoms = Atoms(
        numbers=[1, 8, 1],
        positions=case.positions,
        cell=case.cell,
        pbc=case.boundary == "periodic",
    )
    retained = _retained_calculator(mace_les_model_path)
    retained.calculate(atoms, properties=PROPERTIES)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in PROPERTIES
    }
    expected["les_energy"] = float(retained.results["les_energy"])

    staged = _staged_calculator(mace_les_model_path)
    staged.calculate(atoms, properties=PROPERTIES)

    report = staged.evaluator.foundation_pipeline_report
    assert int(report["stage_launch_count"]) == 9
    assert staged.evaluator.factorized_fallback_evaluation_count == 0
    assert staged.jit_operator_modules["foundation_pipeline"]["status"] == "ready"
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


@pytest.fixture(scope="module")
def mace_les_m0_composite_model_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("staged-les-hip-v4")
    path = directory / "mace-les-m0-composite.json"
    path.write_text(
        json.dumps(_mace_les_model(affine_basis="m0_composite"), separators=(",", ":"))
    )
    return path


@pytest.mark.parametrize("case_name", ["neutral_cluster", "orthorhombic_cell"])
def test_staged_maceles_hip_m0_composite_matches_whole_module(
    mace_les_m0_composite_model_path, case_name
):
    """Format-4 m0_composite staged MACELES on gfx1151 stays in parity.

    Those files leave the legacy H1 skip map unallocated, so this pins the
    per-basis skip selection in the staged LES H2 reconstruction.
    """

    _require_hip_target()
    case = _oracle_case(case_name)
    atoms = Atoms(
        numbers=[1, 8, 1],
        positions=case.positions,
        cell=case.cell,
        pbc=case.boundary == "periodic",
    )
    retained = _retained_calculator(mace_les_m0_composite_model_path)
    retained.calculate(atoms, properties=PROPERTIES)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in PROPERTIES
    }
    expected["les_energy"] = float(retained.results["les_energy"])

    staged = _staged_calculator(mace_les_m0_composite_model_path)
    staged.calculate(atoms, properties=PROPERTIES)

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


def test_staged_maceles_hip_matches_the_frozen_monopole_oracle(mace_les_model_path):
    """The staged LES term on gfx1151 still answers the frozen oracle."""

    from dataclasses import replace

    from reference.mace_les import nonperiodic_monopole_oracle

    _require_hip_target()
    case = _oracle_case("neutral_cluster")
    atoms = Atoms(numbers=[1, 8, 1], positions=case.positions)
    staged = _staged_calculator(mace_les_model_path)
    staged.calculate(atoms, properties=PROPERTIES)
    oracle = nonperiodic_monopole_oracle(
        replace(case, charges=np.asarray(staged.results["latent_charges"]))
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


def test_staged_maceles_hip_particle_mesh_matches_whole_module(mace_les_model_path):
    """The LES particle-mesh arm on gfx1151 agrees between staged and retained.

    Both arms select the same mesh through the existing testing seam, so the
    staged route exercises the same KokkosFFT hipFFT provider machinery the
    whole-module HIP route uses; there is no second provider convention.
    """

    _require_hip_target()
    case = _oracle_case("orthorhombic_cell")
    atoms = Atoms(
        numbers=[1, 8, 1],
        positions=case.positions,
        cell=case.cell,
        pbc=True,
    )
    mesh = (24, 24, 24, 4)
    retained = _retained_calculator(mace_les_model_path, mesh=mesh)
    retained.calculate(atoms, properties=PROPERTIES)
    expected = {
        name: np.array(retained.results[name], copy=True) for name in PROPERTIES
    }
    expected["les_energy"] = float(retained.results["les_energy"])

    staged = _staged_calculator(mace_les_model_path, mesh=mesh)
    staged.calculate(atoms, properties=PROPERTIES)

    assert int(staged.evaluator.foundation_pipeline_report["stage_launch_count"]) == 9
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


def test_staged_maceles_hip_particle_mesh_provider_probe_passes():
    _require_hip_target()
    probe = native_symmetrix.MACELESKokkosFloat._les_particle_mesh_stream_probe_for_testing()
    assert probe["available"] is True
    assert probe["passed"] is True
