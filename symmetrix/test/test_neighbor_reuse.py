"""A retained periodic list must give the same observables as a fresh build."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import (
    D2Correction,
    D3Correction,
    FourierD3Correction,
    JoinedBatchEvaluator,
    Symmetrix,
    load_backend,
)
from symmetrix.batch import SOURCE_KEY, Source

PROPERTIES = ["energy", "forces", "stress"]
SINGLE = Path(__file__).parent / "data" / "synthetic_one_interaction_mace.json"


def evaluate(calc, atoms):
    calc.calculate(atoms, PROPERTIES)
    return {key: np.array(calc.results[key]) for key in PROPERTIES}


def assert_same(actual, fresh, atol=1e-11):
    for name in ("forces", "energy", "stress"):
        np.testing.assert_allclose(
            actual[name], fresh[name], atol=atol, rtol=1e-11, err_msg=name
        )


def check_skew_half_cell_image(monkeypatch, backend, model, symbols):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
    cell = np.array([[8.0, 0.0, 0.0], [6.4, 2.0, 0.0], [0.0, 0.0, 15.0]])
    atoms = Atoms(
        symbols,
        positions=[[0.0, 0.0, 0.0], -0.10 * cell[1] + [0, 0, 0.5]],
        cell=cell,
        pbc=True,
    )
    calc = Symmetrix(str(model), dtype="float64", neighbor_skin=2.1)
    fresh = Symmetrix(str(model), dtype="float64", neighbor_skin=2.1)
    evaluate(calc, atoms)
    # The two representatives of a half-cell tie have different Cartesian
    # norms under shear. One moves the atom 1 Å. The other adds a 6.4 Å
    # horizontal displacement and loses the nearest pair.
    atoms.positions += np.array([[-0.4, 0.5, 0], [-0.399, 0.499, 0]]) @ cell
    actual = evaluate(calc, atoms)
    assert calc.neighbor_graph_backend == backend
    assert_same(actual, evaluate(fresh, atoms))


def test_skew_half_cell_image(monkeypatch):
    check_skew_half_cell_image(monkeypatch, "host", SINGLE, "AlN")


def _check_fixed_strain(r, step):
    """Contract an excluded pair, then bring it inside the cutoff."""
    atoms = Atoms(
        "AlNAl",
        positions=[[1, 1, 1], [2.01 + r, 1, 1], [1, 3, 1]],
        cell=[20] * 3,
        pbc=True,
    )
    step(atoms)
    atoms.set_cell(atoms.cell * ((r + 0.02) / (r + 1)), scale_atoms=True)
    step(atoms)
    atoms.positions[:2, 0] += [0.48, -0.48]
    fresh = Symmetrix(str(SINGLE), dtype="float64", neighbor_skin=1.0)
    assert_same(step(atoms), evaluate(fresh, atoms), atol=1e-13)


def test_ionic_motion_at_fixed_strain(monkeypatch):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    calc = Symmetrix(str(SINGLE), dtype="float64", neighbor_skin=1.0)
    _check_fixed_strain(calc.cutoff, lambda atoms: evaluate(calc, atoms))


def test_joined_ionic_motion_at_fixed_strain(monkeypatch):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    calc = Symmetrix(str(SINGLE), dtype="float64", joined_neighbor_skin=1.0)
    batch = JoinedBatchEvaluator(calc)
    other = Atoms("AlN", positions=[[1, 1, 1], [1, 3, 1]], cell=[20] * 3, pbc=True)
    other.info[SOURCE_KEY] = Source()
    source = Source()

    def step(atoms):
        atoms.info[SOURCE_KEY] = source
        return batch.evaluate([atoms, other], PROPERTIES)[0]

    _check_fixed_strain(calc.cutoff, step)


def _check_correction_across_periodic_face(monkeypatch, backend, config):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)

    def calculator():
        return Symmetrix(str(SINGLE), dtype="float64", corrections=[config])

    atoms = Atoms("AlN", positions=[[0.02, 2, 2], [2.2, 2, 2]], cell=[10] * 3, pbc=True)
    cached = calculator()
    evaluate(cached, atoms)
    atoms.set_cell(atoms.cell * 0.99, scale_atoms=True)
    evaluate(cached, atoms)
    atoms.positions[0, 0] -= 0.05
    atoms.wrap()
    actual = evaluate(cached, atoms)
    assert cached.correction_diagnostics[0]["graph_backend"] == backend
    assert_same(actual, evaluate(calculator(), atoms))


@pytest.mark.parametrize("backend", ["host", "kokkos"])
def test_d2_across_periodic_face(monkeypatch, backend):
    config = D2Correction(cutoff=6.0, skin=0.5)
    _check_correction_across_periodic_face(monkeypatch, backend, config)


@pytest.mark.parametrize("backend", ["kokkos", "host"])
def test_d3_across_periodic_face(monkeypatch, backend):
    config = D3Correction(cutoff=6.0, coordination_cutoff=5.0, skin=0.5)
    _check_correction_across_periodic_face(monkeypatch, backend, config)


@pytest.mark.parametrize("backend", ["host", "kokkos"])
def test_fourier_d3_across_periodic_face(monkeypatch, backend):
    if not hasattr(load_backend(), "FourierD3Kokkos"):
        pytest.skip("requires a particle-mesh FFT provider")
    config = FourierD3Correction(coordination_cutoff=5.0, skin=0.5, mesh=(16, 16, 16))
    _check_correction_across_periodic_face(monkeypatch, backend, config)


def test_random_wrapped_histories_match_fresh_lists(monkeypatch):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    rng = np.random.default_rng(42)

    def measure(skin):
        return Symmetrix(str(SINGLE), dtype="float64", neighbor_skin=skin)

    for shear in rng.uniform(1.54, 1.66, 6):
        h = np.array([[2.0, 0, 0], [shear, 2.0, 0], [0, 0, 15.0]])
        atoms = Atoms(
            "AlN", positions=[[0, 0, 0], -0.61 * h[1] + [0, 0, 0.5]], cell=h, pbc=True
        )
        calc = measure(2.1)
        control = measure(0.0)
        evaluate(calc, atoms)
        for step in range(8):
            if step == 0:
                atoms.positions += np.array([[-0.4, 0.5, 0], [-0.399, 0.499, 0]]) @ h
            else:
                if step % 3 == 1:
                    atoms.set_cell(
                        h @ (np.eye(3) + rng.normal(0, 0.002, (3, 3))), scale_atoms=True
                    )
                atoms.positions += rng.normal(0, 0.05, (2, 3))
                atoms.positions += rng.integers(-2, 3, (2, 3)) @ atoms.cell.array
            assert_same(evaluate(calc, atoms), evaluate(control, atoms))
