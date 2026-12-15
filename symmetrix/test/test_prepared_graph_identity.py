"""The prepared factorized graph is prepared once per neighbor topology.

Evaluation with moving atoms is geometry-only: the neighbor cache, its CSR
arrays, and the prepared native schedule stay fixed while atoms move inside the
skin. Resending an unchanged topology to the evaluator costs a full identity
scan of every prepared edge and cannot change any prepared state, so the
calculator must not do it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from symmetrix import Symmetrix
from symmetrix import calculator as calculator_module

MODEL = Path(__file__).parent / "data" / "synthetic_one_interaction_mace.json"
SKIN = 0.5
PROPERTIES = ("energy", "forces", "stress")


def _atoms() -> Atoms:
    grid = np.indices((3, 3, 3)).reshape(3, -1).T[:9]
    positions = 0.8 + 1.55 * grid
    positions[:, 1] += 0.02 * np.arange(9)
    symbols = ["Al" if index % 2 == 0 else "N" for index in range(9)]
    return Atoms(symbols, positions=positions, cell=[7.5, 7.5, 7.5], pbc=True)


def _calculator() -> Symmetrix:
    return Symmetrix(
        MODEL,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=SKIN,
    )


def _evaluate(calculator: Symmetrix, atoms: Atoms) -> dict:
    calculator.calculate(atoms, properties=list(PROPERTIES))
    return {name: np.array(calculator.results[name], copy=True) for name in PROPERTIES}


def test_moving_atoms_inside_the_skin_does_not_reprepare_the_graph():
    calculator = _calculator()
    evaluator = calculator.evaluator
    atoms = _atoms()

    first = _evaluate(calculator, atoms)
    prepared = int(calculator.prepared_graph_prepare_count)
    generation = int(evaluator.factorized_graph_generation)
    builds = int(calculator.neighbor_cache_build_count)
    assert prepared == 1
    assert generation != 0

    last = None
    for step in range(4):
        displacements = 0.02 * np.cos(
            0.7 * step + np.arange(len(atoms))[:, None] * np.array([1.0, 1.3, 1.7])
        )
        atoms.positions = atoms.positions + displacements
        last = _evaluate(calculator, atoms)

    assert int(calculator.prepared_graph_prepare_count) == prepared
    assert int(evaluator.factorized_graph_generation) == generation
    assert int(calculator.neighbor_cache_build_count) == builds
    assert np.any(np.asarray(last["forces"], dtype=float) != 0.0)
    assert np.asarray(last["stress"], dtype=float).shape == (6,)
    assert abs(float(last["energy"]) - float(first["energy"])) > 1e-8


def test_changed_topology_reprepares_the_graph_once():
    calculator = _calculator()
    atoms = _atoms()

    first = _evaluate(calculator, atoms)
    prepared = int(calculator.prepared_graph_prepare_count)
    assert prepared == 1

    # Past the half-skin limit the neighbor cache cannot be reused, so the new
    # topology reaches the evaluator exactly once however often it is evaluated.
    positions = atoms.positions.copy()
    positions[0] = positions[0] + np.array([0.0, 0.0, 0.45])
    atoms.positions = positions
    second = _evaluate(calculator, atoms)
    third = _evaluate(calculator, atoms)

    assert int(calculator.prepared_graph_prepare_count) == prepared + 1
    assert int(calculator.neighbor_cache_build_count) == 2
    assert float(third["energy"]) == pytest.approx(float(second["energy"]), rel=1e-12)
    assert abs(float(second["energy"]) - float(first["energy"])) > 1e-8


def test_invalidated_evaluator_graph_is_prepared_again():
    calculator = _calculator()
    evaluator = calculator.evaluator
    atoms = _atoms()

    _evaluate(calculator, atoms)
    prepared = int(calculator.prepared_graph_prepare_count)
    generation = int(evaluator.factorized_graph_generation)

    # Changing the planner policy drops the prepared schedule in the evaluator.
    evaluator._set_factorized_reverse_cache_policy("recompute")
    assert int(evaluator.factorized_graph_generation) == 0

    _evaluate(calculator, atoms)
    assert int(calculator.prepared_graph_prepare_count) == prepared + 1
    assert int(evaluator.factorized_graph_generation) != 0
    assert int(evaluator.factorized_graph_generation) != generation


def test_a_reused_topology_reuses_the_displacement_it_decided_on(monkeypatch):
    calculator = _calculator()
    atoms = _atoms()

    _evaluate(calculator, atoms)
    reused = int(calculator.neighbor_cache_reuse_count)

    # The reuse decision already computed each atom's minimum-image
    # displacement; the geometry update consumes that array instead of
    # repeating the same O(N) solve.
    calls = []
    original = calculator_module.minimum_image_displacements

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(calculator_module, "minimum_image_displacements", counting)
    atoms.positions = atoms.positions + 0.02
    _evaluate(calculator, atoms)

    assert int(calculator.neighbor_cache_reuse_count) == reused + 1
    assert calls == []


def test_reuse_after_a_cell_change_displaces_from_the_new_reference():
    calculator = _calculator()
    atoms = _atoms()

    _evaluate(calculator, atoms)
    atoms.set_cell([7.6, 7.6, 7.6], scale_atoms=True)
    _evaluate(calculator, atoms)
    atoms.positions = atoms.positions + np.array([0.01, -0.02, 0.03])
    reused = _evaluate(calculator, atoms)

    # The cache reference moved to the new cell, so the reused displacement
    # must be measured from it; displacing from the build geometry instead
    # would report the wrong edge vectors.
    expected = _evaluate(_calculator(), atoms)
    assert float(reused["energy"]) == pytest.approx(
        float(expected["energy"]), rel=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(reused["forces"], dtype=float),
        np.asarray(expected["forces"], dtype=float),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(reused["stress"], dtype=float),
        np.asarray(expected["stress"], dtype=float),
        atol=1e-12,
    )


def test_unsupported_species_are_named_before_any_native_work():
    calculator = _calculator()
    reference = _atoms()
    atoms = _atoms()
    atoms[0].symbol = "Cu"
    atoms[1].symbol = "Cu"

    with pytest.raises(ValueError) as error:
        calculator.calculate(atoms, properties=list(PROPERTIES))

    message = str(error.value)
    assert "does not support atomic numbers" in message
    assert "[29]" in message
    assert len(reference) == len(atoms)
    assert int(calculator.prepared_graph_prepare_count) == 0


def test_node_energy_array_accessor_matches_the_energy_vector():
    calculator = _calculator()
    atoms = _atoms()
    _evaluate(calculator, atoms)

    accessor = getattr(calculator.evaluator, "_node_energies", None)
    if not callable(accessor):
        pytest.skip("the extension has no node-energy array accessor")

    array = np.asarray(accessor(len(atoms)), dtype=np.float64)
    listed = np.array(calculator.evaluator.node_energies, dtype=np.float64)
    # A model may keep capacity beyond the live nodes; the accessor exports
    # exactly the evaluated prefix.
    np.testing.assert_array_equal(array, listed[: len(atoms)])
    assert array.dtype == np.float64
