"""Result collection must consume numeric arrays, not Python lists.

The staged single-layer route materializes node energies on the device and
collects them once per evaluation.  Going through the ``node_energies``
property builds a Python list of every node first, which dominates the host
tail at large atom counts, so collection reads the array accessor when the
extension provides one.
"""

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix


class BaseEvaluator:
    """Fake evaluator with the list-valued energy property and reducers."""

    def __init__(self, energies):
        self.energies = np.asarray(energies, dtype=np.float64)
        self.list_reads = 0

    @property
    def node_energies(self):
        self.list_reads += 1
        return self.energies.tolist()

    def _reduce_atom_forces(self, num_nodes, edge_receivers, edge_sources, token):
        assert token == 0
        return np.zeros(3 * num_nodes)

    def _reduce_stress(self, volume, xyz, token):
        assert token == 0
        return np.zeros(9)


class ArrayOnlyEvaluator(BaseEvaluator):
    """Fake evaluator that refuses the list-valued energy property."""

    def _node_energies(self, num_nodes):
        assert int(num_nodes) == len(self.energies)
        return np.array(self.energies, copy=True)


class ListOnlyEvaluator(BaseEvaluator):
    """Fake evaluator for an extension without the array accessor."""


def _calculator(energies):
    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.cutoff = 2.0
    calculator.evaluator = energies
    calculator._has_native_field_coupling = lambda: False
    return calculator


def _mace_inputs(num_nodes, num_edges):
    node_types = np.zeros(num_nodes, dtype=np.int64)
    num_neigh = np.full(num_nodes, num_edges // num_nodes, dtype=np.int64)
    i_list = np.arange(num_edges, dtype=np.int64)
    j_list = (np.arange(num_edges, dtype=np.int64) + 1) % num_nodes
    neigh_types = np.zeros(num_edges, dtype=np.int64)
    return (
        num_nodes,
        node_types,
        num_neigh,
        j_list,
        neigh_types,
        None,
        None,
        i_list,
    )


@pytest.mark.parametrize("energies", [[0.5, -1.25, 2.0, 0.0], [3.0]])
def test_collection_reads_node_energies_without_a_python_list(energies):
    atoms = Atoms(
        "H" * len(energies),
        positions=np.arange(3 * len(energies), dtype=float).reshape(-1, 3),
        cell=[6.0] * 3,
        pbc=False,
    )
    evaluator = ArrayOnlyEvaluator(energies)
    calculator = _calculator(evaluator)

    results = calculator._collect_mace_results(
        atoms,
        _mace_inputs(len(energies), 2 * len(energies)),
        properties=["energy", "energies", "forces", "stress"],
    )

    assert evaluator.list_reads == 0
    np.testing.assert_array_equal(results["energies"], np.asarray(energies))
    assert results["energies"].dtype == np.float64
    assert results["energy"] == pytest.approx(float(np.sum(energies)))
    assert results["free_energy"] == results["energy"]
    assert np.asarray(results["forces"]).shape == (len(energies), 3)
    assert np.asarray(results["stress"]).shape == (6,)


def test_collection_falls_back_to_the_energy_vector():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], pbc=False)
    evaluator = ListOnlyEvaluator([0.25, 0.75])
    calculator = _calculator(evaluator)

    results = calculator._collect_mace_results(
        atoms, _mace_inputs(2, 2), properties=["energy", "energies"]
    )

    assert evaluator.list_reads == 1
    np.testing.assert_array_equal(results["energies"], np.array([0.25, 0.75]))
    assert results["energy"] == pytest.approx(1.0)
