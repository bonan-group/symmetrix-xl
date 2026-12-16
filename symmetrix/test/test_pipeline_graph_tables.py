"""The prepared graph's model-derived tables.

``prepare_graph`` maps atom numbers onto the model's species once per atom
list and reuses that table while the list is unchanged; the staged route
prepares a graph per evaluation on one cell, so the per-call path must not pay
a Python loop over the atoms.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from symmetrix import pipeline_artifacts as artifacts

ROUTE = artifacts.RouteInfo(
    family_key="MACE",
    model_type="MACE",
    route="two_layer",
    stage_order=(),
    field_enabled=False,
)


class _Evaluator:
    atomic_numbers = [1, 8]
    r_cut = 2.5

    def __init__(self):
        self.generation = 0
        self.calls = []

    def _prepare_factorized_graph(
        self, nodes, node_types, num_neigh, sources, neighbor_types
    ):
        self.generation += 1
        self.calls.append(np.asarray(neighbor_types, dtype=np.int32).copy())
        return self.generation


def _handle():
    return artifacts.EvaluatorHandle(evaluator=_Evaluator())


def _atoms(numbers=(1, 8, 1, 8)):
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [0.0, 1.4, 0.0],
            [1.4, 1.4, 0.0],
        ]
    )[: len(numbers)]
    return Atoms(
        numbers,
        positions=positions,
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


def _prepare(handle, atoms, **kwargs):
    return artifacts.prepare_graph(handle, {}, ROUTE, atoms, **kwargs)


def test_node_types_are_cached_for_an_unchanged_atom_list():
    handle = _handle()
    first = _prepare(handle, _atoms())
    second = _prepare(handle, _atoms())

    assert first.payload["node_types"].tolist() == [0, 1, 0, 1]
    assert second.payload["node_types"] is first.payload["node_types"]


def test_node_types_follow_a_reordered_cell():
    handle = _handle()
    first = _prepare(handle, _atoms((1, 8, 1, 8)))
    reordered = _prepare(handle, _atoms((8, 1, 8, 1)))

    assert reordered.payload["node_types"].tolist() == [1, 0, 1, 0]
    assert reordered.payload["node_types"] is not first.payload["node_types"]


def test_node_types_follow_a_respecied_cell():
    handle = _handle()
    first = _prepare(handle, _atoms((1, 8, 1, 8)))
    respecied = _atoms((1, 1, 1, 8))
    second = _prepare(handle, respecied)

    assert second.payload["node_types"].tolist() == [0, 0, 0, 1]
    assert second.payload["node_types"] is not first.payload["node_types"]


def test_node_types_follow_an_atom_count_change():
    handle = _handle()
    first = _prepare(handle, _atoms((1, 8, 1, 8)))
    second = _prepare(handle, _atoms((1, 8, 1)))

    assert second.payload["node_types"].tolist() == [0, 1, 0]
    assert second.payload["node_types"].size != first.payload["node_types"].size


def test_node_types_reject_an_element_outside_the_model():
    with pytest.raises(
        ValueError, match="element 6 outside the model's atomic_numbers"
    ):
        _prepare(_handle(), _atoms((1, 8, 6, 8)))


def test_neighbor_types_are_the_cached_node_types_gathered_per_edge():
    handle = _handle()
    graph = _prepare(handle, _atoms())

    node_types = graph.payload["node_types"]
    sources = graph.payload["sources"]
    np.testing.assert_array_equal(handle.evaluator.calls[-1], node_types[sources])
