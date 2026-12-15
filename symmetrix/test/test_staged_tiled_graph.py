"""The prepared graph's array extents, read without touching the device.

The staged tiled planner needs the neighbour graph's footprint, so the
evaluator reports one ``extent(0)`` per prepared array: the count is metadata,
no device access, no fence and no allocation. A whole-module host-built graph
allocates every edge-indexed array at the directed edge count.
"""

from __future__ import annotations

import contextlib
import gc
import re

import numpy as np
import pytest
from foundation_stage_test_utils import _calculator
from symmetrix import Symmetrix
from symmetrix import symmetrix as native
from symmetrix.neighbor_graph import build_host_neighbor_graph
from test_staged_tiled_walk import (  # noqa: F401 - named fixtures of this module
    _cursor_inputs,
    _full_retention,
    _init_kokkos,
    _prepare_graph,
    _release,
    dimer_atoms,
    two_layer_path,
)

TILED_RECEIVER_LIMIT = 4

KEYS = {
    "edge_shifts",
    "reference_positions",
    "reference_xyz",
    "displacements",
    "node_types",
    "num_neigh",
    "neigh_indices",
    "neigh_types",
    "edge_receivers",
    "streamed_first_neigh",
    "neighbor_offsets",
    "r1_pair_types",
    "r1_active",
    "r1_spline_intervals",
    "r1_local_coordinates",
    "edge_types",
    "r0_edge_types",
    "neighbor_edges",
    "direct_source_offsets",
    "direct_source_edges",
    "active_neigh_indices",
    "source_rows",
    "source_row_edges",
}


def test_graph_extents_report_every_array(two_layer_path, dimer_atoms):
    calculator = Symmetrix(str(two_layer_path), dtype="float32")
    try:
        evaluator = calculator.evaluator
        evaluator._prepare_factorized_graph(*calculator._mace_inputs(dimer_atoms)[:5])
        extents = dict(evaluator.execution_prepared_graph_extents)
    finally:
        calculator.evaluator = None

    assert set(extents) == KEYS
    # the graph has edges, so the equalities below compare real counts
    assert extents["neigh_indices"] > 0
    # every edge-indexed integer array of a whole-module graph covers each
    # directed edge
    for key in (
        "neigh_indices",
        "neigh_types",
        "edge_receivers",
        "edge_types",
        "r0_edge_types",
        "neighbor_edges",
        "direct_source_edges",
    ):
        assert extents[key] == extents["neigh_indices"]
    assert extents["edge_shifts"] == 0


def _host_graph_layout(path, atoms, *, tiled, prepare_again_whole_module=False):
    """Prepare a host-built graph and read its array extents and plan flag."""

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        if tiled:
            evaluator._set_single_layer_workspace_receiver_limit_for_testing(
                TILED_RECEIVER_LIMIT
            )
            evaluator._set_use_tiled_execution(True)
        _prepare_graph(evaluator, atoms)
        if prepare_again_whole_module:
            evaluator._set_use_tiled_execution(False)
            _prepare_graph(evaluator, atoms)
        return (
            dict(evaluator.execution_prepared_graph_extents),
            evaluator.prepared_graph_staged_tiled,
        )
    finally:
        _release(calculator)


def test_tiled_graph_leaves_out_the_arrays_the_walk_does_not_read(
    two_layer_path, dimer_atoms
):
    extents, staged_tiled = _host_graph_layout(two_layer_path, dimer_atoms, tiled=True)

    for key in (
        "edge_types",
        "r0_edge_types",
        "neighbor_edges",
        "neighbor_offsets",
        "direct_source_edges",
        "direct_source_offsets",
    ):
        assert extents[key] == 0
    edges = extents["neigh_indices"]
    assert edges > 0
    assert extents["neigh_types"] == edges
    assert extents["edge_receivers"] == edges
    assert staged_tiled is True


def test_whole_module_graph_keeps_its_arrays(two_layer_path, dimer_atoms):
    extents, staged_tiled = _host_graph_layout(two_layer_path, dimer_atoms, tiled=False)

    for key in (
        "edge_types",
        "r0_edge_types",
        "neighbor_edges",
        "direct_source_edges",
    ):
        assert extents[key] == extents["neigh_indices"]
    assert staged_tiled is False


def test_a_graph_prepared_again_without_the_tiled_request_restores_the_arrays(
    two_layer_path, dimer_atoms
):
    extents, staged_tiled = _host_graph_layout(
        two_layer_path,
        dimer_atoms,
        tiled=True,
        prepare_again_whole_module=True,
    )

    assert extents["edge_types"] == extents["neigh_indices"]
    assert staged_tiled is False


def test_tiled_device_graph_keeps_shift_codes_not_edge_vectors_on_cuda(
    two_layer_path, dimer_atoms
):
    """A device-built tiled graph stores integer shift codes, not edge vectors.

    The geometry a device-built graph keeps for the walk is the reference
    Cartesian positions plus one integer shift per edge and lattice vector;
    the per-edge displacement vector is derived in the fill kernel. The host
    graph keeps the vectors (``test_tiled_graph_leaves_out_the_arrays_the_walk_does_not_read``
    covers that layout), so the assertion reads the device graph's allocated
    list through the metadata extents.
    """

    from execution_test_utils import require_cuda_backend
    from test_staged_tiled_plan import _periodic_graph_inputs

    require_cuda_backend()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(
            TILED_RECEIVER_LIMIT
        )
        evaluator._set_use_tiled_execution(True)
        evaluator._prepare_periodic_factorized_graph(
            *_periodic_graph_inputs(evaluator, dimer_atoms)
        )
        extents = dict(evaluator.execution_prepared_graph_extents)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()

    assert extents["neigh_indices"] > 0
    assert extents["edge_shifts"] == 3 * extents["neigh_indices"]
    assert extents["reference_xyz"] == 0


GRAPH_KEYS = (
    "edge_shifts",
    "reference_positions",
    "displacements",
    "node_types",
    "num_neigh",
    "neigh_indices",
    "neigh_types",
    "edge_receivers",
    "streamed_first_neigh",
)
EIGHT_BYTE_KEYS = ("reference_positions", "displacements")


def _reported_graph_bytes(evaluator):
    """The prepared graph's allocated bytes, summed off its reported extents."""

    extents = dict(evaluator.execution_prepared_graph_extents)
    return sum(
        extents[key] * (8 if key in EIGHT_BYTE_KEYS else 4) for key in GRAPH_KEYS
    )


def test_tiled_graph_bytes_match_a_device_built_graph_on_cuda(
    two_layer_path, dimer_atoms
):
    """The tiled graph term is the arrays a device-built graph allocates.

    The graph is built by the native periodic preparation the device layout
    test uses. The one-tile arrangement is kept from the earlier equality:
    the graph's own arrays are allocated at the candidate's counts whatever
    the tile, so the term a plan admission adds is exactly the bytes the
    preparation's extents report.
    """

    from execution_test_utils import require_cuda_backend
    from test_staged_tiled_plan import _periodic_graph_inputs

    require_cuda_backend()
    tile_rows = len(dimer_atoms)
    _init_kokkos()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        inputs = _periodic_graph_inputs(evaluator, dimer_atoms)
        evaluator._prepare_periodic_factorized_graph(*inputs)
        evaluator._prepare_prepared_factorized_positions(inputs[1])
        empty = np.empty(0, dtype=np.float64)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator, empty, empty, tile_rows, float(dimer_atoms.get_volume())
        )
        extents = dict(evaluator.execution_prepared_graph_extents)
        graph_bytes = evaluator.foundation_pipeline_tiled_graph_bytes(
            int(extents["num_neigh"]), int(extents["neigh_indices"]), True
        )
        reported_bytes = _reported_graph_bytes(evaluator)
    finally:
        calculator.evaluator = None
        del calculator
        gc.collect()
    assert graph_bytes == reported_bytes
    # the device graph keeps the shift codes, and they are part of the term
    assert extents["edge_shifts"] == 3 * extents["neigh_indices"]


MESSAGE = (
    "the prepared graph was built for the staged tiled walk and carries no "
    "whole-module edge tables; evaluate through the staged tiled walk, or "
    "clear use_tiled_execution and prepare the graph again"
)


@contextlib.contextmanager
def _tiled_evaluator(path, atoms):
    """A prepared staged tiled graph whose evaluator stays alive."""

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(
            TILED_RECEIVER_LIMIT
        )
        evaluator._set_use_tiled_execution(True)
        _prepare_graph(evaluator, atoms)
        yield evaluator
    finally:
        _release(calculator)


def _whole_module_arguments(evaluator, atoms):
    """The whole-module entry arrays for the graph ``_prepare_graph`` builds."""

    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    vectors = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    return (
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
        np.asarray(vectors, dtype=np.float64).reshape(-1),
        np.asarray(np.linalg.norm(vectors, axis=1), dtype=np.float64),
    )


def _compute_node_energies_forces(evaluator, atoms, graph_token):
    evaluator.compute_node_energies_forces(
        *_whole_module_arguments(evaluator, atoms), graph_token
    )


def _compute_node_energies_forces_field(evaluator, atoms, graph_token):
    # The binding carries no graph token: the field entry refuses by name for
    # the staged tiled graph before it reads the field.
    del graph_token
    arguments = _whole_module_arguments(evaluator, atoms)
    evaluator.compute_node_energies_forces_field(
        *arguments, np.zeros(3 * arguments[0], dtype=np.float64)
    )


def _begin_foundation_distributed_evaluation(evaluator, atoms, graph_token):
    xyz, radii = _cursor_inputs(evaluator, atoms)
    native.begin_foundation_distributed_evaluation_for_testing(
        evaluator, xyz, radii, graph_token
    )


ENTRY_CALLS = {
    "compute_node_energies_forces": _compute_node_energies_forces,
    "compute_node_energies_forces_field": _compute_node_energies_forces_field,
    "begin_foundation_distributed_evaluation": (
        _begin_foundation_distributed_evaluation
    ),
}


@pytest.mark.parametrize("entry", sorted(ENTRY_CALLS))
def test_whole_module_evaluation_on_a_tiled_graph_is_refused_by_name(
    two_layer_path, dimer_atoms, entry
):
    with _tiled_evaluator(two_layer_path, dimer_atoms) as evaluator:
        graph_token = evaluator.factorized_graph_generation
        assert graph_token != 0
        # Clearing the opt-in invalidates the graph but leaves the staged
        # tiled flag: the last preparation ran under the tiled plan.
        evaluator._set_use_tiled_execution(False)
        with pytest.raises(ValueError, match=re.escape(MESSAGE)):
            ENTRY_CALLS[entry](evaluator, dimer_atoms, graph_token)


def test_whole_module_evaluation_succeeds_once_the_graph_is_prepared_again(
    two_layer_path, dimer_atoms
):
    with _tiled_evaluator(two_layer_path, dimer_atoms) as evaluator:
        evaluator._set_use_tiled_execution(False)
        _prepare_graph(evaluator, dimer_atoms)
        assert evaluator.prepared_graph_staged_tiled is False
        ENTRY_CALLS["compute_node_energies_forces"](
            evaluator, dimer_atoms, evaluator.factorized_graph_generation
        )
