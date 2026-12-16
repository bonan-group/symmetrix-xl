"""The staged tiled walk over a device-built graph: the shift-code gate.

The tiled plan's prepared graph is built natively by the periodic builder,
so these tests drive the route with ``neighbor_backend="kokkos"`` and never
prepare a host graph. On CUDA the tiled walk must match the untiled staged
route on the same graph, and it must keep matching after a geometry that
stays inside the skin (the route refreshes positions in the graph it holds)
and after a strained cell (the route rebuilds the graph). Both are compared
with a fresh route evaluated once on the changed frame.

The one-layer executable model of ``test_staged_tiled_walk.py`` resolves to
the ``serial_reference`` source strategy, so the native periodic builder is
never prepared for it and the route refuses the device graph by name
(``test_staged_device_neighbor_graph.py`` pins that refusal); the two-layer
capture model is the only model of that file with a device-built graph.
"""

from __future__ import annotations

import numpy as np
import pytest
from execution_test_utils import require_cuda_backend
from foundation_stage_test_utils import _pipeline_capture_model
from test_staged_device_neighbor_graph import SKIN, _bulk_frames
from test_staged_tiled_walk import _release, _write_model

NAMES = ("energies", "forces", "stress")

# The update and strained-cell gates compare two graphs of the same model, so
# they use the smaller tile: the edge set is split several times over.
TILE_ROWS = 2


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """The parity model: the capture model, whose profile builds a device graph."""

    return _write_model(tmp_path_factory, "two-layer", _pipeline_capture_model())


@pytest.fixture(scope="module")
def periodic_atoms():
    """A dense periodic water box whose edge set a two-row tile splits."""

    atoms, _inside, _strained = _bulk_frames()
    return atoms


class _Route:
    """One staged route and the calculator that owns its evaluator."""

    def __init__(self, calculator):
        self._calculator = calculator

    def evaluate(self, atoms, *, neighbor_backend):
        session = self._calculator._mh0_session_for(
            atoms, neighbor_backend=neighbor_backend
        )
        return _reduced(session.evaluate(atoms, neighbor_backend=neighbor_backend))

    def release(self):
        calculator, self._calculator = self._calculator, None
        calculator.close()
        _release(calculator)


def _staged_calculator(model_path, *, use_tiled_execution):
    from symmetrix import Symmetrix

    return Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=SKIN,
        execution_pipeline="staged",
        use_tiled_execution=use_tiled_execution,
    )


def _tiled_route(model_path, tile_rows):
    """One staged tiled route: the fixed-workspace opt-in at its tile size."""

    calculator = _staged_calculator(model_path, use_tiled_execution=True)
    # The walk runs the evaluator's receiver limit as its tile size, so the
    # limit is pinned to the requested tiling before the graph is prepared.
    calculator.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
        tile_rows
    )
    return _Route(calculator)


def _untiled_route(model_path):
    """The staged reference: one cursor over the same device-built graph."""

    return _Route(_staged_calculator(model_path, use_tiled_execution=False))


def _reduced(result):
    """The three fields ``test_staged_tiled_walk.py::_tiled`` reads."""

    return {
        "energies": np.asarray(result["node_energies"], dtype=float),
        "forces": np.asarray(result["atom_forces"], dtype=float).reshape(-1, 3),
        "stress": np.asarray(result["stress"], dtype=float),
    }


def _frames(atoms):
    """The base cell, one atom inside the skin, and a strained cell."""

    inside = atoms.copy()
    inside.positions[0, 1] += 0.01
    strained = atoms.copy()
    strained.set_cell(atoms.cell + np.diag([0.01, 0.0, 0.0]), scale_atoms=True)
    return atoms, inside, strained


def _assert_matches_fresh_route(again, fresh):
    """Allclose with the tolerance tied to each field's own magnitude."""

    for name in NAMES:
        reference = np.asarray(fresh[name], dtype=float)
        scale = float(np.abs(reference).max()) if reference.size else 0.0
        np.testing.assert_allclose(
            np.asarray(again[name], dtype=float),
            reference,
            rtol=1.0e-5,
            atol=1.0e-5 * scale,
            err_msg=name,
        )


@pytest.mark.parametrize("tile_rows", [2, 8])
def test_tiled_device_walk_matches_untiled_staged_on_cuda(
    model_path, periodic_atoms, tile_rows
):
    require_cuda_backend()
    tiled_route = _tiled_route(model_path, tile_rows)
    untiled_route = _untiled_route(model_path)
    try:
        tiled = tiled_route.evaluate(periodic_atoms, neighbor_backend="kokkos")
        untiled = untiled_route.evaluate(periodic_atoms, neighbor_backend="kokkos")
    finally:
        tiled_route.release()
        untiled_route.release()
    for name in NAMES:
        np.testing.assert_allclose(
            tiled[name], untiled[name], rtol=2.0e-4, atol=5.0e-4, err_msg=name
        )


def test_tiled_device_walk_matches_a_fresh_route_after_a_positions_update_on_cuda(
    model_path, periodic_atoms
):
    require_cuda_backend()
    # atoms moved inside the skin: the route reuses the graph and refreshes positions
    _base, inside, _strained = _frames(periodic_atoms)
    again_route = _tiled_route(model_path, TILE_ROWS)
    try:
        again_route.evaluate(periodic_atoms, neighbor_backend="kokkos")
        again = again_route.evaluate(inside, neighbor_backend="kokkos")
    finally:
        again_route.release()
    fresh_route = _tiled_route(model_path, TILE_ROWS)
    try:
        fresh = fresh_route.evaluate(inside, neighbor_backend="kokkos")
    finally:
        fresh_route.release()
    _assert_matches_fresh_route(again, fresh)


def test_tiled_device_walk_matches_a_fresh_route_after_a_strained_cell_on_cuda(
    model_path, periodic_atoms
):
    require_cuda_backend()
    # a strained cell: the route rebuilds the graph
    _base, _inside, strained = _frames(periodic_atoms)
    again_route = _tiled_route(model_path, TILE_ROWS)
    try:
        again_route.evaluate(periodic_atoms, neighbor_backend="kokkos")
        again = again_route.evaluate(strained, neighbor_backend="kokkos")
    finally:
        again_route.release()
    fresh_route = _tiled_route(model_path, TILE_ROWS)
    try:
        fresh = fresh_route.evaluate(strained, neighbor_backend="kokkos")
    finally:
        fresh_route.release()
    _assert_matches_fresh_route(again, fresh)
