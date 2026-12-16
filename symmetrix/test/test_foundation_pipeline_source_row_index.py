"""The evaluator's source-row index over the staged compact stream.

The deterministic staged route consumes the index this module pins: the
evaluator prepares, once per graph in the same guarded preparation that
fills ``source_rows``, a CSR over the compact stream by source row — row
offsets plus, within each row, the compact edges in ascending index order,
an order that depends only on the graph, not on thread scheduling.  The
index is built only when a deterministic reverse variant is loaded (the
``execution_deterministic`` selection), so a session without the switch
carries no index and the read-back refuses by name.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from foundation_stage_test_utils import _pipeline_capture_model, _water_atoms
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_alchemical_native import _strong_model

from symmetrix import Symmetrix
from symmetrix.mace_alchemical import AlchemicalConfig

PROPERTIES = ["energy", "forces", "stress"]


def _assert_source_row_index(index):
    """The CSR contract: membership, offsets, and ascending edge order."""

    nodes = int(index["nodes"])
    edges = int(index["edges"])
    offsets = np.asarray(index["source_row_offsets"])
    row_edges = np.asarray(index["source_row_edges"])
    source_rows = np.asarray(index["source_rows"])

    assert offsets.shape == (nodes + 1,)
    assert row_edges.shape == (edges,)
    assert source_rows.shape == (edges,)
    assert offsets[0] == 0
    assert offsets[-1] == edges

    # Every compact edge is listed exactly once.
    assert np.array_equal(np.sort(row_edges), np.arange(edges))

    # The offsets are the exclusive prefix of the per-source-row counts.
    counts = np.bincount(source_rows, minlength=nodes)
    assert counts.sum() == edges
    assert np.array_equal(np.diff(offsets), counts)

    # Within each row the edge indices ascend, and every listed edge's
    # source row is the row that lists it.
    for row in range(nodes):
        segment = row_edges[offsets[row] : offsets[row + 1]]
        assert np.all(np.diff(segment) > 0), f"row {row} is not ascending"
        assert np.all(
            source_rows[segment] == row
        ), f"row {row} lists an edge of another source row"


# The conftest's matrix compaction keeps only the first parametrize id (the
# two-layer graph) under the default profile; the single-layer graph runs
# under ``-m extended``.  The ids name the graph shape they vary, not a
# backend, so the conftest's marker keywords stay markers.
@pytest.mark.parametrize("graph", ["two-layer", "single-layer"])
def test_source_row_index_covers_the_prepared_graph(graph, tmp_path):
    """The index lists each source row's compact edges in ascending order.

    Both graphs carry the deterministic switch: the two-layer model loads
    both deterministic reverse variants and the single-layer model names no
    ``r1_reverse`` stage so it loads the deterministic ``r0_reverse`` —
    either selection builds the index the CSR contract below pins.
    """

    if graph == "two-layer":
        model = _pipeline_capture_model()
    else:
        model = _executable_single_layer_model()
    path = tmp_path / f"{graph}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    calculator = Symmetrix(
        str(path),
        dtype="float32",
        execution_pipeline="staged",
        execution_deterministic=True,
    )
    atoms = _water_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        _assert_source_row_index(
            calculator.evaluator._foundation_pipeline_source_row_index_for_testing()
        )
    finally:
        calculator.evaluator = None


def test_source_row_index_reads_back_after_the_alchemical_staged_walk(tmp_path):
    """The index reads back from the evaluator after one staged evaluation.

    On a device backend the compact stream is born on the device with no
    host copy, so this read-back through the testing accessor is the device
    case: it exercises the device-to-host mirror of the prepared index
    after a completed walk of the alchemical staged case.
    """

    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    strong = tmp_path / "strong.json"
    _strong_model(capture, strong)
    calculator = Symmetrix(
        str(strong),
        dtype="float32",
        execution_pipeline="staged",
        execution_deterministic=True,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=(0.35, 0.65)),
    )
    atoms = _water_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        _assert_source_row_index(
            calculator.evaluator._foundation_pipeline_source_row_index_for_testing()
        )
    finally:
        calculator.evaluator = None


def test_source_row_index_is_not_built_without_the_deterministic_switch(tmp_path):
    """A staged session without the switch builds no index.

    The index exists for the deterministic route, so the default session
    allocates and reports exactly what it allocated before the
    deterministic branch: both index views stay empty and the read-back
    refuses by name.
    """

    capture = tmp_path / "two.json"
    capture.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    calculator = Symmetrix(str(capture), dtype="float32", execution_pipeline="staged")
    atoms = _water_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        assert calculator.staged_stage_variants["r1_reverse"] != "deterministic"
        with pytest.raises(RuntimeError, match="source-row index is unavailable"):
            calculator.evaluator._foundation_pipeline_source_row_index_for_testing()
    finally:
        calculator.evaluator = None


# A partial-receiver prepared graph (the distributed single-layer route):
# the receivers are a subset of the feature nodes, and a source outside the
# receiver set is a ghost feature -- it owns no row (node_to_row == -1), so
# its incoming edges are not row-owned. The full graph runs first so the
# workspace retains a row capacity above the partial graph's receiver
# count: the index must cover the rows its offsets view describes on every
# graph, not only the rows the current graph owns. The session carries the
# deterministic overlay (the native route's spelling of the switch: the
# same variant map, so the single-layer model loads only the deterministic
# ``r0_reverse``), which is the selection that builds the index.
def test_source_row_index_lists_row_owned_edges_on_a_partial_receiver_graph(
    tmp_path,
):
    """A partial-receiver graph's index lists only row-owned sources.

    Each receiver row that exists lists its node's incoming compact edges
    in ascending order, exactly as many as the graph sources for it; an
    edge whose source owns no row (a ghost feature) is not listed and
    leaves no range behind; the rows past the receiver count are empty;
    the sum of the row ranges is the number of compact edges whose source
    owns a row. The expected counts and memberships are derived from the
    graph this test prepares, independently of the compact stream's
    within-row order.
    """

    from test_staged_distributed_native import (
        _calculator,
        _lattice_atoms,
        _node_types,
        _run_staged,
    )
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    path = tmp_path / "single-layer.json"
    path.write_text(json.dumps(_executable_single_layer_model(), separators=(",", ":")))
    atoms = _lattice_atoms()
    # Sites 0 and 7 are the ghosts of this receiver set: each sources six
    # compact edges (three receiver rows, twice per row) and owns no row.
    receivers = np.asarray([1, 2, 3, 4, 5, 6], dtype=np.int32)
    calculator = _calculator(
        str(path),
        stage_variants={"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    try:
        evaluator = calculator.evaluator
        graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
        node_types = _node_types(evaluator, atoms)
        # The full graph first: the retained workspace capacity (8 rows)
        # exceeds the partial graph's receiver count (6), the shape the
        # index build could not serve before the fix.
        _run_staged(evaluator, atoms, graph, node_types, None)
        partial = _run_staged(evaluator, atoms, graph, node_types, receivers)
        assert partial["forces"].shape == (len(atoms), 3)
        index = evaluator._foundation_pipeline_source_row_index_for_testing()

        # The row-owned incoming edge counts, derived from the prepared
        # graph (order-independent): a receiver row's node sources the
        # partial graph's candidate edges, and a ghost feature owns no row.
        partial_edges = np.flatnonzero(np.isin(graph.receivers, receivers))
        sources = np.asarray(graph.sources[partial_edges], dtype=np.int64)
        total_edges = int(sources.shape[0])
        row_owned = int(np.isin(sources, receivers).sum())
        ghost_owned = total_edges - row_owned
        row_counts = np.asarray(
            [int((sources == feature).sum()) for feature in receivers],
            dtype=np.int64,
        )
        # 36 compact edges over six receiver rows; the two ghosts source 12.
        assert total_edges == 36
        assert row_owned == 24
        assert ghost_owned == 12

        nodes = int(index["nodes"])
        offsets = np.asarray(index["source_row_offsets"])
        row_edges = np.asarray(index["source_row_edges"])
        visible = np.asarray(index["source_rows"])
        rows = int(receivers.shape[0])

        # The offsets view describes the retained workspace rows (8), and
        # the index covers them all: the six real receiver rows plus the
        # two retained-capacity rows, which stay empty.
        assert nodes == len(atoms) == 8
        assert rows == 6
        assert offsets.shape == (nodes + 1,)
        assert offsets[0] == 0
        counts = np.diff(offsets)
        assert np.all(counts >= 0)
        assert np.all(counts[rows:] == 0)
        # The offsets are the exclusive prefix of the per-source-row
        # counts.
        assert np.array_equal(counts[:rows], row_counts)
        assert offsets[-1] == row_owned

        # The rows that exist hold the CSR contract: the listed edges are
        # distinct compact edges, each row's segment ascends, and the sum
        # of the row ranges is the number of compact edges whose source
        # owns a row.
        assert row_edges.shape == (row_owned,)
        assert np.array_equal(np.sort(row_edges), np.unique(row_edges))
        assert row_edges.min() >= 0 and row_edges.max() < total_edges
        for row in range(rows):
            segment = row_edges[offsets[row] : offsets[row + 1]]
            assert np.all(np.diff(segment) > 0), f"row {row} is not ascending"
        assert int(counts[:rows].sum()) == row_owned

        # The read-back's source-row prefix (the first `listed` entries of
        # the per-compact-edge source rows) cross-checks membership where
        # it can see: every listed edge it covers carries the source row
        # of the row that lists it, and a ghost feature's row range is
        # empty -- its edges are listed under no row.
        listed_rows = np.repeat(np.arange(rows), row_counts)
        covered = row_edges < visible.shape[0]
        assert int(covered.sum()) > 0
        assert np.array_equal(visible[row_edges[covered]], listed_rows[covered])
        ghost_positions = np.flatnonzero(visible < 0)
        assert not np.isin(row_edges, ghost_positions).any()
    finally:
        calculator.evaluator = None
