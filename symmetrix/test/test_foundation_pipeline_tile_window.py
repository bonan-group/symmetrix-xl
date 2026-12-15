"""The staged packet's tile window: window and slab fields, refusals, bounded walks.

The staged packet carries a window (``row_begin``, ``row_count``,
``edge_begin``, ``edge_count``) and a slab origin (``slab_row_begin``,
``slab_rows``, ``slab_edge_begin``): every stage body derives its bounds
from the window and localizes by the slab, a full window is the untiled
walk, and the type-grouped row tiles of the
prepared graph drive per-tile walks whose assembled fields reproduce the
untiled result. The window is data in the packet, validated when the packet
is built.
"""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest
from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _water_atoms,
    _wide_dimer_atoms,
)
from symmetrix import symmetrix as native

# The parity set carries one reverse output (h1_adj, the single-writer
# adjoint of the per-tile r1_reverse) so a reverse that writes the wrong
# elements cannot hide behind forward-field parity.
PARITY_FIELDS = ("a0", "m0", "phi1", "a1", "m1", "node_energies", "h1_adj")


def _init_kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()


@pytest.fixture(scope="module")
def capture_model(tmp_path_factory):
    """The integrated two-layer capture model on disk."""

    output = tmp_path_factory.mktemp("tile-window-model") / "compact.json"
    output.write_text(
        json.dumps(_pipeline_capture_model(), separators=(",", ":")),
        encoding="utf-8",
    )
    return output


def _prepare_graph(evaluator, atoms):
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    evaluator._prepare_factorized_graph(
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
    )


def _cursor(evaluator, atoms):
    from symmetrix.neighbor_graph import build_host_neighbor_graph

    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    return native._make_foundation_pipeline_cursor(
        evaluator,
        np.asarray(xyz, dtype=np.float64).reshape(-1),
        np.asarray(np.linalg.norm(xyz, axis=1), dtype=np.float64),
        None,
    )


class _CapturedGraph:
    """The evaluator of one captured staged evaluation.

    The finalizer clears ``evaluator`` before releasing the calculator, so
    no session-level retention of the fixture value can keep a live native
    evaluator past Kokkos finalization.
    """

    def __init__(self, evaluator):
        self.evaluator = evaluator


@pytest.fixture(scope="module")
def capture_graph(capture_model):
    """A staged float32 evaluator with one captured (prepared and run) graph."""

    _init_kokkos()
    calculator = _calculator(capture_model)
    atoms = _water_atoms()
    graph = None
    cursor = None
    try:
        evaluator = calculator.evaluator
        _prepare_graph(evaluator, atoms)
        cursor = _cursor(evaluator, atoms)
        cursor.run_all()
        cursor.reduce_results(float(atoms.get_volume()))
        del cursor
        graph = _CapturedGraph(evaluator)
        yield graph
    finally:
        if graph is not None:
            graph.evaluator = None
        calculator.evaluator = None
        del calculator
        gc.collect()


def build_packet(capture_graph, window=None, attach_receiver_offsets=True):
    """Build the staged launch packet over the captured graph.

    ``window=None`` is the full window: every row and every active compact
    edge. A four-item window is ``(row_begin, row_count, edge_begin,
    edge_count)``; it is validated when the packet is built.
    ``attach_receiver_offsets=False`` models a mirrorless producer, which
    the packet build refuses by name for a declared window.
    """

    return native.foundation_pipeline_packet_for_testing(
        capture_graph.evaluator,
        window=window,
        attach_receiver_offsets=attach_receiver_offsets,
    )


def test_packet_carries_a_window_and_refuses_bad_ones(capture_graph):
    full = build_packet(capture_graph)
    assert (full.row_begin, full.row_count, full.edge_begin, full.edge_count) == (
        0,
        full.nodes,
        0,
        full.active_edges,
    )
    # A row-prefix window with exactly the receiver range of those rows.
    offsets = np.asarray(full.receiver_offsets, dtype=np.int64)
    prefix_rows = min(2, full.nodes)
    prefix = build_packet(
        capture_graph,
        window=(0, prefix_rows, int(offsets[0]), int(offsets[prefix_rows])),
    )
    assert (prefix.row_begin, prefix.row_count) == (0, prefix_rows)
    assert (prefix.edge_begin, prefix.edge_count) == (
        int(offsets[0]),
        int(offsets[prefix_rows] - offsets[0]),
    )
    for bad, text in (
        ((0, full.nodes + 1, 0, full.active_edges), "rows exceed"),
        ((0, 2, 0, full.active_edges + 1), "edges exceed"),
        ((1, full.nodes - 1, 0, full.active_edges), "edges reach outside their rows"),
    ):
        with pytest.raises(ValueError, match=text):
            build_packet(capture_graph, window=bad)
    # A producer with no host receiver-offset mirror cannot declare a
    # window: the packet build refuses it by name.
    with pytest.raises(ValueError, match="requires the graph receiver offsets"):
        build_packet(
            capture_graph,
            window=(0, prefix_rows, int(offsets[0]), int(offsets[prefix_rows])),
            attach_receiver_offsets=False,
        )


def test_packet_window_edges_must_be_exactly_the_edges_of_their_rows(
    capture_graph,
):
    full = build_packet(capture_graph)
    offsets = np.asarray(full.receiver_offsets, dtype=np.int64)
    rows = min(2, full.nodes)
    first = int(offsets[0])
    last = int(offsets[rows])
    # The flat-plane R0/R1 bodies walk each window row's full edge range,
    # so an edge window that is a strict subset of its rows' edges would
    # be written outside its declaration: the contract is equality, for a
    # partial row window and for a full-row window with an edge subset
    # (the same defect) alike.
    cases = []
    if last > first:
        cases.append((0, rows, first + 1, last - first - 1))
    if full.active_edges > 1:
        cases.append((0, full.nodes, 0, full.active_edges - 1))
    for window in cases:
        with pytest.raises(ValueError, match="exactly the edges of their rows"):
            build_packet(capture_graph, window=window)


def test_packet_refuses_an_empty_window_by_name(capture_graph):
    # An empty window is not a walk: refusing it at the packet build keeps
    # both the device launch's zero-row grid (an unnamed
    # invalid-configuration error) and the silent host no-op unreachable.
    with pytest.raises(ValueError, match="tile window rows must not be empty"):
        build_packet(capture_graph, window=(0, 0, 0, 0))


# ---------------------------------------------------------------------------
# Task 2: every rendered stage body is bounded by the packet window
# ---------------------------------------------------------------------------

WALK_SNAPSHOT_PLAN = (
    ("r0_forward", ("phi0",)),
    ("gemm_r0_forward", ("a0",)),
    ("m0_forward", ("m0",)),
    ("gemm_h1_forward", ("h1",)),
    ("r1_forward", ("phi1",)),
    ("gemm_a1_forward", ("a1",)),
    ("m1_forward", ("m1",)),
    ("readout", ("m1_adj", "m0_scalar_adj")),
    ("m1_reverse", ("a1_adj", "density_dot1")),
    ("r1_reverse", ("h1_adj",)),
    ("m0_reverse", ("a0_adj", "density_dot0")),
    (
        "finalize",
        ("phi0_adj", "phi1_adj", "m0_adj", "directed_forces", "node_energies"),
    ),
)

# One entry per rendered stage, in route order: the transition that runs
# immediately before it and its row-indexed output slabs. Every element of
# such a slab belongs to exactly one row (extent // nodes per row), the stage
# is the slab's only writer, and it assigns (never accumulates), so a
# windowed run leaves every element of the rows outside the window
# NaN-poisoned. The M reverse stages' adjoint outputs live on the reuse
# policy's paired primal storage (finite from the full-window prefix), so
# their row loops are pinned through the density-dot outputs the same loop
# writes.
#
# The R stages accumulate directed forces edge by edge on top of earlier
# writers, so their edge contract compares the slab outside the window's
# edges against the pre-stage baseline; the readout's node-energy
# accumulation follows its row loop the same way.
STAGE_WINDOW_RUNS = {
    "r0_forward": ("zbl", ("phi0",)),
    "m0_forward": ("gemm_r0_forward", ("m0",)),
    "r1_forward": ("gemm_h1_forward", ("phi1",)),
    "m1_forward": ("gemm_a1_forward", ("m1",)),
    "readout": ("m1_forward", ("m1_adj", "m0_scalar_adj")),
    "m1_reverse": ("reverse_begin", ("density_dot1",)),
    "r1_reverse": ("gemm_a1_reverse", ()),
    "m0_reverse": ("gemm_h1_reverse", ("density_dot0",)),
    "r0_reverse": ("gemm_r0_reverse", ()),
}
EDGE_BASELINE_STAGES = ("r1_reverse", "r0_reverse")


@pytest.fixture(scope="module")
def atoms():
    return _water_atoms()


def _walk_state(evaluator, atoms):
    """One full poisoned walk; each state field copied while still valid.

    The staged route defaults to adjoint reuse, where the reverse pass
    rebinds primal storage, so every field is read at a checkpoint that
    precedes its rebind. The poison makes the comparison catch a windowed
    walk that writes less than the untiled one, not only one that writes
    more.
    """

    cursor = _cursor(evaluator, atoms)
    cursor._poison_dynamic_outputs_for_testing()
    fields = {}
    for checkpoint, names in WALK_SNAPSHOT_PLAN:
        cursor.run_until(checkpoint)
        for name in names:
            fields[name] = np.array(cursor._state_field(name), copy=True)
    cursor.reduce_results(float(atoms.get_volume()))
    return fields


def _device_backend():
    """Whether the default route runs on the CUDA execution space."""

    _init_kokkos()
    return native._kokkos_default_execution_space() == "Cuda"


def _assert_state_equal(actual, expected, name):
    """Compare one walk-state field, tolerating the device force fold.

    Every field is bitwise repeatable on the host.  The device default
    route accumulates directed forces in a non-fixed order (measured at
    most 2.2e-16 absolute), and the deterministic switch is refused on a
    windowed session, so bitwise equality of forces is a host property;
    every other field is bitwise on both backends.
    """

    if name == "directed_forces" and _device_backend():
        np.testing.assert_allclose(
            actual, expected, rtol=1e-5, atol=1e-14, err_msg=name
        )
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def _assert_walk_equal(actual, expected):
    """Compare two walk-state dicts field by field."""

    for name in expected:
        _assert_state_equal(actual[name], expected[name], name)


def test_one_tile_window_is_bitwise_the_untiled_walk(capture_graph, atoms):
    evaluator = capture_graph.evaluator
    default = _walk_state(evaluator, atoms)
    packet = build_packet(capture_graph)
    full = (
        packet.row_begin,
        packet.row_count,
        packet.edge_begin,
        packet.edge_count,
    )
    native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=full)
    try:
        tiled = _walk_state(evaluator, atoms)
    finally:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)
    _assert_walk_equal(tiled, default)


def test_tile_window_is_one_shot_across_evaluations(capture_graph, atoms):
    evaluator = capture_graph.evaluator
    reference = _walk_state(evaluator, atoms)
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    rows = max(1, packet.nodes - 1)
    window = (0, rows, int(offsets[0]), int(offsets[rows]) - int(offsets[0]))
    native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=window)
    # The one evaluation that carries the window. No restore follows: the
    # setter's contract is one-shot, so the window dies with this
    # evaluation and the next runs the full window again.
    _walk_state(evaluator, atoms)
    second = _walk_state(evaluator, atoms)
    _assert_walk_equal(second, reference)


def _assert_stages_respect_window(capture_graph, atoms, window):
    """Every rendered stage writes only its window's rows and edges.

    The window's rows outside the stage stay NaN-poisoned, the edge-indexed
    directed forces outside the window's edges keep their pre-stage
    baseline, and the readout's node energies keep their baseline outside
    the window's rows.
    """

    evaluator = capture_graph.evaluator
    packet = build_packet(capture_graph)
    row_begin, row_count = window[0], window[1]
    row_end = row_begin + row_count
    edge_begin = window[2]
    edge_end = edge_begin + window[3]
    force_lo = 3 * edge_begin
    force_hi = 3 * edge_end
    try:
        for checkpoint, (previous, row_fields) in STAGE_WINDOW_RUNS.items():
            # Every transition before the stage runs on the full window, so
            # the stage's inputs are finite: R1 reads h1 at the source rows
            # of its receiver's edges, which reach outside the row window,
            # and the layer-by-layer tile walk of Task 3 keeps the same
            # invariant (earlier layers complete before a tile's stage).
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=None
            )
            cursor = _cursor(evaluator, atoms)
            cursor._poison_dynamic_outputs_for_testing()
            cursor.run_until(previous)
            force_baseline = node_baseline = row_to_node = None
            if checkpoint in EDGE_BASELINE_STAGES:
                force_baseline = np.array(
                    cursor._state_field("directed_forces"), copy=True
                )
            if checkpoint == "readout":
                node_baseline = np.array(
                    cursor._state_field("node_energies"), copy=True
                )
                row_to_node = np.asarray(cursor._state_field("row_to_node"))
            # The stage itself runs on the partial window.
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=window
            )
            cursor.run_until(checkpoint)
            for name in row_fields:
                field = np.asarray(cursor._state_field(name))
                window_elements = row_count * (field.size // packet.nodes)
                finite = int(np.count_nonzero(np.isfinite(field)))
                assert finite == window_elements, (
                    f"{checkpoint}/{name}: {finite} finite elements outside"
                    f" the {window_elements} the window rows own"
                )

            if checkpoint in EDGE_BASELINE_STAGES:
                after = np.asarray(cursor._state_field("directed_forces"))
                np.testing.assert_array_equal(
                    after[:force_lo], force_baseline[:force_lo], err_msg=checkpoint
                )
                np.testing.assert_array_equal(
                    after[force_hi:], force_baseline[force_hi:], err_msg=checkpoint
                )
            if checkpoint == "readout":
                after = np.asarray(cursor._state_field("node_energies"))
                outside = np.sort(
                    np.concatenate((row_to_node[:row_begin], row_to_node[row_end:]))
                )
                np.testing.assert_array_equal(
                    after[outside],
                    node_baseline[outside],
                    err_msg="node_energies",
                )
    finally:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)


def test_every_stage_respects_a_partial_window(capture_graph, atoms):
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    # The last row stays outside the window; the edge window is exactly the
    # compact edge range of the window rows.
    rows = max(1, packet.nodes - 1)
    window = (0, rows, int(offsets[0]), int(offsets[rows]) - int(offsets[0]))
    _assert_stages_respect_window(capture_graph, atoms, window)


def test_every_stage_respects_a_suffix_window(capture_graph, atoms):
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    # The first row stays outside the window, so the window's row_begin is
    # above zero: boundedness is pinned for interior windows, not only for
    # row-prefix windows.
    begin = 1
    rows = packet.nodes - begin
    window = (
        begin,
        rows,
        int(offsets[begin]),
        int(offsets[begin + rows]) - int(offsets[begin]),
    )
    _assert_stages_respect_window(capture_graph, atoms, window)


def test_windowed_walk_matches_the_reference_on_window_rows(capture_graph, atoms):
    """A declared window reproduces the reference walk's values.

    The boundedness cells above pin that a windowed stage writes nothing
    outside its window; this cell pins that what it does write is the
    reference's arithmetic. The skeleton is the same one (the prefix before
    the stage runs on the full window, so every stage input is finite — the
    layer invariant the tile walk keeps), the stage runs on an interior
    window whose row and edge origins are both above zero, and the finite
    elements its run wrote — exactly the window rows' elements the
    boundedness twin counts — match the reference walk bitwise.
    ``h1_adj`` is excluded: the windowed ``r1_reverse`` accumulates only the
    window's edges, so its slices hold partial sums the reference walk never
    shows.
    """

    evaluator = capture_graph.evaluator
    reference = _walk_state(evaluator, atoms)
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    # The first row stays outside the window, so both origins are above
    # zero: the windowed stage must address the whole-graph stream at
    # global positions, exactly the seam the suffix-window cell pins for
    # boundedness.
    begin = 1
    rows = packet.nodes - begin
    window = (
        begin,
        rows,
        int(offsets[begin]),
        int(offsets[begin + rows]) - int(offsets[begin]),
    )
    try:
        for checkpoint, (previous, row_fields) in STAGE_WINDOW_RUNS.items():
            if not row_fields:
                continue
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=None
            )
            cursor = _cursor(evaluator, atoms)
            cursor._poison_dynamic_outputs_for_testing()
            cursor.run_until(previous)
            native.foundation_pipeline_set_tile_window_for_testing(
                evaluator, window=window
            )
            cursor.run_until(checkpoint)
            for name in row_fields:
                if name == "h1_adj":
                    continue
                field = np.asarray(cursor._state_field(name))
                written = np.isfinite(field)
                _assert_state_equal(
                    field[written],
                    reference[name][written],
                    f"{checkpoint}/{name}",
                )
    finally:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)


# ---------------------------------------------------------------------------
# Task 3: per-tile views and parity of several tiles
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dimer_atoms():
    return _wide_dimer_atoms()


@pytest.fixture(scope="module")
def capture_dimer_graph(capture_model):
    """A staged float32 evaluator with one captured wide-dimer graph.

    The dimer carries six receiver rows, so every tile_rows value the
    parity test parametrizes (2, 3, 5) splits the walk over several tiles
    while the type-grouped row order keeps some tiles type-pure and makes
    others straddle a type boundary.
    """

    _init_kokkos()
    calculator = _calculator(capture_model)
    atoms = _wide_dimer_atoms()
    graph = None
    try:
        evaluator = calculator.evaluator
        _prepare_graph(evaluator, atoms)
        cursor = _cursor(evaluator, atoms)
        cursor.run_all()
        cursor.reduce_results(float(atoms.get_volume()))
        del cursor
        graph = _CapturedGraph(evaluator)
        yield graph
    finally:
        if graph is not None:
            graph.evaluator = None
        calculator.evaluator = None
        del calculator
        gc.collect()


# What the per-tile walk assembles, keyed by the checkpoint that owns the
# field. The rendered stages contribute their tile rows; the readout
# contributes its tile nodes, because node energies accumulate once per
# node; the whole-graph GEMM transitions contribute their outputs once;
# the r1_reverse adjoint accumulates across tiles, because reverse_begin
# zeroes h1_adj and each tile's fresh walk rebuilds the full prefix, so
# the per-tile fields sum to the assembled adjoint. Every other
# checkpoint still runs — per tile for stages, once for transitions —
# without capture.
TILE_WALK_CAPTURE = {
    "m0_forward": ("rows", ("m0",)),
    "r1_forward": ("rows", ("phi1",)),
    "m1_forward": ("rows", ("m1",)),
    "readout": ("nodes", ("node_energies",)),
    "gemm_r0_forward": ("full", ("a0",)),
    "gemm_a1_forward": ("full", ("a1",)),
    "r1_reverse": ("adj", ("h1_adj",)),
}


def _assert_close(actual, desired, *, rtol, atol, err_msg):
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, err_msg=err_msg)


def _walk_tiles(capture_graph, atoms, tile_rows):
    """The per-tile walk: every stage per tile, fields assembled in row order.

    Every transition and every earlier stage before a stage run on the
    full window — the layer invariant the partial-window test models:
    per-layer GEMMs stay whole-graph and R1 reads h1 at source rows
    outside the tile's rows — then the stage runs once per tile on the
    tile's window. Each tile's contributions are captured immediately,
    before any later stage can rebind the storage: a row's elements are
    strided through the l-major slabs, so a stage's rows are taken as the
    finite elements its tile run wrote, while the readout's node energies
    accumulate per node and each node is assembled from the tile that
    owns its row, resolved through the tile's per-tile node_to_row view.
    """

    evaluator = capture_graph.evaluator
    tiles = native.foundation_pipeline_tiles_for_testing(evaluator, tile_rows)
    assembled = {}
    try:
        for checkpoint, _names in WALK_SNAPSHOT_PLAN:
            mode, names = TILE_WALK_CAPTURE.get(checkpoint, (None, ()))
            if checkpoint in STAGE_WINDOW_RUNS:
                previous = STAGE_WINDOW_RUNS[checkpoint][0]
                for tile in tiles:
                    window = (
                        tile.row_begin,
                        tile.row_count,
                        tile.edge_begin,
                        tile.edge_count,
                    )
                    native.foundation_pipeline_set_tile_window_for_testing(
                        evaluator, window=None
                    )
                    cursor = _cursor(evaluator, atoms)
                    cursor._poison_dynamic_outputs_for_testing()
                    cursor.run_until(previous)
                    native.foundation_pipeline_set_tile_window_for_testing(
                        evaluator, window=window
                    )
                    cursor.run_until(checkpoint)
                    if mode == "nodes":
                        owned = np.asarray(tile.node_to_row) >= 0
                        for name in names:
                            field = np.asarray(cursor._state_field(name))
                            if name not in assembled:
                                assembled[name] = np.full(field.shape, np.nan)
                            assembled[name][owned] = field[owned]
                    elif mode == "rows":
                        # A row's elements are strided through the l-major
                        # slabs, so the assembly takes the finite elements
                        # the tile's stage wrote: the partial-window test
                        # pins that exactly the window rows' elements turn
                        # finite and the rest stay NaN-poisoned.
                        for name in names:
                            field = np.asarray(cursor._state_field(name))
                            if name not in assembled:
                                assembled[name] = np.full(field.shape, np.nan)
                            written = np.isfinite(field)
                            assembled[name][written] = field[written]
                    elif mode == "adj":
                        # Each tile's walk re-runs the full prefix from a
                        # fresh cursor, so its h1_adj starts from the
                        # reverse_begin zeroing and holds exactly that
                        # tile's scatter: summing the per-tile fields
                        # assembles the adjoint.
                        for name in names:
                            field = np.asarray(cursor._state_field(name))
                            if name not in assembled:
                                assembled[name] = np.zeros(
                                    field.shape, dtype=field.dtype
                                )
                            assembled[name] = assembled[name] + field
            else:
                # A whole-graph transition (or the finalize): once, on the
                # full window.
                native.foundation_pipeline_set_tile_window_for_testing(
                    evaluator, window=None
                )
                cursor = _cursor(evaluator, atoms)
                cursor._poison_dynamic_outputs_for_testing()
                cursor.run_until(checkpoint)
                if mode == "full":
                    for name in names:
                        assembled[name] = np.array(cursor._state_field(name), copy=True)
                if checkpoint == "finalize":
                    cursor.reduce_results(float(atoms.get_volume()))
    finally:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)
    return assembled


# The conftest's matrix compaction marks every parametrization of a
# function after the first extended, so the default profile runs only the
# 2-tile case here; run `pytest -m extended` for the 3- and 5-tile cases.
@pytest.mark.parametrize("tile_rows", [2, 3, 5])
def test_several_tiles_match_the_untiled_walk(
    capture_dimer_graph, dimer_atoms, tile_rows
):
    reference = _walk_state(capture_dimer_graph.evaluator, dimer_atoms)
    assembled = _walk_tiles(capture_dimer_graph, dimer_atoms, tile_rows)
    for field in PARITY_FIELDS:
        _assert_close(
            assembled[field],
            reference[field],
            rtol=1e-5,
            atol=1e-6,
            err_msg=field,
        )


# ---------------------------------------------------------------------------
# A walk abandoned before the finalize leaves no pending window
# ---------------------------------------------------------------------------


def _cursor_inputs(evaluator, atoms):
    """The per-candidate-edge xyz/radii vectors the native entries take."""

    from symmetrix.neighbor_graph import build_host_neighbor_graph

    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    return (
        np.asarray(xyz, dtype=np.float64).reshape(-1),
        np.asarray(np.linalg.norm(xyz, axis=1), dtype=np.float64),
    )


def test_cursor_reset_clears_a_pending_tile_window(capture_graph, atoms):
    # The one-shot window clear lives in the finalize transition, so a
    # cursor abandoned mid-walk leaves the external window set on the
    # evaluator; reset() must clear it, or the next evaluation runs the
    # abandoned window instead of the full graph.
    evaluator = capture_graph.evaluator
    reference = _walk_state(evaluator, atoms)
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    rows = max(1, packet.nodes - 1)
    window = (0, rows, int(offsets[0]), int(offsets[rows]) - int(offsets[0]))
    native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=window)
    try:
        cursor = _cursor(evaluator, atoms)
        cursor.run_until("readout")
        cursor.reset()
    except BaseException:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)
        raise
    after = _walk_state(evaluator, atoms)
    _assert_walk_equal(after, reference)


def test_distributed_reset_clears_a_pending_tile_window(capture_graph, atoms):
    # The one-shot window clear lives in the finalize transition, so a
    # distributed begin abandoned at its cursor constructor leaves the
    # external window set on the evaluator; the reset the begin's catch
    # runs must clear it, or the next evaluation runs the abandoned
    # window instead of the full graph.
    evaluator = capture_graph.evaluator
    reference = _walk_state(evaluator, atoms)
    packet = build_packet(capture_graph)
    offsets = np.asarray(packet.receiver_offsets, dtype=np.int64)
    rows = max(1, packet.nodes - 1)
    window = (0, rows, int(offsets[0]), int(offsets[rows]) - int(offsets[0]))
    xyz, _radii = _cursor_inputs(evaluator, atoms)
    native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=window)
    try:
        # The cursor constructor inside the begin's try refuses the
        # one-element radii extent; the catch runs the distributed reset
        # and rethrows, so the reset is the code under test.
        with pytest.raises(
            ValueError, match="coordinate extents do not match its graph"
        ):
            native.begin_foundation_distributed_evaluation_for_testing(
                evaluator, xyz, np.zeros(1), 0
            )
    except BaseException:
        native.foundation_pipeline_set_tile_window_for_testing(evaluator, window=None)
        raise
    after = _walk_state(evaluator, atoms)
    _assert_walk_equal(after, reference)
