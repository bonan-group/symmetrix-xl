"""The staged tiled walk: a native tile-by-tile driver that finalises once.

``compute_tiled_foundation_pipeline_evaluation(tile_rows)`` drives one
Foundation cursor over the prepared graph in one pass per type-grouped row
tile: inside the tile's packet window (packet ABI 8), a tile's five
rendered stages and its four layer transitions (the fused GEMMs) run on the
tile's rows before the next tile begins. A two-layer model runs three
passes over the tiles -- the first layer's forward with ZBL, the second
layer's forward and reverse over the whole-graph ``h1``/``h1_adj``, and the
first layer's reverse, the tile's first-layer primals recomputed before
that reverse -- each pass folding its own forces and stress. The
whole-graph ZBL prefix precedes the first tile, the finalize follows the
last, and the tiled result matches the untiled staged walk within the
staged tolerance. Models the walk does not serve are refused by name.
"""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest
from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _sensitive_m0_stage,
    _wide_dimer_atoms,
)
from symmetrix import symmetrix as native
from test_foundation_pipeline_tile_window import _device_backend
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_les_d3 import _mace_les_model


def _init_kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()


def _write_model(tmp_path_factory, name, model):
    output = tmp_path_factory.mktemp(f"tiled-walk-{name}") / f"{name}.json"
    output.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    return output


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    """The executable single-layer model: the walk's parity model."""

    return _write_model(
        tmp_path_factory, "single-layer", _executable_single_layer_model()
    )


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    """The integrated two-layer capture model: the walk's parity model."""

    return _write_model(tmp_path_factory, "two-layer", _pipeline_capture_model())


@pytest.fixture(scope="module")
def two_layer_no_zbl_path(tmp_path_factory):
    """The two-layer capture model without ZBL (phase A folds zeros)."""

    return _write_model(
        tmp_path_factory,
        "two-layer-no-zbl",
        _pipeline_capture_model(has_zbl=False),
    )


@pytest.fixture(scope="module")
def two_layer_sensitive_path(tmp_path_factory):
    """The capture model whose first-layer adjoint sees a stale ``a0`` row.

    The stock capture model's M0 makes the reverse kernel's value-stack
    rebuild ~1e-6 of the linear terms, so phase C reading another tile's
    ``a0`` is invisible. This model swaps in the sensitive M0 stage (the
    stock cube's basis weight scaled so its adjoint is two orders above
    the linear terms) and drops the ZBL, so the learned force is the whole
    comparison and the phase-C regression cells below see the stale slab.
    The readout of this model family carries no skip weight, so
    ``m0_scalar_adj`` is zero throughout: these cells pin the ``a0``
    recompute, not the carry.
    """

    return _write_model(
        tmp_path_factory,
        "two-layer-sensitive",
        _pipeline_capture_model(has_zbl=False, m0_stage=_sensitive_m0_stage(2, 128)),
    )


@pytest.fixture(scope="module")
def maceles_path(tmp_path_factory):
    """The MACELES model (refused by the walk)."""

    return _write_model(tmp_path_factory, "les", _mace_les_model())


@pytest.fixture(scope="module")
def dimer_atoms():
    # Six receiver rows: the parity parametrization's 2, 3, 4 and 5 split
    # the walk over several tiles (at tile_rows=2 the three tiles outnumber
    # the two species of the type-grouped row order) and 8 keeps the six
    # rows in one tile, the full window.
    return _wide_dimer_atoms()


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


def _cursor_inputs(evaluator, atoms):
    """The per-candidate-edge xyz/radii vectors the cursor contract takes."""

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


def _full_retention(evaluator):
    # The staged route defaults to adjoint reuse, which rebinds adjoint
    # slabs onto primal storage; the tiled walk refuses reuse by name and
    # needs the retained, distinct adjoint slabs of full retention.
    evaluator._set_mh0_state_policy("full-retention-v1", pin=True)


def _reduced_results(result):
    energies = np.asarray(result["node_energies"], dtype=float)
    forces = np.asarray(result["atom_forces"], dtype=float)
    stress = np.asarray(result["stress"], dtype=float)
    return {
        "energy": float(np.sum(energies)),
        "energies": energies,
        "forces": forces.reshape(-1, 3),
        "stress": stress,
    }


def _release(calculator):
    calculator.evaluator = None
    del calculator
    gc.collect()


def _doubled_dimer_atoms():
    """Twelve receiver rows: the parity dimer at four heights.

    Twice the dimer fixture's nodes, so a rebuild from the dimer onto this
    graph outgrows the node-indexed views a tiled walk of the dimer left
    behind.
    """

    from ase import Atoms

    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    positions = [
        [x, y, z + height] for height in (0.0, 4.7, 9.4, 14.1) for x, y, z in water
    ]
    return Atoms("O4H8", positions=positions, cell=[12.0, 12.0, 18.0], pbc=True)


def _tiled(path, atoms, tile_rows, *, poison=False):
    """One native tiled walk over the model at ``path``.

    ``poison`` NaN-poisons every dynamic slab first, through a fresh
    cursor's testing seam, so a stage that reads a row no tile has
    produced yet answers with NaN.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        # The walk runs the evaluator's receiver limit as its tile size
        # (the native entry refuses any other), so the helper pins the
        # limit to the requested tiling before the graph is prepared.
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        if poison:
            poisoner = native._make_foundation_pipeline_cursor(
                evaluator, xyz, radii, None
            )
            poisoner._poison_dynamic_outputs_for_testing()
            del poisoner
        result = native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            tile_rows,
            float(atoms.get_volume()),
        )
    finally:
        _release(calculator)
    return _reduced_results(result)


def _tiled_launch_counts(path, atoms, tile_rows):
    """The plan report's launch counters after one tiled walk."""

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            tile_rows,
            float(atoms.get_volume()),
        )
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        _release(calculator)
    return {
        "launches": int(report["launch_count"]),
        "stage_launches": int(report["stage_launch_count"]),
    }


def _staged(path, atoms):
    """The untiled staged reference: one cursor, run_all, reduce once."""

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            cursor.run_all()
            result = cursor.reduce_results(float(atoms.get_volume()))
        finally:
            del cursor
    finally:
        _release(calculator)
    return _reduced_results(result)


def _assert_staged_results_match(actual, desired, *, err_msg):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(desired, dtype=float),
        rtol=2.0e-4,
        atol=5.0e-4,
        err_msg=err_msg,
    )


# The conftest's matrix compaction marks every parametrization after the
# first `extended`, so the qualification profile (`pytest -m "not
# extended"`) runs only the 2-rows case; a plain run executes all five.
# The six-row fixture at 4 and 8 covers the short last tile (4) and the
# type-group boundary (8 keeps the six rows in one tile, the full window).
@pytest.mark.parametrize("tile_rows", [2, 3, 4, 5, 8])
def test_tiled_walk_matches_untiled_staged(single_layer_path, dimer_atoms, tile_rows):
    tiled = _tiled(single_layer_path, dimer_atoms, tile_rows)
    untiled = _staged(single_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            tiled[key],
            untiled[key],
            err_msg=f"{key} at {tile_rows} rows per tile",
        )


def test_tiled_walk_launches_nine_times_per_tile(single_layer_path, dimer_atoms):
    # Every tile's pass issues its five rendered stages and its four layer
    # GEMM transitions, so dropping a tile from the carve drops exactly
    # nine launches. `stage_launch_count` pins the five rendered stages
    # (unchanged at 5*tiles); `launch_count` is where the GEMM transitions
    # show, and the finalize contributes one launch to both walks.
    rows = len(dimer_atoms)
    limits = (2, 4)
    counts = {
        limit: _tiled_launch_counts(single_layer_path, dimer_atoms, limit)
        for limit in limits
    }
    tiles = {limit: -(-rows // limit) for limit in limits}
    assert counts[2]["launches"] - counts[4]["launches"] == 9 * (tiles[2] - tiles[4])
    for limit in limits:
        assert counts[limit]["stage_launches"] == 5 * tiles[limit]


@pytest.fixture(params=["single_layer_path", "two_layer_path"])
def tiled_model_path(request):
    """The walk's two parity models: one and two layers."""

    return request.getfixturevalue(request.param)


def _device_view_evaluator(path, atoms, tile_rows):
    """A graph-prepared evaluator and the cursor inputs the entry takes."""

    _init_kokkos()
    calculator = _calculator(str(path))
    evaluator = calculator.evaluator
    _full_retention(evaluator)
    evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
    _prepare_graph(evaluator, atoms)
    xyz, radii = _cursor_inputs(evaluator, atoms)
    return calculator, evaluator, xyz, radii


# tile_rows=2 carves the six receiver rows into three tiles against the two
# species of the type-grouped row order: the walk's multi-tile path.
@pytest.mark.parametrize("tile_rows", [2])
def test_device_view_tiled_entry_matches_the_host_array_entry(
    tiled_model_path, dimer_atoms, tile_rows
):
    """The device-view entry runs the walk the host-array entry runs.

    The two entries drive the same kernels on the same graph: the node
    energies and the stress fold are bitwise equal. The force scatter adds
    into shared feature rows with ``Kokkos::atomic_add``, so its summation
    order follows the host thread schedule: repeated runs of the host-array
    entry itself differ by one ULP (measured on five of forty repeats). The
    force comparison is therefore pinned to the ULP of the force scale, not
    loosened to the staged tolerance.
    """

    calculator, evaluator, xyz, radii = _device_view_evaluator(
        tiled_model_path, dimer_atoms, tile_rows
    )
    try:
        volume = float(dimer_atoms.get_volume())
        reference = native.compute_tiled_foundation_pipeline_evaluation(
            evaluator, xyz, radii, tile_rows, volume
        )
        native.run_tiled_foundation_pipeline_evaluation_for_testing(
            evaluator, xyz, radii, tile_rows, volume
        )
        views = native.foundation_pipeline_result_views_for_testing(evaluator)
        np.testing.assert_array_equal(
            views["node_energies"], reference["node_energies"]
        )
        force_scale = max(
            1.0, float(np.max(np.abs(np.asarray(reference["atom_forces"]))))
        )
        np.testing.assert_allclose(
            views["atom_forces"],
            reference["atom_forces"],
            rtol=0.0,
            atol=8.0 * np.finfo(np.float64).eps * force_scale,
        )
        np.testing.assert_array_equal(views["stress"], reference["stress"])
    finally:
        _release(calculator)


@pytest.mark.parametrize("tile_rows", [2])
def test_result_views_report_the_walk_and_not_their_own_reduction(
    tiled_model_path, dimer_atoms, tile_rows
):
    """A view read runs nothing, and the views hold the last walk's results."""

    calculator, evaluator, xyz, radii = _device_view_evaluator(
        tiled_model_path, dimer_atoms, tile_rows
    )
    try:
        volume = float(dimer_atoms.get_volume())
        native.run_tiled_foundation_pipeline_evaluation_for_testing(
            evaluator, xyz, radii, tile_rows, volume
        )
        first = native.foundation_pipeline_result_views_for_testing(evaluator)
        second = native.foundation_pipeline_result_views_for_testing(evaluator)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        native.run_tiled_foundation_pipeline_evaluation_for_testing(
            evaluator, xyz, radii, tile_rows, 2.0 * volume
        )
        doubled = native.foundation_pipeline_result_views_for_testing(evaluator)
        np.testing.assert_allclose(doubled["stress"], 0.5 * first["stress"], rtol=1e-12)
        np.testing.assert_array_equal(doubled["node_energies"], first["node_energies"])
    finally:
        _release(calculator)


# The two-layer walk runs three passes over the tiles: phase A (ZBL and the
# first layer's forward stages, folded without the density reverse), phase B
# (the tile's m0 recomputed, the second layer forward and reverse, folded
# with the A1 density reverse), and phase C (the first layer's reverse,
# folded with the A0 density reverse) -- and phase C recomputes the tile's
# own first-layer primals (r0_forward and gemm_r0_forward) before that
# reverse and restores the tile's readout skip seed from the graph-sized
# carry, because the slabs phase B left behind hold the last tile's rows.
# The two named fences between the
# passes order the whole-graph h1 (every tile's gemm_h1_forward before any
# r1_forward) and h1_adj (every tile's r1_reverse before any
# gemm_h1_reverse). The conftest's matrix compaction keeps the qualification
# profile on the 2-rows case; a plain run executes all three.
@pytest.mark.parametrize("tile_rows", [2, 4, 8])
def test_two_layer_tiled_walk_matches_untiled_staged(
    two_layer_path, dimer_atoms, tile_rows
):
    tiled = _tiled(two_layer_path, dimer_atoms, tile_rows)
    untiled = _staged(two_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            tiled[key],
            untiled[key],
            err_msg=f"{key} at {tile_rows} rows per tile",
        )


@pytest.mark.parametrize("tile_rows", [2, 4, 8])
def test_two_layer_tiled_walk_without_zbl_matches_untiled_staged(
    two_layer_no_zbl_path, dimer_atoms, tile_rows
):
    # Phase A's fold sees what zbl_tile assigned, which is zero when the
    # model carries no ZBL section: the pass still folds its (exactly zero)
    # forces and stress instead of reading a stale directed-force buffer.
    tiled = _tiled(two_layer_no_zbl_path, dimer_atoms, tile_rows)
    untiled = _staged(two_layer_no_zbl_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            tiled[key],
            untiled[key],
            err_msg=f"{key} at {tile_rows} rows per tile without zbl",
        )


def test_two_layer_tiled_walk_launch_counts(two_layer_path, dimer_atoms):
    # Every tile's three passes issue its twelve rendered-module launches
    # (phase A: r0_forward, m0_forward; phase B: r0_forward, m0_forward,
    # r1_forward, m1_forward, readout, m1_reverse, r1_reverse; phase C:
    # r0_forward, m0_reverse, r0_reverse) and its twenty cursor transitions
    # (four in phase A, ten in phase B, six in phase C: the recompute of
    # r0_forward and gemm_r0_forward before gemm_h1_reverse, m0_reverse,
    # gemm_r0_reverse and r0_reverse); the finalize contributes one launch
    # to both counters.
    rows = len(dimer_atoms)
    for limit in (2, 4, 8):
        counts = _tiled_launch_counts(two_layer_path, dimer_atoms, limit)
        tiles = -(-rows // limit)
        assert counts["launches"] == 20 * tiles + 1
        assert counts["stage_launches"] == 12 * tiles


def _assert_forces_and_stress_match_at_their_own_scale(actual, desired, *, err_msg):
    """Allclose with the tolerance tied to each field's own magnitude."""

    for key in ("forces", "stress"):
        value = np.asarray(actual[key], dtype=float)
        # The tiled fold returns all nine virial entries. The untiled device
        # kernel averages each shear pair, which matters for tiny stresses.
        if key == "stress" and native._kokkos_default_execution_space() in (
            "Cuda",
            "HIP",
            "Hip",
        ):
            tensor = value.reshape(3, 3)
            value = (0.5 * (tensor + tensor.T)).reshape(value.shape)
        reference = np.asarray(desired[key], dtype=float)
        scale = float(np.abs(reference).max()) if reference.size else 0.0
        np.testing.assert_allclose(
            value,
            reference,
            rtol=1.0e-5,
            atol=1.0e-5 * scale,
            err_msg=f"{key} {err_msg}",
        )


# The phase-C regression cells: on the sensitive model a walk that reads
# the first-layer slabs phase B's last tile left behind answers with
# forces off by a wide margin of their own scale (a third of max|F|, per
# component several times the reference, measured on the pre-fix native),
# not by a tolerance.
# The parametrization keeps every tile smaller than the type groups (the
# dimer's six rows over three species-separated tiles at 2, one row per
# tile at 1) and repeats on the doubled dimer, whose twelve rows make the
# phase-B tile whose rows phase C first reads six tiles away.
@pytest.mark.parametrize("tile_rows", [2, 1])
def test_sensitive_two_layer_tiled_walk_phase_c_reads_the_tiles_own_first_layer(
    two_layer_sensitive_path, dimer_atoms, tile_rows
):
    """Phase C's reverse must read the tile's own first-layer primals.

    Phase C recomputes ``r0_forward`` and ``gemm_r0_forward`` for the tile
    before its reverse transitions (the reverse kernels' value-stack
    rebuild reads ``a0``, which phase B leaves at the last tile's rows).
    On the walk before the fix these cells fail by a wide margin: the
    per-component force differences reach several times the reference and
    about a third of the force's own scale (measured on the pre-fix
    native, ``63607f86``: max abs dF 6.5e-09 of max|F| 1.8e-08, max
    relative difference 5.6).
    """

    tiled = _tiled(two_layer_sensitive_path, dimer_atoms, tile_rows)
    untiled = _staged(two_layer_sensitive_path, dimer_atoms)
    _assert_forces_and_stress_match_at_their_own_scale(
        tiled,
        untiled,
        err_msg=f"at {tile_rows} rows per tile on the sensitive model",
    )


@pytest.mark.parametrize("tile_rows", [2, 1])
def test_sensitive_two_layer_tiled_walk_phase_c_on_the_doubled_dimer(
    two_layer_sensitive_path, tile_rows
):
    """The same phase-C contract over twelve rows and more tiles.

    The doubled dimer's four waters give twelve receiver rows, so the
    walk's phase B and phase C agree on the tile order but run six (at 2)
    or twelve (at 1) tiles apart; the first-layer primals and the skip
    seed each phase-C tile reads must still be its own.
    """

    atoms = _doubled_dimer_atoms()
    tiled = _tiled(two_layer_sensitive_path, atoms, tile_rows)
    untiled = _staged(two_layer_sensitive_path, atoms)
    _assert_forces_and_stress_match_at_their_own_scale(
        tiled,
        untiled,
        err_msg=f"at {tile_rows} rows per tile on the doubled dimer",
    )


# The contract pin for phase C's recompute: render every first-layer
# reverse stage variant the tree renders and assert the primal slabs named
# in the kernel sources are exactly the set the recompute covers ({a0}),
# so a future kernel that starts reading m0 (or phi0) fails here, not as a
# wrong force on a user's graph. The host target serves the baseline
# variant; sm_120 serves every variant the registry declares.
_PHASE_C_REVERSE_CASES = [
    ("m0_reverse", "baseline", "host"),
    ("m0_reverse", "baseline", "sm_120"),
    ("m0_reverse", "warp_reduce", "sm_120"),
    ("m0_reverse", "fp32_accum", "sm_120"),
    ("m0_reverse", "warp_reduce_fp32", "sm_120"),
    ("r0_reverse", "baseline", "host"),
    ("r0_reverse", "baseline", "sm_120"),
    ("r0_reverse", "upstream_v03", "sm_120"),
    ("r0_reverse", "deterministic", "sm_120"),
]


@pytest.mark.parametrize("kind,variant,target", _PHASE_C_REVERSE_CASES)
def test_phase_c_reverse_kernel_primal_reads_are_exactly_a0(
    two_layer_path, kind, variant, target
):
    import re

    import symmetrix

    model = json.loads(two_layer_path.read_text(encoding="utf-8"))
    source = symmetrix._render_stage_source(kind, variant, model, target)
    primal = sorted(
        set(
            re.findall(
                r"packet\.(phi0|a0|m0|h1|phi1|a1|m1)(?![A-Za-z0-9_])",
                source,
            )
        )
    )
    expected = ["a0"] if kind == "m0_reverse" else []
    assert primal == expected, (kind, variant, target, primal)
    if kind == "m0_reverse":
        # The readout's skip seed rides the carry: every variant must keep
        # reading it tile-relative, as the provenance table states.
        assert "packet.m0_scalar_adj[" in source


def test_two_layer_tiled_walk_poisoned_foreign_rows_match_untiled_staged(
    two_layer_path, dimer_atoms
):
    # Every dynamic slab is NaN-poisoned before the walk: the three passes
    # write every element a later stage reads (phase B re-runs the tile's
    # r0 chain after re-filling its stream; phase C reads the complete
    # h1_adj the second pass accumulated), so a stage that read a row no
    # pass had produced answers with NaN and fails this comparison.
    reference = _staged(two_layer_path, dimer_atoms)
    poisoned = _tiled(two_layer_path, dimer_atoms, 2, poison=True)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            poisoned[key],
            reference[key],
            err_msg=f"{key} with poisoned foreign rows",
        )


def test_two_layer_tiled_walk_net_force_is_zero(two_layer_path, dimer_atoms):
    # The three per-phase force scatters add +f at each edge's source and
    # -f at its receiver, so a contribution dropped or counted twice at a
    # phase or tile boundary leaves a nonzero net force on the cell.
    tiled = _tiled(two_layer_path, dimer_atoms, 2)
    net = tiled["forces"].sum(axis=0)
    assert np.abs(net).max() < 1.0e-6, f"net force {net}"


def test_two_layer_tiled_then_untiled_on_one_evaluator_matches_untiled_only(
    two_layer_path, dimer_atoms
):
    """A successful two-layer tiled walk must not change the next untiled walk.

    One evaluator runs the two-layer tiled walk first, then an untiled
    cursor walk of the same graph; its energy, forces and stress equal a
    fresh evaluator's untiled walk. The tiled walk's state is its own: a
    later full-window build regrows the whole-graph stream and slabs,
    including the whole-graph ``h1``/``h1_adj`` the two-layer plan kept.
    """

    _init_kokkos()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(4)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            4,
            float(dimer_atoms.get_volume()),
        )
        cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            cursor.run_all()
            after_tiled = _reduced_results(
                cursor.reduce_results(float(dimer_atoms.get_volume()))
            )
        finally:
            del cursor
    finally:
        _release(calculator)
    fresh = _staged(two_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            after_tiled[key],
            fresh[key],
            err_msg=f"{key} untiled after a tiled walk",
        )


def test_two_layer_tiled_walk_a_failed_carve_keeps_the_untiled_route_off_the_tile_walk(
    two_layer_path, dimer_atoms
):
    """A carve that throws inside its stream build leaves no tile walk.

    The carve sets its marker before building the empty stream window and
    clears it after; a throw in between leaves the marker set, and a later
    untiled full-window build takes the tile-walk branch: its stream stays
    at the tile capacity instead of regrowing to the graph. The fault is
    injected through the evaluator's testing seam, and the limit of 8
    keeps the six receiver rows in one tile, so the published capacity
    holds every active edge: with the leak the untiled walk still answers
    correctly, and only its per-edge capacity betrays the tile-sized
    stream.
    """

    _init_kokkos()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(8)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        # A successful walk first: one tile of all six rows publishes the
        # graph's active edges as the tile capacity the failed carve's
        # guard restores.
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            8,
            float(dimer_atoms.get_volume()),
        )
        # The failing carve: the injected stream failure throws between
        # the marker's set and its clear.
        evaluator._inject_foundation_pipeline_stream_failure_for_testing(True)
        try:
            with pytest.raises(ValueError, match="injected for testing"):
                native.compute_tiled_foundation_pipeline_evaluation(
                    evaluator,
                    xyz,
                    radii,
                    8,
                    float(dimer_atoms.get_volume()),
                )
        finally:
            evaluator._inject_foundation_pipeline_stream_failure_for_testing(False)
        # The untiled full-window build must not take the tile walk: its
        # per-edge stream regrows to the graph's candidate edges.
        cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            cursor.run_all()
            after_failed_carve = _reduced_results(
                cursor.reduce_results(float(dimer_atoms.get_volume()))
            )
            report = dict(evaluator.foundation_pipeline_report)
        finally:
            del cursor
    finally:
        _release(calculator)
    assert int(report["workspace_edges"]) == len(radii)
    fresh = _staged(two_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            after_failed_carve[key],
            fresh[key],
            err_msg=f"{key} untiled after a failed carve",
        )


def test_two_layer_tiled_walk_after_a_larger_graph_rebuild_matches_a_fresh_evaluator(
    two_layer_path, dimer_atoms
):
    """A second two-layer tiled walk on a rebuilt, larger graph matches a fresh evaluator.

    The tile row capacity bounds the row slabs, but a new graph invalidates
    it exactly as it invalidates the window: the node-indexed views regrow
    to the new graph, and the two-layer plan's whole-graph ``h1`` and
    ``h1_adj`` are re-derived at the new node count. The doubled dimer at a
    limit of 5 carves unequal tiles (5, 5, 2), so the last tile is short in
    all three passes.
    """

    _init_kokkos()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(5)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            5,
            float(dimer_atoms.get_volume()),
        )
        # A new graph on the same evaluator: twice the receiver rows.
        larger = _doubled_dimer_atoms()
        _prepare_graph(evaluator, larger)
        xyz, radii = _cursor_inputs(evaluator, larger)
        probe = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            offsets = probe.state_view()["fields"]["receiver_offsets"]
        finally:
            del probe
        rows = len(larger)
        assert int(offsets["active_elements"]) == rows + 1
        assert int(offsets["capacity_elements"]) >= rows + 1
        result = _reduced_results(
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                5,
                float(larger.get_volume()),
            )
        )
    finally:
        _release(calculator)
    fresh = _tiled(two_layer_path, larger, 5)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            result[key],
            fresh[key],
            err_msg=f"{key} tiled after a larger graph rebuild",
        )


def test_tiled_walk_refuses_unserved_models_by_name(maceles_path, dimer_atoms):
    def _staged_les(path):
        from symmetrix import Symmetrix

        return Symmetrix(
            str(path), dtype="float32", neighbor_skin=0.0, execution_pipeline="staged"
        )

    _init_kokkos()
    calculator = _staged_les(str(maceles_path))
    try:
        evaluator = calculator.evaluator
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        with pytest.raises(
            ValueError, match="one- and two-layer field-free standard MACE only"
        ):
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                3,
                float(dimer_atoms.get_volume()),
            )
    finally:
        _release(calculator)


def test_tiled_walk_refuses_unserved_alchemical_combinations_by_name(
    two_layer_path, single_layer_path, dimer_atoms
):
    """Unserved tiled alchemical combinations stay explicitly refused by name.

    Two-layer field-free standard MACE admits the staged tiled walk with
    alchemical weights (both ``use_tiled_execution=True`` and
    ``_debug_execution_plan='foundation-pipeline-v3-tiled'``). Whole-module
    tiled execution, single-layer alchemical, distributed tiled alchemical,
    adjoint-reuse tiled alchemical, and deterministic tiled alchemical keep
    their named refusals.
    """

    from symmetrix import Symmetrix
    from symmetrix.mace_alchemical import AlchemicalConfig, AlchemicalPair
    from symmetrix.neighbor_graph import build_host_neighbor_graph
    from symmetrix.policy import PolicyAdmissionError

    config = AlchemicalConfig(
        groups=[(AlchemicalPair(0, 7), AlchemicalPair(1, 6))],
        weights=[0.5],
    )

    # Whole-module fixed-workspace tiled plan with alchemical: refused by name.
    with pytest.raises(
        ValueError,
        match="Alchemical execution does not support fixed workspace plans",
    ):
        Symmetrix(
            str(two_layer_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="whole-module",
            use_tiled_execution=True,
            alchemical=config,
        )

    # Staged tiled + adjoint reuse + alchemical: refused by name.
    with pytest.raises(
        PolicyAdmissionError,
        match="foundation-pipeline-v3-tiled requires full-retention-v1",
    ):
        Symmetrix(
            str(two_layer_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="staged",
            use_tiled_execution=True,
            execution_mh0_state_policy="reuse-adjoints-v1",
            alchemical=config,
        )

    # Staged tiled + deterministic + alchemical: refused by name.
    with pytest.raises(ValueError, match="does not take a fixed-workspace tiled plan"):
        Symmetrix(
            str(two_layer_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="staged",
            use_tiled_execution=True,
            execution_deterministic=True,
            alchemical=config,
        )

    # Single-layer alchemical request (with or without tiling): refused by name.
    with pytest.raises(
        ValueError,
        match="Alchemical execution requires a standard two-interaction "
        "compact MACE model",
    ):
        Symmetrix(
            str(single_layer_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="staged",
            use_tiled_execution=True,
            alchemical=config,
        )

    # Distributed tiled walk with active alchemical weights: refused by name.
    _init_kokkos()
    calculator = _calculator(str(two_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        _prepare_graph(evaluator, dimer_atoms)
        graph = build_host_neighbor_graph(dimer_atoms, evaluator.r_cut)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        evaluator._set_alchemical_weights(
            evaluator.factorized_graph_generation,
            np.ones(len(dimer_atoms), dtype=np.float64),
            np.ones(len(graph.sources), dtype=np.float64),
        )
        assert evaluator.alchemical_weights_active
        with pytest.raises(
            ValueError, match="Staged distributed execution requires a two-layer model"
        ):
            native.begin_tiled_foundation_pipeline_evaluation_for_testing(
                evaluator,
                xyz,
                radii,
                3,
                float(dimer_atoms.get_volume()),
            )
    finally:
        _release(calculator)


def test_three_interaction_model_is_refused_before_the_walk_by_name(
    two_layer_path, tmp_path_factory
):
    """A three-interaction model never reaches the walk.

    The model-level validation mirrors the native extractor's own
    interaction-count check and refuses the model while the calculator is
    still being constructed -- ahead of the tiled request's family gate --
    so no evaluator ever carries three interactions into the walk, for
    both spellings of the tiled request. The family gate's interaction
    clause stays as the second line of defence behind it.
    """

    from symmetrix import Symmetrix

    model = json.loads(two_layer_path.read_text())
    model["num_interactions"] = 3
    path = _write_model(tmp_path_factory, "three-interaction", model)
    for request in (
        {"use_tiled_execution": True},
        {"_debug_execution_plan": "foundation-pipeline-v3-tiled"},
    ):
        with pytest.raises(
            ValueError,
            match="interaction count 3 does not match the 2 interactions",
        ):
            Symmetrix(
                str(path),
                dtype="float32",
                streamed_edges="direct",
                execution_profile="capacity",
                neighbor_skin=0.0,
                execution_pipeline="staged",
                **request,
            )


def test_tiled_walk_unequal_tiles_match_untiled_staged(single_layer_path, dimer_atoms):
    """Two tiles of unequal edge counts: the buffer is the larger, both exact.

    The six-row fixture at a limit of 4 carves a full tile and a short last
    tile whose edge counts differ; the report names the larger as the
    stream's bound, and the walk's arithmetic over both tiles matches the
    untiled staged walk.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(4)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            4,
            float(dimer_atoms.get_volume()),
        )
        report = dict(evaluator.foundation_pipeline_report)
        observer = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            observer.capture_retained_state()
            offsets = np.array(
                observer._state_field("receiver_offsets"), copy=True
            ).astype(np.int64)
        finally:
            del observer
    finally:
        _release(calculator)
    rows = len(offsets) - 1
    tile_edges = [
        int(offsets[min(begin + 4, rows)] - offsets[begin])
        for begin in range(0, rows, 4)
    ]
    assert len(tile_edges) == 2, "the pin needs exactly two unequal tiles"
    assert tile_edges[0] != tile_edges[1]
    largest = max(tile_edges)
    assert int(report["workspace_edges"]) == largest
    assert largest < int(offsets[-1])
    tiled = _tiled(single_layer_path, dimer_atoms, 4)
    untiled = _staged(single_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            tiled[key],
            untiled[key],
            err_msg=f"{key} over unequal tiles",
        )


def test_tiled_then_untiled_on_one_evaluator_matches_untiled_only(
    single_layer_path, dimer_atoms
):
    """A successful tiled walk must not change the next untiled walk.

    One evaluator runs the tiled walk first, then an untiled cursor walk of
    the same graph; its energy, forces and stress equal a fresh evaluator's
    untiled walk. The tiled walk's state is its own: a later full-window
    build regrows the whole-graph stream instead of reusing the tile's
    capacity.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(4)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            4,
            float(dimer_atoms.get_volume()),
        )
        cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            cursor.run_all()
            after_tiled = _reduced_results(
                cursor.reduce_results(float(dimer_atoms.get_volume()))
            )
        finally:
            del cursor
    finally:
        _release(calculator)
    fresh = _staged(single_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            after_tiled[key],
            fresh[key],
            err_msg=f"{key} untiled after a tiled walk",
        )


def test_tiled_walk_after_a_larger_graph_rebuild_matches_a_fresh_evaluator(
    single_layer_path, dimer_atoms
):
    """A second tiled walk on a rebuilt, larger graph matches a fresh evaluator.

    The tile row capacity bounds the row slabs, but a new graph invalidates
    it exactly as it invalidates the window: the node-indexed views must
    regrow to the new graph, so a fresh cursor's ``receiver_offsets`` covers
    every new row and the walk's result stays the fresh evaluator's.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(2)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            2,
            float(dimer_atoms.get_volume()),
        )
        # A new graph on the same evaluator: twice the receiver rows.
        larger = _doubled_dimer_atoms()
        _prepare_graph(evaluator, larger)
        xyz, radii = _cursor_inputs(evaluator, larger)
        probe = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            offsets = probe.state_view()["fields"]["receiver_offsets"]
        finally:
            del probe
        rows = len(larger)
        assert int(offsets["active_elements"]) == rows + 1
        assert int(offsets["capacity_elements"]) >= rows + 1
        result = _reduced_results(
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                2,
                float(larger.get_volume()),
            )
        )
    finally:
        _release(calculator)
    fresh = _tiled(single_layer_path, larger, 2)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            result[key],
            fresh[key],
            err_msg=f"{key} tiled after a larger graph rebuild",
        )


def test_tiled_walk_deterministic_request_is_refused_by_the_switch(
    single_layer_path,
):
    """The deterministic switch refuses the tiled request before the gate.

    The admission the merged tree carries is the switch's own refusal: a
    deterministic caller never reaches the tiled gate, so the pin is the
    refusal's name and message for both spellings of the tiled request.
    """

    from symmetrix import Symmetrix
    from symmetrix.policy import PolicyAdmissionError

    message = (
        "execution_deterministic=True does not take a fixed-workspace tiled " "plan"
    )
    for request in (
        {"use_tiled_execution": True},
        {"_debug_execution_plan": "foundation-pipeline-v3-tiled"},
    ):
        with pytest.raises((ValueError, PolicyAdmissionError), match=message):
            Symmetrix(
                str(single_layer_path),
                dtype="float32",
                streamed_edges="direct",
                execution_profile="capacity",
                neighbor_skin=0.0,
                execution_pipeline="staged",
                execution_deterministic=True,
                **request,
            )


def test_tiled_walk_refuses_a_foreign_tile_rows_by_name(single_layer_path, dimer_atoms):
    # The route's request and the plan's accounting both run the
    # evaluator's receiver limit as the tile size, so a walk requested at
    # another size would describe a tiling nothing accounted.
    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(2)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        with pytest.raises(
            ValueError,
            match="tile_rows equal to the evaluator's "
            "single_layer_workspace_receiver_limit",
        ):
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                3,
                float(dimer_atoms.get_volume()),
            )
    finally:
        _release(calculator)


def test_tiled_walk_refuses_parameter_gradients_by_name(single_layer_path, dimer_atoms):
    """The walk refuses enabled parameter gradients by name.

    The tiled finalize's parameter-gradient fold walks whole-graph neighbor
    offsets and indexes the per-edge mirrors at global edge indices, while
    the tiled stream's views hold the last tile's slice at tile capacity;
    the walk therefore refuses enabled gradients before its walk structure,
    with a message naming parameter gradients.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(3)
        _prepare_graph(evaluator, dimer_atoms)
        evaluator.set_execution_parameter_gradients(True, 256 * 1024 * 1024)
        assert evaluator.execution_parameter_gradients_enabled
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        with pytest.raises(ValueError, match="parameter gradients"):
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                3,
                float(dimer_atoms.get_volume()),
            )
    finally:
        _release(calculator)


def _require_cuda_backend_for_whole_module_tiled_reference():
    """The whole-module tiled plan refuses every non-CUDA build by name."""

    try:
        if not native._kokkos_is_initialized():
            native._init_kokkos()
    except RuntimeError as error:
        pytest.skip(f"CUDA runtime is unavailable: {error}")
    backend = native._kokkos_default_execution_space()
    if backend != "Cuda":
        pytest.skip(
            "the whole-module tiled reference plan refuses this backend by "
            "name: 'mh0-single-layer-tiled-v1 currently requires CUDA'"
        )


# The retained fields of the single-layer route under full retention: every
# dynamic slab the walk assembles, read at the finished position through a
# capture cursor (the pattern test_foundation_pipeline_cursor.py uses).
SINGLE_LAYER_RETAINED_FIELDS = (
    "phi0",
    "a0",
    "m0",
    "h1",
    "node_energies",
    "m0_scalar_adj",
    "h1_adj",
    "m0_adj",
    "a0_adj",
    "phi0_adj",
    "density_dot0",
    "directed_forces",
)


def _retained_fields(path, atoms, *, tile_rows=None, poison=False):
    """The retained state fields of one walk over the model at ``path``.

    ``tile_rows=None`` is the untiled staged walk; an integer is the native
    tiled walk. ``poison`` NaN-poisons every dynamic slab before the walk,
    so a stage that reads a row no tile has produced yet answers with NaN.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        if tile_rows is not None:
            # The walk runs the evaluator's receiver limit as its tile
            # size; the untiled reference arm keeps the default limit.
            evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        if tile_rows is None:
            cursor = native._make_foundation_pipeline_cursor(
                evaluator, xyz, radii, None
            )
            try:
                if poison:
                    cursor._poison_dynamic_outputs_for_testing()
                cursor.run_all()
            finally:
                del cursor
        else:
            if poison:
                poisoner = native._make_foundation_pipeline_cursor(
                    evaluator, xyz, radii, None
                )
                poisoner._poison_dynamic_outputs_for_testing()
                del poisoner
            native.compute_tiled_foundation_pipeline_evaluation(
                evaluator,
                xyz,
                radii,
                tile_rows,
                float(atoms.get_volume()),
            )
        observer = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            observer.capture_retained_state()
            fields = {
                name: np.array(observer._state_field(name), copy=True)
                for name in SINGLE_LAYER_RETAINED_FIELDS
            }
        finally:
            del observer
    finally:
        _release(calculator)
    return fields


def _expected_last_tile(expected, actual, *, nodes, num_lm):
    """The untiled slab array restricted to the retained last tile's rows.

    A tiled walk's row slabs are allocated at the tile, so the retained view
    holds the last tile's rows of every l block at positions 0..row_count.
    The untiled array holds the same rows at the end of each block, whose
    sizes are ``nodes*(2*l+1)*width`` for l in 0..sqrt(num_lm)-1.
    """

    width = expected.size // (nodes * num_lm)
    rows = actual.size // (num_lm * width)
    l_max = int(round(num_lm**0.5)) - 1
    assert nodes * num_lm * width == expected.size
    assert rows * num_lm * width == actual.size
    parts = []
    position = 0
    for l in range(l_max + 1):
        components = 2 * l + 1
        start = position + (nodes - rows) * components * width
        parts.append(expected[start : start + rows * components * width])
        position += nodes * components * width
    assert position == expected.size
    return np.concatenate(parts)


def test_tiled_walk_fields_equal_the_untiled_walk(single_layer_path, dimer_atoms):
    # tile_rows=2 carves the six receiver rows into three tiles against the
    # two species of the type-grouped row order, so a prefix stage that
    # overwrote another tile's rows cannot hide behind single-tile
    # arithmetic.
    tile_rows = 2
    tiled = _retained_fields(single_layer_path, dimer_atoms, tile_rows=tile_rows)
    untiled = _retained_fields(single_layer_path, dimer_atoms)
    nodes = int(np.asarray(untiled["node_energies"]).size)
    model = json.loads(single_layer_path.read_text())
    # The two blocked slab families carry different angular orders: the
    # radial/angular A/R0 slabs use the edge order, the M/H1 slabs the
    # hidden node order.
    edge_num_lm = (
        int(model["execution_contracts"]["R0"]["edge_harmonics"]["l_max"]) + 1
    ) ** 2
    node_num_lm = (int(model["L_max"]) + 1) ** 2
    edge_blocks = {"phi0", "phi0_adj", "a0", "a0_adj"}
    node_blocks = {"m0", "h1", "m0_adj", "h1_adj"}
    for name in SINGLE_LAYER_RETAINED_FIELDS:
        actual = np.asarray(tiled[name], dtype=float)
        expected = np.asarray(untiled[name], dtype=float)
        if name == "directed_forces":
            # The per-edge stream is windowed by L2: the walk retains only
            # the tile it served last (the graph's last tile, whose edges
            # are the stream's tail), and the retained view's logical
            # extent is that tile's capacity.
            assert actual.size < expected.size
            expected = expected[-actual.size :]
        elif actual.size < expected.size:
            # L3a sizes the row slabs by the tile: the retained state is the
            # last tile's rows of each slab, at tile-local positions.
            if name in edge_blocks or name in node_blocks:
                expected = _expected_last_tile(
                    expected,
                    actual,
                    nodes=nodes,
                    num_lm=edge_num_lm if name in edge_blocks else node_num_lm,
                )
            else:
                expected = expected[-actual.size :]
        _assert_staged_results_match(actual, expected, err_msg=f"retained field {name}")


def test_tiled_walk_net_force_is_zero(single_layer_path, dimer_atoms):
    # The force reduction adds +f at each edge's source and -f at its
    # receiver, so a contribution dropped or counted twice at a tile
    # boundary leaves a nonzero net force on the periodic cell.
    tiled = _tiled(single_layer_path, dimer_atoms, 2)
    net = tiled["forces"].sum(axis=0)
    assert np.abs(net).max() < 1.0e-6, f"net force {net}"


def test_tiled_walk_poisoned_foreign_rows_match_untiled_staged(
    single_layer_path, dimer_atoms
):
    # Every dynamic slab is NaN-poisoned before the walk: the whole-graph
    # prefix and the per-tile stages write every element a later stage
    # reads, so a suffix that read a foreign row before its tile's prefix
    # ran would answer with NaN and fail this comparison.
    reference = _staged(single_layer_path, dimer_atoms)
    poisoned = _tiled(single_layer_path, dimer_atoms, 2, poison=True)
    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            poisoned[key],
            reference[key],
            err_msg=f"{key} with poisoned foreign rows",
        )


def test_tiled_walk_matches_the_whole_module_tiled_reference(
    single_layer_path, dimer_atoms
):
    """The tiled walk matches whole-module's fixed-workspace tiled plan.

    The reference is the ``mh0-single-layer-tiled-v1`` plan over the same
    model and atoms, with a receiver limit that tiles the graph, compared
    at the tolerance whole-module's own tiled tests use. The plan refuses
    every non-CUDA build by name, so the reference arm runs on CUDA only
    (seat T6's device qualification); the walk's other parity tests run on
    host.
    """

    _require_cuda_backend_for_whole_module_tiled_reference()
    from ase.stress import full_3x3_to_voigt_6_stress
    from symmetrix import Symmetrix
    from symmetrix.calculator import _mace_stress_volume

    tiled = _tiled(single_layer_path, dimer_atoms, 2)
    reference = Symmetrix(
        str(single_layer_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.5,
        _debug_execution_plan="mh0-single-layer-tiled-v1",
    )
    try:
        reference.evaluator._set_single_layer_workspace_receiver_limit_for_testing(2)
        reference.calculate(
            dimer_atoms, properties=["energy", "energies", "forces", "stress"]
        )
        cutoff = float(reference.cutoff)
        expected = {
            name: np.array(reference.results[name], copy=True)
            for name in ("energy", "energies", "forces", "stress")
        }
    finally:
        reference.evaluator = None
        del reference
        gc.collect()
    # The walk publishes the raw virial divided by the volume it was given;
    # the calculator rescales to the MACE effective volume and ASE's Voigt-6
    # shape, so the walk's stress goes through the conversion the staged
    # publish applies.
    graph_volume = float(dimer_atoms.get_volume())
    effective_volume = _mace_stress_volume(dimer_atoms, cutoff)
    stress = np.asarray(tiled["stress"], dtype=float).reshape(3, 3)
    stress = stress * (graph_volume / effective_volume)
    actual = {
        "energy": tiled["energy"],
        "energies": tiled["energies"],
        "forces": tiled["forces"],
        "stress": full_3x3_to_voigt_6_stress(stress),
    }
    for name in ("energy", "energies", "forces", "stress"):
        np.testing.assert_allclose(
            actual[name], expected[name], atol=5.0e-4, err_msg=name
        )


def test_two_layer_tiled_alchemical_matches_untiled_staged_across_precisions_and_tiles(
    two_layer_path, two_layer_no_zbl_path, dimer_atoms
):
    """Two-layer staged tiled walk matches untiled staged under alchemical weights.

    Sweeps receiver tile limits (2, 4, 8), precisions (float32, float64),
    ZBL on/off, interior mixtures, zero-weight endpoints, live
    ``set_fractions(...)`` updates, physical-atom reduction, and exact
    workspace estimate vs measured bytes accounting.
    """

    from symmetrix import Symmetrix
    from symmetrix.mace_alchemical import ElementMixture

    _init_kokkos()
    device = _device_backend()
    # Two-layer capture model species are H (1) and O (8); dimer_atoms has
    # 6 atoms (2 O + 4 H), so mixing O -> {O, H} expands to 8 virtual nodes
    # (2 O + 6 H), guaranteeing multiple tiles at limits 2 and 4 and one tile
    # per species group or whole graph at 8.
    properties = ["energy", "energies", "forces", "stress"]
    for label, model_path in (
        ("zbl", two_layer_path),
        ("no-zbl", two_layer_no_zbl_path),
    ):
        for dtype in ("float32", "float64"):
            if dtype == "float64" and native._kokkos_default_execution_space() == "HIP":
                continue
            atol = 1.0e-11 if dtype == "float64" else (5.0e-4 if device else 5.0e-5)
            rtol = 1.0e-10 if dtype == "float64" else (2.0e-4 if device else 5.0e-5)
            mixture_ref = ElementMixture("O", {"O": 0.35, "H": 0.65})
            untiled = Symmetrix(
                str(model_path),
                dtype=dtype,
                streamed_edges="direct",
                execution_profile="capacity",
                neighbor_skin=0.0,
                execution_pipeline="staged",
                alchemical=mixture_ref,
            )
            try:
                untiled.calculate(dimer_atoms, properties=properties)
                ref_interior = {
                    k: np.array(untiled.results[k], copy=True) for k in properties
                }
                mixture_ref.set_fractions({"O": 0.0, "H": 1.0})
                untiled.calculate(dimer_atoms, properties=properties)
                ref_zero_o = {
                    k: np.array(untiled.results[k], copy=True) for k in properties
                }
            finally:
                _release(untiled)

            # Pure-H reference to confirm zero-weight virtual copy matches pure species.
            pure_h_atoms = dimer_atoms.copy()
            pure_h_atoms.numbers[pure_h_atoms.numbers == 8] = 1
            pure_calc = Symmetrix(
                str(model_path),
                dtype=dtype,
                streamed_edges="direct",
                execution_profile="capacity",
                neighbor_skin=0.0,
                execution_pipeline="staged",
            )
            try:
                pure_calc.calculate(pure_h_atoms, properties=properties)
                ref_pure_h = {
                    k: np.array(pure_calc.results[k], copy=True) for k in properties
                }
            finally:
                _release(pure_calc)

            for receiver_limit in (2, 4, 8):
                # Exercise both use_tiled_execution=True and the debug-plan spelling.
                tiled_kw = (
                    {"use_tiled_execution": True}
                    if receiver_limit != 4
                    else {"_debug_execution_plan": "foundation-pipeline-v3-tiled"}
                )
                mixture = ElementMixture("O", {"O": 0.35, "H": 0.65})
                tiled = Symmetrix(
                    str(model_path),
                    dtype=dtype,
                    streamed_edges="direct",
                    execution_profile="capacity",
                    neighbor_skin=0.0,
                    execution_pipeline="staged",
                    alchemical=mixture,
                    **tiled_kw,
                )
                try:
                    tiled.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
                        receiver_limit
                    )
                    tiled.calculate(dimer_atoms, properties=properties)
                    report = dict(tiled.evaluator.foundation_pipeline_report)
                    assert report["plan"] == "foundation-pipeline-v3-tiled"
                    assert report["weights_active"] == "true"
                    estimate = int(report["workspace_estimate_bytes"])
                    measured = int(report["measured_workspace_bytes"])
                    assert estimate > 0
                    assert estimate == measured, (
                        f"{label} {dtype} limit={receiver_limit}: "
                        f"estimate={estimate} != measured={measured}"
                    )
                    # Physical reduction check: outputs match physical atom count.
                    assert tiled.results["energies"].shape == (len(dimer_atoms),)
                    assert tiled.results["forces"].shape == (len(dimer_atoms), 3)
                    for key in properties:
                        np.testing.assert_allclose(
                            tiled.results[key],
                            ref_interior[key],
                            rtol=rtol,
                            atol=atol,
                            err_msg=f"{label} {dtype} limit={receiver_limit} interior {key}",
                        )
                    # Live set_fractions update to zero-weight O copy.
                    mixture.set_fractions({"O": 0.0, "H": 1.0})
                    tiled.calculate(dimer_atoms, properties=properties)
                    report_after = dict(tiled.evaluator.foundation_pipeline_report)
                    assert int(report_after["workspace_estimate_bytes"]) == int(
                        report_after["measured_workspace_bytes"]
                    )
                    for key in properties:
                        np.testing.assert_allclose(
                            tiled.results[key],
                            ref_zero_o[key],
                            rtol=rtol,
                            atol=atol,
                            err_msg=f"{label} {dtype} limit={receiver_limit} zero-weight {key}",
                        )
                        np.testing.assert_allclose(
                            tiled.results[key],
                            ref_pure_h[key],
                            rtol=rtol,
                            atol=atol,
                            err_msg=f"{label} {dtype} limit={receiver_limit} pure-H {key}",
                        )
                finally:
                    _release(tiled)


def test_two_layer_tiled_alchemical_poisoned_slabs_match_untiled(
    two_layer_path, dimer_atoms
):
    """NaN-poisoned slabs cannot leak into a weighted two-layer tiled walk."""

    from symmetrix.neighbor_graph import build_host_neighbor_graph

    _init_kokkos()
    graph = build_host_neighbor_graph(dimer_atoms, 4.5)
    node_weights = np.linspace(0.25, 0.95, len(dimer_atoms), dtype=np.float64)
    edge_weights = np.linspace(0.2, 1.0, len(graph.sources), dtype=np.float64)

    ref_calc = _calculator(str(two_layer_path))
    try:
        ev = ref_calc.evaluator
        _full_retention(ev)
        _prepare_graph(ev, dimer_atoms)
        ev._set_alchemical_weights(
            ev.factorized_graph_generation, node_weights, edge_weights
        )
        xyz, radii = _cursor_inputs(ev, dimer_atoms)
        cursor = native._make_foundation_pipeline_cursor(ev, xyz, radii, None)
        cursor.run_all()
        reference = _reduced_results(
            cursor.reduce_results(float(dimer_atoms.get_volume()))
        )
    finally:
        _release(ref_calc)

    tiled_calc = _calculator(str(two_layer_path))
    try:
        ev = tiled_calc.evaluator
        _full_retention(ev)
        ev._set_single_layer_workspace_receiver_limit_for_testing(2)
        _prepare_graph(ev, dimer_atoms)
        ev._set_alchemical_weights(
            ev.factorized_graph_generation, node_weights, edge_weights
        )
        xyz, radii = _cursor_inputs(ev, dimer_atoms)
        decoy = native._make_foundation_pipeline_cursor(ev, xyz, radii, None)
        decoy._poison_dynamic_outputs_for_testing()
        del decoy
        tiled = _reduced_results(
            native.compute_tiled_foundation_pipeline_evaluation(
                ev, xyz, radii, 2, float(dimer_atoms.get_volume())
            )
        )
        report = dict(ev.foundation_pipeline_report)
        assert report["weights_active"] == "true"
        assert (
            int(report["stage_launch_count"]) == 12 * (-(-len(dimer_atoms) // 2))
            or int(report["stage_launch_count"]) >= 12 * 2
        )
    finally:
        _release(tiled_calc)

    for key in ("energy", "energies", "forces", "stress"):
        _assert_staged_results_match(
            tiled[key],
            reference[key],
            err_msg=f"weighted poisoned {key}",
        )
