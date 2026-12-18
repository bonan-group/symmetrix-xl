"""The staged tiled plan: an identity, an estimate, and a report of its own.

``foundation-pipeline-v3-tiled`` is selected only by an explicit request: the
automatic capacity profile keeps the untiled ``foundation-pipeline-v2-active-csr``
plan and never publishes the tiled candidate. Its workspace estimate counts
what the tiled walk holds -- the full-size row slabs and the compact active
stream at the largest tile's edge count -- and the report carries the
estimate beside the measured peak, which agree in exact bytes, the
accounting the whole-module plan report uses for its tiled workspace.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from foundation_stage_test_utils import (
    _calculator,
    _wide_dimer_atoms,
)
from symmetrix import symmetrix as native
from symmetrix.policy import PolicyAdmissionError
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_tiled_walk import (  # noqa: F401 - maceles registers a fixture
    _cursor_inputs,
    _doubled_dimer_atoms,
    _full_retention,
    _prepare_graph,
    _reduced_results,
    _release,
    maceles_path,
    two_layer_path,
)

TILED_PLAN = "foundation-pipeline-v3-tiled"
# The whole-module tiled plan report accounts its workspace in exact bytes
# (the estimate is the allocated workspace: the per-receiver payload plus
# the per-edge terms at the planned capacity), so the tiled staged report
# uses the same contract.
_WHOLE_MODULE_TOLERANCE = 0


def _init_kokkos():
    if not native._kokkos_is_initialized():
        native._init_kokkos()


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    """The executable single-layer model: the tiled plan's parity model."""

    output = tmp_path_factory.mktemp("tiled-plan") / "single-layer.json"
    output.write_text(
        json.dumps(_executable_single_layer_model(), separators=(",", ":")),
        encoding="utf-8",
    )
    return output


@pytest.fixture(scope="module")
def dimer_atoms():
    # Six receiver rows: a receiver limit of 4 carves two tiles, and the
    # default-sized limit of 8 keeps the six rows in one tile, so the two
    # estimate arms run the walk over a carved and a whole-graph stream.
    return _wide_dimer_atoms()


def _automatic_plan(path, atoms):
    """The staged plan state with no explicit request, capacity profile."""

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        _prepare_graph(evaluator, atoms)
        report = dict(evaluator.foundation_pipeline_report)
        report["candidates"] = calculator.execution_plan["candidates"]
    finally:
        _release(calculator)
    return report


def test_tiled_plan_is_never_published_unrequested(single_layer_path, dimer_atoms):
    report = _automatic_plan(single_layer_path, dimer_atoms)
    assert report["plan"] != TILED_PLAN
    # "Never published" is the candidate list too: while another plan is
    # selected, the tiled candidate does not appear in it at all.
    assert [
        candidate for candidate in report["candidates"] if candidate["id"] == TILED_PLAN
    ] == []


def _tiled_plan(path, atoms, receiver_limit):
    """One explicit tiled request: the native walk and its plan report.

    The request is the fixed-workspace opt-in with the existing receiver
    limit as the plan's tile size, and the native entry is T4's tiled walk
    (the calculator routing is Task 2's).
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(receiver_limit)
        evaluator._set_use_tiled_execution(True)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            receiver_limit,
            float(atoms.get_volume()),
        )
        report = dict(evaluator.foundation_pipeline_report)
        report["candidates"] = calculator.execution_plan["candidates"]
    finally:
        _release(calculator)
    return report


def _receiver_offsets(path, atoms, receiver_limit):
    """The graph's active-stream receiver offsets, read back on the host.

    The walk's stream is produced per tile, but the carving's offsets stay
    whole-graph; an observer cursor at the finished position captures them,
    and the row order is the array order, so the tiles are its consecutive
    slices.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(receiver_limit)
        _prepare_graph(evaluator, atoms)
        xyz, radii = _cursor_inputs(evaluator, atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            receiver_limit,
            float(atoms.get_volume()),
        )
        observer = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            observer.capture_retained_state()
            offsets = np.array(observer._state_field("receiver_offsets"), copy=True)
        finally:
            del observer
    finally:
        _release(calculator)
    return np.asarray(offsets, dtype=np.int64)


def test_tiled_plan_workspace_edges_is_the_largest_tile(single_layer_path, dimer_atoms):
    """The stream's buffer is the largest tile, not the graph.

    The tiled plan allocates the compact stream at the carving's largest
    tile: the report's ``workspace_edges`` is that count and stays below the
    graph's own edge count, which is the whole point of the tiled branch.
    """

    receiver_limit = 4
    report = _tiled_plan(single_layer_path, dimer_atoms, receiver_limit)
    offsets = _receiver_offsets(single_layer_path, dimer_atoms, receiver_limit)
    rows = len(offsets) - 1
    tile_edges = [
        int(offsets[min(begin + receiver_limit, rows)] - offsets[begin])
        for begin in range(0, rows, receiver_limit)
    ]
    largest = max(tile_edges)
    assert len(tile_edges) >= 2, "the pin needs more than one tile"
    assert int(report["workspace_edges"]) == largest
    assert largest < int(offsets[-1])


def test_tiled_plan_workspace_nodes_is_the_tile(single_layer_path, dimer_atoms):
    """The row slabs are allocated to the tile, not the graph.

    Each tile produces and consumes its rows inside one pass, so the
    workspace's row slabs are sized by the tile's row count: the report's
    ``workspace_nodes`` is that extent and stays below the graph's row
    count whenever the graph needs more than one tile.
    """

    receiver_limit = 4
    report = _tiled_plan(single_layer_path, dimer_atoms, receiver_limit)
    assert int(report["workspace_nodes"]) == receiver_limit
    assert int(report["workspace_nodes"]) < int(report["logical_nodes"])
    assert int(report["logical_nodes"]) == 6


@pytest.mark.parametrize("receiver_limit", [4, 8], ids=("rows-4", "rows-8"))
def test_tiled_plan_estimate_matches_measured_bytes(
    single_layer_path, dimer_atoms, receiver_limit
):
    report = _tiled_plan(single_layer_path, dimer_atoms, receiver_limit)
    assert report["plan"] == TILED_PLAN
    assert [candidate["id"] for candidate in report["candidates"]].count(
        TILED_PLAN
    ) == 1
    estimate = int(report["workspace_estimate_bytes"])
    measured = int(report["measured_workspace_bytes"])
    assert estimate > 0
    assert measured > 0
    assert abs(estimate - measured) <= _WHOLE_MODULE_TOLERANCE
    # The tiled plan's per-edge terms follow the largest tile, so the stored
    # workspace_bytes (refreshed when the stream was sized) equals the
    # estimate: the same full-size row slabs and the tile-bounded stream.
    assert int(report["workspace_estimate_bytes"]) == int(report["workspace_bytes"])


@pytest.mark.parametrize("tile_rows", [2, 4, 8])
def test_two_layer_tiled_plan_estimate_equals_measured(
    two_layer_path, dimer_atoms, tile_rows
):
    """The two-layer estimate is the measured allocation, term for term.

    The design's D2 keeps ``h1`` and ``h1_adj`` whole-graph: the second
    interaction reads the first layer's hidden state at every source node
    and accumulates its adjoint there, so those two slabs are allocated at
    the graph's node count while every other row slab is allocated at the
    tile. The estimate adds exactly that difference back to the tile-sized
    row-slab planner, so it equals the report's measured sum in exact bytes.
    ``workspace_nodes`` is the allocated row-slab extent: the tile limit,
    or the graph's row count when the graph is shorter than the limit.
    """

    report = _tiled_plan(two_layer_path, dimer_atoms, tile_rows)
    assert report["plan"] == TILED_PLAN
    logical_nodes = int(report["logical_nodes"])
    assert int(report["workspace_nodes"]) == min(tile_rows, logical_nodes)
    estimate = int(report["workspace_estimate_bytes"])
    measured = int(report["measured_workspace_bytes"])
    assert estimate > 0
    assert measured > 0
    assert estimate == measured


@pytest.mark.parametrize("path_fixture", ("single_layer_path", "two_layer_path"))
@pytest.mark.parametrize("tile_rows", (2, 4, 8), ids=("rows-2", "rows-4", "rows-8"))
def test_tiled_walk_allocates_its_row_slabs_at_the_tile_from_its_first_allocation(
    request, path_fixture, dimer_atoms, tile_rows
):
    """The first allocation is the tile, not the graph.

    The walk publishes its row bound before the workspace exists, so the
    cursor's first allocation sizes the row slabs at the tile it then
    serves: the high-water row count is the tile, and only the graph-indexed
    views (and the two-layer plan's whole-graph ``h1``/``h1_adj``) keep the
    graph's extent. A limit at or above the graph's rows is one tile and the
    high-water is the graph's own count.
    """

    report = _tiled_plan(request.getfixturevalue(path_fixture), dimer_atoms, tile_rows)
    rows = int(report["logical_nodes"])
    assert int(report["workspace_rows_high_water"]) == min(tile_rows, rows)
    # The compact stream's per-edge views are the carving's largest tile: the
    # cursor's first allocation takes no per-edge storage at all, so the
    # high-water per-edge extent is exactly the published bound. At a limit
    # of eight the graph is one tile, so the bound is the graph's own count.
    assert int(report["workspace_edges_high_water"]) == int(report["workspace_edges"])


def test_untiled_evaluation_after_a_tiled_walk_regrows_the_workspace(
    single_layer_path, dimer_atoms
):
    """A tiled walk does not leave a tile-sized workspace to the next route.

    One evaluator runs the tiled walk at limit 2 and then the untiled staged
    evaluation of the same atoms: the full-window stream build regrows the
    row slabs, the graph-indexed views and the compact stream to the graph,
    so the evaluation is the fresh untiled route's result bitwise and the
    high-water row count is the graph's six rows.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(2)
        evaluator._set_use_tiled_execution(True)
        _prepare_graph(evaluator, dimer_atoms)
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            2,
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
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        _release(calculator)
    reference = _untiled_evaluation(single_layer_path, dimer_atoms)
    for key in ("energy", "energies", "forces", "stress"):
        np.testing.assert_array_equal(
            after_tiled[key],
            reference[key],
            err_msg=f"{key} untiled after a tiled walk",
        )
    assert int(report["workspace_rows_high_water"]) == 6
    # The untiled evaluation regrew the compact stream to the graph: the
    # high-water per-edge extent ends at the graph's own edge count, which
    # is the untiled capacity's.
    assert int(report["workspace_edges_high_water"]) == len(radii)
    assert int(report["workspace_edges_high_water"]) == int(report["workspace_edges"])


def _untiled_evaluation(path, atoms):
    """One fresh untiled staged evaluation under full retention."""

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
            result = _reduced_results(cursor.reduce_results(float(atoms.get_volume())))
        finally:
            del cursor
    finally:
        _release(calculator)
    return result


def test_tiled_walk_after_a_graph_rebuild_allocates_at_the_tile(
    single_layer_path, dimer_atoms
):
    """A rebuilt graph's first allocation is the tile again.

    The rebuild clears the published tile bounds beside the window, so the
    next tiled walk republishes them before its cursor exists: the first
    allocation after the rebuild is tile-sized, the graph-indexed views
    follow the new twelve-row graph, and the high-water row count stays the
    tile.
    """

    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(2)
        evaluator._set_use_tiled_execution(True)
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
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            2,
            float(larger.get_volume()),
        )
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        _release(calculator)
    assert int(report["workspace_rows_high_water"]) == 2
    assert int(report["logical_nodes"]) == len(larger)


def _staged(path, **request):
    """A staged calculator carrying one explicit request spelling."""

    from symmetrix import Symmetrix

    return Symmetrix(
        str(path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        **request,
    )


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_scalar_hidden_tiled_calculator(tmp_path, layers, precision):
    """Exercise the OFF-small channel and angular widths, including a partial tile."""
    from foundation_shape_matrix import make_shape_model
    from symmetrix import Symmetrix

    _init_kokkos()
    if precision == "float64" and native._kokkos_default_execution_space() in (
        "Hip",
        "HIP",
    ):
        pytest.skip("FP64 foundation stages require host or CUDA")
    model = tmp_path / "scalar.json"
    model.write_text(json.dumps(make_shape_model(96, 3, 0, layers)))
    atoms = _wide_dimer_atoms()

    def evaluate(pipeline, rows=None, **request):
        calc = Symmetrix(
            str(model), dtype=precision, execution_pipeline=pipeline, **request
        )
        try:
            if rows:
                calc.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
                    rows
                )
            calc.calculate(atoms.copy(), properties=["energy", "forces", "stress"])
            if rows:
                report = calc.evaluator.foundation_pipeline_report
                assert calc.execution_plan["selected_id"] == TILED_PLAN
                assert int(report["workspace_nodes"]) == min(len(atoms), rows)
                assert (
                    int(report["workspace_estimate_bytes"])
                    == int(report["measured_workspace_bytes"])
                    > 0
                )
            return {
                key: np.array(calc.results[key])
                for key in ("energy", "energies", "forces", "stress")
            }
        finally:
            _release(calc)

    whole = evaluate("whole-module")
    staged = evaluate("staged")
    for rows in (1, 4, 8):
        request = (
            {"_debug_execution_plan": TILED_PLAN}
            if rows == 8
            else {"use_tiled_execution": True}
        )
        tiled = evaluate("staged", rows, **request)
        for key, values in tiled.items():
            rtol, atol = (
                (1e-9, 1e-10)
                if precision == "float64"
                else {
                    "energy": (1e-5, 1e-6),
                    "energies": (1e-4, 1e-5),
                    "forces": (1e-4, 1e-5),
                    "stress": (2e-4, 2e-7),
                }[key]
            )
            for reference in (whole, staged):
                np.testing.assert_allclose(
                    values,
                    reference[key],
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"{key}, rows={rows}",
                )


@pytest.fixture(scope="module")
def field_path(tmp_path_factory, macefield_model_path):
    """A MACEField model (refused by the tiled request's family rule)."""

    from symmetrix.extract_mace_data import extract_mace_data

    output = tmp_path_factory.mktemp("tiled-plan-field") / "field.json"
    output.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path, species=[7, 13], head="mp-dielectric"
            ),
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return output


def test_tiled_plan_refuses_field_and_les_by_name(field_path, maceles_path):
    for path in (field_path, maceles_path):
        with pytest.raises(
            PolicyAdmissionError,
            match="one- and two-layer field-free standard MACE only",
        ):
            _staged(path, use_tiled_execution=True)


def test_tiled_plan_refuses_an_explicit_reuse_policy_by_name(single_layer_path):
    with pytest.raises(
        PolicyAdmissionError,
        match="foundation-pipeline-v3-tiled requires full-retention-v1",
    ):
        _staged(
            single_layer_path,
            use_tiled_execution=True,
            execution_mh0_state_policy="reuse-adjoints-v1",
        )


_DEVICE_BYTES = 32 * 1024**3

# The cursor's per-edge explicit geometry staging: three doubles of direction
# plus one double of radius per candidate edge.
_TILED_STAGING_BYTES_PER_EDGE = 4 * 8
# The plain water lists six directed edges and its largest row lists two, so a
# host graph's one-row tile holds the cursor's staging at the listed extent
# while the walk's tile-bounded estimate counts the tile's two edges: the
# admission counts 32 B x (6 - 2) = 128 B beyond the walk's own estimate.
_ONE_ROW_TILE_STAGING_BYTES = 128


def _water_atoms():
    """The first molecule of ``_wide_dimer_atoms``: three rows, one tile."""

    from ase import Atoms

    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _refused_requirement(path, atoms, *, tiled, tile_rows=None):
    """The staged plan's byte requirement, read off one refused preparation.

    The simulated device has nothing after the reserve, so the graph
    preparation refuses on the plan's bytes and quotes the requirement. The
    memory hook invalidates the prepared graph, so it is set before the
    preparation under test; a tiled request takes the same two hooks
    ``_tiled_plan`` uses.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    refusal = None
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        if tiled:
            evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
            evaluator._set_use_tiled_execution(True)
        evaluator._set_low_memory_device_memory_info_for_testing(
            _DEVICE_BYTES // 20, _DEVICE_BYTES
        )
        with pytest.raises(ValueError) as refused:
            _prepare_graph(evaluator, atoms)
        refusal = refused
    finally:
        _release(calculator)
    match = re.search(r"requires (\d+) device bytes", str(refusal.value))
    assert match, f"the refusal names no requirement: {refusal.value}"
    return int(match.group(1))


def _admitted_tiled_request(path, atoms, tile_rows, available_bytes):
    """An explicit tiled request whose preparation fits the simulated budget.

    The simulated free bytes are the reserve plus ``available_bytes``, so the
    request is admitted exactly while its requirement is at most that.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        evaluator._set_low_memory_device_memory_info_for_testing(
            _DEVICE_BYTES // 20 + available_bytes, _DEVICE_BYTES
        )
        _prepare_graph(evaluator, atoms)
    except BaseException:
        _release(calculator)
        raise
    return calculator


def test_tiled_request_is_admitted_between_its_tiled_and_untiled_bytes(
    single_layer_path, dimer_atoms
):
    """The admission sizes the tiled plan, not the untiled one.

    The tiled request's requirement covers the bytes its walk allocates and
    stays strictly below the untiled plan's, so a budget between the two
    admits the tiled request that the untiled requirement would refuse.
    """

    tile_rows = 2
    tiled_requirement = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=True, tile_rows=tile_rows
    )
    untiled_requirement = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=False
    )
    walk = _tiled_plan(single_layer_path, dimer_atoms, tile_rows)
    walk_bytes = int(walk["workspace_estimate_bytes"]) + int(walk["fixed_table_bytes"])
    assert walk_bytes <= tiled_requirement < untiled_requirement

    available_bytes = (tiled_requirement + untiled_requirement) // 2
    calculator = _admitted_tiled_request(
        single_layer_path, dimer_atoms, tile_rows, available_bytes
    )
    try:
        evaluator = calculator.evaluator
        assert calculator.execution_plan["available_bytes"] == available_bytes
        assert evaluator.foundation_pipeline_report["plan"] == TILED_PLAN
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            tile_rows,
            float(dimer_atoms.get_volume()),
        )
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        _release(calculator)
    measured = int(report["measured_workspace_bytes"])
    assert int(report["workspace_estimate_bytes"]) == measured
    assert measured + int(report["fixed_table_bytes"]) <= tiled_requirement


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


def test_tiled_requirement_counts_the_candidate_graph(single_layer_path, dimer_atoms):
    """The requirement is the walk's bytes plus the graph it is about to build.

    The tiled request's row tile is the whole graph, so every listed edge is
    inside it and the cursor stages nothing: the requirement is then the
    walk's estimate plus the fixed tables plus exactly the arrays the
    prepared graph allocates at the candidate's own counts.
    """

    tile_rows = len(dimer_atoms)
    tiled_requirement = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=True, tile_rows=tile_rows
    )
    walk = _tiled_plan(single_layer_path, dimer_atoms, tile_rows)
    walk_bytes = int(walk["workspace_estimate_bytes"]) + int(walk["fixed_table_bytes"])
    calculator = _admitted_tiled_request(
        single_layer_path, dimer_atoms, tile_rows, _DEVICE_BYTES // 20
    )
    try:
        evaluator = calculator.evaluator
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            tile_rows,
            float(dimer_atoms.get_volume()),
        )
        extents = dict(evaluator.execution_prepared_graph_extents)
        graph_bytes = evaluator.foundation_pipeline_tiled_graph_bytes(
            int(extents["num_neigh"]), int(extents["neigh_indices"]), False
        )
        reported_bytes = _reported_graph_bytes(evaluator)
    finally:
        _release(calculator)
    assert graph_bytes == reported_bytes
    assert tiled_requirement == walk_bytes + graph_bytes


def test_tiled_request_below_its_own_bytes_is_refused_by_name(
    single_layer_path, dimer_atoms
):
    """A budget one byte under the tiled requirement is refused by name.

    The request is judged against its own plan, so the quoted number is the
    tiled requirement, not the untiled plan's larger one, and the refusal
    leaves the walked workspace report as it was.
    """

    tile_rows = 2
    tiled_requirement = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=True, tile_rows=tile_rows
    )
    untiled_requirement = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=False
    )
    assert tiled_requirement < untiled_requirement
    report_keys = (
        "workspace_bytes",
        "workspace_nodes",
        "workspace_edges",
        "workspace_rows_high_water",
        "workspace_edges_high_water",
    )

    calculator = _admitted_tiled_request(
        single_layer_path,
        dimer_atoms,
        tile_rows,
        (tiled_requirement + untiled_requirement) // 2,
    )
    try:
        evaluator = calculator.evaluator
        xyz, radii = _cursor_inputs(evaluator, dimer_atoms)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator,
            xyz,
            radii,
            tile_rows,
            float(dimer_atoms.get_volume()),
        )
        before = {
            key: int(evaluator.foundation_pipeline_report[key]) for key in report_keys
        }
        # The earlier selection's bytes are reclaimable, so a wider budget
        # would let the request through on the previous plan's account. The
        # calculator's own re-arm drops that account without touching the
        # workspace the walk allocated; the new budget is the one the
        # request is judged against.
        evaluator._set_low_memory(False)
        evaluator._set_low_memory_device_memory_info_for_testing(
            _DEVICE_BYTES // 20 + tiled_requirement - 1, _DEVICE_BYTES
        )
        with pytest.raises(
            ValueError,
            match=re.escape(f"requires {tiled_requirement} device bytes"),
        ):
            _prepare_graph(evaluator, dimer_atoms)
        after = {
            key: int(evaluator.foundation_pipeline_report[key]) for key in report_keys
        }
    finally:
        _release(calculator)
    # The graph generation is invalidated before any selection runs
    # (mace_kokkos_factorized_lifecycle.cpp:695-699), so generation tokens
    # always change; only the plan's workspace report is compared.
    assert after == before


@pytest.mark.parametrize("path_fixture", ("single_layer_path", "two_layer_path"))
def test_tiled_requirement_equals_the_walk_bytes_and_the_graph_bytes_when_every_listed_edge_is_active(
    request, path_fixture
):
    """The planned requirement is the walk's terms plus the candidate graph.

    Three rows at tile rows 3 are one tile, and the water's six candidate
    edges are all inside the foundation cutoff, so the tile's active edges
    are its listed edges: the requirement then equals the walk's estimate
    plus the fixed tables plus the candidate graph's bytes in exact bytes.
    """

    path = request.getfixturevalue(path_fixture)
    atoms = _water_atoms()
    walk = _tiled_plan(path, atoms, 3)
    assert int(walk["workspace_edges"]) == 6
    # the requirement counts the candidate graph beside the walk's terms
    assert _refused_requirement(path, atoms, tiled=True, tile_rows=3) == (
        int(walk["workspace_estimate_bytes"])
        + int(walk["fixed_table_bytes"])
        + _candidate_graph_bytes(path, atoms, positions_geometry=False)
    )


def test_tiled_requirement_does_not_depend_on_an_earlier_graph(
    single_layer_path, dimer_atoms
):
    """The selection reads the candidate graph, never the earlier walk.

    An evaluator that first walked the plain water untiled reads the same
    requirement for the wide dimer as a fresh evaluator does: the earlier
    graph's published tile and capacity members do not leak into the
    candidate's estimate.
    """

    tile_rows = 2
    fresh = _refused_requirement(
        single_layer_path, dimer_atoms, tiled=True, tile_rows=tile_rows
    )
    _init_kokkos()
    calculator = _calculator(str(single_layer_path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        water = _water_atoms()
        _prepare_graph(evaluator, water)
        xyz, radii = _cursor_inputs(evaluator, water)
        cursor = native._make_foundation_pipeline_cursor(evaluator, xyz, radii, None)
        try:
            cursor.run_all()
            cursor.reduce_results(float(water.get_volume()))
        finally:
            del cursor
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        # One free byte leaves nothing after the reserve whatever the earlier
        # untiled plan reclaimed, so the request refuses on its own bytes.
        evaluator._set_low_memory_device_memory_info_for_testing(1, _DEVICE_BYTES)
        with pytest.raises(ValueError) as refused:
            _prepare_graph(evaluator, dimer_atoms)
        refusal = refused
    finally:
        _release(calculator)
    match = re.search(r"requires (\d+) device bytes", str(refusal.value))
    assert match, f"the refusal names no requirement: {refusal.value}"
    assert int(match.group(1)) == fresh


@pytest.mark.parametrize("path_fixture", ("single_layer_path", "two_layer_path"))
def test_tiled_requirement_follows_the_tile_bound_at_one_row_per_tile(
    request, path_fixture
):
    """The requirement is the tile's rows and the tile's largest degrees.

    One row per tile makes the row slab and the edge bound discriminating: a
    whole-graph slab would publish three rows instead of one, and the water
    lists six directed edges while the tile's largest row lists two, so an
    all-degrees bound would count six. Every listed edge is active here, so
    the walk's own bytes are exactly the tile's; the host graph then hands
    the cursor its ``xyz``/``radii`` at the six listed edges, while the
    walk's estimate counts that staging at the tile's two, so the
    requirement is the walk's bytes plus the fixed tables plus 128 B plus
    the candidate graph's bytes.
    """

    path = request.getfixturevalue(path_fixture)
    atoms = _water_atoms()
    tile_rows = 1
    report = _tiled_plan(path, atoms, tile_rows)
    requirement = _refused_requirement(path, atoms, tiled=True, tile_rows=tile_rows)
    assert int(report["workspace_nodes"]) == 1
    tile_edges = int(report["workspace_edges"])
    assert tile_edges < 6
    assert _ONE_ROW_TILE_STAGING_BYTES == _TILED_STAGING_BYTES_PER_EDGE * (
        6 - tile_edges
    )
    # the requirement counts the candidate graph beside the walk's terms
    assert requirement == (
        int(report["workspace_estimate_bytes"])
        + int(report["fixed_table_bytes"])
        + _ONE_ROW_TILE_STAGING_BYTES
        + _candidate_graph_bytes(path, atoms, positions_geometry=False)
    )


def _periodic_graph_inputs(evaluator, atoms):
    """The native periodic graph's topology, geometry and cutoff."""

    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    return (
        node_types,
        np.asarray(atoms.positions, dtype=np.float64).reshape(-1),
        cell.reshape(-1),
        np.asarray(np.linalg.inv(cell), dtype=np.float64).reshape(-1),
        float(evaluator.r_cut),
    )


def _candidate_graph_bytes(path, atoms, *, positions_geometry):
    """The candidate graph's planned bytes at the counts of its own graph.

    The graph is prepared on the route that builds the layout the planner
    counts, so the estimate an admission of that candidate makes is the one
    the requirement assertions add; no byte constant is pinned here.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_use_tiled_execution(True)
        if positions_geometry:
            evaluator._prepare_periodic_factorized_graph(
                *_periodic_graph_inputs(evaluator, atoms)
            )
        else:
            _prepare_graph(evaluator, atoms)
        extents = dict(evaluator.execution_prepared_graph_extents)
        return evaluator.foundation_pipeline_tiled_graph_bytes(
            len(atoms), int(extents["neigh_indices"]), positions_geometry
        )
    finally:
        _release(calculator)


def _periodic_tiled_walk(path, atoms, tile_rows):
    """The tiled walk over the native periodic graph, driven with empty inputs.

    The periodic graph carries positions geometry, so the route passes empty
    ``xyz``/``radii`` and the cursor reads the prepared geometry instead of
    staging a copy at the candidate extent.
    """

    _init_kokkos()
    calculator = _calculator(str(path))
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        inputs = _periodic_graph_inputs(evaluator, atoms)
        evaluator._prepare_periodic_factorized_graph(*inputs)
        evaluator._prepare_prepared_factorized_positions(inputs[1])
        empty = np.empty(0, dtype=np.float64)
        native.compute_tiled_foundation_pipeline_evaluation(
            evaluator, empty, empty, tile_rows, float(atoms.get_volume())
        )
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        _release(calculator)
    return report


def _periodic_requirement(path, atoms, tile_rows):
    """The tiled requirement of the native periodic graph, off one refusal."""

    _init_kokkos()
    calculator = _calculator(str(path))
    refusal = None
    try:
        evaluator = calculator.evaluator
        _full_retention(evaluator)
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(tile_rows)
        evaluator._set_use_tiled_execution(True)
        evaluator._set_low_memory_device_memory_info_for_testing(
            _DEVICE_BYTES // 20, _DEVICE_BYTES
        )
        with pytest.raises(ValueError) as refused:
            evaluator._prepare_periodic_factorized_graph(
                *_periodic_graph_inputs(evaluator, atoms)
            )
        refusal = refused
    finally:
        _release(calculator)
    match = re.search(r"requires (\d+) device bytes", str(refusal.value))
    assert match, f"the refusal names no requirement: {refusal.value}"
    return int(match.group(1))


def test_tiled_requirement_omits_the_cursor_staging_on_the_positions_geometry_route(
    single_layer_path,
):
    """A positions-geometry graph needs no explicit-geometry staging.

    The native periodic graph carries positions geometry, so the route drives
    the walk with empty ``xyz``/``radii`` and the cursor reads the prepared
    geometry: the requirement is the walk's estimate plus the fixed tables
    plus the device graph's bytes. The host route's requirement sits above it
    by its 128 B of staging, less the difference between the two graph terms'
    layouts.
    """

    atoms = _water_atoms()
    tile_rows = 1
    walk = _periodic_tiled_walk(single_layer_path, atoms, tile_rows)
    assert int(walk["workspace_edges"]) < 6
    graph_bytes = _candidate_graph_bytes(
        single_layer_path, atoms, positions_geometry=True
    )
    requirement = _periodic_requirement(single_layer_path, atoms, tile_rows)
    # the requirement counts the candidate graph beside the walk's terms
    assert requirement == (
        int(walk["workspace_estimate_bytes"])
        + int(walk["fixed_table_bytes"])
        + graph_bytes
    )
    host_requirement = _refused_requirement(
        single_layer_path, atoms, tiled=True, tile_rows=tile_rows
    )
    host_graph_bytes = _candidate_graph_bytes(
        single_layer_path, atoms, positions_geometry=False
    )
    # the host route stages the cursor's explicit ``xyz``/``radii`` and counts
    # the host graph's layout instead: no shift codes, no position geometry
    assert host_requirement == (
        requirement + _ONE_ROW_TILE_STAGING_BYTES + host_graph_bytes - graph_bytes
    )
