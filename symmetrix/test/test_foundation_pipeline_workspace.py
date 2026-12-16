"""Pinned workspace-estimator contract for the staged MH-0 foundation routes.

The staged planner's byte estimate is a contract with three parts: the
retained node state (``2*phi0 + 4*a0 + 4*m0 + 2*phi1 + 3*scalar`` node
floats plus the four node scalars), the compact active stream cost of 64 B
per candidate edge, and the adjoint-reuse policy subtracting exactly the
bound slabs of the active route. The pins are the design values for three
species, 128 node scalars, and the capture model's ``{2, 3, 3, 2}`` R1 path
counts (40 angular components per node): 108,048 B/node retained, 53,248
B/node reclaimed under reuse. The byte formulas below are derived here
rather than imported so a run proves the native planner against an
independent arithmetic, in the style of ``_staged_workspace_bytes``.
"""

from __future__ import annotations

import gc
import json
from contextlib import contextmanager

import numpy as np
import pytest
from ase import Atoms
from symmetrix import Symmetrix
from symmetrix.neighbor_graph import build_host_neighbor_graph

from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _water_atoms,
)
from test_macefield_foundation_stage import (  # noqa: F401 - register fixtures
    _dielectric_fixture,
    _open_staged_field,
    macefield_json_path,
    staged_bundle,
)
from test_mh0_staged_route import _backend_key
from test_single_layer_foundation_pipeline import _executable_single_layer_model

CHANNELS = 128
DESIGN_NODES = 5_000
RETAINED_NODE_STATE_BYTES = 108_048
RECLAIMED_NODE_STATE_BYTES = 53_248
EDGE_TERM_BYTES = 64
# The staged cursor also uploads its per-edge explicit geometry staging
# (three doubles of direction plus one of radius), so the untiled estimate's
# per-candidate-edge increment is the stream term plus this staging; the
# measured peak counts it too, so the two agree (the tiled branch's
# accounting, carried into the untiled estimate).
GEOMETRY_STAGING_BYTES = 4 * 8
STAGED_CANDIDATE_ID = "foundation-pipeline-v2-active-csr"


def _route_geometry(model):
    """The estimator's model inputs: species, hidden rows, phi components, basis."""
    types = len(model["atomic_numbers"])
    hidden = (int(model["L_max"]) + 1) ** 2
    single_layer = bool(model.get("single_layer_readout"))
    if single_layer:
        phi_components = 0
    elif "A1_weights" in model:
        phi_components = sum(
            (2 * l_value + 1) * (len(weights) // (CHANNELS * CHANNELS))
            for l_value, weights in enumerate(model["A1_weights"])
        )
    else:
        counts = {}
        for path in model["execution_contracts"]["R1"]["paths"]:
            output_l = int(path["output_l"])
            counts[output_l] = counts.get(output_l, 0) + 1
        phi_components = sum(
            (2 * l_value + 1) * count for l_value, count in counts.items()
        )
    # The R0 basis is read from the model's R0 contract, never a literal.
    basis = int(model["execution_contracts"]["R0"]["radial_embedding"])
    return types, hidden, phi_components, single_layer, basis


def _bound_node_bytes(types, hidden, phi_components, single_layer, basis):
    """The bound adjoint slabs the active route reclaims under reuse.

    Single-layer binds phi0_adj/a0_adj/m0_adj; two-layer and MACEField also
    bind a1_adj, phi1_adj and the m0/h1 pair, matching Task 1's table.
    """
    phi0 = 16 * types * basis
    a0 = 16 * CHANNELS
    m0 = hidden * CHANNELS
    phi1 = phi_components * CHANNELS
    bound = phi0 + a0 + m0
    if not single_layer:
        bound += a0 + m0 + phi1
    return 4 * bound


def _stream_bytes(nodes, edges, types):
    """Independent mirror of the compact active stream byte cost.

    Per candidate edge: four compact identity arrays plus the receiver
    adapter slot (20 B), packed geometry plus the R0 spline coordinate and
    interval (24 B), the R1 spline coordinate and interval (8 B), and the
    three directed force floats (12 B).
    """
    per_edge = 4 * 4 + 4 + (4 * 4 + 4 + 4) + (4 + 4) + 3 * 4
    assert per_edge == EDGE_TERM_BYTES
    return (nodes + 1) * 4 + 2 * nodes * (types + 1) * 4 + edges * per_edge


def _prepare(evaluator, atoms):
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
    return len(graph.sources)


def _staged_candidate_bytes(calculator):
    staged = [
        candidate
        for candidate in calculator.execution_plan["candidates"]
        if candidate["id"] == STAGED_CANDIDATE_ID
    ]
    assert len(staged) == 1
    assert staged[0]["estimated_bytes"] is not None
    return int(staged[0]["estimated_bytes"])


def _planned_capacity(evaluator):
    """Node and edge counts the candidate estimate is quoted for.

    Device backends reserve allocation headroom, so the planned capacity
    exceeds the active graph there; the host plans the exact counts.
    """
    return (
        int(evaluator.execution_planned_feature_node_capacity),
        int(evaluator.execution_planned_edge_capacity),
    )


@contextmanager
def _staged_arm(model_path, atoms, policy):
    """One staged calculator with the policy pinned before graph planning."""
    calculator = _calculator(model_path)
    evaluator = calculator.evaluator
    evaluator._set_mh0_state_policy(policy)
    try:
        edges = _prepare(evaluator, atoms)
        yield calculator, evaluator, edges
    finally:
        calculator.evaluator = None
        gc.collect()


def _design_structure(cell):
    return Atoms(
        "HCOOH",
        scaled_positions=(
            (0.0, 0.0, 0.0),
            (0.2, 0.2, 0.0),
            (0.4, 0.1, 0.1),
            (0.3, 0.4, 0.0),
            (0.1, 0.3, 0.2),
        ),
        cell=[cell, cell, cell],
        pbc=True,
    ).repeat((10, 10, 10))


@pytest.fixture(scope="module")
def design_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("foundation-workspace-estimator") / "capture.json"
    path.write_text(
        json.dumps(_pipeline_capture_model((1, 6, 8)), separators=(",", ":"))
    )
    return path


@pytest.fixture(scope="module")
def design_structure():
    return _design_structure(6.0)


def test_two_layer_node_state_pins_retained_and_reuse(
    design_model_path, design_structure
):
    model = json.loads(design_model_path.read_text())
    types, hidden, phi_components, single_layer, basis = _route_geometry(model)
    assert (types, hidden, phi_components, single_layer, basis) == (
        3,
        4,
        40,
        False,
        64,
    )
    nodes = len(design_structure)
    assert nodes == DESIGN_NODES

    with _staged_arm(design_model_path, design_structure, "full-retention-v1") as (
        _,
        evaluator,
        edges,
    ):
        report = dict(evaluator.foundation_pipeline_report)
        assert report["state_policy"] == "full-retention-v1"
        assert int(report["reused_state_bytes"]) == 0
        assert int(report["logical_workspace_bytes"]) == (
            RETAINED_NODE_STATE_BYTES * nodes
            + _stream_bytes(nodes, edges, types)
            + 2 * nodes * 4
        )

    with _staged_arm(design_model_path, design_structure, "reuse-adjoints-v1") as (
        _,
        evaluator,
        edges,
    ):
        report = dict(evaluator.foundation_pipeline_report)
        assert report["state_policy"] == "reuse-adjoints-v1"
        assert int(report["reused_state_bytes"]) == (RECLAIMED_NODE_STATE_BYTES * nodes)
        assert int(report["logical_workspace_bytes"]) == (
            (RETAINED_NODE_STATE_BYTES - RECLAIMED_NODE_STATE_BYTES) * nodes
            + _stream_bytes(nodes, edges, types)
            + 2 * nodes * 4
        )


def test_staged_candidate_estimate_reflects_active_policy(
    design_model_path, design_structure
):
    model = json.loads(design_model_path.read_text())
    types, hidden, phi_components, single_layer, basis = _route_geometry(model)

    planned = []
    with _staged_arm(design_model_path, design_structure, "full-retention-v1") as (
        calculator,
        evaluator,
        _,
    ):
        retained = _staged_candidate_bytes(calculator)
        planned.append(_planned_capacity(evaluator))
    with _staged_arm(design_model_path, design_structure, "reuse-adjoints-v1") as (
        calculator,
        evaluator,
        _,
    ):
        reuse = _staged_candidate_bytes(calculator)
        planned.append(_planned_capacity(evaluator))

    # Both arms plan the same graph, and the subtraction is per planned node.
    assert planned[0] == planned[1]
    assert retained > reuse
    assert retained - reuse == (
        _bound_node_bytes(types, hidden, phi_components, single_layer, basis)
        * planned[0][0]
    )


def test_edge_term_costs_64_bytes_of_stream_plus_32_of_geometry_staging_per_edge(
    design_model_path,
):
    dense = _design_structure(6.0)
    sparse = _design_structure(10.0)
    assert len(dense) == len(sparse) == DESIGN_NODES

    with _staged_arm(design_model_path, dense, "full-retention-v1") as (
        calculator,
        evaluator,
        dense_edges,
    ):
        dense_estimate = _staged_candidate_bytes(calculator)
        dense_nodes, dense_planned = _planned_capacity(evaluator)
    with _staged_arm(design_model_path, sparse, "full-retention-v1") as (
        calculator,
        evaluator,
        sparse_edges,
    ):
        sparse_estimate = _staged_candidate_bytes(calculator)
        sparse_nodes, sparse_planned = _planned_capacity(evaluator)

    assert dense_edges > sparse_edges
    # Equal node counts leave only the per-candidate-edge term: the compact
    # stream's 64 bytes plus the cursor's 32 bytes of geometry staging,
    # quoted for the planned edge capacity.
    assert dense_nodes == sparse_nodes
    assert dense_estimate - sparse_estimate == (
        (EDGE_TERM_BYTES + GEOMETRY_STAGING_BYTES) * (dense_planned - sparse_planned)
    )


def test_single_layer_policy_subtracts_bound_slabs(tmp_path_factory):
    model = _executable_single_layer_model()
    path = tmp_path_factory.mktemp("single-layer-workspace") / "model.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    atoms = _water_atoms()
    types, hidden, phi_components, single_layer, basis = _route_geometry(model)
    assert single_layer and phi_components == 0
    nodes = len(atoms)
    with _staged_arm(path, atoms, "full-retention-v1") as (
        calculator,
        evaluator,
        _,
    ):
        retained = _staged_candidate_bytes(calculator)
        planned_nodes, _ = _planned_capacity(evaluator)
    with _staged_arm(path, atoms, "reuse-adjoints-v1") as (calculator, evaluator, _):
        reuse = _staged_candidate_bytes(calculator)
        assert _planned_capacity(evaluator)[0] == planned_nodes
        report = dict(evaluator.foundation_pipeline_report)
        assert report["state_policy"] == "reuse-adjoints-v1"
        assert int(report["reused_state_bytes"]) == (
            _bound_node_bytes(types, hidden, 0, True, basis) * nodes
        )

    # The estimate is quoted for the planned node capacity.
    assert retained > reuse
    assert retained - reuse == (
        _bound_node_bytes(types, hidden, 0, True, basis) * planned_nodes
    )


def test_single_layer_workspace_estimate_and_allocated_bytes_are_pinned(
    tmp_path_factory,
):
    """The single-layer plan holds 41,488 B/node, not 58,896.

    The order has no R1/A1/M1 leg, so the ``a1``, ``a1_adj``, ``m1`` and
    ``m1_adj`` views are never read: the estimator's single-layer float sum
    drops them (``4*a0`` to ``2*a0``, ``3*scalar`` to ``1*scalar``) and the
    workspace ensure leaves them empty. At this three-node, six-edge water
    fixture that is 41,488 B/node plus the 64 B/edge stream and the two int
    maps. Both figures are absolute pins: the logical estimate is the
    report's staging-free expression, and the allocated figure the workspace
    ensure stores adds the cursor's per-edge geometry staging (four doubles
    per candidate edge), which the untiled estimate counts.
    """
    model = _executable_single_layer_model()
    path = tmp_path_factory.mktemp("single-layer-workspace-pin") / "model.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    atoms = _water_atoms()
    calculator = _calculator(path)
    evaluator = calculator.evaluator
    evaluator._set_mh0_state_policy("full-retention-v1")
    try:
        calculator.get_potential_energy(atoms)
        report = dict(evaluator.foundation_pipeline_report)
    finally:
        calculator.evaluator = None
        gc.collect()
    assert int(report["logical_workspace_bytes"]) == 124_960
    # The allocated figure is the workspace ensure's estimate, which counts
    # the cursor's per-edge geometry staging (four doubles per candidate
    # edge) on top of the staging-free logical expression: 124,960 + 6 * 32
    # at this six-candidate-edge fixture.
    assert int(report["workspace_bytes"]) == 125_152


def test_macefield_policy_subtracts_bound_slabs(macefield_json_path, staged_bundle):
    model = json.loads(macefield_json_path.read_text())
    types, hidden, phi_components, single_layer, basis = _route_geometry(model)
    atoms = _dielectric_fixture()

    estimates = []
    planned_nodes = None
    for policy in ("full-retention-v1", "reuse-adjoints-v1"):
        with _open_staged_field(
            macefield_json_path, staged_bundle["records"]
        ) as calculator:
            evaluator = calculator.evaluator
            evaluator._set_mh0_state_policy(policy)
            _prepare(evaluator, atoms)
            estimates.append(_staged_candidate_bytes(calculator))
            arm_nodes, _ = _planned_capacity(evaluator)
            if planned_nodes is None:
                planned_nodes = arm_nodes
            assert arm_nodes == planned_nodes

    retained, reuse = estimates
    assert retained > reuse
    assert retained - reuse == (
        _bound_node_bytes(types, hidden, phi_components, single_layer, basis)
        * planned_nodes
    )


# The deterministic selection's own workspace accounting, on the CUDA
# execution space: the ordered stress fold's per-block partials — nine folded
# slot sums, one double each, per 128-thread block over 32*nodes warp-per-row
# threads. The block width is foundation_stress_block_threads
# (libsymmetrix/source/mace_kokkos.hpp:144), the fold's launch is
# libsymmetrix/source/mace_kokkos_evaluate.cpp:738-739, and the accounting
# adds 9*blocks doubles at
# libsymmetrix/source/mace_kokkos_foundation_pipeline.cpp:788-813.
STRESS_BLOCK_THREADS = 128
STRESS_ROW_THREADS = 32
STRESS_SLOTS = 9


def test_deterministic_selection_counts_the_source_row_index(tmp_path):
    """The deterministic selection's estimate adds exactly its own bytes.

    Two staged sessions of the same graph, one with
    ``execution_deterministic``: the switched session's index is built (its
    read-back describes the graph) and its workspace estimate exceeds the
    default session's by exactly the index's two int views, plus the ordered
    stress fold's per-block partials on the CUDA execution space (the host
    backend keeps the Kokkos stress reduction, which allocates none). With
    the switch off nothing is built, so the default session's estimate keeps
    the number the route reported before the deterministic branch.
    """

    path = tmp_path / "capture.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = _water_atoms()

    def workspace_bytes(execution_deterministic):
        calculator = Symmetrix(
            str(path),
            dtype="float32",
            execution_pipeline="staged",
            execution_deterministic=execution_deterministic,
        )
        try:
            calculator.calculate(atoms, properties=["energy", "forces", "stress"])
            evaluator = calculator.evaluator
            report = dict(evaluator.foundation_pipeline_report)
            index = None
            if execution_deterministic:
                index = evaluator._foundation_pipeline_source_row_index_for_testing()
            return int(report["workspace_bytes"]), index
        finally:
            calculator.evaluator = None

    default_bytes, default_index = workspace_bytes(False)
    switched_bytes, switched_index = workspace_bytes(True)
    assert default_index is None
    # The two int32 views: nodes+1 row offsets and one edge slot per
    # compact edge, the shapes the read-back itself reports.
    nodes = int(switched_index["nodes"])
    offsets = np.asarray(switched_index["source_row_offsets"])
    row_edges = np.asarray(switched_index["source_row_edges"])
    assert offsets.size == nodes + 1
    index_bytes = np.dtype(np.int32).itemsize * (offsets.size + row_edges.size)
    # The ordered stress fold's partials are counted only where the loaded
    # selection allocates them: ceil(32*nodes/128) blocks of nine doubles.
    expected = index_bytes
    if _backend_key() == "cuda":
        blocks = (
            STRESS_ROW_THREADS * nodes + STRESS_BLOCK_THREADS - 1
        ) // STRESS_BLOCK_THREADS
        expected += STRESS_SLOTS * blocks * np.dtype(np.float64).itemsize
    assert switched_bytes - default_bytes == expected
