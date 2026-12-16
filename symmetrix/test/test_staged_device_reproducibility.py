"""The staged device route's reproducibility gap, stated as a test.

On the CUDA device backend (sm_120) the MH0 staged route's default
variants leave forces and stress not bitwise reproducible from one
evaluation to the next: the rendered
reverse stages and the finalize kernel combine partial sums with unordered
atomic adds, so the reduction order — and with it ULP-scale bits — varies run
to run.  The three sites:

- ``libsymmetrix/source/jit_stage_render_r0.cpp`` (the ``r0_reverse`` body's
  warp-leader tail, lines 471-475): two warp leaders add into one per-edge
  force with fp32 atomics at R0 width 64;
- ``libsymmetrix/source/jit_stage_render_r1.cpp`` (the packed-edge
  ``r1_reverse`` body, lines 2186-2192): the source adjoint is scattered with
  fp32 atomics;
- ``libsymmetrix/source/mace_kokkos_foundation_pipeline.cpp``
  (``foundation_pipeline_forces_kernel``, lines 1021-1023): per-atom forces are
  scattered with fp64 atomics.

Whole-module reduces each edge in a fixed order and stores the result in
fp64, so it stays bitwise reproducible.  The energy is bitwise in every
observed round; the plain single-layer staged case on the host graph is
bitwise and is the control below.  The user-facing statement of the gap is
``docs/user/execution.md``; the developer statement, with the sites, is
``docs/developer/pipeline_lockstep.md``.  The spec has no reproducibility
requirement, and the parity gates' tolerances are unaffected.  The opt-in
``deterministic`` variants, the ordered finalize and the ordered stress
fold that ``execution_deterministic`` selects close the three sites; their
bitwise tests are in this module below.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from foundation_stage_test_utils import _pipeline_capture_model, _water_atoms
from test_mh0_staged_route import _backend_key
from test_single_layer_foundation_pipeline import _executable_single_layer_model
from test_staged_alchemical_native import _strong_model

from symmetrix import Symmetrix, pipeline_artifacts
from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    HOST_STAGE_VARIANTS,
)
from symmetrix.mace_alchemical import AlchemicalConfig
from symmetrix.pipeline_artifacts import AlchemicalGraph

ROUNDS = 5
PROPERTIES = ["energy", "forces", "stress"]

# The recorded bound of the gap this module documents: ten times the largest
# difference observed across twenty rounds in one process and ten fresh
# processes per case (cuda13-sm120, the three cases below), rounded up to one
# significant digit — forces 1.676380634e-08 -> 2e-07, stress
# 9.022187619e-12 -> 1e-10, both maxima on the alchemical staged case.  The
# energy was bitwise in every round of every case; the control case was
# bitwise throughout.
STAGED_DEVICE_FORCE_REPRODUCIBILITY_BOUND = 2e-7
STAGED_DEVICE_STRESS_REPRODUCIBILITY_BOUND = 1e-10

# case id -> (model key, kokkos request, route graph backend, calculator
# neighbor backend).  The two-layer case's device graph needs the periodic
# cell of ``_water_atoms`` and the positive ``neighbor_skin`` the calculator
# carries by default.
_CASES = {
    "alchemical-strong": ("strong", False, "host", "host"),
    "two-layer-device-graph": ("capture", True, "device", "kokkos"),
    "single-layer-host-graph": ("single-layer", False, "host", "host"),
}


@pytest.fixture(scope="module")
def _model_paths(tmp_path_factory):
    """The three model files the measured cases evaluate."""

    directory = tmp_path_factory.mktemp("staged-device-reproducibility")
    capture = directory / "capture.json"
    capture.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    strong = directory / "strong.json"
    _strong_model(capture, strong)
    single_layer = directory / "single-layer.json"
    single_layer.write_text(
        json.dumps(_executable_single_layer_model(), separators=(",", ":"))
    )
    return {"strong": strong, "capture": capture, "single-layer": single_layer}


def _calculator(model_path, model_key):
    kwargs = {}
    if model_key == "strong":
        kwargs["alchemical"] = AlchemicalConfig(
            groups=[[(0, 8)], [(0, 1)]], weights=(0.35, 0.65)
        )
    return Symmetrix(
        str(model_path), dtype="float32", execution_pipeline="staged", **kwargs
    )


def _observe(calculator, atoms):
    calculator.calculate(atoms, properties=PROPERTIES)
    return (
        float(np.asarray(calculator.results["energy"])),
        np.array(calculator.results["forces"], copy=True),
        np.array(calculator.results["stress"], copy=True),
    )


# The conftest's matrix compaction keeps only the first parametrize id under
# the default profile: ``alchemical-strong``, the drifting alchemical case,
# which runs and asserts on every backend.  The two-layer device-graph case
# and the single-layer control run under ``-m extended``.
@pytest.mark.parametrize("case", list(_CASES))
def test_repeated_staged_evaluations_reproduce_within_the_recorded_bound(
    case, _model_paths, monkeypatch
):
    """Repeated staged evaluations of one graph agree as the gap allows.

    On the host backend every case is bitwise.  On a device backend the two
    drifting cases agree within the recorded bound (the unordered atomic
    reductions of the module docstring), the control stays bitwise, and the
    energy is bitwise in every case: the gap moves ULP-scale force and stress
    bits only.
    """

    model_key, kokkos, route_backend, neighbor_backend = _CASES[case]
    if kokkos:
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    else:
        monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    calculator = _calculator(_model_paths[model_key], model_key)
    atoms = _water_atoms()
    try:
        samples = [_observe(calculator, atoms) for _ in range(ROUNDS)]
        # The case must run the graph it names; a silent fallback to another
        # graph backend would stop sampling the measured case.
        session = calculator._mh0_staged_session
        assert session.graph_backend == route_backend
        assert calculator.neighbor_graph_backend == neighbor_backend

        first = samples[0]
        bitwise = case == "single-layer-host-graph" or _backend_key() == "host"
        for index, (energy, forces, stress) in enumerate(samples[1:], start=2):
            assert energy == first[0], f"round {index}: the energy drifted"
            if bitwise:
                np.testing.assert_array_equal(
                    forces, first[1], err_msg=f"round {index}"
                )
                np.testing.assert_array_equal(
                    stress, first[2], err_msg=f"round {index}"
                )
            else:
                # The staged device reproducibility gap (the module
                # docstring): forces and stress agree only within the
                # recorded bound.
                np.testing.assert_allclose(
                    forces,
                    first[1],
                    rtol=0,
                    atol=STAGED_DEVICE_FORCE_REPRODUCIBILITY_BOUND,
                    err_msg=f"round {index}",
                )
                np.testing.assert_allclose(
                    stress,
                    first[2],
                    rtol=0,
                    atol=STAGED_DEVICE_STRESS_REPRODUCIBILITY_BOUND,
                    err_msg=f"round {index}",
                )
    finally:
        calculator.evaluator = None


# The opt-in deterministic r0_reverse variant, the fix for the first site
# above: the same baseline arithmetic with the multi-warp force tail
# replaced by shared partials and one fixed-order per-edge add, selected
# through the per-stage variant argument.  With the default variant this
# checkpoint's field drifted in three of five walks (max 3.73e-09); with
# the variant selected it is bitwise across ten walks of one prepared
# graph on every backend (the host backend is bitwise already).
DETERMINISTIC_R0_REVERSE_WALKS = 10


def test_staged_r0_reverse_deterministic_directed_forces_are_bitwise_across_walks(
    _model_paths, monkeypatch
):
    """Ten walks of one prepared graph with the deterministic r0_reverse
    variant selected reproduce the checkpoint's directed_forces bitwise."""

    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    # Select the variant through the existing per-stage variant argument:
    # patch the concrete variant table the staged route resolves its
    # bundle from, the same seam the conftest's deterministic reverse pin
    # uses for r1_reverse.
    import symmetrix.foundation_pipeline_stages as stage_tables

    monkeypatch.setattr(
        stage_tables,
        "DEFAULT_STAGE_VARIANTS",
        {**DEFAULT_STAGE_VARIANTS, "r0_reverse": "deterministic"},
    )
    monkeypatch.setattr(
        stage_tables,
        "HOST_STAGE_VARIANTS",
        {**HOST_STAGE_VARIANTS, "r0_reverse": "deterministic"},
    )
    calculator = _calculator(_model_paths["strong"], "strong")
    atoms = _water_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        session = calculator._mh0_staged_session
        # The request reached the loaded bundle, not a default one.
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        assert session.graph_backend == "host"
        assert calculator.neighbor_graph_backend == "host"
        alchemical = AlchemicalGraph(
            inputs=calculator._mace_inputs(atoms),
            topology=calculator._alchemical_topology,
            slot_weights=tuple(calculator.alchemical.weights),
            version=calculator.alchemical.version,
        )
        graph = pipeline_artifacts.prepare_graph(
            session._handle,
            session._pipeline._model_data,
            session._route,
            atoms,
            alchemical=alchemical,
        )
        session._bind_alchemical_weights(graph, alchemical)
        first = None
        for walk in range(1, DETERMINISTIC_R0_REVERSE_WALKS + 1):
            cursor = pipeline_artifacts.make_foundation_cursor(
                session._handle, graph, None
            )
            cursor.run_until("r0_reverse")
            view = cursor.state_view()
            assert view["fields"]["directed_forces"][
                "valid"
            ], f"walk {walk}: directed_forces is not valid at r0_reverse"
            forces = np.array(cursor._state_field("directed_forces"), copy=True)
            if first is None:
                first = forces
                continue
            np.testing.assert_array_equal(forces, first, err_msg=f"walk {walk}")
    finally:
        calculator.evaluator = None


# The opt-in deterministic r1_reverse device variant, the fix for the
# second site above: the packed_edge arithmetic with whole-module's
# source-row ownership, selected through the per-stage variant argument.
# One block per source row walks its incoming edges through the
# evaluator's source-row index in the index's order and writes each
# h1_adj element of the row once, and the per-edge force folds its
# per-warp partials in a fixed warp order behind one barrier per edge
# slot, so no atomic scheduling can move the bits.  With the default
# variant this checkpoint's h1_adj drifted in walk 4 (max 1.86e-09);
# with the variant selected both fields are bitwise across ten walks
# of one prepared graph on every backend.
DETERMINISTIC_R1_REVERSE_WALKS = 10

# The tolerance recorded for the deterministic r1_reverse body against the
# packed_edge body on the same prepared graph: the same per-edge terms in
# another order, so the difference is fp32 reassociation only — of the
# row's edge accumulation for h1_adj, and of the fixed-order fold of the
# per-warp force partials for directed_forces (packed_edge sums the same
# warps through unordered atomics).
R1_REVERSE_DETERMINISTIC_H1_ADJ_ATOL = 1e-5
R1_REVERSE_DETERMINISTIC_FORCE_ATOL = 1e-6


def _select_stage_variants(monkeypatch, variants):
    """Patch the concrete variant tables the staged route resolves its
    bundle from (the seam the r0 test above uses)."""

    import symmetrix.foundation_pipeline_stages as stage_tables

    monkeypatch.setattr(
        stage_tables,
        "DEFAULT_STAGE_VARIANTS",
        {**DEFAULT_STAGE_VARIANTS, **variants},
    )
    monkeypatch.setattr(
        stage_tables,
        "HOST_STAGE_VARIANTS",
        {**HOST_STAGE_VARIANTS, **variants},
    )


def _walk_to_r1_reverse(calculator, atoms):
    """Walk one prepared graph to the r1_reverse checkpoint and read back
    the stage's h1_adj and directed_forces."""

    session = calculator._mh0_staged_session
    alchemical = AlchemicalGraph(
        inputs=calculator._mace_inputs(atoms),
        topology=calculator._alchemical_topology,
        slot_weights=tuple(calculator.alchemical.weights),
        version=calculator.alchemical.version,
    )
    graph = pipeline_artifacts.prepare_graph(
        session._handle,
        session._pipeline._model_data,
        session._route,
        atoms,
        alchemical=alchemical,
    )
    session._bind_alchemical_weights(graph, alchemical)
    cursor = pipeline_artifacts.make_foundation_cursor(session._handle, graph, None)
    cursor.run_until("r1_reverse")
    view = cursor.state_view()
    assert view["fields"]["h1_adj"]["valid"], "h1_adj is not valid at r1_reverse"
    assert view["fields"]["directed_forces"][
        "valid"
    ], "directed_forces is not valid at r1_reverse"
    return (
        np.array(cursor._state_field("h1_adj"), copy=True),
        np.array(cursor._state_field("directed_forces"), copy=True),
    )


def test_staged_r1_reverse_deterministic_h1_adj_is_bitwise_across_walks(
    _model_paths, monkeypatch
):
    """Ten walks of one prepared graph with both deterministic variants
    selected reproduce the checkpoint's h1_adj and directed_forces
    bitwise."""

    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    _select_stage_variants(
        monkeypatch,
        {"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    calculator = _calculator(_model_paths["strong"], "strong")
    atoms = _water_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        # The request reached the loaded bundle, not a default one.
        assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        first = None
        for walk in range(1, DETERMINISTIC_R1_REVERSE_WALKS + 1):
            h1_adj, directed_forces = _walk_to_r1_reverse(calculator, atoms)
            if first is None:
                first = (h1_adj, directed_forces)
                continue
            np.testing.assert_array_equal(
                h1_adj, first[0], err_msg=f"walk {walk}: h1_adj"
            )
            np.testing.assert_array_equal(
                directed_forces, first[1], err_msg=f"walk {walk}: directed_forces"
            )
    finally:
        calculator.evaluator = None


def test_staged_r1_reverse_deterministic_matches_packed_edge(_model_paths, monkeypatch):
    """The deterministic r1_reverse body keeps the packed_edge numerics.

    On the same prepared graph the deterministic body's h1_adj and
    directed_forces at the r1_reverse checkpoint agree with the packed_edge
    body's within the tolerance recorded above: the same per-edge terms in
    another order.  A wrong fold is stable too, so this is the case that
    separates a correct port from a body that is merely bitwise.
    """

    if _backend_key() == "host":
        pytest.skip(
            "the comparison is against the device packed_edge body; the "
            "host backend serves the host deterministic body"
        )
    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    atoms = _water_atoms()
    try:
        default_calculator = _calculator(_model_paths["strong"], "strong")
        default_calculator.calculate(atoms, properties=PROPERTIES)
        assert default_calculator.staged_stage_variants["r1_reverse"] == "packed_edge"
        packed_edge_h1_adj, packed_edge_forces = _walk_to_r1_reverse(
            default_calculator, atoms
        )
    finally:
        default_calculator.evaluator = None
    _select_stage_variants(monkeypatch, {"r1_reverse": "deterministic"})
    try:
        deterministic_calculator = _calculator(_model_paths["strong"], "strong")
        deterministic_calculator.calculate(atoms, properties=PROPERTIES)
        assert (
            deterministic_calculator.staged_stage_variants["r1_reverse"]
            == "deterministic"
        )
        h1_adj, forces = _walk_to_r1_reverse(deterministic_calculator, atoms)
    finally:
        deterministic_calculator.evaluator = None
    np.testing.assert_allclose(
        h1_adj,
        packed_edge_h1_adj,
        rtol=0,
        atol=R1_REVERSE_DETERMINISTIC_H1_ADJ_ATOL,
        err_msg="h1_adj differs from the packed_edge body",
    )
    np.testing.assert_allclose(
        forces,
        packed_edge_forces,
        rtol=0,
        atol=R1_REVERSE_DETERMINISTIC_FORCE_ATOL,
        err_msg="directed_forces differs from the packed_edge body",
    )


# The opt-in ordered finalize, the fix for the third site above: with a
# deterministic reverse-stage variant selected, the finalize's per-atom
# scatter accumulates each feature row's force in a fixed order (one warp
# per feature row; the row's incoming edges through the evaluator's
# source-row index, its outgoing edges through receiver_offsets) and
# stores it once, instead of the unordered fp64 atomicAdd scatter. With
# both deterministic variants selected, the energy, forces and stress of
# the two drifting cases are then bitwise across ten calculator
# evaluations on every backend (the host backend is bitwise already; the
# ordered accumulate is the device kernel branch).
ORDERED_FINALIZE_EVALUATIONS = 10


def _assert_bitwise_across_evaluations(case, model_paths, monkeypatch):
    """Run one of the drifting cases with both deterministic variants
    selected and assert ten calculator evaluations agree bitwise."""

    model_key, kokkos, route_backend, neighbor_backend = _CASES[case]
    if kokkos:
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    else:
        monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    _select_stage_variants(
        monkeypatch,
        {"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    calculator = _calculator(model_paths[model_key], model_key)
    atoms = _water_atoms()
    try:
        samples = [
            _observe(calculator, atoms) for _ in range(ORDERED_FINALIZE_EVALUATIONS)
        ]
        # The deterministic request reached the loaded bundle, and the case
        # still runs the graph it names; a silent fallback to a default
        # bundle or another graph backend would stop sampling the case.
        session = calculator._mh0_staged_session
        assert session.graph_backend == route_backend
        assert calculator.neighbor_graph_backend == neighbor_backend
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        first = samples[0]
        for index, (energy, forces, stress) in enumerate(samples[1:], start=2):
            assert energy == first[0], f"round {index}: the energy drifted"
            np.testing.assert_array_equal(forces, first[1], err_msg=f"round {index}")
            np.testing.assert_array_equal(stress, first[2], err_msg=f"round {index}")
    finally:
        calculator.evaluator = None


def test_staged_deterministic_alchemical_case_is_bitwise_across_evaluations(
    _model_paths, monkeypatch
):
    """Ten evaluations of the alchemical staged case with both
    deterministic variants reproduce energy, forces and stress bitwise."""

    _assert_bitwise_across_evaluations("alchemical-strong", _model_paths, monkeypatch)


def test_staged_deterministic_two_layer_device_graph_case_is_bitwise_across_evaluations(
    _model_paths, monkeypatch
):
    """Ten evaluations of the plain two-layer staged case over the Kokkos
    device graph with both deterministic variants reproduce energy,
    forces and stress bitwise."""

    _assert_bitwise_across_evaluations(
        "two-layer-device-graph", _model_paths, monkeypatch
    )


# The tolerance recorded for the ordered finalize's forces against the
# default finalize's on the same prepared graph: the same per-edge terms
# in another order, so the difference is the fp64 reassociation of each
# feature row's accumulation plus the fp32 stage reassociation that
# selecting the deterministic variants already carries (the r1 body's
# row-ordered h1_adj fold and the r0 body's fixed-order force tail).
ORDERED_FINALIZE_FORCE_ATOL = 1e-5


def test_staged_ordered_finalize_forces_match_the_default_path(
    _model_paths, monkeypatch
):
    """The ordered finalize keeps the default finalize's force terms.

    On the same prepared graph the ordered path's forces agree with the
    default finalize's within the tolerance recorded above: the same
    per-edge terms accumulated in another order. A wrong fold is stable
    too, so this is the case that separates a correct ordered accumulate
    from a kernel that is merely bitwise.
    """

    if _backend_key() == "host":
        pytest.skip(
            "the ordered finalize is the device kernel branch; the host "
            "backend keeps the unchanged host finalize for both selections"
        )
    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    atoms = _water_atoms()
    try:
        default_calculator = _calculator(_model_paths["strong"], "strong")
        default_calculator.calculate(atoms, properties=PROPERTIES)
        assert default_calculator.staged_stage_variants["r0_reverse"] == "baseline"
        assert default_calculator.staged_stage_variants["r1_reverse"] == "packed_edge"
        default_forces = np.array(default_calculator.results["forces"], copy=True)
    finally:
        default_calculator.evaluator = None
    _select_stage_variants(
        monkeypatch,
        {"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    try:
        ordered_calculator = _calculator(_model_paths["strong"], "strong")
        ordered_calculator.calculate(atoms, properties=PROPERTIES)
        assert ordered_calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        ordered_forces = np.array(ordered_calculator.results["forces"], copy=True)
    finally:
        ordered_calculator.evaluator = None
    np.testing.assert_allclose(
        ordered_forces,
        default_forces,
        rtol=0,
        atol=ORDERED_FINALIZE_FORCE_ATOL,
        err_msg="the ordered finalize's forces differ from the default path's",
    )


# The stress fold across blocks: the stress kernel folds its 128-thread
# blocks' partials into the stress slots with an unordered fp64 atomicAdd
# (``foundation_pipeline_stress_kernel``'s tail, ``mace_kokkos_evaluate.cpp``),
# so a graph that spans several stress blocks keeps a drift in stress even
# with the deterministic stages and the ordered finalize. The fixtures
# above stay inside one block (four receiver rows per 128-thread block);
# a 4x4x4 supercell of the water cell spans forty-eight. With both
# deterministic variants selected the fold runs in block order, each
# stress slot written once from the block partials, under the same
# selection that takes the ordered finalize, so energy, forces and stress
# are bitwise across ten evaluations.
MULTI_BLOCK_STRESS_EVALUATIONS = 10
# 4x4x4 repeat of ``_water_atoms()``: 192 feature rows (64 water
# molecules); the stress launch gives one 32-lane warp per receiver row
# and folds 128-thread blocks, so the graph spans ceil(192/4) = 48 stress
# blocks.
MULTI_BLOCK_STRESS_ROWS = 192
MULTI_BLOCK_STRESS_BLOCKS = 48


def _multi_block_atoms():
    return _water_atoms().repeat((4, 4, 4))


def test_staged_deterministic_multi_block_stress_is_bitwise_across_evaluations(
    _model_paths, monkeypatch
):
    """Ten evaluations of a forty-eight-stress-block staged case with both
    deterministic variants reproduce energy, forces and stress bitwise."""

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    _select_stage_variants(
        monkeypatch,
        {"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    calculator = _calculator(_model_paths["capture"], "capture")
    atoms = _multi_block_atoms()
    try:
        assert len(atoms) == MULTI_BLOCK_STRESS_ROWS
        # One 32-lane warp per receiver row, four warps per 128-thread
        # stress block: the case spans the multi-block fold it names.
        assert (len(atoms) + 3) // 4 == MULTI_BLOCK_STRESS_BLOCKS
        samples = [
            _observe(calculator, atoms) for _ in range(MULTI_BLOCK_STRESS_EVALUATIONS)
        ]
        # The deterministic request reached the loaded bundle, and the
        # case still runs the Kokkos device graph it names.
        session = calculator._mh0_staged_session
        assert session.graph_backend == "device"
        assert calculator.neighbor_graph_backend == "kokkos"
        assert calculator.staged_stage_variants["r0_reverse"] == "deterministic"
        assert calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        first = samples[0]
        for index, (energy, forces, stress) in enumerate(samples[1:], start=2):
            assert energy == first[0], f"round {index}: the energy drifted"
            np.testing.assert_array_equal(forces, first[1], err_msg=f"round {index}")
            np.testing.assert_array_equal(stress, first[2], err_msg=f"round {index}")
    finally:
        calculator.evaluator = None


# The tolerance recorded for the ordered stress fold against the default
# fold's on the same prepared graph: the same per-block terms in another
# order, plus the default fold's own multi-block drift (its block
# atomicAdds are unordered, so the default path's stress itself moves
# between evaluations). Measured on this case, one fresh device process:
# max|dS| 1.5e-18 against a default arm whose own run-to-run drift is
# 8.7e-19, at stress magnitudes of 1.9e-3; the bound keeps the margin the
# force tolerance above carries.
ORDERED_FINALIZE_STRESS_ATOL = 1e-15


def test_staged_multi_block_ordered_stress_matches_the_default_path(
    _model_paths, monkeypatch
):
    """The ordered stress fold keeps the default fold's stress terms.

    On the same prepared supercell the ordered path's stress agrees with
    the default path's within the tolerance recorded above: the same
    per-block terms folded in another order. A wrong fold is stable too,
    so this is the case that separates a correct ordered fold from a
    kernel that is merely bitwise.
    """

    if _backend_key() == "host":
        pytest.skip(
            "the ordered stress fold is the device kernel branch; the "
            "host backend keeps the unchanged host stress reduction for "
            "both selections"
        )
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    atoms = _multi_block_atoms()
    try:
        default_calculator = _calculator(_model_paths["capture"], "capture")
        default_calculator.calculate(atoms, properties=PROPERTIES)
        assert default_calculator.staged_stage_variants["r0_reverse"] == "baseline"
        assert default_calculator.staged_stage_variants["r1_reverse"] == "packed_edge"
        default_stress = np.array(default_calculator.results["stress"], copy=True)
    finally:
        default_calculator.evaluator = None
    _select_stage_variants(
        monkeypatch,
        {"r0_reverse": "deterministic", "r1_reverse": "deterministic"},
    )
    try:
        ordered_calculator = _calculator(_model_paths["capture"], "capture")
        ordered_calculator.calculate(atoms, properties=PROPERTIES)
        assert ordered_calculator.staged_stage_variants["r1_reverse"] == "deterministic"
        ordered_stress = np.array(ordered_calculator.results["stress"], copy=True)
    finally:
        ordered_calculator.evaluator = None
    np.testing.assert_allclose(
        ordered_stress,
        default_stress,
        rtol=0,
        atol=ORDERED_FINALIZE_STRESS_ATOL,
        err_msg="the ordered stress fold differs from the default path's",
    )


# The deterministic selection's own workspace accounting: the estimate
# counts the source-row index's two int views (nodes+1 offsets plus one
# edge slot per compact edge) and, on the CUDA execution space, the ordered
# stress fold's per-block partials — nine folded slot sums, one double
# each, per 128-thread stress block over the node rows with one 32-lane
# warp per row (the constants of foundation_stress_block_threads and the
# fold's launch shape in mace_kokkos_evaluate.cpp).
STRESS_BLOCK_THREADS = 128
STRESS_ROW_THREADS = 32
STRESS_SLOTS = 9


def test_deterministic_selection_workspace_counts_index_and_partials(
    _model_paths, monkeypatch
):
    """The switched session's workspace estimate adds exactly its own bytes.

    Two staged sessions of the same graph, one with
    ``execution_deterministic``: the estimate difference is the
    source-row index's two int views on every backend, plus the ordered
    stress fold's per-block partials on the CUDA execution space (the host
    backend keeps the Kokkos stress reduction, which allocates no
    partials). Both are derived from the shapes the read-back reports and
    the fold's own launch constants.
    """

    monkeypatch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
    atoms = _water_atoms()
    estimates = {}
    index = None
    for switched in (False, True):
        calculator = Symmetrix(
            str(_model_paths["capture"]),
            dtype="float32",
            execution_pipeline="staged",
            execution_deterministic=switched,
        )
        try:
            calculator.calculate(atoms, properties=PROPERTIES)
            evaluator = calculator.evaluator
            estimates[switched] = int(
                dict(evaluator.foundation_pipeline_report)["workspace_bytes"]
            )
            if switched:
                index = evaluator._foundation_pipeline_source_row_index_for_testing()
        finally:
            calculator.evaluator = None

    offsets = np.asarray(index["source_row_offsets"])
    row_edges = np.asarray(index["source_row_edges"])
    nodes = int(index["nodes"])
    assert offsets.size == nodes + 1
    index_bytes = np.dtype(np.int32).itemsize * (offsets.size + row_edges.size)
    expected = index_bytes
    if _backend_key() == "cuda":
        blocks = (
            STRESS_ROW_THREADS * nodes + STRESS_BLOCK_THREADS - 1
        ) // STRESS_BLOCK_THREADS
        expected += STRESS_SLOTS * blocks * np.dtype(np.float64).itemsize
    assert estimates[True] - estimates[False] == expected
