"""Retained foundation PipelineSession evaluation, reuse, and parity tests."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import family_registry
from symmetrix import pipeline_artifacts as artifacts
from symmetrix import prepare
from symmetrix.pipeline import Pipeline


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("mh0-staged-two-layer")
    return _write_model(directory, "model", _pipeline_capture_model())


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("mh0-staged-single-layer")
    return _write_model(directory, "model", _executable_single_layer_model())


@pytest.fixture(scope="module")
def macefield_path(tmp_path_factory, macefield_model_path):
    from symmetrix.extract_mace_data import extract_mace_data

    directory = tmp_path_factory.mktemp("mh0-staged-macefield")
    data = extract_mace_data(
        macefield_model_path, species=[7, 13], head="mp-dielectric"
    )
    return _write_model(directory, "model", data)


def _water_atoms():
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _dielectric_atoms():
    from ase.build import bulk

    return bulk("AlN", "wurtzite", a=3.112, c=4.982)


def _backend_key():
    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    space = native._kokkos_default_execution_space()
    if space == "Cuda":
        return "cuda"
    if space in ("Hip", "HIP"):
        return "hip"
    return "host"


@contextlib.contextmanager
def _admitted_handle(model_path, *, backend_key):
    """Build and admit an evaluator and stage bundle with no prepared graph."""

    path, model_data = artifacts.load_model(model_path)
    route = artifacts.resolve_route(model_data)
    entry = family_registry.declared_registry().by_key(route.family_key)
    target = prepare._foundation_target(backend_key)
    _recipe, stage_variants = prepare._stage_selection("MACE", backend_key)
    handle = artifacts.make_evaluator(
        path,
        model_data,
        route,
        target=target,
        precision="float32",
        cache_root=None,
    )
    artifacts.prepare_staged_artifacts(
        handle,
        path,
        dict(model_data),
        route,
        entry,
        target=target,
        precision="float32",
        cache_root=None,
        overrides={},
        stage_variants=stage_variants,
    )
    try:
        yield handle, route, model_data
    finally:
        handle.evaluator = None
        handle.calculator = None


@contextlib.contextmanager
def _admitted_session(model_path, atoms, *, backend_key, neighbor_skin=0.0):
    """Build and admit one retained foundation PipelineSession."""

    target = prepare._foundation_target(backend_key)
    pipeline = Pipeline(
        model_path,
        target=target,
        precision="float32",
        neighbor_skin=neighbor_skin,
    )
    with pipeline.prepare(atoms) as session:
        try:
            yield session, pipeline._route, pipeline._model_data
        finally:
            pipeline.close()


def _run_session_to_completion(session):
    while not session.finished:
        try:
            session.step()
        except StopIteration:
            break
    return dict(session._final_result)


def test_admit_reports_declared_stages(two_layer_path, single_layer_path):
    backend_key = _backend_key()
    atoms = _water_atoms()
    with _admitted_session(two_layer_path, atoms, backend_key=backend_key) as (
        session,
        route,
        model_data,
    ):
        assert session.stages == route.stage_order
        assert len(session.stages) == 9
        del model_data
    with _admitted_session(single_layer_path, atoms, backend_key=backend_key) as (
        session,
        route,
        model_data,
    ):
        assert session.stages == route.stage_order
        assert len(session.stages) == 5
        del model_data


def test_admit_refuses_mismatched_target(two_layer_path):
    from symmetrix import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    loaded = artifacts._loaded_pipeline_target()
    wrong = "sm_120" if loaded == "host" else "host"
    with pytest.raises(ValueError, match="does not match the loaded backend"):
        Pipeline(two_layer_path, target=wrong, precision="float32").prepare(
            _water_atoms()
        )


@pytest.mark.parametrize("case", ["two_layer", "macefield"])
def test_evaluate_matches_pipeline_session(case, two_layer_path, request):
    """The route's reduced result equals a public ``Pipeline`` session's.

    ``node_energies`` are bit-identical on every backend; the force/stress
    comparison is bounded by FP32 reverse noise. On ``sm_120`` repeats of the
    *same* entry point differ by up to 3.0e-07 (route runs 1-vs-2 and 1-vs-3:
    3.011e-07 and 2.129e-07; pipeline-vs-pipeline: 2.084e-07;
    route-vs-pipeline: 2.477e-07, with route0-vs-pipeline1 at 3.855e-07), so
    the device bound follows the ``test_mh1_pipeline_flip.py`` convention.
    The multithreaded host has the same reduction-order class: the field
    (MACEField) reverse is bit-identical at one OpenMP thread and differs by
    up to 2.697e-07 between the route and the session under the project's
    two-thread gate. The non-field host case remains exactly equal at two
    threads.
    """

    from symmetrix.pipeline import Pipeline

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    if case == "two_layer":
        model_path = two_layer_path
        atoms = _water_atoms()
        field = None
    else:
        model_path = request.getfixturevalue("macefield_path")
        atoms = _dielectric_atoms()
        field = [0.01, -0.02, 0.03]

    with _admitted_session(model_path, atoms, backend_key=backend_key) as (
        session,
        _route,
        _model_data,
    ):
        actual = session.evaluate(atoms, electric_field=field)
    pipeline = Pipeline(model_path, target=target, precision="float32")
    session = pipeline.prepare(atoms, electric_field=field)
    try:
        expected = _run_session_to_completion(session)
    finally:
        session.close()
        pipeline.close()

    device = backend_key in {"cuda", "hip"}
    noise_bounded = device or case == "macefield"
    for name in ("node_energies", "atom_forces", "stress"):
        if name == "node_energies":
            rtol, atol = (0.0, 0.0) if device else (1.0e-12, 1.0e-12)
        elif noise_bounded:
            rtol, atol = 0.0, 1.0e-6
        else:
            rtol, atol = 1.0e-12, 1.0e-12
        np.testing.assert_allclose(
            np.asarray(actual[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=rtol,
            atol=atol,
            err_msg=name,
        )


def test_close_is_idempotent_and_evaluate_refuses_after_close(two_layer_path):
    backend_key = _backend_key()
    atoms = _water_atoms()
    with _admitted_session(two_layer_path, atoms, backend_key=backend_key) as (
        session,
        _route,
        _model_data,
    ):
        session.evaluate(atoms)
        session.close()
        session.close()
        with pytest.raises(RuntimeError, match="closed"):
            session.evaluate(atoms)


def test_reused_candidate_graph_reclassifies_edges_crossing_cutoff(
    single_layer_path,
):
    """Edges entering or leaving r_cut on a reused graph must rebuild offsets.

    Regression test for commit 41bc4241: ``reuse_offsets`` skipped the
    active-edge count and scan on untiled evaluations whenever the candidate
    graph generation was unchanged, leaving stale compact slots when an edge
    exited ``r_cut`` into the skin or corrupting adjacent slots when an edge
    entered ``r_cut`` from the skin.
    """
    from symmetrix import Symmetrix

    r_cut = float(json.loads(Path(single_layer_path).read_text())["r_cut"])
    skin = 2.5
    inside = r_cut - 0.9
    outside = r_cut + 0.1
    assert abs(outside - inside) < 0.5 * skin

    for sequence in ((outside, inside), (inside, outside)):
        atoms = Atoms(
            numbers=[8, 1, 8],
            positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [sequence[0], 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        calc_whole = Symmetrix(
            str(single_layer_path),
            dtype="float32",
            execution_pipeline="whole-module",
            neighbor_skin=skin,
        )
        calc_staged = Symmetrix(
            str(single_layer_path),
            dtype="float32",
            execution_pipeline="staged",
            neighbor_skin=skin,
        )
        generations = []
        for distance in sequence:
            atoms.positions[2, 0] = distance
            atoms.calc = calc_whole
            energy_w = atoms.get_potential_energy()
            forces_w = atoms.get_forces()
            stress_w = atoms.get_stress()
            atoms.calc = calc_staged
            energy_s = atoms.get_potential_energy()
            forces_s = atoms.get_forces()
            stress_s = atoms.get_stress()
            session = calc_staged._mh0_staged_session
            token = (
                id(session._host_graph)
                if session._host_graph is not None
                else session._device_generation
            )
            generations.append(token)
            np.testing.assert_allclose(energy_s, energy_w, rtol=1.0e-5, atol=1.0e-6)
            np.testing.assert_allclose(forces_s, forces_w, rtol=1.0e-5, atol=1.0e-6)
            np.testing.assert_allclose(stress_s, stress_w, rtol=1.0e-5, atol=1.0e-6)
        assert generations[0] == generations[1] and generations[0] > 0


def test_session_reuses_its_cursor_across_an_in_skin_move(two_layer_path):
    """Two evaluations on one retained graph reuse the native cursor."""

    backend_key = _backend_key()
    atoms = _water_atoms()
    moved = atoms.copy()
    moved.positions[1, 1] += 0.02
    skin = 0.3

    with _admitted_session(
        two_layer_path, atoms, backend_key=backend_key, neighbor_skin=skin
    ) as (session, _route, _model_data):
        first = dict(session.evaluate(atoms))
        cursor = session._cursor
        second = dict(session.evaluate(moved))
        assert cursor is not None
        assert session._cursor is cursor
        # The generation is a topology identity: a geometry whose rebuilt
        # candidate list is unchanged keeps the cursor, and a changed node
        # count replaces it.
        session.evaluate(moved[:-1])
        assert session._cursor is not cursor

    device = backend_key in {"cuda", "hip"}
    for frame, actual in ((atoms, first), (moved, second)):
        with _admitted_session(
            two_layer_path, frame, backend_key=backend_key, neighbor_skin=skin
        ) as (fresh, _route, _model_data):
            expected = dict(fresh.evaluate(frame))
        for name in ("node_energies", "atom_forces", "stress"):
            np.testing.assert_allclose(
                np.asarray(actual[name], dtype=np.float64),
                np.asarray(expected[name], dtype=np.float64),
                rtol=0.0,
                atol=1.0e-6 if device and name != "node_energies" else 0.0,
                err_msg=name,
            )


# -- one session protocol ------------------------------------------------

_OBSERVER_BUDGET = 256 * 1024 * 1024
_RESULT_FIELDS = ("node_energies", "atom_forces", "stress")


def test_pipeline_session_satisfies_the_session_protocol(two_layer_path):
    from symmetrix.staged_session import StagedSession

    backend_key = _backend_key()
    atoms = _water_atoms()
    with _admitted_session(two_layer_path, atoms, backend_key=backend_key) as (
        session,
        route,
        _model_data,
    ):
        assert isinstance(session, StagedSession)
        assert session.stages == route.stage_order
        assert session.family == route.cursor_family
        assert tuple(session.bundle.records) == route.stage_order


def test_session_evaluate_matches_stepped_pipeline_walk(two_layer_path):
    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as stepped:
        expected = _run_session_to_completion(stepped)
        expected_volume = float(stepped._graph.volume)
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        produced = session.evaluate(atoms)
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=1.0e-12,
            atol=1.0e-12,
            err_msg=name,
        )
    assert produced["volume"] == expected_volume


def test_session_evaluate_reuses_the_prepared_graph(two_layer_path):
    """A second evaluation with the same request does not re-prepare."""

    from symmetrix.pipeline import Pipeline

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        first = session.evaluate(atoms)
        generation = session._graph.generation
        second = session.evaluate(atoms)
        assert session._graph.generation == generation
    device = backend_key in {"cuda", "hip"}
    for name in _RESULT_FIELDS:
        if device and name != "node_energies":
            # Default device force/stress reductions use atomic adds whose
            # order can shift by float64 round-off (~1e-16) across launches.
            np.testing.assert_allclose(
                np.asarray(second[name], dtype=np.float64),
                np.asarray(first[name], dtype=np.float64),
                rtol=0.0,
                atol=1.0e-12,
                err_msg=name,
            )
        else:
            np.testing.assert_array_equal(
                np.asarray(second[name]), np.asarray(first[name]), err_msg=name
            )


def test_session_captures_observer_fields_on_evaluate(two_layer_path):
    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        evaluator = session._handle.evaluator
        evaluator._set_factorized_observer(True, _OBSERVER_BUDGET)
        produced = session.evaluate(atoms)
        observed = dict(evaluator.foundation_pipeline_observer)
        assert observed
        for name in _RESULT_FIELDS:
            assert np.all(np.isfinite(np.asarray(produced[name], dtype=np.float64)))


def test_session_evaluate_re_prepares_when_the_field_changes(macefield_path):
    """A field the prepared graph does not hold re-prepares the session."""

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _dielectric_atoms()
    field = [0.01, -0.02, 0.03]
    with Pipeline(macefield_path, target=target, precision="float32").prepare(
        atoms, electric_field=field
    ) as fresh:
        expected = fresh.evaluate(atoms, electric_field=field)
    with Pipeline(macefield_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        prepared_graph = session._graph
        produced = session.evaluate(atoms, electric_field=field)
        # The request differs from the prepared one, so the session rebuilt
        # its prepared graph and cursor.
        assert session._graph is not prepared_graph
        np.testing.assert_array_equal(session._field, np.asarray(field))
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=0.0,
            atol=1.0e-6,
            err_msg=name,
        )


def test_session_evaluate_re_prepares_when_the_geometry_changes(two_layer_path):
    """A geometry the prepared graph does not hold re-prepares the session."""

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    moved = atoms.copy()
    moved.positions[0] += [0.03, 0.0, 0.0]
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        moved
    ) as fresh:
        expected = fresh.evaluate(moved)
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        prepared_graph = session._graph
        produced = session.evaluate(moved)
        assert session._graph is not prepared_graph
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=1.0e-12,
            atol=1.0e-12,
            err_msg=name,
        )


def test_session_evaluate_re_prepares_when_the_species_changes(two_layer_path):
    """A species change at identical geometry re-prepares the session.

    The route rebuilds its graph on every call, so the session must not walk
    the prepared graph with the old species: the transmuted request
    re-prepares and matches a fresh session prepared on it.
    """

    from symmetrix.pipeline import Pipeline

    target = prepare._foundation_target(_backend_key())
    atoms = _water_atoms()
    transmuted = atoms.copy()
    transmuted.numbers[1] = 8
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        transmuted
    ) as fresh:
        expected = fresh.evaluate(transmuted)
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        prepared_graph = session._graph
        produced = session.evaluate(transmuted)
        assert session._graph is not prepared_graph
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=1.0e-12,
            atol=1.0e-12,
            err_msg=name,
        )


def test_session_evaluate_re_prepares_when_the_periodicity_changes(two_layer_path):
    """A periodicity change at identical geometry re-prepares the session.

    The positions and cell are unchanged, so only the ``pbc`` request
    differs: the session must re-prepare and match a fresh non-periodic
    session instead of walking the periodic prepared graph.
    """

    from symmetrix.pipeline import Pipeline

    target = prepare._foundation_target(_backend_key())
    atoms = _water_atoms()
    opened = atoms.copy()
    opened.pbc = False
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        opened
    ) as fresh:
        expected = fresh.evaluate(opened)
    with Pipeline(two_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        prepared_graph = session._graph
        produced = session.evaluate(opened)
        assert session._graph is not prepared_graph
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=1.0e-12,
            atol=1.0e-12,
            err_msg=name,
        )


def test_session_evaluate_matches_the_tiled_route(single_layer_path):
    """The moved fixed-workspace branch drives the tiled native walk.

    The tiled plan is a device plan: on a host backend the request is refused
    by name, so the test skips rather than asserting a plan the host does not
    serve. On a device the moved geometry re-prepares the session's graph
    under the tiled plan, and the result must equal the staged route's tiled
    result. Dropping the untiled cursor (``session._cursor is None``) proves
    the tiled branch, not the cursor walk, produced it and keeps the first
    workspace allocation bounded to the tile.
    """

    from foundation_stage_test_utils import _wide_dimer_atoms
    from symmetrix.pipeline import Pipeline

    backend_key = _backend_key()
    if backend_key == "host":
        pytest.skip(
            "no tiled plan is served on the host: "
            "foundation-pipeline-v3-tiled requires a device backend"
        )
    target = prepare._foundation_target(backend_key)
    receiver_limit = 4
    atoms = _wide_dimer_atoms()
    moved = atoms.copy()
    moved.positions[0] += [0.05, 0.0, 0.0]
    with Pipeline(single_layer_path, target=target, precision="float32").prepare(
        moved
    ) as reference:
        expected = reference.evaluate(moved)
    with Pipeline(single_layer_path, target=target, precision="float32").prepare(
        atoms
    ) as session:
        evaluator = session._handle.evaluator
        evaluator._set_single_layer_workspace_receiver_limit_for_testing(receiver_limit)
        evaluator._set_mh0_state_policy("full-retention-v1", pin=True)
        evaluator._set_use_tiled_execution(True)
        produced = session.evaluate(moved)
        assert (
            evaluator.foundation_pipeline_report["plan"]
            == "foundation-pipeline-v3-tiled"
        )
        assert session._cursor is None
    for name in _RESULT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(produced[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=0.0,
            atol=1.0e-6,
            err_msg=name,
        )


def test_session_evaluate_reuses_cursor_and_host_topology_within_skin(two_layer_path):
    """An in-skin move reuses the session's host topology and native cursor."""

    from symmetrix.pipeline import Pipeline

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    moved = atoms.copy()
    moved.positions[1, 1] += 0.02
    skin = 0.3

    with Pipeline(
        two_layer_path, target=target, precision="float32", neighbor_skin=skin
    ).prepare(atoms) as session:
        first = session.evaluate(atoms)
        cursor = session._cursor
        host_graph = session._host_graph
        second = session.evaluate(moved)
        assert cursor is not None
        assert session._cursor is cursor
        if session.graph_backend == "host":
            assert host_graph is not None
            assert session._host_graph is host_graph
        # Atom-count change replaces the cursor and topology.
        session.evaluate(moved[:-1])
        assert session._cursor is not cursor

    device = backend_key in {"cuda", "hip"}
    for frame, actual in ((atoms, first), (moved, second)):
        with Pipeline(
            two_layer_path, target=target, precision="float32", neighbor_skin=skin
        ).prepare(frame) as fresh:
            expected = fresh.evaluate(frame)
        for name in _RESULT_FIELDS:
            np.testing.assert_allclose(
                np.asarray(actual[name], dtype=np.float64),
                np.asarray(expected[name], dtype=np.float64),
                rtol=0.0,
                atol=1.0e-6 if device and name != "node_energies" else 0.0,
                err_msg=name,
            )


def test_prepare_defers_cursor_when_use_tiled_execution_is_set(
    two_layer_path, monkeypatch
):
    """Preparing a session over a tiled handle never allocates a full-graph cursor."""

    from symmetrix import pipeline_artifacts as artifacts
    from symmetrix.pipeline import Pipeline

    backend_key = _backend_key()
    target = prepare._foundation_target(backend_key)
    atoms = _water_atoms()
    pipeline = Pipeline(two_layer_path, target=target, precision="float32")
    with pipeline.prepare(atoms) as seed:
        handle = seed._handle
        prepared = seed._prepared
        seed._owns_handle = False
    try:
        handle.evaluator._set_use_tiled_execution(True)
        called = False
        original = artifacts.make_session_cursor

        def _forbid_cursor(*args, **kwargs):
            nonlocal called
            called = True
            return original(*args, **kwargs)

        monkeypatch.setattr(artifacts, "make_session_cursor", _forbid_cursor)
        with pipeline.prepare(atoms, handle=handle, prepared=prepared) as session:
            assert not called
            assert session._cursor is None
            assert session._cursor_reuse_key is None
    finally:
        handle.evaluator = None
