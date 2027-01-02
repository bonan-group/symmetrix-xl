"""The staged route's device neighbor graph.

The MH0 staged cursor can run from a topology the native periodic builder
owns.  These tests cover the geometry-only positions entry that gives that
cursor its positions provenance without an evaluation, the shared request
rules, and parity against the host-graph staged route and whole-module.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from foundation_stage_test_utils import _pipeline_capture_model
from test_execution_pipeline_switch import _assert_staged_results_match
from test_mh0_staged_route import (
    _admitted_handle,
    _backend_key,
    _run_session_to_completion,
    _water_atoms,
    _write_model,
    single_layer_path,
    two_layer_path,
)
from symmetrix import family_registry, neighbor_graph
from symmetrix import pipeline_artifacts as artifacts
from symmetrix import prepare
from symmetrix.pipeline import PipelineSession

PROPERTIES = ["energy", "forces", "stress"]


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("staged-device-graph")
    return _write_model(directory, "model", _pipeline_capture_model())


def _flat(values):
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def _as_results(reduced):
    """Shape one staged reduced result for the shared calculator assertion."""

    energies = np.asarray(reduced["node_energies"], dtype=np.float64)
    return SimpleNamespace(
        results={
            "energy": float(np.sum(energies)),
            "energies": energies,
            "forces": np.asarray(reduced["atom_forces"], dtype=np.float64),
            "stress": np.asarray(reduced["stress"], dtype=np.float64),
        }
    )


def test_geometry_only_positions_entry_requires_a_prepared_graph(two_layer_path):
    with _admitted_handle(two_layer_path, backend_key=_backend_key()) as (
        handle,
        _route,
        _model_data,
    ):
        evaluator = handle.evaluator
        positions = _flat(_water_atoms().positions)
        with pytest.raises(ValueError, match="prepared graph"):
            evaluator._prepare_prepared_factorized_positions(positions)


def test_geometry_only_positions_entry_admits_a_staged_cursor(two_layer_path):
    """A positions-only refresh gives a cursor built without edge arrays."""

    from symmetrix import symmetrix as native
    from symmetrix.pipeline import Pipeline

    skin = 0.3
    atoms = _water_atoms()
    moved = atoms.copy()
    moved.positions[1, 1] += 0.02  # inside half the skin
    empty = np.empty(0, dtype=np.float64)
    target = prepare._foundation_target(_backend_key())

    with _admitted_handle(two_layer_path, backend_key=_backend_key()) as (
        handle,
        _route,
        _model_data,
    ):
        evaluator = handle.evaluator
        species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
        node_types = np.asarray(
            [species[int(z)] for z in atoms.numbers], dtype=np.int32
        )
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        device_graph = evaluator._prepare_periodic_factorized_graph(
            node_types,
            _flat(atoms.positions),
            _flat(cell),
            _flat(np.linalg.inv(cell)),
            float(evaluator.r_cut) + skin,
        )
        evaluations = evaluator.factorized_prepared_evaluation_count
        actual = []
        for frame in (atoms, moved):
            generation = evaluator._prepare_prepared_factorized_positions(
                _flat(frame.positions)
            )
            assert generation == device_graph["generation"]
            assert evaluator.factorized_prepared_evaluation_count == evaluations
            cursor = native._make_foundation_pipeline_cursor(
                evaluator, empty, empty, None
            )
            cursor.run_all()
            actual.append(_as_results(dict(cursor.reduce_results(frame.get_volume()))))
            cursor = None

    pipeline = Pipeline(two_layer_path, target=target, precision="float32")
    expected = []
    for frame in (atoms, moved):
        session = pipeline.prepare(frame)
        try:
            expected.append(_as_results(_run_session_to_completion(session)))
        finally:
            session.close()
    pipeline.close()
    assert len(actual) == 2
    for reference, result in zip(expected, actual):
        _assert_staged_results_match(reference, result, PROPERTIES)


SKIN = 0.3
TWO_LAYER_ROUTE = artifacts.RouteInfo(
    family_key="MACE",
    model_type="MACE",
    route="two_layer",
    stage_order=(),
    field_enabled=False,
)


def _periodic_atoms(count, pbc=True):
    side = int(np.ceil(count ** (1.0 / 3.0)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:count]
    numbers = np.where(np.arange(count) % 2 == 0, 1, 8)
    return Atoms(
        numbers, positions=1.5 * grid, cell=np.diag([1.5 * side + 1.0] * 3), pbc=pbc
    )


class _StubCursor:
    """A cursor that returns fixed reduced arrays for a fake evaluator."""

    def __init__(self, num_atoms, field):
        self.num_atoms = num_atoms
        self.field = None if field is None else np.array(field, copy=True)
        self.resets = 0
        self.geometry = None

    def reset(self):
        self.resets += 1

    def update_geometry(self, xyz, radii):
        self.geometry = (np.asarray(xyz), np.asarray(radii))

    def run_all(self):
        return None

    def reduce_results(self, volume):
        return {
            "node_energies": np.full(self.num_atoms, -1.5),
            "atom_forces": np.zeros((self.num_atoms, 3)),
            "stress": np.zeros((3, 3)),
            "polarization": np.array([0.5, -0.25, 0.125]),
        }


def _stub_cursors(records):
    """Replace native cursor construction; record every ``(graph, cursor)``."""

    def make_cursor(handle, graph, field):
        cursor = _StubCursor(len(graph.atoms), field)
        records.append((graph, cursor))
        return cursor

    return make_cursor


class _FakeEvaluator:
    """The evaluator surface the staged route touches, with call records."""

    def __init__(self):
        self.atomic_numbers = [1, 8]
        self.r_cut = 2.5
        self.streamed_edges_mode = "direct"
        self.factorized_execution_profile = "direct_fixed_weight"
        self.has_field_coupling = False
        self.atomic_energies = [0.0, -1.0]
        self.generation = 0
        self.graph_calls = []
        self.host_graph_calls = []
        self.position_calls = []

    @property
    def factorized_graph_generation(self):
        return self.generation

    def _prepare_periodic_factorized_graph(
        self, node_types, positions, cell, inverse_cell, neighbor_cutoff
    ):
        self.generation += 1
        self.graph_calls.append(
            {
                "node_types": np.array(node_types, copy=True),
                "positions": positions.copy(),
                "cell": cell.copy(),
                "inverse_cell": inverse_cell.copy(),
                "neighbor_cutoff": neighbor_cutoff,
            }
        )
        return {"generation": self.generation, "num_edges": 4 * len(node_types)}

    def _prepare_prepared_factorized_positions(
        self, positions, *, images_aligned=False
    ):
        self.position_calls.append(positions.copy())
        return self.generation

    def _prepare_factorized_graph(self, *topology):
        self.host_graph_calls.append(topology)
        self.generation += 1
        return self.generation


def _fake_route(evaluator, *, neighbor_skin=SKIN, route=TWO_LAYER_ROUTE):
    entry = family_registry.declared_registry().by_key(route.family_key)
    stub_pipeline = SimpleNamespace(
        _model_data={},
        _entry=entry,
        precision="float32",
    )
    seed = Atoms(
        numbers=[],
        positions=np.empty((0, 3), dtype=np.float64),
        cell=np.eye(3, dtype=np.float64),
        pbc=False,
    )
    empty_graph = artifacts.CursorGraph(
        atoms=seed,
        route=route,
        volume=1.0,
        payload={},
        cutoff=float(evaluator.r_cut),
        neighbor_skin=float(neighbor_skin),
        effective_cutoff=float(evaluator.r_cut) + float(neighbor_skin),
        active_edges=0,
        candidate_edges=0,
        generation=0,
    )
    return PipelineSession(
        pipeline=stub_pipeline,
        handle=artifacts.EvaluatorHandle(evaluator=evaluator),
        prepared=artifacts.PreparedArtifacts(
            records={}, generations={}, bundle_generation=0, cache_root=None
        ),
        cursor=None,
        carrier=None,
        graph=empty_graph,
        field=None,
        route=route,
        owns_handle=False,
    )


def _refuse_host_graph(atoms, cutoff):
    raise AssertionError(f"the staged route must not build a host graph at {cutoff}")


def _record_host_graph(records):
    """Stand in for the host builder with one recorded edge per call."""

    def build(atoms, cutoff):
        records.append(float(cutoff))
        count = len(atoms)
        return neighbor_graph.HostNeighborGraph(
            receivers=np.zeros(1, dtype=np.int32),
            sources=np.array([count - 1], dtype=np.int32),
            shifts=np.zeros((1, 3), dtype=np.int32),
            num_neigh=np.bincount([0], minlength=count).astype(np.int32),
        )

    return build


def _pin_execution_space(monkeypatch, space):
    from symmetrix import symmetrix as native

    monkeypatch.setattr(native, "_kokkos_default_execution_space", lambda: space)


def test_staged_route_uses_the_device_builder_for_an_explicit_kokkos_request(
    monkeypatch,
):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    atoms = _periodic_atoms(4)
    cursors = []
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors(cursors))

    reduced = route.evaluate(atoms, neighbor_backend="kokkos")

    assert len(evaluator.graph_calls) == 1
    assert len(evaluator.position_calls) == 1
    assert route.graph_backend == "device"
    call = evaluator.graph_calls[0]
    assert call["neighbor_cutoff"] == evaluator.r_cut + SKIN
    np.testing.assert_array_equal(call["positions"], atoms.positions.reshape(-1))
    graph, cursor = cursors[0]
    assert graph.positions_geometry is True
    assert graph.generation == evaluator.generation
    assert graph.payload["xyz"].size == graph.payload["radius"].size == 0
    assert cursor.num_atoms == len(atoms)
    assert reduced["volume"] == atoms.get_volume()


@pytest.mark.parametrize(
    ("execution_space", "count", "expected"),
    (
        ("Cuda", 1, True),
        ("Cuda", 32, True),
        ("HIP", 500, True),
        ("Cuda", 512, True),
        ("OpenMP", 4096, False),
        ("Serial", 4096, False),
    ),
)
def test_staged_route_automatic_takes_the_device_graph_on_every_accelerator_cell(
    monkeypatch, execution_space, count, expected
):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    host_builds = []
    _pin_execution_space(monkeypatch, execution_space)
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    route.evaluate(_periodic_atoms(count), neighbor_backend="automatic")

    assert (len(evaluator.graph_calls) == 1) is expected
    assert (len(host_builds) == 1) is not expected
    assert route.graph_backend == ("device" if expected else "host")


def test_shared_automatic_rule_keeps_the_whole_module_minimum():
    """The staged band must not lower the rule the whole-module route shares."""

    assert (
        neighbor_graph.STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS
        < neighbor_graph.AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS
    )
    for count, expected in ((32, False), (511, False), (512, True)):
        assert (
            neighbor_graph.use_device_neighbor_graph("automatic", True, count, "Cuda")
            is expected
        )
    assert (
        neighbor_graph.use_device_neighbor_graph(
            "automatic",
            True,
            32,
            "Cuda",
            minimum_atoms=neighbor_graph.STAGED_AUTOMATIC_KOKKOS_NEIGHBOR_MIN_ATOMS,
        )
        is True
    )


@pytest.mark.parametrize("space", ("OpenMP", "Serial"))
def test_staged_route_host_execution_space_never_calls_the_device_builder(
    monkeypatch, space
):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    host_builds = []
    _pin_execution_space(monkeypatch, space)
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    for _ in range(2):
        route.evaluate(_periodic_atoms(4096), neighbor_backend="automatic")

    assert evaluator.graph_calls == []
    # The second evaluation reused the candidate topology of the first one.
    assert len(host_builds) == 1


def test_staged_route_host_graph_reuses_the_topology_within_the_skin(monkeypatch):
    """The host branch keeps its candidate topology while the geometry holds."""

    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    host_builds = []
    _pin_execution_space(monkeypatch, "Serial")
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    atoms = _periodic_atoms(4)
    for step in range(3):
        moved = atoms.copy()
        moved.positions[:, 0] += 0.01 * step  # inside half the 0.3 A skin
        route.evaluate(moved, neighbor_backend="automatic")

    assert route.graph_backend == "host"
    assert len(host_builds) == 1
    # Every evaluation still prepares the native graph over the new positions.
    assert len(evaluator.host_graph_calls) == 3

    escaped = atoms.copy()
    escaped.positions[0, 0] += 2.0 * SKIN
    route.evaluate(escaped, neighbor_backend="automatic")
    assert len(host_builds) == 2

    route.evaluate(escaped[:-1], neighbor_backend="automatic")
    assert len(host_builds) == 3

    retyped = escaped.copy()
    retyped.numbers[0] = 8 if retyped.numbers[0] == 1 else 1
    route.evaluate(retyped, neighbor_backend="automatic")
    assert len(host_builds) == 4


def test_staged_route_host_graph_rebuilds_every_call_at_a_zero_skin(monkeypatch):
    """A zero skin keeps the documented exact rebuild of every evaluation."""

    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator, neighbor_skin=0.0)
    host_builds = []
    _pin_execution_space(monkeypatch, "Serial")
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    atoms = _periodic_atoms(4)
    moved = atoms.copy()
    moved.positions[:, 0] += 0.01
    route.evaluate(atoms, neighbor_backend="automatic")
    route.evaluate(moved, neighbor_backend="automatic")

    assert len(host_builds) == 2


def test_staged_route_host_graph_reuses_across_an_isotropic_expansion(monkeypatch):
    """A scaled expansion keeps the candidate topology; a contraction past
    the bound rebuilds it."""

    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    host_builds = []
    _pin_execution_space(monkeypatch, "Serial")
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    atoms = _periodic_atoms(4)
    route.evaluate(atoms, neighbor_backend="automatic")
    expanded = atoms.copy()
    expanded.set_cell(np.asarray(atoms.cell) * 1.05, scale_atoms=True)
    route.evaluate(expanded, neighbor_backend="automatic")
    assert len(host_builds) == 1
    assert route.graph_backend == "host"

    squeezed = atoms.copy()
    squeezed.set_cell(np.asarray(atoms.cell) * 0.85, scale_atoms=True)
    route.evaluate(squeezed, neighbor_backend="automatic")
    assert len(host_builds) == 2


def _host_reuse_atoms(count=40):
    side = int(np.ceil(count ** (1.0 / 3.0)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:count]
    numbers = np.where(np.arange(count) % 2 == 0, 1, 8)
    return Atoms(
        numbers,
        positions=2.0 * grid,
        cell=np.diag([2.0 * side + 2.0] * 3),
        pbc=True,
    )


def test_staged_host_topology_reuse_matches_a_fresh_build(two_layer_path, monkeypatch):
    """A topology retained across a scaled cell matches a fresh host graph."""

    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    builds = []
    original = neighbor_graph.build_host_neighbor_graph

    def counting(atoms, cutoff):
        builds.append(float(cutoff))
        return original(atoms, cutoff)

    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", counting)
    reused = Symmetrix(
        str(two_layer_path),
        dtype="float32",
        neighbor_skin=SKIN,
        execution_pipeline="staged",
    )
    fresh = Symmetrix(
        str(two_layer_path),
        dtype="float32",
        neighbor_skin=SKIN,
        execution_pipeline="staged",
    )
    atoms = _host_reuse_atoms()
    expanded = atoms.copy()
    expanded.set_cell(np.asarray(atoms.cell) * 1.05, scale_atoms=True)

    reused.calculate(atoms, properties=PROPERTIES)
    assert len(builds) == 1
    reused.calculate(expanded, properties=PROPERTIES)
    assert len(builds) == 1, "the scaled expansion must reuse the topology"
    fresh.calculate(expanded, properties=PROPERTIES)
    assert len(builds) == 2
    _assert_staged_results_match(fresh, reused, PROPERTIES)
    assert reused.neighbor_graph_backend == "host"
    assert reused._mh0_staged_session.graph_backend == "host"


def test_staged_route_kokkos_rejects_zero_skin_by_name(monkeypatch):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator, neighbor_skin=0.0)
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)

    with pytest.raises(RuntimeError, match="kokkos requires a positive neighbor_skin"):
        route.evaluate(_periodic_atoms(4), neighbor_backend="kokkos")

    assert evaluator.graph_calls == []


def test_staged_route_kokkos_rejects_a_non_periodic_cell_by_name(monkeypatch):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)

    with pytest.raises(
        RuntimeError,
        match="kokkos requires fully periodic direct Kokkos execution with native "
        "geometry support",
    ):
        route.evaluate(_periodic_atoms(4, pbc=False), neighbor_backend="kokkos")

    assert evaluator.graph_calls == []


def test_staged_route_rejects_an_unknown_neighbor_backend(monkeypatch):
    route = _fake_route(_FakeEvaluator())
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)

    with pytest.raises(ValueError, match="neighbor_backend must be one of"):
        route.evaluate(_periodic_atoms(4), neighbor_backend="device")


def test_staged_route_rebuilds_on_count_numbers_or_cell_change_and_reuses_within_the_skin(
    monkeypatch,
):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    atoms = _periodic_atoms(4)
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    for step in range(3):
        moved = atoms.copy()
        moved.positions[:, 0] += 0.01 * step
        route.evaluate(moved, neighbor_backend="kokkos")
    assert len(evaluator.graph_calls) == 1
    # Every evaluation refreshes the positions state, on a fresh topology too.
    assert len(evaluator.position_calls) == 3
    np.testing.assert_allclose(
        evaluator.position_calls[-1].reshape(-1, 3), moved.positions
    )

    escaped = atoms.copy()
    escaped.positions[0, 0] += 2.0 * SKIN
    route.evaluate(escaped, neighbor_backend="kokkos")
    assert len(evaluator.graph_calls) == 2
    assert len(evaluator.position_calls) == 4

    strained = atoms.copy()
    strained.set_cell(atoms.cell + np.diag([0.01, 0.0, 0.0]), scale_atoms=True)
    route.evaluate(strained, neighbor_backend="kokkos")
    assert len(evaluator.graph_calls) == 3
    assert len(evaluator.position_calls) == 5

    route.evaluate(strained[:-1], neighbor_backend="kokkos")
    assert len(evaluator.graph_calls) == 4
    assert len(evaluator.position_calls) == 6

    retyped = strained.copy()
    retyped.numbers[0] = 8 if retyped.numbers[0] == 1 else 1
    route.evaluate(retyped, neighbor_backend="kokkos")
    assert len(evaluator.graph_calls) == 5
    assert len(evaluator.position_calls) == 7
    assert route.graph_backend == "device"
    assert route.graph_edges == 16


@pytest.fixture(scope="module")
def macefield_path(tmp_path_factory, macefield_model_path):
    from symmetrix.extract_mace_data import extract_mace_data

    directory = tmp_path_factory.mktemp("staged-device-graph-field")
    return _write_model(
        directory,
        "field",
        extract_mace_data(macefield_model_path, species=[7, 13], head="mp-dielectric"),
    )


def _dielectric_atoms():
    from ase.build import bulk

    return bulk("AlN", "wurtzite", a=3.112, c=4.982)


def _staged_calculator_over(path, evaluator, *, neighbor_skin=SKIN):
    """A staged calculator whose calculator and route both use ``evaluator``."""

    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(path),
        dtype="float32",
        neighbor_skin=neighbor_skin,
        execution_pipeline="staged",
    )
    calculator.evaluator = evaluator
    return calculator


def test_staged_calculator_does_not_build_and_discard_a_graph_under_automatic(
    monkeypatch, two_layer_path
):
    evaluator = _FakeEvaluator()
    cursors = []
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "automatic")
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors(cursors))
    calculator = _staged_calculator_over(two_layer_path, evaluator)
    # The target is resolved from the loaded backend at construction; only the
    # evaluation reads the execution space.
    _pin_execution_space(monkeypatch, "Cuda")
    atoms = _periodic_atoms(512)
    moved = atoms.copy()
    moved.positions[:, 2] += 0.01

    for frame in (atoms, moved):
        calculator.calculate(frame, properties=["energy", "forces"])

    assert len(evaluator.graph_calls) == 1
    assert len(evaluator.position_calls) == 2
    assert evaluator.host_graph_calls == []
    # One retained prepared graph: the cursor and its uploads are reused.
    assert len(cursors) == 1
    assert cursors[0][1].resets == 1
    assert calculator.neighbor_graph_backend == "kokkos"


def test_staged_macefield_device_graph_receives_the_field_and_publishes_polarization(
    macefield_path, monkeypatch
):
    evaluator = _FakeEvaluator()
    evaluator.atomic_numbers = [7, 13]
    evaluator.has_field_coupling = True
    cursors = []
    field = [0.01, -0.02, 0.03]
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors(cursors))
    calculator = _staged_calculator_over(macefield_path, evaluator)
    calculator.electric_field = field

    calculator.calculate(
        _dielectric_atoms(), properties=["energy", "forces", "polarization"]
    )

    assert len(evaluator.graph_calls) == 1
    np.testing.assert_array_equal(cursors[0][1].field, field)
    np.testing.assert_array_equal(
        calculator.results["polarization"], [0.5, -0.25, 0.125]
    )
    assert np.asarray(calculator.results["node_energy"]).shape == (4,)


def _bulk_frames():
    """A dense periodic water box, then geometries inside and past the skin."""

    base = _water_atoms()
    base.set_cell([6.3, 6.3, 6.3])
    atoms = base.repeat((2, 2, 2))
    inside = atoms.copy()
    inside.positions[:, 1] += 0.02
    escaped = atoms.copy()
    escaped.positions[0, 0] += 2.0 * SKIN
    return atoms, inside, escaped


def _require_device_builder():
    from symmetrix import symmetrix as native

    builder = getattr(native, "MACEKokkosFloat", None)
    if not callable(getattr(builder, "_prepare_periodic_factorized_graph", None)):
        pytest.skip("the native periodic neighbor builder is not bound on this backend")


_FIELD = np.array([0.01, -0.02, 0.03], dtype=np.float64)

_BACKEND_REQUESTS = (
    pytest.param("kokkos", id="device-graph"),
    # Not "host": conftest skips any item whose keyword set holds the `host`
    # marker keyword off the host backend.
    pytest.param("host", id="pipeline-graph"),
)


def _field_frames():
    """AlN wurtzite frames: base, one atom inside the skin, a strained cell."""

    atoms = _dielectric_atoms()
    inside = atoms.copy()
    inside.positions[0, 1] += 0.01
    strained = atoms.copy()
    strained.set_cell(atoms.cell + np.diag([0.01, 0.0, 0.0]), scale_atoms=True)
    return atoms, inside, strained


def _assert_staged_device_graph_parity(
    model_path,
    monkeypatch,
    backend_request,
    frames,
    properties,
    *,
    expected_backend=None,
):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend_request)
    whole = Symmetrix(str(model_path), dtype="float32", neighbor_skin=SKIN)
    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        neighbor_skin=SKIN,
        execution_pipeline="staged",
    )
    if "polarization" in properties:
        whole.electric_field = _FIELD
        staged.electric_field = _FIELD
    for frame in frames:
        # The whole-module reference stays on the host graph under either
        # request, so both staged graphs are compared with one reference.
        with monkeypatch.context() as reference:
            reference.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
            whole.calculate(frame, properties=properties)
        staged.calculate(frame, properties=properties)
        _assert_staged_results_match(whole, staged, properties)
    if expected_backend is None:
        expected_backend = "device" if backend_request == "kokkos" else "host"
    device = expected_backend == "device"
    assert staged.neighbor_graph_backend == ("kokkos" if device else "host")
    assert staged._mh0_staged_session.graph_backend == expected_backend
    if device:
        # The second frame refreshed positions in the first topology; the third
        # frame forced the second one.
        assert staged.evaluator.factorized_prepared_graph_count == 2


@pytest.mark.parametrize("backend_request", _BACKEND_REQUESTS)
def test_staged_device_graph_matches_whole_module(
    backend_request, two_layer_path, monkeypatch
):
    _require_device_builder()
    _assert_staged_device_graph_parity(
        two_layer_path, monkeypatch, backend_request, _bulk_frames(), PROPERTIES
    )


def test_device_graph_rebuild_with_empty_and_mixed_species_rows(
    two_layer_path, monkeypatch
):
    """An isolated receiver joins a mixed neighbor list on the second build."""

    _require_device_builder()
    atoms = Atoms(
        "HOHOH",
        positions=[[0, 0, 0], [1, 0, 0], [12, 12, 12], [0, -1, 0], [0, 0, 1]],
        cell=[24.0] * 3,
        pbc=True,
    )
    inside = atoms.copy()
    inside.positions[1, 1] += 0.02
    joined = inside.copy()
    joined.positions[2] = [-1, 0, 0]
    _assert_staged_device_graph_parity(
        two_layer_path, monkeypatch, "kokkos", (atoms, inside, joined), PROPERTIES
    )


def _small_cell_frames(count):
    """A dense H/O cell: base, one atom inside the skin, a strained cell."""

    side = int(np.ceil(count ** (1.0 / 3.0)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:count]
    numbers = np.where(np.arange(count) % 2 == 0, 1, 8)
    atoms = Atoms(
        numbers,
        positions=2.0 * grid,
        cell=np.diag([2.0 * side + 2.0] * 3),
        pbc=True,
    )
    inside = atoms.copy()
    inside.positions[:, 1] += 0.02
    strained = atoms.copy()
    strained.set_cell(atoms.cell + np.diag([0.05, 0.0, 0.0]), scale_atoms=True)
    return atoms, inside, strained


@pytest.mark.parametrize("count", (40, 500))
def test_staged_automatic_small_cell_band_matches_whole_module(
    count, two_layer_path, monkeypatch
):
    """Automatic takes the device graph below the whole-module 512-atom band."""

    from symmetrix import symmetrix as native

    _require_device_builder()
    space = native._kokkos_default_execution_space()
    expected = (
        "device"
        if space in neighbor_graph.AUTOMATIC_KOKKOS_NEIGHBOR_EXECUTION_SPACES
        else "host"
    )
    _assert_staged_device_graph_parity(
        two_layer_path,
        monkeypatch,
        "automatic",
        _small_cell_frames(count),
        PROPERTIES,
        expected_backend=expected,
    )


_PROFILE_REFUSAL = "kokkos requires the direct_fixed_weight execution profile"


def _assert_device_graph_refused_and_host_parity(
    model_path, monkeypatch, frames, properties
):
    """Stateful-profile families keep the host graph on both routes.

    Their evaluators report the ``factorized_state`` profile, which the native
    periodic builder does not prepare: whole-module keeps the host graph under
    an explicit ``kokkos`` request, and the staged route refuses the request by
    name instead of substituting a graph.
    """

    from symmetrix import Symmetrix

    whole = Symmetrix(str(model_path), dtype="float32", neighbor_skin=SKIN)
    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        neighbor_skin=SKIN,
        execution_pipeline="staged",
    )
    assert whole.evaluator.factorized_execution_profile == "factorized_state"
    assert staged.evaluator.factorized_execution_profile == "factorized_state"
    if "polarization" in properties:
        whole.electric_field = _FIELD
        staged.electric_field = _FIELD
    with monkeypatch.context() as explicit:
        explicit.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
        whole.calculate(frames[0], properties=properties)
        assert whole.neighbor_graph_backend == "host"
        explicit.setattr(
            neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph
        )
        with pytest.raises(RuntimeError, match=_PROFILE_REFUSAL):
            staged.calculate(frames[0], properties=properties)
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    for frame in frames:
        whole.calculate(frame, properties=properties)
        staged.calculate(frame, properties=properties)
        _assert_staged_results_match(whole, staged, properties)
    assert staged._mh0_staged_session.graph_backend == "host"


def test_staged_single_layer_refuses_the_device_graph_and_matches_on_the_host_graph(
    single_layer_path, monkeypatch
):
    _require_device_builder()
    _assert_device_graph_refused_and_host_parity(
        single_layer_path, monkeypatch, _bulk_frames(), PROPERTIES
    )


def test_staged_macefield_refuses_the_device_graph_and_matches_on_the_host_graph(
    macefield_path, monkeypatch
):
    _require_device_builder()
    _assert_device_graph_refused_and_host_parity(
        macefield_path, monkeypatch, _field_frames(), [*PROPERTIES, "polarization"]
    )


def test_staged_device_graph_matches_host_graph_and_whole_module_on_cuda(
    two_layer_path, monkeypatch
):
    from execution_test_utils import require_cuda_backend

    require_cuda_backend()
    _assert_staged_device_graph_parity(
        two_layer_path, monkeypatch, "kokkos", _bulk_frames(), PROPERTIES
    )


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("staged-device-graph-single-layer")
    return _write_model(directory, "model", _executable_single_layer_model())


def test_staged_route_automatic_with_zero_skin_keeps_the_host_graph(monkeypatch):
    """Whole-module admits the device graph only with a positive skin."""

    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator, neighbor_skin=0.0)
    host_builds = []
    _pin_execution_space(monkeypatch, "Cuda")
    monkeypatch.setattr(
        neighbor_graph, "build_host_neighbor_graph", _record_host_graph(host_builds)
    )
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))

    route.evaluate(_periodic_atoms(512), neighbor_backend="automatic")

    assert evaluator.graph_calls == []
    assert len(host_builds) == 1
    assert route.graph_backend == "host"


def test_staged_route_kokkos_names_a_stateful_execution_profile(monkeypatch):
    evaluator = _FakeEvaluator()
    evaluator.factorized_execution_profile = "factorized_state"
    route = _fake_route(evaluator)
    monkeypatch.setattr(neighbor_graph, "build_host_neighbor_graph", _refuse_host_graph)

    with pytest.raises(
        RuntimeError, match="kokkos requires the direct_fixed_weight execution profile"
    ):
        route.evaluate(_periodic_atoms(4), neighbor_backend="kokkos")

    assert evaluator.graph_calls == []


def test_device_position_refresh_skips_species_download_only_for_current_graph(
    monkeypatch,
):
    evaluator = _FakeEvaluator()
    route = _fake_route(evaluator)
    atoms = _periodic_atoms(4)
    monkeypatch.setattr(artifacts, "make_foundation_cursor", _stub_cursors([]))
    route.evaluate(atoms, neighbor_backend="kokkos")
    original = artifacts._graph_node_types
    calls = []

    def record(handle, numbers):
        calls.append(numbers.copy())
        return original(handle, numbers)

    monkeypatch.setattr(artifacts, "_graph_node_types", record)
    atoms.positions[0, 0] += 0.01
    route.evaluate(atoms, neighbor_backend="kokkos")
    assert not calls
    assert len(evaluator.position_calls) == 2
    assert route.graph_edges == 16
    # Wrapping needs the full displacement check but keeps the same graph.
    moved = atoms.positions.copy()
    atoms.positions[0] += atoms.cell[0]
    route.evaluate(atoms, neighbor_backend="kokkos")
    assert not calls
    assert len(evaluator.graph_calls) == 1
    assert len(evaluator.position_calls) == 3
    np.testing.assert_allclose(evaluator.position_calls[-1].reshape(-1, 3), moved)
    assert route.graph_edges == 16

    evaluator.generation += 1
    route.evaluate(atoms, neighbor_backend="kokkos")
    assert len(calls) == 1
    assert len(evaluator.graph_calls) == 2


def test_staged_host_graph_keeps_wrapped_neighbors(two_layer_path, monkeypatch):
    from symmetrix import Symmetrix

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")

    def calculator():
        return Symmetrix(
            str(two_layer_path),
            execution_pipeline="staged",
            dtype="float32",
            neighbor_skin=0.5,
        )

    atoms = Atoms("OH", positions=[[0.02, 2, 2], [1.2, 2, 2]], cell=[10] * 3, pbc=True)
    cached, fresh = calculator(), calculator()
    properties = ("energy", "forces", "stress")
    cached.calculate(atoms, properties)
    atoms.positions[0, 0] -= 0.05
    atoms.wrap()
    cached.calculate(atoms, properties)
    fresh.calculate(atoms, properties)
    for key in properties:
        np.testing.assert_allclose(
            cached.results[key], fresh.results[key], atol=1e-5, rtol=1e-6, err_msg=key
        )


def test_kokkos_skew_half_cell_image(monkeypatch, two_layer_path):
    from test_neighbor_reuse import check_skew_half_cell_image

    # Only the direct fixed-weight profile can retain a Kokkos graph.
    check_skew_half_cell_image(monkeypatch, "kokkos", two_layer_path, "HO")
