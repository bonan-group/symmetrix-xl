"""Staged MH-1 geometry-update and per-call compaction lifecycle."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from symmetrix import symmetrix as native
from symmetrix.pipeline import NeighborGraphStaleError, Pipeline
from test_pipeline import _atoms


def _pipeline(path, cache_root, **kwargs):
    target = "sm_120" if native._kokkos_default_execution_space() == "Cuda" else "host"
    return Pipeline(
        path, target=target, precision="float32", cache_root=cache_root, **kwargs
    )


@pytest.fixture(scope="module")
def mh1_path(tmp_path_factory):
    import json

    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE

    directory = tmp_path_factory.mktemp("geometry-update-mh1")
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    path = directory / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


@pytest.fixture
def cache_root(tmp_path):
    root = tmp_path / "cache"
    root.mkdir(mode=0o700)
    return root


@pytest.fixture
def pipeline(mh1_path, cache_root):
    return _pipeline(mh1_path, cache_root, neighbor_skin=0.5)


@pytest.fixture
def atoms():
    return _atoms(False)


def test_prepare_graph_retains_candidate_topology_and_reference_geometry(
    pipeline, atoms
):
    session = pipeline.prepare(atoms)
    try:
        payload = session._graph.payload
        assert payload["candidate_edges"] >= payload["edges"]
        assert payload["candidate_sources"].size == payload["candidate_edges"]
        assert payload["reference_positions"].shape == (len(atoms), 3)
        assert payload["reference_xyz"].size == 3 * payload["candidate_edges"]
        assert payload["cell"].shape == (3, 3)
        assert payload["inverse_cell"].shape == (3, 3)
        assert payload["pbc"].shape == (3,)
    finally:
        session.close()


def _crossing_atoms():
    # The Si-H pair at 4.2 A is a candidate edge (4 A cutoff, 0.5 A skin)
    # but outside the active model cutoff; the second H keeps an active pair.
    return Atoms(
        "SiH2",
        positions=[[0.0, 0.0, 0.0], [4.2, 0.0, 0.0], [-0.37, 1.43, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def test_active_edge_count_tracks_current_geometry(pipeline):
    atoms = _crossing_atoms()
    session = pipeline.prepare(atoms)
    try:
        before = session.state_summary()["graph"]["active_edges"]
        moved = atoms.copy()
        # 0.21 A is inside the 0.5 * 0.5 A reuse bound and takes the Si-H
        # candidate from 4.2 A to 3.99 A, across the 4 A model cutoff.
        moved.positions[1, 0] = 3.99
        session.update_geometry(moved.positions)
        session.run_until("finished")
        summary = session.state_summary()
        after = summary["graph"]["active_edges"]
        assert after != before
        assert after > before
        assert summary["logical_extents"]["active_edges"] == after
        assert summary["logical_extents"]["edges"] == after
    finally:
        session.close()


@pytest.fixture
def zero_skin_pipeline(mh1_path, cache_root):
    return _pipeline(mh1_path, cache_root)


_GEOMETRY_FIELDS = ("node_energies", "node_forces", "directed_forces", "stress")
_PARITY_FIELDS = ("node_energies", "node_forces", "stress")


def _run_and_collect(session):
    session.run_until("finished")
    return {
        name: np.array(session.state_array(name), copy=True)
        for name in _GEOMETRY_FIELDS
    }


def _assert_field_matches(session, name, updated, fresh):
    if session.state_summary()["backend"] == "host":
        np.testing.assert_array_equal(updated, fresh)
    else:
        field = session._cursor.state_view()["fields"][name]
        policy = field["declared_policies"]["sm_120"]
        np.testing.assert_allclose(updated, fresh, **policy)


def _candidate_rows(session):
    payload = session._graph.payload
    receivers = np.asarray(payload["candidate_receivers"])
    sources = np.asarray(payload["candidate_sources"])
    shifts = np.asarray(payload["candidate_shifts"])
    xyz = np.asarray(payload["reference_xyz"]).reshape(-1, 3)
    active = np.linalg.norm(xyz, axis=1) < session._graph.cutoff
    rows = {
        (int(receivers[index]), int(sources[index]), *map(int, shifts[index])): (
            index,
            bool(active[index]),
        )
        for index in range(sources.size)
    }
    assert len(rows) == sources.size
    return rows


def _assert_directed_forces_match(session, fresh_session, updated, fresh):
    updated_rows = _candidate_rows(session)
    fresh_rows = _candidate_rows(fresh_session)
    for rows, forces in ((updated_rows, updated), (fresh_rows, fresh)):
        active_mask = np.zeros(len(forces), dtype=bool)
        for index, active in rows.values():
            active_mask[index] = active
        np.testing.assert_array_equal(
            forces[~active_mask], np.zeros_like(forces[~active_mask])
        )
    for identity in updated_rows.keys() | fresh_rows.keys():
        updated_row = updated_rows.get(identity)
        fresh_row = fresh_rows.get(identity)
        if not ((updated_row and updated_row[1]) or (fresh_row and fresh_row[1])):
            continue
        assert updated_row is not None and updated_row[1], identity
        assert fresh_row is not None and fresh_row[1], identity
        _assert_field_matches(
            session,
            "directed_forces",
            updated[updated_row[0]],
            fresh[fresh_row[0]],
        )


def _assert_matches_fresh(pipeline, session, moved):
    updated = _run_and_collect(session)
    fresh_session = pipeline.prepare(moved)
    try:
        fresh = _run_and_collect(fresh_session)
        for name in _PARITY_FIELDS:
            _assert_field_matches(session, name, updated[name], fresh[name])
        _assert_directed_forces_match(
            session, fresh_session, updated["directed_forces"], fresh["directed_forces"]
        )
        return session._graph.candidate_edges, fresh_session._graph.candidate_edges
    finally:
        fresh_session.close()


def test_update_geometry_within_skin_matches_fresh_prepare_bitwise(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        moved = atoms.copy()
        moved.positions += np.array([0.05, 0.0, 0.0])
        session.update_geometry(moved.positions)
        _assert_matches_fresh(pipeline, session, moved)
    finally:
        session.close()


def test_nonuniform_update_matches_fresh_prepare(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        moved = atoms.copy()
        moved.positions += np.array(
            [[0.03, -0.02, 0.01], [-0.04, 0.01, 0.0], [0.02, 0.0, -0.03]]
        )
        session.update_geometry(moved.positions)
        _assert_matches_fresh(pipeline, session, moved)
    finally:
        session.close()


def test_cutoff_crossing_update_matches_fresh_by_candidate_identity(pipeline):
    atoms = Atoms(
        "SiH3",
        positions=[
            [0.0, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [-4.31, 0.0, 0.0],
            [0.0, 1.43, 0.0],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    moved = atoms.copy()
    moved.positions[1, 0] = 3.99
    moved.positions[2, 0] = -4.55
    session = pipeline.prepare(atoms)
    try:
        before = session.state_summary()["graph"]["active_edges"]
        session.update_geometry(moved.positions)
        assert session.state_summary()["graph"]["active_edges"] > before
        updated_candidates, fresh_candidates = _assert_matches_fresh(
            pipeline, session, moved
        )
        assert updated_candidates != fresh_candidates
    finally:
        session.close()


def test_safe_affine_cell_update_matches_fresh_prepare_including_stress(
    pipeline, atoms
):
    session = pipeline.prepare(atoms)
    try:
        moved = atoms.copy()
        old_cell = atoms.cell.array.copy()
        new_cell = old_cell * 1.001
        moved.positions = atoms.positions @ np.linalg.inv(old_cell) @ new_cell
        moved.set_cell(new_cell)
        session.update_geometry(moved.positions, cell=new_cell)
        _assert_matches_fresh(pipeline, session, moved)
    finally:
        session.close()


def test_reuse_cartesian_shifts_until_cell_changes(pipeline, atoms, monkeypatch):
    from symmetrix import pipeline as pipeline_module

    atoms.set_cell([[12.0, 0.2, 0.1], [0.1, 12.0, 0.3], [0.2, 0.0, 12.0]])
    atoms.positions[1] -= atoms.cell[0]
    with pipeline.prepare(atoms) as session:
        assert np.any(session._graph.payload["candidate_shifts"])
        moved = atoms.copy()
        for scale in (1.0, 1.0, 1.001, 1.001):
            moved.set_cell(atoms.cell.array * scale, scale_atoms=True)
            moved.positions[2, 1] += 0.01
            with monkeypatch.context() as patch:
                patch.setattr(
                    pipeline_module,
                    "edge_vectors",
                    lambda *args: pytest.fail("eager candidate gather"),
                )
                session.update_geometry(moved.positions, moved.cell.array)
            _assert_matches_fresh(pipeline, session, moved)


def test_cursor_requires_translations_on_mode_and_cell_changes(pipeline, atoms):
    with pipeline.prepare(atoms) as session:
        with pytest.raises(ValueError, match="refreshed candidate vectors"):
            session._cursor.update_geometry(atoms.positions, cartesian_shifts=True)
        session.update_geometry(atoms.positions)
        cell = atoms.cell.array * 1.001
        with pytest.raises(ValueError, match="refreshed candidate vectors"):
            session._cursor.update_geometry(
                atoms.positions,
                cell,
                np.linalg.inv(cell),
                volume=abs(np.linalg.det(cell)),
                cartesian_shifts=True,
            )
        _assert_matches_fresh(pipeline, session, atoms)


def test_topology_invalid_cell_update_is_refused(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        with pytest.raises(NeighborGraphStaleError) as error:
            session.update_geometry(atoms.positions, cell=atoms.cell.array * 0.8)
        assert "0.25" in str(error.value)
        assert session.position == "initial"
    finally:
        session.close()


def test_second_in_skin_update_uses_cumulative_displacement(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        session.update_geometry(atoms.positions + np.array([0.2, 0.0, 0.0]))
        with pytest.raises(NeighborGraphStaleError) as error:
            session.update_geometry(atoms.positions + np.array([0.4, 0.0, 0.0]))
        message = str(error.value)
        assert "0.4" in message
        assert "0.25" in message
        session.run_until("finished")
    finally:
        session.close()


def test_update_geometry_after_evaluation_returns_to_initial(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        _run_and_collect(session)
        moved = atoms.copy()
        moved.positions += np.array(
            [[0.03, -0.02, 0.01], [-0.04, 0.01, 0.0], [0.02, 0.0, -0.03]]
        )
        session.update_geometry(moved.positions)
        assert session.position == "initial"
        assert session.finished is False
        _assert_matches_fresh(pipeline, session, moved)
    finally:
        session.close()


def test_update_then_reset_then_run_preserves_new_geometry(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        moved = atoms.copy()
        moved.positions[1] += np.array([-0.03, 0.02, 0.01])
        session.update_geometry(moved.positions)
        session.reset()
        _assert_matches_fresh(pipeline, session, moved)
    finally:
        session.close()


def test_stale_update_after_evaluation_leaves_old_session_usable(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        before = _run_and_collect(session)
        with pytest.raises(NeighborGraphStaleError) as error:
            session.update_geometry(atoms.positions + np.array([0.4, 0.0, 0.0]))
        assert "0.4" in str(error.value)
        assert "0.25" in str(error.value)
        assert session.position == "finished"
        assert session.finished is True
        for name, expected in before.items():
            np.testing.assert_array_equal(session.state_array(name), expected)
        session.reset()
        session.run_until("finished")
    finally:
        session.close()


def test_empty_candidate_graph_accepts_valid_update(pipeline):
    isolated = Atoms(
        "Si", positions=[[0.0, 0.0, 0.0]], cell=[12.0, 12.0, 12.0], pbc=True
    )
    session = pipeline.prepare(isolated)
    try:
        assert session.state_summary()["graph"]["candidate_edges"] == 0
        session.update_geometry(isolated.positions)
        assert session.state_summary()["graph"]["active_edges"] == 0
        session.run_until("finished")
        assert session.state_array("node_energies").shape == (1,)
    finally:
        session.close()


def test_update_geometry_beyond_skin_raises(pipeline, atoms):
    session = pipeline.prepare(atoms)
    try:
        with pytest.raises(NeighborGraphStaleError) as error:
            session.update_geometry(atoms.positions + np.array([0.4, 0.0, 0.0]))
        assert "0.4" in str(error.value)
        assert "0.25" in str(error.value)
    finally:
        session.close()


def test_zero_skin_refuses_every_update(zero_skin_pipeline, atoms):
    session = zero_skin_pipeline.prepare(atoms)
    try:
        with pytest.raises(NeighborGraphStaleError):
            session.update_geometry(atoms.positions)
    finally:
        session.close()
