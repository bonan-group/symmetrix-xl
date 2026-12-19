"""The calculator's staged MH-1 route answers exactly like a Pipeline session.

These cases pin the contract the session adapter must keep: a staged
``calculate()`` and a prepared ``PipelineSession`` agree on energy, per-atom
energies, forces, and stress; a repeated call on a moved geometry answers like a
freshly constructed calculator; a geometry the prepared skin no longer covers
does the same; and a cell change keeps the ``_mace_stress_volume`` denominator.
They pass before the adapter and after it.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress
from symmetrix import Symmetrix
from symmetrix.pipeline import Pipeline
from symmetrix.pipeline_artifacts import _loaded_pipeline_target

SKIN = 0.5
PROPERTIES = ["energy", "energies", "forces", "stress"]
FORCE_TOLERANCE = {"rtol": 2.0e-4, "atol": 5.0e-4}
ENERGY_TOLERANCE = {"rel": 2.0e-4, "abs": 5.0e-4}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE
    from test_pipeline import _write_model

    directory = tmp_path_factory.mktemp("calculator-session-adapter")
    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    return _write_model(directory, "model", data)


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("calculator-session-adapter-cache")
    root.chmod(0o700)
    return root


def _cell_atoms():
    return Atoms(
        "SiH2",
        positions=[[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [-0.37, 1.43, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _staged(model_path, *, dtype="float32", **kwargs):
    return Symmetrix(
        str(model_path),
        dtype=dtype,
        streamed_edges="direct",
        execution_pipeline="staged",
        neighbor_skin=SKIN,
        **kwargs,
    )


def _pipeline(model_path, cache_root):
    return Pipeline(
        str(model_path),
        target=_loaded_pipeline_target(),
        precision="float32",
        cache_root=str(cache_root),
        neighbor_skin=SKIN,
    )


def _assert_same_calculator(reference, candidate, label):
    np.testing.assert_allclose(
        np.asarray(candidate.results["energies"], dtype=float),
        np.asarray(reference.results["energies"], dtype=float),
        err_msg=f"{label}: energies",
        **FORCE_TOLERANCE,
    )
    np.testing.assert_allclose(
        np.asarray(candidate.results["forces"], dtype=float),
        np.asarray(reference.results["forces"], dtype=float),
        err_msg=f"{label}: forces",
        **FORCE_TOLERANCE,
    )
    assert candidate.results["energy"] == pytest.approx(
        reference.results["energy"], **ENERGY_TOLERANCE
    )
    np.testing.assert_allclose(
        np.asarray(candidate.results["stress"], dtype=float),
        np.asarray(reference.results["stress"], dtype=float),
        err_msg=f"{label}: stress",
        **FORCE_TOLERANCE,
    )


def test_the_agreement_holds_at_five_thousand_atoms(model_path, cache_root):
    """The same contract on the size the route is promoted for."""

    atoms = _cell_atoms().repeat((12, 12, 12))
    assert 5000 <= len(atoms) <= 5200
    calculator = _staged(model_path)
    session = _pipeline(model_path, cache_root).prepare(atoms)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        session.run_until(tuple(session.checkpoints)[-1])
        np.testing.assert_allclose(
            np.asarray(calculator.results["forces"], dtype=float),
            np.asarray(session.state_array("node_forces"), dtype=float),
            err_msg="forces against the session at 5000 atoms",
            **FORCE_TOLERANCE,
        )
        assert calculator.results["energy"] == pytest.approx(
            float(np.sum(np.asarray(session.state_array("node_energies")))),
            **ENERGY_TOLERANCE,
        )
    finally:
        session.close()
        calculator.evaluator = None


def test_staged_calculator_matches_the_pipeline_session(model_path, cache_root):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    session = _pipeline(model_path, cache_root).prepare(atoms)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        session.run_until(tuple(session.checkpoints)[-1])
        np.testing.assert_allclose(
            np.asarray(calculator.results["energies"], dtype=float),
            np.asarray(session.state_array("node_energies"), dtype=float),
            err_msg="energies against the session",
            **FORCE_TOLERANCE,
        )
        np.testing.assert_allclose(
            np.asarray(calculator.results["forces"], dtype=float),
            np.asarray(session.state_array("node_forces"), dtype=float),
            err_msg="forces against the session",
            **FORCE_TOLERANCE,
        )
        assert calculator.results["energy"] == pytest.approx(
            float(np.sum(np.asarray(session.state_array("node_energies")))),
            **ENERGY_TOLERANCE,
        )
        np.testing.assert_allclose(
            np.asarray(calculator.results["stress"], dtype=float),
            full_3x3_to_voigt_6_stress(
                np.asarray(session.state_array("stress"), dtype=float)
            ),
            err_msg="stress against the session",
            **FORCE_TOLERANCE,
        )
    finally:
        session.close()
        calculator.evaluator = None


def test_repeated_call_matches_a_fresh_calculator(model_path):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        retained = calculator._mh1_session
        moved = atoms.copy()
        moved.positions[0] += [0.08, -0.05, 0.06]
        calculator.calculate(moved, properties=PROPERTIES)
        # The point of the adapter: a geometry the prepared skin covers reuses
        # the prepared topology, harmonics, and plan rather than rebuilding.
        assert calculator._mh1_session is retained
        fresh = _staged(model_path)
        try:
            fresh.calculate(moved, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "moved inside the skin")
        finally:
            fresh.evaluator = None
    finally:
        calculator.evaluator = None


def test_moved_beyond_the_skin_matches_a_fresh_calculator(model_path):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        stretched = atoms.copy()
        stretched.positions[0] += [0.6, 0.0, 0.0]
        calculator.calculate(stretched, properties=PROPERTIES)
        fresh = _staged(model_path)
        try:
            fresh.calculate(stretched, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "beyond the skin")
        finally:
            fresh.evaluator = None
    finally:
        calculator.evaluator = None


def test_cell_change_matches_a_fresh_calculator(model_path):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        resized = atoms.copy()
        resized.set_cell([12.5, 12.5, 12.5], scale_atoms=False)
        calculator.calculate(resized, properties=PROPERTIES)
        fresh = _staged(model_path)
        try:
            fresh.calculate(resized, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "resized cell")
        finally:
            fresh.evaluator = None
    finally:
        calculator.evaluator = None


def test_zero_volume_cell_keeps_the_mace_stress_volume(model_path):
    atoms = Atoms(
        "SiH2",
        positions=[[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [-0.37, 1.43, 0.0]],
        pbc=False,
    )
    staged = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="staged",
        neighbor_skin=0.0,
    )
    native = Symmetrix(str(model_path), dtype="float32")
    try:
        staged.calculate(atoms, properties=PROPERTIES)
        native.calculate(atoms, properties=PROPERTIES)
        _assert_same_calculator(native, staged, "zero-volume cell")
    finally:
        native.evaluator = None
        staged.evaluator = None


def test_a_second_thread_rebuilds_rather_than_shares(model_path):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        owner_session = calculator._mh1_session
        owner_thread = calculator._mh1_session_thread
        # Sessions are confined to their creating thread; the second thread
        # must build its own rather than touch the first one's cursor.
        seen = {}

        def evaluate():
            seen["thread"] = threading.get_ident()
            calculator.calculate(atoms, properties=PROPERTIES)
            seen["session"] = calculator._mh1_session
            seen["forces"] = np.array(calculator.results["forces"], copy=True)

        worker = threading.Thread(target=evaluate)
        worker.start()
        worker.join()
        assert seen["thread"] != owner_thread
        assert seen["session"] is not owner_session
        fresh = _staged(model_path)
        try:
            fresh.calculate(atoms, properties=PROPERTIES)
            np.testing.assert_allclose(
                seen["forces"],
                np.asarray(fresh.results["forces"], dtype=float),
                err_msg="forces from the rebuilding thread",
                **FORCE_TOLERANCE,
            )
        finally:
            fresh.evaluator = None
    finally:
        calculator.evaluator = None


def test_the_calculator_owns_the_evaluator_not_the_session(model_path):
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        evaluator = calculator.evaluator
        assert evaluator is not None
        # The session shares the calculator's admitted evaluator; closing it
        # must release the cursor only, never the owner's evaluator.
        calculator._mh1_session.close()
        assert calculator.evaluator is evaluator
    finally:
        calculator.evaluator = None


def test_a_rebuild_reuses_the_admitted_walk_preparation(model_path, monkeypatch):
    """A geometry rebuild must not re-project the model's walk tables.

    The walk preparation is a function of the model and precision alone
    (``Mh1WalkPreparation.__init__(model_data, *, precision)``), so a session
    rebuilt for a new neighbour graph has nothing to redo on it. Its cost is
    the dominant term of a rebuild at production size: 7.07 s of a 10.04 s
    rebuild at 5,000 atoms, spent projecting, validating and fingerprinting
    the product tree.
    """

    from symmetrix import mh1_pipeline_walk as walk_module

    calls = []
    original = walk_module.prepare_walk

    def counting_prepare_walk(*args, **kwargs):
        calls.append(kwargs.get("precision"))
        return original(*args, **kwargs)

    monkeypatch.setattr(walk_module, "prepare_walk", counting_prepare_walk)
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        admitted = calculator._mh1_session
        assert admitted is not None
        before = len(calls)
        assert before >= 1
        stretched = atoms.copy()
        stretched.positions[0] += [0.6, 0.0, 0.0]
        calculator.calculate(stretched, properties=PROPERTIES)
        assert (
            calculator._mh1_session is not admitted
        ), "the geometry exceeded the prepared skin, so this call must rebuild"
        assert len(calls) == before, (
            "a rebuild prepared the model's walk tables again: "
            f"{before} -> {len(calls)} calls"
        )
    finally:
        calculator.evaluator = None


def test_a_rebuild_reuses_the_prepared_layer_zero_entry(model_path, monkeypatch):
    """A rebuild must not re-run the layer-0 table preparation.

    The entry is keyed by the model identity, the sorted species vocabulary,
    and the precision (``_l0_cache_key``), so a new neighbour graph reuses it
    and only re-binds the prepared tables to its own workspace. Preparing one
    entry costs 3.80 s at 5,000 atoms.
    """

    # The carrier calls ``symmetrix.symmetrix._mh1_prepare_l0_tables`` (it
    # imports the native module, not the package re-export).
    from symmetrix import symmetrix as native_module

    calls = []
    original = native_module._mh1_prepare_l0_tables

    def counting_prepare(*args, **kwargs):
        calls.append(args[1] if len(args) > 1 else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(native_module, "_mh1_prepare_l0_tables", counting_prepare)
    atoms = _cell_atoms()
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        admitted = calculator._mh1_session
        assert admitted is not None
        before = len(calls)
        carried = admitted._carrier
        assert carried is not None
        store = admitted.l0_store()
        preparation = admitted.walk_preparation()
        assert store is not None and preparation is not None
        stretched = atoms.copy()
        stretched.positions[0] += [0.6, 0.0, 0.0]
        calculator.calculate(stretched, properties=PROPERTIES)
        assert calculator._mh1_session is not admitted
        assert len(calls) == before, (
            "a rebuild prepared the layer-0 tables again: "
            f"{before} -> {len(calls)} calls"
        )
        # The reused entry must still serve this carrier's workspace: a rebuilt
        # session that fell back to the un-factored route would report it.
        rebuilt = calculator._mh1_session
        assert rebuilt is not None
        assert rebuilt._carrier is not None
        assert rebuilt._carrier._l0_cache, "the rebuilt carrier lost its layer-0 store"
        # Both admitted objects are graph-independent, so the replacement
        # session must hold the predecessor's: the walk preparation costs
        # 7.07 s and the layer-0 entry 3.80 s at 5,000 atoms.
        assert rebuilt.l0_store() is store
        assert rebuilt.walk_preparation() is preparation
        assert rebuilt._carrier.preparation.l0_source is preparation.l0_source
        assert rebuilt._carrier.model_identity == carried.model_identity
    finally:
        calculator.evaluator = None


def test_fixed_cell_updates_retain_reference_across_periodic_moves(
    model_path, cache_root, monkeypatch
):
    from symmetrix import pipeline

    atoms = _cell_atoms()
    atoms.set_cell([[12, 0, 0], [1, 12, 0], [0, 0, 12]])
    calculator = _staged(model_path)
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        retained = calculator._mh1_session
        reference_xyz = retained._graph.payload["reference_xyz"]

        def unexpected(*args, **kwargs):
            pytest.fail(
                "a positions-only update rebuilt host edges or read diagnostics"
            )

        monkeypatch.setattr(pipeline, "edge_vectors", unexpected)
        monkeypatch.setattr(retained, "state_summary", unexpected)
        for step in (0.05, -0.07, 0.11):
            moved = atoms.copy()
            moved.positions[0] += [step, 0.02, 0.0]
            equivalent = moved.copy()
            moved.positions[0] += moved.cell[1]
            calculator.calculate(moved, properties=PROPERTIES)
            assert calculator._mh1_session is retained
            assert retained._graph.payload["reference_xyz"] is reference_xyz
            with _pipeline(model_path, cache_root).prepare(equivalent) as fresh:
                fresh.run_until("finished")
                results = calculator.results
                energies = np.asarray(fresh.state_array("node_energies"))
                assert results["energy"] == pytest.approx(
                    float(energies.sum(dtype=np.float64)), **ENERGY_TOLERANCE
                )
                np.testing.assert_allclose(
                    results["forces"],
                    np.asarray(fresh.state_array("node_forces")),
                    **FORCE_TOLERANCE,
                )
                np.testing.assert_allclose(
                    results["stress"],
                    full_3x3_to_voigt_6_stress(
                        np.asarray(fresh.state_array("stress")).reshape(3, 3)
                    ),
                    **FORCE_TOLERANCE,
                )
    finally:
        calculator.close()


def test_retained_displacements_match_rebased_vectors_in_lockstep(
    model_path, cache_root
):
    from symmetrix.neighbor_graph import edge_vectors
    from symmetrix.pipeline_compare import LockstepComparison

    atoms = _cell_atoms()
    positions = atoms.positions.copy()
    positions[0] += [0.04, -0.03, 0.02]
    with (
        _pipeline(model_path, cache_root).prepare(atoms) as reference,
        _pipeline(model_path, cache_root).prepare(atoms) as candidate,
    ):
        with LockstepComparison(reference, candidate) as run:
            assert run.run().to_dict()["finished"]
        reference.update_geometry(positions)
        candidate.update_geometry(positions)
        # Reproduce the old zero-displacement input on one native cursor.
        graph = reference._graph.payload
        xyz = edge_vectors(
            positions,
            atoms.cell.array,
            graph["candidate_receivers"],
            graph["candidate_sources"],
            graph["candidate_shifts"],
        ).reshape(-1)
        reference._cursor.update_geometry(positions, None, None, positions, xyz, 0.0)
        with LockstepComparison(reference, candidate) as run:
            report = run.run().to_dict()
        assert report["finished"] and report["first_failure"] is None, report[
            "first_failure"
        ]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_rebuild_reuses_converted_splines_for_the_same_vocabulary(
    model_path, monkeypatch, dtype
):
    if dtype == "float64" and _loaded_pipeline_target().startswith("gfx"):
        pytest.skip("HIP staged MH1 does not admit FP64")
    calculator = _staged(model_path, dtype=dtype)
    evaluator = calculator.evaluator
    evaluator_type = type(evaluator)
    fit = evaluator_type._prepare_mh1_pair_splines
    project = evaluator_type.mh1_pair_spline_tables
    fits = []
    projections = []

    def count_fit(owner, node_types, neigh_types, source=None):
        if owner is evaluator:
            fits.append(tuple(np.unique(node_types)))
        return fit(owner, node_types, neigh_types, source)

    def count_projection(owner, *, as_arrays=False):
        if owner is evaluator:
            projections.append(len(fits))
        return project(owner, as_arrays=as_arrays)

    monkeypatch.setattr(evaluator_type, "_prepare_mh1_pair_splines", count_fit)
    monkeypatch.setattr(evaluator_type, "mh1_pair_spline_tables", count_projection)

    atoms = _cell_atoms()
    try:
        calculator.calculate(atoms, properties=PROPERTIES)
        original = calculator._mh1_session
        entry = original._handle.mh1_layer_tables
        assert entry is not None
        assert projections == [1]

        moved = atoms.copy()
        moved.positions[0] += [0.6, 0.0, 0.0]
        calculator.calculate(moved, properties=PROPERTIES)
        rebuilt = calculator._mh1_session
        assert rebuilt is not original
        assert original._handle.mh1_layer_tables is None
        assert rebuilt._handle.mh1_layer_tables.tables is entry.tables
        assert len(fits) == 1 and projections == [1]

        different_species = moved.copy()
        different_species.numbers[1:] = 14
        calculator.calculate(different_species, properties=PROPERTIES)
        assert len(fits[-1]) == 1 and projections == [1, 2]

        calculator.calculate(atoms, properties=PROPERTIES)
        assert len(fits) == 2 and projections == [1, 2]
        assert calculator._mh1_session._handle.mh1_layer_tables.tables is entry.tables
        report = calculator.radial_table_cache_report()
        assert report["launch_set"]["entries"] == 2
        assert report["launch_set"]["hits"] >= 2
        assert report["launch_set"]["misses"] == 2

        fresh = _staged(model_path, dtype=dtype)
        try:
            fresh.calculate(atoms, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "changed vocabulary and back")
            calculator.calculate(moved, properties=PROPERTIES)
            fresh.close()
            fresh.calculate(moved, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "same-vocabulary rebuild")
            assert projections == [1, 2]

            # Disabling retention must release earlier entries without
            # invalidating the current cursor's arrays.
            calculator.set_radial_table_cache_limits(
                max_pair_bytes=0,
                max_pair_entries=0,
                max_set_bytes=0,
                max_set_entries=0,
            )
            report = calculator.radial_table_cache_report()
            for key in ("pair", "set", "launch_set"):
                assert report[key]["entries"] == report[key]["bytes"] == 0
            calculator.calculate(moved, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "evicted live table")
            calculator.calculate(different_species, properties=PROPERTIES)
            calculator.calculate(moved, properties=PROPERTIES)
            _assert_same_calculator(fresh, calculator, "disabled spline cache")
            assert len(fits) == 4 and projections == [1, 2, 3, 4]
        finally:
            fresh.close()
            fresh.evaluator = None
    finally:
        calculator.close()
        calculator.evaluator = None
