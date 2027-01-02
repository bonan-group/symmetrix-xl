import json

import numpy as np
import pytest
from ase import Atoms
from foundation_stage_test_utils import _pipeline_capture_model

from symmetrix import Symmetrix
from symmetrix.simulation import SimulationBatch


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("simulation") / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(atomic_numbers=(13, 7))))
    return path


def systems():
    return [
        Atoms(
            "AlN",
            scaled_positions=[[0, 0, 0], [0.43, 0.47, 0.4]],
            cell=[3.3] * 3,
            pbc=True,
        ),
        Atoms(
            "AlNAl",
            positions=[[0, 0, 0], [2, 0.3, 1], [1, 2, 2]],
            cell=[[5, 0, 0], [0.3, 5, 0], [0.4, 0, 5]],
            pbc=True,
        ),
    ]


def reference(model):
    return Symmetrix(
        str(model),
        dtype="float32",
        streamed_edges="direct",
        execution_pipeline="staged",
    )


def assert_same(a, b):
    for get in ("get_potential_energy", "get_forces", "get_stress"):
        np.testing.assert_allclose(
            getattr(a, get)(), getattr(b, get)(), atol=1e-5, rtol=1e-5
        )


def test_independent_rebuild(model):
    atoms = systems()
    calc = reference(model)
    with (
        SimulationBatch(model, atoms, skin=0.6) as run,
        SimulationBatch(model, atoms, skin=0) as fresh,
    ):
        a = atoms[0]
        for k, expected in enumerate([1, 1, 2, 3, 4, 5]):
            if k == 1:
                a.positions[1, 0] += 0.01
            if k == 2:
                a.set_cell(a.cell.array * 0.78, scale_atoms=True)
            if k == 3:
                a.set_cell(
                    a.cell.array @ [[1, 0.4, 0], [0, 1, 0], [0, 0, 1]], scale_atoms=True
                )
            if k == 4:
                a.positions[0] += 3 * a.cell[0] - 2 * a.cell[2]
            if k == 5:
                a.wrap()
            run.update_geometry(atoms)
            fresh.update_geometry(atoms)
            results = run.results()
            assert [r["builds"] for r in results] == [expected, 1]
            for row, control, source in zip(results, fresh.results(), atoms):
                source.calc = calc
                assert_same(row["atoms"], source)
                assert_same(row["atoms"], control["atoms"])


def test_exclusive_calculator_transfer(model):
    atoms = systems()
    calc = reference(model)
    control = reference(model)
    assert SimulationBatch._calculator_rejection_reason(calc) is None
    assert SimulationBatch._calculator_rejection_reason(calc, route="polar") is not None
    calc.calculate(atoms[0], ["energy", "forces"])
    assert calc._mh0_staged_session is not None
    with SimulationBatch._from_calculator(calc, atoms, ids=[10, 20]) as run:
        assert run._calculator is calc
        assert calc._mh0_staged_session is None
        for row, atom in zip(run.results(), atoms, strict=True):
            atom.calc = control
            assert_same(row["atoms"], atom)
        run.repack(atoms[::-1], ids=[20, 10])
        run.update_geometry(atoms[::-1])
        for row, atom in zip(run.results(), atoms[::-1], strict=True):
            assert_same(row["atoms"], atom)


def test_adaptive_skin_is_independent_and_uses_previous_bound(model):
    atoms = systems()
    with (
        SimulationBatch(model, atoms, ids=[10, 20]) as run,
        SimulationBatch(model, atoms, skin=0) as fresh,
    ):
        start = atoms[0].positions.copy()
        for motion, expected, width in [
            (0.1, 1, 0.5),
            (0.3, 2, 1.0),
            (0.6, 2, 1.0),
            (0.9, 3, 1.5),
            (1.5, 3, 1.5),
            (1.8, 4, 1.5),
            (2.7, 5, 1.0),
        ]:
            atoms[0].positions[:] = start
            atoms[0].positions[0, 0] += motion
            run.update_geometry(atoms)
            fresh.update_geometry(atoms)
            stats = run.neighbor_diagnostics
            assert [s["id"] for s in stats] == [10, 20]
            assert [s["builds"] for s in stats] == [expected, 1]
            assert [s["skin"] for s in stats] == [width, 0.5]
            assert all(s["adaptive"] and s["candidate_edges"] > 0 for s in stats)
            assert (
                sum(s["candidate_edges"] for s in stats)
                == run._session.snapshot()["edges"][0]
            )
            for left, right in zip(run.results(), fresh.results()):
                assert_same(left["atoms"], right["atoms"])


def test_large_dirty_rows_preserve_image_order_and_clean_system(model):
    atoms = [systems()[0].repeat((4, 4, 4)), systems()[1]]
    with (
        SimulationBatch(model, atoms, skin=0.5) as run,
        SimulationBatch(model, atoms, skin=0) as fresh,
    ):
        for i in (0, 1):
            atoms[i].positions[0, 1] += 0.32
            run.update_geometry(atoms)
            fresh.update_geometry(atoms)
            stats = run.neighbor_diagnostics
            assert [s["builds"] for s in stats] == [2, i + 1]
            assert all(s["skin"] == 0.5 and not s["adaptive"] for s in stats)
            for left, right in zip(run.results(), fresh.results()):
                assert_same(left["atoms"], right["atoms"])


@pytest.mark.parametrize("backend", ["host", "kokkos"])
def test_staged_ase_skin_changes_on_rebuild(model, monkeypatch, backend):
    calc = reference(model)
    atoms = systems()[1]
    start = atoms.positions.copy()
    for motion, builds, width in [
        (0, 1, 0.5),
        (0.1, 1, 0.5),
        (0.3, 2, 1.0),
        (0.6, 2, 1.0),
        (0.9, 3, 1.5),
    ]:
        atoms.positions[:] = start
        atoms.positions[0, 0] += motion
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
        calc.calculate(atoms, ["energy", "forces", "stress"])
        stats = calc.neighbor_diagnostics
        assert stats["backend"] == backend
        assert stats["adaptive"] and stats["skin"] == width
        assert stats["builds"] == builds
        assert stats["candidate_edges"] > 0
        graph = calc._mh0_staged_session._graph
        assert graph.effective_cutoff == calc.cutoff + width
    calc.close()


def test_ase_builder_switch_cannot_reuse_a_shorter_list(model, monkeypatch):
    calc = reference(model)
    atoms = systems()[1]
    for backend, displacement in (
        ("host", 0),
        ("host", 0.1),
        ("kokkos", 0.2),
        ("host", 0.1),
    ):
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
        atoms.positions[0, 0] += displacement
        calc.calculate(atoms, ["energy", "forces", "stress"])
    assert calc.neighbor_diagnostics["builds"] == 3
    assert calc.neighbor_diagnostics["skin"] == 0.5
    calc.close()
