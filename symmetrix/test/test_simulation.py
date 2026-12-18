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
