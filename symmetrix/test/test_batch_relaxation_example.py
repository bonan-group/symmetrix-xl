"""Exercise the downloadable drivers without downloading model checkpoints."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/user/examples/relax_batch.py"


@pytest.mark.parametrize(
    "driver, dependency", [("torchsim", "torch_sim"), ("atombatch", "atombatch")]
)
def test_batch_relaxation_keeps_input_order_and_singleton(
    tmp_path, monkeypatch, driver, dependency
):
    pytest.importorskip(dependency)
    spec = importlib.util.spec_from_file_location("relax_batch", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    from symmetrix.batch import SOURCE_KEY

    def harmonic(atoms):
        x = atoms.positions
        return {"energy": float((x**2).sum() / 2), "forces": -x}

    calls = []

    class Batch:
        def __init__(self, calc):
            self.calc = calc

        def evaluate(self, frames, properties):
            assert len(frames) >= 2
            assert len({id(a.info[SOURCE_KEY]) for a in frames}) == len(frames)
            calls.append(len(frames))
            return [harmonic(a) for a in frames]

    class Single:
        def calculate(self, atoms, properties):
            calls.append(1)
            self.results = harmonic(atoms)

    monkeypatch.setattr(example, "JoinedBatchEvaluator", Batch)
    cells = [
        Atoms("H2", positions=[[0.2, 0, 0], [0, 0.3, 0]], cell=[5] * 3, pbc=True),
        Atoms("He", positions=[[0, 0, 0]], cell=[4] * 3, pbc=True),
    ]
    results = getattr(example, f"relax_{driver}")(
        cells, example.make_evaluator(Single()), 0.01, 3
    )
    assert calls == [2, 1, 1, 1]
    path = tmp_path / "results.extxyz"
    write(path, results)
    moving, finished = read(path, index=":")
    assert [moving.info["input_index"], finished.info["input_index"]] == [0, 1]
    assert moving.info["steps"] == 3 and not moving.info["converged"]
    assert finished.info["steps"] == 0 and finished.info["converged"]
    assert 0 < moving.info["max_force"] < 0.3
    for atoms in (moving, finished):
        assert SOURCE_KEY not in atoms.info
        expected = harmonic(atoms)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-8)
        assert atoms.get_potential_energy() == pytest.approx(
            expected["energy"], abs=1e-8
        )
