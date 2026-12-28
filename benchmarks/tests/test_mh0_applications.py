"""Exercise the installed drivers independently of native model availability."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import mh0_applications

    import symmetrix

    class Batch:
        def __init__(self, calculator):
            self.calculator = calculator

        def evaluate(self, frames, properties):
            return [harmonic(c) for c in frames]

    monkeypatch.setattr(symmetrix, "JoinedBatchEvaluator", Batch)
    return mh0_applications


def harmonic(cell):
    # Only the first system starts at equilibrium. Its removal exercises
    # packed-state slicing and reassignment of scheduler slots.
    delta = cell.positions - cell.info["target"]
    stress = np.zeros(6)
    if "target_volume" in cell.info:
        stress[:3] = 0.01 * (cell.get_volume() - cell.info["target_volume"])
    return {
        "energy": float((delta**2).sum() / 2),
        "forces": -delta,
        "stress": stress,
    }


class Single:
    def calculate(self, cell, properties):
        self.results = harmonic(cell)


def make_group(driver):
    from symmetrix.batch import SOURCE_KEY, Source

    cells = [driver.structure(k, False) for k in range(3)]
    for k, c in enumerate(cells):
        c.info[SOURCE_KEY] = Source()
        c.info["target"] = c.positions.copy() + 0.1 * k
        c.set_momenta(np.full_like(c.positions, 0.01 * (k + 1)))
    return driver.Group(Single(), cells, False), cells


@pytest.mark.parametrize("job", ["md", "relax"])
@pytest.mark.parametrize("method", ["ase", "atombatch", "torchsim"])
def test_application_matches_independent(driver, job, method):
    if method != "ase":
        pytest.importorskip("torch_sim" if method == "torchsim" else "atombatch")
    group, cells = make_group(driver)
    args = SimpleNamespace(
        job=job,
        steps=4,
        active=3,
        workflow=False,
        optimizer="fire",
        variable_cell=False,
    )
    reference = driver.independent(*make_group(driver), args)
    if method == "torchsim":
        actual = driver.torch_driver(group, cells, args, "OpenMP")
    elif method == "atombatch":
        actual = driver.scheduled(group, cells, args)
    else:
        actual = driver.ase_group(group, cells, args)
    assert actual.keys() == reference.keys()
    assert group.calls[0] == [0, 1, 2]
    assert group.calls[1:] == ([[1, 2]] if job == "relax" else [[0, 1, 2]]) * args.steps
    for k, frames in actual.items():
        for x, y in zip(frames, reference[k], strict=True):
            for name in y:
                np.testing.assert_allclose(x[name], y[name], atol=1e-12, rtol=0)


@pytest.mark.parametrize("optimizer", ["fire", "lbfgs"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_ase_relaxation_matches_serial(driver, optimizer, variable_cell):
    args = SimpleNamespace(
        job="relax", steps=4, optimizer=optimizer, variable_cell=variable_cell
    )

    def setup():
        group, cells = make_group(driver)
        # Only stress drives the second cell. The first cell is already relaxed.
        cells[1].info["target"] = cells[1].positions.copy()
        cells[1].info["target_volume"] = 0.99 * cells[1].get_volume()
        return group, cells

    group, cells = setup()
    original_cell = cells[1].cell.array.copy()
    reference = driver.independent(*setup(), args)
    actual = driver.ase_group(group, cells, args)
    assert group.calls[0] == [0, 1, 2]
    assert group.calls[1] == ([1, 2] if variable_cell else [2])
    # ASE recovers the deformation by logm after each step. Retaining the
    # optimizer coordinates avoids that round trip and changes its roundoff.
    atol = 1e-10 if variable_cell else 1e-12
    for k in reference:
        for name, value in reference[k][0].items():
            np.testing.assert_allclose(actual[k][0][name], value, atol=atol, rtol=0)
    if variable_cell:
        assert not np.allclose(actual[1][0]["cell"], original_cell)
        assert actual[0][0]["max_gradient"] == 0
    else:
        np.testing.assert_array_equal(cells[1].cell.array, original_cell)


def test_scheduler_identity_and_result_order(driver):
    from symmetrix.batch import SOURCE_KEY, Source

    group, cells = make_group(driver)
    frames = [cells[k].copy() for k in (2, 0, 1)]
    results = group.scheduler_call(frames, driver.PROPERTIES)
    assert group.calls == [[0, 1, 2]]
    assert group.order_changes == 1
    for frame, result in zip(frames, results, strict=True):
        np.testing.assert_array_equal(result["forces"], harmonic(frame)["forces"])
    frames[1].info[SOURCE_KEY] = Source()
    with pytest.raises(ValueError, match="source changed"):
        group.scheduler_call(frames, driver.PROPERTIES)
    with pytest.raises(ValueError, match="duplicate"):
        group.evaluate([cells[0]] * 2, driver.PROPERTIES)


def test_scaling_counts_completed_atom_steps(driver, monkeypatch):
    import mh0_batch_scaling as scaling

    frames = [driver.structure(i, False) for i in range(3)]
    output = []
    for i, frame in enumerate(frames):
        result = frame.copy()
        result.info.update(input_index=i, steps=5)
        result.calc = SimpleNamespace(
            results={
                "energy": 0.0,
                "forces": np.zeros((len(frame), 3)),
                "stress": np.zeros(6),
            }
        )
        output.append(result)
    clock = iter([0.0, 0.002, 1.0, 1.001, 2.0, 2.003])
    monkeypatch.setattr(scaling, "perf_counter", lambda: next(clock))
    record = scaling.measure(frames, lambda: output, driver.PROPERTIES, 3, steps=5)
    assert record["atom_steps"] == 35 * 5
    assert record["us_per_atom_step"] == pytest.approx(2000 / 175)

    output[0].info["steps"] = 4
    with pytest.raises(ValueError, match="step limit"):
        scaling.measure(frames, lambda: output, driver.PROPERTIES, 3, steps=5)


def test_comparison_includes_intermediate_frames(driver):
    from mh0_compare import compare

    rec = dict.fromkeys(
        (
            "model_sha256",
            "skin",
            "properties",
            "precision",
            "space",
            "extension_sha256",
        ),
        "same",
    )
    rec["args"] = {"job": "md", "steps": 2}

    def sample(x):
        return {0: (rec, {"atoms": 1, "steps": 2}, {"energy": np.array(x)})}

    ref = sample([1.0, 1.0, 1.0])
    assert compare(ref, sample([1.0, 1.25, 1.0]))["max_abs"]["energy"] == 0.25
    with pytest.raises(ValueError, match="membership"):
        compare(ref, {})
    with pytest.raises(ValueError, match="shape"):
        compare(ref, sample([1.0, 1.0]))
