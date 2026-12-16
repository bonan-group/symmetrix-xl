"""Per-structure parity evidence for the unified multi-structure batch API.

``Symmetrix.evaluate_batch`` and ``JoinedBatchEvaluator`` join several
structures into one disconnected neighbor graph and split the results back per
structure. This module is the correctness gate: for every admitted family,
execution route, and dtype on the backend under test, the joined result must
reproduce the single-structure ``calculate()`` result for total energy,
per-atom energies, forces and stress, and the joined path must not leak state
between structures or across calls.

Tolerances are absolute (``rtol=0``). ``float32`` uses ``1e-5`` for every field;
``float64`` uses ``1e-12``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes

from symmetrix import JoinedBatchEvaluator, Symmetrix
from symmetrix.batch import SOURCE_KEY, Source

_FAMILY_MODEL_FIXTURES = {
    "MACE": "compact_mace_model",
    "MACE_Nonlinear": "mh1_model_path",
}

_PROPERTIES = ("energy", "forces", "stress")

_TOLERANCES = {
    "float32": {"energy": 1e-5, "energies": 1e-5, "forces": 1e-5, "stress": 1e-5},
    "float64": {"energy": 1e-12, "energies": 1e-12, "forces": 1e-12, "stress": 1e-12},
}

_ADMITTED_MATRIX = (
    ("MACE", "whole-module", "float32"),
    ("MACE", "whole-module", "float64"),
    ("MACE", "staged", "float32"),
    ("MACE", "staged", "float64"),
    ("MACE_Nonlinear", "whole-module", "float32"),
    ("MACE_Nonlinear", "whole-module", "float64"),
    ("MACE_Nonlinear", "staged", "float32"),
    ("MACE_Nonlinear", "staged", "float64"),
)

_REPEAT_REDUCTION_TOL = 1e-12


def _mh0_structures() -> list[Atoms]:
    """Mixed-cell, mixed-size AlN-like structures for the compact MH-0 model."""

    def make(count, cell, seed):
        rng = np.random.default_rng(seed)
        numbers = np.array([13, 7] * ((count + 1) // 2))[:count]
        atoms = Atoms(numbers=numbers, cell=[cell] * 3, pbc=True)
        atoms.positions = rng.uniform(0.3, cell - 0.3, (count, 3))
        return atoms

    return [make(4, 9.0, 0), make(6, 8.0, 1), make(3, 10.0, 2)]


def _mh1_structures() -> list[Atoms]:
    """Mixed-cell, mixed-size SiH structures for the generalized MH-1 model."""

    def make(count, cell, seed):
        rng = np.random.default_rng(seed)
        numbers = np.array([14, 1] * ((count + 1) // 2))[:count]
        atoms = Atoms(numbers=numbers, cell=[cell] * 3, pbc=True)
        atoms.positions = rng.uniform(0.3, cell - 0.3, (count, 3))
        return atoms

    return [make(4, 7.0, 0), make(5, 6.5, 1), make(3, 7.5, 2)]


@pytest.fixture(scope="session")
def mh1_model_path(tmp_path_factory):
    """The generalized MH-1 model the family-conformance suite builds."""
    try:
        from test_mh1 import _make_generalized_mh1
    except Exception as exc:  # pragma: no cover - depends on mace-torch
        pytest.skip(f"the MH-1 model builder is unavailable: {exc}")

    _model, data = _make_generalized_mh1((4, 2, 4, 2, []))
    path = tmp_path_factory.mktemp("batch-parity-mh1") / "mh1-generalized.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


@pytest.fixture(scope="session")
def staged_mace_model_path(tmp_path_factory):
    """A non-residual two-interaction MH-0 model the staged route admits.

    ``compact_mace_model`` (the released MACE-MP-0b3-medium export) carries a
    first-layer residual, which the foundation cursor refuses by name, so the
    staged arm needs the same non-residual AlN model the staged test surface
    uses elsewhere.
    """

    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(atomic_numbers=(13, 7))
    path = tmp_path_factory.mktemp("batch-parity-staged") / "mace-staged.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


def _family_case(request, family, pipeline):
    fixture = _FAMILY_MODEL_FIXTURES[family]
    if family == "MACE" and pipeline == "staged":
        fixture = "staged_mace_model_path"
    model_path = Path(request.getfixturevalue(fixture))
    if family == "MACE":
        return model_path, _mh0_structures()
    return model_path, _mh1_structures()


def _make_calculator(model_path, pipeline, dtype):
    from symmetrix import load_backend

    native = load_backend()
    if (
        pipeline == "staged"
        and dtype == "float64"
        and getattr(native, "_kokkos_default_execution_space", lambda: None)() == "HIP"
    ):
        pytest.skip("FP64 staged is not admitted on HIP device targets")
    return Symmetrix(
        str(model_path),
        dtype=dtype,
        streamed_edges="direct",
        execution_pipeline=pipeline,
    )


def _single_reference(calculator, atoms, properties):
    copy = atoms.copy()
    copy.info.pop(SOURCE_KEY, None)
    calculator.calculate(copy, list(properties), all_changes)
    return {
        key: np.array(value, copy=True) for key, value in calculator.results.items()
    }


def _assert_same_within_reduction_roundoff(result, baseline, label, dtype):
    tol = _REPEAT_REDUCTION_TOL if dtype == "float64" else 1e-5
    if dtype == "float64":
        assert result["energy"] == baseline["energy"], label
        np.testing.assert_array_equal(result["energies"], baseline["energies"], label)
    else:
        assert result["energy"] == pytest.approx(baseline["energy"], abs=tol), label
        np.testing.assert_allclose(
            result["energies"], baseline["energies"], rtol=0.0, atol=tol, err_msg=label
        )
    np.testing.assert_allclose(
        result["forces"],
        baseline["forces"],
        rtol=0.0,
        atol=tol,
        err_msg=f"{label} forces",
    )
    np.testing.assert_allclose(
        result["stress"],
        baseline["stress"],
        rtol=0.0,
        atol=tol,
        err_msg=f"{label} stress",
    )


def _assert_matches_reference(results, structures, calculator, dtype, label_prefix):
    assert len(results) == len(structures)
    tolerances = _TOLERANCES[dtype]
    for index, (result, atoms) in enumerate(zip(results, structures)):
        reference = _single_reference(calculator, atoms, _PROPERTIES)
        label = f"{label_prefix} structure {index}"
        assert result["energy"] == pytest.approx(
            float(reference["energy"]), rel=0, abs=tolerances["energy"]
        )
        assert result["free_energy"] == result["energy"]
        np.testing.assert_allclose(
            result["energies"],
            reference["energies"],
            rtol=0.0,
            atol=tolerances["energies"],
            err_msg=f"{label} per-atom energies",
        )
        np.testing.assert_allclose(
            result["forces"],
            reference["forces"],
            rtol=0.0,
            atol=tolerances["forces"],
            err_msg=f"{label} forces",
        )
        np.testing.assert_allclose(
            result["stress"],
            reference["stress"],
            rtol=0.0,
            atol=tolerances["stress"],
            err_msg=f"{label} stress",
        )
        assert result["energies"].shape == (len(atoms),)
        assert result["forces"].shape == (len(atoms), 3)


# --- per-structure parity ----------------------------------------------------


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_evaluate_batch_matches_single_structure(request, family, pipeline, dtype):
    model_path, structures = _family_case(request, family, pipeline)
    calculator = _make_calculator(model_path, pipeline, dtype)

    results = calculator.evaluate_batch(structures, _PROPERTIES)
    _assert_matches_reference(
        results, structures, calculator, dtype, f"{family} {pipeline} {dtype}"
    )


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_joined_batch_evaluator_matches_single_structure(
    request, family, pipeline, dtype
):
    model_path, structures = _family_case(request, family, pipeline)
    for atoms in structures:
        atoms.info[SOURCE_KEY] = Source()
    calculator = _make_calculator(model_path, pipeline, dtype)
    batcher = JoinedBatchEvaluator(calculator)

    results = batcher.evaluate(structures, _PROPERTIES)
    _assert_matches_reference(
        results,
        structures,
        _make_calculator(model_path, pipeline, dtype),
        dtype,
        f"evaluator {family} {pipeline} {dtype}",
    )


# --- state isolation and repeatability --------------------------------------


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_evaluate_batch_is_structurally_independent(request, family, pipeline, dtype):
    model_path, structures = _family_case(request, family, pipeline)
    calculator = _make_calculator(model_path, pipeline, dtype)

    baseline = calculator.evaluate_batch(structures, _PROPERTIES)

    replacement = structures[1].copy()
    replacement.positions += 0.3
    replaced = calculator.evaluate_batch(
        [structures[0], replacement, structures[2]], _PROPERTIES
    )

    for index in (0, 2):
        _assert_same_within_reduction_roundoff(
            replaced[index],
            baseline[index],
            f"{family} {pipeline} {dtype} structure {index}",
            dtype,
        )


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_evaluate_batch_sub_skin_displacement_matches_fresh(
    request, family, pipeline, dtype
):
    model_path, structures = _family_case(request, family, pipeline)
    for atoms in structures:
        atoms.info[SOURCE_KEY] = Source()
    calculator = _make_calculator(model_path, pipeline, dtype)
    batcher = JoinedBatchEvaluator(calculator)

    # First call warms the joined graph; the second call only refreshes geometry
    # for a displacement smaller than the neighbor skin.
    batcher.evaluate(structures, _PROPERTIES)

    structures[1].positions += 0.2 * calculator.neighbor_skin
    results = batcher.evaluate(structures, _PROPERTIES)

    fresh = _make_calculator(model_path, pipeline, dtype)
    reference = _single_reference(fresh, structures[1], _PROPERTIES)

    tolerances = _TOLERANCES[dtype]
    assert results[1]["energy"] == pytest.approx(
        float(reference["energy"]), rel=0, abs=tolerances["energy"]
    )
    np.testing.assert_allclose(
        results[1]["energies"],
        reference["energies"],
        rtol=0.0,
        atol=tolerances["energies"],
    )
    np.testing.assert_allclose(
        results[1]["forces"],
        reference["forces"],
        rtol=0.0,
        atol=tolerances["forces"],
    )
    np.testing.assert_allclose(
        results[1]["stress"],
        reference["stress"],
        rtol=0.0,
        atol=tolerances["stress"],
    )


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_evaluate_batch_repeated_is_identical(request, family, pipeline, dtype):
    model_path, structures = _family_case(request, family, pipeline)
    calculator = _make_calculator(model_path, pipeline, dtype)

    first = calculator.evaluate_batch(structures, _PROPERTIES)
    second = calculator.evaluate_batch(structures, _PROPERTIES)

    for index in range(len(structures)):
        _assert_same_within_reduction_roundoff(
            second[index],
            first[index],
            f"{family} {pipeline} {dtype} structure {index}",
            dtype,
        )


@pytest.mark.parametrize("family,pipeline,dtype", _ADMITTED_MATRIX)
def test_evaluate_batch_single_structure_refuses(request, family, pipeline, dtype):
    model_path, structures = _family_case(request, family, pipeline)
    calculator = _make_calculator(model_path, pipeline, dtype)

    with pytest.raises(ValueError, match="at least two structures"):
        calculator.evaluate_batch([structures[0]], _PROPERTIES)


def _tracked_crystal():
    # Both images of the Al-N pair and periodic self images lie inside 4.5 Å.
    atoms = Atoms(
        "AlN",
        positions=[[0.04, 1.0, 1.0], [1.9, 1.4, 1.2]],
        cell=[[3.8, 0.2, 0], [0, 11, 0], [0, 0, 10]],
        pbc=True,
    )
    atoms.info[SOURCE_KEY] = Source()
    return atoms


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_joined_periodic_images_match_fresh(staged_mace_model_path, pipeline, dtype):
    def calculator():
        return _make_calculator(staged_mace_model_path, pipeline, dtype)

    first = _tracked_crystal()
    second = first.copy()
    assert first.info[SOURCE_KEY] is second.info[SOURCE_KEY]
    calc = calculator()
    batcher = JoinedBatchEvaluator(calc)
    batcher.evaluate([first, second], _PROPERTIES)
    builds = calc.neighbor_cache_build_count

    # The two frames share a trajectory but occupy different periodic images.
    first.positions[1] += 2 * first.cell[0] - first.cell[2]
    second.positions[0, 0] -= 0.08
    second.wrap()
    for label in ("wrapped", "strained"):
        if label == "strained":
            first.set_cell(first.cell * 1.01, scale_atoms=True)
        frames = [first, second]
        results = batcher.evaluate(frames, _PROPERTIES)
        assert calc.neighbor_cache_build_count == builds
        for result, frame in zip(results, frames):
            _assert_matches_reference([result], [frame], calculator(), dtype, label)


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_joined_topology_change_matches_fresh(
    staged_mace_model_path, pipeline, dtype, monkeypatch
):
    def calculator():
        return _make_calculator(staged_mace_model_path, pipeline, dtype)

    frames = [_tracked_crystal(), _tracked_crystal()]
    calc = calculator()
    batcher = JoinedBatchEvaluator(calc)
    batcher.evaluate(frames, _PROPERTIES)
    builds = calc.neighbor_cache_build_count
    # Remove the first pair, shifting the second structure's edge offsets.
    frames[0].positions[1, 1] += 5.0

    def fail_after_topology(*args):
        raise RuntimeError("interrupted batch")

    with monkeypatch.context() as patch:
        patch.setattr(batcher, "_tune", fail_after_topology)
        with pytest.raises(RuntimeError, match="interrupted batch"):
            batcher.evaluate(frames, _PROPERTIES)
    assert calc.neighbor_cache_build_count > builds
    for label in ("retry", "restored", "open"):
        if label == "restored":
            frames[0].positions[1, 1] -= 5.0
        elif label == "open":
            frames[0].pbc[0] = False
        results = batcher.evaluate(frames, _PROPERTIES)
        for result, frame in zip(results, frames):
            _assert_matches_reference([result], [frame], calculator(), dtype, label)


@pytest.mark.parametrize("tracked", [False, True])
def test_staged_rotated_open_slab_matches_fresh(staged_mace_model_path, tracked):
    slab = Atoms(
        "AlN",
        positions=[[0.1, 1, 0.2], [0.3, 1.4, 5.2]],
        cell=[[0, 0, 7], [0, 8, 0], [0, 0, 0]],
        pbc=[True, True, False],
    )
    if tracked:
        slab.info[SOURCE_KEY] = Source()
    calc = _make_calculator(staged_mace_model_path, "staged", "float32")
    result = calc.evaluate_batch([slab, _tracked_crystal()])[0]
    # Vacuum along the open axis has no effect on energy or forces.
    reference = slab.copy()
    reference.cell[2] = [-12, 0, 0]
    fresh = _make_calculator(staged_mace_model_path, "staged", "float32")
    expected = _single_reference(fresh, reference, ("energy", "forces"))
    for key in ("energy", "energies", "forces"):
        np.testing.assert_allclose(result[key], expected[key], atol=1e-5, rtol=0)
    np.testing.assert_array_equal(slab.cell[2], np.zeros(3))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_mh1_one_joined_walk(mh1_model_path, dtype, monkeypatch):
    from symmetrix import pipeline_artifacts

    structures = _mh1_structures()
    structures[0].cell[0, 1] = 0.35
    calculator = _make_calculator(mh1_model_path, "staged", dtype)
    cursors = []
    make_cursor = pipeline_artifacts.make_mh1_cursor

    def record_cursor(handle, model, graph, **kwargs):
        assert handle.evaluator is calculator.evaluator
        assert graph.payload["nodes"] == sum(map(len, structures))
        cursor, carrier = make_cursor(handle, model, graph, **kwargs)
        cursors.append(cursor)
        return cursor, carrier

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_artifacts, "make_mh1_cursor", record_cursor)
        patch.setattr(calculator, "calculate", lambda *args: pytest.fail("single walk"))
        results = calculator.evaluate_batch(structures, _PROPERTIES)

    (cursor,) = cursors
    assert cursor.position() == "finished"
    assert cursor.precision == dtype
    assert calculator.evaluator.mh1_pipeline_module_count == 17
    for stage in ("r1_forward", "r1_reverse"):
        assert cursor._launched_module_path(stage)
    for result, atoms in zip(results, structures, strict=True):
        _assert_matches_reference(
            [result],
            [atoms],
            _make_calculator(mh1_model_path, "staged", dtype),
            dtype,
            "fresh MH1",
        )
    whole = _make_calculator(mh1_model_path, "whole-module", dtype)
    reference = whole.evaluate_batch(structures, _PROPERTIES)
    for actual, expected in zip(results, reference, strict=True):
        for field, atol in _TOLERANCES[dtype].items():
            np.testing.assert_allclose(
                actual[field], expected[field], rtol=0, atol=atol, err_msg=field
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_mh1_retained_images_and_membership(mh1_model_path, dtype):
    first = _tracked_crystal()
    first.numbers[:] = [14, 1]
    second = _mh1_structures()[1]
    second.info[SOURCE_KEY] = Source()
    isolated = Atoms("Si", cell=[12, 11, 10], pbc=False)
    structures = [first, isolated, second]
    calculator = _make_calculator(mh1_model_path, "staged", dtype)
    batch = JoinedBatchEvaluator(calculator)

    def check(count):
        results = batch.evaluate(structures, _PROPERTIES)
        assert batch.joined_graph_prepare_count == count
        _assert_matches_reference(
            results,
            structures,
            _make_calculator(mh1_model_path, "staged", dtype),
            dtype,
            "retained MH1",
        )
        return results

    baseline = check(1)
    np.testing.assert_array_equal(baseline[1]["stress"], 0)
    cursor = batch._joined_graph.cursor
    with pytest.raises((ValueError, RuntimeError), match="offsets"):
        cursor.reduce_segmented_stress([0, 1], [1.0])
    with pytest.raises((ValueError, RuntimeError), match="volume"):
        cursor.reduce_segmented_stress([0, sum(map(len, structures))], [0.0])
    first.positions[0] += first.cell[0] + [0.03, -0.02, 0.01]
    second.positions[2, 0] += 0.05
    check(1)
    second.set_cell(second.cell * 1.001, scale_atoms=True)
    check(1)
    assert batch._joined_graph.cursor is cursor
    first.numbers[0] = 1
    check(2)
    structures[:] = [second, first]
    check(3)
    first.pbc[0] = False
    check(4)
    repeated = check(4)
    for result, previous in zip(batch.evaluate(structures), repeated, strict=True):
        assert "stress" not in result
        np.testing.assert_allclose(
            result["forces"],
            previous["forces"],
            rtol=0,
            atol=_TOLERANCES[dtype]["forces"],
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_mh1_recompacts_candidates(mh1_model_path, dtype):
    calculator = _make_calculator(mh1_model_path, "staged", dtype)
    pair = Atoms(
        "SiH", positions=[[0, 0, 0], [calculator.cutoff + 0.06, 0, 0]], cell=[12] * 3
    )
    pair.info[SOURCE_KEY] = Source()
    structures = [pair, _mh1_structures()[0]]
    batch = JoinedBatchEvaluator(calculator)
    batch.evaluate(structures, _PROPERTIES)
    cursor = batch._joined_graph.cursor
    before = cursor.active_edges()
    pair.positions[1, 0] -= 0.13
    moved = batch.evaluate(structures, _PROPERTIES)
    assert batch._joined_graph.cursor is cursor
    assert cursor.active_edges() == before + 2
    _assert_matches_reference(
        moved,
        structures,
        _make_calculator(mh1_model_path, "staged", dtype),
        dtype,
        "cutoff crossing",
    )
