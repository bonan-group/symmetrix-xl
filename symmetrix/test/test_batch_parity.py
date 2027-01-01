"""Per-structure parity evidence for the unified multi-structure batch API.

``Symmetrix.evaluate_batch`` and ``JoinedBatchEvaluator`` join several
structures into one disconnected neighbor graph and split the results back per
structure. This module is the correctness gate: for every admitted family,
execution route, and dtype on the backend under test, the joined result must
reproduce the single-structure ``calculate()`` result for total energy,
per-atom energies, forces and stress, and the joined path must not leak state
between structures or across calls.

The base matrix uses absolute tolerances of ``1e-5`` for float32 and ``1e-12``
for float64. The Polar and staged HIP MACELES comparisons also account for
roundoff in large fields.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes

from symmetrix import JoinedBatchEvaluator, Symmetrix, _backend_build_info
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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_device_batch_uses_disjoint_cells_and_images(
    staged_mace_model_path, dtype, monkeypatch
):
    from symmetrix import neighbor_graph

    frames = _mh0_structures()
    frames[0].cell = [[3.1, 0, 0], [0.4, 3.6, 0], [0.5, 0.2, 4.2]]
    frames[0].positions[0] += 2 * frames[0].cell[1]
    frames[1].pbc = [True, False, True]
    frames[2].pbc = False
    # The same Cartesian positions must have independent neighbor sets.
    frames[2].positions[:] = frames[0].positions[:3]
    frames.append(Atoms("Al", positions=[frames[0].positions[1]], cell=[12] * 3))
    for frame in frames:
        frame.info[SOURCE_KEY] = Source()

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    host = _make_calculator(staged_mace_model_path, "staged", dtype)
    expected = host.evaluate_batch(frames, _PROPERTIES)
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calc = _make_calculator(staged_mace_model_path, "staged", dtype)
    batch = JoinedBatchEvaluator(calc)

    def no_host_list(*args, **kwargs):
        pytest.fail("Device batch called a host neighbor provider")

    monkeypatch.setattr(neighbor_graph, "neighbor_list", no_host_list)
    monkeypatch.setattr(neighbor_graph, "_ase_neighbor_list", no_host_list)
    for order in ([0, 1, 2, 3], [3, 2, 0], [2, 1]):
        results = batch.evaluate([frames[i] for i in order], _PROPERTIES)
        assert calc.neighbor_graph_backend == "kokkos"
        for i, result in zip(order, results, strict=True):
            for key, tolerance in _TOLERANCES[dtype].items():
                np.testing.assert_allclose(
                    result[key], expected[i][key], atol=tolerance, rtol=0
                )
    assert batch.joined_graph_prepare_count == 3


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


# --- extended model-family batch parity (MACEField, MACELES, MACE_Polar) -----


def _synthetic_macefield_v4_model(atomic_numbers=(13, 7)):
    """Pure-JSON v4 ``pre_linear_up`` MACEField model for whole-module & staged."""

    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(atomic_numbers=atomic_numbers)
    channels = model["num_channels"]
    l_max_h = model["L_max"]
    hidden_size = ((l_max_h + 1) ** 2) * channels
    hidden_irreps = f"{channels}x0e+{channels}x1o"
    eye_block = np.eye(channels, dtype=float).reshape(-1).tolist()
    rng = np.random.default_rng(42)
    fw = rng.normal(0.0, 0.05, 2 * channels * channels).tolist()
    lw = rng.normal(0.0, 0.05, 2 * channels * channels).tolist()
    model["model_type"] = "MACEField"
    model["symmetrix_format_version"] = 4
    model["h1_affine_mode"] = "pre_linear_up"
    model["h1_affine_version"] = 1
    model["readout_1_weights_for_H1_pre_linear_up"] = model.pop("readout_1_weights")
    model["H2_weights_for_H1_pre_linear_up"] = model.pop("H2_weights_for_H1")
    model["has_field_coupling"] = True
    model["H1_product_weights"] = model["H1_weights"]
    model["H1_linear_up_weights"] = eye_block * (l_max_h + 1)
    model["field_couplings"] = [
        {
            "field_feats_irreps_in1": hidden_irreps,
            "field_feats_irreps_in2": "1x1o",
            "field_feats_irreps_out": hidden_irreps,
            "field_linear_irreps_in": hidden_irreps,
            "field_linear_irreps_out": hidden_irreps,
            "field_feats_output_mask": [1.0] * hidden_size,
            "field_linear_output_mask": [1.0] * hidden_size,
            "field_linear_bias": [],
            "field_feats_weight": fw,
            "field_linear_weight": lw,
            "field_feats_instructions": [
                {
                    "i_in1": 0,
                    "i_in2": 0,
                    "i_out": 1,
                    "connection_mode": "uvw",
                    "path_weight": 1.0,
                    "path_shape": [channels, 1, channels],
                },
                {
                    "i_in1": 1,
                    "i_in2": 0,
                    "i_out": 0,
                    "connection_mode": "uvw",
                    "path_weight": 1.0,
                    "path_shape": [channels, 1, channels],
                },
            ],
            "field_linear_instructions": [
                {
                    "i_in": 0,
                    "i_out": 0,
                    "path_weight": 1.0,
                    "path_shape": [channels, channels],
                },
                {
                    "i_in": 1,
                    "i_out": 1,
                    "path_weight": 1.0,
                    "path_shape": [channels, channels],
                },
            ],
        }
    ]
    return model


@pytest.fixture(scope="session")
def staged_macefield_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("batch-parity-macefield") / "macefield-v4.json"
    path.write_text(json.dumps(_synthetic_macefield_v4_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="session")
def staged_maceles_model_path(tmp_path_factory):
    from test_staged_les_calculator import _scaled_les_model

    path = tmp_path_factory.mktemp("batch-parity-maceles") / "maceles.json"
    path.write_text(json.dumps(_scaled_les_model(), separators=(",", ":")))
    return path


def _field_structures():
    aln1 = Atoms(
        "Al2N2",
        positions=[[0, 0, 0], [1.5, 1.5, 1.5], [0.8, 0.8, 0.8], [2.3, 2.3, 2.3]],
        cell=[6.0, 6.0, 6.0],
        pbc=True,
    )
    aln2 = Atoms(
        "Al3N2",
        positions=[
            [0, 0, 0],
            [2.0, 0.5, 0.5],
            [0.5, 2.0, 0.5],
            [1.5, 1.5, 2.0],
            [3.0, 3.0, 3.0],
        ],
        cell=[6.5, 6.5, 6.5],
        pbc=True,
    )
    return [aln1, aln2]


def _water_structures():
    def cell(side, seed, pbc=True):
        rng = np.random.default_rng(seed)
        pos = [
            [1.5, 1.5, 1.5],
            [2.46, 1.5, 1.5],
            [1.26, 2.43, 1.5],
            [5.0, 5.0, 5.0],
            [5.96, 5.0, 5.0],
            [4.76, 5.93, 5.0],
        ]
        atoms = Atoms("OH2OH2", positions=pos, cell=[side] * 3, pbc=pbc)
        atoms.positions += rng.uniform(-0.04, 0.04, atoms.positions.shape)
        return atoms

    return [cell(8.5, 20, True), cell(9.2, 21, True)]


@pytest.mark.parametrize(
    "pipeline,dtype",
    [("staged", "float32"), ("whole-module", "float32"), ("whole-module", "float64")],
)
def test_macefield_batch_matches_single_structure(
    staged_macefield_model_path, pipeline, dtype
):
    efield = [0.05, -0.03, 0.08]
    props = ("energy", "forces", "stress", "polarization")
    keys = ("energy", "energies", "node_energy", "forces", "stress", "polarization")
    tol = 1e-5 if dtype == "float32" else 1e-12

    def make_calc():
        return Symmetrix(
            str(staged_macefield_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline=pipeline,
            electric_field=efield,
        )

    structures = _field_structures()
    batch_results = make_calc().evaluate_batch(structures, props)
    ref_calc = make_calc()
    for result, atoms in zip(batch_results, structures, strict=True):
        expected = _single_reference(ref_calc, atoms, props)
        for key in keys:
            np.testing.assert_allclose(
                result[key], expected[key], rtol=0.0, atol=tol, err_msg=key
            )

    # JoinedBatchEvaluator reuse with sub-skin displacement
    tracked = [a.copy() for a in structures]
    for atoms in tracked:
        atoms.info[SOURCE_KEY] = Source()
    evaluator = JoinedBatchEvaluator(make_calc())
    evaluator.evaluate(tracked, props)
    tracked[0].positions += 0.02
    reused = evaluator.evaluate(tracked, props)
    assert evaluator.joined_graph_prepare_count == 1
    for result, atoms in zip(reused, tracked, strict=True):
        expected = _single_reference(make_calc(), atoms, props)
        for key in keys:
            np.testing.assert_allclose(
                result[key], expected[key], rtol=0.0, atol=tol, err_msg=key
            )


@pytest.mark.parametrize(
    "pipeline,dtype",
    [("staged", "float32"), ("whole-module", "float32"), ("whole-module", "float64")],
)
def test_maceles_batch_matches_single_structure(
    staged_maceles_model_path, pipeline, dtype
):
    props = ("energy", "forces", "stress", "latent_charges")
    keys = (
        "energy",
        "energies",
        "forces",
        "stress",
        "les_energy",
        "mace_les_energy",
        "latent_charges",
    )
    tol = 1e-5 if dtype == "float32" else 1e-12

    def check(result, expected, key):
        # Joined rocBLAS calls have different row counts from single calls.
        # Only the staged FP32 forces and atomic energies need a scale term.
        atol = tol
        if (
            dtype == "float32"
            and pipeline == "staged"
            and key in ("forces", "energies")
            and _backend_build_info()["backend"] == "hip"
        ):
            atol = max(
                atol, 16 * np.finfo(np.float32).eps * np.max(np.abs(expected[key]))
            )
        np.testing.assert_allclose(
            result[key],
            expected[key],
            rtol=0.0,
            atol=atol,
            equal_nan=False,
            err_msg=key,
        )

    def make_calc():
        return Symmetrix(
            str(staged_maceles_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline=pipeline,
        )

    structures = _water_structures()
    batch_results = make_calc().evaluate_batch(structures, props)
    ref_calc = make_calc()
    for result, atoms in zip(batch_results, structures, strict=True):
        expected = _single_reference(ref_calc, atoms, props)
        for key in keys:
            check(result, expected, key)

    # JoinedBatchEvaluator reuse + mixed periodic/nonperiodic batch
    tracked = [a.copy() for a in structures]
    for atoms in tracked:
        atoms.info[SOURCE_KEY] = Source()
    evaluator = JoinedBatchEvaluator(make_calc())
    evaluator.evaluate(tracked, props)
    tracked[0].positions += 0.02
    reused = evaluator.evaluate(tracked, props)
    assert evaluator.joined_graph_prepare_count == 1
    for result, atoms in zip(reused, tracked, strict=True):
        expected = _single_reference(make_calc(), atoms, props)
        for key in keys:
            check(result, expected, key)

    mixed = _water_structures()
    mixed[1].pbc = False
    mixed_props = ("energy", "forces", "latent_charges")
    mixed_results = make_calc().evaluate_batch(mixed, mixed_props)
    for result, atoms in zip(mixed_results, mixed, strict=True):
        expected = _single_reference(make_calc(), atoms, mixed_props)
        for key in ("energy", "energies", "forces", "les_energy", "latent_charges"):
            check(result, expected, key)

    # Mixed-axis PBC refuses explicitly by name
    bad = _water_structures()
    bad[0].pbc = [True, True, False]
    with pytest.raises(ValueError, match="mixed-axis PBC"):
        make_calc().evaluate_batch(bad, ("energy", "forces"))


@pytest.fixture(scope="session")
def polar_batch_model_path(tmp_path_factory):
    configured = os.environ.get("SYMMETRIX_POLAR_MODEL_JSON")
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
    try:
        from test_polar_staged_pipeline import _polar_model_data

        path = tmp_path_factory.mktemp("batch-parity-polar") / "polar.json"
        path.write_text(json.dumps(_polar_model_data(), separators=(",", ":")))
        return path
    except Exception:
        pass
    cached = Path("~/.cache/symmetrix/test-models/MACE-POLAR-1-M.json").expanduser()
    if cached.is_file():
        return cached
    pytest.skip(
        "MACE_Polar batch parity requires either mace-torch or a cached "
        "MACE-POLAR-1-M.json (or SYMMETRIX_POLAR_MODEL_JSON)"
    )


def _polar_structures():
    sih2 = Atoms(
        numbers=[14, 1, 1],
        positions=[[0.0, 0.0, 0.0], [1.7, 0.2, 0.1], [0.3, 1.8, 0.4]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    si2h2 = Atoms(
        numbers=[14, 14, 1, 1],
        positions=[
            [0.2, 0.1, 0.0],
            [2.5, 0.4, 0.3],
            [0.6, 1.7, 0.2],
            [2.9, 1.9, 0.5],
        ],
        cell=[8.5, 8.5, 8.5],
        pbc=True,
    )
    return [sih2, si2h2]


def _assert_polar_field(actual, expected, dtype, key):
    # Changing the backbone row count changes reduction order. The synthetic
    # Polar response amplifies single-ulp feature changes at forces above
    # 1,000. Use the staged Polar energy budget per field, keeping the
    # absolute floor for small fields.
    backend = _backend_build_info()["backend"]
    hip_force = key == "forces" and backend == "hip"
    atol, rtol = 1e-11, 0.0
    if dtype == "float32":
        # The mixed periodic/isolated HIP force difference reaches 1.7e-4
        # of the field scale even for the whole-module control.
        budget = 2e-4 if hip_force else 1024 * np.finfo(np.float32).eps
        atol = max(5e-5, budget * np.max(np.abs(expected)))
    elif key == "forces" and backend in ("cpu", "hip"):
        # Keep the absolute floor at small components. At 1161 eV/A the
        # FP64 joined and single reductions differ by up to 2.8e-14 relative.
        rtol = (128 if hip_force else 32) * np.finfo(np.float64).eps
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=atol, equal_nan=False, err_msg=key
    )


def test_polar_force_roundoff_keeps_small_fp64_components_strict():
    expected = np.array([1161.0, 0.0, 0.0])
    _assert_polar_field(expected + [1e-3, 0, 0], expected, "float32", "forces")
    for delta in ([0, 2e-11, 0], [5e-11, 0, 0]):
        with pytest.raises(AssertionError):
            _assert_polar_field(expected + delta, expected, "float64", "forces")


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_mace_polar_batch_matches_single_structure(polar_batch_model_path, dtype):
    props = ("energy", "forces", "stress", "dipole")

    def make_calc():
        return Symmetrix(
            str(polar_batch_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline="whole-module",
            polar_electrostatics="direct_reciprocal",
        )

    structures = _polar_structures()
    structures[0].info["electric_field"] = [0.02, -0.01, 0.03]
    structures[1].info["total_charge"] = 1.0
    structures[1].info["total_spin"] = 1.0

    batch_results = make_calc().evaluate_batch(structures, props)
    ref_calc = make_calc()
    for result, atoms in zip(batch_results, structures, strict=True):
        expected = _single_reference(ref_calc, atoms, props)
        for key in ("energy", "forces", "stress", "dipole"):
            _assert_polar_field(result[key], expected[key], dtype, key)

    # JoinedBatchEvaluator reuse with sub-skin displacement
    tracked = [a.copy() for a in structures]
    for atoms in tracked:
        atoms.info[SOURCE_KEY] = Source()
    evaluator = JoinedBatchEvaluator(make_calc())
    evaluator.evaluate(tracked, props)
    tracked[0].positions += 0.02
    reused = evaluator.evaluate(tracked, props)
    assert evaluator.joined_graph_prepare_count == 1
    for result, atoms in zip(reused, tracked, strict=True):
        expected = _single_reference(make_calc(), atoms, props)
        for key in ("energy", "forces", "stress", "dipole"):
            _assert_polar_field(result[key], expected[key], dtype, key)


def test_mace_polar_batch_adds_d3_as_single_structures_do(polar_batch_model_path):
    from symmetrix.corrections import D3Correction

    props = ("energy", "forces", "stress", "dipole")

    def make_calc(**options):
        return Symmetrix(
            str(polar_batch_model_path),
            dtype="float64",
            streamed_edges="direct",
            execution_pipeline="whole-module",
            polar_electrostatics="direct_reciprocal",
            **options,
        )

    structures = _polar_structures()
    corrected = make_calc(corrections=[D3Correction()]).evaluate_batch(
        structures, props
    )
    bare = make_calc().evaluate_batch(structures, props)
    reference = make_calc(corrections=[D3Correction()])
    for result, model, atoms in zip(corrected, bare, structures, strict=True):
        expected = _single_reference(reference, atoms, props)
        for key in props:
            # The added D3 terms round differently at forces near 1,000.
            scale = max(1.0, float(np.max(np.abs(expected[key]))))
            np.testing.assert_allclose(
                result[key], expected[key], rtol=0.0, atol=1e-12 * scale, err_msg=key
            )
        assert result["free_energy"] == result["energy"]
        # D3 changes the energy and leaves the dipole to the model.
        assert abs(result["energy"] - model["energy"]) > 1e-6
        np.testing.assert_array_equal(result["dipole"], model["dipole"])

    # Drivers that admit a group once call evaluate_joined directly.
    evaluator = JoinedBatchEvaluator(make_calc(corrections=[D3Correction()]))
    direct = evaluator.evaluate_joined(structures, props, "polar")
    for result, expected in zip(direct, corrected, strict=True):
        for key in props:
            scale = max(1.0, float(np.max(np.abs(expected[key]))))
            np.testing.assert_allclose(
                result[key], expected[key], rtol=0.0, atol=1e-12 * scale, err_msg=key
            )


def test_corrected_batch_drops_unrequested_uncorrected_fields():
    from types import SimpleNamespace

    from symmetrix import load_backend
    from symmetrix.batch import _add_corrections
    from symmetrix.corrections import CorrectionPipeline, D3Correction

    atoms = _polar_structures()[0]
    pipeline = CorrectionPipeline(
        (D3Correction(),), native=load_backend(), dtype="float64"
    )
    calculator = SimpleNamespace(_correction_pipeline=pipeline)
    d3 = pipeline.calculate(atoms, ("energy", "forces"))

    def joined():
        return {
            "energy": 1.0,
            "free_energy": 1.0,
            "energies": np.zeros(3),
            "forces": np.zeros((3, 3)),
            "dipole": np.ones(3),
        }

    (result,) = _add_corrections(calculator, [atoms], [joined()], ("energy",))
    assert set(result) == {"energy", "free_energy", "dipole"}
    assert result["energy"] == result["free_energy"]
    assert result["energy"] == pytest.approx(1.0 + d3["energy"], abs=1e-12)
    (result,) = _add_corrections(calculator, [atoms], [joined()], ("forces",))
    assert set(result) == {"forces", "dipole"}
    np.testing.assert_allclose(result["forces"], d3["forces"], atol=1e-12)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_mace_polar_staged_batch_matches_single_structure(
    polar_batch_model_path, dtype
):
    data = json.loads(polar_batch_model_path.read_text())
    if "native_tree_stage" not in data and not any(
        "native_tree_stage" in p for p in data.get("products", [])
    ):
        pytest.skip("polar model JSON lacks native_tree_stage for staged execution")

    props = ("energy", "forces", "stress", "dipole")

    def make_calc():
        return Symmetrix(
            str(polar_batch_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline="staged",
            polar_electrostatics="direct_reciprocal",
        )

    structures = _polar_structures()
    structures[0].info["electric_field"] = [0.02, -0.01, 0.03]
    batch_calc = make_calc()
    batch_results = batch_calc.evaluate_batch(structures, props)
    ref_calc = make_calc()
    for result, atoms in zip(batch_results, structures, strict=True):
        expected = _single_reference(ref_calc, atoms, props)
        for key in ("energy", "forces", "stress", "dipole"):
            _assert_polar_field(result[key], expected[key], dtype, key)

    # Reuse a seven-node workspace for six nodes. The retained product and
    # reverse seed must both use the new logical extent.
    smaller = [structures[0], structures[0].copy()]
    reused = batch_calc.evaluate_batch(smaller, props)
    fresh = make_calc().evaluate_batch(smaller, props)
    for result, expected in zip(reused, fresh, strict=True):
        for key in props:
            np.testing.assert_allclose(
                result[key],
                expected[key],
                rtol=0.0,
                atol=5e-5 if dtype == "float32" else 1e-11,
                err_msg=key,
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_polar_batch_groups_direct_and_isolated_structures(
    polar_batch_model_path, dtype, pipeline
):
    def make_calc(solver):
        return Symmetrix(
            str(polar_batch_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline=pipeline,
            polar_electrostatics=solver,
        )

    def check(actual, expected, key):
        if dtype == "float32":
            _assert_polar_field(actual, expected, dtype, key)
            return
        # Grouping changes reduction order, so FP64 rounding follows the
        # largest value of the field.
        atol = 1e-12 * max(1.0, float(np.max(np.abs(expected))))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol, err_msg=key)

    a, b = _polar_structures()
    a.info["electric_field"] = [0.02, -0.01, 0.03]
    b.info.update(total_charge=1.0, total_spin=1.0)
    # Different cells give the structures different reciprocal grids.
    c = b.copy()
    c.set_cell(np.asarray(b.cell) * [[1.3], [1.1], [0.9]] + 0.2)
    periodic = [a, b, c, a.copy()]
    for atoms in periodic:
        atoms.pbc = True
    # FP32 evaluates the isolated SiH2 molecule only to about 3e-4 of its
    # forces, whether or not it is batched, so FP64 covers that structure.
    isolated = [(c if dtype == "float32" else a).copy(), b.copy()]
    for atoms in isolated:
        atoms.pbc = False
    properties = ("energy", "forces", "stress", "dipole")

    for solver, structures, groups in (
        ("direct_reciprocal", periodic, [4]),
        ("auto", periodic + isolated, [4, 2]),
        ("auto", [periodic[0], *isolated, periodic[1]], [1, 2, 1]),
    ):
        calc, separate, single = (make_calc(solver) for _ in range(3))
        assert separate.polar_shared_batches is False
        calc.polar_shared_batches = True
        rows = calc.evaluate_batch(structures, properties)
        assert calc.evaluator.polar_batch_groups == groups
        separate_rows = separate.evaluate_batch(structures, properties)
        assert separate.evaluator.polar_batch_groups == [1] * len(structures)
        for row, alone, atoms in zip(rows, separate_rows, structures, strict=True):
            expected = _single_reference(single, atoms, properties)
            for key in properties:
                check(row[key], alone[key], key)
                check(row[key], expected[key], key)

    calc = make_calc("direct_reciprocal")
    calc.polar_shared_batches = True
    pairs = sum(map(len, periodic)) ** 2
    calc.evaluator._set_polar_batch_pair_limit(pairs)
    calc.evaluate_batch(periodic * 3, ("energy",))
    split = calc.evaluator.polar_batch_groups
    assert sum(split) == 12 and len(split) > 1


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_polar_pme_batch_independent_grids(polar_batch_model_path, dtype, pipeline):
    from symmetrix import load_backend

    if load_backend()._kokkos_default_execution_space() not in ("Cuda", "OpenMP"):
        pytest.skip("POLAR PME requires CUDA or OpenMP")
    if not load_backend()._particle_mesh_capability()["available"]:
        pytest.skip("requires a particle-mesh FFT provider")

    def make_calc():
        return Symmetrix(
            str(polar_batch_model_path),
            dtype=dtype,
            streamed_edges="direct",
            execution_pipeline=pipeline,
            polar_electrostatics="pme",
            polar_pme_mesh=(24, 26, 28),
            polar_pme_order=6,
            neighbor_skin=0.5,
            joined_neighbor_skin=0.5,
        )

    a, b = _polar_structures()
    a.positions *= 2.0
    b.positions *= 1.6
    cell = [[12, 0, 0], [0.5, 12.5, 0], [0.2, 0.4, 13]]
    a.set_cell(cell)
    b.set_cell(cell)
    a.info["electric_field"] = [0.02, -0.01, 0.03]
    b.info.update(total_charge=1.0, total_spin=1.0)
    c = a.copy()
    c.set_cell(np.asarray(cell) * 1.05)
    frames = [a.copy(), b.copy(), a.copy(), b.copy(), a.copy(), c]
    for frame in frames:
        frame.info[SOURCE_KEY] = Source()
    properties = ("energy", "forces", "stress", "dipole")
    calc = make_calc()
    batch = JoinedBatchEvaluator(calc)
    reference = make_calc()
    control = JoinedBatchEvaluator(make_calc())
    control.calculator.evaluator._set_polar_pme_batch_limit(1)

    def check(atoms, groups):
        rows = batch.evaluate(atoms, properties)
        assert calc.evaluator.polar_pme_batch_groups == groups
        sequential_rows = control.evaluate(atoms, properties)
        assert control.calculator.evaluator.polar_pme_batch_groups == [1] * len(atoms)
        for row, sequential, frame in zip(rows, sequential_rows, atoms, strict=True):
            expected = _single_reference(reference, frame, properties)
            for key in properties:
                _assert_polar_field(row[key], sequential[key], dtype, key)
                _assert_polar_field(row[key], expected[key], dtype, key)

    check(frames, [4, 2])
    # Only one structure changes. The other independent grids must retain
    # their own fields, charges and reverse contributions.
    frames[1].positions[0, 0] += 0.07
    check(frames, [4, 2])
    assert batch.joined_graph_prepare_count == 1
    # Repacking changes the active group count, atom counts and graph offsets.
    check(frames[:5], [4, 1])
    # The public joined API requires at least two structures.
    tail = _single_reference(calc, frames[0], properties)
    expected = _single_reference(reference, frames[0], properties)
    for key in properties:
        _assert_polar_field(tail[key], expected[key], dtype, key)
    check([frames[1], frames[2], frames[3]], [3])
    check([frames[5], frames[0]], [2])
    frames[5].set_cell(np.asarray(cell) * 0.99, scale_atoms=True)
    check([frames[5], frames[0]], [2])
    rows = batch.evaluate([frames[5], frames[0]], ("energy",))
    assert calc.evaluator.polar_pme_batch_groups == [2]
    for row, frame in zip(rows, [frames[5], frames[0]], strict=True):
        expected = _single_reference(reference, frame, ("energy",))
        _assert_polar_field(row["energy"], expected["energy"], dtype, "energy")


def _check_polar_batch_wrap_in_field(polar_batch_model_path, pipeline, dtype):
    """Only the backbone follows the retained neighbor images across a wrap."""

    def calculator():
        return Symmetrix(
            str(polar_batch_model_path),
            dtype=dtype,
            execution_pipeline=pipeline,
            polar_electrostatics="direct_reciprocal",
            electric_field=[0.05, -0.03, 0.08],
        )

    atoms = Atoms(
        "HSi", positions=[[0.2, 0.3, 1.0], [1.6, 0.8, 1.5]], cell=[5, 5, 8], pbc=True
    )
    frames = [atoms.copy(), atoms]
    for frame in frames:
        frame.info[SOURCE_KEY] = Source()
    atoms.positions[0] += 2 * atoms.cell[0]
    properties = ("energy", "forces", "stress", "dipole")
    batch = JoinedBatchEvaluator(calculator())
    batch.evaluate(frames, properties)
    atoms.positions[0] += [0.03, -0.02, 0.01]
    atoms.wrap()
    actual = batch.evaluate(frames, properties)[1]
    fresh = calculator()
    fresh.calculate(atoms, properties)
    for key in properties:
        _assert_polar_field(actual[key], fresh.results[key], dtype, key)


def test_polar_batch_wrap_in_field(polar_batch_model_path):
    _check_polar_batch_wrap_in_field(polar_batch_model_path, "whole-module", "float64")


def test_staged_polar_batch_wrap_in_field(polar_batch_model_path):
    _check_polar_batch_wrap_in_field(polar_batch_model_path, "staged", "float32")
