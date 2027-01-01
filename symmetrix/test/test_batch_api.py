"""Contract and lifecycle tests for the unified multi-structure batch API.

Covers both public entry points in ``symmetrix.batch``:

* ``Symmetrix.evaluate_batch`` (one-shot joined evaluation)
* ``JoinedBatchEvaluator`` (persistent per-trajectory amortization, optional
  ``native_atoms`` routing, and ``Source``/``SOURCE_KEY`` lifecycle)

Both entry points serve whole-module direct and native staged execution
for ``MACE`` and ``MACE_Nonlinear`` with the same admission checks.
"""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path

import numpy as np
import pytest
from ase.atoms import Atoms
from ase.calculators.calculator import all_changes

from symmetrix import (
    JOINED_BATCH_SOURCE_KEY,
    JoinedBatchEvaluator,
    JoinedBatchSource,
    Symmetrix,
    relax_batch,
    singlepoint_batch,
)
from symmetrix.batch import SOURCE_KEY, Source

_WHOLE_MODULE_SURFACES = (
    "_prepare_factorized_batch",
    "_prepare_factorized_segment_geometry",
    "_update_factorized_segment_cells",
    "_reduce_atom_forces",
    "_reduce_segmented_stress",
    "node_energies",
)


class _BatchEvaluator:
    """Fake evaluator exposing every surface the batch admission probes."""

    atomic_numbers = (29,)
    streamed_edges_mode = "direct"
    has_field_coupling = False

    def __init__(self):
        self.node_energies = np.zeros(4)

    def _prepare_factorized_graph(self, *args):
        return 1

    def _prepare_factorized_batch(self, *args):
        return 1

    def _prepare_factorized_segment_geometry(self, *args):
        return None

    def _update_factorized_segment_cells(self, *args):
        return None

    def _prepare_prepared_factorized_positions(self, *args):
        return None

    def _reduce_atom_forces(self, *args):
        return np.zeros((4, 3))

    def _reduce_segmented_stress(self, *args):
        return np.zeros((2, 3, 3))


def _bare_calculator(evaluator, **attrs):
    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = evaluator
    for key, value in attrs.items():
        setattr(calculator, key, value)
    return calculator


def _two_cu_atoms():
    return [
        Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[3.6] * 3, pbc=True),
        Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[3.7] * 3, pbc=True),
    ]


def _water_structures(count=3, *, seed=0):
    rng = np.random.default_rng(seed)

    def make(atom_count, cell):
        atoms = Atoms("O" + "H" * (atom_count - 1))
        atoms.positions = rng.normal(0.3, 0.15, (atom_count, 3))
        atoms.set_cell([cell] * 3)
        atoms.pbc = True
        return atoms

    sizes = (3, 3, 5, 4)
    cells = (6.0, 6.5, 7.0, 6.8)
    return [make(sizes[i % len(sizes)], cells[i % len(cells)]) for i in range(count)]


def _with_sources(structures):
    for atoms in structures:
        atoms.info[SOURCE_KEY] = Source()
    return structures


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def foundation_model_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("unified-batch-api")
    return _write_model(directory, "two_layer", _pipeline_capture_model())


@pytest.fixture(scope="module")
def batch_calculator(generated_standard_mace_zbl_model):
    return Symmetrix(
        generated_standard_mace_zbl_model,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="speed",
        neighbor_skin=0.5,
    )


def _reference_results(calculator, atoms, properties):
    copy = atoms.copy()
    copy.info.pop(SOURCE_KEY, None)
    calculator.calculate(copy, list(properties), all_changes)
    return {
        key: np.array(value, copy=True) for key, value in calculator.results.items()
    }


# --- public exports and compatibility contract ------------------------------


def test_top_level_exports_and_atombatch_source_key():
    assert JOINED_BATCH_SOURCE_KEY == SOURCE_KEY == "atombatch_source"
    assert JoinedBatchSource is Source
    source = Source()
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    atoms.info[SOURCE_KEY] = source
    assert atoms.copy().info[SOURCE_KEY] is source


# --- ordering / length / result contract ------------------------------------


def test_evaluate_batch_returns_index_aligned_results(batch_calculator):
    structures = _water_structures()
    properties = ("energy", "forces", "stress")

    results = batch_calculator.evaluate_batch(structures, properties)

    assert isinstance(results, list)
    assert len(results) == len(structures)
    references = [
        _reference_results(batch_calculator, atoms, properties) for atoms in structures
    ]
    for result, reference, atoms in zip(results, references, structures):
        assert set(result) == {
            "energy",
            "free_energy",
            "energies",
            "forces",
            "stress",
        }
        assert result["energy"] == pytest.approx(float(reference["energy"]), abs=1e-4)
        assert result["free_energy"] == result["energy"]
        np.testing.assert_allclose(result["energies"], reference["energies"], atol=1e-4)
        np.testing.assert_allclose(result["forces"], reference["forces"], atol=1e-5)
        np.testing.assert_allclose(result["stress"], reference["stress"], atol=1e-6)
        assert result["energies"].shape == (len(atoms),)
        assert result["forces"].shape == (len(atoms), 3)


def test_evaluate_batch_omits_stress_unless_requested(batch_calculator):
    structures = _water_structures()[:2]
    results = batch_calculator.evaluate_batch(structures, ("energy", "forces"))
    assert len(results) == 2
    for result in results:
        assert set(result) == {"energy", "free_energy", "energies", "forces"}
        assert "stress" not in result


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_empty_sequence_returns_empty_list(foundation_model_path, pipeline):
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    assert calculator.evaluate_batch([], ("energy",)) == []
    assert JoinedBatchEvaluator(calculator).evaluate([], ("energy",)) == []


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_single_structure_refuses_on_both_entries(foundation_model_path, pipeline):
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    atoms = _water_structures(1)[0]
    with pytest.raises(ValueError, match="at least two structures"):
        calculator.evaluate_batch([atoms], ("energy", "forces"))
    with pytest.raises(ValueError, match="at least two structures"):
        JoinedBatchEvaluator(calculator).evaluate([atoms], ("energy", "forces"))


# --- input validation -------------------------------------------------------


def test_evaluate_batch_refuses_unknown_property(batch_calculator):
    atoms = _water_structures()[0]
    with pytest.raises(ValueError, match="'magmoms'") as refused:
        batch_calculator.evaluate_batch([atoms, atoms], ("energy", "magmoms"))
    assert "energy" in str(refused.value)
    assert "forces" in str(refused.value)
    assert "stress" in str(refused.value)
    with pytest.raises(ValueError, match="MACE_Polar"):
        batch_calculator.evaluate_batch([atoms, atoms], ("energy", "dipole"))


def test_evaluate_batch_refuses_non_atoms_element(batch_calculator):
    with pytest.raises(ValueError, match="structure 1 is not an ase.Atoms"):
        batch_calculator.evaluate_batch(
            [_water_structures()[0], "not atoms"], ("energy",)
        )


def test_evaluate_batch_refuses_empty_properties(batch_calculator):
    atoms = _water_structures()[0]
    with pytest.raises(ValueError, match="at least one property"):
        batch_calculator.evaluate_batch([atoms, atoms], ())


def test_evaluate_batch_validates_properties_before_empty_sequence(batch_calculator):
    with pytest.raises(ValueError, match="'dipole'"):
        batch_calculator.evaluate_batch([], ("dipole",))


# --- strict admission refusals ----------------------------------------------


@pytest.mark.parametrize(
    "mechanism", [None, "mh1-bundle", "foundation-in-evaluator", "polar-mh1-bundle"]
)
def test_evaluate_batch_refuses_unmatched_staged_mechanism(mechanism):
    calculator = _bare_calculator(
        _BatchEvaluator(),
        execution_pipeline="staged",
        staged_mechanism=mechanism,
    )
    with pytest.raises(ValueError, match="staged"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))
    with pytest.raises(ValueError, match="staged"):
        JoinedBatchEvaluator(calculator).evaluate(_two_cu_atoms(), ("energy",))


@pytest.mark.parametrize(
    "family,active,walk,match",
    [
        ("MACE_Polar", True, "native", "MACE_Polar"),
        ("MACE_Nonlinear", False, "native", "admitted native"),
        ("MACE_Nonlinear", True, "python", "native"),
        ("MACE_Nonlinear", True, "native", "_mh1_pipeline_forward_cursor"),
    ],
)
def test_staged_mh1_requires_native_bundle(family, active, walk, match):
    calculator = _bare_calculator(
        _BatchEvaluator(),
        _native_model_type=family,
        execution_pipeline="staged",
        staged_mechanism="mh1-bundle",
        _mh1_pipeline_active=active,
        mh1_pipeline_walk=walk,
    )
    with pytest.raises(ValueError, match=match):
        calculator.evaluate_batch(_two_cu_atoms())
    with pytest.raises(ValueError, match=match):
        JoinedBatchEvaluator(calculator).evaluate(_two_cu_atoms())


def test_staged_mh1_refuses_forced_device_graph(monkeypatch):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calculator = _bare_calculator(
        _BatchEvaluator(),
        _native_model_type="MACE_Nonlinear",
        execution_pipeline="staged",
        staged_mechanism="mh1-bundle",
        _mh1_pipeline_active=True,
        mh1_pipeline_walk="native",
    )
    with pytest.raises(ValueError, match="host neighbor graph"):
        calculator.evaluate_batch(_two_cu_atoms())


def test_evaluate_batch_refuses_non_direct_execution_mode():
    evaluator = _BatchEvaluator()
    evaluator.streamed_edges_mode = "streamed"
    calculator = _bare_calculator(evaluator)
    with pytest.raises(ValueError, match="prepared direct execution mode"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


@pytest.mark.parametrize("arm", ["whole-module", "staged"])
def test_evaluate_batch_refuses_invalid_alchemical_config(arm):
    calculator = _bare_calculator(
        _BatchEvaluator(),
        _alchemical=object(),
        execution_pipeline=arm,
        staged_mechanism="foundation-cursor",
    )
    with pytest.raises(ValueError, match="alchemical"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))
    joined = JoinedBatchEvaluator(calculator, native_atoms=1)
    with pytest.raises(ValueError, match="alchemical"):
        joined.evaluate(_two_cu_atoms())
    with pytest.raises(ValueError, match="alchemical"):
        joined.evaluate_joined(_two_cu_atoms(), ("energy",), arm)


def test_evaluate_batch_refuses_field_missing_surface():
    evaluator = _BatchEvaluator()
    evaluator.has_field_coupling = True
    calculator = _bare_calculator(evaluator)
    with pytest.raises(ValueError, match="MACEField"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


def test_evaluate_batch_refuses_polar_without_deltas():
    calculator = _bare_calculator(_BatchEvaluator(), _family_frontend_adapter=object())
    with pytest.raises(ValueError, match="MACE_Polar"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


def test_evaluate_batch_refuses_polar_wrong_staged_mechanism():
    evaluator = _BatchEvaluator()
    evaluator.polar_delta_ready = True
    calculator = _bare_calculator(
        evaluator,
        _native_model_type="MACE_Polar",
        _family_frontend_adapter=object(),
        execution_pipeline="staged",
        staged_mechanism="foundation-cursor",
    )
    with pytest.raises(ValueError, match="MACE_Polar"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


def test_evaluate_batch_refuses_les_missing_surface():
    calculator = _bare_calculator(_BatchEvaluator(), _is_mace_les=True)
    with pytest.raises(ValueError, match="MACELES"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


def test_evaluate_batch_refuses_les_wrong_staged_mechanism():
    calculator = _bare_calculator(
        _BatchEvaluator(),
        _native_model_type="MACELES",
        _is_mace_les=True,
        execution_pipeline="staged",
        staged_mechanism="foundation-cursor",
    )
    with pytest.raises(ValueError, match="foundation-in-evaluator"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


@pytest.mark.parametrize("prop", ("polarizability", "becs"))
def test_evaluate_batch_refuses_second_order_field_responses(prop):
    calculator = _bare_calculator(_BatchEvaluator())
    with pytest.raises(ValueError, match=prop):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy", prop))


@pytest.mark.parametrize(
    "prop,match",
    [
        ("polarization", "MACEField"),
        ("dipole", "MACE_Polar"),
        ("latent_charges", "MACELES"),
    ],
)
def test_evaluate_batch_refuses_mismatched_family_property(prop, match):
    calculator = _bare_calculator(_BatchEvaluator())
    with pytest.raises(ValueError, match=match):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy", prop))


def test_native_simulation_refuses_corrections():
    from symmetrix.simulation import SimulationBatch

    calculator = _bare_calculator(
        _BatchEvaluator(),
        _native_model_type="MACE",
        _correction_configurations=(object(),),
    )
    reason = SimulationBatch._calculator_rejection_reason(calculator, route="staged")
    assert "D3" in reason


def test_evaluate_batch_refuses_fixed_workspace_tiled_plan():
    evaluator = _BatchEvaluator()
    evaluator.execution_plan_report = {"selected_id": "mh0-single-layer-tiled-v1"}
    calculator = _bare_calculator(evaluator)
    with pytest.raises(ValueError, match="fixed-workspace tiled plan"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


def test_evaluate_batch_refuses_use_tiled_execution():
    calculator = _bare_calculator(_BatchEvaluator(), use_tiled_execution=True)
    with pytest.raises(ValueError, match="fixed-workspace tiled plan"):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy",))


@pytest.mark.parametrize("missing", _WHOLE_MODULE_SURFACES)
def test_evaluate_batch_refuses_missing_whole_module_surface(missing):
    evaluator = _BatchEvaluator()
    if missing == "node_energies":
        del evaluator.node_energies
    else:
        setattr(evaluator, missing, None)
    calculator = _bare_calculator(evaluator)
    with pytest.raises(ValueError, match=missing):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy", "forces", "stress"))


@pytest.mark.parametrize(
    "missing",
    (
        "_prepare_factorized_graph",
        "_prepare_factorized_batch",
        "_prepare_factorized_segment_geometry",
        "_update_factorized_segment_cells",
        "_prepare_prepared_factorized_positions",
        "node_energies",
    ),
)
def test_evaluate_batch_refuses_missing_staged_surface(missing):
    evaluator = _BatchEvaluator()
    if missing == "node_energies":
        del evaluator.node_energies
    else:
        setattr(evaluator, missing, None)
    calculator = _bare_calculator(
        evaluator,
        execution_pipeline="staged",
        staged_mechanism="foundation-cursor",
    )
    with pytest.raises(ValueError, match=missing):
        calculator.evaluate_batch(_two_cu_atoms(), ("energy", "forces"))


@pytest.mark.parametrize("key", ("total_charge", "total_spin", "electric_field"))
def test_evaluate_batch_refuses_per_structure_graph_input(key):
    structures = _two_cu_atoms()
    structures[1].info[key] = 1.0
    calculator = _bare_calculator(_BatchEvaluator())
    with pytest.raises(ValueError, match=key):
        calculator.evaluate_batch(structures, ("energy",))


def test_evaluate_batch_refuses_stress_without_3d_cell():
    structures = _two_cu_atoms()
    structures[1].set_cell([3.6, 3.6, 0.0])
    structures[1].pbc = [True, True, False]
    calculator = _bare_calculator(_BatchEvaluator())
    with pytest.raises(ValueError, match="three-dimensional cell"):
        calculator.evaluate_batch(structures, ("energy", "forces", "stress"))


def test_evaluate_batch_refuses_unsupported_atomic_number():
    structures = _two_cu_atoms()
    structures[1] = Atoms("O", positions=[[0.0, 0.0, 0.0]], cell=[3.6] * 3, pbc=True)
    calculator = _bare_calculator(_BatchEvaluator())
    with pytest.raises(ValueError, match="does not support atomic numbers"):
        calculator.evaluate_batch(structures, ("energy",))


def test_evaluate_batch_refuses_non_invertible_cell_structure(batch_calculator):
    good = _water_structures()[0]
    bad = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, True, False],
    )
    with pytest.raises(ValueError, match="structure 1") as refused:
        batch_calculator.evaluate_batch([good, bad], ("energy", "forces"))
    assert "native-geometry eligible" in str(refused.value)


# --- immutability and state hygiene -----------------------------------------


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_evaluate_batch_does_not_mutate_inputs(foundation_model_path, pipeline):
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    structures = _water_structures()
    snapshots = [
        (
            atoms.positions.copy(),
            atoms.numbers.copy(),
            atoms.cell.array.copy(),
            dict(atoms.info),
        )
        for atoms in structures
    ]

    calculator.evaluate_batch(structures, ("energy", "forces", "stress"))

    for atoms, (positions, numbers, cell, info) in zip(structures, snapshots):
        np.testing.assert_array_equal(atoms.positions, positions)
        np.testing.assert_array_equal(atoms.numbers, numbers)
        np.testing.assert_array_equal(atoms.cell.array, cell)
        assert dict(atoms.info) == info
        assert SOURCE_KEY not in atoms.info


def _assert_batch_forces(actual, expected, *, atol):
    from symmetrix import _backend_build_info

    # The compressed water fixture reaches 2,000 eV/A. HIP neighbor ordering
    # can change a few FP32 bits between the joined and single reductions.
    rtol = (
        16 * np.finfo(np.float32).eps
        if _backend_build_info()["backend"] == "hip"
        else 1e-7
    )
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_evaluate_batch_leaves_no_state_that_changes_later_single_calculate(
    foundation_model_path, pipeline
):
    def make_calculator():
        return Symmetrix(
            str(foundation_model_path),
            dtype="float32",
            streamed_edges="direct",
            neighbor_skin=0.5,
            execution_pipeline=pipeline,
        )

    atoms = _water_structures()[2]
    properties = ("energy", "forces")

    batched_calculator = make_calculator()
    batched_calculator.evaluate_batch(_water_structures(), properties)
    after = _reference_results(batched_calculator, atoms, properties)

    fresh_calculator = make_calculator()
    fresh = _reference_results(fresh_calculator, atoms, properties)

    assert after["energy"] == pytest.approx(fresh["energy"], abs=1e-5)
    _assert_batch_forces(after["forces"], fresh["forces"], atol=1e-5)
    np.testing.assert_allclose(after["energies"], fresh["energies"], atol=1e-5)


# --- JoinedBatchEvaluator lifecycle, amortization, and native_atoms ---------


def test_staged_joined_admits_wider_joined_neighbor_skin(foundation_model_path):
    calculator = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.5,
        joined_neighbor_skin=2.0,
    )
    assert calculator.joined_neighbor_skin == 2.0
    assert calculator.neighbor_skin == 0.5


def test_staged_joined_reuses_topology_within_skin(foundation_model_path, monkeypatch):
    from symmetrix import calculator as calculator_module

    def unexpected_segment(*args, **kwargs):
        pytest.fail("staged topology lookup assembled a whole-module segment")

    monkeypatch.setattr(
        calculator_module, "_PendingExplicitSegment", unexpected_segment
    )
    structures = _with_sources(_water_structures(3, seed=7))
    properties = ("energy", "forces")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batcher = JoinedBatchEvaluator(calculator)
    first = batcher.evaluate(structures, properties)
    builds_after_first = calculator.neighbor_cache_build_count
    prepares_after_first = batcher.joined_graph_prepare_count
    host_mat_after_first = calculator.neighbor_cache_host_geometry_materialization_count
    for atoms in structures:
        atoms.positions[0] += 0.05
    second = batcher.evaluate(structures, properties)
    assert calculator.neighbor_cache_build_count == builds_after_first
    assert batcher.joined_graph_prepare_count == prepares_after_first
    assert (
        calculator.neighbor_cache_host_geometry_materialization_count
        == host_mat_after_first
    )
    reference_calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    for result, atoms in zip(second, structures):
        expected = _reference_results(reference_calc, atoms, properties)
        assert result["energy"] == pytest.approx(float(expected["energy"]), abs=1e-4)
        np.testing.assert_allclose(result["forces"], expected["forces"], atol=1e-4)
    assert first[0]["energy"] != second[0]["energy"]


@pytest.mark.parametrize("tracked_trajectory", [False, True])
def test_staged_joined_refreshes_species_at_unchanged_geometry(
    foundation_model_path, tracked_trajectory
):
    structures = _water_structures(2, seed=7)
    if tracked_trajectory:
        _with_sources(structures)
    properties = ("energy", "forces", "stress")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batcher = JoinedBatchEvaluator(calculator)
    before = batcher.evaluate(structures, properties)
    prepares = batcher.joined_graph_prepare_count
    structures[0].numbers[0] = 1
    actual = batcher.evaluate(structures, properties)
    expected = calculator.evaluate_batch(structures, properties)

    assert batcher.joined_graph_prepare_count == prepares + 1
    assert not np.allclose(actual[0]["forces"], before[0]["forces"])
    for result, reference in zip(actual, expected, strict=True):
        for key in reference:
            np.testing.assert_allclose(result[key], reference[key], atol=1e-5)


def test_staged_joined_rebuilds_topology_after_skin_violation(foundation_model_path):
    structures = _with_sources(_water_structures(3, seed=11))
    properties = ("energy", "forces")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batcher = JoinedBatchEvaluator(calculator)
    batcher.evaluate(structures, properties)
    builds_after_first = calculator.neighbor_cache_build_count
    prepares_after_first = batcher.joined_graph_prepare_count
    structures[1].positions[0] += 0.8
    second = batcher.evaluate(structures, properties)
    assert calculator.neighbor_cache_build_count > builds_after_first
    assert batcher.joined_graph_prepare_count > prepares_after_first
    reference_calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    for result, atoms in zip(second, structures):
        expected = _reference_results(reference_calc, atoms, properties)
        assert result["energy"] == pytest.approx(float(expected["energy"]), abs=1e-4)
        _assert_batch_forces(result["forces"], expected["forces"], atol=1e-4)


def test_staged_joined_tracks_cell_strain_without_rebuilding_graph(
    foundation_model_path,
):
    structures = _with_sources(_water_structures(3, seed=13))
    properties = ("energy", "forces", "stress")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batcher = JoinedBatchEvaluator(calculator)
    batcher.evaluate(structures, properties)
    prepares_after_first = batcher.joined_graph_prepare_count
    for atoms in structures:
        atoms.set_cell(np.asarray(atoms.cell) * 1.01, scale_atoms=True)
    strained = batcher.evaluate(structures, properties)
    assert batcher.joined_graph_prepare_count == prepares_after_first
    reference_calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    for result, atoms in zip(strained, structures):
        expected = _reference_results(reference_calc, atoms, properties)
        assert result["energy"] == pytest.approx(float(expected["energy"]), abs=1e-4)
        _assert_batch_forces(result["forces"], expected["forces"], atol=1e-4)
        np.testing.assert_allclose(result["stress"], expected["stress"], atol=1e-5)


def test_interleaved_single_evaluation_rebuilds_staged_joined_graph(
    foundation_model_path,
):
    structures = _with_sources(_water_structures(3, seed=17))
    properties = ("energy", "forces")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batcher = JoinedBatchEvaluator(calculator)
    batcher.evaluate(structures, properties)
    prepares_after_first = batcher.joined_graph_prepare_count
    single = structures[0].copy()
    single.info.pop(SOURCE_KEY, None)
    calculator.calculate(single, properties=list(properties))
    second = batcher.evaluate(structures, properties)
    assert batcher.joined_graph_prepare_count > prepares_after_first
    reference_calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    for result, atoms in zip(second, structures):
        expected = _reference_results(reference_calc, atoms, properties)
        assert result["energy"] == pytest.approx(float(expected["energy"]), abs=1e-4)
        np.testing.assert_allclose(result["forces"], expected["forces"], atol=1e-4)


@pytest.mark.parametrize("backend", ["host", "kokkos"])
def test_single_crystal_restores_tables_after_batch(
    foundation_model_path, backend, monkeypatch
):
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
    calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    calc.set_radial_table_cache_limits(256 * 1024**2, 64, 128 * 1024**2, 4)
    properties = ("energy", "forces", "stress")
    crystal = Atoms("HO", positions=[[0, 0, 0], [1.1, 0, 0]], cell=[6] * 3, pbc=True)
    other = crystal.copy()
    other.numbers[:] = 8
    frames = _with_sources([other, other.repeat((2, 1, 1))])
    batch = JoinedBatchEvaluator(calc)

    def single():
        calc.calculate(crystal, list(properties))
        return {key: np.array(calc.results[key]) for key in (*properties, "energies")}

    original = single()
    evaluator = calc.evaluator
    first_generation = evaluator.factorized_graph_generation
    joined = batch.evaluate(frames, properties)
    assert calc.neighbor_graph_backend == backend
    assert evaluator.active_atomic_numbers == [8]
    batch_generation = evaluator.factorized_graph_generation
    assert batch_generation != first_generation
    before = calc.radial_table_cache_report()["set"]

    # The ASE geometry is unchanged, but the batch replaced the native graph.
    restored = single()
    assert evaluator.factorized_graph_generation != batch_generation
    assert evaluator.active_atomic_numbers == [1, 8]
    after = calc.radial_table_cache_report()["set"]
    assert after["hits"] > before["hits"]
    assert after["misses"] == before["misses"]
    for key, expected in original.items():
        np.testing.assert_allclose(restored[key], expected, atol=1e-5, rtol=0)

    again = batch.evaluate(frames, properties)
    assert batch.joined_graph_prepare_count == 2
    for result, expected in zip(again, joined, strict=True):
        for key in original:
            np.testing.assert_allclose(result[key], expected[key], atol=1e-5, rtol=0)


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_joined_batches_release_source_state_on_gc(foundation_model_path, pipeline):
    structures = _with_sources(_water_structures(3, seed=19))
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    batcher = JoinedBatchEvaluator(calculator)
    batcher.evaluate(structures, ("energy", "forces"))
    if calculator.neighbor_graph_backend == "kokkos":
        assert batcher._joined_graph.device_topology is not None
    else:
        assert calculator._trajectory_neighbor_caches
    sources = [atoms.info[SOURCE_KEY] for atoms in structures]
    references = [weakref.ref(source) for source in sources]
    for atoms in structures:
        atoms.info.pop(SOURCE_KEY, None)
    del sources, structures
    gc.collect()
    assert all(reference() is None for reference in references)
    assert not calculator._trajectory_neighbor_caches


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_joined_batch_native_atoms_routes_large_structures(
    foundation_model_path, pipeline
):
    # Two 3-atom structures are joined; one 5-atom structure routes via native_atoms.
    structures = _water_structures(3, seed=23)
    properties = ("energy", "forces", "stress")
    calculator = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    batcher = JoinedBatchEvaluator(calculator, native_atoms=5)
    results = batcher.evaluate(structures, properties)
    reference_calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    for result, atoms in zip(results, structures):
        assert isinstance(result["energy"], float)
        assert isinstance(result["free_energy"], float)
        assert result["free_energy"] == result["energy"]
        expected = _reference_results(reference_calc, atoms, properties)
        assert result["energy"] == pytest.approx(float(expected["energy"]), abs=1e-4)
        np.testing.assert_allclose(result["forces"], expected["forces"], atol=1e-4)
        np.testing.assert_allclose(result["stress"], expected["stress"], atol=1e-5)


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
@pytest.mark.parametrize(
    "properties, expected_keys",
    [
        (("energy",), {"energy", "free_energy"}),
        (("forces",), {"forces"}),
        (("energy", "forces"), {"energy", "free_energy", "forces"}),
        (("energy", "forces", "stress"), {"energy", "free_energy", "forces", "stress"}),
    ],
)
def test_corrected_batch_keys_match_across_native_atoms_cutoff(
    foundation_model_path, pipeline, properties, expected_keys
):
    from symmetrix.corrections import D3Correction

    structures = _water_structures(3, seed=23)
    calculator = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline=pipeline,
        corrections=[D3Correction()],
    )
    batcher = JoinedBatchEvaluator(calculator, native_atoms=5)
    results = batcher.evaluate(structures, properties)
    for result, atoms in zip(results, structures, strict=True):
        assert result.keys() == expected_keys
        if "energy" in properties:
            assert result["free_energy"] == result["energy"]
        expected = _reference_results(calculator, atoms, properties)
        for key in properties:
            np.testing.assert_allclose(result[key], expected[key], atol=1e-4)


@pytest.mark.parametrize("persistent", [False, True])
def test_d3_batch_entry_points_share_one_native_evaluation(
    foundation_model_path, persistent
):
    from symmetrix.corrections import D3Correction

    calculator = Symmetrix(
        str(foundation_model_path),
        dtype="float64",
        corrections=[D3Correction(cutoff=5.0, coordination_cutoff=4.0)],
    )
    evaluator = calculator._correction_pipeline._runtimes[0].evaluator
    evaluate = (
        JoinedBatchEvaluator(calculator).evaluate
        if persistent
        else calculator.evaluate_batch
    )
    structures = _with_sources(_water_structures(4, seed=23))
    properties = ("energy", "forces", "stress")
    for frames in (structures, structures[1:3], structures[::-1]):
        count = evaluator._coordination_path_diagnostics()["team_launch_count"]
        results = evaluate(frames, properties)
        assert (
            evaluator._coordination_path_diagnostics()["team_launch_count"] == count + 1
        )
        for result, atoms in zip(results, frames, strict=True):
            expected = _reference_results(calculator, atoms, properties)
            for key in properties:
                np.testing.assert_allclose(result[key], expected[key], atol=1e-8)


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_singlepoint_batch_returns_ordered_detached_snapshots(
    foundation_model_path, pipeline
):
    calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline=pipeline
    )
    frames = _water_structures(3, seed=51)
    frames[0].calc = calc
    properties = ("energy", "forces", "stress")
    results = singlepoint_batch(calc, iter(frames), properties=properties, batch_size=2)
    assert frames[0].calc is calc and frames[1].calc is None
    assert singlepoint_batch(calc, []) == []
    assert len(singlepoint_batch(calc, frames[0])) == 1
    for i, (frame, result) in enumerate(zip(frames, results, strict=True)):
        assert result.info["input_index"] == i
        assert SOURCE_KEY not in result.info and SOURCE_KEY not in frame.info
        assert result.calc is not calc
        np.testing.assert_array_equal(frame.positions, result.positions)
        expected = _reference_results(calc, frame, properties)
        for key in properties:
            np.testing.assert_allclose(
                result.calc.results[key], expected[key], atol=1e-4
            )


@pytest.mark.parametrize("optimizer", ["fire", "lbfgs"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_relax_batch_matches_independent_ase(
    foundation_model_path, optimizer, variable_cell
):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE, LBFGS

    from symmetrix import _backend_build_info

    # The independent ASE comparison needs FP64 throughout the trajectory.
    # HIP serves FP64 MH0 through the whole module.
    pipeline = "whole-module" if _backend_build_info()["backend"] == "hip" else "staged"
    calc = Symmetrix(
        str(foundation_model_path), dtype="float64", execution_pipeline=pipeline
    )
    frames = _water_structures(3, seed=52)
    initial = [a.copy() for a in frames]
    results = relax_batch(
        calc,
        frames,
        optimizer=optimizer,
        variable_cell=variable_cell,
        fmax=1e-8,
        steps=2,
        batch_size=2,
    )
    for i, (frame, start, result) in enumerate(
        zip(frames, initial, results, strict=True)
    ):
        assert frame == start and frame.calc is None
        assert result.info["input_index"] == i and SOURCE_KEY not in result.info
        reference = start.copy()
        reference.calc = calc
        target = FrechetCellFilter(reference) if variable_cell else reference
        opt = {"fire": FIRE, "lbfgs": LBFGS}[optimizer](target, logfile=None)
        converged = opt.run(fmax=1e-8, steps=2)
        assert result.info["converged"] == converged
        assert result.info["steps"] == opt.nsteps
        np.testing.assert_allclose(result.positions, reference.positions, atol=1e-8)
        np.testing.assert_allclose(result.cell.array, reference.cell.array, atol=1e-8)
        np.testing.assert_allclose(
            result.get_forces(), reference.get_forces(), atol=1e-8
        )
        assert result.get_potential_energy() == pytest.approx(
            reference.get_potential_energy()
        )
        if variable_cell:
            np.testing.assert_allclose(
                result.get_stress(), reference.get_stress(), atol=1e-8
            )


def test_batch_cell_gradient_matches_ase_for_shear_and_rotation():
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.filters import FrechetCellFilter
    from symmetrix.ase_batch import _cell_filter

    rng = np.random.default_rng(17)
    atoms = _water_structures(1)[0]
    atoms.set_cell([[4, 0.3, 0.4], [0, 5, 0.2], [0, 0, 6]])
    reference = FrechetCellFilter(atoms.copy())
    fast = _cell_filter(atoms)
    for _ in range(3):
        coordinates = reference.get_positions()
        coordinates += rng.normal(0, 0.04, coordinates.shape)
        results = dict(
            forces=rng.normal(size=(len(atoms), 3)), stress=rng.normal(size=6)
        )
        for target in (reference, fast):
            target.set_positions(coordinates)
            target.atoms.calc = SinglePointCalculator(target.atoms, **results)
        np.testing.assert_allclose(
            fast.get_positions(), reference.get_positions(), atol=1e-12
        )
        np.testing.assert_allclose(
            fast.get_forces(), reference.get_forces(), atol=1e-12
        )
        np.testing.assert_allclose(
            fast.get_forces(), reference.get_forces(), atol=1e-12
        )


def test_relax_batch_handles_zero_steps_and_singleton_tail(monkeypatch):
    from symmetrix import ase_batch

    calls = []

    def evaluate(frames):
        calls.append(len(frames))
        return [
            dict(energy=float((a.positions**2).sum() / 2), forces=-a.positions)
            for a in frames
        ]

    class Batch:
        def __init__(self, calculator):
            pass

        def evaluate(self, frames, properties):
            return evaluate(frames)

    class Scalar:
        def calculate(self, atoms, properties, system_changes):
            self.results = evaluate([atoms])[0]

    monkeypatch.setattr(ase_batch, "JoinedBatchEvaluator", Batch)
    frames = [Atoms("H", positions=[[x, 0, 0]]) for x in (0.5, 0.0)]
    results = relax_batch(Scalar(), frames, steps=2)
    assert calls == [2, 1, 1]
    assert [a.info["steps"] for a in results] == [2, 0]
    assert [a.info["converged"] for a in results] == [False, True]
    assert results[0].positions[0, 0] < 0.5
    zero = relax_batch(Scalar(), frames[0], steps=0)
    assert zero[0].info["steps"] == 0 and not zero[0].info["converged"]
    assert zero[0].get_potential_energy() == pytest.approx(0.125)
    with pytest.raises(ValueError, match="fully periodic"):
        relax_batch(Scalar(), frames, variable_cell=True)
    with pytest.raises(ValueError, match="batch_size"):
        singlepoint_batch(Scalar(), frames, batch_size=0)


def test_ase_neighbor_list_warns_on_evaluator_construction(
    foundation_model_path, monkeypatch
):
    from symmetrix import batch as module

    monkeypatch.setattr(module, "uses_ase_neighbor_list", lambda: True)
    calculator = Symmetrix(str(foundation_model_path), dtype="float32")
    with pytest.warns(UserWarning, match="matscipy"):
        JoinedBatchEvaluator(calculator)


def test_held_cell_spends_strain_allowance_once(foundation_model_path, monkeypatch):
    """A held strain permits small moves but does not reset the list origin."""
    from symmetrix import neighbor_graph

    measured = []
    original = neighbor_graph.minimum_image_displacements

    def measure(*args, **kwargs):
        measured.append(kwargs.get("inverse_cell"))
        return original(*args, **kwargs)

    monkeypatch.setattr(neighbor_graph, "minimum_image_displacements", measure)
    properties = ("energy", "forces")
    for pipeline, joined, backend in (
        ("whole-module", False, "host"),
        ("staged", False, "host"),
        ("staged", True, "host"),
        ("staged", True, "kokkos"),
    ):
        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", backend)
        calc = Symmetrix(
            str(foundation_model_path),
            dtype="float32",
            execution_pipeline=pipeline,
            neighbor_skin=1.0,
            joined_neighbor_skin=1.0,
        )
        r = calc.cutoff
        # The H-O image starts just outside the list. Holding the contracted
        # cell and restoring the build positions brings that pair to 1 Å.
        scale = (r + 0.24) / (r + 1.0)
        distance = r + 1.01
        length = (distance - 1.0) / (1.0 - scale)
        atoms = Atoms(
            "HOH",
            positions=[[1, 1, 1], [1 + length - distance, 1, 1], [1, 3, 1]],
            cell=[length, 20, 20],
            pbc=True,
        )
        initial = atoms.positions.copy()
        frames = _with_sources([atoms, atoms.copy()]) if joined else [atoms]
        batch = JoinedBatchEvaluator(calc) if joined else None

        def step():
            if batch is not None:
                return batch.evaluate(frames, properties)
            calc.calculate(atoms, properties)
            return [calc.results]

        step()
        assert calc.neighbor_graph_backend == backend
        builds = calc.neighbor_cache_build_count
        step()  # Populate the fixed-cell limits before either member strains.
        for frame in frames:
            frame.set_cell(frame.cell * scale, scale_atoms=True)
        origin = atoms.positions.copy()
        atoms.positions[:2, 0] += [-0.03, 0.03]
        measured.clear()
        step()
        if joined and backend == "kokkos":
            held_inverse = measured[0]
        measured.clear()
        reuses = calc.neighbor_cache_reuse_count
        rng = np.random.default_rng(42)
        for _ in range(6):
            atoms.positions += rng.uniform(-0.003, 0.003, atoms.positions.shape)
            step()
        assert not measured
        host_member_checks = calc.neighbor_cache_reuse_count - reuses

        # The remaining radial allowance is 0.12 Å, even after a wrap.
        atoms.positions[:] = origin
        atoms.positions[0] += atoms.cell[0]
        atoms.positions[:2, 0] += [-0.10, 0.10]
        step()
        assert measured
        if joined and backend == "kokkos":
            # Even a member outside the fast bound keeps the cell inverse.
            assert measured[0] is held_inverse
        assert calc.neighbor_cache_build_count == builds
        if joined:
            # Zero motion from the build positions is a large move from the
            # affine origin. The excluded pair is now inside the cutoff.
            frames[1].positions[:] = initial
        else:
            atoms.positions[:2, 0] += [-0.04, 0.04]
        actual = step()

        monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
        fresh = Symmetrix(
            str(foundation_model_path),
            dtype="float32",
            execution_pipeline=pipeline,
            neighbor_skin=0.0,
        )
        for frame, row in zip(frames, actual, strict=True):
            expected = _reference_results(fresh, frame, properties)
            _assert_batch_forces(row["forces"], expected["forces"], atol=1e-5)
        if joined and backend == "host":
            # The per-member shortcut bypasses the calculator's general check.
            assert host_member_checks == 0
        if joined or pipeline == "whole-module":
            assert calc.neighbor_cache_build_count > builds
        fresh.close()
        calc.close()


def test_staged_batch_aligns_wrapped_members_together(
    foundation_model_path, monkeypatch
):
    """A wrap keeps its member's shifts. Only a larger residual needs the full check."""
    from symmetrix import batch as batch_module

    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calc = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline="staged",
        joined_neighbor_skin=1.0,
    )
    frames = _with_sources(
        [
            Atoms("HO", positions=[[0, 0, 0], [1.1, 0, 0]], cell=[9, 10, 11], pbc=True),
            Atoms(cell=[8] * 3, pbc=True),
            Atoms(
                "HOH",
                positions=[[0, 0, 0], [1.2, 0, 0], [1.2, 1.1, 0]],
                cell=[[10, 0, 0], [2, 8, 0], [1, 0, 9]],
                pbc=True,
            ),
        ]
    )
    batch = JoinedBatchEvaluator(calc)
    properties = ("energy", "forces", "stress")
    batch.evaluate(frames, properties)
    assert calc.neighbor_graph_backend == "kokkos"
    checked = []
    check = batch_module.neighbor_topology_reuse

    def record(**kwargs):
        checked.append(len(kwargs["positions"]))
        return check(**kwargs)

    monkeypatch.setattr(batch_module, "neighbor_topology_reuse", record)
    frames[0].positions[1] += frames[0].cell[0]
    frames[2].positions[0] -= 2 * frames[2].cell[1]
    fresh = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.0,
    )
    for move in (0.0, 0.35):
        # The empty member must not inherit the next member's first displacement.
        frames[2].positions[0, 0] -= move
        results = batch.evaluate(frames, properties)
        assert batch.joined_graph_prepare_count == 1
        with monkeypatch.context() as patch:
            patch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
            for atoms, row in zip(frames, results, strict=True):
                if not len(atoms):
                    assert row["forces"].shape == (0, 3)
                    continue
                expected = _reference_results(fresh, atoms, properties)
                for key in properties:
                    np.testing.assert_allclose(
                        row[key], expected[key], atol=1e-5, rtol=1e-5
                    )
    assert checked == [3]
    fresh.close()
    calc.close()


def test_staged_batch_reuses_empty_members(foundation_model_path, monkeypatch):
    """Empty members own no rows, including at either end of a joined list."""
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calc = Symmetrix(
        str(foundation_model_path), dtype="float32", execution_pipeline="staged"
    )
    batch = JoinedBatchEvaluator(calc)
    empty = Atoms(cell=[8] * 3, pbc=True)
    pair = Atoms("HO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[8] * 3, pbc=True)
    frames = _with_sources([empty, pair, empty.copy(), pair.copy(), empty.copy()])
    properties = ("energy", "forces")
    expected = batch.evaluate(frames, properties)
    assert calc.neighbor_graph_backend == "kokkos"
    pair.positions[0] += pair.cell[0]
    actual = batch.evaluate(frames, properties)
    assert batch.joined_graph_prepare_count == 1
    for atoms, row, ref in zip(frames, actual, expected, strict=True):
        assert row["forces"].shape == (len(atoms), 3)
        if not len(atoms):
            assert row["energy"] == 0.0
        assert row["energy"] == pytest.approx(ref["energy"], abs=1e-5)
        _assert_batch_forces(row["forces"], ref["forces"], atol=1e-5)
    calc.close()


def test_staged_batch_checks_changed_cells_and_open_axes(
    foundation_model_path, monkeypatch
):
    """A member cannot borrow the previous cell or an image on an open axis."""
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calc = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline="staged",
        joined_neighbor_skin=1.0,
    )
    batch = JoinedBatchEvaluator(calc)
    distance = calc.cutoff + 1.01
    bulk = Atoms(
        "HO", positions=[[0, 0, 0], [12 - distance, 0, 0]], cell=[12] * 3, pbc=True
    )
    slab = Atoms(
        "HO",
        positions=[[0, 0, 0], [1.1, 0, 0]],
        cell=[9, 9, 0],
        pbc=[True, True, False],
    )
    frames = _with_sources([bulk, slab])
    properties = ("energy", "forces")
    batch.evaluate(frames, properties)
    assert calc.neighbor_graph_backend == "kokkos"
    fresh = Symmetrix(
        str(foundation_model_path),
        dtype="float32",
        execution_pipeline="staged",
        neighbor_skin=0.0,
    )

    def check_forces():
        rows = batch.evaluate(frames, properties)
        with monkeypatch.context() as patch:
            patch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
            for frame, row in zip(frames, rows, strict=True):
                expected = _reference_results(fresh, frame, properties)
                _assert_batch_forces(row["forces"], expected["forces"], atol=1e-5)

    # With unchanged Cartesian positions the excluded image enters at 1 Å.
    bulk.set_cell([13 - distance, 12, 12], scale_atoms=False)
    check_forces()
    # A completed cell has a unit z vector, but z is not periodic.
    slab.positions[0, 2] += 2.0
    check_forces()
    fresh.close()
    calc.close()
