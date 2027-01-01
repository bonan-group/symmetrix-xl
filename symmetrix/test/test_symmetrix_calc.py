# This file was written and publicly released by Dr. Noam Bernstein as part of his
# work for the U. S. Government, and is not subject to copyright.

import builtins
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import symmetrix as native_symmetrix
import symmetrix.calculator as calculator_module
import symmetrix.neighbor_graph as neighbor_graph_module
from ase import units
from ase.atoms import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator
from ase.md.npt import NPT
from symmetrix.corrections import CorrectionPipeline, D2Correction, D3Correction

try:
    from symmetrix import FieldAwareCalculator, FieldContributionCalculator, Symmetrix
except ModuleNotFoundError as exc:
    if "No module named 'symmetrix.symmetrix'" in str(exc):
        raise RuntimeError(
            "Can't import symmetrix.symmetrix, probably need to run pytest in venv "
            "and install version to be tested with "
            "'(cd /path/to/repo && python3 -m pip install -e .)'"
        ) from exc
    else:
        raise

try:
    import mace
    from mace.calculators import MACECalculator
    from mace.calculators.foundations_models import download_mace_mp_checkpoint
except ImportError:
    mace = None


try:
    from mace.modules.extensions import MACEField as _MACEField
except (ImportError, AttributeError):
    mace_field_available = False
else:
    mace_field_available = _MACEField is not None

from model_downloads import test_model_cache_dir


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_tiled_execution": 1}, "use_tiled_execution must be a bool"),
        (
            {"use_tiled_execution": True, "execution_profile": "speed"},
            "use_tiled_execution=True requires execution_profile='capacity'",
        ),
    ],
)
def test_fixed_workspace_opt_in_validation(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        Symmetrix(tmp_path / "unused.json", **kwargs)


def test_staged_metal_requests(tmp_path, monkeypatch):
    """`metal=True` with staged is refused by name before any platform check.

    No Metal staged route exists in this release, so the request used to be
    accepted on macOS with the Metal request silently ignored. Both platform
    states raise the same refusal, and the model path does not exist: the
    refusal precedes every model and device check.
    """
    for platform in ("linux", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        with pytest.raises(ValueError, match="staged") as refused:
            Symmetrix(
                tmp_path / "unused.json",
                metal=True,
                execution_pipeline="staged",
            )
        assert "Metal" in str(refused.value)


def test_staged_metal_request_through_the_environment(tmp_path, monkeypatch):
    """The environment-selected staged route refuses `metal=True` the same way."""
    monkeypatch.setenv("SYMMETRIX_EXECUTION_PIPELINE", "staged")
    with pytest.raises(ValueError, match="staged") as refused:
        Symmetrix(tmp_path / "unused.json", metal=True)
    assert "Metal" in str(refused.value)


def test_python_graph_cardinality_guard_rejects_unrepresentable_topology():
    validate_graph_cardinality = neighbor_graph_module.validate_graph_cardinality

    validate_graph_cardinality(1_000_188, 109_020_492)
    with pytest.raises(ValueError, match="atom count.*32-bit CSR limit"):
        validate_graph_cardinality(2**31 - 1, 0)
    with pytest.raises(ValueError, match="directed-edge count.*32-bit topology"):
        validate_graph_cardinality(1, 2**31)
    with pytest.raises(ValueError, match="must be non-negative"):
        validate_graph_cardinality(-1, 0)


def test_atombatch_neighbor_compatibility_surface_uses_shared_helpers():
    assert calculator_module.neighbor_list is neighbor_graph_module.neighbor_list
    assert (
        calculator_module._receiver_major_neighbor_arrays
        is neighbor_graph_module.receiver_major_neighbor_arrays
    )
    positions = np.array([[0.1, 0.0, 0.0], [1.2, 0.0, 0.0]])
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    actual = Symmetrix._minimum_image_displacements(
        positions,
        reference,
        np.diag([4.0, 4.0, 4.0]),
        np.array([True, True, True]),
    )

    np.testing.assert_allclose(actual, [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])


def test_mace_inputs_runs_native_model_cardinality_guard(monkeypatch):
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    guarded = []

    class Evaluator:
        atomic_numbers = [1]

        def _validate_graph_cardinality(self, receivers, feature_nodes, edges):
            guarded.append((receivers, feature_nodes, edges))

    calculator = Symmetrix.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = Evaluator()
    calculator.neighbor_skin = 0.0
    calculator.cutoff = 2.0
    monkeypatch.setattr(
        "symmetrix.neighbor_graph.neighbor_list",
        lambda *_args: (
            np.array([0, 1], dtype=np.int64),
            np.array([1, 0], dtype=np.int64),
            np.array([1.0, 1.0]),
            np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        ),
    )

    calculator._mace_inputs(atoms)

    assert guarded == [(2, 2, 2)]


def test_compute_mace_uses_prepared_execution_capability_and_preserves_fallback():
    inputs = (
        2,
        [0, 0],
        np.array([1, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        [0, 0],
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([1.0, 1.0]),
        np.array([0, 1], dtype=np.int32),
    )

    class FailingPreparedEvaluator:
        streamed_edges_mode = "direct"

        def _prepare_factorized_graph(self, *topology):
            raise RuntimeError("preparation failed")

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("graph preparation must complete first")

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = FailingPreparedEvaluator()
    invalid_geometry = list(inputs)
    invalid_geometry[6] = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="invalid distance"):
        calculator._compute_mace(tuple(invalid_geometry))
    invalid_geometry[6] = inputs[6]
    invalid_geometry[5] = np.array(inputs[5], copy=True)
    invalid_geometry[5][0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid distance"):
        calculator._compute_mace(tuple(invalid_geometry))
    with pytest.raises(RuntimeError, match="preparation failed"):
        calculator._compute_mace(inputs)


def _prepared_inputs():
    return (
        2,
        [0, 0],
        np.array([1, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        [0, 0],
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([1.0, 1.0]),
        np.array([0, 1], dtype=np.int32),
    )


def test_compute_mace_rejects_a_direct_evaluator_without_the_prepared_surface():
    """A direct request must fail, not silently run the reduced edge path."""

    class UnpreparedEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.reduced = []

        def compute_node_energies_forces(self, *args):
            self.reduced.append(args)

    calculator = object.__new__(Symmetrix)
    calculator.evaluator = UnpreparedEvaluator()

    with pytest.raises(
        RuntimeError,
        match=(
            r"family 'MACE' declares the 'prepared' evaluator capability, but "
            r"the evaluator does not provide '_prepare_factorized_graph'"
        ),
    ):
        calculator._compute_mace(_prepared_inputs())

    assert calculator.evaluator.reduced == []


def test_compute_mace_reports_the_missing_prepared_method_by_name():
    class HalfPreparedEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.reduced = []

        def _prepare_factorized_graph(self, *topology):
            return 3

        def compute_node_energies_forces(self, *args):
            self.reduced.append(args)

    calculator = object.__new__(Symmetrix)
    calculator.evaluator = HalfPreparedEvaluator()

    with pytest.raises(
        RuntimeError, match="does not provide '_compute_prepared_factorized'"
    ):
        calculator._compute_mace(_prepared_inputs())

    assert calculator.evaluator.reduced == []


def test_compute_mace_reuses_joined_direct_batch_topology():
    class BatchEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.factorized_graph_generation = 0
            self.prepare_calls = []
            self.compute_calls = []

        def _prepare_factorized_graph(self, *topology):
            self.factorized_graph_generation += 1
            self.prepare_calls.append(topology)
            return self.factorized_graph_generation

        def _compute_prepared_factorized(self, generation, xyz, distances):
            self.compute_calls.append((generation, xyz.copy(), distances.copy()))

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = BatchEvaluator()
    calculator.cutoff = 3.0
    inputs = list(_prepared_inputs())

    calculator._compute_mace(tuple(inputs))
    inputs[5] = inputs[5] + 0.01
    inputs[6] = inputs[6] + 0.01
    calculator._compute_mace(tuple(inputs))

    assert len(calculator.evaluator.prepare_calls) == 1
    assert [call[0] for call in calculator.evaluator.compute_calls] == [1, 1]


def test_compute_mace_keeps_missing_joined_edge_in_prepared_superset():
    class BatchEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.factorized_graph_generation = 0
            self.prepare_calls = []
            self.compute_calls = []

        def _prepare_factorized_graph(self, *topology):
            self.factorized_graph_generation += 1
            self.prepare_calls.append(topology)
            return self.factorized_graph_generation

        def _compute_prepared_factorized(self, generation, xyz, distances):
            self.compute_calls.append((generation, xyz.copy(), distances.copy()))

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = BatchEvaluator()
    calculator.cutoff = 3.0

    calculator._compute_mace(_prepared_inputs())
    subset = (
        2,
        [0, 0],
        np.array([1, 0], dtype=np.int32),
        np.array([1], dtype=np.int32),
        [0],
        np.array([[1.01, 0.0, 0.0]]),
        np.array([1.01]),
        np.array([0], dtype=np.int32),
    )
    calculator._compute_mace(subset)
    calculator._compute_mace(_prepared_inputs())

    assert len(calculator.evaluator.prepare_calls) == 1
    assert [call[0] for call in calculator.evaluator.compute_calls] == [1, 1, 1]
    np.testing.assert_allclose(
        calculator.evaluator.compute_calls[1][2], [1.01, calculator.cutoff]
    )
    np.testing.assert_allclose(
        calculator.evaluator.compute_calls[1][1].reshape((-1, 3))[1],
        [-calculator.cutoff, 0.0, 0.0],
    )


def test_compute_mace_ignores_new_inactive_skin_edge():
    class BatchEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.factorized_graph_generation = 0
            self.prepare_calls = 0
            self.compute_calls = []

        def _prepare_factorized_graph(self, *_topology):
            self.factorized_graph_generation += 1
            self.prepare_calls += 1
            return self.factorized_graph_generation

        def _compute_prepared_factorized(self, generation, xyz, distances):
            self.compute_calls.append((generation, xyz.copy(), distances.copy()))

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = BatchEvaluator()
    calculator.cutoff = 3.0

    calculator._compute_mace(_prepared_inputs())
    with_skin_candidate = (
        2,
        [0, 0],
        np.array([2, 1], dtype=np.int32),
        np.array([1, 0, 0], dtype=np.int32),
        [0, 0, 0],
        np.array([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([1.0, 3.0, 1.0]),
        np.array([0, 0, 1], dtype=np.int32),
    )
    calculator._compute_mace(with_skin_candidate)
    with_skin_candidate = list(with_skin_candidate)
    with_skin_candidate[5] = with_skin_candidate[5] + np.array(
        [[0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.01, 0.0, 0.0]]
    )
    with_skin_candidate[6] = np.linalg.norm(with_skin_candidate[5], axis=1)
    calculator._compute_mace(tuple(with_skin_candidate))

    assert calculator.evaluator.prepare_calls == 1
    assert len(calculator.evaluator.compute_calls[1][2]) == 2
    assert len(calculator.evaluator.compute_calls[2][2]) == 2
    np.testing.assert_allclose(calculator.evaluator.compute_calls[2][2], [1.01, 1.01])


def test_compute_mace_rebuilds_joined_direct_batch_after_topology_change():
    class BatchEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.factorized_graph_generation = 0
            self.prepare_calls = 0

        def _prepare_factorized_graph(self, *topology):
            self.factorized_graph_generation += 1
            self.prepare_calls += 1
            return self.factorized_graph_generation

        def _compute_prepared_factorized(self, *_args):
            return None

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = BatchEvaluator()
    calculator.cutoff = 3.0
    inputs = list(_prepared_inputs())

    calculator._compute_mace(tuple(inputs))
    inputs[2] = np.array([2, 1], dtype=np.int32)
    inputs[3] = np.array([1, 0, 1], dtype=np.int32)
    inputs[4] = [0, 0, 0]
    inputs[5] = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    inputs[6] = np.array([1.0, 1.0, 1.0])
    calculator._compute_mace(tuple(inputs))

    assert calculator.evaluator.prepare_calls == 2


def test_explicit_segment_group_rebuilds_only_when_ignored_edge_activates(
    monkeypatch,
):
    class Evaluator:
        factorized_graph_generation = 0

        def __init__(self):
            self.prepare_calls = 0
            self.geometry_calls = 0
            self.position_calls = 0

        def prepare_graph(self, *_args):
            self.prepare_calls += 1
            self.factorized_graph_generation += 1
            return self.factorized_graph_generation

        def prepare_geometry(self, *_args):
            self.geometry_calls += 1

        def compute_positions(self, *_args):
            self.position_calls += 1

    evaluator = Evaluator()

    def require_surface(_family, _evaluator, surface):
        return {
            "prepared_geometry": (evaluator.prepare_geometry,),
            "prepared_positions": (evaluator.compute_positions,),
        }[surface]

    monkeypatch.setattr(
        calculator_module.family_registry, "require_surface", require_surface
    )
    calculator = object.__new__(Symmetrix)
    calculator.evaluator = evaluator
    calculator.cutoff = 3.0
    calculator._explicit_segment_group_cache = None
    calculator._last_kernel_launch_properties = ("energy", "forces")
    segment = calculator_module._PendingExplicitSegment
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    common = {
        "positions": positions,
        "cell": np.diag([4.0, 4.0, 4.0]),
        "node_types": np.array([0, 0], dtype=np.int32),
    }

    def segments(generation, extra=False, source_x=1.0):
        segment_positions = np.array([[0.0, 0.0, 0.0], [source_x, 0.0, 0.0]])
        first_receivers = [0, 0] if extra else [0]
        first_sources = [1, 1] if extra else [1]
        first_shifts = [[0, 0, 0], [-1, 0, 0]] if extra else [[0, 0, 0]]
        return [
            segment(
                **{**common, "positions": segment_positions},
                receivers=np.array(first_receivers, dtype=np.int32),
                sources=np.array(first_sources, dtype=np.int32),
                shifts=np.array(first_shifts, dtype=np.int32),
                cache_generation=generation,
            ),
            segment(
                **{**common, "positions": segment_positions},
                receivers=np.array([0], dtype=np.int32),
                sources=np.array([1], dtype=np.int32),
                shifts=np.array([[0, 0, 0]], dtype=np.int32),
                cache_generation=1,
            ),
        ]

    node_types = np.zeros(4, dtype=np.int32)
    family = object()
    calculator._compute_explicit_segment_group(
        segments(1), node_types, np.array([1.0, 1.0]), family, evaluator.prepare_graph
    )
    calculator._compute_explicit_segment_group(
        segments(1), node_types, np.array([1.0, 1.0]), family, evaluator.prepare_graph
    )
    calculator._compute_explicit_segment_group(
        segments(2, extra=True),
        node_types,
        np.array([3.0, 3.0, 3.0]),
        family,
        evaluator.prepare_graph,
    )
    calculator._compute_explicit_segment_group(
        segments(2, extra=True, source_x=1.1),
        node_types,
        np.array([3.0, 3.0, 3.0]),
        family,
        evaluator.prepare_graph,
    )

    assert evaluator.prepare_calls == 2
    assert evaluator.geometry_calls == 2
    assert evaluator.position_calls == 4


def test_explicit_segment_group_rebinds_cell_geometry_for_stress(monkeypatch):
    class Evaluator:
        factorized_graph_generation = 0

        def __init__(self):
            self.prepare_calls = 0
            self.geometry_calls = []
            self.geometry_update_calls = []
            self.segment_geometry_calls = []
            self.segment_cell_calls = []
            self.position_calls = 0
            self.batch_calls = []

        def prepare_graph(self, *_args):
            self.prepare_calls += 1
            self.factorized_graph_generation += 1
            return self.factorized_graph_generation

        def prepare_geometry(self, generation, _positions, xyz, *_args):
            self.geometry_calls.append((generation, np.array(xyz, copy=True)))

        def _update_factorized_reference_geometry(self, generation, _positions, xyz):
            self.geometry_update_calls.append((generation, np.array(xyz, copy=True)))

        def _prepare_factorized_segment_geometry(
            self, generation, positions, shifts, cells
        ):
            self.segment_geometry_calls.append(
                (
                    generation,
                    np.array(positions, copy=True),
                    np.array(shifts, copy=True),
                    np.array(cells, copy=True),
                )
            )

        def _update_factorized_segment_cells(self, generation, cells):
            self.segment_cell_calls.append((generation, np.array(cells, copy=True)))

        def compute_positions(self, *_args):
            self.position_calls += 1

        def _prepare_factorized_batch(self, generation, edge_offsets):
            self.batch_calls.append((generation, np.array(edge_offsets, copy=True)))

        def _reduce_segmented_stress(self, *_args):
            raise AssertionError("the evaluator reduction is not called here")

    evaluator = Evaluator()

    def require_surface(_family, _evaluator, surface):
        return {
            "prepared_geometry": (evaluator.prepare_geometry,),
            "prepared_positions": (evaluator.compute_positions,),
        }[surface]

    monkeypatch.setattr(
        calculator_module.family_registry, "require_surface", require_surface
    )
    calculator = object.__new__(Symmetrix)
    calculator.evaluator = evaluator
    calculator.cutoff = 3.0
    calculator._explicit_segment_group_cache = None
    calculator._last_kernel_launch_properties = ("energy", "forces", "stress")
    segment_type = calculator_module._PendingExplicitSegment
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    def make_segments(first_cell_length):
        cells = (
            np.diag([first_cell_length, 4.0, 4.0]),
            np.diag([5.0, 5.0, 5.0]),
        )
        return [
            segment_type(
                positions=positions,
                cell=cell,
                node_types=np.array([0, 0], dtype=np.int32),
                receivers=np.array([0], dtype=np.int32),
                sources=np.array([1], dtype=np.int32),
                shifts=np.array([[-1, 0, 0]], dtype=np.int32),
                cache_generation=1,
                source_key=("source", index),
            )
            for index, cell in enumerate(cells)
        ]

    node_types = np.zeros(4, dtype=np.int32)
    family = object()
    first = calculator._compute_explicit_segment_group(
        make_segments(4.0),
        node_types,
        np.array([3.0, 4.0]),
        family,
        evaluator.prepare_graph,
    )
    second = calculator._compute_explicit_segment_group(
        make_segments(4.2),
        node_types,
        np.array([3.2, 4.0]),
        family,
        evaluator.prepare_graph,
    )

    assert first == second == 1
    assert evaluator.prepare_calls == 1
    assert evaluator.position_calls == 2
    assert evaluator.geometry_calls == []
    assert evaluator.geometry_update_calls == []
    assert len(evaluator.segment_geometry_calls) == 1
    assert len(evaluator.segment_cell_calls) == 1
    assert len(evaluator.batch_calls) == 1
    assert evaluator.batch_calls[0][0] == 1
    np.testing.assert_array_equal(
        evaluator.batch_calls[0][1], np.array([0, 1, 2], dtype=np.int64)
    )
    np.testing.assert_array_equal(
        evaluator.segment_geometry_calls[0][2],
        np.array([-1, 0, 0, -1, 0, 0], dtype=np.int32),
    )
    prepared_cells = evaluator.segment_geometry_calls[0][3].reshape(2, 3, 3)
    updated_cells = evaluator.segment_cell_calls[0][1].reshape(2, 3, 3)
    np.testing.assert_allclose(updated_cells[0, 0, 0] - prepared_cells[0, 0, 0], 0.2)


def test_joined_neighbor_caches_are_keyed_by_source_and_defer_geometry():
    class Source:
        pass

    atoms_a = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    atoms_b = atoms_a.copy()
    source_a = Source()
    source_b = Source()
    atoms_a.info["atombatch_source"] = source_a
    atoms_b.info["atombatch_source"] = source_b
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.4)
    calculator.joined_neighbor_skin = 1.0
    calculator.evaluator.streamed_edges_mode = "direct"
    calculator._joined_group_fast_geometry_ready = False

    calculator._cached_neighbor_geometry(
        atoms_a, native_geometry=True, allow_device_neighbor_graph=False
    )
    cache_a = calculator._neighbor_cache
    calculator._cached_neighbor_geometry(
        atoms_b, native_geometry=True, allow_device_neighbor_graph=False
    )
    cache_b = calculator._neighbor_cache
    atoms_a.positions[1, 0] += 0.05
    calculator._cached_neighbor_geometry(
        atoms_a, native_geometry=True, allow_device_neighbor_graph=False
    )

    assert cache_a is not cache_b
    assert calculator._neighbor_cache is cache_a
    assert calculator.neighbor_cache_build_count == 2
    assert calculator.neighbor_cache_reuse_count == 1
    assert len(calculator._trajectory_neighbor_caches) == 2

    calculator._joined_group_fast_geometry_ready = True
    _, _, distances, xyz = calculator._cached_neighbor_geometry(
        atoms_b, native_geometry=True, allow_device_neighbor_graph=False
    )
    np.testing.assert_array_equal(distances, calculator.cutoff)
    np.testing.assert_array_equal(xyz[:, 0], calculator.cutoff)
    np.testing.assert_array_equal(xyz[:, 1:], 0.0)
    assert calculator.neighbor_cache_host_geometry_materialization_count == 0
    assert calculator._pending_explicit_segments[-1].geometry_deferred


def test_deferred_segment_geometry_materializes_exact_cutoff_clamping():
    segment = calculator_module._PendingExplicitSegment(
        positions=np.array([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]]),
        cell=np.diag([8.0, 8.0, 8.0]),
        node_types=np.array([0, 0], dtype=np.int32),
        receivers=np.array([0, 1], dtype=np.int32),
        sources=np.array([1, 0], dtype=np.int32),
        shifts=np.zeros((2, 3), dtype=np.int32),
        cache_generation=1,
        geometry_deferred=True,
    )
    xyz = np.zeros((2, 3))
    distances = np.zeros(2)

    calculator_module._materialize_segment_geometry(
        [segment], xyz, distances, cutoff=3.0
    )

    np.testing.assert_allclose(distances, 3.0)
    np.testing.assert_allclose(xyz, [[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]])


def test_compute_mace_reports_an_unready_declared_tier():
    class UnreadyEvaluator:
        streamed_edges_mode = "direct"
        family_capabilities = {"portable": False, "generated": False}

        def _prepare_factorized_graph(self, *topology):
            return 3

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("an unready tier must not execute")

    calculator = object.__new__(Symmetrix)
    calculator.evaluator = UnreadyEvaluator()

    with pytest.raises(
        RuntimeError,
        match=r"reports no ready implementation tier \('portable', 'generated'",
    ):
        calculator._compute_mace(_prepared_inputs())


def test_compute_macefield_rejects_a_direct_evaluator_without_the_field_surface():
    class UnpreparedFieldEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.reduced = []

        def compute_node_energies_forces_field(self, *args):
            self.reduced.append(args)

    calculator = object.__new__(Symmetrix)
    calculator.evaluator = UnpreparedFieldEvaluator()

    with pytest.raises(
        RuntimeError,
        match=(
            r"family 'MACE' declares the 'prepared_field' evaluator capability, "
            r"but the evaluator does not provide '_prepare_factorized_graph'"
        ),
    ):
        calculator._compute_macefield(None, np.zeros(3), mace_inputs=_prepared_inputs())

    assert calculator.evaluator.reduced == []


def _bare_neighbor_cache_calculator(cutoff=2.5, skin=0.4):
    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.cutoff = cutoff
    calculator.neighbor_skin = skin
    calculator._neighbor_cache = None
    calculator.neighbor_cache_build_count = 0
    calculator.neighbor_cache_reuse_count = 0
    calculator.neighbor_cache_geometry_update_count = 0
    calculator.neighbor_cache_host_geometry_materialization_count = 0
    calculator.prepared_graph_prepare_count = 0
    calculator._execution_graph_identity = None
    calculator._execution_graph_native_generation = 0
    calculator._field_factorized_graph_cache = None
    calculator._execution_native_geometry_identity = None
    calculator._execution_native_cell_identity = None
    calculator._native_model_type = "MACE"
    calculator._all_interactions_native_geometry_identity = None
    calculator._all_interactions_graph_identity = None
    calculator._all_interactions_graph_generation = 0
    calculator.evaluator = type("Evaluator", (), {"atomic_numbers": [1]})()
    return calculator


def test_receiver_major_neighbor_arrays_preserve_provider_order():
    receivers = np.array([0, 0, 1, 1], dtype=np.int64)
    sources = np.array([3, 2, 1, 0], dtype=np.int64)
    shifts = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]])

    actual = neighbor_graph_module.receiver_major_neighbor_arrays(
        receivers, sources, shifts
    )

    np.testing.assert_array_equal(actual[0], receivers)
    np.testing.assert_array_equal(actual[1], sources)
    np.testing.assert_array_equal(actual[2], shifts)
    assert all(value.dtype == np.int32 for value in actual)
    assert all(value.flags.c_contiguous for value in actual)


def test_receiver_major_neighbor_arrays_stably_group_alternative_provider():
    receivers = np.array([1, 0, 1, 0])
    sources = np.array([10, 20, 11, 21])
    shifts = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]])

    actual = neighbor_graph_module.receiver_major_neighbor_arrays(
        receivers, sources, shifts
    )

    np.testing.assert_array_equal(actual[0], [0, 0, 1, 1])
    np.testing.assert_array_equal(actual[1], [20, 21, 10, 11])
    np.testing.assert_array_equal(actual[2][:, 0], [2, 4, 1, 3])


def test_receiver_major_neighbor_arrays_support_canonical_debug_order(monkeypatch):
    monkeypatch.setenv("SYMMETRIX_DEBUG_NEIGHBOR_EDGE_ORDER", "canonical")
    receivers = np.array([0, 0, 0])
    sources = np.array([2, 1, 1])
    shifts = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])

    actual = neighbor_graph_module.receiver_major_neighbor_arrays(
        receivers, sources, shifts
    )

    np.testing.assert_array_equal(actual[1], [1, 1, 2])
    np.testing.assert_array_equal(actual[2][:, 0], [-1, 1, 0])


def test_receiver_major_neighbor_arrays_reject_misaligned_or_unknown_policy(
    monkeypatch,
):
    with pytest.raises(ValueError, match="extents must match"):
        neighbor_graph_module.receiver_major_neighbor_arrays(
            [0, 1], [1], np.zeros((2, 3), dtype=int)
        )

    monkeypatch.setenv("SYMMETRIX_DEBUG_NEIGHBOR_EDGE_ORDER", "invalid")
    with pytest.raises(ValueError, match="SYMMETRIX_DEBUG_NEIGHBOR_EDGE_ORDER"):
        neighbor_graph_module.receiver_major_neighbor_arrays(
            [0], [1], np.zeros((1, 3), dtype=int)
        )


def test_neighbor_cache_reuses_ordered_candidates_until_skin_threshold():
    atoms = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.2, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator()

    initial = calculator._mace_inputs(atoms)
    atoms.positions[1, 1] += 0.05
    reused = calculator._mace_inputs(atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count == 1
    assert np.array_equal(initial[3], reused[3])
    assert np.array_equal(initial[7], reused[7])
    assert np.allclose(reused[6], np.linalg.norm(reused[5], axis=1))

    atoms.positions[1, 1] += 0.16
    calculator._mace_inputs(atoms)
    assert calculator.neighbor_cache_build_count == 2


def test_periodic_direct_neighbor_cache_stays_device_resident(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )

    class DeviceEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"

        def __init__(self):
            self.graph_calls = []
            self.position_calls = []

        def _prepare_periodic_factorized_graph(self, *args):
            self.graph_calls.append(args)
            return {"generation": 23, "num_edges": 14}

        def _prepare_factorized_graph(self, *_args):
            raise AssertionError("device topology must not be prepared from host edges")

        def _compute_prepared_factorized(self, *_args):
            raise AssertionError("device geometry must use the position entry point")

        def _compute_prepared_factorized_positions(self, generation, positions):
            self.position_calls.append((generation, positions.copy()))

        def _update_factorized_cell(self, *_args):
            raise AssertionError("an unchanged cell must not be uploaded again")

    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
    calculator.evaluator = DeviceEvaluator()
    calculator._sync_low_memory_policy_state = lambda: None
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    monkeypatch.setattr(
        neighbor_graph_module,
        "neighbor_list",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Matscipy must not build an eligible direct graph")
        ),
    )

    inputs = calculator._mace_inputs(atoms, native_geometry=True)
    assert calculator._neighbor_cache.device_graph_generation == 23
    assert calculator._neighbor_cache.num_edges == 14
    assert len(inputs[3]) == len(inputs[7]) == 0
    calculator._compute_mace(inputs, atoms=atoms)
    assert calculator.evaluator.position_calls[0][0] == 23

    atoms.positions[0, 1] += 0.05
    reused = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_mace(reused, atoms=atoms)
    assert len(calculator.evaluator.graph_calls) == 1
    assert len(calculator.evaluator.position_calls) == 2
    assert calculator.neighbor_cache_reuse_count == 1


class _DeviceGraphEvaluator:
    atomic_numbers = (1,)
    streamed_edges_mode = "direct"

    def __init__(self):
        self.graph_calls = 0

    def _prepare_periodic_factorized_graph(self, *_args):
        self.graph_calls += 1
        return {"generation": 31, "num_edges": 14}


def _count_reuse_checks(monkeypatch):
    calls = {"general": 0, "minimum_image": 0}
    general = calculator_module.neighbor_topology_reuse
    minimum_image = calculator_module.minimum_image_displacements

    def counted_general(**kwargs):
        calls["general"] += 1
        return general(**kwargs)

    def counted_minimum_image(*args):
        calls["minimum_image"] += 1
        return minimum_image(*args)

    monkeypatch.setattr(calculator_module, "neighbor_topology_reuse", counted_general)
    monkeypatch.setattr(
        calculator_module, "minimum_image_displacements", counted_minimum_image
    )
    return calls


def test_periodic_direct_reuse_takes_the_fixed_cell_certificate(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
    calculator.evaluator = _DeviceGraphEvaluator()
    calculator._sync_low_memory_policy_state = lambda: None
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calls = _count_reuse_checks(monkeypatch)

    calculator._mace_inputs(atoms, native_geometry=True)
    assert calculator._neighbor_cache.fixed_cell_reuse is not None
    built = atoms.positions.copy()

    # Unchanged, then moved inside the 0.5 / (2 sqrt 3) component bound: the
    # certificate decides and no host displacement is formed.
    calculator._mace_inputs(atoms, native_geometry=True)
    atoms.positions[0] += [0.05, -0.05, 0.05]
    reused = calculator._mace_inputs(atoms, native_geometry=True)
    assert calls == {"general": 0, "minimum_image": 0}
    assert calculator.neighbor_cache_reuse_count == 2
    assert len(reused[3]) == len(reused[7]) == 0
    assert reused[5] is None and reused[6] is None

    # Beyond the certificate but inside the skin, and a periodic wrap: the
    # general check decides, still without host displacements.
    atoms.positions[0] = built[0] + [0.2, 0.0, 0.0]
    calculator._mace_inputs(atoms, native_geometry=True)
    atoms.positions[1, 0] -= 4.0
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls == {"general": 2, "minimum_image": 0}
    assert calculator.neighbor_cache_reuse_count == 4

    # A cell change is the general check's, and so is the next call at the
    # changed cell; the topology is still the first one.
    atoms.set_cell([4.004, 4.0, 4.0], scale_atoms=True)
    calculator._mace_inputs(atoms, native_geometry=True)
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls["general"] == 4
    assert calculator.neighbor_cache_geometry_update_count == 2
    assert calculator.neighbor_cache_build_count == 1
    assert calculator.evaluator.graph_calls == 1

    # Back at the topology cell, one general check moves the cache back to
    # it; the limit then decides again.
    atoms.set_cell([4.0, 4.0, 4.0])
    atoms.positions = built
    calculator._mace_inputs(atoms, native_geometry=True)
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls == {"general": 5, "minimum_image": 0}
    assert calculator.neighbor_cache_geometry_update_count == 3
    assert calculator.neighbor_cache_build_count == 1


def test_host_built_periodic_graph_takes_the_fixed_cell_certificate(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
    calculator.evaluator = _DeviceGraphEvaluator()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    calls = _count_reuse_checks(monkeypatch)

    calculator._mace_inputs(atoms, native_geometry=True)
    atoms.positions[0] += [0.05, -0.05, 0.05]
    calculator._mace_inputs(atoms, native_geometry=True)

    assert calculator.neighbor_graph_backend == "host"
    assert calculator.evaluator.graph_calls == 0
    assert calls == {"general": 0, "minimum_image": 0}
    assert calculator.neighbor_cache_reuse_count == 1


def test_fixed_cell_certificate_leaves_other_routes_to_the_general_check(
    monkeypatch,
):
    calls = _count_reuse_checks(monkeypatch)
    # One test rather than a parametrization: the routine test selection keeps
    # only the first case of a parametrized test, and every route matters.
    for route in ("field", "stateful", "explicit_host_edges", "partial_pbc"):
        atoms = Atoms(
            "H2",
            scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
            cell=[4.0, 4.0, 4.0],
            pbc=[True, True, route != "partial_pbc"],
        )
        calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
        evaluator = _DeviceGraphEvaluator()
        if route == "field":
            evaluator.has_field_coupling = True
        if route == "stateful":
            evaluator.factorized_execution_profile = "stateful"
        calculator.evaluator = evaluator
        calculator._sync_low_memory_policy_state = lambda: None
        # A caller that supplies its own host edges does not allow a device
        # graph.
        allow_device = route != "explicit_host_edges"
        calls.update(general=0, minimum_image=0)
        with monkeypatch.context() as patch:
            if route == "field":
                patch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
            else:
                patch.delenv("SYMMETRIX_NEIGHBOR_BACKEND", raising=False)
            for _ in range(2):
                calculator._mace_inputs(
                    atoms,
                    native_geometry=True,
                    allow_device_neighbor_graph=allow_device,
                )

        assert calls["general"] == 1, route
        assert calculator.neighbor_cache_reuse_count == 1, route
        assert calculator.neighbor_cache_build_count == 1, route


def test_fixed_cell_certificate_follows_the_neighbor_skin(monkeypatch):
    atoms = Atoms(
        "H2",
        positions=[[1.0, 1.0, 1.0], [4.0, 1.0, 1.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=6.0, skin=0.5)
    calculator.evaluator = _DeviceGraphEvaluator()
    calculator._sync_low_memory_policy_state = lambda: None
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calls = _count_reuse_checks(monkeypatch)
    calculator._mace_inputs(atoms, native_geometry=True)

    # The limit was computed for skin 0.5.  At skin 0.1 a 0.1 A move needs
    # the general check, which rejects it, so the topology is rebuilt.
    calculator.neighbor_skin = 0.1
    atoms.positions[0, 0] += 0.1
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls["general"] == 1
    assert calculator.neighbor_cache_reuse_count == 0
    assert calculator.neighbor_cache_build_count == 2

    # A raised skin asks for a longer candidate list than the topology built
    # at skin 0.1 holds, so the topology is rebuilt before any reuse check.
    calculator.neighbor_skin = 0.5
    atoms.positions[0, 0] += 0.01
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls["general"] == 1
    assert calculator.neighbor_cache_build_count == 3
    assert calculator.evaluator.graph_calls == 3

    # At the skin it was built for, the new topology takes the certificate.
    atoms.positions[0, 0] += 0.01
    calculator._mace_inputs(atoms, native_geometry=True)
    assert calls == {"general": 1, "minimum_image": 0}
    assert calculator.neighbor_cache_reuse_count == 1


def test_unsupported_atomic_number_is_named_whatever_its_size():
    calculator = _bare_neighbor_cache_calculator()
    atoms = Atoms(numbers=[2147483647], positions=[[0.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="2147483647"):
        calculator._mace_inputs(atoms)
    assert calculator_module._unsupported_atomic_numbers([1, 1, 8, 1], [1]) == [8]
    assert calculator_module._unsupported_atomic_numbers([-3, 1], [1]) == [-3]


@pytest.mark.parametrize(
    ("backend_request", "eligible", "num_atoms", "execution_space", "expected"),
    (
        ("automatic", True, 511, "Cuda", False),
        ("automatic", True, 512, "Cuda", True),
        ("automatic", True, 512, "HIP", True),
        ("automatic", True, 20_480, "OpenMP", False),
        ("automatic", True, 20_480, "Serial", False),
        ("automatic", False, 10_000, "Cuda", False),
        ("host", True, 10_000, "Cuda", False),
        ("kokkos", True, 1, "OpenMP", True),
    ),
)
def test_device_neighbor_graph_automatic_size_policy(
    backend_request, eligible, num_atoms, execution_space, expected
):
    assert (
        calculator_module._use_device_neighbor_graph(
            backend_request, eligible, num_atoms, execution_space
        )
        is expected
    )


def test_single_layer_neighbor_cache_can_stay_device_resident(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )

    class DeviceEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"

        def __init__(self):
            self.graph_calls = []

        def _prepare_periodic_factorized_graph(self, *args):
            self.graph_calls.append(args)
            return {"generation": 29, "num_edges": 2}

    calculator = _bare_neighbor_cache_calculator(cutoff=2.1, skin=0.4)
    calculator.evaluator = DeviceEvaluator()
    calculator._model_single_layer_readout = True
    calculator._sync_low_memory_policy_state = lambda: None
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    monkeypatch.setattr(
        neighbor_graph_module,
        "neighbor_list",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("host connectivity must not build a forced device graph")
        ),
    )
    inputs = calculator._mace_inputs(atoms, native_geometry=True)

    assert len(calculator.evaluator.graph_calls) == 1
    assert calculator.neighbor_graph_backend == "kokkos"
    assert calculator._neighbor_cache.device_graph_generation == 29
    assert calculator._neighbor_cache.num_edges == 2
    assert len(inputs[3]) == len(inputs[7]) == 0


def test_device_neighbor_cache_falls_back_to_host_edges_when_requested(monkeypatch):
    atoms = Atoms(
        "H2",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )

    class DeviceEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"

        def _prepare_periodic_factorized_graph(self, *_args):
            return {"generation": 7, "num_edges": 2}

    calculator = _bare_neighbor_cache_calculator(cutoff=2.1, skin=0.4)
    calculator.evaluator = DeviceEvaluator()
    calculator._sync_low_memory_policy_state = lambda: None
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calculator._mace_inputs(atoms, native_geometry=True)
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "automatic")

    host_calls = []

    def host_neighbor_list(*_args, **_kwargs):
        host_calls.append(True)
        return (
            np.array([0, 1], dtype=np.int32),
            np.array([1, 0], dtype=np.int32),
            np.zeros((2, 3), dtype=np.int32),
        )

    monkeypatch.setattr(neighbor_graph_module, "neighbor_list", host_neighbor_list)
    inputs = calculator._mace_inputs(
        atoms,
        native_geometry=True,
        allow_device_neighbor_graph=False,
    )

    assert host_calls == [True]
    assert calculator._neighbor_cache.device_graph_generation == 0
    np.testing.assert_array_equal(inputs[3], [1, 0])


def test_required_device_neighbor_backend_rejects_zero_skin(monkeypatch):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])

    class Evaluator:
        atomic_numbers = (1,)

    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.0)
    calculator.evaluator = Evaluator()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")

    with pytest.raises(RuntimeError, match="requires a positive neighbor_skin"):
        calculator._mace_inputs(atoms)


def test_neighbor_cache_reuses_gentle_affine_cell_changes():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator()
    initial = calculator._mace_inputs(atoms)

    atoms.set_cell([7.9, 8.0, 8.0], scale_atoms=True)
    deformed = calculator._mace_inputs(atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count == 1
    assert calculator.neighbor_cache_geometry_update_count == 2
    np.testing.assert_array_equal(deformed[3], initial[3])
    np.testing.assert_array_equal(deformed[7], initial[7])


def test_neighbor_cache_rebuilds_for_excessive_cell_change_and_composition():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator()
    calculator._mace_inputs(atoms)

    atoms.set_cell([6.0, 8.0, 8.0], scale_atoms=True)
    calculator._mace_inputs(atoms)
    assert calculator.neighbor_cache_build_count == 2

    atoms.numbers[1] = 2
    calculator.evaluator.atomic_numbers = [1, 2]
    calculator._mace_inputs(atoms)
    assert calculator.neighbor_cache_build_count == 3


def test_neighbor_cache_cell_reuse_accumulates_from_topology_reference():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.5, skin=0.4)
    calculator._mace_inputs(atoms)

    for length in (7.9, 7.8, 7.7):
        atoms.set_cell([length, 8.0, 8.0], scale_atoms=True)
        calculator._mace_inputs(atoms)

    assert calculator.neighbor_cache_build_count == 1
    atoms.set_cell([6.5, 8.0, 8.0], scale_atoms=True)
    calculator._mace_inputs(atoms)
    assert calculator.neighbor_cache_build_count == 2


def test_neighbor_cache_handles_periodic_position_wrapping_without_rebuild():
    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator()
    initial = calculator._mace_inputs(atoms)

    atoms.positions[1, 0] -= 10.0
    wrapped = calculator._mace_inputs(atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count == 1
    assert np.array_equal(initial[3], wrapped[3])
    assert np.array_equal(initial[7], wrapped[7])
    assert np.allclose(initial[5], wrapped[5])


def test_execution_neighbor_cache_retains_inactive_candidates_at_zero_cutoff():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=1.0, skin=0.4)
    calculator.evaluator.streamed_edges_mode = "direct"
    active = calculator._mace_inputs(atoms)

    atoms.positions[1, 0] = 1.05
    inactive = calculator._mace_inputs(atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert np.array_equal(active[3], inactive[3])
    assert np.array_equal(active[7], inactive[7])
    assert np.allclose(inactive[6], 1.0)
    assert np.allclose(np.linalg.norm(inactive[5], axis=1), 1.0)


def test_native_execution_geometry_prepares_reference_once_and_submits_positions():
    class NativeGeometryEvaluator:
        streamed_edges_mode = "direct"

        def __init__(self):
            self.atomic_numbers = [1]
            self.graphs = []
            self.geometry = []
            self.positions = []

        def _prepare_factorized_graph(self, *topology):
            self.graphs.append(topology)
            return 17

        def _prepare_factorized_geometry(self, token, *geometry):
            self.geometry.append((token, geometry))

        def _compute_prepared_factorized_positions(self, token, positions):
            self.positions.append((token, positions.copy()))

        def _reduce_stress(self, volume, xyz, token):
            return np.zeros(9)

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("native geometry must not submit host edge vectors")

    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.4)
    calculator.evaluator = NativeGeometryEvaluator()
    assert calculator._can_use_native_geometry(["stress"])

    inputs = calculator._mace_inputs(atoms, native_geometry=True)
    assert inputs[5] is None and inputs[6] is None
    calculator._compute_mace(inputs, atoms=atoms)
    assert len(calculator.evaluator.geometry) == 1
    assert len(calculator.evaluator.positions) == 1
    token, geometry = calculator.evaluator.geometry[0]
    assert token == 17
    assert geometry[0].shape == (6,)
    assert geometry[1].shape == (6,)
    assert geometry[2].shape == (9,)
    assert geometry[3].shape == (9,)
    assert geometry[4].shape == (3,)

    atoms.positions[1, 0] -= 10.0
    reused = calculator._mace_inputs(atoms, native_geometry=True)
    assert reused[1] is inputs[1]
    assert reused[2] is inputs[2]
    assert reused[4] is inputs[4]
    calculator._compute_mace(reused, atoms=atoms)
    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count == 1
    assert len(calculator.evaluator.geometry) == 1
    assert len(calculator.evaluator.positions) == 2
    np.testing.assert_allclose(
        calculator.evaluator.positions[-1][1], atoms.positions.reshape(-1)
    )


def test_native_macefield_geometry_submits_positions_and_field():
    class NativeFieldGeometryEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"
        has_field_coupling = True

        def __init__(self):
            self.geometry = []
            self.positions_and_fields = []

        def _prepare_factorized_graph(self, *topology):
            return 31

        def _prepare_factorized_geometry(self, token, *geometry):
            self.geometry.append((token, geometry))

        def _compute_prepared_factorized_positions_field(
            self, token, positions, electric_field
        ):
            self.positions_and_fields.append(
                (token, positions.copy(), electric_field.copy())
            )

        def _compute_prepared_factorized_field_response(self, *args):
            raise AssertionError("response evaluation is outside this routing test")

        def _compute_prepared_factorized_field(self, *args):
            raise AssertionError("native field geometry must not submit edge arrays")

        def _reduce_stress(self, volume, xyz, token):
            return np.zeros(9)

    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.4)
    calculator.evaluator = NativeFieldGeometryEvaluator()
    calculator._model_has_field_coupling = True
    electric_field = np.array([0.01, -0.02, 0.03])
    assert calculator._can_use_native_geometry(["stress", "becs"])

    inputs = calculator._mace_inputs(atoms, native_geometry=True)
    assert inputs[5] is None and inputs[6] is None
    calculator._compute_macefield(atoms, electric_field, mace_inputs=inputs)
    assert calculator._macefield_response_graph_generation == 31
    assert len(calculator.evaluator.geometry) == 1
    assert len(calculator.evaluator.positions_and_fields) == 1

    atoms.positions[1, 0] -= 10.0
    reused = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_macefield(atoms, electric_field, mace_inputs=reused)
    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count == 1
    assert len(calculator.evaluator.geometry) == 1
    assert len(calculator.evaluator.positions_and_fields) == 2
    token, positions, actual_field = calculator.evaluator.positions_and_fields[-1]
    assert token == 31
    np.testing.assert_allclose(positions, atoms.positions.reshape(-1))
    np.testing.assert_array_equal(actual_field, electric_field)


def test_native_macefield_geometry_requires_prepared_response_support():
    class NativeFieldGeometryEvaluator:
        streamed_edges_mode = "direct"
        has_field_coupling = True

        def _prepare_factorized_graph(self, *args):
            pass

        def _prepare_factorized_geometry(self, *args):
            pass

        def _compute_prepared_factorized_positions_field(self, *args):
            pass

    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.4)
    calculator.evaluator = NativeFieldGeometryEvaluator()
    calculator._model_has_field_coupling = True

    assert calculator._can_use_native_geometry(["energy", "forces"])
    assert not calculator._can_use_native_geometry(["becs"])
    assert not calculator._can_use_native_geometry(["polarizability"])


def test_native_execution_geometry_normalizes_wrapping_during_cell_change():
    class NativeGeometryEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"

        def __init__(self):
            self.geometry = []

        def _prepare_factorized_graph(self, *topology):
            return 17

        def _prepare_factorized_geometry(self, token, *geometry):
            self.geometry.append((token, geometry))

        def _compute_prepared_factorized_positions(self, token, positions):
            pass

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("native geometry must submit positions")

        def _reduce_stress(self, volume, xyz, token):
            return np.zeros(9)

    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
    calculator.evaluator = NativeGeometryEvaluator()
    initial = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_mace(initial, atoms=atoms)

    atoms.set_cell([9.9, 10.0, 10.0], scale_atoms=True)
    atoms.positions[1, 0] -= 9.9
    reused = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_mace(reused, atoms=atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert len(calculator.evaluator.geometry) == 2
    refreshed_reference_xyz = calculator.evaluator.geometry[-1][1][1].reshape(-1, 3)
    np.testing.assert_allclose(
        np.linalg.norm(refreshed_reference_xyz, axis=1), [0.99, 0.99]
    )


def test_fractional_execution_cell_update_defers_cartesian_materialization():
    class FractionalGeometryEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"
        has_field_coupling = False

        def __init__(self):
            self.fractional_geometry = []
            self.cell_updates = []
            self.positions = []

        def _prepare_factorized_graph(self, *topology):
            return 29

        def _prepare_factorized_geometry(self, *args):
            raise AssertionError("fractional geometry should remain active")

        def _prepare_factorized_fractional_geometry(self, token, *geometry):
            self.fractional_geometry.append((token, geometry))

        def _update_factorized_cell(self, token, cell, inverse_cell):
            self.cell_updates.append((token, cell.copy(), inverse_cell.copy()))

        def _compute_prepared_factorized_positions(self, token, positions):
            self.positions.append((token, positions.copy()))

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("native geometry must submit positions")

        def _reduce_stress(self, volume, xyz, token):
            return np.zeros(9)

    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calculator = _bare_neighbor_cache_calculator(cutoff=2.0, skin=0.5)
    calculator.evaluator = FractionalGeometryEvaluator()

    initial = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_mace(initial, atoms=atoms)
    assert len(calculator.evaluator.fractional_geometry) == 1
    assert calculator.neighbor_cache_host_geometry_materialization_count == 0

    atoms.set_cell([9.9, 10.0, 10.0], scale_atoms=True)
    atoms.positions[1, 0] -= 9.9
    changed = calculator._mace_inputs(atoms, native_geometry=True)
    calculator._compute_mace(changed, atoms=atoms)

    assert calculator.neighbor_cache_build_count == 1
    assert len(calculator.evaluator.fractional_geometry) == 1
    assert len(calculator.evaluator.cell_updates) == 1
    assert calculator.neighbor_cache_host_geometry_materialization_count == 0

    host_inputs = calculator._mace_inputs(atoms)
    assert calculator.neighbor_cache_host_geometry_materialization_count == 1
    np.testing.assert_allclose(np.linalg.norm(host_inputs[5], axis=1), [0.99, 0.99])


def test_collect_results_uses_mace_effective_volume_for_zero_cell_stress():
    class StressEvaluator:
        node_energies = np.array([0.0, 0.0])
        node_forces = np.zeros((2, 3))

        def __init__(self):
            self.volume = None

        def _reduce_atom_forces(self, num_nodes, receivers, sources, token):
            return np.zeros((num_nodes, 3))

        def _reduce_stress(self, volume, xyz, token):
            self.volume = volume
            return np.zeros(9)

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.cutoff = 2.0
    calculator.evaluator = StressEvaluator()
    calculator.implemented_properties = list(Symmetrix.implemented_properties)
    calculator._model_has_field_coupling = False
    xyz = np.array([[0.95, 0.0, 0.0], [-0.95, 0.0, 0.0]])
    inputs = (
        2,
        [0, 0],
        np.array([1, 1]),
        np.array([1, 0]),
        [0, 0],
        xyz,
        np.linalg.norm(xyz, axis=1),
        np.array([0, 1]),
    )
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]])

    results = calculator._collect_mace_results(atoms, inputs, ["stress"])

    expected_side = (0.95 + 1.0) * 5.0 * calculator.cutoff
    assert calculator.evaluator.volume == pytest.approx(expected_side**3)
    np.testing.assert_array_equal(results["stress"], np.zeros(6))


def test_collect_results_accumulates_float32_energy_and_stress_in_float64():
    class Float32Evaluator:
        node_energies = np.array([1.0e8, 1.0, -1.0e8], dtype=np.float32)
        node_forces = np.array(
            [[1.0e8, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0e8, 0.0, 0.0]],
            dtype=np.float32,
        )

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator.evaluator = Float32Evaluator()
    calculator.implemented_properties = list(Symmetrix.implemented_properties)
    calculator._model_has_field_coupling = False
    xyz = np.ones((3, 3), dtype=np.float32)
    xyz[:, 1:] = 0.0
    inputs = (
        3,
        [0, 0, 0],
        np.ones(3, dtype=int),
        np.array([1, 2, 0]),
        [0, 0, 0],
        xyz,
        np.ones(3),
        np.array([0, 1, 2]),
    )
    atoms = Atoms(
        "H3",
        positions=np.zeros((3, 3)),
        cell=np.eye(3),
        pbc=True,
    )

    results = calculator._collect_mace_results(atoms, inputs, ["energy", "stress"])

    assert np.sum(Float32Evaluator.node_energies, dtype=np.float32) == 0.0
    assert results["energy"] == 1.0
    assert results["free_energy"] == 1.0
    assert results["energies"].dtype == np.float64
    assert results["stress"].dtype == np.float64
    np.testing.assert_array_equal(results["stress"], [-1.0, 0, 0, 0, 0, 0])


@pytest.fixture(scope="module")
def mace_foundation_model():
    if mace is None:
        return None
    cache_dir = test_model_cache_dir() / "mace-foundation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    os.environ["XDG_CACHE_HOME"] = str(cache_dir)
    try:
        downloaded_model = download_mace_mp_checkpoint("small-omat-0")
    except Exception as exc:
        pytest.skip(f"MACE foundation model is not available: {exc}")
    finally:
        if xdg_cache_home is None:
            del os.environ["XDG_CACHE_HOME"]
        else:
            os.environ["XDG_CACHE_HOME"] = xdg_cache_home
    return str(downloaded_model)


def test_calc_caching(monkeypatch, generated_standard_mace_zbl_model):
    atoms = Atoms("O", cell=[2] * 3, pbc=[True] * 3)
    atoms *= 4
    rng = np.random.default_rng(5)
    atoms.rattle(rng=rng)

    calc = Symmetrix(
        generated_standard_mace_zbl_model,
        streamed_edges="direct",
        execution_profile="speed",
    )
    atoms.calc = calc

    calculate_calls = 0
    original_calculate = calc.calculate

    def counted_calculate(*args, **kwargs):
        nonlocal calculate_calls
        calculate_calls += 1
        return original_calculate(*args, **kwargs)

    monkeypatch.setattr(calc, "calculate", counted_calculate)

    atoms.get_potential_energy()
    assert calculate_calls == 1

    atoms.get_forces()
    assert calculate_calls == 1

    atoms.positions[0, 0] += 0.1

    atoms.get_forces()
    assert calculate_calls == 2


@pytest.mark.parametrize("pipeline", ["whole-module", "staged"])
def test_calculation_timing_tracks_only_real_evaluations(
    tmp_path, monkeypatch, caplog, pipeline
):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = tmp_path / "model.json"
    model.write_text(json.dumps(_pipeline_capture_model()))
    atoms = Atoms("O", cell=[2] * 3, pbc=True).repeat(2)
    calc = Symmetrix(model, execution_pipeline=pipeline)
    atoms.calc = calc
    reference = atoms.get_forces()
    assert calc.calculation_timing_report() is None
    # Nanoseconds for four successful calls. The first gap equals the
    # threshold and the next two exceed it.
    times = iter([0, 100000, 300000, 500000, 800000, 900000, 1400000, 1600000])
    monkeypatch.setattr(
        calculator_module, "time", SimpleNamespace(perf_counter_ns=lambda: next(times))
    )
    calc.start_calculation_timing(idle_warning_threshold_ms=0.2)
    assert calc.calculation_timing_report()["calls"] == 0
    atoms.get_forces()
    assert calc.calculation_timing_report()["calls"] == 0
    for _ in range(4):
        atoms.positions[0, 0] += 0.01
        assert np.isfinite(atoms.get_forces()).all()
        assert np.isfinite(atoms.get_stress()).all()
    report = calc.stop_calculation_timing()
    assert report["calls"] == 4
    assert report["gaps"] == 3
    assert report["gaps_over_threshold"] == 2
    assert report["total_idle_ms"] == pytest.approx(1.0)
    assert report["total_calculation_ms"] == pytest.approx(0.6)
    assert report["last_calculation_ms"] == pytest.approx(0.2)
    assert report["last_idle_ms"] == report["max_idle_ms"] == pytest.approx(0.5)
    assert report["idle_fraction"] == pytest.approx(0.625)
    messages = [r.message for r in caplog.records if "between calculate()" in r.message]
    assert len(messages) == 1
    assert "0.300 ms" in messages[0] and "calls 2 and 3" in messages[0]
    assert calc.calculation_timing_report() is None
    atoms.positions[0, 0] = 0.0
    np.testing.assert_allclose(atoms.get_forces(), reference, atol=1e-5)
    calc.close()


def test_calculation_timing_breaks_failed_intervals_and_resets(monkeypatch, caplog):
    def fail(*_):
        raise RuntimeError("evaluation failed")

    calc = Symmetrix.__new__(Symmetrix)
    times = iter([0, 1, 10, 20, 30, 40, 50, 60, 70])
    monkeypatch.setattr(
        calculator_module, "time", SimpleNamespace(perf_counter_ns=lambda: next(times))
    )
    monkeypatch.setattr(calc, "_calculate", lambda *_: None)
    calc.start_calculation_timing()
    calc.calculate()
    first = calc.calculation_timing_report()
    assert first["last_idle_ms"] is None
    with monkeypatch.context() as patch:
        patch.setattr(calc, "_calculate", fail)
        with pytest.raises(RuntimeError, match="evaluation failed"):
            calc.calculate()
    calc.calculate()
    calc.calculate()
    report = calc.calculation_timing_report()
    assert first["calls"] == 1 and report["calls"] == 3
    assert report["gaps"] == 1 and report["total_idle_ms"] == pytest.approx(1e-5)
    assert report["gaps_over_threshold"] == 0
    assert not any("between calculate()" in r.message for r in caplog.records)
    calc.start_calculation_timing()
    calc.calculate()
    assert calc.stop_calculation_timing()["gaps"] == 0


@pytest.mark.parametrize("threshold", [True, 0, -1, float("inf"), float("nan"), "2"])
def test_calculation_timing_rejects_invalid_threshold(threshold):
    calc = Symmetrix.__new__(Symmetrix)
    with pytest.raises(ValueError, match="idle_warning_threshold_ms"):
        calc.start_calculation_timing(idle_warning_threshold_ms=threshold)
    assert calc.calculation_timing_report() is None


def _fake_base_correction_calculator(configuration):
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    calc = object.__new__(Symmetrix)
    Calculator.__init__(calc)
    calc._is_mace_les = False
    calc._mh1_pipeline_active = False
    calc.policy_resolution = None
    calc._alchemical = None
    main_cache = type(
        "MainGraphCache",
        (),
        {"num_edges": 777, "device_graph_generation": 0},
    )()
    calc._neighbor_cache = main_cache
    calc._test_main_cache = main_cache
    calc._correction_pipeline = CorrectionPipeline(
        [configuration], native=native_symmetrix, dtype="float64"
    )
    calc.correction_diagnostics = ()
    calc._can_use_native_geometry = lambda _properties: False
    calc._becs_requires_host_neighbor_graph = lambda _properties: False
    calc._mace_inputs = lambda _atoms, **_kwargs: (
        len(_atoms),
        [],
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        [],
        np.empty((0, 3)),
        np.empty(0),
        np.empty(0, dtype=np.int32),
    )
    calc._apply_kernel_launch_tuning = lambda *_args: False
    calc._has_native_field_coupling = lambda: False
    calc._compute_mace = lambda *_args, **_kwargs: 0

    def base_results(atoms, _inputs, properties, _generation):
        results = {
            "energy": 5.0,
            "free_energy": 5.0,
            "energies": np.array([2.0, 3.0]),
            "forces": np.ones((len(atoms), 3)),
            "stress": np.ones(6),
        }
        if "polarization" in properties:
            results["polarization"] = np.array([0.25, 0.5, 0.75])
        return results

    calc._collect_mace_results = base_results
    return calc


@pytest.mark.parametrize(
    "configuration",
    [
        D2Correction(cutoff=4.0, skin=0.5),
        D3Correction(
            damping="bj",
            cutoff=4.0,
            coordination_cutoff=3.5,
            skin=0.5,
        ),
    ],
    ids=("d2", "d3"),
)
def test_native_correction_adds_complete_ase_results_and_preserves_responses(
    configuration,
):
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    calc = _fake_base_correction_calculator(configuration)

    calc.calculate(
        atoms,
        properties=[
            "energy",
            "free_energy",
            "energies",
            "forces",
            "stress",
            "polarization",
        ],
    )

    correction_energy = calc.results["energy"] - 5.0
    assert correction_energy != 0.0
    assert calc.results["free_energy"] - 5.0 == pytest.approx(correction_energy)
    assert np.sum(calc.results["energies"] - [2.0, 3.0]) == pytest.approx(
        correction_energy
    )
    assert not np.array_equal(calc.results["forces"], np.ones((2, 3)))
    assert not np.array_equal(calc.results["stress"], np.ones(6))
    np.testing.assert_array_equal(calc.results["polarization"], [0.25, 0.5, 0.75])
    assert calc.correction_diagnostics[0]["method"] in {"d2", "d3"}
    assert calc._neighbor_cache is calc._test_main_cache
    assert calc.correction_diagnostics[0]["num_edges"] != 777


def test_correction_direct_free_energy_and_atomic_energies_request_dependencies():
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    calc = _fake_base_correction_calculator(D2Correction(cutoff=4.0))

    calc.calculate(atoms, properties=["free_energy", "energies"])

    correction_energy = calc.results["free_energy"] - 5.0
    assert "energy" not in calc.results
    assert np.sum(calc.results["energies"] - [2.0, 3.0]) == pytest.approx(
        correction_energy
    )


@pytest.mark.parametrize(
    "property_name", ["energy", "free_energy", "energies", "forces", "stress"]
)
@pytest.mark.parametrize(
    "configuration",
    [D2Correction(cutoff=4.0), D3Correction(cutoff=4.0, coordination_cutoff=3.5)],
    ids=("d2", "d3"),
)
def test_native_correction_caches_only_requested_additive_property(
    configuration, property_name
):
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    calc = _fake_base_correction_calculator(configuration)

    calc.calculate(atoms, properties=[property_name])

    additive = {"energy", "free_energy", "energies", "forces", "stress"}
    assert set(calc.results) & additive == {property_name}


def _sequential_correction_results(configuration, requested_properties):
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    calc = _fake_base_correction_calculator(configuration)
    original_calculate = calc.calculate
    calculate_calls = 0

    def counted_calculate(*args, **kwargs):
        nonlocal calculate_calls
        calculate_calls += 1
        return original_calculate(*args, **kwargs)

    calc.calculate = counted_calculate
    atoms.calc = calc
    captured = {}
    additive = {"energy", "free_energy", "energies", "forces", "stress"}
    for property_name in requested_properties:
        captured[property_name] = np.array(
            calc.get_property(property_name, atoms), copy=True
        )
        assert set(calc.results) & additive == {property_name}
    return captured, calculate_calls


@pytest.mark.parametrize(
    "configuration",
    [D2Correction(cutoff=4.0), D3Correction(cutoff=4.0, coordination_cutoff=3.5)],
    ids=("d2", "d3"),
)
@pytest.mark.parametrize(
    "requested_properties",
    [
        ("forces", "energy"),
        ("energy", "forces"),
        ("energies", "free_energy"),
        ("stress", "energies"),
    ],
)
def test_correction_recomputes_sequential_ase_properties_and_matches_joint_result(
    configuration, requested_properties
):
    sequential, calculate_calls = _sequential_correction_results(
        configuration, requested_properties
    )
    all_at_once = _fake_base_correction_calculator(configuration)
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    all_at_once.calculate(atoms, properties=list(requested_properties))

    assert calculate_calls == len(requested_properties)
    for name in requested_properties:
        np.testing.assert_allclose(sequential[name], all_at_once.results[name])


def test_legacy_dispersion_rejects_simultaneous_corrections_before_model_load(
    tmp_path,
):
    with pytest.raises(ValueError, match="corrections.*dispersion"):
        Symmetrix(
            tmp_path / "unused.json",
            dispersion=True,
            corrections=[D3Correction()],
        )


def test_legacy_dispersion_device_rejects_independent_backend_selection(tmp_path):
    with pytest.raises(ValueError, match="backend selection.*Symmetrix backend"):
        Symmetrix(
            tmp_path / "unused.json",
            dispersion=True,
            dispersion_device="independent-device",
        )


@pytest.mark.parametrize(
    ("dispersion_cutoff", "expected_coordination_cutoff"),
    [
        (7.25, 7.25),
        (40.0 * units.Bohr, 40.0 * units.Bohr),
        (30.0, 40.0 * units.Bohr),
    ],
    ids=("below-default", "at-default", "above-default"),
)
def test_legacy_dispersion_translates_to_native_d3_without_torch_dftd(
    compact_mace_model,
    monkeypatch,
    dispersion_cutoff,
    expected_coordination_cutoff,
):
    original_import = builtins.__import__

    def reject_torch_dftd(name, *args, **kwargs):
        if name == "torch_dftd" or name.startswith("torch_dftd."):
            raise AssertionError("legacy native correction must not import torch-dftd")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torch_dftd)
    with pytest.warns(FutureWarning, match="corrections"):
        calc = Symmetrix(
            compact_mace_model,
            streamed_edges="direct",
            dispersion=True,
            dispersion_damping="zero",
            dispersion_xc="pbe",
            dispersion_cutoff=dispersion_cutoff,
        )

    diagnostics = calc._correction_pipeline._runtimes[0]
    assert diagnostics.method == "d3"
    assert diagnostics.graph_requirement.pair_cutoff == pytest.approx(dispersion_cutoff)
    assert diagnostics.graph_requirement.coordination_cutoff == pytest.approx(
        expected_coordination_cutoff
    )


def test_preferred_corrections_constructor_runs_native_ase_evaluation(
    compact_mace_model,
):
    atoms = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    atoms.calc = Symmetrix(
        compact_mace_model,
        streamed_edges="direct",
        corrections=[D2Correction(cutoff=4.0)],
    )

    energy = atoms.get_potential_energy()

    assert np.isfinite(energy)
    assert atoms.calc.correction_diagnostics[0]["method"] == "d2"
    assert atoms.calc.correction_diagnostics[0]["graph_build_count"] == 1


def test_ase_npt_reuses_stress_and_factorized_skin_topology():
    class NPTFactorizedEvaluator:
        atomic_numbers = (1,)
        streamed_edges_mode = "direct"
        has_field_coupling = False

        def __init__(self):
            self.node_energies = np.zeros(2)
            self.graph_prepares = 0
            self.graph_builds = 0
            self.graph_topology = None
            self.fractional_geometry_prepares = 0
            self.cell_updates = 0
            self.evaluations = 0

        def _prepare_factorized_graph(self, *topology):
            self.graph_prepares += 1
            topology = tuple(np.array(value, copy=True) for value in topology)
            if self.graph_topology is None or any(
                not np.array_equal(current, previous)
                for current, previous in zip(topology, self.graph_topology)
            ):
                self.graph_builds += 1
                self.graph_topology = topology
            return 1

        def _prepare_factorized_geometry(self, token, *geometry):
            raise AssertionError("NPT should not prepare Cartesian edge geometry")

        def _prepare_factorized_fractional_geometry(self, token, *geometry):
            assert token == 1
            self.fractional_geometry_prepares += 1
            assert geometry[0].shape == (6,)
            assert geometry[1].shape == (6,)

        def _update_factorized_cell(self, token, cell, inverse_cell):
            assert token == 1
            assert cell.shape == (9,)
            assert inverse_cell.shape == (9,)
            self.cell_updates += 1

        def _compute_prepared_factorized_positions(self, token, positions):
            assert token == 1
            self.evaluations += 1

        def _compute_prepared_factorized(self, *args):
            raise AssertionError("NPT should use positions-only native geometry")

        def _reduce_atom_forces(self, num_nodes, receivers, sources, token):
            assert token == 1
            return np.zeros((num_nodes, 3))

        def _reduce_stress(self, volume, xyz, token):
            assert token == 1
            return np.diag([0.02, 0.02, 0.02])

    calculator = object.__new__(Symmetrix)
    calculator._alchemical = None
    calculator._mh1_pipeline_active = False
    calculator.policy_resolution = None
    Calculator.__init__(calculator)
    calculator.evaluator = NPTFactorizedEvaluator()
    calculator.cutoff = 2.0
    calculator.neighbor_skin = 0.5
    calculator._neighbor_cache = None
    calculator.neighbor_cache_build_count = 0
    calculator.neighbor_cache_reuse_count = 0
    calculator.neighbor_cache_geometry_update_count = 0
    calculator.prepared_graph_prepare_count = 0
    calculator._execution_graph_identity = None
    calculator._execution_graph_native_generation = 0
    calculator.neighbor_cache_host_geometry_materialization_count = 0
    calculator._execution_native_geometry_identity = None
    calculator._execution_native_cell_identity = None
    calculator._native_model_type = "MACE"
    calculator._is_mace_les = False
    calculator._all_interactions_native_geometry_identity = None
    calculator._all_interactions_graph_identity = None
    calculator._all_interactions_graph_generation = 0
    calculator.kernel_launch_policy = "static"
    calculator.kernel_launch_tuning_status = "static"
    calculator._model_has_field_coupling = False

    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.set_momenta(np.zeros((len(atoms), 3)))
    atoms.calc = calculator
    with pytest.warns(FutureWarning, match="moved/renamed"):
        dynamics = NPT(
            atoms,
            timestep=1.0 * units.fs,
            temperature_K=300.0,
            externalstress=0.0,
            ttime=25.0 * units.fs,
            pfactor=(75.0 * units.fs) ** 2,
        )
    dynamics.run(5)

    assert calculator.evaluator.evaluations == 5
    evaluations = calculator.evaluator.evaluations
    atoms.get_stress()
    atoms.get_forces()
    assert calculator.evaluator.evaluations == evaluations
    assert calculator.evaluator.graph_prepares == calculator.evaluator.evaluations
    assert calculator.evaluator.graph_builds == 1
    assert calculator.neighbor_cache_build_count == 1
    assert calculator.neighbor_cache_reuse_count >= 4
    assert calculator.neighbor_cache_geometry_update_count >= 2
    assert calculator.evaluator.fractional_geometry_prepares == 1
    assert calculator.evaluator.cell_updates == (
        calculator.neighbor_cache_geometry_update_count - 1
    )
    assert calculator.neighbor_cache_host_geometry_materialization_count == 0
    assert "stress" in calculator.results


def test_symmetrix_calc_finite_diff(generated_standard_mace_zbl_model):
    atoms = Atoms("O", cell=[2] * 3, pbc=[True] * 3)
    atoms *= 2
    rng = np.random.default_rng(5)
    atoms.rattle(rng=rng)

    F = np.eye(3) + 0.01 * rng.normal(size=(3, 3))
    atoms.set_cell(atoms.cell @ F, True)

    print("pre-converted")
    calc = Symmetrix(
        generated_standard_mace_zbl_model,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
    )
    do_grad_test(atoms, calc, True)


def test_stress_uses_the_cell_volume_on_nonperiodic_axes(
    generated_standard_mace_zbl_model,
):
    calc = Symmetrix(
        generated_standard_mace_zbl_model,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
    )
    try:
        from ase.calculators.fd import calculate_numerical_stress
    except ImportError:  # older ASE
        calculate_numerical_stress = calc.calculate_numerical_stress

    # The fixture's energy is ZBL only and vanishes beyond 2 A, so the H-O
    # contacts are 1.3 to 1.5 A.
    offsets = np.array(
        [[0.2, 0.3, 0.4], [1.4, 0.5, 0.8], [1.6, 1.9, 1.3], [0.4, 1.7, 2.0]]
    )
    # Bulk, a vacuum-padded slab, a wire, and a molecule in a box.
    for pbc in (
        [True, True, True],
        [True, True, False],
        [False, False, True],
        [False, False, False],
    ):
        periodic = np.array(pbc)
        atoms = Atoms(
            "OHOH",
            positions=offsets + np.where(periodic, 0.0, 3.0),
            cell=np.where(periodic, [3.0, 3.2, 3.4], 20.0),
            pbc=pbc,
        )
        atoms.calc = calc

        stress = atoms.get_stress()
        numerical = calculate_numerical_stress(atoms)

        assert np.abs(numerical).max() > 1.0e-5
        np.testing.assert_allclose(stress, numerical, rtol=1.0e-6, atol=1.0e-9)

        # A rigid shift along the nonperiodic axes must not change the stress.
        atoms.positions += np.where(periodic, 0.0, 10.0)
        np.testing.assert_allclose(
            atoms.get_stress(), stress, rtol=1.0e-9, atol=1.0e-12
        )


def test_native_results_are_new_float64_arrays(generated_standard_mace_zbl_model):
    calc = Symmetrix(
        generated_standard_mace_zbl_model,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
    )
    # ZBL-only fixture energy: keep the H-O contacts inside 2 A.
    atoms = Atoms(
        "OHOH",
        positions=[[0.2, 0.3, 0.4], [1.4, 0.5, 0.8], [1.6, 1.9, 1.3], [0.4, 1.7, 2.0]],
        cell=[3.2, 3.3, 3.4],
        pbc=True,
    )
    atoms.calc = calc
    start = atoms.copy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    energies = atoms.get_potential_energies()

    node_energies = calc.evaluator.node_energies
    assert isinstance(node_energies, np.ndarray)
    assert node_energies.dtype == np.float64
    assert node_energies.shape == (len(atoms),)
    np.testing.assert_array_equal(node_energies, energies)
    assert np.sum(node_energies, dtype=np.float64) == atoms.get_potential_energy()
    assert calc.evaluator.node_energies is not node_energies
    assert np.any(forces != 0.0) and np.any(stress != 0.0)

    # Every evaluation publishes new arrays; results already held stay as
    # they were.
    held = {name: calc.results[name] for name in ("energies", "forces", "stress")}
    copies = {name: np.array(value, copy=True) for name, value in held.items()}
    held_node_energies = np.array(node_energies, copy=True)
    atoms.positions[1] += [0.05, -0.03, 0.02]
    moved_forces = atoms.get_forces()
    assert not np.array_equal(moved_forces, forces)
    for name, value in held.items():
        assert calc.results[name] is not value
        np.testing.assert_array_equal(value, copies[name])
    # The array read from the evaluator itself is not a view of its storage.
    assert not np.array_equal(calc.evaluator.node_energies, held_node_energies)
    np.testing.assert_array_equal(node_energies, held_node_energies)

    # Stress read after forces is the stress of a direct stress request.
    fresh = Symmetrix(
        generated_standard_mace_zbl_model,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
    )
    fresh.calculate(start, ["stress"])
    np.testing.assert_allclose(fresh.results["stress"], stress, rtol=1e-12, atol=0.0)


@pytest.mark.skipif(mace is None, reason="mace-torch is not available")
def test_mace_onthefly_calc_finite_diff(mace_foundation_model):
    atoms = Atoms("O", cell=[2] * 3, pbc=[True] * 3)
    atoms *= 2
    rng = np.random.default_rng(5)
    atoms.rattle(rng=rng)

    F = np.eye(3) + 0.01 * rng.normal(size=(3, 3))
    atoms.set_cell(atoms.cell @ F, True)

    print("converted on-the-fly")
    calc = Symmetrix(
        mace_foundation_model,
        species=[1, 8],
        dtype="float64",
    )
    do_grad_test(atoms, calc, True)


@pytest.mark.skipif(mace is None, reason="mace-torch is not available")
def test_symmetrix_vs_pytorch(mace_foundation_model):
    atoms = Atoms("O", cell=[2] * 3, pbc=[True] * 3)
    atoms *= 2
    rng = np.random.default_rng(5)
    atoms.rattle(rng=rng)

    F = np.eye(3) + 0.01 * rng.normal(size=(3, 3))
    atoms.set_cell(atoms.cell @ F, True)

    atoms_s = atoms.copy()
    atoms_p = atoms.copy()

    calc_sym = Symmetrix(
        mace_foundation_model,
        species=[1, 8],
        dtype="float64",
    )
    atoms_s.calc = calc_sym

    calc_torch = MACECalculator(mace_foundation_model)
    atoms_p.calc = calc_torch

    # are these in fact reasonable accuracies?
    assert np.allclose(
        atoms_s.get_potential_energy(), atoms_p.get_potential_energy(), atol=0.001
    )
    assert np.allclose(atoms_s.get_forces(), atoms_p.get_forces(), atol=0.002)
    assert np.allclose(atoms_s.get_stress(), atoms_p.get_stress(), atol=0.003)


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_model_requires_explicit_json_conversion(macefield_model_path):
    with pytest.raises(
        RuntimeError, match="MACEField.*Convert/extract.*Symmetrix JSON"
    ):
        Symmetrix(
            macefield_model_path,
            species=[7, 13],
            head="mp-dielectric",
            dtype="float64",
        )


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_float32_checkpoint_extracts_to_float64_json(
    macefield_model_path, tmp_path
):
    import torch
    from symmetrix.extract_mace_data import extract_mace_data

    model = torch.load(
        macefield_model_path,
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    parameter_dtype = next(model.parameters()).dtype
    if parameter_dtype != torch.float32:
        pytest.skip(f"Expected float32 MACEField checkpoint, got {parameter_dtype}.")

    json_path = tmp_path / "macefield-from-float32.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, -0.02, 0.03])
    atoms.calc = Symmetrix(json_path, dtype="float64")

    assert np.isfinite(atoms.get_potential_energy())
    assert atoms.get_forces().shape == (len(atoms), 3)
    assert atoms.calc.get_property("polarization", atoms).shape == (3,)


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_ase_energy_forces_match_pytorch(
    macefield_model_path, tmp_path
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])

    atoms_sym = atoms.copy()
    atoms_torch = atoms.copy()
    atoms_sym.calc = Symmetrix(json_path, dtype="float64")
    atoms_torch.calc = MACECalculator(
        model_paths=[str(macefield_model_path)],
        model_type="MACEField",
        head="mp-dielectric",
        device="cpu",
        default_dtype="float64",
    )

    assert np.allclose(
        atoms_sym.get_potential_energy(), atoms_torch.get_potential_energy(), atol=1e-3
    )
    assert np.allclose(atoms_sym.get_forces(), atoms_torch.get_forces(), atol=2e-3)


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_field_contribution_matches_explicit_difference(
    macefield_model_path,
    tmp_path,
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    electric_field = np.array([0.01, -0.02, 0.03])

    direct_atoms = atoms.copy()
    direct_calculator = Symmetrix(json_path, dtype="float64")
    direct_atoms.calc = direct_calculator
    direct_calculator.electric_field = electric_field
    field_results = {
        prop: direct_calculator.get_property(prop, direct_atoms)
        for prop in ("energy", "forces", "stress")
    }
    direct_calculator.electric_field = np.zeros(3)
    zero_results = {
        prop: direct_calculator.get_property(prop, direct_atoms)
        for prop in ("energy", "forces", "stress")
    }

    contribution_atoms = atoms.copy()
    contribution = FieldContributionCalculator(
        Symmetrix(json_path, dtype="float64"),
        electric_field=electric_field,
    )
    contribution_atoms.calc = contribution
    contribution_results = contribution_atoms.get_properties(
        ["energy", "forces", "stress"]
    )

    for prop in ("energy", "forces", "stress"):
        expected = np.asarray(field_results[prop]) - np.asarray(zero_results[prop])
        assert np.allclose(contribution_results[prop], expected, atol=1e-12, rtol=1e-12)

    step = 1e-4
    positions = contribution_atoms.positions.copy()
    contribution_atoms.positions[0, 0] += step
    energy_plus = contribution_atoms.get_potential_energy()
    contribution_atoms.positions[0, 0] -= 2.0 * step
    energy_minus = contribution_atoms.get_potential_energy()
    contribution_atoms.positions = positions
    force_fd = -(energy_plus - energy_minus) / (2.0 * step)
    assert np.isclose(contribution_results["forces"][0, 0], force_fd, atol=1e-7)

    cell = contribution_atoms.cell.copy()
    volume = contribution_atoms.get_volume()
    deformation = np.eye(3)
    deformation[0, 0] += step
    contribution_atoms.set_cell(cell @ deformation, scale_atoms=True)
    energy_plus = contribution_atoms.get_potential_energy()
    deformation[0, 0] -= 2.0 * step
    contribution_atoms.set_cell(cell @ deformation, scale_atoms=True)
    energy_minus = contribution_atoms.get_potential_energy()
    contribution_atoms.set_cell(cell, scale_atoms=True)
    stress_fd = (energy_plus - energy_minus) / (2.0 * step * volume)
    assert np.isclose(contribution_results["stress"][0], stress_fd, atol=1e-7)

    base = Symmetrix(json_path, dtype="float64")
    combined = FieldAwareCalculator(base, contribution)
    combined_atoms = atoms.copy()
    combined_atoms.calc = combined
    combined_results = combined_atoms.get_properties(["energy", "forces", "stress"])
    for prop in ("energy", "forces", "stress"):
        expected = base.get_property(prop, combined_atoms) + contribution.get_property(
            prop,
            combined_atoms,
        )
        assert np.allclose(combined_results[prop], expected, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_ase_response_properties_match_pytorch(
    macefield_model_path, tmp_path
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, -0.02, 0.03])

    atoms_sym = atoms.copy()
    atoms_torch = atoms.copy()
    atoms_sym.calc = Symmetrix(json_path, dtype="float64")
    atoms_torch.calc = MACECalculator(
        model_paths=[str(macefield_model_path)],
        model_type="MACEField",
        head="mp-dielectric",
        device="cpu",
        default_dtype="float64",
    )

    atoms_torch.get_potential_energy()
    expected_polarization = atoms_torch.calc.results["polarization"]
    expected_becs = atoms_torch.calc.results["becs"]
    expected_polarizability = atoms_torch.calc.results["polarizability"]

    assert "polarization" in atoms_sym.calc.implemented_properties
    assert "becs" in atoms_sym.calc.implemented_properties
    assert "polarizability" in atoms_sym.calc.implemented_properties

    actual_polarization = atoms_sym.calc.get_property("polarization", atoms_sym)
    actual_becs = atoms_sym.calc.get_property("becs", atoms_sym)
    actual_polarizability = atoms_sym.calc.get_property("polarizability", atoms_sym)

    assert actual_polarization.shape == (3,)
    assert actual_becs.shape == (len(atoms), 9)
    assert actual_polarizability.shape == (9,)
    assert np.allclose(actual_polarization, expected_polarization, atol=1e-5)
    assert np.allclose(actual_becs, expected_becs, atol=5e-2)
    assert np.allclose(actual_polarizability, expected_polarizability, atol=5e-3)


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_compact_macefield_calculator_replaces_active_composition_cache(
    macefield_model_path,
    tmp_path,
):
    from symmetrix import symmetrix as native_symmetrix
    from symmetrix.extract_mace_data import extract_mace_data

    if not hasattr(native_symmetrix, "MACEKokkos"):
        pytest.skip("Symmetrix was built without Kokkos bindings.")

    json_path = tmp_path / "macefield-multicomposition.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 8, 12, 13],
                head="mp-dielectric",
            ),
            separators=(",", ":"),
        )
    )

    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    evaluator = native_symmetrix.MACEKokkos(str(json_path))
    evaluator.prepare_active_types(np.asarray([0, 3], dtype=np.int32))
    assert evaluator.active_atomic_numbers == [7, 13]

    structures = (
        (bulk("AlN", "wurtzite", a=3.112, c=4.982), [7, 13]),
        (bulk("MgO", "rocksalt", a=4.21), [8, 12]),
        (bulk("AlN", "wurtzite", a=3.112, c=4.982), [7, 13]),
    )
    calc = Symmetrix(json_path, dtype="float64")
    energies = []
    for atoms, expected_active in structures:
        atoms = atoms.copy()
        atoms.calc = calc
        energies.append(atoms.get_potential_energy())
        assert calc.evaluator.active_atomic_numbers == expected_active
    assert energies[0] == pytest.approx(energies[2], abs=1e-11)

    electric_field = np.array([0.001, -0.002, 0.003])
    response_calc = Symmetrix(json_path, dtype="float64")
    old_atoms = bulk("AlN", "rocksalt", a=4.05)
    new_atoms = bulk("MgO", "rocksalt", a=4.21)
    old_inputs = response_calc._mace_inputs(old_atoms)
    response_calc.evaluator.compute_node_energies_forces_field(
        *old_inputs[:7],
        electric_field,
    )
    new_inputs = response_calc._mace_inputs(new_atoms)
    response_calc.evaluator.compute_electric_field_hessian(
        *new_inputs[:7],
        electric_field,
    )
    switched_hessian = np.asarray(
        response_calc.evaluator.electric_field_hessian,
    ).copy()

    fresh_calc = Symmetrix(json_path, dtype="float64")
    fresh_inputs = fresh_calc._mace_inputs(new_atoms)
    fresh_calc.evaluator.compute_electric_field_hessian(
        *fresh_inputs[:7],
        electric_field,
    )
    assert np.allclose(
        switched_hessian,
        fresh_calc.evaluator.electric_field_hessian,
        rtol=1e-8,
        atol=2e-6,
    )

    same_composition_calc = Symmetrix(json_path, dtype="float64")
    baseline_atoms = bulk("AlN", "rocksalt", a=4.05)
    changed_atoms = baseline_atoms.copy()
    changed_atoms.positions[0, 0] += 0.05
    baseline_inputs = same_composition_calc._mace_inputs(baseline_atoms)
    same_composition_calc.evaluator.compute_node_energies_forces_field(
        *baseline_inputs[:7],
        electric_field,
    )
    changed_inputs = same_composition_calc._mace_inputs(changed_atoms)
    same_composition_calc.evaluator.compute_electric_field_hessian(
        *changed_inputs[:7],
        electric_field,
    )
    changed_hessian = np.asarray(
        same_composition_calc.evaluator.electric_field_hessian,
    ).copy()

    changed_fresh_calc = Symmetrix(json_path, dtype="float64")
    changed_fresh_inputs = changed_fresh_calc._mace_inputs(changed_atoms)
    changed_fresh_calc.evaluator.compute_electric_field_hessian(
        *changed_fresh_inputs[:7],
        electric_field,
    )
    assert np.allclose(
        changed_hessian,
        changed_fresh_calc.evaluator.electric_field_hessian,
        rtol=1e-8,
        atol=2e-6,
    )

    fresh_calc.evaluator.prepare_active_types(
        np.asarray([0, 1, 0, 1], dtype=np.int32)[::2],
    )
    assert fresh_calc.evaluator.active_atomic_numbers == [7]


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_node_energy_matches_pytorch(
    macefield_model_path, tmp_path
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, -0.02, 0.03])

    atoms_sym = atoms.copy()
    atoms_torch = atoms.copy()
    atoms_sym.calc = Symmetrix(json_path, dtype="float64")
    atoms_torch.calc = MACECalculator(
        model_paths=[str(macefield_model_path)],
        model_type="MACEField",
        head="mp-dielectric",
        device="cpu",
        default_dtype="float64",
    )

    atoms_sym.get_potential_energy()
    atoms_torch.get_potential_energy()

    assert "node_energy" in atoms_sym.calc.implemented_properties
    assert atoms_sym.calc.results["node_energy"].shape == (len(atoms),)
    assert np.allclose(
        atoms_sym.calc.results["energies"],
        atoms_torch.calc.results["energies"],
        atol=1e-5,
    )
    assert np.allclose(
        atoms_sym.calc.results["node_energy"],
        atoms_torch.calc.results["node_energy"],
        atol=1e-5,
    )


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_requires_graph_field(macefield_model_path, tmp_path):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.zeros((len(atoms), 3))
    atoms.calc = Symmetrix(json_path, dtype="float64")

    with pytest.raises(ValueError, match="graph-level electric_field"):
        atoms.get_potential_energy()


def test_macefield_native_json_accepts_singleton_graph_field(monkeypatch, tmp_path):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.electric_fields = []
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.electric_fields.append(np.asarray(electric_field, dtype=float).copy())
            self.node_energies = np.zeros(num_nodes)
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["electric_field"] = np.array([[0.01, -0.02, 0.03]])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    assert np.isfinite(atoms.get_potential_energy())
    assert np.allclose(evaluator.electric_fields[-1], np.array([0.01, -0.02, 0.03]))


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_keeps_response_properties_selective(
    macefield_model_path, tmp_path
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, -0.02, 0.03])
    atoms.calc = Symmetrix(json_path, dtype="float64")

    assert np.isfinite(atoms.get_potential_energy())
    assert "polarization" not in atoms.calc.results
    assert "becs" not in atoms.calc.results
    assert "polarizability" not in atoms.calc.results

    assert atoms.calc.get_property("polarization", atoms).shape == (3,)


def test_macefield_native_json_polarization_uses_single_native_field_call(
    monkeypatch, tmp_path
):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.calls = 0
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.calls += 1
            self.node_energies = np.zeros(num_nodes)
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    assert np.allclose(
        atoms.calc.get_property("polarization", atoms),
        -np.array([1.0, 2.0, 3.0]) / atoms.get_volume(),
    )
    assert evaluator.calls == 1


def test_macefield_native_json_polarizability_uses_native_field_hessian(
    monkeypatch, tmp_path
):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.calls = 0
            self.hessian_calls = 0
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []
            self.electric_field_hessian = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.calls += 1
            self.node_energies = np.zeros(num_nodes)
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

        def compute_electric_field_hessian(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.hessian_calls += 1
            self.electric_field_hessian = np.arange(9, dtype=float).reshape(3, 3)

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    expected = (
        -np.arange(9, dtype=float).reshape(3, 3)
        / atoms.get_volume()
        / atoms.calc._macefield_eps0
    ).reshape(9)
    assert np.allclose(atoms.calc.get_property("polarizability", atoms), expected)
    assert evaluator.calls == 1
    assert evaluator.hessian_calls == 1


def test_macefield_native_json_becs_use_native_force_field_derivative(
    monkeypatch, tmp_path
):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.calls = 0
            self.derivative_calls = 0
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []
            self.electric_field_force_derivative = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.calls += 1
            self.node_energies = np.zeros(num_nodes)
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

        def compute_electric_field_force_derivative(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.derivative_calls += 1
            self.electric_field_force_derivative = np.arange(
                3 * len(xyz), dtype=float
            ).reshape(3, -1, 3)

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    num_nodes, _, _, j_list, _, xyz, _, i_list = atoms.calc._mace_inputs(atoms)
    pair_derivative = np.arange(3 * xyz.size, dtype=float).reshape(3, -1, 3)[
        :, : len(i_list)
    ]
    expected = np.zeros((num_nodes, 3, 3))
    for field_component in range(3):
        for cartesian in range(3):
            expected[:, field_component, cartesian] = np.bincount(
                j_list,
                weights=pair_derivative[field_component, :, cartesian],
                minlength=num_nodes,
            ) - np.bincount(
                i_list,
                weights=pair_derivative[field_component, :, cartesian],
                minlength=num_nodes,
            )

    assert np.allclose(
        atoms.calc.get_property("becs", atoms), expected.reshape(num_nodes, 9)
    )
    assert evaluator.calls == 1
    assert evaluator.derivative_calls == 1


def test_macefield_native_json_cache_tracks_only_electric_field(monkeypatch, tmp_path):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.calls = 0
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            self.calls += 1
            field = np.asarray(electric_field, dtype=float)
            self.node_energies = np.full(num_nodes, field[0])
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

    class NonNumericMetadata:
        pass

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["spacegroup"] = NonNumericMetadata()
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    assert np.isfinite(atoms.get_potential_energy())
    assert np.isfinite(atoms.get_forces()).all()
    assert evaluator.calls == 1

    atoms.info["spacegroup"] = NonNumericMetadata()
    assert np.isfinite(atoms.get_forces()).all()
    assert evaluator.calls == 1

    atoms.info["electric_field"][0] = 0.02
    assert np.isfinite(atoms.get_potential_energy())
    assert evaluator.calls == 2


def test_macefield_native_json_calculator_electric_field_override(
    monkeypatch, tmp_path
):
    class DummyFieldEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self):
            self.electric_fields = []
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []

        def compute_node_energies_forces_field(
            self,
            num_nodes,
            node_types,
            num_neigh,
            neigh_indices,
            neigh_types,
            xyz,
            r,
            electric_field,
        ):
            field = np.asarray(electric_field, dtype=float)
            self.electric_fields.append(field.copy())
            self.node_energies = np.full(num_nodes, field[2])
            self.node_forces = np.zeros_like(np.asarray(xyz, dtype=float))
            self.electric_field_adj = np.array([1.0, 2.0, 3.0])

    evaluator = DummyFieldEvaluator()
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos", lambda filename, head="": evaluator
    )

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    atoms = Atoms(
        "AlN",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    atoms.calc.electric_field = [0.0, 0.0, 0.02]
    energy_override = atoms.get_potential_energy()

    atoms.calc.electric_field = [0.0, 0.0, 0.03]
    energy_updated = atoms.get_potential_energy()

    assert np.isclose(energy_override, 0.04)
    assert np.isclose(energy_updated, 0.06)
    assert np.allclose(evaluator.electric_fields, [[0.0, 0.0, 0.02], [0.0, 0.0, 0.03]])


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_uses_the_field_path(macefield_model_path, tmp_path):
    from symmetrix import symmetrix as native_symmetrix
    from symmetrix.extract_mace_data import extract_mace_data

    if not hasattr(native_symmetrix, "MACEKokkos"):
        pytest.skip("Symmetrix was built without Kokkos bindings.")

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.info["electric_field"] = np.array([0.01, 0.0, 0.0])
    atoms.calc = Symmetrix(json_path, dtype="float64")

    assert "polarization" in atoms.calc.implemented_properties
    assert np.isfinite(atoms.get_potential_energy())
    assert atoms.calc.get_property("polarization", atoms).shape == (3,)


def test_macefield_json_with_kokkos_requested_constructs_kokkos_evaluator(
    monkeypatch, tmp_path
):
    class DummyKokkosEvaluator:
        has_field_coupling = True
        r_cut = 3.0
        atomic_numbers = [7, 13]
        atomic_energies = np.array([0.0, 0.0])

        def __init__(self, filename, head=""):
            assert head == ""
            self.filename = filename
            self.node_energies = []
            self.node_forces = []
            self.electric_field_adj = []

    constructed = []

    def fake_init_kokkos():
        constructed.append("init")

    def fake_mace_kokkos(filename, head=""):
        assert head == ""
        constructed.append("kokkos")
        return DummyKokkosEvaluator(filename)

    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix._kokkos_is_initialized", lambda: False
    )
    monkeypatch.setattr("symmetrix.calculator.symmetrix._init_kokkos", fake_init_kokkos)
    monkeypatch.setattr("symmetrix.calculator.symmetrix.MACEKokkos", fake_mace_kokkos)

    json_path = tmp_path / "macefield.json"
    json_path.write_text(json.dumps({"has_field_coupling": True}))

    calc = Symmetrix(
        json_path,
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    assert constructed == ["init", "kokkos"]
    assert isinstance(calc.evaluator, DummyKokkosEvaluator)
    assert "polarization" in calc.implemented_properties


@pytest.mark.skipif(not mace_field_available, reason="mace-field is not available")
def test_macefield_native_json_electric_field_changes_cached_results(
    macefield_model_path, tmp_path
):
    from symmetrix.extract_mace_data import extract_mace_data

    json_path = tmp_path / "macefield.json"
    json_path.write_text(
        json.dumps(
            extract_mace_data(
                macefield_model_path,
                species=[7, 13],
                head="mp-dielectric",
            )
        )
    )

    atoms = bulk("AlN", "wurtzite", a=3.112, c=4.982)
    atoms.calc = Symmetrix(json_path, dtype="float64")

    atoms.info["electric_field"] = np.array([0.0, 0.0, 0.0])
    energy_zero = atoms.get_potential_energy()
    forces_zero = atoms.get_forces()

    atoms.info["electric_field"][0] = 0.01
    energy_field = atoms.get_potential_energy()
    forces_field = atoms.get_forces()

    assert not np.isclose(energy_zero, energy_field, rtol=0.0, atol=1e-8)
    assert not np.allclose(forces_zero, forces_field)


@pytest.mark.skipif(mace is None, reason="mace-torch is not available")
def test_plain_mace_model_uses_native_symmetrix_path(monkeypatch, tmp_path):
    class PlainTorchModel:
        pass

    class DummyEvaluator:
        r_cut = 3.0

    def fake_torch_load(*args, **kwargs):
        return PlainTorchModel()

    monkeypatch.setattr("torch.load", fake_torch_load)
    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix.MACEKokkos",
        lambda filename, head="": DummyEvaluator(),
    )

    calc = Symmetrix(
        tmp_path / "plain.model",
        dtype="float64",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )

    assert calc.evaluator.r_cut == 3.0
    assert calc.implemented_properties == [
        "energy",
        "free_energy",
        "energies",
        "forces",
        "stress",
    ]


@pytest.mark.skipif(mace is None, reason="mace-torch is not available")
def test_unloadable_torch_model_preserves_load_error(monkeypatch, tmp_path):
    def fake_native_loader(filename, head=""):
        assert head == ""
        raise RuntimeError("[json.exception.parse_error.101] not native json")

    def fake_torch_load(*args, **kwargs):
        raise ValueError("checkpoint cannot be unpickled")

    monkeypatch.setattr("symmetrix.calculator.symmetrix.MACEKokkos", fake_native_loader)
    monkeypatch.setattr("torch.load", fake_torch_load)

    with pytest.raises(ValueError, match="checkpoint cannot be unpickled"):
        Symmetrix(tmp_path / "broken.model")


def test_native_schema_error_is_not_treated_as_checkpoint(monkeypatch, tmp_path):
    def fake_native_loader(filename, head=""):
        assert head == ""
        raise RuntimeError("[json.exception.type_error.302] invalid model schema")

    def fake_metadata(filename):
        raise RuntimeError("[json.exception.parse_error.101] metadata probe")

    def fail_checkpoint_load(*args, **kwargs):
        pytest.fail(
            "native JSON schema errors must not fall through to checkpoint loading"
        )

    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix._model_metadata",
        fake_metadata,
    )
    monkeypatch.setattr("symmetrix.calculator.symmetrix.MACEKokkos", fake_native_loader)
    monkeypatch.setattr(
        Symmetrix, "_raise_if_macefield_checkpoint", fail_checkpoint_load
    )

    with pytest.raises(RuntimeError, match="type_error.302"):
        Symmetrix(
            tmp_path / "invalid-extensionless-json",
            dtype="float64",
        )


def test_metadata_schema_error_is_not_suppressed(monkeypatch, tmp_path):
    def fake_metadata(filename):
        raise RuntimeError("[json.exception.type_error.302] invalid metadata")

    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix._model_metadata",
        fake_metadata,
    )

    with pytest.raises(RuntimeError, match="type_error.302"):
        Symmetrix(tmp_path / "invalid-extensionless-json")


def test_missing_kokkos_does_not_load_extensionless_checkpoint(monkeypatch, tmp_path):
    def fake_metadata(filename):
        raise RuntimeError("[json.exception.parse_error.101] checkpoint")

    def fail_checkpoint_load(*args, **kwargs):
        pytest.fail("model loading must not precede the missing-Kokkos error")

    monkeypatch.setattr(
        "symmetrix.calculator.symmetrix._model_metadata",
        fake_metadata,
    )
    monkeypatch.delattr("symmetrix.calculator.symmetrix.MACEKokkos")
    monkeypatch.setattr(
        Symmetrix, "_raise_if_macefield_checkpoint", fail_checkpoint_load
    )

    with pytest.raises(RuntimeError, match="built without Kokkos support"):
        Symmetrix(tmp_path / "extensionless-checkpoint")


def do_grad_test(atoms, calc, check, ax=None, label=None, plot_factor=1.0):
    atoms = atoms.copy()
    atoms.calc = calc

    F0 = atoms.get_forces()
    S0 = atoms.get_stress()
    p0 = atoms.positions.copy()
    c0 = atoms.cell.copy()
    V0 = atoms.get_volume()
    rng = np.random.default_rng(12491)
    position_direction = rng.normal(size=p0.shape)
    position_direction -= np.mean(position_direction, axis=0, keepdims=True)
    position_direction /= np.linalg.norm(position_direction)
    strain_direction = rng.normal(size=(3, 3))
    strain_direction = 0.5 * (strain_direction + strain_direction.T)
    strain_direction /= np.linalg.norm(strain_direction)

    force_expected = float(np.vdot(F0, position_direction))
    stress_tensor = np.array(
        [
            [S0[0], S0[5], S0[4]],
            [S0[5], S0[1], S0[3]],
            [S0[4], S0[3], S0[2]],
        ]
    )
    stress_expected = float(np.vdot(stress_tensor, strain_direction))
    force_errors = []
    stress_errors = []
    for dx in (1.0e-3, 5.0e-4):
        atoms.cell = c0
        atoms.positions = p0 + dx * position_direction
        energy_plus = atoms.get_potential_energy()
        atoms.positions = p0 - dx * position_direction
        energy_minus = atoms.get_potential_energy()
        force_fd = -(energy_plus - energy_minus) / (2.0 * dx)
        force_errors.append(abs(force_fd - force_expected))

        atoms.positions = p0
        atoms.cell = c0
        atoms.set_cell(c0 @ (np.eye(3) + dx * strain_direction), True)
        energy_plus = atoms.get_potential_energy()
        atoms.positions = p0
        atoms.cell = c0
        atoms.set_cell(c0 @ (np.eye(3) - dx * strain_direction), True)
        energy_minus = atoms.get_potential_energy()
        stress_fd = (energy_plus - energy_minus) / (2.0 * dx) / V0
        stress_errors.append(abs(stress_fd - stress_expected))

    if ax is not None:
        ax.loglog(
            [1.0e-3, 5.0e-4],
            np.asarray(force_errors) * plot_factor,
            "-",
            label=label,
        )

    if check:
        force_tolerance = 2.0e-6 + 2.0e-4 * abs(force_expected)
        stress_tolerance = 2.0e-7 + 2.0e-4 * abs(stress_expected)
        assert max(force_errors) <= force_tolerance
        assert max(stress_errors) <= stress_tolerance
