"""Alchemical weights on the native MH0 staged route.

The weights reach the staged packet through the evaluator-level seam
(``enable_foundation_pipeline`` plus ``_set_alchemical_weights``); the
calculator's staged selection is admitted by a later track.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _prevalidate_model_projection,
    _water_atoms,
    _wide_dimer_atoms,
    enable_foundation_pipeline,
)
from symmetrix import symmetrix as native
from symmetrix.neighbor_graph import build_host_neighbor_graph

RESULT_FIELDS = ("node_energies", "atom_forces", "stress")
# Candidate pairs beyond this skin stay in the candidate graph as inactive
# edges, so the compact active count is strictly below the candidate count.
SKIN = 0.4


@pytest.fixture(scope="module")
def staged_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("staged-alchemical-model") / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


@pytest.fixture
def staged(staged_model_path):
    # The calculator, never the evaluator: pytest keeps fixture arguments for
    # the whole session, and a yielded evaluator would outlive its owner.
    calculator = _calculator(staged_model_path)
    try:
        yield calculator
    finally:
        calculator.evaluator = None
        gc.collect()


def _prepare_skin_graph(evaluator, atoms, skin=SKIN):
    """Prepare the candidate graph at ``r_cut + skin``."""

    graph = build_host_neighbor_graph(atoms, evaluator.r_cut + skin)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    evaluator._prepare_factorized_graph(
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
    )
    return graph


def _cursor(evaluator, graph, atoms):
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    return native._make_foundation_pipeline_cursor(
        evaluator,
        np.ascontiguousarray(xyz.reshape(-1), dtype=np.float64),
        np.ascontiguousarray(np.linalg.norm(xyz, axis=1), dtype=np.float64),
        None,
    )


def _set_weights(evaluator, node_weights, edge_weights):
    evaluator._set_alchemical_weights(
        evaluator.factorized_graph_generation,
        np.ascontiguousarray(node_weights, dtype=np.float64),
        np.ascontiguousarray(edge_weights, dtype=np.float64),
    )


def _run(evaluator, graph, atoms):
    """Run the staged cursor to completion and return copied results."""

    cursor = _cursor(evaluator, graph, atoms)
    cursor.run_all()
    result = cursor.reduce_results(float(atoms.get_volume()))
    return {name: np.array(result[name], copy=True) for name in RESULT_FIELDS}


# --- Task 1: packet weight fields -------------------------------------------


def test_unweighted_packet_has_null_weight_fields(staged):
    staged = staged.evaluator
    atoms = _water_atoms()
    graph = _prepare_skin_graph(staged, atoms)
    cursor = _cursor(staged, graph, atoms)
    cursor.run_until("active_stream")
    fields = cursor.state_view()["fields"]
    for name in ("edge_weights", "node_weights"):
        assert name in fields, name
        assert fields[name]["valid"] is False
        with pytest.raises(ValueError, match=name):
            cursor._state_field(name)


def test_weight_fields_are_aligned_to_compact_active_edges(staged):
    staged = staged.evaluator
    atoms = _wide_dimer_atoms()
    graph = _prepare_skin_graph(staged, atoms)
    candidates = len(graph.sources)
    # Distinct weights per original edge and per node expose any misalignment.
    edge_weights = 0.05 + 0.01 * np.arange(candidates)
    node_weights = 0.5 + 0.25 * np.arange(len(atoms))
    _set_weights(staged, node_weights, edge_weights)
    cursor = _cursor(staged, graph, atoms)
    cursor.run_until("active_stream")
    fields = cursor.state_view()["fields"]
    assert fields["edge_weights"]["valid"] is True
    active = int(fields["edge_weights"]["active_elements"])
    assert 0 < active < candidates
    original = np.asarray(cursor._state_field("original_edges"))
    compact = np.asarray(cursor._state_field("edge_weights"))
    np.testing.assert_array_equal(compact[:active], edge_weights[original[:active]])
    row_to_node = np.asarray(cursor._state_field("row_to_node"))
    np.testing.assert_array_equal(
        np.asarray(cursor._state_field("node_weights")), node_weights[row_to_node]
    )


# The device route reduces forces and stress in a run-dependent order: on an
# RTX 5090, 4 to 17 of 20 unweighted evaluations of planar water differ from
# the first in the last float32 bits of the symmetry-zero components (at most
# 2.3e-16 eV/A and 7.0e-20 eV/A^3) while node energies stay bitwise stable.
# All-ones weights must stay inside the route's own noise there, measured on
# the same graph and never taken below four float32 units of the largest
# component; the host route is compared bitwise.
DEVICE_REPEATS = 8
DEVICE_ULP_FLOOR = 4 * np.finfo(np.float32).eps


def test_all_ones_weights_match_unweighted_bitwise(staged):
    staged = staged.evaluator
    atoms = _water_atoms()
    graph = _prepare_skin_graph(staged, atoms)
    unweighted = _run(staged, graph, atoms)
    device = native._kokkos_default_execution_space() in ("Cuda", "HIP")
    repeats = (
        [_run(staged, graph, atoms) for _ in range(DEVICE_REPEATS)] if device else []
    )
    _set_weights(staged, np.ones(len(atoms)), np.ones(len(graph.sources)))
    weighted = _run(staged, graph, atoms)
    for name in RESULT_FIELDS:
        reference = unweighted[name]
        if not device:
            np.testing.assert_array_equal(weighted[name], reference, err_msg=name)
            continue
        spread = max(
            (
                float(np.abs(np.asarray(run[name], dtype=np.float64) - reference).max())
                for run in repeats
            ),
            default=0.0,
        )
        tolerance = max(spread, DEVICE_ULP_FLOOR * float(np.abs(reference).max()))
        np.testing.assert_allclose(
            weighted[name], reference, rtol=0.0, atol=tolerance, err_msg=name
        )


# --- Task 2: weighted native producers --------------------------------------


class _StagedCalculators:
    """Owns the staged calculators of one test and releases their evaluators."""

    def __init__(self):
        self.calculators = []

    def build(self, model_path, **kwargs):
        """Whole-module construction with the native staged bundle installed."""

        from symmetrix import Symmetrix

        _prevalidate_model_projection(json.loads(Path(model_path).read_text()))
        calculator = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            _defer_direct_jit=True,
            **kwargs,
        )
        calculator.jit_operator_modules["foundation_pipeline"] = (
            enable_foundation_pipeline(calculator, model_path)
        )
        calculator.configure_direct_jit()
        self.calculators.append(calculator)
        return calculator

    def close(self):
        for calculator in self.calculators:
            calculator.evaluator = None
        self.calculators = []
        gc.collect()


@pytest.fixture
def staged_calculators():
    calculators = _StagedCalculators()
    try:
        yield calculators
    finally:
        calculators.close()


def _zeroed(values):
    """Same nested shape as ``values`` with every leaf set to 0.0."""

    if isinstance(values, list):
        return [_zeroed(value) for value in values]
    return 0.0


def _zbl_only_model(staged_model_path, target):
    """The staged capture model with both MACE readouts removed.

    With zero readout weights the MACE energy and every adjoint seed vanish,
    so node energies, forces, and stress come from ZBL alone.
    """

    model = json.loads(staged_model_path.read_text())
    model["readout_1_weights"] = _zeroed(model["readout_1_weights"])
    model["readout_2_weights_2"] = _zeroed(model["readout_2_weights_2"])
    target.write_text(json.dumps(model, separators=(",", ":")))
    return target


F32_ATOL = 1e-4


def test_staged_zbl_counts_weighted_concrete_edges(
    staged_model_path, tmp_path, staged_calculators
):
    """ZBL scales energy by the edge weight and force by node x edge weight.

    The node-weight scaling of the complete node energy belongs to the
    readout stage, so only rows whose node weight is one are compared.
    """

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _zbl_only_model(staged_model_path, tmp_path / "staged-zbl-only.json")
    # Beyond the 2.0 A ZBL range but inside the 4.5 A MACE cutoff: the MACE
    # part must vanish, or the comparison below would not isolate ZBL.
    apart = _water_atoms()
    apart.positions[:] = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    apart.calc = staged_calculators.build(model_path)
    assert apart.get_potential_energy() == pytest.approx(0.0, abs=1e-6)

    # Atom 0 is an O/H mixture; its two O-H pairs are the ZBL-bearing edges.
    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[1.0, 0.0])
    mixed = _water_atoms()
    calculator = staged_calculators.build(model_path, alchemical=config)
    mixed.calc = calculator
    for weights, atomic_number in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        config.set_weights(weights)
        pure = _water_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = staged_calculators.build(model_path)
        mixed.get_potential_energy()
        pure.get_potential_energy()
        topology = calculator._alchemical_topology
        node_weights, _ = topology.resolve_weights(config.weights)
        owners = np.asarray(topology.node_to_original_atom)
        kept = np.flatnonzero(np.asarray(node_weights) == 1.0)
        # At an endpoint every atom owns exactly one unit-weight node.
        assert sorted(owners[kept].tolist()) == list(range(len(mixed)))
        staged_rows = np.array(calculator.evaluator.node_energies, copy=True)
        pure_rows = np.array(pure.calc.evaluator.node_energies, copy=True)
        for node in kept:
            np.testing.assert_allclose(
                staged_rows[node], pure_rows[owners[node]], rtol=0, atol=F32_ATOL
            )
        np.testing.assert_allclose(
            mixed.get_forces(), pure.get_forces(), rtol=0, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            mixed.get_stress(), pure.get_stress(), rtol=0, atol=F32_ATOL
        )
    evaluator = calculator.evaluator
    assert evaluator.alchemical_weights_active
    assert evaluator.foundation_pipeline_report["ready"] == "true"
    assert evaluator.factorized_fallback_evaluation_count == 0


def _scaled_model(
    staged_model_path,
    target,
    *,
    a0,
    a1,
    zbl,
    radial_scale=1.0,
    hidden_scale=1.0,
    linear_readout=0.0,
):
    """The staged capture model with density scaling on the named layers.

    The frozen OMAT model shows the density-network format: one linear
    layer from the compact radial basis to a single output. The stock
    model's MACE energy is about 1e-7 eV at water; the three scale
    arguments give a derivative test a signal (radial network weights, the
    hidden readout table, and a linear readout of the first interaction).
    """

    model = json.loads(staged_model_path.read_text())
    basis = len(model["compact_radial"]["basis"]["weights"])
    networks = model["compact_radial"]["networks"]
    for name in ("R0", "R1"):
        networks[name]["weights"] = [
            [radial_scale * value for value in row] for row in networks[name]["weights"]
        ]
    for name, scaled in (("A0", a0), ("A1", a1)):
        model[f"{name}_scaled"] = scaled
        if scaled:
            networks[name] = {
                "activation": "silu",
                "activation_scale": 1.0,
                "postprocess": "tanh-square",
                "shape": [basis, 1],
                "weights": [[0.1 * (1 + (index * 7) % 11) for index in range(basis)]],
            }
    model["has_zbl"] = zbl
    channels = model["num_channels"]
    if linear_readout:
        model["readout_1_weights"] = [
            linear_readout * (1 + channel % 5) for channel in range(channels)
        ]
    model["readout_2_weights_1"] = [
        hidden_scale * value for value in model["readout_2_weights_1"]
    ]
    target.write_text(json.dumps(model, separators=(",", ":")))
    return target


def _expanded_water():
    """Water whose atom 0 keeps one node per slot (O first), then the atoms."""

    atoms = _water_atoms()
    return Atoms(
        "OH3",
        positions=[atoms.positions[0], *atoms.positions],
        cell=atoms.cell,
        pbc=True,
    )


def _slot_weights(node_slots, weights, graph):
    """Node and edge weights of the expanded water for slot ``weights``.

    Edge slots follow AlchemicalTopology.resolve_weights: a physical
    receiver takes its source's slot weight, while the edges a slot node
    receives stay at one.
    """

    padded = np.concatenate(([1.0], weights))
    receivers = np.asarray(graph.receivers)
    sources = np.asarray(graph.sources)
    edge_slots = np.where(node_slots[receivers] < 0, node_slots[sources], -1)
    return padded[node_slots + 1], padded[edge_slots + 1]


def _inverse_density_by_node(evaluator, graph, atoms):
    """``inverse_density0`` once the active stream exists (written per node)."""

    cursor = _cursor(evaluator, graph, atoms)
    cursor.run_until("active_stream")
    return np.array(cursor._state_field("inverse_density0"), copy=True)


def test_staged_a0_density_counts_weighted_physical_sources(
    staged_model_path, tmp_path, staged_calculators
):
    """The A0 density sums spline values over weighted sources only.

    Atom 0 is an O/H mixture. At an endpoint its zero-weight node is not a
    density source for the physical atoms, so every node equals the pure
    system of the species it keeps there. The endpoint energy waits for the
    readout's node-weight scaling, so the density producer is observed
    through the cursor.
    """

    model_path = _scaled_model(
        staged_model_path,
        tmp_path / "staged-a0-only.json",
        a0=True,
        a1=False,
        zbl=False,
    )
    node_slots = np.array([0, 1, -1, -1])
    expanded = _expanded_water()
    pure = {}
    for atomic_number in (8, 1):
        reference = _water_atoms()
        reference.numbers[0] = atomic_number
        reference.calc = staged_calculators.build(model_path)
        graph = _prepare_skin_graph(reference.calc.evaluator, reference)
        pure[atomic_number] = _inverse_density_by_node(
            reference.calc.evaluator, graph, reference
        )
        # A scaled fixture whose density never leaves one proves nothing.
        assert np.all(pure[atomic_number] < 0.999)
    evaluator = staged_calculators.build(model_path).evaluator
    graph = _prepare_skin_graph(evaluator, expanded)
    for weights, kept in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        _set_weights(evaluator, *_slot_weights(node_slots, weights, graph))
        inverse = _inverse_density_by_node(evaluator, graph, expanded)
        assert inverse.shape == node_slots.shape
        for node, species in enumerate([8, 1, kept, kept]):
            np.testing.assert_allclose(
                inverse[node],
                pure[species][[0, 0, 1, 2][node]],
                rtol=1e-5,
                atol=0,
                err_msg=f"weights {weights}, node {node}",
            )
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


def _assert_mixed_coordinate_and_strain_derivatives(atoms, *, force_atol, stress_atol):
    forces = atoms.get_forces().copy()
    stress = atoms.get_stress().copy()
    volume = atoms.get_volume()
    # A millistrain step keeps the FP32 difference quotients (below 1e-5
    # eV/A and 1e-8 eV/A^3 on the scaled fixture) under the tolerances.
    step = 1e-3
    for atom, axis in [(0, 0), (1, 1), (2, 2)]:
        original = atoms.positions[atom, axis]
        atoms.positions[atom, axis] = original + step
        plus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original - step
        minus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original
        assert forces[atom, axis] == pytest.approx(
            -(plus - minus) / (2 * step), abs=force_atol
        )
    cell = atoms.cell.copy()
    for axis in range(3):
        plus_cell, minus_cell = cell.copy(), cell.copy()
        plus_cell[:, axis] *= 1 + step
        minus_cell[:, axis] *= 1 - step
        atoms.set_cell(plus_cell, scale_atoms=True)
        plus = atoms.get_potential_energy()
        atoms.set_cell(minus_cell, scale_atoms=True)
        minus = atoms.get_potential_energy()
        atoms.set_cell(cell, scale_atoms=True)
        assert stress[axis] == pytest.approx(
            (plus - minus) / (2 * step * volume), abs=stress_atol
        )


def _assert_scaled_density_mixed_derivatives(
    staged_model_path, tmp_path, staged_calculators, *, scaled
):
    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _scaled_model(
        staged_model_path,
        tmp_path / f"staged-{scaled}-only.json",
        a0=scaled == "a0",
        a1=scaled == "a1",
        zbl=False,
        radial_scale=15.0,
        hidden_scale=30.0,
        linear_readout=0.05,
    )
    atoms = _water_atoms()
    atoms.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    # A signal four orders of magnitude above the finite-difference noise.
    assert np.abs(atoms.get_forces()).max() > 0.1
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=4e-5, stress_atol=3e-8
    )
    evaluator = atoms.calc.evaluator
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


def test_staged_a0_density_mixed_derivatives_match_finite_difference(
    staged_model_path, tmp_path, staged_calculators
):
    """Under interior weights the staged A0 forces and stress are the exact
    coordinate and strain derivatives of the staged energy: the density
    fill and its native reverse term carry one edge weight."""

    _assert_scaled_density_mixed_derivatives(
        staged_model_path, tmp_path, staged_calculators, scaled="a0"
    )


def test_staged_a1_density_mixed_derivatives_match_finite_difference(
    staged_model_path, tmp_path, staged_calculators
):
    """The A1 counterpart: one edge weight in the fill and the reverse."""

    _assert_scaled_density_mixed_derivatives(
        staged_model_path, tmp_path, staged_calculators, scaled="a1"
    )


# --- Task 3: stage bodies read the weights ----------------------------------


def _readout_state(evaluator, graph, atoms):
    """Node energies and both readout seeds once the readout has run."""

    cursor = _cursor(evaluator, graph, atoms)
    cursor.run_until("readout")
    fields = cursor.state_view()["fields"]
    assert fields["m1_adj"]["valid"] and fields["m0_scalar_adj"]["valid"]
    row_to_node = np.asarray(cursor._state_field("row_to_node"))
    seeds = []
    for name in ("m1_adj", "m0_scalar_adj"):
        flat = np.array(cursor._state_field(name), copy=True)
        assert flat.size % row_to_node.size == 0
        seeds.append(flat.reshape(row_to_node.size, -1))
    energies = np.array(cursor._state_field("node_energies"), copy=True)
    return energies, *seeds, row_to_node


def test_staged_readout_scales_node_energy_and_seeds_by_node_weight(
    staged_model_path, tmp_path, staged_calculators
):
    """The readout scales a node's complete energy and both adjoint seeds by
    its node weight, as whole-module compute_readout_2 does.

    Densities and ZBL are off and the edge weights stay at one, so the
    forward fields are the unweighted ones and every row is exactly its
    unweighted value times its weight.
    """

    model_path = _scaled_model(
        staged_model_path,
        tmp_path / "staged-readout.json",
        a0=False,
        a1=False,
        zbl=False,
        radial_scale=15.0,
        hidden_scale=30.0,
        linear_readout=0.05,
    )
    node_slots = np.array([0, 1, -1, -1])
    expanded = _expanded_water()
    evaluator = staged_calculators.build(model_path).evaluator
    graph = _prepare_skin_graph(evaluator, expanded)
    energies, m1_adj, scalar_adj, row_to_node = _readout_state(
        evaluator, graph, expanded
    )
    # A fixture without a readout signal proves nothing.
    assert np.abs(energies).max() > 1e-3
    assert np.abs(m1_adj).max() > 1e-3
    assert np.abs(scalar_adj).max() > 1e-3
    for weights in ([1.0, 0.0], [0.35, 0.65]):
        # Edge weights stay at one: only the readout then scales.
        padded = np.concatenate(([1.0], weights))
        node_weights = padded[node_slots + 1]
        _set_weights(evaluator, node_weights, np.ones(len(graph.sources)))
        weighted, weighted_m1, weighted_scalar, _ = _readout_state(
            evaluator, graph, expanded
        )
        for node, weight in enumerate(node_weights):
            np.testing.assert_allclose(
                weighted[node], weight * energies[node], rtol=1e-5, atol=0
            )
            if weight == 0.0:
                assert weighted[node] == 0.0
        rows_weight = node_weights[row_to_node]
        for unweighted, observed in (
            (m1_adj, weighted_m1),
            (scalar_adj, weighted_scalar),
        ):
            np.testing.assert_allclose(
                observed, rows_weight[:, None] * unweighted, rtol=1e-5, atol=1e-7
            )
            assert np.all(observed[rows_weight == 0.0] == 0.0)
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


def _phi0_blocks(evaluator, graph, atoms):
    """``phi0`` after ``r0_forward`` as ``(node, lm, species) -> basis``.

    phi0 holds one block per degree l, then rows, m, species, and basis
    lanes (16 lm and 64 lanes for this model); the active species are the
    types present in the graph.
    """

    cursor = _cursor(evaluator, graph, atoms)
    cursor.run_until("r0_forward")
    assert cursor.state_view()["fields"]["phi0"]["valid"]
    row_to_node = np.asarray(cursor._state_field("row_to_node"))
    phi0 = np.asarray(cursor._state_field("phi0"))
    nodes = row_to_node.size
    active = len({int(number) for number in atoms.numbers})
    basis = phi0.size // (16 * nodes * active)
    assert basis * 16 * nodes * active == phi0.size
    blocks = {}
    for row in range(nodes):
        for lm in range(16):
            ell = 0
            while (ell + 1) * (ell + 1) <= lm:
                ell += 1
            for species in range(active):
                base = (
                    ell * ell * nodes * active * basis
                    + ((row * (2 * ell + 1) + lm - ell * ell) * active + species)
                    * basis
                )
                blocks[int(row_to_node[row]), lm, species] = phi0[base : base + basis]
    return blocks


def test_staged_r0_forward_scales_edges_by_edge_weight(
    staged_model_path, staged_calculators
):
    """Each edge's R0 contribution carries the edge weight.

    Atom 0 is an O/H mixture. At an endpoint its zero-weight node is no R0
    source for the physical atoms while the edges it receives stay at one,
    so every node's phi0 equals the pure system's of the species it keeps
    there: a zero-weight edge adds exactly zero.
    """

    from symmetrix.batch import uses_ase_neighbor_list

    node_slots = np.array([0, 1, -1, -1])
    expanded = _expanded_water()
    pure = {}
    for atomic_number in (8, 1):
        reference = _water_atoms()
        reference.numbers[0] = atomic_number
        reference.calc = staged_calculators.build(staged_model_path)
        graph = _prepare_skin_graph(reference.calc.evaluator, reference)
        pure[atomic_number] = _phi0_blocks(reference.calc.evaluator, graph, reference)
        # A fixture without an R0 signal proves nothing.
        signal = max(np.abs(block).max() for block in pure[atomic_number].values())
        assert signal > 1e-6
    ase_fallback = uses_ase_neighbor_list()
    evaluator = staged_calculators.build(staged_model_path).evaluator
    graph = _prepare_skin_graph(evaluator, expanded)
    for weights, kept in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        _set_weights(evaluator, *_slot_weights(node_slots, weights, graph))
        mixed = _phi0_blocks(evaluator, graph, expanded)
        for node, species in enumerate([8, 1, kept, kept]):
            owner = [0, 0, 1, 2][node]
            peak = max(np.abs(block).max() for block in pure[species].values())
            for key, block in pure[species].items():
                if key[0] != owner:
                    continue
                message = f"weights {weights}, node {node}, lm {key[1]}"
                if ase_fallback:
                    # Without matscipy, ASE's neighbor list can emit the two H
                    # edges of expanded node 1 in reverse order, shifting the
                    # two-step FMA accumulation by up to 2 float32 ULPs.
                    np.testing.assert_allclose(
                        mixed[node, key[1], key[2]],
                        block,
                        rtol=0.0,
                        atol=2 * np.finfo(np.float32).eps * peak,
                        err_msg=message,
                    )
                else:
                    np.testing.assert_array_equal(
                        mixed[node, key[1], key[2]],
                        block,
                        err_msg=message,
                    )
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


def test_staged_r0_mixed_derivatives_match_finite_difference(
    staged_model_path, tmp_path, staged_calculators
):
    """Under interior weights the staged forces and stress are the exact
    derivatives of the staged energy once the R0 forward output and its
    reverse each carry the edge weight."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _scaled_model(
        staged_model_path,
        tmp_path / "staged-plain.json",
        a0=False,
        a1=False,
        zbl=False,
        radial_scale=15.0,
        hidden_scale=30.0,
        linear_readout=0.05,
    )
    atoms = _water_atoms()
    atoms.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    assert np.abs(atoms.get_forces()).max() > 0.1
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=4e-5, stress_atol=3e-8
    )
    evaluator = atoms.calc.evaluator
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


# --- Task 3: R1 edge weights, whole-system observables -----------------------


# Same-route FP32 comparison (staged against staged).
F32_OBSERVABLE_ATOL = 1e-4


def _strong_model(staged_model_path, target, *, a0=False, a1=False):
    return _scaled_model(
        staged_model_path,
        target,
        a0=a0,
        a1=a1,
        zbl=False,
        radial_scale=15.0,
        hidden_scale=30.0,
        linear_readout=0.05,
    )


def _assert_observables_match(left, right, *, atol, force_atol=None, stress_atol=None):
    force_atol = atol if force_atol is None else force_atol
    stress_atol = atol if stress_atol is None else stress_atol
    assert left.get_potential_energy() == pytest.approx(
        right.get_potential_energy(), abs=atol
    )
    np.testing.assert_allclose(
        left.get_potential_energies(), right.get_potential_energies(), rtol=0, atol=atol
    )
    np.testing.assert_allclose(
        left.get_forces(), right.get_forces(), rtol=0, atol=force_atol
    )
    np.testing.assert_allclose(
        left.get_stress(), right.get_stress(), rtol=0, atol=stress_atol
    )


def test_staged_a1_density_counts_weighted_physical_sources(
    staged_model_path, tmp_path, staged_calculators
):
    """At an endpoint the mixture keeps exactly the pure species' observables.

    The A1-scaled model gives the R1 stage a density that depends on the
    edge weights, so the endpoint equality fails while any R1 family reads
    its edges unweighted."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _strong_model(
        staged_model_path, tmp_path / "staged-a1-only.json", a1=True
    )
    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[1.0, 0.0])
    mixed = _water_atoms()
    calculator = staged_calculators.build(model_path, alchemical=config)
    mixed.calc = calculator
    for weights, atomic_number in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        config.set_weights(weights)
        pure = _water_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = staged_calculators.build(model_path)
        _assert_observables_match(mixed, pure, atol=F32_OBSERVABLE_ATOL)
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0


def test_staged_isolated_mixed_atoms_have_weighted_atomic_energies(
    staged_model_path, tmp_path, staged_calculators
):
    """Far apart, the mixture atom weighs its two atomic energies."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _strong_model(staged_model_path, tmp_path / "staged-atomic.json")
    model = json.loads(model_path.read_text())
    # atomic_numbers are (1, 8): H then O.
    model["atomic_energies"] = [0.03, -0.6]
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    atoms = _water_atoms()
    atoms.set_cell([40.0, 40.0, 40.0])
    atoms.positions[:] = [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]]
    atoms.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    np.testing.assert_allclose(
        atoms.get_potential_energies(),
        [0.35 * -0.6 + 0.65 * 0.03, 0.03, 0.03],
        atol=1e-6,
    )
    np.testing.assert_array_equal(atoms.get_forces(), np.zeros((3, 3)))
    np.testing.assert_array_equal(atoms.get_stress(), np.zeros(6))


def test_staged_endpoints_and_weight_updates_preserve_direct_graph(
    staged_model_path, tmp_path, staged_calculators
):
    """Endpoints equal the pure species and a weight update reuses the graph."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _strong_model(staged_model_path, tmp_path / "staged-plain.json")
    config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[1.0, 0.0])
    mixed = _water_atoms()
    calculator = staged_calculators.build(model_path, alchemical=config)
    mixed.calc = calculator
    for weights, atomic_number in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        config.set_weights(weights)
        pure = _water_atoms()
        pure.numbers[0] = atomic_number
        pure.calc = staged_calculators.build(model_path)
        _assert_observables_match(mixed, pure, atol=F32_OBSERVABLE_ATOL)
    previous = mixed.get_potential_energy()
    graph_count = calculator.evaluator.factorized_prepared_graph_count
    config.set_weights([0.35, 0.65])
    updated = mixed.get_potential_energy()
    # The update is served by the prepared graph and equals a fresh
    # calculator at the updated weights (about 2.5e-3 eV above the
    # endpoint on this fixture).
    fresh = _water_atoms()
    fresh.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    assert updated == pytest.approx(
        fresh.get_potential_energy(), abs=F32_OBSERVABLE_ATOL
    )
    assert abs(updated - previous) > 1e-3
    assert calculator.evaluator.factorized_prepared_graph_count == graph_count
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0
    assert calculator.evaluator.alchemical_weights_active
    assert calculator.evaluator.foundation_pipeline_report["weights_active"] == "true"


def test_staged_stress_with_weights_matches_finite_difference(
    staged_model_path, tmp_path, staged_calculators
):
    """Guard: forces and stress stay the exact derivatives under weights once
    every R1 family carries its edge weight."""

    from symmetrix.mace_alchemical import AlchemicalConfig

    model_path = _strong_model(staged_model_path, tmp_path / "staged-fd.json")
    atoms = _water_atoms()
    atoms.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    assert np.abs(atoms.get_forces()).max() > 0.1
    _assert_mixed_coordinate_and_strain_derivatives(
        atoms, force_atol=4e-5, stress_atol=3e-8
    )


@pytest.mark.usefixtures("unpacked_r1")
def test_staged_weighted_observables_match_whole_module(
    staged_model_path, tmp_path, staged_calculators
):
    """Whole-module on the same staged-admissible model is the weighted
    reference: no frozen alchemical oracle is staged-admissible."""

    from symmetrix import Symmetrix
    from symmetrix.mace_alchemical import AlchemicalConfig

    references = []
    try:
        for scaled in ("plain", "a0", "a1"):
            model_path = _strong_model(
                staged_model_path,
                tmp_path / f"staged-wm-{scaled}.json",
                a0=scaled == "a0",
                a1=scaled == "a1",
            )
            config = AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65])
            staged = _water_atoms()
            staged.calc = staged_calculators.build(model_path, alchemical=config)
            reference = _water_atoms()
            reference.calc = Symmetrix(
                model_path,
                dtype="float32",
                streamed_edges="direct",
                alchemical=config,
            )
            references.append(reference.calc)
            # Measured on this fixture: energy 3e-9 eV, forces 3.2e-8 eV/A,
            # stress 1.6e-11 eV/A^3; each bound keeps more than 30x margin.
            _assert_observables_match(
                staged,
                reference,
                atol=1e-7,
                force_atol=1e-6,
                stress_atol=1e-9,
            )
    finally:
        for calculator in references:
            calculator.evaluator = None


# --- Task 4: admission and report ---------------------------------------------


def test_staged_refuses_active_weights_without_bound_fields(staged_model_path):
    """Weights on a pipeline-flagged evaluator without an admitted bundle
    refuse by name; the report spells `weights_active` as "false" throughout."""

    from symmetrix import Symmetrix

    calculator = Symmetrix(
        staged_model_path,
        dtype="float32",
        streamed_edges="direct",
        _defer_direct_jit=True,
    )
    try:
        evaluator = calculator.evaluator
        evaluator._set_direct_foundation(True)
        evaluator._set_direct_foundation_pipeline(True)
        calculator.configure_direct_jit()
        atoms = _water_atoms()
        graph = _prepare_skin_graph(evaluator, atoms)
        report = evaluator.foundation_pipeline_report
        assert report["ready"] == "false"
        assert report["weights_active"] == "false"
        with pytest.raises(
            ValueError, match="staged alchemical requires an admitted stage bundle"
        ):
            _set_weights(evaluator, np.ones(len(atoms)), np.ones(len(graph.sources)))
        assert evaluator.alchemical_weights_active is False
        assert evaluator.foundation_pipeline_report["weights_active"] == "false"
    finally:
        calculator.evaluator = None
        gc.collect()


# --- Final review: regression tests -------------------------------------------


def test_staged_baseline_readout_weights_the_energy_inside_the_channel_zero_guard():
    """The device `baseline` readout scales the node energy once, inside the
    block that adds it: every thread of the block runs the body, so an
    unbraced scaling would multiply the energy once per thread."""

    body = native._render_stage_source("readout", "baseline", {}, "sm_120", 64)
    assert re.search(
        r"if \(channel == 0\) \{\n"
        r"[^}]*?packet\.node_energies\[node\] \*= node_weight;\n"
        r"[^}]*?\}",
        body,
    ), body[body.find("if (channel == 0)") :][:240]


def test_staged_weight_update_on_a_live_cursor_is_never_served_stale(staged):
    """Weights set after a cursor built its active stream reach the rest of
    that walk or end it by name; they are never served stale."""

    evaluator = staged.evaluator
    atoms = _water_atoms()
    graph = _prepare_skin_graph(evaluator, atoms)
    cursor = _cursor(evaluator, graph, atoms)
    cursor.run_until("active_stream")
    # Zero edge weights remove every interaction, so the correct forces
    # vanish exactly; the walk built its packet before this update.
    _set_weights(evaluator, np.ones(len(atoms)), np.zeros(len(graph.sources)))
    try:
        cursor.run_all()
    except (ValueError, RuntimeError):
        return
    result = cursor.reduce_results(float(atoms.get_volume()))
    np.testing.assert_array_equal(np.array(result["atom_forces"]), 0.0)


# --- Ruled item: weighted R0 stages at a tiled hidden width -------------------

# The merged renderer applies the edge weight in the tiled forward slot body
# (@@FWDSLOT@@), in the host forward lane body, and in every reverse form: the
# wide host stores and the CUDA kR0ReverseTiledKernel, which serves every
# width but 32 and 64. No other test sets weights at a tiled R0 width.
TILED_R0_WIDTHS = (48, 128, 256)
# Device forces and stress are reduced in a run-dependent order (see the
# all-ones test above); a tolerance of several float32 units of the comparison
# peak stands in there, never bitwise.
TILED_DEVICE_ULP_FLOOR = 8 * np.finfo(np.float32).eps


@pytest.fixture(
    params=TILED_R0_WIDTHS,
    ids=tuple(f"r0-hidden-{width}" for width in TILED_R0_WIDTHS),
)
def tiled_model_path(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(f"staged-tiled-{request.param}") / "model.json"
    path.write_text(
        json.dumps(
            _pipeline_capture_model(r0_hidden=request.param), separators=(",", ":")
        )
    )
    return path


def _assert_tiled_forward_scaling(model_path, staged_calculators):
    """Track A's endpoint scaling law: a zero-weight edge adds exactly zero.

    Every node's ``phi0`` equals the pure system's of the species it keeps, so
    the forward slot body carries the edge weight at every tiled width.
    """

    node_slots = np.array([0, 1, -1, -1])
    expanded = _expanded_water()
    pure = {}
    for atomic_number in (8, 1):
        reference = _water_atoms()
        reference.numbers[0] = atomic_number
        reference.calc = staged_calculators.build(model_path)
        graph = _prepare_skin_graph(reference.calc.evaluator, reference)
        pure[atomic_number] = _phi0_blocks(reference.calc.evaluator, graph, reference)
        # A fixture without an R0 signal proves nothing.
        signal = max(np.abs(block).max() for block in pure[atomic_number].values())
        assert signal > 1e-6
    from symmetrix.batch import uses_ase_neighbor_list

    device = native._kokkos_default_execution_space() in ("Cuda", "HIP")
    ase_fallback = uses_ase_neighbor_list()
    evaluator = staged_calculators.build(model_path).evaluator
    graph = _prepare_skin_graph(evaluator, expanded)
    for weights, kept in [([1.0, 0.0], 8), ([0.0, 1.0], 1)]:
        _set_weights(evaluator, *_slot_weights(node_slots, weights, graph))
        mixed = _phi0_blocks(evaluator, graph, expanded)
        for node, species in enumerate([8, 1, kept, kept]):
            owner = [0, 0, 1, 2][node]
            peak = max(np.abs(block).max() for block in pure[species].values())
            for key, block in pure[species].items():
                if key[0] != owner:
                    continue
                observed = mixed[node, key[1], key[2]]
                message = f"weights {weights}, node {node}, lm {key[1]}"
                if device or ase_fallback:
                    tol = (
                        TILED_DEVICE_ULP_FLOOR
                        if device
                        else 2 * np.finfo(np.float32).eps
                    )
                    np.testing.assert_allclose(
                        observed,
                        block,
                        rtol=0.0,
                        atol=tol * peak,
                        err_msg=message,
                    )
                else:
                    np.testing.assert_array_equal(observed, block, err_msg=message)
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_fallback_evaluation_count == 0


def _assert_tiled_finite_difference(atoms, *, force_rtol, stress_rtol):
    """The staged forces and stress are the derivatives of the staged energy.

    The bounds are relative to the largest component, so the comparison stays
    meaningful at every width while the device's own float32 noise fits.
    """

    forces = atoms.get_forces().copy()
    stress = atoms.get_stress().copy()
    volume = atoms.get_volume()
    step = 1e-3
    force_scale = float(np.abs(forces).max())
    stress_scale = float(np.abs(stress).max())
    # A fixture whose forces sit in the difference-quotient noise proves
    # nothing; the 4x scaled model clears this at every tiled width.
    assert force_scale > 0.1, force_scale
    assert stress_scale > 0.0, stress_scale
    force_error = 0.0
    for atom, axis in [(0, 0), (1, 1), (2, 2)]:
        original = atoms.positions[atom, axis]
        atoms.positions[atom, axis] = original + step
        plus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original - step
        minus = atoms.get_potential_energy()
        atoms.positions[atom, axis] = original
        force_error = max(
            force_error, abs(forces[atom, axis] + (plus - minus) / (2 * step))
        )
    cell = atoms.cell.copy()
    stress_error = 0.0
    for axis in range(3):
        plus_cell, minus_cell = cell.copy(), cell.copy()
        plus_cell[:, axis] *= 1 + step
        minus_cell[:, axis] *= 1 - step
        atoms.set_cell(plus_cell, scale_atoms=True)
        plus = atoms.get_potential_energy()
        atoms.set_cell(minus_cell, scale_atoms=True)
        minus = atoms.get_potential_energy()
        atoms.set_cell(cell, scale_atoms=True)
        stress_error = max(
            stress_error, abs(stress[axis] - (plus - minus) / (2 * step * volume))
        )
    assert force_error < force_rtol * force_scale, (force_error, force_scale)
    assert stress_error < stress_rtol * stress_scale, (stress_error, stress_scale)


def test_staged_weighted_tiled_r0_widths_match_scaling_and_derivatives(
    tiled_model_path, tmp_path, staged_calculators
):
    """Weights on a staged model at a tiled R0 hidden width (48, 128, 256).

    The endpoint scaling law pins the weighted forward slot body and the
    finite-difference derivative pins the weighted reverse stores of the same
    rendered stage. The host arm is exact; the device arm is a tolerance over
    the route's own float32 noise.
    """

    from symmetrix.mace_alchemical import AlchemicalConfig

    _assert_tiled_forward_scaling(tiled_model_path, staged_calculators)
    model_path = _scaled_model(
        tiled_model_path,
        tmp_path / "staged-tiled-scaled.json",
        a0=False,
        a1=False,
        zbl=False,
        radial_scale=60.0,
        hidden_scale=120.0,
        linear_readout=0.2,
    )
    atoms = _water_atoms()
    atoms.calc = staged_calculators.build(
        model_path,
        alchemical=AlchemicalConfig(groups=[[(0, 8)], [(0, 1)]], weights=[0.35, 0.65]),
    )
    device = native._kokkos_default_execution_space() in ("Cuda", "HIP")
    _assert_tiled_finite_difference(
        atoms,
        force_rtol=2e-3 if device else 1e-3,
        stress_rtol=5e-3 if device else 1e-3,
    )
    evaluator = atoms.calc.evaluator
    assert evaluator.alchemical_weights_active
    assert evaluator.factorized_prepared_graph_count > 0
    assert evaluator.factorized_fallback_evaluation_count == 0
