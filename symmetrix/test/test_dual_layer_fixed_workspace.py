import hashlib
import json
import math
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from compact_r1_model import foundation_r1_test_model
from symmetrix import Symmetrix
from symmetrix.h1_affine import (
    H1AffineError,
    recompose_legacy_payload,
    validate_payload,
)
from symmetrix.mace_execution_contract import (
    make_generated_m1_contract,
    make_standard_m0_contract,
    normalize_standard_m0_contract,
)

PLAN = "mh0-dual-layer-tiled-v1"
REFERENCE_PLAN = "mh0-direct-capacity-y-only"
PROPERTIES = ("energy", "energies", "forces", "stress")


def _require_device_backend():
    import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if native._kokkos_default_execution_space() not in ("Cuda", "HIP"):
        pytest.skip("dual-layer fixed-workspace qualification requires CUDA or HIP")


@pytest.fixture(scope="module")
def dual_layer_model(tmp_path_factory):
    contracts = Path(__file__).resolve().parent / "data" / "execution_contracts"
    r1_contract = json.loads(
        (contracts / "jit_r1_mace_omat0_small_contract.json").read_text()
    )
    m0_contract = json.loads((contracts / "standard_m0_contract.json").read_text())
    m0_contract["output_l_max"] = r1_contract["source_harmonics"]["l_max"]
    m0_contract["output_components"] = (m0_contract["output_l_max"] + 1) ** 2
    m0_contract["monomial_groups"] = m0_contract["monomial_groups"][
        : m0_contract["output_components"]
    ]
    for fingerprint in (
        "semantic_fingerprint",
        "generation_fingerprint",
        "structure_fingerprint",
    ):
        m0_contract.pop(fingerprint, None)
    m0_contract = normalize_standard_m0_contract(m0_contract)
    r0_contract = json.loads((contracts / "standard_r0_contract.json").read_text())
    model = foundation_r1_test_model(
        r1_contract,
        atomic_numbers=(7, 13),
        m0_contract=m0_contract,
        r0_contract=r0_contract,
    )
    model["A0_scaled"] = True
    model["compact_radial"]["networks"]["A0"] = {
        "shape": [r1_contract["radial_embedding"], 1],
        "weights": [[0.01] * r1_contract["radial_embedding"]],
        "activation": "silu",
        "activation_scale": 1.0,
        "postprocess": "tanh-square",
    }
    model["readout_1_weights"] = [
        0.001 * (1 + channel % 7) for channel in range(model["num_channels"])
    ]
    output = tmp_path_factory.mktemp("dual-layer-workspace") / "model.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


@pytest.fixture(scope="module")
def generated_dual_layer_model(tmp_path_factory, dual_layer_model):
    model = json.loads(Path(dual_layer_model).read_text())
    zero_component = 0 if 0 in model["M0_monomials"] else "0"
    existing = {tuple(term) for term in model["M0_monomials"][zero_component]}
    input_components = (model["l_max"] + 1) ** 2
    additional = next(
        list(term)
        for degree in range(1, 4)
        for term in combinations_with_replacement(range(input_components), degree)
        if term not in existing
    )
    model["M0_monomials"][zero_component].append(additional)
    for type_weights in model["M0_weights"].values():
        for channel, weights in type_weights[zero_component].items():
            weights.append(1e-4 * (1 + int(channel) % 7))
    monomials = {
        int(component): terms for component, terms in model["M0_monomials"].items()
    }
    model["execution_contracts"]["M0"] = make_standard_m0_contract(
        channels=model["num_channels"],
        type_count=model["num_elements"],
        input_l_max=model["l_max"],
        output_l_max=model["L_max"],
        correlation=max(len(term) for terms in monomials.values() for term in terms),
        monomials=monomials,
    )
    model["execution_contracts"]["M1"] = make_generated_m1_contract(
        channels=model["num_channels"],
        type_count=model["num_elements"],
        input_l_max=model["l_max"],
        correlation=max(len(term) for term in model["M1_monomials"]),
        monomials=model["M1_monomials"],
    )
    output = tmp_path_factory.mktemp("generated-dual-layer-workspace") / "model.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


@pytest.fixture(scope="module")
def format4_dual_layer_model(tmp_path_factory, dual_layer_model):
    source = Path(dual_layer_model).read_bytes()
    model, _ = recompose_legacy_payload(
        json.loads(source),
        source_sha256=hashlib.sha256(source).hexdigest(),
        source_bytes=len(source),
    )
    output = tmp_path_factory.mktemp("format4-dual-layer-workspace") / "model.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


def _compact_payload(model_path):
    payload = json.loads(Path(model_path).read_text())
    payload["symmetrix_format_version"] = 2
    payload["radial_representation"] = "compact"
    return payload


MESSAGE = (
    "the standard-MACE pair-spline radial representation (export format v1) is "
    "no longer supported; re-export the checkpoint with symmetrix_extract_mace"
)


@pytest.mark.parametrize(
    ("version", "radial"),
    [(1, "pair-splines"), (1, None), (4, "pair-splines")],
)
@pytest.mark.parametrize("entry", [validate_payload, recompose_legacy_payload])
def test_recompose_refuses_pair_spline_payload(
    dual_layer_model, version, radial, entry
):
    payload = _compact_payload(dual_layer_model)
    payload["symmetrix_format_version"] = version
    if radial is None:
        del payload["radial_representation"]
    else:
        payload["radial_representation"] = radial
    kwargs = {}
    if entry is recompose_legacy_payload:
        source = json.dumps(payload).encode()
        kwargs = {
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "source_bytes": len(source),
        }
    with pytest.raises(H1AffineError) as exc_info:
        entry(payload, **kwargs)
    assert str(exc_info.value) == MESSAGE


def _atoms(count):
    grid = np.indices((3, 3, 3)).reshape(3, -1).T[:count]
    positions = 0.7 + 1.6 * grid
    positions[:, 1] += 0.03 * np.arange(count)
    symbols = ["Al" if index % 2 == 0 else "N" for index in range(count)]
    return Atoms(symbols, positions=positions, cell=[7.5, 7.5, 7.5], pbc=True)


def _calculator(model, plan, capacity=None, skin=0.5, dtype="float32"):
    calculator = Symmetrix(
        model,
        dtype=dtype,
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=skin,
        _debug_execution_plan=plan,
    )
    if capacity is not None:
        calculator.evaluator._set_dual_layer_workspace_receiver_limit_for_testing(
            capacity
        )
    return calculator


def _evaluate(calculator, atoms):
    calculator.calculate(atoms, properties=list(PROPERTIES))
    results = {
        name: np.array(calculator.results[name], copy=True) for name in PROPERTIES
    }
    active_h1_elements = len(atoms) * 128
    h1_adjoint = np.asarray(calculator.evaluator.H1_adj)[:active_h1_elements].copy()
    return results, h1_adjoint


def _assert_results(actual, expected):
    for name in PROPERTIES:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2.0e-4, atol=2e-5)


def test_tiled_plan_reports_builtin_r0_with_loaded_backend_artifact(
    dual_layer_model,
):
    _require_device_backend()
    calculator = _calculator(dual_layer_model, PLAN, capacity=2, dtype="float64")
    evaluator = calculator.evaluator

    assert evaluator._r0_loader_implementation == "device_module"
    module_launches = evaluator.r0_device_module_launch_count
    r0_launches = evaluator.standard_r0_module_launch_count
    _evaluate(calculator, _atoms(3))

    assert calculator.execution_plan["selected_id"] == PLAN
    # Every R0 stage of the tiles, the reverse prepare included, runs the
    # built-in kernels although the device module is loaded.
    assert evaluator.r0_device_module_launch_count == module_launches
    assert evaluator.standard_r0_module_launch_count > r0_launches
    assert evaluator._r0_loader_implementation == "device_module"
    assert evaluator.r0_implementation == "builtin"
    assert evaluator.r0_artifact_origin is None
    assert evaluator.r0_schedule == "frozen"
    assert evaluator.r0_profile == "fixed-weight-coordinate"
    assert evaluator.r0_module_id == ""


@pytest.mark.parametrize("neighbor_backend", ("host", "kokkos"))
def test_dual_layer_matches_y_only_at_tile_boundaries(
    dual_layer_model, monkeypatch, neighbor_backend
):
    _require_device_backend()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", neighbor_backend)
    capacity = 4
    for atom_count in (3, 4, 5, 8, 9):
        atoms = _atoms(atom_count)
        reference = _calculator(dual_layer_model, REFERENCE_PLAN)
        tiled = _calculator(dual_layer_model, PLAN, capacity)
        expected, expected_h1_adjoint = _evaluate(reference, atoms)
        actual, actual_h1_adjoint = _evaluate(tiled, atoms)

        _assert_results(actual, expected)
        np.testing.assert_allclose(
            actual_h1_adjoint,
            expected_h1_adjoint,
            rtol=2.0e-4,
            atol=2e-5,
        )
        evaluator = tiled.evaluator
        assert tiled.execution_plan["selected_id"] == PLAN
        assert evaluator.dual_layer_workspace_active_receivers == min(
            capacity, atom_count
        )
        assert (
            evaluator.dual_layer_workspace_active_edges
            <= tiled._neighbor_cache.num_edges
        )
        assert evaluator.dual_layer_workspace_batch_count == 3 * math.ceil(
            atom_count / capacity
        )
        assert evaluator.dual_layer_tiled_evaluation_count == 1
        assert evaluator.factorized_fallback_evaluation_count == 0
        assert evaluator.harmonic_gradient_bytes == 0


def test_retained_plan_rejects_permuted_feature_rows(dual_layer_model):
    atoms = _atoms(4)
    calculator = Symmetrix(
        dual_layer_model,
        dtype="float64",
        streamed_edges="direct",
        execution_profile="speed",
    )
    calculator.calculate(atoms, properties=["energy", "forces"])
    count, types, degrees, sources, neigh_types, xyz, distance, _ = (
        calculator._mace_inputs(atoms)
    )
    runtime = calculator.evaluator
    types = np.asarray(types, dtype=np.int32)
    identity = np.arange(count, dtype=np.int32)
    permutation = np.roll(identity, 1)
    feature_of_atom = np.argsort(permutation).astype(np.int32)

    xyz = np.asarray(xyz).ravel()
    empty = np.empty(0, dtype=np.int32)
    baseline = runtime._prepare_factorized_graph(
        count, types, degrees, sources, neigh_types
    )
    runtime._compute_prepared_factorized(baseline, xyz, distance)
    expected = np.array(
        runtime._reduce_atom_forces(count, empty, empty, baseline), copy=True
    )

    with pytest.raises(ValueError, match="Non-identity receiver feature indices"):
        runtime._prepare_factorized_graph(
            count,
            types,
            degrees,
            feature_of_atom[sources],
            neigh_types,
            num_receivers=count,
            receiver_feature_indices=feature_of_atom,
            feature_types=types[permutation],
        )

    with pytest.raises(ValueError, match="graph token is stale"):
        runtime._compute_prepared_factorized(baseline, xyz, distance)

    generation = runtime._prepare_factorized_graph(
        count,
        types,
        degrees,
        sources,
        neigh_types,
        num_receivers=count,
        receiver_feature_indices=identity,
        feature_types=types,
    )
    runtime._compute_prepared_factorized(generation, xyz, distance)
    # The retained force scatter can sum contributions in a different order.
    np.testing.assert_allclose(
        runtime._reduce_atom_forces(count, empty, empty, generation),
        expected,
        rtol=1.0e-10,
        atol=1e-11,
    )


def test_tiled_permuted_feature_rows_match_identity(dual_layer_model):
    _require_device_backend()
    atoms = _atoms(5)
    reference = _calculator(dual_layer_model, PLAN, capacity=2)
    expected, _ = _evaluate(reference, atoms)
    tiled = _calculator(dual_layer_model, PLAN, capacity=2)
    count, types, degrees, sources, neigh_types, xyz, distance, _ = tiled._mace_inputs(
        atoms
    )
    types = np.asarray(types, dtype=np.int32)
    permutation = np.roll(np.arange(count, dtype=np.int32), 1)
    feature_of_atom = np.argsort(permutation).astype(np.int32)
    runtime = tiled.evaluator
    generation = runtime._prepare_factorized_graph(
        count,
        types,
        degrees,
        feature_of_atom[sources],
        neigh_types,
        num_receivers=count,
        receiver_feature_indices=feature_of_atom,
        feature_types=types[permutation],
    )
    runtime._compute_prepared_factorized(generation, np.asarray(xyz).ravel(), distance)
    empty = np.empty(0, dtype=np.int32)
    forces = runtime._reduce_atom_forces(count, empty, empty, generation)
    np.testing.assert_allclose(
        forces[feature_of_atom], expected["forces"], rtol=2e-4, atol=2e-5
    )
    np.testing.assert_allclose(
        runtime.node_energies[:count], expected["energies"], rtol=2e-4, atol=2e-5
    )


def _assert_schedule(schedule, capacity):
    tile_offsets = schedule["tile_segment_offsets"]
    segment_sources = schedule["segment_source_ids"]
    segment_offsets = schedule["segment_edge_offsets"]
    source_edges = schedule["source_edges"]
    degrees = schedule["num_neigh"]
    edge_sources = schedule["edge_sources"]
    receiver_offsets = np.concatenate(([0], np.cumsum(degrees)))
    covered = []

    assert tile_offsets[0] == 0
    assert tile_offsets[-1] == len(segment_sources)
    assert segment_offsets[0] == 0
    assert segment_offsets[-1] == len(source_edges)
    for tile in range(len(tile_offsets) - 1):
        receiver_begin = tile * capacity
        receiver_end = min(len(degrees), receiver_begin + capacity)
        tile_edge_begin = receiver_offsets[receiver_begin]
        tile_edge_end = receiver_offsets[receiver_end]
        for segment in range(tile_offsets[tile], tile_offsets[tile + 1]):
            local = source_edges[
                segment_offsets[segment] : segment_offsets[segment + 1]
            ]
            global_edges = tile_edge_begin + local
            assert np.all(global_edges[1:] > global_edges[:-1])
            assert np.all(edge_sources[global_edges] == segment_sources[segment])
            assert np.all(global_edges < tile_edge_end)
            covered.extend(global_edges.tolist())
    assert sorted(covered) == list(range(len(edge_sources)))


def test_dual_layer_host_schedule_has_exact_coverage(dual_layer_model, monkeypatch):
    _require_device_backend()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    calculator = _calculator(dual_layer_model, PLAN, capacity=2)
    evaluator = calculator.evaluator
    node_types = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    degrees = np.array([4, 0, 2, 1, 0, 3], dtype=np.int32)
    sources = np.array([2, 2, 5, 1, 0, 5, 3, 1, 1, 4], dtype=np.int32)
    neighbor_types = node_types[sources]
    evaluator._prepare_factorized_graph(
        len(node_types), node_types, degrees, sources, neighbor_types
    )
    schedule = evaluator._dual_layer_source_schedule_for_testing()

    _assert_schedule(schedule, capacity=2)
    expected_bytes = 4 * sum(
        len(schedule[name])
        for name in (
            "tile_segment_offsets",
            "segment_source_ids",
            "segment_edge_offsets",
            "source_edges",
        )
    )
    assert evaluator.dual_layer_schedule_bytes == expected_bytes
    assert evaluator.dual_layer_schedule_preparation_explicit_scratch_bytes == 0


def test_dual_layer_reuses_topology_and_grows_workspace(dual_layer_model, monkeypatch):
    _require_device_backend()
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    calculator = _calculator(dual_layer_model, PLAN, capacity=4)
    first = _atoms(5)
    _evaluate(calculator, first)
    evaluator = calculator.evaluator
    initial_replacements = evaluator.dual_layer_workspace_replacement_count
    initial_schedule_bytes = evaluator.dual_layer_schedule_bytes
    initial_builds = calculator.neighbor_cache_build_count
    initial_reuses = calculator.neighbor_cache_reuse_count
    schedule = evaluator._dual_layer_source_schedule_for_testing()
    _assert_schedule(schedule, capacity=4)
    assert evaluator.dual_layer_schedule_preparation_explicit_scratch_bytes == (
        2 * np.dtype(np.int32).itemsize * evaluator.dual_layer_workspace_active_edges
    )

    moved = first.copy()
    moved.positions[0] += [0.01, -0.015, 0.005]
    actual, _ = _evaluate(calculator, moved)
    expected, _ = _evaluate(_calculator(dual_layer_model, REFERENCE_PLAN), moved)
    _assert_results(actual, expected)
    assert (
        calculator.neighbor_cache_build_count,
        calculator.neighbor_cache_reuse_count,
    ) == (initial_builds, initial_reuses + 1)
    assert evaluator.dual_layer_workspace_replacement_count == initial_replacements
    assert evaluator.dual_layer_schedule_bytes == initial_schedule_bytes

    deformed = moved.copy()
    deformed.set_cell([7.49, 7.5, 7.5], scale_atoms=True)
    cell_updates = evaluator.factorized_cell_update_count
    actual, _ = _evaluate(calculator, deformed)
    expected, _ = _evaluate(_calculator(dual_layer_model, REFERENCE_PLAN), deformed)
    _assert_results(actual, expected)
    assert (
        calculator.neighbor_cache_build_count,
        calculator.neighbor_cache_reuse_count,
    ) == (initial_builds, initial_reuses + 2)
    assert evaluator.factorized_cell_update_count == cell_updates + 1
    assert evaluator.dual_layer_schedule_bytes == initial_schedule_bytes

    larger = _atoms(9)
    actual, _ = _evaluate(calculator, larger)
    expected, _ = _evaluate(_calculator(dual_layer_model, REFERENCE_PLAN), larger)
    _assert_results(actual, expected)
    assert evaluator.dual_layer_workspace_replacement_count > initial_replacements
    assert evaluator.factorized_fallback_evaluation_count == 0


def test_dual_layer_float64_matches_y_only(dual_layer_model):
    _require_device_backend()
    atoms = _atoms(5)
    reference = _calculator(dual_layer_model, REFERENCE_PLAN, dtype="float64")
    tiled = _calculator(dual_layer_model, PLAN, capacity=4, dtype="float64")
    expected, expected_h1_adjoint = _evaluate(reference, atoms)
    actual, actual_h1_adjoint = _evaluate(tiled, atoms)

    for name in PROPERTIES:
        np.testing.assert_allclose(
            actual[name], expected[name], rtol=1.0e-10, atol=1e-11
        )
    np.testing.assert_allclose(
        actual_h1_adjoint,
        expected_h1_adjoint,
        rtol=1.0e-10,
        atol=1e-11,
    )
    evaluator = tiled.evaluator
    assert tiled.execution_plan["selected_id"] == PLAN
    assert evaluator.dual_layer_workspace_active_receivers == 4
    assert evaluator.dual_layer_workspace_bytes > 0
    assert evaluator.dual_layer_tiled_evaluation_count == 1
    assert evaluator.factorized_fallback_evaluation_count == 0


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_format4_dual_layer_tiles_match_one_tile(format4_dual_layer_model, dtype):
    # Format 4 accumulates the direct M0 adjoint of the H1 readout and skip in
    # each tile's reverse_H2; a tile must not inherit the previous tile's rows.
    _require_device_backend()
    atoms = _atoms(9)
    reference = _calculator(format4_dual_layer_model, REFERENCE_PLAN, dtype=dtype)
    expected, _ = _evaluate(reference, atoms)
    for capacity in (len(atoms), 4):
        tiled = _calculator(format4_dual_layer_model, PLAN, capacity, dtype=dtype)
        actual, _ = _evaluate(tiled, atoms)

        if dtype == "float64":
            for name in PROPERTIES:
                np.testing.assert_allclose(
                    actual[name], expected[name], rtol=1.0e-10, atol=1e-11
                )
        else:
            _assert_results(actual, expected)
        evaluator = tiled.evaluator
        assert tiled.execution_plan["selected_id"] == PLAN
        assert evaluator.dual_layer_workspace_batch_count == 3 * math.ceil(
            len(atoms) / capacity
        )
        assert evaluator.dual_layer_tiled_evaluation_count == 1
        assert evaluator.factorized_fallback_evaluation_count == 0


@pytest.mark.parametrize("schedule", ("chunk32", "tiled128x4-v1"))
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_dual_layer_tail_batches_reuse_disjoint_generated_adjoints(
    generated_dual_layer_model, dtype, schedule, monkeypatch
):
    _require_device_backend()
    monkeypatch.setenv("SYMMETRIX_M0_RTC_SCHEDULE", schedule)
    monkeypatch.setenv("SYMMETRIX_M1_RTC_SCHEDULE", schedule)
    capacity = 4
    atoms = _atoms(9)
    reference = _calculator(generated_dual_layer_model, REFERENCE_PLAN, dtype=dtype)
    expected, _ = _evaluate(reference, atoms)
    tiled = _calculator(
        generated_dual_layer_model, PLAN, capacity=capacity, dtype=dtype
    )
    evaluator = tiled.evaluator

    first, _ = _evaluate(tiled, atoms)
    _assert_results(first, expected)
    assert evaluator.dual_layer_workspace_batch_count == 3 * math.ceil(
        len(atoms) / capacity
    )
    assert evaluator.dual_layer_workspace_active_receivers == capacity
    assert evaluator.m0_module_forward_launch_count > 0
    assert evaluator.m0_module_reverse_launch_count > 0
    assert evaluator.generated_m1_module_forward_launch_count > 0
    assert evaluator.generated_m1_module_reverse_launch_count > 0
    first_addresses = evaluator._test_mh0_adjoint_addresses()
    generated_a_addresses = first_addresses[2:6]
    assert all(address != 0 for address in generated_a_addresses)
    assert len(set(generated_a_addresses)) == 4
    first_replacements = evaluator.dual_layer_workspace_replacement_count
    first_allocations = (
        evaluator.mh0_a0_adjoint_allocation_count,
        evaluator.mh0_a1_adjoint_allocation_count,
    )
    itemsize = np.dtype(dtype).itemsize
    model = json.loads(Path(generated_dual_layer_model).read_text())
    a_slot_bytes = (
        capacity * (model["l_max"] + 1) ** 2 * model["num_channels"] * itemsize
    )
    coupled = len(model["Phi1_lme"])
    channels = model["num_channels"]
    output_components = (model["L_max"] + 1) ** 2
    precision_bytes = (
        4 * a_slot_bytes
        + 2 * capacity * output_components * channels * itemsize
        + capacity * coupled * 64 * itemsize
        + capacity * channels * itemsize
    )
    receiver_payload = (
        precision_bytes
        + capacity * channels * np.dtype(np.float64).itemsize
        + capacity * 2 * np.dtype(np.float64).itemsize
        + capacity * np.dtype(np.int32).itemsize
    )
    assert first_allocations == (0, 0)
    assert evaluator.dual_layer_workspace_bytes_per_receiver == (
        receiver_payload // capacity
    )
    assert evaluator.dual_layer_workspace_bytes == (
        receiver_payload
        + evaluator.dual_layer_workspace_bytes_per_edge
        * evaluator.dual_layer_workspace_planned_edges
    )

    second, _ = _evaluate(tiled, atoms)
    _assert_results(second, expected)
    assert evaluator._test_mh0_adjoint_addresses() == first_addresses
    assert evaluator.dual_layer_workspace_replacement_count == first_replacements
    assert (
        evaluator.mh0_a0_adjoint_allocation_count,
        evaluator.mh0_a1_adjoint_allocation_count,
    ) == first_allocations


@pytest.mark.parametrize(
    "dtype,rtol,atol", (("float32", 2.0e-4, 2e-5), ("float64", 1.0e-10, 1e-11))
)
def test_dual_layer_reports_active_node_energies_after_shrinking(
    dual_layer_model, dtype, rtol, atol
):
    _require_device_backend()
    calculator = _calculator(dual_layer_model, PLAN, capacity=4, dtype=dtype)
    _evaluate(calculator, _atoms(9))
    atoms = _atoms(5)
    actual, _ = _evaluate(calculator, atoms)
    fresh, _ = _evaluate(
        _calculator(dual_layer_model, PLAN, capacity=4, dtype=dtype), atoms
    )
    expected, _ = _evaluate(
        _calculator(dual_layer_model, REFERENCE_PLAN, dtype=dtype), atoms
    )

    assert calculator.execution_plan["selected_id"] == PLAN
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0
    assert actual["energies"].shape == (len(atoms),)
    for name in PROPERTIES:
        np.testing.assert_allclose(actual[name], fresh[name], rtol=rtol, atol=atol)
        np.testing.assert_allclose(actual[name], expected[name], rtol=rtol, atol=atol)


def test_dual_layer_rejects_host_backend(dual_layer_model):
    import symmetrix as native

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if native._kokkos_default_execution_space() in ("Cuda", "HIP"):
        pytest.skip("host-backend rejection requires a CPU build")
    calculator = _calculator(dual_layer_model, PLAN, capacity=4)
    with pytest.raises(ValueError, match="currently requires a CUDA or HIP device"):
        calculator.calculate(_atoms(3), properties=["energy"])


def test_dual_layer_rejects_edge_vector_entry(dual_layer_model):
    _require_device_backend()
    calculator = _calculator(dual_layer_model, PLAN, capacity=4)
    evaluator = calculator.evaluator
    inputs = calculator._mace_inputs(_atoms(5))
    generation = evaluator._prepare_factorized_graph(*inputs[:5])
    assert calculator.execution_plan["selected_id"] == PLAN
    empty = np.empty(0, dtype=np.int32)
    with pytest.raises(ValueError, match="does not read edge vectors"):
        evaluator.compute_node_energies_forces(
            inputs[0],
            empty,
            empty,
            empty,
            empty,
            np.ascontiguousarray(inputs[5], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(inputs[6], dtype=np.float64).reshape(-1),
            generation,
        )


@pytest.mark.parametrize("skin", (0.0, 0.5))
def test_normal_two_layer_execution_does_not_select_dual_plan(dual_layer_model, skin):
    _require_device_backend()
    atoms = _atoms(5)
    expected, expected_h1_adjoint = _evaluate(
        _calculator(dual_layer_model, REFERENCE_PLAN), atoms
    )
    calculator = Symmetrix(
        dual_layer_model,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=skin,
    )
    actual, actual_h1_adjoint = _evaluate(calculator, atoms)

    _assert_results(actual, expected)
    np.testing.assert_allclose(
        actual_h1_adjoint,
        expected_h1_adjoint,
        rtol=2.0e-4,
        atol=2e-5,
    )
    assert calculator.execution_plan["selected_id"] != PLAN
    assert calculator.evaluator.dual_layer_tiled_evaluation_count == 0
    assert calculator.evaluator.dual_layer_workspace_bytes == 0
    assert (calculator._neighbor_cache is None) == (skin == 0.0)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_dual_layer_fixed_workspace_is_selected_automatically_at_memory_boundary(
    dual_layer_model, dtype
):
    _require_device_backend()
    atoms = _atoms(9)
    capacity = 4
    device_bytes = 32 * 1024**3

    reference = _calculator(dual_layer_model, REFERENCE_PLAN, dtype=dtype)
    expected, expected_h1_adjoint = _evaluate(reference, atoms)

    probe = Symmetrix(
        dual_layer_model,
        dtype=dtype,
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.5,
        _debug_execution_plan=PLAN,
    )
    probe.evaluator._set_dual_layer_workspace_receiver_limit_for_testing(capacity)
    probe_inputs = probe._mace_inputs(atoms)
    probe.evaluator._set_low_memory_device_memory_info_for_testing(
        device_bytes, device_bytes
    )
    probe.evaluator._prepare_factorized_graph(*probe_inputs[:5])
    estimates = {
        candidate["id"]: candidate["estimated_bytes"]
        for candidate in probe.execution_plan["candidates"]
    }
    tiled_estimate = estimates[PLAN]
    y_only_estimate = estimates[REFERENCE_PLAN]
    assert tiled_estimate < y_only_estimate
    schedule = probe.evaluator._dual_layer_source_schedule_for_testing()
    edge_count = len(probe._neighbor_cache.receivers)
    receiver_count = len(atoms)
    feature_count = receiver_count
    itemsize = np.dtype(dtype).itemsize
    model = json.loads(Path(dual_layer_model).read_text())
    channels = model["num_channels"]
    harmonics = (model["l_max"] + 1) ** 2
    outputs = (model["L_max"] + 1) ** 2
    coupled = len(model["Phi1_lme"])
    receiver_payload = capacity * (
        (4 * harmonics * channels + 2 * outputs * channels + coupled * 64 + channels)
        * itemsize
        + channels * np.dtype(np.float64).itemsize
        + 2 * np.dtype(np.float64).itemsize
        + np.dtype(np.int32).itemsize
    )
    workspace_edge_count = probe.evaluator.dual_layer_workspace_planned_edges
    edge_payload = workspace_edge_count * (
        harmonics * itemsize
        + 3 * np.dtype(np.float64).itemsize
        + 3 * (itemsize if dtype == "float32" else 8)
        + np.dtype(np.float64).itemsize
        + 2 * np.dtype(np.int32).itemsize
    )
    persistent = (
        16 * edge_count
        + 44 * receiver_count
        + 52 * feature_count
        + 2 * feature_count * outputs * channels * itemsize
    )
    source_schedule = (
        4 * edge_count
        + 8 * len(schedule["segment_source_ids"])
        + 4 * (math.ceil(receiver_count / capacity) + 2)
    )
    assert tiled_estimate == (
        persistent
        + source_schedule
        + receiver_payload
        + edge_payload
        + 9 * np.dtype(np.float64).itemsize
    )

    calculator = Symmetrix(
        dual_layer_model,
        dtype=dtype,
        streamed_edges="direct",
        execution_profile="capacity",
        use_tiled_execution=True,
        neighbor_skin=0.5,
    )
    evaluator = calculator.evaluator
    evaluator._set_dual_layer_workspace_receiver_limit_for_testing(capacity)
    inputs = calculator._mace_inputs(atoms)
    reserve = device_bytes // 20
    available = (tiled_estimate + y_only_estimate) // 2
    evaluator._set_low_memory_device_memory_info_for_testing(
        reserve + available, device_bytes
    )
    evaluator._prepare_factorized_graph(*inputs[:5])

    assert calculator.execution_plan["selected_id"] == PLAN
    assert calculator.execution_plan["boundary_attempt"] is False
    assert evaluator.low_memory_policy == "capacity-y-only"
    assert evaluator.low_memory_selected_estimated_bytes == tiled_estimate
    assert evaluator.dual_layer_workspace_active_receivers == capacity
    assert evaluator.low_memory_selection_reason.startswith(
        "fixed-workspace selection:"
    )

    actual, actual_h1_adjoint = _evaluate(calculator, atoms)
    _assert_results(actual, expected)
    np.testing.assert_allclose(
        actual_h1_adjoint,
        expected_h1_adjoint,
        rtol=2.0e-4,
        atol=2e-5,
    )
    assert evaluator.dual_layer_tiled_evaluation_count == 1
    assert evaluator.factorized_fallback_evaluation_count == 0

    for available_bytes, boundary_attempt in (
        (tiled_estimate, False),
        (tiled_estimate - 1, True),
    ):
        boundary = Symmetrix(
            dual_layer_model,
            dtype=dtype,
            streamed_edges="direct",
            execution_profile="capacity",
            use_tiled_execution=True,
            neighbor_skin=0.5,
        )
        boundary.evaluator._set_dual_layer_workspace_receiver_limit_for_testing(
            capacity
        )
        boundary_inputs = boundary._mace_inputs(atoms)
        boundary.evaluator._set_low_memory_device_memory_info_for_testing(
            reserve + available_bytes, device_bytes
        )
        boundary.evaluator._prepare_factorized_graph(*boundary_inputs[:5])
        assert boundary.execution_plan["selected_id"] == PLAN
        assert boundary.execution_plan["boundary_attempt"] is boundary_attempt
