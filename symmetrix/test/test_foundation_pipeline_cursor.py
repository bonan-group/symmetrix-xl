"""Native MH0 forward/readout cursor qualification against retained evaluation."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pytest

import conftest
from symmetrix import symmetrix as native
from symmetrix.neighbor_graph import build_host_neighbor_graph
from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
    _water_atoms,
)
from foundation_shape_matrix import case_by_id, make_shape_model
from test_macefield_foundation_stage import (  # noqa: F401 - register fixtures
    _dielectric_fixture,
    _open_staged_field,
    _prepare_staged_records,
    _with_field,
    macefield_json_path,
    staged_bundle,
)
from test_single_layer_foundation_pipeline import _executable_single_layer_model

FORWARD_FIELDS = ("phi0", "a0", "m0", "h1", "phi1", "a1", "m1", "node_energies")
TWO_LAYER_REVERSE_CHECKPOINTS = (
    "reverse_begin",
    "m1_reverse",
    "gemm_a1_reverse",
    "r1_reverse",
    "gemm_h1_reverse",
    "m0_reverse",
    "gemm_r0_reverse",
    "r0_reverse",
    "finalize",
)
SINGLE_LAYER_REVERSE_CHECKPOINTS = (
    "gemm_h1_reverse",
    "m0_reverse",
    "gemm_r0_reverse",
    "r0_reverse",
    "finalize",
)
FIELD_REVERSE_CHECKPOINTS = (
    "reverse_begin",
    "m1_reverse",
    "gemm_a1_reverse",
    "r1_reverse",
    "gemm_h1_linear_up_reverse",
    "readout_scalar_adjoint_injection",
    "field_reverse",
    "gemm_h1_product_reverse",
    "m0_reverse",
    "gemm_r0_reverse",
    "r0_reverse",
    "finalize",
)
REVERSE_FIELDS = (
    "m1_adj",
    "a1_adj",
    "phi1_adj",
    "h1_adj",
    "m0_adj",
    "a0_adj",
    "phi0_adj",
    "m0_scalar_adj",
    "density_dot0",
    "density_dot1",
    "directed_forces",
    "node_energies",
)
RESULT_FIELDS = ("atom_forces", "stress")
TWO_LAYER_REUSE_PAIRS = {
    "phi0_adj": "phi0",
    "a0_adj": "a0",
    "a1_adj": "a1",
    "phi1_adj": "phi1",
    "h1_adj": "m0",
    "m0_adj": "h1",
}
SINGLE_LAYER_REUSE_PAIRS = {
    "phi0_adj": "phi0",
    "a0_adj": "a0",
    "m0_adj": "m0",
}
TWO_LAYER_CHECKPOINTS = (
    "active_stream",
    "zbl",
    "r0_forward",
    "gemm_r0_forward",
    "m0_forward",
    "gemm_h1_forward",
    "r1_forward",
    "gemm_a1_forward",
    "m1_forward",
    "readout",
)
SINGLE_LAYER_CHECKPOINTS = (
    "active_stream",
    "zbl",
    "r0_forward",
    "gemm_r0_forward",
    "m0_forward",
    "gemm_h1_forward",
    "readout",
)
FIELD_CHECKPOINTS = (
    "active_stream",
    "zbl",
    "r0_forward",
    "gemm_r0_forward",
    "m0_forward",
    "gemm_h1_product_forward",
    "field_composition",
    "gemm_h1_linear_up_forward",
    "r1_forward",
    "gemm_a1_forward",
    "m1_forward",
    "readout_scalar_forward",
    "readout",
)


def _backend():
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return native._kokkos_default_execution_space()


def _coordinates(evaluator, atoms):
    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    xyz = (
        atoms.positions[graph.sources]
        - atoms.positions[graph.receivers]
        + graph.shifts @ atoms.cell
    )
    return (
        np.asarray(xyz, dtype=np.float64).reshape(-1),
        np.asarray(np.linalg.norm(xyz, axis=1), dtype=np.float64),
    )


def _evaluate_cursor_reference(calculator, atoms):
    # Cursor inputs are host Cartesian vectors and radii. Use that same
    # geometry for the retained full evaluation so fractional reconstruction
    # and device rounding cannot change inputs to bitwise checkpoint checks.
    with patch.object(calculator, "_can_use_native_geometry", return_value=False):
        calculator.calculate(atoms, properties=["energy", "forces", "stress"])


def _prepare_graph(evaluator, atoms):
    graph = build_host_neighbor_graph(atoms, evaluator.r_cut)
    species = {int(z): index for index, z in enumerate(evaluator.atomic_numbers)}
    node_types = np.asarray([species[int(z)] for z in atoms.numbers], dtype=np.int32)
    evaluator._prepare_factorized_graph(
        len(atoms),
        node_types,
        graph.num_neigh,
        graph.sources.astype(np.int32),
        graph.neighbor_types(node_types),
    )


def _cursor(evaluator, atoms, field=None):
    xyz, radii = _coordinates(evaluator, atoms)
    return native._make_foundation_pipeline_cursor(
        evaluator,
        xyz,
        radii,
        None if field is None else np.asarray(field, dtype=np.float64),
    )


def _stepped_cursor(evaluator, atoms, field=None):
    cursor = _cursor(evaluator, atoms, field)
    cursor._poison_dynamic_outputs_for_testing()
    return cursor


def _valid(view, name):
    return view["fields"][name]["valid"]


def _retained(cursor):
    return cursor.capture_retained_state()


def _final_retained(cursor, atoms):
    cursor.capture_retained_state()
    cursor.reduce_results(float(atoms.get_volume()))
    return cursor.capture_state()


def _assert_compare(cursor, reference, fields=None):
    report = cursor.compare(reference, fields=fields)
    assert report["device_to_host_payload_bytes"] == 0
    assert report["structural_errors"] == [], report["structural_errors"]
    details = {name: report["fields"][name] for name in report["failing_fields"]}
    if details:
        print(json.dumps(details, indent=2, sort_keys=True))
    assert report["failing_fields"] == [], details
    assert report["ok"] is True
    return report


def _write_model(tmp_path_factory, name, model):
    path = tmp_path_factory.mktemp(name) / "model.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


def _close_pair(pair):
    for calculator in pair:
        calculator.evaluator = None
    gc.collect()


@contextmanager
def _policy_cursor(evaluator, atoms, policy, field=None):
    previous = evaluator.mh0_state_policy_request
    evaluator._set_mh0_state_policy(policy)
    cursor = _stepped_cursor(evaluator, atoms, field)
    try:
        yield cursor
    finally:
        evaluator._set_mh0_state_policy(previous)


def _route_policy_cursor(request, route, policy):
    if route == "two_layer":
        (_, stepped), atoms, _ = request.getfixturevalue("two_layer_pair")
        return _policy_cursor(stepped.evaluator, atoms, policy)
    if route == "single_layer":
        (_, stepped), atoms = request.getfixturevalue("single_layer_pair")
        return _policy_cursor(stepped.evaluator, atoms, policy)
    (_, stepped), atoms = request.getfixturevalue("field_pair")
    field = atoms.info["electric_field"]
    return _policy_cursor(stepped.evaluator, atoms, policy, field)


def _access_payload(stage):
    from symmetrix.foundation_pipeline_stages import get_stage_spec

    return {
        name: {
            "kind": entry.kind,
            "aliases": list(entry.aliases),
            "atomic": entry.atomic,
            "nonzero": entry.nonzero,
        }
        for name, entry in get_stage_spec(stage).access.items()
    }


def _validate_access(evaluator, stage, access, alias_class):
    evaluator._validate_foundation_reuse_access(
        stage, json.dumps(access, separators=(",", ":")), alias_class
    )


def _assert_access_refusal(evaluator, stage, access, alias_class, expected):
    with pytest.raises(ValueError) as error:
        _validate_access(evaluator, stage, access, alias_class)
    message = str(error.value)
    for fragment in (stage, *expected):
        assert fragment in message


@pytest.fixture(scope="module")
def two_layer_pair(tmp_path_factory):
    model_path = _write_model(
        tmp_path_factory, "foundation-cursor-two", _pipeline_capture_model()
    )
    pair = (_calculator(model_path), _calculator(model_path))
    pair[0].evaluator._set_mh0_state_policy("full-retention-v1")
    pair[1].evaluator._set_mh0_state_policy("full-retention-v1")
    atoms = _water_atoms()
    try:
        _evaluate_cursor_reference(pair[0], atoms)
        _prepare_graph(pair[1].evaluator, atoms)
        yield pair, atoms, model_path
    finally:
        _close_pair(pair)


@pytest.fixture(scope="module")
def single_layer_pair(tmp_path_factory):
    model_path = _write_model(
        tmp_path_factory,
        "foundation-cursor-single",
        _executable_single_layer_model(),
    )
    pair = (_calculator(model_path), _calculator(model_path))
    pair[0].evaluator._set_mh0_state_policy("full-retention-v1")
    pair[1].evaluator._set_mh0_state_policy("full-retention-v1")
    atoms = _water_atoms()
    try:
        _evaluate_cursor_reference(pair[0], atoms)
        _prepare_graph(pair[1].evaluator, atoms)
        yield pair, atoms
    finally:
        _close_pair(pair)


@contextmanager
def _staged_field_pair(model_path, records):
    atoms = _with_field(_dielectric_fixture(), [0.01, -0.02, 0.03])
    with (
        _open_staged_field(model_path, records) as full,
        _open_staged_field(model_path, records) as stepped,
    ):
        pair = (full, stepped)
        full.evaluator._set_mh0_state_policy("full-retention-v1")
        stepped.evaluator._set_mh0_state_policy("full-retention-v1")
        try:
            full.neighbor_skin = 0.0
            stepped.neighbor_skin = 0.0
            full.calculate(atoms, properties=["energy"])
            _prepare_graph(stepped.evaluator, atoms)
            yield pair, atoms
        finally:
            _close_pair(pair)


@pytest.fixture(scope="module")
def field_pair(staged_bundle):
    with _staged_field_pair(
        staged_bundle["model_path"], staged_bundle["records"]
    ) as pair:
        yield pair


@pytest.fixture(scope="module")
def deterministic_field_pair(staged_bundle, macefield_json_path):
    """``field_pair`` with ``r1_reverse`` on the deterministic host variant.

    The default host body scatters source-row adjoints under per-row spinlocks
    and drifts bitwise at two or more threads; the deterministic variant is
    host-only, so a device target keeps the default bundle.
    """

    records = staged_bundle["records"]
    if conftest.host_target_is_loaded():
        _, records = _prepare_staged_records(
            macefield_json_path,
            Path(os.environ["SYMMETRIX_JIT_CACHE"]),
            conftest.DETERMINISTIC_REVERSE_STAGE_VARIANTS,
        )
        reverse = next(record for record in records if record["stage"] == "r1_reverse")
        assert reverse["variant"] == "deterministic"
    with _staged_field_pair(staged_bundle["model_path"], records) as pair:
        yield pair


def test_forward_cursor_covers_gemm_produced_fields(two_layer_pair):
    (full, stepped), atoms, _ = two_layer_pair
    reference = _retained(_cursor(full.evaluator, atoms))
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    assert tuple(cursor.checkpoints()) == (
        TWO_LAYER_CHECKPOINTS + TWO_LAYER_REVERSE_CHECKPOINTS
    )
    expected = {
        "r0_forward": "phi0",
        "gemm_r0_forward": "a0",
        "m0_forward": "m0",
        "gemm_h1_forward": "h1",
        "r1_forward": "phi1",
        "gemm_a1_forward": "a1",
        "m1_forward": "m1",
    }
    for checkpoint in TWO_LAYER_CHECKPOINTS:
        info = cursor.step()
        assert info["checkpoint"] == checkpoint
        assert cursor.position() == checkpoint
        if checkpoint in expected:
            assert _valid(cursor.state_view(), expected[checkpoint])
    assert cursor.finished is False
    assert cursor.position() == "readout"
    _assert_compare(cursor, reference, FORWARD_FIELDS)


def test_forward_cursor_matches_retained_full_evaluation_state(two_layer_pair):
    (full, stepped), atoms, _ = two_layer_pair
    reference = _retained(_cursor(full.evaluator, atoms))
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_until("readout")
    view = cursor.state_view()
    assert view["checkpoint"] == "readout"
    for name in FORWARD_FIELDS:
        assert _valid(view, name)
        field = view["fields"][name]
        assert field["active_elements"] <= field["capacity_elements"]
    _assert_compare(cursor, reference, FORWARD_FIELDS)


# Single-layer shape fixtures at the promoted edge l_max=3. hidden_l_max 1 is
# the default shape ((L_max+1)^2 == 4, (edge_l_max+1)^2 == 16); hidden_l_max 2
# allocates (L_max+1)^2 == 9 node components and is where the historical
# four-component capture literal diverged from the declared topology.
SHAPE_CAPTURE_CASES = (
    ("C128-e3-L1-1l", 1, 4),
    ("C128-e3-L2-1l", 2, 9),
)


@pytest.fixture(scope="module")
def shape_capture_pairs(tmp_path_factory):
    built = {}
    for case_id, hidden_l_max, _ in SHAPE_CAPTURE_CASES:
        model_path = tmp_path_factory.mktemp(case_id) / f"{case_id}.json"
        model_path.write_text(
            json.dumps(make_shape_model(128, 3, hidden_l_max, 1), separators=(",", ":"))
        )
        pair = (_calculator(model_path), _calculator(model_path))
        for calculator in pair:
            calculator.evaluator._set_mh0_state_policy("full-retention-v1")
        atoms = _water_atoms()
        _evaluate_cursor_reference(pair[0], atoms)
        _prepare_graph(pair[1].evaluator, atoms)
        built[case_id] = (pair, atoms)
    yield built
    _close_pair([calculator for pair, _ in built.values() for calculator in pair])


@pytest.mark.parametrize("case_id,hidden_l_max,hidden_components", SHAPE_CAPTURE_CASES)
def test_capture_extents_derive_from_declared_topology(
    shape_capture_pairs, case_id, hidden_l_max, hidden_components
):
    (full, stepped), atoms = shape_capture_pairs[case_id]
    channels = 128
    nodes = len(atoms)
    # Capture path: the retained snapshot of the completed production run is
    # the reference packet; the stepped cursor replays the same transitions.
    reference = _retained(_cursor(full.evaluator, atoms))
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_all()
    # The capture packet and the state view must agree on m0/h1.
    _assert_compare(cursor, reference, ("m0", "h1"))
    view = cursor.state_view()
    for name in ("m0", "h1", "m0_adj", "h1_adj"):
        field = view["fields"][name]
        assert field["active_elements"] == nodes * hidden_components * channels
        assert field["capacity_elements"] == nodes * hidden_components * channels
    # Default edge harmonics (edge l_max=3 -> (3+1)^2 == 16) is identical to
    # the historical literal; two active species and the evaluator's own
    # model-derived R0 basis fix phi0's remaining axes.
    for name in ("a0", "a0_adj"):
        field = view["fields"][name]
        assert field["active_elements"] == nodes * 16 * channels
        assert field["capacity_elements"] == nodes * 16 * channels
    basis = int(dict(full.evaluator.foundation_pipeline_report)["r0_basis_width"])
    phi0 = view["fields"]["phi0"]
    assert phi0["active_elements"] == nodes * 16 * 2 * basis
    assert phi0["capacity_elements"] == nodes * 16 * 2 * basis


# The single-layer capture extent off the historical R0 basis: 32, and the
# non-multiple-of-32 48.
R0_BASIS_CAPTURE_CASES = (32, 48)


@pytest.mark.parametrize("r0_basis", R0_BASIS_CAPTURE_CASES)
def test_capture_extent_follows_the_r0_basis(tmp_path_factory, r0_basis):
    model = make_shape_model(128, 3, 1, 1, radial_hidden_width=r0_basis)
    basis = model["execution_contracts"]["R0"]["radial_embedding"]
    assert basis == r0_basis
    model_path = tmp_path_factory.mktemp(f"C128-e3-L1-1l-r{r0_basis}") / "model.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    calculator = _calculator(model_path)
    atoms = _water_atoms()
    try:
        _prepare_graph(calculator.evaluator, atoms)
        cursor = _stepped_cursor(calculator.evaluator, atoms)
        cursor.run_all()
        view = cursor.state_view()
        nodes = len(atoms)
        # Edge l_max=3 gives 16 harmonics and the model declares two species;
        # a0 stays per-channel while phi0 follows the declared R0 width.
        for name, per_node in (("phi0", 16 * 2 * basis), ("a0", 16 * 128)):
            field = view["fields"][name]
            assert field["active_elements"] == nodes * per_node, (r0_basis, name)
            assert field["capacity_elements"] == nodes * per_node, (r0_basis, name)
    finally:
        calculator.evaluator = None
        gc.collect()


# Two-layer capture shapes pinning the derived edge harmonic axis: the
# admitted edge l_max=1 case must expose (1+1)^2 == 4 components per node
# (a literal 16 over-allocates fourfold), and the default edge l_max=3 case
# must stay at (3+1)^2 == 16.
EDGE_HARMONIC_SLAB_CASES = (
    ("C128-e1-L1-2l", 1, 4, 64),
    ("C128-e3-L1-2l", 3, 16, 64),
    ("C128-e3-L1-2l-r32", 3, 16, 32),
    ("C128-e1-L1-2l-r48", 1, 4, 48),
)


@pytest.mark.parametrize(
    "case_id,edge_l_max,edge_harmonics,r0_basis", EDGE_HARMONIC_SLAB_CASES
)
def test_node_slab_capacities_derive_from_edge_l_max(
    tmp_path_factory, case_id, edge_l_max, edge_harmonics, r0_basis
):
    model = make_shape_model(128, edge_l_max, 1, 2, radial_hidden_width=r0_basis)
    model_path = tmp_path_factory.mktemp(case_id) / f"{case_id}.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    calculator = _calculator(model_path)
    atoms = _water_atoms()
    try:
        _prepare_graph(calculator.evaluator, atoms)
        cursor = _stepped_cursor(calculator.evaluator, atoms)
        cursor.run_all()
        view = cursor.state_view()
        nodes = len(atoms)
        channels = 128
        # phi0 carries the two active species and the R0 basis the model
        # declares in its R0 contract; a0 and a1 are per-channel. The
        # harmonic axis must be the declared (edge l_max + 1)^2 in every
        # slab the kernels index by it.
        basis = model["execution_contracts"]["R0"]["radial_embedding"]
        for name in ("phi0", "a0", "a1"):
            per_node = edge_harmonics * (2 * basis if name == "phi0" else channels)
            field = view["fields"][name]
            assert field["active_elements"] == nodes * per_node, (case_id, name)
            assert field["capacity_elements"] == nodes * per_node, (case_id, name)
    finally:
        calculator.evaluator = None
        gc.collect()


# The M-reverse alias guard must size each slab handed to its adjoint by its
# declared rows: a0 carries the edge harmonics and a1 the hidden harmonics.
# An adjoint slab seated directly after its primal is disjoint at exactly
# that extent; a fixed 16-row span refuses it below the historical edge
# l_max and refuses a1 at every shape.  The last case is the default-shape
# control, where the declared extent equals the historical span.
ALIAS_SEATING_CASES = (
    ("C128-e1-L1-1l", "a0", 4),
    ("C128-e1-L1-2l", "a0", 4),
    ("C128-e1-L1-2l", "a1", 4),
    ("C128-e2-L2-2l", "a1", 9),
    ("C128-e3-L1-2l", "a0", 16),
)


@pytest.mark.parametrize("case_id,primal,rows", ALIAS_SEATING_CASES)
def test_seated_adjoint_slab_passes_the_alias_guard_at_its_declared_extent(
    tmp_path, case_id, primal, rows
):
    case = case_by_id(case_id)
    model_path = tmp_path / f"{case_id}.json"
    model_path.write_text(
        json.dumps(
            make_shape_model(
                case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
            ),
            separators=(",", ":"),
        )
    )
    calculator = _calculator(model_path)
    calculator.evaluator._set_mh0_state_policy("full-retention-v1")
    atoms = _water_atoms()
    try:
        _prepare_graph(calculator.evaluator, atoms)
        cursor = _cursor(calculator.evaluator, atoms)
        adjoint = primal + "_adj"
        separation = cursor._seat_adjoint_after_primal_for_testing(adjoint)
        # One declared slab apart, so the seating discriminates the guard's
        # span from the historical one in every case but the control.
        assert separation == len(atoms) * rows * case.channels * 4
        cursor.run_all()
        assert cursor.state_view()["fields"][adjoint]["valid"] is True
    finally:
        calculator.evaluator = None
        gc.collect()


# The declared topology is per evaluator. It once lived in one process-wide
# table that every admission overwrote, so building a calculator for another
# edge l_max resized an earlier evaluator's logical workspace and left its
# next staged run with NaN outputs. The reverse order is whitelisted in
# conftest.py so both directions run in the default profile.
TOPOLOGY_OWNERSHIP_CASES = (
    ("C128-e3-L1-2l", "C128-e1-L1-2l"),
    ("C128-e1-L1-2l", "C128-e3-L1-2l"),
)


def _shape_model_path(path, case_id):
    case = case_by_id(case_id)
    path.write_text(
        json.dumps(
            make_shape_model(
                case.channels, case.edge_l_max, case.hidden_l_max, case.num_interactions
            ),
            separators=(",", ":"),
        )
    )
    return path


@pytest.mark.parametrize("kept_id,foreign_id", TOPOLOGY_OWNERSHIP_CASES)
def test_evaluator_keeps_its_own_topology_when_another_shape_is_admitted(
    kept_id, foreign_id, tmp_path
):
    kept_path = _shape_model_path(tmp_path / f"{kept_id}.json", kept_id)
    pair = (_calculator(kept_path), _calculator(kept_path))
    for calculator in pair:
        calculator.evaluator._set_mh0_state_policy("full-retention-v1")
    atoms = _water_atoms()
    try:
        _evaluate_cursor_reference(pair[0], atoms)
        _prepare_graph(pair[1].evaluator, atoms)
        reference = _retained(_cursor(pair[0].evaluator, atoms))
        _stepped_cursor(pair[1].evaluator, atoms).run_all()
        # The logical workspace is the topology-derived size: it shrank or grew
        # whenever another model's admission overwrote the shared table.
        declared = pair[1].evaluator.foundation_pipeline_report[
            "logical_workspace_bytes"
        ]

        foreign_path = _shape_model_path(tmp_path / f"{foreign_id}.json", foreign_id)
        foreign = _calculator(foreign_path)
        try:
            _prepare_graph(foreign.evaluator, atoms)
            _stepped_cursor(foreign.evaluator, atoms).run_all()
        finally:
            foreign.evaluator = None
            gc.collect()

        report = pair[1].evaluator.foundation_pipeline_report
        assert report["logical_workspace_bytes"] == declared
        kept = _stepped_cursor(pair[1].evaluator, atoms)
        kept.run_all()
        _assert_compare(kept, reference, FORWARD_FIELDS)
    finally:
        _close_pair(pair)


def test_cursor_rejects_interleaved_and_changed_graph_state(two_layer_pair):
    (full, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_until("zbl")
    stale_reference = cursor.capture_state()
    _cursor(stepped.evaluator, atoms).run_until("active_stream")
    for observe in (
        cursor.state_view,
        cursor.field_signatures,
        lambda: cursor.compare(stale_reference),
    ):
        with pytest.raises(RuntimeError, match="replaced by another evaluation"):
            observe()
    cursor.reset()
    cursor._poison_dynamic_outputs_for_testing()
    cursor.run_all()
    _assert_compare(cursor, _retained(_cursor(full.evaluator, atoms)), FORWARD_FIELDS)

    changed_reference = cursor.capture_state()
    try:
        stepped.get_potential_energy(atoms[:2])
        for observe in (
            cursor.state_view,
            cursor.field_signatures,
            lambda: cursor.compare(changed_reference),
            cursor.reset,
        ):
            with pytest.raises(RuntimeError, match="graph or stage tables changed"):
                observe()
    finally:
        _prepare_graph(stepped.evaluator, atoms)


def test_host_cursor_admits_complete_stage_set(two_layer_pair):
    if _backend() != "OpenMP":
        pytest.skip("host module admission requires the host execution space")
    (_, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    assert tuple(cursor.stage_ids) == tuple(range(9))
    cursor.run_all()
    assert tuple(cursor.report()["launch_stage_ids"]) == tuple(range(9))


def test_sm120_cursor_uses_independent_evaluator_state(two_layer_pair):
    if _backend() != "Cuda":
        pytest.skip("independent SM120 state requires the CUDA execution space")
    (full, stepped), atoms, _ = two_layer_pair
    assert full.evaluator is not stepped.evaluator
    reference = _retained(_cursor(full.evaluator, atoms))
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_all()
    report = _assert_compare(cursor, reference, FORWARD_FIELDS)
    node_policy = report["fields"]["node_energies"]
    assert node_policy["policy_source"] == "declared"
    assert node_policy["bitwise"] is False


def test_rehomed_runtime_helpers_preserve_identities(two_layer_pair):
    (full, _), _, model_path = two_layer_pair
    assert native._foundation_sha256_hex(b"") == hashlib.sha256(b"").hexdigest()
    payload = b'{"phi0":"read_only","a0":"overwrite"}'
    assert native._foundation_sha256_hex(payload) == hashlib.sha256(payload).hexdigest()
    assert (
        full.evaluator._model_file_sha256()
        == hashlib.sha256(model_path.read_bytes()).hexdigest()
    )
    assert full.evaluator._native_source_content_sha256()
    assert full.evaluator._native_source_content_sha256() != "unknown"


def test_single_layer_cursor_has_five_stages_and_no_r1_a1_m1(single_layer_pair):
    (_, stepped), atoms = single_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    assert tuple(cursor.stage_ids) == (0, 1, 4, 7, 8)
    assert tuple(cursor.checkpoints()) == (
        SINGLE_LAYER_CHECKPOINTS + SINGLE_LAYER_REVERSE_CHECKPOINTS
    )
    cursor.run_all()
    assert tuple(cursor.report()["launch_stage_ids"]) == (0, 1, 4, 7, 8)
    view = cursor.state_view()
    for name in ("phi1", "a1", "m1", "phi1_adj", "a1_adj", "m1_adj"):
        assert not _valid(view, name)
        assert view["fields"][name]["active_elements"] == 0


def test_single_layer_fused_readout_owns_h1_adjoint(single_layer_pair):
    (full, stepped), atoms = single_layer_pair
    reference = _retained(_cursor(full.evaluator, atoms))
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_until("m0_forward")
    assert not _valid(cursor.state_view(), "h1_adj")
    cursor.run_until("readout")
    assert _valid(cursor.state_view(), "h1_adj")
    _assert_compare(
        cursor, reference, ("h1", "h1_adj", "m0_scalar_adj", "node_energies")
    )


def test_field_cursor_covers_product_field_and_linear_up_forward(field_pair):
    (full, stepped), atoms = field_pair
    reference_cursor = _cursor(full.evaluator, atoms, atoms.info["electric_field"])
    reference_cursor.reset()
    reference_cursor.run_until("readout")
    reference = reference_cursor.capture_state()
    cursor = _stepped_cursor(stepped.evaluator, atoms, atoms.info["electric_field"])
    assert tuple(cursor.checkpoints()) == FIELD_CHECKPOINTS + FIELD_REVERSE_CHECKPOINTS
    cursor.run_until("gemm_h1_product_forward")
    assert _valid(cursor.state_view(), "h1_pre_field")
    assert not _valid(cursor.state_view(), "h1_pre_linear_up")
    cursor.run_until("field_composition")
    assert _valid(cursor.state_view(), "h1_pre_linear_up")
    assert not _valid(cursor.state_view(), "h1")
    cursor.run_until("readout")
    assert _valid(cursor.state_view(), "h1")
    field_z_names = tuple(
        name for name in cursor.state_view()["fields"] if name.startswith("field_z[")
    )
    assert field_z_names
    _assert_compare(
        cursor,
        reference,
        FORWARD_FIELDS + ("h1_pre_field", "h1_pre_linear_up") + field_z_names,
    )
    view = cursor.state_view()
    policy_name = "host" if _backend() == "OpenMP" else "sm_120"
    for name in ("h1_pre_field", "h1_pre_linear_up") + field_z_names:
        field = view["fields"][name]
        assert field["determinism"] == "deterministic"
        assert field["exact"] is True
        assert field["declared_policies"][policy_name] == {"atol": 0.0, "rtol": 0.0}


def test_field_workspace_excludes_unallocated_capacity(field_pair):
    (_, stepped), atoms = field_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms, atoms.info["electric_field"])
    cursor.run_until("readout")
    view = cursor.state_view()
    for name in (
        "h1_pre_field",
        "h1_pre_linear_up",
        "h1_pre_adj",
        "h1_pre_product_adj",
    ):
        field = view["fields"][name]
        assert field["active_elements"] <= field["capacity_elements"]
        assert np.prod(field["shape"], dtype=np.int64) == field["active_elements"]
    for name, field in view["fields"].items():
        if name.startswith("field_z["):
            assert field["valid"] is True
            assert field["active_elements"] <= field["capacity_elements"]
            assert np.prod(field["shape"], dtype=np.int64) == field["active_elements"]
    assert any(name.startswith("field_z[") for name in view["fields"])
    assert view["fields"]["h1_pre_adj"]["valid"] is False
    assert view["fields"]["h1_pre_product_adj"]["valid"] is False


def test_reverse_cursor_covers_gemm_and_final_force_corrections(two_layer_pair):
    (full, stepped), atoms, _ = two_layer_pair
    full.get_forces(atoms)
    full.get_stress(atoms)
    reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    assert tuple(cursor.checkpoints()) == (
        TWO_LAYER_CHECKPOINTS + TWO_LAYER_REVERSE_CHECKPOINTS
    )
    cursor.run_until("readout")
    assert not _valid(cursor.state_view(), "a1_adj")
    owners = (
        ("reverse_begin", "h1_adj"),
        ("m1_reverse", "a1_adj"),
        ("gemm_a1_reverse", "phi1_adj"),
        ("r1_reverse", "h1_adj"),
        ("gemm_h1_reverse", "m0_adj"),
        ("m0_reverse", "a0_adj"),
        ("gemm_r0_reverse", "phi0_adj"),
        ("r0_reverse", "directed_forces"),
        ("finalize", "directed_forces"),
    )
    for checkpoint, field in owners:
        cursor.run_until(checkpoint)
        assert _valid(cursor.state_view(), field), (checkpoint, field)
    assert not _valid(cursor.state_view(), "atom_forces")
    result = cursor.reduce_results(float(atoms.get_volume()))
    assert np.asarray(result["atom_forces"]).shape == (3 * len(atoms),)
    assert _valid(cursor.state_view(), "atom_forces")
    assert _valid(cursor.state_view(), "stress")
    assert tuple(cursor.report()["launch_stage_ids"]) == tuple(range(9))
    _assert_compare(cursor, reference, FORWARD_FIELDS + REVERSE_FIELDS + RESULT_FIELDS)


def test_full_run_and_stepped_evaluation_agree_under_route_policy(two_layer_pair):
    (full, run_all), atoms, model_path = two_layer_pair
    full.get_forces(atoms)
    full.get_stress(atoms)
    reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
    run_all_cursor = _stepped_cursor(run_all.evaluator, atoms)
    run_all_cursor.run_all()
    run_all_cursor.reduce_results(float(atoms.get_volume()))
    _assert_compare(run_all_cursor, reference)

    stepped = _calculator(model_path)
    stepped.evaluator._set_mh0_state_policy("full-retention-v1")
    try:
        _prepare_graph(stepped.evaluator, atoms)
        stepped_cursor = _stepped_cursor(stepped.evaluator, atoms)
        while not stepped_cursor.finished:
            stepped_cursor.step()
        stepped_cursor.reduce_results(float(atoms.get_volume()))
        _assert_compare(stepped_cursor, reference)
    finally:
        stepped.evaluator = None
        gc.collect()


def test_transition_integrity_replaces_capture_access_checks():
    import copy

    from test_pipeline_state import _field, _state

    contracts = (
        ("r1_reverse", "a1_adj", "read_only", "h1_adj", "read_modify_write"),
        ("readout", "h1", "read_only", "h1_adj", "writable"),
        (
            "field_reverse",
            "h1_pre_adj",
            "read_only",
            "h1_pre_product_adj",
            "writable",
        ),
    )
    for name, input_name, input_access, output_name, output_access in contracts:
        before = _state(
            "host",
            {
                input_name: _field(
                    [1.0, 2.0],
                    capacity_elements=4,
                    leading_guards=1,
                    trailing_guards=1,
                    leading_canary=0xA7,
                    trailing_canary=0x5C,
                ),
                output_name: _field(
                    [3.0, 4.0],
                    capacity_elements=4,
                    leading_guards=1,
                    trailing_guards=1,
                    leading_canary=0xA7,
                    trailing_canary=0x5C,
                ),
            },
            checkpoint=name,
        )
        access = {input_name: input_access, output_name: output_access}
        for storage_name, index, expected in (
            (input_name, 1, f"{input_name}:read_only_mutation"),
            (output_name, 3, f"{output_name}:logical_tail"),
            (output_name, 0, f"{output_name}:guard"),
        ):
            after = copy.deepcopy(before)
            after["fields"][storage_name]["storage"][index] = 99
            violations = native._verify_pipeline_transition_for_testing(
                before, after, {"name": name, "access": access}
            )
            assert expected in violations, (name, violations)


def test_native_transition_verifier_covers_real_aliases_and_output_validity(
    two_layer_pair,
):
    (_, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_until("gemm_r0_forward")
    fields = cursor.state_view()["fields"]
    signature = cursor.field_signatures()["a0"]
    assert signature["tail_elements"] == (
        fields["a0"]["capacity_elements"] - fields["a0"]["active_elements"]
    )
    before = cursor.capture_state()
    cursor.step()
    after = cursor.capture_state()
    assert (
        cursor.verify_transition(
            before,
            after,
            "m0_reverse",
            {"a0": "read_only", "a0_adj": "writable"},
        )
        == []
    )


@pytest.mark.parametrize(
    ("route", "pairs"),
    (
        ("two_layer", TWO_LAYER_REUSE_PAIRS),
        ("single_layer", SINGLE_LAYER_REUSE_PAIRS),
        ("macefield", TWO_LAYER_REUSE_PAIRS),
    ),
)
@pytest.mark.parametrize(
    ("policy", "relation"),
    (("full-retention-v1", "disjoint"), ("reuse-adjoints-v1", "exact")),
)
def test_state_policy_controls_foundation_alias_bindings(
    request, route, pairs, policy, relation
):
    with _route_policy_cursor(request, route, policy) as cursor:
        cursor.run_all()
        fields = cursor.state_view()["fields"]
        for adjoint, primal in pairs.items():
            assert fields[adjoint]["alias_relation"] == relation
            assert fields[primal]["alias_relation"] == relation
        if route == "two_layer" and policy == "reuse-adjoints-v1":
            assert fields["m1_adj"]["alias_relation"] == "disjoint"
            assert fields["m1"]["alias_relation"] == "disjoint"
        if route == "single_layer" and policy == "reuse-adjoints-v1":
            assert fields["h1_adj"]["alias_relation"] == "disjoint"
            assert fields["h1"]["alias_relation"] == "disjoint"
        if route == "macefield" and policy == "reuse-adjoints-v1":
            for name, field in fields.items():
                if (
                    name.startswith("h1_pre_")
                    or name.startswith("field_z[")
                    or name.startswith("field_adj_z[")
                ):
                    assert field["alias_group"] == ""
                    assert field["exact_alias_of"] == ""


@pytest.mark.parametrize(
    ("route", "pairs"),
    (
        ("two_layer", TWO_LAYER_REUSE_PAIRS),
        ("single_layer", SINGLE_LAYER_REUSE_PAIRS),
        ("macefield", TWO_LAYER_REUSE_PAIRS),
    ),
)
def test_reuse_bound_primals_are_invalid_at_finalize(request, route, pairs):
    with _route_policy_cursor(request, route, "reuse-adjoints-v1") as cursor:
        cursor.run_all()
        fields = cursor.state_view()["fields"]
        for primal in pairs.values():
            assert fields[primal]["valid"] is False
            with pytest.raises(ValueError, match=primal):
                cursor._state_field(primal)


def test_reuse_workspace_growth_rebinds_every_pair(two_layer_pair):
    from ase import Atoms

    _, _, model_path = two_layer_pair
    calculator = _calculator(model_path)
    evaluator = calculator.evaluator
    base = Atoms(
        "OH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=True,
    )
    try:
        evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        for nodes in (8, 24):
            atoms = base.repeat((1, 1, nodes // 2))
            _prepare_graph(evaluator, atoms)
            cursor = _stepped_cursor(evaluator, atoms)
            cursor.run_all()
            fields = cursor.state_view()["fields"]
            assert fields["phi0"]["capacity_elements"] >= nodes
            for adjoint, primal in TWO_LAYER_REUSE_PAIRS.items():
                assert fields[adjoint]["alias_relation"] == "exact"
                assert fields[primal]["alias_relation"] == "exact"
            del cursor
    finally:
        calculator.evaluator = None
        gc.collect()


def test_reuse_gate_refuses_primal_read_after_rebind(two_layer_pair):
    (_, stepped), _, _ = two_layer_pair
    access = _access_payload("r0_reverse")
    access["phi0"]["kind"] = "read_only"
    _assert_access_refusal(
        stepped.evaluator,
        "r0_reverse",
        access,
        "disjoint",
        ("phi0", "phi0_adj->phi0", "after slot 7"),
    )


def test_reuse_gate_refuses_adjoint_touch_before_first_writer(two_layer_pair):
    (_, stepped), _, _ = two_layer_pair
    access = _access_payload("m1_forward")
    access["a0_adj"]["kind"] = "read_only"
    _assert_access_refusal(
        stepped.evaluator,
        "m1_forward",
        access,
        "disjoint",
        ("a0_adj", "a0_adj->a0", "slot 7"),
    )


def test_reuse_gate_requires_same_slot_alias_declaration(two_layer_pair):
    (_, stepped), _, _ = two_layer_pair
    access = _access_payload("m0_reverse")
    access["a0"]["aliases"] = []
    access["a0_adj"]["aliases"] = []
    _assert_access_refusal(
        stepped.evaluator,
        "m0_reverse",
        access,
        "exact_or_disjoint",
        ("a0", "a0_adj->a0", "slot 7"),
    )


def test_reuse_gate_accepts_declared_same_slot_alias_and_production_bundle(
    two_layer_pair,
):
    (_, stepped), _, _ = two_layer_pair
    evaluator = stepped.evaluator
    _validate_access(
        evaluator, "m0_reverse", _access_payload("m0_reverse"), "exact_or_disjoint"
    )
    previous = evaluator.mh0_state_policy_request
    try:
        evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        evaluator._validate_foundation_reuse_access()
    finally:
        evaluator._set_mh0_state_policy(previous)


def test_reset_reproduces_initial_zbl_and_active_stream_state(two_layer_pair):
    (_, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_until("zbl")
    initial_fields = (
        "row_to_node",
        "receiver_offsets",
        "neigh_indices",
        "geometry",
        "inverse_density0",
        "directed_forces",
        "node_energies",
    )
    initial = {
        name: signature
        for name, signature in cursor.field_signatures().items()
        if name in initial_fields
    }
    cursor.run_all()
    first = cursor.reduce_results(float(atoms.get_volume()))
    generation = cursor.bundle_generation
    cursor.reset()
    assert cursor.bundle_generation == generation
    cursor._poison_dynamic_outputs_for_testing()
    cursor.run_until("zbl")
    repeated = {
        name: signature
        for name, signature in cursor.field_signatures().items()
        if name in initial_fields
    }
    assert repeated == initial
    cursor.run_all()
    second = cursor.reduce_results(float(atoms.get_volume()))
    for name in ("node_energies", "atom_forces", "stress"):
        np.testing.assert_allclose(second[name], first[name], rtol=1.0e-4, atol=1.0e-5)


def test_single_layer_reverse_cursor_matches_full_evaluation(single_layer_pair):
    (full, stepped), atoms = single_layer_pair
    full.get_forces(atoms)
    full.get_stress(atoms)
    reference = _final_retained(_cursor(full.evaluator, atoms), atoms)
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    assert tuple(cursor.checkpoints()) == (
        SINGLE_LAYER_CHECKPOINTS + SINGLE_LAYER_REVERSE_CHECKPOINTS
    )
    assert "m1_reverse" not in cursor.checkpoints()
    assert "reverse_begin" not in cursor.checkpoints()
    cursor.run_all()
    cursor.reduce_results(float(atoms.get_volume()))
    assert tuple(cursor.report()["launch_stage_ids"]) == (0, 1, 4, 7, 8)
    _assert_compare(cursor, reference)


def test_field_reverse_cursor_covers_all_h1_legs(deterministic_field_pair):
    """The stepped reverse walk matches the retained evaluation on every field.

    Both calculators load the deterministic host ``r1_reverse``, so the
    comparison is strict at any thread count.
    """

    (full, stepped), atoms = deterministic_field_pair
    field = atoms.info["electric_field"]
    full.calculate(atoms, properties=["energy", "forces", "stress", "polarization"])
    reference = _final_retained(_cursor(full.evaluator, atoms, field), atoms)
    cursor = _stepped_cursor(stepped.evaluator, atoms, field)
    assert tuple(cursor.checkpoints()) == FIELD_CHECKPOINTS + FIELD_REVERSE_CHECKPOINTS
    owners = (
        ("gemm_h1_linear_up_reverse", "h1_pre_adj"),
        ("readout_scalar_adjoint_injection", "h1_pre_adj"),
        ("field_reverse", "h1_pre_product_adj"),
        ("field_reverse", "electric_field_adj"),
        ("gemm_h1_product_reverse", "m0_adj"),
    )
    for checkpoint, name in owners:
        cursor.run_until(checkpoint)
        assert _valid(cursor.state_view(), name), (checkpoint, name)
    cursor.run_all()
    cursor.reduce_results(float(atoms.get_volume()))
    report = cursor.compare(reference)
    assert report["device_to_host_payload_bytes"] == 0
    assert report["structural_errors"] == [], report["structural_errors"]
    for name, field in cursor.state_view()["fields"].items():
        if name.startswith("field_z["):
            assert report["fields"][name]["policy_source"] == "declared"
            assert field["determinism"] == "atomic_dependent"
            assert field["exact"] is False
    if report["failing_fields"]:
        details = {name: report["fields"][name] for name in report["failing_fields"]}
        print(json.dumps(details, indent=2, sort_keys=True))
        assert report["failing_fields"] == [], details
    assert report["ok"] is True


def test_reduce_results_returns_owned_float64_arrays(two_layer_pair):
    """The reduction crosses the GIL as owned, contiguous float64 arrays."""

    (_, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_all()
    volume = float(atoms.get_volume())
    first = cursor.reduce_results(volume)
    shapes = {
        "node_energies": (len(atoms),),
        "atom_forces": (3 * len(atoms),),
        "stress": (9,),
        # The two-layer route carries no field coupling: both field results
        # stay empty.
        "polarization": (0,),
        "electric_field_adj": (0,),
    }
    for name, shape in shapes.items():
        value = first[name]
        assert isinstance(value, np.ndarray), name
        assert value.dtype == np.float64, name
        assert value.shape == shape, name
        assert value.flags.c_contiguous, name
        assert value.flags.owndata, name
    snapshot = {name: np.array(first[name], copy=True) for name in shapes}
    for name in shapes:
        first[name][...] = 12345.0
    second = cursor.reduce_results(volume)
    for name in shapes:
        np.testing.assert_array_equal(second[name], snapshot[name], err_msg=name)


def test_reset_cursor_geometry_update_matches_a_fresh_cursor(two_layer_pair):
    """A reused cursor with new in-place geometry equals a fresh cursor."""

    (_, stepped), atoms, _ = two_layer_pair
    moved = atoms.copy()
    moved.positions = moved.positions + np.array([0.01, -0.01, 0.005])
    xyz, radii = _coordinates(stepped.evaluator, moved)

    cursor = _stepped_cursor(stepped.evaluator, atoms)
    cursor.run_all()
    cursor.reduce_results(float(atoms.get_volume()))
    with pytest.raises(RuntimeError, match="reset"):
        cursor.update_geometry(xyz, radii)
    cursor.reset()
    with pytest.raises(ValueError, match="extents changed"):
        cursor.update_geometry(xyz[:-1], radii)
    cursor.update_geometry(xyz, radii)
    cursor.run_all()
    reused = cursor.reduce_results(float(moved.get_volume()))

    reference_cursor = _stepped_cursor(stepped.evaluator, moved)
    reference_cursor.run_all()
    reference = reference_cursor.reduce_results(float(moved.get_volume()))
    exact = _backend() == "OpenMP"
    for name in ("node_energies", "atom_forces", "stress"):
        np.testing.assert_allclose(
            reused[name],
            reference[name],
            rtol=0.0,
            atol=0.0 if exact or name == "node_energies" else 1.0e-6,
            err_msg=name,
        )


def test_field_repeat_and_reset_clear_electric_field_adj(field_pair):
    (_, stepped), atoms = field_pair
    field = atoms.info["electric_field"]
    cursor = _stepped_cursor(stepped.evaluator, atoms, field)
    cursor.run_all()
    first = cursor.reduce_results(float(atoms.get_volume()))
    cursor.reset()
    np.testing.assert_array_equal(
        np.asarray(stepped.evaluator.electric_field_adj), np.zeros(3)
    )
    cursor._poison_dynamic_outputs_for_testing()
    cursor.run_all()
    second = cursor.reduce_results(float(atoms.get_volume()))
    np.testing.assert_allclose(
        second["electric_field_adj"],
        first["electric_field_adj"],
        rtol=1.0e-4,
        atol=2.0e-7,
    )
    np.testing.assert_allclose(
        second["polarization"], first["polarization"], rtol=1.0e-4, atol=2.0e-7
    )


def test_field_polarization_is_published_once(field_pair):
    (_, stepped), atoms = field_pair
    field = atoms.info["electric_field"]
    cursor = _stepped_cursor(stepped.evaluator, atoms, field)
    cursor.run_until("field_reverse")
    assert not _valid(cursor.state_view(), "polarization")
    cursor.run_all()
    first = cursor.reduce_results(float(atoms.get_volume()))
    np.testing.assert_allclose(
        first["polarization"],
        -np.asarray(first["electric_field_adj"]) / float(atoms.get_volume()),
        rtol=0.0,
        atol=0.0,
    )
    for name in ("electric_field_adj", "polarization"):
        value = first[name]
        assert isinstance(value, np.ndarray), name
        assert value.dtype == np.float64, name
        assert value.shape == (3,), name
        assert value.flags.owndata, name
    second = cursor.reduce_results(float(atoms.get_volume()))
    np.testing.assert_array_equal(second["polarization"], first["polarization"])
    assert _valid(cursor.state_view(), "polarization")


def test_native_state_field_is_read_only_and_tracks_access_generation(two_layer_pair):
    (_, stepped), atoms, _ = two_layer_pair
    cursor = _stepped_cursor(stepped.evaluator, atoms)
    with pytest.raises(ValueError, match="phi0.*not valid"):
        cursor._state_field("phi0")
    initial_token = cursor._state_field_token()
    cursor.run_until("r0_forward")
    stepped_token = cursor._state_field_token()
    assert stepped_token > initial_token
    field = cursor._state_field("phi0")
    assert field.dtype == np.float32
    assert field.shape == tuple(cursor.state_view()["fields"]["phi0"]["shape"])
    assert field.flags.writeable is False
    if _backend() == "OpenMP":
        assert field.base is not None
    else:
        assert field.flags.owndata
    with pytest.raises(ValueError, match="unknown"):
        cursor._state_field("unknown")
    cursor.step()
    assert cursor._state_field_token() > stepped_token
    reset_token = cursor._state_field_token()
    cursor.reset()
    assert cursor._state_field_token() > reset_token


def test_live_policy_switch_detaches_reuse_bindings(two_layer_pair):
    """A live cursor survives a reuse-to-retention switch on its evaluator.

    The detach branch of the staged state-policy preparation runs while the
    cursor is alive: the bound adjoints must move to disjoint storage and
    the bound primals must be readable again.
    """

    (_, stepped), atoms, _ = two_layer_pair
    evaluator = stepped.evaluator
    previous = evaluator.mh0_state_policy_request
    try:
        evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        cursor = _stepped_cursor(evaluator, atoms)
        cursor.run_all()
        reused = cursor.state_view()["fields"]
        for adjoint, primal in TWO_LAYER_REUSE_PAIRS.items():
            assert reused[adjoint]["alias_relation"] == "exact"
            assert reused[primal]["alias_relation"] == "exact"
        evaluator._set_mh0_state_policy("full-retention-v1")
        cursor.reset()
        cursor._poison_dynamic_outputs_for_testing()
        cursor.run_all()
        retained = cursor.state_view()["fields"]
        for adjoint, primal in TWO_LAYER_REUSE_PAIRS.items():
            assert retained[adjoint]["alias_relation"] == "disjoint"
            assert retained[primal]["alias_relation"] == "disjoint"
            assert retained[primal]["valid"] is True
            assert retained[adjoint]["valid"] is True
        del cursor
    finally:
        evaluator._set_mh0_state_policy(previous)


@pytest.fixture(scope="module")
def two_layer_records(two_layer_pair, tmp_path_factory):
    """Per-stage load records for the two-layer model, host target."""

    import os

    from symmetrix import symmetrix as native_symmetrix
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_stage_artifact,
    )
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.pipeline_artifacts import _loaded_pipeline_target

    _, _, model_path = two_layer_pair
    cache_root = Path(
        os.environ.get("SYMMETRIX_JIT_CACHE")
        or tmp_path_factory.mktemp("two-layer-staged-cache")
    )
    model_data = json.loads(model_path.read_text())
    registry = load_foundation_stage_registry(None)
    order = registry.foundation_stage_order(model_data)
    target = _loaded_pipeline_target()
    variants = (
        registry.HOST_STAGE_VARIANTS
        if target == "host"
        else registry.DEFAULT_STAGE_VARIANTS
    )
    # The bundle loader compares each request's model-file identity with the
    # loaded evaluator's, so the records are built from a fresh evaluator
    # constructed from this model file.
    evaluator = native_symmetrix.MACEKokkosFloat(str(model_path))
    try:
        records = [
            prepare_foundation_stage_artifact(
                evaluator,
                model_data,
                stage,
                variant=variants[stage],
                cache_root=cache_root,
                registry=registry,
                target=target,
            )
            for stage in order
        ]
    finally:
        evaluator = None
    return records


def test_unpinning_to_the_staged_default_validates_the_access_table(
    two_layer_pair, two_layer_records
):
    """Unpinning a retained staged evaluator re-runs the reuse access gate.

    The refused crafted table loads while the request is pinned to
    retention; clearing the pin makes the staged default effective, so the
    policy setter must refuse the transition and leave the request, the
    pin, the module, and the table generation intact.
    """

    (_, stepped), _, _ = two_layer_pair
    evaluator = stepped.evaluator
    crafted = [dict(record) for record in two_layer_records]
    index = next(
        position
        for position, record in enumerate(crafted)
        if record["stage"] == "r0_reverse"
    )
    access = json.loads(crafted[index]["access"])
    access["phi0"]["kind"] = "read_only"
    crafted[index]["access"] = json.dumps(access, separators=(",", ":"))
    crafted[index]["access_sha256"] = hashlib.sha256(
        crafted[index]["access"].encode()
    ).hexdigest()
    evaluator._set_mh0_state_policy("full-retention-v1")
    evaluator._load_foundation_pipeline_bundle(crafted)
    request = evaluator.mh0_state_policy_request
    generation = int(evaluator.foundation_pipeline_report["table_generation"])
    try:
        with pytest.raises(ValueError, match="r0_reverse"):
            evaluator._set_mh0_state_policy("full-retention-v1", pin=False)
        assert evaluator.mh0_state_policy_request == request
        assert evaluator.mh0_state_policy == "full-retention-v1"
        assert (
            int(evaluator.foundation_pipeline_report["table_generation"]) == generation
        )
    finally:
        evaluator._set_mh0_state_policy("full-retention-v1")
        evaluator._load_foundation_pipeline_bundle(list(two_layer_records))


def test_walk_reads_the_active_edge_count_only_on_state_capture(single_layer_pair):
    """The compact edge count is a report value, not a walk input.

    Reading it mid-walk costs a blocking device-to-host copy plus a stream
    fence between the compact-stream fill and the first stage launch, so the
    walk must not read it; a state capture still reports the same extents.
    """
    (_, stepped), atoms = single_layer_pair
    cursor = _cursor(stepped.evaluator, atoms)
    cursor.run_all()
    assert cursor.active_edge_count_reads == 0
    view = cursor.state_view()
    assert cursor.active_edge_count_reads == 1
    edges = view["fields"]["neigh_indices"]
    assert 0 < edges["active_elements"] <= edges["capacity_elements"]
    geometry = view["fields"]["geometry"]
    assert geometry["active_elements"] == 4 * edges["active_elements"]
