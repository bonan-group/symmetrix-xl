"""Execution observers on the calculator's MH0 staged route.

With ``_set_factorized_observer(enabled, max_bytes)`` on, a staged evaluation
publishes the foundation walk's retained fields through
``evaluator.foundation_pipeline_observer`` and through the calculator's
``factorized_observer`` result key. The fields are the cursor's, not the
whole-module observer's: ``state_summary()`` names them and the copy happens
after ``run_all()``. Per-l R1 tile states and before/after force deltas stay a
named gap, so parity is asserted only for quantities both routes publish.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix

_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_OBSERVER_FIELDS = (
    "phi0",
    "a0",
    "m0",
    "h1",
    "phi1",
    "a1",
    "m1",
    "phi0_adj",
    "a0_adj",
    "m0_adj",
    "h1_adj",
    "phi1_adj",
    "a1_adj",
    "m1_adj",
)


def _write_model(directory: Path, name: str, model) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(model, separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("staged-observer-two-layer")
    return _write_model(directory, "model", _pipeline_capture_model())


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("staged-observer-single-layer")
    return _write_model(directory, "model", _executable_single_layer_model())


def _water_atoms():
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def _staged_calculator(model_path):
    return Symmetrix(str(model_path), dtype="float32", execution_pipeline="staged")


@contextlib.contextmanager
def _staged_evaluator(model_path):
    calculator = _staged_calculator(model_path)
    try:
        yield calculator.evaluator
    finally:
        calculator.evaluator = None


def _fields(evaluator):
    return evaluator.foundation_pipeline_observer


def _staged_node_to_row(calculator, atoms):
    """The staged receiver row of every atom, from the cursor's state view."""

    from symmetrix import pipeline_artifacts

    session = calculator._mh0_session_for(atoms, neighbor_backend="automatic")
    cursor = pipeline_artifacts.make_foundation_cursor(
        session._handle, session._graph, None
    )
    cursor.run_all()
    return np.asarray(cursor._state_field("node_to_row"))


def test_observer_setter_is_accepted_under_staged(two_layer_path):
    with _staged_evaluator(two_layer_path) as evaluator:
        evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        assert evaluator.factorized_observer_enabled
        # Enabling the observer pins full retention: no adjoint overwrites.
        assert evaluator.mh0_state_policy == "full-retention-v1"
        assert _fields(evaluator) == {}


def test_observer_refuses_reuse_by_name(two_layer_path):
    with _staged_evaluator(two_layer_path) as evaluator:
        evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        with pytest.raises(ValueError, match="full-retention-v1"):
            evaluator._set_mh0_state_policy("reuse-adjoints-v1")


def test_observer_refuses_to_override_a_pinned_reuse(two_layer_path):
    """A pinned ``reuse-adjoints-v1`` is an explicit request, not a default.

    The staged route reuses unpinned by default, so enabling the observer
    pins full retention; a caller that pinned reuse first is refused by name
    rather than silently overridden.
    """

    with _staged_evaluator(two_layer_path) as evaluator:
        evaluator._set_mh0_state_policy("reuse-adjoints-v1")
        assert evaluator.mh0_state_policy == "reuse-adjoints-v1"
        with pytest.raises(ValueError, match="full-retention-v1"):
            evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        assert not evaluator.factorized_observer_enabled
        assert evaluator.mh0_state_policy == "reuse-adjoints-v1"


def test_observer_bytes_equal_the_held_arrays(two_layer_path):
    calculator = _staged_calculator(two_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        fields = _fields(calculator.evaluator)
        assert tuple(fields) == _OBSERVER_FIELDS
        total = 0
        for name, entry in fields.items():
            assert entry["ready"], name
            array = np.asarray(entry["array"])
            assert array.dtype == np.float32
            assert array.shape == tuple(entry["shape"]), name
            assert array.nbytes == entry["bytes"], name
            total += int(entry["bytes"])
        assert total <= _DEFAULT_MAX_BYTES
    finally:
        calculator.evaluator = None


def _displaced_water_atoms():
    atoms = _water_atoms()
    atoms.positions[1] += [0.05, -0.02, 0.03]
    atoms.positions[2] += [-0.01, 0.04, -0.02]
    return atoms


def test_staged_calculator_publishes_observer_fields(two_layer_path):
    calculator = _staged_calculator(two_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        published = calculator.results["factorized_observer"]
        assert tuple(published) == _OBSERVER_FIELDS
        for name, entry in published.items():
            assert entry["ready"], name
            assert np.asarray(entry["array"]).dtype == np.float32
            assert np.asarray(entry["array"]).shape == tuple(entry["shape"]), name
            assert int(entry["bytes"]) == np.asarray(entry["array"]).nbytes
    finally:
        calculator.evaluator = None


def test_observer_fields_survive_a_later_evaluation(two_layer_path):
    calculator = _staged_calculator(two_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        snapshot = _fields(calculator.evaluator)
        first = {
            name: np.array(entry["array"], copy=True)
            for name, entry in snapshot.items()
        }
        calculator.calculate(_displaced_water_atoms(), properties=["energy", "forces"])
        # The published arrays are evaluator-owned copies, not views into the
        # slab the next walk overwrites.
        for name, entry in snapshot.items():
            np.testing.assert_array_equal(
                np.asarray(entry["array"]), first[name], err_msg=name
            )
        latest = _fields(calculator.evaluator)
        assert not np.array_equal(np.asarray(latest["a0"]["array"]), first["a0"])
    finally:
        calculator.evaluator = None


def test_observer_budget_marks_unfit_fields_not_ready(two_layer_path):
    budget = 16
    calculator = _staged_calculator(two_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, budget)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        fields = _fields(calculator.evaluator)
        assert tuple(fields) == _OBSERVER_FIELDS
        assert not any(entry["ready"] for entry in fields.values())
        for entry in fields.values():
            assert int(entry["bytes"]) == 0
            assert np.asarray(entry["array"]).size == 0
        assert sum(int(entry["bytes"]) for entry in fields.values()) <= budget
    finally:
        calculator.evaluator = None


# The whole-module observer publishes the A0/A1 products under its own names;
# the staged route publishes the cursor's names for the same quantities.
_PARITY_FIELDS = {
    "a0": ("r0_output", "r0_output_shape"),
    "a0_adj": ("r0_output_adjoint", "r0_output_shape"),
    "a1": ("output", "output_shape"),
    "a1_adj": ("output_adjoint", "output_shape"),
}


@pytest.mark.usefixtures("unpacked_r1")
def test_staged_observer_matches_whole_module(two_layer_path):
    """One multiset the two observers publish in two element orders.

    The two routes name the A0/A1 products differently and lay them out in
    different orders, so elementwise comparison is meaningless. The
    whole-module capture (``capture_standard_r0_output``) writes
    ``r0_output[(node*num_lm + lm)*channels + channel]``: node-major, with the
    harmonic slice ``lm = l**2 + m`` inside a node, in atom order. The staged
    slab (``AngularSlabDescriptor::offset``) is l-major:
    ``a0[((l**2*num_nodes) + row*(2*l+1) + m)*channels + channel]``, with the
    receiver row inside an l-slab, and that row axis is the species-sorted
    receiver row (``node_to_row``; ``[2, 0, 1]`` for this ``[O, H, H]``
    fixture), not the atom order. The invariant the two orders share is the
    sorted values: measured here the largest sorted difference is 6.1e-7 of
    the field's largest magnitude at 96 and 128 channels, so the gate is
    1e-5, sixteen times the worst measurement, with the field maximum as the
    absolute floor for the cancellation-dominated tails. Both routes also
    leave the same six harmonic components at exact zero on this geometry
    (``l**2 + m`` in ``(3, 4, 7, 10, 13, 15)``; they are nonzero once the
    geometry is displaced), which the equal zero counts pin. A flat l-major
    slab cannot be reshaped ``(node, harmonic, channel)``, so the shared zeros
    only look like one band under the reference's reshape.
    The evaluation that produced the fields is parity-correct as well: with
    both observers on, staged energy and forces equal whole-module's.
    """

    atoms = _water_atoms()
    properties = ["energy", "forces"]
    whole = Symmetrix(
        str(two_layer_path),
        dtype="float32",
        streamed_edges="factorized",
        execution_profile="speed",
    )
    staged = _staged_calculator(two_layer_path)
    try:
        whole.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        whole.calculate(atoms, properties=properties)
        expected = whole.evaluator._factorized_observer()
        assert expected["ready"]
        staged.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        staged.calculate(atoms, properties=properties)
        observed = _fields(staged.evaluator)
        for staged_name, (whole_name, shape_name) in _PARITY_FIELDS.items():
            shape = tuple(expected[shape_name])
            entry = observed[staged_name]
            assert entry["ready"], staged_name
            # The cursor's shape is the flat logical extent; the quantity must
            # cover the whole-module field's full element count.
            assert int(np.prod(entry["shape"])) == int(np.prod(shape)), staged_name
            actual = np.sort(np.asarray(entry["array"], dtype=np.float64))
            reference = np.sort(np.asarray(expected[whole_name], dtype=np.float64))
            assert actual.size == reference.size, staged_name
            assert np.all(np.isfinite(actual)), staged_name
            assert np.count_nonzero(actual) == np.count_nonzero(reference), staged_name
            scale = float(np.abs(reference).max()) if reference.size else 0.0
            np.testing.assert_allclose(
                actual,
                reference,
                rtol=1.0e-5,
                atol=1.0e-5 * scale,
                err_msg=staged_name,
            )
        np.testing.assert_allclose(
            np.asarray(staged.results["energy"], dtype=float),
            np.asarray(whole.results["energy"], dtype=float),
            rtol=2.0e-4,
            err_msg="energy",
        )
        np.testing.assert_allclose(
            np.asarray(staged.results["forces"], dtype=float),
            np.asarray(whole.results["forces"], dtype=float),
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg="forces",
        )
    finally:
        whole.evaluator = None
        staged.evaluator = None


def test_observer_capacity_profile_matches_the_default_evaluation(two_layer_path):
    """An explicit capacity plan with the observer reads like the default one.

    The staged default reuses unpinned; enabling the observer pins full
    retention. The explicit capacity profile is the arm that re-applies its
    implied plan, so its retained fields and its energy and forces must match
    the default evaluation that the shared plan produced.
    """

    atoms = _water_atoms()
    default = _staged_calculator(two_layer_path)
    try:
        default.calculate(atoms, properties=["energy", "forces"])
        energy = float(default.results["energy"])
        forces = np.asarray(default.results["forces"], dtype=float)
    finally:
        default.evaluator = None
    capacity = Symmetrix(
        str(two_layer_path),
        dtype="float32",
        execution_pipeline="staged",
        execution_profile="capacity",
    )
    try:
        capacity.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        capacity.calculate(atoms, properties=["energy", "forces"])
        fields = _fields(capacity.evaluator)
        assert tuple(fields) == _OBSERVER_FIELDS
        assert all(entry["ready"] for entry in fields.values())
        # The calculator caches the configured policy; the evaluator reports
        # the effective one after the observer pins retention.
        assert capacity.evaluator.mh0_state_policy == "full-retention-v1"
        assert float(capacity.results["energy"]) == pytest.approx(
            energy, rel=2.0e-4, abs=5.0e-4
        )
        np.testing.assert_allclose(
            np.asarray(capacity.results["forces"], dtype=float),
            forces,
            rtol=2.0e-4,
            atol=5.0e-4,
            err_msg="forces",
        )
    finally:
        capacity.evaluator = None


@pytest.mark.parametrize(
    "mode,options",
    [
        ("direct-speed", {"streamed_edges": "direct", "execution_profile": "speed"}),
        (
            "factorized-speed",
            {"streamed_edges": "factorized", "execution_profile": "speed"},
        ),
    ],
    ids=["direct-speed", "factorized-speed"],
)
@pytest.mark.usefixtures("unpacked_r1")
def test_staged_observer_matches_whole_module_in_documented_order(
    two_layer_path, mode, options
):
    """Applying the documented reorder reproduces the whole-module capture.

    The staged slab is l-major over the species-sorted receiver rows; the
    whole-module capture is node-major in atom order. Reordering the staged
    flat array with ``node_to_row`` must reproduce ``r0_output``/``output``
    and their adjoints elementwise. Both whole-module streamed-edge modes that
    serve the observer under the speed profile are pinned.
    """

    atoms = _water_atoms()
    whole = Symmetrix(str(two_layer_path), dtype="float32", **options)
    staged = _staged_calculator(two_layer_path)
    try:
        whole.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        whole.calculate(atoms, properties=["energy", "forces"])
        expected = whole.evaluator._factorized_observer()
        assert expected["ready"], mode
        staged.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        staged.calculate(atoms, properties=["energy", "forces"])
        observed = _fields(staged.evaluator)
        node_to_row = _staged_node_to_row(staged, atoms)
        for staged_name, (whole_name, shape_name) in _PARITY_FIELDS.items():
            entry = observed[staged_name]
            assert entry["ready"], staged_name
            reference = np.asarray(expected[whole_name], dtype=np.float64)
            actual = np.asarray(entry["array"], dtype=np.float64)
            nodes, num_lm, channels = (int(extent) for extent in expected[shape_name])
            l_max = int(round(np.sqrt(num_lm))) - 1
            assert (l_max + 1) ** 2 == num_lm, (l_max, num_lm)
            reordered = np.empty_like(reference)
            for node in range(nodes):
                row = int(node_to_row[node])
                for l in range(l_max + 1):
                    width = 2 * l + 1
                    for m in range(width):
                        source = (l * l * nodes + row * width + m) * channels
                        target = (node * num_lm + l * l + m) * channels
                        reordered[target : target + channels] = actual[
                            source : source + channels
                        ]
            scale = max(float(np.abs(reference).max()), 1.0e-30)
            np.testing.assert_allclose(
                reordered,
                reference,
                rtol=0.0,
                atol=1.0e-5 * scale,
                err_msg=staged_name,
            )
    finally:
        whole.evaluator = None
        staged.evaluator = None


def test_observer_budget_admits_leading_fields_and_refuses_the_rest(two_layer_path):
    """The budget's running sum admits a prefix and refuses the remainder.

    A budget equal to the leading fields' exact total leaves those fields
    ready; every later field fits the budget on its own but not the running
    sum, so each is published with no array and no bytes.
    """

    calculator = _staged_calculator(two_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        sizes = {
            name: int(entry["bytes"])
            for name, entry in _fields(calculator.evaluator).items()
        }
        names = tuple(sizes)
        admitted = 8
        budget = sum(sizes[name] for name in names[:admitted])
        calculator.evaluator._set_factorized_observer(True, budget)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        fields = _fields(calculator.evaluator)
        assert tuple(fields) == _OBSERVER_FIELDS
        for name in names[:admitted]:
            assert fields[name]["ready"], name
            assert int(fields[name]["bytes"]) == sizes[name], name
        refused = names[admitted:]
        for name in refused:
            assert not fields[name]["ready"], name
            assert int(fields[name]["bytes"]) == 0, name
            assert np.asarray(fields[name]["array"]).size == 0, name
        assert sum(int(fields[name]["bytes"]) for name in names) == budget
        # At least one refused field fits the budget alone: the running sum,
        # not the per-field size, refused it.
        assert any(sizes[name] <= budget for name in refused)
    finally:
        calculator.evaluator = None


_ONE_LAYER_RETAINED = (
    "phi0",
    "a0",
    "m0",
    "h1",
    "phi0_adj",
    "a0_adj",
    "m0_adj",
    "h1_adj",
)
_ONE_LAYER_UNRETAINED = (
    "phi1",
    "a1",
    "m1",
    "phi1_adj",
    "a1_adj",
    "m1_adj",
)


def test_one_layer_observer_publishes_r1_fields_not_ready(single_layer_path):
    """A one-layer walk has no R1 slabs; those fields are published not ready."""

    calculator = _staged_calculator(single_layer_path)
    try:
        calculator.evaluator._set_factorized_observer(True, _DEFAULT_MAX_BYTES)
        calculator.calculate(_water_atoms(), properties=["energy", "forces"])
        fields = _fields(calculator.evaluator)
        assert tuple(fields) == _OBSERVER_FIELDS
        for name in _ONE_LAYER_UNRETAINED:
            entry = fields[name]
            assert not entry["ready"], name
            assert int(entry["bytes"]) == 0, name
            assert np.asarray(entry["array"]).size == 0, name
        for name in _ONE_LAYER_RETAINED:
            assert fields[name]["ready"], name
    finally:
        calculator.evaluator = None
