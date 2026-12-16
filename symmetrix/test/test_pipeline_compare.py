"""Stateful lockstep comparison over public pipeline sessions.

These cases drive the public ``symmetrix.pipeline_compare`` API against real
Task-6 sessions for every built-in route (two-layer MH0, single-layer MH0,
MACEField, MH1).  They assert consumer-visible behavior only: checkpoint
coverage, policy precedence, exact compatibility, compact run history, halt
and explicit continuation, caller-owned session lifetime, and JSON-ready
reports without array payloads.  Synthetic descriptor dictionaries cover only
the schema edges that Task 1 already models.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

import conftest
from symmetrix.pipeline import CheckpointReport, PipelineSession
from symmetrix.pipeline_compare import (
    LockstepComparison,
    LockstepHaltedError,
    _plan_checkpoints,
    _read_only_mutations,
    _resolve_field_policy,
    _transition_access,
    common_checkpoints,
    compare_state,
)
from test_pipeline import (
    _atoms,
    _macefield_atoms,
    _pipeline,
    _production_source,
    _write_model,
)

FIELD = np.array([0.01, -0.02, 0.03], dtype=np.float64)

ROUTES = {
    "two_layer": ("two_layer", _atoms(), None, "finalize"),
    "single_layer": ("single_layer", _atoms(), None, "finalize"),
    "macefield": ("macefield", _macefield_atoms(), FIELD, "finalize"),
    "mh1": ("mh1", _atoms(False), None, "finished"),
}


def _build_model(directory: Path, name: str, factory, *args, **kwargs):
    return _write_model(directory, name, factory(*args, **kwargs))


@pytest.fixture(scope="module")
def model_paths(tmp_path_factory, macefield_model_path):
    from foundation_stage_test_utils import _pipeline_capture_model
    from symmetrix.extract_mace_data import extract_mace_data
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("pipeline-compare-models")
    _, mh1_data = _make_generalized_mh1(QUALIFIED_SHAPE)
    macefield_data = extract_mace_data(
        macefield_model_path, species=[7, 13], head="mp-dielectric"
    )
    return {
        "two_layer": _build_model(directory, "two-layer", _pipeline_capture_model),
        "two_layer_96": _build_model(
            directory, "two-layer-96", _pipeline_capture_model, channels=96
        ),
        "single_layer": _build_model(
            directory, "single-layer", _executable_single_layer_model
        ),
        "macefield": _build_model(directory, "macefield", lambda: macefield_data),
        "mh1": _build_model(directory, "mh1", lambda: mh1_data),
    }


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline-compare-cache")
    root.chmod(0o700)
    return root


def _pair(path, atoms, electric_field=None, cache_root=None, *, pin_reverse=False):
    pipeline = _pipeline(path, cache_root)
    with conftest.pin_deterministic_host_r1_reverse(pin_reverse) as pinned:
        sessions = (
            pipeline.prepare(atoms, electric_field=electric_field),
            pipeline.prepare(atoms, electric_field=electric_field),
        )
    for session in sessions if pinned else ():
        assert session.artifact_info("r1_reverse")["variant"] == "deterministic"
    return sessions


def _route_pair(route, model_paths, cache_root, *, pin_reverse=False):
    path, atoms, field, final = ROUTES[route]
    return (
        *_pair(
            model_paths[path],
            atoms,
            field,
            cache_root,
            pin_reverse=pin_reverse and route in ("two_layer", "macefield"),
        ),
        final,
    )


def _perturb_mh1_h1_messages(source):
    """Mutate the node program's declared read-only message input."""

    marker = (
        "    const Scalar* const linear_parameters =\n"
        "        static_cast<const Scalar*>(args->linear_parameters);\n"
    )
    assert marker in source
    if "__global__" in source:
        injection = marker + (
            "    if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) {\n"
            "        static_cast<Scalar*>(const_cast<void*>(args->messages))[0] += Scalar(1);\n"
            "    }\n"
        )
    else:
        injection = marker + (
            "    static_cast<Scalar*>(const_cast<void*>(args->messages))[0] += Scalar(1);\n"
        )
    return source.replace(marker, injection)


def _json_ready(value):
    """Assert a report document is JSON-serializable and carries no arrays."""

    def walk(node, path="$"):
        assert not isinstance(node, np.ndarray), f"array payload at {path}"
        assert not isinstance(node, (bytes, bytearray)), f"bytes payload at {path}"
        if isinstance(node, dict):
            for key, item in node.items():
                assert isinstance(key, str), f"non-string key at {path}"
                walk(item, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")
        else:
            assert node is None or isinstance(
                node, (bool, int, float, str)
            ), f"non-scalar report value at {path}: {type(node)!r}"

    walk(value)
    return json.loads(json.dumps(value))


def _declare_read_only(session, stage, field, *, aliases=None):
    """Declare one real artifact field read-only for a negative contract test.

    The route access contract is the declaration source the runner consumes;
    replacing one entry lets a real transition expose a mutation without
    changing Task-1 schema or mocking the runner. ``aliases`` overrides the
    declared alias partners when a test needs to remove the overwrite pairing.
    """

    record = session._prepared.full_records[stage]
    access = json.loads(record["access"])
    entry = dict(access.get(field, {}))
    entry["kind"] = "read_only"
    if aliases is not None:
        entry["aliases"] = list(aliases)
    entry.setdefault("aliases", [])
    entry.setdefault("atomic", False)
    entry.setdefault("nonzero", False)
    access[field] = entry
    record["access"] = json.dumps(access, separators=(",", ":"), sort_keys=True)


def _perturb_r0_reverse(source):
    """One harmless additive term in the MH0 force-gradient stage.

    ``r0_reverse`` only reads its inputs and read-modify-writes
    ``directed_forces``, so the downstream exact fields stay bitwise while the
    atomic/dependent force fields drift.
    """

    host_marker = "tg_T[0][b] += aC_T[3][b];"
    if host_marker in source:
        return source.replace(host_marker, "tg_T[0][b] += aC_T[3][b] + 1.0e-3f;", 1)
    device_marker = "tg[0] = aC[3];"
    assert device_marker in source
    return source.replace(device_marker, "tg[0] = aC[3] + 1.0e-3f;", 1)


def _perturb_r0_reverse_tail(source):
    """Write one retained geometry element without changing active numerics."""

    host_marker = "const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;"
    device_marker = (
        "void symmetrix_foundation_r0_reverse("
        "SymmetrixFoundationPipelineArgsV1 packet)\n{"
    )
    if host_marker in source:
        marker = host_marker
    else:
        assert device_marker in source
        marker = device_marker
    injection = (
        marker
        + """
    const long long active_edges = packet.receiver_offsets[packet.nodes];
    if (packet.edges > active_edges)
        const_cast<float*>(packet.geometry)[4 * active_edges] = 42.0f;
"""
    )
    return source.replace(marker, injection, 1)


class _PhantomCheckpointSession(PipelineSession):
    """Test-only development session that exposes one extra checkpoint.

    The built-in routes never differ in checkpoint sets for one route, so a
    development-only intermediate checkpoint is injected by borrowing a real
    session.  The phantom step does not advance the native cursor; it only
    proves that the runner advances each side through its own sequence, with
    every real transition still verified.
    """

    def __init__(self, session, *, after, name):
        self.__dict__.update(session.__dict__)
        self._phantom_after = after
        self._phantom_name = name
        self._phantom_emitted = False

    @property
    def checkpoints(self):
        with self._operation():
            names = list(self._cursor.checkpoints())
            names.insert(names.index(self._phantom_after) + 1, self._phantom_name)
            return tuple(names)

    @property
    def position(self):
        with self._operation():
            if self._phantom_emitted and self._cursor.position() == self._phantom_after:
                return self._phantom_name
            return str(self._cursor.position())

    def step(self):
        self._check_thread()
        self._check_closed()
        if not self._phantom_emitted and self._cursor.position() == self._phantom_after:
            with self._operation():
                self._phantom_emitted = True
                return CheckpointReport(checkpoint=self._phantom_name)
        return PipelineSession.step(self)

    def reset(self):
        PipelineSession.reset(self)
        self._phantom_emitted = False


# -- pure checkpoint/policy/mutation planning ------------------------------


def test_common_checkpoints_is_the_ordered_compatible_intersection():
    assert common_checkpoints(("a", "b", "c"), ("b", "c", "d")) == ("b", "c")
    with pytest.raises(ValueError, match="order"):
        common_checkpoints(("a", "b"), ("b", "a"))
    with pytest.raises(ValueError, match="order"):
        common_checkpoints(("a", "b", "c"), ("c", "b", "a", "x"))


def test_plan_checkpoints_requires_full_reference_coverage_by_default():
    with pytest.raises(ValueError, match="missing|does not expose"):
        _plan_checkpoints(("a", "b", "c"), ("a", "c"), None)
    planned, omitted, reduced = _plan_checkpoints(
        ("a", "b", "c"), ("a", "b", "c", "dev_only"), None
    )
    assert planned == ("a", "b", "c")
    assert omitted == ()
    assert reduced is False


def test_plan_checkpoints_accepts_only_an_explicit_ordered_subset():
    planned, omitted, reduced = _plan_checkpoints(
        ("a", "b", "c", "d"), ("a", "b", "c", "d"), ("b", "d")
    )
    assert planned == ("b", "d")
    assert omitted == ("a", "c")
    assert reduced is True
    with pytest.raises(ValueError, match="duplicate"):
        _plan_checkpoints(("a", "b"), ("a", "b"), ("a", "a"))
    with pytest.raises(ValueError, match="order"):
        _plan_checkpoints(("a", "b"), ("a", "b"), ("b", "a"))
    with pytest.raises(ValueError, match="reference"):
        _plan_checkpoints(("a", "b"), ("a", "b"), ("c",))
    with pytest.raises(ValueError, match="development"):
        _plan_checkpoints(("a", "b"), ("b",), ("a", "b"))


def test_field_policy_precedence_and_sm120_atomic_safeguard():
    declared = {
        "dtype": "float32",
        "determinism": "deterministic",
        "declared_policies": {"host": {"atol": 0.0, "rtol": 0.0}},
    }
    source, policy = _resolve_field_policy(declared, "host", 1.0e6, 1.0e6, None)
    assert source == "declared"
    assert policy is None

    undeclared = {
        "dtype": "float32",
        "determinism": "deterministic",
        "declared_policies": {},
    }
    source, policy = _resolve_field_policy(undeclared, "host", 1.0e-3, 1.0e-4, None)
    assert source == "scalar"
    assert policy == {"atol": 1.0e-3, "rtol": 1.0e-4}

    source, policy = _resolve_field_policy(
        undeclared, "host", 0.0, 0.0, {"atol": 2.0, "rtol": 0.0}
    )
    assert source == "override"
    assert policy == {"atol": 2.0, "rtol": 0.0}

    atomic_without_declaration = {
        "dtype": "float32",
        "determinism": "atomic",
        "declared_policies": {},
    }
    with pytest.raises(ValueError, match="sm_120"):
        _resolve_field_policy(atomic_without_declaration, "sm_120", 1.0e6, 1.0e6, None)
    atomic = {
        "dtype": "float32",
        "determinism": "atomic",
        "declared_policies": {"sm_120": {"atol": 1.0e-4, "rtol": 1.0e-3}},
    }
    source, policy = _resolve_field_policy(atomic, "sm_120", 0.0, 0.0, None)
    assert source == "declared"
    assert policy is None
    source, policy = _resolve_field_policy(atomic, "sm_120", 0.0, 0.0, {"atol": 1.0})
    assert source == "override"


def test_gfx_atomic_policy_requires_declared_drift():
    field = {
        "name": "atom_forces",
        "determinism": "atomic_dependent",
        "declared_policies": {"host": {"atol": 0.0, "rtol": 0.0}},
    }
    with pytest.raises(ValueError, match="atom_forces.*gfx1151"):
        _resolve_field_policy(field, "gfx1151", 0.0, 0.0, None)


def test_read_only_mutations_use_compact_signatures():
    before = {"phi0": {"elements": 2, "sum0": 1, "sum1": 2}}
    same = {"phi0": {"elements": 2, "sum0": 1, "sum1": 2}}
    changed = {"phi0": {"elements": 2, "sum0": 9, "sum1": 2}}
    assert _read_only_mutations(before, same, {"phi0": "read_only"}) == []
    assert _read_only_mutations(before, changed, {"phi0": "writable"}) == []
    assert _read_only_mutations(before, changed, {"phi0": "read_only"}) == [
        "phi0:read_only_mutation"
    ]
    # A resource that was signed before and disappears lost validity; a
    # resource that only becomes signed after was not valid before.
    assert _read_only_mutations(before, {}, {"phi0": "read_only"}) == ["phi0:validity"]
    assert _read_only_mutations({}, before, {"phi0": "read_only"}) == []


def test_alias_overwrite_partner_active_requires_exact_same_group():
    from symmetrix.pipeline_compare import _alias_overwrite_partner_active

    partners = {"a1": frozenset({"a1_adj"})}
    primal = {"alias_relation": "exact", "alias_group": "a1|a1_adj", "valid": True}
    partner = {"alias_relation": "exact", "alias_group": "a1|a1_adj", "valid": False}
    assert (
        _alias_overwrite_partner_active(
            "a1", {"a1": primal, "a1_adj": partner}, partners
        )
        is True
    )
    # The reuse handover is the only exact alias; a disjoint or unmarked pair
    # means some other writer claimed the storage.
    assert (
        _alias_overwrite_partner_active(
            "a1",
            {"a1": primal, "a1_adj": {**partner, "alias_relation": "disjoint"}},
            partners,
        )
        is False
    )
    unmarked = {key: value for key, value in partner.items() if key != "alias_relation"}
    assert (
        _alias_overwrite_partner_active(
            "a1", {"a1": primal, "a1_adj": unmarked}, partners
        )
        is False
    )
    assert (
        _alias_overwrite_partner_active(
            "a1", {"a1": {**primal, "alias_group": ""}, "a1_adj": partner}, partners
        )
        is False
    )
    group_missing = {
        key: value for key, value in partner.items() if key != "alias_group"
    }
    assert (
        _alias_overwrite_partner_active(
            "a1", {"a1": primal, "a1_adj": group_missing}, partners
        )
        is False
    )
    # An exact pair that names no group on either side declares no shared
    # storage: the group, not the relation alone, marks the handover.
    groupless_primal = {
        key: value for key, value in primal.items() if key != "alias_group"
    }
    assert (
        _alias_overwrite_partner_active(
            "a1", {"a1": groupless_primal, "a1_adj": group_missing}, partners
        )
        is False
    )
    assert (
        _alias_overwrite_partner_active(
            "a1",
            {"a1": primal, "a1_adj": {**partner, "alias_group": "other"}},
            partners,
        )
        is False
    )
    assert _alias_overwrite_partner_active("a1", {"a1": primal}, partners) is False
    assert (
        _alias_overwrite_partner_active("a1", {"a1": primal, "a1_adj": partner}, {})
        is False
    )


def test_logical_tail_signatures_are_distinct_from_active_payloads():
    from symmetrix.pipeline_compare import _logical_tail_mutations

    before = {
        "geometry": {
            "elements": 8,
            "sum0": 1,
            "sum1": 2,
            "tail_elements": 4,
            "tail_sum0": 3,
            "tail_sum1": 4,
        }
    }
    active_changed = {"geometry": {**before["geometry"], "sum0": 9}}
    tail_changed = {"geometry": {**before["geometry"], "tail_sum0": 9}}
    assert _read_only_mutations(before, tail_changed, {"geometry": "read_only"}) == []
    assert (
        _logical_tail_mutations(before, active_changed, {"geometry": "writable"}) == []
    )
    assert _logical_tail_mutations(before, tail_changed, {"geometry": "writable"}) == [
        "geometry:logical_tail"
    ]
    assert _logical_tail_mutations(before, tail_changed, {"geometry": "read_only"}) == [
        "geometry:logical_tail"
    ]
    assert _logical_tail_mutations(before, tail_changed, {"geometry": "unused"}) == []


# -- full runs over every route --------------------------------------------


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_identical_sessions_compare_every_checkpoint(route, model_paths, cache_root):
    reference, development, final = _route_pair(
        route, model_paths, cache_root, pin_reverse=True
    )
    try:
        checkpoints = reference.checkpoints
        assert development.checkpoints == checkpoints
        with LockstepComparison(reference, development) as run:
            report = run.run()
            document = _json_ready(report.to_dict())
            assert document["checkpoints"] == list(checkpoints)
            assert document["omitted_checkpoints"] == []
            assert document["reduced_coverage"] is False
            assert document["halted"] is False, (
                document["first_failure"],
                document["steps"][-1]["transitions"],
            )
            assert document["finished"] is True
            # Deterministic fields are bitwise; SM120 atomic fields may drift
            # within their declared policy even for two identical sessions.
            if reference.state_summary()["backend"] == "host":
                assert document["first_drift"] is None
            assert document["first_failure"] is None
            assert len(document["steps"]) == len(checkpoints)
            for step in document["steps"]:
                assert step["ok"] is True, step
                assert step["mutations"]["reference"] == []
                assert step["mutations"]["development"] == []
            final_step = document["steps"][-1]
            assert final_step["checkpoint"] == checkpoints[-1]
            assert final_step["comparison"]["ok"] is True
            assert final_step["comparison"]["structural_errors"] == []
            assert final_step["comparison"]["failing_fields"] == []
            assert document["final"]["checkpoint"] == checkpoints[-1]
            assert document["final"]["ok"] is True
            assert document["final"]["finished"] == {
                "reference": True,
                "development": True,
            }
            for entry in document["final"]["fields"].values():
                assert "max_abs_reference" in entry
                assert "max_ulp_distance" in entry
                assert "bitwise_drift_count" in entry
                assert "first_bitwise_drift_index" in entry
                assert "mismatch_count" in entry
                assert "compared_elements" in entry
            fields = final_step["comparison"]["fields"]
            if route == "macefield":
                for name in (
                    "electric_field_adj",
                    "polarization",
                    "field_adjoint_partial",
                ):
                    assert name in fields
            if route == "mh1":
                assert any(
                    name.startswith("l1.") or name in ("node_energies",)
                    for name in fields
                )
                assert "finished" in fields
            if route in ("two_layer", "macefield"):
                assert "directed_forces" in fields
        assert reference.position == final
        assert development.position == final
    finally:
        development.close()
        reference.close()


def _product_atoms():
    """320-atom perturbed cubic SrTiO3 (repeat 4), the product-like fixture."""

    atoms = Atoms(
        symbols=("Sr", "Ti", "O", "O", "O"),
        scaled_positions=(
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ),
        cell=np.eye(3) * 3.905,
        pbc=True,
    ).repeat((4, 4, 4))
    atoms.rattle(stdev=0.01, seed=17)
    return atoms


def _in_skin_positions(atoms):
    """Deterministic <=0.05 A update, well inside the 0.25 A half-skin bound."""

    indices = np.arange(len(atoms))
    displacement = 0.05 * np.sin(0.37 + 0.11 * indices)
    return atoms.positions + displacement[:, None] * np.eye(3)[indices % 3]


@pytest.fixture(scope="module")
def product_model_path(tmp_path_factory):
    from test_mh1 import _make_generalized_mh1
    from test_mh1_pipeline_forward import QUALIFIED_SHAPE

    directory = tmp_path_factory.mktemp("pipeline-compare-product-mh1")
    _, data = _make_generalized_mh1(
        QUALIFIED_SHAPE, num_elements=3, atomic_numbers=[8, 22, 38]
    )
    return _build_model(directory, "mh1-product", lambda: data)


def test_mh1_product_lockstep_across_geometry_update(product_model_path, cache_root):
    """The 320-atom product route stays bitwise across one in-skin update.

    Both sessions are prepared from the same atoms because a lockstep run
    requires the same prepare-time candidate graph identity; each then receives
    the same single in-skin ``update_geometry`` before its first evaluation.
    The updated-versus-freshly-prepared bitwise contract is covered separately
    by ``test_mh1_geometry_update.py``. Every checkpoint must advance together
    through the live MH-1 lifecycle, finished on both sides, with no omitted
    checkpoint and no policy failure.
    """

    atoms = _product_atoms()
    moved_positions = _in_skin_positions(atoms)
    pipeline = _pipeline(product_model_path, cache_root, neighbor_skin=0.5)
    reference = pipeline.prepare(atoms)
    development = pipeline.prepare(atoms)
    try:
        checkpoints = reference.checkpoints
        # The ZBL-free generalized fixture exposes the 28 distinct live
        # checkpoints: 14 forward transitions plus the 14 reverse transitions
        # after `reverse_begin` (`forward_complete` is the shared marker). The
        # retained basis is an ordered cursor transition: `retained_product`
        # follows `h1_forward`, `h1_product_seed` precedes `h1_reverse`, and
        # `h0_product_seed` sits between `fold` and `h0_reverse`. A released
        # MH-1 checkpoint additionally runs the `zbl` reverse stage.
        assert checkpoints == (
            "begin",
            "embedding",
            "h0_up",
            "h0_route",
            "r0_forward",
            "h0_forward",
            "h1_up",
            "h1_probe",
            "r1_forward",
            "h1_forward",
            "retained_product",
            "readout",
            "energy_tail",
            "forward_complete",
            "reverse_begin",
            "h1_product_seed",
            "h1_reverse",
            "m1_reverse",
            "r1_reverse",
            "fold",
            "h0_product_seed",
            "h0_reverse",
            "m0_reverse",
            "r0_reverse",
            "node_forces",
            "stress",
            "directed_forces",
            "finished",
        )
        for session in (reference, development):
            session.update_geometry(moved_positions)
        with LockstepComparison(reference, development) as run:
            document = _json_ready(run.run().to_dict())
        assert document["checkpoints"] == list(checkpoints)
        assert document["omitted_checkpoints"] == []
        assert document["halted"] is False, (
            document["first_failure"],
            document["steps"][-1]["transitions"],
        )
        assert document["finished"] is True
        assert document["first_failure"] is None
        assert len(document["steps"]) == len(checkpoints)
        for step in document["steps"]:
            assert step["ok"] is True, step
            assert not any(
                entry["policy_failed"]
                for entry in step["comparison"]["fields"].values()
            ), step
            assert step["mutations"]["reference"] == []
            assert step["mutations"]["development"] == []
        final_step = document["steps"][-1]
        assert final_step["checkpoint"] == checkpoints[-1] == "finished"
        assert final_step["comparison"]["ok"] is True
        assert final_step["comparison"]["structural_errors"] == []
        assert final_step["comparison"]["failing_fields"] == []
        assert document["final"]["checkpoint"] == "finished"
        assert document["final"]["ok"] is True
        assert document["final"]["finished"] == {
            "reference": True,
            "development": True,
        }
        assert document["final"]["failing_fields"] == []
        assert document["final"]["structural_errors"] == []
        # Host arithmetic is bitwise; the SM120 route declares a tolerance for
        # atomic-dependent fields and may drift even between identical
        # sessions, so the device arm proves the declared policy instead.
        backend = reference.state_summary()["backend"]
        for name in ("node_energies", "node_forces", "directed_forces", "stress"):
            if backend == "host":
                np.testing.assert_array_equal(
                    development.state_array(name), reference.state_array(name)
                )
            else:
                assert (
                    final_step["comparison"]["fields"][name]["policy_failed"] is False
                )
        assert reference.position == development.position == "finished"
    finally:
        development.close()
        reference.close()


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_route_exposes_positive_stable_native_workspace(
    route, model_paths, cache_root
):
    # Every built-in route now publishes the same cursor property: the exact
    # retained native pipeline workspace for its prepared graph. It must be
    # positive and survive reset without reallocation.
    reference, development, final = _route_pair(route, model_paths, cache_root)
    try:
        for session in (reference, development):
            session.run_until(final)
            warm = session._cursor.workspace_bytes
            assert isinstance(warm, int)
            assert warm > 0
            session.reset()
            assert session._cursor.workspace_bytes == warm
            session.run_until(final)
            assert session._cursor.workspace_bytes == warm
    finally:
        development.close()
        reference.close()


def _mh1_pair(model_paths, cache_root):
    return _pair(model_paths["mh1"], _atoms(False), None, cache_root)


def _valid_fields(session):
    return {
        name
        for name, entry in session._cursor.state_view()["fields"].items()
        if entry["valid"]
    }


def test_mh1_early_checkpoints_compare_every_default_field(model_paths, cache_root):
    reference, development = _mh1_pair(model_paths, cache_root)
    try:
        with LockstepComparison(
            reference, development, checkpoints=["begin", "embedding"]
        ) as run:
            report = run.run()
            document = _json_ready(report.to_dict())
            assert document["halted"] is False
            assert document["finished"] is True
            assert document["first_failure"] is None
            assert document["first_drift"] is None
            assert [step["checkpoint"] for step in document["steps"]] == [
                "begin",
                "embedding",
            ]
            expected = set(_valid_fields(reference))
            assert expected == {"node_embeddings"}
            assert set(document["steps"][-1]["comparison"]["fields"]) == expected
    finally:
        development.close()
        reference.close()


def test_mh1_default_comparison_covers_exact_valid_common_field_set(
    model_paths, cache_root
):
    reference, development = _mh1_pair(model_paths, cache_root)
    try:
        reference.run_until("finished")
        development.run_until("finished")
        expected = _valid_fields(reference) & _valid_fields(development)
        assert "finished" in expected
        report = compare_state(reference, development)
        document = _json_ready(report.to_dict())
        assert report.ok is True
        assert document["coverage_reduced"] is False
        assert set(document["fields"]) == expected
        assert document["structural_errors"] == []
        assert document["failing_fields"] == []
        assert document["fields"]["finished"]["policy_failed"] is False
    finally:
        development.close()
        reference.close()


# -- stateless comparison and reduction ------------------------------------


def test_compare_state_is_stateless_and_reports_policy_precedence(
    model_paths, cache_root
):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    try:
        reference.run_until("finalize")
        development.run_until("finalize")
        report = compare_state(reference, development)
        assert report.ok is True
        assert report.coverage_reduced is False
        assert report.selected_fields is None
        assert report.structural_errors == ()
        assert report.failing_fields == ()
        assert not hasattr(report, "first_drift")
        assert not hasattr(report, "steps")
        document = _json_ready(report.to_dict())
        assert document["checkpoint"] == "finalize"
        assert document["fields"]["atom_forces"]["policy_source"] == "declared"

        # A scalar fallback never overrides a route declaration.
        scalar_report = compare_state(reference, development, tolerance=1.0e6)
        atom_forces = scalar_report.fields["atom_forces"]
        assert atom_forces["policy_source"] == "declared"
        # Device backends (sm_120 and the qualified gfx targets) download
        # compared fields, so the declared route policy applies instead of
        # exact bitwise equality; the host route keeps bitwise semantics.
        if reference.state_summary()["backend"] != "host":
            assert atom_forces["bitwise"] is False
            assert atom_forces["atol"] > 0.0
        else:
            assert atom_forces["atol"] == 0.0
            assert atom_forces["bitwise"] is True
        # The comparison remains stateless: the sessions have not moved.
        assert reference.position == "finalize"
        assert development.position == "finalize"
    finally:
        development.close()
        reference.close()

    reference, development, _ = _route_pair("mh1", model_paths, cache_root)
    try:
        reference.run_until("h1_up")
        development.run_until("h1_up")
        report = compare_state(reference, development, tolerance=1.0e-3, rtol=1.0e-4)
        entry = report.fields["l0.up"]
        backend = reference.state_summary()["backend"]
        if backend != "host":
            # MH1 forward fields declare a bitwise device policy (SM120 and
            # the qualified gfx targets); the scalar fallback must not
            # override that declaration.
            assert entry["policy_source"] == "declared"
            assert entry["bitwise"] is True
        else:
            assert entry["policy_source"] == "scalar"
            assert entry["atol"] == pytest.approx(1.0e-3)
            assert entry["rtol"] == pytest.approx(1.0e-4)
        override = compare_state(
            reference, development, output_tolerances={"l0.up": (2.0e-2, 3.0e-3)}
        )
        entry = override.fields["l0.up"]
        assert entry["policy_source"] == "override"
        assert entry["atol"] == pytest.approx(2.0e-2)
        assert entry["rtol"] == pytest.approx(3.0e-3)
    finally:
        development.close()
        reference.close()


def _require_hip_backend():
    import symmetrix
    from symmetrix import _load_backend

    native = _load_backend(symmetrix.__version__)
    if str(native._backend_build_info()["backend"]) != "hip":
        pytest.skip("the batched-GEMM lockstep needs a HIP build")
    return native


def test_mh1_batched_gemm_arm_lockstep_localizes_and_matches(
    model_paths, cache_root, monkeypatch
):
    """HIP only: a kernel-forced session and a library-forced session of the
    same prepared bundle are compared checkpoint by checkpoint.

    Two properties are pinned. First, with a bitwise policy the two arms
    must actually diverge: the batched kernel sums in a different order
    than rocBLAS, so a silent arm confusion (both sessions running the
    same arm) fails this test, and the divergence localizes to the first
    affected checkpoint through ``first_failure`` — the custom-kernel loop
    of the lockstep documentation applied to the native dispatch arm.
    Second, with the FP32 reassociation policy the full remaining route
    (h1 stages, readout, the whole reverse including the factored l0
    transpose) must agree through ``finished``.
    """
    _require_hip_backend()
    threshold = "SYMMETRIX_MH1_GEMM_TILE_THRESHOLD"
    huge = str(1 << 40)
    route, atoms, _, _ = ROUTES["mh1"]
    path = model_paths[route]

    # Each session's GEMM executors freeze per construction: the operator
    # modules load at prepare, the factored-l0 projection executor binds at
    # the first evaluation. Hold each arm's env over both moments by
    # stepping to the first h-stage product under the same value.
    monkeypatch.setenv(threshold, "0")
    reference = _pipeline(path, cache_root).prepare(atoms)
    reference.run_until("h0_forward")
    monkeypatch.setenv(threshold, huge)
    development = _pipeline(path, cache_root).prepare(atoms)
    development.run_until("h0_forward")
    monkeypatch.delenv(threshold, raising=False)
    try:
        assert reference.position == "h0_forward"
        assert development.position == "h0_forward"
        names = list(reference.checkpoints)
        remaining = names[names.index("h0_forward") + 1 :]

        with LockstepComparison(reference, development, checkpoints=remaining) as run:
            bitwise = _json_ready(run.run().to_dict())
        assert bitwise["halted"] is True
        assert bitwise["finished"] is False
        failure = bitwise["first_failure"]
        assert failure is not None, (
            "the kernel arm and the rocBLAS arm produced bitwise-identical "
            "state: one of the two forced arms did not engage"
        )
        assert failure["checkpoint"] in (
            "h1_up",
            "h1_probe",
            "r1_forward",
            "h1_forward",
            "readout",
            "energy_tail",
            "forward_complete",
        )

        # The bitwise run halted at the first divergence; the tolerant phase
        # continues from wherever the sessions now stand. Fields carrying the
        # arms' FP32 reassociation difference get an explicit recorded
        # override at the repo's established cross-arm bound (the same 2e-5
        # the factored forward/reverse parity uses); any other failure kind
        # fails the test.
        halted_position = names.index(str(reference.position))
        tolerances = {}
        for _ in range(48):
            resumed = names[halted_position + 1 :]
            with LockstepComparison(
                reference,
                development,
                checkpoints=resumed,
                tolerance=2.0e-5,
                rtol=2.0e-5,
                output_tolerances=tolerances,
            ) as run:
                tolerant = _json_ready(run.run().to_dict())
            if not tolerant["halted"]:
                break
            failure = tolerant["first_failure"]
            assert failure is not None, tolerant
            assert failure["kind"] == "policy", failure
            tolerances[failure["field"]] = (2.0e-5, 2.0e-5)
            halted_position = names.index(str(reference.position))
        assert tolerant["halted"] is False, (
            tolerant["first_failure"],
            tolerant["steps"][-1]["transitions"],
        )
        assert tolerant["finished"] is True
        assert tolerant["first_failure"] is None
        assert tolerant["final"]["ok"] is True
    finally:
        development.close()
        reference.close()


def test_field_subset_is_reported_but_never_approves_checkpoint_coverage(
    model_paths, cache_root
):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    try:
        reference.run_until("finalize")
        development.run_until("finalize")
        report = compare_state(reference, development, fields=["atom_forces"])
        assert report.ok is True
        assert report.coverage_reduced is True
        assert report.selected_fields == ("atom_forces",)
        assert set(report.fields) == {"atom_forces"}
        document = _json_ready(report.to_dict())
        assert document["selected_fields"] == ["atom_forces"]
        assert document["coverage_reduced"] is True
        with pytest.raises(ValueError):
            compare_state(reference, development, fields=["not_a_field"])
        with pytest.raises(ValueError):
            compare_state(reference, development, fields=[])
    finally:
        development.close()
        reference.close()


def test_compare_state_refuses_mismatched_positions_graphs_and_fields(
    model_paths, cache_root
):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    shifted = None
    other_model = None
    single_layer = None
    try:
        reference.step()
        with pytest.raises(ValueError, match="same checkpoint"):
            compare_state(reference, development)
        development.step()
        assert compare_state(reference, development).ok is True

        shifted_pipeline = _pipeline(model_paths["two_layer"], cache_root)
        shifted_atoms = Atoms(
            "OH2",
            positions=[[0.0, 0.0, 0.1], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        shifted = shifted_pipeline.prepare(shifted_atoms)
        shifted.step()
        with pytest.raises(ValueError, match="graph"):
            compare_state(reference, shifted)

        other_model = _pipeline(model_paths["two_layer_96"], cache_root).prepare(
            _atoms()
        )
        other_model.step()
        with pytest.raises(ValueError, match="model"):
            compare_state(reference, other_model)

        single_layer = _pipeline(model_paths["single_layer"], cache_root).prepare(
            _atoms()
        )
        single_layer.step()
        with pytest.raises(ValueError, match="route|family|model type"):
            compare_state(reference, single_layer)
    finally:
        for session in (single_layer, other_model, shifted, development, reference):
            if session is not None:
                session.close()

    field_reference, field_development = _pair(
        model_paths["macefield"], _macefield_atoms(), FIELD, cache_root
    )
    other_field = _pipeline(model_paths["macefield"], cache_root).prepare(
        _macefield_atoms(), electric_field=np.array([0.01, -0.02, 0.031])
    )
    try:
        with pytest.raises(ValueError, match="electric_field"):
            compare_state(field_reference, other_field)
    finally:
        other_field.close()
        field_development.close()
        field_reference.close()


# -- stateful history, halt, and continuation ------------------------------


def _two_layer_force_override(model_paths, cache_root):
    atoms = _atoms()
    reference = _pipeline(model_paths["two_layer"], cache_root).prepare(atoms)
    source = _production_source(reference, "r0_reverse")
    pipeline = _pipeline(model_paths["two_layer"], cache_root)
    pipeline.override_stage("r0_reverse", source_text=_perturb_r0_reverse(source))
    development = pipeline.prepare(atoms)
    return reference, development


def _all_field_overrides(*sessions):
    """A permissive override for every field any checkpoint can expose."""

    names: set[str] = set()
    for session in sessions:
        try:
            for checkpoint in session.checkpoints:
                session.run_until(checkpoint)
                names.update(session._cursor.state_view()["fields"])
        finally:
            session.reset()
    return {name: (1.0e6, 1.0e6) for name in names}


def test_within_policy_drift_is_history_not_failure(model_paths, cache_root):
    reference, development = _two_layer_force_override(model_paths, cache_root)
    try:
        overrides = _all_field_overrides(reference, development)
        with LockstepComparison(
            reference, development, output_tolerances=overrides
        ) as run:
            report = run.run()
            document = _json_ready(report.to_dict())
            assert document["halted"] is False
            assert document["finished"] is True
            assert document["first_failure"] is None
            assert document["first_drift"] is not None
            drift = document["first_drift"]
            assert drift["index"] >= 0
            assert drift["bitwise_drift_count"] > 0
            # SM120 may drift naturally in an earlier atomic field; the known
            # override must still localize to directed forces at r0_reverse.
            r0_step = next(
                step for step in document["steps"] if step["checkpoint"] == "r0_reverse"
            )
            assert (
                r0_step["comparison"]["fields"]["directed_forces"]["bitwise_drift"]
                is True
            )
            # Task-1 publishes mismatch values, not drift values: accepted
            # drift must not fabricate either.
            assert "reference" not in drift
            assert "candidate" not in drift
            assert all(step["ok"] for step in document["steps"])
    finally:
        development.close()
        reference.close()


def test_failure_halts_until_explicit_continuation_and_owns_sessions(
    model_paths, cache_root
):
    reference, development = _two_layer_force_override(model_paths, cache_root)
    run = LockstepComparison(reference, development)
    try:
        report = run.run()
        document = _json_ready(report.to_dict())
        assert document["halted"] is True
        assert document["first_failure"]["kind"] == "policy"
        assert document["first_failure"]["field"] == "directed_forces"
        assert document["first_drift"] is not None
        failed_checkpoint = document["steps"][-1]["checkpoint"]
        assert failed_checkpoint == "r0_reverse"
        assert document["first_failure"]["checkpoint"] == failed_checkpoint
        assert reference.position == failed_checkpoint
        assert development.position == failed_checkpoint
        assert document["finished"] is False

        with pytest.raises(LockstepHaltedError):
            run.step()
        with pytest.raises(LockstepHaltedError):
            run.run()
        assert run.continue_after_failure() is True
        assert run.continue_after_failure() is False
        stepped = run.step()
        assert stepped.checkpoint == "finalize"
        assert stepped.ok is False
        assert run.report.halted is True

        run.close()
        run.close()
        with pytest.raises(RuntimeError, match="closed"):
            run.step()
        # Closing the runner never closes or rewinds the caller's sessions.
        assert development.position == "finalize"
        assert reference.position == "finalize"
        assert development.finished is True
        assert reference.finished is True
        development.reset()
        assert development.position == "initial"
    finally:
        run.close()
        development.close()
        reference.close()


def test_development_only_checkpoint_is_advanced_independently(model_paths, cache_root):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    phantom = _PhantomCheckpointSession(
        development, after="active_stream", name="dev_only"
    )
    try:
        with LockstepComparison(reference, phantom) as run:
            document = _json_ready(run.run().to_dict())
            assert document["halted"] is False
            assert document["finished"] is True
            assert document["first_failure"] is None
            assert len(document["steps"]) == len(reference.checkpoints)
            side_transitions = [
                transition
                for step in document["steps"]
                for transition in step["transitions"]
            ]
            phantom_steps = [
                transition
                for transition in side_transitions
                if transition["side"] == "development"
                and transition["checkpoint"] == "dev_only"
            ]
            assert len(phantom_steps) == 1
            assert all(transition["mutations"] == [] for transition in side_transitions)
            assert not any(
                transition["checkpoint"] == "dev_only"
                and transition["side"] == "reference"
                for transition in side_transitions
            )
        assert reference.position == "finalize"
        assert phantom.position == "finalize"
    finally:
        phantom.close()
        reference.close()


def test_mh0_read_only_mutation_halts_the_step(model_paths, cache_root):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    _declare_read_only(reference, "r1_reverse", "directed_forces")
    _declare_read_only(development, "r1_reverse", "directed_forces")
    run = LockstepComparison(reference, development)
    try:
        report = run.run()
        document = _json_ready(report.to_dict())
        assert document["halted"] is True
        assert document["first_failure"]["kind"] == "mutation"
        assert document["first_failure"]["checkpoint"] == "r1_reverse"
        step = report.steps[-1]
        assert step.checkpoint == "r1_reverse"
        assert step.ok is False
        assert step.mutations == {
            "reference": ("directed_forces:read_only_mutation",),
            "development": ("directed_forces:read_only_mutation",),
        }
        assert reference.position == development.position == "r1_reverse"
        with pytest.raises(LockstepHaltedError):
            run.step()
        assert run.continue_after_failure() is True
        resumed = _json_ready(run.run().to_dict())
        assert resumed["halted"] is False
        assert resumed["finished"] is True
        assert resumed["first_failure"]["kind"] == "mutation"
    finally:
        run.close()
        development.close()
        reference.close()


def test_mh0_stage_tail_corruption_halts_with_unchanged_active_numerics(
    model_paths, cache_root
):
    from foundation_stage_test_utils import _wide_dimer_atoms

    atoms = _wide_dimer_atoms()
    reference = _pipeline(
        model_paths["two_layer"], cache_root, neighbor_skin=0.5
    ).prepare(atoms)
    development = None
    run = None
    try:
        source = _production_source(reference, "r0_reverse")
        pipeline = _pipeline(model_paths["two_layer"], cache_root, neighbor_skin=0.5)
        pipeline.override_stage(
            "r0_reverse", source_text=_perturb_r0_reverse_tail(source)
        )
        development = pipeline.prepare(atoms)
        run = LockstepComparison(reference, development)
        document = _json_ready(run.run().to_dict())
        assert document["halted"] is True, [
            (step["checkpoint"], step["transitions"])
            for step in document["steps"]
            if any(transition["mutations"] for transition in step["transitions"])
        ]
        assert document["first_failure"]["kind"] == "mutation"
        assert document["first_failure"]["checkpoint"] == "r0_reverse"
        step = document["steps"][-1]
        assert step["checkpoint"] == "r0_reverse"
        assert step["comparison"]["ok"] is True
        assert step["mutations"] == {
            "reference": [],
            "development": ["geometry:logical_tail"],
        }
    finally:
        if run is not None:
            run.close()
        if development is not None:
            development.close()
        reference.close()


def test_mh0_captured_state_owns_field_payloads(model_paths, cache_root):
    session = _pipeline(model_paths["two_layer"], cache_root).prepare(_atoms())
    try:
        session.run_until("m0_reverse")
        frozen = session._cursor.capture_state()
        session.run_until("r0_reverse")
        assert session.position == "r0_reverse"
        report = session._cursor.compare(frozen, None, None)
        assert report["ok"] is False
    finally:
        session.close()


def test_mh1_captured_state_owns_field_state(model_paths, cache_root):
    session = _pipeline(model_paths["mh1"], cache_root).prepare(_atoms(False))
    try:
        session.run_until("readout")
        frozen = session._cursor.capture_state()
        session.step()
        assert session.position == "energy_tail"
        report = session._cursor.compare(frozen, None, ["node_energies"])
        assert report["ok"] is False
        assert report["structural_errors"] == ["node_energies:validity_rule"]
    finally:
        session.close()


def test_mh1_stage_access_enforces_logical_read_only_fields(model_paths, cache_root):
    reference = _pipeline(model_paths["mh1"], cache_root).prepare(_atoms(False))
    development = None
    run = None
    try:
        assert (
            _transition_access(reference, "h1_forward").get("l1.messages")
            == "read_only"
        )
        source = _production_source(reference, "h1_forward")
        pipeline = _pipeline(model_paths["mh1"], cache_root)
        pipeline.override_stage(
            "h1_forward", source_text=_perturb_mh1_h1_messages(source)
        )
        development = pipeline.prepare(_atoms(False))
        run = LockstepComparison(reference, development, checkpoints=["h1_forward"])
        document = _json_ready(run.run().to_dict())
        step = document["steps"][-1]
        assert step["checkpoint"] == "h1_forward"
        valid_fields = reference._cursor.capture_state().valid_fields
        assert "l1.messages" in valid_fields
        assert "l1.messages:read_only_mutation" in step["mutations"]["development"], {
            "step": step,
            "valid_fields": sorted(valid_fields),
        }
        assert step["mutations"]["reference"] == []
    finally:
        if run is not None:
            run.close()
        if development is not None:
            development.close()
        reference.close()


def test_mh1_signature_and_native_verifier_report_read_only_mutation(
    model_paths, cache_root
):
    reference, development = _mh1_pair(model_paths, cache_root)
    run = None
    try:
        reference.run_until("h0_product_seed")
        development.run_until("h0_product_seed")
        # The layer-0 sentinel validation writes its generation memo once per
        # session at `h0_reverse`; the superseded `m0_reverse` checkpoint that
        # used to carry the message proof memo launches nothing.
        _declare_read_only(reference, "h0_reverse", "reverse.h0_validation_generation")
        _declare_read_only(
            development, "h0_reverse", "reverse.h0_validation_generation"
        )
        run = LockstepComparison(
            reference,
            development,
            checkpoints=["h0_reverse", "m0_reverse", "r0_reverse", "finished"],
        )
        document = _json_ready(run.run().to_dict())
        assert document["halted"] is True
        assert document["first_failure"]["kind"] == "mutation"
        assert document["first_failure"]["checkpoint"] == "h0_reverse"
        step = document["steps"][0]
        assert step["checkpoint"] == "h0_reverse"
        assert step["ok"] is False
        assert step["comparison"]["ok"] is True
        assert step["comparison"]["failing_fields"] == []
        assert step["mutations"] == {
            "reference": ["reverse.h0_validation_generation:read_only_mutation"],
            "development": ["reverse.h0_validation_generation:read_only_mutation"],
        }
        assert reference.position == development.position == "h0_reverse"
        with pytest.raises(LockstepHaltedError):
            run.step()
        assert run.continue_after_failure() is True
        resumed = _json_ready(run.run().to_dict())
        assert resumed["halted"] is False
        assert resumed["finished"] is True
        assert resumed["first_failure"]["kind"] == "mutation"
        assert resumed["first_failure"]["checkpoint"] == "h0_reverse"
        assert [entry["checkpoint"] for entry in resumed["steps"]] == [
            "h0_reverse",
            "m0_reverse",
            "r0_reverse",
            "finished",
        ]
        assert all(entry["ok"] for entry in resumed["steps"][1:])
        assert reference.position == development.position == "finished"
    finally:
        if run is not None:
            run.close()
        development.close()
        reference.close()


def test_runner_rejects_already_passed_and_unknown_checkpoints(model_paths, cache_root):
    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    try:
        reference.step()
        development.step()
        with pytest.raises(ValueError, match="ahead|passed|position"):
            LockstepComparison(reference, development, checkpoints=["active_stream"])
        with pytest.raises(ValueError, match="reference"):
            LockstepComparison(reference, development, checkpoints=["not_real"])
        run = LockstepComparison(
            reference,
            development,
            checkpoints=["readout", "finalize"],
        )
        try:
            assert run.checkpoints == ("readout", "finalize")
            assert run.omitted_checkpoints
            report = run.run()
            assert report.ok is True
            assert report.reduced_coverage is True
            assert {step.checkpoint for step in report.steps} == {
                "readout",
                "finalize",
            }
        finally:
            run.close()
    finally:
        development.close()
        reference.close()


def test_lockstep_pair_with_mismatched_mh0_state_policy_fails_structurally(
    tmp_path_factory, tmp_path
):
    """A policy-mismatched pair is a structural error naming the policy.

    Retention and reuse agree numerically by design, so a pair that mixes
    them must fail on structure, not on tolerances. The model is built
    locally: the module's model fixture also derives the MACEField export,
    which is unavailable wherever mace-field is not installed.
    """

    from foundation_stage_test_utils import _pipeline_capture_model

    model_path = _write_model(
        tmp_path_factory.mktemp("lockstep-policy-mismatch"),
        "model",
        _pipeline_capture_model(),
    )
    cache_root = tmp_path / "cache"
    cache_root.mkdir(mode=0o700)
    reference_pipeline = _pipeline(
        model_path, cache_root, mh0_state_policy="full-retention-v1"
    )
    development_pipeline = _pipeline(model_path, cache_root)
    reference = reference_pipeline.prepare(_atoms())
    development = development_pipeline.prepare(_atoms())
    try:
        with LockstepComparison(reference, development) as run:
            report = run.run()
            document = _json_ready(report.to_dict())
            assert document["halted"] is True
            failures = [
                error
                for step in document["steps"]
                for error in step["comparison"]["structural_errors"]
            ]
            assert failures, document["first_failure"]
            assert any("mh0_state_policy" in error for error in failures), failures
    finally:
        reference.close()
        development.close()
        reference_pipeline.close()
        development_pipeline.close()


def test_identical_two_layer_pair_on_default_reuse_policy_completes_every_checkpoint(
    model_paths, cache_root
):
    """The default staged reuse policy must not turn identical runs into a halt.

    ``reuse-adjoints-v1`` parks ``a1_adj`` in ``a1``'s storage, so the native
    cursor reports ``a1`` invalid once ``m1_reverse`` claims it.  That is an
    exact alias handover declared by the same transition, not a read-only
    mutation, and an identical pair must still compare every checkpoint.
    """

    reference, development, final = _route_pair("two_layer", model_paths, cache_root)
    try:
        for session in (reference, development):
            assert session._handle.evaluator.mh0_state_policy == "reuse-adjoints-v1"
        with LockstepComparison(reference, development) as run:
            document = _json_ready(run.run().to_dict())
        assert document["halted"] is False, document["first_failure"]
        assert document["finished"] is True
        assert document["first_failure"] is None
        # Deterministic fields are bitwise; SM120 atomic fields may drift
        # within their declared policy even for two identical sessions.
        if reference.state_summary()["backend"] == "host":
            assert document["first_drift"] is None
        assert [step["checkpoint"] for step in document["steps"]] == list(
            reference.checkpoints
        )
        for step in document["steps"]:
            assert step["ok"] is True, step
            assert step["mutations"] == {"reference": [], "development": []}
        reverse_step = next(
            entry for entry in document["steps"] if entry["checkpoint"] == "m1_reverse"
        )
        assert reverse_step["ok"] is True
        assert reverse_step["mutations"] == {"reference": [], "development": []}
        assert reference.position == development.position == final
    finally:
        development.close()
        reference.close()


def test_read_only_alias_loser_without_declared_partner_still_halts(
    model_paths, cache_root
):
    """An alias handover is only exempt when the table declares the overwrite.

    ``a1`` loses validity to ``a1_adj`` in ``m1_reverse`` under the default
    reuse policy.  With the overwrite pairing removed from the declaration,
    the same transition is a real read-only validity mutation and must halt.
    """

    reference, development, _ = _route_pair("two_layer", model_paths, cache_root)
    for session in (reference, development):
        _declare_read_only(session, "m1_reverse", "a1", aliases=())
    run = LockstepComparison(reference, development)
    try:
        document = _json_ready(run.run().to_dict())
        assert document["halted"] is True
        assert document["first_failure"]["kind"] == "mutation"
        assert document["first_failure"]["checkpoint"] == "m1_reverse"
        step = document["steps"][-1]
        assert step["checkpoint"] == "m1_reverse"
        assert step["ok"] is False
        assert step["mutations"] == {
            "reference": ["a1:validity"],
            "development": ["a1:validity"],
        }
        assert step["comparison"]["ok"] is True
        assert step["comparison"]["failing_fields"] == []
    finally:
        run.close()
        development.close()
        reference.close()


def test_full_retention_pair_keeps_strict_read_only_validity(model_paths, cache_root):
    """The pinned retention layout keeps the strict rule and disjoint views."""

    path = model_paths["two_layer"]
    reference_pipeline = _pipeline(
        path, cache_root, mh0_state_policy="full-retention-v1"
    )
    development_pipeline = _pipeline(
        path, cache_root, mh0_state_policy="full-retention-v1"
    )
    reference = reference_pipeline.prepare(_atoms())
    development = development_pipeline.prepare(_atoms())
    run = LockstepComparison(reference, development)
    try:
        for checkpoint in reference.checkpoints:
            step = run.step()
            assert step.ok is True, step
            assert step.mutations == {"reference": (), "development": ()}
            if checkpoint == "m1_reverse":
                for session in (reference, development):
                    field = session._cursor.state_view()["fields"]["a1"]
                    assert field["valid"] is True
                    assert field["alias_relation"] == "disjoint"
        assert reference.position == development.position == "finalize"
    finally:
        run.close()
        development.close()
        reference.close()
        development_pipeline.close()
        reference_pipeline.close()


@pytest.mark.parametrize("route", ("two_layer", "single_layer", "macefield"))
def test_lockstep_reuse_pair_compares_every_checkpoint(route, model_paths, cache_root):
    """Two reuse-pinned sessions compare clean over the full ladder.

    Both sides pin ``reuse-adjoints-v1``, so a silent admission fallback on
    either session fails the pin instead of comparing two retained runs and
    reporting them as reuse parity. The run must still cover every
    checkpoint: reuse shortens field validity intervals, and the comparison
    has to agree field-by-field at each rung anyway.
    """

    path, atoms, field, final = ROUTES[route]
    reference_pipeline = _pipeline(
        model_paths[path], cache_root, mh0_state_policy="reuse-adjoints-v1"
    )
    development_pipeline = _pipeline(
        model_paths[path], cache_root, mh0_state_policy="reuse-adjoints-v1"
    )
    # The two-layer and field routes load the deterministic host r1_reverse: the
    # default host body drifts bitwise at two or more threads. The single-layer
    # route has no R1 stage.
    with conftest.pin_deterministic_host_r1_reverse(route != "single_layer") as pinned:
        reference = reference_pipeline.prepare(atoms, electric_field=field)
        development = development_pipeline.prepare(atoms, electric_field=field)
    try:
        for session in (reference, development):
            evaluator = session._handle.evaluator
            assert evaluator.mh0_state_policy == "reuse-adjoints-v1"
        if pinned:
            assert [
                session.artifact_info("r1_reverse")["variant"]
                for session in (reference, development)
            ] == ["deterministic"] * 2
        checkpoints = reference.checkpoints
        with LockstepComparison(reference, development) as run:
            report = run.run()
            document = _json_ready(report.to_dict())
            assert document["checkpoints"] == list(checkpoints)
            assert document["omitted_checkpoints"] == []
            assert document["reduced_coverage"] is False
            assert document["halted"] is False, document["first_failure"]
            assert document["finished"] is True
            assert document["first_failure"] is None, document["first_failure"]
            for step in document["steps"]:
                assert step["ok"] is True, step
                assert step["comparison"]["structural_errors"] == []
                assert step["comparison"]["failing_fields"] == []
        for session in (reference, development):
            report = session._handle.evaluator.foundation_pipeline_report
            assert report["state_policy"] == "reuse-adjoints-v1"
            assert int(report["reused_state_bytes"]) > 0
        assert reference.position == final
        assert development.position == final
    finally:
        development.close()
        reference.close()
        development_pipeline.close()
        reference_pipeline.close()


def test_two_layer_override_fails_at_its_checkpoint_not_the_guard(
    model_paths, cache_root
):
    """A numerical override surfaces at its own checkpoint, not as a halt.

    Reference/reference is the control: two identical default-policy sessions
    must compare cleanly. The development session then overrides
    ``r0_reverse`` with a small additive force term; the first failure must be
    the compared content at ``r0_reverse``, with no read-only mutation
    diagnostics anywhere on the ladder.
    """

    atoms = _atoms()
    control_pipeline = _pipeline(model_paths["two_layer"], cache_root)
    control_reference = control_pipeline.prepare(atoms)
    control_development = control_pipeline.prepare(atoms)
    reference, development = _two_layer_force_override(model_paths, cache_root)
    try:
        with LockstepComparison(control_reference, control_development) as control:
            control_document = _json_ready(control.run().to_dict())
        assert control_document["halted"] is False, control_document["first_failure"]
        assert control_document["finished"] is True
        assert control_document["first_failure"] is None

        with LockstepComparison(reference, development) as run:
            document = _json_ready(run.run().to_dict())
        assert document["halted"] is True
        assert document["first_failure"]["kind"] == "policy"
        assert document["first_failure"]["checkpoint"] == "r0_reverse"
        assert document["first_failure"]["field"] == "directed_forces"
        assert all(
            transition["mutations"] == []
            for step in document["steps"]
            for transition in step["transitions"]
        )
    finally:
        development.close()
        reference.close()
        control_development.close()
        control_reference.close()
        control_pipeline.close()
