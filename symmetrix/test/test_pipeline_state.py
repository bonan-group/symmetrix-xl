"""Native logical-state comparison: schema, policy provenance, transition integrity.

These drive the private pybind adapters only; the numerical work happens in
Kokkos reductions over host or device views. Fixtures are descriptor
dictionaries over NumPy storage, so no model checkpoint or capture artifact is
needed. The measured Foundation atomic tolerances are copied verbatim from the
stage registry (`h1_adj`: max_abs 7.0e-6, max_rel 7.0, max_ulp 7.0e9;
`directed_forces` in `r1_reverse`: max_abs 1.0e-5, max_rel 1.0, max_ulp
2.0e7), and FP32 routing parity uses atol 1.0e-4 with rtol 1.0e-3.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import symmetrix

H1_ADJ_POLICY = {
    "atol": 7.0e-6,
    "rtol": 7.0,
    "max_ulp": 7.0e9,
    "ulp_advisory": True,
}
DIRECTED_FORCES_POLICY = {
    "atol": 1.0e-5,
    "rtol": 1.0,
    "max_ulp": 2.0e7,
    "ulp_advisory": True,
}
ROUTING_PARITY_POLICY = {"atol": 1.0e-4, "rtol": 1.0e-3}

# Host execution reads host logical views; the SM120 path runs the same
# semantics through native device reductions.
BACKENDS = [
    pytest.param("host", "host", id="host"),
    pytest.param("sm_120", "device", id="sm120-device"),
]


@pytest.fixture(scope="module")
def native():
    module = symmetrix.load_backend()
    if not module._kokkos_is_initialized():
        module._init_kokkos()
    return module


def _field(
    values,
    *,
    dtype="float32",
    shape=None,
    active_elements=None,
    capacity_elements=None,
    leading_guards=0,
    trailing_guards=0,
    leading_canary=None,
    trailing_canary=None,
    space="host",
    valid=True,
    partial_validity="",
    determinism="deterministic",
    declared_policies=None,
    finite_required=False,
    exact=False,
    alias_group="",
    alias_relation="",
    exact_alias_of="",
    nonzero_required=False,
    with_storage=True,
):
    """Build one field descriptor over a guarded NumPy storage buffer."""

    array = np.asarray(values, dtype=np.dtype(dtype))
    flat = np.ascontiguousarray(array).reshape(-1)
    active = flat.size if active_elements is None else active_elements
    capacity = (
        max(active, flat.size) if capacity_elements is None else capacity_elements
    )
    declared_shape = [capacity] if shape is None else list(shape)
    if with_storage:
        total = leading_guards + capacity + trailing_guards
        storage = np.zeros(total, dtype=np.dtype(dtype))
        storage[leading_guards : leading_guards + flat.size] = flat
        stride = np.dtype(dtype).itemsize
        guard_bytes = storage.view(np.uint8)
        if leading_canary is not None and leading_guards:
            guard_bytes[: leading_guards * stride] = leading_canary
        if trailing_canary is not None and trailing_guards:
            guard_bytes[(leading_guards + capacity) * stride :] = trailing_canary
    else:
        storage = None
    return {
        "dtype": dtype,
        "shape": declared_shape,
        "active_elements": active,
        "capacity_elements": capacity,
        "storage": storage,
        "leading_guard_elements": leading_guards,
        "trailing_guard_elements": trailing_guards,
        "leading_canary": leading_canary,
        "trailing_canary": trailing_canary,
        "space": space,
        "valid": valid,
        "partial_validity": partial_validity,
        "determinism": determinism,
        "declared_policies": dict(declared_policies or {}),
        "finite_required": finite_required,
        "exact": exact,
        "alias_group": alias_group,
        "alias_relation": alias_relation,
        "exact_alias_of": exact_alias_of,
        "nonzero_required": nonzero_required,
    }


def _state(backend, fields, checkpoint="checkpoint"):
    return {"backend": backend, "checkpoint": checkpoint, "fields": dict(fields)}


def _compare(native, reference, development, policy=None, fields=None):
    return native._compare_pipeline_state_for_testing(
        reference, development, policy or {}, fields
    )


def _transition(native, before, after, access, name="r1_reverse"):
    return native._verify_pipeline_transition_for_testing(
        before, after, {"name": name, "access": dict(access)}
    )


# ---------------------------------------------------------------------------
# Elementwise comparison semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_zero_tolerance_detects_signed_zero_flip(native, backend, space):
    values = [0.0, -0.0, 1.5]
    reference = _state(backend, {"phi0": _field(values, space=space)})
    identical = _state(backend, {"phi0": _field(values, space=space)})

    same = _compare(native, reference, identical)
    assert same["ok"] is True
    assert same["fields"]["phi0"]["bitwise"] is True
    assert same["fields"]["phi0"]["policy_source"] == "scalar"

    flipped = _state(backend, {"phi0": _field([0.0, 0.0, 1.5], space=space)})
    report = _compare(native, reference, flipped)
    assert report["ok"] is False
    field = report["fields"]["phi0"]
    assert field["policy_failed"] is True
    assert field["first_mismatch_index"] == 1
    assert field["first_reference"] == 0.0
    assert math.copysign(1.0, field["first_reference"]) < 0.0
    assert field["first_candidate"] == 0.0
    assert field["first_bitwise_drift_index"] == 1


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_absolute_plus_relative_policy_is_elementwise(native, backend, space):
    reference_values = np.array([1.0e-3, 1000.0], dtype=np.float32)
    candidate_values = np.array([6.0e-2, 1000.0], dtype=np.float32)
    policy = {"atol": 1.0e-2, "rtol": 1.0e-4}
    report = _compare(
        native,
        _state(backend, {"a0": _field(reference_values, space=space)}),
        _state(backend, {"a0": _field(candidate_values, space=space)}),
        policy,
    )
    # A max-norm-only check would accept the small element: the bound would be
    # atol + rtol*max|reference|, which the observed spread stays below.
    spread = np.abs(candidate_values - reference_values)
    max_norm_bound = policy["atol"] + policy["rtol"] * np.max(np.abs(reference_values))
    assert np.all(spread <= max_norm_bound)

    assert report["ok"] is False
    field = report["fields"]["a0"]
    assert field["first_mismatch_index"] == 0
    assert field["mismatch_count"] == 1
    assert field["max_abs_error"] == pytest.approx(0.059, abs=1.0e-6)
    expected_relative = spread[0] / max(
        abs(float(candidate_values[0])), abs(float(reference_values[0]))
    )
    assert field["max_rel_error"] == pytest.approx(expected_relative, abs=1.0e-6)


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_integral_and_metadata_are_exact(native, backend, space):
    reference = np.arange(6, dtype=np.int32)
    candidate = reference.copy()
    candidate[3] = 99
    report = _compare(
        native,
        _state(
            backend,
            {"type_to_active": _field(reference, dtype="int32", space=space)},
        ),
        _state(
            backend,
            {"type_to_active": _field(candidate, dtype="int32", space=space)},
        ),
        {"atol": 1.0e6, "rtol": 1.0},
    )
    field = report["fields"]["type_to_active"]
    assert field["policy_source"] == "exact"
    assert field["policy_failed"] is True
    assert field["first_mismatch_index"] == 3
    assert field["first_reference"] == 3.0
    assert field["first_candidate"] == 99.0

    metadata = np.array([1.0, 2.0], dtype=np.float32)
    bumped = (metadata.view(np.int32) + 1).view(np.float32)
    report = _compare(
        native,
        _state(backend, {"stress": _field(metadata, exact=True, space=space)}),
        _state(backend, {"stress": _field(bumped, exact=True, space=space)}),
        {"atol": 1.0, "rtol": 1.0},
    )
    assert report["ok"] is False
    field = report["fields"]["stress"]
    assert field["policy_source"] == "exact"
    assert field["first_mismatch_index"] == 0


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_nonfinite_values_fail_even_when_bitwise_equal(native, backend, space):
    values = np.array([np.nan, 1.0, np.inf], dtype=np.float32)
    reference = _state(
        backend, {"node_energies": _field(values, finite_required=True, space=space)}
    )
    identical = _state(
        backend, {"node_energies": _field(values, finite_required=True, space=space)}
    )
    report = _compare(native, reference, identical)
    assert report["ok"] is False
    field = report["fields"]["node_energies"]
    assert field["policy_failed"] is True
    assert field["mismatch_count"] == 2
    assert field["first_mismatch_index"] == 0
    assert field["first_nonfinite_index"] == 0
    assert math.isnan(field["first_reference"])
    assert field["bitwise_drift"] is False

    # Without the finite contract an identical representation is accepted.
    unconstrained = _compare(
        native,
        _state(backend, {"node_energies": _field(values, space=space)}),
        _state(backend, {"node_energies": _field(values, space=space)}),
    )
    assert unconstrained["ok"] is True


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_finite_contract_disagreement_fails_in_both_directions(native, backend, space):
    values = np.array([np.nan, np.inf], dtype=np.float32)
    strict = _field(values, finite_required=True, space=space)
    loose = _field(values, finite_required=False, space=space)
    # The payloads are bitwise identical, so only the contract disagreement can
    # explain the rejection, and it must not depend on which side is stricter.
    with pytest.raises(ValueError, match="finite-value contracts"):
        _compare(
            native,
            _state(backend, {"node_energies": strict}),
            _state(backend, {"node_energies": loose}),
        )
    with pytest.raises(ValueError, match="finite-value contracts"):
        _compare(
            native,
            _state(backend, {"node_energies": loose}),
            _state(backend, {"node_energies": strict}),
        )


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_validity_shape_extent_and_alias_mismatches_are_named(native, backend, space):
    reference = _state(
        backend,
        {
            "dtype_target": _field([1.0], space=space),
            "shape_target": _field([1.0, 2.0], shape=[1, 2], space=space),
            "extent_target": _field(
                [1.0, 2.0, 3.0], active_elements=3, shape=[3], space=space
            ),
            "validity_target": _field([1.0], space=space),
            "alias_target": _field(
                [1.0], space=space, alias_group="forward", alias_relation="disjoint"
            ),
            "missing_target": _field([1.0], space=space),
        },
    )
    development = _state(
        backend,
        {
            "dtype_target": _field([1.0], dtype="float64", space=space),
            "shape_target": _field([1.0, 2.0], shape=[2, 1], space=space),
            "extent_target": _field(
                [1.0, 2.0, 3.0], active_elements=2, shape=[3], space=space
            ),
            "validity_target": _field([1.0], valid=False, space=space),
            "alias_target": _field(
                [1.0], space=space, alias_group="reverse", alias_relation="disjoint"
            ),
            "extra_target": _field([1.0], space=space),
        },
    )
    report = _compare(native, reference, development)
    assert report["structural_errors"] == [
        "alias_target:alias",
        "dtype_target:dtype",
        "extent_target:extent",
        "extra_target:extra",
        "missing_target:missing",
        "shape_target:shape",
        "validity_target:validity",
    ]
    assert report["ok"] is False
    assert report["failing_fields"] == []


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_zero_active_positive_capacity_requires_storage(native, backend, space):
    field = _field(
        [],
        shape=[0],
        active_elements=0,
        capacity_elements=4,
        with_storage=False,
        space=space,
    )
    state = _state(backend, {"phi1": field})
    with pytest.raises(ValueError, match="storage"):
        _compare(native, state, _state(backend, {"phi1": field}))
    with pytest.raises(ValueError, match="storage"):
        _transition(
            native, state, _state(backend, {"phi1": field}), {"phi1": "writable"}
        )


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_true_empty_field_never_accesses_storage(native, backend, space):
    def empty():
        return _field(
            [],
            shape=[0],
            active_elements=0,
            capacity_elements=0,
            with_storage=False,
            space=space,
        )

    reference = _state(backend, {"phi1": empty()})
    development = _state(backend, {"phi1": empty()})
    report = _compare(native, reference, development)
    assert report["ok"] is True
    assert report["fields"]["phi1"]["compared_elements"] == 0
    assert _transition(native, reference, development, {"phi1": "read_only"}) == []
    assert _transition(native, reference, development, {"phi1": "writable"}) == []


def test_byte_extent_overflow_is_rejected(native):
    state = _state(
        "host",
        {
            "oversized": _field(
                [],
                shape=[0],
                active_elements=0,
                capacity_elements=2**62,
                with_storage=False,
            )
        },
    )
    with pytest.raises(ValueError, match="byte extent"):
        _compare(native, state, state)


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_first_mismatch_and_max_errors_do_not_download_arrays(native, backend, space):
    generator = np.random.default_rng(7)
    reference_values = generator.standard_normal(4096).astype(np.float32)
    candidate_values = reference_values.copy()
    candidate_values[1234] += np.float32(1.0e-3)
    report = _compare(
        native,
        _state(backend, {"phi1": _field(reference_values, space=space)}),
        _state(backend, {"phi1": _field(candidate_values, space=space)}),
        {"atol": 1.0e-4, "rtol": 0.0},
    )
    field = report["fields"]["phi1"]
    difference = abs(float(candidate_values[1234]) - float(reference_values[1234]))
    assert field["first_mismatch_index"] == 1234
    assert field["first_reference"] == pytest.approx(
        float(reference_values[1234]), rel=1.0e-12
    )
    assert field["first_candidate"] == pytest.approx(
        float(candidate_values[1234]), rel=1.0e-12
    )
    assert field["max_abs_error"] == pytest.approx(difference, rel=1.0e-6)
    assert field["bitwise_drift_count"] == 1
    assert field["first_bitwise_drift_index"] == 1234
    payload_bytes = reference_values.size * reference_values.itemsize
    assert report["device_to_host_payload_bytes"] == 0
    if space == "device":
        assert 0 < report["device_to_host_bytes"] <= 4096
    else:
        assert report["device_to_host_bytes"] == 0
    assert report["device_to_host_bytes"] < payload_bytes // 16


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_bitwise_drift_within_tolerance_is_diagnostic_not_failure(
    native, backend, space
):
    reference_values = np.array([1.0, 2.0], dtype=np.float32)
    candidate_values = np.nextafter(reference_values, np.float32(np.inf)).astype(
        np.float32
    )
    policy = {"atol": 1.0e-6, "rtol": 1.0e-6}
    report = _compare(
        native,
        _state(backend, {"h1": _field(reference_values, space=space)}),
        _state(backend, {"h1": _field(candidate_values, space=space)}),
        policy,
    )
    assert report["ok"] is True
    field = report["fields"]["h1"]
    assert field["policy_failed"] is False
    assert field["mismatch_count"] == 0
    assert field["first_mismatch_index"] == -1
    assert field["bitwise_drift"] is True
    assert field["bitwise_drift_count"] == 2
    assert field["first_bitwise_drift_index"] == 0
    assert field["max_abs_error"] == pytest.approx(
        float(np.max(candidate_values - reference_values)), rel=1.0e-6
    )

    advisory = dict(policy, max_ulp=0.0, ulp_advisory=True)
    report = _compare(
        native,
        _state(backend, {"h1": _field(reference_values, space=space)}),
        _state(backend, {"h1": _field(candidate_values, space=space)}),
        advisory,
    )
    assert report["ok"] is True
    field = report["fields"]["h1"]
    assert field["ulp_excess_count"] == 2
    assert field["max_ulp_distance"] == pytest.approx(1.0)

    enforcing = dict(policy, max_ulp=0.0, ulp_advisory=False)
    report = _compare(
        native,
        _state(backend, {"h1": _field(reference_values, space=space)}),
        _state(backend, {"h1": _field(candidate_values, space=space)}),
        enforcing,
    )
    assert report["ok"] is False
    assert report["fields"]["h1"]["policy_failed"] is True
    assert report["fields"]["h1"]["first_mismatch_index"] == 0


# ---------------------------------------------------------------------------
# Observed reference magnitude and determinism provenance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_max_abs_reference_observes_reference_payload_not_error(native, backend, space):
    # Nonuniform signed values whose largest magnitude is the later element.
    # The candidate's own maximum is smaller and the largest error is much
    # smaller still, so a first-element, candidate-derived, or error-derived
    # substitute cannot pass.
    reference_values = np.array([-3.5, 0.0, 2.0, 9.5], dtype=np.float32)
    candidate_values = np.array([-3.25, 0.0, 2.0, 9.25], dtype=np.float32)

    def states(name, dtype="float32", **kwargs):
        def state(values):
            field = _field(values, dtype=dtype, space=space, **kwargs)
            return _state(backend, {name: field})

        return state(reference_values), state(candidate_values)

    reference, development = states("l1")
    report = _compare(native, reference, development, {"atol": 1.0e-3, "rtol": 0.0})
    field = report["fields"]["l1"]
    assert field["max_abs_reference"] == pytest.approx(9.5, rel=1.0e-6)
    assert field["max_abs_error"] == pytest.approx(0.25, rel=1.0e-6)
    assert field["max_abs_reference"] != pytest.approx(3.5)
    assert field["max_abs_reference"] != pytest.approx(9.25)
    assert field["max_abs_reference"] != pytest.approx(field["max_abs_error"])

    # Bitwise (zero-tolerance) fields never accumulate an error, but the
    # reference magnitude is an independent observation and is still present.
    reference, development = states("phi0")
    bitwise = _compare(native, reference, development)["fields"]["phi0"]
    assert bitwise["bitwise"] is True
    assert bitwise["max_abs_error"] == 0.0
    assert bitwise["max_abs_reference"] == pytest.approx(9.5, rel=1.0e-6)

    # Exact float and integral fields take the bitwise branch as well.
    reference, development = states("stress", exact=True)
    exact = _compare(native, reference, development, {"atol": 1.0, "rtol": 1.0})[
        "fields"
    ]["stress"]
    assert exact["policy_source"] == "exact"
    assert exact["max_abs_error"] == 0.0
    assert exact["max_abs_reference"] == pytest.approx(9.5, rel=1.0e-6)

    integral = _compare(
        native,
        _state(
            backend,
            {"type_to_active": _field([-4, 2, 7], dtype="int32", space=space)},
        ),
        _state(
            backend,
            {"type_to_active": _field([-4, 2, 6], dtype="int32", space=space)},
        ),
    )["fields"]["type_to_active"]
    assert integral["max_abs_error"] == 0.0
    assert integral["max_abs_reference"] == pytest.approx(7.0)


@pytest.mark.parametrize("backend, space", BACKENDS)
@pytest.mark.parametrize("determinism", ["deterministic", "atomic", "atomic_dependent"])
def test_field_report_projects_reference_determinism(
    native, backend, space, determinism
):
    declared = {}
    if backend == "sm_120" and determinism != "deterministic":
        declared = {"sm_120": {"atol": 1.0e-4, "rtol": 1.0e-3}}
    values = np.array([1.0, -2.0], dtype=np.float32)

    def state():
        return _state(
            backend,
            {
                "h1_adj": _field(
                    values,
                    space=space,
                    determinism=determinism,
                    declared_policies=declared,
                )
            },
        )

    report = _compare(native, state(), state())
    field = report["fields"]["h1_adj"]
    assert field["determinism"] == determinism
    assert field["max_abs_reference"] == pytest.approx(2.0)


def test_determinism_reports_the_reference_declaration(native):
    reference = _state("host", {"h1": _field([1.0, 2.0], determinism="atomic")})
    development = _state(
        "host", {"h1": _field([1.0, 2.0], determinism="atomic_dependent")}
    )
    field = _compare(native, reference, development)["fields"]["h1"]
    assert field["determinism"] == "atomic"


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_float64_ulp_distance_spans_opposite_signs(native, backend, space):
    reference_values = np.array([1.0e308, -1.0e308, 0.0, -0.0], dtype=np.float64)
    candidate_values = np.array([-1.0e308, 1.0e308, -0.0, 0.0], dtype=np.float64)
    policy = {"atol": 1.0e6, "rtol": 0.0, "max_ulp": 1.0, "ulp_advisory": True}
    report = _compare(
        native,
        _state(
            backend,
            {"m0": _field(reference_values, dtype="float64", space=space)},
        ),
        _state(
            backend,
            {"m0": _field(candidate_values, dtype="float64", space=space)},
        ),
        policy,
    )
    field = report["fields"]["m0"]
    assert field["first_mismatch_index"] == 0
    # The two extremes sit on opposite halves of the monotone unsigned
    # mapping; a signed distance would have overflowed int64 here.
    assert field["max_ulp_distance"] > 1.8e19
    assert field["ulp_excess_count"] == 2

    zeros = _compare(
        native,
        _state(backend, {"m0": _field([0.0], dtype="float64", space=space)}),
        _state(backend, {"m0": _field([-0.0], dtype="float64", space=space)}),
        policy,
    )
    assert zeros["ok"] is True
    assert zeros["fields"]["m0"]["max_ulp_distance"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Policy precedence, provenance, and the SM120 declaration requirement
# ---------------------------------------------------------------------------


def test_policy_precedence_and_provenance(native):
    reference_values = np.array([1.0, 2.0], dtype=np.float32)
    candidate_values = reference_values + np.float32(1.0e-3)
    reference = _state(
        "host",
        {
            "override_target": _field(reference_values),
            "declared_target": _field(
                reference_values,
                declared_policies={"host": {"atol": 0.5, "rtol": 0.0}},
            ),
            "scalar_target": _field(reference_values),
        },
    )
    development = _state(
        "host",
        {
            "override_target": _field(candidate_values),
            "declared_target": _field(
                candidate_values,
                declared_policies={"host": {"atol": 0.5, "rtol": 0.0}},
            ),
            "scalar_target": _field(candidate_values),
        },
    )
    policy = {
        "atol": 1.0e-4,
        "rtol": 0.0,
        "overrides": {"override_target": {"atol": 0.0, "rtol": 0.0}},
    }
    report = _compare(native, reference, development, policy)
    fields = report["fields"]
    assert fields["override_target"]["policy_source"] == "override"
    assert fields["override_target"]["bitwise"] is True
    assert fields["declared_target"]["policy_source"] == "declared"
    assert fields["declared_target"]["atol"] == 0.5
    assert fields["scalar_target"]["policy_source"] == "scalar"
    assert fields["scalar_target"]["atol"] == 1.0e-4
    assert report["failing_fields"] == ["override_target", "scalar_target"]


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_exact_float_override_does_not_relax_integral_exactness(native, backend, space):
    reference = _state(
        backend,
        {
            "float": _field([1.0, 2.0], exact=True, space=space),
            "integer": _field([1, 2], dtype="int32", space=space),
        },
    )
    development = _state(
        backend,
        {
            "float": _field([1.0, 2.0 + 1.0e-3], exact=True, space=space),
            "integer": _field([1, 3], dtype="int32", space=space),
        },
    )
    report = _compare(
        native,
        reference,
        development,
        {
            "overrides": {
                "float": {"atol": 1.0e-2, "rtol": 0.0},
                "integer": {"atol": 100.0, "rtol": 0.0},
            }
        },
    )
    floating = report["fields"]["float"]
    assert floating["policy_source"] == "override"
    assert floating["bitwise"] is False
    assert floating["policy_failed"] is False
    integral = report["fields"]["integer"]
    assert integral["policy_source"] == "exact"
    assert integral["bitwise"] is True
    assert integral["policy_failed"] is True
    assert report["failing_fields"] == ["integer"]


def test_sm120_atomic_field_uses_declared_absolute_relative_policy(native):
    reference_values = np.array([1.0, 1.0e-9], dtype=np.float32)
    candidate_values = np.array([1.0 + 3.0e-6, 8.0e-6], dtype=np.float32)
    reference = _state(
        "sm_120",
        {
            "h1_adj": _field(
                reference_values,
                space="device",
                determinism="atomic",
                declared_policies={"sm_120": H1_ADJ_POLICY},
            ),
            "directed_forces": _field(
                reference_values,
                space="device",
                determinism="atomic",
                declared_policies={"sm_120": DIRECTED_FORCES_POLICY},
            ),
        },
    )
    development = _state(
        "sm_120",
        {
            "h1_adj": _field(
                candidate_values,
                space="device",
                determinism="atomic",
                declared_policies={"sm_120": H1_ADJ_POLICY},
            ),
            "directed_forces": _field(
                candidate_values,
                space="device",
                determinism="atomic",
                declared_policies={"sm_120": DIRECTED_FORCES_POLICY},
            ),
        },
    )
    report = _compare(native, reference, development)
    assert report["ok"] is False
    h1_adj = report["fields"]["h1_adj"]
    assert h1_adj["policy_source"] == "declared"
    assert h1_adj["atol"] == pytest.approx(7.0e-6)
    assert h1_adj["rtol"] == pytest.approx(7.0)
    assert h1_adj["max_ulp"] == pytest.approx(7.0e9)
    assert h1_adj["first_mismatch_index"] == 1
    # The reported spread is the double difference of the two FP32 values, so
    # derive the expectation from the same fixtures instead of the literal.
    spread = abs(float(candidate_values[1]) - float(reference_values[1]))
    assert h1_adj["max_abs_error"] == pytest.approx(spread, rel=1.0e-12)
    directed = report["fields"]["directed_forces"]
    assert directed["policy_source"] == "declared"
    assert directed["atol"] == pytest.approx(1.0e-5)
    assert directed["rtol"] == pytest.approx(1.0)
    assert directed["policy_failed"] is False
    # The established FP32 routing fallback would have accepted this spread;
    # the declared measured policy must not be relaxed to it.
    assert spread <= (
        ROUTING_PARITY_POLICY["atol"]
        + ROUTING_PARITY_POLICY["rtol"] * abs(float(reference_values[1]))
    )
    assert report["failing_fields"] == ["h1_adj"]

    # A valid declaration stays mandatory, and an explicit caller override
    # then supplies the numerical values used for the verdict.
    override = {
        "atol": 1.0e-3,
        "rtol": 0.0,
        "overrides": {"h1_adj": {"atol": 1.0e-3, "rtol": 0.0}},
    }
    overridden = _compare(native, reference, development, override)
    assert overridden["fields"]["h1_adj"]["policy_source"] == "override"
    assert overridden["fields"]["h1_adj"]["policy_failed"] is False
    assert overridden["ok"] is True
    assert overridden["failing_fields"] == []


def test_sm120_atomic_field_without_policy_is_schema_error(native):
    reference = _state(
        "sm_120",
        {"h1_adj": _field([1.0], space="device", determinism="atomic")},
    )
    development = _state(
        "sm_120",
        {"h1_adj": _field([1.0], space="device", determinism="atomic")},
    )
    with pytest.raises(ValueError, match="declares no nonzero"):
        _compare(native, reference, development)
    # The scalar fallback never rescues a missing declaration.
    with pytest.raises(ValueError, match="declares no nonzero"):
        _compare(native, reference, development, {"atol": 1.0, "rtol": 1.0})

    # An explicit caller override is not a declaration: the route obligation
    # is checked before any override is applied.
    override = {
        "atol": 1.0e-3,
        "rtol": 0.0,
        "overrides": {"h1_adj": {"atol": 1.0e-3, "rtol": 0.0}},
    }
    drifted = _state(
        "sm_120",
        {"h1_adj": _field([1.0 + 1.0e-4], space="device", determinism="atomic")},
    )
    with pytest.raises(ValueError, match="declares no nonzero"):
        _compare(native, reference, drifted, override)


def test_atomic_dependent_consumer_does_not_default_to_bitwise(native):
    reference_values = np.array([1.0, 2.0], dtype=np.float32)
    candidate_values = np.nextafter(reference_values, np.float32(np.inf)).astype(
        np.float32
    )
    reference = _state(
        "sm_120",
        {
            "field_z": _field(
                reference_values,
                space="device",
                determinism="atomic_dependent",
                declared_policies={"sm_120": ROUTING_PARITY_POLICY},
            )
        },
    )
    development = _state(
        "sm_120",
        {
            "field_z": _field(
                candidate_values,
                space="device",
                determinism="atomic_dependent",
                declared_policies={"sm_120": ROUTING_PARITY_POLICY},
            )
        },
    )
    report = _compare(native, reference, development)
    assert report["ok"] is True
    field = report["fields"]["field_z"]
    assert field["policy_source"] == "declared"
    assert field["bitwise"] is False
    assert field["bitwise_drift_count"] == 2

    undeclared_development = _state(
        "sm_120",
        {
            "field_z": _field(
                candidate_values, space="device", determinism="atomic_dependent"
            )
        },
    )
    undeclared_reference = _state(
        "sm_120",
        {
            "field_z": _field(
                reference_values, space="device", determinism="atomic_dependent"
            )
        },
    )
    with pytest.raises(ValueError, match="declares no nonzero"):
        _compare(native, undeclared_reference, undeclared_development)


def test_unsupported_policy_backend_is_rejected(native):
    state = _state("cuda", {"phi0": _field([1.0])})
    with pytest.raises(ValueError, match="unsupported"):
        _compare(native, state, state)


def test_field_subset_reduces_coverage(native):
    reference = _state(
        "host",
        {
            "phi0": _field([1.0, 2.0]),
            "h1": _field([3.0, 4.0]),
        },
    )
    development = _state(
        "host",
        {
            "phi0": _field([1.0, 2.0]),
            "h1": _field([3.0, 4.5]),
        },
    )
    full = _compare(native, reference, development)
    assert full["ok"] is False
    assert full["coverage_reduced"] is False
    subset = _compare(native, reference, development, fields=["phi0"])
    assert subset["ok"] is True
    assert subset["coverage_reduced"] is True
    assert list(subset["fields"]) == ["phi0"]


# ---------------------------------------------------------------------------
# Transition integrity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_transition_allows_only_mutable_output_validity_progress(
    native, backend, space
):
    before = _state(backend, {"output": _field([1.0, 2.0], valid=False, space=space)})
    after = _state(backend, {"output": _field([1.0, 2.0], space=space)})
    assert _transition(native, before, after, {"output": "writable"}) == []
    assert _transition(native, before, after, {"output": "read_only"}) == [
        "output:validity"
    ]
    assert _transition(native, after, before, {"output": "writable"}) == [
        "output:validity"
    ]


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_transition_allows_mutable_logical_extent_changes(native, backend, space):
    before = _state(
        backend,
        {
            "output": _field(
                [1.0, 2.0, 3.0, 4.0],
                shape=[1, 4],
                capacity_elements=6,
                space=space,
            )
        },
    )
    after = _state(
        backend,
        {"output": _field([9.0, 8.0], shape=[1, 2], capacity_elements=6, space=space)},
    )
    assert _transition(native, before, after, {"output": "writable"}) == []
    assert _transition(native, before, after, {"output": "read_only"}) == [
        "output:integrity"
    ]
    after["fields"]["output"]["storage"][5] = 99.0
    assert _transition(native, before, after, {"output": "writable"}) == [
        "output:logical_tail"
    ]


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_read_only_net_mutation_and_writable_tail_integrity_are_checked(
    native, backend, space
):
    reference_values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    writable_values = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    zeros = np.zeros(2, dtype=np.float32)

    def guarded(values, **kwargs):
        return _field(
            values,
            leading_guards=2,
            trailing_guards=2,
            leading_canary=0xA7,
            trailing_canary=0x5C,
            space=space,
            **kwargs,
        )

    before = _state(
        backend,
        {
            "phi1": guarded(reference_values),
            "h1_adj": guarded(writable_values, capacity_elements=6),
            "a0_adj": guarded(reference_values),
            "m0_adj": guarded(writable_values, capacity_elements=6),
            "phi0": guarded(reference_values),
            "density_dot0": guarded(zeros),
            "empty_target": guarded(
                np.zeros(2, dtype=np.float32), nonzero_required=True
            ),
        },
    )
    mutated_writable = guarded(
        np.array([5.5, 6.0, 7.0, 8.0], dtype=np.float32), capacity_elements=6
    )
    damaged_tail = guarded(writable_values, capacity_elements=6)
    damaged_tail["storage"][6] = np.float32(99.0)
    damaged_guard = guarded(reference_values)
    damaged_guard["storage"].view(np.uint8)[0] = 0x00
    after = _state(
        backend,
        {
            "phi1": guarded(reference_values),
            "h1_adj": mutated_writable,
            "a0_adj": guarded(np.array([9.0, 2.0, 3.0, 4.0], dtype=np.float32)),
            "m0_adj": damaged_tail,
            "phi0": damaged_guard,
            "density_dot0": guarded(zeros, valid=False),
            "empty_target": guarded(
                np.zeros(2, dtype=np.float32), nonzero_required=True
            ),
        },
    )
    violations = _transition(
        native,
        before,
        after,
        {
            "phi1": "read_only",
            "h1_adj": "writable",
            "a0_adj": "read_only",
            "m0_adj": "writable",
            "phi0": "writable",
            "density_dot0": "read_only",
            "empty_target": "writable",
        },
    )
    assert violations == [
        "a0_adj:read_only_mutation",
        "density_dot0:validity",
        "empty_target:nonzero",
        "m0_adj:logical_tail",
        "phi0:guard",
    ]


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_transition_alias_groups_follow_the_declared_writer(native, backend, space):
    first = np.array([1.0, 2.0], dtype=np.float32)
    second = np.array([1.0, 2.0], dtype=np.float32)

    def alias_fields(left, right):
        return {
            "h1_adj": _field(
                left, alias_group="h1_adj", alias_relation="exact", space=space
            ),
            "h1_adj_alias": _field(
                right,
                alias_group="h1_adj",
                alias_relation="exact",
                exact_alias_of="h1_adj",
                space=space,
            ),
        }

    before = _state(backend, alias_fields(first, second))
    updated = np.array([1.5, 2.5], dtype=np.float32)
    after = _state(backend, alias_fields(updated, updated.copy()))
    assert (
        _transition(
            native,
            before,
            after,
            {"h1_adj": "writable", "h1_adj_alias": "read_only"},
        )
        == []
    )

    # An exact alias group must still hold one logical payload per state.
    broken = _state(
        backend,
        {
            "h1_adj": _field(
                updated,
                alias_group="h1_adj",
                alias_relation="exact",
                space=space,
            ),
            "h1_adj_alias": _field(
                np.array([9.0, 9.0], dtype=np.float32),
                alias_group="h1_adj",
                alias_relation="exact",
                space=space,
            ),
        },
    )
    assert _transition(
        native,
        before,
        broken,
        {"h1_adj": "writable", "h1_adj_alias": "read_only"},
    ) == ["h1_adj:alias", "h1_adj_alias:alias"]


@pytest.mark.parametrize("backend, space", BACKENDS)
def test_transition_reports_layout_integrity(native, backend, space):
    values = np.array([1.0, 2.0], dtype=np.float32)
    before = _state(
        backend,
        {"phi1": _field(values, leading_guards=1, leading_canary=0xA7, space=space)},
    )
    changed_layout = _state(
        backend,
        {
            "phi1": _field(
                values,
                leading_guards=1,
                leading_canary=0xA7,
                capacity_elements=3,
                space=space,
            )
        },
    )
    assert _transition(native, before, changed_layout, {"phi1": "read_only"}) == [
        "phi1:integrity"
    ]
