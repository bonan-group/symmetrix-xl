"""Staged MH-0 evaluation of a two-interaction MACEField model.

The staged route is the nine-stage ``angular-slabs-v1`` bundle driven by
``execute_foundation_pipeline``. For a field model the driver splits the
field-free fused ``C = P*U`` H1 leg into ``S0 = M0*P_l``, ``S1 = S0 + field``
and ``S2 = S1*U_l``, re-bases the readout on S1's scalar block and routes the
readout adjoint back before the field pushback. These tests compare that route
with the whole-model field path (``compute_prepared_factorized_field``) on the
same prepared graph.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import pytest


PROPERTIES = ("energy", "forces", "stress", "polarization")

# Pinned to roughly 10x the measured staged-vs-whole-model spread on the
# dielectric fixture (field and zero-field), so the tolerance still separates
# the split P -> field -> U route from the U^-1-compensated leg PR #9 removed
# (that drift is ~1e-4 eV/A). Measured maxima: energy 2.4e-6/8.1e-8,
# forces 1.4e-6/1.3e-5, stress 4.2e-7 (rel dominated by near-zero
# components), polarization 2.0e-8/2.2e-6.
TOLERANCES = {
    "energy": {"rtol": 1e-6, "atol": 5e-6},
    "forces": {"rtol": 1e-4, "atol": 1e-5},
    "stress": {"rtol": 1e-4, "atol": 5e-6},
    "polarization": {"rtol": 1e-4, "atol": 2e-7},
}


def _dielectric_fixture():
    from ase.build import bulk

    # The dielectric fixture the whole-model MACEField tests evaluate.
    return bulk("AlN", "wurtzite", a=3.112, c=4.982)


def _with_field(atoms, field):
    atoms = atoms.copy()
    atoms.info["electric_field"] = np.asarray(field, dtype=float)
    return atoms


def _collect(calculator, properties=PROPERTIES):
    return {name: np.array(calculator.results[name], copy=True) for name in properties}


def _whole_model_field_outputs(model_path, atoms, field, properties=PROPERTIES):
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
    )
    try:
        calculator.calculate(_with_field(atoms, field), properties=list(properties))
        # The whole-model field reference must run the direct field path. Which
        # direct plan the capacity request resolves to is backend-dependent: the
        # host selects `mh0-direct-capacity-retained`, an SM120 device falls back
        # to `mh0-direct-speed`. Anything else (a tiled plan, the staged
        # pipeline, a non-direct route) is a wrong reference.
        assert calculator.execution_plan["selected_id"].startswith("mh0-direct-")
        return _collect(calculator, properties)
    finally:
        calculator.evaluator = None
        del calculator


def _staged_calculator(model_path):
    """A calculator with the staged policy requested (bundle not loaded yet)."""
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    evaluator = calculator.evaluator
    evaluator._set_direct_foundation(True)
    evaluator._set_direct_foundation_pipeline(True)
    evaluator.set_streamed_edges("direct")
    # The capacity profile routes through the low-memory admission, which
    # requires the generated whole-model artifact; the staged bundle replaces
    # stage execution, not that prerequisite.
    calculator.execution_profile = "capacity"
    calculator.low_memory_request = True
    return calculator


def _configure_staged_jit(calculator, model_path):
    """Load the generated prerequisite from the cache (caller sets the policy)."""
    calculator._configure_jit(
        model_file=str(model_path),
        model_data=json.loads(Path(model_path).read_text()),
        dtype="float32",
        streamed_edges="direct",
    )


@contextlib.contextmanager
def _open_staged_field(model_path, stage_records):
    """Yield a calculator whose evaluator routes through the loaded bundle.

    The bundle is loaded once and the evaluator stays alive for the whole
    body, so a test that evaluates twice reuses the same per-evaluation
    buffers and the same compiled stages.
    """
    calculator = _staged_calculator(model_path)
    evaluator = calculator.evaluator
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
            _configure_staged_jit(calculator, model_path)
            set_plan_request = getattr(evaluator, "_set_execution_plan_request", None)
            if callable(set_plan_request):
                set_plan_request("direct", "capacity", "mh0-direct-capacity-retained")
            evaluator._load_foundation_pipeline_bundle(list(stage_records))
            resolve_plan = getattr(evaluator, "_resolve_execution_plan", None)
            if callable(resolve_plan):
                resolve_plan()
            yield calculator
    finally:
        calculator.evaluator = None
        del calculator


def _staged_field_outputs(model_path, stage_records, atoms, field):
    with _open_staged_field(model_path, stage_records) as calculator:
        evaluator = calculator.evaluator
        calculator.calculate(_with_field(atoms, field), properties=list(PROPERTIES))
        report = dict(evaluator.foundation_pipeline_report)
        fallback = int(evaluator.factorized_fallback_evaluation_count)
        assert report["layout"] == "angular-slabs-v1"
        # One nine-stage evaluation, or an exact multiple when the response
        # properties rebuild the primal; never a partial or mixed route.
        launches = int(report["stage_launch_count"])
        assert launches >= 9 and launches % 9 == 0
        assert fallback == 0
        # Pin the reserved byte contract independently: the field model must
        # report exactly the planner total, including the two per-path channel
        # GEMM temps the GEMM-structured field legs reserve.
        model_data = json.loads(Path(model_path).read_text())
        l_max = int(model_data["L_max"])
        path_counts = {}
        for path_row in model_data["execution_contracts"]["R1"]["paths"]:
            output_l = int(path_row["output_l"])
            path_counts[output_l] = path_counts.get(output_l, 0) + 1
        phi_components = sum(
            (2 * output_l + 1) * count for output_l, count in path_counts.items()
        )
        # The field route runs the same reuse default as the field-free one,
        # so the mirror subtracts the bound adjoint slabs exactly when the
        # report says the run reused them.
        reuse_bound = (
            _staged_reuse_bound_node_floats(
                int(report["active_types"]),
                int(model_data["num_channels"]),
                int(report["r0_basis_width"]),
                phi_components,
                (l_max + 1) ** 2,
            )
            if report["state_policy"] == "reuse-adjoints-v1"
            else 0
        )
        expected_workspace = _staged_workspace_bytes(
            int(report["capacity_nodes"]),
            int(report["workspace_edges"]),
            int(report["active_types"]),
            int(model_data["num_channels"]),
            int(report["r0_basis_width"]),
            phi_components,
            (l_max + 1) ** 2,
            field_coupling=True,
            field_paths=len(
                model_data["field_couplings"][0]["field_feats_instructions"]
            ),
            field_components=2 * l_max + 1,
            reuse_bound_node_floats=reuse_bound,
            cursor_staging_edges=int(report["workspace_edges"]),
        )
        # Ruling (test_staged_field_matches_whole_model and
        # test_staged_field_zero_field_isolates_readout_basis): 86f06aa9
        # ("fix: count the compact stream the staged tiled walk holds")
        # counted the cursor's per-edge geometry staging (4 doubles per
        # candidate edge) in the staged workspace estimate, so this reserved
        # pin moved from 288,260 to 302,212 (436 candidate edges at this
        # fixture); the ladder's documents commit states the contract and
        # the second forward merge's workspace re-record accepted the same
        # term, so the formula carries it for the reserved figure only.
        assert int(report["workspace_bytes"]) == expected_workspace
        # The staged field route is qualified under adjoint reuse: the
        # report must name the policy and a positive reclaimed byte count,
        # so the field parity above cannot silently run retained.
        assert report["state_policy"] == "reuse-adjoints-v1"
        assert int(report["reused_state_bytes"]) > 0
        return _collect(calculator)


def _assert_outputs_match(staged, whole, label):
    failures = []
    for name, limit in TOLERANCES.items():
        actual = np.asarray(staged[name], dtype=np.float64).reshape(-1)
        expected = np.asarray(whole[name], dtype=np.float64).reshape(-1)
        assert actual.shape == expected.shape, name
        # A NaN spread compares false against every bound, so a non-finite
        # value would silently look like agreement.
        if not (np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))):
            failures.append(f"{label} {name}: non-finite staged or whole value")
            continue
        spread = np.abs(actual - expected)
        scale = np.maximum(np.abs(expected), np.finfo(np.float64).tiny)
        allowed = limit["atol"] + limit["rtol"] * np.abs(expected)
        summary = (
            f"{label} {name}: max|delta|={spread.max():.3e} "
            f"max_rel={np.max(spread / scale):.3e} "
            f"rtol={limit['rtol']:.1e} atol={limit['atol']:.1e}"
        )
        if np.any(spread > allowed):
            failures.append(summary)
    assert not failures, "; ".join(failures)


# The three MACEField oracle cases: zero field, a field on the same
# structure, and a second composition under a field.
_MACEFIELD_ORACLE_CASES = (
    "water48_bulk_macefield_zero_float64",
    "water48_bulk_macefield_field0p1_float64",
    "srtio3_40_rattled_macefield_field0p1_float64",
)


def _oracle_tolerance(case, name):
    """The absolute tolerance the oracle declares for one property."""

    return float(case.manifest["properties"][name]["atol"])


def _oracle_value(case, name):
    return np.asarray(case.arrays[name], dtype=np.float64)


def _oracle_model(checkpoint, case, directory):
    """Export the oracle's checkpoint for the case's species.

    The options are the oracle generator's for `MACEField`
    (`tools/foundation_oracle.py`, `export_options`): the `mp-dielectric`
    head on a 4096-point spline grid, so both routes evaluate the model the
    corpus was captured from.
    """
    from symmetrix.extract_mace_data import extract_mace_data

    species = sorted({int(z) for z in case.arrays["numbers"].tolist()})
    data = extract_mace_data(
        str(checkpoint),
        species=species,
        head="mp-dielectric",
        num_spline_points=4096,
    )
    path = directory / f"{'-'.join(map(str, species))}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def _oracle_atoms(case):
    """The oracle structure, carrying its external field as the input does."""
    from ase import Atoms

    return _with_field(
        Atoms(
            numbers=np.asarray(case.arrays["numbers"], dtype=int),
            positions=np.asarray(case.arrays["positions"], dtype=float),
            cell=np.asarray(case.arrays["cell"], dtype=float),
            pbc=np.asarray(case.arrays["pbc"], dtype=bool),
        ),
        case.arrays["external_field"],
    )


def _expected_staged_target():
    """The stage target the loaded backend must select for a staged route."""
    from symmetrix import prepare
    from symmetrix import symmetrix as native_symmetrix

    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    space = native_symmetrix._kokkos_default_execution_space()
    if space == "Cuda":
        backend = "cuda"
    elif space in ("Hip", "HIP"):
        backend = "hip"
    else:
        backend = "host"
    return prepare._foundation_target(backend)


def _staged_route_outputs(model_path, atoms, field, properties):
    """The staged calculator route's published properties at one field.

    `Symmetrix(execution_pipeline="staged")` owns the staged publisher. The
    bundle-driven evaluators of `_open_staged_field` stay on the whole-module
    calculator path and never reach it.
    """
    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(model_path), dtype="float32", execution_pipeline="staged"
    )
    try:
        calculator.calculate(_with_field(atoms, field), properties=list(properties))
        # A device run must compile and load the device stage set; a host
        # artifact set here would make every parity assertion below pass
        # without touching the target GPU.
        assert calculator.staged_target == _expected_staged_target()
        return _collect(calculator, properties)
    finally:
        calculator.evaluator = None
        del calculator


@pytest.fixture(scope="module")
def oracle_routes(tmp_path_factory, macefield_model_path):
    """Resolve an oracle case name to its model, atoms, field and record.

    The two water cases share one species set, so their model is exported
    once and its stages and whole-module artifact compile once.
    """
    from symmetrix.oracle import load_oracle_case

    directory = tmp_path_factory.mktemp("macefield-oracle-models")
    models = {}
    routes = {}

    def resolve(name):
        if name not in routes:
            case = load_oracle_case(name)
            species = tuple(sorted({int(z) for z in case.arrays["numbers"].tolist()}))
            if species not in models:
                models[species] = _oracle_model(macefield_model_path, case, directory)
            routes[name] = {
                "model_path": models[species],
                "atoms": _oracle_atoms(case),
                "field": np.asarray(case.arrays["external_field"], dtype=float),
                "case": case,
            }
        return routes[name]

    return resolve


def _outputs(routes, route, case, properties):
    """One route's published properties on one oracle case."""
    entry = routes(case)
    if route == "staged":
        return _staged_route_outputs(
            entry["model_path"], entry["atoms"], entry["field"], properties
        )
    return _whole_model_field_outputs(
        entry["model_path"], entry["atoms"], entry["field"], properties
    )


@pytest.fixture(scope="module")
def macefield_json_path(tmp_path_factory, macefield_model_path):
    from symmetrix.extract_mace_data import extract_mace_data

    path = tmp_path_factory.mktemp("macefield-staged-json") / "macefield.json"
    data = extract_mace_data(
        macefield_model_path, species=[7, 13], head="mp-dielectric"
    )
    assert data["foundation_pipeline"]["stages"].keys() >= {"M0", "M1"}
    assert data["h1_affine_mode"] == "pre_linear_up"
    assert data["has_field_coupling"] is True
    # The target checkpoint natively declares ZBL, and the staged field route
    # composes it through the same `compute_ZBL_foundation` pass the field-free
    # staged route uses (the whole-model field path applies `compute_ZBL` under
    # the same flag). The parity comparisons below are therefore ZBL-inclusive,
    # not a field-free corner: a dropped or doubled ZBL term moves the energy
    # by far more than the pinned tolerance.
    assert data["has_zbl"] is True
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def _prepare_staged_records(macefield_json_path, cache_root, variant_overrides=None):
    """Compile the nine stage artifacts for the loaded backend.

    ``variant_overrides`` is the per-stage variant argument: it replaces the
    default variant of each stage it names.
    """

    from symmetrix import symmetrix as native_symmetrix
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_stage_artifact,
    )
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry

    model_data = json.loads(macefield_json_path.read_text())
    registry = load_foundation_stage_registry(None)
    order = registry.foundation_stage_order(model_data)
    # The bundle loader refuses a request whose target does not match the
    # loaded backend, so artifacts follow the execution space exactly.
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    execution_space = native_symmetrix._kokkos_default_execution_space()
    if execution_space == "Cuda":
        target = "sm_120"
    elif execution_space in ("Hip", "HIP"):
        target = str(native_symmetrix._backend_build_info()["architecture"])
    else:
        target = "host"
    variants = (
        registry.HOST_STAGE_VARIANTS
        if target == "host"
        else registry.DEFAULT_STAGE_VARIANTS
    )
    variants = {**variants, **(variant_overrides or {})}
    # The bundle loader compares each request's model-file identity with the
    # loaded evaluator's, so the records must be built from an
    # evaluator constructed from this model file.
    evaluator = native_symmetrix.MACEKokkosFloat(str(macefield_json_path))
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
    return order, records


@pytest.fixture(scope="module")
def staged_bundle(macefield_json_path, tmp_path_factory):
    """Compile the nine stage artifacts for the loaded backend.

    ``prepare_foundation_stage_artifact`` is the per-stage compile path; the
    parity tests assemble the bundle from those records so each evaluation
    reuses one compiled set. The bundle-wide
    ``prepare_foundation_pipeline_module`` is exercised by
    ``test_macefield_foundation_artifact.py``, which asserts the admission
    gate produces the same two-interaction sequence.
    """

    with pytest.MonkeyPatch.context() as monkeypatch:
        cache_root = Path(
            os.environ.get("SYMMETRIX_JIT_CACHE")
            or tmp_path_factory.mktemp("macefield-staged-cache")
        )
        monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache_root))
        order, records = _prepare_staged_records(macefield_json_path, cache_root)
        yield {"model_path": macefield_json_path, "records": records, "order": order}


def test_staged_field_matches_whole_model(staged_bundle):
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    whole = _whole_model_field_outputs(staged_bundle["model_path"], atoms, field)
    staged = _staged_field_outputs(
        staged_bundle["model_path"], staged_bundle["records"], atoms, field
    )
    _assert_outputs_match(staged, whole, "field")


def test_staged_field_zero_field_isolates_readout_basis(staged_bundle):
    atoms = _dielectric_fixture()
    field = np.zeros(3)
    whole = _whole_model_field_outputs(staged_bundle["model_path"], atoms, field)
    staged = _staged_field_outputs(
        staged_bundle["model_path"], staged_bundle["records"], atoms, field
    )
    _assert_outputs_match(staged, whole, "zero-field")


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_polarizability_matches_whole_module(case, oracle_routes):
    """The staged field difference equals the whole-module analytic hessian.

    The staged cursor returns only the field adjoint, so `polarizability` is
    the central difference of the published polarization along each axis,
    divided by `2 h eps0`: the whole-module identity
    `-hessian / volume / eps0` on its first-order derivative. A sign flip or
    a swapped component fails here, not only at the oracle.
    """
    properties = ("energy", "forces", "polarization", "polarizability")
    staged = _outputs(oracle_routes, "staged", case, properties)
    whole = _outputs(oracle_routes, "whole", case, properties)
    assert staged["polarizability"].shape == whole["polarizability"].shape
    np.testing.assert_allclose(
        staged["polarizability"], whole["polarizability"], rtol=1e-3, atol=3e-3
    )


def test_staged_polarizability_step_halving_is_consistent(oracle_routes, monkeypatch):
    """Halving the recorded step moves the result inside the whole-module gate.

    Stage noise enters the difference as `1 / h` and the truncation as
    `h²`; a step still dominated by either fails this before it can reach
    the oracle tolerance.
    """
    from symmetrix import calculator as calculator_module

    reference = {
        case: _outputs(oracle_routes, "staged", case, ("polarizability",))[
            "polarizability"
        ]
        for case in _MACEFIELD_ORACLE_CASES
    }
    monkeypatch.setattr(
        calculator_module,
        "_STAGED_RESPONSE_FIELD_STEP",
        0.5 * calculator_module._STAGED_RESPONSE_FIELD_STEP,
    )
    for case, expected in reference.items():
        halved = _outputs(oracle_routes, "staged", case, ("polarizability",))[
            "polarizability"
        ]
        np.testing.assert_allclose(halved, expected, rtol=0, atol=1e-3, err_msg=case)


def _assert_response_leaves_the_unperturbed_results(
    responses, case, oracle_routes, monkeypatch
):
    """Requesting field responses does not disturb the other published results.

    Seven evaluations run on one prepared graph whatever the requested
    `responses`: the applied field, then `E +/- step e_s` for the three
    axes, so one set of six perturbed evaluations serves every requested
    response. The energy, forces, stress and polarization published beside
    them are derived from the unperturbed evaluation alone. They are
    compared bitwise with a request without the responses that is fed that
    same recorded evaluation: the threaded float32 stages do not repeat
    bitwise, so two live evaluations would differ by round-off.
    """
    from symmetrix import Symmetrix
    from symmetrix import calculator as calculator_module
    from symmetrix.pipeline import PipelineSession

    entry = oracle_routes(case)
    properties = ("energy", "forces", "stress", "polarization")
    requested = (*properties, *responses)
    atoms = _with_field(entry["atoms"], entry["field"])
    step = calculator_module._STAGED_RESPONSE_FIELD_STEP
    recorded = []
    # The calculator passes launch tuning directly to the foundation walk.
    # The six field probes reach the same walk through session.evaluate().
    evaluate = PipelineSession._evaluate_foundation

    def recording_evaluate(session, atoms, **kwargs):
        reduced = evaluate(session, atoms, **kwargs)
        recorded.append(
            (
                np.array(kwargs["electric_field"], copy=True),
                session._handle.evaluator.factorized_graph_generation,
                reduced,
            )
        )
        return reduced

    calculator = Symmetrix(
        str(entry["model_path"]), dtype="float32", execution_pipeline="staged"
    )
    try:
        with monkeypatch.context() as patch:
            patch.setattr(PipelineSession, "_evaluate_foundation", recording_evaluate)
            calculator.calculate(atoms, properties=list(requested))
        with_property = _collect(calculator, requested)

        assert len(recorded) == 7, "one unperturbed and six perturbed evaluations"
        generations = {generation for _, generation, _ in recorded}
        assert generations == {recorded[0][1]}, "a field change prepared a new graph"
        expected_probes = set()
        for axis in range(3):
            for sign in (1.0, -1.0):
                probe = entry["field"].copy()
                probe[axis] += sign * step
                expected_probes.add(tuple(probe))
        assert tuple(recorded[0][0]) == tuple(entry["field"])
        assert {tuple(probe) for probe, _, _ in recorded[1:]} == expected_probes

        unperturbed = recorded[0][2]
        with monkeypatch.context() as patch:
            patch.setattr(
                PipelineSession,
                "_evaluate_foundation",
                lambda session, atoms, **kwargs: unperturbed,
            )
            calculator.calculate(atoms, properties=list(properties))
        without = _collect(calculator, properties)
    finally:
        calculator.evaluator = None
    for key in without:
        np.testing.assert_array_equal(with_property[key], without[key], err_msg=key)
    for name in responses:
        assert np.all(np.isfinite(with_property[name])), name


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_polarizability_leaves_the_unperturbed_results(
    case, oracle_routes, monkeypatch
):
    """Requesting `polarizability` does not disturb the other published results."""
    _assert_response_leaves_the_unperturbed_results(
        ("polarizability",), case, oracle_routes, monkeypatch
    )


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_becs_leaves_the_unperturbed_results(case, oracle_routes, monkeypatch):
    """Requesting `becs` does not disturb the other published results."""
    _assert_response_leaves_the_unperturbed_results(
        ("becs",), case, oracle_routes, monkeypatch
    )


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_polarizability_passes_the_oracle_fixture(case, oracle_routes):
    """Both routes meet the oracle's `polarizability` tolerance on every case."""
    record = oracle_routes(case)["case"]
    tolerance = _oracle_tolerance(record, "polarizability")
    for route in ("staged", "whole"):
        value = _outputs(oracle_routes, route, case, ("polarizability",))[
            "polarizability"
        ].reshape(-1)
        np.testing.assert_allclose(
            value,
            _oracle_value(record, "polarizability"),
            rtol=0,
            atol=tolerance,
            err_msg=route,
        )


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_becs_matches_whole_module(case, oracle_routes):
    """The staged force difference equals the whole-module analytic `becs`.

    The staged cursor returns only the field adjoint, so `becs` is the
    central difference of the published forces along each field axis,
    divided by `2 h`: whole-module's field derivative of the force, in
    its atom / field component / cartesian order. A sign flip, a swapped
    index pair or a wrong axis fails here, not only at the oracle.
    """
    properties = ("forces", "becs")
    staged = _outputs(oracle_routes, "staged", case, properties)
    whole = _outputs(oracle_routes, "whole", case, properties)
    assert staged["becs"].shape == whole["becs"].shape
    np.testing.assert_allclose(staged["becs"], whole["becs"], rtol=1e-3, atol=2e-2)


def test_staged_becs_step_halving_is_consistent(oracle_routes, monkeypatch):
    """Halving the force step moves `becs` inside the whole-module gate.

    The stage rounding of a whole force reduction enters the difference as
    `1 / h` and the truncation as `h**2`; a step still dominated by either
    fails here before it can reach the oracle tolerance.
    """
    from symmetrix import calculator as calculator_module

    properties = ("forces", "becs")
    reference = {
        case: _outputs(oracle_routes, "staged", case, properties)["becs"]
        for case in _MACEFIELD_ORACLE_CASES
    }
    monkeypatch.setattr(
        calculator_module,
        "_STAGED_RESPONSE_FIELD_STEP",
        0.5 * calculator_module._STAGED_RESPONSE_FIELD_STEP,
    )
    for case, expected in reference.items():
        halved = _outputs(oracle_routes, "staged", case, properties)["becs"]
        np.testing.assert_allclose(halved, expected, rtol=0, atol=1e-2, err_msg=case)


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_response_properties_share_the_perturbed_evaluations(
    case, oracle_routes, monkeypatch
):
    """Both responses are differenced on one set of six perturbed evaluations."""
    _assert_response_leaves_the_unperturbed_results(
        ("polarizability", "becs"), case, oracle_routes, monkeypatch
    )


@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_becs_passes_the_oracle_fixture(case, oracle_routes):
    """Both routes meet the oracle's `becs` tolerance on every case."""
    record = oracle_routes(case)["case"]
    tolerance = _oracle_tolerance(record, "becs")
    for route in ("staged", "whole"):
        value = _outputs(oracle_routes, route, case, ("forces", "becs"))["becs"]
        np.testing.assert_allclose(
            value,
            _oracle_value(record, "becs"),
            rtol=0,
            atol=tolerance,
            err_msg=route,
        )


@pytest.mark.gpu
@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_field_outputs_match_whole_module_on_the_device(case, oracle_routes):
    """The staged field route's observables match whole-module on the loaded GPU.

    `_staged_route_outputs` asserts the selected stage target, so this
    comparison runs against device-compiled stages rather than a host stage
    set; the prepared graph stays host-built at these fixture sizes.
    """
    staged = _outputs(oracle_routes, "staged", case, PROPERTIES)
    whole = _outputs(oracle_routes, "whole", case, PROPERTIES)
    _assert_outputs_match(staged, whole, f"{_expected_staged_target()} {case}")


@pytest.mark.gpu
@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_polarizability_matches_whole_module_on_the_device(case, oracle_routes):
    """The staged `polarizability` difference matches whole-module on the loaded GPU."""
    properties = ("polarization", "polarizability")
    staged = _outputs(oracle_routes, "staged", case, properties)
    whole = _outputs(oracle_routes, "whole", case, properties)
    np.testing.assert_allclose(
        staged["polarizability"], whole["polarizability"], rtol=1e-3, atol=3e-3
    )


@pytest.mark.gpu
@pytest.mark.parametrize("case", _MACEFIELD_ORACLE_CASES)
def test_staged_becs_matches_whole_module_on_the_device(case, oracle_routes):
    """The staged `becs` force difference matches whole-module on the loaded GPU."""
    properties = ("forces", "becs")
    staged = _outputs(oracle_routes, "staged", case, properties)
    whole = _outputs(oracle_routes, "whole", case, properties)
    np.testing.assert_allclose(staged["becs"], whole["becs"], rtol=1e-3, atol=2e-2)


def _single_layer_pre_linear_up_model():
    from test_single_layer_foundation_pipeline import _canonical_single_layer_model

    model = _canonical_single_layer_model()
    model["symmetrix_format_version"] = 4
    model["h1_affine_mode"] = "pre_linear_up"
    model["h1_affine_version"] = 1
    model["radial_representation"] = "compact"
    model["H1_product_weights"] = list(model["H1_weights"])
    model["H1_linear_up_weights"] = list(model["H1_weights"])
    for key in ("readout_1_weights", "H2_weights_for_H1"):
        model.pop(key, None)
    return model


def test_field_free_single_layer_pre_linear_up_is_refused(tmp_path):
    """A field-free single-layer model must never carry the v4 basis.

    The shared admission predicate now requires `!field_coupling &&
    !pre_linear_up` for the single-layer arm. The format-4 schema already
    refuses that combination before an evaluator exists, so this asserts the
    reachable refusal names the basis rather than letting such a model reach
    the policy setter with a mode the staged single-layer route does not
    implement.
    """
    from symmetrix import symmetrix as native_symmetrix

    path = tmp_path / "single-layer-pre-linear-up.json"
    path.write_text(json.dumps(_single_layer_pre_linear_up_model()))
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    with pytest.raises(ValueError, match="pre_linear_up"):
        native_symmetrix.MACEKokkosFloat(str(path))


def test_rejected_field_bundle_rolls_back_the_staged_policy(staged_bundle):
    """A rejected bundle cannot leave the evaluator routing staged."""
    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    # The whole-model reference also populates the generated artifact the
    # rolled-back evaluation needs under the required policy.
    whole = _whole_model_field_outputs(model_path, atoms, field)
    calculator = _staged_calculator(model_path)
    evaluator = calculator.evaluator
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
            _configure_staged_jit(calculator, model_path)
            with pytest.raises(ValueError, match="nine stages"):
                evaluator._load_foundation_pipeline_bundle([])
            assert evaluator.direct_foundation_pipeline_requested is False
            report = dict(evaluator.foundation_pipeline_report)
            assert report["requested"] == "false"
            assert report["ready"] == "false"
            calculator.calculate(_with_field(atoms, field), properties=list(PROPERTIES))
            assert int(evaluator.foundation_pipeline_report["stage_launch_count"]) == 0
        _assert_outputs_match(_collect(calculator), whole, "rolled-back")
    finally:
        calculator.evaluator = None
        del calculator


def test_staged_field_analytic_response_properties_are_refused_by_name(staged_bundle):
    """`becs` stays refused at the native response entry under the staged policy.

    The refusal lives in the response entry, so it fires after the bundle has
    loaded and the primal has run: this bundle-driven evaluator evaluates
    energy, forces, stress and polarization only. Asserting the message (not
    a pre-compile failure) pins that the guard is reachable, not merely
    early.
    """
    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        assert calculator.evaluator.foundation_pipeline_ready is True
        with pytest.raises(ValueError, match="does not support the MACEField response"):
            calculator.calculate(
                _with_field(atoms, field),
                properties=["energy", "polarization", "becs"],
            )


def test_staged_polarizability_is_served(macefield_json_path):
    """The staged calculator route publishes `polarizability`.

    This is the route `Symmetrix(execution_pipeline="staged")` drives, the
    one the native refusal above does not reach.
    """
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    outputs = _staged_route_outputs(
        macefield_json_path,
        atoms,
        field,
        ("energy", "polarization", "polarizability"),
    )
    assert np.asarray(outputs["polarizability"]).shape == (9,)
    assert np.all(np.isfinite(outputs["polarizability"]))


def test_staged_becs_is_served(macefield_json_path):
    """The staged calculator route publishes `becs` on the same route.

    `Symmetrix(execution_pipeline="staged")` serves it in whole-module's
    shape; only the native response entry of the bundle-driven evaluator
    above keeps its refusal.
    """
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    outputs = _staged_route_outputs(
        macefield_json_path, atoms, field, ("energy", "forces", "becs")
    )
    assert np.asarray(outputs["becs"]).shape == (len(atoms), 9)
    assert np.all(np.isfinite(outputs["becs"]))


def test_staged_field_response_entry_points_are_refused_by_name(staged_bundle):
    """The hessian and force-derivative entries name the staged route.

    Under the staged policy those two analytic-response kernels require the
    whole-model prepared response, which the staged route does not implement.
    The public entry guards run before any array is read, so empty arrays are
    enough: the assertion is the named refusal, not an argument error.
    """
    model_path = staged_bundle["model_path"]
    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        evaluator = calculator.evaluator
        assert evaluator.foundation_pipeline_ready is True
        empty_int = np.zeros(0, dtype=np.int32)
        empty_float = np.zeros(0, dtype=np.float64)
        args = (
            empty_int,
            empty_int,
            empty_int,
            empty_int,
            empty_float,
            empty_float,
            empty_float,
        )
        for name in (
            "compute_electric_field_hessian",
            "compute_electric_field_force_derivative",
        ):
            with pytest.raises(
                ValueError,
                match="Foundation pipeline evaluation does not support field coupling",
            ):
                getattr(evaluator, name)(0, *args)


def test_staged_field_route_refuses_a_per_node_electric_field(staged_bundle):
    """A `(3*num_nodes,)` field is refused by the staged executor, not reduced.

    The whole-model path can reduce a per-node field into the graph-level
    coupling; the staged H1 split has no per-node reduction, so the executor
    must refuse rather than silently interpret the first three entries.
    """
    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        calculator.calculate(_with_field(atoms, field), properties=["energy", "forces"])
        evaluator = calculator.evaluator
        per_node = np.zeros((len(atoms), 3), dtype=float)
        with pytest.raises(
            ValueError,
            match="per-node electric field is not supported on the staged route",
        ):
            evaluator._compute_prepared_factorized_positions_field(
                int(evaluator.factorized_graph_generation),
                np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
                per_node.reshape(-1),
            )


def test_staged_field_repeat_evaluation_does_not_accumulate(staged_bundle):
    """Two evaluations in one process return the same polarization.

    The electric-field adjoint is a per-evaluation buffer. Reusing the
    evaluator must not add the second evaluation's field pushback onto the
    first's, and an intervening different field must not leave anything
    behind either: an accumulating buffer would scale with the evaluation
    count, not differ by float32 round-off.
    """
    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    other = np.array([-0.03, 0.02, -0.01])

    def evaluate(calculator, value):
        calculator.calculate(
            _with_field(atoms, value), properties=["energy", "polarization"]
        )
        return (
            np.array(calculator.results["polarization"], copy=True),
            np.array(calculator.evaluator.electric_field_adj, copy=True),
        )

    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        first = evaluate(calculator, field)
        second = evaluate(calculator, field)
        _ = evaluate(calculator, other)
        repeated = evaluate(calculator, field)

    # The threaded staged reverse sums float32 partials, so a repeat differs
    # by round-off (bitwise identical at one thread). The defect this pins is
    # an accumulating buffer, which would scale with the evaluation count:
    # these bounds are six orders below the value and would fail a doubling.
    for observed in (second, repeated):
        np.testing.assert_allclose(observed[0], first[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(observed[1], first[1], rtol=1e-5, atol=1e-6)
    scale = float(np.max(np.abs(first[1])))
    assert scale > 0.0
    for observed in (second, repeated):
        assert float(np.max(np.abs(observed[1] - first[1]))) < 1e-3 * scale


def test_staged_field_repeats_skip_graph_prepare(staged_bundle):
    """An unchanged topology reuses the prepared field graph.

    The staged field route takes the native-geometry branch, which has no
    device-resident neighbor graph and therefore re-submits the prepared
    graph on every evaluation. Two evaluations of the same atoms must submit
    it once and still return the same observables; a same-topology cell
    deformation must reuse that graph but re-prepare the geometry for the new
    cell; cutting an atom rebuilds the neighbor cache, so its topology key
    changes and the next evaluation must prepare a new graph instead of
    reusing the stale one.
    """
    from symmetrix import calculator as calculator_module

    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    field = np.array([0.01, -0.02, 0.03])
    deformed = atoms.copy()
    deformed.set_cell(atoms.cell * 1.01, scale_atoms=True)
    whole_deformed = _whole_model_field_outputs(model_path, deformed, field)
    graph_preparations = []
    geometry_preparations = []
    require_surface = calculator_module.family_registry.require_surface

    def counting_require_surface(entry, evaluator, key):
        methods = require_surface(entry, evaluator, key)
        counted = []
        for method in methods:
            name = getattr(method, "__name__", "")
            if name == "_prepare_factorized_graph":

                def counting_graph(*args, __method=method, **kwargs):
                    graph_preparations.append(key)
                    return __method(*args, **kwargs)

                counted.append(counting_graph)
            elif name == "_prepare_factorized_geometry":

                def counting_geometry(*args, __method=method, **kwargs):
                    geometry_preparations.append(key)
                    return __method(*args, **kwargs)

                counted.append(counting_geometry)
            else:
                counted.append(method)
        return tuple(counted)

    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(
                calculator_module.family_registry,
                "require_surface",
                counting_require_surface,
            )
            calculator.calculate(_with_field(atoms, field), properties=list(PROPERTIES))
            first = _collect(calculator)
            assert graph_preparations, "the first evaluation must prepare the graph"
            assert geometry_preparations, "the first evaluation must prepare geometry"
            prepared_once = len(graph_preparations)
            geometry_prepared_once = len(geometry_preparations)

            calculator.calculate(_with_field(atoms, field), properties=list(PROPERTIES))
            second = _collect(calculator)
            assert (
                len(graph_preparations) == prepared_once
            ), "an unchanged topology must not prepare the field graph again"
            _assert_outputs_match(second, first, "repeat")

            # A pure cell deformation keeps the neighbor topology key, so the
            # prepared field graph stays valid; the geometry identity carries
            # the cache's geometry generation, so the new cell re-prepares it
            # and the deformed cell still matches the whole-model route.
            calculator.calculate(
                _with_field(deformed, field), properties=list(PROPERTIES)
            )
            deformed_outputs = _collect(calculator)
            assert len(graph_preparations) == prepared_once, (
                "a same-topology cell deformation must not prepare the field "
                "graph again"
            )
            assert (
                len(geometry_preparations) > geometry_prepared_once
            ), "a cell deformation must re-prepare the geometry"
            _assert_outputs_match(deformed_outputs, whole_deformed, "deformed cell")

            smaller = atoms[:-1]
            calculator.calculate(_with_field(smaller, field), properties=["energy"])
            assert (
                len(graph_preparations) == prepared_once + 1
            ), "a changed topology must prepare a new field graph"


def test_staged_field_polarization_matches_energy_finite_difference(
    staged_bundle,
):
    """The staged polarization is the field derivative of the staged energy.

    `polarization = -dE/dE_field / volume`, so a central difference of the
    staged total energy against the staged polarization is the whole-model
    finite-difference identity for the route that does implement the response.
    """
    model_path = staged_bundle["model_path"]
    atoms = _dielectric_fixture()
    volume = atoms.get_volume()
    field = np.array([0.01, -0.02, 0.03])
    step = 1e-2
    derivative = np.zeros(3, dtype=float)
    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        calculator.calculate(
            _with_field(atoms, field), properties=["energy", "polarization"]
        )
        polarization = np.array(calculator.results["polarization"], copy=True)
        for seed in range(3):
            energies = {}
            for sign in (1.0, -1.0):
                probe = field.copy()
                probe[seed] += sign * step
                calculator.calculate(_with_field(atoms, probe), properties=["energy"])
                energies[sign] = float(calculator.results["energy"])
            derivative[seed] = (energies[1.0] - energies[-1.0]) / (2.0 * step)

    finite_difference = -derivative / volume
    np.testing.assert_allclose(
        finite_difference,
        polarization,
        rtol=0.0,
        atol=1e-5,
        err_msg="staged polarization must equal -dE/dE_field/volume",
    )


def _staged_reuse_bound_node_floats(
    active_types, channels, r0_basis, phi_components, hidden_components
):
    """Adjoint slab floats per node rebound under ``reuse-adjoints-v1``.

    Mirrors the native reuse arithmetic for the two-layer and MACEField
    binding tables: phi0/a0/m0 plus the a1/m1 pair and phi1.  The report
    names ``reuse-adjoints-v1`` exactly when the estimator subtracts this
    bound, so tests key the subtraction on the reported policy.
    """
    phi0 = 16 * active_types * r0_basis
    a0 = 16 * channels
    m0 = hidden_components * channels
    phi1 = phi_components * channels
    return phi0 + 2 * a0 + 2 * m0 + phi1


def _staged_workspace_bytes(
    nodes,
    edges,
    active_types,
    channels,
    r0_basis,
    phi_components,
    hidden_components,
    *,
    field_coupling,
    field_paths=0,
    field_components=0,
    reuse_bound_node_floats=0,
    cursor_staging_edges=0,
):
    """Independent byte contract for the staged buffers.

    Mirrors the four-slab term the native planner adds only for a field model:
    S0, S1, S1_adj and the field reverse's S0_adj, plus the two per-path channel
    GEMM temps the GEMM-structured field legs reserve (one forward Z_p and one
    reverse adjoint temp, each `nodes * (2*L_max+1) * channels` per compiled
    path) and the per-path field-adjoint partial slots (`3` doubles per path).
    The reserved figure additionally counts the cursor's per-edge geometry
    staging (3 doubles of direction plus 1 double of radius per candidate
    edge) when `cursor_staging_edges` is passed; the logical figure never
    does.
    Deriving it here (rather than importing the native helper) is what lets a
    field-free run prove the terms are absent from its recorded workspace.
    """
    phi0 = nodes * 16 * active_types * r0_basis
    a0 = nodes * 16 * channels
    m0 = nodes * hidden_components * channels
    phi1 = nodes * phi_components * channels
    scalar = nodes * channels
    floats = 2 * phi0 + 4 * a0 + 4 * m0 + 2 * phi1 + 3 * scalar
    if field_coupling:
        floats += 4 * m0
        floats += 2 * field_paths * field_components * nodes * channels
    # Under reuse-adjoints the planner does not reserve separate storage
    # for the bound adjoint slabs, so this contract subtracts them too.
    floats -= nodes * reuse_bound_node_floats
    stream = (
        (nodes + 1) * 4
        + 2 * nodes * (active_types + 1) * 4
        + edges * 4 * 4
        + edges * (4 * 4 + 4 + 4)
        # R1 spline coordinate plus interval per candidate edge; the R0
        # pair rides the term above.
        + edges * (4 + 4)
        + edges * 3 * 4
        + edges * 4
    )
    maps = 2 * nodes * 4
    partials = 3 * field_paths * 8 if field_coupling else 0
    # 86f06aa9 ("fix: count the compact stream the staged tiled walk holds")
    # counted the cursor's per-edge geometry staging in the staged workspace
    # estimate, so the reserved figure carries it (32 B per candidate edge);
    # the logical figure keeps the staging-free contract.
    staging = cursor_staging_edges * 4 * 8
    return floats * 4 + 4 * nodes * 4 + stream + maps + partials + staging


def test_field_free_staged_model_allocates_no_field_buffers(tmp_path):
    """A field-free staged run reports the pre-field workspace byte contract.

    The four H1 field slabs are allocated only for a field model; a field-free
    model must therefore report exactly the field-free planner bytes. The
    field-inclusive formula is computed too, so the assertion would fail if
    the conditional allocation (or its byte term) leaked into this run.
    """
    from collections import Counter

    from foundation_stage_test_utils import enable_foundation_pipeline
    from symmetrix import Symmetrix
    from foundation_stage_test_utils import (
        _pipeline_capture_model,
        _water_atoms,
    )

    model_data = _pipeline_capture_model()
    assert model_data["has_field_coupling"] is False
    path = tmp_path / "field-free.json"
    path.write_text(json.dumps(model_data, separators=(",", ":")))
    atoms = _water_atoms()
    calculator = Symmetrix(
        str(path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    try:
        enable_foundation_pipeline(calculator, path)
        calculator.calculate(atoms, properties=["energy"])
        report = dict(calculator.evaluator.foundation_pipeline_report)
    finally:
        calculator.evaluator = None
        del calculator

    assert report["layout"] == "angular-slabs-v1"
    nodes = int(report["logical_nodes"])
    capacity = int(report["capacity_nodes"])
    active_types = int(report["active_types"])
    edges = int(report["workspace_edges"])
    r0_basis = int(report["r0_basis_width"])
    channels = int(model_data["num_channels"])
    hidden_components = (int(model_data["L_max"]) + 1) ** 2
    path_counts = Counter(
        path_row["output_l"]
        for path_row in model_data["execution_contracts"]["R1"]["paths"]
    )
    phi_components = sum(
        (2 * output_l + 1) * count for output_l, count in path_counts.items()
    )
    assert phi_components == 40

    reuse = report["state_policy"] == "reuse-adjoints-v1"
    reuse_bound = (
        _staged_reuse_bound_node_floats(
            active_types, channels, r0_basis, phi_components, hidden_components
        )
        if reuse
        else 0
    )
    logical = _staged_workspace_bytes(
        nodes,
        edges,
        active_types,
        channels,
        r0_basis,
        phi_components,
        hidden_components,
        field_coupling=False,
        reuse_bound_node_floats=reuse_bound,
    )
    # The canonical MACEField fixture is L_max=1 with the two adjacent-rank
    # paths 0->1 and 1->0, so every path's slab is three components wide.
    field_inclusive = _staged_workspace_bytes(
        nodes,
        edges,
        active_types,
        channels,
        r0_basis,
        phi_components,
        hidden_components,
        field_coupling=True,
        field_paths=2,
        field_components=3,
    )
    reserved = _staged_workspace_bytes(
        capacity,
        edges,
        active_types,
        channels,
        r0_basis,
        phi_components,
        hidden_components,
        field_coupling=False,
        reuse_bound_node_floats=reuse_bound,
        cursor_staging_edges=edges,
    )
    # Ruling (this cell): 86f06aa9 ("fix: count the compact stream the
    # staged tiled walk holds") counted the cursor's per-edge geometry
    # staging (4 doubles per candidate edge) in the staged workspace
    # estimate, so this reserved pin moved from 152,608 to 152,800 (6
    # candidate edges at this fixture); the ladder's documents commit states
    # the contract and the second forward merge's workspace re-record
    # accepted the same term, so the formula carries it for the reserved
    # figure only: logical stays staging-free and its assert does not move.
    # The field-inclusive total must be bigger, otherwise this run could not
    # distinguish the two contracts and the equality would prove nothing.
    assert field_inclusive > logical
    assert int(report["logical_workspace_bytes"]) == logical
    assert int(report["logical_workspace_bytes"]) != field_inclusive
    assert int(report["workspace_bytes"]) == reserved
    if reuse:
        assert int(report["reused_state_bytes"]) == nodes * reuse_bound * 4
    else:
        assert int(report["reused_state_bytes"]) == 0


def _displaced_fixture():
    """The dielectric fixture and the same graph displaced by 0.02 A."""
    atoms = _dielectric_fixture()
    moved = atoms.copy()
    positions = moved.positions.copy()
    positions[0] += np.array([0.02, -0.01, 0.01])
    positions[1] += np.array([-0.01, 0.02, -0.01])
    moved.set_positions(positions)
    return atoms, moved


def _prepared_edge_geometry(calculator, atoms):
    """The caller double geometry of `atoms` in the prepared graph's order.

    The explicit entry consumes cartesian edge vectors and distances aligned
    with the prepared edge order, which is the neighbor cache the graph was
    prepared from; the caller geometry is recomputed from the atoms.
    """
    cache = calculator._neighbor_cache
    positions = np.asarray(atoms.positions, dtype=float)
    vectors = np.ascontiguousarray(
        positions[cache.sources]
        - positions[cache.receivers]
        + cache.shifts @ cache.cell,
        dtype=float,
    )
    return np.ascontiguousarray(np.linalg.norm(vectors, axis=1)), vectors.reshape(-1)


def _prepared_entry_outputs(calculator, entry, atoms, field):
    """Evaluate one prepared field entry and reduce it like the calculator.

    Mirrors `_collect_mace_results`/`_calculate_macefield_responses`: the same
    node-energy, atom-force, stress and polarization reductions, so the result
    is comparable with `_whole_model_field_outputs`.
    """
    from ase.stress import full_3x3_to_voigt_6_stress

    evaluator = calculator.evaluator
    token = int(evaluator.factorized_graph_generation)
    if entry == "positions":
        evaluator._compute_prepared_factorized_positions_field(
            token,
            np.ascontiguousarray(atoms.positions, dtype=float).reshape(-1),
            field,
        )
    elif entry == "explicit":
        distances, vectors = _prepared_edge_geometry(calculator, atoms)
        evaluator._compute_prepared_factorized_field(token, vectors, distances, field)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown prepared field entry {entry!r}")
    assert int(evaluator.factorized_graph_generation) == token
    num_nodes = len(atoms)
    cache = calculator._neighbor_cache
    node_energy_array = getattr(evaluator, "_node_energies", None)
    node_energies = np.asarray(
        node_energy_array(num_nodes)
        if callable(node_energy_array)
        else evaluator.node_energies,
        dtype=np.float64,
    )
    atom_forces = np.asarray(
        evaluator._reduce_atom_forces(
            num_nodes,
            np.ascontiguousarray(cache.receivers),
            np.ascontiguousarray(cache.sources),
            token,
        ),
        dtype=float,
    ).reshape((num_nodes, 3))
    volume = atoms.get_volume()
    stress = np.asarray(
        evaluator._reduce_stress(volume, np.empty(0, dtype=np.float64), token),
        dtype=np.float64,
    ).reshape((3, 3))
    return {
        "energy": np.array([float(np.sum(node_energies, dtype=np.float64))]),
        "forces": atom_forces,
        "stress": full_3x3_to_voigt_6_stress(stress),
        "polarization": -np.array(
            evaluator.electric_field_adj, dtype=np.float64, copy=True
        )
        / volume,
    }


def test_explicit_field_entry_uses_its_own_geometry_on_a_prepared_graph(
    staged_bundle,
):
    """An explicit field entry never evaluates the retained positions geometry.

    One prepared graph, one evaluator, two geometries: the positions entry
    retains the geometry it is given, and the explicit entry carries its own
    caller arrays. Entering the explicit entry after the positions entry must
    therefore return the explicit geometry's four outputs, not the retained
    one's; the whole-model field path on the same geometry is the oracle. The
    reverse order pins that a positions entry entered after an explicit one
    still evaluates its own geometry.
    """
    model_path = staged_bundle["model_path"]
    atoms_a, atoms_b = _displaced_fixture()
    field = np.array([0.01, -0.02, 0.03])
    whole_a = _whole_model_field_outputs(model_path, atoms_a, field)
    whole_b = _whole_model_field_outputs(model_path, atoms_b, field)
    # The two geometries must be distinguishable well beyond the parity
    # tolerance, otherwise the assertions below could pass on the stale one.
    force_spread = float(
        np.max(np.abs(np.asarray(whole_b["forces"]) - np.asarray(whole_a["forces"])))
    )
    assert force_spread > 1e-3

    with _open_staged_field(model_path, staged_bundle["records"]) as calculator:
        calculator.calculate(_with_field(atoms_a, field), properties=list(PROPERTIES))
        evaluator = calculator.evaluator
        assert evaluator.foundation_pipeline_ready is True
        token = int(evaluator.factorized_graph_generation)

        # Order 1: positions entry for the retained geometry, then the
        # explicit entry for the displaced one.
        _prepared_entry_outputs(calculator, "positions", atoms_a, field)
        explicit_b = _prepared_entry_outputs(calculator, "explicit", atoms_b, field)
        assert int(evaluator.factorized_graph_generation) == token
        _assert_outputs_match(explicit_b, whole_b, "explicit-after-positions")

        # Order 2 (reverse): explicit entry first, then a positions entry for
        # the displaced geometry, which must still evaluate its own geometry.
        _prepared_entry_outputs(calculator, "explicit", atoms_a, field)
        positions_b = _prepared_entry_outputs(calculator, "positions", atoms_b, field)
        assert int(evaluator.factorized_graph_generation) == token
        _assert_outputs_match(positions_b, whole_b, "positions-after-explicit")


# --- Staged MACEField alchemical message mixing ------------------------------


def _synthetic_alchemical_macefield_model(atomic_numbers=(13, 7)):
    """Self-contained v4 ``pre_linear_up`` MACEField model with strong signal."""
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(atomic_numbers=atomic_numbers)
    channels = model["num_channels"]
    l_max_h = model["L_max"]
    hidden_size = ((l_max_h + 1) ** 2) * channels
    hidden_irreps = f"{channels}x0e+{channels}x1o"
    rng = np.random.default_rng(1234)
    # Scale radial/field/readout weights (including nonlinear readout_2 and
    # H2 skip) so polarization, BECs, polarizability (second field derivative),
    # forces, and stress are all strongly nonzero above FP32 noise.
    for network in model["compact_radial"]["networks"].values():
        for layer in network.get("layers", []):
            if "weights" in layer:
                layer["weights"] = [float(v) * 4.0 for v in layer["weights"]]
    linear_up = []
    for _ in range(l_max_h + 1):
        mat = 0.8 * np.eye(channels, dtype=float) + rng.normal(
            0.0, 0.08, (channels, channels)
        )
        linear_up.extend(mat.reshape(-1).tolist())
    fw = rng.normal(0.0, 1.5, 2 * channels * channels).tolist()
    lw = rng.normal(0.0, 1.5, 2 * channels * channels).tolist()
    model["model_type"] = "MACEField"
    model["symmetrix_format_version"] = 4
    model["h1_affine_mode"] = "pre_linear_up"
    model["h1_affine_version"] = 1
    model["atomic_energies"] = [-1.75, -0.42]
    model["readout_1_weights_for_H1_pre_linear_up"] = [
        float(v) for v in rng.normal(0.0, 1.0, len(model.pop("readout_1_weights")))
    ]
    h2_skip = model.pop("H2_weights_for_H1")
    model["H2_weights_for_H1_pre_linear_up"] = [
        [float(v) for v in rng.normal(0.0, 0.25, len(row))] for row in h2_skip
    ]
    model["readout_2_weights_1"] = [
        float(v) for v in rng.normal(0.0, 1.0, len(model["readout_2_weights_1"]))
    ]
    model["readout_2_weights_2"] = [
        float(v) for v in rng.normal(0.0, 1.0, len(model["readout_2_weights_2"]))
    ]
    model["has_field_coupling"] = True
    model["H1_product_weights"] = model["H1_weights"]
    model["H1_linear_up_weights"] = linear_up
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


@pytest.fixture(scope="module")
def synthetic_macefield_alchemical_path(tmp_path_factory):
    path = (
        tmp_path_factory.mktemp("macefield-alchemical-synthetic")
        / "macefield_alchemical.json"
    )
    path.write_text(
        json.dumps(_synthetic_alchemical_macefield_model(), separators=(",", ":"))
    )
    return path


def _alchemical_field_atoms():
    from ase import Atoms

    # Asymmetric periodic cell with Al (13) and N (7) so polarization, BECs,
    # polarizability, forces, and stress are all strongly nonzero.
    return Atoms(
        numbers=[13, 7, 13, 7],
        positions=[
            [0.10, 0.05, 0.00],
            [1.65, 0.30, 0.25],
            [0.45, 2.05, 1.55],
            [2.10, 1.85, 1.90],
        ],
        cell=[[4.8, 0.2, 0.0], [0.1, 4.9, 0.15], [0.0, 0.1, 5.1]],
        pbc=True,
    )


def test_staged_macefield_alchemical_endpoints_match_non_alchemical(
    synthetic_macefield_alchemical_path,
):
    """Pure-species endpoints match non-alchemical staged MACEField on all keys."""
    from symmetrix import Symmetrix
    from symmetrix.mace_alchemical import ElementMixture

    all_props = (
        "energy",
        "energies",
        "node_energy",
        "forces",
        "stress",
        "polarization",
        "becs",
        "polarizability",
    )
    field = np.array([0.02, -0.03, 0.04], dtype=np.float64)
    base_atoms = _alchemical_field_atoms()
    mixture = ElementMixture("Al", {"Al": 1.0, "N": 0.0})
    mixed_calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        alchemical=mixture,
    )
    pure_calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
    )
    try:
        for fractions, endpoint_z in (
            ({"Al": 1.0, "N": 0.0}, 13),
            ({"Al": 0.0, "N": 1.0}, 7),
        ):
            mixture.set_fractions(fractions)
            mixed_atoms = _with_field(base_atoms, field)
            mixed_calc.calculate(mixed_atoms, properties=list(all_props))
            mixed = {k: np.array(mixed_calc.results[k], copy=True) for k in all_props}

            pure_atoms = _with_field(base_atoms, field)
            pure_atoms.numbers[pure_atoms.numbers == 13] = endpoint_z
            pure_calc.calculate(pure_atoms, properties=list(all_props))
            pure = {k: np.array(pure_calc.results[k], copy=True) for k in all_props}

            assert mixed["becs"].shape == (len(base_atoms), 9)
            assert mixed["polarizability"].shape == (9,)
            assert mixed["node_energy"].shape == (len(base_atoms),)
            assert mixed["polarization"].shape == (3,)
            assert float(np.max(np.abs(pure["polarization"]))) > 1e-4
            assert float(np.max(np.abs(pure["becs"]))) > 1e-3
            assert float(np.max(np.abs(pure["polarizability"]))) > 1e-2

            for key in ("energy", "energies", "node_energy"):
                np.testing.assert_allclose(
                    mixed[key],
                    pure[key],
                    rtol=1e-5,
                    atol=2e-5,
                    err_msg=f"{fractions} {key}",
                )
            for key in ("forces", "stress", "polarization"):
                np.testing.assert_allclose(
                    mixed[key],
                    pure[key],
                    rtol=1e-4,
                    atol=2e-5,
                    err_msg=f"{fractions} {key}",
                )
            np.testing.assert_allclose(
                mixed["becs"],
                pure["becs"],
                rtol=2e-3,
                atol=2e-3,
                err_msg=f"{fractions} becs",
            )
            np.testing.assert_allclose(
                mixed["polarizability"],
                pure["polarizability"],
                rtol=2e-3,
                atol=5e-3,
                err_msg=f"{fractions} polarizability",
            )
    finally:
        mixed_calc.evaluator = None
        pure_calc.evaluator = None


def test_staged_macefield_alchemical_interior_derivatives_and_updates(
    synthetic_macefield_alchemical_path,
):
    """Interior mixture matches finite-field dE/dE, dF/dE, dP/dE and dE/dr, dE/dstrain."""
    from symmetrix import Symmetrix
    from symmetrix.mace_alchemical import ElementMixture

    all_props = (
        "energy",
        "energies",
        "node_energy",
        "forces",
        "stress",
        "polarization",
        "becs",
        "polarizability",
    )
    field = np.array([0.025, -0.015, 0.035], dtype=np.float64)
    atoms = _with_field(_alchemical_field_atoms(), field)
    mixture = ElementMixture("Al", {"Al": 0.35, "N": 0.65})
    calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        alchemical=mixture,
    )
    try:
        # 1. Evaluate all properties together and confirm unperturbed values
        #    are preserved even after the 6 perturbed response calls.
        calc.calculate(
            atoms,
            properties=[
                "energy",
                "energies",
                "node_energy",
                "forces",
                "stress",
                "polarization",
            ],
        )
        unperturbed = {
            k: np.array(calc.results[k], copy=True)
            for k in (
                "energy",
                "energies",
                "node_energy",
                "forces",
                "stress",
                "polarization",
            )
        }
        calc.calculate(atoms, properties=list(all_props))
        combined = {k: np.array(calc.results[k], copy=True) for k in all_props}
        for key in unperturbed:
            np.testing.assert_allclose(
                combined[key], unperturbed[key], rtol=1e-5, atol=1e-5, err_msg=key
            )
        assert combined["becs"].shape == (len(atoms), 9)
        assert combined["polarizability"].shape == (9,)
        assert calc.evaluator.alchemical_weights_active

        # 2. Finite-field derivatives: polarization = -dE/dE_ext / V,
        #    becs = dF/dE_ext, polarizability = dP/dE_ext / eps0.
        volume = atoms.get_volume()
        h_field = 1.0e-2
        fd_pol = np.zeros(3, dtype=np.float64)
        fd_becs = np.zeros((len(atoms), 3, 3), dtype=np.float64)
        fd_alpha = np.zeros((3, 3), dtype=np.float64)
        for axis in range(3):
            probe_plus = field.copy()
            probe_minus = field.copy()
            probe_plus[axis] += h_field
            probe_minus[axis] -= h_field
            calc.calculate(
                _with_field(atoms, probe_plus),
                properties=["energy", "forces", "polarization"],
            )
            e_plus = float(calc.results["energy"])
            f_plus = np.array(calc.results["forces"], copy=True)
            p_plus = np.array(calc.results["polarization"], copy=True)

            calc.calculate(
                _with_field(atoms, probe_minus),
                properties=["energy", "forces", "polarization"],
            )
            e_minus = float(calc.results["energy"])
            f_minus = np.array(calc.results["forces"], copy=True)
            p_minus = np.array(calc.results["polarization"], copy=True)

            fd_pol[axis] = -(e_plus - e_minus) / (2.0 * h_field * volume)
            fd_becs[:, axis, :] = (f_plus - f_minus) / (2.0 * h_field)
            fd_alpha[:, axis] = (p_plus - p_minus) / (
                2.0 * h_field * calc._macefield_eps0
            )

        assert float(np.max(np.abs(combined["polarization"]))) > 1e-4
        assert float(np.max(np.abs(combined["becs"]))) > 1e-3
        assert float(np.max(np.abs(combined["polarizability"]))) > 1e-2
        np.testing.assert_allclose(
            combined["polarization"], fd_pol, rtol=2e-3, atol=2e-5
        )
        np.testing.assert_allclose(
            combined["becs"].reshape(len(atoms), 3, 3), fd_becs, rtol=5e-3, atol=5e-3
        )
        np.testing.assert_allclose(
            combined["polarizability"].reshape(3, 3), fd_alpha, rtol=5e-3, atol=1e-2
        )

        # 3. Coordinate and strain finite differences under nonzero electric field.
        h_pos = 1.0e-3
        fd_forces = np.zeros((len(atoms), 3), dtype=np.float64)
        for atom_idx in range(len(atoms)):
            for comp in range(3):
                plus = atoms.copy()
                minus = atoms.copy()
                plus.positions[atom_idx, comp] += h_pos
                minus.positions[atom_idx, comp] -= h_pos
                calc.calculate(plus, properties=["energy"])
                ep = float(calc.results["energy"])
                calc.calculate(minus, properties=["energy"])
                em = float(calc.results["energy"])
                fd_forces[atom_idx, comp] = -(ep - em) / (2.0 * h_pos)
        force_scale = float(np.max(np.abs(combined["forces"])))
        assert force_scale > 0.05
        np.testing.assert_allclose(
            combined["forces"], fd_forces, rtol=3e-3, atol=max(5e-4, 2e-3 * force_scale)
        )

        h_strain = 1.0e-3
        base_cell = atoms.cell.array.copy()
        fd_diag_stress = np.zeros(3, dtype=np.float64)
        for axis in range(3):
            plus_cell = base_cell.copy()
            minus_cell = base_cell.copy()
            plus_cell[:, axis] *= 1.0 + h_strain
            minus_cell[:, axis] *= 1.0 - h_strain
            plus = atoms.copy()
            minus = atoms.copy()
            plus.set_cell(plus_cell, scale_atoms=True)
            minus.set_cell(minus_cell, scale_atoms=True)
            calc.calculate(plus, properties=["energy"])
            ep = float(calc.results["energy"])
            calc.calculate(minus, properties=["energy"])
            em = float(calc.results["energy"])
            fd_diag_stress[axis] = (ep - em) / (2.0 * h_strain * volume)
        stress_scale = float(np.max(np.abs(combined["stress"])))
        np.testing.assert_allclose(
            combined["stress"][:3],
            fd_diag_stress,
            rtol=5e-3,
            atol=max(5e-4, 3e-3 * stress_scale),
        )

        # 4. Isolated mixed atoms: node_energy == 0 and energies == weighted E0s.
        isolated = _with_field(atoms, field)
        isolated.set_cell([30.0, 30.0, 30.0])
        isolated.positions[:] = [
            [0.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
            [0.0, 15.0, 0.0],
            [15.0, 15.0, 0.0],
        ]
        calc.calculate(isolated, properties=["energy", "energies", "node_energy"])
        # atomic_energies = [-1.75 (Al=13), -0.42 (N=7)]
        expected_e0 = np.array(
            [0.35 * -1.75 + 0.65 * -0.42, -0.42, 0.35 * -1.75 + 0.65 * -0.42, -0.42]
        )
        np.testing.assert_allclose(calc.results["energies"], expected_e0, atol=1e-5)
        np.testing.assert_allclose(calc.results["node_energy"], 0.0, atol=1e-5)

        # 5. set_fractions(...) live update invalidates cache and matches fresh calculator.
        atoms.calc = calc
        e_before = float(atoms.get_potential_energy())
        mixture.set_fractions({"Al": 0.72, "N": 0.28})
        calc.calculate(atoms, properties=list(all_props))
        updated = {k: np.array(calc.results[k], copy=True) for k in all_props}
        assert abs(float(updated["energy"]) - e_before) > 1e-2

        fresh = Symmetrix(
            str(synthetic_macefield_alchemical_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            neighbor_skin=0.0,
            execution_pipeline="staged",
            alchemical=ElementMixture("Al", {"Al": 0.72, "N": 0.28}),
        )
        try:
            fresh.calculate(atoms, properties=list(all_props))
            for key in all_props:
                np.testing.assert_allclose(
                    updated[key], fresh.results[key], rtol=1e-4, atol=1e-4, err_msg=key
                )
        finally:
            fresh.evaluator = None
    finally:
        calc.evaluator = None


def test_staged_macefield_alchemical_lockstep_and_refusals(
    synthetic_macefield_alchemical_path,
):
    """Lockstep control passes all macefield checkpoints; unsupported combos refuse."""
    from symmetrix import FieldAwareCalculator, FieldContributionCalculator, Symmetrix
    from symmetrix.mace_alchemical import ElementMixture
    from symmetrix.pipeline import Pipeline
    from symmetrix.pipeline_artifacts import AlchemicalGraph
    from symmetrix.pipeline_compare import LockstepComparison
    from symmetrix.policy import PolicyAdmissionError

    field = np.array([0.02, -0.03, 0.04], dtype=np.float64)
    atoms = _with_field(_alchemical_field_atoms(), field)
    mixture = ElementMixture("Al", {"Al": 0.4, "N": 0.6})
    target = _expected_staged_target()

    # Build expanded AlchemicalGraph via calculator helper and verify LockstepComparison.
    helper_calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        alchemical=mixture,
    )
    try:
        mace_inputs = helper_calc._mace_inputs(atoms)
        alch_graph = AlchemicalGraph(
            inputs=mace_inputs,
            topology=helper_calc._alchemical_topology,
            slot_weights=tuple(mixture.weights),
            version=mixture.version,
        )
    finally:
        helper_calc.evaluator = None

    import conftest

    with (
        conftest.pin_deterministic_host_r1_reverse(),
        Pipeline(
            synthetic_macefield_alchemical_path,
            target=target,
            precision="float32",
            neighbor_skin=0.0,
        ).prepare(atoms, electric_field=field, alchemical=alch_graph) as ref_session,
        Pipeline(
            synthetic_macefield_alchemical_path,
            target=target,
            precision="float32",
            neighbor_skin=0.0,
        ).prepare(atoms, electric_field=field, alchemical=alch_graph) as dev_session,
        LockstepComparison(ref_session, dev_session) as run,
    ):
        report = run.run().to_dict()
        assert report["ok"] is True, report.get("first_failure")
        assert report["first_failure"] is None
        assert "field_reverse" in ref_session.checkpoints
        assert "readout_scalar_adjoint_injection" in ref_session.checkpoints

    # Named refusals:
    # 1. Whole-module MACEField + alchemical
    with pytest.raises(ValueError, match="does not support field coupling"):
        Symmetrix(
            str(synthetic_macefield_alchemical_path),
            dtype="float32",
            execution_pipeline="whole-module",
            alchemical=mixture,
        )
    # 2. Staged MACEField + alchemical + FP64
    with pytest.raises(
        (ValueError, PolicyAdmissionError), match="float32|FP32|float64"
    ):
        Symmetrix(
            str(synthetic_macefield_alchemical_path),
            dtype="float64",
            execution_pipeline="staged",
            alchemical=mixture,
        )
    # 3. Staged MACEField + alchemical + use_tiled_execution=True
    with pytest.raises(
        PolicyAdmissionError, match="one- and two-layer field-free standard MACE only"
    ):
        Symmetrix(
            str(synthetic_macefield_alchemical_path),
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            execution_pipeline="staged",
            use_tiled_execution=True,
            alchemical=mixture,
        )
    # 4. FieldContributionCalculator and FieldAwareCalculator refuse alchemical
    alch_field_calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
        alchemical=mixture,
    )
    plain_field_calc = Symmetrix(
        str(synthetic_macefield_alchemical_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        execution_pipeline="staged",
    )
    try:
        with pytest.raises(
            ValueError,
            match="FieldContributionCalculator does not support alchemical execution",
        ):
            FieldContributionCalculator(alch_field_calc)
        with pytest.raises(
            ValueError,
            match="FieldAwareCalculator does not support alchemical execution",
        ):
            FieldAwareCalculator(alch_field_calc, plain_field_calc)
        with pytest.raises(
            ValueError,
            match="FieldAwareCalculator does not support alchemical execution",
        ):
            FieldAwareCalculator(plain_field_calc, alch_field_calc)
    finally:
        alch_field_calc.evaluator = None
        plain_field_calc.evaluator = None
