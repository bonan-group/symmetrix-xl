"""FP64 staged parity: the Python route serves the double host and CUDA targets.

``Symmetrix(model, dtype="float64", execution_pipeline="staged")`` runs on
host and any CUDA ``sm_<arch>`` device the build serves, and its energy,
forces and stress match
whole-module ``dtype="float64"`` (``MACEKokkos<double>``) within the
recorded FP64 tolerance, on the default shape and the default-profile
width grid.  The stage-set policy carries the scalar kind and size of the
evaluator's precision, so an FP64 request renders and loads the double
stage set for the loaded backend's target; the prepare engine and the
calculator's staged selection admit the FP64 host and every CUDA
``sm_<arch>`` target the loaded device defines.
Availability, not performance: no timing claim is made for this route.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from symmetrix.foundation_pipeline_stages import STAGE_ORDER

#: The two-layer default shape: the nine-stage foundation bundle.
DEFAULT_SHAPE_STAGES = STAGE_ORDER


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("staged-fp64-two-layer")
    path = directory / "model.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


def _double_evaluator(model_path):
    """The double evaluator the family declares, with the staged policy set."""

    from symmetrix import prepare

    evaluator = prepare._foundation_evaluator(Path(model_path), "MACE", "float64")
    assert type(evaluator).__name__ == "MACEKokkos"
    for setter_name in ("_set_direct_foundation", "_set_direct_foundation_pipeline"):
        setter = getattr(evaluator, setter_name, None)
        if not callable(setter):
            raise RuntimeError(
                "foundation pipeline preparation requires a native evaluator "
                "with direct foundation pipeline support"
            )
        setter(True)
    return evaluator


def _skip_unless_host_backend(refusal):
    """Skip a host-target FP64 execution on a backend that is not cpu.

    The FP64 staged seam serves the host target and the loaded CUDA device's
    own ``sm_<arch>``, so a test that requests the host target explicitly
    skips on a loaded device backend: the host execution is refused there
    with ``refusal``; nothing skips on the cpu backend.
    """

    from test_execution_pipeline_switch import _backend_key

    if _backend_key() != "host":
        pytest.skip(
            "this test requests the host target explicitly and the loaded "
            "backend is not cpu; the host execution is refused with "
            f"{refusal}"
        )


def _skip_unless_fp64_staged_is_served():
    """Skip an FP64 staged run only on a backend without the FP64 seam.

    The FP64 staged seam serves the host and the loaded CUDA device's own
    ``sm_<arch>`` target; the HIP
    route refuses an FP64 staged request before any compile, so a run that
    follows the loaded backend skips there. The host and CUDA backends
    never skip: an FP64 staged request that cannot load fails instead.
    """

    from test_execution_pipeline_switch import _backend_key

    if _backend_key() == "hip":
        pytest.skip(
            "the FP64 staged seam serves the host and the loaded CUDA device's own "
            "target; the "
            "HIP route refuses an FP64 staged request before any compile"
        )


def _loaded_backend_staged_target():
    """The stage target an FP64 staged run on the loaded backend must load."""

    from mh1_stage_set_utils import device_stage_target
    from test_execution_pipeline_switch import _backend_key

    return "host" if _backend_key() == "host" else device_stage_target()


def _skip_unless_cuda_backend(reason):
    """Skip an arm whose pipeline target requires the CUDA backend."""

    from test_execution_pipeline_switch import _backend_key

    if _backend_key() != "cuda":
        pytest.skip(reason)


def test_fp64_stage_set_is_admitted_and_carries_the_scalar(two_layer_path):
    """The prepare engine admits the FP64 host target with the (2, 8) scalar.

    An explicit FP64 stage request on host prepares the double stage bundle
    through the production installer the calculator uses: the stage-set
    policy carries the evaluator's precision, so the resolved set carries
    scalar kind 2 and size 8.
    """

    _skip_unless_host_backend(
        "'Foundation stage request target does not match the CUDA device.'"
    )

    from symmetrix import prepare
    from symmetrix.staged_bundle import load_foundation_stage_bundle

    report = prepare.prepare_model(
        two_layer_path, backend="host", precision="float64", stages=True
    )
    assert report.execution_path == "bundle"
    assert report.pipeline == "mh0"
    assert report.model_type == "MACE"
    assert list(report.stages) == list(DEFAULT_SHAPE_STAGES)

    model_data = json.loads(Path(two_layer_path).read_text())
    evaluator = _double_evaluator(two_layer_path)
    bundle = load_foundation_stage_bundle(evaluator, model_data, target="host")
    assert bundle["precision"] == "float64"
    assert bundle["scalar"] == (2, 8)
    assert set(bundle["stages"]) == set(DEFAULT_SHAPE_STAGES)


def test_the_fp64_admission_rule_has_one_message_on_both_surfaces(tmp_path):
    """Both admission surfaces refuse an unserved family with one text.

    The one admission rule -- the FP64 foundation stage bundle serves the
    standard ``MACE`` family on the host and on CUDA ``sm_<arch>`` devices --
    lives in one
    predicate the route validator and the bundle prepare engine both call,
    so the calculator route's target validation and the prepare engine
    refuse an unserved family with the same message. Both arms name the
    host target the rule serves, so the one text is the same on every
    backend.
    """

    from symmetrix import prepare
    from symmetrix.pipeline_artifacts import RouteInfo, validate_target_precision
    from test_staged_les_d3 import _mace_les_model

    path = _write_model(tmp_path, "fp64-les-admission", _mace_les_model())
    # The staged MACELES contract is the calculator route: the calculator
    # builds this RouteInfo itself and validates it with the pipeline target.
    route = RouteInfo(
        family_key="MACE",
        model_type="MACELES",
        route="two_layer",
        stage_order=(),
        field_enabled=False,
    )
    with pytest.raises(ValueError) as route_validator:
        validate_target_precision(route, "host", "float64")
    with pytest.raises(ValueError) as engine:
        prepare.prepare_model(path, backend="host", stages=True, precision="float64")
    assert str(route_validator.value) == str(engine.value)
    assert "MH0 foundation stage bundle requires precision='float32'" in str(
        route_validator.value
    )


# ---------------------------------------------------------------------------
# Task 2: the calculator route, the cursor session, and the parity grid.
# ---------------------------------------------------------------------------

#: The recorded FP64 parity tolerance: staged double versus whole-module
#: double (``MACEKokkos<double>``) on host and the loaded CUDA device, with the
#: measured maxima in the seat report. The tolerance is fixed from the
#: measurement; it is never widened per test.
FP64_TOLERANCE = {"rtol": 1.0e-9, "atol": 1.0e-10}
#: The same tolerance in ``pytest.approx``'s spelling.
FP64_APPROX = {"rel": 1.0e-9, "abs": 1.0e-10}


def _molecule():
    from test_execution_pipeline_switch import _molecule as molecule

    return molecule()


def _write_model(directory, name, model):
    from test_execution_pipeline_switch import _write_model as write_model

    return write_model(directory, name, model)


def _grid_models(r0_hidden, readout_hidden):
    from test_foundation_pipeline_width_matrix import _grid_models as grid_models

    return grid_models(r0_hidden, readout_hidden)


def _default_profile_grid():
    """The default-profile width points, shared with the FP32 width matrix."""

    from test_foundation_pipeline_width_matrix import DEFAULT_WIDTH_POINTS

    return DEFAULT_WIDTH_POINTS


def _assert_fp64_results_match(whole, staged, label):
    """Assert staged FP64 matches whole-module FP64 within the tolerance."""

    for name in ("energies", "forces", "stress"):
        np.testing.assert_allclose(
            np.asarray(staged.results[name], dtype=float),
            np.asarray(whole.results[name], dtype=float),
            err_msg=f"{label}: {name}",
            **FP64_TOLERANCE,
        )
    assert staged.results["energy"] == pytest.approx(
        whole.results["energy"], **FP64_APPROX
    )


def test_fp64_calculator_loads_the_fp64_stage_set(two_layer_path):
    """The calculator's staged selection serves dtype="float64" per backend.

    The loaded stage set is the double one for the loaded backend's target,
    pinned four ways: the evaluator is the double class the family declares,
    the route's prepared bundle carries the (2, 8) scalar pair of the
    evaluator's precision, the calculator's staged target and the native
    manifest name that target for every loaded stage, and the native report
    says the bundle is ready and launched its stages. A silently narrower
    (FP32) stage set cannot load into a double evaluator, and a host
    fallback cannot satisfy the target pins.
    """

    _skip_unless_fp64_staged_is_served()
    expected_target = _loaded_backend_staged_target()

    from symmetrix import Symmetrix

    calculator = Symmetrix(
        str(two_layer_path), dtype="float64", execution_pipeline="staged"
    )
    try:
        assert calculator.staged_mechanism == "foundation-cursor"
        assert calculator._mh0_staged_pipeline is not None
        assert type(calculator.evaluator).__name__ == "MACEKokkos"
        prepared = calculator._mh0_pipeline_prepared
        assert prepared is not None
        assert prepared.precision == "float64"
        assert prepared.scalar == (2, 8)
        assert set(prepared.records) == set(DEFAULT_SHAPE_STAGES)
        calculator.calculate(_molecule(), properties=["energy", "forces"])
        assert calculator.staged_target == expected_target
        report = dict(calculator.evaluator.foundation_pipeline_report)
        assert int(calculator.evaluator.factorized_fallback_evaluation_count) == 0
        assert report["ready"] == "true"
        assert int(report["stage_launch_count"]) == len(DEFAULT_SHAPE_STAGES)
        manifest = json.loads(report["bundle_manifest"])
        assert manifest["target"] == expected_target
        assert set(manifest["stages"]) == set(DEFAULT_SHAPE_STAGES)
        assert {stage["target"] for stage in manifest["stages"].values()} == {
            expected_target
        }
    finally:
        calculator.evaluator = None


# The conftest's matrix compaction keeps only the first parametrisation id
# under the default profile, so the host-target arm is the compact default
# and the device-target arm is the case this gate adds. The ids name the
# pipeline target each arm requests -- the loaded device's own ``sm_<arch>``,
# never a fixed architecture -- not a backend marker keyword.
@pytest.mark.parametrize(
    "pipeline_target",
    ["host", "device"],
    ids=["host-target", "device-target"],
)
def test_fp64_cursor_session_runs_the_default_shape(two_layer_path, pipeline_target):
    """A ``Pipeline`` session runs the default shape on the FP64 bundle.

    The session is the public cursor surface: it prepares the double stage
    bundle through the production installer for the requested target, steps
    the native double cursor to ``finalize``, and its energy and forces
    match whole-module FP64 on the same model, atoms, and backend.
    """

    if pipeline_target == "host":
        _skip_unless_host_backend(
            "\"pipeline target 'host' does not match the loaded backend "
            "'Cuda'; use target '<the device's own sm_<arch>>'\""
        )
        requested_target = "host"
    else:
        _skip_unless_cuda_backend(
            "the device-target session arm requires the CUDA backend; the "
            "loaded backend is not cuda"
        )
        requested_target = _loaded_backend_staged_target()

    from symmetrix import Symmetrix
    from symmetrix.pipeline import Pipeline

    atoms = _molecule()
    properties = ["energy", "forces"]
    whole = Symmetrix(str(two_layer_path), dtype="float64")
    session = Pipeline(
        two_layer_path, target=requested_target, precision="float64"
    ).prepare(atoms)
    try:
        whole.calculate(atoms, properties=properties)
        session.run_until("finalize")
        assert session.finished is True
        final = session._final_result
        assert final is not None
        node_energies = np.asarray(final["node_energies"], dtype=float)
        assert np.all(np.isfinite(node_energies))
        np.testing.assert_allclose(
            np.asarray(final["atom_forces"], dtype=float).reshape((-1, 3)),
            np.asarray(whole.results["forces"], dtype=float),
            err_msg="session forces",
            **FP64_TOLERANCE,
        )
        assert float(np.sum(node_energies, dtype=np.float64)) == pytest.approx(
            float(whole.results["energy"]), **FP64_APPROX
        )
    finally:
        session.close()
        whole.evaluator = None


def _assert_grid_point_fp64_matches_whole_module(directory, point, model):
    """One width-grid point: staged FP64 matches whole-module FP64."""

    from symmetrix import Symmetrix

    basis, hidden = point
    label = f"fp64-{basis}-{hidden}"
    path = _write_model(directory, label, model)
    atoms = _molecule()
    properties = ["energy", "energies", "forces", "stress"]
    whole = Symmetrix(str(path), dtype="float64")
    staged = Symmetrix(str(path), dtype="float64", execution_pipeline="staged")
    try:
        whole.calculate(atoms, properties=properties)
        staged.calculate(atoms, properties=properties)
        expected_target = _loaded_backend_staged_target()
        assert staged.staged_target == expected_target, (point, expected_target)
        report = dict(staged.evaluator.foundation_pipeline_report)
        assert int(staged.evaluator.factorized_fallback_evaluation_count) == 0, point
        assert report["ready"] == "true", (point, report)
        manifest = json.loads(report["bundle_manifest"])
        assert manifest["target"] == expected_target, (point, manifest["target"])
        assert {stage["target"] for stage in manifest["stages"].values()} == {
            expected_target
        }, point
        assert report["r0_basis_width"] == str(basis), (point, report)
        assert report["readout_hidden"] == str(hidden), (point, report)
        _assert_fp64_results_match(whole, staged, label)
    finally:
        whole.evaluator = None
        staged.evaluator = None


def test_staged_fp64_two_layer_matches_whole_module(tmp_path):
    """Two-layer FP64 staged matches whole-module on the default-profile grid.

    One function loops over the grid because ``conftest`` keeps only the
    first parametrisation of a function in the default profile; the loop is
    the width matrix's own convention for its FP32 twin of this gate. The
    loaded stage set is pinned to the loaded backend's target at every
    point, so a host fallback fails.
    """

    _skip_unless_fp64_staged_is_served()

    for point in _default_profile_grid():
        two_layer, _single_layer = _grid_models(*point)
        _assert_grid_point_fp64_matches_whole_module(tmp_path, point, two_layer)


def test_staged_fp64_single_layer_matches_whole_module(tmp_path):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    _skip_unless_fp64_staged_is_served()
    _assert_grid_point_fp64_matches_whole_module(
        tmp_path, (64, 16), _executable_single_layer_model()
    )


@pytest.mark.parametrize("target", ["host", "sm_120"])
@pytest.mark.parametrize("stage", ["m0_forward", "m0_reverse", "readout"])
def test_fp64_products_keep_double_coefficients(target, stage):
    from symmetrix import symmetrix as native
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    model = _executable_single_layer_model()
    product = "M1" if stage == "readout" else "M0"
    payload = model["foundation_pipeline"]["stages"][product]
    value = float(1.0 / np.sqrt(3.0))
    payload["products"].append([payload["value_count"], 0, 1])
    payload["value_count"] += 1
    payload["coefficients"].append(value)
    variant = "warp_float" if target != "host" and stage == "readout" else "baseline"
    source = native._render_stage_source(
        stage, variant, model, target, scalar_kind=2, scalar_size=8
    )
    assert format(value, ".17g") in source
