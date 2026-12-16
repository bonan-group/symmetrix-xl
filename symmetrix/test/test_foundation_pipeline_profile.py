"""Focused profile-axis tests for the native foundation pipeline bridge.

Covers the Task 4 native plumbing: closed profile normalization through the
pybind bundle loader, uniform V3 bundle admission, mixed-profile rejection,
descriptor/cache mismatch behavior, V3-only manifest emission, capture/replay
cross-profile rejection, and the calculator's private profile selection.
"""

import copy
import gc
import inspect
import json

import numpy as np
import pytest
from ase import Atoms
from foundation_stage_test_utils import (
    _assert_pipeline_field_match,
    _calculator,
    _foundation_pipeline_profile,
    _open_pipeline_session,
    _pipeline_capture_model,
    _require_pipeline_cursor,
    _wide_dimer_atoms,
)

from symmetrix import Symmetrix
from symmetrix import symmetrix as native_symmetrix
from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    FOUNDATION_STAGE_PROFILE_V3,
    STAGE_ORDER,
)

PROFILE_V3 = "v3_segmented_fp32"

# Only these stages declare an upstream_v03 variant; the remaining five keep
# their baseline variants inside the same uniform V3 bundle.
V3_STAGE_VARIANTS = {
    "r0_forward": "upstream_v03",
    "r1_forward": "upstream_v03",
    "r1_reverse": "upstream_v03",
    "r0_reverse": "upstream_v03",
}

GENERIC_REQUEST_KEYS = frozenset(
    {
        "stage",
        "variant",
        "artifact_id",
        "stage_fingerprint",
        "cache_key",
        "cubin_sha256",
        "generator_closure_sha256",
        "path",
        "layout",
        "target",
        "native_source_content_sha256",
        "model_sha256",
        "model_file_sha256",
        "access",
        "access_sha256",
        "launch",
        "source_origin",
        "source_sha256",
    }
)


def _require_cuda():
    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("foundation pipeline profiles require the CUDA execution space")


@pytest.fixture(scope="module")
def profile_model_path(tmp_path_factory):
    model = _pipeline_capture_model()
    output = tmp_path_factory.mktemp("foundation-stage-profile") / "compact.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


@pytest.fixture(scope="module")
def v3_calculator(profile_model_path):
    _require_cuda()
    calculator = _calculator(profile_model_path, stage_variants=dict(V3_STAGE_VARIANTS))
    yield calculator
    calculator.evaluator = None
    del calculator
    gc.collect()


@pytest.fixture(scope="module")
def generic_calculator(profile_model_path):
    _require_cuda()
    calculator = _calculator(profile_model_path)
    yield calculator
    calculator.evaluator = None
    del calculator
    gc.collect()


@pytest.fixture(scope="module")
def v3_reload_state(profile_model_path):
    # Dedicated evaluator for destructive reload attempts: a failed reload
    # can clear bridge access state before the first module load. Request
    # records are captured while the calculator shell is still reachable.
    _require_cuda()
    calculator = _calculator(profile_model_path, stage_variants=dict(V3_STAGE_VARIANTS))
    calculator.get_potential_energy(_wide_dimer_atoms())
    requests = _bundle_requests(calculator)
    # The holder lets teardown drop the evaluator reference so session
    # Kokkos finalization never sees a live evaluator.
    state = {"evaluator": calculator.evaluator, "requests": requests}
    yield state
    calculator.evaluator = None
    state["evaluator"] = None
    state["requests"] = None
    del calculator
    gc.collect()


@pytest.fixture(scope="module")
def generic_reload_state(profile_model_path):
    _require_cuda()
    calculator = _calculator(profile_model_path)
    calculator.get_potential_energy(_wide_dimer_atoms())
    requests = _bundle_requests(calculator)
    # The holder lets teardown drop the evaluator reference so session
    # Kokkos finalization never sees a live evaluator.
    state = {"evaluator": calculator.evaluator, "requests": requests}
    yield state
    calculator.evaluator = None
    state["evaluator"] = None
    state["requests"] = None
    del calculator
    gc.collect()


def _bundle_requests(calculator):
    bundle = calculator.jit_operator_modules["foundation_pipeline"]
    assert bundle["status"] == "ready"
    return copy.deepcopy(list(bundle["stages"].values()))


def _bundle_manifest(evaluator):
    return json.loads(evaluator.foundation_pipeline_report["bundle_manifest"])


def test_target_native_profile_selection():
    assert _foundation_pipeline_profile(None) is None
    assert _foundation_pipeline_profile({}) is None
    assert (
        _foundation_pipeline_profile({"r1_forward": "baseline", "readout": "baseline"})
        is None
    )
    assert _foundation_pipeline_profile({"r0_reverse": "upstream_v03"}) == PROFILE_V3
    assert (
        _foundation_pipeline_profile(
            {"r1_forward": "baseline", "r1_reverse": "upstream_v03"}
        )
        == PROFILE_V3
    )


def test_target_native_selection_threading(generic_calculator, v3_calculator):
    # Explicit native setup selects the profile without adding calculator
    # constructor policy or source-private selection attributes.
    generic_bundle = generic_calculator.jit_operator_modules["foundation_pipeline"]
    v3_bundle = v3_calculator.jit_operator_modules["foundation_pipeline"]
    assert "profile" not in generic_bundle
    assert v3_bundle["profile"] == PROFILE_V3
    parameters = inspect.signature(Symmetrix.__init__).parameters
    assert "profile" not in parameters
    assert not any(
        name.startswith("direct_foundation_pipeline_profile") for name in parameters
    )


def test_uniform_v3_bundle_admission_and_manifests(v3_calculator):
    requests = _bundle_requests(v3_calculator)
    assert len(requests) == 9
    assert [request["stage"] for request in requests] == list(STAGE_ORDER)
    for request in requests:
        assert request["profile"] == PROFILE_V3
        assert set(request) == GENERIC_REQUEST_KEYS | {"profile"}
    manifest = _bundle_manifest(v3_calculator.evaluator)
    assert manifest["profile"] == PROFILE_V3
    for stage in STAGE_ORDER:
        assert manifest["stages"][stage]["profile"] == PROFILE_V3
    # Identity admission only: upstream_v03 kernel numerics are qualified
    # separately from the profile plumbing, so assert the bundle reached
    # ready instead of finite outputs.
    assert v3_calculator.evaluator.foundation_pipeline_ready


def test_generic_bundle_request_shape_unchanged(generic_calculator):
    requests = _bundle_requests(generic_calculator)
    assert len(requests) == 9
    for request in requests:
        # The generic request dict must not gain a profile field.
        assert "profile" not in request
        assert set(request) == GENERIC_REQUEST_KEYS
    manifest = _bundle_manifest(generic_calculator.evaluator)
    assert "profile" not in manifest
    for stage in STAGE_ORDER:
        assert "profile" not in manifest["stages"][stage]
    energy = generic_calculator.get_potential_energy(_wide_dimer_atoms())
    assert np.isfinite(energy)


def test_empty_request_profile_reloads_generic_bundle(generic_reload_state):
    # Empty explicit profile normalizes to generic and reloads real generic
    # artifacts end to end through the optional pybind field.
    evaluator = generic_reload_state["evaluator"]
    requests = generic_reload_state["requests"]
    for request in requests:
        request["profile"] = ""
    evaluator._load_foundation_pipeline_bundle(requests)
    assert "profile" not in _bundle_manifest(evaluator)


def test_bundle_mixed_profile_rejected(profile_model_path):
    _require_cuda()
    for index, profile in ((3, ""), (0, "generic_abi3")):
        calculator = _calculator(
            profile_model_path, stage_variants=dict(V3_STAGE_VARIANTS)
        )
        try:
            requests = _bundle_requests(calculator)
            requests[index]["profile"] = profile
            with pytest.raises(ValueError, match="uniform profile"):
                calculator.evaluator._load_foundation_pipeline_bundle(requests)
        finally:
            calculator.evaluator = None
            gc.collect()


def test_bundle_unknown_profile_rejected(profile_model_path):
    _require_cuda()
    calculator = _calculator(profile_model_path, stage_variants=dict(V3_STAGE_VARIANTS))
    try:
        requests = _bundle_requests(calculator)
        for request in requests:
            request["profile"] = "segmented_fp16"
        with pytest.raises(ValueError, match="closed supported profiles"):
            calculator.evaluator._load_foundation_pipeline_bundle(requests)
    finally:
        calculator.evaluator = None
        gc.collect()


def test_v3_artifacts_rejected_under_generic_requests(v3_reload_state):
    evaluator = v3_reload_state["evaluator"]
    requests = v3_reload_state["requests"]
    for request in requests:
        request["profile"] = ""
    with pytest.raises(RuntimeError, match="profile"):
        evaluator._load_foundation_pipeline_bundle(requests)


def test_generic_artifacts_rejected_under_v3_requests(generic_reload_state):
    evaluator = generic_reload_state["evaluator"]
    requests = generic_reload_state["requests"]
    for request in requests:
        request["profile"] = PROFILE_V3
    with pytest.raises(RuntimeError, match="profile"):
        evaluator._load_foundation_pipeline_bundle(requests)


def test_uniform_v3_bundle_energy_and_forces_match_generic(
    generic_calculator, v3_calculator
):
    """The repaired V3 bundle reproduces the generic bridge capture model.

    Root-cause regression: the original V3 R0 table hoist used a dense
    ``receiver*active_types+species`` pair row, which read past the folded
    triangular coefficient table and produced NaN energies. The forward
    stages and the readout are bitwise versus generic and the host energy
    reduction is deterministic, so the energies are equal; only reverse
    atomic-order rounding may move the forces.
    """
    atoms = _wide_dimer_atoms()
    v3_energy = v3_calculator.get_potential_energy(atoms)
    generic_energy = generic_calculator.get_potential_energy(atoms)
    assert np.isfinite(v3_energy)
    assert v3_energy == generic_energy
    v3_forces = v3_calculator.get_forces(atoms)
    generic_forces = generic_calculator.get_forces(atoms)
    assert np.all(np.isfinite(v3_forces))
    # Generic reruns agree to ~5e-16 here; the V3 reverse schedules add
    # FP32 reduction-order rounding only (measured 1.3e-9 on this model).
    assert np.max(np.abs(v3_forces - generic_forces)) <= 1e-8


def test_v3_forces_match_generic_at_realistic_multispecies_scale(tmp_path):
    """V3 forces track generic with production ZBL parameters and 3 species.

    Root-cause regression for the Task 5 double reduction: the capture
    model's stock ZBL block (unit covalent radii, ``zbl_p=6``) leaves the
    R0 stage's force partials far below the fixed thresholds above, so a
    kernel that double-counts R0 force terms still passed every capture
    fixture. Grafting production ZBL parameters (OMAT-0 values, which use
    per-element covalent radii and ``zbl_p=5``) makes the leftover-tail
    error visible: measured 5.0e-10 dirty vs 1.3e-15 clean at force scale
    5e-2 on this fixture, so the 1e-11 bound separates them by ~50x and
    ~1e4x respectively. Three species also exercises the folded cross-pair
    table rows (defect A surface).
    """
    _require_cuda()
    model = _pipeline_capture_model(atomic_numbers=(1, 8, 22))
    radii = list(model["zbl_covalent_radii"])
    for atomic_number, radius in ((1, 0.31), (8, 0.66), (22, 1.60)):
        radii[atomic_number] = radius
    model["zbl_covalent_radii"] = radii
    model["zbl_c"] = [
        0.1406366682799566,
        0.3944479491526396,
        0.2167568451707582,
        0.021791721372092288,
    ]
    model["zbl_p"] = 5.0
    model_path = tmp_path / "multispecies.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")))
    positions = []
    labels = []
    species = ("H", "O", "Ti")
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                index = ix * 16 + iy * 4 + iz
                positions.append([2.0 * ix, 2.0 * iy, 2.0 * iz])
                labels.append(species[index % 3])
    atoms = Atoms(labels, positions=positions, cell=[8.0, 8.0, 8.0], pbc=True)
    generic = _calculator(model_path)
    v3 = _calculator(model_path, stage_variants=V3_STAGE_VARIANTS)
    try:
        v3_energy = v3.get_potential_energy(atoms)
        generic_energy = generic.get_potential_energy(atoms)
        assert np.isfinite(v3_energy)
        assert v3_energy == generic_energy
        v3_forces = v3.get_forces(atoms)
        generic_forces = generic.get_forces(atoms)
        assert np.all(np.isfinite(v3_forces))
        assert np.max(np.abs(v3_forces - generic_forces)) <= 1e-11
    finally:
        for calculator in (v3, generic):
            calculator.evaluator = None
        del v3, generic
        gc.collect()


@pytest.fixture
def variant_cache_root(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    return cache


@pytest.mark.parametrize(
    "stage,immediate,deferred",
    [
        ("r0_forward", ("phi0",), ()),
        ("r1_forward", ("phi1",), ()),
        ("r0_reverse", ("directed_forces",), ()),
        ("r1_reverse", ("h1_adj",), ("directed_forces",)),
    ],
)
def test_v3_stage_variants_match_baseline_state(
    profile_model_path, variant_cache_root, monkeypatch, stage, immediate, deferred
):
    """Each upstream_v03 stage qualifies at its intermediate checkpoint.

    The reference runs the production default bundle; the development
    bundle activates exactly one upstream_v03 stage through the same
    test-scoped variant/profile policy the calculator path receives.  The
    former stage captures become public ``PipelineSession.state_array``
    values compared by ``compare_state`` under the native declared
    per-field policies (bitwise for forward phi fields, measured for the
    reverse adjoints and forces), so a downstream-masked intermediate
    defect still fails here.
    """
    _require_cuda()
    _require_pipeline_cursor()
    atoms = _wide_dimer_atoms()
    variants = dict(DEFAULT_STAGE_VARIANTS)
    variants[stage] = "upstream_v03"
    reference = _open_pipeline_session(
        profile_model_path,
        atoms,
        variant_cache_root,
        monkeypatch=monkeypatch,
        target="sm_120",
    )
    development = _open_pipeline_session(
        profile_model_path,
        atoms,
        variant_cache_root,
        monkeypatch=monkeypatch,
        target="sm_120",
        variants=variants,
        profile=FOUNDATION_STAGE_PROFILE_V3,
    )
    try:
        assert (
            reference.artifact_info(stage)["variant"] == (DEFAULT_STAGE_VARIANTS[stage])
        )
        assert development.artifact_info(stage)["variant"] == "upstream_v03"
        reference.run_until(stage)
        development.run_until(stage)
        for field in immediate:
            _assert_pipeline_field_match(reference, development, field)
        if deferred:
            reference.run_until("finalize")
            development.run_until("finalize")
            for field in deferred:
                _assert_pipeline_field_match(reference, development, field)
    finally:
        reference.close()
        development.close()
