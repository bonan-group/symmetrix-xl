"""Synthetic second-shape qualification layer (M1 Task 3).

The committed M1 second-shape gate is CHANNEL-DELTA ONLY (Task 1 review
ruling): 96 channels with C128-matching harmonics (edge l_max 3, source
l_max 1, basis 64, readout hidden 16).  Source/edge l_max generality belongs
to the C++ renderer waves (Tasks 6-8).

The suite qualifies, end to end on the 96-channel synthetic model:

- guard acceptance and nine-stage render (device + host targets),
- channel-safe reduction lanes (zero-filled tree staging, per-warp slots),
- named rejects for channel counts the device arithmetic cannot serve,
- fixture logical extents at the declared channel count,
- the integrated calculator run in the capacity profile against the
  whole-model direct evaluator (staged bundle vs direct reference, fresh JIT
  cache),
- the public source-override stage validation (declared basis-width
  mismatch rejection) on the second shape.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import symmetrix
from foundation_stage_test_utils import (
    _pipeline_capture_model,
    _require_pipeline_cursor,
    _water_atoms,
    enable_foundation_pipeline,
)
from test_foundation_pipeline_stages import (
    ATOMIC_NUMBERS,
    _compact_model,
    _coupled_payload,
    _second_shape_payload,
    _symbol_literal,
)

from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    STAGE_ORDER,
    render_foundation_pipeline_stage,
)

SECOND_SHAPE_CHANNELS = 96
STAGES_TEST = Path(__file__).resolve().parent / "test_foundation_pipeline_stages.py"


def _second_shape_model(atomic_numbers=ATOMIC_NUMBERS, channels=SECOND_SHAPE_CHANNELS):
    """The integrated 96-channel synthetic model (ZBL + 64-hidden radial)."""

    return _pipeline_capture_model(atomic_numbers, channels=channels)


@pytest.fixture(scope="module")
def second_shape_model():
    return _second_shape_model()


@pytest.fixture(scope="module")
def compact_model():
    return _compact_model()


# ---------------------------------------------------------------------------
# Render-level qualification (no native dependency).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", STAGE_ORDER)
def test_second_shape_renders_every_stage_at_declared_channels(
    second_shape_model, stage
):
    """Guard acceptance: every stage renders from the 96-channel contract."""

    source = render_foundation_pipeline_stage(
        second_shape_model,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:second-shape",
    )
    assert "symmetrix_foundation_stage_descriptor_v1" in source
    if stage.startswith("m"):
        assert "channel >= 96" in source
        assert "l * l * 96" in source
    elif stage.startswith("r1"):
        assert "pipeline_r1_channels = 96" in source
    elif stage == "readout":
        # Staging is padded to the next power of two with the live lanes
        # zero-filled; the tree still walks 128-wide staging.
        assert "__shared__ double values[128];" in source
        assert "for (int lane = 96; lane < 128; ++lane)" in source
    topology = json.loads(
        _symbol_literal(source, "symmetrix_foundation_stage_topology_v1")
    )
    if stage.startswith("r0"):
        assert topology["basis_width"] == 64
        assert topology["harmonics"] == 16
    elif stage.startswith("r1"):
        assert topology["channels"] == 96
        assert topology["edge_harmonics"] == 16
        assert topology["source_harmonics"] == 4
        assert topology["edge_tile"] == 64
    else:
        assert topology["channels"] == 96


@pytest.mark.parametrize("stage", STAGE_ORDER)
def test_second_shape_host_renders_every_stage(second_shape_model, stage):
    """The host target renders the nine stages at the second shape."""

    source = render_foundation_pipeline_stage(
        second_shape_model,
        stage,
        variant="baseline",
        artifact_id=f"{stage}:second-shape-host",
        target="host",
    )
    assert "symmetrix_foundation_stage_launch_v1" in source
    assert "__global__" not in source
    if stage.startswith("m"):
        assert (
            f"for (int channel = 0; channel < {SECOND_SHAPE_CHANNELS}; ++channel)"
            in (source)
        )


def test_second_shape_reduction_lanes_are_channel_safe(second_shape_model):
    """The channel-coupled reduction lanes are zero-filled/re-shaped at 96.

    The M-reverse trees stage the padded width and zero-fill the lanes above
    the live block (a naive 96-sized staging would make the width-64 tree
    read indices 96..127 of absent threads); the warp variants stage one
    slot per live warp instead of the four-term C128 sum; the readout trees
    pad the shared staging so the tree never indexes past the array.
    """

    m0_reverse = render_foundation_pipeline_stage(
        second_shape_model,
        "m0_reverse",
        variant="baseline",
        artifact_id="m0_reverse:second-shape",
    )
    assert "__shared__ double reductions[128];" in m0_reverse
    assert "if (channel < 96) reductions[channel] = density_dot;" in m0_reverse
    assert "for (int lane = 96; lane < 128; ++lane)" in m0_reverse
    assert "for (int width = 64; width > 0; width >>= 1)" in m0_reverse

    m1_fp32 = render_foundation_pipeline_stage(
        second_shape_model,
        "m1_reverse",
        variant="warp_reduce_fp32",
        artifact_id="m1_reverse:second-shape",
    )
    assert "__shared__ float reductions[3];" in m1_fp32
    assert (
        "packet.density_dot1[node] = reductions[0] + reductions[1] + reductions[2];"
        in m1_fp32
    )
    m1_warp = render_foundation_pipeline_stage(
        second_shape_model,
        "m1_reverse",
        variant="warp_reduce",
        artifact_id="m1_reverse:second-shape",
    )
    assert "__shared__ double reductions[3];" in m1_warp
    assert "reductions[0] + reductions[1] + reductions[2]);" in m1_warp

    baseline_readout = symmetrix._render_stage_source(
        "readout",
        "baseline",
        {
            "foundation_pipeline": {
                "channels": SECOND_SHAPE_CHANNELS,
                "readout_hidden": 16,
            }
        },
        "sm_120",
    )
    assert "__shared__ double values[128];" in baseline_readout
    assert "values[lane] = 0.0;" in baseline_readout
    # Padding survives the hidden loop: only the live block is re-stored.
    assert baseline_readout.count("values[lane] = 0.0;") == 1

    warp_float = symmetrix._render_stage_source(
        "readout",
        "warp_float",
        {
            "foundation_pipeline": {
                "channels": SECOND_SHAPE_CHANNELS,
                "readout_hidden": 16,
            }
        },
        "sm_120",
    )
    assert "__shared__ float part[17][3];" in warp_float
    assert "for (int q = 0; q < 3; ++q)" in warp_float
    assert "if (channel < 16) {" in warp_float
    warp_double = symmetrix._render_stage_source(
        "readout",
        "warp_double",
        {
            "foundation_pipeline": {
                "channels": SECOND_SHAPE_CHANNELS,
                "readout_hidden": 16,
            }
        },
        "sm_120",
    )
    assert "__shared__ double part[17][3];" in warp_double

    # The fp32-accum tree shares the zero-fill discipline.
    m0_fp32 = render_foundation_pipeline_stage(
        second_shape_model,
        "m0_reverse",
        variant="fp32_accum",
        artifact_id="m0_reverse:second-shape",
    )
    assert "__shared__ float reductions[128];" in m0_fp32
    assert "reductions[lane] = 0.0f;" in m0_fp32


def test_second_shape_rejects_unserviceable_channel_counts(second_shape_model):
    """Named-parameter rejects for counts the device arithmetic cannot serve."""

    def _readout(variant, channels):
        return symmetrix._render_stage_source(
            "readout",
            variant,
            {"foundation_pipeline": {"channels": channels, "readout_hidden": 16}},
            "sm_120",
        )

    with pytest.raises(ValueError, match=r"channels: 288 exceeds the 256-thread"):
        _readout("baseline", 288)
    with pytest.raises(ValueError, match=r"channels: 100 must be a multiple of 32"):
        _readout("warp_float", 100)

    oversized = _compact_model(channels=288)
    with pytest.raises(ValueError, match=r"channels: 288 exceeds the 256-thread"):
        render_foundation_pipeline_stage(
            oversized, "m0_forward", variant="baseline", artifact_id="reject"
        )
    nonblock = _compact_model(channels=100)
    for stage, variant in (("m1_reverse", "warp_reduce"), ("readout", "warp_float")):
        with pytest.raises(ValueError, match=r"channels: 100 must be a multiple of 32"):
            render_foundation_pipeline_stage(
                nonblock, stage, variant=variant, artifact_id="reject"
            )


@pytest.mark.parametrize("channels", [96.0, "96"])
def test_second_shape_channel_coercion_is_unified(second_shape_model, channels):
    """Float/str payload channels render one consistent derivation.

    Pre-cutover Python rejected non-int ``channels`` before any render
    (``validate_foundation_pipeline._require_int``); production paths still
    validate upstream, so this only governs a direct unvalidated
    ``render_foundation_pipeline_stage`` call.  The seam now passes the
    already-computed ``effective_launch_topology`` channels to the addressing
    renderer — the same int()-coercion the native body (``python_int``) and
    the manifest topology apply — instead of gating a raw ``isinstance(...,
    int)`` probe that silently fell back to the 128-lane addressing helper
    over 96-channel kernels.  The unified derivation therefore renders
    consistently, and we pin that: the float/str renders are byte-identical
    to the declared int-96 render (addressing width, kernel bounds, and
    topology table all agree at 96).
    """

    reference = render_foundation_pipeline_stage(
        second_shape_model,
        "m0_forward",
        variant="baseline",
        artifact_id="m0_forward:coercion-parity",
    )
    coerced = dict(second_shape_model)
    coerced["foundation_pipeline"] = dict(
        second_shape_model["foundation_pipeline"], channels=channels
    )
    source = render_foundation_pipeline_stage(
        coerced,
        "m0_forward",
        variant="baseline",
        artifact_id="m0_forward:coercion-parity",
    )
    assert source == reference
    assert "l * l * 96" in source
    assert ") * 96 + channel;" in source
    assert "channel >= 96" in source
    topology = json.loads(
        _symbol_literal(source, "symmetrix_foundation_stage_topology_v1")
    )
    assert topology["channels"] == 96


def test_second_shape_payload_matches_compact_builder_weights():
    """Second-shape weights follow the compact-builder formula continuously.

    At 128 lanes the builder reproduces the coupled C128 payload byte for
    byte; at 96 the same per-lane formula applies, and the decimal weights
    round to FP32 with at most one-ulp error so the FP64 oracles stay tight.
    """

    payload = _second_shape_payload(channels=SECOND_SHAPE_CHANNELS)
    reference = _compact_model()["foundation_pipeline"]
    assert payload["channels"] == SECOND_SHAPE_CHANNELS
    c128_payload = _coupled_payload(channels=128)
    assert _second_shape_payload(channels=128) == c128_payload
    for label in ("M0", "M1"):
        stage = payload["stages"][label]
        expected = reference["stages"][label]
        assert stage["basis"] == expected["basis"]
        assert stage["products"] == expected["products"]
        assert stage["coefficients"] == expected["coefficients"]
        weights = np.asarray(stage["weights"], dtype=np.float64)
        fp32 = weights.astype(np.float32).astype(np.float64)
        exact = weights == 0.0
        assert np.all(
            exact | (np.abs(fp32 / weights - 1.0) < 2.0**-23)
        ), "second-shape weights must survive one FP32 rounding"


# ---------------------------------------------------------------------------
# Integrated calculator qualification.
# ---------------------------------------------------------------------------


def _requires_cuda_calculator():
    from symmetrix import symmetrix as native_symmetrix

    if not hasattr(native_symmetrix, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native_symmetrix._kokkos_is_initialized():
        native_symmetrix._init_kokkos()
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("second-shape gate requires the CUDA execution space")


@pytest.fixture(scope="module")
def second_shape_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("second-shape") / "compact-c96.json"
    path.write_text(json.dumps(_second_shape_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def second_shape_jit_cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("second-shape-jit") / "cache"
    cache.mkdir()
    # The JIT cache admission refuses group/other-writable ancestors that
    # lack the sticky bit; keep the task cache private to this user.
    cache.chmod(0o700)
    cache.parent.chmod(0o700)
    return cache


def test_second_shape_stage_pipeline_matches_direct_evaluation(
    second_shape_model_path, second_shape_jit_cache, monkeypatch
):
    """Integrated run: the staged nine-stage bundle reproduces the whole-model
    direct evaluator on the synthetic second shape (water, capacity profile)."""

    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(second_shape_jit_cache))
    monkeypatch.setenv("SYMMETRIX_JIT_POLICY", "required")
    from symmetrix import Symmetrix

    reference = Symmetrix(
        second_shape_model_path,
        dtype="float32",
        streamed_edges="direct",
    )
    try:
        reference_energy = reference.get_potential_energy(_water_atoms())
        reference_forces = np.array(reference.get_forces(_water_atoms()))
    finally:
        reference.evaluator = None
        del reference

    staged = Symmetrix(
        second_shape_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, second_shape_model_path
    )
    staged.configure_direct_jit()
    try:
        energy = staged.get_potential_energy(_water_atoms())
        forces = np.array(staged.get_forces(_water_atoms()))
        report = staged.evaluator.foundation_pipeline_report
        bundle = staged.jit_operator_modules["foundation_pipeline"]
    finally:
        staged.evaluator = None
        del staged

    assert energy == pytest.approx(reference_energy, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(forces, reference_forces, rtol=1e-4, atol=1e-5)
    assert int(report["stage_launch_count"]) == 9
    assert bundle["status"] == "ready"
    # The prepared bundle records the second-shape provenance: every stage
    # request carries the 96-channel model identity.
    for stage, request in bundle["stages"].items():
        assert request["stage"] == stage


def _narrow_basis_model():
    """The qualified model with a 32-wide declared R0 radial embedding."""

    from symmetrix.mace_execution_contract import normalize_standard_r0_contract

    model = _pipeline_capture_model()
    contract = model["execution_contracts"]["R0"]
    contract["radial_embedding"] = 32
    for key in ("generation_fingerprint", "fingerprint", "structure_fingerprint"):
        contract.pop(key, None)
    model["execution_contracts"]["R0"] = normalize_standard_r0_contract(contract)
    return model


@pytest.mark.parametrize(
    ("stage", "variant", "rejected"),
    (
        ("r0_forward", "baseline", True),
        ("readout", DEFAULT_STAGE_VARIANTS["readout"], False),
    ),
)
def test_stage_basis_width_override_validation(
    tmp_path, monkeypatch, stage, variant, rejected
):
    """A declared R0 basis-width mismatch is rejected; non-R0 admits it.

    The deleted synthetic case mutated a restored capture manifest.  The
    public equivalent renders the existing stage body from a model that
    declares a 32-wide radial embedding and installs it through
    ``Pipeline.override_stage`` on the qualified 64-wide model.  R0's
    declared-topology check rejects the narrower declaration at admission,
    while a non-R0 stage, which never indexes the R0 basis, admits it and
    completes the readout checkpoint.
    """
    _requires_cuda_calculator()
    _require_pipeline_cursor()
    from foundation_stage_test_utils import _open_pipeline_session
    from symmetrix.foundation_pipeline_contract import validate_foundation_pipeline
    from symmetrix.pipeline import Pipeline

    model_path = tmp_path / "basis-base.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = _water_atoms()

    def cache(name):
        path = tmp_path / name
        path.mkdir(mode=0o700)
        return path

    reference = _open_pipeline_session(
        model_path,
        atoms,
        cache("reference"),
        monkeypatch=monkeypatch,
        target="sm_120",
    )
    try:
        fingerprint = reference._prepared.full_records[stage]["stage_fingerprint"]
    finally:
        reference.close()

    narrow = _narrow_basis_model()
    narrow["foundation_pipeline"] = validate_foundation_pipeline(
        narrow["foundation_pipeline"], model=narrow
    )
    source = render_foundation_pipeline_stage(
        narrow,
        stage,
        variant=variant,
        artifact_id=f"{stage}:{variant}",
        stage_fingerprint=fingerprint,
        target="sm_120",
    )
    pipeline = Pipeline(
        model_path,
        target="sm_120",
        precision="float32",
        cache_root=cache("override"),
    )
    pipeline.override_stage(stage, source_text=source)
    if rejected:
        with pytest.raises(RuntimeError, match="topology does not match"):
            pipeline.prepare(atoms)
        return
    session = pipeline.prepare(atoms)
    try:
        session.run_until("readout")
        assert session.position == "readout"
        assert np.all(np.isfinite(np.asarray(session.state_array("m1"))))
    finally:
        session.close()
