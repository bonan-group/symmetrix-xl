"""Native device qualification for the fused 3xFP16 whole-product GEMM.

``symmetrix/test/cpp/foundation_fp16x3_gemm.cpp`` drives the production
dispatcher on an sm_80 device and compares it against cuBLAS FP32. When no
sm_80 device is present the test skips with that reason; when the sm_80 arm is
the selected backend, absence of the device or compiler fails instead.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "libsymmetrix" / "source"
SOURCE = Path(__file__).with_name("cpp") / "foundation_fp16x3_gemm.cpp"
UNIT = NATIVE / "foundation_fp16x3_gemm.cpp"


def _sm80_selected():
    request = os.environ.get("SYMMETRIX_BACKEND", "").strip().lower()
    normalized = request.replace("_", "").replace("-", "")
    if "sm80" in normalized:
        return True
    try:
        import symmetrix

        info = symmetrix._backend_build_info()
    except Exception:
        return False
    backend = str(info.get("backend", "")).lower()
    architecture = str(info.get("architecture", "")).lower().replace("_", "")
    return backend == "cuda" and architecture == "sm80"


def _nvcc():
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc")
    candidates.extend(
        [
            Path("/usr/local/cuda-13/bin/nvcc"),
            Path("/usr/local/cuda-13.3/bin/nvcc"),
            Path("/usr/local/cuda/bin/nvcc"),
        ]
    )
    discovered = shutil.which("nvcc")
    if discovered:
        candidates.append(Path(discovered))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def test_foundation_fp16x3_gemm_matches_cublas_and_guards_range(tmp_path):
    selected_sm80 = _sm80_selected()
    compiler = _nvcc()
    if compiler is None:
        if selected_sm80:
            pytest.fail(
                "SYMMETRIX_BACKEND selects the sm_80 arm but no nvcc compiler "
                "is available for the fused FP16x3 GEMM unit test"
            )
        pytest.skip("no nvcc compiler is available for the sm_80 fused GEMM test")

    binary = tmp_path / "foundation_fp16x3_gemm"
    compile_command = [
        compiler,
        "-std=c++20",
        "-O2",
        "-arch=sm_80",
        "-DKOKKOS_ENABLE_CUDA",
        "-DKOKKOS_ARCH_AMPERE80",
        "-I",
        str(NATIVE),
        "-x",
        "cu",
        "-o",
        str(binary),
        str(SOURCE),
        str(UNIT),
        "-lcublas",
    ]
    compiled = subprocess.run(
        compile_command,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if compiled.returncode != 0:
        if selected_sm80:
            pytest.fail(
                "failed to compile the fused FP16x3 GEMM unit test: " + compiled.stderr
            )
        pytest.skip(
            "CUDA sm_80 compiler is unavailable for the fused GEMM test: "
            + compiled.stderr.strip()
        )

    run = subprocess.run(
        [str(binary)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if run.returncode == 77:
        reason = (run.stderr or "no sm_80 device present").strip()
        if selected_sm80:
            pytest.fail(
                "SYMMETRIX_BACKEND selects the sm_80 arm but the fused GEMM "
                "unit test could not run: " + reason
            )
        pytest.skip(reason)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "all foundation fp16x3 gemm checks passed" in run.stdout

    lines = {
        line.split(" ", 1)[0].split("=", 1)[1]: line
        for line in run.stdout.splitlines()
        if line.startswith("case=")
    }
    for case in (
        "plain_exact",
        "plain_partial",
        "plain_small",
        "transposed_exact",
        "transposed_partial",
        "transposed_small",
    ):
        assert case in lines, run.stdout
    assert run.stdout.count("case=") == 6


def test_knob_refuses_by_name_on_unsupported_platforms(monkeypatch, tmp_path):
    """The knob is refused by name on CPU, HIP, and non-sm_80 CUDA builds."""

    import symmetrix

    info = symmetrix._backend_build_info()
    backend = str(info.get("backend", "")).lower()
    architecture = str(info.get("architecture", "")).lower().replace("_", "")
    supported = backend == "cuda" and architecture == "sm80"
    if supported:
        pytest.skip("the loaded backend serves the fused FP16x3 GEMM opt-in")

    if not hasattr(symmetrix, "symmetrix"):
        pytest.skip("requires the native Kokkos evaluator")
    if not symmetrix.symmetrix._kokkos_is_initialized():
        symmetrix.symmetrix._init_kokkos()
    from test_foundation_pipeline_stages import _compact_model

    model = tmp_path / "compact.json"
    model.write_text(json.dumps(_compact_model()))
    monkeypatch.setenv("SYMMETRIX_STAGED_FUSED_FP16_GEMM", "1")

    from symmetrix import Symmetrix

    with pytest.raises(
        (ValueError, RuntimeError),
        match=r"SYMMETRIX_STAGED_FUSED_FP16_GEMM",
    ):
        calculator = Symmetrix(
            str(model),
            dtype="float32",
            execution_pipeline="staged",
            _defer_direct_jit=True,
        )
        calculator.evaluator


@pytest.mark.parametrize("route", ["single", "joined", "tiled"])
def test_staged_result_refuses_out_of_range_fused_product(route, monkeypatch, tmp_path):
    if not _sm80_selected():
        pytest.skip("requires the CUDA sm_80 staged fused GEMM route")

    from ase.calculators.calculator import all_changes
    from foundation_stage_test_utils import _pipeline_capture_model, _wide_dimer_atoms
    from symmetrix import Symmetrix

    model = _pipeline_capture_model()
    # The readout runs outside the fused GEMMs. Its large adjoint becomes
    # an out-of-range operand in the fused reverse walk after model admission.
    model["readout_2_weights_2"] = [1e12] * len(model["readout_2_weights_2"])
    model_path = tmp_path / "out-of-range-adjoint.json"
    model_path.write_text(json.dumps(model))
    monkeypatch.setenv("SYMMETRIX_STAGED_FUSED_FP16_GEMM", "1")

    atoms = _wide_dimer_atoms()
    properties = ("energy", "forces", "stress")
    calculator = Symmetrix(
        str(model_path),
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        execution_pipeline="staged",
        neighbor_skin=0.5,
        use_tiled_execution=route == "tiled",
    )
    try:
        if route == "tiled":
            calculator.evaluator._set_single_layer_workspace_receiver_limit_for_testing(
                2
            )
        with pytest.raises(
            RuntimeError,
            match=r"SYMMETRIX_STAGED_FUSED_FP16_GEMM:.*operand out of range",
        ):
            if route == "joined":
                calculator.evaluate_batch([atoms, atoms.copy()], properties)
            else:
                calculator.calculate(atoms, properties, all_changes)
    finally:
        calculator.close()
        calculator.evaluator = None
