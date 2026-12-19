"""Host row-blocked foundation GEMM: policy selection and numerical parity.

The blocked kernel replaces the BLAS calls of the staged foundation
projections from two host workers up, or at one worker when
``SYMMETRIX_HOST_GEMM_BLOCKED`` forces it. Every configuration here runs in a
fresh subprocess, because the policy is read once per process. Selection is
proved by the reported ``foundation_gemm_blocked_selected`` flag, and numerics
by the comparison the policy claims: bitwise identity with the BLAS route
where no plain product runs the kernel, and the repository tolerances where
one does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

# Repository parity tolerances for a host FP32 evaluation against another
# host FP32 evaluation of the same model and geometry.
_ENERGY_TOLERANCE = 1e-6
_FORCE_TOLERANCE = 1e-4
_STRESS_TOLERANCE = 5e-6

_WORKER = textwrap.dedent(
    """
    import json
    import sys

    import numpy as np
    from ase import Atoms

    import symmetrix
    from symmetrix import Symmetrix, selected_backend
    from foundation_stage_test_utils import enable_foundation_pipeline

    model_path, output_path, repeat = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dtype = sys.argv[4] if len(sys.argv) > 4 else "float32"
    deterministic = len(sys.argv) > 5 and sys.argv[5] == "1"
    properties = ["energy", "energies", "forces", "stress"]
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    ).repeat((repeat, 1, 1))
    if dtype == "float64" or deterministic:
        # Multi-worker bitwise comparisons need deterministic force/stress
        # reduction so OpenMP atomic scatter order cannot introduce 1-ULP
        # thread-schedule drift unrelated to host GEMM selection.
        calculator = Symmetrix(
            model_path,
            dtype=dtype,
            execution_pipeline="staged",
            execution_staged={"deterministic": True} if deterministic else None,
        )
    else:
        calculator = Symmetrix(
            model_path,
            dtype="float32",
            streamed_edges="direct",
            execution_profile="capacity",
            _defer_direct_jit=True,
        )
        enable_foundation_pipeline(calculator, model_path)
        calculator.configure_direct_jit()
    calculator.calculate(atoms, properties=properties)
    report = {
        "backend": selected_backend()["backend"],
        "energy": float(calculator.results["energy"]),
        "energies": np.asarray(calculator.results["energies"]).tolist(),
        "forces": np.asarray(calculator.results["forces"]).tolist(),
        "stress": np.asarray(calculator.results["stress"]).tolist(),
        "stage_launch_count": int(
            calculator.evaluator.foundation_pipeline_report["stage_launch_count"]
        ),
        "fallback": int(calculator.evaluator.factorized_fallback_evaluation_count),
        "blocked_selected": bool(
            symmetrix._openmp_runtime_info()["host_blas"][
                "foundation_gemm_blocked_selected"
            ]
        ),
    }
    calculator.evaluator = None
    del calculator
    with open(output_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream)
    """
)


def _run(
    model_path,
    output_path,
    *,
    repeat=1,
    overrides=None,
    threads=1,
    dtype="float32",
    deterministic=False,
):
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONPATH": str(Path(__file__).resolve().parent),
            "SYMMETRIX_BACKEND": "cpu",
            "SYMMETRIX_JIT_CACHE": str(output_path.parent / "jit-cache"),
            "SYMMETRIX_JIT_POLICY": "required",
            "OMP_NUM_THREADS": str(threads),
            "KOKKOS_NUM_THREADS": str(threads),
            "OMP_PROC_BIND": "false",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    environment.pop("SYMMETRIX_HOST_GEMM_BLOCKED", None)
    environment.update(overrides or {})
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER,
            str(model_path),
            str(output_path),
            str(repeat),
            dtype,
            "1" if deterministic else "0",
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=1800,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(Path(output_path).read_text())
    assert report["backend"] == "cpu"
    assert report["fallback"] == 0
    return report


def _assert_within_tolerances(candidate, reference, label):
    assert abs(candidate["energy"] - reference["energy"]) <= _ENERGY_TOLERANCE, label
    np.testing.assert_allclose(
        np.asarray(candidate["forces"]),
        np.asarray(reference["forces"]),
        rtol=0,
        atol=_FORCE_TOLERANCE,
        err_msg=label,
    )
    np.testing.assert_allclose(
        np.asarray(candidate["stress"]),
        np.asarray(reference["stress"]),
        rtol=0,
        atol=_STRESS_TOLERANCE,
        err_msg=label,
    )


def _assert_identical(candidate, reference, label):
    assert candidate["energy"] == reference["energy"], label
    assert candidate["energies"] == reference["energies"], label
    assert candidate["forces"] == reference["forces"], label
    assert candidate["stress"] == reference["stress"], label


@pytest.fixture(scope="module")
def single_layer_path(tmp_path_factory):
    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    directory = tmp_path_factory.mktemp("host-blocked-gemm-single-layer")
    path = directory / "single-layer.json"
    path.write_text(json.dumps(_executable_single_layer_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def two_layer_path(tmp_path_factory):
    from foundation_stage_test_utils import _pipeline_capture_model

    directory = tmp_path_factory.mktemp("host-blocked-gemm-two-layer")
    path = directory / "two-layer.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


def test_default_at_one_worker_keeps_the_blas_product_bitwise(
    single_layer_path, tmp_path
):
    """One worker keeps the whole product, so the default is the BLAS route."""

    reference = _run(
        single_layer_path,
        tmp_path / "off.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
    )
    default = _run(single_layer_path, tmp_path / "default.json")

    assert reference["blocked_selected"] is False
    assert default["blocked_selected"] is False
    _assert_identical(default, reference, "default against off at one worker")


def test_forced_kernel_at_one_worker_matches_blas_within_tolerances(
    single_layer_path, tmp_path
):
    """The forced kernel replaces every plain product at one worker.

    The kernel contracts its multiply-adds and sums each output element in one
    fixed order, so it may differ from BLAS at the last bit and must stay
    within the repository tolerances; identical values are a pass.
    """

    reference = _run(
        single_layer_path,
        tmp_path / "off.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
    )
    forced = _run(
        single_layer_path,
        tmp_path / "on.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "on"},
    )

    assert reference["blocked_selected"] is False
    assert forced["blocked_selected"] is True
    _assert_within_tolerances(forced, reference, "forced kernel against BLAS")


@pytest.mark.parametrize("workers", [2, 4])
def test_default_at_several_workers_matches_blas_and_is_repeatable(
    single_layer_path, tmp_path, workers
):
    """From two workers the default is the blocked kernel.

    Row-block ownership gives every output element one writer, so two default
    runs agree bitwise while both stay within the tolerances of the BLAS route
    the same worker count selects with the kernel off.
    """

    reference = _run(
        single_layer_path,
        tmp_path / f"off-{workers}.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
        threads=workers,
        deterministic=True,
    )
    first = _run(
        single_layer_path,
        tmp_path / f"default-{workers}-a.json",
        threads=workers,
        deterministic=True,
    )
    second = _run(
        single_layer_path,
        tmp_path / f"default-{workers}-b.json",
        threads=workers,
        deterministic=True,
    )

    assert reference["blocked_selected"] is False
    assert first["blocked_selected"] is True
    assert second["blocked_selected"] is True
    _assert_within_tolerances(first, reference, f"default against off at {workers}")
    _assert_identical(first, second, f"two default runs at {workers}")


def test_transposed_weights_keep_the_blas_result_at_one_worker(
    two_layer_path, tmp_path
):
    """The A1 reverse launch is transposed and is never served by the kernel.

    A two-layer model is the only route with a transposed product. Forcing the
    kernel at one worker leaves that launch on the whole-product BLAS path
    while every plain product runs the kernel, so the result is compared with
    the ``off`` result within the tolerances, not bitwise.
    """

    reference = _run(
        two_layer_path,
        tmp_path / "off.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
    )
    forced = _run(
        two_layer_path,
        tmp_path / "on.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "on"},
    )

    assert forced["stage_launch_count"] == 9
    assert reference["blocked_selected"] is False
    assert forced["blocked_selected"] is True
    _assert_within_tolerances(forced, reference, "forced kernel against off, two-layer")


def test_transposed_weights_fall_back_to_the_tile_policy_at_two_workers(
    two_layer_path, tmp_path
):
    """A declined transposed launch takes the policy it would have without the kernel.

    With worker BLAS refused, the route at two workers is the Kokkos tile
    policy, which reads the transposed A1 weight table. The blocked kernel
    serves every plain product and leaves the transposed launch to the tiles,
    so the default result stays within the tolerances of the same worker count
    with the kernel off.
    """

    overrides = {"SYMMETRIX_HOST_WORKER_BLAS": "off"}
    reference = _run(
        two_layer_path,
        tmp_path / "off.json",
        overrides={**overrides, "SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
        threads=2,
    )
    default = _run(
        two_layer_path,
        tmp_path / "default.json",
        overrides=overrides,
        threads=2,
    )

    assert reference["blocked_selected"] is False
    assert default["blocked_selected"] is True
    _assert_within_tolerances(
        default, reference, "default against off, two-layer tile fallback"
    )


def test_invalid_knob_value_names_the_variable(single_layer_path, tmp_path):
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONPATH": str(Path(__file__).resolve().parent),
            "SYMMETRIX_BACKEND": "cpu",
            "SYMMETRIX_JIT_CACHE": str(tmp_path / "jit-cache"),
            "SYMMETRIX_HOST_GEMM_BLOCKED": "maybe",
        }
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER,
            str(single_layer_path),
            str(tmp_path / "invalid.json"),
            "1",
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=1800,
    )

    assert completed.returncode != 0
    assert "SYMMETRIX_HOST_GEMM_BLOCKED" in completed.stderr
    assert "automatic" in completed.stderr


def test_fp64_staged_walk_ignores_forced_on_knob(two_layer_path, tmp_path):
    """The double-precision staged walk never selects the blocked kernel."""

    off = _run(
        two_layer_path,
        tmp_path / "fp64-off.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "off"},
        threads=2,
        dtype="float64",
        deterministic=True,
    )
    forced = _run(
        two_layer_path,
        tmp_path / "fp64-on.json",
        overrides={"SYMMETRIX_HOST_GEMM_BLOCKED": "on"},
        threads=2,
        dtype="float64",
        deterministic=True,
    )
    assert off["blocked_selected"] is False
    assert forced["blocked_selected"] is True
    _assert_identical(forced, off, "FP64 forced on against off at two workers")
