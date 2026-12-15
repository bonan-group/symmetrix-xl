"""Backend and artifact setup shared by native evaluator tests."""

import pytest
from symmetrix import prepare_jit_device_artifact, prepare_jit_host_artifact
from symmetrix import symmetrix as native_symmetrix


def require_cuda_backend():
    try:
        if not native_symmetrix._kokkos_is_initialized():
            native_symmetrix._init_kokkos()
    except RuntimeError as error:
        pytest.skip(f"CUDA runtime is unavailable: {error}")
    if native_symmetrix._kokkos_default_execution_space() != "Cuda":
        pytest.skip("CUDA qualification requires the CUDA backend")


def load_direct_artifact(evaluator, model_path, dtype="float64"):
    """Prepare and load the generated plugin a direct evaluator needs."""

    execution_space = native_symmetrix._kokkos_default_execution_space()
    if execution_space in ("OpenMP", "Serial"):
        artifact = prepare_jit_host_artifact(model_path, precision=dtype)
        evaluator._load_jit_host_plugin(str(artifact.artifact_path))
    elif execution_space in ("Cuda", "HIP"):
        backend = execution_space.lower()
        artifact = prepare_jit_device_artifact(
            model_path, precision=dtype, backend=backend
        )
        loader = getattr(evaluator, f"_load_jit_{backend}_plugin")
        if backend == "cuda":
            loader(
                str(artifact.artifact_path),
                artifact.edge_policy["persistent_blocks_per_compute_unit"],
            )
        else:
            loader(str(artifact.artifact_path))
    evaluator.set_streamed_edges("direct")
