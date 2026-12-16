"""Prepare the polar family's MH-1 artifact outside its artifact-free route.

The polar family declares one whole-model routing, so a calculator builds no
generated artifact for it and ``jit_artifact_path`` stays ``None``.  The MH-1
device loaders still admit the modules the maintained generators publish for
the same contract, so the tests that exercise that admission prepare the
artifact here instead of reading it off a calculator.

Device preparation mirrors ``Symmetrix._configure_jit``'s MH-1 CUDA branch:
``prepare_jit_device_artifact`` serves the MACE, MACEField, and MACELES models
only (``mace_jit_device_artifact.py``), while the MH-1 module is generated
from the model's ``MH1_UVU`` contract.  Host preparation uses the family's
declared artifact adapter, ``prepare_mh1_host_artifact``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from symmetrix.mace_nonlinear_jit_artifact import DEFAULT_NODE_STATE_POLICY

MH1_CUDA_GENERATOR = "symmetrix.jit.mh1-cuda-module-v1"
MH1_CUDA_ARTIFACT_NAME = "execution_mh1_cuda_module"


@dataclass(frozen=True)
class PolarMh1Artifact:
    """A published polar MH-1 artifact and the contract it was built from."""

    artifact_path: Path
    manifest_path: Path
    contract: dict[str, Any]
    projected_contract: dict[str, Any]
    launch_plan: dict[str, Any] | None = None


def install_polar_mh1_contract_identity(evaluator, artifact: PolarMh1Artifact) -> None:
    """Install the model identities the MH-1 device loader validates against.

    ``Symmetrix._configure_jit`` installs both the projected ABI-v3 identity
    and the ABI-v4 contract identity before it prepares a module; a plan is
    admitted only against the same fingerprints.
    """

    projected = artifact.projected_contract
    contract = artifact.contract
    evaluator._set_execution_mh1_contract_identity(
        projected["tag"],
        projected["generation_fingerprint"],
        projected["semantic_fingerprint"],
        projected["structure_fingerprint"],
        projected["interaction_count"],
    )
    evaluator._set_execution_mh1_v4_contract_identity(
        contract["tag"],
        contract["generation_fingerprint"],
        contract["semantic_fingerprint"],
        contract["structure_fingerprint"],
        contract["runtime_layout_fingerprint"],
        contract["interaction_count"],
    )


def _polar_contract(model_path) -> tuple[dict[str, Any], dict[str, Any]]:
    from symmetrix.mace_nonlinear_execution_contract import (
        project_execution_mh1_v3_contract,
    )
    from symmetrix.mace_polar_execution_contract import (
        make_execution_polar_mh1_v4_contract,
    )

    model_data = json.loads(Path(model_path).read_text())
    contract = make_execution_polar_mh1_v4_contract(model_data)
    return contract, project_execution_mh1_v3_contract(contract)


def prepare_polar_mh1_host_artifact(
    model_path, *, precision: str = "float64", cache_root=None
) -> PolarMh1Artifact:
    """Publish the polar model's MH-1 host plugin through its declared adapter."""

    from symmetrix.mace_nonlinear_jit_artifact import prepare_mh1_host_artifact

    contract, projected = _polar_contract(model_path)
    result = prepare_mh1_host_artifact(
        model_path, precision=precision, target="host", cache_root=cache_root
    )
    return PolarMh1Artifact(
        artifact_path=Path(result.artifact_path),
        manifest_path=Path(result.manifest_path),
        contract=contract,
        projected_contract=projected,
    )


def prepare_polar_mh1_cuda_artifact(
    model_path, *, precision: str = "float64", cache_root=None
) -> PolarMh1Artifact:
    """Compile the polar model's MH-1 CUDA module and its published launch plan.

    The returned launch plan is the one the written manifest carries, so a
    caller loads exactly what the artifact publishes.
    """

    import symmetrix
    from symmetrix import mace_nonlinear_jit_codegen as jit_codegen
    from symmetrix.jit import prepare_nvrtc_jit_artifact

    contract, projected = _polar_contract(model_path)
    environment = symmetrix.load_backend()._execution_device_execution_environment()
    compute_capability = int(environment["compute_capability_code"])
    if compute_capability <= 0:
        raise RuntimeError(
            "the native runtime is not initialized: the device environment "
            "reports no compute capability"
        )
    policies = {
        "forward_policy": jit_codegen.resolve_execution_mh1_cuda_forward_policy(
            projected, compute_capability, "auto"
        ),
        "source_policy": jit_codegen.resolve_execution_mh1_cuda_source_policy(
            projected, compute_capability, "auto"
        ),
        "edge_policy": jit_codegen.resolve_execution_mh1_cuda_edge_policy(
            projected, compute_capability, "auto"
        ),
        "node_state_policy": DEFAULT_NODE_STATE_POLICY,
    }
    metadata = jit_codegen.jit_mh1_cuda_plugin_v5_metadata(
        contract, compute_capability, **policies
    )
    source = jit_codegen.render_execution_mh1_cuda_module_v4(
        contract, compute_capability, precision=precision, **policies
    )
    launch_plan = jit_codegen.execution_mh1_cuda_module_v4_launch_plan(
        contract,
        compute_capability,
        precision=precision,
        dense_policy="auto",
        **policies,
    )
    result = prepare_nvrtc_jit_artifact(
        source,
        abi={
            "tag": jit_codegen.MH1_CUDA_MODULE_ABI,
            "version": jit_codegen.MH1_CUDA_MODULE_ABI_VERSION,
        },
        build={
            "generator": MH1_CUDA_GENERATOR,
            "precision": precision,
            "contract": metadata,
            "launch_plan": launch_plan,
        },
        compute_capability=environment,
        cache_root=cache_root,
        artifact_name=MH1_CUDA_ARTIFACT_NAME,
    )
    if (
        not result.available
        or result.artifact_path is None
        or result.manifest_path is None
    ):
        raise RuntimeError(f"the polar MH-1 CUDA module did not build: {result.reason}")
    manifest = json.loads(Path(result.manifest_path).read_text())
    published = manifest["key_inputs"]["build"]["request"]["launch_plan"]
    return PolarMh1Artifact(
        artifact_path=Path(result.artifact_path),
        manifest_path=Path(result.manifest_path),
        contract=contract,
        projected_contract=projected,
        launch_plan=published,
    )


def prepare_polar_mh1_hip_artifact(
    model_path, *, precision: str = "float64", cache_root=None
) -> PolarMh1Artifact:
    """Compile the Polar MH-1 HIP module with the native target's launch plan."""

    import symmetrix
    from symmetrix import mace_nonlinear_jit_codegen as jit_codegen
    from symmetrix.jit import prepare_hiprtc_jit_artifact

    contract, projected = _polar_contract(model_path)
    target = symmetrix.load_backend()._execution_device_execution_environment()
    policy = {"node_state_policy": DEFAULT_NODE_STATE_POLICY}
    metadata = jit_codegen.execution_mh1_hip_module_v4_metadata(
        contract, target, **policy
    )
    source = jit_codegen.render_execution_mh1_hip_module_v4(
        contract, target, precision=precision, **policy
    )
    launch_plan = jit_codegen.execution_mh1_hip_module_v4_launch_plan(
        contract, target, precision=precision, **policy
    )
    result = prepare_hiprtc_jit_artifact(
        source,
        abi={
            "tag": jit_codegen.MH1_HIP_MODULE_ABI,
            "version": jit_codegen.MH1_HIP_MODULE_ABI_VERSION,
        },
        build={
            "generator": "symmetrix.jit.mh1-hip-module-v1",
            "precision": precision,
            "contract": metadata,
            "launch_plan": launch_plan,
        },
        target=target,
        cache_root=cache_root,
        artifact_name="execution_mh1_hip_module",
    )
    if not result.available or not result.artifact_path or not result.manifest_path:
        raise RuntimeError(f"the Polar MH-1 HIP module did not build: {result.reason}")
    manifest = json.loads(Path(result.manifest_path).read_text())
    return PolarMh1Artifact(
        artifact_path=Path(result.artifact_path),
        manifest_path=Path(result.manifest_path),
        contract=contract,
        projected_contract=projected,
        launch_plan=manifest["key_inputs"]["build"]["request"]["launch_plan"],
    )
