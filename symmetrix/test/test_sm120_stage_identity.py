"""GPU-free regressions for the CUDA stage-identity projection.

The CUDA runtime environment reports diagnostics (device name, driver/runtime
versions, multiprocessor count, warp width) beside the capability identity. The
stage key binds only ``available``/``compute_capability``/
``compute_capability_code``, which is also the record the standalone package
prebuild writes; forwarding the diagnostic fields compiles a duplicate stage
set instead of using the installed package. These tests need no GPU.
"""

from types import SimpleNamespace

from symmetrix.foundation_pipeline_artifact import (
    _cuda_identity_record,
    _foundation_stage_set_policy,
)
from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
from symmetrix.mh1_pipeline_artifact import _mh1_stage_set_policy

IDENTITY = {
    "available": True,
    "compute_capability": "12.0",
    "compute_capability_code": 120,
}
DIAGNOSTICS = {
    "backend": "cuda",
    "device_name": "NVIDIA GeForce RTX 5090",
    "device_ordinal": 0,
    "driver_version": 13030,
    "multiprocessor_count": 170,
    "runtime_version": 13030,
    "warp_width": 32,
}
FULL = {**IDENTITY, **DIAGNOSTICS}


def _evaluator():
    return SimpleNamespace(device_cuda_environment=dict(FULL))


def test_cuda_identity_record_projects_only_key_bearing_fields():
    assert _cuda_identity_record(FULL) == IDENTITY
    assert set(_cuda_identity_record(FULL)) == set(IDENTITY)


def test_foundation_sm120_policy_drops_runtime_diagnostics():
    registry = load_foundation_stage_registry(None)
    policy = _foundation_stage_set_policy(
        _evaluator(),
        {"model_type": "MACE"},
        variants=dict(registry.HOST_STAGE_VARIANTS),
        edge_tile=64,
        registry=registry,
        profile="generic_abi3",
        target="sm_120",
    )
    assert policy["compute_capability"] == IDENTITY


def test_mh1_sm120_policy_drops_runtime_diagnostics():
    policy = _mh1_stage_set_policy(
        {"model_type": "MACE_Nonlinear", "interactions": [{}, {}]},
        variants={},
        source_root=None,
        target="sm_120",
        evaluator=_evaluator(),
    )
    assert policy["compute_capability"] == IDENTITY
