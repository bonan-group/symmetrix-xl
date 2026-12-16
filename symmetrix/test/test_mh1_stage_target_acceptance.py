"""MH-1 staged projection follows the loaded CUDA architecture.

``sm_120`` is the reference spelling the comparison class resolves, not the
only admitted CUDA target: the projector gate admits every well-formed
``sm_<major><minor>`` and the compile identity carries the device's own
compute-capability record, so a device that is not ``sm_120`` projects the
same seventeen artifacts keyed to its own architecture.

The contracts asserted here are:

- the gate refuses only a malformed spelling, and refuses it by name;
- the compile-identity branch accepts any CUDA target whose capability record
  is a non-empty object, with no architecture-versus-capability equality
  check the code does not have;
- the device architecture is part of the stage identity, so a non-120 device
  cannot alias the ``sm_120`` reference artifacts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import symmetrix
from test_mh1_pipeline_stages import EXPECTED_ARTIFACT_STAGES, _mh1_policy

TEST_DIRECTORY = Path(__file__).resolve().parent


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


@pytest.fixture(scope="module")
def mh1_model():
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


def _device_policy(model, target, dotted, code):
    """The policy one CUDA device asks the native resolver for."""

    policy = _mh1_policy(model, target=target)
    policy["compute_capability"] = {
        "available": True,
        "compute_capability": dotted,
        "compute_capability_code": code,
    }
    return policy


@pytest.mark.parametrize(
    ("target", "dotted", "code"),
    [("sm_80", "8.0", 80), ("sm_90", "9.0", 90)],
)
def test_projection_accepts_a_non_120_cuda_target(mh1_model, target, dotted, code):
    """The gate and the compile identity both admit a non-reference device."""

    resolution = symmetrix._resolve_mh1_stage_set(
        mh1_model, _device_policy(mh1_model, target, dotted, code)
    )
    assert resolution["target"] == target
    assert resolution["render_count"] == len(EXPECTED_ARTIFACT_STAGES)
    assert [row["stage"] for row in resolution["stages"]] == list(
        EXPECTED_ARTIFACT_STAGES
    )
    # The identity records the device's own capability record, not a fixed
    # reference one; the escape is the C string literal's own quoting.
    capability = '\\"compute_capability\\":\\"' + dotted + '\\"'
    for row in resolution["stages"]:
        assert f'symmetrix_operator_target_v1[] = "{target}"' in row["source"]
        assert capability in row["source"]


def test_non_120_artifacts_are_distinct_from_the_sm_120_reference(mh1_model):
    """The device architecture is part of every stage identity."""

    device = symmetrix._resolve_mh1_stage_set(
        mh1_model, _device_policy(mh1_model, "sm_80", "8.0", 80)
    )
    reference = symmetrix._resolve_mh1_stage_set(
        mh1_model, _mh1_policy(mh1_model, target="sm_120")
    )
    assert {row["stage_key"] for row in device["stages"]}.isdisjoint(
        {row["stage_key"] for row in reference["stages"]}
    )
    # The reference spelling is unchanged, so an sm_120 device keeps its
    # existing artifacts.
    assert all(
        'symmetrix_operator_target_v1[] = "sm_120"' in row["source"]
        for row in reference["stages"]
    )


@pytest.mark.parametrize("target", ["sm_", "sm_x", "12.0", "sm_00"])
def test_projection_refuses_a_malformed_target_by_name(mh1_model, target):
    """Only a well-formed ``sm_<major><minor>`` spelling reaches the projector."""

    with pytest.raises(ValueError, match="unsupported MH1 stage-set target"):
        symmetrix._resolve_mh1_stage_set(
            mh1_model, _mh1_policy(mh1_model, target=target)
        )
