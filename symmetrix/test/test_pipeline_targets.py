"""One derivation of the staged target from the loaded execution environment.

`pipeline_target.derive_target` admits the spelling a caller requests and
returns the active environment's own spelling, or refuses by name. These gates
pin the host/CUDA/HIP arms and the admission refusals the family artifact
modules used to carry in three private helpers of their own.
"""

import pytest

from symmetrix.pipeline_target import derive_target
from symmetrix.pipeline_targets import is_cuda_stage_target


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("sm_120", True),
        ("sm_80", True),
        ("sm_90", True),
        ("sm_100", True),
        ("host", False),
        ("gfx1151", False),
        ("sm_8", False),
        ("sm_", False),
        ("sm_ab", False),
        ("compute_80", False),
        ("SM_80", False),
        ("", False),
        (None, False),
        (120, False),
    ],
)
def test_cuda_stage_target_classification(target, expected):
    assert is_cuda_stage_target(target) is expected


class _FakeCudaDevice:
    """A fake evaluator reporting one CUDA runtime environment record."""

    def __init__(self, code, dotted, *, available=True, with_code=True):
        self._record = {"available": available, "compute_capability": dotted}
        if with_code:
            self._record["compute_capability_code"] = code

    def device_cuda_environment(self):
        return dict(self._record)


class _FakeHipDevice:
    """A fake evaluator reporting one HIP runtime environment record."""

    def __init__(self, architecture, *, available=True, backend="hip"):
        self._environment = {
            "available": available,
            "backend": backend,
            "architecture": architecture,
        }

    def execution_device_execution_environment(self):
        return dict(self._environment)


def test_a_host_request_returns_host_without_querying_a_device():
    assert derive_target(object(), "host") == "host"


@pytest.mark.parametrize(
    ("code", "dotted", "expected"),
    [(120, "12.0", "sm_120"), (90, "9.0", "sm_90"), (80, "8.0", "sm_80")],
)
def test_a_cuda_request_returns_the_device_own_capability(code, dotted, expected):
    assert derive_target(_FakeCudaDevice(code, dotted), expected) == expected


def test_a_cuda_request_falls_back_to_the_dotted_capability():
    device = _FakeCudaDevice(90, "9.0", with_code=False)
    assert derive_target(device, "sm_90") == "sm_90"


def test_a_cuda_request_requires_an_available_device():
    with pytest.raises(RuntimeError, match="available CUDA backend"):
        derive_target(_FakeCudaDevice(120, "12.0", available=False), "sm_120")


def test_a_cuda_request_refuses_a_target_the_device_is_not():
    with pytest.raises(ValueError, match="does not match the device compute"):
        derive_target(_FakeCudaDevice(120, "12.0"), "sm_80")


def test_a_hip_request_returns_the_loaded_device_architecture():
    assert derive_target(_FakeHipDevice("gfx1151"), "gfx1151") == "gfx1151"


def test_a_hip_request_requires_an_available_hip_backend():
    with pytest.raises(RuntimeError, match="available HIP backend"):
        derive_target(_FakeHipDevice("gfx1151", available=False), "gfx1151")
    with pytest.raises(RuntimeError, match="available HIP backend"):
        derive_target(_FakeHipDevice("gfx1151", backend="cuda"), "gfx1151")


def test_a_hip_request_refuses_a_target_the_device_is_not():
    with pytest.raises(ValueError, match="HIP pipeline target"):
        derive_target(_FakeHipDevice("gfx1151"), "gfx1100")
