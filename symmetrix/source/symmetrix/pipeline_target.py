"""One derivation of the staged target from the loaded execution environment.

A staged artifact is keyed by the target the loaded device defines, never by
the spelling a caller requests. ``derive_target`` admits the requested spelling
against the loaded CUDA or HIP environment and returns that environment's own
spelling; a request that disagrees with the device is refused by name instead
of keying an artifact the device cannot load. The host target is the one
request no device admission applies to.

The family artifact modules need the environment record itself (their policies
bind the device identity fields and their compilers take the record), so
``target_environment`` returns the admitted spelling together with the record
it came from. Both entries share one admission path, and precision takes no
part in either: a stage target is device identity, not scalar kind.
"""

from __future__ import annotations

from typing import Any

from .pipeline_targets import is_cuda_stage_target

__all__ = ["derive_target", "target_environment"]


def _cuda_runtime_environment(evaluator: Any) -> dict[str, Any]:
    """Return the loaded CUDA runtime record after availability admission."""

    record = getattr(evaluator, "device_cuda_environment", None)
    if callable(record):
        record = record()
    if not isinstance(record, dict) or not record.get("available"):
        raise RuntimeError("Foundation pipeline requires an available CUDA backend.")
    return record


def _hip_runtime_environment(evaluator: Any) -> dict[str, Any]:
    """Return the loaded HIP runtime environment after availability admission."""

    target = getattr(evaluator, "execution_device_execution_environment", None)
    if callable(target):
        target = target()
    if (
        not isinstance(target, dict)
        or not target.get("available")
        or target.get("backend") != "hip"
    ):
        raise RuntimeError("Foundation pipeline requires an available HIP backend.")
    return target


def _compute_capability_code(record: dict[str, Any]) -> int:
    """The integer compute capability a CUDA record carries.

    The record's own code field is authoritative; a runtime that reports only
    the dotted form has it folded here, exactly as the stage policies did
    before this derivation existed.
    """

    capability = record.get("compute_capability_code")
    if capability is None:
        capability = int(str(record.get("compute_capability", "")).replace(".", ""))
    return int(capability)


def target_environment(evaluator: Any, requested: str) -> tuple[str, dict[str, Any]]:
    """Admit ``requested`` and return the environment's spelling and record.

    ``requested`` is the spelling a call site already passes: ``"host"``, a
    CUDA ``sm_<arch>``, or a HIP ``gfx<arch>``. The returned record is the
    runtime environment the spelling was admitted against; the host target
    reports no device environment and returns an empty record.
    """

    if requested == "host":
        return "host", {}
    if is_cuda_stage_target(requested):
        record = _cuda_runtime_environment(evaluator)
        capability = _compute_capability_code(record)
        if f"sm_{capability}" != requested:
            raise ValueError(
                f"pipeline target {requested!r} does not match the device compute "
                f"capability {record.get('compute_capability')!r}"
            )
        return f"sm_{capability}", record
    environment = _hip_runtime_environment(evaluator)
    architecture = environment.get("architecture")
    if architecture != requested:
        raise ValueError(
            f"HIP pipeline target {requested!r} does not match the loaded device "
            f"architecture {architecture!r}"
        )
    return str(architecture), environment


def derive_target(evaluator: Any, requested: str) -> str:
    """Return the active environment's own spelling of ``requested``.

    A host request stays ``"host"``. A CUDA or HIP request is admitted against
    the loaded device and replaced by the spelling that device reports, so a
    caller can pass the target straight into a stage key, a compiler, or a
    lookup option and never key an artifact the device cannot load.
    """

    return target_environment(evaluator, requested)[0]
