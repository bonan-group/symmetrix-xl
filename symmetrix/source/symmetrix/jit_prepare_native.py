"""Native prepare path seam.

The prepare engine is C++ (``jit_process`` / ``jit_host_policy`` /
``jit_artifact_prepare`` / ``jit_stage_cache`` reached through the
``_artifact_prepare``, ``_host_prepare_identity`` and
``_nvrtc_prepare_identity`` bindings); this module is the thin Python seam
that selects the backend, normalizes the few arguments with non-string
marshalling (``CXX``), and resolves the cache root.

What moved native here:

- the host compiler spawn (``posix_spawn``, no shell: jit.py's
  ``subprocess.run`` arm) and the compiler/CPU/host-policy identity probes;
- the NVRTC compile identity (compute capability, target identity, compiler
  record, cuda-module build record, option admission) and the in-process
  compile;
- the cache-key derivation, entry reuse, publication, and quarantine of the
  published artifact.

What deliberately stays Python: the model/build identity the caller already
holds, the stage registry and renderer payloads, the ctypes plumbing that
supplies the device environment, cache-root resolution
(``jit.jit_cache_root``), and the compilation progress UI. Those are inputs to
prepare, not compilation.

``SYMMETRIX_JIT_PREPARE_BACKEND=python`` keeps the pure-Python prepare arm
reachable; the default is ``cpp``.
"""

from __future__ import annotations

import os
import shlex
from typing import Any, Sequence

PREPARE_BACKEND_ENVIRONMENT_VARIABLE = "SYMMETRIX_JIT_PREPARE_BACKEND"
DEFAULT_PREPARE_BACKEND = "cpp"

_ARTIFACT_PREPARE_BINDING = "_artifact_prepare"


def _native() -> Any:
    import symmetrix

    return symmetrix


def prepare_backend(request: str | None = None) -> str:
    """Return the validated prepare backend ("cpp" or "python")."""

    value = (
        os.environ.get(PREPARE_BACKEND_ENVIRONMENT_VARIABLE)
        if request is None
        else request
    )
    selected = (
        (DEFAULT_PREPARE_BACKEND if value is None else str(value)).strip().lower()
    )
    if selected not in ("cpp", "python"):
        raise ValueError(
            f"{PREPARE_BACKEND_ENVIRONMENT_VARIABLE} must be 'cpp' or 'python', "
            f"found {selected!r}"
        )
    return selected


def native_available() -> bool:
    """Whether the loaded extension exposes the native prepare path."""

    try:
        module = _native()
    except Exception:  # noqa: BLE001 - an unusable extension selects Python
        return False
    return hasattr(module, _ARTIFACT_PREPARE_BINDING)


def native_enabled(request: str | None = None) -> bool:
    """Whether prepare runs natively for this call."""

    return prepare_backend(request) == "cpp" and native_available()


def _compiler_arguments(cxx: Any) -> tuple[str | None, list[str] | None]:
    """Split CXX into the form the native resolver accepts.

    ``jit._compiler_argv`` treats a path, a shell-style string, and an argument
    sequence differently: a path is one argv element, a string is shlex-split,
    and a sequence passes through. The binding preserves that distinction by
    taking either the string spelling or an already-split command.
    """

    if cxx is None:
        return None, None
    if isinstance(cxx, os.PathLike):
        return None, [os.fspath(cxx)]
    if isinstance(cxx, str):
        return cxx, None
    if isinstance(cxx, Sequence) and not isinstance(cxx, (bytes, bytearray)):
        return None, [str(part) for part in cxx]
    raise TypeError("CXX must name a compiler command")


def _host_flags_spelling(host_flags: Sequence[str] | str | None) -> str | None:
    """Return the one string spelling the native resolver shlex-splits."""

    if host_flags is None:
        return None
    if isinstance(host_flags, str):
        return host_flags
    return shlex.join(tuple(str(flag) for flag in host_flags))


def prepare_artifact(
    *,
    cache_root: str | os.PathLike[str] | None,
    source: str,
    abi: Any,
    build: Any,
    artifact_name: str,
    compile_kind: str,
    jit_generation_version: int,
    source_content_sha256: str | None = None,
    cxx: Any = None,
    cpu: Any = None,
    cxx_flags: Sequence[str] | None = None,
    host_target: str | None = None,
    host_flags: Sequence[str] | str | None = None,
    host_policy: Any = None,
    compute_capability: Any = None,
    runtime_target: Any = None,
    nvrtc_options: Sequence[str] = (),
    nvrtc_information: Any = None,
    hiprtc_options: Sequence[str] = (),
    hiprtc_information: Any = None,
    compile_timeout: float = 600.0,
    lock_timeout: float = 120.0,
    stale_lock_age: float = 600.0,
    probe_timeout: float = 30.0,
) -> dict[str, Any]:
    """Compile and publish one artifact through the native engine.

    Returns the binding's result mapping (``status``/``cache_key``/paths/
    ``manifest``/``command``/``diagnostics``/``reason``); the caller wraps it
    in ``jit.JitResult`` so the dataclass stays the single public shape.
    ``jit_generation_version`` is the Python constant: the engine refuses to
    publish or reuse anything when it disagrees with the native build.
    """

    from .jit import jit_cache_root

    cxx_text, cxx_command = _compiler_arguments(cxx)
    if host_policy is not None:
        if cxx_flags is not None or host_target is not None or host_flags is not None:
            raise ValueError(
                "host_policy requires cxx_flags=None and no host_target/host_flags"
            )
        policy_payload = {
            "flags": list(host_policy.flags),
            "identity": dict(host_policy.identity),
            "diagnostics": list(host_policy.diagnostics),
        }
    else:
        policy_payload = None
    return dict(
        _native()._artifact_prepare(
            jit_cache_root(cache_root),
            source,
            abi,
            build,
            artifact_name,
            source_content_sha256=source_content_sha256,
            compile_kind=compile_kind,
            cxx=cxx_text,
            cpu=cpu,
            cxx_flags=None if cxx_flags is None else list(cxx_flags),
            cxx_command=cxx_command,
            host_target=host_target,
            host_flags=_host_flags_spelling(host_flags),
            host_policy=policy_payload,
            compute_capability=compute_capability,
            runtime_target=runtime_target,
            nvrtc_options=list(nvrtc_options),
            nvrtc_information=nvrtc_information,
            hiprtc_options=list(hiprtc_options),
            hiprtc_information=hiprtc_information,
            expected_generation_version=int(jit_generation_version),
            compile_timeout=compile_timeout,
            lock_timeout=lock_timeout,
            stale_lock_age=stale_lock_age,
            probe_timeout=probe_timeout,
        )
    )


def stage_symbols(request: dict[str, Any]) -> str:
    """Emit one stage's exported identity symbols through the native engine."""

    return str(_native()._stage_prepare_symbols(request))


def artifact_stages(pipeline: str = "mh1") -> list[str]:
    """Return the native pipeline's closed, ordered artifact membership."""

    return list(_native()._stage_prepare_artifact_stages(pipeline))


__all__ = [
    "artifact_stages",
    "stage_symbols",
    "DEFAULT_PREPARE_BACKEND",
    "PREPARE_BACKEND_ENVIRONMENT_VARIABLE",
    "native_available",
    "native_enabled",
    "prepare_artifact",
    "prepare_backend",
]
