"""Plan and render verified build-tree generated operator artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import stat
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _adapter_path = Path(__file__).with_name("generated_operator_codegen.py")
    _adapter_spec = importlib.util.spec_from_file_location(
        "_symmetrix_generated_operator_build_adapter", _adapter_path
    )
    if _adapter_spec is None or _adapter_spec.loader is None:
        raise ImportError(f"cannot load generated operator adapter {_adapter_path}")
    _adapter = importlib.util.module_from_spec(_adapter_spec)
    _adapter_spec.loader.exec_module(_adapter)
    load_build_source_module = _adapter.load_build_source_module
    generated_r1_metadata = _adapter.generated_r1_metadata
    render_generated_m0_operator = _adapter.render_generated_m0_operator
    render_generated_m1_operator = _adapter.render_generated_m1_operator
    render_generated_r0_operator = _adapter.render_generated_r0_operator
    render_generated_r1_operator = _adapter.render_generated_r1_operator
else:
    from .generated_operator_codegen import (
        generated_r1_metadata,
        load_build_source_module,
        render_generated_m0_operator,
        render_generated_m1_operator,
        render_generated_r0_operator,
        render_generated_r1_operator,
    )


_SOURCE_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MODES = ("off", "r0", "full")
_BACKENDS = ("host", "cuda", "hip")


def _canonical_host_target(target: str) -> str:
    return load_build_source_module("jit").canonical_host_artifact_target(target)


def _canonical_cuda_target(target: str) -> str:
    # The CMake bake passes the nvcc spelling (``sm_120``) while release
    # tooling and wheel descriptors use the selector spelling (``sm120``);
    # artifact identities must not depend on which spelling was used.
    return re.sub(r"\Asm_(\d+)\Z", r"sm\1", target.strip().lower())


def effective_prebuilt_host_target(
    *, declared_target: str, host_arch: str, compile_flags: list[str] | tuple[str, ...]
) -> str:
    """Derive host artifact metadata from the flags used for compilation."""

    jit = load_build_source_module("jit")
    supported_arches = ("native", "x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4")
    if host_arch not in supported_arches:
        raise ValueError(
            "host prebuilt artifacts require SYMMETRIX_HOST_ARCH to be native, "
            "x86-64, x86-64-v2, x86-64-v3, or x86-64-v4"
        )
    declared = jit.canonical_host_artifact_target(declared_target)
    architecture = jit.canonical_host_artifact_target(host_arch)
    if declared != architecture:
        raise ValueError(
            "prebuilt operator target does not match effective host compile target: "
            f"declared {declared_target!r}, SYMMETRIX_HOST_ARCH {host_arch!r}"
        )
    return jit._host_jit_effective_target(
        (*tuple(str(flag) for flag in compile_flags), f"-march={host_arch}")
    )


def _build_modules():
    return (
        load_build_source_module("foundation_operator_manifest"),
        load_build_source_module("generated_operator_version"),
    )


def _catalog_module():
    return load_build_source_module("generated_operator_core")


def _r0_schedule_revision(version, backend: str) -> int:
    return (
        version.R0_HOST_SCHEDULE_REVISION
        if backend == "host"
        else version.R0_DEVICE_SCHEDULE_REVISION
    )


def validate_generated_operator_catalog(catalog):
    """Expose canonical validation through the isolated build adapter."""

    return _catalog_module().validate_generated_operator_catalog(catalog)


def sha256_file(path: Path | str) -> str:
    """Return the canonical fingerprint spelling for one exact build output."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _complete_sha256(value: str, name: str) -> str:
    if _SOURCE_SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a SHA-256 digest")
    return value


def _cpp_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _write_provenance_header(path: Path, provenance: dict[str, Any]) -> None:
    fields = (
        "mode",
        "backend",
        "target",
        "catalog_relative_path",
        "catalog_sha256",
        "source_content_sha256",
        "native_source_content_sha256",
        "compiler_id",
        "compiler_version",
    )
    declarations = [
        f"inline constexpr const char* prebuilt_operator_{field} = "
        f"{_cpp_string(str(provenance[field]))};"
        for field in fields
    ]
    declarations.extend(
        (
            "inline constexpr unsigned long long prebuilt_operator_artifact_count = "
            f"{provenance['artifact_count']}ULL;",
            "inline constexpr unsigned long long prebuilt_operator_installed_bytes = "
            f"{provenance['installed_bytes']}ULL;",
            "inline constexpr double prebuilt_operator_build_duration_seconds = "
            f"{provenance['build_duration_seconds']:.9f};",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#pragma once\n\nnamespace symmetrix::build {\n"
        + "\n".join(f"{declaration}" for declaration in declarations)
        + "\n}\n",
        encoding="utf-8",
    )


def _artifact_build_duration_seconds(
    output_and_start_times: tuple[tuple[int, int], ...],
    *,
    previous_catalog_mtime_ns: int | None,
) -> float:
    """Measure the current build/relink batch, excluding stale artifact starts."""

    selected = [
        (output_mtime_ns, started_ns)
        for output_mtime_ns, started_ns in output_and_start_times
        if previous_catalog_mtime_ns is None
        or output_mtime_ns > previous_catalog_mtime_ns
    ]
    if not selected:
        return 0.0
    intervals = sorted(
        (min(started_ns, output_mtime_ns), output_mtime_ns)
        for output_mtime_ns, started_ns in selected
    )
    current_start, current_finish = intervals[0]
    duration_ns = 0
    for started_ns, finished_ns in intervals[1:]:
        if started_ns <= current_finish:
            current_finish = max(current_finish, finished_ns)
            continue
        duration_ns += current_finish - current_start
        current_start, current_finish = started_ns, finished_ns
    duration_ns += current_finish - current_start
    return duration_ns / 1_000_000_000


def _read_build_start_timestamp(path: Path) -> int:
    try:
        value = int(path.read_text(encoding="ascii").strip())
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(
            f"artifact build start timestamp is invalid: {path}"
        ) from error
    if value < 0:
        raise ValueError(f"artifact build start timestamp is invalid: {path}")
    return value


def write_build_start_timestamp(
    output: Path | str, *, preserve_if_newer_than: Path | str | None = None
) -> None:
    """Record a build start, preserving a newer generation-stage timestamp."""

    output = Path(output)
    reference = (
        Path(preserve_if_newer_than) if preserve_if_newer_than is not None else None
    )
    if (
        reference is not None
        and reference.is_file()
        and output.is_file()
        and output.stat().st_mtime_ns > reference.stat().st_mtime_ns
    ):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"{time.time_ns()}\n", encoding="ascii")


def write_installed_operator_catalog(
    *,
    artifacts: list[tuple[Path | str, ...]],
    catalog_path: Path | str,
    header_path: Path | str,
    mode: str,
    backend: str,
    target: str,
    source_content_sha256: str,
    native_source_content_sha256: str,
    compiler_id: str,
    compiler_version: str,
) -> dict[str, Any]:
    """Create a canonical installed catalog from exact compiled outputs."""

    if mode not in ("off", "r0", "full"):
        raise ValueError("installed artifact mode must be 'off', 'r0', or 'full'")
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}")
    if not target:
        raise ValueError("target must not be empty")
    if backend == "host":
        target = _canonical_host_target(target)
    elif backend == "cuda":
        target = _canonical_cuda_target(target)
    source_content_sha256 = _complete_sha256(
        source_content_sha256, "source_content_sha256"
    )
    native_source_content_sha256 = _complete_sha256(
        native_source_content_sha256, "native_source_content_sha256"
    )
    if not compiler_id or not compiler_version:
        raise ValueError("compiler identity must be complete")
    core = _catalog_module()
    entries = []
    binary_bytes = 0
    output_and_start_times = []
    catalog_path = Path(catalog_path)
    previous_catalog_mtime_ns = (
        catalog_path.stat().st_mtime_ns if catalog_path.is_file() else None
    )
    for artifact_values in artifacts:
        if len(artifact_values) != 4:
            raise ValueError("artifact record must contain 4 values")
        metadata_value, binary_value, installed_relative_path, started_value = (
            artifact_values
        )
        # Reject unsafe paths before opening caller-controlled metadata so path
        # diagnostics remain precise and no absolute build path can leak out.
        installed_relative_path = core._installed_relative_path(installed_relative_path)
        metadata_path = Path(metadata_value)
        binary_path = Path(binary_value)
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"cannot read artifact metadata {metadata_path}: {error}"
            ) from error
        if not binary_path.is_file():
            raise ValueError(f"compiled artifact is unavailable: {binary_path}")
        output_and_start_times.append(
            (
                binary_path.stat().st_mtime_ns,
                _read_build_start_timestamp(Path(started_value)),
            )
        )
        identity = metadata.get("generated_identity")
        if not isinstance(identity, dict):
            raise ValueError(
                f"artifact metadata has no generated identity: {metadata_path}"
            )
        if identity.get("backend") != backend or identity.get("target") != target:
            raise ValueError(
                "artifact metadata backend target does not match the catalog"
            )
        build = metadata.get("build_provenance")
        if not isinstance(build, dict):
            raise ValueError(
                f"artifact metadata has no build provenance: {metadata_path}"
            )
        if (
            build.get("source_content_sha256") != source_content_sha256
            or build.get("compiler_id") != compiler_id
            or build.get("compiler_version") != compiler_version
            or (
                identity.get("operator") == "R0"
                and "floating_point_policy" in identity
                and build.get("floating_point_policy")
                != identity.get("floating_point_policy")
            )
        ):
            raise ValueError(
                "artifact metadata build provenance does not match the catalog"
            )
        entry = {
            "operator": metadata.get("operator"),
            "identity": identity,
            "binary_format": metadata.get("binary_format"),
            "installed_relative_path": installed_relative_path,
            "checksum": sha256_file(binary_path),
            "abi": {
                "tag": metadata.get("schema"),
                "version": metadata.get("abi_version"),
            },
            "capabilities": metadata.get("capabilities"),
            "build_provenance": {
                "source_content_sha256": "sha256:" + source_content_sha256,
                "compiler_id": compiler_id,
                "compiler_version": compiler_version,
                **(
                    {"floating_point_policy": identity["floating_point_policy"]}
                    if "floating_point_policy" in identity
                    else {}
                ),
            },
        }
        entries.append(entry)
        binary_bytes += binary_path.stat().st_size

    catalog = core.generated_operator_catalog(entries)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    duration = _artifact_build_duration_seconds(
        tuple(output_and_start_times),
        previous_catalog_mtime_ns=previous_catalog_mtime_ns,
    )
    provenance = {
        "mode": mode,
        "backend": backend,
        "target": target,
        "catalog_relative_path": "_operator_artifacts/catalog.json",
        "catalog_sha256": sha256_file(catalog_path).removeprefix("sha256:"),
        "artifact_count": len(catalog["artifacts"]),
        "installed_bytes": binary_bytes + catalog_path.stat().st_size,
        "source_content_sha256": source_content_sha256,
        "native_source_content_sha256": native_source_content_sha256,
        "compiler_id": compiler_id,
        "compiler_version": compiler_version,
        "build_duration_seconds": duration,
    }
    _write_provenance_header(Path(header_path), provenance)
    return provenance


_CANONICAL_MODEL_IDENTITY_SCHEMA = "symmetrix.canonical-model-identity/1"
_CANONICAL_MODEL_PRECISIONS = ("float32", "float64")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"canonical model JSON repeats key {key!r}")
        result[key] = value
    return result


def _read_canonical_model_json(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid canonical model JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"canonical model JSON {path} must contain an object")  # noqa: TRY004
    return value


def _confined_canonical_model_path(root: Path, relative: str, model_id: str) -> Path:
    """Resolve one manifest-confined regular JSON file under ``root``."""

    unresolved = root.joinpath(*Path(relative).parts)
    try:
        resolved = unresolved.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(
            f"canonical model JSON {relative!r} for {model_id!r} is missing: {error}"
        ) from error
    if not resolved.is_relative_to(root):
        raise ValueError(
            f"canonical model JSON {relative!r} for {model_id!r} escapes the "
            f"canonical JSON root {root}"
        )
    try:
        mode = resolved.stat().st_mode
    except OSError as error:
        raise ValueError(
            f"canonical model JSON {relative!r} for {model_id!r} is missing: {error}"
        ) from error
    if not stat.S_ISREG(mode):
        raise ValueError(
            f"canonical model JSON {relative!r} for {model_id!r} is not a regular file"
        )
    return resolved


def _canonical_model_identity_sha256(row: dict[str, Any]) -> str:
    payload = {
        "schema": _CANONICAL_MODEL_IDENTITY_SCHEMA,
        "model_type": row["model_type"],
        "pipeline": row["pipeline"],
        "artifact_mode": row["artifact_mode"],
        "model_json_sha256": row["model_json_sha256"],
        "atomic_numbers": list(row["atomic_numbers"]),
        "expansion": row["expansion"],
    }
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _validate_canonical_model_data(
    *, entry: dict[str, Any], model_id: str, data: dict[str, Any]
) -> None:
    model_type = data.get("model_type")
    if model_type != entry["model_type"]:
        raise ValueError(
            f"canonical model JSON for {model_id!r} declares model type "
            f"{model_type!r}, expected {entry['model_type']!r}"
        )
    if "pipeline" in data and data["pipeline"] != entry["pipeline"]:
        raise ValueError(
            f"canonical model JSON for {model_id!r} declares pipeline "
            f"{data['pipeline']!r}, expected {entry['pipeline']!r}"
        )
    atomic_numbers = data.get("atomic_numbers")
    if atomic_numbers != entry["atomic_numbers"]:
        raise ValueError(
            f"canonical model JSON for {model_id!r} does not carry the pinned "
            "training atomic_numbers element set"
        )
    if data.get("num_elements", len(entry["atomic_numbers"])) != len(
        entry["atomic_numbers"]
    ):
        raise ValueError(
            f"canonical model JSON for {model_id!r} expansion mode "
            f"{entry['expansion']!r} disagrees with num_elements"
        )
    foundation = data.get("foundation_pipeline")
    if foundation is not None:
        if not isinstance(foundation, Mapping):
            raise ValueError(  # noqa: TRY004
                f"canonical model JSON for {model_id!r} foundation_pipeline "
                "must be an object"
            )
        if foundation.get("atomic_numbers") != entry["atomic_numbers"]:
            raise ValueError(
                f"canonical model JSON for {model_id!r} foundation pipeline "
                "element set disagrees with the pinned training elements"
            )


def _canonical_model_selection(
    manifest: dict[str, Any], models: list[str] | tuple[str, ...] | None
) -> list[dict[str, Any]]:
    candidates = {
        model["id"]: model for model in manifest["models"] if "prebuilt" in model
    }
    aliases = {alias["id"]: alias["target"] for alias in manifest["aliases"]}
    if models is None:
        return [candidates[key] for key in sorted(candidates)]
    selected: dict[str, dict[str, Any]] = {}
    for name in models:
        if name in aliases:
            target = aliases[name]
            if target in selected:
                raise ValueError(f"duplicate alias {name!r} selects {target!r}")
            selected[target] = candidates[target]
            continue
        if name not in candidates:
            raise ValueError(
                f"canonical model input {name!r} is neither a prebuilt model nor "
                "an alias"
            )
        if name in selected:
            raise ValueError(f"duplicate prebuilt model input {name!r}")
        selected[name] = candidates[name]
    return [selected[key] for key in sorted(selected)]


def resolve_canonical_model_inputs(
    *,
    manifest_path: Path | str,
    canonical_json_root: Path | str,
    backend: str,
    target: str,
    precisions: list[str] | tuple[str, ...] = _CANONICAL_MODEL_PRECISIONS,
    models: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Resolve verified, manifest-confined canonical model JSON rows.

    Every selected model row must name a regular JSON file below
    ``canonical_json_root`` whose complete SHA-256 equals the manifest pin and
    whose model type, pipeline, full training element set, and expansion mode
    agree with that row. All checks run before compilation; no network or
    runtime import is performed.
    """

    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}")
    if not target:
        raise ValueError("target must not be empty")
    if backend == "host":
        target = _canonical_host_target(target)
    if isinstance(precisions, (str, bytes)):
        raise ValueError(  # noqa: TRY004
            "precisions must be an iterable of precision names"
        )
    precision_values = sorted(set(precisions))
    if not precision_values:
        raise ValueError("precisions must not be empty")
    for precision in precision_values:
        if precision not in _CANONICAL_MODEL_PRECISIONS:
            raise ValueError(f"unsupported canonical model precision {precision!r}")

    root = Path(canonical_json_root).expanduser()
    try:
        root = root.resolve(strict=True)
    except OSError as error:
        raise ValueError(
            f"canonical JSON root {canonical_json_root} is unavailable: {error}"
        ) from error
    if not root.is_dir():
        raise ValueError(f"canonical JSON root {root} is not a directory")

    foundation, _ = _build_modules()
    manifest = foundation.load_foundation_operator_manifest(manifest_path)
    selected = _canonical_model_selection(manifest, models)
    rows: list[dict[str, Any]] = []
    claimed: dict[Path, str] = {}
    for model in selected:
        entry = model["prebuilt"]
        relative = entry["model_json"]
        resolved = _confined_canonical_model_path(root, relative, model["id"])
        previous = claimed.setdefault(resolved, model["id"])
        if previous != model["id"]:
            raise ValueError(
                f"canonical model JSON {relative!r} for {model['id']!r} resolves to "
                f"the same file as {previous!r}"
            )
        digest = "sha256:" + hashlib.sha256(resolved.read_bytes()).hexdigest()
        if digest != entry["model_json_sha256"]:
            raise ValueError(
                f"canonical model JSON {relative!r} for {model['id']!r} hashes to "
                f"{digest}, expected {entry['model_json_sha256']}"
            )
        data = _read_canonical_model_json(
            resolved, f"canonical model JSON {relative!r}"
        )
        _validate_canonical_model_data(entry=entry, model_id=model["id"], data=data)
        identity = _canonical_model_identity_sha256(entry)
        for precision in precision_values:
            rows.append(
                {
                    "id": model["id"],
                    "model_type": entry["model_type"],
                    "pipeline": entry["pipeline"],
                    "artifact_mode": entry["artifact_mode"],
                    "target": target,
                    "precision": precision,
                    "model_json": relative,
                    "model_json_sha256": entry["model_json_sha256"],
                    "atomic_numbers": list(entry["atomic_numbers"]),
                    "expansion": entry["expansion"],
                    "model_identity_sha256": identity,
                    "bundle_ids": [model["bundle"]],
                }
            )
    rows.sort(key=lambda row: (row["id"], row["precision"]))
    return rows


def plan_foundation_operator_artifacts(
    *,
    manifest_path: Path | str,
    mode: str,
    backend: str,
    target: str,
    source_content_sha256: str,
    floating_point_policy: str | None = None,
) -> dict[str, Any]:
    """Return the deterministic build plan for one qualified target."""

    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}")
    if mode == "off":
        plan: dict[str, Any] = {
            "mode": "off",
            "artifacts": [],
        }
        return plan
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}")
    if not target:
        raise ValueError("target must not be empty")
    if backend == "host":
        target = _canonical_host_target(target)
    elif backend == "cuda":
        target = _canonical_cuda_target(target)
    if _SOURCE_SHA256.fullmatch(source_content_sha256) is None:
        raise ValueError("source_content_sha256 must be a SHA-256 digest")

    foundation, version = _build_modules()
    manifest = foundation.load_foundation_operator_manifest(manifest_path)
    schedule = "host-owner" if backend == "host" else "receiver-edge16"
    r0_requests = foundation.foundation_r0_artifact_inputs(
        manifest,
        generation_revision=version.JIT_GENERATION_VERSION,
        compatibility_version=2,
        backend=backend,
        target=target,
        precisions=("float32", "float64"),
        schedule=schedule,
        schedule_revision=_r0_schedule_revision(version, backend),
        floating_point_policy=floating_point_policy,
    )
    binary_format = {
        "host": "shared-library",
        "cuda": "cubin",
        "hip": "code-object",
    }[backend]
    extension = {"host": "cpp", "cuda": "cu", "hip": "hip"}[backend]
    requests: list[tuple[str, dict[str, Any]]] = (
        [("R0", request) for request in r0_requests] if mode != "off" else []
    )
    if mode == "full":
        m0_requests = foundation.foundation_m0_artifact_inputs(
            manifest,
            generation_revision=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precisions=("float32", "float64"),
        )
        requests.extend(("M0", request) for request in m0_requests)
        m1_requests = foundation.foundation_m1_artifact_inputs(
            manifest,
            generation_revision=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precisions=("float32", "float64"),
        )
        requests.extend(("M1", request) for request in m1_requests)
        r1_requests: dict[str, dict[str, Any]] = {}
        for bundle in manifest["bundles"]:
            contract = bundle["operators"]["R1"]["contract"]
            for precision in ("float32", "float64"):
                metadata = generated_r1_metadata(
                    contract,
                    backend=backend,
                    target=target,
                    precision=precision,
                )
                identity = metadata["generated_identity"]
                request = r1_requests.setdefault(
                    identity["artifact_id"],
                    {"identity": identity, "contract": contract, "bundle_ids": set()},
                )
                request["bundle_ids"].add(bundle["id"])
        requests.extend(
            (
                "R1",
                {
                    **r1_requests[key],
                    "bundle_ids": sorted(r1_requests[key]["bundle_ids"]),
                },
            )
            for key in sorted(r1_requests)
        )

    artifacts = []
    for operator, request in requests:
        identity = request["identity"]
        precision = identity["precision"]
        input_ids = request.get("artifact_input_ids", ())
        input_id = input_ids[0] if input_ids else None
        bundle_ids = request["bundle_ids"]
        stem_owner = input_id or bundle_ids[0]
        stem = (
            f"{stem_owner}-{precision}"
            if operator == "R0"
            else f"{operator.lower()}-{stem_owner}-{precision}"
        )
        artifacts.append(
            {
                "artifact_id": identity["artifact_id"],
                "artifact_input_id": input_id,
                "backend": backend,
                "binary_format": binary_format,
                "bundle_ids": bundle_ids,
                "channels": identity.get("channels"),
                "operator": operator,
                "precision": precision,
                "schedule": identity["schedule"],
                "source_extension": extension,
                "stem": stem,
                "target": target,
            }
        )
    artifacts.sort(key=lambda value: value["stem"])
    for index, artifact in enumerate(artifacts):
        # Two dependency lanes bound artifact compilation without starting a
        # nested worker pool, so the outer build tool retains job ownership.
        artifact["build_lane"] = index % 2
    result: dict[str, Any] = {
        "mode": mode,
        "artifacts": artifacts,
    }
    return result


def _foundation_requests(
    *,
    manifest: dict[str, Any],
    backend: str,
    target: str,
    precision: str,
    floating_point_policy: str | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    if backend == "host":
        target = _canonical_host_target(target)
    elif backend == "cuda":
        target = _canonical_cuda_target(target)
    foundation, version = _build_modules()
    r0_schedule = "host-owner" if backend == "host" else "receiver-edge16"
    requests: list[tuple[str, dict[str, Any]]] = [
        ("R0", request)
        for request in foundation.foundation_r0_artifact_inputs(
            manifest,
            generation_revision=version.JIT_GENERATION_VERSION,
            compatibility_version=2,
            backend=backend,
            target=target,
            precisions=(precision,),
            schedule=r0_schedule,
            schedule_revision=_r0_schedule_revision(version, backend),
            floating_point_policy=floating_point_policy,
        )
    ]
    requests.extend(
        ("M0", request)
        for request in foundation.foundation_m0_artifact_inputs(
            manifest,
            generation_revision=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precisions=(precision,),
        )
    )
    requests.extend(
        ("M1", request)
        for request in foundation.foundation_m1_artifact_inputs(
            manifest,
            generation_revision=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precisions=(precision,),
        )
    )
    for bundle in manifest["bundles"]:
        contract = bundle["operators"]["R1"]["contract"]
        metadata = generated_r1_metadata(
            contract, backend=backend, target=target, precision=precision
        )
        requests.append(
            (
                "R1",
                {
                    "identity": metadata["generated_identity"],
                    "contract": contract,
                    "bundle_ids": [bundle["id"]],
                },
            )
        )
    return requests


def render_foundation_operator_artifact(
    *,
    manifest_path: Path | str,
    operator: str,
    artifact_id: str,
    backend: str,
    target: str,
    precision: str,
    source_content_sha256: str,
    compiler_id: str,
    compiler_version: str,
    source_path: Path | str,
    metadata_path: Path | str,
    floating_point_policy: str | None = None,
) -> None:
    """Render one exact verified R1, R0, or M0 artifact."""

    if backend == "host":
        target = _canonical_host_target(target)
    elif backend == "cuda":
        target = _canonical_cuda_target(target)
    foundation, version = _build_modules()
    manifest = foundation.load_foundation_operator_manifest(manifest_path)
    selected = next(
        (
            request
            for request_operator, request in _foundation_requests(
                manifest=manifest,
                backend=backend,
                target=target,
                precision=precision,
                floating_point_policy=floating_point_policy,
            )
            if request_operator == operator
            and request["identity"]["artifact_id"] == artifact_id
        ),
        None,
    )
    if selected is None:
        raise ValueError(
            f"the production manifest has no {operator} artifact {artifact_id}"
        )
    if operator == "R0":
        source, metadata = render_generated_r0_operator(
            selected["contract"],
            generation_version=version.JIT_GENERATION_VERSION,
            source_content_sha256=source_content_sha256,
            backend=backend,
            target=target,
            precision=precision,
            schedule=selected["identity"]["schedule"],
            floating_point_policy=selected["identity"]["floating_point_policy"],
        )
    elif operator == "M0":
        source, metadata = render_generated_m0_operator(
            selected["contract"],
            generation_version=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precision=precision,
            schedule=selected["identity"]["schedule"],
        )
    elif operator == "M1":
        source, metadata = render_generated_m1_operator(
            selected["contract"],
            generation_version=version.JIT_GENERATION_VERSION,
            backend=backend,
            target=target,
            precision=precision,
            schedule=selected["identity"]["schedule"],
        )
    elif operator == "R1":
        source, metadata = render_generated_r1_operator(
            selected["contract"],
            backend=backend,
            target=target,
            precision=precision,
        )
    else:
        raise ValueError("operator must be R1, R0, M0, or M1")
    if metadata["generated_identity"] != selected["identity"]:
        raise RuntimeError("planned and rendered artifact identities disagree")
    metadata = {
        **metadata,
        "artifact_input_ids": selected.get("artifact_input_ids", []),
        "bundle_ids": selected["bundle_ids"],
        "binary_format": {
            "host": "shared-library",
            "cuda": "cubin",
            "hip": "code-object",
        }[backend],
        "build_provenance": {
            "source_content_sha256": source_content_sha256,
            "compiler_id": compiler_id,
            "compiler_version": compiler_version,
            **(
                {"floating_point_policy": selected["identity"]["floating_point_policy"]}
                if operator == "R0"
                else {}
            ),
        },
    }
    source_path = Path(source_path)
    metadata_path = Path(metadata_path)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding="utf-8")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def render_foundation_r0_artifact(
    *,
    manifest_path: Path | str,
    artifact_input_id: str,
    backend: str,
    target: str,
    precision: str,
    source_content_sha256: str,
    compiler_id: str,
    compiler_version: str,
    source_path: Path | str,
    metadata_path: Path | str,
    floating_point_policy: str | None = None,
) -> None:
    """Render one exact verified R0 source and its build metadata."""

    if backend == "host":
        target = _canonical_host_target(target)
    elif backend == "cuda":
        target = _canonical_cuda_target(target)

    plan = plan_foundation_operator_artifacts(
        manifest_path=manifest_path,
        mode="r0",
        backend=backend,
        target=target,
        source_content_sha256=source_content_sha256,
        floating_point_policy=floating_point_policy,
    )
    selected = next(
        (
            artifact
            for artifact in plan["artifacts"]
            if artifact["artifact_input_id"] == artifact_input_id
            and artifact["precision"] == precision
        ),
        None,
    )
    if selected is None:
        raise ValueError(
            f"the production manifest has no {artifact_input_id}/{precision} R0 input"
        )
    foundation, version = _build_modules()
    manifest = foundation.load_foundation_operator_manifest(manifest_path)
    requests = foundation.foundation_r0_artifact_inputs(
        manifest,
        generation_revision=version.JIT_GENERATION_VERSION,
        compatibility_version=2,
        backend=backend,
        target=target,
        precisions=(precision,),
        schedule=selected["schedule"],
        schedule_revision=_r0_schedule_revision(version, backend),
        floating_point_policy=floating_point_policy,
    )
    request = next(
        value for value in requests if artifact_input_id in value["artifact_input_ids"]
    )
    source, metadata = render_generated_r0_operator(
        request["contract"],
        generation_version=version.JIT_GENERATION_VERSION,
        source_content_sha256=source_content_sha256,
        backend=backend,
        target=target,
        precision=precision,
        schedule=selected["schedule"],
        floating_point_policy=request["identity"]["floating_point_policy"],
    )
    if metadata["artifact_id"] != selected["artifact_id"]:
        raise RuntimeError("planned and rendered artifact identities disagree")
    metadata = {
        **metadata,
        "artifact_input_ids": request["artifact_input_ids"],
        "bundle_ids": request["bundle_ids"],
        "binary_format": selected["binary_format"],
        "build_provenance": {
            "source_content_sha256": source_content_sha256,
            "compiler_id": compiler_id,
            "compiler_version": compiler_version,
            "floating_point_policy": request["identity"]["floating_point_policy"],
        },
    }
    source_path = Path(source_path)
    metadata_path = Path(metadata_path)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding="utf-8")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    render = commands.add_parser("render")
    for command in (plan, render):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--backend", choices=_BACKENDS, required=True)
        command.add_argument("--target", required=True)
        command.add_argument("--source-content-sha256", required=True)
        command.add_argument(
            "--floating-point-policy", choices=("strict", "fast", "cuda-fast-math")
        )
    plan.add_argument("--mode", choices=_MODES, required=True)
    plan.add_argument("--output", type=Path, required=True)
    model_inputs = commands.add_parser("model-inputs")
    model_inputs.add_argument("--manifest", type=Path, required=True)
    model_inputs.add_argument("--canonical-json-root", type=Path, required=True)
    model_inputs.add_argument("--backend", choices=_BACKENDS, required=True)
    model_inputs.add_argument("--target", required=True)
    model_inputs.add_argument(
        "--precision",
        action="append",
        choices=_CANONICAL_MODEL_PRECISIONS,
        required=True,
    )
    model_inputs.add_argument("--model", action="append", default=[])
    model_inputs.add_argument("--output", type=Path, required=True)
    render.add_argument("--operator", choices=("R1", "R0", "M0", "M1"), default="R0")
    render.add_argument("--artifact-id")
    render.add_argument("--artifact-input-id")
    render.add_argument("--precision", choices=("float32", "float64"), required=True)
    render.add_argument("--compiler-id", required=True)
    render.add_argument("--compiler-version", required=True)
    render.add_argument("--source", type=Path, required=True)
    render.add_argument("--metadata", type=Path, required=True)
    catalog = commands.add_parser("catalog")
    catalog.add_argument(
        "--artifact",
        nargs="+",
        action="append",
        metavar="ARTIFACT_FIELD",
        required=True,
    )
    catalog.add_argument("--mode", choices=("off", "r0", "full"), required=True)
    catalog.add_argument("--backend", choices=_BACKENDS, required=True)
    catalog.add_argument("--target", required=True)
    catalog.add_argument("--source-content-sha256", required=True)
    catalog.add_argument("--native-source-content-sha256", required=True)
    catalog.add_argument("--compiler-id", required=True)
    catalog.add_argument("--compiler-version", required=True)
    catalog.add_argument("--output", type=Path, required=True)
    catalog.add_argument("--header", type=Path, required=True)
    timestamp = commands.add_parser("timestamp")
    timestamp.add_argument("--output", type=Path, required=True)
    timestamp.add_argument("--preserve-if-newer-than", type=Path)
    host_target = commands.add_parser("host-target")
    host_target.add_argument("--declared-target", required=True)
    host_target.add_argument("--host-arch", required=True)
    host_target.add_argument("--flag", action="append", default=[])
    host_target.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "plan":
        value = plan_foundation_operator_artifacts(
            manifest_path=args.manifest,
            mode=args.mode,
            backend=args.backend,
            target=args.target,
            source_content_sha256=args.source_content_sha256,
            floating_point_policy=args.floating_point_policy,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    elif args.command == "model-inputs":
        value = resolve_canonical_model_inputs(
            manifest_path=args.manifest,
            canonical_json_root=args.canonical_json_root,
            backend=args.backend,
            target=args.target,
            precisions=tuple(args.precision),
            models=tuple(args.model) or None,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    elif args.command == "render":
        common = {
            "manifest_path": args.manifest,
            "backend": args.backend,
            "target": args.target,
            "precision": args.precision,
            "source_content_sha256": args.source_content_sha256,
            "compiler_id": args.compiler_id,
            "compiler_version": args.compiler_version,
            "source_path": args.source,
            "metadata_path": args.metadata,
            "floating_point_policy": args.floating_point_policy,
        }
        if args.artifact_id:
            render_foundation_operator_artifact(
                **common, operator=args.operator, artifact_id=args.artifact_id
            )
        elif args.operator == "R0" and args.artifact_input_id:
            render_foundation_r0_artifact(
                **common, artifact_input_id=args.artifact_input_id
            )
        else:
            raise ValueError("render requires --artifact-id")
    elif args.command == "catalog":
        write_installed_operator_catalog(
            artifacts=[
                tuple(
                    Path(value) if index in (0, 1, 3, 4) else value
                    for index, value in enumerate(record)
                )
                for record in args.artifact
            ],
            catalog_path=args.output,
            header_path=args.header,
            mode=args.mode,
            backend=args.backend,
            target=args.target,
            source_content_sha256=args.source_content_sha256,
            native_source_content_sha256=args.native_source_content_sha256,
            compiler_id=args.compiler_id,
            compiler_version=args.compiler_version,
        )
    elif args.command == "timestamp":
        write_build_start_timestamp(
            args.output, preserve_if_newer_than=args.preserve_if_newer_than
        )
    else:
        target = effective_prebuilt_host_target(
            declared_target=args.declared_target,
            host_arch=args.host_arch,
            compile_flags=args.flag,
        )
        args.output.write_text(target + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "main",
    "plan_foundation_operator_artifacts",
    "render_foundation_operator_artifact",
    "render_foundation_r0_artifact",
    "resolve_canonical_model_inputs",
    "sha256_file",
    "validate_generated_operator_catalog",
    "write_build_start_timestamp",
    "write_installed_operator_catalog",
]
