"""Installed source-free stage packages: audit and explicit wheel injection.

An installed root contains only hash-addressed entries:

    <root>/<stage-key>/manifest.json
    <root>/<stage-key>/<artifact name>

There is no generated source, bundle manifest, catalog, or build report. The
recorded ``symmetrix-stage-source-manifest/1`` source key is trusted release
provenance; this module verifies location, layout, artifact digest and generic
ELF structure without recomputing source identity or inventing a second
identity.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import zipfile
from pathlib import Path, PurePosixPath
from typing import Mapping

from .command import BuildError

STAGE_ARTIFACT_DIRECTORY = "_stage_artifacts"
MANIFEST_FORMAT = "symmetrix-stage-source-manifest/1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ENTRY_FIELDS = {
    "format",
    "source_name",
    "source_identity",
    "artifact",
    "compiler_command",
    "compiler_options",
    "provenance",
}
_IDENTITY_FIELDS = {"stage_key", "semantic_size", "full_sha256"}
_ARTIFACT_FIELDS = {"name", "sha256", "size"}
_OPTIONAL_ENTRY_FIELDS = {"access_sha256"}
_EM_CUDA = 190


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _require_exact_fields(
    value: object,
    expected: set[str],
    label: str,
    optional: set[str] | None = None,
) -> dict:
    if not isinstance(value, dict):
        raise BuildError(f"installed stage {label} must be a JSON object")
    fields = set(value)
    allowed = expected | (optional or set())
    if not expected <= fields or not fields <= allowed:
        raise BuildError(f"installed stage {label} has an unexpected field set")
    return value


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise BuildError(f"installed stage {label} is missing")
    return value


def _validate_manifest(manifest: object) -> dict:
    manifest = _require_exact_fields(
        manifest, _ENTRY_FIELDS, "manifest", _OPTIONAL_ENTRY_FIELDS
    )
    if manifest["format"] != MANIFEST_FORMAT:
        raise BuildError(
            "installed stage manifest is not a " f"{MANIFEST_FORMAT} record"
        )
    if "access_sha256" in manifest and not _is_digest(manifest["access_sha256"]):
        raise BuildError("installed stage access digest is not lowercase SHA-256")
    _require_string(manifest["source_name"], "source name")
    identity = _require_exact_fields(
        manifest["source_identity"], _IDENTITY_FIELDS, "source identity"
    )
    if not _is_digest(identity["stage_key"]) or not _is_digest(identity["full_sha256"]):
        raise BuildError(
            "installed stage manifest identity digests are not lowercase SHA-256"
        )
    if (
        not isinstance(identity["semantic_size"], int)
        or isinstance(identity["semantic_size"], bool)
        or identity["semantic_size"] < 0
    ):
        raise BuildError("installed stage semantic size must be nonnegative")
    artifact = _require_exact_fields(manifest["artifact"], _ARTIFACT_FIELDS, "artifact")
    _require_string(artifact["name"], "artifact name")
    if "/" in artifact["name"] or "\\" in artifact["name"]:
        raise BuildError("installed stage artifact name is not a plain file name")
    if not _is_digest(artifact["sha256"]):
        raise BuildError("installed stage artifact digest is not lowercase SHA-256")
    if (
        not isinstance(artifact["size"], int)
        or isinstance(artifact["size"], bool)
        or artifact["size"] <= 0
    ):
        raise BuildError("installed stage artifact size must be positive")
    for field in ("compiler_command", "compiler_options"):
        values = manifest[field]
        if not isinstance(values, list) or not all(
            isinstance(value, str) for value in values
        ):
            raise BuildError(f"installed stage {field} must be a string array")
    if not isinstance(manifest["provenance"], dict):
        raise BuildError("installed stage manifest provenance must be an object")
    return manifest


def _validate_elf(data: bytes, manifest: dict, key: str) -> None:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise BuildError(f"installed stage artifact is not an ELF module: {key}")
    elf_class, elf_data = data[4], data[5]
    if elf_class not in (1, 2) or elf_data not in (1, 2) or data[6] != 1:
        raise BuildError(
            f"installed stage artifact has an unsupported ELF envelope: {key}"
        )
    order = "<" if elf_data == 1 else ">"
    e_type, e_machine = struct.unpack_from(order + "HH", data, 16)
    target = manifest["provenance"].get("target", "")
    if target == "host":
        if e_type != 3:
            raise BuildError(
                f"installed host stage artifact is not a shared object: {key}"
            )
        if e_machine == _EM_CUDA:
            raise BuildError(
                f"installed stage artifact machine does not match host target: {key}"
            )
    elif target == "sm_120":
        # NVRTC cubins are ET_EXEC containers (type 2); relocatable and shared
        # device objects (types 1 and 3) are admitted as well.
        if e_type not in (1, 2, 3):
            raise BuildError(f"installed device stage artifact is not a module: {key}")
        if e_machine != _EM_CUDA:
            raise BuildError(
                "installed stage artifact machine does not match sm_120 target: "
                f"{key}"
            )
    elif target:
        raise BuildError(
            f"installed stage artifact records an unsupported target {target!r}"
        )


def _validate_tree(files: Mapping[str, bytes]) -> dict:
    entries: dict[str, dict[str, bytes]] = {}
    for relative, content in files.items():
        parts = PurePosixPath(relative).parts
        if len(parts) != 2:
            raise BuildError(
                f"installed stage root has an unexpected entry: {relative}"
            )
        name, member = parts
        if not _is_digest(name):
            raise BuildError(f"installed stage entry is not hash-addressed: {name}")
        entries.setdefault(name, {})[member] = content
    if not entries:
        raise BuildError("installed stage root contains no stage entries")

    stages = []
    installed_bytes = 0
    for key, members in sorted(entries.items()):
        manifest_bytes = members.get("manifest.json")
        if manifest_bytes is None:
            raise BuildError(f"installed stage manifest is missing: {key}")
        try:
            manifest = _validate_manifest(json.loads(manifest_bytes))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise BuildError(
                f"installed stage manifest is invalid JSON: {key}: {error}"
            ) from error
        if manifest["source_identity"]["stage_key"] != key:
            raise BuildError(
                f"installed stage entry is not stored under its stage key: {key}"
            )
        artifact_name = manifest["artifact"]["name"]
        if any(PurePosixPath(name).name == manifest["source_name"] for name in members):
            raise BuildError(
                f"installed stage entry must not carry generated source: {key}"
            )
        expected = {"manifest.json", artifact_name}
        unexpected = sorted(set(members) - expected)
        if unexpected:
            raise BuildError(
                f"installed stage entry has unexpected file {unexpected[0]!r}: {key}"
            )
        artifact = members.get(artifact_name)
        if artifact is None:
            raise BuildError(f"installed stage artifact is missing: {key}")
        if len(artifact) != manifest["artifact"]["size"]:
            raise BuildError(
                f"installed stage artifact size does not match the manifest: {key}"
            )
        if hashlib.sha256(artifact).hexdigest() != manifest["artifact"]["sha256"]:
            raise BuildError(
                f"installed stage artifact digest does not match the manifest: {key}"
            )
        _validate_elf(artifact, manifest, key)
        installed_bytes += len(artifact)
        stages.append(
            {
                "stage": manifest["provenance"].get("stage", ""),
                "stage_key": key,
                "artifact_name": artifact_name,
                "artifact_bytes": len(artifact),
                "target": manifest["provenance"].get("target", ""),
            }
        )
    return {
        "artifact_count": len(stages),
        "installed_bytes": installed_bytes,
        "stages": stages,
    }


def _stage_package_files(root: str | Path) -> dict[str, bytes]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise BuildError(f"installed stage root is not a real directory: {root}")
    files: dict[str, bytes] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            raise BuildError(
                f"installed stage root has an unexpected entry: {entry.name}"
            )
        for member in sorted(entry.iterdir()):
            if member.is_symlink() or not member.is_file():
                raise BuildError(
                    f"installed stage entry has an unexpected entry: "
                    f"{entry.name}/{member.name}"
                )
            files[f"{entry.name}/{member.name}"] = member.read_bytes()
    return files


def validate_stage_package_root(root: str | Path) -> dict:
    """Validate one installed package tree and report its actual bytes."""

    return _validate_tree(_stage_package_files(root))


def verify_wheel_stage_package(archive: zipfile.ZipFile, root: Path) -> None:
    """Require the exact producer payload beside the selected wheel backend."""

    expected = _stage_package_files(root)
    _validate_tree(expected)
    prefix = _wheel_package_prefix(set(archive.namelist()))
    members = {
        f"{prefix}/{STAGE_ARTIFACT_DIRECTORY}/{name}": data
        for name, data in expected.items()
    }
    actual = [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and STAGE_ARTIFACT_DIRECTORY in PurePosixPath(info.filename).parts
    ]
    if sorted(info.filename for info in actual) != sorted(members):
        raise BuildError("wheel stage members differ from the required stage package")
    for info in actual:
        if archive.read(info) != members[info.filename]:
            raise BuildError(f"wheel stage differs from producer: {info.filename}")


def audit_stage_package_files(files: Mapping[str, bytes]) -> dict:
    """Validate stage members relative to one ``_stage_artifacts`` root."""

    return _validate_tree(files)


def _wheel_package_prefix(names: set[str]) -> str:
    if "symmetrix/_backend_cpu.json" in names:
        return "symmetrix"
    candidates = sorted(
        name.rsplit("/", 1)[0]
        for name in names
        if name.startswith("symmetrix_backend_") and name.endswith("/backend.json")
    )
    if len(candidates) != 1:
        raise BuildError("wheel must contain exactly one backend descriptor")
    return candidates[0]


def inject_stage_package(
    wheel: str | Path,
    root: str | Path,
    output: str | Path,
    *,
    validate: bool = True,
) -> dict:
    """Copy one installed stage root into a wheel, rewriting ``RECORD``.

    Injection is explicit packaging; a wheel built without it carries no stage
    payload. The stage root is validated before any archive is written unless
    ``validate=False``, which exists only for negative-audit fixtures.
    """

    from . import cpu_wheel_runtime

    root = Path(root)
    payload = _stage_package_files(root)
    report: dict[str, object] = (
        _validate_tree(payload) if validate else {"artifact_count": len(payload)}
    )
    files = cpu_wheel_runtime._read_wheel(Path(wheel))
    prefix = _wheel_package_prefix(set(files))
    stage_root = f"{prefix}/{STAGE_ARTIFACT_DIRECTORY}"
    if any(name.startswith(stage_root + "/") for name in files):
        raise BuildError(f"wheel already carries installed stage entries: {stage_root}")
    members = {f"{stage_root}/{name}": data for name, data in payload.items()}
    files.update(members)
    cpu_wheel_runtime.extend_stage_runtime_closure(Path(wheel), files, members)
    cpu_wheel_runtime._rewrite_record(files)
    cpu_wheel_runtime._verify_record(files)

    output = Path(output)
    if output.resolve() == Path(wheel).resolve():
        raise BuildError("injected stage wheel must be written to a new path")
    with zipfile.ZipFile(wheel) as source:
        infos = {info.filename: info for info in source.infolist()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for name in sorted(files):
            info = infos.get(name)
            if info is not None:
                target.writestr(info, files[name])
            else:
                target.writestr(name, files[name])
    report["wheel"] = str(output)
    report["package_prefix"] = stage_root
    return report
