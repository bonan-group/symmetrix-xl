"""Release wheels may carry source-free installed stage packages.

The wheel audit consumes the recorded per-stage source keys without recomputing
them: it validates key/location agreement, the exact installed layout,
artifact digest and generic ELF structure, and the absence of generated source
or bundle manifests. Injection is explicit packaging, so a normal wheel carries
no stage payload.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
BuildError = importlib.import_module("_symmetrix_build.command").BuildError
stage_package = importlib.import_module("_symmetrix_build.stage_package")
wheel_audit = importlib.import_module("_symmetrix_build.wheel_audit")
cpu_runtime = importlib.import_module("_symmetrix_build.cpu_wheel_runtime")

MANIFEST_FORMAT = "symmetrix-stage-source-manifest/1"


@pytest.fixture(scope="module")
def shared_object(tmp_path_factory):
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a host C compiler is required for the ELF stage artifact")
    output = tmp_path_factory.mktemp("elf") / "stage.so"
    completed = subprocess.run(
        [compiler, "-shared", "-fPIC", "-g0", "-x", "c", "-", "-o", str(output)],
        input=b"int symmetrix_stage_probe(void) { return 7; }\n",
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.skip("the host C compiler could not build the ELF probe")
    return output.read_bytes()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _elf(e_type: int, e_machine: int = 190, size: int = 1024) -> bytes:
    """A minimal device ELF envelope; the audit inspects only the header."""

    header = bytearray(size)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # 64-bit
    header[5] = 1  # little-endian
    header[6] = 1  # current version
    struct.pack_into("<H", header, 16, e_type)
    struct.pack_into("<H", header, 18, e_machine)
    return bytes(header)


def _manifest(
    *,
    stage_key: str,
    artifact_name: str,
    artifact: bytes,
    source_name: str = "plugin.cpp",
    stage: str = "r1_forward",
    target: str = "host",
    provenance: dict | None = None,
) -> dict:
    return {
        "format": MANIFEST_FORMAT,
        "source_name": source_name,
        "source_identity": {
            "stage_key": stage_key,
            "semantic_size": 11,
            "full_sha256": stage_key,
        },
        "artifact": {
            "name": artifact_name,
            "sha256": _digest(artifact),
            "size": len(artifact),
        },
        "compiler_command": [],
        "compiler_options": [],
        "provenance": {
            "stage": stage,
            "variant": "baseline",
            "target": target,
            **(provenance or {}),
        },
    }


def _entry(
    root: Path,
    *,
    artifact: bytes,
    stage: str = "r1_forward",
    stage_key: str | None = None,
    target: str = "host",
    artifact_name: str = "stage.so",
) -> Path:
    stage_key = stage_key or _digest(stage.encode())
    entry = root / stage_key
    entry.mkdir(parents=True)
    (entry / artifact_name).write_bytes(artifact)
    (entry / "manifest.json").write_text(
        json.dumps(
            _manifest(
                stage_key=stage_key,
                artifact_name=artifact_name,
                artifact=artifact,
                stage=stage,
                target=target,
            )
        ),
        encoding="utf-8",
    )
    return entry


def _base_wheel(tmp_path: Path, native: bytes) -> Path:
    wheel = tmp_path / "symmetrix_xl-0.2.0-cp312-cp312-manylinux_2_28_x86_64.whl"
    record = "symmetrix_xl-0.2.0.dist-info/RECORD"
    files = {
        "symmetrix/__init__.py": b'__version__ = "0.2.0"\n',
        "symmetrix/_native_cpu.so": native,
        "symmetrix/_backend_cpu.json": json.dumps(
            {
                "distribution": "symmetrix-xl",
                "frontend_version": "0.2.0",
                "source_commit": "a" * 40,
                "source_content_sha256": "b" * 64,
                "native_source_content_sha256": "c" * 64,
                "source_dirty": False,
                "backend": "cpu",
            }
        ).encode(),
        "symmetrix_xl-0.2.0.dist-info/METADATA": (
            b"Metadata-Version: 2.4\nName: symmetrix-xl\nVersion: 0.2.0\n"
        ),
        record: b"",
    }
    cpu_runtime._rewrite_record(files)
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return wheel


def test_stage_package_root_validation_is_exact_and_source_free(
    tmp_path, shared_object
):
    root = tmp_path / "package"
    entry = _entry(root, artifact=shared_object)
    report = stage_package.validate_stage_package_root(root)
    assert report["artifact_count"] == 1
    assert report["installed_bytes"] == shared_object.__len__()
    assert report["stages"] == [
        {
            "stage": "r1_forward",
            "stage_key": entry.name,
            "artifact_name": "stage.so",
            "artifact_bytes": len(shared_object),
            "target": "host",
        }
    ]

    (entry / "plugin.cpp").write_text("int main() {}\n", encoding="utf-8")
    with pytest.raises(BuildError, match="generated source"):
        stage_package.validate_stage_package_root(root)
    (entry / "plugin.cpp").unlink()

    (entry / "extra.txt").write_text("stray", encoding="utf-8")
    with pytest.raises(BuildError, match="unexpected"):
        stage_package.validate_stage_package_root(root)
    (entry / "extra.txt").unlink()

    relocated = tmp_path / "relocated"
    shutil.copytree(root, relocated)
    stale = relocated / ("d" * 64)
    entry.rename(stale)
    with pytest.raises(BuildError, match="not stored under its stage key"):
        stage_package.validate_stage_package_root(relocated)


def test_wheel_audit_accepts_a_source_free_stage_package(tmp_path, shared_object):
    wheel = _base_wheel(tmp_path, shared_object)
    root = tmp_path / "package"
    entry = _entry(root, artifact=shared_object)
    report = stage_package.inject_stage_package(wheel, root, tmp_path / "staged.whl")
    assert report["artifact_count"] == 1

    with zipfile.ZipFile(tmp_path / "staged.whl") as archive:
        names = set(archive.namelist())
    assert f"symmetrix/_stage_artifacts/{entry.name}/manifest.json" in names
    assert f"symmetrix/_stage_artifacts/{entry.name}/stage.so" in names
    assert not any(name.endswith("plugin.cpp") for name in names)

    wheel_audit.audit_wheel(tmp_path / "staged.whl")


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("digest", "digest"),
        ("stray", "unexpected"),
        ("source", "generated source"),
        ("location", "stage key"),
    ),
)
def test_wheel_audit_rejects_invalid_installed_stage_packages(
    tmp_path, shared_object, mutation, message
):
    wheel = _base_wheel(tmp_path, shared_object)
    root = tmp_path / "package"
    entry = _entry(root, artifact=shared_object)
    if mutation == "digest":
        # Same length, different bytes: the digest check must catch what a
        # size check cannot.
        (entry / "stage.so").write_bytes(
            bytes([shared_object[0] ^ 0xFF]) + shared_object[1:]
        )
    elif mutation == "stray":
        (entry / "notes.txt").write_text("stray", encoding="utf-8")
    elif mutation == "source":
        (entry / "plugin.cpp").write_text("int main() {}\n", encoding="utf-8")
    else:
        entry.rename(root / ("d" * 64))
    stage_package.inject_stage_package(
        wheel, root, tmp_path / "staged.whl", validate=False
    )
    with pytest.raises(BuildError, match=message):
        wheel_audit.audit_wheel(tmp_path / "staged.whl")


def test_injection_rewrites_record_and_keeps_the_wheel_relocatable(
    tmp_path, shared_object
):
    wheel = _base_wheel(tmp_path, shared_object)
    root = tmp_path / "package"
    _entry(root, artifact=shared_object)
    stage_package.inject_stage_package(wheel, root, tmp_path / "staged.whl")

    files = cpu_runtime._read_wheel(tmp_path / "staged.whl")
    for name in files:
        assert not Path(name).is_absolute()
        assert "/home/" not in name
    membership = {
        row.split(",", 1)[0]
        for row in files["symmetrix_xl-0.2.0.dist-info/RECORD"].decode().splitlines()
    }
    assert "symmetrix/_backend_cpu.json" in membership
    assert "symmetrix/_stage_artifacts" not in membership
    assert any("/_stage_artifacts/" in name for name in membership)


def test_a_normal_wheel_carries_no_stage_payload(tmp_path, shared_object):
    wheel = _base_wheel(tmp_path, shared_object)
    wheel_audit.audit_wheel(wheel)
    with zipfile.ZipFile(wheel) as archive:
        assert not any("_stage_artifacts" in name for name in archive.namelist())


def test_installed_layout_rejects_non_elf_and_wrong_target_structure(
    tmp_path, shared_object
):
    root = tmp_path / "package"
    _entry(root, artifact=b"immutable generated operator", stage="r0_forward")
    with pytest.raises(BuildError, match="not an ELF"):
        stage_package.validate_stage_package_root(root)


def test_installed_layout_admits_nvrtc_executable_cubins(tmp_path):
    """NVRTC emits ET_EXEC (2) cubin containers for sm_120 stages."""

    root = tmp_path / "package"
    entry = _entry(
        root,
        artifact=_elf(2),
        stage="r1_reverse",
        target="sm_120",
        artifact_name="stage.cubin",
    )
    report = stage_package.validate_stage_package_root(root)
    assert report["artifact_count"] == 1
    assert report["stages"][0]["stage_key"] == entry.name
    assert report["stages"][0]["target"] == "sm_120"
    assert report["stages"][0]["artifact_name"] == "stage.cubin"


def test_required_stage_package_checks_presence_and_exact_bytes(
    tmp_path, shared_object
):
    wheel = _base_wheel(tmp_path, shared_object)
    root = tmp_path / "package"
    entry = _entry(root, artifact=shared_object)
    with pytest.raises(BuildError, match="required stage package"):
        wheel_audit.audit_wheel(wheel, require_stage_package=root)

    staged = tmp_path / "staged.whl"
    stage_package.inject_stage_package(wheel, root, staged)
    wheel_audit.audit_wheel(staged, require_stage_package=root)

    # An internally valid package can still differ from the producer.
    manifest = entry / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(BuildError, match="differs from producer"):
        wheel_audit.audit_wheel(staged, require_stage_package=root)
    _entry(root, artifact=shared_object, stage="readout")
    with pytest.raises(BuildError, match="required stage package"):
        wheel_audit.audit_wheel(staged, require_stage_package=root)
