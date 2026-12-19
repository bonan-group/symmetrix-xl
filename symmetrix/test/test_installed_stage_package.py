"""Installed source-free stage packages are discovered and admitted read-only.

The installed layout is exactly ``<root>/<stage-key>/{manifest.json,artifact}``:
a ``symmetrix-stage-source-manifest/1`` record plus its artifact, with no
generated source, bundle manifest, or catalog. These tests pin default
package-resource discovery ahead of the environment and user cache, the
source-free admission rules (key/location, digest, generic module structure,
read-only relocation), and the per-stage report consumed by
``_backend_build_info``.

The integration arm compiles one real MH0 stage set through the shared native
scheduler, strips the generated source, and proves a cold empty user cache is
served entirely from the installed package with no compiler and no writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
import pytest

from symmetrix import backend_loader, jit

MANIFEST_FORMAT = "symmetrix-stage-source-manifest/1"


def _native():
    from symmetrix import symmetrix as module

    return module


HEX64 = "a" * 64


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _elf(e_type: int = 3, e_machine: int = 62, size: int = 512) -> bytes:
    """A minimal ELF header; the loader only inspects the generic envelope."""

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
    stage_key: str | None = None,
    artifact: bytes | None = None,
    artifact_name: str = "stage.so",
    stage: str = "r1_forward",
    target: str = "host",
    provenance: dict | None = None,
    source_name: str = "plugin.cpp",
) -> Path:
    artifact = _elf() if artifact is None else artifact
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
                source_name=source_name,
                stage=stage,
                target=target,
                provenance=provenance,
            )
        ),
        encoding="utf-8",
    )
    return entry


class _Traversable:
    def __init__(self, path: Path):
        self._path = path

    def joinpath(self, *parts: str) -> "_Traversable":
        return _Traversable(self._path.joinpath(*parts))

    def is_dir(self) -> bool:
        return self._path.is_dir()

    def __fspath__(self) -> str:
        return str(self._path)


def test_default_installed_roots_precede_environment_and_user_cache(
    monkeypatch, tmp_path
):
    backend_package = tmp_path / "symmetrix_backend_test"
    installed = backend_package / "_stage_artifacts"
    installed.mkdir(parents=True)
    environment = tmp_path / "environment"
    environment.mkdir()
    frontend_package = tmp_path / "symmetrix"
    frontend_package.mkdir()

    def fake_files(name: str) -> _Traversable:
        if name == "symmetrix_backend_test":
            return _Traversable(backend_package)
        assert name == "symmetrix"
        return _Traversable(frontend_package)

    monkeypatch.setattr(jit.resources, "files", fake_files)
    monkeypatch.setattr(
        backend_loader,
        "selected_backend",
        lambda: {"package": "symmetrix_backend_test"},
    )
    monkeypatch.setenv("SYMMETRIX_STAGE_PACKAGE_ROOTS", str(environment))
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "user-cache"))
    monkeypatch.delenv("SYMMETRIX_MH1_PACKAGE_BUNDLES", raising=False)

    assert jit.installed_stage_package_roots() == (installed,)
    assert jit.stage_package_roots() == (installed, environment)


def test_frontend_resource_root_is_discovered_when_no_backend_package(
    monkeypatch, tmp_path
):
    frontend = tmp_path / "symmetrix"
    installed = frontend / "_stage_artifacts"
    installed.mkdir(parents=True)
    monkeypatch.setattr(jit.resources, "files", lambda name: _Traversable(frontend))
    monkeypatch.setattr(backend_loader, "selected_backend", lambda: None)
    monkeypatch.delenv("SYMMETRIX_STAGE_PACKAGE_ROOTS", raising=False)

    assert jit.stage_package_roots() == (installed,)


def test_absorber_duplicates_are_removed_in_precedence_order(monkeypatch, tmp_path):
    installed = tmp_path / "symmetrix" / "_stage_artifacts"
    installed.mkdir(parents=True)
    monkeypatch.setattr(
        jit.resources, "files", lambda name: _Traversable(tmp_path / "symmetrix")
    )
    monkeypatch.setattr(backend_loader, "selected_backend", lambda: None)
    monkeypatch.setenv("SYMMETRIX_STAGE_PACKAGE_ROOTS", f"{installed}:{installed}")

    assert jit.stage_package_roots() == (installed,)


def test_stage_set_resolvers_default_to_installed_package_roots(monkeypatch, tmp_path):
    """Both pipeline resolvers probe the default installed roots by themselves.

    Calculator and standalone prepare pass no explicit roots, so the resolver
    is the seam that must order installed package roots before the environment
    list (the native lookup then places the user cache last).
    """

    from symmetrix import foundation_pipeline_artifact as foundation
    from symmetrix import mh1_pipeline_artifact as mh1
    from symmetrix import symmetrix as native
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry

    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from compact_r1_model import add_standard_base_contracts
    from test_foundation_pipeline_stages import _compact_model

    installed = tmp_path / "installed"
    installed.mkdir()
    environment = tmp_path / "environment"
    environment.mkdir()
    monkeypatch.setattr(jit, "stage_package_roots", lambda: (installed, environment))

    monkeypatch.setattr(native, "_resolve_mh0_stage_set", lambda model, policy: {})
    monkeypatch.setattr(
        native, "_retarget_mh0_stage_set", lambda resolution, policy: {}
    )
    monkeypatch.setattr(native, "_resolve_mh1_stage_set", lambda model, policy: {})
    monkeypatch.setattr(
        native, "_retarget_mh1_stage_set", lambda resolution, policy: {}
    )
    recorded: list[tuple[str, ...]] = []

    def blocked(resolution, options):
        recorded.append(tuple(options["package_roots"]))
        return {"status": "failed", "reason": "blocked", "outcomes": []}

    monkeypatch.setattr(native, "_resolve_stage_set", blocked)

    # The compact stage fixture is a stage-shape model, not a full exported
    # checkpoint; the resolver gate is exercised elsewhere. Here only the
    # package-root default is under test.
    monkeypatch.setattr(
        foundation, "validate_foundation_pipeline", lambda bytecode, model: bytecode
    )
    monkeypatch.setattr(
        foundation, "validate_foundation_pipeline_model", lambda model: None
    )

    registry = load_foundation_stage_registry(None)
    model = add_standard_base_contracts(_compact_model())
    foundation_result = foundation.resolve_foundation_stage_set(
        None,
        model,
        variants=dict(registry.HOST_STAGE_VARIANTS),
        registry=registry,
        # The standalone resolve carries no evaluator, so the precision the
        # prepare engine knows must be named: the compact model's FP32 rows.
        precision="float32",
        compile_policy="package-only",
    )
    assert foundation_result["status"] == "failed"
    assert recorded, "the MH0 resolver never probed the stage lookup"
    assert all(items == (str(installed), str(environment)) for items in recorded)

    recorded.clear()
    mh1_result = mh1.resolve_mh1_stage_set_bundle(
        {"model_type": "MACE_Nonlinear", "interactions": [{}, {}]},
        evaluator=None,
        target="host",
        compile_policy="package-only",
    )
    assert mh1_result["status"] == "failed"
    assert recorded, "the MH1 resolver never probed the stage lookup"
    assert all(items == (str(installed), str(environment)) for items in recorded)


def test_installed_entry_admission_requires_key_location_and_digest(tmp_path):
    root = tmp_path / "package"
    entry = _entry(root)
    key = entry.name

    admitted = _native()._stage_installed_entry_validate(str(entry), key)
    assert admitted["stage_key"] == key
    assert Path(admitted["artifact_path"]) == entry / "stage.so"

    with pytest.raises(Exception, match="not stored under its stage key"):
        _native()._stage_installed_entry_validate(str(entry), HEX64)

    # Relocating the entry under a different hash-addressed directory is
    # refused before any artifact is trusted.
    relocated = root / HEX64
    shutil.copytree(entry, relocated)
    with pytest.raises(Exception, match="does not match the requested source"):
        _native()._stage_installed_entry_validate(str(relocated), HEX64)


def test_installed_entry_admission_rejects_artifact_digest_tamper(tmp_path):
    root = tmp_path / "package"
    entry = _entry(root)
    original = (entry / "stage.so").read_bytes()
    (entry / "stage.so").write_bytes(bytes([original[0] ^ 0xFF]) + original[1:])
    with pytest.raises(Exception, match="digest does not match"):
        _native()._stage_installed_entry_validate(str(entry), entry.name)


def test_installed_entry_admission_requires_generic_module_structure(tmp_path):
    root = tmp_path / "package"
    not_elf = _entry(root, artifact=b"immutable generated operator")
    with pytest.raises(Exception, match="not an ELF"):
        _native()._stage_installed_entry_validate(str(not_elf), not_elf.name)

    cubin_under_host = _entry(
        root, artifact=_elf(e_type=3, e_machine=190), stage="m1_reverse"
    )
    with pytest.raises(Exception, match="does not match .*host"):
        _native()._stage_installed_entry_validate(
            str(cubin_under_host), cubin_under_host.name
        )

    host_under_device = _entry(
        root,
        artifact=_elf(e_type=3, e_machine=62),
        stage="r0_reverse",
        target="sm_120",
        artifact_name="stage.cubin",
    )
    with pytest.raises(Exception, match="does not match .*sm_120"):
        _native()._stage_installed_entry_validate(
            str(host_under_device), host_under_device.name
        )

    # NVRTC emits ET_EXEC (2) cubin containers; the device envelope must admit
    # that type alongside relocatable (1) and shared (3) modules.
    nvrtc_cubin = _entry(
        root,
        artifact=_elf(e_type=2, e_machine=190),
        stage="r1_reverse",
        target="sm_120",
        artifact_name="stage.cubin",
        stage_key="4" * 64,
    )
    admitted = _native()._stage_installed_entry_validate(
        str(nvrtc_cubin), nvrtc_cubin.name
    )
    assert admitted["stage_key"] == nvrtc_cubin.name
    assert admitted["manifest"]["provenance"]["target"] == "sm_120"


def test_installed_entry_admission_separates_cuda_and_amd_targets(tmp_path):
    root = tmp_path / "package"
    amd = _entry(
        root,
        artifact=_elf(e_type=2, e_machine=224),
        stage="r1_reverse",
        target="gfx1151",
        artifact_name="stage.hsaco",
        stage_key="5" * 64,
    )
    admitted = _native()._stage_installed_entry_validate(
        str(amd), amd.name, expected_target="gfx1151"
    )
    assert admitted["manifest"]["provenance"]["target"] == "gfx1151"

    amd_under_cuda = _entry(
        root,
        artifact=_elf(e_type=2, e_machine=224),
        stage="r0_reverse",
        target="sm_120",
        artifact_name="stage.cubin",
        stage_key="6" * 64,
    )
    with pytest.raises(Exception, match="does not match .*sm_120"):
        _native()._stage_installed_entry_validate(
            str(amd_under_cuda), amd_under_cuda.name, expected_target="sm_120"
        )

    cuda_under_gfx = _entry(
        root,
        artifact=_elf(e_type=2, e_machine=190),
        stage="m1_reverse",
        target="gfx1151",
        artifact_name="stage.hsaco",
        stage_key="7" * 64,
    )
    with pytest.raises(Exception, match="does not match .*gfx1151"):
        _native()._stage_installed_entry_validate(
            str(cuda_under_gfx), cuda_under_gfx.name, expected_target="gfx1151"
        )

    with pytest.raises(Exception, match="gfx1151.*host|host.*gfx1151"):
        _native()._stage_installed_entry_validate(
            str(amd), amd.name, expected_target="host"
        )

    amd_under_host = _entry(
        root,
        artifact=_elf(e_type=3, e_machine=224),
        stage="m0_reverse",
        target="host",
        stage_key="8" * 64,
    )
    with pytest.raises(Exception, match="does not match .*host"):
        _native()._stage_installed_entry_validate(
            str(amd_under_host), amd_under_host.name, expected_target="host"
        )


def test_installed_entry_admission_rejects_stray_and_source_payloads(tmp_path):
    root = tmp_path / "package"
    stray = _entry(root)
    (stray / "extra.txt").write_text("stray", encoding="utf-8")
    with pytest.raises(Exception, match="unexpected"):
        _native()._stage_installed_entry_validate(str(stray), stray.name)

    payload = _entry(root, stage="r0_forward")
    (payload / "plugin.cpp").write_text("int main() {}\n", encoding="utf-8")
    with pytest.raises(Exception, match="generated source"):
        _native()._stage_installed_entry_validate(str(payload), payload.name)


def test_installed_entry_admission_never_requires_the_generated_source(tmp_path):
    root = tmp_path / "package"
    entry = _entry(root)
    # The manifest names a source that the package does not ship; admission
    # trusts the recorded key and verifies the artifact instead.
    assert not (entry / "plugin.cpp").exists()
    _native()._stage_installed_entry_validate(str(entry), entry.name)


def test_stage_package_report_reports_counts_bytes_and_recorded_provenance(
    tmp_path,
):
    root = tmp_path / "package"
    first = _entry(
        root,
        stage="r1_forward",
        provenance={
            "source_content_sha256": "b" * 64,
            "native_source_content_sha256": "c" * 64,
            "generator_closure_sha256": "d" * 64,
            "model_sha256": "e" * 64,
            "model_file_sha256": "f" * 64,
        },
    )
    second = _entry(root, stage="r0_forward", target="host")

    report = _native()._stage_package_report(str(root))

    assert report["present"] is True
    assert report["artifact_count"] == 2
    assert report["installed_bytes"] == sum(
        (entry / "stage.so").stat().st_size for entry in (first, second)
    )
    assert report["pipeline_counts"]["mh0"] == 2
    assert report["pipeline_counts"]["mh1"] == 0
    assert {stage["stage"] for stage in report["stages"]} == {
        "r1_forward",
        "r0_forward",
    }
    assert report["provenance"]["source_content_sha256"] == "b" * 64
    assert report["provenance"]["native_source_content_sha256"] == "c" * 64
    assert report["diagnostics"] == []


def test_stage_package_report_uses_the_recorded_pipeline(tmp_path):
    """Same-named MH0 and MH1 stages must not be classified by stage name.

    ``r0_forward`` exists in both pipelines, so a combined root's per-entry
    pipeline comes from the pipeline recorded with the entry. The stage-name
    fallback stays for older entries that do not record one (the neighboring
    test covers them).
    """

    root = tmp_path / "package"
    mh0 = _entry(
        root,
        stage="r0_forward",
        stage_key="1" * 64,
        provenance={"pipeline": "mh0"},
    )
    mh1 = _entry(
        root,
        stage="r0_forward",
        stage_key="2" * 64,
        provenance={"pipeline": "mh1"},
    )

    report = _native()._stage_package_report(str(root))

    assert report["artifact_count"] == 2
    assert report["pipeline_counts"] == {"mh0": 1, "mh1": 1}
    assert {entry["stage_key"]: entry["pipeline"] for entry in report["stages"]} == {
        mh0.name: "mh0",
        mh1.name: "mh1",
    }
    bytes_per_entry = (mh0 / "stage.so").stat().st_size
    assert report["pipeline_bytes"] == {
        "mh0": bytes_per_entry,
        "mh1": bytes_per_entry,
    }
    assert report["diagnostics"] == []


def test_stage_package_report_diagnoses_mixed_shared_provenance(tmp_path):
    """Entries that disagree on a shared provenance field are diagnosed.

    The report still groups per pipeline (9/17 remains exact) and keeps the
    first recorded value, but a mixed root must say which stage keys disagree
    instead of silently presenting one value as the package's provenance.
    """

    consistent = tmp_path / "consistent"
    first = _entry(
        consistent,
        stage="r0_forward",
        stage_key="1" * 64,
        provenance={"pipeline": "mh0", "source_content_sha256": "b" * 64},
    )
    _entry(
        consistent,
        stage="r0_forward",
        stage_key="2" * 64,
        provenance={"pipeline": "mh1", "source_content_sha256": "b" * 64},
    )
    clean = _native()._stage_package_report(str(consistent))
    assert clean["pipeline_counts"] == {"mh0": 1, "mh1": 1}
    assert clean["provenance"]["source_content_sha256"] == "b" * 64
    assert clean["diagnostics"] == []

    mixed = tmp_path / "mixed"
    mh0 = _entry(
        mixed,
        stage="r0_forward",
        stage_key="3" * 64,
        provenance={"pipeline": "mh0", "source_content_sha256": "b" * 64},
    )
    mh1 = _entry(
        mixed,
        stage="r0_forward",
        stage_key="4" * 64,
        provenance={"pipeline": "mh1", "source_content_sha256": "c" * 64},
    )
    report = _native()._stage_package_report(str(mixed))
    assert report["pipeline_counts"] == {"mh0": 1, "mh1": 1}
    assert report["artifact_count"] == 2
    assert report["provenance"]["source_content_sha256"] == "b" * 64
    disagreements = [
        item for item in report["diagnostics"] if "source_content_sha256" in item
    ]
    assert len(disagreements) == 1
    assert mh0.name in disagreements[0]
    assert mh1.name in disagreements[0]
    assert first.name not in disagreements[0]


def test_stage_package_report_ignores_absent_or_stray_roots(tmp_path):
    absent = _native()._stage_package_report(str(tmp_path / "missing"))
    assert absent["present"] is False
    assert absent["artifact_count"] == 0

    root = tmp_path / "package"
    root.mkdir()
    (root / "README").write_text("not a stage entry", encoding="utf-8")
    _entry(root, stage="r0_forward")
    report = _native()._stage_package_report(str(root))
    assert report["artifact_count"] == 1
    assert any("README" in item for item in report["diagnostics"])


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a host C++ compiler")
def test_package_hit_serves_a_cold_empty_cache_without_compiler(tmp_path, monkeypatch):
    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_cpp_stage_prepare import _scheduler_fixture, _scheduler_options

    policy, resolution = _scheduler_fixture(tmp_path)
    cold_cache = tmp_path / "cold-cache"
    cold = _native()._prepare_stage_set(
        resolution, _scheduler_options(policy, cold_cache, stage_jobs=4)
    )
    assert cold["status"] == "ready", cold.get("diagnostics")
    assert cold["report"]["compiled"] == cold["report"]["distinct_keys"] == 9

    package = tmp_path / "package"
    package.mkdir(mode=0o700)
    for outcome in cold["outcomes"]:
        record = outcome["record"]
        entry = Path(record["entry_path"])
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        destination = package / record["stage_key"]
        destination.mkdir()
        artifact_name = manifest["artifact"]["name"]
        shutil.copy2(entry / artifact_name, destination / artifact_name)
        shutil.copy2(entry / "manifest.json", destination / "manifest.json")

    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir(mode=0o700)
    before = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in package.rglob("*")
        if path.is_file()
    }
    options = _scheduler_options(
        policy,
        empty_cache,
        stage_jobs=0,
        extra={"package_roots": [str(package)], "compile_on_miss": False},
    )
    forbidden = tmp_path / "no-compiler"
    monkeypatch.setenv("CXX", str(forbidden))
    monkeypatch.setenv("CC", str(forbidden))
    monkeypatch.setenv("SYMMETRIX_JIT_CXX", str(forbidden))
    warm = _native()._prepare_stage_set(resolution, options)

    assert warm["status"] == "ready", warm.get("diagnostics")
    assert warm["report"]["compiled"] == 0
    assert warm["report"]["package_hits"] == warm["report"]["distinct_keys"]
    assert warm["report"]["cache_hits"] == 0
    assert all(outcome["source"] == "package" for outcome in warm["outcomes"])
    assert all(outcome["source_free"] is True for outcome in warm["outcomes"])
    assert not any(empty_cache.rglob("*"))
    after = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in package.rglob("*")
        if path.is_file()
    }
    assert after == before


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a host C++ compiler")
def test_source_free_mh0_package_loads_through_the_bundle_loader(tmp_path, monkeypatch):
    """The public prepare consumer serves an installed source-free MH0 package.

    The request conversion is part of the admission contract: with the
    ``source_free`` flag dropped, the loader looks for the generated source an
    installed package deliberately does not carry and refuses a valid entry.
    The final consumer is the public ``prepare_model(stages=True)`` entry
    point -- never the lower-level resolver -- with compiler discovery
    forbidden and an empty user cache, so only installed package hits can
    satisfy it.
    """

    from symmetrix import symmetrix as native
    from symmetrix.foundation_pipeline_artifact import resolve_foundation_stage_set
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.prepare import prepare_model

    if native._kokkos_default_execution_space() not in {"OpenMP", "Serial"}:
        pytest.skip("source-free host package consumer requires a host backend")

    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    try:
        import torch
        from e3nn import o3
        from test_extract_mace_data import _small_mace_model
        from symmetrix.extract_mace_data import extract_mace_data
    except Exception as error:  # mace-torch/e3nn are fixture prerequisites
        pytest.skip(f"the real MH0 fixture builder is unavailable: {error}")

    # A 32-channel export is the smallest model the stage renderer admits
    # (complete warps), and it satisfies the loader's fixed-table gates.
    torch.save(
        _small_mace_model(
            hidden_irreps=o3.Irreps("32x0e + 32x1o"),
            MLP_irreps=o3.Irreps("16x0e"),
        ),
        tmp_path / "model.pt",
    )
    model_data = extract_mace_data(str(tmp_path / "model.pt"), species=[1, 6, 8])
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model_data, separators=(",", ":")))
    registry = load_foundation_stage_registry(None)
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    evaluator = native.MACEKokkosFloat(str(model_path))
    for setter in ("_set_direct_foundation", "_set_direct_foundation_pipeline"):
        getattr(evaluator, setter)(True)

    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    cold = resolve_foundation_stage_set(
        evaluator,
        model_data,
        variants=dict(registry.HOST_STAGE_VARIANTS),
        cache_root=cache,
        registry=registry,
        target="host",
        compile_policy="prepare-on-miss",
    )
    assert cold["status"] == "ready", cold.get("reason")

    # Place the published entries where a wheel installs them; installation
    # discovery (not an environment root) is what the consumer must use.
    installed_package = tmp_path / "symmetrix"
    installed_root = installed_package / "_stage_artifacts"
    installed_root.mkdir(parents=True, mode=0o700)
    for outcome in cold["lookup"]["outcomes"]:
        record = outcome["record"]
        entry = Path(record["entry_path"])
        manifest = json.loads((entry / "manifest.json").read_text())
        destination = installed_root / record["stage_key"]
        destination.mkdir()
        shutil.copy2(entry / "manifest.json", destination / "manifest.json")
        artifact = manifest["artifact"]["name"]
        shutil.copy2(entry / artifact, destination / artifact)

    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir(mode=0o700)
    forbidden = tmp_path / "no-compiler"
    monkeypatch.setattr(
        jit.resources, "files", lambda name: _Traversable(installed_package)
    )
    monkeypatch.setattr(backend_loader, "selected_backend", lambda: None)
    monkeypatch.delenv("SYMMETRIX_STAGE_PACKAGE_ROOTS", raising=False)
    monkeypatch.delenv("SYMMETRIX_JIT_HOST_TARGET", raising=False)
    monkeypatch.delenv("SYMMETRIX_JIT_HOST_FLAGS", raising=False)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(empty_cache))
    monkeypatch.setenv("CXX", str(forbidden))
    monkeypatch.setenv("CC", str(forbidden))
    monkeypatch.setenv("SYMMETRIX_JIT_CXX", str(forbidden))

    assert jit.stage_package_roots() == (installed_root,)
    before = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in installed_root.rglob("*")
        if path.is_file()
    }

    report = prepare_model(model_path, stages=True, precision="float32")

    assert report.pipeline == "mh0"
    assert report.execution_path == "bundle"
    assert report.artifact_recipe == "mh0-foundation-bundle"
    assert report.stages == list(registry.STAGE_ORDER)
    assert set(report.stage_variants) == set(report.stages)
    # The installed package carries the promoted host defaults: both R1
    # stages are ``eb_tiled`` and every other stage stays ``baseline``.
    assert report.stage_variants == dict(registry.HOST_STAGE_VARIANTS)
    assert report.stage_variants["r1_forward"] == "eb_tiled"
    assert report.stage_variants["r1_reverse"] == "eb_tiled"
    assert report.stage_variants["r0_forward"] == "baseline"
    assert all(Path(artifact).is_file() for artifact in report.artifacts)
    assert all(
        Path(artifact).parent.parent == installed_root for artifact in report.artifacts
    )
    after = {
        path: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in installed_root.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert not any(empty_cache.iterdir())


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a host C++ compiler")
def test_package_only_miss_is_loud_and_writes_nothing(tmp_path):
    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_cpp_stage_prepare import _scheduler_fixture, _scheduler_options

    policy, resolution = _scheduler_fixture(tmp_path)
    package = tmp_path / "empty-package"
    package.mkdir(mode=0o700)
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    result = _native()._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            cache,
            stage_jobs=0,
            extra={
                "package_roots": [str(package)],
                "compile_on_miss": False,
                "allow_uncompiled_fallback": False,
            },
        ),
    )

    assert result["status"] == "failed"
    assert "package" in result["reason"] or "compile" in result["reason"]
    assert not any(package.rglob("*"))
    assert not any(cache.rglob("*"))


def test_prepare_rejects_a_cache_root_inside_a_read_only_package(tmp_path):
    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_cpp_stage_prepare import _scheduler_fixture, _scheduler_options

    policy, resolution = _scheduler_fixture(tmp_path)
    package = tmp_path / "package"
    package.mkdir(mode=0o700)
    result = _native()._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            package / "cache",
            stage_jobs=0,
            extra={"package_roots": [str(package)]},
        ),
    )
    assert result["status"] == "failed"
    assert "package root" in result["reason"]
    assert not list(package.iterdir())


@pytest.mark.parametrize(
    "precision, target, source, expected",
    [
        ("float32", "automatic", "package", "package"),
        ("float32", "automatic", "user-cache", "failed"),
        ("float32", "native", "package", "failed"),
        ("float32", "explicit-flags", "package", "failed"),
        ("float32", "no-v3", "package", "failed"),
        ("float64", "automatic", "package", "failed"),
    ],
)
def test_mh1_explicit_portable_package_is_only_an_automatic_fp32_probe(
    tmp_path, monkeypatch, precision, target, source, expected
):
    from symmetrix.mh1_pipeline_artifact import resolve_mh1_stage_set_bundle

    native = _native()
    requested = "native" if target == "native" else "automatic"
    candidates = (
        jit.HostJitPolicy(requested, "native", "native", ("-march=native",), ()),
    )
    if target == "automatic":
        candidates += (
            jit.HostJitPolicy(
                "automatic",
                "portable",
                "x86-64-v3",
                ("-ffast-math", "-march=x86-64-v3"),
                (),
            ),
        )
    if target == "explicit-flags":
        candidates = (
            jit.HostJitPolicy(
                "automatic", "explicit-flags", "x86-64-v3", ("-march=x86-64-v3",), ()
            ),
        )
    monkeypatch.setattr(jit, "host_policy_candidates", lambda: candidates)
    monkeypatch.setattr(native, "_resolve_mh1_stage_set", lambda model, policy: policy)
    monkeypatch.setattr(native, "_retarget_mh1_stage_set", lambda base, policy: policy)
    probes = []

    def lookup(policy, options):
        tier = policy["host_policy"]["requested"]
        probes.append((tier, options["compile_on_miss"]))
        if tier == "portable":
            assert not options["requested_roots"]
            assert options["stage_jobs"] == 0
            assert policy["cxx_flags"] == [*candidates[-1].flags, "-fopenmp"]
            return {"status": "ready", "outcomes": [{"source": source}]}
        return {"status": "failed"}

    monkeypatch.setattr(native, "_resolve_stage_set", lookup)
    result = resolve_mh1_stage_set_bundle(
        {"model_type": "MACE_Nonlinear", "interactions": [{}, {}]},
        evaluator=None,
        target="host",
        precision=precision,
        package_roots=(tmp_path,),
        requested_roots=(tmp_path / "requested",),
        compile_policy="prepare-on-miss",
    )
    assert (result["source"] or result["status"]) == expected
    ordinary = [(requested, False)] * len(candidates)
    if target == "automatic" and precision == "float32":
        ordinary.append(("portable", False))
    if expected == "failed":
        ordinary.extend([(requested, True)] * len(candidates))
    assert probes == ordinary


def test_standalone_portable_mh1_package_runs_automatic_ase(tmp_path, monkeypatch):
    """Exercise the standalone producer and calculator with independent policies."""
    import numpy as np
    from symmetrix import Symmetrix
    from symmetrix.mh1_pipeline_stages import stage_order

    executable = os.environ.get("SYMMETRIX_STAGE_PREPARE_EXECUTABLE")
    if not executable or shutil.which("c++") is None:
        pytest.skip("needs the standalone stage prepare executable and a host compiler")
    if _native()._kokkos_default_execution_space() not in {"OpenMP", "Serial"}:
        pytest.skip("needs a CPU backend")
    for variable in (
        jit.HOST_TARGET_ENVIRONMENT_VARIABLE,
        jit.HOST_FLAGS_ENVIRONMENT_VARIABLE,
        jit.HOST_FP_MODE_ENVIRONMENT_VARIABLE,
        "SYMMETRIX_STAGE_PACKAGE_ROOTS",
    ):
        monkeypatch.delenv(variable, raising=False)
    if not any(c.selected == "portable" for c in jit.host_policy_candidates()):
        pytest.skip("automatic host policy requires x86-64-v3 for portable packages")

    from test_mh1 import (
        MACECalculator,
        MH1_GENERATED_FLOAT32_ATOL,
        _generalized_mh1_atoms,
        _make_generalized_mh1,
    )
    from test_prepare_cli_compatibility import _private_root, _run, _sentinel_compiler

    model, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    installed = tmp_path / "symmetrix"
    root = _private_root(installed / "_stage_artifacts")
    result = _run(
        Path(executable),
        path,
        output_root=root,
        cache_root=_private_root(tmp_path / "producer"),
        directory=tmp_path,
        pipeline="mh1",
        stage_jobs=2,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    atoms = _generalized_mh1_atoms()
    properties = ["energy", "forces", "stress"]
    reference = MACECalculator(models=model, device="cpu", default_dtype="float64")
    reference.calculate(atoms.copy(), properties=properties)

    cache = _private_root(tmp_path / "consumer")
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(cache))
    monkeypatch.setenv("CXX", str(_sentinel_compiler(tmp_path)))
    monkeypatch.setattr(jit.resources, "files", lambda name: _Traversable(installed))
    calculator = Symmetrix(str(path), dtype="float32", execution_pipeline="staged")
    calculator.calculate(atoms, properties=properties)
    records = calculator._mh1_pipeline_records
    assert set(records) == set(stage_order())
    for row in records.values():
        assert row["source"] == "package" and row["source_free"]
        assert Path(row["path"]).parent == root / row["stage_key"]
    assert calculator._mh1_session.state_summary()["finished"]
    assert calculator.evaluator.factorized_fallback_evaluation_count == 0
    for name in properties:
        assert np.isfinite(calculator.results[name]).all()
        np.testing.assert_allclose(
            calculator.results[name],
            reference.results[name],
            atol=MH1_GENERATED_FLOAT32_ATOL,
            rtol=0,
        )
    assert not any(cache.iterdir())
    assert not (tmp_path / "compiler-launches.log").exists()


def test_standalone_mh0_portable_reuse_and_partial_miss(tmp_path, monkeypatch):
    """Resolve the producer's keys independently after a learned-table change."""
    from symmetrix.foundation_pipeline_artifact import resolve_foundation_stage_set
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry

    executable = os.environ.get("SYMMETRIX_STAGE_PREPARE_EXECUTABLE")
    if not executable or shutil.which("c++") is None:
        pytest.skip("needs the standalone stage prepare executable and a host compiler")
    if _native()._kokkos_default_execution_space() not in {"OpenMP", "Serial"}:
        pytest.skip("needs a CPU backend")
    for variable in (
        jit.HOST_TARGET_ENVIRONMENT_VARIABLE,
        jit.HOST_FLAGS_ENVIRONMENT_VARIABLE,
        jit.HOST_FP_MODE_ENVIRONMENT_VARIABLE,
        "SYMMETRIX_STAGE_PACKAGE_ROOTS",
    ):
        monkeypatch.delenv(variable, raising=False)
    if not any(c.selected == "portable" for c in jit.host_policy_candidates()):
        pytest.skip("automatic host policy requires x86-64-v3 for portable packages")

    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    from e3nn import o3
    from test_extract_mace_data import _small_mace_model
    from test_prepare_cli_compatibility import _private_root, _run, _sentinel_compiler
    from symmetrix.extract_mace_data import _extract_single_head_data

    model = _small_mace_model(
        hidden_irreps=o3.Irreps("32x0e + 32x1o"), MLP_irreps=o3.Irreps("16x0e")
    )
    data = _extract_single_head_data(model)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    installed = tmp_path / "symmetrix"
    root = _private_root(installed / "_stage_artifacts")
    result = _run(
        Path(executable),
        path,
        output_root=root,
        cache_root=_private_root(tmp_path / "producer"),
        directory=tmp_path,
        stage_jobs=2,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    expected = {r["stage"]: r["stage_key"] for r in json.loads(result.stdout)["stages"]}
    with torch.no_grad():
        model.readouts[-1].linear_1.weight.mul_(1.5)
    other = _extract_single_head_data(model)
    assert data["readout_2_weights_1"] != other["readout_2_weights_1"]
    registry = load_foundation_stage_registry(None)
    monkeypatch.setenv("CXX", str(_sentinel_compiler(tmp_path)))
    monkeypatch.setattr(jit.resources, "files", lambda name: _Traversable(installed))

    def resolve(payload, name):
        cache = _private_root(tmp_path / name)
        selection = resolve_foundation_stage_set(
            None,
            payload,
            variants=registry.HOST_STAGE_VARIANTS,
            registry=registry,
            precision="float32",
            cache_root=cache,
            compile_policy="package-only",
        )
        assert not any(cache.iterdir())
        assert not (tmp_path / "compiler-launches.log").exists()
        return selection

    for name, payload in (("first", data), ("second", other)):
        selection = resolve(payload, name)
        assert selection["source"] == "package", selection.get("reason")
        assert selection["policy"]["abi"]["version"] == 8
        assert selection["lookup"]["row_package_hits"] == len(expected) == 9
        for row in selection["lookup"]["outcomes"]:
            assert row["source_free"] and row["source"] == "package"
            assert row["record"]["stage_key"] == expected[row["stage"]]

    changed = _extract_single_head_data(model, r1_num_spline_points=128)
    refused = resolve(changed, "novel")
    assert refused["status"] == "failed"
    assert "portable/portable missing r1_forward, r1_reverse" in refused["reason"]
    monkeypatch.setenv(jit.HOST_TARGET_ENVIRONMENT_VARIABLE, "native")
    assert resolve(data, "native")["status"] == "failed"
