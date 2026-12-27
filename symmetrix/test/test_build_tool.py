import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TOOLS_ROOT = REPOSITORY_ROOT / "tools"
sys.path.insert(0, str(TOOLS_ROOT))

build_command = importlib.import_module("_symmetrix_build.command")
build_cli = importlib.import_module("_symmetrix_build.cli")
build_detect = importlib.import_module("_symmetrix_build.detect")
build_lammps = importlib.import_module("_symmetrix_build.lammps_build")
build_manifest = importlib.import_module("_symmetrix_build.manifest")
build_matrix = importlib.import_module("_symmetrix_build.matrix")
build_package_identity = importlib.import_module("_symmetrix_build.package_identity")
build_python = importlib.import_module("_symmetrix_build.python_build")
build_sdist = importlib.import_module("_symmetrix_build.sdist_build")
build_source_provenance = importlib.import_module("_symmetrix_build.source_provenance")
build_targets = importlib.import_module("_symmetrix_build.targets")
build_wheel_audit = importlib.import_module("_symmetrix_build.wheel_audit")
release_check = importlib.import_module("check_release_metadata")

BuildError = build_command.BuildError
CommandResult = build_command.CommandResult
CommandRunner = build_command.CommandRunner
DetectionRequest = build_detect.DetectionRequest
DeviceProbe = build_detect.DeviceProbe
detect_target = build_detect.detect_target
probe_devices = build_detect.probe_devices
lammps_cmake_definitions = build_lammps.lammps_cmake_definitions
lammps_build_invocation = build_lammps.lammps_build_invocation
lammps_source_provenance = build_lammps.lammps_source_provenance
parse_lammps_version = build_lammps.parse_lammps_version
probe_mpi_gpu_awareness = build_lammps.probe_mpi_gpu_awareness
reuse_lammps_qualification = build_lammps.reuse_lammps_qualification
run_lammps_build = build_lammps.run_lammps_build
symmetrix_source_fingerprint = build_source_provenance.symmetrix_source_fingerprint
validate_lammps_source = build_lammps.validate_lammps_source
TargetManifest = build_manifest.TargetManifest
Toolchain = build_manifest.Toolchain
cmake_definitions = build_python.cmake_definitions
build_environment = build_python.build_environment
prepare_build_directory = build_python.prepare_build_directory
python_build_invocation = build_python.python_build_invocation
verify_python_cmake_provenance = build_python.verify_python_cmake_provenance
verify_frontend_installed = build_python.verify_frontend_installed
package_identity = build_package_identity.package_identity
Architecture = build_targets.Architecture
cuda_architecture = build_targets.cuda_architecture
hip_architecture = build_targets.hip_architecture
validate_cuda_target_for_toolkit = build_targets.validate_cuda_target_for_toolkit
audit_wheel = build_wheel_audit.audit_wheel


@pytest.fixture(autouse=True)
def _linux_x86_64_build_host(monkeypatch):
    # Detection logic is qualified for Linux x86-64 hosts; simulate one so the
    # policy checks below run identically on developer machines of any OS.
    monkeypatch.setattr(build_detect.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_detect.platform, "machine", lambda: "x86_64")


@pytest.mark.parametrize(
    ("system", "machine"), [("Darwin", "arm64"), ("Linux", "aarch64")]
)
def test_detection_rejects_unqualified_build_hosts(monkeypatch, system, machine):
    monkeypatch.setattr(build_detect.platform, "system", lambda: system)
    monkeypatch.setattr(build_detect.platform, "machine", lambda: machine)

    with pytest.raises(BuildError, match="Linux x86-64 only"):
        build_detect._validate_host()


class FakeRunner:
    def __init__(self, executables, results):
        self.executables = executables
        self.results = results

    def which(self, command):
        return self.executables.get(command)

    def run(self, args, **_kwargs):
        normalized = tuple(os.fspath(value) for value in args)
        key = (Path(normalized[0]).name, *normalized[1:])
        returncode, stdout, stderr = self.results[key]
        return CommandResult(normalized, returncode, stdout, stderr)

    def run_logged(self, args, log_path, **_kwargs):
        result = self.run(args)
        Path(log_path).write_text(result.output)
        return result


def _executable(path):
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return str(path)


def _manifest(backend="cpu", target="native"):
    if backend == "cpu":
        architecture = Architecture(target, target, "NATIVE", target)
        host_target = target
        toolkit_root = ""
    elif backend == "cuda":
        architecture = cuda_architecture(target, "")
        host_target = "none"
        toolkit_root = "/usr/local/cuda"
    else:
        architecture = hip_architecture(target, "")
        host_target = "none"
        toolkit_root = "/opt/rocm"
    return TargetManifest(
        backend=backend,
        architecture=architecture,
        toolchain=Toolchain(
            cxx="/usr/bin/c++",
            cxx_version="test compiler",
            host_cxx="/usr/bin/g++" if backend == "cuda" else "",
            cmake="/usr/bin/cmake",
            cmake_version="4.2.0",
            generator="Unix Makefiles",
            fortran="/usr/bin/gfortran" if backend == "cpu" else "",
            toolkit_root=toolkit_root,
            toolkit_version=(
                "13.3" if backend == "cuda" else ("7.0" if backend == "hip" else "")
            ),
            runtime_library_dirs=(
                ("/opt/rocm/core-test/lib",) if backend == "hip" else ()
            ),
        ),
        python_executable=sys.executable,
        python_abi=sys.implementation.cache_tag,
        host_target=host_target,
        blas_policy="openblas" if backend == "cpu" else "auto",
        blas_root="",
        device_probe="test",
        visible_devices=(architecture.device_target,),
    )


def _lammps_source(root, *, with_wrapper=False, version="10 Dec 2025", packages=()):
    (root / "src/KOKKOS").mkdir(parents=True)
    (root / "cmake").mkdir()
    (root / "src/version.h").write_text(f'#define LAMMPS_VERSION "{version}"\n')
    (root / "cmake/CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.27)\n")
    for package in packages:
        (root / "src" / package).mkdir()
    if with_wrapper:
        wrapper = root / "lib/kokkos/bin/nvcc_wrapper"
        wrapper.parent.mkdir(parents=True)
        _executable(wrapper)
    return root


@pytest.mark.parametrize(
    ("value", "normalized"),
    (("8.6", "sm86"), ("sm_120", "sm120"), ("120", "sm120")),
)
def test_cuda_target_normalization(value, normalized):
    assert cuda_architecture(value, "").device_target == normalized


def test_cuda_12_supports_volta70():
    architecture = cuda_architecture("sm70", "")

    validate_cuda_target_for_toolkit("12.9", architecture.device_target)

    assert architecture.kokkos_trait == "VOLTA70"
    assert architecture.compiler_target == "sm_70"


def test_cuda_13_rejects_volta70():
    with pytest.raises(BuildError, match="use a CUDA 12 toolkit for Volta"):
        validate_cuda_target_for_toolkit("13.3", "sm70")


def test_dtk_probe_uses_visible_gpu_when_enumerator_lists_multiple_targets(tmp_path):
    runner = FakeRunner(
        {
            "rocm_agent_enumerator": _executable(tmp_path / "rocm_agent_enumerator"),
            "rocminfo": _executable(tmp_path / "rocminfo"),
        },
        {
            ("rocm_agent_enumerator",): (0, "gfx000\ngfx906\ngfx928\ngfx938\n", ""),
            ("rocminfo",): (0, "  Name: Hygon C86\n  Name: gfx928\n", ""),
        },
    )
    devices = probe_devices(runner)
    assert devices.amd == ("gfx928",)
    assert devices.amd_command == str(tmp_path / "rocminfo")


def test_hygon_dcu_target_and_toolchain(tmp_path):
    root = tmp_path / "dtk-26.04"
    (root / "llvm/bin").mkdir(parents=True)
    (root / "bin").mkdir()
    (root / ".info").mkdir()
    (root / ".info/version").write_text("26.04.1\n")
    dcc = _executable(root / "llvm/bin/dcc")
    (root / "bin/hipcc").symlink_to(dcc)
    _executable(root / "bin/hipconfig")
    runner = FakeRunner(
        {"hipcc": str(root / "bin/hipcc")},
        {
            ("dcc", "--version"): (0, "dcc version: 25.10.0-0", ""),
            ("hipconfig", "--version"): (0, "6.3.26113", ""),
        },
    )
    toolchain = build_detect._hip_toolchain(
        DetectionRequest(), runner, "cmake", "3.29.2"
    )
    assert toolchain.toolkit_root == str(root)
    assert toolchain.toolkit_version == "6.3"
    assert toolchain.toolkit_family == "dtk"
    assert toolchain.toolkit_release == "26"
    architecture = hip_architecture("gfx928:sramecc+:xnack-", "")
    assert architecture.device_target == architecture.compiler_target == "gfx928"
    assert architecture.kokkos_trait == "AMD_GFX908"
    manifest = TargetManifest(
        backend="hip",
        architecture=architecture,
        toolchain=toolchain,
        python_executable="/usr/bin/python3",
        python_abi="cp312-cp312",
        host_target="none",
        blas_policy="auto",
        blas_root="",
        device_probe="rocminfo",
        visible_devices=("gfx928",),
    )
    identity = package_identity(manifest)
    assert identity.toolkit == "dtk26"
    assert identity.selector == "dtk26-gfx928"
    assert identity.distribution == "symmetrix-xl-dtk26-gfx928"
    assert identity.package == "symmetrix_backend_dtk26_gfx928"
    assert identity.module == "_native_dtk26_gfx928"

    spec = build_matrix.parse_matrix_spec("dtk:26:gfx928")
    assert spec.normalized == "dtk:26:gfx928"
    assert spec.backend == "hip"
    assert spec.toolkit_family == "dtk"
    assert spec.toolkit_major == "26"
    build_matrix.verify_matrix_target(spec, manifest)

    with pytest.raises(BuildError, match="requires DTK major 25"):
        build_matrix.verify_matrix_target(
            build_matrix.parse_matrix_spec("dtk:25:gfx928"), manifest
        )
    with pytest.raises(BuildError, match="requires upstream ROCm, not Hygon DTK"):
        build_matrix.verify_matrix_target(
            build_matrix.parse_matrix_spec("hip:6:gfx928"), manifest
        )

    bw_arch = hip_architecture("gfx936:sramecc+:xnack-", "")
    assert bw_arch.device_target == bw_arch.compiler_target == "gfx936"
    assert bw_arch.kokkos_trait == "AMD_GFX908"
    bw_manifest = replace(manifest, architecture=bw_arch, visible_devices=("gfx936",))
    bw_identity = package_identity(bw_manifest)
    assert bw_identity.selector == "dtk26-gfx936"
    assert bw_identity.distribution == "symmetrix-xl-dtk26-gfx936"
    bw_spec = build_matrix.parse_matrix_spec("dtk:26:gfx936")
    assert bw_spec.normalized == "dtk:26:gfx936"
    build_matrix.verify_matrix_target(bw_spec, bw_manifest)


def test_hip_wheel_install_rpath_is_portable(tmp_path):
    manifest = _manifest("hip", target="gfx928")
    manifest = replace(
        manifest,
        toolchain=replace(
            manifest.toolchain,
            toolkit_root="/opt/dtk-26.04",
            toolkit_version="6.3",
            toolkit_family="dtk",
            toolkit_release="26",
            runtime_library_dirs=("/opt/dtk-26.04/lib",),
        ),
    )
    wheel_invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build-wheel",
        wheel_directory=tmp_path / "wheels",
    )
    assert any(
        arg == "--config-settings=cmake.define.CMAKE_INSTALL_RPATH=$ORIGIN"
        for arg in wheel_invocation.command
    )
    assert any(
        arg == "--config-settings=cmake.define.CMAKE_BUILD_RPATH=/opt/dtk-26.04/lib"
        for arg in wheel_invocation.command
    )


def test_wheel_audit_hip_dtk_boundary(tmp_path, monkeypatch):
    audit_dcu_module = importlib.import_module("audit_dcu_release_wheel")

    wheel = (
        tmp_path
        / "symmetrix_xl_dtk26_gfx928-0.3.0-cp312-cp312-manylinux_2_28_x86_64.whl"
    )
    pkg = "symmetrix_backend_dtk26_gfx928"
    src_hash = "a" * 64
    native_hash = "b" * 64
    commit = "c" * 40
    descriptor = {
        "schema_version": 1,
        "selector": "dtk26-gfx928",
        "backend": "hip",
        "architecture": "gfx928",
        "distribution": "symmetrix-xl-dtk26-gfx928",
        "frontend_version": "0.3.0",
        "native_abi": 1,
        "package": pkg,
        "module": "_native_dtk26_gfx928",
        "toolkit": "dtk26",
        "source_commit": commit,
        "source_content_sha256": src_hash,
        "native_source_content_sha256": native_hash,
        "source_dirty": False,
    }
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: symmetrix-xl-dtk26-gfx928\n"
        "Version: 0.3.0\n"
        "Requires-Dist: symmetrix-xl==0.3.0\n"
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{pkg}/__init__.py", "")
        archive.writestr(f"{pkg}/backend.json", json.dumps(descriptor))
        archive.writestr(
            f"{pkg}/_native_dtk26_gfx928.cpython-312-x86_64-linux-gnu.so", b"not-an-elf"
        )
        archive.writestr("symmetrix_xl_dtk26_gfx928-0.3.0.dist-info/METADATA", metadata)

    audit_wheel(wheel)

    # Bundled vendor HIP/DTK runtime payload must be rejected.
    bad_wheel = tmp_path / "bad_bundled.whl"
    with zipfile.ZipFile(wheel, "r") as src, zipfile.ZipFile(bad_wheel, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info))
        dst.writestr(f"{pkg}/libamdhip64.so.6", b"vendor-hip")
    with pytest.raises(
        BuildError, match="bundled HIP/DTK runtime library is forbidden"
    ):
        audit_wheel(bad_wheel)

    # Non-$ORIGIN RPATH/RUNPATH must be rejected by the ELF boundary audit.
    fake_elf = tmp_path / "member.so"
    fake_elf.write_bytes(b"\x7fELF")
    monkeypatch.setattr(
        build_wheel_audit.shutil, "which", lambda _name: "/usr/bin/readelf"
    )
    monkeypatch.setattr(
        build_wheel_audit.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=" 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN]\n",
            stderr="",
        ),
    )
    build_wheel_audit.audit_external_hip_boundary(fake_elf)

    monkeypatch.setattr(
        build_wheel_audit.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=" 0x000000000000001d (RUNPATH) Library runpath: [/opt/dtk-26.04/lib]\n",
            stderr="",
        ),
    )
    with pytest.raises(BuildError, match="non-portable HIP/DTK RPATH/RUNPATH"):
        build_wheel_audit.audit_external_hip_boundary(fake_elf)

    # audit_dcu_wheel validates exact DCU package metadata & catalog contract.
    dcu_wheel = tmp_path / "dcu_contract.whl"
    catalog = {
        "artifacts": [
            {
                "identity": {"artifact_id": "r0-fwd-gfx928"},
                "build_provenance": {"source_content_sha256": f"sha256:{src_hash}"},
            }
        ]
    }
    with zipfile.ZipFile(wheel, "r") as src, zipfile.ZipFile(dcu_wheel, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info))
        dst.writestr(f"{pkg}/_operator_artifacts/catalog.json", json.dumps(catalog))
    monkeypatch.setattr(audit_dcu_module, "audit_wheel", lambda _w: None)
    audited = audit_dcu_module.audit_dcu_wheel(
        dcu_wheel, dtk_major="26", target="gfx928"
    )
    assert audited["selector"] == "dtk26-gfx928"
    assert audited["artifacts"] == 1


def test_hip_target_keeps_exact_compiler_target():
    architecture = hip_architecture("gfx1151:sramecc+", "")
    assert architecture.device_target == "gfx1151"
    assert architecture.kokkos_trait == "AMD_GFX1100"
    assert architecture.compiler_target == "gfx1151"


def test_probe_retains_unsupported_targets_for_selected_backend_validation(tmp_path):
    nvidia_smi = _executable(tmp_path / "nvidia-smi")
    rocm_probe = _executable(tmp_path / "rocm_agent_enumerator")
    runner = FakeRunner(
        {
            "nvidia-smi": nvidia_smi,
            "rocm_agent_enumerator": rocm_probe,
        },
        {
            (
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ): (0, "9.9\n", ""),
            ("rocm_agent_enumerator",): (
                0,
                "diagnostic text\ngfx000\ngfx9999:sramecc+\n",
                "",
            ),
        },
    )

    devices = probe_devices(runner)

    assert devices.nvidia == ("sm99",)
    assert devices.amd == ("gfx9999",)


def test_detection_rejects_mixed_vendors_before_toolchain_probe():
    with pytest.raises(BuildError, match="both NVIDIA and AMD"):
        detect_target(
            DetectionRequest(),
            repo_root=REPOSITORY_ROOT,
            devices=DeviceProbe(("sm120",), ("gfx1151",)),
            runner=FakeRunner({}, {}),
        )


def test_detection_rejects_heterogeneous_selected_backend(tmp_path):
    cmake = _executable(tmp_path / "cmake")
    with pytest.raises(BuildError, match="heterogeneous"):
        detect_target(
            DetectionRequest(backend="cuda"),
            repo_root=REPOSITORY_ROOT,
            devices=DeviceProbe(("sm86", "sm120"), ()),
            runner=FakeRunner(
                {"cmake": cmake},
                {("cmake", "--version"): (0, "cmake version 4.2.0\n", "")},
            ),
        )


def test_manifest_round_trip_preserves_fingerprint(tmp_path):
    manifest = _manifest("hip", "gfx1151")
    path = tmp_path / "target.json"

    manifest.write(path)
    loaded = TargetManifest.read(path)

    assert loaded == manifest
    assert loaded.fingerprint == manifest.fingerprint


def test_manifest_replay_preserves_automatic_target_evidence(tmp_path):
    manifest = _manifest("hip", "gfx1151")
    manifest = replace(
        manifest,
        architecture=replace(manifest.architecture, requested="auto"),
        device_probe="/qualified/rocm_agent_enumerator",
    )
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=None,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas=None,
        mkl_root=None,
    )

    request, devices = build_cli._base_request(args)

    assert request.arch == "auto"
    assert devices.amd == ("gfx1151",)
    assert devices.amd_command == manifest.device_probe


@pytest.mark.parametrize(
    ("original_backend", "new_backend"),
    (("cpu", "cuda"), ("cuda", "cpu"), ("hip", "cpu")),
)
def test_cross_backend_manifest_replay_resets_backend_specific_fields(
    tmp_path, original_backend, new_backend
):
    targets = {"cpu": "x86-64-v3", "cuda": "sm120", "hip": "gfx1151"}
    manifest = _manifest(original_backend, targets[original_backend])
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=new_backend,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas=None,
        mkl_root=None,
    )

    request, devices = build_cli._base_request(args)

    assert request.arch == "auto"
    assert request.cpu_target == "native"
    assert request.cxx == ""
    assert request.host_cxx == ""
    assert request.cuda_root == ""
    assert request.rocm_root == ""
    assert request.generator == manifest.toolchain.generator
    assert devices is None


def test_cross_backend_manifest_replay_honors_explicit_overrides(tmp_path):
    manifest = _manifest("cpu", "x86-64-v3")
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend="cuda",
        arch="sm120",
        cpu_target="none",
        cuda_root=Path("/explicit/cuda"),
        rocm_root=None,
        cxx=Path("/explicit/nvcc_wrapper"),
        host_cxx=Path("/explicit/g++"),
        generator="Ninja",
        blas=None,
        mkl_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert request.arch == "sm120"
    assert request.cpu_target == "none"
    assert request.cuda_root == "/explicit/cuda"
    assert request.cxx == "/explicit/nvcc_wrapper"
    assert request.host_cxx == "/explicit/g++"
    assert request.generator == "Ninja"


@pytest.mark.parametrize(
    ("policy", "expected"),
    (
        ("openblas", "openblas"),
        ("mkl_gnu_thread", "mkl"),
        ("mkl_sequential", "mkl-sequential"),
    ),
)
def test_cpu_manifest_replay_preserves_blas_policy(tmp_path, policy, expected):
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy=policy,
        blas_root=("/opt/mkl" if policy.startswith("mkl_") else ""),
    )
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=None,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas=None,
        mkl_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert request.blas == expected
    assert request.mkl_root == manifest.blas_root


def test_cpu_manifest_replay_inherits_openblas_root(tmp_path):
    manifest = replace(
        _manifest("cpu", "x86-64-v4"),
        blas_policy="openblas",
        blas_root="/opt/openblas",
    )
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=None,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas=None,
        mkl_root=None,
        openblas_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert (request.blas, request.openblas_root) == ("openblas", "/opt/openblas")


def test_cpu_manifest_replay_drops_openblas_root_for_mkl_override(tmp_path):
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy="openblas",
        blas_root="/opt/openblas",
    )
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=None,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas="mkl",
        mkl_root=Path("/opt/mkl"),
        openblas_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert request.blas == "mkl"
    assert request.mkl_root == "/opt/mkl"
    assert request.openblas_root == ""


def test_cpu_manifest_replay_does_not_offer_openblas_root_as_mkl_root(tmp_path):
    """A recorded OpenBLAS prefix must not be replayed as an explicit MKL root.

    An explicit MKL root disables the MKLROOT and standard-location search, so
    leaking one makes `--blas mkl` fail on a host where MKL would otherwise be
    discovered.
    """
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy="openblas",
        blas_root="/opt/openblas",
    )
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend=None,
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas="mkl",
        mkl_root=None,
        openblas_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert request.blas == "mkl"
    assert request.mkl_root == ""
    assert request.openblas_root == ""


def test_matrix_child_commands_forward_openblas_root_for_cpu_targets(tmp_path):
    cpu_spec = build_matrix.parse_matrix_spec("cpu:x86-64-v4")
    cuda_spec = build_matrix.parse_matrix_spec("cuda:12:sm86")

    for command in build_matrix.child_commands(
        cpu_spec,
        script=tmp_path / "symmetrix_build.py",
        wheel_directory=tmp_path / "dist",
        build_root=tmp_path / "build",
        openblas_root=Path("/opt/openblas"),
        prebuilt_operator_artifacts="r0",
    ):
        assert command[command.index("--openblas-root") + 1] == "/opt/openblas"
        assert command[command.index("--prebuilt-operator-artifacts") + 1] == "r0"

    for command in build_matrix.child_commands(
        cuda_spec,
        script=tmp_path / "symmetrix_build.py",
        wheel_directory=tmp_path / "dist",
        openblas_root=Path("/opt/openblas"),
    ):
        assert "--openblas-root" not in command


def _compile_probe_stub(base, compiler, config, name):
    """Compile a stub shared library exporting ``openblas_get_config``."""
    source = base / f"{name}.c"
    source.write_text(
        "#include <stddef.h>\n"
        f'const char* openblas_get_config(void) {{ return "{config}"; }}\n'
    )
    library = base / f"libopenblas_{name}.so"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", str(library), str(source)],
        check=True,
        capture_output=True,
    )
    return library


def test_openblas_probe_reads_a_real_library_config_string(tmp_path):
    """Exercise the real child-process probe, not a monkeypatched helper.

    A revert experiment that neutered the probe script left the suite green, so
    the success path of the probe itself needs its own coverage: build stub
    libraries that export ``openblas_get_config`` and let the probe read them.
    """
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler available for the probe stub")

    openmp_library = _compile_probe_stub(
        tmp_path, compiler, "OpenBLAS 0.3.30 USE_OPENMP ZEN", "openmp"
    )
    pthread_library = _compile_probe_stub(
        tmp_path, compiler, "OpenBLAS 0.3.30 ZEN", "pthread"
    )

    assert "USE_OPENMP" in build_detect._openblas_config_string(str(openmp_library))
    assert build_detect._openblas_uses_openmp(str(openmp_library))
    assert not build_detect._openblas_uses_openmp(str(pthread_library))


def test_explicit_invalid_mkl_root_does_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("MKLROOT", "/opt/intel/oneapi/mkl/latest")

    with pytest.raises(BuildError, match="no MKLROOT"):
        build_detect._cpu_blas_policy("mkl", str(tmp_path / "missing"))


def test_automatic_blas_prefers_openblas(monkeypatch):
    monkeypatch.setattr(
        build_detect.ctypes.util, "find_library", lambda name: f"lib{name}.so"
    )
    # No discoverable OpenBLAS prefix: the policy falls back to the system
    # library exactly as before.
    monkeypatch.setattr(build_detect, "_OPENBLAS_CANDIDATE_ROOTS", ())

    assert build_detect._cpu_blas_policy("auto") == ("openblas", "")


def _openblas_prefix(base, variants, library_name="libopenblas.so"):
    """Build a fake OpenBLAS prefix with the given variant directories."""
    root = base / "openblas"
    for variant in variants:
        library_dir = root / "lib/x86_64-linux-gnu" / variant
        include_dir = root / "include/x86_64-linux-gnu" / variant
        library_dir.mkdir(parents=True)
        include_dir.mkdir(parents=True)
        (library_dir / library_name).write_bytes(b"shared")
        (include_dir / "cblas.h").write_text("/* cblas */\n")
    return root


def test_automatic_blas_selects_discovered_openmp_openblas(tmp_path, monkeypatch):
    root = _openblas_prefix(tmp_path, ("openblas-openmp", "openblas-pthread"))
    monkeypatch.setattr(build_detect, "_OPENBLAS_CANDIDATE_ROOTS", (str(root),))
    monkeypatch.setattr(build_detect.ctypes.util, "find_library", lambda name: None)
    monkeypatch.setattr(
        build_detect,
        "_openblas_config_string",
        lambda library: "OpenBLAS 0.3.30 USE_OPENMP ZEN MAX_THREADS=32",
    )

    policy, selected_root = build_detect._cpu_blas_policy("auto")

    assert policy == "openblas"
    assert selected_root == str(root.resolve())
    assert "openmp" in build_detect._openblas_installation(selected_root)[1]


def test_automatic_blas_ignores_pthread_only_installation(tmp_path, monkeypatch):
    root = _openblas_prefix(tmp_path, ("openblas-pthread",))
    monkeypatch.setattr(build_detect, "_OPENBLAS_CANDIDATE_ROOTS", (str(root),))
    monkeypatch.setattr(
        build_detect.ctypes.util, "find_library", lambda name: f"lib{name}.so"
    )
    monkeypatch.setattr(
        build_detect,
        "_openblas_config_string",
        lambda library: "OpenBLAS 0.3.30 ZEN MAX_THREADS=32",
    )
    monkeypatch.setattr(
        build_detect, "_openblas_links_openmp_runtime", lambda library: False
    )

    # A pthread-only installation keeps the previous behaviour: system default
    # OpenBLAS without a pinned root.
    assert build_detect._cpu_blas_policy("auto") == ("openblas", "")


def test_openblas_discovery_prefers_a_later_openmp_prefix(tmp_path, monkeypatch):
    """A pthread build in an earlier root must not shadow a later OpenMP one."""
    pthread = _openblas_prefix(tmp_path / "first", ("openblas-pthread",))
    openmp = _openblas_prefix(tmp_path / "second", ("openblas-openmp",))
    monkeypatch.setattr(
        build_detect, "_OPENBLAS_CANDIDATE_ROOTS", (str(pthread), str(openmp))
    )
    monkeypatch.setattr(
        build_detect,
        "_openblas_config_string",
        lambda library: "USE_OPENMP" if "openmp" in library else "OpenBLAS",
    )
    monkeypatch.setattr(build_detect.ctypes.util, "find_library", lambda name: None)

    assert build_detect._cpu_blas_policy("auto") == ("openblas", str(openmp.resolve()))


def test_openblas_discovery_skips_prefixes_without_cblas(tmp_path, monkeypatch):
    root = tmp_path / "openblas"
    (root / "lib/openblas-openmp").mkdir(parents=True)
    (root / "lib/openblas-openmp/libopenblas.so").write_bytes(b"shared")
    monkeypatch.setattr(build_detect, "_OPENBLAS_CANDIDATE_ROOTS", (str(root),))

    assert build_detect._discover_openblas_installation() is None


def test_openblas_root_accepts_upstream_library_name(tmp_path):
    """A prefix without the development symlinks still validates."""
    root = tmp_path / "openblas"
    (root / "lib").mkdir(parents=True)
    (root / "include").mkdir(parents=True)
    (root / "lib/libopenblas_zenp-r0.3.30.so").write_bytes(b"shared")
    (root / "include/cblas.h").write_text("/* cblas */\n")

    _, library, library_dir, _ = build_detect._openblas_installation(str(root))

    assert library.endswith("libopenblas_zenp-r0.3.30.so")
    assert library_dir == str(root / "lib")


def test_openblas_root_rejects_versioned_soname_without_link_name(tmp_path):
    root = tmp_path / "openblas"
    (root / "lib").mkdir(parents=True)
    (root / "include").mkdir(parents=True)
    (root / "lib/libopenblas.so.0").write_bytes(b"shared")
    (root / "include/cblas.h").write_text("/* cblas */\n")

    with pytest.raises(BuildError, match="linkable"):
        build_detect._openblas_installation(str(root))


def test_openblas_uses_openmp_follows_the_library_not_the_directory_name(
    tmp_path, monkeypatch
):
    """The configuration string decides; the directory name is only a hint."""
    openmp_dir = tmp_path / "lib/x86_64-linux-gnu/openblas-openmp"
    openmp_dir.mkdir(parents=True)
    library = openmp_dir / "libopenblas.so"
    library.write_bytes(b"shared")
    monkeypatch.setattr(
        build_detect, "_openblas_links_openmp_runtime", lambda path: False
    )

    monkeypatch.setattr(
        build_detect, "_openblas_config_string", lambda path: "OpenBLAS 0.3.30 ZEN"
    )
    assert not build_detect._openblas_uses_openmp(str(library))

    monkeypatch.setattr(
        build_detect,
        "_openblas_config_string",
        lambda path: "OpenBLAS 0.3.30 USE_OPENMP ZEN",
    )
    assert build_detect._openblas_uses_openmp(str(library))

    # Unreadable configuration falls back to the dynamic dependencies.
    monkeypatch.setattr(build_detect, "_openblas_config_string", lambda path: None)
    monkeypatch.setattr(
        build_detect, "_openblas_links_openmp_runtime", lambda path: True
    )
    assert build_detect._openblas_uses_openmp(str(library))


def test_damaged_library_under_a_scanned_prefix_does_not_kill_the_build(tmp_path):
    """A truncated shared object must fail soft, not by signal.

    Regression test for the blocking review finding: probing a damaged library
    in process died with SIGBUS, taking every detect/build/install invocation
    with it and printing nothing.
    """
    import glob

    source = next(
        (
            Path(candidate)
            for pattern in ("/lib/*/libm.so.6", "/usr/lib/*/libm.so.6")
            for candidate in glob.glob(pattern)
        ),
        None,
    )
    if source is None:
        pytest.skip("no system libm available to truncate")

    root = tmp_path / "openblas"
    (root / "lib").mkdir(parents=True)
    (root / "include").mkdir(parents=True)
    with source.open("rb") as handle:
        (root / "lib/libopenblas.so").write_bytes(handle.read(200_000))
    (root / "include/cblas.h").write_text("/* cblas */\n")

    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(TOOLS_ROOT)!r})\n"
        "from _symmetrix_build import detect\n"
        "from _symmetrix_build.command import BuildError\n"
        f"detect._OPENBLAS_CANDIDATE_ROOTS = ({str(root)!r},)\n"
        "detect.ctypes.util.find_library = lambda name: None\n"
        "try:\n"
        "    print('policy', detect._cpu_blas_policy('auto'))\n"
        "except BuildError as error:\n"
        "    print('builderror', error)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, (completed.returncode, completed.stderr)
    assert "policy" in completed.stdout or "builderror" in completed.stdout


def test_build_environment_prepends_pinned_openblas_library_dir(tmp_path):
    root = _openblas_prefix(tmp_path, ("openblas-openmp",))
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy="openblas",
        blas_root=str(root),
    )

    environment = build_python.build_environment(manifest)

    library_dir = build_detect._openblas_installation(str(root))[2]
    assert environment["LD_LIBRARY_PATH"].split(os.pathsep)[0] == library_dir


def test_explicit_openblas_root_selects_shared_library(tmp_path):
    root = tmp_path / "openblas"
    (root / "lib/x86_64-linux-gnu/openblas-openmp").mkdir(parents=True)
    (root / "include/x86_64-linux-gnu/openblas-openmp").mkdir(parents=True)
    (root / "lib/x86_64-linux-gnu/openblas-openmp/libopenblas.so").write_bytes(
        b"shared"
    )
    (root / "include/x86_64-linux-gnu/openblas-openmp/cblas.h").write_text(
        "/* cblas */\n"
    )

    policy, selected_root = build_detect._cpu_blas_policy(
        "openblas", openblas_root=str(root)
    )

    assert policy == "openblas"
    assert selected_root == str(root.resolve())


def test_python_cmake_definitions_select_explicit_openblas_root(tmp_path):
    root = tmp_path / "openblas"
    library_dir = root / "lib/openblas-openmp"
    include_dir = root / "include/openblas-openmp"
    library_dir.mkdir(parents=True)
    include_dir.mkdir(parents=True)
    (library_dir / "libopenblas.so").write_bytes(b"shared")
    (include_dir / "cblas.h").write_text("/* cblas */\n")
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy="openblas",
        blas_root=str(root),
    )

    definitions = cmake_definitions(manifest)

    assert definitions["SYMMETRIX_BLAS_LIBRARY"] == str(library_dir / "libopenblas.so")
    assert definitions["SYMMETRIX_BLAS_INCLUDE_DIR"] == str(include_dir)
    assert definitions["CMAKE_INSTALL_RPATH"] == str(library_dir)


def test_accelerator_static_blas_root_is_validated(tmp_path):
    root = tmp_path / "openblas"
    (root / "lib").mkdir(parents=True)
    (root / "include").mkdir()
    (root / "lib/libopenblas.a").write_bytes(b"archive")
    (root / "include/cblas.h").write_text("/* cblas */\n")

    assert build_detect._accelerator_blas_policy(str(root)) == (
        "openblas_static",
        str(root.resolve()),
    )
    assert build_detect._accelerator_blas_policy() == ("system", "")

    (root / "include/cblas.h").unlink()
    with pytest.raises(BuildError, match="include/cblas.h"):
        build_detect._accelerator_blas_policy(str(root))


def test_cpu_detection_requires_fortran(monkeypatch, tmp_path):
    monkeypatch.setattr(
        build_detect.ctypes.util,
        "find_library",
        lambda name: "libopenblas.so" if name == "openblas" else None,
    )
    cmake = _executable(tmp_path / "cmake")
    cxx = _executable(tmp_path / "g++")
    runner = FakeRunner(
        {"cmake": cmake, "g++": cxx},
        {
            ("cmake", "--version"): (0, "cmake version 4.2.0\n", ""),
            ("g++", "--version"): (0, "g++ test compiler\n", ""),
        },
    )

    with pytest.raises(BuildError, match="CPU builds require a Fortran compiler"):
        detect_target(
            DetectionRequest(backend="cpu"),
            repo_root=REPOSITORY_ROOT,
            devices=DeviceProbe((), ()),
            runner=runner,
        )


@pytest.mark.parametrize("blas", ("mkl", "mkl-sequential"))
def test_mkl_detection_requires_gfortran(tmp_path, blas):
    cmake = _executable(tmp_path / "cmake")
    cxx = _executable(tmp_path / "g++")
    flang = _executable(tmp_path / "flang")
    mkl_root = tmp_path / "mkl"
    (mkl_root / "include").mkdir(parents=True)
    (mkl_root / "lib").mkdir()
    (mkl_root / "include/mkl.h").write_text("")
    (mkl_root / "lib/libmkl_gf_lp64.so").write_text("")
    (mkl_root / "lib/libmkl_core.so").write_text("")
    (mkl_root / "lib/libmkl_gnu_thread.so").write_text("")
    (mkl_root / "lib/libmkl_sequential.so").write_text("")
    runner = FakeRunner(
        {"cmake": cmake, "g++": cxx, "flang": flang},
        {
            ("cmake", "--version"): (0, "cmake version 4.2.0\n", ""),
            ("g++", "--version"): (0, "g++ test compiler\n", ""),
        },
    )

    with pytest.raises(BuildError, match="MKL requires gfortran"):
        detect_target(
            DetectionRequest(backend="cpu", blas=blas, mkl_root=str(mkl_root)),
            repo_root=REPOSITORY_ROOT,
            devices=DeviceProbe((), ()),
            runner=runner,
        )


def test_mkl_gnu_thread_detection_requires_gnu_cxx(tmp_path):
    cmake = _executable(tmp_path / "cmake")
    clang = _executable(tmp_path / "clang++")
    gfortran = _executable(tmp_path / "gfortran")
    mkl_root = tmp_path / "mkl"
    (mkl_root / "include").mkdir(parents=True)
    (mkl_root / "lib").mkdir()
    (mkl_root / "include/mkl.h").write_text("")
    (mkl_root / "lib/libmkl_gf_lp64.so").write_text("")
    (mkl_root / "lib/libmkl_core.so").write_text("")
    (mkl_root / "lib/libmkl_gnu_thread.so").write_text("")
    runner = FakeRunner(
        {"cmake": cmake, "clang++": clang, "gfortran": gfortran},
        {
            ("cmake", "--version"): (0, "cmake version 4.2.0\n", ""),
            ("clang++", "--version"): (0, "clang version 21.1.0\n", ""),
        },
    )

    with pytest.raises(BuildError, match="GNU-threaded MKL requires a GNU C\\+\\+"):
        detect_target(
            DetectionRequest(
                backend="cpu",
                blas="mkl",
                mkl_root=str(mkl_root),
                cxx=clang,
            ),
            repo_root=REPOSITORY_ROOT,
            devices=DeviceProbe((), ()),
            runner=runner,
        )


def test_mkl_sequential_detection_accepts_clang_with_gfortran(tmp_path):
    cmake = _executable(tmp_path / "cmake")
    clang = _executable(tmp_path / "clang++")
    gfortran = _executable(tmp_path / "gfortran")
    mkl_root = tmp_path / "mkl"
    (mkl_root / "include").mkdir(parents=True)
    (mkl_root / "lib").mkdir()
    (mkl_root / "include/mkl.h").write_text("")
    (mkl_root / "lib/libmkl_gf_lp64.so").write_text("")
    (mkl_root / "lib/libmkl_core.so").write_text("")
    (mkl_root / "lib/libmkl_sequential.so").write_text("")
    runner = FakeRunner(
        {"cmake": cmake, "clang++": clang, "gfortran": gfortran},
        {
            ("cmake", "--version"): (0, "cmake version 4.2.0\n", ""),
            ("clang++", "--version"): (0, "clang version 21.1.0\n", ""),
        },
    )

    manifest = detect_target(
        DetectionRequest(
            backend="cpu",
            blas="mkl-sequential",
            mkl_root=str(mkl_root),
            cxx=clang,
        ),
        repo_root=REPOSITORY_ROOT,
        devices=DeviceProbe((), ()),
        runner=runner,
    )

    assert manifest.blas_policy == "mkl_sequential"
    assert manifest.toolchain.cxx == clang
    assert manifest.toolchain.fortran == gfortran


@pytest.mark.parametrize(
    ("backend", "target", "expected"),
    (
        ("cpu", "x86-64-v3", ("Kokkos_ENABLE_OPENMP", "ON")),
        ("cuda", "sm120", ("Kokkos_ARCH_BLACKWELL120", "ON")),
        ("hip", "gfx1151", ("Kokkos_IMPL_AMDGPU_FLAGS", "--offload-arch=gfx1151")),
    ),
)
def test_python_cmake_definitions_match_target(backend, target, expected):
    assert cmake_definitions(_manifest(backend, target))[expected[0]] == expected[1]


@pytest.mark.parametrize(
    ("backend", "target", "compiler_target"),
    (("cuda", "sm120", "sm_120"), ("hip", "gfx1151", "gfx1151")),
)
def test_python_cmake_definitions_forward_exact_device_compiler_target(
    backend, target, compiler_target
):
    definitions = cmake_definitions(_manifest(backend, target))

    assert definitions["SYMMETRIX_DEVICE_COMPILER_TARGET"] == compiler_target


@pytest.mark.parametrize(("backend", "target"), (("cuda", "sm120"), ("hip", "gfx1151")))
def test_gpu_definitions_disable_native_host_architecture(backend, target):
    definitions = cmake_definitions(_manifest(backend, target))

    assert definitions["SYMMETRIX_HOST_ARCH"] == "none"
    assert definitions["Kokkos_ARCH_NATIVE"] == "OFF"
    assert definitions["Kokkos_ENABLE_SERIAL"] == "ON"
    assert definitions["Kokkos_ENABLE_OPENMP"] == "OFF"
    arch_flag_keys = {
        "SYMMETRIX_HOST_ARCH",
        "Kokkos_ARCH_NATIVE",
        "Kokkos_IMPL_AMDGPU_FLAGS",
        "Kokkos_IMPL_AMDGPU_LINK",
    }
    assert not any(
        "native" in definitions.get(key, "").lower() for key in arch_flag_keys
    )


@pytest.mark.parametrize(
    ("toolkit_version", "install_rpath"),
    (
        ("12.9", "$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cublas/lib"),
        ("13.3", "$ORIGIN/../nvidia/cu13/lib"),
    ),
)
def test_cuda_definitions_use_packaged_nvidia_runtime_paths(
    toolkit_version, install_rpath
):
    manifest = _manifest("cuda", "sm120")
    manifest = replace(
        manifest,
        toolchain=replace(manifest.toolchain, toolkit_version=toolkit_version),
    )
    definitions = cmake_definitions(manifest)

    assert definitions["CMAKE_BUILD_RPATH"] == ""
    assert definitions["CMAKE_INSTALL_RPATH"] == install_rpath
    assert definitions["SPHERICART_OPENMP"] == "OFF"
    assert definitions["KokkosKernels_ENABLE_TPL_CUSPARSE"] == "OFF"
    assert definitions["KokkosKernels_ENABLE_TPL_CUSOLVER"] == "OFF"


def test_static_accelerator_blas_is_explicit_and_hidden(tmp_path):
    root = tmp_path / "openblas"
    (root / "lib").mkdir(parents=True)
    (root / "include").mkdir()
    (root / "lib/libopenblas.a").write_bytes(b"archive")
    (root / "include/cblas.h").write_text("/* cblas */\n")
    manifest = replace(
        _manifest("cuda", "sm120"),
        blas_policy="openblas_static",
        blas_root=str(root),
    )

    definitions = cmake_definitions(manifest)

    assert definitions["SYMMETRIX_BLAS_LIBRARY"] == str(root / "lib/libopenblas.a")
    assert definitions["SYMMETRIX_BLAS_INCLUDE_DIR"] == str(root / "include")
    assert definitions["SYMMETRIX_HIDE_STATIC_BLAS_SYMBOLS"] == "ON"


def test_python_cmake_definitions_select_mkl_gnu_thread():
    manifest = replace(
        _manifest("cpu", "x86-64-v3"),
        blas_policy="mkl_gnu_thread",
        blas_root="/opt/intel/oneapi/mkl/latest",
    )

    definitions = cmake_definitions(manifest)

    assert definitions["BLA_VENDOR"] == "Intel10_64lp"
    assert definitions["CMAKE_Fortran_COMPILER"] == "/usr/bin/gfortran"
    assert definitions["MKLROOT"] == "/opt/intel/oneapi/mkl/latest"
    assert definitions["CMAKE_INSTALL_RPATH"] == ("/opt/intel/oneapi/mkl/latest/lib")

    environment = build_environment(manifest)
    assert environment["LD_LIBRARY_PATH"].split(os.pathsep)[0] == (
        "/opt/intel/oneapi/mkl/latest/lib"
    )


def test_lammps_cmake_definitions_select_mkl_sequential(tmp_path):
    manifest = replace(
        _manifest("cpu", "native"),
        blas_policy="mkl_sequential",
        blas_root="/opt/intel/oneapi/mkl/latest",
        particle_mesh_policy="off",
    )

    definitions = lammps_cmake_definitions(
        manifest,
        prefix=tmp_path / "prefix",
        mpi_enabled=False,
        mpi_cxx="",
        lammps_source=_lammps_source(tmp_path / "lammps"),
    )

    assert definitions["BLA_VENDOR"] == "Intel10_64lp_seq"
    assert definitions["CMAKE_Fortran_COMPILER"] == "/usr/bin/gfortran"
    assert definitions["MKLROOT"] == "/opt/intel/oneapi/mkl/latest"
    assert definitions["CMAKE_INSTALL_RPATH"] == ("/opt/intel/oneapi/mkl/latest/lib")
    assert definitions["SYMMETRIX_PARTICLE_MESH"] == "OFF"


def test_lammps_cmake_definitions_select_explicit_openblas(tmp_path):
    root = tmp_path / "openblas"
    library_dir = root / "lib/openblas-openmp"
    include_dir = root / "include/openblas-openmp"
    library_dir.mkdir(parents=True)
    include_dir.mkdir(parents=True)
    (library_dir / "libopenblas.so").write_bytes(b"shared")
    (include_dir / "cblas.h").write_text("/* cblas */\n")
    manifest = replace(
        _manifest("cpu", "native"),
        blas_policy="openblas",
        blas_root=str(root),
    )

    definitions = lammps_cmake_definitions(
        manifest,
        prefix=tmp_path / "prefix",
        mpi_enabled=False,
        mpi_cxx="",
        lammps_source=_lammps_source(tmp_path / "lammps"),
    )

    assert definitions["BLAS_openblas_LIBRARY"] == str(library_dir / "libopenblas.so")
    assert definitions["CMAKE_INSTALL_RPATH"] == str(library_dir)


@pytest.mark.parametrize(
    ("backend", "target", "compiler_target"),
    (("hip", "gfx1151", "gfx1151"),),
)
def test_lammps_cmake_definitions_forward_exact_device_compiler_target(
    tmp_path, backend, target, compiler_target
):
    # The in-tree native library embeds SYMMETRIX_HIP_DEVICE_TARGET from this
    # definition; an empty target makes the native staged admission refuse
    # every gfx stage request as a build-architecture mismatch.
    definitions = lammps_cmake_definitions(
        _manifest(backend, target),
        prefix=tmp_path / "prefix",
        mpi_enabled=False,
        mpi_cxx="",
        lammps_source=_lammps_source(tmp_path / "lammps"),
    )

    assert definitions["SYMMETRIX_DEVICE_COMPILER_TARGET"] == compiler_target


def test_lammps_cmake_cuda_definitions_leave_device_compiler_target_unset(tmp_path):
    # The sm_120 stage route reads the runtime compute-capability record
    # rather than a build macro, so adding the definition here would only
    # invalidate qualified CUDA LAMMPS build fingerprints.
    definitions = lammps_cmake_definitions(
        _manifest("cuda", "sm120"),
        prefix=tmp_path / "prefix",
        mpi_enabled=False,
        mpi_cxx="",
        lammps_source=_lammps_source(tmp_path / "lammps", with_wrapper=True),
    )

    assert "SYMMETRIX_DEVICE_COMPILER_TARGET" not in definitions


@pytest.mark.parametrize(
    ("backend", "target", "distribution", "module"),
    (
        ("cpu", "x86-64-v3", "symmetrix-xl", "_native_cpu"),
        ("cuda", "sm120", "symmetrix-xl-cuda13-sm120", "_native_cuda13_sm120"),
        ("hip", "gfx1151", "symmetrix-xl-rocm7-gfx1151", "_native_rocm7_gfx1151"),
    ),
)
def test_backend_package_names_are_architecture_qualified(
    backend, target, distribution, module
):
    identity = package_identity(_manifest(backend, target))
    assert identity.distribution == distribution
    assert identity.module == module


def test_gpu_wheel_project_owns_no_frontend_files(tmp_path):
    manifest = _manifest("cuda", "sm120")
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )
    project = invocation.build_directory / "backend-project"
    metadata = tomllib.loads((project / "pyproject.toml").read_text())
    assert metadata["project"]["name"] == "symmetrix-xl-cuda13-sm120"
    assert metadata["project"]["readme"]["content-type"] == "text/plain"
    assert metadata["project"]["readme"]["text"].startswith(
        "Architecture-qualified Symmetrix native backend"
    )
    assert metadata["project"]["dependencies"] == [
        f"symmetrix-xl=={build_python._frontend_version(REPOSITORY_ROOT / 'symmetrix')}",
        "nvidia-cuda-runtime>=13,<14",
        "nvidia-cuda-nvrtc>=13,<14",
        "nvidia-cublas>=13,<14",
        "nvidia-cufft>=12,<13",
    ]
    assert metadata["tool"]["scikit-build"]["wheel"]["packages"] == [
        "source/symmetrix_backend_cuda13_sm120"
    ]
    assert metadata["tool"]["scikit-build"]["wheel"]["exclude"] == [
        "lib/",
        "lib64/",
        "include/",
        "bin/",
    ]
    package = project / "source/symmetrix_backend_cuda13_sm120"
    descriptor = json.loads((package / "backend.json").read_text())
    assert descriptor["selector"] == "cuda13-sm120"
    assert "target_manifest" not in descriptor
    assert not (project / "source/symmetrix").exists()


def test_cufft_linkage_is_fingerprinted_and_forwarded():
    runtime = _manifest("cuda", "sm120")
    direct = replace(runtime, cufft_linkage="direct")
    assert runtime.fingerprint != direct.fingerprint
    assert cmake_definitions(runtime)["SYMMETRIX_CUFFT_LINKAGE"] == "runtime"
    assert cmake_definitions(direct)["SYMMETRIX_CUFFT_LINKAGE"] == "direct"
    legacy = runtime.to_dict()
    legacy.pop("cufft_linkage")
    assert TargetManifest.from_dict(legacy).cufft_linkage == "direct"


def test_cuda12_external_cufft_uses_library_abi_not_toolkit_major():
    manifest = _manifest("cuda", "sm80")
    manifest = replace(
        manifest, toolchain=replace(manifest.toolchain, toolkit_version="12.9")
    )
    requirements = build_python._backend_dependencies(
        package_identity(manifest), "0.2.0"
    )
    assert "nvidia-cufft-cu12>=11.4,<12" in requirements


@pytest.mark.parametrize("operation", ("install", "wheel"))
def test_build_sets_frontend_version_on_reused_cmake_roots(tmp_path, operation):
    invocation = python_build_invocation(
        _manifest(),
        repo_root=REPOSITORY_ROOT,
        operation=operation,
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )

    version = build_python._frontend_version(REPOSITORY_ROOT / "symmetrix")
    assert any(
        argument.endswith(f"cmake.define.SYMMETRIX_FRONTEND_VERSION={version}")
        for argument in invocation.command
    )


def test_wheel_build_redacts_private_build_paths(tmp_path):
    invocation = python_build_invocation(
        _manifest("cuda", "sm120"),
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )

    assert "--config-settings=cmake.define.SYMMETRIX_REDACT_BUILD_PATHS=ON" in (
        invocation.command
    )


def test_full_operator_prebuild_is_manifest_tracked_and_forwarded(tmp_path):
    manifest = replace(
        _manifest("cpu", "x86-64-v3"), prebuilt_operator_artifacts="full"
    )

    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )

    assert manifest.to_dict()["prebuilt_operator_artifacts"] == "full"
    assert (
        "--config-settings=cmake.define.SYMMETRIX_PREBUILT_OPERATOR_ARTIFACTS=full"
        in invocation.command
    )


def test_publication_builds_use_full_operators_only_for_explicit_mh0():
    for backend in ("cpu", "cuda"):
        workflow = (
            REPOSITORY_ROOT / f".github/workflows/release-{backend}-wheels.yaml"
        ).read_text()
        source = (
            REPOSITORY_ROOT / f"tools/build_{backend}_manylinux_in_container.sh"
        ).read_text()
        if "MH0_AOT_MODEL:" not in workflow:
            assert "--prebuilt-operator-artifacts r0" in source
            assert "--prebuilt-operator-artifacts full" not in source
            continue
        assert "canonical-model-json/mace-mpa-0-medium.json" in workflow
        if backend == "cuda":
            assert "matrix.cuda_major == '13' && matrix.target == 'sm120'" in workflow
        default = source.index("operator_args=(--prebuilt-operator-artifacts r0)")
        opt_in = source.index('if [[ -n "${MH0_AOT_MODEL:-}" ]]; then', default)
        full = source.index("operator_args=(--prebuilt-operator-artifacts full)")
        assert default < opt_in < full < source.index('"${operator_args[@]}"')
        assert "--prebuilt-operator-artifacts full" not in source[:opt_in]

    addon = (
        REPOSITORY_ROOT / ".github/workflows/release-backend-wheels.yaml"
    ).read_text()
    assert "--prebuilt-operator-artifacts r0" in addon
    assert "--prebuilt-operator-artifacts full" not in addon


def test_avx512_release_audits_and_probes_repaired_wheel_before_upload():
    source = (
        REPOSITORY_ROOT / ".github/workflows/release-backend-wheels.yaml"
    ).read_text()

    repair = source.index("- name: Repair the wheel to manylinux")
    audit = source.index("- name: Audit repaired wheel")
    install = source.index("- name: Install repaired wheel and prove metadata")
    probe = source.index("- name: Probe AVX-512 runtime")
    upload = source.index("- name: Upload wheel artifact")
    assert repair < audit < install < probe < upload

    audit_step = source[audit:install]
    assert "repaired_wheels=(dist-repaired/*.whl)" in audit_step
    assert 'tools/check_wheel_contents.py "${repaired_wheels[0]}"' in audit_step
    assert '-m auditwheel show "${repaired_wheels[0]}"' in audit_step

    install_step = source[install:probe]
    assert "pip install --no-deps dist-repaired/*.whl" in install_step
    assert 'dist.locate_file("symmetrix_backend_cpu_avx512")' in install_step
    assert 'package_root / "_operator_artifacts/catalog.json"' in install_step
    assert "importlib.import_module" not in install_step
    assert "_backend_build_info" not in install_step
    assert "_init_kokkos" not in install_step
    assert "objdump -d" in install_step

    probe_step = source[probe:upload]
    for flag in ("avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"):
        assert flag in probe_step
    assert "missing_flags" in probe_step
    assert probe_step.index('if [ "${#missing_flags[@]}" -ne 0 ]') < (
        probe_step.index("importlib.import_module")
    )
    assert "_native_cpu_avx512" in probe_step
    assert "_backend_build_info" in probe_step
    assert "_init_kokkos" in probe_step

    upload_step = source[upload:]
    assert "path: dist-repaired/*.whl" in upload_step


def test_wheel_content_audit_accepts_release_payload(tmp_path):
    wheel = tmp_path / "safe.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("symmetrix/__init__.py", '__version__ = "0.2.0"\n')
        archive.writestr("symmetrix/_native.so", b"/usr/src/symmetrix-xl/source.cpp")
        archive.writestr(
            "symmetrix/_backend_cpu.json",
            json.dumps(
                {
                    "distribution": "symmetrix-xl",
                    "frontend_version": "0.2.0",
                    "source_commit": "a" * 40,
                    "source_content_sha256": "b" * 64,
                    "native_source_content_sha256": "c" * 64,
                    "source_dirty": False,
                }
            ),
        )
        archive.writestr(
            "symmetrix_xl-0.2.0.dist-info/METADATA",
            "Metadata-Version: 2.4\nName: symmetrix-xl\nVersion: 0.2.0\n",
        )

    audit_wheel(wheel)


def test_cpu_backend_descriptor_serializes_source_dirty_as_json_boolean():
    repository = Path(__file__).resolve().parents[2]
    template = (repository / "symmetrix/source/cpp/backend_cpu.json.in").read_text()
    cmake = (repository / "symmetrix/CMakeLists.txt").read_text()

    assert '"source_dirty": @SYMMETRIX_BUILD_SOURCE_DIRTY_JSON@' in template
    assert "set(SYMMETRIX_BUILD_SOURCE_DIRTY_JSON true)" in cmake
    assert "set(SYMMETRIX_BUILD_SOURCE_DIRTY_JSON false)" in cmake


def test_wheel_content_audit_rejects_backend_version_mismatch(tmp_path):
    wheel = tmp_path / "mismatch.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "symmetrix_backend_cuda13_sm120/backend.json",
            json.dumps(
                {
                    "distribution": "symmetrix-xl-cuda13-sm120",
                    "frontend_version": "0.1.1",
                    "source_commit": "a" * 40,
                    "source_content_sha256": "b" * 64,
                    "native_source_content_sha256": "c" * 64,
                    "source_dirty": False,
                }
            ),
        )
        archive.writestr(
            "symmetrix_xl_cuda13_sm120-0.2.0.dist-info/METADATA",
            "Metadata-Version: 2.4\n"
            "Name: symmetrix-xl-cuda13-sm120\n"
            "Version: 0.2.0\n"
            "Requires-Dist: symmetrix-xl==0.2.0\n",
        )

    with pytest.raises(BuildError, match="frontend_version does not match"):
        audit_wheel(wheel)


@pytest.mark.parametrize(
    ("member", "content", "message"),
    (
        ("lib64/libkokkoscore.a", b"archive", "forbidden archive component"),
        ("symmetrix/release_plan.md", b"text", "forbidden release-only filename"),
        ("symmetrix/_native.so", b"/home/alice/private/source.cpp", "Linux user home"),
        ("symmetrix/config.txt", b"pypi-abcdefghijklmnopqrstuvwxyz", "PyPI credential"),
    ),
)
def test_wheel_content_audit_rejects_private_payload(
    tmp_path, member, content, message
):
    wheel = tmp_path / "unsafe.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(member, content)

    with pytest.raises(BuildError, match=message):
        audit_wheel(wheel)


def test_wheel_content_audit_rejects_absolute_operator_catalog_paths(tmp_path):
    wheel = tmp_path / "unsafe.whl"
    catalog = _valid_host_operator_catalog(b"operator")
    catalog["artifacts"][0]["installed_relative_path"] = "/build/operator.so"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "symmetrix/_operator_artifacts/catalog.json", json.dumps(catalog)
        )

    with pytest.raises(BuildError, match="installed_relative_path"):
        audit_wheel(wheel)


def _valid_host_operator_catalog(binary=b"not an ELF shared library"):
    core = importlib.import_module("symmetrix.generated_operator_core")
    identity = core.generated_r0_identity(
        generation_revision=14,
        compatibility_version=2,
        contract_fingerprint="sha256:" + "1" * 64,
        structure_fingerprint="sha256:" + "2" * 64,
        precision="float64",
        backend="host",
        target="x86-64-v3",
        channels=96,
        l_max=3,
        edge_weight_mode="weighted",
        schedule="host-owner",
        schedule_revision=1,
    )
    return {
        "schema": "symmetrix.generated-operator-catalog/1",
        "artifacts": [
            {
                "operator": "R0",
                "identity": identity,
                "binary_format": "shared-library",
                "installed_relative_path": "r0/operator.so",
                "checksum": "sha256:" + hashlib.sha256(binary).hexdigest(),
                "abi": {"tag": "symmetrix.jit.r0-host-plugin/2", "version": 2},
                "capabilities": 1,
                "build_provenance": {
                    "source_content_sha256": "sha256:" + "a" * 64,
                    "compiler_id": "GNU",
                    "compiler_version": "15.2.0",
                    "floating_point_policy": "strict",
                },
            }
        ],
    }


def _write_cuda_wheel_with_legacy_operator_catalog(tmp_path):
    # The legacy operator name is spelled indirectly so this suite stays
    # source-greppable while still exercising rejection of operator entries
    # that no longer exist in the catalog contract.
    legacy_operator = "".join(chr(code) for code in (79, 65, 77))
    package = "symmetrix_backend_cuda13_sm120"
    catalog = {
        "schema": "symmetrix.generated-operator-catalog/1",
        "artifacts": [
            {
                "operator": legacy_operator,
                "identity": {"operator": legacy_operator},
                "binary_format": "cubin",
                "installed_relative_path": "legacy/operator.cubin",
                "checksum": "sha256:" + "a" * 64,
                "abi": {"tag": "legacy-operator-plugin/1", "version": 1},
                "capabilities": 1,
                "build_provenance": {
                    "source_content_sha256": "sha256:" + "b" * 64,
                    "compiler_id": "NVIDIA",
                    "compiler_version": "13.3",
                },
            }
        ],
    }
    members = {
        f"{package}/_operator_artifacts/catalog.json": json.dumps(catalog).encode(),
        f"{package}/backend.json": json.dumps(
            {
                "distribution": "symmetrix-xl-cuda13-sm120",
                "frontend_version": "0.2.0",
                "source_commit": "a" * 40,
                "source_content_sha256": "b" * 64,
                "native_source_content_sha256": "c" * 64,
                "source_dirty": False,
            }
        ).encode(),
        "symmetrix_xl_cuda13_sm120-0.2.0.dist-info/METADATA": (
            b"Metadata-Version: 2.4\n"
            b"Name: symmetrix-xl-cuda13-sm120\n"
            b"Version: 0.2.0\n"
            b"Requires-Dist: symmetrix-xl==0.2.0\n"
        ),
    }
    wheel = tmp_path / "legacy-operator.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return wheel


def test_cuda_wheel_audit_rejects_legacy_operator_catalog_entries(tmp_path):
    with pytest.raises(BuildError, match="operator catalog"):
        audit_wheel(_write_cuda_wheel_with_legacy_operator_catalog(tmp_path))


@pytest.mark.parametrize(
    "malformation",
    ("identity", "abi", "capabilities", "provenance", "backend_format"),
)
def test_wheel_content_audit_uses_canonical_operator_catalog_validation(
    tmp_path, malformation
):
    binary = b"operator"
    catalog = _valid_host_operator_catalog(binary)
    artifact = catalog["artifacts"][0]
    if malformation == "identity":
        artifact["identity"]["artifact_id"] = "generated-r0-tampered"
    elif malformation == "abi":
        artifact["abi"]["version"] = 1
    elif malformation == "capabilities":
        artifact["capabilities"] = 0
    elif malformation == "provenance":
        artifact["build_provenance"]["compiler_id"] = ""
    else:
        artifact["binary_format"] = "cubin"
    wheel = tmp_path / f"malformed-{malformation}.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "symmetrix/_operator_artifacts/catalog.json", json.dumps(catalog)
        )
        archive.writestr("symmetrix/_operator_artifacts/r0/operator.so", binary)

    with pytest.raises(BuildError, match="catalog"):
        audit_wheel(wheel)


@pytest.mark.skipif(shutil.which("readelf") is None, reason="requires readelf")
def test_wheel_content_audit_does_not_trust_fake_shared_library(tmp_path):
    binary = b"not an ELF shared library"
    wheel = tmp_path / "fake-shared-library.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "symmetrix/_operator_artifacts/catalog.json",
            json.dumps(_valid_host_operator_catalog(binary)),
        )
        archive.writestr("symmetrix/_operator_artifacts/r0/operator.so", binary)

    with pytest.raises(BuildError, match="dependencies"):
        audit_wheel(wheel)


def test_cpu_operator_set_rejects_mixed_openmp_owners():
    with pytest.raises(BuildError, match="multiple OpenMP runtimes"):
        build_wheel_audit.audit_cpu_openmp_runtime_set(
            {
                "symmetrix/_native_cpu.so": ("libgomp.so.1",),
                "symmetrix/_operator_artifacts/r0/operator.so": ("libomp.so.5",),
            },
            native_member="symmetrix/_native_cpu.so",
        )


def test_cpu_operator_set_accepts_auditwheel_vendored_openmp_owner():
    build_wheel_audit.audit_cpu_openmp_runtime_set(
        {
            "symmetrix/_native_cpu.so": ("libgomp-e985bcbb.so.1.0.0",),
            "symmetrix/_operator_artifacts/r0/operator.so": ("libstdc++.so.6",),
        },
        native_member="symmetrix/_native_cpu.so",
    )


def test_cpu_operator_set_rejects_mixed_vendored_openmp_owners():
    with pytest.raises(BuildError, match="multiple OpenMP runtimes"):
        build_wheel_audit.audit_cpu_openmp_runtime_set(
            {
                "symmetrix/_native_cpu.so": ("libgomp-e985bcbb.so.1.0.0",),
                "symmetrix/_operator_artifacts/r0/operator.so": (
                    "libomp-a34b3233.so.5",
                ),
            },
            native_member="symmetrix/_native_cpu.so",
        )


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("readelf") is None,
    reason="requires a Linux ELF toolchain and readelf",
)
def test_cpu_operator_dependency_audit_rejects_unapproved_library(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is required")
    dependency_source = tmp_path / "dependency.c"
    operator_source = tmp_path / "operator.c"
    dependency = tmp_path / "libunapproved.so"
    operator = tmp_path / "operator.so"
    dependency_source.write_text("int unapproved(void) { return 7; }\n")
    operator_source.write_text(
        "extern int unapproved(void); int operator_value(void) { return unapproved(); }\n"
    )
    subprocess.run(
        [compiler, "-shared", "-fPIC", dependency_source, "-o", dependency],
        check=True,
    )
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            operator_source,
            f"-L{tmp_path}",
            "-lunapproved",
            "-o",
            operator,
        ],
        check=True,
    )

    with pytest.raises(BuildError, match="libunapproved"):
        build_wheel_audit.audit_cpu_operator_dependencies(operator)


def test_cuda12_wheel_declares_split_nvidia_dependencies(tmp_path):
    manifest = _manifest("cuda", "sm120")
    manifest = replace(
        manifest,
        toolchain=replace(manifest.toolchain, toolkit_version="12.9"),
    )
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )
    metadata = tomllib.loads(
        (invocation.build_directory / "backend-project/pyproject.toml").read_text()
    )

    assert metadata["project"]["dependencies"] == [
        f"symmetrix-xl=={build_python._frontend_version(REPOSITORY_ROOT / 'symmetrix')}",
        "nvidia-cuda-runtime-cu12>=12,<13",
        "nvidia-cuda-nvrtc-cu12>=12,<13",
        "nvidia-cublas-cu12>=12,<13",
        "nvidia-cufft-cu12>=11.4,<12",
    ]


def test_gpu_install_requires_exact_base_frontend():
    manifest = _manifest("cuda", "sm120")
    expected = build_python._frontend_version(REPOSITORY_ROOT / "symmetrix")
    script = (
        "import importlib.metadata; print(importlib.metadata.version('symmetrix-xl'))"
    )
    runner = FakeRunner(
        {},
        {
            (Path(manifest.python_executable).name, "-c", script): (
                0,
                f"{expected}\n",
                "",
            )
        },
    )
    assert (
        verify_frontend_installed(manifest, REPOSITORY_ROOT / "symmetrix", runner)
        == expected
    )

    runner.results[(Path(manifest.python_executable).name, "-c", script)] = (
        1,
        "",
        "missing",
    )
    with pytest.raises(BuildError, match="Install the CPU frontend first"):
        verify_frontend_installed(manifest, REPOSITORY_ROOT / "symmetrix", runner)


def test_hip_build_embeds_selected_toolkit_runtime_path():
    definitions = cmake_definitions(_manifest("hip", "gfx1151"))
    assert definitions["CMAKE_INSTALL_RPATH"] == "/opt/rocm/core-test/lib"
    assert definitions["SYMMETRIX_SPHERICART_CUDA"] == "OFF"
    assert definitions["SYMMETRIX_SPHERICART_HIP"] == "ON"
    assert definitions["SPHERICART_ENABLE_CUDA"] == "OFF"
    assert definitions["SPHERICART_ENABLE_HIP"] == "ON"
    assert definitions["SPHERICART_OPENMP"] == "OFF"


def test_python_invocation_uses_fingerprinted_build_directory(tmp_path):
    manifest = _manifest("hip", "gfx1151")
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
        jobs=3,
    )

    assert invocation.build_directory.name == manifest.fingerprint
    assert invocation.manifest_path.is_file()
    assert invocation.environment["CMAKE_BUILD_PARALLEL_LEVEL"] == "3"
    source_sha256 = invocation.source_provenance["content_sha256"]
    native_source_sha256 = invocation.source_provenance["native_content_sha256"]
    assert len(source_sha256) == 64
    assert len(native_source_sha256) == 64
    invocation_record = json.loads(
        (invocation.build_directory / "invocation.json").read_text()
    )
    assert invocation_record["source_provenance"]["content_sha256"] == source_sha256
    assert (
        invocation_record["source_provenance"]["native_content_sha256"]
        == native_source_sha256
    )
    assert any(
        value == "--config-settings=cmake.define.Kokkos_ARCH_AMD_GFX1100=ON"
        for value in invocation.command
    )
    assert (
        f"--config-settings=cmake.define.SYMMETRIX_BUILD_SOURCE_CONTENT_SHA256="
        f"{source_sha256}"
    ) in invocation.command
    assert (
        "--config-settings=cmake.define.SYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256="
        f"{native_source_sha256}"
    ) in invocation.command
    assert any(
        value.startswith(
            "--config-settings=cmake.define.SYMMETRIX_BUILD_SOURCE_COMMIT="
        )
        for value in invocation.command
    )
    expected_dirty = int(bool(invocation.source_provenance["dirty"]))
    assert (
        f"--config-settings=cmake.define.SYMMETRIX_BUILD_SOURCE_DIRTY={expected_dirty}"
    ) in invocation.command


def test_python_install_uses_uv_for_the_selected_interpreter(tmp_path):
    manifest = _manifest("cpu", "native")
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="install",
        build_root=tmp_path / "build",
    )

    assert invocation.command[:6] == (
        "uv",
        "pip",
        "install",
        "--no-build-isolation",
        "--python",
        manifest.python_executable,
    )
    assert (
        "--reinstall-package",
        "symmetrix-xl",
    ) == invocation.command[7:9]
    assert any(
        value == "--config-setting=cmake.define.Kokkos_ENABLE_OPENMP=ON"
        for value in invocation.command
    )
    assert "--no-deps" not in invocation.command


def test_build_directory_rejects_a_different_manifest(tmp_path):
    directory = tmp_path / "build"
    prepare_build_directory(directory, _manifest("cpu", "native"))

    with pytest.raises(BuildError, match="build directory contains target"):
        prepare_build_directory(directory, _manifest("hip", "gfx1151"))


def test_lammps_version_and_backend_specific_source_validation(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    assert parse_lammps_version((source / "src/version.h").read_text()) == (
        "10 Dec 2025",
        20251210,
    )
    assert validate_lammps_source(source)[0] == source
    with pytest.raises(BuildError, match="nvcc_wrapper"):
        validate_lammps_source(source, require_nvcc_wrapper=True)


def test_lammps_rejects_pre_namespace_fix_release(tmp_path):
    source = _lammps_source(tmp_path / "lammps", version="10 Sep 2025")

    with pytest.raises(BuildError, match="10 Dec 2025 or newer"):
        validate_lammps_source(source)


def test_mpi_wrapper_validation_preserves_basename_sensitive_symlink(tmp_path):
    implementation = Path(_executable(tmp_path / "opal_wrapper"))
    wrapper = tmp_path / "mpicxx"
    wrapper.symlink_to(implementation)
    runner = FakeRunner(
        {"mpicxx": str(wrapper)},
        {("mpicxx", "--showme:version"): (0, "Open MPI 4.1.7\n", "")},
    )

    enabled, selected, identity = build_lammps._mpi_configuration("auto", "", runner)

    assert enabled is True
    assert Path(selected).name == "mpicxx"
    assert Path(selected).is_symlink()
    assert identity == "Open MPI 4.1.7"


class MpiProbeRunner:
    def __init__(self, output, returncode=0):
        self.output = output
        self.returncode = returncode

    def which(self, _command):
        return None

    def run(self, args, **_kwargs):
        normalized = tuple(os.fspath(value) for value in args)
        if normalized[-1] in {"--showme:version", "--version"}:
            return CommandResult(normalized, 0, "Open MPI test provider\n", "")
        if "-o" in normalized:
            Path(normalized[-1]).write_text("probe executable\n")
            return CommandResult(normalized, 0, "", "")
        return CommandResult(normalized, self.returncode, self.output, "")


@pytest.mark.parametrize(
    ("backend", "accelerator", "method"),
    (
        ("cuda", "cuda", "MPIX_Query_cuda_support"),
        ("hip", "rocm", "MPIX_Query_rocm_support"),
    ),
)
def test_gpu_aware_mpi_probe_records_positive_provider_query(
    backend, accelerator, method
):
    runner = MpiProbeRunner(f"method={method} compile_time=1 runtime=1\n")

    evidence = probe_mpi_gpu_awareness(
        backend, "/opt/mpi/bin/mpicxx", REPOSITORY_ROOT, runner
    )

    assert evidence == {
        "required": True,
        "accelerator": accelerator,
        "method": method,
        "compile_time_support": True,
        "runtime_support": True,
        "status": "supported",
    }


def test_gpu_aware_mpi_probe_matches_lammps_runtime_query():
    runner = MpiProbeRunner("method=MPIX_Query_cuda_support compile_time=0 runtime=1\n")

    evidence = probe_mpi_gpu_awareness(
        "cuda", "/opt/mpi/bin/mpicxx", REPOSITORY_ROOT, runner
    )

    assert evidence["compile_time_support"] is False
    assert evidence["runtime_support"] is True
    assert evidence["status"] == "supported"


def test_gpu_aware_mpi_requirement_implies_mpi_and_records_evidence(tmp_path):
    wrapper = _executable(tmp_path / "mpicxx")
    runner = MpiProbeRunner("method=MPIX_Query_cuda_support compile_time=1 runtime=1\n")

    invocation = lammps_build_invocation(
        _manifest("cuda", "sm120"),
        repo_root=REPOSITORY_ROOT,
        source=_lammps_source(tmp_path / "lammps", with_wrapper=True),
        prefix=tmp_path / "prefix",
        mpi="auto",
        mpi_cxx=wrapper,
        require_gpu_aware_mpi=True,
        jobs=1,
        runner=runner,
        build_root=tmp_path / "build",
    )

    mpi = invocation.provenance["mpi"]
    assert mpi["enabled"] is True
    assert mpi["cxx"] == wrapper
    assert mpi["identity"] == "Open MPI test provider"
    assert mpi["gpu_aware"]["status"] == "supported"
    configure = invocation.commands[1]
    assert "-DBUILD_MPI=ON" in configure
    assert f"-DMPI_CXX_COMPILER={wrapper}" in configure


def test_gpu_aware_mpi_probe_rejects_host_only_provider():
    runner = MpiProbeRunner(
        "method=MPIX_Query_cuda_support compile_time=0 runtime=0\n",
        returncode=3,
    )

    with pytest.raises(BuildError, match="does not provide CUDA-aware MPI"):
        probe_mpi_gpu_awareness("cuda", "/opt/mpi/bin/mpicxx", REPOSITORY_ROOT, runner)


def test_gpu_aware_mpi_probe_rejects_wrong_provider_query():
    runner = MpiProbeRunner("method=MPIX_Query_rocm_support compile_time=1 runtime=1\n")

    with pytest.raises(BuildError, match="does not provide CUDA-aware MPI"):
        probe_mpi_gpu_awareness("cuda", "/opt/mpi/bin/mpicxx", REPOSITORY_ROOT, runner)


def test_gpu_aware_mpi_requirement_rejects_cpu_build(tmp_path):
    with pytest.raises(BuildError, match="only be required for CUDA or HIP"):
        lammps_build_invocation(
            _manifest(),
            repo_root=REPOSITORY_ROOT,
            source=_lammps_source(tmp_path / "lammps"),
            prefix=tmp_path / "prefix",
            mpi="auto",
            mpi_cxx=_executable(tmp_path / "mpicxx"),
            require_gpu_aware_mpi=True,
            jobs=1,
            runner=FakeRunner({}, {}),
            build_root=tmp_path / "build",
        )


def test_lammps_packages_and_extra_definitions_are_normalized_and_fingerprinted(
    tmp_path,
):
    source = _lammps_source(tmp_path / "lammps", packages=("KSPACE", "EXTRA-PAIR"))
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": source,
        "prefix": tmp_path / "prefix",
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": FakeRunner({}, {}),
        "build_root": tmp_path / "build",
    }

    invocation = lammps_build_invocation(
        _manifest(),
        **arguments,
        lammps_packages=("kspace", "PKG_EXTRA-PAIR", "KSPACE"),
        extra_cmake_definitions=("FFT=KISS", "BUILD_SHARED_LIBS=ON"),
    )
    baseline = lammps_build_invocation(_manifest(), **arguments)

    assert invocation.requested_packages == ("EXTRA-PAIR", "KSPACE")
    definitions = invocation.provenance["cmake_definitions"]
    assert definitions["PKG_EXTRA-PAIR"] == "ON"
    assert definitions["PKG_KSPACE"] == "ON"
    assert definitions["FFT"] == "KISS"
    assert definitions["BUILD_SHARED_LIBS"] == "ON"
    assert invocation.build_fingerprint != baseline.build_fingerprint


def test_lammps_python_module_request_installs_shared_module(tmp_path):
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": _lammps_source(tmp_path / "lammps"),
        "prefix": tmp_path / "prefix",
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": FakeRunner({}, {}),
        "build_root": tmp_path / "build",
    }

    invocation = lammps_build_invocation(
        _manifest(), **arguments, install_python_module=True
    )
    baseline = lammps_build_invocation(_manifest(), **arguments)

    assert invocation.provenance["python_module"] is True
    assert invocation.provenance["cmake_definitions"]["BUILD_SHARED_LIBS"] == "ON"
    assert (
        invocation.provenance["cmake_definitions"]["CMAKE_INSTALL_RPATH"]
        == "$ORIGIN/../lib"
    )
    assert invocation.commands[-1] == (
        "/usr/bin/cmake",
        "--build",
        str(invocation.build_directory),
        "--target",
        "install-python",
    )
    assert invocation.build_fingerprint != baseline.build_fingerprint


@pytest.mark.parametrize(
    ("packages", "definitions", "message"),
    (
        (("MISSING",), (), "package MISSING is not present"),
        ((), ("PKG_KSPACE=ON",), "PKG_KSPACE is managed"),
        ((), ("CMAKE_BUILD_TYPE=Debug",), "CMAKE_BUILD_TYPE is managed"),
        ((), ("Kokkos_ARCH_AMPERE80=ON",), "Kokkos_ARCH_AMPERE80 is managed"),
        ((), ("Kokkos_ENABLE_OPENMP=ON",), "Kokkos_ENABLE_OPENMP is managed"),
        ((), ("Kokkos_IMPL_AMDGPU_FLAGS=bad",), "Kokkos_IMPL_AMDGPU_FLAGS is managed"),
        ((), ("SYMMETRIX_HOST_ARCH=native",), "SYMMETRIX_HOST_ARCH is managed"),
        ((), ("FFT",), "expected NAME=VALUE"),
    ),
)
def test_lammps_rejects_invalid_package_configuration(
    tmp_path, packages, definitions, message
):
    with pytest.raises(BuildError, match=message):
        lammps_build_invocation(
            _manifest(),
            repo_root=REPOSITORY_ROOT,
            source=_lammps_source(tmp_path / "lammps"),
            prefix=tmp_path / "prefix",
            mpi="off",
            mpi_cxx="",
            jobs=1,
            runner=FakeRunner({}, {}),
            build_root=tmp_path / "build",
            lammps_packages=packages,
            extra_cmake_definitions=definitions,
        )


def test_lammps_source_identity_ignores_installer_block(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    runner = FakeRunner({}, {})
    before = lammps_source_provenance(source, "10 Dec 2025", runner)
    with (source / "cmake/CMakeLists.txt").open("a") as cmake:
        cmake.write(
            "\n\n# BEGIN SYMMETRIX PAIR STYLE\n"
            "target_link_libraries(lammps PRIVATE symmetrix)\n"
            "# END SYMMETRIX PAIR STYLE\n"
        )

    after = lammps_source_provenance(source, "10 Dec 2025", runner)

    assert after == before


def test_lammps_source_identity_includes_bundled_package_libraries(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    library = source / "lib/pace/ace.cpp"
    library.parent.mkdir(parents=True)
    library.write_text("int pace_version = 1;\n")
    runner = FakeRunner({}, {})
    before = lammps_source_provenance(source, "10 Dec 2025", runner)

    library.write_text("int pace_version = 2;\n")

    assert lammps_source_provenance(source, "10 Dec 2025", runner) != before


def test_lammps_dry_run_invocation_does_not_materialize_build_directory(tmp_path):
    build_root = tmp_path / "build"
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": _lammps_source(tmp_path / "lammps"),
        "prefix": tmp_path / "prefix",
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": FakeRunner({}, {}),
        "build_root": build_root,
        "materialize": False,
    }

    first = lammps_build_invocation(_manifest(), **arguments)
    second = lammps_build_invocation(_manifest(), **arguments)

    assert first.build_directory == second.build_directory
    assert not build_root.exists()


def test_lammps_dry_run_output_is_one_json_document(tmp_path, capsys):
    invocation = lammps_build_invocation(
        _manifest(),
        repo_root=REPOSITORY_ROOT,
        source=_lammps_source(tmp_path / "lammps"),
        prefix=tmp_path / "prefix",
        mpi="off",
        mpi_cxx="",
        jobs=1,
        runner=FakeRunner({}, {}),
        build_root=tmp_path / "build",
        materialize=False,
    )

    build_cli._print_lammps_invocation(invocation)

    output = json.loads(capsys.readouterr().out)
    assert output["build_directory"] == str(invocation.build_directory)
    assert output["build_fingerprint"] == invocation.build_fingerprint
    assert len(output["commands"]) == 4
    assert output["provenance"] == invocation.provenance


def test_symmetrix_source_identity_changes_with_build_source(tmp_path):
    source = tmp_path / "repo/libsymmetrix/source"
    source.mkdir(parents=True)
    implementation = source / "kernel.cpp"
    implementation.write_text("int value = 1;\n")
    before = symmetrix_source_fingerprint(tmp_path / "repo")

    implementation.write_text("int value = 2;\n")

    assert symmetrix_source_fingerprint(tmp_path / "repo") != before


def test_declared_submodule_paths_are_discovered_and_deduplicated(
    tmp_path, monkeypatch
):
    gitmodules = tmp_path / ".gitmodules"
    gitmodules.write_text(
        '[submodule "first"]\n'
        "\tpath = libsymmetrix/external/first\n"
        "\turl = https://example.invalid/first\n"
        '[submodule "second"]\n'
        "\tpath = symmetrix/external/second\n"
        "\turl = https://example.invalid/second\n"
        '[submodule "first"]\n'
        "\tpath = libsymmetrix/external/first\n"
        "\turl = https://example.invalid/first\n"
    )
    expected = [
        Path("libsymmetrix/external/first"),
        Path("symmetrix/external/second"),
    ]

    assert build_source_provenance._submodule_paths(tmp_path) == expected

    monkeypatch.setattr(build_source_provenance, "_git_output", lambda *a, **k: None)

    assert build_source_provenance._submodule_paths(tmp_path) == expected


def _superproject_with_submodule(tmp_path):
    """Create a superproject recording one real submodule at revision A."""
    runner = CommandRunner()
    submodule_path = "libsymmetrix/external/kokkos-fft"
    repository = tmp_path / "repo"
    (repository / "libsymmetrix/source").mkdir(parents=True)
    (repository / "libsymmetrix/source/kernel.cpp").write_text("int value = 1;\n")
    _init_git_repo(runner, repository)
    _commit_all(runner, repository, "base")

    dependency = tmp_path / "dependency"
    dependency.mkdir()
    (dependency / "fft.hpp").write_text("// revision A\n")
    _init_git_repo(runner, dependency)
    _commit_all(runner, dependency, "revision A")

    runner.run(
        ("git", "clone", "-q", str(dependency), str(repository / submodule_path)),
        check=True,
    )
    (repository / ".gitmodules").write_text(
        f'[submodule "{submodule_path}"]\n'
        f"\tpath = {submodule_path}\n"
        f"\turl = {dependency.as_uri()}\n"
    )
    runner.run(
        (
            "git",
            "-C",
            str(repository),
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{build_sdist.head_commit(dependency, runner)},{submodule_path}",
        ),
        check=True,
    )
    _commit_all(runner, repository, "pin submodule")
    return runner, repository, dependency, submodule_path


def test_symmetrix_source_identity_changes_with_a_moved_submodule_gitlink(tmp_path):
    runner, repository, dependency, submodule_path = _superproject_with_submodule(
        tmp_path
    )
    gitmodules = (repository / ".gitmodules").read_text()
    before_source = symmetrix_source_fingerprint(repository)
    before_native = build_source_provenance.symmetrix_native_source_fingerprint(
        repository
    )

    # The superproject records a different commit while the submodule working
    # tree stays where it was, so only the recorded gitlink changes.
    (dependency / "fft.hpp").write_text("// revision B\n")
    _commit_all(runner, dependency, "revision B")
    revision_b = build_sdist.head_commit(dependency, runner)
    runner.run(
        (
            "git",
            "-C",
            str(repository),
            "update-index",
            "--cacheinfo",
            f"160000,{revision_b},{submodule_path}",
        ),
        check=True,
    )

    assert (repository / ".gitmodules").read_text() == gitmodules
    assert build_sdist.head_commit(repository / submodule_path, runner) != revision_b
    assert symmetrix_source_fingerprint(repository) != before_source
    assert (
        build_source_provenance.symmetrix_native_source_fingerprint(repository)
        != before_native
    )


def test_symmetrix_source_identity_changes_with_submodule_local_edits(tmp_path):
    runner, repository, dependency, submodule_path = _superproject_with_submodule(
        tmp_path
    )
    checkout = repository / submodule_path
    before = symmetrix_source_fingerprint(repository)

    (checkout / "fft.hpp").write_text("// local edit\n")
    edited = symmetrix_source_fingerprint(repository)
    assert edited != before

    clean_provenance = build_source_provenance.symmetrix_source_provenance(
        repository, runner
    )
    assert clean_provenance["dirty"] is True

    (checkout / "scratch.hpp").write_text("// untracked\n")

    assert symmetrix_source_fingerprint(repository) != edited


def test_python_cmake_definitions_share_descriptor_dirty_policy():
    provenance = {
        "revision": "a" * 40,
        "dirty": True,
        "content_sha256": "b" * 64,
        "native_content_sha256": "c" * 64,
    }

    definitions = cmake_definitions(
        _manifest("cpu", "x86-64-v3"), source_provenance=provenance
    )

    assert definitions["SYMMETRIX_BUILD_SOURCE_COMMIT"] == "a" * 40
    assert definitions["SYMMETRIX_BUILD_SOURCE_DIRTY"] == "1"


def test_release_source_commit_fallback_preserves_clean_provenance(
    tmp_path, monkeypatch
):
    runner, repository, _, _ = _superproject_with_submodule(tmp_path)
    monkeypatch.setattr(runner, "which", lambda _command: None)
    monkeypatch.setenv("SYMMETRIX_RELEASE_SOURCE_COMMIT", "d" * 40)

    provenance = build_source_provenance.symmetrix_source_provenance(repository, runner)

    assert provenance["revision"] == "d" * 40
    assert provenance["dirty"] is False


def test_lammps_qualification_is_verified_and_reused(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    prefix = tmp_path / "prefix"
    runner = FakeRunner(
        {},
        {
            ("lmp", "-help"): (
                0,
                "Pair styles: symmetrix/mace/kk symmetrix/mace/float32/kk\n",
                "",
            )
        },
    )
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": source,
        "prefix": prefix,
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": runner,
        "build_root": tmp_path / "build",
    }
    invocation = lammps_build_invocation(_manifest(), **arguments)
    invocation.executable.parent.mkdir(parents=True)
    _executable(invocation.executable)
    _manifest().write(invocation.installed_manifest_path)
    record = build_lammps.verify_lammps(invocation, runner)
    invocation.qualification_path.write_text(json.dumps(record))

    replay = lammps_build_invocation(_manifest(), **arguments)
    reused = reuse_lammps_qualification(replay, runner)

    assert replay.reusable_qualification is True
    assert reused is not None
    assert reused["reused"] is True
    assert reused["build_fingerprint"] == invocation.build_fingerprint


def test_lammps_verification_reports_requested_packages(tmp_path):
    source = _lammps_source(tmp_path / "lammps", packages=("KSPACE", "EXTRA-PAIR"))
    runner = FakeRunner(
        {},
        {
            ("lmp", "-help"): (
                0,
                "Pair styles: symmetrix/mace/kk symmetrix/mace/float32/kk\n"
                "Installed packages:\n\n"
                "EXTRA-PAIR KOKKOS KSPACE\n\n",
                "",
            )
        },
    )
    invocation = lammps_build_invocation(
        _manifest(),
        repo_root=REPOSITORY_ROOT,
        source=source,
        prefix=tmp_path / "prefix",
        mpi="off",
        mpi_cxx="",
        jobs=1,
        runner=runner,
        build_root=tmp_path / "build",
        lammps_packages=("KSPACE", "EXTRA-PAIR"),
    )
    invocation.executable.parent.mkdir(parents=True)
    _executable(invocation.executable)
    _manifest().write(invocation.installed_manifest_path)

    record = build_lammps.verify_lammps(invocation, runner)

    assert record["lammps_packages"] == ["EXTRA-PAIR", "KOKKOS", "KSPACE"]


def test_lammps_stale_qualification_is_invalidated(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    prefix = tmp_path / "prefix"
    runner = FakeRunner(
        {},
        {
            ("lmp", "-help"): (
                0,
                "Pair styles: symmetrix/mace/kk symmetrix/mace/float32/kk\n",
                "",
            )
        },
    )
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": source,
        "prefix": prefix,
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": runner,
        "build_root": tmp_path / "build",
    }
    invocation = lammps_build_invocation(_manifest(), **arguments)
    invocation.executable.parent.mkdir(parents=True)
    _executable(invocation.executable)
    _manifest().write(invocation.installed_manifest_path)
    record = build_lammps.verify_lammps(invocation, runner)
    invocation.qualification_path.write_text(json.dumps(record))
    invocation.executable.write_text("changed binary\n")

    replay = lammps_build_invocation(_manifest(), **arguments)

    assert reuse_lammps_qualification(replay, runner) is None
    assert not replay.qualification_path.exists()


def test_lammps_failed_attempt_uses_a_fresh_directory(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    arguments = {
        "repo_root": REPOSITORY_ROOT,
        "source": source,
        "prefix": tmp_path / "prefix",
        "mpi": "off",
        "mpi_cxx": "",
        "jobs": 1,
        "runner": FakeRunner({}, {}),
        "build_root": tmp_path / "build",
    }
    first = lammps_build_invocation(_manifest(), **arguments)
    (first.build_directory / "CMakeCache.txt").write_text("failed cache\n")

    retry = lammps_build_invocation(_manifest(), **arguments)

    assert retry.build_directory != first.build_directory
    assert retry.build_directory.name.endswith("-attempt-001")


def test_lammps_build_invalidates_qualification_and_preserves_log(tmp_path):
    source = _lammps_source(tmp_path / "lammps")
    invocation = lammps_build_invocation(
        _manifest(),
        repo_root=REPOSITORY_ROOT,
        source=source,
        prefix=tmp_path / "prefix",
        mpi="off",
        mpi_cxx="",
        jobs=1,
        runner=FakeRunner({}, {}),
        build_root=tmp_path / "build",
    )
    invocation.qualification_path.write_text("{}\n")
    log = invocation.build_directory / "lammps-build.log"
    log.write_text("previous attempt\n")
    invocation.installed_manifest_path.parent.mkdir(parents=True)
    invocation = replace(invocation, commands=())

    run_lammps_build(invocation, FakeRunner({}, {}))

    assert not invocation.qualification_path.exists()
    assert log.read_text() == ""
    assert (
        invocation.build_directory / "lammps-build.previous-001.log"
    ).read_text() == "previous attempt\n"


def test_lammps_hip_configuration_matches_python_target(tmp_path):
    manifest = _manifest("hip", "gfx1151")
    source = _lammps_source(tmp_path / "lammps")
    definitions = lammps_cmake_definitions(
        manifest,
        prefix=tmp_path / "prefix",
        mpi_enabled=False,
        mpi_cxx="",
        lammps_source=source,
    )

    assert definitions["Kokkos_ARCH_AMD_GFX1100"] == "ON"
    assert definitions["Kokkos_IMPL_AMDGPU_FLAGS"] == "--offload-arch=gfx1151"
    assert definitions["SYMMETRIX_SPHERICART_CUDA"] == "OFF"
    assert definitions["SYMMETRIX_SPHERICART_HIP"] == "ON"
    assert definitions["SPHERICART_ENABLE_HIP"] == "ON"


def test_build_frontend_is_not_part_of_installed_project():
    pyproject = tomllib.loads(
        (REPOSITORY_ROOT / "symmetrix/pyproject.toml").read_text()
    )
    scripts = pyproject["project"].get("scripts", {})
    packages = pyproject["tool"]["scikit-build"]["wheel"]["packages"]

    assert "symmetrix-build" not in scripts
    assert "symmetrix_build" not in scripts
    assert packages == ["source/symmetrix"]
    assert not TOOLS_ROOT.is_relative_to(REPOSITORY_ROOT / "symmetrix")


def test_release_version_sources_agree():
    pyproject = tomllib.loads(
        (REPOSITORY_ROOT / "symmetrix/pyproject.toml").read_text()
    )
    version = pyproject["project"]["version"]
    init_source = (
        REPOSITORY_ROOT / "symmetrix/source/symmetrix/__init__.py"
    ).read_text()
    cmake_source = (REPOSITORY_ROOT / "symmetrix/CMakeLists.txt").read_text()
    docs_source = (REPOSITORY_ROOT / "docs/conf.py").read_text()

    assert f'__version__ = "{version}"' in init_source
    assert f'set(SYMMETRIX_FRONTEND_VERSION "{version}" CACHE STRING' in cmake_source
    assert f'release = "{version}"' in docs_source


def test_release_metadata_accepts_unreleased_until_publication(tmp_path):
    prepared = tmp_path / "prepared-release"
    for relative in (
        "symmetrix/pyproject.toml",
        "symmetrix/source/symmetrix/__init__.py",
        "symmetrix/CMakeLists.txt",
        "docs/conf.py",
    ):
        destination = prepared / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY_ROOT / relative, destination)
    version = build_python._frontend_version(prepared / "symmetrix")
    changelog = prepared / "CHANGELOG.md"
    template = f"# Changelog\n\n## {version} - {{date}}\n\n## 0.0.1 - 2020-01-02\n"
    changelog.write_text(template.format(date="Unreleased"))

    assert release_check.release_metadata(prepared) == {
        "version": version,
        "tag": f"v{version}",
        "date": "Unreleased",
    }
    with pytest.raises(ValueError, match="no dated"):
        release_check.release_metadata(prepared, require_dated=True)

    changelog.write_text(template.format(date="2020-01-03"))
    metadata = release_check.release_metadata(prepared, require_dated=True)
    assert metadata["date"] == "2020-01-03"

    changelog.write_text(template.format(date="2020-01-01"))
    with pytest.raises(ValueError, match="predates the latest prior release"):
        release_check.release_metadata(prepared, require_dated=True)


def test_publication_ref_must_be_the_matching_version_tag():
    metadata = {"version": "0.2.0", "date": "2026-10-25", "tag": "v0.2.0"}
    release_check.validate_publication_ref(metadata, "tag", "v0.2.0")
    with pytest.raises(ValueError, match="publication requires tag v0.2.0"):
        release_check.validate_publication_ref(metadata, "branch", "refector")


def test_build_isolation_does_not_install_a_different_cmake():
    pyproject = tomllib.loads(
        (REPOSITORY_ROOT / "symmetrix/pyproject.toml").read_text()
    )

    assert not any(
        requirement.lower().split("[", maxsplit=1)[0].startswith("cmake")
        for requirement in pyproject["build-system"]["requires"]
    )


def test_python_build_prefers_manifest_cmake_on_path():
    manifest = _manifest()

    environment = build_environment(manifest)

    assert (
        Path(environment["PATH"].split(os.pathsep)[0])
        == Path(manifest.toolchain.cmake).parent
    )


@pytest.mark.parametrize(
    ("backend", "cpu_count", "expected"),
    (
        ("cpu", 32, 32),
        ("cuda", 1, 1),
        ("cuda", 8, 4),
        ("hip", 64, 16),
    ),
)
def test_python_build_default_jobs(monkeypatch, backend, cpu_count, expected):
    monkeypatch.setattr(build_cli.os, "cpu_count", lambda: cpu_count)

    assert build_cli._default_python_build_jobs(backend) == expected


def test_python_build_verifies_actual_cmake_against_manifest(tmp_path):
    manifest = _manifest()
    cmake = _executable(tmp_path / "cmake")
    manifest = replace(
        manifest,
        toolchain=replace(manifest.toolchain, cmake=cmake),
    )
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="install",
        build_root=tmp_path / "build",
    )
    (invocation.build_directory / "CMakeCache.txt").write_text(
        f"CMAKE_COMMAND:INTERNAL={manifest.toolchain.cmake}\n"
    )
    runner = FakeRunner({}, {("cmake", "--version"): (0, "cmake version 4.2.0\n", "")})

    record = verify_python_cmake_provenance(invocation, manifest, runner)

    assert record["cmake"] == str(Path(manifest.toolchain.cmake).resolve())
    assert record["cmake_version"] == manifest.toolchain.cmake_version
    assert (invocation.build_directory / "build-toolchain.json").is_file()


def test_python_build_rejects_ephemeral_isolation_cmake(tmp_path):
    manifest = _manifest()
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="install",
        build_root=tmp_path / "build",
    )
    overlay = tmp_path / "deleted-overlay/bin/cmake"
    (invocation.build_directory / "CMakeCache.txt").write_text(
        f"CMAKE_COMMAND:INTERNAL={overlay}\n"
    )

    with pytest.raises(BuildError, match="no longer exists"):
        verify_python_cmake_provenance(invocation, manifest, FakeRunner({}, {}))


def test_current_lammps_creator_aliases_are_real_types():
    header = (
        REPOSITORY_ROOT / "pair_symmetrix/pair_symmetrix_mace_kokkos.h"
    ).read_text()

    assert "using PairSymmetrixMACEKokkosDeviceDouble =" in header
    assert "using PairSymmetrixMACEKokkosHostDouble =" in header
    assert "using PairSymmetrixMACEKokkosDeviceFloat =" in header
    assert "using PairSymmetrixMACEKokkosHostFloat =" in header


def test_manifest_json_is_stable_and_versioned():
    value = json.loads(_manifest().to_json())
    assert value["schema_version"] == 1
    assert value["architecture"]["device_target"] == "native"


def test_active_python_path_does_not_resolve_out_of_virtualenv(tmp_path, monkeypatch):
    base = _executable(tmp_path / "python-base")
    environment_python = tmp_path / "venv/bin/python"
    environment_python.parent.mkdir(parents=True)
    environment_python.symlink_to(base)
    monkeypatch.setattr(build_detect.sys, "executable", str(environment_python))

    assert build_detect._python_executable() == str(environment_python.absolute())


def test_cpu_doctor_uses_stable_worker_placement(monkeypatch):
    monkeypatch.delenv("OMP_PROC_BIND", raising=False)
    monkeypatch.delenv("OMP_PLACES", raising=False)

    environment = build_cli._doctor_environment(_manifest("cpu", "native"))

    assert environment["OMP_PROC_BIND"] == "spread"
    assert environment["OMP_PLACES"] == "threads"


def test_cpu_doctor_preserves_explicit_worker_placement(monkeypatch):
    monkeypatch.setenv("OMP_PROC_BIND", "close")
    monkeypatch.setenv("OMP_PLACES", "cores")

    environment = build_cli._doctor_environment(_manifest("cpu", "native"))

    assert environment["OMP_PROC_BIND"] == "close"
    assert environment["OMP_PLACES"] == "cores"


def test_gpu_doctor_does_not_inject_openmp_placement(monkeypatch):
    monkeypatch.delenv("OMP_PROC_BIND", raising=False)
    monkeypatch.delenv("OMP_PLACES", raising=False)

    environment = build_cli._doctor_environment(_manifest("hip", "gfx1151"))

    assert "OMP_PROC_BIND" not in environment
    assert "OMP_PLACES" not in environment


def test_cross_target_accelerator_install_defers_runtime_qualification():
    manifest = replace(_manifest("cuda", "sm80"), visible_devices=("sm120",))

    reason = build_cli._runtime_qualification_reason(manifest)

    assert reason is not None
    assert "target sm80" in reason
    assert "sm120" in reason


def test_matching_accelerator_target_allows_runtime_qualification():
    assert build_cli._runtime_qualification_reason(_manifest("cuda", "sm80")) is None


def test_cpu_install_always_qualifies_its_runtime():
    assert build_cli._runtime_qualification_reason(_manifest("cpu", "native")) is None


def test_logged_command_mirrors_and_preserves_output(tmp_path, capsys):
    log = tmp_path / "command.log"
    result = CommandRunner().run_logged(
        (
            sys.executable,
            "-u",
            "-c",
            "import sys; print('standard'); print('diagnostic', file=sys.stderr)",
        ),
        log,
    )

    assert result.returncode == 0
    assert capsys.readouterr().out == "standard\ndiagnostic\n"
    assert log.read_text() == "standard\ndiagnostic\n"


@pytest.mark.parametrize(
    ("target", "valid"),
    (("x86-64-v4", True), ("x86-64-v3", True), ("native", True), ("x86-64-v5", False)),
)
def test_cpu_target_levels(target, valid):
    if valid:
        assert build_targets.cpu_architecture(target).device_target == target
    else:
        with pytest.raises(BuildError, match="invalid CPU target"):
            build_targets.cpu_architecture(target)


def test_cpu_v4_is_an_addon_backend_package():
    identity = package_identity(_manifest("cpu", "x86-64-v4"))

    assert identity.base is False
    assert identity.distribution == "symmetrix-xl-cpu-avx512"
    assert identity.package == "symmetrix_backend_cpu_avx512"
    assert identity.module == "_native_cpu_avx512"
    assert identity.selector == "cpu-avx512"
    assert identity.architecture == "x86-64-v4"

    assert package_identity(_manifest("cpu", "x86-64-v3")).base is True
    assert package_identity(_manifest("cpu", "native")).base is True


def test_cpu_v4_cmake_definitions_apply_host_target():
    definitions = cmake_definitions(_manifest("cpu", "x86-64-v4"))

    assert definitions["SYMMETRIX_HOST_ARCH"] == "x86-64-v4"
    assert definitions["Kokkos_ARCH_NATIVE"] == "OFF"


def test_cpu_v4_wheel_project_owns_no_frontend_files(tmp_path):
    manifest = _manifest("cpu", "x86-64-v4")
    invocation = python_build_invocation(
        manifest,
        repo_root=REPOSITORY_ROOT,
        operation="wheel",
        build_root=tmp_path / "build",
        wheel_directory=tmp_path / "dist",
    )
    project = invocation.build_directory / "backend-project"
    metadata = tomllib.loads((project / "pyproject.toml").read_text())
    assert metadata["project"]["name"] == "symmetrix-xl-cpu-avx512"
    assert metadata["project"]["dependencies"] == [
        f"symmetrix-xl=={build_python._frontend_version(REPOSITORY_ROOT / 'symmetrix')}"
    ]
    assert metadata["tool"]["scikit-build"]["wheel"]["packages"] == [
        "source/symmetrix_backend_cpu_avx512"
    ]
    descriptor = json.loads(
        (project / "source/symmetrix_backend_cpu_avx512/backend.json").read_text()
    )
    assert descriptor["selector"] == "cpu-avx512"
    assert descriptor["architecture"] == "x86-64-v4"
    assert descriptor["toolkit"] == ""
    assert not (project / "source/symmetrix").exists()


def test_matrix_spec_parsing_normalizes_targets():
    assert build_matrix.parse_matrix_spec("cuda:13:sm_120").normalized == (
        "cuda:13:sm120"
    )
    assert build_matrix.parse_matrix_spec("hip:7:gfx1151:sramecc+").normalized == (
        "hip:7:gfx1151"
    )
    assert build_matrix.parse_matrix_spec("cpu:x86-64-v4").normalized == ("cpu:avx512")
    assert build_matrix.parse_matrix_spec("cpu:avx512").normalized == "cpu:avx512"
    assert build_matrix.parse_matrix_spec("cpu:avx512").target == "x86-64-v4"
    assert build_matrix.parse_matrix_spec("cuda:12:sm70").normalized == ("cuda:12:sm70")


@pytest.mark.parametrize(
    ("value", "message"),
    (
        ("cpu:12:x86-64-v3", "cpu:<host-target>"),
        ("cuda:sm120", "cuda:<toolkit-major>:<device>"),
        ("cuda:thirteen:sm120", "major version"),
        ("cuda:13:sm99", "not supported by pinned Kokkos"),
        ("cuda:13:sm70", "use a CUDA 12 toolkit for Volta"),
        ("sycl:13:foo", "expected cpu, cuda, hip, or dtk"),
        ("cpu:x86-64-v5", "invalid CPU target"),
        ("cpu:x86-64-v3", "base symmetrix-xl"),
        ("cpu:native", "base symmetrix-xl"),
        ("cpu:none", "base symmetrix-xl"),
    ),
)
def test_matrix_spec_rejects_invalid_specs(value, message):
    with pytest.raises(BuildError, match=message):
        build_matrix.parse_matrix_spec(value)


def test_matrix_rejects_duplicate_normalized_targets():
    specs = [
        build_matrix.parse_matrix_spec("cuda:13:sm_120"),
        build_matrix.parse_matrix_spec("cuda:13:sm120"),
    ]

    with pytest.raises(BuildError, match="duplicate release target"):
        build_matrix.reject_duplicate_targets(specs)

    aliased = [
        build_matrix.parse_matrix_spec("cpu:avx512"),
        build_matrix.parse_matrix_spec("cpu:x86-64-v4"),
    ]

    with pytest.raises(BuildError, match="duplicate release target"):
        build_matrix.reject_duplicate_targets(aliased)


def test_matrix_child_commands_forward_target_selection(tmp_path):
    spec = build_matrix.parse_matrix_spec("cuda:12:sm86")
    detect_command, wheel_command = build_matrix.child_commands(
        spec,
        script=tmp_path / "symmetrix_build.py",
        wheel_directory=tmp_path / "dist",
        cuda_root=Path("/opt/cuda-12"),
        build_root=tmp_path / "build",
        jobs=4,
        accelerator_blas_root=Path("/opt/openblas-static"),
        prebuilt_operator_artifacts="r0",
    )

    for command in (detect_command, wheel_command):
        assert command[1:3] == (str(tmp_path / "symmetrix_build.py"), "detect") or (
            command[1:3] == (str(tmp_path / "symmetrix_build.py"), "wheel")
        )
        assert command[command.index("--backend") + 1] == "cuda"
        assert command[command.index("--cufft-linkage") + 1] == "runtime"
        assert command[command.index("--arch") + 1] == "sm86"
        assert command[command.index("--cuda-root") + 1] == "/opt/cuda-12"
        assert command[command.index("--accelerator-blas-root") + 1] == (
            "/opt/openblas-static"
        )
        assert command[command.index("--prebuilt-operator-artifacts") + 1] == "r0"
    assert detect_command[detect_command.index("--json") - 1] == "detect"
    assert "--build-root" not in detect_command
    assert "--jobs" not in detect_command
    assert wheel_command[wheel_command.index("--build-root") + 1] == str(
        tmp_path / "build"
    )
    assert wheel_command[wheel_command.index("--jobs") + 1] == "4"
    assert wheel_command[wheel_command.index("--wheel-dir") + 1] == str(
        tmp_path / "dist"
    )


def test_matrix_toolkit_mismatch_is_rejected():
    spec = build_matrix.parse_matrix_spec("cuda:12:sm80")

    with pytest.raises(BuildError, match="requires toolkit major 12"):
        build_matrix.verify_matrix_target(spec, _manifest("cuda", "sm80"))


def _fake_backend_wheel(tmp_path, manifest, descriptor):
    identity = package_identity(manifest)
    wheel = (
        tmp_path / f"{identity.distribution.replace('-', '_')}-0.1.1-py3-none-any.whl"
    )
    wheel.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"{identity.package}/backend.json", json.dumps(descriptor, sort_keys=True)
        )
    return wheel


def test_matrix_wheel_descriptor_verification(tmp_path):
    manifest = _manifest("cuda", "sm120")
    identity = package_identity(manifest)
    descriptor = {
        "schema_version": 1,
        "selector": identity.selector,
        "backend": identity.backend,
        "architecture": identity.architecture,
        "distribution": identity.distribution,
        "frontend_version": "0.1.1",
        "native_abi": 1,
        "package": identity.package,
        "module": identity.module,
        "toolkit": identity.toolkit,
    }
    wheel = _fake_backend_wheel(tmp_path, manifest, descriptor)

    assert build_matrix.verify_wheel_descriptor(wheel, manifest)["selector"] == (
        identity.selector
    )

    descriptor["distribution"] = "symmetrix-xl-cuda12-sm120"
    mismatched = _fake_backend_wheel(tmp_path / "other", manifest, descriptor)

    with pytest.raises(BuildError, match="descriptor field 'distribution'"):
        build_matrix.verify_wheel_descriptor(mismatched, manifest)


def test_matrix_base_wheel_descriptor_verification(tmp_path):
    manifest = _manifest("cpu", "x86-64-v3")
    descriptor = {
        "schema_version": 1,
        "selector": "cpu",
        "backend": "cpu",
        "architecture": "x86-64-v3",
        "distribution": "symmetrix-xl",
        "frontend_version": "0.1.1",
        "native_abi": 1,
        "package": "symmetrix",
        "module": "_native_cpu",
        "toolkit": "",
    }
    wheel = tmp_path / "symmetrix_xl-0.1.1-cp312-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "symmetrix/_backend_cpu.json", json.dumps(descriptor, sort_keys=True)
        )

    assert build_matrix.verify_wheel_descriptor(wheel, manifest)["selector"] == "cpu"


def test_sdist_submodule_pins_are_commits():
    pinned = build_sdist.submodule_pinned_commits(REPOSITORY_ROOT, CommandRunner())

    assert set(pinned) == set(build_sdist.SUBMODULE_PATHS)
    assert all(len(commit) == 40 for commit in pinned.values())


def _init_git_repo(runner, path):
    runner.run(("git", "init", "-q", str(path)), check=True)
    runner.run(
        (
            "git",
            "-C",
            str(path),
            "config",
            "user.name",
            "symmetrix-tests",
        ),
        check=True,
    )
    runner.run(
        ("git", "-C", str(path), "config", "user.email", "tests@symmetrix.invalid"),
        check=True,
    )


def _commit_all(runner, path, message):
    runner.run(("git", "-C", str(path), "add", "-A"), check=True)
    runner.run(("git", "-C", str(path), "commit", "-q", "-m", message), check=True)


def test_sdist_staging_vendors_pinned_submodule_commits(tmp_path):
    runner = CommandRunner()
    repository = tmp_path / "repo"
    (repository / "symmetrix").mkdir(parents=True)
    (repository / "symmetrix/pyproject.toml").write_text("[project]\n")
    (repository / "libsymmetrix").mkdir()
    (repository / "libsymmetrix/CMakeLists.txt").write_text("")
    (repository / "tools").mkdir()
    (repository / "tools/helper.py").write_text("")
    (repository / "LICENSE").write_text("MIT\n")
    (repository / "README.md").write_text("readme\n")
    _init_git_repo(runner, repository)
    _commit_all(runner, repository, "base")

    dependency = tmp_path / "dependency"
    dependency.mkdir()
    (dependency / "LICENSE").write_text("BSD-3\n")
    (dependency / "source.cpp").write_text("int value = 1;\n")
    _init_git_repo(runner, dependency)
    _commit_all(runner, dependency, "vendored")
    pinned_commit = build_sdist.head_commit(dependency, runner)

    submodule_path = "libsymmetrix/external/kokkos"
    runner.run(
        ("git", "clone", "-q", str(dependency), str(repository / submodule_path)),
        check=True,
    )
    runner.run(
        (
            "git",
            "-C",
            str(repository),
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{pinned_commit},{submodule_path}",
        ),
        check=True,
    )
    runner.run(
        ("git", "-C", str(repository), "commit", "-q", "-m", "pin dependency"),
        check=True,
    )

    staging = tmp_path / "staging"
    pinned = build_sdist.prepare_sdist_staging(
        repository,
        staging,
        runner,
        paths=(submodule_path,),
    )

    assert pinned == {submodule_path: pinned_commit}
    assert (staging / "symmetrix/pyproject.toml").is_file()
    assert (staging / "libsymmetrix/CMakeLists.txt").is_file()
    assert (staging / "libsymmetrix/external/kokkos/LICENSE").read_text() == "BSD-3\n"
    assert (staging / "libsymmetrix/external/kokkos/source.cpp").is_file()
    assert not list(staging.rglob(".git*"))


def test_sdist_license_gate_requires_license_text(tmp_path):
    (tmp_path / "good").mkdir()
    (tmp_path / "good/LICENSE").write_text("MIT\n")
    (tmp_path / "bad").mkdir()

    assert build_sdist.verify_vendored_licenses(tmp_path, paths=("good",)) == {
        "good": "LICENSE"
    }
    with pytest.raises(BuildError, match="license text"):
        build_sdist.verify_vendored_licenses(tmp_path, paths=("bad",))


def test_sdist_license_gate_accepts_cblas_source_notice(tmp_path):
    path = "libsymmetrix/external/cblas-prototypes"
    dependency = tmp_path / path
    dependency.mkdir(parents=True)
    (dependency / "README.md").write_text("Netlib cblas.h source notice\n")

    assert build_sdist.verify_vendored_licenses(tmp_path, paths=(path,)) == {
        path: "README.md"
    }


def _write_sdist(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name in members:
            payload = b"placeholder\n"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_sdist_contents_verification(tmp_path):
    root = "symmetrix_xl-0.1.1"
    members = [
        *(f"{root}/{member}" for member in build_sdist.REQUIRED_SDIST_MEMBERS),
        f"{root}/VENDORED_DEPS.json",
        f"{root}/libsymmetrix/external/cblas-prototypes/include/cblas.h",
        f"{root}/external/pybind11/.gitattributes",
    ]
    complete = tmp_path / "complete.tar.gz"
    _write_sdist(complete, members)

    record = build_sdist.verify_sdist_contents(complete, "0.1.1")

    assert record["filename"] == "complete.tar.gz"
    assert record["members"] == len(members)
    assert record["unique_members"] == len(members)
    assert len(record["sha256"]) == 64

    incomplete = [
        name for name in members if not name.endswith("kokkos/CMakeLists.txt")
    ]
    missing = tmp_path / "missing.tar.gz"
    _write_sdist(missing, incomplete)
    with pytest.raises(BuildError, match="not self-contained"):
        build_sdist.verify_sdist_contents(missing, "0.1.1")

    polluted = tmp_path / "polluted.tar.gz"
    _write_sdist(
        polluted, [*members, f"{root}/libsymmetrix/external/kokkos/.git/config"]
    )
    with pytest.raises(BuildError, match="VCS metadata"):
        build_sdist.verify_sdist_contents(polluted, "0.1.1")

    for suffix in (
        "catalog.json",
        "r0/operator.cpp",
        "r0/operator.metadata.json",
        "r0/operator.so",
    ):
        generated_polluted = tmp_path / f"generated-{Path(suffix).name}.tar.gz"
        _write_sdist(
            generated_polluted,
            [*members, f"{root}/source/symmetrix/_operator_artifacts/{suffix}"],
        )
        with pytest.raises(BuildError, match="generated operator package data"):
            build_sdist.verify_sdist_contents(generated_polluted, "0.1.1")


def test_sdist_rejects_duplicate_archive_member_paths(tmp_path):
    root = "symmetrix_xl-0.1.1"
    members = [
        *(f"{root}/{member}" for member in build_sdist.REQUIRED_SDIST_MEMBERS),
        f"{root}/VENDORED_DEPS.json",
        f"{root}/libsymmetrix/external/cblas-prototypes/include/cblas.h",
    ]
    duplicate = f"{root}/libsymmetrix/CMakeLists.txt"
    archive = tmp_path / "duplicate.tar.gz"
    _write_sdist(archive, [*members, duplicate])

    with pytest.raises(BuildError, match="duplicate archive member paths"):
        build_sdist.verify_sdist_contents(archive, "0.1.1")


@pytest.mark.parametrize(
    "suffix",
    (
        "catalog.json",
        "r0/operator.cpp",
        "r0/operator.metadata.json",
        "r0/operator.cpp.o",
        "r0/operator.so",
    ),
)
def test_sdist_rejects_generated_operator_build_tree_content(tmp_path, suffix):
    root = "symmetrix_xl-0.1.1"
    members = [
        *(f"{root}/{member}" for member in build_sdist.REQUIRED_SDIST_MEMBERS),
        f"{root}/VENDORED_DEPS.json",
        f"{root}/libsymmetrix/external/cblas-prototypes/include/cblas.h",
        f"{root}/build/generated-operator-artifacts/{suffix}",
    ]
    polluted = tmp_path / f"generated-build-{Path(suffix).name}.tar.gz"
    _write_sdist(polluted, members)

    with pytest.raises(BuildError, match="generated operator build-tree content"):
        build_sdist.verify_sdist_contents(polluted, "0.1.1")


@pytest.mark.parametrize(
    "member",
    (
        "source/symmetrix/__pycache__/module.pyc",
        "benchmarks/private-results.jsonl",
        "source/symmetrix/private.model",
        "source/symmetrix/runtime.cubin",
    ),
)
def test_sdist_rejects_cache_result_model_and_runtime_binary_members(tmp_path, member):
    root = "symmetrix_xl-0.1.1"
    members = [
        *(f"{root}/{required}" for required in build_sdist.REQUIRED_SDIST_MEMBERS),
        f"{root}/VENDORED_DEPS.json",
        f"{root}/libsymmetrix/external/cblas-prototypes/include/cblas.h",
        f"{root}/{member}",
    ]
    polluted = tmp_path / f"polluted-{Path(member).name}.tar.gz"
    _write_sdist(polluted, members)

    with pytest.raises(BuildError, match="cache, benchmark|binary or private-model"):
        build_sdist.verify_sdist_contents(polluted, "0.1.1")


def test_sdist_allows_vendored_source_directories_named_benchmarks(tmp_path):
    root = "symmetrix_xl-0.1.1"
    members = [
        *(f"{root}/{required}" for required in build_sdist.REQUIRED_SDIST_MEMBERS),
        f"{root}/VENDORED_DEPS.json",
        f"{root}/libsymmetrix/external/cblas-prototypes/include/cblas.h",
        f"{root}/libsymmetrix/external/json/tests/benchmarks/CMakeLists.txt",
    ]
    archive = tmp_path / "vendored-benchmarks.tar.gz"
    _write_sdist(archive, members)

    build_sdist.verify_sdist_contents(archive, "0.1.1")


def test_sdist_configuration_is_self_contained():
    pyproject = tomllib.loads(
        (REPOSITORY_ROOT / "symmetrix/pyproject.toml").read_text()
    )
    sdist_options = pyproject["tool"]["scikit-build"].get("sdist", {})
    assert "force-include" not in sdist_options
    # scikit-build-core rejects underscore option names at build time.
    assert "force_include" not in sdist_options
    assert (
        pyproject["tool"]["scikit-build"]["cmake"]["define"][
            "SYMMETRIX_REDACT_BUILD_PATHS"
        ]
        == "ON"
    )
    assert pyproject["project"]["license"] == "MIT"
    assert pyproject["project"]["license-files"] == [
        "LICENSE",
        "THIRD_PARTY_LICENSES.md",
    ]
    assert (REPOSITORY_ROOT / "symmetrix/LICENSE").read_text() == (
        REPOSITORY_ROOT / "LICENSE"
    ).read_text()

    core_cmake = (REPOSITORY_ROOT / "libsymmetrix/CMakeLists.txt").read_text()
    assert "../symmetrix/source/symmetrix" in core_cmake
    assert "../source/symmetrix" in core_cmake
    for header in (
        "mace_jit_cuda_plugin_abi.h",
        "mace_nonlinear_jit_cuda_plugin_abi.h",
    ):
        assert f"source/symmetrix/{header}" in build_sdist.REQUIRED_SDIST_MEMBERS
    assert (REPOSITORY_ROOT / "symmetrix/THIRD_PARTY_LICENSES.md").read_text() == (
        REPOSITORY_ROOT / "THIRD_PARTY_LICENSES.md"
    ).read_text()

    source = (REPOSITORY_ROOT / "symmetrix/CMakeLists.txt").read_text()
    assert (
        'if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../libsymmetrix/CMakeLists.txt")'
        in (source)
    )
    assert (
        'set(SYMMETRIX_LIBSYM_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libsymmetrix")'
        in (source)
    )


def test_sdist_staging_relocates_core_inside_project(tmp_path):
    staged_tree = tmp_path / "tree"
    core = staged_tree / "libsymmetrix"
    project = staged_tree / "symmetrix"
    build_tools = staged_tree / "tools/_symmetrix_build"
    core.mkdir(parents=True)
    project.mkdir()
    build_tools.mkdir(parents=True)
    (core / "CMakeLists.txt").write_text("project(libsymmetrix)\n")
    for filename in build_sdist.SDIST_BUILD_TOOL_FILES:
        (build_tools / filename).write_text(f"# {filename}\n")

    build_sdist.make_sdist_tree_self_contained(staged_tree)

    assert not core.exists()
    assert (project / "libsymmetrix/CMakeLists.txt").read_text() == (
        "project(libsymmetrix)\n"
    )
    for filename in build_sdist.SDIST_BUILD_TOOL_FILES:
        assert (project / "tools/_symmetrix_build" / filename).read_text() == (
            f"# {filename}\n"
        )

    with pytest.raises(BuildError, match="missing"):
        build_sdist.make_sdist_tree_self_contained(staged_tree)


def test_sdist_project_license_copy_gate(tmp_path):
    repository = tmp_path / "repo"
    (repository / "symmetrix").mkdir(parents=True)
    (repository / "LICENSE").write_text("MIT\n")

    with pytest.raises(BuildError, match="symmetrix/LICENSE"):
        build_sdist.verify_project_license_copy(repository)

    (repository / "symmetrix/LICENSE").write_text("MIT\n")
    build_sdist.verify_project_license_copy(repository)

    (repository / "symmetrix/LICENSE").write_text("divergent\n")
    with pytest.raises(BuildError, match="differs"):
        build_sdist.verify_project_license_copy(repository)


def test_sdist_rejects_dirty_worktree(tmp_path):
    dirty = FakeRunner(
        {},
        {
            ("git", "-C", str(tmp_path), "status", "--porcelain"): (
                0,
                " M symmetrix/pyproject.toml\n",
                "",
            )
        },
    )
    with pytest.raises(BuildError, match="uncommitted changes"):
        build_sdist.verify_clean_worktree(tmp_path, dirty)

    clean = FakeRunner(
        {}, {("git", "-C", str(tmp_path), "status", "--porcelain"): (0, "", "")}
    )
    build_sdist.verify_clean_worktree(tmp_path, clean)


def test_sdist_smoke_check_builds_wheel_from_itself(tmp_path):
    root = "symmetrix_xl-0.1.1"
    sdist = tmp_path / f"{root}.tar.gz"
    _write_sdist(sdist, [f"{root}/pyproject.toml", f"{root}/LICENSE"])
    rebuild_args = (
        Path(sys.executable).name,
        "-m",
        "build",
        "--wheel",
        "--outdir",
        str(tmp_path / "smoke-output"),
        str(tmp_path / "smoke-extracted" / root),
    )

    healthy = FakeRunner({}, {rebuild_args: (0, "", "")})
    build_sdist.verify_sdist_rebuilds_from_itself(
        sdist, sys.executable, healthy, tmp_path, "0.1.1"
    )
    assert (tmp_path / "smoke-extracted" / root / "pyproject.toml").is_file()

    broken = FakeRunner(
        {}, {rebuild_args: (1, "", "License file not found ('../LICENSE')\n")}
    )
    with pytest.raises(BuildError, match="cannot build a wheel from"):
        build_sdist.verify_sdist_rebuilds_from_itself(
            sdist, sys.executable, broken, tmp_path, "0.1.1"
        )
    assert "License file not found" in (tmp_path / "sdist-smoke.log").read_text()


KOKKOSFFT_PATH = "libsymmetrix/external/kokkos-fft"
KOKKOSFFT_URL = "https://github.com/kokkos/kokkos-fft"
KOKKOSFFT_PINNED_COMMIT = "28cbdc0bb8e5205992c42d82b63716fe56a8f058"
KOKKOSFFT_PINNED_VERSION = "2.0.0"


def test_kokkosfft_submodule_is_pinned_to_the_official_release():
    pinned = build_sdist.submodule_pinned_commits(REPOSITORY_ROOT, CommandRunner())

    assert pinned[KOKKOSFFT_PATH] == KOKKOSFFT_PINNED_COMMIT
    assert (
        f'[submodule "{KOKKOSFFT_PATH}"]'
        in (REPOSITORY_ROOT / ".gitmodules").read_text()
    )
    assert f"url = {KOKKOSFFT_URL}" in (REPOSITORY_ROOT / ".gitmodules").read_text()

    upstream = (REPOSITORY_ROOT / KOKKOSFFT_PATH / "CMakeLists.txt").read_text()
    assert f"project(KokkosFFT VERSION {KOKKOSFFT_PINNED_VERSION} LANGUAGES CXX)" in (
        upstream
    )

    checkout = CommandRunner().run(
        ("git", "-C", str(REPOSITORY_ROOT / KOKKOSFFT_PATH), "rev-parse", "HEAD")
    )
    assert checkout.stdout.strip() == KOKKOSFFT_PINNED_COMMIT


def test_sdist_vendors_the_kokkosfft_source_and_its_license_text():
    assert KOKKOSFFT_PATH in build_sdist.SUBMODULE_PATHS
    assert f"{KOKKOSFFT_PATH}/CMakeLists.txt" in build_sdist.REQUIRED_SDIST_MEMBERS
    assert f"{KOKKOSFFT_PATH}/LICENSES/MIT.txt" in build_sdist.REQUIRED_SDIST_MEMBERS
    assert (
        f"{KOKKOSFFT_PATH}/LICENSES/Apache-2.0.txt"
        in build_sdist.REQUIRED_SDIST_MEMBERS
    )

    tree = REPOSITORY_ROOT / KOKKOSFFT_PATH
    for member in ("CMakeLists.txt", "COPYRIGHT.md", "LICENSES/MIT.txt"):
        assert (tree / member).is_file()


def test_sdist_license_gate_accepts_the_kokkosfft_reuse_notice(tmp_path):
    dependency = tmp_path / KOKKOSFFT_PATH
    dependency.mkdir(parents=True)
    (dependency / "COPYRIGHT.md").write_text("MIT OR Apache-2.0 WITH LLVM-exception\n")

    assert build_sdist.verify_vendored_licenses(tmp_path, paths=(KOKKOSFFT_PATH,)) == {
        KOKKOSFFT_PATH: "COPYRIGHT.md"
    }


def test_source_checkout_validation_requires_the_kokkosfft_source(tmp_path):
    root = tmp_path / "repo"
    for relative in (
        "symmetrix/pyproject.toml",
        "symmetrix/CMakeLists.txt",
        "libsymmetrix/external/kokkos/CMakeLists.txt",
        "libsymmetrix/external/kokkos-kernels/CMakeLists.txt",
        "libsymmetrix/external/sphericart/sphericart/CMakeLists.txt",
        "libsymmetrix/external/json/CMakeLists.txt",
        "symmetrix/external/pybind11/CMakeLists.txt",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    with pytest.raises(BuildError, match="kokkos-fft"):
        build_detect.validate_source_checkout(
            root, FakeRunner({"git": "/usr/bin/git"}, {})
        )

    (root / KOKKOSFFT_PATH).mkdir(parents=True)
    (root / KOKKOSFFT_PATH / "CMakeLists.txt").write_text("")
    build_detect.validate_source_checkout(root, FakeRunner({"git": "/usr/bin/git"}, {}))


def _cpu_detection_runner(tmp_path):
    cmake = _executable(tmp_path / "cmake")
    cxx = _executable(tmp_path / "g++")
    gfortran = _executable(tmp_path / "gfortran")
    return FakeRunner(
        {"cmake": cmake, "g++": cxx, "gfortran": gfortran},
        {
            ("cmake", "--version"): (0, "cmake version 4.2.0\n", ""),
            ("g++", "--version"): (0, "g++ test compiler\n", ""),
        },
    )


@pytest.mark.parametrize("policy", ("auto", "on", "off"))
def test_cpu_manifest_records_the_particle_mesh_policy(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(
        build_detect.ctypes.util,
        "find_library",
        lambda name: "libopenblas.so" if name == "openblas" else None,
    )

    manifest = detect_target(
        DetectionRequest(backend="cpu", cpu_target="native", particle_mesh=policy),
        repo_root=REPOSITORY_ROOT,
        runner=_cpu_detection_runner(tmp_path),
        devices=DeviceProbe((), ()),
    )

    assert manifest.particle_mesh_policy == policy


def test_detection_rejects_an_invalid_particle_mesh_policy():
    with pytest.raises(BuildError, match="particle-mesh"):
        detect_target(
            DetectionRequest(backend="cpu", particle_mesh="sometimes"),
            repo_root=REPOSITORY_ROOT,
            runner=FakeRunner({}, {}),
            devices=DeviceProbe((), ()),
        )


def test_manifest_round_trip_preserves_the_particle_mesh_policy(tmp_path):
    manifest = replace(_manifest("cpu", "x86-64-v3"), particle_mesh_policy="off")
    path = tmp_path / "target.json"

    manifest.write(path)
    loaded = TargetManifest.read(path)

    assert loaded.particle_mesh_policy == "off"
    assert "particle_mesh_policy" in loaded.to_dict()
    assert "fourier_d3_policy" not in loaded.to_dict()
    assert loaded == manifest
    assert loaded.fingerprint == manifest.fingerprint


def test_manifest_defaults_the_particle_mesh_policy_to_auto(tmp_path):
    path = tmp_path / "target.json"
    value = _manifest("cpu", "x86-64-v3").to_dict()
    value.pop("particle_mesh_policy")
    path.write_text(json.dumps(value))

    assert TargetManifest.read(path).particle_mesh_policy == "auto"


def test_manifest_reads_the_legacy_fourier_d3_policy(tmp_path):
    path = tmp_path / "target.json"
    value = _manifest("cpu", "x86-64-v3").to_dict()
    value["fourier_d3_policy"] = value.pop("particle_mesh_policy")
    value["fourier_d3_policy"] = "off"
    path.write_text(json.dumps(value))

    loaded = TargetManifest.read(path)

    assert loaded.particle_mesh_policy == "off"
    assert "fourier_d3_policy" not in loaded.to_dict()


def test_manifest_rejects_conflicting_particle_mesh_policy_names(tmp_path):
    path = tmp_path / "target.json"
    value = _manifest("cpu", "x86-64-v3").to_dict()
    value["particle_mesh_policy"] = "on"
    value["fourier_d3_policy"] = "off"
    path.write_text(json.dumps(value))

    with pytest.raises(BuildError, match="conflicting particle_mesh_policy"):
        TargetManifest.read(path)


@pytest.mark.parametrize(
    ("policy", "expected"), (("auto", "AUTO"), ("on", "ON"), ("off", "OFF"))
)
def test_cmake_definitions_request_the_particle_mesh_policy(policy, expected):
    manifest = replace(_manifest("cpu", "native"), particle_mesh_policy=policy)

    definitions = cmake_definitions(manifest)

    assert definitions["SYMMETRIX_PARTICLE_MESH"] == expected
    assert "SYMMETRIX_FOURIER_D3" not in definitions


def test_cross_backend_manifest_replay_preserves_the_particle_mesh_policy(tmp_path):
    manifest = replace(_manifest("cpu", "x86-64-v3"), particle_mesh_policy="off")
    path = tmp_path / "target.json"
    manifest.write(path)
    args = SimpleNamespace(
        target_manifest=path,
        backend="cuda",
        arch=None,
        cpu_target=None,
        cuda_root=None,
        rocm_root=None,
        cxx=None,
        host_cxx=None,
        generator=None,
        blas=None,
        mkl_root=None,
    )

    request, _ = build_cli._base_request(args)

    assert request.particle_mesh == "off"


def test_particle_mesh_cli_flag_sets_the_shared_policy():
    args = build_cli._parser().parse_args(
        ["detect", "--backend", "cpu", "--particle-mesh", "off"]
    )

    request, _ = build_cli._base_request(args)

    assert request.particle_mesh == "off"


def test_legacy_fourier_d3_cli_flag_sets_the_shared_policy():
    args = build_cli._parser().parse_args(
        ["detect", "--backend", "cpu", "--fourier-d3", "off"]
    )

    with pytest.warns(FutureWarning, match="--fourier-d3"):
        request, _ = build_cli._base_request(args)

    assert request.particle_mesh == "off"


def test_conflicting_particle_mesh_cli_flags_are_rejected():
    args = build_cli._parser().parse_args(
        [
            "detect",
            "--backend",
            "cpu",
            "--particle-mesh",
            "on",
            "--fourier-d3",
            "off",
        ]
    )

    with pytest.raises(BuildError, match="conflicting particle-mesh policies"):
        build_cli._base_request(args)
