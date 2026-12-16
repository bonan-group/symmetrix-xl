"""Device-independent acceptance checks for the CUDA 13 sm120 release lane."""

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import audit_cuda_release_wheel as audit  # noqa: E402

MANIFEST = ROOT / "symmetrix/source/symmetrix/foundation_operator_manifest.json"
MODEL = "canonical-model-json/mace-mpa-0-medium.json"
BUILD = (ROOT / "tools/build_cuda_manylinux_in_container.sh").read_text()


def test_cuda_mh0_workflow_audits_each_repaired_wheel():
    workflow = (ROOT / ".github/workflows/release-cuda-wheels.yaml").read_text()
    assert (
        f"matrix.cuda_major == '13' && matrix.target == 'sm120' && '{MODEL}' || ''"
        in workflow
    )
    assert (
        '--env "MH0_AOT_MODEL=${MH0_AOT_MODEL:-}"'
        in (ROOT / "tools/build_cuda_manylinux_wheels.sh").read_text()
    )
    assert "--prebuilt-mode full --require-mh0-aot" in workflow
    assert workflow.index(
        'cmp "$RUNNER_TEMP/cuda-audit.json" "wheelhouse/cuda13-sm120/$abi/mh0-inventory.json"'
    ) < workflow.index("Upload wheel and audit")
    assert (
        BUILD.index("wheel-matrix")
        < BUILD.index("stage-package")
        < BUILD.index("auditwheel repair")
        < BUILD.index("--require-stage-package")
        < BUILD.index("--require-mh0-aot")
    )
    assert '--model "$MH0_AOT_MODEL" --target sm_120 --precision float32' in BUILD
    assert '--raw-wheel "${raw_wheels[0]}"' in BUILD


@pytest.mark.parametrize(
    "major,target,model,error",
    [
        ("13", "sm120", "", ""),
        ("12", "sm80", "", ""),
        ("13", "sm120", MODEL, "missing offline CUDA driver stub"),
        ("13", "sm120", "other.json", "canonical MPA-0 medium"),
        ("12", "sm120", MODEL, "requires CUDA 13 sm120"),
        ("13", "sm90", MODEL, "requires CUDA 13 sm120"),
    ],
)
def test_cuda_mh0_preflight_without_driver_stub(tmp_path, major, target, model, error):
    # Only run the preflight, before pip or the native build.
    preflight = BUILD[
        BUILD.index("operator_args=(") : BUILD.index(
            '"$build_python" -m pip install auditwheel'
        )
    ]
    result = subprocess.run(
        ["bash", "-eu", "-c", preflight + 'echo "${operator_args[@]}"'],
        env=dict(
            CUDA_MAJOR=major,
            CUDA_TARGET=target,
            CUDA_HOME=str(tmp_path),
            MH0_AOT_MODEL=model,
        ),
        text=True,
        capture_output=True,
    )
    if error:
        assert result.returncode == 1 and error in result.stderr
    else:
        assert (
            result.returncode == 0
            and result.stdout.strip() == "--prebuilt-operator-artifacts r0"
        )


@pytest.mark.parametrize(
    "damage,reason",
    [
        (None, None),
        ("missing", "all nine"),
        ("source", "differs from the checkout"),
        ("model", "provenance mismatch"),
        ("variant", "wrong CUDA MH0 variant"),
        ("target", "sm_120 cubin"),
        ("precision", "embedded identity mismatch"),
        ("compiler", "compiler provenance"),
        ("operator", "operator payload changed"),
        ("stub", "unexpected CUDA wheel member"),
    ],
)
def test_cuda_mh0_postrepair_inventory(tmp_path, monkeypatch, damage, reason):
    source = {
        "source_content_sha256": "a" * 64,
        "native_source_content_sha256": "b" * 64,
    }
    monkeypatch.setattr(audit, "symmetrix_source_fingerprint", lambda _: "a" * 64)
    monkeypatch.setattr(
        audit, "symmetrix_native_source_fingerprint", lambda _: "b" * 64
    )
    publisher = next(
        m
        for m in json.loads(MANIFEST.read_text())["models"]
        if m["id"] == "mace-mpa-0-medium"
    )
    digest = publisher["prebuilt"]["model_json_sha256"].removeprefix("sha256:")
    operator = "addon/_operator_artifacts/op.cubin"
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    header[18] = 190
    header[49] = 120
    raw = tmp_path / "raw.whl"
    with zipfile.ZipFile(raw, "w") as before:
        before.writestr(operator, header)
    with zipfile.ZipFile(tmp_path / "repaired.whl", "w") as wheel:
        wheel.writestr(operator, header + (b"x" if damage == "operator" else b""))
        if damage == "stub":
            wheel.writestr("addon/libcuda.so.1", b"stub")
        for stage, variant in audit._MH0_VARIANTS.items():
            if damage == "missing" and stage == "readout":
                continue
            folder = f"addon/_stage_artifacts/{stage}/"
            provenance = dict(
                source,
                pipeline="mh0",
                stage=stage,
                target="sm_120",
                variant=variant,
                model_file_sha256=digest,
            )
            if damage == "model":
                provenance["model_file_sha256"] = "c" * 64
            if damage == "variant":
                provenance["variant"] = "other"
            entry = {
                "artifact": {"name": "stage.cubin"},
                "compiler_command": [
                    "NVRTC-12.9" if damage == "compiler" else "NVRTC-13.3"
                ],
                "compiler_options": ["--std=c++20", "--gpu-architecture=sm_120"],
                "provenance": provenance,
                "source_identity": {"stage_key": stage},
            }
            if damage == "target":
                header[49] = 90
            precision = "float64" if damage == "precision" else "float32"
            metadata = f'"precision":"{precision}"{stage}:{variant}' + "".join(
                source.values()
            )
            wheel.writestr(folder + "stage.cubin", header + metadata.encode())
            wheel.writestr(folder + "manifest.json", json.dumps(entry))
        if damage == "source":
            source["source_content_sha256"] = "d" * 64
        if reason:
            with pytest.raises(audit.BuildError, match=reason):
                audit._mh0_inventory(wheel, "addon", source, MANIFEST, raw)
        else:
            report = audit._mh0_inventory(wheel, "addon", source, MANIFEST, raw)
            assert len(report["stages"]) == 9
            assert len(report["members"]) == 19
            assert report["model_file_sha256"] == digest


@pytest.mark.skipif(
    platform.machine() != "x86_64"
    or platform.libc_ver()[0] != "glibc"
    or not shutil.which("cc"),
    reason="the CUDA qualification guard requires Linux x86-64 glibc and cc",
)
def test_nvrtc_guard_blocks_explicit_handle_but_allows_other_calls(tmp_path):
    guard = tmp_path / "guard.so"
    library = tmp_path / "library.so"
    compile_shared = ["cc", "-shared", "-fPIC", "-Wall", "-Werror"]
    subprocess.run(
        [*compile_shared, ROOT / "tools/nvrtc_compile_guard.c", "-o", guard], check=True
    )
    subprocess.run(
        [*compile_shared, "-x", "c", "-", "-o", library],
        input=b"int nvrtcCompileProgram(void *p, int n, const char **opts){return 0;} int other(void){return 3;}",
        check=True,
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); assert lib.other()==3; lib.nvrtcCompileProgram(None,0,None)",
            library,
        ],
        env={"LD_AUDIT": str(guard)},
        capture_output=True,
    )
    assert (
        result.returncode == 86 and b"unexpected nvrtcCompileProgram" in result.stderr
    )
