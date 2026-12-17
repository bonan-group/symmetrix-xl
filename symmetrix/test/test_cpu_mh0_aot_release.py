"""Release-only CPU stage wiring and cold installed-wheel guardrails."""

from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_mh0_aot as gate  # noqa: E402
from _symmetrix_build.command import BuildError  # noqa: E402
from _symmetrix_build.wheel_audit import verify_cpu_v3_disassembly  # noqa: E402


def test_cpu_release_injects_portable_stages_after_repair():
    workflow = (ROOT / ".github/workflows/release-cpu-wheels.yaml").read_text()
    outer = (ROOT / "tools/build_cpu_manylinux_wheels.sh").read_text()
    inner = (ROOT / "tools/build_cpu_manylinux_in_container.sh").read_text()
    assert "MH0_AOT_MODEL: canonical-model-json/mace-mpa-0-medium.json" in workflow
    assert '--env "MH0_AOT_MODEL=${MH0_AOT_MODEL:-}"' in outer
    assert inner.index("model-inputs") < inner.index("symmetrix_build.py wheel")
    repair = inner.index("tools/repair_cpu_wheel_runtime.py")
    inject = inner.index("symmetrix_build.py stage-package")
    assert repair < inject < inner.index("tools/check_wheel_contents.py")
    assert "$ORIGIN/../../../symmetrix_xl.libs" in inner[repair:inject]
    assert '--model "$MH0_AOT_MODEL" --pipeline mh0' in inner[inject:]
    assert "--target host --host-target portable --precision float32" in inner[inject:]
    assert '--require-stage-package "$stage_root"' in inner[inject:]
    assert "--require-cpu-runtime" in inner


def test_cpu_qualification_checks_the_preserved_wheel_with_independent_inputs():
    workflow = (ROOT / ".github/workflows/release-cpu-wheels.yaml").read_text()
    assert "python tools/mh0_aot_fixtures.py --output mh0-fixtures" in workflow
    assert "wheelhouse/cpu/cp312-cp312/SHA256SUMS" in workflow
    qualify = workflow.split("\n  qualify-full:", 1)[1]
    digest = qualify.index("sha256sum --check SHA256SUMS")
    install = qualify.index("pip install wheelhouse/*.whl")
    cold = qualify.index("python -I tools/check_mh0_aot.py --wheel wheelhouse/*.whl")
    assert (
        digest
        < install
        < cold
        < qualify.index("Install wheel and release test dependencies")
    )
    assert "--fixtures mh0-fixtures" in qualify[cold:]


def test_cpu_v3_gate_checks_avx512_and_fallback_in_dispatched_r1():
    owner = "(anonymous namespace)::r1_forward_owner(SymmetrixJitHostR1ForwardArgsV2 const*, int, int)"
    default = f"00000000 <{owner} [clone .default]>:\n   0: vmovaps %ymm0,%ymm1\n"
    wide = f"00000010 <{owner} [clone .arch_x86_64_v4]>:\n  10: vmovaps %zmm0,%zmm1\n"
    resolver = f"00000020 <{owner} [clone .resolver]>:\n  20: ret\n"
    module = "r1-standard-l1-float32.so"
    verify_cpu_v3_disassembly(
        default + wide + resolver, module=module, r1_dispatch=True
    )

    with pytest.raises(BuildError, match="AVX-512 instruction found"):
        verify_cpu_v3_disassembly(default + wide + resolver, module=module)
    with pytest.raises(BuildError, match="outside an R1 v4 clone"):
        verify_cpu_v3_disassembly(
            default.replace("%ymm", "%zmm") + wide + resolver,
            module=module,
            r1_dispatch=True,
        )
    with pytest.raises(BuildError, match="missing a baseline clone or resolver"):
        verify_cpu_v3_disassembly(wide + resolver, module=module, r1_dispatch=True)


def test_cpu_trace_allows_workers_but_no_child_or_network_attempts():
    initial = '101 execve("/python", ["python"], 0) = 0\n'
    gate.verify_cpu_trace(initial + "101 clone3({flags=CLONE_THREAD|CLONE_VM}) = 102")
    for attempt in (
        "fork()",
        "vfork()",
        "clone(flags=SIGCHLD)",
        "clone3({flags=CLONE_VM})",
        'execve("/cc")',
        'execveat(3, "cc")',
        "socket(AF_INET)",
    ):
        with pytest.raises(AssertionError):
            gate.verify_cpu_trace(initial + f"101 {attempt} = -1 EPERM")


def test_cpu_gate_checks_installed_runtime_and_sbom_bytes(tmp_path):
    package = tmp_path / "symmetrix"
    wheel = tmp_path / "example.whl"
    members = (
        "symmetrix/_native_cpu.so",
        "symmetrix/_stage_artifacts/key/module.so",
        "symmetrix/_operator_artifacts/catalog.json",
        "symmetrix_xl.libs/libgomp.so.1",
        "symmetrix_xl.dist-info/cpu-runtime.json",
        "symmetrix_xl.dist-info/sboms/auditwheel.cdx.json",
    )
    with zipfile.ZipFile(wheel, "w") as z:
        for name in members:
            z.writestr(name, b"original")
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"original")
    gate.verify_install(wheel, package)
    for name in members:
        path = tmp_path / name
        path.write_bytes(b"changed")
        with pytest.raises(AssertionError):
            gate.verify_install(wheel, package)
        path.write_bytes(b"original")
