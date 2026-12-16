"""Cold installed CPU or CUDA 13 sm120 MH0 qualification on Linux, without torch or build tools."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
from importlib import metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def block_launches(*, cuda=False):
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    assert ctx.value
    syscalls = [b"execve", b"execveat"]
    if not cuda:
        syscalls.append(b"socket")
    for name in syscalls:
        nr = lib.seccomp_syscall_resolve_name(name)
        assert nr >= 0
        assert lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0) == 0
    assert lib.seccomp_load(ctx) == 0
    lib.seccomp_release(ctx)


def verify_install(wheel, package):
    with zipfile.ZipFile(wheel) as archive:
        members = {
            n
            for n in archive.namelist()
            if n.startswith(
                (
                    f"{package.name}/_stage_artifacts/",
                    f"{package.name}/_operator_artifacts/",
                    f"{package.name}/_native_",
                )
            )
            and not n.endswith("/")
        }
        installed = {
            str(p.relative_to(package.parent))
            for folder in ("_stage_artifacts", "_operator_artifacts")
            for p in (package / folder).rglob("*")
            if p.is_file()
        }
        assert installed == {n for n in members if "_artifacts/" in n}
        if package.name == "symmetrix":
            # pip rewrites RECORD to account for scripts and bytecode. All
            # installed package, runtime and SBOM bytes must stay intact.
            members.update(
                n for n in archive.namelist() if not n.endswith(("/", "/RECORD"))
            )
            assert "symmetrix_xl.libs/libgomp.so.1" in members
            assert any(n.endswith(".dist-info/cpu-runtime.json") for n in members)
            assert any(
                n.endswith(".dist-info/sboms/auditwheel.cdx.json") for n in members
            )
        for name in members:
            assert archive.read(name) == (package.parent / name).read_bytes(), name


def verify_operators(calc, package, *, cuda):
    operators = package / "_operator_artifacts"
    catalog = json.loads((operators / "catalog.json").read_bytes())["artifacts"]
    modules = dict(calc.jit_operator_modules)
    assert set(modules) == {"R0", "M0", "M1"}
    modules["R1"] = {
        "status": calc.jit_status,
        "origin": calc.jit_origin,
        "artifact_path": calc.jit_artifact_path,
        "artifact_id": calc.jit_artifact_id,
    }
    identities = {}
    for op, info in modules.items():
        # R0 reports its retained origin separately from the plugin fields.
        origin = info["artifact_origin"] if op == "R0" else info["origin"]
        assert info["status"] == "loaded" and origin == "prebuilt", (op, info)
        path = Path(info["artifact_path"])
        (entry,) = [
            e
            for e in catalog
            if e["operator"] == op and operators / e["installed_relative_path"] == path
        ]
        assert entry["checksum"] == "sha256:" + digest(path.read_bytes())
        identity = entry["identity"]
        assert identity["precision"] == "float32"
        assert identity["target"] == ("sm_120" if cuda else "host-isa-x86-64-v3")
        identities[op] = {
            "origin": origin,
            "abi": entry["abi"],
            "capabilities": entry["capabilities"],
            "native": info["artifact_id"],
            "catalog": entry["identity"],
            "checksum": entry["checksum"],
        }
    return identities


def check(case, fixtures, wheel, *, cuda=False, package_only=False):
    if not cuda:
        block_launches()
    import numpy as np
    from ase import Atoms
    from symmetrix.policy import PolicyAdmissionError

    import symmetrix
    from symmetrix import Symmetrix, jit
    from symmetrix import symmetrix as native

    frontend = Path(symmetrix.__file__).resolve().parent
    package = Path(native.__file__).resolve().parent
    if cuda:
        # The real loader runs nvidia-smi during import. Block further execs
        # before calculator construction, and audit the entire process tree.
        block_launches(cuda=True)
        assert native._kokkos_default_execution_space() == "Cuda"
        assert package == frontend.parent / "symmetrix_backend_cuda13_sm120"
        assert (
            Path(os.environ["LD_AUDIT"]).resolve().as_posix()
            in Path("/proc/self/maps").read_text()
        )
    else:
        assert package == frontend
    assert frontend.is_relative_to(sys.prefix) and package.is_relative_to(sys.prefix)
    assert not os.getenv("SYMMETRIX_STAGE_PACKAGE_ROOTS")
    verify_install(wheel, package)
    root = package / "_stage_artifacts"
    roots = (root, frontend / "_stage_artifacts") if cuda else (root,)
    assert jit.stage_package_roots() == roots
    cache = Path(os.environ["SYMMETRIX_JIT_CACHE"])
    assert not list(cache.iterdir())
    model = fixtures / f"{case}.json"
    model_hash = digest(model.read_bytes())
    if case == "novel" or package_only:
        policy = json.loads((frontend / "policy/symmetrix-policy-v3.json").read_bytes())
        cells = [
            c
            for c in policy["cells"]
            if (c["model_type"], c["backend"], c["precision"])
            == ("MACE", "cuda" if cuda else "host", "float32")
        ]
        assert cells
        for cell in cells:
            cell["compile_policy"] = "package-only"
        path = cache.parent / "package-only.json"
        path.write_text(json.dumps(policy))
        os.environ["SYMMETRIX_SELECTION_POLICY"] = str(path)

    probes = []
    resolve = native._resolve_stage_set

    def observe(resolution, options):
        assert not options["requested_roots"]
        result = resolve(resolution, options)
        probes.append(result)
        return result

    native._resolve_stage_set = observe
    if not cuda:
        start = time.perf_counter()
    try:
        calc = Symmetrix(str(model), dtype="float32", execution_pipeline="staged")
    except PolicyAdmissionError as error:
        tier = "sm_120" if cuda else "portable/portable"
        assert case == "novel" and f"{tier} missing r1_forward, r1_reverse" in str(
            error
        ), error
        assert probes[-1]["row_package_hits"] == 7 and not any(
            p["compiled"] for p in probes
        )
        assert not list(cache.iterdir())
        return {"model": model_hash, "refusal": str(error), "package_hits": 7}

    timings = {}
    if not cuda:
        timings["construction_s"] = time.perf_counter() - start
    assert case != "novel"
    assert calc.policy_resolution.compile_policy == (
        "package-only" if package_only else "prepare-on-miss"
    )
    atoms = Atoms(
        "OHH",
        positions=[[0, 0, 0], [1.13, 0.2, 0.1], [-0.3, 0.93, 0.1]],
        cell=[8.5] * 3,
        pbc=True,
    )
    reference = json.loads((fixtures / f"{case}.upstream.json").read_bytes())
    props = ["energy", "forces", "stress"]
    if not cuda:
        start = time.perf_counter()
    calc.calculate(atoms, properties=props)
    if not cuda:
        # Host ASE returns materialized energy, forces and stress together.
        elapsed = time.perf_counter() - start
        timings.update(
            first_inference_s=elapsed, us_per_atom=elapsed * 1e6 / len(atoms)
        )
    errors = {}
    for name in props:
        value = np.asarray(calc.results[name])
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, reference[name], atol=1e-4, rtol=0)
        errors[name] = float(abs(value - reference[name]).max())
    summary = calc._mh0_staged_session.state_summary()
    assert summary["finished"] and not summary["fallback"]
    report = calc.evaluator.foundation_pipeline_report
    assert report["ready"] == "true" and not report["rejection_reason"]
    assert (
        int(report["stage_launch_count"]) == 9
        and not calc.evaluator.factorized_fallback_evaluation_count
    )
    hit = probes[-1]
    assert hit["row_package_hits"] == 9 and hit["status"] == "ready"
    assert hit["target"] == ("sm_120" if cuda else "host")
    assert hit["precision"] == "float32"
    assert not any(
        hit[k]
        for k in (
            "pending",
            "missing_keys",
            "failed",
            "row_requested_hits",
            "row_cache_hits",
        )
    )
    assert not any(p["compiled"] for p in probes)
    keys = {}
    for row in hit["outcomes"]:
        rec = row["record"]
        key = rec["stage_key"]
        assert row["source"] == "package" and row["source_free"]
        assert (
            rec["model_file_sha256"] == model_hash
            and Path(rec["path"]).parent == root / key
        )
        keys[row["stage"]] = key
    assert len(keys) == 9 and set(keys.values()) == {p.name for p in root.iterdir()}

    identities = verify_operators(calc, package, cuda=cuda)
    runtimes = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libgomp" in line
    }
    if not cuda:
        assert runtimes == {
            str(package.parent / "symmetrix_xl.libs/libgomp.so.1")
        }, runtimes
    assert not list(cache.iterdir())
    verify_install(wheel, package)
    return {
        **timings,
        "model": model_hash,
        "keys": keys,
        "stage_hits": hit["row_package_hits"],
        "compiled": sum(p["compiled"] for p in probes),
        "fallbacks": calc.evaluator.factorized_fallback_evaluation_count,
        "extension_sha256": digest(Path(native.__file__).read_bytes()),
        "properties": {name: np.asarray(calc.results[name]).tolist() for name in props},
        "compile_policy": calc.policy_resolution.compile_policy,
        "operators": identities,
        "max_absolute_error": errors,
        "launches": 9,
    }


def verify_cpu_trace(calls):
    # The initial Python exec is the only process launch. A native library
    # may create a worker thread with clone or clone3.
    lines = calls.splitlines()
    assert lines and "execve(" in lines[0] and calls.count("execve") == 1, calls
    for line in lines[1:]:
        assert not any(call in line for call in ("fork(", "socket(")), line
        if "clone(" in line or "clone3(" in line:
            assert "CLONE_THREAD" in line, line


def cuda_environment(tmp, guard):
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        raise RuntimeError("CUDA qualification requires nvidia-smi")
    (Path(tmp) / "nvidia-smi").symlink_to(nvidia_smi)
    return {
        "SYMMETRIX_BACKEND": "cuda13-sm120",
        "LD_AUDIT": str(guard.resolve(strict=True)),
        "CUDA_CACHE_DISABLE": "1",
    }


def verify_nvrtc_guard(guard):
    # A missing or ineffective audit library is otherwise silently ignored.
    libraries = []
    try:
        nvrtc = metadata.distribution("nvidia-cuda-nvrtc")
    except metadata.PackageNotFoundError:
        pass
    else:
        libraries.append(str(nvrtc.locate_file("nvidia/cu13/lib/libnvrtc.so.13")))
    try:
        ctypes.CDLL("libnvrtc.so.13")
    except OSError:
        if not libraries:
            raise
    else:
        libraries.append("libnvrtc.so.13")
    for library in libraries:
        probe = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import ctypes, sys; ctypes.CDLL(sys.argv[1]).nvrtcCompileProgram(None, 0, None)",
                library,
            ],
            env={"LD_AUDIT": str(guard.resolve(strict=True))},
            check=False,
            capture_output=True,
            timeout=10,
        )
        assert (
            probe.returncode == 86 and b"unexpected nvrtcCompileProgram" in probe.stderr
        ), probe
        print("Blocked nvrtcCompileProgram in", library)


def main():
    if not __debug__:
        raise RuntimeError("qualification requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=["A", "B", "novel"], help=argparse.SUPPRESS)
    parser.add_argument(
        "--cuda-guard",
        type=Path,
        help="Qualify the CUDA 13 sm120 add-on using the compiled nvrtc_compile_guard.c audit library.",
    )
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="Require package-only policy also for positive cases.",
    )
    args = parser.parse_args()
    cuda = args.cuda_guard is not None
    if args.case:
        result = check(
            args.case,
            args.fixtures,
            args.wheel,
            cuda=cuda,
            package_only=args.package_only,
        )
        if cuda:
            import gc

            from symmetrix import symmetrix as native

            # ASE calculator cycles can retain the evaluator after check returns.
            gc.collect()
            if native._kokkos_is_initialized():
                native._finalize_kokkos()
        args.output.write_text(json.dumps(result, indent=2))
        return

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    flags = ["--package-only"] if args.package_only else []
    if cuda:
        verify_nvrtc_guard(args.cuda_guard)
        flags.extend(["--cuda-guard", str(args.cuda_guard.resolve())])
    results = {}
    if not cuda:
        wheel_sha = digest(args.wheel.read_bytes())
        (out / "SHA256SUMS").write_text(f"{wheel_sha}  {args.wheel.name}\n")
    for case in ("A", "B", "novel"):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir(mode=0o700)
            trace = out / f"{case}.trace"
            dest = out / f"{case}.json"
            subprocess.run(
                [
                    "/usr/bin/strace",
                    "-f",
                    "-qq",
                    "-s",
                    "4096",
                    "-e",
                    "trace=execve,execveat,socket"
                    if cuda
                    else "trace=execve,execveat,socket,fork,vfork,clone,clone3",
                    "-o",
                    str(trace),
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    *flags,
                    "--case",
                    case,
                    "--wheel",
                    str(args.wheel.resolve()),
                    "--fixtures",
                    str(args.fixtures.resolve()),
                    "--output",
                    str(dest),
                ],
                cwd=tmp,
                check=True,
                timeout=55,
                env=dict(
                    PATH=tmp,
                    HOME=tmp,
                    TMPDIR=tmp,
                    **(
                        cuda_environment(tmp, args.cuda_guard)
                        if cuda
                        else {"SYMMETRIX_BACKEND": "cpu"}
                    ),
                    SYMMETRIX_JIT_CACHE=str(cache),
                    OMP_NUM_THREADS="1",
                    KOKKOS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                ),
            )
            calls = trace.read_text()
            if cuda:
                launches = [line for line in calls.splitlines() if "execve" in line]
                assert len(launches) >= 2 and any(
                    f'"{tmp}/nvidia-smi"' in line for line in launches
                )
                for line in launches[1:]:
                    assert f'"{tmp}/nvidia-smi"' in line or (
                        f'"{tmp}/rocminfo"' in line and "ENOENT" in line
                    ), line
            else:
                verify_cpu_trace(calls)
            assert not list(cache.iterdir())
            results[case] = json.loads(dest.read_bytes())
    assert len({r["model"] for r in results.values()}) == 3
    if not cuda:
        assert digest(args.wheel.read_bytes()) == wheel_sha
    for key in ("keys", "operators"):
        assert results["A"][key] == results["B"][key]
    print(
        "Qualified",
        "CUDA" if cuda else "CPU",
        "MH0 wheel",
        args.wheel.name,
        digest(args.wheel.read_bytes()),
    )


if __name__ == "__main__":
    main()
