"""Cold installed CPU MH0 qualification on Linux, without torch or build tools."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def block_launches():
    # Apply before importing even NumPy. Native worker threads inherit the filter.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    assert ctx.value
    for name in (b"execve", b"execveat", b"socket"):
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
                    "symmetrix/_stage_artifacts/",
                    "symmetrix/_operator_artifacts/",
                    "symmetrix/_native_cpu",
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
        for name in members:
            assert archive.read(name) == (package.parent / name).read_bytes(), name


def check(case, fixtures, wheel):
    block_launches()
    import numpy as np
    from ase import Atoms
    import symmetrix
    from symmetrix import Symmetrix, jit
    from symmetrix import symmetrix as native
    from symmetrix.policy import PolicyAdmissionError

    package = Path(symmetrix.__file__).resolve().parent
    assert (
        package.is_relative_to(sys.prefix)
        and Path(native.__file__).resolve().parent == package
    )
    verify_install(wheel, package)
    root = package / "_stage_artifacts"
    assert jit.stage_package_roots() == (root,)
    cache = Path(os.environ["SYMMETRIX_JIT_CACHE"])
    assert not list(cache.iterdir())
    model = fixtures / f"{case}.json"
    model_hash = digest(model.read_bytes())
    if case == "novel":
        policy = json.loads((package / "policy/symmetrix-policy-v3.json").read_bytes())
        (cell,) = [
            c
            for c in policy["cells"]
            if (c["model_type"], c["backend"], c["precision"])
            == ("MACE", "host", "float32")
        ]
        cell["compile_policy"] = "package-only"
        path = cache.parent / "package-only.json"
        path.write_text(json.dumps(policy))
        os.environ["SYMMETRIX_SELECTION_POLICY"] = str(path)

    probes = []
    resolve = native._resolve_stage_set

    def observe(resolution, options):
        result = resolve(resolution, options)
        probes.append(result)
        return result

    native._resolve_stage_set = observe
    try:
        calc = Symmetrix(str(model), dtype="float32", execution_pipeline="staged")
    except PolicyAdmissionError as error:
        assert (
            case == "novel"
            and "portable/portable missing r1_forward, r1_reverse" in str(error)
        ), error
        assert probes[-1]["row_package_hits"] == 7 and not any(
            p["compiled"] for p in probes
        )
        assert not list(cache.iterdir())
        return {"model": model_hash, "refusal": str(error), "package_hits": 7}

    assert case != "novel"
    atoms = Atoms(
        "OHH",
        positions=[[0, 0, 0], [1.13, 0.2, 0.1], [-0.3, 0.93, 0.1]],
        cell=[8.5] * 3,
        pbc=True,
    )
    reference = json.loads((fixtures / f"{case}.upstream.json").read_bytes())
    props = ["energy", "forces", "stress"]
    calc.calculate(atoms, properties=props)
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

    operators = package / "_operator_artifacts"
    catalog = json.loads((operators / "catalog.json").read_bytes())["artifacts"]
    modules = dict(calc.jit_operator_modules)
    assert set(modules) == {"R0", "M0", "M1"}
    modules["R1"] = dict(
        status=calc.jit_status,
        origin=calc.jit_origin,
        artifact_path=calc.jit_artifact_path,
        artifact_id=calc.jit_artifact_id,
    )
    identities = {}
    for op, info in modules.items():
        assert info["status"] == "loaded" and info["origin"] == "prebuilt"
        path = Path(info["artifact_path"])
        (entry,) = [
            e
            for e in catalog
            if e["operator"] == op and operators / e["installed_relative_path"] == path
        ]
        assert entry["checksum"] == "sha256:" + digest(path.read_bytes())
        identities[op] = dict(
            native=info["artifact_id"],
            catalog=entry["identity"],
            checksum=entry["checksum"],
        )
    runtimes = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libgomp" in line
    }
    assert runtimes == {
        str(package.parent / "symmetrix_xl.libs/libgomp.so.1")
    }, runtimes
    assert not list(cache.iterdir())
    verify_install(wheel, package)
    return dict(
        model=model_hash,
        keys=keys,
        operators=identities,
        max_absolute_error=errors,
        launches=9,
    )


def main():
    if not __debug__:
        raise RuntimeError("qualification requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=["A", "B", "novel"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        result = check(args.case, args.fixtures, args.wheel)
        args.output.write_text(json.dumps(result, indent=2))
        return

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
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
                    "-e",
                    "trace=execve,execveat,socket",
                    "-o",
                    str(trace),
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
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
                    SYMMETRIX_BACKEND="cpu",
                    SYMMETRIX_JIT_CACHE=str(cache),
                    OMP_NUM_THREADS="1",
                    KOKKOS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                ),
            )
            calls = trace.read_text()
            assert calls.count("execve") == 1 and "socket(" not in calls, calls
            assert not list(cache.iterdir())
            results[case] = json.loads(dest.read_bytes())
    assert len({r["model"] for r in results.values()}) == 3
    for key in ("keys", "operators"):
        assert results["A"][key] == results["B"][key]
    print("Qualified CPU MH0 wheel", args.wheel.name, digest(args.wheel.read_bytes()))


if __name__ == "__main__":
    main()
