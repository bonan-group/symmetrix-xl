"""Standalone native stage-package CLI and selection-policy CLI.

The stage prebuild is no longer a CMake configure/build action. The standalone
executable accepts one model path, a pipeline, a target/policy, an output
package root, a private cache root, and a bounded worker count. It runs the
runtime native resolver and source-keyed scheduler, then publishes only
``<output-root>/<stage_key>/{manifest.json,artifact}`` entries.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from symmetrix.cli import main as cli

TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))

PREPARE_EXECUTABLE_ENV = "SYMMETRIX_PREPARE_EXECUTABLE"
MH0_STAGES = (
    "r0_forward",
    "m0_forward",
    "r1_forward",
    "m1_forward",
    "readout",
    "m1_reverse",
    "r1_reverse",
    "m0_reverse",
    "r0_reverse",
)


@pytest.fixture(scope="module")
def prepare_executable() -> Path:
    configured = os.environ.get(PREPARE_EXECUTABLE_ENV)
    if not configured:
        pytest.skip(
            f"set {PREPARE_EXECUTABLE_ENV} to the built standalone stage prebuild"
        )
    executable = Path(configured)
    assert executable.is_file(), f"the standalone tool is missing at {executable}"
    assert os.access(executable, os.X_OK), f"{executable} is not executable"
    return executable


@pytest.fixture(scope="module")
def mh0_model(tmp_path_factory) -> Path:
    from test_foundation_pipeline_stages import _compact_model

    directory = tmp_path_factory.mktemp("standalone-mh0-model")
    path = directory / "model.json"
    path.write_text(json.dumps(_compact_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def mh1_model(tmp_path_factory) -> Path:
    from test_mh1 import _make_generalized_mh1

    _, model_data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    directory = tmp_path_factory.mktemp("standalone-mh1-model")
    path = directory / "model.json"
    path.write_text(json.dumps(model_data, separators=(",", ":")))
    return path


def _private_root(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    return directory


def _sentinel_compiler(directory: Path) -> Path:
    log = directory / "compiler-launches.log"
    compiler = directory / "sentinel-cxx"
    compiler.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {json.dumps(str(log))}\nexit 1\n",
        encoding="utf-8",
    )
    compiler.chmod(0o700)
    return compiler


def _environment(directory: Path, *, compiler: Path | None = None) -> dict[str, str]:
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(directory / "home"),
        "TMPDIR": str(directory / "tmp"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    (directory / "home").mkdir(parents=True, exist_ok=True)
    (directory / "tmp").mkdir(parents=True, exist_ok=True)
    if compiler is not None:
        environment["CXX"] = str(compiler)
    return environment


def _run(
    executable: Path,
    model: Path,
    *,
    output_root: Path,
    cache_root: Path | None,
    directory: Path,
    pipeline: str = "mh0",
    precision: str = "float32",
    stage_jobs: int = 4,
    extra: tuple[str, ...] = (),
    compiler: Path | None = None,
) -> subprocess.CompletedProcess:
    command = [
        str(executable),
        str(model),
        "--pipeline",
        pipeline,
        "--target",
        "host",
        "--host-target",
        "portable",
        "--precision",
        precision,
        "--output-root",
        str(output_root),
    ]
    if cache_root is not None:
        command.extend(["--cache-root", str(cache_root)])
    command.extend(
        [
            "--stage-jobs",
            str(stage_jobs),
            *extra,
        ]
    )
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=_environment(directory, compiler=compiler),
        timeout=3600,
        check=False,
    )


def _result(completed: subprocess.CompletedProcess) -> dict:
    assert completed.stdout, completed.stderr
    return json.loads(completed.stdout)


def _assert_package_layout(root: Path, result: dict, expected_stages) -> None:
    stages = result["stages"]
    assert [stage["stage"] for stage in stages] == list(expected_stages)
    assert result["artifact_count"] == len(stages)
    for stage in stages:
        entry = root / stage["stage_key"]
        assert entry.is_dir()
        names = {path.name for path in entry.iterdir()}
        assert "manifest.json" in names
        assert len(names) == 2, names  # manifest + artifact only, no source payload
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["format"] == "symmetrix-stage-source-manifest/1"
        assert manifest["source_identity"]["stage_key"] == stage["stage_key"]
        artifact = entry / manifest["artifact"]["name"]
        assert artifact.is_file()
        assert (
            hashlib.sha256(artifact.read_bytes()).hexdigest()
            == (manifest["artifact"]["sha256"])
        )
        assert manifest["artifact"]["sha256"] == stage["artifact"]
        assert stat.S_IMODE(entry.stat().st_mode) != 0


def test_standalone_cli_accepts_exactly_one_model_path(prepare_executable):
    completed = subprocess.run(
        [str(prepare_executable)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 64
    result = _result(completed)
    assert result["status"] == "usage"
    assert "exactly one model path" in result["reason"]


def test_standalone_mh0_package_dedup_and_warm_reuse(
    prepare_executable, mh0_model, tmp_path
):
    base = _private_root(tmp_path)
    output = _private_root(base / "package")
    cache = _private_root(base / "cache")
    compiler = _sentinel_compiler(base)

    cold = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=cache,
        directory=base,
    )
    assert cold.returncode == 0, cold.stderr
    first = _result(cold)
    assert first["status"] == "ready"
    assert first["pipeline"] == "mh0"
    assert first["compiled"] == len(MH0_STAGES)
    assert first["cache_hits"] == 0
    _assert_package_layout(output, first, MH0_STAGES)

    # The second arm forbids compilers: identical source keys must hit the
    # local cache and the existing package entries must be reused.
    warm = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=cache,
        directory=base,
        compiler=compiler,
    )
    assert warm.returncode == 0, warm.stderr
    second = _result(warm)
    assert second["status"] == "ready"
    assert second["compiled"] == 0
    assert second["cache_hits"] == len(MH0_STAGES)
    assert [stage["stage_key"] for stage in second["stages"]] == [
        stage["stage_key"] for stage in first["stages"]
    ]
    assert {stage["publication"] for stage in second["stages"]} == {"reused"}
    assert not (base / "compiler-launches.log").exists()
    _assert_package_layout(output, second, MH0_STAGES)

    # A genuinely different precision changes the semantic source, so FP64
    # compiles separately and never reuses the FP32 keys.
    fp64 = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=cache,
        directory=base,
        precision="float64",
    )
    assert fp64.returncode == 0, fp64.stderr
    third = _result(fp64)
    assert third["status"] == "ready"
    assert third["compiled"] == len(MH0_STAGES)
    assert {stage["stage_key"] for stage in third["stages"]}.isdisjoint(
        stage["stage_key"] for stage in first["stages"]
    )


def test_standalone_default_cache_is_a_private_sibling(
    prepare_executable, mh0_model, tmp_path
):
    base = _private_root(tmp_path)
    output = base / "package"
    completed = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=None,
        directory=base,
    )
    assert completed.returncode == 0, completed.stderr
    result = _result(completed)
    cache = base / "package.stage-cache"
    assert result["cache_root"] == str(cache)
    assert cache.is_dir()
    assert not (output / ".stage-cache").exists()
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    # The package root contains only hash-addressed stage entries.
    assert all(
        path.is_dir()
        and len(path.name) == 64
        and all(character in "0123456789abcdef" for character in path.name)
        for path in output.iterdir()
    )


def test_standalone_hardens_an_explicit_cache_root(
    prepare_executable, mh0_model, tmp_path
):
    base = _private_root(tmp_path)
    output = base / "package"
    cache = base / "explicit-cache"
    cache.mkdir()
    cache.chmod(0o755)
    completed = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=cache,
        directory=base,
    )
    assert completed.returncode == 0, completed.stderr
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700


def test_standalone_rejects_a_cache_root_inside_the_package(
    prepare_executable, mh0_model, tmp_path
):
    base = _private_root(tmp_path)
    output = base / "package"
    cache = output / "cache"
    completed = _run(
        prepare_executable,
        mh0_model,
        output_root=output,
        cache_root=cache,
        directory=base,
    )
    assert completed.returncode == 2
    result = _result(completed)
    assert result["status"] == "rejected"
    assert (
        "cache root must not be the package output root or inside it"
        in (result["reason"])
    )
    assert not output.exists()


def test_standalone_mh1_fixture_package_and_warm_reuse(
    prepare_executable, mh1_model, tmp_path
):
    from symmetrix.mh1_pipeline_stages import stage_order

    base = _private_root(tmp_path)
    output = _private_root(base / "package")
    cache = _private_root(base / "cache")
    compiler = _sentinel_compiler(base)

    cold = _run(
        prepare_executable,
        mh1_model,
        output_root=output,
        cache_root=cache,
        directory=base,
        pipeline="mh1",
        stage_jobs=2,
    )
    assert cold.returncode == 0, cold.stderr
    first = _result(cold)
    assert first["status"] == "ready"
    assert first["pipeline"] == "mh1"
    assert first["artifact_count"] == len(stage_order()) == 17
    _assert_package_layout(output, first, stage_order())

    warm = _run(
        prepare_executable,
        mh1_model,
        output_root=output,
        cache_root=cache,
        directory=base,
        pipeline="mh1",
        stage_jobs=2,
        compiler=compiler,
    )
    assert warm.returncode == 0, warm.stderr
    second = _result(warm)
    assert second["compiled"] == 0
    assert second["cache_hits"] == len(stage_order())
    assert [stage["stage_key"] for stage in second["stages"]] == [
        stage["stage_key"] for stage in first["stages"]
    ]
    assert not (base / "compiler-launches.log").exists()


def test_standalone_rejects_a_model_digest_mismatch(
    prepare_executable, mh0_model, tmp_path
):
    base = _private_root(tmp_path)
    completed = _run(
        prepare_executable,
        mh0_model,
        output_root=base / "package",
        cache_root=base / "cache",
        directory=base,
        extra=("--expect-model-file-sha256", "0" * 64),
    )
    assert completed.returncode == 2
    result = _result(completed)
    assert result["status"] == "rejected"
    assert "model file raw SHA-256" in result["reason"]
    assert not (base / "package").exists() or not any((base / "package").iterdir())


def test_standalone_mh1_host_float64_package(
    prepare_executable, mh1_model, tmp_path, monkeypatch
):
    from test_mh1_pipeline_device_walk import _edge_geometry, _two_species_graph

    from symmetrix import symmetrix as native
    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )
    from symmetrix.mh1_pipeline_artifact import (
        _mh1_lookup_options,
        _mh1_stage_set_policy,
    )
    from symmetrix.mh1_pipeline_topology import (
        load_mh1_pipeline_bundle,
        mh1_model_extents,
        mh1_packet_extents,
        mh1_pipeline_artifact_stages,
        mh1_pipeline_bundle_json,
    )

    if native._kokkos_default_execution_space() not in {"OpenMP", "Serial"}:
        pytest.skip("standalone host package execution requires a CPU backend")
    if not native._kokkos_is_initialized():
        native._init_kokkos()

    base = _private_root(tmp_path)
    output = base / "package"
    completed = _run(
        prepare_executable,
        mh1_model,
        output_root=output,
        cache_root=base / "cache",
        directory=base,
        pipeline="mh1",
        precision="float64",
        stage_jobs=2,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = _result(completed)
    assert result["status"] == "ready"
    assert result["precision"] == "float64"
    stages = mh1_pipeline_artifact_stages()
    assert result["compiled"] == len(stages)
    _assert_package_layout(output, result, stages)

    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "portable")
    monkeypatch.delenv("SYMMETRIX_JIT_HOST_FLAGS", raising=False)
    monkeypatch.setenv("CXX", str(_sentinel_compiler(base)))
    walk = native.MACENonlinearKokkos(str(mh1_model))
    model_data = json.loads(mh1_model.read_text())
    # Resolve with the standalone producer's identity and host policy.
    manifest = json.loads(Path(result["stages"][0]["manifest"]).read_text())
    host_policy = manifest["provenance"]["host_jit_policy"]
    policy = _mh1_stage_set_policy(
        model_data,
        variants={},
        source_root=None,
        target="host",
        evaluator=walk,
        precision="float64",
    )
    policy.update(
        result["provenance"],
        host_policy=host_policy,
        cxx_flags=[*host_policy["flags"], "-fopenmp"],
        git_provenance=manifest["provenance"]["git"],
    )
    resolution = native._resolve_mh1_stage_set(model_data, policy)
    options = _mh1_lookup_options(
        policy,
        cache_root=_private_root(base / "consumer-cache"),
        compile_on_miss=False,
        stage_jobs=0,
        package_roots=(output,),
        requested_roots=(),
    )
    lookup = native._resolve_stage_set(resolution, options)
    assert lookup["status"] == "ready", lookup["reason"]
    assert lookup["row_package_hits"] == len(stages)
    assert all(stage["source_free"] for stage in lookup["outcomes"])
    records = [
        dict(stage["record"], artifact_sha256=stage["record"]["so_sha256"])
        for stage in lookup["outcomes"]
    ]
    packet_extents = mh1_packet_extents(make_execution_mh1_v4_contract(model_data))
    model_extents = mh1_model_extents(model_data)
    bundle = mh1_pipeline_bundle_json(packet_extents, records)
    load_mh1_pipeline_bundle(walk, bundle, packet_extents, model_extents)
    assert walk.mh1_pipeline_bundle_ready
    walk.set_mh1_pipeline_walk("native")
    oracle = native.MACENonlinearKokkos(str(mh1_model))
    oracle.set_mh1_pipeline_walk("whole-module")

    graph = _two_species_graph((8, 16))
    num_nodes, node_types, num_neigh, sources, neigh_types, xyz, radius = graph
    receivers, edge_sources = _edge_geometry(num_nodes, num_neigh, sources)
    token = walk._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    walk._compute_prepared_factorized(token, xyz.reshape(-1), radius)
    oracle.compute_node_energies_forces(*graph)
    assert walk.mh1_last_evaluation_ran_walk
    assert walk.factorized_fallback_evaluation_count == 0
    assert not oracle.mh1_last_evaluation_ran_walk
    np.testing.assert_allclose(
        walk.node_energies, oracle.node_energies, rtol=0, atol=1e-5, equal_nan=False
    )
    np.testing.assert_allclose(
        walk._reduce_atom_forces(num_nodes, receivers, edge_sources),
        oracle._reduce_atom_forces(num_nodes, receivers, edge_sources),
        rtol=0,
        atol=1e-4,
        equal_nan=False,
    )
    np.testing.assert_allclose(
        walk._reduce_stress(1.0, xyz),
        oracle._reduce_stress(1.0, xyz),
        rtol=0,
        atol=1e-5,
        equal_nan=False,
    )

    fp32 = native.MACENonlinearKokkosFloat(str(mh1_model))
    with pytest.raises(RuntimeError, match="scalar_kind: 2 != 1"):
        load_mh1_pipeline_bundle(fp32, bundle, packet_extents, model_extents)
    assert not fp32.mh1_pipeline_bundle_ready
    assert not (base / "compiler-launches.log").exists()


def test_selection_policy_show_renders_the_persisted_document(capsys):
    status = cli.main(["selection-policy", "show", "--json"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    report = json.loads(captured.out)
    assert report["schema"] == "symmetrix.selection-policy"
    assert report["version"] == 3
    assert len(report["bands"]) == 4
    assert len(report["cells"]) == 19
    assert report["execution_profiles"] == ["capacity", "speed"]
    first = report["cells"][0]
    assert set(first) >= {
        "cell_id",
        "pipeline",
        "walk",
        "compile_policy",
        "artifact_recipes",
        "promotion",
        "admission",
    }


def test_selection_policy_show_resolves_one_cell(capsys):
    status = cli.main(
        [
            "selection-policy",
            "show",
            "--json",
            "--model-type",
            "MACE_Nonlinear",
            "--backend",
            "host",
            "--precision",
            "float32",
            "--execution-profile",
            "speed",
        ]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    report = json.loads(captured.out)
    assert report["cell_id"] == ("MACE_Nonlinear/host/float32/energy_forces_stress/any")
    assert report["pipeline"] == "whole-module"
    assert report["walk"] == "whole-module"
    assert report["artifact_recipe"] == "mh1-whole-module"
    assert report["execution_profile"] == "speed"
    assert report["stage_variants"] == {}
    assert report["promotion"]["id"] == "mh1-host-whole-module"
    assert report["admission"]["state"] == "supported"
