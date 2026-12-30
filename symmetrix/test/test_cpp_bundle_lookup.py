"""The native source-keyed per-stage lookup: order, admission and loud misses.

These exercise the same native stage-set resolver the calculator and the
LAMMPS pair style call: source-keyed probes over explicitly requested roots,
installed package entries and the user cache, with compile-on-miss writing only
to the user cache. There is no bundle request, request key, or manifest on this
path.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import symmetrix
from symmetrix import jit
from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS
from test_cpp_stage_prepare import _read_events, _sentinel_cxx
from test_foundation_pipeline_stages import _compact_model
from test_mh0_stage_registry import _policy

# ---------------------------------------------------------------------------
# Source-keyed per-stage lookup and CPU portability candidates (M7-A Task 5)
# ---------------------------------------------------------------------------


def _candidate_policy(model, registry, candidate):
    base = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
    policy = dict(base)
    policy["host_policy"] = dict(candidate.identity)
    policy["cxx_flags"] = [*candidate.flags, "-fopenmp"]
    return policy


def _resolution_and_policy(candidate=None):
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    if candidate is None:
        candidate = jit.host_policy_candidates()[0]
    policy = _candidate_policy(model, registry, candidate)
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    return model, registry, policy, resolution


def _lookup_options(
    policy,
    cache_root,
    *,
    compile_on_miss,
    stage_jobs=4,
    package_roots=(),
    requested_roots=(),
    cxx=None,
):
    options = {
        "cache_root": str(cache_root),
        "precision": policy["precision"],
        "generation": policy["jit_generation_version"],
        "sequence_version": policy["sequence_version"],
        "abi": dict(policy["abi"]),
        "build_base": dict(policy["build_base"]),
        "source_content_sha256": policy["source_content_sha256"],
        "native_source_content_sha256": policy["native_source_content_sha256"],
        "generator_closure_sha256": policy["generator_closure_sha256"],
        "git_provenance": dict(policy["git_provenance"]),
        "extra_flags": ["-fopenmp"],
        "stage_jobs": stage_jobs,
        "compile_on_miss": compile_on_miss,
        "allow_uncompiled_fallback": False,
        "host_policy": {
            "flags": list(policy["host_policy"]["flags"]),
            "identity": dict(policy["host_policy"]),
        },
        "package_roots": [str(root) for root in package_roots],
        "requested_roots": [str(root) for root in requested_roots],
    }
    if cxx is not None:
        options["cxx"] = str(cxx)
    return options


def _install_entries(result, root, *, keep_source):
    """Copy each published entry to `<root>/<stage_key>` (package layout)."""

    root.mkdir(parents=True, exist_ok=True)
    for outcome in result["outcomes"]:
        entry = Path(outcome["record"]["entry_path"])
        target = root / outcome["source_sha256"]
        shutil.copytree(entry, target)
        if not keep_source:
            manifest = json.loads((target / "manifest.json").read_text())
            (target / manifest["source_name"]).unlink()
    return root


def test_host_policy_candidates_are_compiler_free_and_ordered(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("candidate enumeration must not probe a compiler")

    monkeypatch.setattr(jit, "probe_compiler_identity", forbidden)
    monkeypatch.setattr(jit, "resolve_host_jit_policy", forbidden)
    candidates = jit.host_policy_candidates()
    assert candidates, "the host must offer at least one CPU candidate"
    assert candidates[0].selected == "native"
    assert candidates[0].requested == "automatic"
    if len(candidates) > 1:
        assert candidates[-1].selected == "portable"
        assert candidates[-1].portability == "portable"
        assert all(c.selected == "native" for c in candidates[:-1])
    assert all(
        candidate.portability in ("portable", "nonportable") for candidate in candidates
    )


def test_explicit_policies_only_admit_requested_candidates():
    native = jit.host_policy_candidates(target="native")
    assert native[0].flags[-1] == "-march=native"
    assert all(
        c.selected == "native" and c.portability == "nonportable" for c in native
    )
    tuned = jit._hygon_native_flags()
    assert len(native) == (2 if tuned else 1)
    if tuned:
        assert native[1].flags[-2:] == tuned
        assert native[1].effective_target == jit._host_jit_effective_target(
            native[1].flags
        )

    portable = jit.host_policy_candidates(target="portable")
    assert [candidate.selected for candidate in portable] == ["portable"]
    assert portable[0].portability == "portable"
    assert "-march=x86-64-v3" in portable[0].flags

    flags = jit.host_policy_candidates(flags=["-march=x86-64-v3"])
    assert len(flags) == 1
    assert flags[0].selected == "explicit-flags"
    assert flags[0].portability == "portable"

    native_flags = jit.host_policy_candidates(flags=["-march=native"])
    assert len(native_flags) == 1
    assert native_flags[0].portability == "nonportable"


def test_portable_retarget_changes_only_the_semantic_policy_block():
    model, _registry, policy, resolution = _resolution_and_policy()
    portable = jit.host_policy_candidates(target="portable")[0]
    portable_policy = dict(policy)
    portable_policy["host_policy"] = dict(portable.identity)
    portable_policy["cxx_flags"] = [*portable.flags, "-fopenmp"]

    retargeted = symmetrix._retarget_mh0_stage_set(resolution, portable_policy)
    assert retargeted["render_count"] == resolution["render_count"] == 9
    assert retargeted["body_reuse_count"] == 9
    assert retargeted["parse_count"] == 1
    for native_row, portable_row in zip(resolution["stages"], retargeted["stages"]):
        assert native_row["stage"] == portable_row["stage"]
        assert native_row["stage_key"] != portable_row["stage_key"]
        assert r"\"portability\":\"portable\"" in portable_row["source"]
        assert r"\"cpu\"" not in portable_row["source"]
        assert r"\"portability\":\"nonportable\"" in native_row["source"]
        assert r"\"cpu\"" in native_row["source"]
        # Only the policy block and the excluded metadata block differ.
        assert native_row["render_body"] == portable_row["render_body"]


def test_stage_lookup_cold_compiles_then_serves_the_user_cache(tmp_path, monkeypatch):
    _model, _registry, policy, resolution = _resolution_and_policy()
    sentinel = _sentinel_cxx(tmp_path)
    log = tmp_path / "cold.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)
    cache = tmp_path / "cache"
    cold = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    assert cold["status"] == "ready", cold.get("diagnostics")
    assert cold["compiled"] == 9
    assert {outcome["source"] for outcome in cold["outcomes"]} == {"compiled"}
    assert len([e for e in _read_events(log) if e["event"] == "start"]) == 9

    warm_log = tmp_path / "warm.log"
    monkeypatch.setenv("SENTINEL_LOG", str(warm_log))
    monkeypatch.setenv(
        "SENTINEL_FAIL_KEYS",
        ",".join(row["stage_key"] for row in resolution["stages"]),
    )
    warm = symmetrix._resolve_stage_set(
        resolution, _lookup_options(policy, cache, compile_on_miss=False)
    )
    assert warm["status"] == "ready", warm.get("reason")
    assert warm["cache_hits"] == 9
    assert warm["compiled"] == 0
    assert {outcome["source"] for outcome in warm["outcomes"]} == {"user-cache"}
    assert _read_events(warm_log) == []
    assert [o["record"]["path"] for o in warm["outcomes"]] == [
        o["record"]["path"] for o in cold["outcomes"]
    ]


def test_installed_package_loads_without_source_or_compiler(tmp_path):
    # This setup actually compiles the package. The first lookup candidate
    # can be unsupported by the installed host compiler.
    candidate = jit.resolve_host_jit_policy(jit._compiler_argv(None))
    _model, _registry, policy, resolution = _resolution_and_policy(candidate)
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        resolution, _lookup_options(policy, cache, compile_on_miss=True)
    )
    assert built["status"] == "ready", built.get("diagnostics")
    package = _install_entries(built, tmp_path / "package", keep_source=False)

    # The package arm never probes the compiler: a nonexistent compiler is
    # handed to an empty-cache, compile-off lookup and must go unused.
    lookup = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(
            policy,
            tmp_path / "empty-cache",
            compile_on_miss=False,
            package_roots=[package],
            cxx=tmp_path / "missing-compiler-that-must-not-run",
        ),
    )
    assert lookup["status"] == "ready", lookup.get("diagnostics")
    assert lookup["package_hits"] == 9
    assert lookup["compiled"] == 0
    assert {outcome["source"] for outcome in lookup["outcomes"]} == {"package"}
    for outcome in lookup["outcomes"]:
        assert Path(outcome["record"]["path"]).is_file()
        assert Path(outcome["record"]["path"]).parent.parent == package


def test_requested_root_precedes_package_and_cache(tmp_path, monkeypatch):
    _model, _registry, policy, resolution = _resolution_and_policy()
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    requested = _install_entries(built, tmp_path / "requested", keep_source=True)
    package = _install_entries(built, tmp_path / "package", keep_source=False)

    lookup = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(
            policy,
            cache,
            compile_on_miss=False,
            requested_roots=[requested],
            package_roots=[package],
        ),
    )
    assert lookup["status"] == "ready"
    assert lookup["requested_hits"] == 9
    assert lookup["package_hits"] == 0
    assert lookup["cache_hits"] == 0
    assert {outcome["source"] for outcome in lookup["outcomes"]} == {"requested"}


def test_requested_root_requires_retained_source(tmp_path, monkeypatch):
    """Source-free admission is restricted to installed package roots."""

    _model, _registry, policy, resolution = _resolution_and_policy()
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    # The same source-free entries are valid as an installed package but not
    # as requested entries, which must recompute the stored source identity.
    requested = _install_entries(built, tmp_path / "requested", keep_source=False)
    lookup = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(
            policy,
            tmp_path / "empty-cache",
            compile_on_miss=False,
            requested_roots=[requested],
        ),
    )
    assert lookup["status"] == "failed"
    assert lookup["requested_hits"] == 0
    assert lookup["missing_keys"] == len(resolution["stages"])


def test_stale_request_key_location_is_rejected(tmp_path, monkeypatch):
    _model, _registry, policy, resolution = _resolution_and_policy()
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    stale = tmp_path / "stale-package"
    stale.mkdir()
    first = built["outcomes"][0]
    source = Path(first["record"]["entry_path"])
    # A correctly addressed entry is copied to a request-key-looking location.
    shutil.copytree(source, stale / ("f" * 64))
    lookup = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(
            policy,
            tmp_path / "empty-cache",
            compile_on_miss=False,
            package_roots=[stale],
        ),
    )
    assert lookup["status"] == "failed"
    assert lookup["package_hits"] == 0
    assert first["source_sha256"] not in {
        outcome["record"].get("cache_key") for outcome in lookup["outcomes"]
    }


def test_second_process_reuses_warm_cache_without_a_compiler(tmp_path, monkeypatch):
    _model, _registry, policy, resolution = _resolution_and_policy()
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    cache = tmp_path / "cache"
    first = symmetrix._resolve_stage_set(
        resolution,
        _lookup_options(policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    assert first["status"] == "ready"

    resolution_path = tmp_path / "resolution.json"
    options_path = tmp_path / "options.json"
    resolution_path.write_text(json.dumps(resolution))
    options = _lookup_options(policy, cache, compile_on_miss=False)
    options["cxx"] = str(sentinel)
    options_path.write_text(json.dumps(options))
    script = f"""
import json, symmetrix
resolution = json.load(open({str(resolution_path)!r}))
options = json.load(open({str(options_path)!r}))
result = symmetrix._resolve_stage_set(resolution, options)
print(json.dumps({{"status": result["status"],
                  "cache_hits": result["cache_hits"],
                  "compiled": result["compiled"],
                  "paths": [o["record"]["path"] for o in result["outcomes"]]}}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "SYMMETRIX_BACKEND": "cpu"},
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["status"] == "ready"
    assert payload["cache_hits"] == 9
    assert payload["compiled"] == 0
    assert payload["paths"] == [o["record"]["path"] for o in first["outcomes"]]


def test_automatic_lookup_tries_native_then_portable(tmp_path, monkeypatch):
    from symmetrix import foundation_pipeline_artifact as artifact
    from symmetrix.foundation_pipeline_artifact import resolve_foundation_stage_set

    monkeypatch.setattr(artifact, "validate_foundation_pipeline_model", lambda m: None)
    monkeypatch.setattr(
        artifact, "validate_foundation_pipeline", lambda payload, model=None: payload
    )
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    native_candidate, *_, portable_candidate = jit.host_policy_candidates()
    native_policy = _candidate_policy(model, registry, native_candidate)
    portable_policy = _candidate_policy(model, registry, portable_candidate)
    native_resolution = symmetrix._resolve_mh0_stage_set(model, native_policy)
    portable_resolution = symmetrix._retarget_mh0_stage_set(
        native_resolution, portable_policy
    )
    assert {row["stage_key"] for row in native_resolution["stages"]} != {
        row["stage_key"] for row in portable_resolution["stages"]
    }

    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        portable_resolution,
        _lookup_options(portable_policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    assert built["status"] == "ready"
    assert {outcome["source"] for outcome in built["outcomes"]} == {"compiled"}

    monkeypatch.setenv(
        "SENTINEL_FAIL_KEYS",
        ",".join(row["stage_key"] for row in native_resolution["stages"]),
    )
    selection = resolve_foundation_stage_set(
        None,
        model,
        variants=HOST_STAGE_VARIANTS,
        cache_root=cache,
        registry=registry,
        target="host",
        # The standalone resolve carries no evaluator, so the precision the
        # prepare engine knows must be named: the compact model's FP32 rows.
        precision="float32",
        compile_policy="none",
    )
    assert selection["status"] == "ready", selection.get("reason")
    assert selection["policy"]["host_policy"]["selected"] == "portable"
    assert selection["source"] == "user-cache"
    assert selection["resolution"]["render_count"] == 9
    assert selection["resolution"]["body_reuse_count"] == 9


def test_explicit_native_never_falls_back_to_portable(tmp_path, monkeypatch):
    from symmetrix import foundation_pipeline_artifact as artifact
    from symmetrix.foundation_pipeline_artifact import resolve_foundation_stage_set

    monkeypatch.setattr(artifact, "validate_foundation_pipeline_model", lambda m: None)
    monkeypatch.setattr(
        artifact, "validate_foundation_pipeline", lambda payload, model=None: payload
    )
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    native_candidate, *_, portable_candidate = jit.host_policy_candidates()
    native_policy = _candidate_policy(model, registry, native_candidate)
    portable_policy = _candidate_policy(model, registry, portable_candidate)
    native_resolution = symmetrix._resolve_mh0_stage_set(model, native_policy)
    portable_resolution = symmetrix._retarget_mh0_stage_set(
        native_resolution, portable_policy
    )
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    cache = tmp_path / "cache"
    built = symmetrix._resolve_stage_set(
        portable_resolution,
        _lookup_options(portable_policy, cache, compile_on_miss=True, cxx=sentinel),
    )
    assert built["status"] == "ready"

    monkeypatch.setenv("SYMMETRIX_JIT_HOST_TARGET", "native")
    selection = resolve_foundation_stage_set(
        None,
        model,
        variants=HOST_STAGE_VARIANTS,
        cache_root=cache,
        registry=registry,
        target="host",
        # The standalone resolve carries no evaluator, so the precision the
        # prepare engine knows must be named: the compact model's FP32 rows.
        precision="float32",
        compile_policy="none",
    )
    assert selection["status"] == "failed"
    assert selection["policy"]["host_policy"]["selected"] == "native"
    assert selection["lookup"] is None
    assert "compile policy" in selection["reason"]


def test_mh1_retarget_uses_the_policy_sequence_version():
    from test_mh1 import _make_generalized_mh1, mace_import_error
    from test_mh1_pipeline_stages import _mh1_policy

    if mace_import_error is not None:
        pytest.skip("mace-torch is required")

    _, model = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    policy = _mh1_policy(model, target="host")
    resolution = symmetrix._resolve_mh1_stage_set(model, policy)
    retarget_policy = dict(policy)
    retarget_policy["sequence_version"] = "symmetrix.mh1-sequence/999"

    retargeted = symmetrix._retarget_mh1_stage_set(resolution, retarget_policy)

    assert retargeted["sequence_version"] == "symmetrix.mh1-sequence/999"
    assert retargeted["render_count"] == resolution["render_count"] == 17
    assert retargeted["body_reuse_count"] == 17
    for row in retargeted["stages"]:
        assert r"\"sequence\":\"symmetrix.mh1-sequence/999\"" in row["source"]
