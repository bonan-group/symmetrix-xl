"""Cross-language parity tests for the native prepare path.

The host-policy resolver, the compiler identity probes, and the artifact
prepare engine are C++. These tests pin them against ``symmetrix.jit``: one
resolved policy identity, one effective target, one cache key, and one
publication/refusal contract for the same request.
"""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import symmetrix
from symmetrix import jit

SOURCE = "// native prepare parity probe\nint symmetrix_probe() { return 7; }\n"
ABI = {"tag": "native-prepare-test", "abi_version": 4}
BUILD = {"schema": "symmetrix.jit.native-prepare-test", "version": 1}
pytestmark = pytest.mark.skipif(
    shutil.which("c++") is None,
    reason="the native prepare path needs a host C++ compiler",
)


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "native-prepare-cache"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(root))
    return root


def _compiler_command():
    return list(jit._compiler_argv(None))


@pytest.mark.parametrize("target", ["automatic", "native"])
def test_host_policy_identity_is_schema_2_with_effective_target(target):
    identity = symmetrix._host_prepare_identity(
        BUILD,
        cxx_flags=None,
        host_target=target,
    )
    policy = identity["build"]["host_jit_policy"]
    assert policy["schema"] == "symmetrix.jit.host-policy/2"
    assert policy["requested"] == target
    assert policy["selected"] in ("native", "portable")
    # The target canonicalization names the effective ISA, not the request.
    assert policy["effective_target"].startswith(("host-native-sha256-", "host-isa-"))
    assert policy["effective_target"] == jit._host_jit_effective_target(
        tuple(policy["flags"])
    )
    # The same decision through the Python resolver produces one identity.
    python_policy = jit.resolve_host_jit_policy(_compiler_command(), target=target)
    assert dict(python_policy.identity) == policy
    assert tuple(identity["flags"]) == python_policy.flags
    assert tuple(identity["diagnostics"]) == python_policy.diagnostics
    assert identity["compiler"]["command"] == list(jit.probe_compiler_identity()[0])
    assert identity["source_name"] == "plugin.cpp"
    assert identity["compiler_label"] == "CXX"


def test_explicit_flags_identity_matches_python():
    flags = ["-O3", "-march=x86-64-v3"]
    identity = symmetrix._host_prepare_identity(
        BUILD,
        cxx_flags=flags,
    )
    assert identity["build"] == BUILD
    assert tuple(identity["flags"]) == tuple(flags)
    assert tuple(identity["options"]) == (
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-shared",
        *flags,
    )

    python_policy = jit.resolve_host_jit_policy(_compiler_command(), flags=flags)
    native_policy = symmetrix._host_prepare_identity(
        BUILD, cxx_flags=None, host_flags=jit.shlex.join(flags)
    )["build"]["host_jit_policy"]
    assert dict(python_policy.identity) == native_policy


def test_resolved_host_policy_passes_through_unchanged():
    python_policy = jit.resolve_host_jit_policy(_compiler_command(), target="portable")
    identity = symmetrix._host_prepare_identity(
        BUILD,
        host_policy={
            "flags": list(python_policy.flags),
            "identity": dict(python_policy.identity),
            "diagnostics": list(python_policy.diagnostics),
        },
    )
    assert identity["build"]["host_jit_policy"] == python_policy.identity
    assert tuple(identity["flags"]) == python_policy.flags
    assert tuple(identity["diagnostics"]) == python_policy.diagnostics

    # jit.prepare_jit_artifact forbids mixing a resolved policy with the
    # inputs the resolver would consume; the native identity must too.
    with pytest.raises(ValueError, match="host_policy requires"):
        symmetrix._host_prepare_identity(
            BUILD,
            cxx_flags=["-O2"],
            host_policy={
                "flags": list(python_policy.flags),
                "identity": dict(python_policy.identity),
            },
        )


def test_effective_target_canonicalization_matches_python():
    cases = [
        ("-march=x86-64-v3",),
        ("-march=x86-64-v4",),
        ("-march=native",),
        ("-march=x86-64", "-mavx2", "-mfma"),
        ("-march=x86-64-v4", "-mno-avx512f"),
        ("-mtune=generic",),
        ("-march=native", "-mtune=generic", "-mavx512f"),
        ("-O3", "-mavx512bw"),
    ]
    for flags in cases:
        assert symmetrix._host_jit_effective_target(list(flags)) == (
            jit._host_jit_effective_target(flags)
        ), flags


def test_effective_target_rejects_unverifiable_spellings_like_python():
    for flags in (
        ("-march=not-a-cpu",),
        ("-mavx512vnni",),
        ("--target=x86_64-linux-gnu",),
        ("-march=x86-64-v3", "-march=not-a-cpu"),
        ("-march=skylake",),
        ("-march=x86-64-v4", "-mavx512vnni"),
    ):
        with pytest.raises(jit.JitError):
            jit._host_jit_effective_target(flags)
        with pytest.raises(RuntimeError, match="host JIT"):
            symmetrix._host_jit_effective_target(list(flags))


def test_gfx_stage_metadata_uses_device_linkage_and_closed_vocabulary():
    targets = (
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx928",
        "gfx936",
        "gfx940",
        "gfx942",
        "gfx950",
        "gfx1030",
        "gfx1100",
        "gfx1103",
        "gfx1151",
        "gfx1201",
    )
    for target in targets:
        full = symmetrix._stage_append_metadata(
            SOURCE, {"package_version": "1"}, target
        )
        assert 'extern "C" __device__ __constant__' in full
        assert symmetrix._stage_source_semantic_source(full) == SOURCE

    with pytest.raises(ValueError, match="gfx_bad"):
        symmetrix._stage_append_metadata(SOURCE, {}, "gfx_bad")


def test_nvrtc_132_sm120_split_compile_identity_matches_python():
    """NVRTC 13.2 + sm_120 must key on --split-compile=1, like jit.py."""

    information = {
        "available": True,
        "library": "libnvrtc.so.13.2",
        "reason": "",
        "major": 13,
        "minor": 2,
        "supported_architectures": [90, 100, 120],
    }
    native = symmetrix._nvrtc_prepare_identity(
        BUILD,
        {"major": 12, "minor": 0},
        None,
        ["--split-compile=2"],
        information,
    )

    request = jit.CompilerRequest(
        kind="nvrtc",
        build=BUILD,
        target={
            "compute_capability": {"major": 12, "minor": 0},
            "runtime_target": None,
        },
        source_kind="cuda",
        artifact_kind="cubin",
        additional_options=("--split-compile=2",),
        information=information,
    )
    diagnostics: list[str] = []
    configuration = jit._configure_nvrtc_adapter(request, diagnostics)

    assert diagnostics == [
        "NVRTC compilation is in-process; compile_timeout is not an interrupt deadline",
        "NVRTC 13.2 sm_120 requires --split-compile=1 to avoid invalid "
        "shared-symbol PTX identifiers",
    ]
    assert native["diagnostics"] == diagnostics[1:]
    assert native["options"] == list(configuration.options)
    assert "--split-compile=1" in native["options"]
    assert "--split-compile=2" not in native["options"]
    assert native["compiler"] == dict(configuration.compiler)
    assert native["build"] == dict(configuration.build)
    assert native["target"] == dict(configuration.target)
    assert native["architecture"] == "sm_120"
    assert native["artifact_suffix"] == configuration.artifact_suffix == ".cubin"
    # The rewritten options are the cache-key flags on both sides.
    assert native["options"] == list(configuration.key_flags)


def test_nvrtc_split_compile_rewrite_is_scoped_to_132_sm120():
    """Other versions/architectures keep the caller's split compilation."""

    def identity(major, minor, architecture, options):
        return symmetrix._nvrtc_prepare_identity(
            BUILD,
            architecture,
            None,
            options,
            {
                "available": True,
                "library": "libnvrtc.so",
                "major": major,
                "minor": minor,
                "supported_architectures": [90, 100, 120],
            },
        )

    unchanged = identity(13, 1, {"major": 12, "minor": 0}, ["--split-compile=2"])
    assert "--split-compile=2" in unchanged["options"]
    assert unchanged["diagnostics"] == []

    rewritten = identity(13, 2, {"major": 12, "minor": 0}, ["--split-compile=2"])
    assert "--split-compile=1" in rewritten["options"]
    assert rewritten["diagnostics"] == [
        "NVRTC 13.2 sm_120 requires --split-compile=1 to avoid invalid "
        "shared-symbol PTX identifiers"
    ]

    other_arch = identity(13, 2, {"major": 9, "minor": 0}, ["--split-compile=2"])
    assert "--split-compile=2" in other_arch["options"]
    assert other_arch["diagnostics"] == []


def test_nvrtc_discovery_failure_is_a_prepare_fallback(tmp_path, monkeypatch, capsys):
    """An unavailable extension/NVRTC library must not escape the API."""

    root = tmp_path / "nvrtc-cache"
    root.mkdir(mode=0o700)

    def unavailable():
        raise jit.JitError(
            "this Symmetrix extension does not provide the NVRTC compiler API"
        )

    monkeypatch.setattr(jit, "_native_nvrtc_module", unavailable)
    result = jit.prepare_nvrtc_jit_artifact(
        'extern "C" __global__ void probe() {}\n',
        abi=ABI,
        build={"schema": "symmetrix.jit.native-prepare-test", "version": 1},
        compute_capability="12.0",
        cache_root=root,
        show_progress=True,
    )
    assert result.status == "fallback"
    assert result.diagnostics == (
        "JitError: this Symmetrix extension does not provide the NVRTC compiler API",
    )
    assert result.reason == (
        "this Symmetrix extension does not provide the NVRTC compiler API"
    )
    assert not (root / "artifacts").exists() or not list((root / "artifacts").iterdir())
    progress = capsys.readouterr().err
    assert "compiling JIT artifact" in progress
    assert "JIT compilation failed" in progress


def test_native_prepare_publication_matches_python(cache_root):
    result = jit.prepare_jit_artifact(
        SOURCE,
        abi=ABI,
        build=BUILD,
        cache_root=cache_root,
        artifact_name="native_prepare_probe",
        cxx_flags=None,
    )
    assert result.status == "built", result.diagnostics
    assert result.cache_key is not None
    assert re.fullmatch(r"[0-9a-f]{64}", result.cache_key)
    manifest = jit.validate_jit_manifest(
        result.artifact_path.parent, expected_key=result.cache_key
    )
    assert dict(result.manifest) == manifest
    assert set(manifest) == jit._MANIFEST_FIELDS
    assert manifest["artifact"].endswith("_gen20.so")
    assert manifest["key_inputs"]["jit_generation_version"] == 20
    assert manifest["key_inputs"]["build"]["host_jit_policy"]["schema"] == (
        "symmetrix.jit.host-policy/2"
    )
    # A second call reuses the entry without compiling again.
    reused = jit.prepare_jit_artifact(
        SOURCE,
        abi=ABI,
        build=BUILD,
        cache_root=cache_root,
        artifact_name="native_prepare_probe",
        cxx_flags=None,
    )
    assert reused.status == "cached"
    assert reused.cache_key == result.cache_key


def test_python_prepare_reuses_native_entry(cache_root, monkeypatch):
    built = jit.prepare_jit_artifact(
        SOURCE,
        abi=ABI,
        build=BUILD,
        cache_root=cache_root,
        artifact_name="native_prepare_probe",
        cxx_flags=None,
    )
    assert built.status == "built", built.diagnostics

    monkeypatch.setenv("SYMMETRIX_JIT_PREPARE_BACKEND", "python")
    reused = jit.prepare_jit_artifact(
        SOURCE,
        abi=ABI,
        build=BUILD,
        cache_root=cache_root,
        artifact_name="native_prepare_probe",
        cxx_flags=None,
    )
    assert reused.status == "cached"
    assert reused.cache_key == built.cache_key
    assert reused.artifact_path == built.artifact_path


def test_native_prepare_refuses_generation_mismatch(cache_root):
    from symmetrix import jit_prepare_native

    result = jit_prepare_native.prepare_artifact(
        cache_root=cache_root,
        source=SOURCE,
        abi=ABI,
        build=BUILD,
        artifact_name="native_prepare_probe",
        compile_kind="host",
        jit_generation_version=19,
    )
    assert result["status"] == "fallback"
    assert result["reason"] == (
        "JIT generation mismatch: the caller requires generation 19 but this "
        "native build publishes generation 20"
    )
    assert result["entry_path"] is None
    assert result["manifest"] is None
    assert (
        not (cache_root / "artifacts").exists()
        or [path for path in (cache_root / "artifacts").iterdir()] == []
    )


def test_native_prepare_fallback_matches_python_validation(cache_root):
    """j.prepare_jit_artifact keeps the Python arm's argument validation."""

    result = jit.prepare_jit_artifact(
        SOURCE,
        abi=ABI,
        build=BUILD,
        cache_root=cache_root,
        artifact_name="native_prepare_probe",
        lock_timeout=-1.0,
    )
    assert result.status == "fallback"
    assert result.reason == "lock_timeout must be nonnegative"
    assert result.diagnostics[-1].startswith("ValueError: ")
    assert not (cache_root / "artifacts").exists() or not list(
        (cache_root / "artifacts").iterdir()
    )


def test_native_prepare_writes_the_target_native_device_environment():
    environment = symmetrix._native_device_environment()
    assert isinstance(environment, dict)
    # The device projection is JSON-serializable (it feeds cache identities)
    # and carries the execution-space keys the Python projection reports.
    assert json.loads(json.dumps(environment)) == environment
    for key in (
        "available",
        "backend",
        "execution_space",
        "memory_space",
        "compute_capability_code",
        "raw_agent_target",
    ):
        assert key in environment


def test_stage_cache_separates_identical_source_by_device_target(cache_root):
    cuda_source = symmetrix._stage_append_metadata(SOURCE, {}, "sm_120")
    hip_source = symmetrix._stage_append_metadata(SOURCE, {}, "gfx1151")
    assert hip_source == cuda_source

    def prepare(target, suffix, payload):
        return symmetrix._stage_source_cache_prepare(
            cache_root=str(cache_root),
            source=cuda_source,
            artifact_bytes=payload,
            artifact_name="stage_artifact",
            artifact_suffix=suffix,
            compiler_command=["test-rtc"],
            compiler_options=[],
            compiler_label="RTC",
            provenance={"target": target},
            source_name="module.cu",
            expected_generation_version=jit.JIT_GENERATION_VERSION,
        )

    cuda = prepare("sm_120", ".cubin", b"cuda artifact\n")
    hip = prepare("gfx1151", ".hsaco", b"hip artifact\n")
    assert cuda["status"] == hip["status"] == "built"
    assert hip["stage_key"] == cuda["stage_key"]
    assert hip["entry_path"] != cuda["entry_path"]
    assert Path(hip["artifact_path"]).read_bytes() == b"hip artifact\n"
    assert Path(cuda["artifact_path"]).read_bytes() == b"cuda artifact\n"

    for target, expected in (("sm_120", cuda), ("gfx1151", hip)):
        probed = symmetrix._stage_source_cache_probe(
            str(cache_root),
            cuda_source,
            expected_generation_version=jit.JIT_GENERATION_VERSION,
            expected_target=target,
        )
        assert probed is not None
        assert probed["entry_path"] == expected["entry_path"]


@pytest.mark.parametrize(
    ("target", "suffix", "legacy_reused"),
    [("host", ".so", True), ("sm_120", ".cubin", True), ("gfx1151", ".hsaco", False)],
)
def test_source_cache_legacy_root_is_read_only_compatibility(
    cache_root, target, suffix, legacy_reused
):
    source = symmetrix._stage_append_metadata(SOURCE, {}, target)
    arguments = dict(
        cache_root=str(cache_root),
        source=source,
        artifact_bytes=b"original artifact\n",
        artifact_name="stage_artifact",
        artifact_suffix=suffix,
        compiler_command=["test-rtc"],
        compiler_options=[],
        compiler_label="RTC",
        provenance={"target": target},
        source_name="module.cu",
        expected_generation_version=jit.JIT_GENERATION_VERSION,
    )
    first = symmetrix._stage_source_cache_prepare(**arguments)
    entry = Path(first["entry_path"])
    legacy_entry = cache_root / "artifacts" / entry.name
    legacy_entry.parent.mkdir(mode=0o700)
    entry.rename(legacy_entry)

    probed = symmetrix._stage_source_cache_probe(
        str(cache_root),
        source,
        expected_generation_version=jit.JIT_GENERATION_VERSION,
        expected_target=target,
    )
    if legacy_reused:
        assert probed is not None
        assert Path(probed["entry_path"]) == legacy_entry
    else:
        assert probed is None

    arguments["artifact_bytes"] = b"replacement artifact\n"
    second = symmetrix._stage_source_cache_prepare(**arguments)
    if legacy_reused:
        assert second["status"] == "cached"
        assert Path(second["entry_path"]) == legacy_entry
        assert Path(second["artifact_path"]).read_bytes() == b"original artifact\n"
    else:
        assert second["status"] == "built"
        assert Path(second["entry_path"]) != legacy_entry
        assert Path(second["artifact_path"]).read_bytes() == b"replacement artifact\n"


def _qualified_mh1_model():
    import sys
    from pathlib import Path

    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_mh1 import _make_generalized_mh1, mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")
    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


def test_native_mh1_source_rows_are_the_admitted_resolution_identity(tmp_path):
    """The resolution rows own the emitted source and its Task 1 identity only.

    The native rows are admitted by the shared scheduler unchanged, and a
    tampered source identity is refused before any compiler launch. Expanded
    payloads stay behind the resolver.
    """

    from test_mh1_pipeline_stages import _mh1_policy

    model = _qualified_mh1_model()
    policy = _mh1_policy(model, target="host")
    resolution = symmetrix._resolve_mh1_stage_set(model, policy)
    assert [row["stage"] for row in resolution["stages"]][:3] == [
        "r0_forward",
        "c0_forward",
        "m0_forward",
    ]
    assert all(row["source"] for row in resolution["stages"])
    assert all("render_payload" not in row for row in resolution["stages"])
    assert all("cache_key" not in row for row in resolution["stages"])
    # The identity is a digest, not a payload: a row shipping the model slice
    # it came from repeats the whole weight set once per stage (913.8 MB for a
    # 17-slot resolution on the 5,000-atom export), and nothing reads it back.
    assert all("model_identity" not in row for row in resolution["stages"])
    assert len({row["model_digest"] for row in resolution["stages"]}) > 1

    options = _scheduler_options(
        policy,
        tmp_path / "cache",
        extra={"compile_on_miss": False, "allow_uncompiled_fallback": False},
    )
    probe = symmetrix._resolve_stage_set(resolution, options)
    assert probe["status"] == "failed"
    assert probe["missing_keys"] == len(resolution["stages"])
    assert not (tmp_path / "cache").exists()

    tampered = json.loads(json.dumps(resolution))
    tampered["stages"][0]["stage_key"] = "0" * 64
    rejected = symmetrix._resolve_stage_set(tampered, options)
    assert rejected["status"] == "failed"
    assert any("identity" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()


def test_mh1_resolution_digests_depend_on_kind_and_layer():
    """The model and payload digests key on (kind, layer).

    The native resolver canonicalizes each payload once per key instead of
    once per stage: the model identity a stage digests is selected by kind
    and layer alone, and both node-program directions carry the same product
    tree now. Seventeen stage slots collapse to nine (kind, layer) groups.
    """

    from test_mh1_pipeline_stages import _mh1_policy

    model = _qualified_mh1_model()
    policy = _mh1_policy(model, target="host")
    rows = symmetrix._resolve_mh1_stage_set(model, policy)["stages"]
    by_key = {}
    for row in rows:
        by_key.setdefault((row["kind"], row["layer"]), []).append(row)
    for key, group in by_key.items():
        assert len({row["model_digest"] for row in group}) == 1, key
        assert len({row["render_payload_digest"] for row in group}) == 1, key
    assert len(by_key) == 9


def test_native_mh1_resolver_refuses_a_foreign_tree_plan_order():
    """The native resolver validates the declared plan instead of stamping it."""

    from test_mh1_pipeline_stages import _mh1_policy

    model = _qualified_mh1_model()
    bad = copy.deepcopy(model)
    bad["native_tree_stage"]["plan_order"] = "destination"
    policy = _mh1_policy(bad, target="host")
    with pytest.raises(ValueError, match="plan_order"):
        symmetrix._resolve_mh1_stage_set(bad, policy)


def test_native_mh1_resolution_rows_may_carry_a_legacy_model_identity(tmp_path):
    """A row written before the field was dropped stays admitted.

    Cached and installed resolutions written by an older resolver still carry
    the model slice each row was digested from. The scheduler's row reader
    treats that field as optional and opaque, so a row set with and without it
    must reach the same admission outcome - otherwise dropping it would
    invalidate every resolution already on disk.
    """

    from test_mh1_pipeline_stages import _mh1_policy

    model = _qualified_mh1_model()
    policy = _mh1_policy(model, target="host")
    resolution = symmetrix._resolve_mh1_stage_set(model, policy)
    options = _scheduler_options(
        policy,
        tmp_path / "cache",
        extra={"compile_on_miss": False, "allow_uncompiled_fallback": False},
    )
    legacy = copy.deepcopy(resolution)
    for row in legacy["stages"]:
        row["model_identity"] = {"legacy": {"layer": row["layer"]}}
    assert symmetrix._resolve_stage_set(legacy, options) == (
        symmetrix._resolve_stage_set(resolution, options)
    )


# ---------------------------------------------------------------------------
# Bounded process-local stage scheduler (M7-A Task 4)
# ---------------------------------------------------------------------------

_SENTINEL_SCRIPT = r"""#!/usr/bin/env python3
import hashlib
import json
import os
import sys
import time

arguments = sys.argv[1:]
if "--version" in arguments:
    print("stage-scheduler-sentinel-cxx 1.0")
    sys.exit(0)
try:
    output = arguments[arguments.index("-o") + 1]
except (ValueError, IndexError):
    sys.stderr.write("sentinel: no -o artifact\n")
    sys.exit(2)
source = arguments[arguments.index("-o") - 1]
digest = hashlib.sha256(open(source, "rb").read()).hexdigest()
log = os.environ.get("SENTINEL_LOG")


def emit(event):
    if not log:
        return
    record = {"event": event, "key": digest, "pid": os.getpid(), "t": time.time()}
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, (json.dumps(record) + "\n").encode("utf-8"))
    finally:
        os.close(descriptor)


emit("start")
delay = float(os.environ.get("SENTINEL_SLEEP", "0"))
if delay:
    time.sleep(delay)
failing = {value for value in os.environ.get("SENTINEL_FAIL_KEYS", "").split(",") if value}
if digest in failing:
    emit("fail")
    sys.stderr.write("sentinel: injected compile failure\n")
    sys.exit(1)
with open(output, "wb") as stream:
    stream.write(b"stage-scheduler-sentinel artifact\n")
emit("end")
"""


def _sentinel_cxx(tmp_path):
    path = tmp_path / "stage_scheduler_sentinel.py"
    path.write_text(_SENTINEL_SCRIPT, encoding="utf-8")
    path.chmod(0o755)
    return path


def _scheduler_fixture(tmp_path, *, target="host"):
    """A real native MH0 resolution plus the policy prepare consumes."""

    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from symmetrix.foundation_pipeline_stages import (
        DEFAULT_STAGE_VARIANTS,
        HOST_STAGE_VARIANTS,
    )

    test_directory = str(Path(__file__).resolve().parent)
    if test_directory not in sys.path:
        sys.path.insert(0, test_directory)
    from test_foundation_pipeline_stages import _compact_model
    from test_mh0_stage_registry import _policy

    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    variants = HOST_STAGE_VARIANTS if target == "host" else DEFAULT_STAGE_VARIANTS
    policy = _policy(model, registry, target=target, variants=variants)
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    return policy, resolution


def _scheduler_options(
    policy,
    cache_root,
    *,
    stage_jobs=4,
    cxx=None,
    extra=None,
):
    host = jit.resolve_host_jit_policy(jit._compiler_argv(None))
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
    }
    if policy["target"] == "host":
        options["host_policy"] = {
            "flags": list(host.flags),
            "identity": dict(host.identity),
        }
    else:
        options["compute_capability"] = dict(policy["compute_capability"])
        options["runtime_target"] = dict(policy["compute_capability"])
        options["nvrtc_options"] = []
    if cxx is not None:
        options["cxx"] = str(cxx)
    if extra:
        options.update(extra)
    return options


def _read_events(log_path):
    path = Path(log_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _maximum_concurrency(events):
    """Peak overlapping start/end intervals across sentinel compiler processes."""

    starts = {}
    intervals = []
    for event in events:
        if event["event"] == "start":
            starts.setdefault(event["pid"], []).append(event["t"])
        elif event["event"] in ("end", "fail"):
            queue = starts.get(event["pid"], [])
            if queue:
                intervals.append((queue.pop(0), event["t"]))
    points = []
    for begin, finish in intervals:
        points.append((begin, 1))
        points.append((finish, -1))
    points.sort()
    active = 0
    peak = 0
    for _, delta in points:
        active += delta
        peak = max(peak, active)
    return peak


def _stage_by_full_digest(resolution):
    return {row["full_sha256"]: row["stage"] for row in resolution["stages"]}


def _assert_scheduler_records(result, resolution):
    outcomes = result["outcomes"]
    assert [outcome["canonical_index"] for outcome in outcomes] == list(
        range(len(resolution["stages"]))
    )
    assert [outcome["stage"] for outcome in outcomes] == [
        row["stage"] for row in resolution["stages"]
    ]
    for outcome, row in zip(outcomes, resolution["stages"]):
        assert outcome["source_sha256"] == row["stage_key"]
        record = outcome["record"]
        assert record["stage"] == row["stage"]
        assert record["stage_key"] == row["stage_key"]
        assert record["semantic_size"] == row["semantic_size"]
        assert record["full_sha256"] == row["full_sha256"]
        assert record["stage_fingerprint"] == row["stage_fingerprint"]
        assert Path(record["path"]).is_file()
        assert Path(record["entry_path"]).is_dir()


@pytest.mark.parametrize("stage_jobs", [1, 2, 4])
def test_stage_scheduler_bounds_real_compile_concurrency(
    tmp_path, monkeypatch, stage_jobs
):
    """Host sentinels pin actual overlap and the worker cap at 1/2/4."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / f"sentinel-{stage_jobs}.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0.2")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)

    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / f"cache-{stage_jobs}",
            stage_jobs=stage_jobs,
            cxx=sentinel,
        ),
    )

    assert result["status"] == "ready", result.get("diagnostics")
    assert result["failed_index"] is None
    assert len(result["outcomes"]) == 9
    _assert_scheduler_records(result, resolution)
    report = result["report"]
    assert report["stage_jobs"] == stage_jobs
    assert report["distinct_keys"] == 9
    assert report["cache_hits"] == 0
    assert report["compiled"] == 9
    assert report["workers"] == min(stage_jobs, 9)
    assert report["peak_active"] == min(stage_jobs, 9)

    events = _read_events(log_path)
    assert sum(1 for event in events if event["event"] == "start") == 9
    assert _maximum_concurrency(events) == min(stage_jobs, 9)


def test_stage_scheduler_skips_workers_on_a_warm_cache(tmp_path, monkeypatch):
    """A second scheduler call probes hits before any worker slot exists."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    cache = tmp_path / "cache"
    first_log = tmp_path / "first.log"
    monkeypatch.setenv("SENTINEL_LOG", str(first_log))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)
    first = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=1, cxx=sentinel)
    )
    assert first["status"] == "ready"
    assert first["report"]["compiled"] == 9
    first_records = {
        outcome["stage"]: (
            outcome["source_sha256"],
            outcome["record"]["path"],
            outcome["record"]["so_sha256"],
        )
        for outcome in first["outcomes"]
    }

    second_log = tmp_path / "second.log"
    monkeypatch.setenv("SENTINEL_LOG", str(second_log))
    # Any compiler launch on the warm arm would fail, not silently rebuild.
    monkeypatch.setenv(
        "SENTINEL_FAIL_KEYS",
        ",".join(row["full_sha256"] for row in resolution["stages"]),
    )
    # A different worker count must not change any identity: the same private
    # cache is reused and nothing compiles.
    second = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=4, cxx=sentinel)
    )
    assert second["status"] == "ready", second.get("reason")
    report = second["report"]
    assert report["stage_jobs"] == 4
    assert report["cache_hits"] == 9
    assert report["row_cache_hits"] == 9
    assert report["compiled"] == 0
    assert report["workers"] == 0
    assert report["peak_active"] == 0
    assert _read_events(second_log) == []
    for outcome in second["outcomes"]:
        assert (
            outcome["source_sha256"],
            outcome["record"]["path"],
            outcome["record"]["so_sha256"],
        ) == first_records[outcome["stage"]]


def test_stage_scheduler_coalesces_identical_stage_sources(tmp_path, monkeypatch):
    """Two canonical rows with one source hash share one compile/publish."""

    policy, resolution = _scheduler_fixture(tmp_path)
    duplicated = copy.deepcopy(resolution)
    duplicated["stages"].insert(1, copy.deepcopy(duplicated["stages"][0]))
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / "duplicate.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0.2")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)

    result = symmetrix._prepare_stage_set(
        duplicated,
        _scheduler_options(policy, tmp_path / "cache", stage_jobs=4, cxx=sentinel),
    )

    assert result["status"] == "ready", result.get("diagnostics")
    assert len(result["outcomes"]) == 10
    report = result["report"]
    assert report["stages"] == 10
    assert report["distinct_keys"] == 9
    assert report["cache_hits"] == 0
    assert report["row_cache_hits"] == 0
    assert report["compiled"] == 9
    assert report["peak_active"] == 4
    starts = [event for event in _read_events(log_path) if event["event"] == "start"]
    assert len(starts) == 9
    first = result["outcomes"][0]["record"]
    duplicate = result["outcomes"][1]["record"]
    assert first["stage_key"] == duplicate["stage_key"]
    assert Path(first["path"]) == Path(duplicate["path"])

    # The duplicate rows are one cached key but two canonical rows.
    warm_log = tmp_path / "duplicate-warm.log"
    monkeypatch.setenv("SENTINEL_LOG", str(warm_log))
    monkeypatch.setenv(
        "SENTINEL_FAIL_KEYS",
        ",".join(row["full_sha256"] for row in duplicated["stages"]),
    )
    cached = symmetrix._prepare_stage_set(
        duplicated,
        _scheduler_options(policy, tmp_path / "cache", stage_jobs=2, cxx=sentinel),
    )
    assert cached["status"] == "ready", cached.get("reason")
    assert cached["report"]["cache_hits"] == 9
    assert cached["report"]["row_cache_hits"] == 10
    assert cached["report"]["compiled"] == 0
    assert cached["report"]["workers"] == 0
    assert cached["report"]["peak_active"] == 0
    assert _read_events(warm_log) == []
    for index in (0, 1):
        assert cached["outcomes"][index]["record"]["stage_key"] == first["stage_key"]
        assert Path(cached["outcomes"][index]["record"]["path"]) == Path(first["path"])


def test_stage_scheduler_reports_lowest_failure_and_reuses_successes(
    tmp_path, monkeypatch
):
    """Only missing stages recompile; the lowest canonical failure is named."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    cache = tmp_path / "cache"
    log_path = tmp_path / "failure.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    failing = resolution["stages"][3]
    failing_2 = resolution["stages"][5]
    monkeypatch.setenv(
        "SENTINEL_FAIL_KEYS",
        ",".join([failing["full_sha256"], failing_2["full_sha256"]]),
    )

    first = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=2, cxx=sentinel)
    )
    assert first["status"] == "failed"
    assert first["failed_index"] == 3
    assert first["failed_stage"] == failing["stage"]
    assert first["outcomes"][3]["failed"] is True
    assert first["outcomes"][5]["failed"] is True
    assert "exited with status 1" in first["outcomes"][3]["reason"]
    for index in (0, 1, 2, 4, 6, 7, 8):
        assert first["outcomes"][index]["failed"] is False
        assert Path(first["outcomes"][index]["record"]["path"]).is_file()
    starts = [event for event in _read_events(log_path) if event["event"] == "start"]
    assert len(starts) == 9
    assert sum(1 for event in starts if event["key"] == failing["full_sha256"]) == 1

    # Second run: the eight successful artifacts are reused and only the two
    # failing stages compile again. No hidden retry of the success set.
    before = len(_read_events(log_path))
    second = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=2, cxx=sentinel)
    )
    assert second["status"] == "failed"
    assert second["failed_index"] == 3
    assert second["report"]["cache_hits"] == 7
    assert second["report"]["row_cache_hits"] == 7
    assert second["report"]["compiled"] == 2
    all_events = _read_events(log_path)
    retries = [event for event in all_events[before:] if event["event"] == "start"]
    assert len(retries) == 2
    assert {event["key"] for event in retries} == {
        failing["full_sha256"],
        failing_2["full_sha256"],
    }

    # Clear the injection: only the still-missing stages compile.
    monkeypatch.delenv("SENTINEL_FAIL_KEYS")
    before = len(all_events)
    third = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=2, cxx=sentinel)
    )
    assert third["status"] == "ready"
    assert third["report"]["cache_hits"] == 7
    assert third["report"]["row_cache_hits"] == 7
    assert third["report"]["compiled"] == 2
    third_events = _read_events(log_path)
    assert (
        len([event for event in third_events[before:] if event["event"] == "start"])
        == 2
    )
    assert {
        event["key"] for event in third_events[before:] if event["event"] == "start"
    } == {
        failing["full_sha256"],
        failing_2["full_sha256"],
    }


def test_stage_scheduler_validates_proper_dependencies_and_orders_critical_path(
    tmp_path, monkeypatch
):
    """The longest chain runs first even when it starts late in canonical order."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / "chain.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)
    chain = {
        "m0_reverse": ["r1_reverse"],
        "r0_reverse": ["m0_reverse"],
    }
    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "cache",
            stage_jobs=1,
            cxx=sentinel,
            extra={"dependencies": chain},
        ),
    )
    assert result["status"] == "ready", result.get("diagnostics")
    # A canonical-index-only scheduler would start r0_forward first. The
    # reverse chain (indices 6 -> 7 -> 8) has height 3 and must run first.
    expected = [
        "r1_reverse",
        "m0_reverse",
        "r0_forward",
        "m0_forward",
        "r1_forward",
        "m1_forward",
        "readout",
        "m1_reverse",
        "r0_reverse",
    ]
    starts = [event for event in _read_events(log_path) if event["event"] == "start"]
    order = [_stage_by_full_digest(resolution)[event["key"]] for event in starts]
    assert order == expected

    # A forward edge is not a proper predecessor and is refused before any
    # compiler probe or launch.
    forward = tmp_path / "forward.log"
    monkeypatch.setenv("SENTINEL_LOG", str(forward))
    rejected = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "forward-cache",
            stage_jobs=2,
            cxx=sentinel,
            extra={"dependencies": {"r0_forward": ["m0_forward"]}},
        ),
    )
    assert rejected["status"] == "failed"
    assert "proper predecessor" in rejected["reason"]
    assert _read_events(forward) == []
    unknown = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "unknown-cache",
            stage_jobs=2,
            cxx=sentinel,
            extra={"dependencies": {"readout": ["not_a_stage"]}},
        ),
    )
    assert unknown["status"] == "failed"
    assert "unknown" in unknown["reason"]


def test_stage_scheduler_cancels_dependents_after_a_failure(tmp_path, monkeypatch):
    """A failed prerequisite cancels downstream work but not independent rows."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / "cancel.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    root = resolution["stages"][0]
    monkeypatch.setenv("SENTINEL_FAIL_KEYS", root["full_sha256"])
    chain = {
        "m0_forward": ["r0_forward"],
        "r1_forward": ["m0_forward"],
        "m1_forward": ["r1_forward"],
        "readout": ["m1_forward"],
    }
    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "cache",
            stage_jobs=2,
            cxx=sentinel,
            extra={"dependencies": chain},
        ),
    )
    assert result["status"] == "failed"
    assert result["failed_index"] == 0
    by_stage = {outcome["stage"]: outcome for outcome in result["outcomes"]}
    assert by_stage["r0_forward"]["failed"] is True
    for stage in ("m0_forward", "r1_forward", "m1_forward", "readout"):
        assert by_stage[stage]["failed"] is True
        assert "cancelled" in by_stage[stage]["reason"]
    for stage in ("m1_reverse", "r1_reverse", "m0_reverse", "r0_reverse"):
        assert by_stage[stage]["failed"] is False
        assert Path(by_stage[stage]["record"]["path"]).is_file()
    starts = [event for event in _read_events(log_path) if event["event"] == "start"]
    expected_keys = {
        resolution["stages"][index]["full_sha256"] for index in (0, 5, 6, 7, 8)
    }
    assert {event["key"] for event in starts} == expected_keys
    assert len(starts) == 5


def test_stage_scheduler_admits_resolution_rows_before_compiling(tmp_path, monkeypatch):
    """Tampered identities, legacy empty sources, and stale keys never compile."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)

    tampered_log = tmp_path / "tampered.log"
    monkeypatch.setenv("SENTINEL_LOG", str(tampered_log))
    tampered = copy.deepcopy(resolution)
    tampered["stages"][0]["stage_key"] = "0" * 64
    result = symmetrix._prepare_stage_set(
        tampered,
        _scheduler_options(
            policy, tmp_path / "tampered-cache", stage_jobs=2, cxx=sentinel
        ),
    )
    assert result["status"] == "failed"
    assert result["failed_index"] == 0
    assert "identity does not match" in result["outcomes"][0]["reason"]
    assert result["report"]["compiled"] == 8
    assert (
        len(
            [event for event in _read_events(tampered_log) if event["event"] == "start"]
        )
        == 8
    )

    legacy_log = tmp_path / "legacy.log"
    monkeypatch.setenv("SENTINEL_LOG", str(legacy_log))
    legacy = copy.deepcopy(resolution)
    legacy["stages"][1]["source"] = ""
    legacy_result = symmetrix._prepare_stage_set(
        legacy,
        _scheduler_options(
            policy, tmp_path / "legacy-cache", stage_jobs=2, cxx=sentinel
        ),
    )
    assert legacy_result["status"] == "failed"
    assert legacy_result["failed_index"] == 1
    assert "legacy" in legacy_result["outcomes"][1]["reason"]
    assert legacy_result["report"]["compiled"] == 8

    # A stale request-keyed entry under the stage key is a cache miss, not a
    # hidden reuse: the source-keyed publish replaces it.
    stale_log = tmp_path / "stale.log"
    monkeypatch.setenv("SENTINEL_LOG", str(stale_log))
    stale_cache = tmp_path / "stale-cache"
    stale_cache.mkdir(mode=0o700)
    artifact_root = stale_cache / "targets" / "host" / "artifacts"
    artifact_root.mkdir(parents=True, mode=0o700)
    for directory in (stale_cache / "targets", stale_cache / "targets" / "host"):
        directory.chmod(0o700)
    row = resolution["stages"][2]
    stale_entry = artifact_root / row["stage_key"]
    stale_entry.mkdir(mode=0o700)
    (stale_entry / "manifest.json").write_text(
        json.dumps({"format": "symmetrix-jit-manifest/3", "key": row["stage_key"]})
    )
    (stale_entry / "plugin.cpp").write_text(row["source"])
    (stale_entry / "stale.so").write_bytes(b"stale")
    stale = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(policy, stale_cache, stage_jobs=2, cxx=sentinel),
    )
    assert stale["status"] == "ready", stale.get("reason")
    assert stale["report"]["compiled"] == 9
    assert (
        json.loads((stale_entry / "manifest.json").read_text())["format"]
        == "symmetrix-stage-source-manifest/1"
    )


def test_stage_scheduler_rejects_effective_target_cache_inside_package(
    tmp_path, monkeypatch
):
    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    cache = tmp_path / "cache"
    package_root = cache / "targets" / "host"
    package_root.mkdir(parents=True, mode=0o700)
    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            cache,
            stage_jobs=1,
            cxx=sentinel,
            extra={"package_roots": [str(package_root)]},
        ),
    )
    assert result["status"] == "failed"
    assert "read-only package root" in result["reason"]


def test_stage_scheduler_worker_controls_are_explicit(tmp_path, monkeypatch):
    """off (0), one, and invalid worker counts have deterministic outcomes."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / "off.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)

    off = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(policy, tmp_path / "off-cache", stage_jobs=0, cxx=sentinel),
    )
    assert off["status"] == "pending"
    assert off["report"]["compiled"] == 0
    assert off["report"]["workers"] == 0
    assert all(outcome["status"] == "pending" for outcome in off["outcomes"])
    assert all(outcome["failed"] is False for outcome in off["outcomes"])
    assert _read_events(log_path) == []

    strict = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "strict-cache",
            stage_jobs=4,
            cxx=sentinel,
            extra={"compile_on_miss": False, "allow_uncompiled_fallback": False},
        ),
    )
    assert strict["status"] == "failed"
    assert strict["failed_index"] == 0
    assert "not compiled" in strict["outcomes"][0]["reason"]
    assert _read_events(log_path) == []

    invalid = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy, tmp_path / "invalid-cache", stage_jobs=-1, cxx=sentinel
        ),
    )
    assert invalid["status"] == "failed"
    assert "stage_jobs" in invalid["reason"]


def test_stage_scheduler_unqualified_nodes_keep_the_noncompiled_fallback(
    tmp_path, monkeypatch
):
    """A node outside the artifact membership is never compiled."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    log_path = tmp_path / "unqualified.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)
    extended = copy.deepcopy(resolution)
    row = copy.deepcopy(extended["stages"][0])
    row["stage"] = "interlude_not_an_artifact"
    extended["stages"].insert(2, row)

    result = symmetrix._prepare_stage_set(
        extended,
        _scheduler_options(policy, tmp_path / "cache", stage_jobs=2, cxx=sentinel),
    )
    assert result["status"] == "pending"
    outcome = result["outcomes"][2]
    assert outcome["stage"] == "interlude_not_an_artifact"
    assert outcome["status"] == "pending"
    assert outcome["failed"] is False
    assert "not an artifact stage" in outcome["reason"]
    assert result["report"]["compiled"] == 9
    assert (
        len([event for event in _read_events(log_path) if event["event"] == "start"])
        == 9
    )

    strict = symmetrix._prepare_stage_set(
        extended,
        _scheduler_options(
            policy,
            tmp_path / "strict-cache",
            stage_jobs=2,
            cxx=sentinel,
            extra={"allow_uncompiled_fallback": False},
        ),
    )
    assert strict["status"] == "failed"
    assert strict["failed_index"] == 2
    assert strict["outcomes"][2]["failed"] is True


def test_stage_scheduler_missing_compiler_is_terminal(tmp_path, monkeypatch):
    """No hidden fallback compiler: resolution failure fails every miss."""

    policy, resolution = _scheduler_fixture(tmp_path)
    log_path = tmp_path / "missing.log"
    monkeypatch.setenv("SENTINEL_LOG", str(log_path))
    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy,
            tmp_path / "cache",
            stage_jobs=4,
            cxx=tmp_path / "no-such-stage-compiler",
        ),
    )
    assert result["status"] == "failed"
    assert result["failed_index"] == 0
    assert "compiler executable was not found" in result["reason"]
    assert result["report"]["compiled"] == 0
    assert all(outcome["failed"] for outcome in result["outcomes"])


def test_stage_scheduler_uses_only_bounded_native_workers(tmp_path):
    """Each call creates and joins its own bounded native workers.

    The measurement runs in a fresh interpreter: the test process may already
    carry Torch/OpenMP pools from neighboring suites, so an absolute
    process-global task count is not a scheduler property. The child registers
    its pre-call thread set and reports peak growth while ``_prepare_stage_set``
    runs, so unrelated pool growth cannot be mistaken for scheduler workers.
    """

    task_directory = Path("/proc/self/task")
    if not task_directory.is_dir():
        pytest.skip("this platform does not expose /proc/self/task")
    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    cache = tmp_path / "cache"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "resolution.json").write_text(json.dumps(resolution), encoding="utf-8")
    (inputs / "options.json").write_text(
        json.dumps(_scheduler_options(policy, cache, stage_jobs=4, cxx=sentinel)),
        encoding="utf-8",
    )
    script = (
        "import json, os, threading, time\n"
        "from pathlib import Path\n"
        "import symmetrix\n"
        "inputs = json.loads(os.environ['STAGE_SCHEDULER_INPUTS'])\n"
        "resolution = json.load(open(inputs['resolution'], encoding='utf-8'))\n"
        "options = json.load(open(inputs['options'], encoding='utf-8'))\n"
        "if not symmetrix._kokkos_is_initialized():\n"
        "    symmetrix._init_kokkos()\n"
        "tasks = Path('/proc/self/task')\n"
        "baseline = {path.name for path in tasks.iterdir()}\n"
        "box = {}\n"
        "def run_scheduler():\n"
        "    box['result'] = symmetrix._prepare_stage_set(resolution, options)\n"
        "caller = threading.Thread(target=run_scheduler)\n"
        "caller.start()\n"
        "peak = 0\n"
        "while caller.is_alive():\n"
        "    growth = len({path.name for path in tasks.iterdir()} - baseline)\n"
        "    peak = max(peak, growth)\n"
        "    time.sleep(0.005)\n"
        "caller.join()\n"
        # A joined thread keeps its /proc entry for a moment after
        # pthread_join returns (measured: up to ~3 ms on 7.0 kernel), so a
        # thread listed right after the join can be a worker already joined.
        # Wait a bounded time for the kernel to reap; a leaked thread never
        # leaves and is reported by name.
        "deadline = time.monotonic() + 5.0\n"
        "while True:\n"
        "    after = {path.name for path in tasks.iterdir()}\n"
        "    left_behind = sorted(after - baseline)\n"
        "    if not left_behind or time.monotonic() > deadline:\n"
        "        break\n"
        "    time.sleep(0.001)\n"
        "left_behind_names = sorted((tasks / name / 'comm').read_text().strip()\n"
        "                          for name in left_behind\n"
        "                          if (tasks / name / 'comm').exists())\n"
        "json.dump({'result': box['result'], 'peak_growth': peak,\n"
        "           'left_behind': len(left_behind),\n"
        "           'left_behind_names': left_behind_names},\n"
        "          open(inputs['threads'], 'w', encoding='utf-8'))\n"
    )
    environment = dict(os.environ)
    environment.update(
        {
            "STAGE_SCHEDULER_INPUTS": json.dumps(
                {
                    "resolution": str(inputs / "resolution.json"),
                    "options": str(inputs / "options.json"),
                    "threads": str(inputs / "threads.json"),
                }
            ),
            "SENTINEL_LOG": str(tmp_path / "threads.log"),
            "SENTINEL_SLEEP": "0.2",
            "SENTINEL_FAIL_KEYS": "",
            "PYTHONPATH": str(Path(__file__).resolve().parent),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    observed = json.loads((inputs / "threads.json").read_text(encoding="utf-8"))
    result = observed["result"]
    assert result["status"] == "ready", result.get("reason")
    assert result["report"]["workers"] == 4
    # The caller thread plus at least one native worker; never more than the
    # caller plus the declared bound. Only threads created after the child's
    # pre-call baseline count toward the growth.
    assert observed["peak_growth"] >= 2
    assert observed["peak_growth"] <= 1 + 4
    assert observed["left_behind"] == 0, observed["left_behind_names"]


def test_stage_scheduler_reuses_a_fresh_process_warm_cache(tmp_path, monkeypatch):
    """A fresh process warms from the cache and launches no compiler."""

    policy, resolution = _scheduler_fixture(tmp_path)
    sentinel = _sentinel_cxx(tmp_path)
    cache = tmp_path / "cache"
    warm_log = tmp_path / "warm.log"
    monkeypatch.setenv("SENTINEL_LOG", str(warm_log))
    monkeypatch.setenv("SENTINEL_SLEEP", "0")
    monkeypatch.delenv("SENTINEL_FAIL_KEYS", raising=False)
    warm = symmetrix._prepare_stage_set(
        resolution, _scheduler_options(policy, cache, stage_jobs=4, cxx=sentinel)
    )
    assert warm["status"] == "ready"
    assert warm["report"]["compiled"] == 9

    cold_log = tmp_path / "fresh.log"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "resolution.json").write_text(json.dumps(resolution))
    options = _scheduler_options(policy, cache, stage_jobs=2, cxx=sentinel)
    (inputs / "options.json").write_text(json.dumps(options))
    script = (
        "import json, os, sys\n"
        "import symmetrix\n"
        "inputs = json.loads(os.environ['STAGE_SCHEDULER_INPUTS'])\n"
        "resolution = json.load(open(inputs['resolution'], encoding='utf-8'))\n"
        "options = json.load(open(inputs['options'], encoding='utf-8'))\n"
        "result = symmetrix._prepare_stage_set(resolution, options)\n"
        "json.dump(result, open(inputs['result'], 'w', encoding='utf-8'))\n"
    )
    environment = dict(os.environ)
    environment.update(
        {
            "STAGE_SCHEDULER_INPUTS": json.dumps(
                {
                    "resolution": str(inputs / "resolution.json"),
                    "options": str(inputs / "options.json"),
                    "result": str(inputs / "result.json"),
                }
            ),
            "SENTINEL_LOG": str(cold_log),
            "SENTINEL_SLEEP": "0",
            "SENTINEL_FAIL_KEYS": ",".join(
                row["full_sha256"] for row in resolution["stages"]
            ),
            "PYTHONPATH": str(Path(__file__).resolve().parent),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads((inputs / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "ready", result.get("reason")
    assert result["report"]["cache_hits"] == 9
    assert result["report"]["compiled"] == 0
    assert result["report"]["workers"] == 0
    assert _read_events(cold_log) == []


def test_stage_scheduler_runs_real_host_compilations(tmp_path):
    """Real c++ compiles every shared-model stage through the scheduler."""

    policy, resolution = _scheduler_fixture(tmp_path)
    result = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(policy, tmp_path / "cache", stage_jobs=4, cxx=None),
    )
    assert result["status"] == "ready", result.get("diagnostics")
    report = result["report"]
    assert report["compiled"] == 9
    assert 1 <= report["peak_active"] <= 4
    _assert_scheduler_records(result, resolution)
    for outcome in result["outcomes"]:
        assert outcome["record"]["artifact_size"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", outcome["record"]["so_sha256"])


def _stage_prepare_executable(repository=None):
    configured = os.environ.get("SYMMETRIX_STAGE_PREPARE_EXECUTABLE")
    if configured:
        path = Path(configured)
        if path.is_file() and os.access(path, os.X_OK):
            return path
        return None
    on_path = shutil.which("symmetrix-stage-bundle-prepare")
    if on_path is not None:
        return Path(on_path)
    if repository is None:
        repository = Path(__file__).resolve().parents[2]
    roots = [repository / "build"]
    roots.extend(sorted((repository / "symmetrix").glob("build-*")))
    candidates = [
        match
        for root in roots
        for match in root.rglob("symmetrix-stage-bundle-prepare")
        if match.is_file() and os.access(match, os.X_OK)
    ]
    if not candidates:
        return None
    # Side-by-side retained build trees are common in a developer checkout. The
    # newest binary is the one built from the current source; an older tree can
    # still carry a superseded stdout/rejection contract. Ties fall back to the
    # path so the choice never depends on directory iteration order.
    return max(candidates, key=lambda path: (path.stat().st_mtime, str(path)))


def _write_stage_prepare_stub(directory, timestamp):
    executable = directory / "symmetrix-stage-bundle-prepare"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    executable.chmod(0o755)
    os.utime(executable, (timestamp, timestamp))
    return executable


def test_stage_prepare_executable_prefers_the_newest_build(tmp_path, monkeypatch):
    """A newer executable beats an older lexicographically earlier tree."""

    monkeypatch.delenv("SYMMETRIX_STAGE_PREPARE_EXECUTABLE", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    repository = tmp_path / "repository"
    older = _write_stage_prepare_stub(
        repository / "symmetrix" / "build-aaa" / "libsymmetrix", 1_700_000_000
    )
    newer = _write_stage_prepare_stub(
        repository / "symmetrix" / "build-zzz" / "libsymmetrix", 1_700_000_100
    )

    assert _stage_prepare_executable(repository) == newer
    assert newer.stat().st_mtime > older.stat().st_mtime


def test_stage_prepare_executable_breaks_mtime_ties_by_path(tmp_path, monkeypatch):
    """Equal mtimes still resolve to one path, independent of directory order."""

    monkeypatch.delenv("SYMMETRIX_STAGE_PREPARE_EXECUTABLE", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    repository = tmp_path / "repository"
    earlier = _write_stage_prepare_stub(
        repository / "symmetrix" / "build-aaa" / "libsymmetrix", 1_700_000_000
    )
    later = _write_stage_prepare_stub(
        repository / "symmetrix" / "build-zzz" / "libsymmetrix", 1_700_000_000
    )

    assert earlier.stat().st_mtime == later.stat().st_mtime
    assert _stage_prepare_executable(repository) == later
    assert _stage_prepare_executable(repository) == later


@pytest.mark.parametrize("header_kind", ["missing", "directory"])
def test_stage_prepare_rejects_an_unusable_abi_header(tmp_path, header_kind):
    """A bad --abi-header is an input rejection before any compilation."""

    executable = _stage_prepare_executable()
    if executable is None:
        pytest.skip(
            "no native stage prepare executable is available; set "
            "SYMMETRIX_STAGE_PREPARE_EXECUTABLE"
        )
    model = tmp_path / "model.json"
    model.write_text("{}", encoding="utf-8")
    header = tmp_path / (
        "abi-directory" if header_kind == "directory" else "missing-abi.h"
    )
    if header_kind == "directory":
        header.mkdir()
    package = tmp_path / "package"
    completed = subprocess.run(
        [
            str(executable),
            str(model),
            "--pipeline",
            "mh0",
            "--target",
            "host",
            "--precision",
            "float32",
            "--output-root",
            str(package),
            "--stage-jobs",
            "1",
            "--abi-header",
            str(header),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    result = json.loads(completed.stdout)
    assert result["status"] == "rejected"
    assert "ABI header is not a readable regular file" in result["reason"]
    assert not list(package.rglob("*.so"))
