"""Cross-language parity tests for the native stage cache.

Every test drives the native ``symmetrix::stagecache`` engine (exposed through
the ``_stage_cache_*`` bindings) against ``symmetrix.jit`` on one cache root:
reuse in both directions, publication, quarantine, and the combined
generation identity. Mirrored behaviors cite jit.py anchors in comments; any
divergence fails.
"""

import errno
import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import socket
import stat
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
import symmetrix
from symmetrix import jit

SOURCE = "// cpp stage cache test plugin\nint probe() { return 7; }\n"
ABI = {"tag": "cpp-stage-cache-test", "abi_version": 4}
BUILD = {"backend": "standalone-test", "precision": "float32"}
COMPILER = {"kind": "test", "version": "1", "command": ["test-c++"]}
CPU = {"machine": "test-cpu", "features": ["sse2"]}
ARTIFACT_NAME = "execution_plugin"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """Fresh task-specific cache root, private by construction."""

    root = tmp_path / "cpp-stage-cache"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(root))
    return root


def _expected_artifact_name():
    suffix = ".dll" if os.name == "nt" else ".so"
    return f"{ARTIFACT_NAME}_gen{jit.JIT_GENERATION_VERSION}{suffix}"


def _entry(root, cache_key):
    return root / "artifacts" / cache_key


def _cpp_prepare(root, artifact_bytes=b"cpp artifact payload\n", **kwargs):
    arguments = {
        "cache_root": str(root),
        "source": SOURCE,
        "abi": ABI,
        "build": BUILD,
        "compiler": COMPILER,
        "cpu": CPU,
        "cxx_flags": [],
        "artifact_name": ARTIFACT_NAME,
        "artifact_bytes": artifact_bytes,
        "compiler_command": ["test-c++"],
        "compiler_options": ["-O3"],
        "compiler_label": "JIT",
        "lock_timeout": 30.0,
        "stale_lock_age": 600.0,
        "expected_generation_version": jit.JIT_GENERATION_VERSION,
    }
    arguments.update(kwargs)
    return symmetrix._stage_cache_prepare(**arguments)


def _py_configure(artifact_bytes):
    def configure(diagnostics):
        return jit._CompileConfiguration(
            command=("test-c++",),
            compiler=COMPILER,
            build=BUILD,
            target=CPU,
            key_flags=(),
            options=(),
            source_name="plugin.cpp",
            compiler_label="TEST",
            compile_source=lambda source, options: (artifact_bytes, ""),
        )

    return configure


def _py_prepare(root, artifact_bytes=b"python artifact payload\n"):
    """Drive the Python orchestration with identical key inputs."""

    return jit._prepare_compiled_artifact(
        SOURCE,
        source_content_sha256=None,
        abi=ABI,
        configure=_py_configure(artifact_bytes),
        cache_root=root,
        artifact_name=ARTIFACT_NAME,
        lock_timeout=30.0,
        stale_lock_age=600.0,
        compile_timeout=30.0,
        show_progress=False,
    )


def test_native_and_python_generation_constants_agree_at_20():
    assert jit.JIT_GENERATION_VERSION == 20
    assert symmetrix._required_jit_generation_version() == 20
    assert symmetrix._stage_cache_information()["jit_generation_version"] == 20
    assert symmetrix._codegen_core_information()["jit_generation_version"] == 20
    assert (
        symmetrix._stage_cache_information()["manifest_schema"] == jit.MANIFEST_SCHEMA
    )
    assert symmetrix._stage_cache_information()["schema_version"] == 3


def test_stage_cache_publishes_generation_20_artifact(cache_root):
    result = _cpp_prepare(cache_root)
    assert result["status"] == "built"
    entry = Path(result["entry_path"])
    assert entry == _entry(cache_root, result["cache_key"])
    assert {path.name for path in entry.iterdir()} == {
        "manifest.json",
        "plugin.cpp",
        _expected_artifact_name(),
    }
    assert _expected_artifact_name() == "execution_plugin_gen20.so"
    # Published entries are owner-only, like every file jit._write_* writes.
    for published in entry.iterdir():
        assert stat.S_IMODE(published.stat().st_mode) == 0o600, published
    manifest = jit.validate_jit_manifest(entry, expected_key=result["cache_key"])
    assert manifest == result["manifest"]
    assert manifest["artifact"] == _expected_artifact_name()
    assert manifest["artifact"] == jit._artifact_filename(
        jit.versioned_jit_artifact_name(ARTIFACT_NAME, None)
    )


def test_stage_cache_manifest_matches_target_schema_and_validators(cache_root):
    result = _cpp_prepare(cache_root)
    entry = Path(result["entry_path"])
    manifest = result["manifest"]

    # Target manifests are exactly the twelve cache-identity fields.
    assert set(manifest) == jit._MANIFEST_FIELDS
    assert "provenance" not in manifest
    assert set(manifest["key_inputs"]) == jit._KEY_INPUT_FIELDS

    python_manifest = jit.validate_jit_manifest(entry, expected_key=result["cache_key"])
    native_manifest = symmetrix._codegen_validate_manifest(
        str(entry), expected_key=result["cache_key"]
    )
    assert python_manifest == native_manifest == manifest

    # Manifest bytes are json.dump(indent=2, sort_keys=True) + "\n".
    assert (entry / "manifest.json").read_bytes() == (
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )


def test_stage_cache_key_is_bare_sha_and_matches_python(cache_root):
    """Float identities feed cache keys; both languages must agree."""

    cpu = {"machine": "test-cpu", "mhz": 1234.5, "ratio": 0.1, "tiny": 1e-7}
    result = _cpp_prepare(cache_root, cpu=cpu)
    assert result["status"] == "built"
    assert HEX64.fullmatch(result["cache_key"])
    assert not result["cache_key"].startswith("sha256:")

    expected_key = jit.jit_cache_key(
        SOURCE,
        source_content_sha256=None,
        abi=ABI,
        build=BUILD,
        compiler=COMPILER,
        cpu=cpu,
        cxx_flags=(),
        artifact_name=ARTIFACT_NAME,
    )
    assert result["cache_key"] == expected_key
    assert (
        symmetrix._codegen_cache_key(
            SOURCE,
            source_content_sha256=None,
            abi=ABI,
            build=BUILD,
            compiler=COMPILER,
            cpu=cpu,
            cxx_flags=[],
            artifact_name=ARTIFACT_NAME,
        )
        == expected_key
    )
    assert Path(result["entry_path"]) == _entry(cache_root, expected_key)


def test_stage_cache_prepare_reuses_python_written_entry(cache_root):
    written = _py_prepare(cache_root)
    assert written.status == "built"

    result = _cpp_prepare(cache_root, artifact_bytes=b"other bytes\n")
    assert result["status"] == "cached"
    assert result["cache_key"] == written.cache_key
    assert Path(result["entry_path"]) == written.artifact_path.parent
    assert Path(result["artifact_path"]) == written.artifact_path
    assert result["manifest"] == written.manifest
    assert Path(result["artifact_path"]).read_bytes() == (b"python artifact payload\n")


def test_python_reuses_native_written_entry(cache_root):
    built = _cpp_prepare(cache_root)
    reused = _py_prepare(cache_root)
    assert reused.status == "cached"
    assert reused.cache_key == built["cache_key"]
    assert (reused.artifact_path, reused.manifest_path) == (
        Path(built["artifact_path"]),
        Path(built["manifest_path"]),
    )
    assert dict(reused.manifest) == built["manifest"]


def test_stage_cache_prepare_quarantines_digest_mismatch(cache_root):
    first = _cpp_prepare(cache_root, artifact_bytes=b"payload-a\n")
    entry = Path(first["entry_path"])
    (entry / _expected_artifact_name()).write_bytes(b"payload-corrupted\n")

    second = _cpp_prepare(cache_root, artifact_bytes=b"payload-b\n")
    assert second["status"] == "built"
    assert second["diagnostics"][:2] == [
        "invalid cached JIT entry: JIT cached artifact digest does not match",
        "invalid locked JIT cache entry: JIT cached artifact digest does not match",
    ]
    quarantine_notes = [
        note
        for note in second["diagnostics"]
        if note.startswith("quarantined invalid JIT cache entry at ")
    ]
    assert len(quarantine_notes) == 1
    assert quarantine_notes[0].startswith(
        f"quarantined invalid JIT cache entry at {cache_root}/.invalid/"
        f"{first['cache_key']}-"
    )
    # A successful publication removes the quarantined evidence; the .invalid
    # root stays behind, empty.
    invalid = cache_root / ".invalid"
    assert invalid.is_dir()
    assert [path for path in invalid.iterdir()] == []
    assert (entry / _expected_artifact_name()).read_bytes() == b"payload-b\n"
    jit.validate_jit_manifest(entry, expected_key=first["cache_key"])
    assert [path for path in (cache_root / ".staging").iterdir()] == []


def test_stage_cache_generation_mismatch_publishes_nothing(cache_root):
    """A disagreeing generation constant must not reach the cache."""

    result = _cpp_prepare(cache_root, expected_generation_version=19)
    assert result["status"] == "fallback"
    assert result["diagnostics"][-1] == (
        "JitError: JIT generation mismatch: the caller requires generation 19 "
        "but this native build publishes generation 20"
    )
    assert result["reason"] == (
        "JIT generation mismatch: the caller requires generation 19 but this "
        "native build publishes generation 20"
    )
    assert result["entry_path"] is None
    artifacts = cache_root / "artifacts"
    assert not artifacts.exists() or [path for path in artifacts.iterdir()] == []
    staging = cache_root / ".staging"
    assert not staging.exists() or [path for path in staging.iterdir()] == []


def test_stage_cache_does_not_reuse_an_entry_under_a_mismatched_generation(
    cache_root,
):
    """A stale-generation caller must not read or extend a generation-20 entry."""

    built = _cpp_prepare(cache_root)
    result = _cpp_prepare(cache_root, expected_generation_version=17)
    assert result["status"] == "fallback"
    assert "JIT generation mismatch" in result["reason"]
    assert "generation 17" in result["reason"]
    # The published entry is untouched: no reuse, no quarantine, no rebuild.
    entry = Path(built["entry_path"])
    assert entry.is_dir()
    assert (
        jit.validate_jit_manifest(entry, expected_key=built["cache_key"])
        == built["manifest"]
    )
    invalid = cache_root / ".invalid"
    assert not invalid.exists() or [path for path in invalid.iterdir()] == []


def test_stage_cache_lock_probe_interoperates_with_python_flock(cache_root):
    key = "c" * 64
    lock_path = cache_root / "locks" / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    owner = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "created_at": time.time(),
        "token": uuid.uuid4().hex,
    }
    stream = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        stream.truncate()
        json.dump(owner, stream)
        stream.flush()
        os.fsync(stream.fileno())

        blocked = symmetrix._stage_cache_lock_probe(
            str(cache_root), key, timeout=0.3, stale_lock_age=600.0
        )
        assert blocked["acquired"] is False
        assert blocked["error"].startswith(
            "JitLockTimeout: timed out waiting for Execution JIT cache lock "
            f"(pid={os.getpid()} host={socket.gethostname()} "
            f"created_at={owner['created_at']})"
        )
    finally:
        stream.close()

    released = symmetrix._stage_cache_lock_probe(
        str(cache_root), key, timeout=5.0, stale_lock_age=600.0
    )
    assert released["acquired"] is True
    assert released["error"] == ""
    # Release truncates the owner before unlocking.
    assert lock_path.read_text(encoding="utf-8") == ""


def test_rename_failure_classification_matches_publication_contract():
    recoverable = [errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP]
    for error in recoverable:
        report = symmetrix._stage_cache_rename_failure(error)
        assert report["kind"] == "unsupported-recoverable", (error, report)
        assert report["lock_fallback_supported"] is True
        assert report["message"] == (
            "the JIT cache filesystem does not support atomic no-replace rename"
        )
    permanent = symmetrix._stage_cache_rename_failure(errno.EXDEV)
    assert permanent == {
        "kind": "unsupported-permanent",
        "message": (
            "JIT staging and artifact directories are on different filesystems"
        ),
        "lock_fallback_supported": False,
    }
    assert symmetrix._stage_cache_rename_failure(errno.EEXIST)["kind"] == "exists"
    assert symmetrix._stage_cache_rename_failure(errno.EPERM)["kind"] == "failed"


def test_publication_action_matrix_prefers_lock_fallback_only_when_allowed():
    assert (
        symmetrix._stage_cache_publication_action("lock-fallback", True) == "fallback"
    )
    assert (
        symmetrix._stage_cache_publication_action("atomic", True)
        == "refuse-with-lock-fallback-hint"
    )
    assert symmetrix._stage_cache_publication_action("lock-fallback", False) == "refuse"
    assert symmetrix._stage_cache_publication_action("atomic", False) == "refuse"


def test_atomic_mode_refuses_recoverable_rename_failure(cache_root, monkeypatch):
    monkeypatch.setenv("SYMMETRIX_JIT_TEST_RENAME_FAILURE", str(errno.ENOSYS))
    result = _cpp_prepare(cache_root)
    assert result["status"] == "fallback"
    assert result["reason"] == (
        "the JIT cache filesystem does not support atomic no-replace rename; "
        "use a node-local cache or set SYMMETRIX_JIT_PUBLISH=lock-fallback to "
        "opt into non-atomic publication with a small cross-process race window"
    )
    assert result["diagnostics"][-1].startswith("JitPublicationUnsupported: ")
    artifacts = cache_root / "artifacts"
    assert not artifacts.exists() or [path for path in artifacts.iterdir()] == []


def test_lock_fallback_mode_publishes_after_recoverable_failure(
    cache_root, monkeypatch
):
    monkeypatch.setenv("SYMMETRIX_JIT_TEST_RENAME_FAILURE", str(errno.ENOTSUP))
    monkeypatch.setenv("SYMMETRIX_JIT_PUBLISH", "lock-fallback")
    result = _cpp_prepare(cache_root)
    assert result["status"] == "built", result["diagnostics"]
    assert any(
        note.startswith(
            "non-atomic publication (lock-fallback): the JIT cache filesystem "
            "does not support atomic no-replace rename; ordinary rename has a "
            "small cross-process race window"
        )
        for note in result["diagnostics"]
    )
    jit.validate_jit_manifest(
        Path(result["entry_path"]), expected_key=result["cache_key"]
    )


def test_permanent_rename_failure_refuses_in_lock_fallback_mode(
    cache_root, monkeypatch
):
    monkeypatch.setenv("SYMMETRIX_JIT_TEST_RENAME_FAILURE", str(errno.EXDEV))
    monkeypatch.setenv("SYMMETRIX_JIT_PUBLISH", "lock-fallback")
    result = _cpp_prepare(cache_root)
    assert result["status"] == "fallback"
    assert result["reason"] == (
        "JIT staging and artifact directories are on different filesystems"
    )
    assert not (cache_root / "artifacts").exists() or not list(
        (cache_root / "artifacts").iterdir()
    )


def test_invalid_publication_mode_fails_before_publication(cache_root, monkeypatch):
    monkeypatch.setenv("SYMMETRIX_JIT_PUBLISH", "eventual")
    result = _cpp_prepare(cache_root)
    assert result["status"] == "fallback"
    assert result["reason"] == (
        "SYMMETRIX_JIT_PUBLISH must be 'atomic' or 'lock-fallback'"
    )
    assert result["diagnostics"][-1].startswith("ValueError: ")


def test_stage_cache_prepare_validates_arguments_like_python(cache_root):
    negative = _cpp_prepare(cache_root, lock_timeout=-1.0)
    assert negative["status"] == "fallback"
    assert negative["reason"] == "lock_timeout must be nonnegative"
    assert negative["diagnostics"][-1].startswith("ValueError: ")

    zero_stale = _cpp_prepare(cache_root, stale_lock_age=0.0)
    assert zero_stale["reason"] == "stale_lock_age must be positive"

    # Python parity for the same corner.
    python_fallback = jit._prepare_compiled_artifact(
        SOURCE,
        source_content_sha256=None,
        abi=ABI,
        configure=_py_configure(b"bytes"),
        cache_root=cache_root,
        artifact_name=ARTIFACT_NAME,
        lock_timeout=-1.0,
        stale_lock_age=600.0,
        compile_timeout=30.0,
        show_progress=False,
    )
    assert python_fallback.status == "fallback"
    assert python_fallback.reason == "lock_timeout must be nonnegative"


def test_stage_cache_rejects_unsafe_cache_root(cache_root):
    """Target trust: a group/other-writable root is not reusable."""

    cache_root.chmod(0o777)
    try:
        result = _cpp_prepare(cache_root)
        assert result["status"] == "fallback"
        assert "is writable by group or other" in result["reason"]
        assert result["diagnostics"][-1].startswith("JitError: ")

        # Python's own arm reports the same rejection through the same
        # fallback shape.
        python_result = jit._prepare_compiled_artifact(
            SOURCE,
            source_content_sha256=None,
            abi=ABI,
            configure=_py_configure(b"bytes"),
            cache_root=cache_root,
            artifact_name=ARTIFACT_NAME,
            lock_timeout=30.0,
            stale_lock_age=600.0,
            compile_timeout=30.0,
            show_progress=False,
        )
    finally:
        cache_root.chmod(0o700)
    assert python_result.status == "fallback"
    assert "is writable by group or other" in python_result.reason


# ---------------------------------------------------------------------------
# Source-keyed per-stage cache (M7-A Task 1)
# ---------------------------------------------------------------------------

SRC_BEGIN = "// SYMMETRIX_STAGE_METADATA_BEGIN"
SRC_END = "// SYMMETRIX_STAGE_METADATA_END"
SRC_FORMAT = "symmetrix-stage-source-manifest/1"
SRC_SEMANTIC = (
    "// source-keyed stage probe\n"
    'extern "C" int symmetrix_stage_probe_v1() { return 7; }\n'
)


def _source_prepare(
    root, source, artifact_bytes=b"source artifact payload\n", **kwargs
):
    arguments = {
        "cache_root": str(root),
        "source": source,
        "artifact_bytes": artifact_bytes,
        "artifact_name": "stage_artifact",
        "artifact_suffix": ".so",
        "compiler_command": ["test-c++"],
        "compiler_options": ["-O3"],
        "compiler_label": "JIT",
        "provenance": {"stage": "readout", "variant": "baseline"},
        "source_name": "plugin.cpp",
        "lock_timeout": 30.0,
        "stale_lock_age": 600.0,
        "expected_generation_version": jit.JIT_GENERATION_VERSION,
    }
    arguments.update(kwargs)
    return symmetrix._stage_source_cache_prepare(**arguments)


def _source_probe(root, source, **kwargs):
    return symmetrix._stage_source_cache_probe(
        str(root),
        source,
        lock_timeout=kwargs.pop("lock_timeout", 30.0),
        stale_lock_age=kwargs.pop("stale_lock_age", 600.0),
        expected_generation_version=kwargs.pop(
            "expected_generation_version", jit.JIT_GENERATION_VERSION
        ),
        **kwargs,
    )


def _full_source(metadata=None):
    return symmetrix._stage_append_metadata(
        SRC_SEMANTIC,
        metadata or {"package_version": "0.2.0", "compiler": "clang 22"},
        "host",
    )


def _source_entry(root, stage_key):
    return root / "artifacts" / stage_key


def test_source_cache_publishes_hash_addressed_entry_with_source_manifest(cache_root):
    full = _full_source()
    identity = symmetrix._stage_source_identity(full)
    result = _source_prepare(cache_root, full)
    assert result["status"] == "built"
    entry = Path(result["entry_path"])
    assert entry == _source_entry(cache_root, identity["stage_key"])
    assert {path.name for path in entry.iterdir()} == {
        "manifest.json",
        "plugin.cpp",
        "stage_artifact.so",
    }
    for published in entry.iterdir():
        assert stat.S_IMODE(published.stat().st_mode) == 0o600, published

    # Local entries retain the complete generated source (metadata included).
    assert (entry / "plugin.cpp").read_text(encoding="utf-8") == full

    manifest = result["manifest"]
    assert manifest["format"] == SRC_FORMAT
    assert set(manifest) == {
        "format",
        "source_name",
        "source_identity",
        "artifact",
        "compiler_command",
        "compiler_options",
        "provenance",
    }
    assert set(manifest["source_identity"]) == {
        "stage_key",
        "semantic_size",
        "full_sha256",
    }
    assert manifest["source_identity"] == identity
    assert manifest["artifact"] == {
        "name": "stage_artifact.so",
        "sha256": jit._sha256_bytes(b"source artifact payload\n")
        if hasattr(jit, "_sha256_bytes")
        else hashlib.sha256(b"source artifact payload\n").hexdigest(),
        "size": len(b"source artifact payload\n"),
    }
    assert manifest["provenance"] == {
        "stage": "readout",
        "variant": "baseline",
    }
    # No request/bundle key or key inputs survive in a source-keyed record.
    assert "cache_key" not in manifest
    assert "key_inputs" not in manifest
    assert "request_sha256" not in manifest

    # Manifest bytes are json.dump(indent=2, sort_keys=True) + "\n".
    assert (entry / "manifest.json").read_bytes() == (
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    )


def test_source_cache_probe_reuses_without_a_bundle_record(cache_root):
    first = _source_prepare(cache_root, _full_source())
    assert first["status"] == "built"
    entry = Path(first["entry_path"])

    # The probe needs only the generated source: no bundle manifest, no
    # request, no model path, and no artifact bytes.
    probed = _source_probe(cache_root, _full_source())
    assert probed is not None
    assert probed["status"] == "cached"
    assert Path(probed["entry_path"]) == entry
    assert Path(probed["artifact_path"]) == entry / "stage_artifact.so"
    assert probed["manifest"] == first["manifest"]

    # The cache root holds per-stage entries only; no bundle manifest/key.
    top_level = {path.name for path in cache_root.iterdir()}
    assert "manifest.json" not in top_level
    assert top_level <= {"artifacts", "locks", ".staging", ".invalid"}


def test_source_cache_metadata_only_change_reuses_the_older_entry(cache_root):
    first_full = _full_source({"package_version": "0.2.0"})
    second_full = _full_source(
        {"package_version": "9.9.9", "compilation_date": "2030-01-01"}
    )
    first_identity = symmetrix._stage_source_identity(first_full)
    second_identity = symmetrix._stage_source_identity(second_full)
    assert first_identity["stage_key"] == second_identity["stage_key"]
    assert first_identity["full_sha256"] != second_identity["full_sha256"]

    built = _source_prepare(cache_root, first_full, b"first artifact\n")
    reused = _source_prepare(cache_root, second_full, b"second artifact\n")
    assert reused["status"] == "cached"
    assert reused["stage_key"] == built["stage_key"]
    assert Path(reused["artifact_path"]).read_bytes() == b"first artifact\n"
    # The stored source is the first full source; semantic identity is equal.
    stored = Path(built["entry_path"]) / "plugin.cpp"
    assert stored.read_text(encoding="utf-8") == first_full


def test_source_cache_probe_misses_for_different_semantic_source(cache_root):
    _source_prepare(cache_root, _full_source())
    changed = _full_source().replace("return 7", "return 8")
    assert _source_probe(cache_root, changed) is None


def test_source_cache_rejects_tampered_source(cache_root):
    first = _source_prepare(cache_root, _full_source(), b"artifact-a\n")
    entry = Path(first["entry_path"])
    (entry / "plugin.cpp").write_text(
        _full_source().replace("return 7", "return 8"), encoding="utf-8"
    )
    assert _source_probe(cache_root, _full_source()) is None

    second = _source_prepare(cache_root, _full_source(), b"artifact-b\n")
    assert second["status"] == "built", second["diagnostics"]
    assert any("invalid cached JIT entry" in note for note in second["diagnostics"])
    assert (entry / "plugin.cpp").read_text(encoding="utf-8") == _full_source()
    assert (entry / "stage_artifact.so").read_bytes() == b"artifact-b\n"


def test_source_cache_rejects_tampered_artifact(cache_root):
    first = _source_prepare(cache_root, _full_source(), b"artifact-a\n")
    entry = Path(first["entry_path"])
    (entry / "stage_artifact.so").write_bytes(b"tampered artifact\n")
    assert _source_probe(cache_root, _full_source()) is None

    second = _source_prepare(cache_root, _full_source(), b"artifact-b\n")
    assert second["status"] == "built", second["diagnostics"]
    assert any("invalid cached JIT entry" in note for note in second["diagnostics"])
    assert (entry / "stage_artifact.so").read_bytes() == b"artifact-b\n"


def test_source_cache_rejects_manifest_source_identity_mismatch(cache_root):
    first = _source_prepare(cache_root, _full_source())
    entry = Path(first["entry_path"])
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    manifest["source_identity"]["stage_key"] = "f" * 64
    (entry / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert _source_probe(cache_root, _full_source()) is None


def test_source_cache_rejects_missing_source_or_artifact(cache_root):
    first = _source_prepare(cache_root, _full_source())
    entry = Path(first["entry_path"])
    (entry / "plugin.cpp").unlink()
    assert _source_probe(cache_root, _full_source()) is None

    second = _source_prepare(cache_root, _full_source())
    entry = Path(second["entry_path"])
    (entry / "stage_artifact.so").unlink()
    assert _source_probe(cache_root, _full_source()) is None


def test_source_cache_rejects_stale_request_keyed_entry(cache_root):
    identity = symmetrix._stage_source_identity(_full_source())
    entry = _source_entry(cache_root, identity["stage_key"])
    entry.parent.mkdir(mode=0o700)
    entry.mkdir(mode=0o700)
    (entry / "plugin.cpp").write_text(_full_source(), encoding="utf-8")
    (entry / "stage_artifact.so").write_bytes(b"artifact\n")
    (entry / "manifest.json").write_text(
        json.dumps(
            {
                "schema": jit.MANIFEST_SCHEMA,
                "version": jit.SCHEMA_VERSION,
                "cache_key": identity["stage_key"],
                "source": "plugin.cpp",
                "artifact": "stage_artifact.so",
                "artifact_sha256": hashlib.sha256(b"artifact\n").hexdigest(),
                "artifact_size": len(b"artifact\n"),
            }
        ),
        encoding="utf-8",
    )
    assert _source_probe(cache_root, _full_source()) is None


def test_source_cache_generation_mismatch_publishes_nothing(cache_root):
    result = _source_prepare(cache_root, _full_source(), expected_generation_version=19)
    assert result["status"] == "fallback"
    assert "JIT generation mismatch" in result["reason"]
    artifacts = cache_root / "artifacts"
    assert not artifacts.exists() or [path for path in artifacts.iterdir()] == []


def test_source_cache_rejects_unsafe_cache_root(cache_root):
    cache_root.chmod(0o777)
    try:
        result = _source_prepare(cache_root, _full_source())
    finally:
        cache_root.chmod(0o700)
    assert result["status"] == "fallback"
    assert "is writable by group or other" in result["reason"]


def test_source_cache_entries_resolve_independently(cache_root):
    sources = [
        _full_source({"package_version": "0.2.0"}),
        symmetrix._stage_append_metadata(
            SRC_SEMANTIC + "// second stage\n",
            {"package_version": "0.2.0"},
            "host",
        ),
    ]
    built = [_source_prepare(cache_root, source) for source in sources]
    assert [record["status"] for record in built] == ["built", "built"]
    keys = [record["stage_key"] for record in built]
    assert len(set(keys)) == 2
    for source, key in zip(sources, keys):
        probed = _source_probe(cache_root, source)
        assert probed is not None
        assert probed["stage_key"] == key
    # Each entry is hash-addressed and self-contained; no ordering record is
    # needed to resolve an individual stage.
    assert {path.name for path in (cache_root / "artifacts").iterdir()} == set(keys)


def test_loader_admission_rejects_retained_source_tamper(cache_root):
    full = _full_source()
    built = _source_prepare(cache_root, full)
    entry = Path(built["entry_path"])

    admitted = symmetrix._stage_source_entry_validate(entry, built["stage_key"])
    assert admitted["stage_key"] == built["stage_key"]
    assert Path(admitted["artifact_path"]) == entry / "stage_artifact.so"

    (entry / "plugin.cpp").write_text(
        full.replace("return 7", "return 8"), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="stored source|identity"):
        symmetrix._stage_source_entry_validate(entry, built["stage_key"])


def test_source_cache_rejects_empty_artifact_even_with_matching_digest(cache_root):
    built = _source_prepare(cache_root, _full_source(), b"artifact\n")
    entry = Path(built["entry_path"])
    artifact = entry / "stage_artifact.so"
    artifact.write_bytes(b"")
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact"]["size"] = 0
    manifest["artifact"]["sha256"] = hashlib.sha256(b"").hexdigest()
    (entry / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert _source_probe(cache_root, _full_source()) is None
    with pytest.raises(RuntimeError, match="positive|size"):
        symmetrix._stage_source_entry_validate(entry, built["stage_key"])


def test_source_cache_rejects_symlinked_source_or_artifact(cache_root):
    built = _source_prepare(cache_root, _full_source(), b"artifact\n")
    entry = Path(built["entry_path"])
    original = entry / "stage_artifact.so"
    target = cache_root / "artifact-target.bin"
    target.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(target)
    assert _source_probe(cache_root, _full_source()) is None
    with pytest.raises(RuntimeError, match="symlink"):
        symmetrix._stage_source_entry_validate(entry, built["stage_key"])

    original.unlink()
    original.write_bytes(b"artifact\n")
    source = entry / "plugin.cpp"
    source_target = cache_root / "source-target.cpp"
    source_target.write_text(_full_source(), encoding="utf-8")
    source.unlink()
    source.symlink_to(source_target)
    assert _source_probe(cache_root, _full_source()) is None
    with pytest.raises(RuntimeError, match="symlink"):
        symmetrix._stage_source_entry_validate(entry, built["stage_key"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_name", ".."),
        ("source_name", "nested/plugin.cpp"),
        ("artifact", ".."),
        ("artifact", "nested/stage_artifact.so"),
    ],
)
def test_source_cache_rejects_special_path_components(cache_root, field, value):
    built = _source_prepare(cache_root, _full_source())
    entry = Path(built["entry_path"])
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    if field == "source_name":
        manifest["source_name"] = value
    else:
        manifest["artifact"]["name"] = value
    (entry / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert _source_probe(cache_root, _full_source()) is None
    with pytest.raises(RuntimeError, match="plain file name|artifact name"):
        symmetrix._stage_source_entry_validate(entry, built["stage_key"])


def test_source_cache_removes_abandoned_staging_for_its_own_key(cache_root):
    """Crash leftovers are cleaned for one key without touching live/foreign work."""

    full = _full_source()
    key = symmetrix._stage_source_identity(full)["stage_key"]
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname()) or "host"
    staging = cache_root / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    abandoned = staging / f".{key[:16]}-{host}-99999999-{'a' * 32}"
    abandoned.mkdir(mode=0o700)
    (abandoned / "plugin.cpp").write_text("partial source", encoding="utf-8")
    live = staging / f".{key[:16]}-{host}-{os.getpid()}-{'b' * 32}"
    live.mkdir(mode=0o700)
    other_key = hashlib.sha256(b"another stage").hexdigest()
    foreign = staging / f".{other_key[:16]}-{host}-99999999-{'c' * 32}"
    foreign.mkdir(mode=0o700)

    result = _source_prepare(cache_root, full)
    assert result["status"] == "built", result["diagnostics"]
    assert not abandoned.exists()
    assert live.is_dir()
    assert foreign.is_dir()
    assert any(
        "removed abandoned JIT staging directory" in line
        for line in result["diagnostics"]
    )


def _source_prepare_process(arguments):
    root, source, payload = arguments
    return symmetrix._stage_source_cache_prepare(
        cache_root=root,
        source=source,
        artifact_bytes=payload,
        artifact_name="stage_artifact",
        artifact_suffix=".so",
        compiler_command=["test-c++"],
        compiler_options=["-O3"],
        compiler_label="JIT",
        provenance={"stage": "readout"},
        source_name="plugin.cpp",
        lock_timeout=30.0,
        stale_lock_age=600.0,
        expected_generation_version=jit.JIT_GENERATION_VERSION,
    )["status"]


def test_source_cache_concurrent_processes_publish_once(cache_root):
    """Independent processes publish one no-replace entry for one stage key."""

    full = _full_source()
    payloads = [f"process artifact {index}\n".encode() for index in range(4)]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        statuses = list(
            pool.map(
                _source_prepare_process,
                [(str(cache_root), full, payload) for payload in payloads],
            )
        )
    assert statuses.count("built") == 1, statuses
    assert statuses.count("cached") == 3, statuses
    probed = _source_probe(cache_root, full)
    assert probed is not None
    assert probed["status"] == "cached"
    artifact = Path(probed["artifact_path"]).read_bytes()
    assert artifact in payloads
    assert not [path for path in (cache_root / ".staging").iterdir() if path.is_dir()]
