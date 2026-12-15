"""Source-free installed entries verify the MH0 access contract.

The semantic stage key hashes only the generated body, so an access-table
change that does not alter the emitted body (a field kind, alias, atomic or
nonzero flag) keeps every stage key identical. An installed source-free entry
therefore records its stage access contract digest in the per-stage manifest,
and admission refuses an entry whose recorded contract is missing or differs
from the resolved stage's access contract. The local-cache path keeps its
existing provenance-based access validation, and no stage key moves.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import shutil
import struct
import sys
from pathlib import Path

import pytest

import symmetrix
from symmetrix import jit
from symmetrix import symmetrix as native
from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS, STAGE_ORDER

TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))

from test_cpp_stage_prepare import _scheduler_options  # noqa: E402
from test_foundation_pipeline_stages import _compact_model  # noqa: E402
from test_mh0_stage_registry import MPA_INPUT, _policy  # noqa: E402

# Host keys use the same explicit portable policy for both model fixtures.
# The stage fingerprints were pinned at 19a612ef.
COMPACT_STAGE_KEYS = {
    "r0_forward": "b48dd56b8232b937ea51023e1b61dace80aff3267d33874a46476caf2c89a6fc",
    "m0_forward": "c5aa4c82bcb8785a567a9f743eb0c67b2fb693be92ae8fea0614f457819168c3",
    "r1_forward": "bd36b4356b3bfb26fe27c10322bc153d8ccaae95fde9caa4e51fcf31097e8980",
    "m1_forward": "e09760c1593a1caeb8b43835c25d166fbd12e7c38a964499dd25a4e993aa69a8",
    "readout": "87bcaab5ac7e3274dc06bcd5e73bf53dee9f7f4f8e7a8dad2cf3844199d7ab1a",
    "m1_reverse": "b2265e3f924cbb8eb29f19f54431b0a1b708d0fc03279bccaa180c34a43b6c11",
    "r1_reverse": "068d360fe97f39e7743c12d85eb7995360d80000d9aeb1e3070ebde27eb8de03",
    "m0_reverse": "1c0e3a95531d7309a35683b0da4f674c333a73c224ffaa4260c76a939a152372",
    "r0_reverse": "09e1be7b0a54e2cb8e857b48b7694d7289671753187c5e31f3466ba44744f17c",
}
COMPACT_FINGERPRINTS = {
    "r0_forward": "1d9355c27861b2115fc90bf7fef2f3eae4bcbe7a9659a019f2aa9ba443078bdc",
    "m0_forward": "1e184a481edcf40fe6a31ed84fcfdd4c873cb0ec54881385c5c3e388e66df35d",
    "r1_forward": "bd5339758a484aeb38be6a84dcb22adaaef269eec44232e4174f6b143ea2e37b",
    "m1_forward": "201d2a19a7fc7a4b7b9de463aeef73b72cea41a18375a427b9b4c02a2aaddc49",
    "readout": "248ed759e7a0ba83caaa6c58b54a71550424199b23b90f07ed05e942aaf968ee",
    "m1_reverse": "b74731c226a88bb905b81b29b60b5490cc2f1587dedc0814d6ad19f378148547",
    "r1_reverse": "ad8187c8e1ccbad140959024f2a3504c721a2557b4ee0b5d50321594b9eedd40",
    "m0_reverse": "5502fae0ba732846cab0716f0851864fe994843fcc0e4a21ab2af50233fa8cb7",
    "r0_reverse": "470db49592ae2b898d359cc399e06c631ffec6e51cddf56530f0dcda6480389e",
}
MPA_STAGE_KEYS = {
    "r0_forward": COMPACT_STAGE_KEYS["r0_forward"],
    "m0_forward": "25dfe12019efb85e0d5efbf999c7c78861a74aeb01cc363bca7a9e42b872e451",
    "r1_forward": "8cecfc0463a8d14bc530ebe7245e4a4739ad9d8236b24daf50d25ff30422df8d",
    "m1_forward": "adf415e7d94fc253cdc44e46c5ddfab78c9b232ad03d694335aea7fd8874a8da",
    "readout": COMPACT_STAGE_KEYS["readout"],
    "m1_reverse": "59f0783bcaa67e02b75519cf014b54a744a3aa85a7be0f356e6af4c29c4fd53c",
    "r1_reverse": "ed1915b2fd28e7cf8c388086909e14e239991cbbb95ffb1835230e77368e0114",
    "m0_reverse": "cadc88e17519e53d5b32e8dc2735433c500ffd3c080f090859795462eb3d9aac",
    "r0_reverse": COMPACT_STAGE_KEYS["r0_reverse"],
}
MPA_FINGERPRINTS = {
    "r0_forward": COMPACT_FINGERPRINTS["r0_forward"],
    "m0_forward": "c56f3734ff83e9181acf8eb5b0fa3fc1ad106d522d274a6a66325c41284cc138",
    "r1_forward": "dadbb9b1f506c6523054a3f9c85cfa03e6e666f60494913cab8c4021a3348cb4",
    "m1_forward": "c95c832670be65f582fdf599206cde0227c5072193667e239558915ae74c4a07",
    "readout": COMPACT_FINGERPRINTS["readout"],
    "m1_reverse": "4b496951b8498bf047e787a9464565a1961803172e73b097e3046d07a419d620",
    "r1_reverse": "88b4caf4820e1f44a0687d7d485058f782791f8107d075afc316b0fee0aae1ac",
    "m0_reverse": "828b8ddc8a56c3a748b9da1185e321d0c4af3fac2188749d2e4a767458ca2cac",
    "r0_reverse": COMPACT_FINGERPRINTS["r0_reverse"],
}


def _require_host_stage_environment():
    if not hasattr(native, "MACEKokkosFloat"):
        pytest.skip("requires the native Kokkos evaluator")
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    if native._kokkos_default_execution_space() not in {"OpenMP", "Serial"}:
        pytest.skip("source-free host stage admission requires a host backend")
    if shutil.which("c++") is None:
        pytest.skip("compiling the host stages needs a host C++ compiler")


def _fresh_evaluator(model_path):
    evaluator = native.MACEKokkosFloat(str(model_path))
    evaluator._set_direct_foundation(True)
    evaluator._set_direct_foundation_pipeline(True)
    return evaluator


def _canonical_access(access):
    return json.dumps(access, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _alternate_access(access_text):
    """One valid access-table change that leaves every emitted body alone."""

    access = json.loads(access_text)
    field = next(iter(access))
    access[field]["atomic"] = not access[field].get("atomic", False)
    mutated = _canonical_access(access)
    assert mutated != access_text
    return mutated, hashlib.sha256(mutated.encode("ascii")).hexdigest()


def _write_manifest(path, manifest):
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="module")
def installed_mh0_package(tmp_path_factory):
    """One real MH0 stage set compiled locally and relocated as a package."""

    _require_host_stage_environment()
    root = tmp_path_factory.mktemp("mh0-source-free-access")
    model = _compact_model()
    model_path = root / "model.json"
    model_path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    evaluator = native.MACEKokkosFloat(str(model_path))
    try:
        registry = load_foundation_stage_registry(None)
        policy = _policy(model, registry, target="host", variants=HOST_STAGE_VARIANTS)
        policy["model_file_sha256"] = evaluator._model_file_sha256()
        policy["native_source_content_sha256"] = (
            evaluator._native_source_content_sha256()
        )
        resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    finally:
        del evaluator

    cache = root / "cache"
    cache.mkdir(mode=0o700)
    cold = symmetrix._prepare_stage_set(
        resolution,
        _scheduler_options(
            policy, cache, stage_jobs=4, extra={"compile_on_miss": True}
        ),
    )
    assert cold["status"] == "ready", cold.get("diagnostics")
    assert cold["compiled"] == len(STAGE_ORDER)

    package = root / "package"
    package.mkdir(mode=0o700)
    for outcome in cold["outcomes"]:
        record = outcome["record"]
        entry = Path(record["entry_path"])
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        destination = package / record["stage_key"]
        destination.mkdir()
        shutil.copy2(entry / "manifest.json", destination / "manifest.json")
        artifact = manifest["artifact"]["name"]
        shutil.copy2(entry / artifact, destination / artifact)

    empty_cache = root / "empty-cache"
    empty_cache.mkdir(mode=0o700)
    options = _scheduler_options(
        policy,
        empty_cache,
        stage_jobs=0,
        extra={"package_roots": [str(package)], "compile_on_miss": False},
    )
    warm = symmetrix._prepare_stage_set(resolution, options)
    assert warm["status"] == "ready", warm.get("diagnostics")
    assert warm["report"]["package_hits"] == len(STAGE_ORDER)
    assert all(outcome["source_free"] for outcome in warm["outcomes"])
    return {
        "model_path": model_path,
        "policy": policy,
        "resolution": resolution,
        "cache": cache,
        "package": package,
        "records": [outcome["record"] for outcome in warm["outcomes"]],
    }


def _relocated_package(fixture, destination):
    package = destination / "package"
    shutil.copytree(fixture["package"], package)
    records = []
    for record in fixture["records"]:
        updated = copy.deepcopy(record)
        entry = package / record["stage_key"]
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        updated["entry_path"] = str(entry)
        updated["path"] = str(entry / manifest["artifact"]["name"])
        records.append(updated)
    return package, records


def _load_source_free(fixture, records):
    evaluator = _fresh_evaluator(fixture["model_path"])
    try:
        evaluator._load_foundation_pipeline_bundle(records)
    finally:
        del evaluator


def test_installed_package_records_and_admits_unchanged_access_contract(
    installed_mh0_package,
):
    records = installed_mh0_package["records"]
    resolution_rows = {
        row["stage"]: row for row in installed_mh0_package["resolution"]["stages"]
    }
    for record in records:
        row = resolution_rows[record["stage"]]
        manifest = json.loads(
            (Path(record["entry_path"]) / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["access_sha256"] == row["access_sha256"]
        assert manifest["access_sha256"] == record["access_sha256"]
        assert (
            manifest["access_sha256"]
            == hashlib.sha256(row["access"].encode("ascii")).hexdigest()
        )
    _load_source_free(installed_mh0_package, records)


def test_source_free_admission_refuses_access_only_mutation(
    installed_mh0_package, tmp_path
):
    _, records = _relocated_package(installed_mh0_package, tmp_path)
    # Isolate the dedicated manifest record: without provenance access hints,
    # admission itself must compare the recorded contract to the resolved one.
    for record in records:
        manifest_path = Path(record["entry_path"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["provenance"].pop("access", None)
        manifest["provenance"].pop("access_sha256", None)
        _write_manifest(manifest_path, manifest)

    target = records[0]
    original = installed_mh0_package["records"][0]
    mutated_access, mutated_sha256 = _alternate_access(target["access"])
    target["access"] = mutated_access
    target["access_sha256"] = mutated_sha256
    assert target["stage_key"] == original["stage_key"]
    assert target["stage_fingerprint"] == original["stage_fingerprint"]
    assert target["access_sha256"] != original["access_sha256"]

    manifest = json.loads(
        (Path(target["entry_path"]) / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["access_sha256"] == original["access_sha256"]

    with pytest.raises(Exception, match="access contract"):
        _load_source_free(installed_mh0_package, records)


def test_source_free_admission_refuses_entry_without_access_contract(
    installed_mh0_package, tmp_path
):
    for keep_provenance in (True, False):
        _, records = _relocated_package(
            installed_mh0_package, tmp_path / f"keep-{keep_provenance}"
        )
        target = records[0]
        manifest_path = Path(target["entry_path"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("access_sha256", None)
        if not keep_provenance:
            manifest["provenance"].pop("access", None)
            manifest["provenance"].pop("access_sha256", None)
        _write_manifest(manifest_path, manifest)

        with pytest.raises(Exception, match="records no access contract"):
            _load_source_free(installed_mh0_package, records)


def test_local_cache_path_access_validation_is_unchanged(
    installed_mh0_package, tmp_path
):
    # A legacy local entry without the new top-level manifest field still
    # admits from the source-retaining cache.
    legacy_cache = tmp_path / "legacy-cache"
    shutil.copytree(installed_mh0_package["cache"], legacy_cache)
    for manifest_path in legacy_cache.rglob("manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("access_sha256", None)
        _write_manifest(manifest_path, manifest)
    options = _scheduler_options(
        installed_mh0_package["policy"],
        legacy_cache,
        stage_jobs=0,
        extra={"compile_on_miss": False},
    )
    admitted = symmetrix._prepare_stage_set(
        installed_mh0_package["resolution"], options
    )
    assert admitted["status"] == "ready", admitted.get("diagnostics")
    assert admitted["report"]["cache_hits"] == len(STAGE_ORDER)
    assert all(not outcome["source_free"] for outcome in admitted["outcomes"])

    # The local-cache path keeps validating the record's access declaration
    # against the resolved stage.
    broken_cache = tmp_path / "broken-cache"
    shutil.copytree(installed_mh0_package["cache"], broken_cache)
    first = installed_mh0_package["records"][0]
    entry = broken_cache / "targets" / "host" / "artifacts" / first["stage_key"]
    if not entry.is_dir():
        entry = next(
            path.parent
            for path in broken_cache.rglob("manifest.json")
            if path.parent.name == first["stage_key"]
        )
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutated_access, mutated_sha256 = _alternate_access(manifest["provenance"]["access"])
    manifest["provenance"]["access"] = mutated_access
    manifest["provenance"]["access_sha256"] = mutated_sha256
    _write_manifest(manifest_path, manifest)
    refused = symmetrix._prepare_stage_set(
        installed_mh0_package["resolution"],
        _scheduler_options(
            installed_mh0_package["policy"],
            broken_cache,
            stage_jobs=0,
            extra={"compile_on_miss": False},
        ),
    )
    assert refused["status"] == "failed"
    assert any(
        "access declaration does not match the resolved stage" in diagnostic
        for diagnostic in refused["diagnostics"]
    )


def test_installed_entry_schema_validates_optional_access_digest(tmp_path):
    from test_installed_stage_package import _entry

    root = tmp_path / "package"
    entry = _entry(root)
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(b"canonical-access-table").hexdigest()
    manifest["access_sha256"] = digest
    _write_manifest(manifest_path, manifest)
    admitted = native._stage_installed_entry_validate(str(entry), entry.name)
    assert admitted["manifest"]["access_sha256"] == digest

    manifest["access_sha256"] = "not-a-digest"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(Exception, match="access"):
        native._stage_installed_entry_validate(str(entry), entry.name)


def test_stage_package_schema_validates_optional_access_digest(tmp_path):
    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    stage_package = importlib.import_module("_symmetrix_build.stage_package")
    BuildError = importlib.import_module("_symmetrix_build.command").BuildError

    artifact = bytearray(512)
    artifact[0:4] = b"\x7fELF"
    artifact[4] = 2
    artifact[5] = 1
    artifact[6] = 1
    struct.pack_into("<H", artifact, 16, 3)
    struct.pack_into("<H", artifact, 18, 62)
    artifact = bytes(artifact)
    stage_key = hashlib.sha256(b"r1_forward").hexdigest()
    root = tmp_path / "package"
    entry = root / stage_key
    entry.mkdir(parents=True)
    (entry / "stage.so").write_bytes(artifact)
    manifest = {
        "format": "symmetrix-stage-source-manifest/1",
        "source_name": "plugin.cpp",
        "source_identity": {
            "stage_key": stage_key,
            "semantic_size": 11,
            "full_sha256": stage_key,
        },
        "artifact": {
            "name": "stage.so",
            "sha256": hashlib.sha256(artifact).hexdigest(),
            "size": len(artifact),
        },
        "compiler_command": [],
        "compiler_options": [],
        "provenance": {"stage": "r1_forward", "target": "host"},
    }
    digest = hashlib.sha256(b"canonical-access-table").hexdigest()
    manifest["access_sha256"] = digest
    _write_manifest(entry / "manifest.json", manifest)
    report = stage_package.validate_stage_package_root(root)
    assert report["artifact_count"] == 1

    manifest["access_sha256"] = "not-a-digest"
    _write_manifest(entry / "manifest.json", manifest)
    with pytest.raises(BuildError, match="access digest"):
        stage_package.validate_stage_package_root(root)


def _assert_reference_identities(model, fingerprints, stage_keys):
    registry = load_foundation_stage_registry(None)
    (host_policy,) = jit.host_policy_candidates(
        "portable", flags=("-ffast-math", "-march=x86-64-v3")
    )
    policy = _policy(
        model,
        registry,
        target="host",
        variants=HOST_STAGE_VARIANTS,
        host_policy=host_policy,
    )
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    identities = {
        row["stage"]: (row["stage_fingerprint"], row["stage_key"])
        for row in resolution["stages"]
    }
    assert set(identities) == set(STAGE_ORDER)
    for stage in STAGE_ORDER:
        fingerprint, stage_key = identities[stage]
        assert fingerprint == fingerprints[stage]
        assert stage_key == stage_keys[stage]


def test_compact_reference_mh0_stage_identities_are_unchanged():
    _assert_reference_identities(
        _compact_model(), COMPACT_FINGERPRINTS, COMPACT_STAGE_KEYS
    )


@pytest.mark.skipif(
    not MPA_INPUT.is_file(), reason="verified real MPA canonical input is absent"
)
def test_mpa_reference_mh0_stage_identities_are_unchanged():
    model = json.loads(MPA_INPUT.read_text(encoding="utf-8"))
    _assert_reference_identities(model, MPA_FINGERPRINTS, MPA_STAGE_KEYS)
