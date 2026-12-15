"""Native stage-source symbol and metadata contracts.

The generated stage source is the stage identity: semantic symbols carry no
publication metadata, exactly one excluded metadata block is appended, and
every semantic target/compile-policy input moves the key. The production
resolver publishes those source-keyed entries unchanged.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
import symmetrix


def _stage_request(*, target="host", abi="foundation-test", compile_identity=None):
    return {
        "pipeline": "mh0",
        "stage": "readout",
        "kind": "readout",
        "direction": "forward",
        "variant": "baseline",
        "artifact_id": "readout:baseline",
        "stage_fingerprint": "a" * 64,
        "target": target,
        "layout": "angular-slabs-v1",
        "abi": abi,
        "profile": "",
        "layer": 0,
        "stage_code": 0,
        "abi_version": 1,
        "entry_points": ["symmetrix_foundation_stage_launch_v1"],
        "topology": {"stage": "readout"},
        "launch": {},
        "sequence_version": "angular-slabs-v1",
        "compile_identity": compile_identity
        if compile_identity is not None
        else {
            "target": target,
            "abi": {"tag": abi, "version": 1},
            "precision": "float32",
            "jit_generation_version": 20,
            "host_policy": {"schema": "host-policy", "selected": "portable"},
            "cxx_flags": ["-O3", "-march=x86-64-v3"],
            "options": ["-std=c++20", "-O3", "-fPIC", "-shared"],
        },
    }


def _stage_source(request):
    symbols = symmetrix._stage_prepare_symbols(request)
    assert "SYMMETRIX_STAGE_METADATA_BEGIN" not in symbols
    assert "symmetrix_stage_metadata_v1" not in symbols
    metadata = {
        "package_version": "0.2.0",
        "source_revision": "c99778e1",
        "compilation_date": "2026-11-22",
    }
    return symbols, symmetrix._stage_append_metadata(
        symbols, metadata, request["target"]
    )


def test_stage_symbols_are_semantic_and_metadata_is_appended_once():
    """Stage symbols carry no metadata; one block is appended after them."""

    request = _stage_request()
    symbols, full = _stage_source(request)
    assert "symmetrix_stage_compile_identity_v1" in symbols
    assert "SYMMETRIX_STAGE_METADATA_BEGIN" not in symbols
    assert full.startswith(symbols)
    assert full.count("SYMMETRIX_STAGE_METADATA_BEGIN") == 1
    assert full.count("SYMMETRIX_STAGE_METADATA_END") == 1
    assert symmetrix._stage_source_semantic_source(full) == symbols
    assert (
        symmetrix._stage_source_identity(full)["stage_key"]
        == symmetrix._stage_source_identity(symbols)["stage_key"]
    )
    # The compile identity is semantic, not part of the excluded block.
    block = full.split("SYMMETRIX_STAGE_METADATA_BEGIN", 1)[1]
    assert "symmetrix_stage_compile_identity_v1" not in block


@pytest.mark.parametrize(
    "mutation",
    [
        ("target", "sm_120"),
        ("abi", "other-abi"),
        ("compile_identity", {"precision": "float64"}),
        ("compile_identity", {"jit_generation_version": 21}),
        ("compile_identity", {"host_policy": {"selected": "native"}}),
        ("compile_identity", {"cxx_flags": ["-O2", "-march=native"]}),
        ("compile_identity", {"options": ["-std=c++20", "-O0"]}),
        ("compile_identity", {"nvrtc_options": ["--use_fast_math"]}),
    ],
)
def test_semantic_target_policy_changes_the_stage_key(mutation):
    request = _stage_request()
    base_symbols, base_full = _stage_source(request)
    base_key = symmetrix._stage_source_identity(base_full)["stage_key"]

    field, value = mutation
    changed = copy.deepcopy(request)
    if field == "target":
        changed["target"] = value
        changed["compile_identity"]["target"] = value
    elif field == "abi":
        changed["abi"] = value
        changed["compile_identity"]["abi"] = {"tag": value, "version": 1}
    else:
        changed["compile_identity"].update(value)
    changed_symbols, changed_full = _stage_source(changed)

    assert "symmetrix_stage_compile_identity_v1" in changed_symbols
    assert changed_symbols != base_symbols
    changed_key = symmetrix._stage_source_identity(changed_full)["stage_key"]
    assert changed_key != base_key
    # The field that moved the key is not in the excluded metadata block.
    block = changed_full.split("SYMMETRIX_STAGE_METADATA_BEGIN", 1)[1]
    assert changed_symbols.count("SYMMETRIX_STAGE_METADATA_BEGIN") == 0
    assert "symmetrix_stage_compile_identity_v1" not in block


@pytest.mark.skipif(
    shutil.which("c++") is None,
    reason="compiling the nine host stages needs a host C++ compiler",
)
def test_production_stage_set_retains_one_metadata_block(tmp_path, monkeypatch):
    """The retained resolver publishes source-keyed per-stage records."""

    from symmetrix import foundation_pipeline_artifact as artifact
    from symmetrix.foundation_pipeline_artifact import resolve_foundation_stage_set
    from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
    from test_foundation_pipeline_stages import _compact_model

    # The compact fixture is a stage-shape model, not an exported checkpoint;
    # the model gate is not what this test pins.
    monkeypatch.setattr(artifact, "validate_foundation_pipeline_model", lambda m: None)
    monkeypatch.setattr(
        artifact, "validate_foundation_pipeline", lambda payload, model=None: payload
    )
    model = _compact_model()
    registry = load_foundation_stage_registry(None)
    selection = resolve_foundation_stage_set(
        None,
        model,
        variants=registry.HOST_STAGE_VARIANTS,
        cache_root=tmp_path / "cache",
        registry=registry,
        target="host",
        # The standalone resolve carries no evaluator, so the precision the
        # prepare engine knows must be named: the compact model's FP32 rows.
        precision="float32",
        compile_policy="prepare-on-miss",
    )
    assert selection["status"] == "ready", selection.get("reason")
    records = {
        outcome["stage"]: outcome["record"]
        for outcome in selection["lookup"]["outcomes"]
    }
    for stage in registry.STAGE_ORDER:
        record = records[stage]
        entry = Path(record["entry_path"])
        source = (entry / "plugin.cpp").read_text(encoding="utf-8")
        assert source.count("SYMMETRIX_STAGE_METADATA_BEGIN") == 1
        assert source.count("SYMMETRIX_STAGE_METADATA_END") == 1
        identity = symmetrix._stage_source_identity(source)
        assert identity["stage_key"] == record["stage_key"]
        assert identity["semantic_size"] == record["semantic_size"]
        assert identity["full_sha256"] == record["full_sha256"]
        manifest = json.loads((entry / "manifest.json").read_text())
        assert manifest["format"] == "symmetrix-stage-source-manifest/1"
        assert manifest["source_identity"] == identity
        assert "cache_key" not in manifest
        assert "key_inputs" not in manifest
