"""Native MH0 stage registry, admission, and shared-model resolution.

These tests pin the one-time native projection against the explicit full
request reference, the common StageCache manifest admission rules, and the
prepared-cache identity returned to the stage loader.
"""

from __future__ import annotations

import copy
import hashlib
import json
import resource
import shutil
from pathlib import Path

import pytest
import symmetrix
from symmetrix import jit
from symmetrix.foundation_pipeline_artifact import _canonical_fingerprint
from symmetrix.foundation_pipeline_source import load_foundation_stage_registry
from symmetrix.foundation_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    HOST_STAGE_VARIANTS,
    STAGE_ORDER,
)
from test_foundation_pipeline_stages import _compact_model

MPA_INPUT = (
    Path.home()
    / "tmp"
    / "m7a-source-jit"
    / "task2"
    / "inputs"
    / "mace-mpa-0-medium.json"
)
DEVICE_TARGET = {
    "available": True,
    "compute_capability": "12.0",
    "compute_capability_code": 120,
}


def _policy(
    model,
    registry,
    *,
    target,
    variants,
    edge_tile=64,
    profile="generic_abi3",
    host_policy=None,
):
    native = symmetrix
    build_base = dict(registry.STAGE_BUILD)
    if profile != "generic_abi3":
        build_base["profile"] = profile
    native_digest = jit.native_source_content_sha256(native)
    policy = {
        "target": target,
        "precision": "float32",
        "profile": profile,
        "edge_tile": edge_tile,
        "variants": dict(variants),
        "abi_header_path": str(
            Path(symmetrix.foundation_pipeline_artifact.__file__).with_name(
                "foundation_pipeline_abi.h"
            )
        ),
        "abi": dict(registry.STAGE_ABI),
        "build_base": build_base,
        "jit_generation_version": native._required_jit_generation_version(),
        "sequence_version": "angular-slabs-v1",
        "source_content_sha256": native_digest,
        "native_source_content_sha256": native_digest,
        "generator_closure_sha256": registry.generator_closure_sha256(),
        "git_provenance": registry.git_provenance(),
        "model_sha256": _canonical_fingerprint(model),
        "model_file_sha256": _canonical_fingerprint({"model_file": model}),
    }
    if target == "host":
        if host_policy is None:
            host_policy = jit.resolve_host_jit_policy(jit._compiler_argv(None))
        policy["host_policy"] = dict(host_policy.identity)
        policy["cxx_flags"] = [*host_policy.flags, "-fopenmp"]
    else:
        policy["compute_capability"] = dict(DEVICE_TARGET)
        policy["nvrtc_options"] = []
    return policy


def _stage_set_options(policy, cache_root):
    """The scheduler options the retained source-keyed resolver consumes."""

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
        "stage_jobs": 4,
        "compile_on_miss": False,
        "allow_uncompiled_fallback": False,
    }
    if policy["target"] == "host":
        options["host_policy"] = {
            "flags": list(policy["host_policy"]["flags"]),
            "identity": dict(policy["host_policy"]),
        }
    else:
        options["compute_capability"] = dict(policy["compute_capability"])
        options["runtime_target"] = dict(policy["compute_capability"])
        options["nvrtc_options"] = []
    return options


@pytest.fixture(scope="module")
def compact_model():
    return _compact_model()


def _assert_resolution_carries_source_identity(model, policy, tmp_path):
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    # Declared invariant: the caller parsed the model once and the resolver
    # borrows it; this is not a measured parse counter.
    assert resolution["parse_count"] == 1
    assert resolution["render_count"] == 9
    assert [row["stage"] for row in resolution["stages"]] == list(STAGE_ORDER)
    assert all("render_payload" not in row for row in resolution["stages"])

    for row in resolution["stages"]:
        identity = symmetrix._stage_source_identity(row["source"])
        assert identity["stage_key"] == row["stage_key"]
        assert identity["full_sha256"] == row["full_sha256"]
        assert identity["semantic_size"] == row["semantic_size"]
        assert (
            hashlib.sha256(row["access"].encode("utf-8")).hexdigest()
            == (row["access_sha256"])
        )
        assert len(row["stage_fingerprint"]) == 64
        assert row["model_sha256"] == policy["model_sha256"]
        assert row["model_file_sha256"] == policy["model_file_sha256"]

    if policy["target"] == "host":
        # The retained scheduler admits every resolved row before any cache
        # probe or compiler launch. An empty cache with compilation off must
        # report the miss, not reject a row.
        probe = symmetrix._resolve_stage_set(
            resolution, _stage_set_options(policy, tmp_path / "cache")
        )
        assert probe["status"] == "failed"
        assert probe["missing_keys"] == len(resolution["stages"])
        assert not (tmp_path / "cache").exists()
    return resolution


@pytest.mark.parametrize("target", ["host", "sm_120"])
def test_native_resolution_carries_source_identity(compact_model, target, tmp_path):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model,
        registry,
        target=target,
        variants=(HOST_STAGE_VARIANTS if target == "host" else DEFAULT_STAGE_VARIANTS),
    )
    _assert_resolution_carries_source_identity(compact_model, policy, tmp_path)


@pytest.mark.parametrize(
    ("target", "expected"),
    [("host", HOST_STAGE_VARIANTS), ("sm_120", DEFAULT_STAGE_VARIANTS)],
)
def test_native_resolution_defaults_match_the_python_tables(
    compact_model, target, expected
):
    """A policy without an explicit map selects the canonical target defaults.

    Python prepares an explicit complete map, but native callers and prebuilt
    manifests resolve through ``host_variants()``/``production_variants()``
    when the policy omits ``variants``. The two R1 host bodies are promoted to
    ``eb_tiled``; the remaining host stages stay ``baseline`` and the device
    table is unchanged, so Python and native cannot diverge.
    """

    registry = load_foundation_stage_registry(None)
    policy = _policy(compact_model, registry, target=target, variants=expected)
    policy.pop("variants")
    resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    selected = {row["stage"]: row["variant"] for row in resolution["stages"]}
    assert selected == dict(expected)
    if target == "host":
        assert selected["r1_forward"] == "eb_tiled"
        assert selected["r1_reverse"] == "eb_tiled"
    else:
        assert selected["r1_forward"] == "baseline"
        assert selected["r1_reverse"] == "packed_edge"
    for row in resolution["stages"]:
        assert row["artifact_id"] == f"{row['stage']}:{row['variant']}"


def test_native_resolution_admits_the_device_derived_cuda_target(
    compact_model,
):
    """An sm_80 target resolves through the same CUDA branch as sm_120.

    The stage target follows the loaded device's compute capability, so the
    resolution records the requested spelling, keeps the production variant
    table, and specializes packed reverse staging only on sm_120.
    """

    registry = load_foundation_stage_registry(None)
    reference = _policy(
        compact_model,
        registry,
        target="sm_120",
        variants=DEFAULT_STAGE_VARIANTS,
    )
    policy = _policy(
        compact_model,
        registry,
        target="sm_80",
        variants=DEFAULT_STAGE_VARIANTS,
    )
    policy["compute_capability"] = {
        "available": True,
        "compute_capability": "8.0",
        "compute_capability_code": 80,
    }
    resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    reference_resolution = symmetrix._resolve_mh0_stage_set(compact_model, reference)
    assert resolution["target"] == "sm_80"
    assert resolution["render_count"] == 9
    assert [row["stage"] for row in resolution["stages"]] == list(STAGE_ORDER)
    by_stage = {row["stage"]: row for row in resolution["stages"]}
    reference_by_stage = {row["stage"]: row for row in reference_resolution["stages"]}
    for stage, row in by_stage.items():
        reference_row = reference_by_stage[stage]
        assert row["variant"] == DEFAULT_STAGE_VARIANTS[stage]
        if stage == "r1_reverse":
            assert "pipeline_r1_reverse_stage_tile" in row["render_body"]
            assert "pipeline_r1_warp_tile" in reference_row["render_body"]
        else:
            assert row["render_body"] == reference_row["render_body"]
        assert row["stage_key"] != reference_row["stage_key"]
        assert 'symmetrix_operator_target_v1[] = "sm_80"' in row["source"]
        assert '\\"compute_capability\\":\\"8.0\\"' in row["source"]
        assert 'symmetrix_operator_target_v1[] = "sm_120"' in (reference_row["source"])


@pytest.mark.parametrize("channels", [32, 96, 160, 256])
def test_r1_row_schedule_launch_identity(channels):
    from foundation_stage_test_utils import _pipeline_capture_model

    model = _pipeline_capture_model(channels=channels)
    registry = load_foundation_stage_registry(None)
    keys = set()
    for mode in (None, "warp_rows", "block_rows", "adaptive_rows", "autotune_rows"):
        variants = dict(DEFAULT_STAGE_VARIANTS)
        if mode:
            variants.update(r1_forward=mode, r1_reverse=mode)
        policy = _policy(model, registry, target="sm_120", variants=variants)
        resolution = symmetrix._resolve_mh0_stage_set(model, policy)
        for row in resolution["stages"]:
            name = row["stage"]
            if name not in ("r1_forward", "r1_reverse"):
                continue
            launch, _, tile = registry.effective_launch_topology(
                registry.get_stage_spec(name, model),
                stage=name,
                variant=variants[name],
                edge_tile=64,
                model_data=model,
            )
            assert launch == row["launch"]
            assert launch["threads"] == channels
            assert tile == (64 if name == "r1_forward" else 128)
            assert launch["max_receiver_split"] == (1 if name == "r1_forward" else 4)
            assert row["stage_key"] not in keys
            keys.add(row["stage_key"])
            entry = f"symmetrix_foundation_{name}"
            expected = [entry]
            if mode in ("adaptive_rows", "autotune_rows"):
                expected.append(f"{entry}_warp")
            if mode == "autotune_rows":
                expected.extend(["r1_b16", "r1_w2", "r1_w8", "r1_wu2", "r1_bu2"])
            assert row["entry_points"] == expected
    assert len(keys) == 10


def test_r1_autotune_artifact_keys_separate_cuda_architectures(compact_model):
    registry = load_foundation_stage_registry(None)
    variants = dict(
        DEFAULT_STAGE_VARIANTS, r1_forward="autotune_rows", r1_reverse="autotune_rows"
    )
    keys = set()
    for sm in (80, 120):
        policy = _policy(compact_model, registry, target=f"sm_{sm}", variants=variants)
        policy["compute_capability"] = {
            "available": True,
            "compute_capability": f"{sm // 10}.{sm % 10}",
            "compute_capability_code": sm,
        }
        resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
        for row in resolution["stages"]:
            if row["stage"] in ("r1_forward", "r1_reverse"):
                assert row["variant"] == "autotune_rows"
                assert len(row["entry_points"]) == 7
                keys.add(row["stage_key"])
    assert len(keys) == 4


@pytest.mark.parametrize("target", ["sm_8", "sm_08", "cuda", "sm_ab"])
def test_native_resolution_rejects_malformed_cuda_targets(compact_model, target):
    """Only well-formed sm_<major><minor> spellings resolve."""

    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model,
        registry,
        target=target,
        variants=DEFAULT_STAGE_VARIANTS,
    )
    with pytest.raises(ValueError, match="unsupported MH0 stage-set target"):
        symmetrix._resolve_mh0_stage_set(compact_model, policy)


@pytest.mark.parametrize("target", ["sm_", "sm_x", "12.0", "sm_00", "sm_bad"])
def test_mh1_native_resolution_refuses_a_malformed_cuda_target(compact_model, target):
    """The MH1 gate admits every well-formed ``sm_<major><minor>``.

    ``sm_120`` is the qualified reference spelling, not the only admitted one:
    a malformed spelling is what the gate refuses, and it refuses by name
    before the model is projected.
    """

    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model,
        registry,
        target=target,
        variants=DEFAULT_STAGE_VARIANTS,
    )
    with pytest.raises(ValueError, match="unsupported MH1 stage-set target"):
        symmetrix._resolve_mh1_stage_set(compact_model, policy)

    admitted_policy = _policy(
        compact_model,
        registry,
        target="sm_80",
        variants=DEFAULT_STAGE_VARIANTS,
    )
    admitted_policy["compute_capability"] = {
        "available": True,
        "compute_capability": "8.0",
        "compute_capability_code": 80,
    }
    with pytest.raises(
        ValueError,
        match="MH1 stage projection requires a MACE_Nonlinear or MACE_Polar model",
    ):
        symmetrix._resolve_mh1_stage_set(compact_model, admitted_policy)


@pytest.mark.parametrize(
    "case",
    [
        "host_eb_tiled",
        "host_deterministic",
        "sm120_v3_upstream",
        "sm120_deterministic",
    ],
)
def test_native_resolution_identity_for_v3_and_eb_tiled(compact_model, case, tmp_path):
    registry = load_foundation_stage_registry(None)
    if case == "host_eb_tiled":
        target, profile = "host", "generic_abi3"
        variants = dict(HOST_STAGE_VARIANTS)
        variants["r1_forward"] = variants["r1_reverse"] = "eb_tiled"
    elif case == "host_deterministic":
        target, profile = "host", "generic_abi3"
        variants = {**HOST_STAGE_VARIANTS, "r1_reverse": "deterministic"}
    elif case == "sm120_deterministic":
        # The design's device arm: `r1_reverse`'s `deterministic` body is a
        # port of the host source-row CSR kernel, so the variant resolves for
        # `sm_120` on the generic ABI profile and carries its source identity
        # like any other device stage set.
        target, profile = "sm_120", "generic_abi3"
        variants = {**DEFAULT_STAGE_VARIANTS, "r1_reverse": "deterministic"}
    else:
        target, profile = "sm_120", "v3_segmented_fp32"
        variants = dict(DEFAULT_STAGE_VARIANTS)
        variants["r1_forward"] = variants["r1_reverse"] = "upstream_v03"
    policy = _policy(
        compact_model,
        registry,
        target=target,
        variants=variants,
        profile=profile,
    )
    resolution = _assert_resolution_carries_source_identity(
        compact_model, policy, tmp_path
    )
    if case == "sm120_deterministic":
        selected = {row["stage"]: row["variant"] for row in resolution["stages"]}
        assert selected["r1_reverse"] == "deterministic"
        assert selected["r1_forward"] == DEFAULT_STAGE_VARIANTS["r1_forward"]


@pytest.mark.parametrize(
    ("target", "profile", "stage", "variant", "match"),
    [
        ("sm_120", "generic_abi3", "r1_forward", "eb_tiled", "host-only"),
        ("host", "generic_abi3", "r1_forward", "deterministic", "does not support"),
        ("host", "generic_abi3", "r1_forward", "upstream_v03", "host stage target"),
        ("host", "generic_abi3", "m0_reverse", "fp32_accum", "host stage target"),
        ("sm_120", "generic_abi3", "r1_forward", "upstream_v03", "requires the v3"),
    ],
)
def test_native_resolve_rejects_unqualified_target_variant_matrix(
    compact_model, target, profile, stage, variant, match
):
    registry = load_foundation_stage_registry(None)
    variants = dict(HOST_STAGE_VARIANTS if target == "host" else DEFAULT_STAGE_VARIANTS)
    variants[stage] = variant
    policy = _policy(
        compact_model,
        registry,
        target=target,
        variants=variants,
        profile=profile,
    )
    with pytest.raises(ValueError, match=match):
        symmetrix._resolve_mh0_stage_set(compact_model, policy)


def test_native_resolve_admits_d3_with_backbone_only_stage_identity(compact_model):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    d3_model = copy.deepcopy(compact_model)
    d3_model["d3"] = {"enabled": True}

    baseline = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    corrected = symmetrix._resolve_mh0_stage_set(d3_model, policy)
    baseline_rows = {row["stage"]: row for row in baseline["stages"]}
    corrected_rows = {row["stage"]: row for row in corrected["stages"]}
    assert corrected_rows.keys() == baseline_rows.keys()
    for stage, baseline_row in baseline_rows.items():
        corrected_row = corrected_rows[stage]
        for key in ("stage_key", "model_identity", "model_sha256", "model_file_sha256"):
            assert corrected_row[key] == baseline_row[key], (stage, key)


def test_native_resolve_admits_source_harmonic_l0_l2_and_refuses_above(
    compact_model,
):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    # Source l_max=2 (9 harmonics) still covers every declared lm2 and
    # derives the manifest topology from the contract.
    l2_model = copy.deepcopy(compact_model)
    l2_model["execution_contracts"]["R1"]["source_harmonics"]["l_max"] = 2
    resolution = symmetrix._resolve_mh0_stage_set(l2_model, policy)
    by_stage = {row["stage"]: row for row in resolution["stages"]}
    for stage in ("r1_forward", "r1_reverse"):
        assert by_stage[stage]["topology"]["source_harmonics"] == 9
    # The compact contract declares terms down to lm2=0 only alongside the
    # full shell set: a source l_max=0 declaration makes the declared terms
    # exceed the declared source layout, which the renderer refuses by name.
    with pytest.raises(ValueError, match=r"exceeds source layout"):
        zero_model = copy.deepcopy(compact_model)
        zero_model["execution_contracts"]["R1"]["source_harmonics"]["l_max"] = 0
        symmetrix._resolve_mh0_stage_set(zero_model, policy)
    for l_max, match in (
        (3, r"source_harmonics\.l_max at most 2"),
        (-1, r"source l_max must be an integer >= 0"),
        (True, r"source l_max must be an integer >= 0"),
    ):
        rejected_model = copy.deepcopy(compact_model)
        rejected_model["execution_contracts"]["R1"]["source_harmonics"]["l_max"] = l_max
        with pytest.raises(ValueError, match=match):
            symmetrix._resolve_mh0_stage_set(rejected_model, policy)


def test_native_resolve_refuses_r1_contract_paths_disagreeing_with_a1(
    compact_model,
):
    """Fail-closed admission: contract per-l path counts must match A1.

    The staged R1 kernels bake per-l phi path counts from the contract
    groups while the phi1 slab and the A1 GEMM follow the A1_weights rows
    derived from Phi1_l. A contract group edit that shifts one per-l count
    must refuse at resolve instead of rendering a module whose baked
    offsets disagree with the evaluator slab.
    """
    registry = load_foundation_stage_registry(None)
    mutated = copy.deepcopy(compact_model)
    group_l1 = next(
        g for g in mutated["execution_contracts"]["R1"]["groups"] if g["l"] == 1
    )
    group_l1["path_indices"].append(group_l1["path_indices"][0])
    policy = _policy(mutated, registry, target="host", variants=HOST_STAGE_VARIANTS)
    with pytest.raises(
        ValueError,
        match=r"contract has 4 paths for output l=1, the A1 layout has 3",
    ):
        symmetrix._resolve_mh0_stage_set(mutated, policy)


def test_two_precision_rows_share_model_identity_but_not_variant(
    compact_model, tmp_path
):
    registry = load_foundation_stage_registry(None)
    base_variants = dict(DEFAULT_STAGE_VARIANTS)
    base = _policy(compact_model, registry, target="sm_120", variants=base_variants)
    alternate = copy.deepcopy(base)
    alternate["variants"]["m0_reverse"] = "baseline"

    first = symmetrix._resolve_mh0_stage_set(compact_model, base)
    second = symmetrix._resolve_mh0_stage_set(compact_model, alternate)
    first_rows = {row["stage"]: row for row in first["stages"]}
    second_rows = {row["stage"]: row for row in second["stages"]}
    precision_row = first_rows["m0_reverse"]
    baseline_row = second_rows["m0_reverse"]

    assert precision_row["variant"] == "warp_reduce_fp32"
    assert baseline_row["variant"] == "baseline"
    assert precision_row["model_identity"] == baseline_row["model_identity"]
    assert precision_row["model_digest"] == baseline_row["model_digest"]
    assert precision_row["model_sha256"] == baseline_row["model_sha256"]
    assert precision_row["model_file_sha256"] == baseline_row["model_file_sha256"]
    assert precision_row["stage_key"] != baseline_row["stage_key"]
    assert precision_row["registry_digest"] != baseline_row["registry_digest"]


def _registry_manifest(row, *, artifact_bytes=b"artifact"):
    access = row["access"]
    return {
        "format": "symmetrix-stage-source-manifest/1",
        "source_name": "plugin.cpp",
        "source_identity": {
            "stage_key": row["stage_key"],
            "semantic_size": row["semantic_size"],
            "full_sha256": row["full_sha256"],
        },
        "artifact": {
            "name": row["artifact_name"],
            "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "size": len(artifact_bytes),
        },
        "compiler_command": [],
        "compiler_options": [],
        "provenance": {
            "stage": row["stage"],
            "variant": row["variant"],
            "model_sha256": row["model_sha256"],
            "model_file_sha256": row["model_file_sha256"],
            "access": access,
            "access_sha256": row["access_sha256"],
        },
    }


def _resolve_host_row(compact_model, tmp_path):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    return resolution["stages"][0]


def test_registry_admission_requires_manifest_stage_and_access_digests(
    compact_model, tmp_path
):
    row = _resolve_host_row(compact_model, tmp_path)
    manifest = _registry_manifest(row)
    admitted = symmetrix._admit_mh0_stage_cache_entry(row, manifest)
    assert admitted["stage_key"] == row["stage_key"]
    assert admitted["access_sha256"] == row["access_sha256"]
    assert admitted["artifact_size"] == len(b"artifact")

    def refused(mutate, match):
        broken = copy.deepcopy(manifest)
        mutate(broken)
        with pytest.raises((ValueError, RuntimeError), match=match):
            symmetrix._admit_mh0_stage_cache_entry(row, broken)

    refused(lambda m: m.pop("source_identity"), "record|source")
    refused(
        lambda m: m["source_identity"].update(stage_key="0" * 64),
        "stage digest|source key",
    )
    refused(lambda m: m["artifact"].pop("sha256"), "artifact|sha256")
    refused(lambda m: m["artifact"].update(size=0), "size|positive")
    refused(lambda m: m["artifact"].update(name=""), "artifact name|artifact")
    refused(
        lambda m: m.update(format="symmetrix-stage-bundle-manifest/1"),
        "schema|manifest",
    )
    refused(lambda m: m["provenance"].pop("access"), "access digest")
    refused(lambda m: m["provenance"].pop("access_sha256"), "access digest")
    refused(
        lambda m: m["provenance"].update(access_sha256="0" * 64),
        "access hash|access declaration",
    )
    refused(
        lambda m: m["provenance"].update(access="not-json"),
        "access",
    )
    refused(
        lambda m: m["provenance"].update(cache_key="0" * 64),
        "forbidden prepare field",
    )
    refused(
        lambda m: m["provenance"].update(access=json.loads(m["provenance"]["access"])),
        "access",
    )
    refused(
        lambda m: m["provenance"].update(model_sha256=["not-a-digest"]),
        "model_sha256|model file|malformed",
    )


def test_registry_admission_shares_semantic_entry_across_model_metadata(
    compact_model, tmp_path
):
    """Semantic source sharing admits a cache entry across model metadata.

    The publication metadata block is excluded from the stage source key, so
    two models that render identical semantic source intentionally share one
    source-keyed entry. Cached provenance records the first publisher's model
    metadata; admission must not bind that metadata to the current stage, but
    the current stage's model identity still governs the returned row.
    """
    registry = load_foundation_stage_registry(None)
    first_policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    second_policy = copy.deepcopy(first_policy)
    second_policy["model_sha256"] = "1" * 64
    second_policy["model_file_sha256"] = "2" * 64

    first = symmetrix._resolve_mh0_stage_set(compact_model, first_policy)["stages"][0]
    second = symmetrix._resolve_mh0_stage_set(compact_model, second_policy)["stages"][0]

    assert first["stage_key"] == second["stage_key"]
    assert first["full_sha256"] == second["full_sha256"]
    assert first["semantic_size"] == second["semantic_size"]
    assert first["model_sha256"] != second["model_sha256"]
    assert first["model_file_sha256"] != second["model_file_sha256"]

    manifest = _registry_manifest(first)
    admitted = symmetrix._admit_mh0_stage_cache_entry(second, manifest)
    assert admitted["stage_key"] == second["stage_key"]
    assert admitted["access"] == second["access"]
    assert admitted["access_sha256"] == second["access_sha256"]
    assert admitted["artifact_sha256"] == hashlib.sha256(b"artifact").hexdigest()
    assert admitted["artifact_size"] == len(b"artifact")


def test_registry_rejects_non_native_rows_before_resolve(compact_model, tmp_path):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    native_row = {
        "registry_origin": "native-mh0",
        "stage": "r0_forward",
        "variant": "baseline",
        "model_sha256": policy["model_sha256"],
        "model_file_sha256": policy["model_file_sha256"],
    }
    symmetrix._admit_mh0_registry_row(native_row, policy)

    with pytest.raises(ValueError, match="non-native"):
        symmetrix._admit_mh0_registry_row(
            {k: v for k, v in native_row.items() if k != "registry_origin"},
            policy,
        )
    with pytest.raises(ValueError, match="per-stage field topology"):
        symmetrix._admit_mh0_registry_row(
            dict(native_row, topology={"kind": "forged"}),
            policy,
        )
    with pytest.raises(ValueError, match="model identity"):
        symmetrix._admit_mh0_registry_row(
            dict(native_row, model_sha256="0" * 64), policy
        )


def test_native_source_prepare_rejection_precedes_compiler(compact_model, tmp_path):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    options = _stage_set_options(policy, tmp_path / "cache")
    options["cxx"] = str(tmp_path / "missing-compiler-that-must-not-run")

    tampered = copy.deepcopy(resolution)
    tampered["stages"][0]["stage_key"] = "0" * 64
    rejected = symmetrix._resolve_stage_set(tampered, options)
    assert rejected["status"] == "failed"
    assert any("identity" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()

    missing_access = copy.deepcopy(resolution)
    missing_access["stages"][0].pop("access_sha256")
    rejected = symmetrix._resolve_stage_set(missing_access, options)
    assert rejected["status"] == "failed"
    assert any("access" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()

    invalid_access = copy.deepcopy(resolution)
    invalid_access["stages"][0]["access"] = "{"
    invalid_access["stages"][0]["access_sha256"] = hashlib.sha256(b"{").hexdigest()
    rejected = symmetrix._resolve_stage_set(invalid_access, options)
    assert rejected["status"] == "failed"
    assert any("access" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()

    missing_fingerprint = copy.deepcopy(resolution)
    missing_fingerprint["stages"][0].pop("stage_fingerprint")
    rejected = symmetrix._resolve_stage_set(missing_fingerprint, options)
    assert rejected["status"] == "failed"
    assert any("fingerprint" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()

    malformed_fingerprint = copy.deepcopy(resolution)
    malformed_fingerprint["stages"][0]["stage_fingerprint"] = "not-a-digest"
    rejected = symmetrix._resolve_stage_set(malformed_fingerprint, options)
    assert rejected["status"] == "failed"
    assert any("fingerprint" in reason for reason in rejected["diagnostics"])
    assert not (tmp_path / "cache").exists()


@pytest.mark.skipif(
    shutil.which("c++") is None,
    reason="preparing the nine host stages needs a host C++ compiler",
)
def test_prepared_cache_identity_matches_native_resolution(compact_model, tmp_path):
    registry = load_foundation_stage_registry(None)
    policy = _policy(
        compact_model, registry, target="host", variants=HOST_STAGE_VARIANTS
    )
    resolution = symmetrix._resolve_mh0_stage_set(compact_model, policy)
    options = _stage_set_options(policy, tmp_path / "cache")
    options["compile_on_miss"] = True
    prepared = symmetrix._resolve_stage_set(resolution, options)
    assert prepared["status"] == "ready", prepared.get("diagnostics")
    assert prepared["compiled"] == 9
    records = {outcome["stage"]: outcome["record"] for outcome in prepared["outcomes"]}
    rows = {row["stage"]: row for row in resolution["stages"]}
    for stage in STAGE_ORDER:
        record = records[stage]
        row = rows[stage]
        assert record["stage_key"] == row["stage_key"]
        assert record["full_sha256"] == row["full_sha256"]
        assert record["semantic_size"] == row["semantic_size"]
        assert record["access"] == row["access"]
        assert record["access_sha256"] == row["access_sha256"]
        assert record["artifact_size"] > 0
        assert len(record["so_sha256"]) == 64
        entry = Path(record["entry_path"])
        manifest = json.loads((entry / "manifest.json").read_text())
        assert manifest["format"] == "symmetrix-stage-source-manifest/1"
        assert manifest["source_identity"]["stage_key"] == row["stage_key"]
        assert manifest["provenance"]["access_sha256"] == row["access_sha256"]


@pytest.mark.skipif(
    not MPA_INPUT.is_file(), reason="verified real MPA canonical input is absent"
)
def test_real_mpa_declared_single_parse_nine_renders_and_shared_model_identity():
    model = json.loads(MPA_INPUT.read_text(encoding="utf-8"))
    registry = load_foundation_stage_registry(None)
    policy = _policy(model, registry, target="sm_120", variants=DEFAULT_STAGE_VARIANTS)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resolution = symmetrix._resolve_mh0_stage_set(model, policy)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Declared invariant: the caller parsed the model once and the resolver
    # borrows it; this is not a measured parse counter.
    assert resolution["parse_count"] == 1
    assert resolution["render_count"] == 9
    assert len(resolution["stages"]) == 9
    assert all("render_payload" not in row for row in resolution["stages"])
    assert peak >= before  # record only; the reported number is in the task report

    first = {row["stage"]: row for row in resolution["stages"]}["m0_reverse"]
    del resolution
    alternate = copy.deepcopy(policy)
    alternate["variants"]["m0_reverse"] = "baseline"
    other = symmetrix._resolve_mh0_stage_set(model, alternate)
    second = {row["stage"]: row for row in other["stages"]}["m0_reverse"]
    assert first["model_identity"] == second["model_identity"]
    assert first["model_digest"] == second["model_digest"]
    assert first["model_sha256"] == second["model_sha256"]
    assert first["variant"] != second["variant"]
    assert first["stage_key"] != second["stage_key"]
