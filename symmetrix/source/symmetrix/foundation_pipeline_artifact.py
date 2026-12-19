"""Prepare the strict, layout-qualified foundation pipeline CUDA module."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .foundation_pipeline_contract import (
    validate_foundation_pipeline,
    validate_readout_hidden_width,
    validate_r0_basis_width,
)
from .foundation_pipeline_stages import (
    _scalar_policy,
    apply_precision_aware_r1_reverse_default,
)
from .pipeline_target import target_environment


def _canonical_fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _native_bridge_sha256(evaluator, fallback):
    """Build-embedded native bridge content hash from the native evaluator.

    Synthetic evaluators without the native binding use the Python-computed
    digest; every real evaluator exposes the exact build define.
    """
    probe = getattr(evaluator, "_native_source_content_sha256", None)
    if probe is None and hasattr(evaluator, "evaluator"):
        probe = getattr(evaluator.evaluator, "_native_source_content_sha256", None)
    if not callable(probe):
        return fallback
    value = probe()
    if value == "unknown":
        return fallback
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("Foundation stage native bridge hash is invalid.")
    return value


def _model_file_sha256(evaluator, fallback):
    """Raw constructor model-file identity recorded by the native evaluator."""
    probe = getattr(evaluator, "_model_file_sha256", None)
    if probe is None and hasattr(evaluator, "evaluator"):
        probe = getattr(evaluator.evaluator, "_model_file_sha256", None)
    if not callable(probe):
        return fallback
    value = probe()
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("Foundation stage model file hash is invalid.")
    return value


def _stage_access_identity(spec):
    """Canonical access JSON and SHA-256 for one stage spec."""
    access = {
        field: {
            "kind": entry.kind,
            "aliases": list(entry.aliases),
            "atomic": entry.atomic,
            "nonzero": entry.nonzero,
        }
        for field, entry in sorted(spec.access.items())
    }
    access_json = json.dumps(
        access, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    return access_json, hashlib.sha256(access_json.encode("ascii")).hexdigest()


def _cuda_identity_record(target):
    """The runtime-target fields a stage key binds.

    The CUDA runtime environment also reports diagnostics (device name,
    driver/runtime versions, multiprocessor count, ...). The stage key binds
    only the canonical capability identity, which is what the standalone
    package prebuild records.
    """

    return {
        name: target[name]
        for name in ("available", "compute_capability", "compute_capability_code")
    }


_M_SOURCE_KEYS = (
    "input_components",
    "output_components",
    "value_count",
    "basis",
    "products",
    "coefficients",
)


def _stage_model_identity(model_data, spec, *, registry=None):
    """Return only model data that this stage's rendered source depends on."""

    if spec.name == "readout" and model_data.get("num_interactions") == 1:
        if registry is None:
            from .foundation_pipeline_source import load_foundation_stage_registry

            registry = load_foundation_stage_registry()
        identity = _stage_model_identity(
            model_data, registry.get_stage_spec("m1_forward"), registry=registry
        )
        identity["readout_sequence"] = "single-layer-h1-m1-v1"
        return identity
    if spec.name in ("readout", "r0_forward", "r0_reverse"):
        return {}
    if spec.name.startswith("r1"):
        if registry is None:
            from .foundation_pipeline_source import load_foundation_stage_registry

            registry = load_foundation_stage_registry()
        return registry.get_r1_model_identity(model_data)
    label = "M0" if spec.name.startswith("m0") else "M1"
    payload = (
        model_data.get("foundation_pipeline") if isinstance(model_data, dict) else None
    )
    stages = payload.get("stages") if isinstance(payload, dict) else None
    stage = stages.get(label) if isinstance(stages, dict) else None
    if not isinstance(stage, dict):
        return {"stage": stage}
    return {"stage": {key: stage[key] for key in _M_SOURCE_KEYS if key in stage}}


def prepare_foundation_stage_artifact(
    evaluator,
    model_data,
    stage,
    *,
    variant,
    cache_root=None,
    edge_tile=64,
    source_root=None,
    source_override=None,
    _stage_fingerprint=None,
    registry=None,
    profile=None,
    target="sm_120",
    precision=None,
):
    """Build one stage artifact with stage-local build identity and provenance.

    A CUDA ``target="sm_<arch>"`` builds the cubin through NVRTC exactly as
    before (the target follows the loaded device's compute capability);
    ``target="host"`` compiles the same stage identity into a host shared
    library through the JIT host-compiler policy. ``source_override``
    requires a private cache root. The replay adapter supplies
    ``_stage_fingerprint`` from its resolved production stage-set record so
    candidate provenance does not replace model identity with body identity.
    """

    from . import symmetrix as native
    from .foundation_pipeline_source import load_foundation_stage_registry
    from .jit import (
        default_jit_cache_root,
        jit_cache_root,
        native_source_content_sha256,
        prepare_hiprtc_jit_artifact,
        prepare_jit_artifact,
        prepare_nvrtc_jit_artifact,
    )

    if source_override is not None:
        production = default_jit_cache_root()
        if cache_root is None:
            raise ValueError(
                "a caller-supplied stage body needs an explicit cache_root: "
                "the implicit request would resolve to "
                f"{jit_cache_root()} and the production cache root is "
                f"{production}; pass a private cache_root"
            )
        resolved = jit_cache_root(cache_root)
        if resolved.expanduser().resolve() == production.expanduser().resolve():
            raise ValueError(
                "a caller-supplied stage body may not compile into the "
                f"production cache root {production} (resolved from the "
                f"request: {resolved}); pass a private cache_root"
            )

    from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(f"unknown foundation stage target {target!r}")
    if target == "host":
        device_target = None
    else:
        device_target = target_environment(evaluator, target)[1]
    if profile is None:
        profile = "generic_abi3"
    # Direct single-stage path: apply the same payload normalization the
    # bundle builder performs so the full-model identity matches bundle
    # stages. Full model admission stays a bundle-path concern; single
    # stage artifacts only need the canonical payload identity. The stage
    # renderer validates the payload shape itself on the native side.
    payload = model_data.get("foundation_pipeline")
    if payload is None:
        raise ValueError(
            "Foundation pipeline metadata is missing; re-export the MACE checkpoint."
        )
    model_data = dict(model_data)
    model_data["foundation_pipeline"] = validate_foundation_pipeline(
        payload, model=model_data
    )

    if registry is None:
        registry = load_foundation_stage_registry(source_root)
    spec = registry.get_stage_spec(stage, model_data)
    if variant not in spec.variants:
        raise ValueError(
            f"foundation stage {stage} does not support variant {variant!r}"
        )
    if edge_tile not in (64, 128):
        raise ValueError("foundation stage requires edge_tile 64 or 128")
    artifact_id = f"{stage}:{variant}"

    if precision is None:
        precision = dict(registry.STAGE_BUILD).get("precision", "float32")
    launch, topology, effective_edge_tile = registry.effective_launch_topology(
        spec,
        stage=stage,
        variant=variant,
        edge_tile=edge_tile,
        profile=profile,
        model_data=model_data,
        target=target,
        precision=precision,
    )
    model_identity = _stage_model_identity(model_data, spec, registry=registry)
    model_digest = _canonical_fingerprint(model_identity)
    scalar_kind, scalar_size = _scalar_policy(precision)
    fingerprint_payload = {
        "stage": stage,
        "variant": variant,
        "abi": spec.abi,
        "scalar_kind": scalar_kind,
        "scalar_size": scalar_size,
        "layout": spec.layout,
        "topology": topology,
        "launch": launch,
        "model": model_digest,
    }
    if profile == "v3_segmented_fp32":
        fingerprint_payload["profile"] = profile
    stage_fingerprint = (
        _canonical_fingerprint(fingerprint_payload)
        if _stage_fingerprint is None
        else str(_stage_fingerprint)
    )
    if source_override is None:
        source = registry.render_foundation_pipeline_stage(
            model_data,
            stage,
            variant=variant,
            artifact_id=artifact_id,
            stage_fingerprint=stage_fingerprint,
            target=target,
            edge_tile=effective_edge_tile,
            profile=profile,
            precision=precision,
        )
    else:
        source = str(source_override)
    build = {
        **dict(registry.STAGE_BUILD),
        "request": {
            "stage": stage,
            "variant": variant,
            "abi": spec.abi,
            "layout": spec.layout,
            "topology": topology,
            "launch": launch,
            "model": model_digest,
        },
        "jit_generation_version": native._required_jit_generation_version(),
    }
    native_digest = native_source_content_sha256(native)
    provenance = {
        "git": registry.git_provenance(),
        "generator_closure_sha256": registry.generator_closure_sha256(),
        "native_source_content_sha256": native_digest,
        "model": model_digest,
        "stage": stage,
        "variant": variant,
    }
    if profile == "v3_segmented_fp32":
        build["request"]["profile"] = profile
        provenance["profile"] = profile
    artifact_name = (
        f"foundation_stage_{stage}_{variant}"
        + ("_v3segmented" if profile == "v3_segmented_fp32" else "")
        + ("_host" if target == "host" else "")
    )
    if target == "host":
        # Host stage bodies carry OpenMP regions and vectorizable inner
        # loops; compile them through the same probed host policy as the
        # other JIT kernels (fp mode + -march=native) plus -fopenmp, which
        # the plain policy never injects.  The flags feed the artifact
        # cache key through key_inputs.cxx_flags.
        from .jit import _compiler_argv, resolve_host_jit_policy

        policy = resolve_host_jit_policy(_compiler_argv(None))
        build = {
            **build,
            "host_jit_policy": policy.identity,
            "host_jit_openmp": True,
        }
        result = prepare_jit_artifact(
            source,
            abi=dict(registry.STAGE_ABI),
            build=build,
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
            cxx_flags=(*policy.flags, "-fopenmp"),
        )
    elif is_cuda_stage_target(target):
        result = prepare_nvrtc_jit_artifact(
            source,
            abi=dict(registry.STAGE_ABI),
            build=build,
            compute_capability=device_target,
            target=device_target,
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
        )
    else:
        result = prepare_hiprtc_jit_artifact(
            source,
            abi=dict(registry.STAGE_ABI),
            build=build,
            target=device_target,
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
        )
    if not result.available or result.artifact_path is None:
        raise RuntimeError(result.reason or "Foundation stage compilation failed.")
    artifact = Path(result.artifact_path)
    access_json, access_sha256 = _stage_access_identity(spec)
    record = {
        "stage": stage,
        "variant": variant,
        "artifact_id": artifact_id,
        "stage_fingerprint": stage_fingerprint,
        "path": str(artifact),
        "cache_key": result.cache_key,
        "generator_closure_sha256": provenance["generator_closure_sha256"],
        "native_source_content_sha256": _native_bridge_sha256(evaluator, native_digest),
        "layout": spec.layout,
        "target": target,
        "model_sha256": _canonical_fingerprint(model_data),
        "model_file_sha256": _model_file_sha256(
            evaluator, _canonical_fingerprint({"model_file": model_data})
        ),
        "access": access_json,
        "access_sha256": access_sha256,
        "launch": launch,
    }
    artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if target == "host":
        record["so_sha256"] = artifact_digest
    else:
        record["cubin_sha256"] = artifact_digest
    if profile == "v3_segmented_fp32":
        record["profile"] = profile
    record["source_origin"] = "renderer" if source_override is None else "override"
    record["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return record


def validate_foundation_pipeline_model(model_data):
    """Reject unsupported native graphs before target-specific compilation.

    Admission here is declared-shape admission only: passing this gate does
    not by itself qualify native staged execution.

    Standard field-free ``MACE`` admits the declared angular matrix:
    any ``l_max`` in (0, 1, 2, 3), ``L_max`` in (0, 1, 2) for both layer
    counts, and a channel count that is a positive multiple of 32 no greater
    than 256.  ``MACEField``/``MACELES`` keep their historical admitted
    shapes (l_max=3; two-layer L_max=1, single-layer L_max in (1, 2)) so the
    shared gate never widens their admission as a side effect.  The channel
    count is declared topology (the M1 second-shape gate is channel-delta
    only): any admitted ``num_channels`` with matching edge harmonics and
    matching projected radial widths is admissible.  Every other declared
    width is derived from the model. A two-interaction ``MACEField`` graph is
    admitted only together with its v4 ``pre_linear_up`` basis: the staged
    field route splits the H1 leg into ``P -> field -> U`` and re-bases the
    readout on ``P*M0 + field``, so field coupling without that basis, and
    the single-layer path with field coupling, stay refused. The family and
    the field flag must agree: standard ``MACE`` and ``MACELES`` are
    field-free and ``MACEField`` declares field coupling. A D3-configured
    backbone is admitted with backbone-only stage identity: the correction
    stays on its external route. Everything else keeps its historical gate.
    """
    if not isinstance(model_data, dict):
        raise ValueError("Foundation pipeline model must be a JSON object.")
    num_channels = model_data.get("num_channels")
    model_type = model_data.get("model_type", "MACE")
    field_coupling = bool(model_data.get("has_field_coupling", False))
    l_max = model_data.get("l_max")
    hidden_l_max = model_data.get("L_max")
    if model_type not in ("MACE", "MACEField", "MACELES"):
        raise ValueError(
            "Foundation pipeline model family must be standard MACE, MACEField, "
            "or MACELES."
        )
    if model_type in ("MACE", "MACELES") and field_coupling:
        raise ValueError(
            "The standard MACE model family is field-free; a model that "
            "declares has_field_coupling must use the MACEField family."
        )
    if model_type == "MACEField" and not field_coupling:
        raise ValueError("The MACEField model family requires declared field coupling.")
    single_layer = model_data.get("num_interactions") == 1
    if single_layer and field_coupling:
        raise ValueError(
            "Foundation pipeline does not support a single-layer MACEField "
            "model (field coupling)."
        )
    standard = model_type == "MACE"
    if standard:
        # Standard field-free MACE admits the declared angular matrix:
        # edge l_max 0..3, hidden L_max 0..2, and a channel count that is a
        # positive multiple of 32 no greater than 256 (the stage launch bound
        # and warp-complete reverse reduction).  The family gate stays split:
        # MACEField/MACELES keep their historical admitted shapes below.
        angular_ok = (
            isinstance(l_max, int)
            and not isinstance(l_max, bool)
            and 0 <= l_max <= 3
            and isinstance(hidden_l_max, int)
            and not isinstance(hidden_l_max, bool)
            and 0 <= hidden_l_max <= 2
            and isinstance(num_channels, int)
            and not isinstance(num_channels, bool)
            and 0 < num_channels <= 256
            and num_channels % 32 == 0
        )
        if not angular_ok:
            raise ValueError(
                "Standard field-free MACE staged admission requires an edge "
                "l_max in (0, 1, 2, 3), a hidden L_max in (0, 1, 2), and a "
                "positive channel count that is a multiple of 32 no greater "
                "than 256 (got l_max="
                f"{l_max!r}, L_max={hidden_l_max!r}, "
                f"num_channels={num_channels!r})."
            )
    else:
        l_max_rule = hidden_l_max in (1, 2) if single_layer else hidden_l_max == 1
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or not 0 < num_channels <= 256
            or num_channels % 32 != 0
            or l_max != 3
            or not l_max_rule
        ):
            harmonic_rule = "L_max in (1, 2)" if single_layer else "L_max=1"
            raise ValueError(
                f"Foundation pipeline requires l_max=3, {harmonic_rule} MACE or "
                "MACELES with a "
                f"positive channel count divisible by 32 up to 256 (got num_channels={num_channels!r})."
            )
    payload = model_data.get("foundation_pipeline")
    payload_channels = payload.get("channels") if isinstance(payload, dict) else None
    if payload_channels is not None and payload_channels != num_channels:
        raise ValueError(
            "Foundation pipeline payload channels "
            f"({payload_channels}) must match the model num_channels "
            f"({num_channels})."
        )
    readout_hidden = validate_readout_hidden_width(
        model_data.get("readout_2_hidden_size", 16)
    )
    payload_hidden = (
        payload.get("readout_hidden") if isinstance(payload, dict) else None
    )
    if payload_hidden is not None and payload_hidden != readout_hidden:
        raise ValueError(
            "Foundation pipeline payload readout_hidden "
            f"({payload_hidden}) must match the model readout_2_hidden_size "
            f"({readout_hidden})."
        )
    single_layer = model_data.get("num_interactions") == 1
    if single_layer:
        if model_data.get("single_layer_readout") is not True:
            raise ValueError(
                "Single-layer foundation pipeline requires single_layer_readout=true."
            )
        if model_data.get("Phi1_l") != []:
            raise ValueError("Single-layer foundation pipeline requires Phi1_l == [].")
    elif model_data.get("num_interactions") != 2 or model_data.get(
        "single_layer_readout", False
    ):
        raise ValueError("Foundation pipeline requires exactly two interactions.")
    residual = model_data.get("first_interaction_residual", False)
    if residual and field_coupling:
        raise ValueError("A first-layer residual requires a field-free model.")
    if residual and "H1_first_residual_weights" not in model_data:
        raise ValueError("Missing first-layer residual weights.")
    if (
        residual
        and not single_layer
        and model_data.get("h1_affine_mode") != "pre_linear_up"
    ):
        raise ValueError("A first-layer residual requires pre_linear_up.")
    if field_coupling:
        # Field coupling and the v4 basis are admitted together or not at all:
        # the readout consumes the post-field, pre-linear-up scalar block, and
        # the inverse-free split sequence is the only form the staged field
        # route runs.
        if model_data.get("h1_affine_mode") != "pre_linear_up":
            raise ValueError(
                "Foundation pipeline requires h1_affine_mode='pre_linear_up' "
                "for a field model."
            )
    elif (single_layer or not residual) and model_data.get(
        "h1_affine_mode", "legacy"
    ) not in ("legacy", "m0_composite"):
        raise ValueError("Foundation pipeline does not support pre_linear_up.")
    compact = model_data.get("compact_radial")
    networks = compact.get("networks") if isinstance(compact, dict) else None
    if not isinstance(networks, dict):
        raise ValueError("Foundation pipeline requires compact radial networks.")
    if single_layer and "R1" in networks:
        raise ValueError(
            "Single-layer foundation pipeline does not support an R1 network."
        )
    r0 = networks.get("R0")
    r0_shape = r0.get("shape") if isinstance(r0, dict) else None
    # The R0 projected final width spans the radial edge orders,
    # (l_max + 1) * C — not the four cubic-spline coefficients and not the
    # E harmonic components. At the historical l_max=3 this equals 4*C, so
    # MACEField/MACELES behavior is unchanged.
    expected_r0_width = (l_max + 1) * num_channels
    if (
        not isinstance(r0_shape, list)
        or len(r0_shape) < 3
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in r0_shape
        )
        or r0_shape[-1] != expected_r0_width
    ):
        raise ValueError(
            f"Foundation pipeline requires projected compact R0 width "
            f"{expected_r0_width}."
        )
    validate_r0_basis_width(r0_shape[-2])
    if isinstance(r0, dict) and r0.get("postprocess"):
        raise ValueError("Foundation pipeline does not support R0 postprocessing.")
    if single_layer:
        stages = payload.get("stages") if isinstance(payload, dict) else None
        m0 = stages.get("M0") if isinstance(stages, dict) else None
        m1 = stages.get("M1") if isinstance(stages, dict) else None
        expected_m0_components = (hidden_l_max + 1) ** 2
        expected_m0_inputs = (l_max + 1) ** 2
        expected_m1_components = expected_m0_components
        if (
            not isinstance(m0, dict)
            or m0.get("input_components") != expected_m0_inputs
            or m0.get("output_components") != expected_m0_components
            or not isinstance(m1, dict)
            or m1.get("input_components") != expected_m1_components
            or m1.get("output_components") != 1
        ):
            raise ValueError(
                "Single-layer foundation pipeline requires canonical M0 "
                f"{expected_m0_inputs}x{expected_m0_components} and readout-M1 "
                f"{expected_m1_components}x1 payload dimensions."
            )
        return
    r1_output_width = _declared_r1_output_width(model_data, num_channels)
    r1 = networks.get("R1")
    r1_shape = r1.get("shape") if isinstance(r1, dict) else None
    if (
        not isinstance(r1_shape, list)
        or len(r1_shape) < 3
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in r1_shape
        )
        or r1_shape[-1] != r1_output_width
    ):
        raise ValueError(
            f"Foundation pipeline requires projected compact R1 width "
            f"{r1_output_width}."
        )
    if isinstance(r1, dict) and r1.get("postprocess"):
        raise ValueError("Foundation pipeline does not support R1 postprocessing.")


def _declared_r1_output_width(model_data, num_channels):
    """Projected R1 table width: one channels block per declared path."""

    contract = model_data.get("execution_contracts")
    r1_paths = (
        contract.get("R1", {}).get("paths")
        if isinstance(contract, dict) and isinstance(contract.get("R1"), dict)
        else None
    )
    if isinstance(r1_paths, list) and r1_paths:
        return len(r1_paths) * num_channels
    phi_paths = model_data.get("Phi1_l")
    if isinstance(phi_paths, list) and phi_paths:
        return len(phi_paths) * num_channels
    if num_channels == 128:
        # The qualified C128 default (ten paths) keeps minimal fixtures valid.
        return 1280
    raise ValueError(
        "Foundation pipeline requires declared R1 paths (execution_contracts.R1 "
        f"or Phi1_l) to size the projected tables at channels {num_channels}."
    )


def _foundation_stage_set_policy(
    evaluator,
    model_data,
    *,
    variants,
    edge_tile,
    registry,
    profile,
    target,
    precision="float32",
    candidate=None,
):
    """The high-level StageSetPolicy for one compiler-free source candidate.

    ``precision`` is the scalar the stage set renders and loads with: the
    policy carries it into the stage key, the lookup options, and the
    registry identity, so an FP64 request never resolves an FP32 row.
    """

    from .jit import (
        host_policy_candidates,
        native_source_content_sha256,
    )
    from .pipeline_targets import is_cuda_stage_target
    from . import symmetrix as native

    native_digest = native_source_content_sha256(native)
    build_base = dict(registry.STAGE_BUILD)
    if profile != "generic_abi3":
        build_base["profile"] = profile
    policy = {
        "target": target,
        "precision": precision,
        "profile": profile,
        "edge_tile": edge_tile,
        "variants": dict(variants),
        "abi_header_path": str(Path(__file__).with_name("foundation_pipeline_abi.h")),
        "abi": dict(registry.STAGE_ABI),
        "build_base": build_base,
        "jit_generation_version": native._required_jit_generation_version(),
        "sequence_version": registry.foundation_stage_sequence_version(model_data),
        "source_content_sha256": native_digest,
        "native_source_content_sha256": _native_bridge_sha256(evaluator, native_digest),
        "generator_closure_sha256": registry.generator_closure_sha256(),
        "git_provenance": registry.git_provenance(),
        "model_sha256": _canonical_fingerprint(model_data),
        "model_file_sha256": _model_file_sha256(
            evaluator, _canonical_fingerprint({"model_file": model_data})
        ),
    }
    if target == "host":
        if candidate is None:
            candidates = host_policy_candidates()
            if not candidates:
                raise RuntimeError(
                    "host automatic policy produced no CPU source candidate"
                )
            candidate = candidates[0]
        policy["host_policy"] = dict(candidate.identity)
        policy["cxx_flags"] = [*candidate.flags, "-fopenmp"]
    elif is_cuda_stage_target(target):
        # The runtime environment also reports diagnostics (device name,
        # driver/runtime versions, multiprocessor count, ...). The stage key
        # binds the canonical identity record only, and the standalone package
        # prebuild records exactly those fields; request the same record so
        # installed device-target entries match instead of compiling a duplicate set.
        policy["compute_capability"] = _cuda_identity_record(
            target_environment(evaluator, target)[1]
        )
        policy["nvrtc_options"] = []
    else:
        policy["runtime_target"] = target_environment(evaluator, target)[1]
        policy["hiprtc_options"] = []
    return policy


def _foundation_lookup_options(
    policy,
    *,
    cache_root,
    compile_on_miss,
    stage_jobs,
    package_roots,
    requested_roots,
):
    from . import symmetrix as native
    from .jit import jit_cache_root
    from .pipeline_targets import is_cuda_stage_target

    options = {
        "cache_root": str(jit_cache_root(cache_root)),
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
        "expected_generation_version": native._required_jit_generation_version(),
        "package_roots": [str(root) for root in package_roots],
        "requested_roots": [str(root) for root in requested_roots],
    }
    if policy["target"] == "host":
        options["host_policy"] = {
            "flags": list(policy["host_policy"]["flags"]),
            "identity": dict(policy["host_policy"]),
        }
    elif is_cuda_stage_target(policy["target"]):
        options["compute_capability"] = dict(policy["compute_capability"])
        options["runtime_target"] = dict(policy["compute_capability"])
        options["nvrtc_options"] = list(policy.get("nvrtc_options", ()))
    else:
        options["runtime_target"] = dict(policy["runtime_target"])
        options["hiprtc_options"] = list(policy.get("hiprtc_options", ()))
    return options


def resolve_foundation_stage_set(
    evaluator,
    model_data,
    *,
    variants,
    cache_root=None,
    edge_tile=64,
    registry,
    profile="generic_abi3",
    target="host",
    precision=None,
    compile_policy="prepare-on-miss",
    stage_jobs=4,
    package_roots=None,
    requested_roots=(),
):
    """Resolve one ordered MH0 stage-key vector without a second policy engine.

    ``package_roots`` defaults to the installed package roots followed by the
    environment list (``jit.stage_package_roots``), so a standalone prepare
    serves a shipped wheel without the caller naming its own installation.

    CPU automatic policy derives native then portable candidates from one
    render (only the semantic target-policy block changes), probes requested,
    installed-package, and user-cache entries per stage without a compiler, and
    compiles only after every candidate misses. Explicit native/portable/
    target:<isa>/flags policies have exactly one candidate and never fall back.
    A CUDA target is fixed by the loaded device and has no portability fallback.
    """

    from . import symmetrix as native
    from .jit import host_policy_candidates, stage_package_roots
    from .pipeline_artifacts import evaluator_precision

    if precision is None:
        # The bundle is prepared in the evaluator's precision: the caller
        # that already knows it (the prepare engine) may pass it, and every
        # other caller gets the evaluator's own, so an FP64 evaluator can
        # never resolve an FP32 stage row.
        precision = evaluator_precision(evaluator)

    if profile is None:
        profile = "generic_abi3"

    if package_roots is None:
        package_roots = stage_package_roots()

    bytecode = model_data.get("foundation_pipeline")
    if bytecode is None:
        raise ValueError(
            "Foundation pipeline metadata is missing; re-export the MACE checkpoint."
        )
    model_data = dict(model_data)
    model_data["foundation_pipeline"] = validate_foundation_pipeline(
        bytecode, model=model_data
    )
    validate_foundation_pipeline_model(model_data)

    if target == "host":
        candidates = host_policy_candidates()
        if not candidates:
            raise RuntimeError("host automatic policy produced no CPU source candidate")
    else:
        candidates = (None,)

    policy = _foundation_stage_set_policy(
        evaluator,
        model_data,
        variants=variants,
        edge_tile=edge_tile,
        registry=registry,
        profile=profile,
        target=target,
        precision=precision,
        candidate=candidates[0],
    )
    resolution = native._resolve_mh0_stage_set(model_data, policy)
    probes = _stage_package_candidates(target, precision, package_roots, candidates)
    compile_allowed = compile_policy == "prepare-on-miss"
    resolutions = []
    misses = []
    for index, candidate in enumerate(probes):
        package_probe = index == len(candidates)
        candidate_policy, candidate_resolution = policy, resolution
        if index:
            candidate_policy = {
                **policy,
                "host_policy": dict(candidate.identity),
                "cxx_flags": [*candidate.flags, "-fopenmp"],
            }
            candidate_resolution = native._retarget_mh0_stage_set(
                resolution, candidate_policy
            )
        if not package_probe:
            resolutions.append((candidate_policy, candidate_resolution))
        options = _foundation_lookup_options(
            candidate_policy,
            cache_root=cache_root,
            compile_on_miss=False,
            stage_jobs=0,
            package_roots=package_roots,
            requested_roots=() if package_probe else requested_roots,
        )
        probe = native._resolve_stage_set(candidate_resolution, options)
        if probe["status"] == "ready" and (
            not package_probe or _stage_set_source(probe) == "package"
        ):
            return {
                "status": "ready",
                "source": _stage_set_source(probe),
                "policy": candidate_policy,
                "resolution": candidate_resolution,
                "lookup": probe,
            }

        if not compile_allowed:
            missing = [
                row["stage"]
                for row in probe.get("outcomes", ())
                if row.get("failed")
                or row.get("status") == "pending"
                or (package_probe and row.get("source") != "package")
            ]
            if missing:
                tier = (
                    candidate.requested + "/" + candidate.selected
                    if candidate
                    else target
                )
                misses.append(f"{tier} missing {', '.join(missing)}")

    if not compile_allowed:
        return {
            "status": "failed",
            "source": "",
            "policy": policy,
            "resolution": resolution,
            "lookup": None,
            "reason": (
                "no source-keyed stage candidate matches and the compile "
                f"policy is {compile_policy!r}"
            )
            + ("; " + "; ".join(misses) if misses else ""),
        }

    last = None
    for candidate_policy, candidate_resolution in resolutions:
        options = _foundation_lookup_options(
            candidate_policy,
            cache_root=cache_root,
            compile_on_miss=True,
            stage_jobs=stage_jobs,
            package_roots=package_roots,
            requested_roots=requested_roots,
        )
        compiled = native._resolve_stage_set(candidate_resolution, options)
        last = compiled
        if compiled["status"] == "ready":
            return {
                "status": "ready",
                "source": _stage_set_source(compiled),
                "policy": candidate_policy,
                "resolution": candidate_resolution,
                "lookup": compiled,
            }
    return {
        "status": "failed",
        "source": "",
        "policy": policy,
        "resolution": resolution,
        "lookup": last,
        "reason": (
            last.get("reason", "stage compilation failed")
            if last is not None
            else "stage compilation failed"
        ),
    }


def _stage_package_candidates(target, precision, package_roots, candidates):
    # The standalone --host-target portable producer records the requested
    # tier as well as the selected tier. Only the native policy engine can
    # admit automatic/portable (v3 CPU, no explicit target or flags). Retain
    # its exact ISA and FP flags when probing the producer's distinct key.
    if (
        target == "host"
        and precision == "float32"
        and package_roots
        and candidates[-1].requested == "automatic"
        and candidates[-1].selected == "portable"
    ):
        return (*candidates, replace(candidates[-1], requested="portable"))

    return candidates


def _stage_set_source(result) -> str:
    """Report the common per-stage origin of one ready lookup result."""

    sources = {
        outcome.get("source", "none")
        for outcome in result.get("outcomes", ())
        if outcome.get("status") != "pending"
    }
    if not sources:
        return "none"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def _foundation_stage_records(result):
    return {outcome["stage"]: dict(outcome["record"]) for outcome in result["outcomes"]}


_PUBLIC_STAGE_REQUEST_KEYS = frozenset(
    {
        "stage",
        "variant",
        "artifact_id",
        "stage_fingerprint",
        "cache_key",
        "so_sha256",
        "cubin_sha256",
        "generator_closure_sha256",
        "path",
        "layout",
        "target",
        "native_source_content_sha256",
        "model_sha256",
        "model_file_sha256",
        "access",
        "access_sha256",
        "launch",
    }
)


def _public_foundation_stage_record(record):
    """Project native lookup metadata to the compiled-request public schema."""

    public = {key: record[key] for key in _PUBLIC_STAGE_REQUEST_KEYS if key in record}
    if record.get("profile", "generic_abi3") != "generic_abi3":
        public["profile"] = record["profile"]
    public["source_origin"] = "renderer"
    public["source_sha256"] = record["full_sha256"]
    return public


def prepare_foundation_pipeline_module(
    evaluator,
    model_data,
    *,
    stage_variants=None,
    cache_root=None,
    edge_tile=64,
    source_root=None,
    profile=None,
    target=None,
    precision=None,
    compile_policy="prepare-on-miss",
    package_roots=None,
):
    from collections.abc import Mapping

    from .foundation_pipeline_source import load_foundation_stage_registry

    if target is None:
        from .pipeline_artifacts import _loaded_pipeline_target

        target = _loaded_pipeline_target()

    payload = model_data.get("foundation_pipeline")
    if payload is None:
        raise ValueError(
            "Foundation pipeline metadata is missing; re-export the MACE checkpoint."
        )
    model_data = dict(model_data)
    model_data["foundation_pipeline"] = validate_foundation_pipeline(
        payload, model=model_data
    )
    validate_foundation_pipeline_model(model_data)

    registry = load_foundation_stage_registry(source_root)
    stage_order = registry.foundation_stage_order(model_data)
    sequence_version = registry.foundation_stage_sequence_version(model_data)
    if profile is None:
        profile = "generic_abi3"
    variants = dict(
        registry.HOST_STAGE_VARIANTS
        if target == "host"
        else registry.DEFAULT_STAGE_VARIANTS
    )
    if stage_variants is not None:
        if not isinstance(stage_variants, Mapping):
            raise ValueError(
                "stage_variants must be a mapping of stage names to variants"
            )
        unknown = set(stage_variants) - set(stage_order)
        if unknown:
            raise ValueError(f"unknown foundation stages: {sorted(unknown)}")
        for stage, variant in stage_variants.items():
            if not isinstance(variant, str) or not variant:
                raise ValueError(
                    f"foundation stage {stage} variant must be a nonempty string"
                )
            variants[stage] = variant

    if precision is None:
        from .pipeline_artifacts import evaluator_precision

        # The bundle is prepared in the evaluator's precision; a caller
        # that already knows it (the prepare engine) passes it explicitly.
        # The caller's own inputs -- the model admission above and the
        # stage-variant map just validated -- refuse by name before any
        # evaluator or precision is consulted.
        precision = evaluator_precision(evaluator)
    # Precision-aware device default for the R1 reverse stage; an explicit
    # ``stage_variants`` request for ``r1_reverse`` still wins over it.
    apply_precision_aware_r1_reverse_default(
        variants,
        device_target=target != "host",
        precision=precision,
        explicit=stage_variants is not None and "r1_reverse" in stage_variants,
    )

    from .jit_prepare_native import native_enabled

    if native_enabled():
        selection = resolve_foundation_stage_set(
            evaluator,
            model_data,
            variants=variants,
            cache_root=cache_root,
            edge_tile=edge_tile,
            registry=registry,
            profile=profile,
            target=target,
            precision=precision,
            compile_policy=compile_policy,
            package_roots=package_roots,
        )
        if selection["status"] != "ready":
            raise RuntimeError(
                selection.get("reason") or "Foundation stage compilation failed."
            )
        lookup = selection["lookup"]
        lookup_stages = _foundation_stage_records(lookup)
        ordered = [lookup_stages[stage] for stage in stage_order]
        evaluator._load_foundation_pipeline_bundle(ordered)
        stages = {
            stage: _public_foundation_stage_record(lookup_stages[stage])
            for stage in stage_order
        }
        result = {
            "status": "ready",
            "pipeline": "mh0",
            "source": selection["source"],
            "stages": stages,
            "layout": sequence_version,
            "precision": selection["policy"]["precision"],
            "scalar": _scalar_policy(selection["policy"]["precision"]),
        }
        if profile != "generic_abi3":
            result["profile"] = profile
        return result

    stages = {}
    for stage in stage_order:
        stages[stage] = prepare_foundation_stage_artifact(
            evaluator,
            model_data,
            stage,
            variant=variants[stage],
            cache_root=cache_root,
            edge_tile=edge_tile,
            registry=registry,
            profile=profile,
            target=target,
            precision=precision,
        )
    evaluator._load_foundation_pipeline_bundle(list(stages.values()))
    result = {
        "status": "ready",
        "stages": stages,
        "layout": sequence_version,
        "precision": precision,
        "scalar": _scalar_policy(precision),
    }
    if profile != "generic_abi3":
        result["profile"] = profile
    return result
