"""Prepare and resolve MH1 pipeline stage artifacts.

The MH1 counterpart of ``foundation_pipeline_artifact``: the render -> compile
-> record flow for one stage artifact (the parity oracle), and the source-keyed
per-stage resolution the calculator uses for staged execution
(``resolve_mh1_stage_set_bundle``). Stage identity is the semantic generated
source; there is no request or bundle key on this path.

Two deliberate properties:

- **The flow is the production flow, not a rehearsal.** Fingerprint, render,
  compile, and record are the same steps every stage family runs unchanged;
  both extracted families (r in Task 4, m in Task 5) now have native bodies,
  and a stage whose body has not landed would still be refused by the native
  renderer's "declared but not yet rendered" seam, so no MH1 artifact is ever
  recorded with a body that does not exist.
- **Every rejection is before publication.** A stage whose renderer has not
  landed, a variant outside the family's declared vocabulary, or a target
  outside the ABI's two is refused before anything is written to the cache,
  so a failed prepare leaves no half-built artifact behind.

Artifact identity follows the render-first-then-match rule (spec :215-279): the
stage fingerprint is the matching token, computed from the stage's own
parameters; the whole-module generator identity appears nowhere. The topology
the fingerprint covers — and the descriptor, record, and cache key embed — is
derived from the model's own v4 contract (``model_stage_topology``), never from
a family literal, so an artifact can never claim a shape the loaded model does
not carry. The MH1 stage family keeps its own build identity and operator kind,
so an MH1 stage cache key can never collide with an MH0 one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from .foundation_pipeline_artifact import (
    _canonical_fingerprint,
    _cuda_identity_record,
    _model_file_sha256,
    _native_bridge_sha256,
    _stage_access_identity,
)
from .mh1_pipeline_stages import (
    STAGE_ABI,
    STAGE_BUILD,
    generator_closure_sha256,
    get_stage_spec,
    git_provenance,
    model_stage_topology,
    render_mh1_pipeline_stage,
)
from .mh1_pipeline_topology import mh1_pipeline_sequence_version
from .pipeline_target import derive_target, target_environment
from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target

# Model keys each stage family's rendered body reads. A stage artifact's cache
# key must move when its own inputs move and not when an unrelated tensor does,
# so the model identity is projected per family; the layer selects the
# per-layer entry of the tables that repeat over the contract.
#
# Finalized per family as the renderer bodies landed (Ruling 14): both the
# radial body and the message body (the M2 debt-wave renderers) read the
# interaction's UVU
# structure — paths, offsets, multiplicities, sparse Wigner terms, and the
# weight extent — which is a pure function of the raw ``interactions`` entry
# for that layer. The message contraction consumes the per-edge weights as a
# launch tensor (the ``c`` stage's product), not the model's ``products``
# tables, so no second model key enters either projection. The conditioning
# body (M3 Task 2) reads the same interaction entry's conditioner MLPs. The
# node-program body (M3 Task 3) reads the interaction entry's five node
# linears, gate, and normalization scalars plus the layer's product
# (``products``), and nothing else: the readout blocks belong to the readout
# artifact and the node-embedding table to the ``e`` interlude, so neither
# shapes an ``h`` body nor re-keys an ``h`` artifact. The readout body
# (M3 Task 4) reads both layers' readout blocks — the artifact is ONE
# model-wide module (Ruling 3), so its identity keys on the whole
# ``readouts`` list and re-keys when either layer's blocks move.
_STAGE_SOURCE_KEYS = {
    "radial": ("interactions",),
    "conditioning": ("interactions",),
    "message": ("interactions",),
    "node_program": ("interactions", "products"),
    "readout": ("readouts",),
}


def _host_policy_for_precision(candidate, precision):
    """One host policy identity and flag tuple for a pipeline precision.

    The FP32 route keeps the policy exactly as resolved (fast-math is its
    documented contract). The FP64 route must not: the plan's full-FP64 row
    forbids fast-math, so the resolved flags lose their fast-math spelling and
    gain the strict IEEE pair. The resulting identity is what the artifact's
    cache key records, so the two precisions never share a compiled artifact.
    """

    flags = tuple(str(flag) for flag in candidate.flags)
    identity = dict(candidate.identity)
    if precision == "float64":
        flags = tuple(
            flag for flag in flags if flag not in ("-ffast-math", "-Ofast")
        ) + ("-fno-fast-math", "-ffp-contract=off")
        identity = {**identity, "flags": list(flags)}
    return identity, flags


def _device_policy_for_precision(options, precision):
    """The NVRTC option vector of a device stage precision.

    The FP32 route is the caller's vector verbatim (the device stage key is
    the pinned FP32 one). The FP64 route must not compile with fast-math, so it
    drops ``--use_fast_math`` and gains the strict IEEE set; the mirror of
    ``artifactprepare::precision_nvrtc_options`` in the native stage path, so
    the policy recorded here and the compile command agree option for option.
    """

    flags = [str(flag) for flag in options]
    if precision != "float64":
        return flags
    strict = [flag for flag in flags if flag != "--use_fast_math"]
    for required in (
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--ftz=false",
    ):
        if required not in strict:
            strict.append(required)
    return strict


def _hip_device_policy_for_precision(options, precision):
    flags = [str(flag) for flag in options]
    if precision != "float64":
        return flags
    strict = [flag for flag in flags if flag not in ("--use_fast_math", "-ffast-math")]
    for required in ("-ffp-model=strict", "-ffp-contract=off"):
        if required not in strict:
            strict.append(required)
    return strict


def _stage_model_identity(model_data: Mapping, spec) -> dict:
    """Return only the model data that this stage's rendered source reads."""

    from .mh1_pipeline_topology import LAYER_COUNT

    identity: dict = {}
    model_wide = spec.kind == "readout"
    for key in _STAGE_SOURCE_KEYS[spec.kind]:
        value = model_data.get(key)
        # The readout is ONE model-wide artifact covering both layers
        # (Ruling 3): its identity keeps the whole per-layer list instead of
        # slicing to the slot's layer (which is 0 by sequence declaration).
        if not model_wide and isinstance(value, list) and len(value) == LAYER_COUNT:
            identity[key] = value[spec.layer]
        else:
            identity[key] = value
    return identity


def mh1_stage_fingerprint(
    stage: str,
    *,
    variant: str,
    model_data: Mapping,
    target: str,
    precision: str = "float32",
) -> dict:
    """Return one stage's fingerprint inputs and its canonical digest.

    The digest is the artifact's matching token: it covers the stage's own
    identity (name, packed stage code, kind, layer, direction), the ABI and
    layout it was rendered against, the emitted topology derived from the
    model's own contract, the target, the pipeline's scalar precision, and the
    projected model identity - and nothing about the whole-module path. The
    precision is part of the semantic identity because the rendered body's
    `Scalar` alias, its math spelling, and its arena width all follow it, so an
    FP32 and an FP64 stage can never alias. ``target`` is required: a CUDA
    target is the loaded device's own ``sm_<cc>``, so no architecture is
    assumed here.
    """

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(
            f"MH1 stage target must be host, sm_<arch>, or gfx<arch>; got {target!r}"
        )
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"MH1 stage precision must be float32 or float64; got {precision!r}"
        )
    spec = get_stage_spec(stage)
    if variant not in spec.variants:
        raise ValueError(
            f"MH1 stage {stage} does not support variant {variant!r}; "
            f"declared variants are {list(spec.variants)}"
        )
    emitted_topology = model_stage_topology(stage, model_data)
    model_identity = _stage_model_identity(model_data, spec)
    model_digest = _canonical_fingerprint(model_identity)
    payload = {
        "stage": stage,
        "variant": variant,
        "abi": spec.abi,
        "abi_version": spec.abi_version,
        "stage_code": spec.stage_code,
        "kind": spec.kind,
        "layer": spec.layer,
        "direction": spec.direction,
        "layout": spec.layout,
        "topology": emitted_topology,
        "target": target,
        "precision": precision,
        "model": model_digest,
    }
    return {
        "payload": payload,
        "digest": _canonical_fingerprint(payload),
        "model_digest": model_digest,
        "topology": emitted_topology,
    }


def prepare_mh1_pipeline_stage_artifact(
    model_data,
    stage,
    *,
    variant=None,
    cache_root=None,
    source_root=None,
    target,
    evaluator=None,
    host_target=None,
    model_file_sha256=None,
    precision="float32",
    source_override=None,
    _stage_fingerprint=None,
):
    """Build one MH1 stage artifact with stage-local identity and provenance.

    ``target`` is the staged target: a CUDA ``sm_<cc>`` spelling compiles the
    rendered device translation unit through NVRTC, and it is the loaded
    device's own compute capability, so a request that disagrees with the
    device is refused by name; ``target="host"`` compiles the same stage
    identity into a host shared library. Both refuse before writing anything
    for a stage whose renderer has not landed. The identity the artifact
    records and embeds is derived from the model's own contract, so it agrees
    with the packet the bundle manifest declares whether this entry point or
    the bundle flow built the artifact. ``host_target`` overrides the host JIT
    policy request (a package tier such as ``portable``); it is the same field
    the native arm receives, so both prepare arms key the identical artifact.
    ``model_file_sha256`` overrides the identity the record names (a record
    field only, never a cache-key input); the bundle flow passes the model
    file's canonical digest so both arms write the same record.

    ``source_override`` supplies the stage body instead of rendering it, for
    the replay harness: one kernel body can then be edited and compiled
    without a C++ rebuild. It requires an explicit ``cache_root`` and is
    refused against the production cache root, because an artifact built from
    a caller's text must never be reachable from a production request; the
    record keeps the model-derived ``stage_fingerprint`` (model identity, not
    body identity) and adds ``source_origin``/``source_sha256`` so the body
    that produced the artifact is named. The cache key already covers the
    source digest, so a candidate can never collide with a renderer entry.
    """

    from . import symmetrix as native
    from .pipeline_targets import is_cuda_stage_target, is_gfx_stage_target
    from .jit import (
        default_jit_cache_root,
        jit_cache_root,
        native_source_content_sha256,
        prepare_hiprtc_jit_artifact,
        prepare_jit_artifact,
        prepare_nvrtc_jit_artifact,
    )

    if (
        target != "host"
        and not is_cuda_stage_target(target)
        and not is_gfx_stage_target(target)
    ):
        raise ValueError(
            f"MH1 stage target must be host, sm_<arch>, or gfx<arch>; got {target!r}"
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
        # A symlink or a ``..`` spelling of the production root is the
        # production root: compare the paths the filesystem resolves to, not
        # the strings the caller wrote.
        if resolved.expanduser().resolve() == production.expanduser().resolve():
            raise ValueError(
                "a caller-supplied stage body may not compile into the "
                f"production cache root {production} (resolved from the "
                f"request: {resolved}); pass a private cache_root"
            )
    spec = get_stage_spec(stage)
    if variant is None:
        variant = spec.variants[0]
    artifact_id = f"{stage}:{variant}"
    fingerprint = mh1_stage_fingerprint(
        stage,
        variant=variant,
        model_data=model_data,
        target=target,
        precision=precision,
    )
    if _stage_fingerprint is not None:
        # Native stage-set resolution owns production identity. The Python
        # projection above remains useful for standalone tests, but must not
        # rename a caller-supplied body rendered by the native resolver.
        fingerprint["digest"] = str(_stage_fingerprint)
    topology = fingerprint["topology"]
    if source_override is None:
        # Render first: the native renderer is the single source of which
        # stages have a body, and it refuses descriptively (naming the stage,
        # the kind, and the milestone) for every stage whose renderer has not
        # landed. A refusal here therefore publishes nothing.
        source = render_mh1_pipeline_stage(
            model_data,
            stage,
            variant=variant,
            artifact_id=artifact_id,
            stage_fingerprint=fingerprint["digest"],
            target=target,
            precision=precision,
        )
    else:
        source = str(source_override)
    # Validate the markers before anything is written: a body whose metadata
    # block is not its final content, or that carries two, is refused here by
    # name instead of failing inside the compiler spawn.
    native._stage_source_identity(source)
    build = {
        **dict(STAGE_BUILD),
        "precision": precision,
        "request": dict(fingerprint["payload"]),
        "jit_generation_version": native._required_jit_generation_version(),
    }
    native_digest = native_source_content_sha256(native)
    bridge_digest = _native_bridge_sha256(evaluator, native_digest)
    # The same object jit_stage_bundle.cpp builds for every stage (host and
    # device): the record below and the native engine's records must match
    # byte for byte, and the host compile identity travels with the package
    # bundle so a pre-specialized build is auditable.
    provenance = {
        "target": target,
        "git": git_provenance(source_root),
        "generator_closure_sha256": generator_closure_sha256(),
        "source_content_sha256": native_digest,
        "native_source_content_sha256": bridge_digest,
        "model": fingerprint["model_digest"],
        "stage": stage,
        "variant": variant,
    }
    artifact_name = f"mh1_stage_{stage}_{variant}" + (
        "_host" if target == "host" else ""
    )
    if precision != "float32":
        artifact_name += f"_{precision}"
    if target == "host":
        from .jit import (
            _compiler_argv,
            detect_cpu_identity,
            host_tier_name,
            probe_compiler_identity,
            resolve_host_jit_policy,
        )

        policy = resolve_host_jit_policy(_compiler_argv(None), target=host_target)
        host_identity, precision_flags = _host_policy_for_precision(policy, precision)
        host_flags = (*precision_flags, "-fopenmp")
        build = {
            **build,
            "host_jit_policy": host_identity,
            "host_jit_openmp": True,
        }
        provenance.update(
            {
                "host_jit_policy": host_identity,
                "host_tier": host_tier_name(policy),
                "compiler": probe_compiler_identity(None)[1],
                "cpu": detect_cpu_identity(),
                "cxx_flags": list(host_flags),
                "precision": precision,
            }
        )
        result = prepare_jit_artifact(
            source,
            abi=dict(STAGE_ABI),
            build=build,
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
            cxx_flags=host_flags,
        )
    elif is_cuda_stage_target(target):
        device_target = target_environment(evaluator, target)[1]
        # FP32 keeps this path's historical default option vector; an FP64
        # stage passes the strict IEEE set the bundle path records too.
        device_options = (
            {"nvrtc_options": tuple(_device_policy_for_precision((), precision))}
            if precision == "float64"
            else {}
        )
        result = prepare_nvrtc_jit_artifact(
            source,
            abi=dict(STAGE_ABI),
            build=build,
            compute_capability=device_target,
            target=device_target,
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
            **device_options,
        )
    else:
        device_target = target_environment(evaluator, target)[1]
        result = prepare_hiprtc_jit_artifact(
            source,
            abi=dict(STAGE_ABI),
            build=build,
            target=device_target,
            hiprtc_options=tuple(_hip_device_policy_for_precision((), precision)),
            source_content_sha256=native_digest,
            cache_root=cache_root,
            artifact_name=artifact_name,
        )
    if not result.available or result.artifact_path is None:
        raise RuntimeError(result.reason or "MH1 stage compilation failed.")
    artifact = Path(result.artifact_path)
    access_json, access_sha256 = _stage_access_identity(spec)
    record = {
        "stage": stage,
        "kind": spec.kind,
        "layer": spec.layer,
        "direction": spec.direction,
        "stage_code": spec.stage_code,
        "variant": variant,
        "artifact_id": artifact_id,
        "stage_fingerprint": fingerprint["digest"],
        "path": str(artifact),
        "cache_key": result.cache_key,
        "generator_closure_sha256": provenance["generator_closure_sha256"],
        "native_source_content_sha256": bridge_digest,
        "layout": spec.layout,
        "target": target,
        "model_sha256": _canonical_fingerprint(model_data),
        "model_file_sha256": model_file_sha256
        or _model_file_sha256(
            evaluator, _canonical_fingerprint({"model_file": model_data})
        ),
        "topology": topology,
        "access": access_json,
        "access_sha256": access_sha256,
    }
    artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    record["so_sha256" if target == "host" else "cubin_sha256"] = artifact_digest
    # The JIT policy outcome for this stage (built vs cached): the bundle
    # consumer reports prepare-on-miss honestly (M3 Task 6) without a second
    # cache probe. Additive record field; admission ignores it.
    record["build_status"] = result.status
    # Which body produced this artifact: the renderer's, or the caller's. The
    # stage fingerprint stays model identity, so this pair is the only thing
    # that distinguishes a candidate from a production artifact in a record.
    # ``source_sha256`` is the digest of the bytes that compiled - the rendered
    # body on the renderer path, the caller's text on the override path - so a
    # ledger row joins to the fixture's ``sources`` entry and to the candidate
    # file on disk. The cache key's identity is the narrower semantic digest,
    # where a body and the same body plus its generated metadata block agree.
    # Additive record fields; admission ignores them.
    record["source_origin"] = "renderer" if source_override is None else "override"
    record["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return record


def _stage_render_payload(stage: str, spec, model_data) -> dict:
    """Test oracle only: the projected renderer payload for one stage family.

    Production MH1 stage projection is native (``_resolve_mh1_stage_set``);
    the bundle request no longer consumes a Python payload. This helper is
    retained beside the legacy Python renderer solely so the parity suite can
    pin every native payload digest against the projection the Python path
    produced before the Task 3 cutover. Do not wire production back through it.
    """

    from . import mh1_pipeline_stages as registry

    if spec.kind == "radial":
        return registry._radial_render_payload(model_data, spec.layer)
    if spec.kind == "conditioning":
        return registry._conditioning_render_payload(model_data, spec.layer)
    if spec.kind == "node_program":
        return registry._node_program_render_payload(
            model_data,
            spec.layer,
            with_product_tree=True,
        )
    if spec.kind == "readout":
        return registry._readout_render_payload(model_data)
    return registry._message_render_payload(model_data, spec.layer)


def _mh1_stage_set_policy(
    model_data,
    *,
    variants,
    source_root,
    target,
    evaluator,
    model_file_sha256=None,
    candidate=None,
    precision="float32",
):
    """The high-level StageSetPolicy for one compiler-free source candidate."""

    from . import symmetrix as native
    from .jit import native_source_content_sha256
    from .pipeline_targets import is_cuda_stage_target

    if precision not in ("float32", "float64"):
        raise ValueError(
            f"MH1 stage-set precision must be float32 or float64; got {precision!r}"
        )
    native_digest = native_source_content_sha256(native)
    recorded_file_sha256 = (
        model_file_sha256
        if model_file_sha256 is not None
        else _model_file_sha256(
            evaluator, _canonical_fingerprint({"model_file": model_data})
        )
    )
    policy = {
        "target": target,
        "precision": precision,
        "variants": dict(variants),
        "abi_header_path": str(Path(__file__).with_name("mh1_pipeline_abi.h")),
        "abi": dict(STAGE_ABI),
        "build_base": {**dict(STAGE_BUILD), "precision": precision},
        "jit_generation_version": native._required_jit_generation_version(),
        "sequence_version": mh1_pipeline_sequence_version(),
        "source_content_sha256": native_digest,
        "native_source_content_sha256": _native_bridge_sha256(evaluator, native_digest),
        "generator_closure_sha256": generator_closure_sha256(),
        "git_provenance": git_provenance(source_root),
        "model_sha256": _canonical_fingerprint(model_data),
        "model_file_sha256": recorded_file_sha256,
    }
    if target == "host":
        if candidate is None:
            from .jit import host_policy_candidates

            candidates = host_policy_candidates()
            if not candidates:
                raise RuntimeError(
                    "host automatic policy produced no CPU source candidate"
                )
            candidate = candidates[0]
        host_identity, precision_flags = _host_policy_for_precision(
            candidate, precision
        )
        policy["host_policy"] = host_identity
        policy["cxx_flags"] = [*precision_flags, "-fopenmp"]
    elif is_cuda_stage_target(target):
        policy["compute_capability"] = _cuda_identity_record(
            target_environment(evaluator, target)[1]
        )
        policy["nvrtc_options"] = _device_policy_for_precision((), precision)
    else:
        policy["runtime_target"] = target_environment(evaluator, target)[1]
        policy["hiprtc_options"] = _hip_device_policy_for_precision((), precision)
    return policy


def _mh1_lookup_options(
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


def resolve_mh1_stage_set_bundle(
    model_data,
    *,
    evaluator,
    target,
    compile_policy,
    stage_variants=None,
    source_root=None,
    model_identity=None,
    stage_jobs=4,
    package_roots=None,
    requested_roots=(),
    cache_root=None,
    precision="float32",
):
    """Resolve one ordered MH1 stage-key vector without a second policy engine.

    ``package_roots`` defaults to the installed package roots followed by the
    environment list (``jit.stage_package_roots``); an explicit sequence (even
    an empty one) is used verbatim.

    Each stage is resolved independently in requested -> installed package ->
    user cache -> compile-on-miss order. CPU ``automatic`` derives native then
    portable candidates from one render (only the semantic target-policy block
    changes) and probes without a compiler; compilation follows only after
    every candidate misses. On eligible hosts FP32 also probes a complete
    explicitly portable package before compiling. This extra identity is
    never used for compilation. Explicit native/portable/target:<isa>/flags have
    one candidate and never fall back. A CUDA target has no portability
    fallback.
    """

    from . import symmetrix as native
    from .jit import host_policy_candidates, stage_package_roots

    if precision not in ("float32", "float64"):
        raise ValueError(
            f"MH1 stage-set precision must be float32 or float64; got {precision!r}"
        )
    if package_roots is None:
        package_roots = stage_package_roots()

    from .pipeline_targets import is_cuda_stage_target

    if is_cuda_stage_target(target):
        # The staged target follows the loaded device: a spelling that
        # disagrees with the device is refused by name here, before any cache
        # probe or compiler launch.
        target = derive_target(evaluator, target)

    variants = dict(stage_variants or {})
    if target == "host":
        candidates = host_policy_candidates()
        if not candidates:
            raise RuntimeError("host automatic policy produced no CPU source candidate")
    else:
        candidates = (None,)

    policy = _mh1_stage_set_policy(
        model_data,
        variants=variants,
        source_root=source_root,
        target=target,
        evaluator=evaluator,
        model_file_sha256=model_identity,
        candidate=candidates[0],
        precision=precision,
    )
    resolution = native._resolve_mh1_stage_set(model_data, policy)
    # The standalone --host-target portable producer records the requested
    # tier as well as the selected tier. Only the native policy engine can
    # admit automatic/portable (v3 CPU, no explicit target or flags). Retain
    # its exact ISA and FP flags when probing the producer's distinct key.
    probes = candidates
    if (
        target == "host"
        and precision == "float32"
        and package_roots
        and candidates[-1].requested == "automatic"
        and candidates[-1].selected == "portable"
    ):
        probes = (*candidates, replace(candidates[-1], requested="portable"))

    compile_allowed = compile_policy == "prepare-on-miss"
    resolutions = []
    for index, candidate in enumerate(probes):
        package_probe = index == len(candidates)
        candidate_policy, candidate_resolution = policy, resolution
        if index:
            identity, flags = _host_policy_for_precision(candidate, precision)
            candidate_policy = {
                **policy,
                "host_policy": identity,
                "cxx_flags": [*flags, "-fopenmp"],
            }
            candidate_resolution = native._retarget_mh1_stage_set(
                resolution, candidate_policy
            )
        if not package_probe:
            resolutions.append((candidate_policy, candidate_resolution))
        options = _mh1_lookup_options(
            candidate_policy,
            cache_root=cache_root,
            compile_on_miss=False,
            stage_jobs=0,
            package_roots=package_roots,
            requested_roots=() if package_probe else requested_roots,
        )
        probe = native._resolve_stage_set(candidate_resolution, options)
        # The scheduler can also return user-cache or mixed hits on a
        # read-only probe. Keep those scoped to the original candidates.
        if probe["status"] == "ready" and (
            not package_probe or _mh1_stage_set_source(probe) == "package"
        ):
            return {
                "status": "ready",
                "source": _mh1_stage_set_source(probe),
                "policy": candidate_policy,
                "resolution": candidate_resolution,
                "lookup": probe,
            }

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
            ),
        }

    last = None
    for candidate_policy, candidate_resolution in resolutions:
        options = _mh1_lookup_options(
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
                "source": _mh1_stage_set_source(compiled),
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


def _mh1_stage_set_source(result) -> str:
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


__all__ = [
    "mh1_stage_fingerprint",
    "prepare_mh1_pipeline_stage_artifact",
    "resolve_mh1_stage_set_bundle",
]
