"""One production installer for the MH0 staged bundle.

The calculator, the public ``prepare`` engine, and the test helper all reach
the same native preparation engine; this module owns the ordering they share:
resolve the stage set, admit it all-or-nothing, and (for the calculator path)
prepare the generated-artifact prerequisites around it.  There is no test-only
installer that production clones.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "install_foundation_staged_bundle",
    "load_foundation_stage_bundle",
]


def load_foundation_stage_bundle(
    evaluator: Any,
    model_data: Mapping[str, Any],
    *,
    target: str | None = None,
    stage_variants: Mapping[str, str] | None = None,
    cache_root: str | Path | None = None,
    compile_policy: str = "prepare-on-miss",
    profile: str | None = None,
    edge_tile: int = 64,
    policy_cell: str | None = None,
    package_roots: Any = None,
    deterministic: bool = False,
    precision: str | None = None,
) -> dict[str, Any]:
    """Resolve and load one complete foundation bundle into ``evaluator``.

    ``target`` defaults to the loaded native backend.  The returned mapping is
    the native preparation result: the public stage records, the layout, and
    the source status.  A caller that already holds a generated-artifact
    admission uses this directly; the calculator path is exactly that call.
    ``deterministic`` is the public switch's overlay: each reverse radial
    stage the model's stage order declares takes the ``deterministic``
    variant, overriding the variant map's entry (the recipe's other variants
    stay).
    """

    from . import family_registry
    from .foundation_pipeline_artifact import (
        _foundation_stage_records,
        _public_foundation_stage_record,
        validate_foundation_pipeline_model,
    )
    from .foundation_pipeline_contract import validate_foundation_pipeline
    from .foundation_pipeline_source import load_foundation_stage_registry
    from .foundation_pipeline_stages import (
        _scalar_policy,
        apply_precision_aware_r1_reverse_default,
    )
    from .pipeline_artifacts import (
        _loaded_pipeline_target,
        evaluator_precision,
        resolve_staged_stage_set,
    )
    from .policy import PolicyAdmissionError

    # A recipe's map is complete for its family; a single-layer model declares
    # a strict subset of those stages and rejects the two-layer slots, so the
    # family map is narrowed here. A name the family never declares cannot be
    # narrowed, and a non-mapping cannot be read at all: both are refused
    # before any preparation starts, with the native loader's own wording.
    registry = load_foundation_stage_registry(None)
    stage_order = registry.foundation_stage_order(model_data)
    declared = set(stage_order)
    narrowed = None
    if stage_variants is not None:
        if not isinstance(stage_variants, Mapping):
            raise ValueError(
                "stage_variants must be a mapping of stage names to variants"
            )
        unknown = sorted(set(stage_variants) - set(registry.STAGE_ORDER))
        if unknown:
            raise ValueError(f"unknown foundation stages: {unknown}")
        narrowed = {
            stage: variant
            for stage, variant in stage_variants.items()
            if stage in declared
        }
    if deterministic:
        # The overlay is applied here because only the loader knows the
        # model's stage order: a single-layer model declares no ``r1_reverse``,
        # so the overlay names only stages present and never trips the
        # stage-order validation.
        narrowed = {
            **(narrowed or {}),
            **{
                stage: "deterministic"
                for stage in ("r0_reverse", "r1_reverse")
                if stage in declared
            },
        }

    if target is None:
        target = _loaded_pipeline_target()
    payload = model_data.get("foundation_pipeline")
    if payload is None:
        raise ValueError(
            "Foundation pipeline metadata is missing; re-export the MACE checkpoint."
        )
    validated_model = dict(model_data)
    validated_model["foundation_pipeline"] = validate_foundation_pipeline(
        payload, model=validated_model
    )
    validate_foundation_pipeline_model(validated_model)
    sequence_version = registry.foundation_stage_sequence_version(validated_model)
    resolved_profile = "generic_abi3" if profile is None else profile
    variants = dict(
        registry.HOST_STAGE_VARIANTS
        if target == "host"
        else registry.DEFAULT_STAGE_VARIANTS
    )
    if narrowed is not None:
        for stage, variant in narrowed.items():
            if not isinstance(variant, str) or not variant:
                raise ValueError(
                    f"foundation stage {stage} variant must be a nonempty string"
                )
            variants[stage] = variant
    resolved_precision = (
        evaluator_precision(evaluator) if precision is None else precision
    )
    apply_precision_aware_r1_reverse_default(
        variants,
        device_target=target != "host",
        precision=resolved_precision,
        explicit=narrowed is not None and "r1_reverse" in narrowed,
    )
    entry = family_registry.declared_registry().by_key("MACE")
    try:
        selection = resolve_staged_stage_set(
            entry,
            validated_model,
            evaluator=evaluator,
            target=target,
            precision=resolved_precision,
            stage_variants=variants,
            cache_root=Path(cache_root) if cache_root is not None else None,
            compile_policy=compile_policy,
            edge_tile=edge_tile,
            profile=resolved_profile,
            package_roots=package_roots,
        )
        if selection["status"] != "ready":
            raise RuntimeError(
                selection.get("reason") or "Foundation stage compilation failed."
            )
    except RuntimeError as error:
        if compile_policy == "prepare-on-miss":
            raise
        if package_roots is None:
            from .jit import stage_package_roots

            package_roots = stage_package_roots()
        roots = ", ".join(str(root) for root in package_roots) or "none"
        raise PolicyAdmissionError(
            f"selection policy cell {policy_cell or '<unresolved>'}: no "
            "source-keyed foundation stage artifacts for target "
            f"{target or 'the loaded backend'!r} in the package roots "
            f"({roots}) and the cell's compile policy is {compile_policy!r}. "
            "Install a pre-specialized stage package and point "
            "SYMMETRIX_STAGE_PACKAGE_ROOTS at that root, or select a cell "
            f"whose compile policy is 'prepare-on-miss'. Lookup: {error}"
        ) from error

    lookup_stages = _foundation_stage_records(selection["lookup"])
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
    if resolved_profile != "generic_abi3":
        result["profile"] = resolved_profile
    return result


def install_foundation_staged_bundle(
    calculator: Any,
    *,
    model_data: Mapping[str, Any],
    stage_variants: Mapping[str, str] | None = None,
    target: str | None = None,
    cache_root: str | Path | None = None,
    compile_policy: str = "prepare-on-miss",
    profile: str | None = None,
    edge_tile: int = 64,
    debug_plan: str = "mh0-direct-capacity-retained",
) -> dict[str, Any]:
    """Configure one calculator's evaluator for staged MH0 execution.

    This is the self-contained route a fresh calculator takes: the caller's
    plan request, the generated-artifact pass, the complete stage bundle, and
    the plan resolution.  A calculator that already ran its generated-artifact
    pass calls :func:`load_foundation_stage_bundle` instead, so nothing is
    prepared twice.
    """

    evaluator = calculator.evaluator
    evaluator._set_direct_foundation(True)
    evaluator._set_direct_foundation_pipeline(True)
    evaluator.set_streamed_edges("direct")
    calculator.low_memory_request = calculator.execution_profile == "capacity"
    calculator._configure_jit(
        model_file=str(getattr(calculator, "_staged_model_file", "")),
        model_data=dict(model_data),
        dtype=str(getattr(calculator, "_dtype", "float32")),
        streamed_edges="direct",
    )
    plan_request = getattr(evaluator, "_set_execution_plan_request", None)
    if callable(plan_request):
        plan_request(
            "direct",
            calculator.execution_profile,
            debug_plan,
        )
    prepared = load_foundation_stage_bundle(
        evaluator,
        model_data,
        target=target,
        stage_variants=stage_variants,
        cache_root=cache_root,
        compile_policy=compile_policy,
        profile=profile,
        edge_tile=edge_tile,
    )
    resolve_plan = getattr(evaluator, "_resolve_execution_plan", None)
    if callable(resolve_plan):
        resolve_plan()
    return prepared
