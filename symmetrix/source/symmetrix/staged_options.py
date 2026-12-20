"""Resolve a staged request against the option table its family entry declares.

The family registry is the one declaration of a staged surface, including the
knobs it accepts, the default each unrequested knob takes, and the callable
that normalizes a requested value.  This module is the frontend half of that
table: it is handed the entry a model resolved to and the options a caller
requested, and returns the canonical mapping with every unrequested key filled
from the declared default.  It imports the registry and nothing else, so
resolving an option never imports a family's staged implementation.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from .family_registry import FamilyEntry, StagedDeclaration, StagedOption
from .family_registry import staged_of, staged_option


_R1_DIRECTIONS = ("r1_forward", "r1_reverse")
_R1_VARIANTS = {
    "adaptive": "adaptive_rows",
    "autotune": "autotune_rows",
    "block": "block_rows",
    "warp": "warp_rows",
}


# Each tunable stage keeps its own generated variant and cache identity.
_AUTOTUNE_VARIANTS = {
    "r0_forward": "autotune",
    "r1_forward": "autotune_rows",
    "r1_reverse": "autotune_rows",
    "r0_reverse": "autotune",
}


def validate_autotune(request: Any) -> bool | tuple[str, ...]:
    """Normalize a boolean or a sequence of stage names."""

    if isinstance(request, bool):
        return request
    if (
        not isinstance(request, Sequence)
        or isinstance(request, (str, bytes, bytearray))
        or any(
            not isinstance(stage, str) or stage not in _AUTOTUNE_VARIANTS
            for stage in request
        )
    ):
        raise ValueError(
            "autotune must be a bool or a sequence of stage names from "
            f"{sorted(_AUTOTUNE_VARIANTS)}"
        )
    if len(set(request)) != len(request):
        raise ValueError("autotune stage names must be unique")
    return tuple(stage for stage in _AUTOTUNE_VARIANTS if stage in request)


def validate_r1_schedule(request: Any) -> str | dict[str, str]:
    """Validate the public spelling and detach mappings from caller state."""

    def schedule(value: Any) -> str:
        if isinstance(value, str) and (value == "auto" or value in _R1_VARIANTS):
            return value
        raise ValueError(
            "r1_schedule must be 'auto', 'adaptive', 'autotune', 'block' or 'warp'"
        )

    if not isinstance(request, Mapping):
        return schedule(request)
    if not request or any(stage not in _R1_DIRECTIONS for stage in request):
        raise ValueError("r1_schedule expects r1_forward and/or r1_reverse")
    values = {stage: schedule(value) for stage, value in request.items()}
    return "auto" if all(value == "auto" for value in values.values()) else values


def r1_schedule_variants(
    request: str | Mapping[str, str],
    *,
    target: str,
    precision: str,
    single_layer: bool,
    deterministic: bool,
    stage_variants: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return only explicit changes so automatic directions keep the recipe."""

    from .pipeline_targets import is_cuda_stage_target

    if isinstance(request, str):
        request = dict.fromkeys(_R1_DIRECTIONS, request)
    variants = {
        stage: _R1_VARIANTS[schedule]
        for stage, schedule in request.items()
        if schedule != "auto"
    }
    if not variants:
        return {}
    if single_layer or not is_cuda_stage_target(target) or precision != "float32":
        raise ValueError("r1_schedule requires a two-layer CUDA float32 model")
    if deterministic and "r1_reverse" in variants:
        raise ValueError(
            "deterministic execution requires r1_schedule 'auto' for r1_reverse"
        )
    for stage, variant in variants.items():
        if (
            stage_variants
            and stage in stage_variants
            and stage_variants[stage] != variant
        ):
            raise ValueError(f"r1_schedule conflicts with stage_variants for {stage}")
    return variants


def radial_schedule_variants(
    r1_schedule: str | Mapping[str, str],
    autotune: bool | tuple[str, ...],
    *,
    target: str,
    precision: str,
    single_layer: bool,
    deterministic: bool,
    stage_variants: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Combine explicit R1 schedules and the general staged tuning request."""

    from .pipeline_targets import is_cuda_stage_target

    r1_variants = r1_schedule_variants(
        r1_schedule,
        target=target,
        precision=precision,
        single_layer=single_layer,
        deterministic=deterministic,
        stage_variants=stage_variants,
    )
    stages = tuple(_AUTOTUNE_VARIANTS) if autotune is True else autotune or ()
    explicit = stage_variants or {}
    selected = {
        stage
        for stage, variant in _AUTOTUNE_VARIANTS.items()
        if explicit.get(stage) == variant
    }
    selected.update(stages)
    if selected:
        if single_layer or not is_cuda_stage_target(target) or precision != "float32":
            raise ValueError("autotune requires a two-layer CUDA float32 model")
        if deterministic and any(stage.endswith("_reverse") for stage in selected):
            raise ValueError(
                "deterministic execution requires autotune to select "
                "forward stages only"
            )
    for stage in stages:
        expected = _AUTOTUNE_VARIANTS[stage]
        if stage in explicit and explicit[stage] != expected:
            raise ValueError(f"autotune conflicts with stage_variants for {stage}")
        if stage in r1_variants and r1_variants[stage] != expected:
            raise ValueError(f"autotune conflicts with r1_schedule for {stage}")
    return {
        **r1_variants,
        **{
            stage: variant
            for stage, variant in _AUTOTUNE_VARIANTS.items()
            if stage in selected
        },
    }


def _read_schedule_records(
    fields: Mapping[str, str], stages: Sequence[str]
) -> dict[str, dict[str, Any]]:
    return {
        stage: json.loads(record)
        for stage in stages
        if (record := fields.get(f"{stage}_schedule"))
    }


def read_autotune_report(fields: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Decode native schedule records that have an autotuning decision."""

    return {
        stage: record
        for stage, record in _read_schedule_records(
            fields, tuple(_AUTOTUNE_VARIANTS)
        ).items()
        if "tuning" in record
    }


def read_r1_schedule_report(fields: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Decode the available native schedule records from a cursor or evaluator."""

    return _read_schedule_records(fields, _R1_DIRECTIONS)


def resolve_staged_options(
    entry: FamilyEntry,
    request: Mapping[str, Any] | None,
    *,
    aliases: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve ``request`` and the explicitly passed ``aliases`` for ``entry``.

    ``request`` names canonical options of the entry's staged table; ``None``
    means the caller staged nothing, so every declared default is returned.  A
    non-mapping request, an unknown key, and a key belonging to another
    family's staged surface all raise ``ValueError`` naming the family and the
    accepted option set.

    ``aliases`` maps a deprecated keyword spelling to the value the caller
    passed.  Each alias is validated by the option the entry publishes for it
    and emits exactly one ``DeprecationWarning`` naming the canonical
    replacement.  Passing the canonical key in ``request`` and its deprecated
    alias is a conflict, so the pair is refused instead of quietly resolving
    to one of the two values.
    """

    declaration = staged_of(entry)
    family = entry.key.lower()
    if request is None:
        requested: Mapping[str, Any] = {}
    elif isinstance(request, Mapping):
        requested = request
    else:
        raise ValueError(
            f"execution_staged must be a mapping of {family} staged option "
            f"names to values, not {type(request).__name__}."
        )

    resolved = {option.name: option.default for option in declaration.options}
    for name, value in requested.items():
        option = _requested_option(entry, declaration, name)
        resolved[option.name] = option.validate(value)

    for alias, value in aliases.items():
        option = _aliased_option(entry, declaration, alias)
        if option.name in requested:
            raise ValueError(
                f"family {family!r}: the staged option {option.name!r} was "
                f"passed both through execution_staged and as its deprecated "
                f"alias {alias!r}; pass the canonical key once."
            )
        resolved[option.name] = option.validate(value)
        warnings.warn(
            f"{alias} is deprecated; pass {option.name!r} through "
            "execution_staged instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    return resolved


def _requested_option(
    entry: FamilyEntry, declaration: StagedDeclaration, name: Any
) -> StagedOption:
    """Return the option ``name`` reads, naming the family when it is absent."""

    try:
        return staged_option(declaration, name)
    except ValueError:
        accepted = sorted(option.name for option in declaration.options)
        raise ValueError(
            f"family {entry.key.lower()!r} declares no staged option {name!r}; "
            f"accepted options are {accepted}"
        ) from None


def _aliased_option(
    entry: FamilyEntry, declaration: StagedDeclaration, alias: Any
) -> StagedOption:
    """Return the option ``alias`` spells, naming the family when absent."""

    for option in declaration.options:
        if option.alias == alias:
            return option
    declared = sorted(
        option.alias for option in declaration.options if option.alias is not None
    )
    raise ValueError(
        f"family {entry.key.lower()!r} declares no deprecated staged option "
        f"{alias!r}; the deprecated aliases are {declared}"
    )
