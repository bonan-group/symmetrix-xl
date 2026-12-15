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

import warnings
from collections.abc import Mapping
from typing import Any

from .family_registry import FamilyEntry, StagedDeclaration, StagedOption
from .family_registry import staged_of, staged_option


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
