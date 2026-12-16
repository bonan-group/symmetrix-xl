"""Model-type schema registry: one schema module per prepared model_type.

The target branch's contract modules do not export a ``MODEL_TYPE`` literal
(the family registry owns detection), so the registry keys its table by the
prepare pipeline's model-type spellings and refuses everything else by name.
The retained non-staged families -- ``MACEField``, ``MACELES`` and
``MACE_Polar`` -- are dispatched by the target family registry in
``symmetrix.prepare``; each one's explicit stage request is answered by the
policy's stage-recipe table. ``MACEField`` has no prepare schema and no
policy cell. ``MACELES`` and ``MACE_Polar`` keep a prepare schema entry for
the bundle their explicit stage request selects: ``mh0`` for MACELES and
``polar`` -- the MH-1 backbone's stage set -- for MACE_Polar. Neither family
has a policy cell, so an unqualified request keeps its retained non-staged
route and the staged route is explicit.
"""

from . import (
    mace_execution_contract,
    mace_nonlinear_execution_contract,
    mace_polar_schema,
)

_SCHEMAS = {
    "MACE": mace_execution_contract,
    "MACE_Nonlinear": mace_nonlinear_execution_contract,
    "MACELES": mace_execution_contract,
    "MACE_Polar": mace_polar_schema,
}
KNOWN_MODEL_TYPES = frozenset(_SCHEMAS)

# Pipeline name per prepared model_type; consumed by the public prepare
# dispatch in ``symmetrix.prepare``.
PIPELINE_NAMES = {
    "MACE": "mh0",
    "MACE_Nonlinear": "mh1",
    "MACELES": "mh0",
    "MACE_Polar": "polar",
}


def schema_for(model_type: str):
    try:
        return _SCHEMAS[model_type]
    except KeyError:
        raise ValueError(
            f"unknown model_type {model_type!r}; known types: "
            + ", ".join(sorted(_SCHEMAS))
        ) from None


__all__ = ["KNOWN_MODEL_TYPES", "PIPELINE_NAMES", "schema_for"]
