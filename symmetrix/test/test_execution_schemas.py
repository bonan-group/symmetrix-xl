"""The model-type schema registry that dispatches the public prepare entry.

The registry is the only place the prepare engine asks which contract schema a
model file's ``model_type`` names.  The target branch's contract modules carry
no ``MODEL_TYPE`` literal, so the registry owns the prepare-pipeline keys and
refuses every other model type by name. ``MACEField`` has no entry and is
dispatched by the target family registry. ``MACELES`` and ``MACE_Polar`` keep
an entry for the bundle their explicit stage request selects -- ``mh0`` and
``polar`` -- with no policy cell, so an unqualified request keeps the
family's retained non-staged route.
"""

import pytest
from symmetrix import (
    mace_execution_contract,
    mace_nonlinear_execution_contract,
    mace_polar_schema,
)
from symmetrix.execution_schemas import KNOWN_MODEL_TYPES, PIPELINE_NAMES, schema_for


def test_schema_for_dispatches_on_model_type():
    assert schema_for("MACE") is mace_execution_contract
    assert schema_for("MACE_Nonlinear") is mace_nonlinear_execution_contract
    assert schema_for("MACELES") is mace_execution_contract
    assert schema_for("MACE_Polar") is mace_polar_schema


def test_schema_for_rejects_unknown_model_type_descriptively():
    with pytest.raises(ValueError, match="unknown model_type 'MACE_Unlisted'"):
        schema_for("MACE_Unlisted")
    with pytest.raises(
        ValueError, match="known types: MACE, MACELES, MACE_Nonlinear, MACE_Polar"
    ):
        schema_for("MACEField")


def test_known_model_types_cover_every_prepare_pipeline():
    """Both retained staged families declare a prepare schema and a pipeline.

    ``MACELES`` admits the explicit MH0 stage request; ``MACE_Polar`` gained a
    prepare schema and the ``polar`` pipeline name for its staged backbone
    route. Neither family has a policy cell, so an unqualified request keeps
    its retained non-staged route.
    """

    assert KNOWN_MODEL_TYPES == {
        "MACE",
        "MACE_Nonlinear",
        "MACELES",
        "MACE_Polar",
    }
    assert PIPELINE_NAMES == {
        "MACE": "mh0",
        "MACE_Nonlinear": "mh1",
        "MACELES": "mh0",
        "MACE_Polar": "polar",
    }
