"""Contract tests for the staged bundle's stage-variant mapping.

The variant map is narrowed to the stages a model declares, so the installer
has to reject a map it cannot narrow: a non-mapping, and a stage name the
foundation family does not declare.  Both are refused before any native
preparation starts, so these run without a device backend.
"""

import pytest

from symmetrix.foundation_pipeline_stages import STAGE_ORDER, foundation_stage_order
from symmetrix.staged_bundle import load_foundation_stage_bundle

TWO_LAYER = {"num_interactions": 2}


def test_non_mapping_stage_variants_is_refused():
    with pytest.raises(ValueError, match="stage_variants must be a mapping"):
        load_foundation_stage_bundle(None, TWO_LAYER, stage_variants=[])


def test_stage_name_outside_the_family_is_refused():
    with pytest.raises(ValueError, match=r"unknown foundation stages: \['unknown'\]"):
        load_foundation_stage_bundle(
            None, TWO_LAYER, stage_variants={"unknown": "baseline"}
        )


def test_complete_family_map_is_narrowed_for_a_single_layer_model():
    """A single-layer model declares a subset, so the family map is narrowed.

    The two-layer slots are dropped rather than refused, so a complete family
    map still reaches the native loader.  The loader checks the stage names
    before it validates values, so the message it produces here can only be
    the declared ``r0_forward`` value check once the undeclared slots have
    been dropped: forwarding the family map verbatim would instead be refused
    with ``unknown foundation stages``.  Asserting that exact value-check
    message is therefore what distinguishes narrowing from forwarding.  A
    name the family never declares stays refused.
    """

    from test_single_layer_foundation_pipeline import _executable_single_layer_model

    model = _executable_single_layer_model()
    declared = foundation_stage_order(model)
    assert set(STAGE_ORDER) - set(declared) == {
        "r1_forward",
        "m1_forward",
        "m1_reverse",
        "r1_reverse",
    }

    variants = {stage: "baseline" for stage in STAGE_ORDER}
    variants["r0_forward"] = None

    with pytest.raises(
        ValueError,
        match=r"foundation stage r0_forward variant must be a nonempty string",
    ):
        load_foundation_stage_bundle(None, model, stage_variants=variants)

    with pytest.raises(ValueError, match=r"unknown foundation stages: \['unknown'\]"):
        load_foundation_stage_bundle(
            None, model, stage_variants={"unknown": "baseline"}
        )
