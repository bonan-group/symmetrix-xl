"""The staged bundle loader records why its last admission failed."""

import copy
import json

import pytest
from foundation_stage_test_utils import (
    _calculator,
    _pipeline_capture_model,
)

from symmetrix import Symmetrix


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("staged-rejection-reason") / "compact.json"
    path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    return path


@pytest.fixture(scope="module")
def stage_records(model_path):
    """The production request records for the model's nine stages."""
    calculator = _calculator(model_path)
    bundle = calculator.jit_operator_modules["foundation_pipeline"]
    records = copy.deepcopy(list(bundle["stages"].values()))
    calculator.evaluator = None
    return records


@pytest.fixture
def staged_state(model_path):
    """A fresh evaluator with the staged policy requested and nothing loaded.

    Artifact loading fixes the staged policy, so only on an evaluator that
    has loaded nothing can a rejected bundle be followed by a successful
    load on the same evaluator. The holder lets teardown drop the evaluator
    reference before the session-finalization gate counts live evaluators.
    """
    calculator = Symmetrix(str(model_path), dtype="float32", _defer_direct_jit=True)
    state = {"calculator": calculator, "evaluator": calculator.evaluator}
    state["evaluator"]._set_direct_foundation(True)
    state["evaluator"]._set_direct_foundation_pipeline(True)
    yield state
    calculator.evaluator = None
    state["evaluator"] = None
    state["calculator"] = None


def _load_after_rejection(evaluator, records):
    """Request the staged policy again, then load ``records``.

    A rejected load rolls the staged policy back, so the same evaluator
    needs the policy request repeated the way calculator configuration
    issues it.
    """
    evaluator._set_direct_foundation_pipeline(True)
    evaluator._load_foundation_pipeline_bundle(copy.deepcopy(records))


def test_rejection_reason_is_retained_and_cleared(staged_state, stage_records):
    evaluator = staged_state["evaluator"]
    assert evaluator.foundation_pipeline_report["rejection_reason"] == ""
    tampered = copy.deepcopy(stage_records)
    tampered[-1]["model_file_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="model file identity") as refused:
        evaluator._load_foundation_pipeline_bundle(tampered)
    reason = evaluator.foundation_pipeline_report["rejection_reason"]
    assert reason == str(refused.value)
    assert "model file identity" in reason
    _load_after_rejection(evaluator, stage_records)
    assert evaluator.foundation_pipeline_ready
    assert evaluator.foundation_pipeline_report["rejection_reason"] == ""


def test_rejection_reason_survives_the_policy_rollback(staged_state):
    evaluator = staged_state["evaluator"]
    with pytest.raises(ValueError, match="exactly nine stages"):
        evaluator._load_foundation_pipeline_bundle([])
    assert evaluator.direct_foundation_pipeline_requested is False
    report = dict(evaluator.foundation_pipeline_report)
    assert report["requested"] == "false"
    assert "exactly nine stages" in report["rejection_reason"]


def test_rejection_reason_names_a_failed_module_load(staged_state, stage_records):
    """A failure raised below the loader's own checks is named too.

    The module load itself rejects the request, so the reason is that
    exception's text rather than an empty string.
    """
    evaluator = staged_state["evaluator"]
    tampered = copy.deepcopy(stage_records)
    tampered[-1]["path"] = tampered[-1]["path"] + ".missing"
    with pytest.raises((ValueError, RuntimeError)) as refused:
        evaluator._load_foundation_pipeline_bundle(tampered)
    reason = evaluator.foundation_pipeline_report["rejection_reason"]
    assert reason == str(refused.value)
    assert reason
    _load_after_rejection(evaluator, stage_records)
    assert evaluator.foundation_pipeline_ready
    assert evaluator.foundation_pipeline_report["rejection_reason"] == ""
