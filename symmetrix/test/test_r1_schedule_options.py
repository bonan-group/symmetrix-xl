"""R1 scheduling admission is a model and target decision before compilation."""

import json

import pytest

from symmetrix import Symmetrix
from symmetrix.pipeline import Pipeline
from symmetrix.staged_options import read_autotune_report, read_r1_schedule_report


def _options(staged, *, target="sm_120", precision="float32", layers=2):
    return Pipeline(
        "model.json",
        model_data={"model_type": "MACE", "num_interactions": layers},
        target=target,
        precision=precision,
        staged=staged,
    ).staged_options


@pytest.mark.parametrize("schedule", ["adaptive", "autotune", "block", "warp"])
def test_r1_selects_both_directions(schedule):
    assert _options({"r1_schedule": schedule})["stage_variants"] == {
        "r1_forward": f"{schedule}_rows",
        "r1_reverse": f"{schedule}_rows",
    }


def test_r1_auto_preserves_existing_variants():
    assert _options({}, target="host")["r1_schedule"] == "auto"
    assert _options({"r1_schedule": "auto"}, layers=1)["stage_variants"] is None
    original = {"r1_forward": "warp_rows", "readout": "warp_float"}
    schedule = {"r1_forward": "auto", "r1_reverse": "adaptive"}
    options = _options(
        {"r1_schedule": schedule, "stage_variants": original}, target="sm_80"
    )
    assert "r1_reverse" not in original
    assert options["stage_variants"] == {**original, "r1_reverse": "adaptive_rows"}


@pytest.mark.parametrize(
    "value",
    [None, False, 1, {}, "warp_rows", {"forward": "block"}, {"r1_reverse": []}],
)
def test_r1_rejects_invalid_schedule(value):
    with pytest.raises(ValueError, match="r1_schedule"):
        _options({"r1_schedule": value})


@pytest.mark.parametrize(
    "settings",
    [{"target": "host"}, {"target": "gfx942"}, {"precision": "float64"}, {"layers": 1}],
)
@pytest.mark.parametrize("schedule", ["adaptive", "autotune"])
def test_r1_rejects_unsupported_model_or_target(settings, schedule):
    with pytest.raises(ValueError, match="two-layer CUDA float32"):
        _options({"r1_schedule": schedule}, **settings)


def test_r1_schedule_conflict_is_explicit():
    with pytest.raises(
        ValueError, match="conflicts with stage_variants for r1_forward"
    ):
        _options(
            {"r1_schedule": "warp", "stage_variants": {"r1_forward": "block_rows"}}
        )
    with pytest.raises(ValueError, match="deterministic.*r1_reverse"):
        _options({"r1_schedule": "adaptive", "deterministic": True})
    options = _options({"r1_schedule": {"r1_forward": "warp"}, "deterministic": True})
    assert options["stage_variants"] == {"r1_forward": "warp_rows"}
    assert options["deterministic"] is True


@pytest.mark.parametrize("target", ["sm_80", "sm_120"])
def test_r1_autotune_per_direction(target):
    options = _options(
        {"r1_schedule": {"r1_forward": "autotune", "r1_reverse": "adaptive"}},
        target=target,
    )
    assert options["stage_variants"] == {
        "r1_forward": "autotune_rows",
        "r1_reverse": "adaptive_rows",
    }
    with pytest.raises(ValueError, match="deterministic.*r1_reverse"):
        _options({"r1_schedule": "autotune", "deterministic": True}, target=target)
    with pytest.raises(
        ValueError, match="conflicts with stage_variants for r1_forward"
    ):
        _options(
            {
                "r1_schedule": "autotune",
                "stage_variants": {"r1_forward": "adaptive_rows"},
            },
            target=target,
        )


def test_calculator_requires_staged_for_r1(tmp_path):
    from foundation_stage_test_utils import _pipeline_capture_model

    path = tmp_path / "two-layer.json"
    path.write_text(json.dumps(_pipeline_capture_model()))
    with pytest.raises(ValueError, match="r1_schedule requires execution_pipeline"):
        Symmetrix(
            str(path),
            dtype="float32",
            execution_pipeline="whole-module",
            execution_staged={"r1_schedule": "block"},
        )


def test_r1_diagnostics_decode_only_available_native_records():
    assert read_r1_schedule_report({}) == {}
    fields = {"rejection_reason": "", "r1_reverse_schedule": ""}
    assert read_r1_schedule_report(fields) == {}
    fields["r1_forward_schedule"] = '{"selected":null}'
    assert read_r1_schedule_report(fields) == {"r1_forward": {"selected": None}}
    fields["r1_forward_schedule"] = '{"selected":"warp","warp_launches":2}'
    fields["r1_reverse_schedule"] = '{"selected":"block"}'
    assert read_r1_schedule_report(fields) == {
        "r1_forward": {"selected": "warp", "warp_launches": 2},
        "r1_reverse": {"selected": "block"},
    }


AUTOTUNE_VARIANTS = {
    "r0_forward": "autotune",
    "r1_forward": "autotune_rows",
    "r1_reverse": "autotune_rows",
    "r0_reverse": "autotune",
}


@pytest.mark.parametrize("target", ["sm_80", "sm_120"])
def test_autotune_selects_all_radial_stages(target):
    options = _options({"autotune": True}, target=target)
    assert options["autotune"] is True
    assert options["stage_variants"] == AUTOTUNE_VARIANTS


def test_autotune_selects_named_stages_and_detaches_request():
    stages = ["r0_reverse", "r1_forward"]
    options = _options(
        {
            "autotune": stages,
            "r1_schedule": {"r1_reverse": "warp"},
            "stage_variants": {"readout": "warp_float"},
        }
    )
    stages.clear()
    assert set(options["autotune"]) == {"r0_reverse", "r1_forward"}
    assert options["stage_variants"] == {
        "r0_reverse": "autotune",
        "r1_forward": "autotune_rows",
        "r1_reverse": "warp_rows",
        "readout": "warp_float",
    }


@pytest.mark.parametrize("value", [False, []])
def test_autotune_disabled_preserves_existing_selection(value):
    assert _options({}, target="host")["autotune"] is False
    assert _options({"autotune": value}, target="host")["stage_variants"] is None
    assert _options({"autotune": value, "r1_schedule": "autotune"})[
        "stage_variants"
    ] == {"r1_forward": "autotune_rows", "r1_reverse": "autotune_rows"}


@pytest.mark.parametrize(
    "value",
    [None, 0, "r0_forward", {}, ["unknown"], [1], [[]], ["r0_forward"] * 2],
)
def test_autotune_rejects_invalid_requests(value):
    with pytest.raises(ValueError, match="autotune"):
        _options({"autotune": value})


@pytest.mark.parametrize(
    "settings",
    [{"target": "host"}, {"target": "gfx942"}, {"precision": "float64"}, {"layers": 1}],
)
def test_autotune_rejects_unsupported_model_or_target(settings):
    for staged in (
        {"autotune": True},
        {"stage_variants": {"r0_forward": "autotune"}},
    ):
        with pytest.raises(ValueError, match="two-layer CUDA float32"):
            _options(staged, **settings)


def test_autotune_conflicts_are_explicit():
    with pytest.raises(
        ValueError, match="autotune conflicts with stage_variants for r0_forward"
    ):
        _options({"autotune": True, "stage_variants": {"r0_forward": "baseline"}})
    with pytest.raises(
        ValueError, match="autotune conflicts with r1_schedule for r1_forward"
    ):
        _options({"autotune": True, "r1_schedule": "warp"})
    assert (
        _options(
            {
                "autotune": True,
                "r1_schedule": "autotune",
                "stage_variants": {"r0_forward": "autotune"},
            }
        )["stage_variants"]
        == AUTOTUNE_VARIANTS
    )

    for staged in (
        {"autotune": True},
        {"autotune": ["r0_reverse"]},
        {"stage_variants": {"r0_reverse": "autotune"}},
    ):
        with pytest.raises(ValueError, match="deterministic.*forward stages only"):
            _options({**staged, "deterministic": True})
    options = _options(
        {"autotune": ["r0_forward", "r1_forward"], "deterministic": True}
    )
    assert options["stage_variants"] == {
        "r0_forward": "autotune",
        "r1_forward": "autotune_rows",
    }


def test_calculator_requires_staged_for_autotune(tmp_path):
    from foundation_stage_test_utils import _pipeline_capture_model

    path = tmp_path / "two-layer.json"
    path.write_text(json.dumps(_pipeline_capture_model()))
    with pytest.raises(ValueError, match="autotune requires execution_pipeline"):
        Symmetrix(
            str(path),
            dtype="float32",
            execution_pipeline="whole-module",
            execution_staged={"autotune": True},
        )


def test_autotune_report_filters_legacy_and_untuned_records():
    tuning = {"status": "pending", "result": None}
    fields = {
        "rejection_reason": "",
        "r0_forward_schedule": json.dumps({"selected": None, "tuning": tuning}),
        "r0_reverse_schedule": "",
        "r1_forward_schedule": json.dumps(
            {"selected": "warp", "tuning": {"status": "hit"}}
        ),
        "r1_reverse_schedule": '{"selected":"block"}',
    }
    assert read_autotune_report({}) == {}
    assert read_autotune_report(fields) == {
        "r0_forward": {"selected": None, "tuning": tuning},
        "r1_forward": {"selected": "warp", "tuning": {"status": "hit"}},
    }
    assert read_r1_schedule_report(fields) == {
        "r1_forward": {"selected": "warp", "tuning": {"status": "hit"}},
        "r1_reverse": {"selected": "block"},
    }
