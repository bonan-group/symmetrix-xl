"""The foundation R1 adaptive-angular dispatch threshold and its freeze.

The launch descriptor's ``group_threshold`` is scheduling policy: the rendered
kernel bodies are identical under either grid-Y shape, and the environment
override exists to measure and force the shape. These tests pin the override
contract (read once per stage-module load, refuse by name) and the dispatch
decision the pipeline report records. The HIP arm adds the launch-shape
assertions in ``test_foundation_pipeline_hip.py``.
"""

import json

import numpy as np
import pytest
from ase import Atoms

from foundation_stage_test_utils import (
    _pipeline_capture_model,
    enable_foundation_pipeline,
)
from symmetrix import Symmetrix
from symmetrix import symmetrix as native

THRESHOLD = "SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD"


def test_threshold_override_reads_the_environment(monkeypatch):
    monkeypatch.delenv(THRESHOLD, raising=False)
    assert native._foundation_angular_group_threshold_override() is None
    monkeypatch.setenv(THRESHOLD, "0")
    assert native._foundation_angular_group_threshold_override() == 0
    monkeypatch.setenv(THRESHOLD, "17000")
    assert native._foundation_angular_group_threshold_override() == 17000
    monkeypatch.setenv(THRESHOLD, "2")
    assert native._foundation_angular_group_threshold_override() == 2


@pytest.mark.parametrize("spelling", ["-1", "1.5", "many", " 8", "8 ", "+8", "0x10"])
def test_threshold_override_refuses_invalid_spellings_by_name(monkeypatch, spelling):
    monkeypatch.setenv(THRESHOLD, spelling)
    with pytest.raises(ValueError, match=THRESHOLD):
        native._foundation_angular_group_threshold_override()


def test_threshold_override_refuses_overflowing_counts_by_name(monkeypatch):
    monkeypatch.setenv(THRESHOLD, "9" * 30)
    with pytest.raises(ValueError, match="overflows"):
        native._foundation_angular_group_threshold_override()


@pytest.fixture(scope="module")
def staged_model_path(tmp_path_factory):
    model = _pipeline_capture_model(atomic_numbers=(1, 8))
    output = tmp_path_factory.mktemp("angular-dispatch") / "compact.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


def _staged_report(tmp_path, staged_model_path, monkeypatch, *, env):
    """One staged two-layer evaluation and its foundation pipeline report."""

    if env is None:
        monkeypatch.delenv(THRESHOLD, raising=False)
    else:
        monkeypatch.setenv(THRESHOLD, env)
    atoms = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    properties = ["energy", "forces", "stress"]
    staged = Symmetrix(
        staged_model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        neighbor_skin=0.0,
        _defer_direct_jit=True,
    )
    staged.jit_operator_modules["foundation_pipeline"] = enable_foundation_pipeline(
        staged, staged_model_path
    )
    staged.configure_direct_jit()
    try:
        staged.calculate(atoms, properties=properties)
        report = dict(staged.evaluator.foundation_pipeline_report)
        results = {
            name: np.array(staged.results[name], copy=True) for name in properties
        }
    finally:
        staged.evaluator = None
        del staged
    assert int(report["stage_launch_count"]) == 9
    assert report["ready"] == "true"
    return report, results


@pytest.mark.parametrize(
    ("env", "threshold", "source"),
    [
        (None, "0", "descriptor"),
        ("1024", "1024", "environment"),
        ("0", "0", "environment"),
        ("17000", "17000", "environment"),
    ],
)
def test_report_records_the_frozen_dispatch_threshold(
    tmp_path, staged_model_path, monkeypatch, env, threshold, source
):
    """The report carries the frozen threshold and where it came from; the
    dispatch decision it implies selects the split shape below the threshold
    and the single-group shape at or above it."""

    report, _ = _staged_report(tmp_path, staged_model_path, monkeypatch, env=env)
    assert report["angular_group_threshold"] == threshold
    assert report["angular_group_threshold_source"] == source


def test_environment_threshold_refuses_by_name_at_module_load(
    tmp_path, staged_model_path, monkeypatch
):
    monkeypatch.setenv(THRESHOLD, "twelve")
    with pytest.raises(ValueError, match=THRESHOLD):
        _staged_report(tmp_path, staged_model_path, monkeypatch, env="twelve")


def test_forced_single_group_shape_matches_the_split_shape(
    tmp_path, staged_model_path, monkeypatch
):
    """Launch geometry is scheduling policy: forcing the single-group shape
    (override 0, three nodes dispatch grid-Y 1) leaves the staged results
    within the qualification tolerances of the split shape."""

    _, split = _staged_report(tmp_path, staged_model_path, monkeypatch, env=None)
    _, single = _staged_report(tmp_path, staged_model_path, monkeypatch, env="0")
    np.testing.assert_allclose(single["energy"], split["energy"], rtol=2e-4, atol=1e-5)
    np.testing.assert_allclose(single["forces"], split["forces"], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(single["stress"], split["stress"], rtol=2e-4, atol=2e-5)
