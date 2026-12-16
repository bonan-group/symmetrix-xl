"""Contracts for the capacity probe's execution-pipeline request.

The probe's device runs are the controller's; these cells pin the request it
builds: the three flags reach the calculator's keywords, the receiver limit
reaches the evaluator's tile-size seam and is read back, a tiled request that
selects a plan other than the one the flags ask for fails instead of recording
it, and a default run's record presents no tile size as active.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DRIVER_PATH = Path(__file__).parents[1] / "srtio3_capacity_probe.py"


@pytest.fixture(scope="module")
def driver():
    assert DRIVER_PATH.is_file(), "the capacity probe is absent"
    spec = importlib.util.spec_from_file_location(
        "srtio3_capacity_probe_unit", DRIVER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _RecordingEvaluator:
    def __init__(self) -> None:
        self.receiver_limits: list[int] = []
        self.single_layer_workspace_receiver_limit = 8
        self.foundation_pipeline_report = {"plan": "foundation-pipeline-v3-tiled"}

    def _set_single_layer_workspace_receiver_limit_for_testing(
        self, limit: int
    ) -> None:
        self.receiver_limits.append(limit)
        self.single_layer_workspace_receiver_limit = limit


class _RecordingCalculator:
    def __init__(
        self,
        execution_pipeline: str = "staged",
        selected: str | None = "foundation-pipeline-v3-tiled",
    ) -> None:
        self.execution_pipeline = execution_pipeline
        self.use_tiled_execution = True
        self.execution_plan: dict[str, str | None] = {"selected_id": selected}
        self.evaluator = _RecordingEvaluator()


def _args(driver, *extra: str):
    return driver.build_parser().parse_args(
        [
            "omat0-medium.json",
            "--axes",
            "2,2,2",
            "--output",
            "record.json",
            *extra,
        ]
    )


def test_probe_flags_reach_the_calculator_keywords(driver, monkeypatch):
    request: dict = {}

    class _Calculator(_RecordingCalculator):
        def __init__(self, model, **keywords):
            super().__init__()
            request["model"] = model
            request.update(keywords)

    import symmetrix

    monkeypatch.setattr(symmetrix, "Symmetrix", _Calculator)
    args = _args(
        driver,
        "--execution-pipeline",
        "staged",
        "--use-tiled-execution",
        "--receiver-limit",
        "64",
    )
    calculator = driver.build_calculator(Path("omat0-medium.json"), args)

    assert request["model"] == Path("omat0-medium.json")
    assert request["execution_pipeline"] == "staged"
    assert request["use_tiled_execution"] is True
    assert request["streamed_edges"] == "direct"
    assert request["execution_profile"] == "capacity"
    assert "receiver_limit" not in request

    driver.apply_receiver_limit(calculator, args)
    assert calculator.evaluator.receiver_limits == [64]


def test_unset_pipeline_flag_is_not_forwarded(driver, monkeypatch):
    request: dict = {}

    class _Calculator(_RecordingCalculator):
        def __init__(self, model, **keywords):
            super().__init__()
            request.update(keywords)

    import symmetrix

    monkeypatch.setattr(symmetrix, "Symmetrix", _Calculator)
    args = _args(driver)
    calculator = driver.build_calculator(Path("omat0-medium.json"), args)

    assert "execution_pipeline" not in request
    assert request["use_tiled_execution"] is False
    assert calculator.evaluator.receiver_limits == []
    driver.verify_selected_plan(calculator, args, num_interactions=2)


def test_tiled_request_fails_when_the_selected_plan_is_not_the_requested_one(driver):
    args = _args(driver, "--execution-pipeline", "staged", "--use-tiled-execution")
    calculator = _RecordingCalculator(selected="mh0-dual-layer-tiled-v1")
    with pytest.raises(RuntimeError, match="foundation-pipeline-v3-tiled"):
        driver.verify_selected_plan(calculator, args, num_interactions=2)

    calculator.execution_plan = {"selected_id": "foundation-pipeline-v3-tiled"}
    driver.verify_selected_plan(calculator, args, num_interactions=2)


def test_whole_module_tiled_request_wants_the_models_tiled_plan(driver):
    args = _args(
        driver, "--execution-pipeline", "whole-module", "--use-tiled-execution"
    )
    calculator = _RecordingCalculator(
        execution_pipeline="whole-module", selected="mh0-single-layer-tiled-v1"
    )
    with pytest.raises(RuntimeError, match="mh0-dual-layer-tiled-v1"):
        driver.verify_selected_plan(calculator, args, num_interactions=2)

    calculator.execution_plan = {"selected_id": "mh0-dual-layer-tiled-v1"}
    driver.verify_selected_plan(calculator, args, num_interactions=2)


def test_pipeline_flag_must_be_the_one_the_calculator_serves(driver):
    args = _args(driver, "--execution-pipeline", "staged")
    calculator = _RecordingCalculator(execution_pipeline="whole-module", selected=None)
    with pytest.raises(RuntimeError, match="execution_pipeline"):
        driver.verify_selected_plan(calculator, args, num_interactions=2)


def test_environment_pipeline_is_the_one_the_plan_check_uses(driver):
    """No ``--execution-pipeline`` flag, but the environment resolves staged.

    The expected plan must follow the calculator's resolved pipeline, not the
    absent flag, or a staged tiled request would be judged against
    whole-module's plan id.
    """

    args = _args(driver, "--use-tiled-execution")
    calculator = _RecordingCalculator(
        execution_pipeline="staged", selected="foundation-pipeline-v3-tiled"
    )
    driver.verify_selected_plan(calculator, args, num_interactions=2)

    calculator.execution_plan = {"selected_id": "mh0-dual-layer-tiled-v1"}
    with pytest.raises(RuntimeError, match="foundation-pipeline-v3-tiled"):
        driver.verify_selected_plan(calculator, args, num_interactions=2)


def test_receiver_limit_serves_the_staged_tiled_plan_only(driver):
    args = _args(
        driver,
        "--execution-pipeline",
        "whole-module",
        "--use-tiled-execution",
        "--receiver-limit",
        "8",
    )
    calculator = _RecordingCalculator(
        execution_pipeline="whole-module", selected="mh0-dual-layer-tiled-v1"
    )
    with pytest.raises(RuntimeError, match="--receiver-limit serves the staged tiled"):
        driver.apply_receiver_limit(calculator, args)
    assert calculator.evaluator.receiver_limits == []


def test_served_receiver_limit_must_be_the_requested_one(driver):
    args = _args(driver, "--execution-pipeline", "staged", "--receiver-limit", "8")

    class _Stubborn(_RecordingEvaluator):
        def _set_single_layer_workspace_receiver_limit_for_testing(self, limit):
            self.receiver_limits.append(limit)
            self.single_layer_workspace_receiver_limit = limit + 1

    calculator = _RecordingCalculator()
    calculator.evaluator = _Stubborn()
    with pytest.raises(RuntimeError, match="the evaluator serves"):
        driver.apply_receiver_limit(calculator, args)


def test_absent_served_receiver_limit_fails(driver):
    args = _args(driver, "--execution-pipeline", "staged", "--receiver-limit", "8")

    class _Silent(_RecordingEvaluator):
        def __init__(self) -> None:
            self.receiver_limits = []
            self.foundation_pipeline_report = {}

        def _set_single_layer_workspace_receiver_limit_for_testing(self, limit):
            self.receiver_limits.append(limit)

    calculator = _RecordingCalculator()
    calculator.evaluator = _Silent()
    with pytest.raises(RuntimeError, match="serves no single_layer_workspace_receiver"):
        driver.apply_receiver_limit(calculator, args)


def test_receiver_limit_needs_the_fixed_workspace_opt_in(driver):
    parser = driver.build_parser()
    args = parser.parse_args(
        ["m.json", "--axes", "1,1,1", "--output", "o.json", "--receiver-limit", "8"]
    )
    with pytest.raises(SystemExit):
        driver.validate_args(parser, args)


def test_receiver_limit_must_be_positive(driver):
    parser = driver.build_parser()
    args = parser.parse_args(
        [
            "m.json",
            "--axes",
            "1,1,1",
            "--output",
            "o.json",
            "--use-tiled-execution",
            "--receiver-limit",
            "0",
        ]
    )
    with pytest.raises(SystemExit):
        driver.validate_args(parser, args)


def test_model_interaction_count_reads_the_checkpoint_or_fails(driver, tmp_path):
    two = tmp_path / "two.json"
    two.write_text('{"num_interactions": 2}')
    one = tmp_path / "one.json"
    one.write_text('{"num_interactions": 1}')
    assert driver.model_interaction_count(two) == 2
    assert driver.model_interaction_count(one) == 1

    missing = tmp_path / "missing.json"
    missing.write_text('{"model_type": "MACE"}')
    with pytest.raises(RuntimeError, match="no integer num_interactions"):
        driver.model_interaction_count(missing)
    with pytest.raises(RuntimeError, match="cannot read the interaction count"):
        driver.model_interaction_count(tmp_path / "absent.json")


class _FakeSampler:
    def __init__(self, selector: str, interval_s: float) -> None:
        self.latest = {"memory_used_mib": 11}

    def start(self) -> None:
        pass

    def sample(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def record(self) -> dict:
        return {
            "baseline_used_mib": 11,
            "latest_used_mib": 11,
            "peak_sampled_used_mib": 12,
            "sample_interval_ms": 50.0,
        }


class _RunCalculator(_RecordingCalculator):
    def __init__(self) -> None:
        super().__init__(
            execution_pipeline="staged",
            selected="foundation-pipeline-v2-active-csr",
        )
        self.use_tiled_execution = False
        self.cutoff = 6.0
        self._neighbor_cache = SimpleNamespace(num_edges=514)
        self.jit_status = "cached"
        self.jit_compiler_backend = None
        self.jit_artifact_id = "fake-artifact"
        self.jit_variant_id = None

    def _cached_neighbor_geometry(self, atoms, native_geometry=True) -> None:
        return None

    def calculate(self, atoms, properties=None, system_changes=None) -> dict:
        return {}


def test_default_run_records_no_active_tile_size(driver, monkeypatch, tmp_path):
    """A run with no tiled flags records no tile size and no requested plan."""

    import symmetrix

    model = tmp_path / "capture.json"
    model.write_text('{"num_interactions": 2}')

    class _Native:
        __file__ = str(model)

        def _kokkos_default_execution_space(self):
            return "Cuda"

        def _backend_build_info(self):
            return {"backend": "fake"}

    monkeypatch.setattr(
        symmetrix, "backend_loader", SimpleNamespace(_native_module=_Native())
    )
    monkeypatch.setattr(symmetrix, "selected_backend", lambda: {"backend": "fake"})
    calculator = _RunCalculator()
    evaluator = calculator.evaluator
    monkeypatch.setattr(driver, "build_calculator", lambda path, args: calculator)
    monkeypatch.setattr(driver, "build_structure", lambda axes: ["atom"] * 5)
    monkeypatch.setattr(driver, "GpuMemorySampler", _FakeSampler)

    args = _args(driver, "--output", str(tmp_path / "record.json"))
    args.model = model
    record = driver.run(args)

    assert record["status"] == "success"
    assert record["request"] == {
        "execution_pipeline": None,
        "use_tiled_execution": False,
        "receiver_limit": None,
    }
    assert record["requested_plan"] is None
    assert record["receiver_limit"] is None
    assert record["receiver_limit_source"] is None
    assert record["execution_pipeline"] == "staged"
    assert record["use_tiled_execution"] is False
    assert record["selected_plan"] == "foundation-pipeline-v2-active-csr"
    assert evaluator.receiver_limits == []
    assert record["memory_stages"] == {
        "before_construction_mib": 11,
        "after_construction_mib": 11,
        "after_neighbor_graph_mib": 11,
        "after_measurement_mib": 11,
    }
    assert record["timing"]["samples"] == 1
