from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks/mh1_standard_mace_comparison.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "mh1_standard_mace_comparison", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_comparison_structure_is_the_profiled_5000_atom_state():
    module = _module()
    atoms = module._make_atoms()

    assert len(atoms) == 5000
    assert atoms.pbc.all()
    assert np.allclose(atoms.cell.lengths(), (39.05, 39.05, 39.05))
    assert module._state_sha256(atoms) == (
        "85c737af3fd276a79e255d97b1b15e5a099a5db140875f0714e38ab1abd8675f"
    )


def test_comparison_structure_repeat_controls_the_cubic_size():
    module = _module()
    atoms = module._make_atoms(2)

    assert len(atoms) == 40
    assert np.allclose(atoms.cell.lengths(), (7.81, 7.81, 7.81))


def test_comparison_forwards_the_standard_mace_debug_plan():
    module = _module()

    kwargs = module._calculator_kwargs(
        Namespace(
            dtype="float32",
            execution_pipeline="whole-module",
            profile="capacity",
            debug_execution_plan="mh0-direct-capacity-y-only",
            mh1_node_state_policy=None,
            mh1_node_arena_policy=None,
            mh1_node_arena_tile_rows=None,
        )
    )

    assert kwargs == {
        "dtype": "float32",
        "streamed_edges": "direct",
        "execution_profile": "capacity",
        "neighbor_skin": 0.5,
        "_debug_execution_plan": "mh0-direct-capacity-y-only",
    }


def test_comparison_forwards_independent_mh1_state_and_arena_policies():
    module = _module()

    kwargs = module._calculator_kwargs(
        Namespace(
            dtype="float32",
            execution_pipeline="whole-module",
            profile="speed",
            debug_execution_plan=None,
            mh1_node_state_policy="retain-interaction-v1",
            mh1_node_arena_policy="throughput-v1",
            mh1_node_arena_tile_rows=None,
        )
    )

    assert kwargs == {
        "dtype": "float32",
        "streamed_edges": "direct",
        "execution_profile": "speed",
        "neighbor_skin": 0.5,
        "_debug_execution_plan": None,
        "execution_mh1_node_state_policy": "retain-interaction-v1",
        "execution_mh1_node_arena_policy": "throughput-v1",
    }


def test_comparison_forwards_the_fp64_staged_arm():
    """The staged arm forwards the pipeline; the default stays unset.

    The whole-module default must stay the calculator's own unset request --
    an explicit ``execution_pipeline='whole-module'`` is a different request
    in the selection policy -- so the driver passes the pipeline only when
    the staged arm asks for it.
    """
    module = _module()

    kwargs = module._calculator_kwargs(
        Namespace(
            dtype="float64",
            execution_pipeline="staged",
            profile="speed",
            debug_execution_plan=None,
            mh1_node_state_policy=None,
            mh1_node_arena_policy=None,
            mh1_node_arena_tile_rows=None,
        )
    )

    assert kwargs == {
        "dtype": "float64",
        "streamed_edges": "direct",
        "execution_pipeline": "staged",
        "execution_profile": "speed",
        "neighbor_skin": 0.5,
        "_debug_execution_plan": None,
    }


def test_comparison_refuses_a_staged_arm_outside_the_standard_family(
    monkeypatch, capsys
):
    """The staged arm is the standard-MACE FP64 comparison arm.

    The MH-1 arm asserts its whole-module fast path, so a staged request
    there would only fail later with a misleading message; the parser
    refuses it up front by name.
    """

    module = _module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mh1_standard_mace_comparison.py",
            "model.json",
            "--family",
            "mh1",
            "--profile",
            "speed",
            "--execution-pipeline",
            "staged",
            "--output",
            "out.json",
        ],
    )
    with pytest.raises(SystemExit) as record:
        module.main()
    assert record.value.code == 2
    assert "--execution-pipeline staged requires --family standard" in (
        capsys.readouterr().err
    )


def test_comparison_applies_the_mh1_tile_row_override():
    module = _module()
    calls = []
    calculator = SimpleNamespace(
        evaluator=SimpleNamespace(
            _set_execution_mh1_node_arena_tile_rows_for_testing=calls.append
        )
    )

    module._apply_runtime_overrides(calculator, Namespace(mh1_node_arena_tile_rows=512))

    assert calls == [512]


def test_comparison_configures_the_dense_provider(monkeypatch):
    module = _module()

    module._configure_environment(Namespace(mh1_dense_policy="vendor_fp32"))

    assert module.os.environ["SYMMETRIX_MH1_DENSE_POLICY"] == "vendor_fp32"


def test_comparison_tolerates_a_missing_nvidia_smi(monkeypatch):
    """A host without ``nvidia-smi`` records no GPU identity instead of raising.

    ``run()`` assembles the record for every arm, so a missing binary
    must behave like a failed query: the GPU identity block carries
    ``None`` device and process fields, and nothing raises while the
    record is assembled.
    """

    module = _module()

    def missing_binary(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(module.subprocess, "run", missing_binary)

    assert module._query_nvidia_smi("gpu", "name") is None
    assert module._gpu_identity() == {"device": None, "processes": None}
