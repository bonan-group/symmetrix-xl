"""The R1 factorized stages launch on one resident wave derived from residency.

The regression this pins is the same launch-geometry artifact the R0 device
module already fixed: the R1 generated plugin sized its persistent grid as a
fixed multiple of the SM count, which is tail-free on one device and
wave-wasted on another because the same source compiles to different register
counts per architecture. Each factorized stage must therefore report the
driver's residency for its own kernel and a grid that is at most one resident
wave.

The test needs a CUDA device and a two-interaction MACE model; it skips when
either is absent, never on a failure once the arm is selected.
"""

from __future__ import annotations

import gc
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from symmetrix import Symmetrix
from symmetrix.kernel_launch_calibrate import _candidate_groups

pytestmark = pytest.mark.cuda

R1_STAGES = ("r1_forward", "r1_reverse")


def _crystal(repeat: int = 10) -> Atoms:
    atoms = Atoms(
        symbols=("Sr", "Ti", "O", "O", "O"),
        scaled_positions=(
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ),
        cell=np.eye(3) * 3.905,
        pbc=True,
    ).repeat((repeat, repeat, repeat))
    atoms.rattle(stdev=0.01, seed=17)
    return atoms


@contextmanager
def _evaluator():
    # The R1 factorized stages are the H1 product layer, so they need a
    # two-interaction model; the compact fixture export is single-interaction
    # and never launches them.
    model = os.environ.get("SYMMETRIX_R1_LAUNCH_MODEL")
    if not model or not Path(model).is_file():
        pytest.skip(
            "set SYMMETRIX_R1_LAUNCH_MODEL to a two-interaction MACE model to "
            "exercise the R1 factorized stages"
        )
    calculator = Symmetrix(
        model,
        dtype="float32",
        execution_pipeline="whole-module",
    )
    atoms = _crystal()
    atoms.calc = calculator
    try:
        yield calculator, atoms
    finally:
        # The Kokkos finalize guard rejects a live evaluator, and the cell
        # holds one: release both inside the owning frame.
        atoms.calc = None
        del calculator
        gc.collect()


def _calculate(calculator: Symmetrix, atoms: Atoms, seed: int) -> float:
    atoms.rattle(stdev=0.002, seed=seed)
    calculator.calculate(
        atoms,
        properties=["energy", "forces"],
        system_changes=["positions"],
    )
    return float(atoms.get_potential_energy())


def _compute_units(calculator: Symmetrix) -> int:
    environment = calculator.evaluator.execution_device_execution_environment
    return int(environment["compute_unit_count"])


def test_each_factorized_stage_launches_at_most_one_resident_wave():
    with _evaluator() as (calculator, atoms):
        _calculate(calculator, atoms, 1)

        diagnostics = calculator.kernel_launch_profile_diagnostics
        compute_units = _compute_units(calculator)
        assert compute_units > 0
        seen = []
        for stage_name in R1_STAGES:
            assert stage_name in diagnostics, sorted(diagnostics)
            stage = diagnostics[stage_name]
            seen.append(stage_name)
            assert stage["implementation_kind"] == "artifact"
            assert stage["selection_source"] == "occupancy_derived"
            resident = stage["resident_blocks_per_compute_unit"]
            assert resident > 0
            wave = resident * compute_units
            # Never more than one wave: the grid-stride loop absorbs the rest.
            assert stage["persistent_blocks"] <= wave
            # At 5,000 atoms the stage's work exceeds one wave, so the grid
            # must fill exactly one wave and schedule no partial round.
            assert stage["persistent_blocks"] == wave
            assert stage["wave_utilization"] == pytest.approx(1.0)
        assert seen


def test_static_policy_keeps_the_contract_grid():
    with _evaluator() as (calculator, atoms):
        _calculate(calculator, atoms, 2)
        compute_units = _compute_units(calculator)

        calculator.evaluator._set_kernel_launch_policy("static")
        _calculate(calculator, atoms, 3)
        for stage_name in R1_STAGES:
            stage = calculator.kernel_launch_profile_diagnostics[stage_name]
            assert stage["selection_source"] == "static"
            assert stage["resident_blocks_per_compute_unit"] == 0
            assert (
                stage["persistent_blocks"]
                == stage["default_blocks_per_compute_unit"] * compute_units
            )


def test_admitted_override_wins_and_keeps_results():
    with _evaluator() as (calculator, atoms):
        reference = _calculate(calculator, atoms, 4)
        compute_units = _compute_units(calculator)

        forward = calculator.kernel_launch_profile_diagnostics["r1_forward"]
        derived = forward["persistent_blocks"]
        default = forward["default_blocks_per_compute_unit"]
        doubled = min(32, 2 * default)
        assert doubled != default
        calculator.evaluator._set_jit_device_plugin_launch_override(
            "r1_forward", doubled
        )
        result = _calculate(calculator, atoms, 4)
        stage = calculator.kernel_launch_profile_diagnostics["r1_forward"]
        assert stage["selection_source"] == "calibrated"
        # The admitted override sizes a larger grid than the derived wave, and
        # never more than its own blocks-per-SM over the machine.
        assert stage["persistent_blocks"] > derived
        assert stage["persistent_blocks"] <= doubled * compute_units
        # A different grid reorders the atomic accumulation, so the total
        # agrees to the FP32 reduction's own spread, not bit for bit.
        assert result == pytest.approx(reference, rel=1e-4, abs=1e-3)


def test_stage_diagnostics_stay_admissible_to_the_calibrator():
    with _evaluator() as (calculator, atoms):
        _calculate(calculator, atoms, 5)

        diagnostics = calculator.kernel_launch_profile_diagnostics
        groups = _candidate_groups(diagnostics, None)
        plugin_groups = {
            stage
            for group in groups
            if group["kind"] == "plugin"
            for stage in group["stages"]
        }
        assert set(R1_STAGES) <= plugin_groups
        for group in groups:
            assert group["candidates"]
            assert group["default"] in group["candidates"]
