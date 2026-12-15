"""The R0 device-module grid comes from the loaded cubin's residency.

The regression this pins is a launch-geometry artifact: sizing the persistent
grid as a fixed multiple of the SM count is tail-free on a device with two
resident blocks per SM and 25% wave-wasted on one with four. The diagnostic
must therefore report the driver's residency and a grid that is a whole
multiple of the resident wave.

The test needs a CUDA device and the compact MACE export; it skips when either
is absent, never on a failure once the arm is selected.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from ase import Atoms

from symmetrix import Symmetrix

pytestmark = pytest.mark.cuda


def _crystal(repeat: int = 5) -> Atoms:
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


def _calculate(calculator: Symmetrix, atoms: Atoms, seed: int) -> None:
    atoms.rattle(stdev=0.002, seed=seed)
    calculator.calculate(
        atoms,
        properties=["energy", "forces"],
        system_changes=["positions"],
    )


@pytest.fixture
def calculator(compact_mace_model):
    instance = Symmetrix(
        str(compact_mace_model),
        dtype="float32",
        execution_pipeline="whole-module",
    )
    yield instance
    # A module-scoped fixture cannot be released deterministically: pytest
    # still holds the yielded value in the item's funcargs when the fixture
    # finalizer runs, so the Kokkos finalize guard can see a live evaluator.
    del instance
    gc.collect()


def test_r0_coordinate_reverse_grid_is_a_whole_resident_wave(calculator):
    atoms = _crystal()
    atoms.calc = calculator
    _calculate(calculator, atoms, 1)

    diagnostics = calculator.kernel_launch_profile_diagnostics
    assert "r0_coordinate_reverse" in diagnostics
    stage = diagnostics["r0_coordinate_reverse"]
    environment = calculator.evaluator.execution_device_execution_environment
    compute_units = environment["compute_unit_count"]

    assert stage["selection_source"] == "occupancy_derived"
    resident = stage["resident_blocks_per_compute_unit"]
    assert resident > 0
    wave = resident * compute_units
    assert stage["persistent_blocks"] % wave == 0
    assert stage["wave_utilization"] == pytest.approx(1.0)


def test_static_policy_keeps_the_profile_grid(calculator):
    atoms = _crystal()
    atoms.calc = calculator
    _calculate(calculator, atoms, 2)
    profile_id = calculator.kernel_launch_profile_diagnostics["r0_coordinate_reverse"][
        "profile_id"
    ]
    assert profile_id

    calculator.evaluator._set_kernel_launch_policy("static")
    _calculate(calculator, atoms, 3)
    stage = calculator.kernel_launch_profile_diagnostics["r0_coordinate_reverse"]
    assert stage["selection_source"] == "static"
    assert stage["resident_blocks_per_compute_unit"] == 0
    environment = calculator.evaluator.execution_device_execution_environment
    compute_units = environment["compute_unit_count"]
    default = stage["default_blocks_per_compute_unit"]
    # The profile's grid-stride rule is either the default or its doubling,
    # capped at eight blocks per SM.
    assert stage["persistent_blocks"] in (
        default * compute_units,
        min(2 * default, 8) * compute_units,
    )


def test_non_persistent_stage_is_not_offered_for_calibration(calculator):
    # A stage the module manifest declares non-persistent launches the
    # data-derived grid and ignores any persistent cap, so a diagnostic that
    # reports a derived grid for it would send the launch calibrator to tune a
    # knob with no effect.
    atoms = _crystal()
    atoms.calc = calculator
    _calculate(calculator, atoms, 7)
    diagnostics = calculator.kernel_launch_profile_diagnostics
    if "r0_reverse_prepare" not in diagnostics:
        pytest.skip("this fixture does not launch the non-persistent R0 stage")
    stage = diagnostics["r0_reverse_prepare"]
    assert stage["selection_source"] == "not_persistent"
    assert not stage["calibration_permitted"]
    assert stage["resident_blocks_per_compute_unit"] == 0


def test_r0_diagnostics_stay_admissible_calibration_groups(calculator):
    # The launch calibrator groups diagnostics by `implementation_kind` and
    # rejects anything it cannot map to a setter. The R0 device module is
    # tuned through the profile-keyed override, so its diagnostics have to stay
    # admissible or calibration raises on a stage that is in fact tuneable.
    from symmetrix.kernel_launch_calibrate import _candidate_groups

    atoms = _crystal()
    atoms.calc = calculator
    _calculate(calculator, atoms, 6)
    diagnostics = calculator.kernel_launch_profile_diagnostics
    groups = _candidate_groups(diagnostics, None)
    assert groups, "the R0 device module must remain a calibration target"


def test_calibration_override_wins_over_the_derived_grid(calculator):
    atoms = _crystal()
    atoms.calc = calculator
    _calculate(calculator, atoms, 4)
    stage = calculator.kernel_launch_profile_diagnostics["r0_coordinate_reverse"]
    profile_id = stage["profile_id"]
    environment = calculator.evaluator.execution_device_execution_environment
    compute_units = environment["compute_unit_count"]

    calculator.evaluator._set_kernel_launch_policy("automatic")
    calculator.evaluator._set_kernel_launch_profile_override(profile_id, 2)
    _calculate(calculator, atoms, 5)
    overridden = calculator.kernel_launch_profile_diagnostics["r0_coordinate_reverse"]
    assert overridden["selection_source"] == "calibrated"
    assert overridden["persistent_blocks"] == 2 * compute_units
    calculator.evaluator._clear_kernel_launch_profile_overrides()
