"""Ordered ASE snapshots for single-point calculations and independent relaxations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from operator import index

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, LBFGS
from ase.stress import voigt_6_to_full_3x3_stress

from .batch import SOURCE_KEY, JoinedBatchEvaluator, Source

__all__ = ["relax_batch", "singlepoint_batch"]


class _BatchCellFilter(FrechetCellFilter):
    """Frechet coordinates for an unconstrained frame owned by one optimizer."""

    def __init__(self, atoms):
        super().__init__(atoms)
        # ASE versions differ in their initial cell-coordinate offset. Keep
        # the one supplied by the installed filter for the identity deformation.
        self._coordinates = super().get_positions()
        self._origin = self._coordinates[-3:].copy()
        self._forces = None

    def get_positions(self):
        return self._coordinates.copy()

    def set_positions(self, new, **kwargs):
        super().set_positions(new, **kwargs)
        self._coordinates = new.copy()
        self._forces = None

    def get_forces(self, **kwargs):
        # The convergence check and the following optimizer step use the
        # same single-point result. Only set_positions changes this frame.
        if self._forces is None:
            deformation = self.deform_grad()
            log_deformation = (
                self._coordinates[-3:] - self._origin
            ) / self.exp_cell_factor
            self.stress = self.atoms.get_stress(**kwargs)
            virial = -self.atoms.get_volume() * voigt_6_to_full_3x3_stress(self.stress)
            cell_gradient = np.linalg.solve(deformation, virial.T).T
            # The adjoint of the exponential derivative at A is its derivative
            # at A.T. This contracts all nine directions in a single call.
            gradient = self.expm_frechet(
                log_deformation.T, cell_gradient, compute_expm=False
            )
            self._forces = np.empty_like(self._coordinates)
            self._forces[:-3] = self.atoms.get_forces(**kwargs) @ deformation
            self._forces[-3:] = gradient / self.exp_cell_factor
        return self._forces.copy()


def _cell_filter(atoms):
    # Constraints can change coordinates in set_positions, so let ASE recover
    # their actual deformation from the updated cell.
    return FrechetCellFilter(atoms) if atoms.constraints else _BatchCellFilter(atoms)


def _chunks(structures, batch_size):
    if batch_size is not None:
        batch_size = index(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
    inputs = [structures] if isinstance(structures, Atoms) else list(structures)
    size = batch_size or max(1, len(inputs))
    for start in range(0, len(inputs), size):
        frames = []
        for i, atoms in enumerate(inputs[start : start + size], start):
            if not isinstance(atoms, Atoms) or not len(atoms):
                raise ValueError(f"Expected a nonempty ASE Atoms at index {i}")
            frame = atoms.copy()
            frame.info["input_index"] = i
            frame.info[SOURCE_KEY] = Source()
            frames.append(frame)
        yield frames


def _evaluate(calculator, joined, frames, properties):
    if len(frames) == 1:
        calculator.calculate(frames[0], list(properties), all_changes)
        rows = [calculator.results]
    else:
        rows = joined.evaluate(frames, properties)
    for frame, row in zip(frames, rows, strict=True):
        values = {name: row[name] for name in properties}
        if "energy" in values:
            values["free_energy"] = row.get("free_energy", values["energy"])
        frame.calc = SinglePointCalculator(frame, **values)


def singlepoint_batch(
    calculator,
    structures: Atoms | Iterable[Atoms],
    *,
    properties: Sequence[str] = ("energy", "forces"),
    batch_size: int | None = None,
) -> list[Atoms]:
    """Return independent ASE snapshots in input order, including singleton tails.

    Request any combination of energy, forces and stress. The input structures
    and their calculators are left untouched. Each snapshot owns its results.
    """
    properties = tuple(properties)
    if not properties or not set(properties) <= {"energy", "forces", "stress"}:
        raise ValueError("Request energy, forces or stress")
    output = []
    for frames in _chunks(structures, batch_size):
        joined = JoinedBatchEvaluator(calculator) if len(frames) > 1 else None
        _evaluate(calculator, joined, frames, properties)
        for frame in frames:
            frame.info.pop(SOURCE_KEY)
        output.extend(frames)
    return output


def relax_batch(
    calculator,
    structures: Atoms | Iterable[Atoms],
    *,
    optimizer: str = "fire",
    variable_cell: bool = False,
    fmax: float = 0.05,
    steps: int = 200,
    batch_size: int | None = None,
) -> list[Atoms]:
    """Relax independent structures with ASE FIRE or LBFGS and joined evaluations.

    Each fixed-size group runs to completion before the next starts. Return
    detached snapshots with energy, forces, and stress for variable cells.
    The stopping criterion includes the FrechetCellFilter gradient when
    optimizing the cell. A step limit of zero evaluates the initial geometry.
    """
    optimizers = {"fire": FIRE, "lbfgs": LBFGS}
    if optimizer not in optimizers:
        raise ValueError("optimizer must be 'fire' or 'lbfgs'")
    steps = index(steps)
    if steps < 0 or not np.isfinite(fmax) or fmax <= 0:
        raise ValueError("Use a positive finite fmax and nonnegative steps")
    properties = (
        ("energy", "forces", "stress") if variable_cell else ("energy", "forces")
    )
    output = []
    for frames in _chunks(structures, batch_size):
        joined = JoinedBatchEvaluator(calculator) if len(frames) > 1 else None
        active = []
        for frame in frames:
            if variable_cell and (not frame.pbc.all() or frame.cell.rank != 3):
                raise ValueError(
                    "Variable-cell relaxation requires fully periodic 3D cells"
                )
            target = _cell_filter(frame) if variable_cell else frame
            active.append((frame, optimizers[optimizer](target, logfile=None)))
        for step in range(steps + 1):
            _evaluate(calculator, joined, [frame for frame, _ in active], properties)
            remaining = []
            for frame, opt in active:
                forces = frame.calc.results["forces"]
                peak = float(np.linalg.norm(forces, axis=1).max())
                gradient = peak
                if variable_cell or frame.constraints:
                    gradient = float(
                        np.linalg.norm(opt.atoms.get_forces(), axis=1).max()
                    )
                if gradient < fmax or step == steps:
                    frame.info.pop(SOURCE_KEY)
                    frame.info.update(
                        steps=step,
                        converged=gradient < fmax,
                        max_force=peak,
                        max_gradient=gradient,
                    )
                else:
                    opt.step()
                    remaining.append((frame, opt))
            if not remaining:
                break
            active = remaining
        output.extend(frames)
    return output
