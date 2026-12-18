"""Native independent periodic trajectories with an exclusively owned MH0 evaluator."""

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.stress import full_3x3_to_voigt_6_stress

from . import symmetrix as native
from .batch import JoinedBatchEvaluator, _admit_route
from .calculator import Symmetrix


def _geometry(structures):
    x = np.concatenate([a.positions for a in structures])
    cells = np.stack([a.cell.array for a in structures])
    if (
        not np.isfinite(x).all()
        or not np.isfinite(cells).all()
        or not (np.linalg.det(cells) > 1e-8).all()
    ):
        raise ValueError("Expected finite coordinates and positive bulk volumes")
    return x.ravel(), cells.ravel()


class SimulationBatch:
    """One or more unconstrained bulk systems. Pass a staged MH0 model path."""

    def __init__(self, model, structures, *, ids=None, skin=0.5):
        self.structures = [
            a.copy()
            for a in ([structures] if isinstance(structures, Atoms) else structures)
        ]
        if not self.structures or any(
            not len(a) or not a.pbc.all() or a.constraints for a in self.structures
        ):
            raise ValueError("Expected nonempty, unconstrained, fully periodic systems")
        n = len(self.structures)
        self.ids = tuple(range(n) if ids is None else ids)
        if (
            len(self.ids) != n
            or len(set(self.ids)) != n
            or any(not isinstance(i, int) or not 0 <= i < 2**63 for i in self.ids)
        ):
            raise ValueError("Supply a unique nonnegative int64 ID per system")
        self.skin = skin
        self.offsets = np.cumsum([0] + [len(a) for a in self.structures])
        x, cell = _geometry(self.structures)
        mass = np.concatenate([a.get_masses() for a in self.structures])
        p = np.concatenate([a.get_momenta() for a in self.structures]).ravel()
        if (
            not (mass > 0).all()
            or not np.isfinite(mass).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError("Expected finite positive masses and finite momenta")
        calc = Symmetrix(
            str(model),
            dtype="float32",
            streamed_edges="direct",
            execution_pipeline="staged",
        )
        if _admit_route(calc) != "staged" or calc._native_model_type != "MACE":
            raise ValueError("Simulation requires staged MH0")
        self._calculator = calc
        self.cutoff = calc.cutoff
        types = JoinedBatchEvaluator(calc)._node_types(
            np.concatenate([a.numbers for a in self.structures])
        )
        self._session = native._Simulation(
            calc.evaluator,
            types,
            self.offsets,
            self.ids,
            dict(x=x, cell=cell, p=p, mass=mass, method=np.zeros(21 * n)),
            skin,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._session = None
        self._calculator = None

    def update_geometry(self, structures):
        """Replace coordinates and cells while preserving atom identities."""
        structures = list(structures)
        if len(structures) != len(self.ids) or any(
            not a.pbc.all() or not np.array_equal(a.numbers, b.numbers)
            for a, b in zip(structures, self.structures)
        ):
            raise ValueError("Expected the original atom ordering and periodicity")
        self._session.geometry(*_geometry(structures))

    def results(self):
        """Return detached ASE structures with a single-point calculator."""
        snap = self._session.snapshot()
        rows = []
        for i, template in enumerate(self.structures):
            a = template.copy()
            atoms = slice(self.offsets[i], self.offsets[i + 1])
            a.set_cell(np.reshape(snap["cell"], (-1, 3, 3))[i])
            a.positions[:] = np.reshape(snap["x"], (-1, 3))[atoms]
            a.set_momenta(np.reshape(snap["p"], (-1, 3))[atoms])
            stress = np.reshape(snap["stress"], (-1, 3, 3))[i]
            a.calc = SinglePointCalculator(
                a,
                energy=snap["energy"][i],
                forces=np.reshape(snap["force"], (-1, 3))[atoms],
                stress=full_3x3_to_voigt_6_stress(stress),
            )
            rows.append(
                dict(
                    id=self.ids[i],
                    atoms=a,
                    energy=snap["energy"][i],
                    stress=stress,
                    volume=a.get_volume(),
                    builds=int(snap["builds"][i]),
                )
            )
        return rows
