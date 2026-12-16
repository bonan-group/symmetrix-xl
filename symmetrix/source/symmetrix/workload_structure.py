"""The periodic structure the staged benchmarks evaluate.

A single crystal definition is shared by the MACE bench (``symmetrix bench``)
and the MH1 workload capture, because both evaluate the same cubic SrTiO3
cell. Keeping one builder means a change to the benchmark structure cannot
leave a captured workload describing a different system than the bench that
produced its numbers.
"""

from __future__ import annotations

from typing import Any

__all__ = ["perovskite_structure"]


def perovskite_structure(repeat: int = 1, rattle: float = 0.0, seed: int = 0) -> Any:
    """Cubic SrTiO3 (spacegroup 221, a = 3.905 A) tiled ``repeat`` per axis.

    ``rattle`` displaces every position by one normal sample of that width
    (Angstrom), drawn from ``seed``; the unrattled cell is deterministic.
    """

    import numpy as np
    from ase.spacegroup import crystal

    if repeat < 1:
        raise ValueError("--supercell-repeat must be positive")
    if rattle < 0.0:
        raise ValueError("--rattle must be non-negative")
    atoms = crystal(
        symbols=["Sr", "Ti", "O"],
        basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221,
        cellpar=[3.905, 3.905, 3.905, 90, 90, 90],
    )
    atoms *= (repeat, repeat, repeat)
    if rattle:
        atoms.positions += np.random.default_rng(seed).normal(
            scale=rattle, size=atoms.positions.shape
        )
    return atoms
