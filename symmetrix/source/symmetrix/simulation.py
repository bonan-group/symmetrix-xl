"""Native independent periodic trajectories with an exclusively owned MH0 evaluator."""

import threading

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
    """One or more unconstrained bulk systems, confined to the creating thread.

    Pass a staged MH0 model path. Native evaluator and graph state are exclusive
    to this batch.
    """

    def __init__(
        self, model, structures, *, ids=None, skin="auto", _defer_evaluation=False
    ):
        calc = Symmetrix(
            str(model),
            dtype="float32",
            streamed_edges="direct",
            execution_pipeline="staged",
        )
        self._initialize(calc, structures, ids, skin, _defer_evaluation)

    @staticmethod
    def _calculator_rejection_reason(calc, *, route=None):
        if route is None:
            route = _admit_route(calc)
        if route != "staged" or calc._native_model_type != "MACE":
            return "native simulation requires standard staged MH0"
        if calc.alchemical is not None:
            return "native simulation does not support alchemical weights"
        if getattr(calc, "_correction_configurations", ()):
            return "native simulation does not add corrections such as D3"
        evaluator = calc.evaluator
        if not isinstance(evaluator, native.MACEKokkosFloat):
            return "native simulation requires float32 potential precision"
        if evaluator.factorized_observer_enabled:
            return "native simulation does not support execution observers"
        if evaluator.execution_parameter_gradients_enabled:
            return "native simulation does not support parameter gradients"
        if evaluator.edge_geometry_policy != "unit-f32-radius-f64-v1":
            return "native simulation requires unit-f32-radius-f64-v1 edge geometry"
        return None

    @classmethod
    def _from_calculator(
        cls, calc, structures, *, ids=None, skin="auto", _defer_evaluation=False
    ):
        """Transfer an admitted calculator to exclusive native simulation use."""
        batch = cls.__new__(cls)
        batch._initialize(calc, structures, ids, skin, _defer_evaluation)
        return batch

    def _initialize(self, calc, structures, ids, skin, defer_evaluation):
        reason = self._calculator_rejection_reason(calc)
        if reason is not None:
            raise ValueError(reason)
        # The supplied calculator may already own a staged cursor over this
        # evaluator. Retire it before changing the native prepared graph.
        calc.close()
        calc.reset()
        self._owner_thread = threading.get_ident()
        self._calculator = calc
        self.cutoff = calc.cutoff
        self._adaptive = isinstance(skin, str) and skin == "auto"
        self.skin = 0.5 if self._adaptive else skin
        self._session = None
        self._pack(structures, ids, evaluate_initial=not defer_evaluation)

    def _check_thread(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError(
                "Simulation batch operations require the creating thread"
            )

    def _require_session(self):
        self._check_thread()
        if self._session is None:
            raise RuntimeError("Simulation batch is closed")
        return self._session

    def _pack(self, structures, ids, *, evaluate_initial):
        structures = [
            a.copy()
            for a in ([structures] if isinstance(structures, Atoms) else structures)
        ]
        if not structures or any(
            not len(a) or not a.pbc.all() or a.constraints for a in structures
        ):
            raise ValueError("Expected nonempty, unconstrained, fully periodic systems")
        n = len(structures)
        ids = tuple(range(n) if ids is None else ids)
        if (
            len(ids) != n
            or len(set(ids)) != n
            or any(not isinstance(i, int) or not 0 <= i < 2**63 for i in ids)
        ):
            raise ValueError("Supply a unique nonnegative int64 ID per system")
        offsets = np.cumsum([0] + [len(a) for a in structures])
        x, cell = _geometry(structures)
        mass = np.concatenate([a.get_masses() for a in structures])
        p = np.concatenate([a.get_momenta() for a in structures]).ravel()
        if (
            not (mass > 0).all()
            or not np.isfinite(mass).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError("Expected finite positive masses and finite momenta")
        calc = self._calculator
        types = JoinedBatchEvaluator(calc)._node_types(
            np.concatenate([a.numbers for a in structures])
        )
        # A packed session owns its evaluator exclusively. Drop the old cursor
        # before preparing another graph, so no row or cache can retain a stale ID.
        self._session = None
        self._session = native._Simulation(
            calc.evaluator,
            types,
            offsets,
            ids,
            dict(x=x, cell=cell, p=p, mass=mass, method=np.zeros(21 * n)),
            self.skin,
            evaluate_initial,
            self._adaptive,
        )
        self.structures = structures
        self.ids = ids
        self.offsets = offsets

    def repack(self, structures, *, ids=None):
        """Install a new fixed-cell packing, ready for a tensor evaluation.

        All graph caches are rebuilt from the next supplied coordinates. The
        evaluator and its model artifacts remain resident.
        """
        self._require_session()
        self._pack(structures, ids, evaluate_initial=False)

    @property
    def tensor_device(self):
        """PyTorch device corresponding to the loaded native execution space."""
        kind, ordinal = self._require_session().dlpack_device()
        return "cpu" if kind == 1 else f"cuda:{ordinal}"

    def evaluate_tensors(self, positions):
        """Evaluate fixed-cell packed positions and return PyTorch energy and forces.

        Positions must be contiguous float32 or float64 on the exact native
        device, in the system/atom order declared by this batch. Output tensors
        own independent storage, using the input dtype. The bridge synchronizes
        the producer and consumer, with no bulk coordinate or result downloads.
        The potential retains its staged float32 precision for either tensor dtype.
        """
        import torch

        session = self._require_session()
        if not isinstance(positions, torch.Tensor):
            raise TypeError("Expected a PyTorch positions tensor")
        if positions.shape != (self.offsets[-1], 3) or not positions.is_contiguous():
            raise ValueError("Expected contiguous positions in packed atom order")
        if positions.dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected float32 or float64 tensor positions")
        if positions.device != torch.device(self.tensor_device):
            raise ValueError("Tensor must reside on the simulation's exact device")
        if positions.requires_grad:
            raise ValueError("Tensor evaluation does not support autograd")
        energy = torch.empty(
            len(self.ids), dtype=positions.dtype, device=positions.device
        )
        forces = torch.empty_like(positions)
        if positions.device.type == "cuda":
            # Kokkos may execute on a different stream from PyTorch. Synchronize
            # before exporting even when the caller's current stream is nondefault.
            torch.cuda.synchronize(positions.device)
        session.evaluate_tensors(
            torch.utils.dlpack.to_dlpack(positions),
            torch.utils.dlpack.to_dlpack(energy),
            torch.utils.dlpack.to_dlpack(forces),
        )
        return energy, forces

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._check_thread()
        self._session = None
        self._calculator = None

    def update_geometry(self, structures):
        """Replace coordinates and cells while preserving atom identities."""
        session = self._require_session()
        structures = list(structures)
        if len(structures) != len(self.ids) or any(
            not a.pbc.all() or not np.array_equal(a.numbers, b.numbers)
            for a, b in zip(structures, self.structures)
        ):
            raise ValueError("Expected the original atom ordering and periodicity")
        session.geometry(*_geometry(structures))

    @property
    def neighbor_diagnostics(self):
        """Read back per-system neighbor statistics only when requested."""
        stats = self._require_session().neighbor_stats()
        return [
            dict(
                id=system_id,
                adaptive=self._adaptive,
                skin=stats["skin"][i],
                builds=int(stats["builds"][i]),
                candidate_edges=int(stats["candidate_edges"][i]),
            )
            for i, system_id in enumerate(self.ids)
        ]

    def results(self):
        """Return detached ASE structures with a single-point calculator."""
        snap = self._require_session().snapshot()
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
