"""Optional fixed-cell adapter for torch-sim-atomistic 0.7.0."""

from time import perf_counter

import numpy as np
import torch
from ase.stress import voigt_6_to_full_3x3_stress
from torch_sim.integrators.nve import nve_init, nve_step
from torch_sim.io import atoms_to_state
from torch_sim.models.interface import ModelInterface


class JoinedModel(ModelInterface):
    """Only for the fixed composition, packing and cells supplied at initialization."""

    def __init__(self, batch, cells, device):
        super().__init__()
        self._device = device
        self._dtype = torch.float64
        self._compute_forces = self._compute_stress = True
        self.batch = batch
        self.samples = []
        self.bind(cells, range(len(cells)))

    def bind(self, cells, ids):
        """Rebind after slicing whole systems, preserving surviving ASE objects."""
        self.cells = cells
        self.ids = list(ids)
        if len(self.ids) != len(cells) or len(set(self.ids)) != len(cells):
            raise ValueError("one distinct trajectory ID per cell required")
        self.bounds = np.cumsum([len(c) for c in cells])[:-1]

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def forward(self, state, **kwargs):
        start = perf_counter()
        positions = state.positions.cpu().numpy()
        ids = state.system_extras["trajectory"].cpu().tolist()
        received = perf_counter()
        if ids != self.ids:
            raise ValueError("TorchSim repacking unsupported")
        for c, p in zip(self.cells, np.split(positions, self.bounds), strict=True):
            c.positions[:] = p
        ready = perf_counter()
        results = self.batch.evaluate(self.cells, ("energy", "forces", "stress"))
        returned = perf_counter()
        arrays = {
            "energy": np.array([r["energy"] for r in results]),
            "forces": np.concatenate([r["forces"] for r in results]),
            "stress": voigt_6_to_full_3x3_stress(
                np.stack([r["stress"] for r in results])
            ),
        }
        packed = perf_counter()
        out = {
            k: torch.as_tensor(v, device=self.device, dtype=self.dtype)
            for k, v in arrays.items()
        }
        self.sync()
        self.samples.append(
            np.diff([start, received, ready, returned, packed, perf_counter()]) * 1e6
        )
        self.last_results = results
        self.last_stress = out["stress"]
        return out


def simulation(cells, batch, dt, steps, dtype):
    from mh0_batch_md import joined_nve

    from symmetrix import load_backend

    device = torch.device(
        "cuda" if load_backend()._kokkos_default_execution_space() == "Cuda" else "cpu"
    )
    model = JoinedModel(batch, cells, device)
    plain = [c.copy() for c in cells]
    initial = atoms_to_state(cells, device=device, dtype=model.dtype)
    initial.system_extras["trajectory"] = torch.arange(len(cells), device=device)
    np.testing.assert_array_equal(
        initial.cell.mT.cpu().numpy(), np.stack([c.cell.array for c in cells])
    )
    state = nve_init(initial, model, kT=0.0)
    state.momenta = torch.as_tensor(
        np.concatenate([c.get_momenta() for c in cells]), device=device
    )
    model.sync()

    def advance():
        nonlocal state
        state = nve_step(state, model, dt=dt)
        model.sync()

    def report():
        for results in joined_nve(batch, plain, steps + 2, dt):
            pass
        expected = {
            "positions": np.concatenate([c.positions for c in plain]),
            "momenta": np.concatenate([c.get_momenta() for c in plain]),
            "energy": np.array([r["energy"] for r in results]),
            "forces": np.concatenate([r["forces"] for r in results]),
            "stress": voigt_6_to_full_3x3_stress(
                np.stack([r["stress"] for r in results])
            ),
        }
        errors = {}
        for k, v in expected.items():
            actual = (
                (model.last_stress if k == "stress" else getattr(state, k))
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(
                actual, v, atol=1e-5 if dtype == "float32" else 1e-10, rtol=0
            )
            errors[k] = float(np.max(np.abs(actual - v)))
        return {
            "device": str(device),
            "torch": torch.__version__,
            "max_abs": errors,
            "bridge_us": dict(
                zip(
                    ["receive_sync", "scatter", "evaluate", "pack", "send_sync"],
                    np.mean(model.samples[-steps:], axis=0),
                    strict=True,
                )
            ),
        }

    return advance, report
