"""Optional TorchSim FIRE driver for Symmetrix joined batches.

Import this module explicitly with torch-sim-atomistic 0.7.0 installed.
"""

import threading
from operator import index

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress
from torch_sim.io import atoms_to_state
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers.cell_filters import CellFilter
from torch_sim.optimizers.fire import fire_init, fire_step
from torch_sim.state import concatenate_states

from . import load_backend
from .batch import (
    SOURCE_KEY,
    JoinedBatchEvaluator,
    Source,
    _admit_route,
    _admit_structures,
    _check_alchemical_structures,
)
from .calculator import Symmetrix
from .simulation import SimulationBatch


def _structures(structures):
    cells = [structures] if isinstance(structures, Atoms) else list(structures)
    if not cells or any(
        not isinstance(a, Atoms)
        or not len(a)
        or a.constraints
        or not np.isfinite(a.positions).all()
        or not np.isfinite(a.cell.array).all()
        or (a.pbc.any() and np.linalg.matrix_rank(a.cell.array[a.pbc]) != a.pbc.sum())
        for a in cells
    ):
        raise ValueError(
            "Expected nonempty, finite, unconstrained structures with valid periodic lattice vectors"
        )
    return cells


def _native_bridge_device(calc, route, frames, device, execution_space):
    reason = SimulationBatch._calculator_rejection_reason(calc, route=route)
    if reason is not None:
        return None, reason
    if any(not a.pbc.all() or np.linalg.det(a.cell.array) <= 1e-8 for a in frames):
        return None, "native simulation requires fully periodic positive-volume cells"
    if not 0 <= calc.joined_neighbor_skin < 100:
        return None, "native simulation requires a joined skin below 100 angstrom"
    if execution_space in ("Serial", "OpenMP", "Threads"):
        native_device = torch.device("cpu")
    elif execution_space == "Cuda":
        if torch.version.cuda is None or not torch.cuda.is_available():
            return (
                None,
                "native CUDA bridge requires CUDA-enabled PyTorch and an available device",
            )
        environment = calc.evaluator.device_cuda_environment
        if (
            not environment["available"]
            or environment["device_ordinal"] >= torch.cuda.device_count()
        ):
            return None, "native CUDA device is unavailable to PyTorch"
        native_device = torch.device("cuda", environment["device_ordinal"])
    else:
        return None, f"native tensor bridge does not serve {execution_space}"
    if device is not None:
        selected = torch.device(device)
        if selected.type == "cuda" and selected.index is None:
            selected = torch.device("cuda", native_device.index)
        elif selected.type == "cpu":
            selected = torch.device("cpu")
        if selected != native_device:
            return (
                None,
                f"native tensor bridge requires TorchSim device {native_device}",
            )
    return native_device, None


def _validate_variable_cells(cells):
    if any(not a.pbc.all() or np.linalg.det(a.cell.array) <= 0 for a in cells):
        raise ValueError(
            "Variable-cell FIRE requires fully periodic positive-volume cells"
        )


class TorchSimModel(ModelInterface):
    """Ordered trajectories with one exclusively used calculator.

    ``model`` is a model path (staged float32 by default) or a configured
    ``Symmetrix`` calculator. Pass a calculator to select a different potential
    precision, execution route, head, or other calculator options. Do not use
    that calculator elsewhere while this adapter is active. Operations must
    be confined to the creating thread.

    Set ``state.system_extras['trajectory']`` to the corresponding input
    indices for every state. Whole systems may be reordered, removed or added.
    ``bridge='auto'`` selects native tensor evaluation for eligible standard
    staged FP32 MH0 on its exact CPU or CUDA device. Other admitted joined
    routes use the host bridge. Explicit ``bridge='native'`` requires native
    eligibility. ``bridge='host'`` selects public joined ASE evaluation, with
    host staging when TorchSim is on CUDA. The resolved bridge is reported by
    ``model.bridge``.

    Set ``variable_cell=True`` for fully periodic cells that can change during
    optimization. This selects the host bridge and returns the full stress
    tensor for each system. The default fixed-cell mode returns energy and forces.

    For a model path, the native bridge tunes the skin from 0.5 angstrom
    while the host bridge keeps 0.5. Numeric values are fixed. A configured calculator
    retains its neighbor skins; an explicit skin must match its joined skin.
    """

    def __init__(
        self,
        model,
        structures,
        *,
        device=None,
        dtype=None,
        skin=None,
        bridge="auto",
        variable_cell=False,
    ):
        super().__init__()
        if bridge not in ("auto", "native", "host"):
            raise ValueError("bridge must be 'auto', 'native', or 'host'")
        self._dtype = torch.float64 if dtype is None else dtype
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("TorchSimModel requires torch.float32 or torch.float64")
        self._compute_forces = True
        self._compute_stress = variable_cell
        self._frames = [a.copy() for a in _structures(structures)]
        if variable_cell:
            _validate_variable_cells(self._frames)
            if bridge == "native":
                raise ValueError("Variable-cell FIRE requires the host bridge")
        self._owner_thread = threading.get_ident()
        self._active_ids = None
        self._expected = None
        self._simulation = None
        self._joined = None
        self._calculator = None
        self._closed = False
        tune_skin = not isinstance(model, Symmetrix) and (
            skin is None or skin == "auto"
        )
        if isinstance(model, Symmetrix):
            calc = model
            if skin is not None and skin != calc.joined_neighbor_skin:
                raise ValueError(
                    "For a configured calculator, skin must match joined_neighbor_skin"
                )
        else:
            skin = 0.5 if tune_skin else skin
            calc = Symmetrix(
                str(model),
                dtype="float32",
                streamed_edges="direct",
                execution_pipeline="staged",
                neighbor_skin=skin,
                joined_neighbor_skin=skin,
            )
        route = _admit_route(calc)
        if calc.alchemical is None:
            _admit_structures(
                calc, route, self._frames, self._properties, allow_single=True
            )
            for i, frame in enumerate(self._frames):
                if "head" in frame.info and frame.info["head"] != calc.head:
                    raise ValueError(
                        f"Structure {i} requests a different calculator head"
                    )
        else:
            _check_alchemical_structures(calc, self._frames)
        execution_space = load_backend()._kokkos_default_execution_space()
        native_device = None
        if bridge != "host" and not variable_cell:
            native_device, reason = _native_bridge_device(
                calc, route, self._frames, device, execution_space
            )
            if bridge == "native" and reason is not None:
                raise ValueError(reason)
        self._calculator = calc
        if native_device is not None:
            self.bridge = "native"
            self._simulation = SimulationBatch._from_calculator(
                calc,
                self._frames[:1],
                ids=[0],
                skin="auto" if tune_skin else calc.joined_neighbor_skin,
                _defer_evaluation=True,
            )
            selected = torch.device(self._simulation.tensor_device)
            if selected != native_device:
                self.close()
                raise RuntimeError("Native tensor device changed during construction")
            self._active_ids = (0,)
        else:
            self.bridge = "host"
            calc.close()
            calc.reset()
            if device is None:
                device = (
                    "cuda"
                    if execution_space in ("Cuda", "HIP") and torch.cuda.is_available()
                    else "cpu"
                )
            selected = torch.device(device)
            for a in self._frames:
                a.info[SOURCE_KEY] = Source()
            self._joined = JoinedBatchEvaluator(calc)
        if selected.type == "cuda" and selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        elif selected.type == "cpu":
            selected = torch.device("cpu")
        self._device = selected

    @property
    def _properties(self):
        return (
            ("energy", "forces", "stress")
            if self.compute_stress
            else ("energy", "forces")
        )

    def _check_thread(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("TorchSimModel operations require the creating thread")

    def close(self):
        """Release the native session and joined graph state."""
        self._check_thread()
        if self._simulation is not None:
            self._simulation.close()
            self._simulation = None
        self._joined = None
        if self._calculator is not None:
            self._calculator.close()
            self._calculator.reset()
            self._calculator = None
        self._expected = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check_layout(self, state, ids, frames):
        if state.positions.device != self.device or state.positions.dtype != self.dtype:
            raise ValueError("TorchSim state device and dtype must match the model")
        if ids != self._active_ids or self._expected is None:
            numbers = torch.as_tensor(
                np.concatenate([a.numbers for a in frames]), device=self.device
            )
            systems = torch.as_tensor(
                np.repeat(np.arange(len(ids)), [len(a) for a in frames]),
                device=self.device,
            )
            cells = torch.as_tensor(
                np.stack([a.cell.array.T for a in frames]),
                device=self.device,
                dtype=self.dtype,
            )
            pbc = torch.as_tensor(np.stack([a.pbc for a in frames]), device=self.device)
            expected = numbers, systems, cells, pbc
        else:
            expected = self._expected
        numbers, systems, cells, pbc = expected
        if (
            state.positions.shape != (len(numbers), 3)
            or state.atomic_numbers.shape != numbers.shape
            or state.system_idx.shape != systems.shape
            or state.cell.shape != cells.shape
            or state.pbc.shape != pbc.shape
            or not bool(
                (state.atomic_numbers == numbers).all()
                & (state.system_idx == systems).all()
                & (self.compute_stress or (state.cell == cells).all())
                & (state.pbc == pbc).all()
            )
        ):
            raise ValueError(
                "Expected the original atom ordering, fixed cells and periodicity"
            )
        if self._simulation is not None and ids != self._active_ids:
            self._simulation.repack(frames, ids=ids)
        self._active_ids = ids
        self._expected = expected

    @torch.no_grad()
    def forward(self, state, **kwargs):
        self._check_thread()
        if self._closed:
            raise RuntimeError("TorchSimModel is closed")
        trajectory = state.system_extras.get("trajectory")
        if (
            trajectory is None
            or trajectory.shape != (state.n_systems,)
            or trajectory.dtype != torch.int64
        ):
            raise ValueError("Expected one int64 trajectory index per system")
        ids = tuple(trajectory.tolist())
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(not 0 <= i < len(self._frames) for i in ids)
        ):
            raise ValueError("Expected distinct original trajectory indices")
        frames = [self._frames[i] for i in ids]
        self._check_layout(state, ids, frames)
        if self._simulation is not None:
            energy, forces = self._simulation.evaluate_tensors(
                state.positions.contiguous()
            )
            return {"energy": energy, "forces": forces}
        if self.compute_stress:
            cells = state.cell.detach().cpu().numpy().transpose(0, 2, 1)
            if not np.isfinite(cells).all() or np.any(np.linalg.det(cells) <= 0):
                raise ValueError("Expected finite positive-volume cells")
            for frame, cell in zip(frames, cells, strict=True):
                frame.set_cell(cell)
        positions = state.positions.detach().cpu().numpy()
        bounds = np.cumsum([len(a) for a in frames])[:-1]
        for frame, xyz in zip(frames, np.split(positions, bounds), strict=True):
            frame.positions[:] = xyz
        if len(frames) == 1:
            calc = self._joined.calculator
            calc.calculate(frames[0], list(self._properties))
            rows = [calc.results]
        else:
            rows = self._joined.evaluate(frames, self._properties)
        result = {
            "energy": torch.as_tensor(
                [r["energy"] for r in rows], dtype=self.dtype, device=self.device
            ),
            "forces": torch.as_tensor(
                np.concatenate([r["forces"] for r in rows]),
                dtype=self.dtype,
                device=self.device,
            ),
        }
        if self.compute_stress:
            result["stress"] = torch.as_tensor(
                voigt_6_to_full_3x3_stress(np.stack([r["stress"] for r in rows])),
                dtype=self.dtype,
                device=self.device,
            )
        return result


def _completed_snapshots(
    state, cells, active, done, counts, peaks, gradients, fmax, output
):
    completed = state[done]
    positions = completed.positions.detach().cpu().numpy()
    forces = completed.forces.detach().cpu().numpy()
    energies = completed.energy.detach().cpu().numpy()
    variable_cell = gradients is not None
    if variable_cell:
        lattices = completed.cell.detach().cpu().numpy().transpose(0, 2, 1)
        stresses = full_3x3_to_voigt_6_stress(completed.stress.detach().cpu().numpy())
    start = 0
    for j, (slot, energy) in enumerate(zip(done, energies, strict=True)):
        i = active[slot]
        frame = cells[i].copy()
        end = start + len(frame)
        frame.positions[:] = positions[start:end]
        frame.info.pop(SOURCE_KEY, None)
        frame.info.update(
            input_index=i,
            steps=counts[i],
            max_force=float(peaks[slot]),
            converged=bool((gradients if variable_cell else peaks)[slot] < fmax),
        )
        results = dict(energy=float(energy), forces=forces[start:end])
        if variable_cell:
            frame.set_cell(lattices[j])
            frame.info["max_gradient"] = float(gradients[slot])
            results["stress"] = stresses[j]
        frame.calc = SinglePointCalculator(frame, **results)
        output[i] = frame
        start = end


def _max_norms(forces, state):
    norms = torch.linalg.vector_norm(forces, dim=1)
    peaks = norms.new_zeros(state.n_systems)
    return peaks.scatter_reduce_(0, state.system_idx, norms, reduce="amax")


@torch.no_grad()
def relax(
    model,
    structures,
    *,
    fmax=0.05,
    steps=200,
    max_active=32,
    max_atoms=None,
    variable_cell=None,
):
    """Relax independent structures using TorchSim's ASE-style FIRE.

    A variable-cell TorchSimModel selects TorchSim's Frechet cell filter.
    For a custom stress-capable model, pass ``variable_cell=True`` explicitly.
    Each structure has its own force tolerance test and step limit. Admit new
    structures in input order whenever the active system and atom budgets allow
    it, preserving the optimizer state of surviving systems. Return detached
    ASE snapshots in the original order with energy, forces, and termination
    metadata in ``Atoms.info``. ``max_atoms`` bounds active atom count and is
    optional. It does not estimate total model memory.
    """
    cells = _structures(structures)
    steps = index(steps)
    max_active = index(max_active)
    max_atoms = None if max_atoms is None else index(max_atoms)
    if not np.isfinite(fmax) or fmax <= 0 or steps < 0:
        raise ValueError("Use a positive finite fmax and nonnegative step limit")
    if max_active <= 0 or (max_atoms is not None and max_atoms < max(map(len, cells))):
        raise ValueError("Active budgets must admit at least one structure at a time")
    if not model.compute_forces:
        raise ValueError("FIRE requires a model with forces")
    if variable_cell is None:
        variable_cell = isinstance(model, TorchSimModel) and model.compute_stress
    if variable_cell:
        if not model.compute_stress:
            raise ValueError(
                "Variable-cell FIRE requires a stress-capable model; use TorchSimModel(..., variable_cell=True)"
            )
        _validate_variable_cells(cells)

    output = [None] * len(cells)
    counts = [0] * len(cells)
    active = []
    pending = 0
    state = None
    while active or pending < len(cells):
        # Initialize only newcomers. TorchSim retains the timestep, velocities,
        # alpha and positive-step counters of the systems already in flight.
        current_atoms = sum(len(cells[i]) for i in active)
        incoming = []
        while pending < len(cells) and len(active) + len(incoming) < max_active:
            size = len(cells[pending])
            if max_atoms is not None and current_atoms + size > max_atoms:
                break
            incoming.append(pending)
            current_atoms += size
            pending += 1
        if incoming:
            initial = atoms_to_state(
                [cells[i] for i in incoming], device=model.device, dtype=model.dtype
            )
            initial.system_extras["trajectory"] = torch.tensor(
                incoming, device=model.device, dtype=torch.int64
            )
            new_state = fire_init(
                initial,
                model,
                cell_filter=CellFilter.frechet if variable_cell else None,
            )
            state = (
                new_state if state is None else concatenate_states([state, new_state])
            )
            active.extend(incoming)

        # Reduce forces to one number per system on the optimizer's device.
        # Python only needs the scalar peaks and completion decisions until a
        # trajectory is finished and its snapshot is materialized on the host.
        peaks = _max_norms(state.forces, state)
        peaks.masked_fill_(~torch.isfinite(state.energy), torch.nan)
        gradients = None
        if variable_cell:
            atomic = _max_norms(state.deform_grad_forces(), state)
            lattice = torch.linalg.vector_norm(state.cell_forces, dim=2).amax(dim=1)
            gradient = torch.maximum(atomic, lattice)
            gradient.masked_fill_(
                ~torch.isfinite(state.stress).all(dim=(1, 2)), torch.nan
            )
            peaks, gradients = torch.stack((peaks, gradient)).cpu().numpy()
        else:
            peaks = peaks.cpu().numpy()
        residuals = gradients if variable_cell else peaks
        if not np.isfinite(peaks).all() or not np.isfinite(residuals).all():
            bad = [
                i
                for i, peak, residual in zip(active, peaks, residuals, strict=True)
                if not np.isfinite(peak) or not np.isfinite(residual)
            ]
            raise ValueError(f"Nonfinite energy, force or stress in trajectories {bad}")
        done = [
            slot
            for slot, i in enumerate(active)
            if residuals[slot] < fmax or counts[i] == steps
        ]
        if done:
            _completed_snapshots(
                state, cells, active, done, counts, peaks, gradients, fmax, output
            )
            finished = set(done)
            keep = [slot for slot in range(len(active)) if slot not in finished]
            state = state[keep] if keep else None
            active = [active[slot] for slot in keep]
            # Refill before advancing, including when new states converge at
            # initialization or the requested limit is zero.
            continue
        state = fire_step(state, model, fire_flavor="ase_fire")
        for i in active:
            counts[i] += 1
    return output
