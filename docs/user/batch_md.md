# Batched Small-Cell MD with TorchSim and AtomBatch

Small periodic cells (tens to a few hundred atoms) rarely saturate a modern
GPU when integrated one trajectory at a time. Running many independent cells
together in a single Symmetrix batch increases device utilization while
preserving each system's own cell, species, momenta, and thermostat state.

Choose the driver according to the ensemble and integrator you need:

| Driver | Best for | Ensembles | Execution bridge |
|---|---|---|---|
| **TorchSim** (`symmetrix.torchsim.TorchSimModel`) | High-throughput fixed-cell NVE / NVT across many small cells, including multi-temperature sweeps | Fixed-cell NVE and NVT (BAOAB Langevin, Nosé-Hoover, velocity-rescale) | Zero-copy DLPack native tensor bridge on CPU/CUDA for standard staged FP32 MH-0; host bridge (`JoinedBatchEvaluator`) for all five model families |
| **AtomBatch** (`atombatch` + `JoinedBatchEvaluator`) | Arbitrary ASE integrators, variable-cell NPT, custom ASE observers, and queue-limited concurrency (`max_active`) | NVE, NVT (`Langevin`, `Bussi`, `NoseHooverChainNVT`), and variable-cell NPT (`IsotropicMTKNPT`, `MelchionnaNPT`) | Shared `JoinedBatchEvaluator` over any admitted batch model family (`MACE`, `MACE_Nonlinear`, `MACEField`, `MACELES`, `MACE_Polar`) |

For high-throughput geometry optimization on the same drivers, see
{doc}`batch_relaxation`. For the lower-level `evaluate_batch`,
`JoinedBatchEvaluator`, and `SimulationBatch` APIs, see
{doc}`batch_evaluation`.

## Install one driver

Start from a working Symmetrix installation (see {doc}`installation`) and
install either TorchSim or AtomBatch:

```bash
python -m pip install "ase==3.30.0" "matscipy==1.3.1"

# TorchSim (choose CPU PyTorch or the CUDA PyTorch matching your Symmetrix backend)
python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "torch-sim-atomistic==0.7.0"

# Or AtomBatch (does not require PyTorch or TorchSim)
python -m pip install "atombatch==0.2.3"
```

## Multiple small-cell NVE and NVT with TorchSim

`symmetrix.torchsim.TorchSimModel` implements TorchSim's `ModelInterface`
(returning `energy` and `forces` for fixed cells), so it plugs directly into
TorchSim's NVE (`nve_init`, `nve_step`) and NVT (`nvt_langevin_init`,
`nvt_langevin_step`, `nvt_nose_hoover_init`, `nvt_vrescale_init`) integrators.

For standard staged FP32 MH-0 on CPU or CUDA with fully periodic positive-volume
cells, `bridge="auto"` automatically selects the **native DLPack tensor bridge**,
keeping positions, momenta, energies, and forces resident on the GPU across MD
steps with no per-step host-device coordinate transfers. Other admitted model
families and precisions (including MH-1, `MACEField`, `MACELES`, and
`MACE_Polar` with grouped PME) automatically use the **host bridge** while still
executing the potential on the selected Symmetrix GPU/CPU backend.

```python
import gc
import torch
from ase import units
from ase.io import read
from symmetrix import Symmetrix, load_backend
from symmetrix.torchsim import TorchSimModel
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.io import atoms_to_state

cells = read("small_cells.extxyz", index=":")
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
    joined_neighbor_skin=0.5,
)

dt = 1.0 * units.fs              # ASE/TorchSim internal time units
kT = 300.0 * units.kB            # eV (scalar or shape [n_systems] tensor)
gamma = 0.01 / units.fs          # inverse internal time units

with TorchSimModel(calc, cells, bridge="auto") as model:
    print(f"Using {model.bridge} bridge on {model.device}")
    initial = atoms_to_state(cells, device=model.device, dtype=model.dtype)
    initial.system_extras["trajectory"] = torch.arange(
        len(cells), device=model.device, dtype=torch.int64
    )
    initial.rng = 42

    state = nvt_langevin_init(initial, model, kT=kT)
    for step in range(1, 501):
        state = nvt_langevin_step(state, model, dt=dt, kT=kT, gamma=gamma)
        if step % 100 == 0:
            energies = state.energy.detach().cpu().numpy()
            print(f"step {step}: mean E = {energies.mean():.4f} eV")

# Finalize Kokkos before PyTorch tears down CUDA in standalone scripts
gc.collect()
load_backend()._finalize_kokkos()
```

Tips for TorchSim small-cell MD:

- **Multi-temperature sweeps in one batch**: Pass a 1D tensor of length
  `len(cells)` for `kT` (for example
  `kT = torch.linspace(300.0, 900.0, len(cells), device=model.device, dtype=model.dtype) * units.kB`)
  to thermalize and integrate replicas at different temperatures simultaneously.
- **NVE runs**: Replace `nvt_langevin_init`/`nvt_langevin_step` with
  `nve_init(initial, model, kT=kT)` and `nve_step(state, model, dt=dt)` from
  `torch_sim.integrators.nve`.
- **Units**: TorchSim's integrators operate in the same internal unit system
  as ASE (Å, eV, amu), so `ase.units.fs` and `ase.units.kB` convert directly
  (equivalently, `0.001 * MetalUnits.time` and `MetalUnits.temperature` from
  `torch_sim.units`).
- **Fixed cells**: `TorchSimModel` exposes energy and forces only
  (`_compute_stress = False`). Use AtomBatch below for variable-cell NPT.

## Multiple small-cell NVT, NVE, and NPT with AtomBatch

AtomBatch schedules independent ASE MD trajectories through a shared
`JoinedBatchEvaluator`. Each trajectory keeps its own neighbor-cache source
token (`SOURCE_KEY`), ASE integrator, and observers.

### Fixed-cell NVE or NVT with `ab.molecular_dynamics`

```python
import atombatch as ab
import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from symmetrix import JoinedBatchEvaluator, Symmetrix
from symmetrix.batch import SOURCE_KEY

cells = read("small_cells.extxyz", index=":")
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
    joined_neighbor_skin=0.5,
)
joined = JoinedBatchEvaluator(calc)

def evaluate(frames, properties=("energy", "forces")):
    if len(frames) == 1:
        calc.calculate(frames[0], list(properties))
        return [calc.results]
    return joined.evaluate(frames, properties)

scheduler = ab.Scheduler(max_active=min(32, len(cells)))
scheduler.add_model("symmetrix", ab.FunctionBackend(evaluate))

trajectories = {i: [] for i in range(len(cells))}

for i, template in enumerate(cells):
    atoms = template.copy()
    rng = np.random.default_rng(42 + i)
    thermalize_momenta(atoms, temperature_K=300.0, rng=rng)
    Stationary(atoms)

    def record(frame, idx=i):
        snap = frame.copy()
        snap.info.pop(SOURCE_KEY, None)
        trajectories[idx].append(snap)

    task = ab.molecular_dynamics(
        atoms,
        Langevin,
        steps=200,
        observers=[(record, 10)],
        timestep=1.0 * units.fs,
        temperature_K=300.0,
        friction=0.01 / units.fs,
        fixcm=False,
        rng=rng,
    )
    scheduler.submit(task, "symmetrix", name=str(i))

for finished in scheduler.run():
    if not finished.ok:
        raise finished.error
    idx = int(finished.name)
    write(f"traj_{idx}.extxyz", trajectories[idx])

calc.close()
```

Swap `Langevin` for `VelocityVerlet` (NVE) or `Bussi` / `NoseHooverChainNVT`
(NVT) with the matching ASE keyword arguments.

### Variable-cell NPT across multiple small cells

`ab.molecular_dynamics` requests `("energy", "forces")` by default. To run
variable-cell NPT in batches, submit a task that requests stress through
`ctx.calculator(properties=("energy", "forces", "stress"))` (after thermalizing
`initial` with `thermalize_momenta` and `Stationary` as above):

```python
from ase import units
from ase.md.nose_hoover_chain import IsotropicMTKNPT

def make_npt_task(initial, *, steps=200, temperature_K=300.0, pressure_GPa=0.0):
    def task(ctx):
        image = initial.copy()
        image.calc = ctx.calculator(properties=("energy", "forces", "stress"))
        dyn = IsotropicMTKNPT(
            image,
            timestep=1.0 * units.fs,
            temperature_K=temperature_K,
            pressure_au=pressure_GPa * units.GPa,
            tdamp=100.0 * units.fs,
            pdamp=1000.0 * units.fs,
            logfile=None,
        )
        dyn.run(steps)
        return {
            "atoms": image,
            "energy": image.get_potential_energy(),
            "forces": image.get_forces(),
            "stress": image.get_stress(),
            "steps": dyn.nsteps,
        }
    return task
```

Each cell evolves its own lattice parameters independently while Symmetrix
computes per-structure stresses inside the joined evaluation.

## Downloadable CLI driver

Download {download}`batch_md.py <examples/batch_md.py>` (located in
`docs/user/examples/batch_md.py` in the source checkout) to run batched NVE,
NVT, or NPT MD directly from a multi-frame extended XYZ file:

```bash
export SYMMETRIX_BACKEND=cuda13-sm120   # or cpu

# Batched NVT with TorchSim (native DLPack GPU bridge for staged FP32 MH-0)
python batch_md.py torchsim model.json small_cells.extxyz final-nvt.extxyz \
    --ensemble nvt --steps 500 --timestep-fs 1.0 --temperature 300.0

# Batched NVE with TorchSim
python batch_md.py torchsim model.json small_cells.extxyz final-nve.extxyz \
    --ensemble nve --steps 500 --timestep-fs 0.5 --temperature 300.0

# Batched variable-cell NPT with AtomBatch
python batch_md.py atombatch model.json small_cells.extxyz final-npt.extxyz \
    --ensemble npt --steps 500 --timestep-fs 1.0 --temperature 300.0 --pressure-gpa 0.0
```

Add `--execution-pipeline whole-module` or `--potential-dtype float64` when
needed for a particular model family or precision target. The output `.extxyz`
preserves the original input order and stores `input_index`, `steps`, and
`temperature_K` in `Atoms.info` alongside single-point energy and forces (and
stress for NPT).
