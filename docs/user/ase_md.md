# Molecular Dynamics with ASE

Use the `Symmetrix` ASE calculator to run single-trajectory molecular dynamics
(NVE, NVT, and NPT) directly in Python on CPU, CUDA, HIP, or Apple Metal.

| Workload | Recommended guide |
|---|---|
| Single trajectory in Python (10–100k+ atoms, NVE/NVT/NPT, custom hooks) | This guide |
| One trajectory across HIP GPUs on one host, without MPI | {ref}`ase-multi-gpu` |
| CUDA or HIP GPUs with MPI, including multi-node runs | {doc}`lammps_md` |
| Many independent small cells run simultaneously (NVE/NVT/NPT) | {doc}`batch_md` |
| High-throughput structure relaxation / screening | {doc}`batch_relaxation` |

## Recommended calculator setup for MD

Select the native backend before importing `symmetrix`, install the optional
`neighbors` extra (`matscipy`) for fast host neighbor builds, and keep a
positive Verlet `neighbor_skin` so the calculator reuses neighbor topology
across steps instead of rebuilding every step.

```bash
python -m pip install "symmetrix-xl[neighbors]"
export SYMMETRIX_BACKEND=cuda13-sm120   # or cpu, cuda12-sm80, etc.
```

```python
from symmetrix import Symmetrix

calc = Symmetrix(
    "mace-omat-0-medium.json",
    dtype="float32",             # use "float64" for tightest energy conservation
    execution_pipeline="staged", # highest throughput; "whole-module" is default
    neighbor_skin="auto",        # start at 0.5 Å
)
```

Key settings for MD:

- **`execution_pipeline="staged"`**: Opts into the per-stage compiled pipeline
  used in the v0.3.0 throughput benchmarks across standard MACE (MH-0),
  MACE-MH-1 (`MACE_Nonlinear`), `MACEField`, `MACELES`, and `MACE_Polar`
  (S/M/L). First use may compile missing stages into `SYMMETRIX_JIT_CACHE` and
  reuse them in subsequent runs; see {doc}`execution`.
- **`dtype="float32"` vs. `"float64"`**: FP32 is the primary speed and capacity
  mode. Switch to `dtype="float64"` if long NVE energy drift or tight stress
  convergence requires double precision (check {doc}`/reference/execution_support_matrix`
  for per-family FP64 staged coverage).
- **`neighbor_skin`** defaults to `"auto"`. For untiled staged MH-0 MACE and
  MACELES without alchemical weights, the calculator adjusts the width between
  0.5 and 1.5 Å at rebuilds based on how many steps the last list survived.
  Other routes keep 0.5 Å. Read `calc.neighbor_diagnostics` to check the
  current width, candidate edge count and number of builds. A numeric value
  such as `neighbor_skin=1.0` fixes the width. Larger skins use more memory.
- **Device neighbor lists**: On CUDA and HIP, `SYMMETRIX_NEIGHBOR_BACKEND`
  defaults to `"automatic"`, which uses the native Kokkos periodic neighbor
  builder whenever `neighbor_skin > 0` and the cell is fully periodic (from 1
  atom on CUDA and HIP for staged two-layer MH-0, from 1 atom on CUDA and 512
  atoms on HIP for staged Polar, from 128 atoms on CUDA and 512 on HIP for
  untiled staged MACELES, and from 512 atoms for whole-module routes;
  one-layer MH-0 and `MACEField` build on the host). Set
  `SYMMETRIX_NEIGHBOR_BACKEND=host` to force host builds, or inspect
  `calc.neighbor_graph_backend` after the first step.

## Microcanonical (NVE) dynamics

Initialize velocities with `thermalize_momenta`, remove net drift
with `Stationary`, and advance with ASE's `VelocityVerlet`. Use NVE runs to
check timestep stability and energy conservation before launching production
trajectories.

```python
from ase import units
from ase.io import read
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet
from symmetrix import Symmetrix

atoms = read("initial.extxyz", index=0)
atoms.calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
)

thermalize_momenta(atoms, temperature_K=300.0)
Stationary(atoms)

dyn = VelocityVerlet(
    atoms,
    timestep=1.0 * units.fs,
    trajectory="nve.traj",
    logfile="nve.log",
    loginterval=10,
)
dyn.run(1000)
atoms.calc.close()
```

For non-periodic clusters or molecules, also call `ZeroRotation(atoms)` from
`ase.md.velocitydistribution` after `Stationary(atoms)`.

## Canonical (NVT) dynamics

For constant-temperature sampling, use ASE's `Langevin` (stochastic) or
`Bussi` (velocity-rescaling) thermostat. Both request only energy and forces
at each step.

```python
from ase import units
from ase.io import read
from ase.md.bussi import Bussi
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from symmetrix import Symmetrix

atoms = read("initial.extxyz", index=0)
atoms.calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
)
thermalize_momenta(atoms, temperature_K=300.0)
Stationary(atoms)

# Stochastic Langevin dynamics (friction in inverse ASE time units)
dyn = Langevin(
    atoms,
    timestep=1.0 * units.fs,
    temperature_K=300.0,
    friction=0.01 / units.fs,
    fixcm=False,
    trajectory="nvt-langevin.traj",
    logfile="nvt-langevin.log",
    loginterval=10,
)
dyn.run(2000)

# Or canonical velocity-rescaling (Bussi) dynamics
# dyn = Bussi(
#     atoms,
#     timestep=1.0 * units.fs,
#     temperature_K=300.0,
#     taut=100.0 * units.fs,
#     trajectory="nvt-bussi.traj",
#     logfile="nvt-bussi.log",
#     loginterval=10,
# )
# dyn.run(2000)

atoms.calc.close()
```

## Isothermal-isobaric (NPT) dynamics

Symmetrix evaluates analytic stress for fully periodic cells across all five
model families, so ASE barostats work directly. ASE's `IsotropicMTKNPT`
(Martyna-Tobias-Klein) requires only damping times and target pressure in ASE
units (`pressure_au`, where `1 GPa = units.GPa` and `1 bar = 1e-4 * units.GPa`).

```python
from ase import units
from ase.io import read
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from symmetrix import Symmetrix

atoms = read("initial.extxyz", index=0)
atoms.calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
)
thermalize_momenta(atoms, temperature_K=300.0)
Stationary(atoms)

dyn = IsotropicMTKNPT(
    atoms,
    timestep=1.0 * units.fs,
    temperature_K=300.0,
    pressure_au=0.0 * units.GPa,
    tdamp=100.0 * units.fs,
    pdamp=1000.0 * units.fs,
    trajectory="npt.traj",
    logfile="npt.log",
    loginterval=10,
)
dyn.run(2000)
atoms.calc.close()
```

For anisotropic cell fluctuations, ASE's `MelchionnaNPT` (from
`ase.md.melchionna`) or `NPT` (from `ase.md.npt`) can be used with an
explicit `mask` and `pfactor`; note that those integrators require the cell to
be in upper-triangular form.

## Large cells on one GPU (`tile-v3` and `tile-v4`)

When a standard MACE (MH-0) periodic cell **just exceeds untiled GPU memory**
(for example ~0.5M–3.6M SrTiO₃ atoms on a 32 GB GPU), enable staged row tiling
(`tile-v3`) first via `use_tiled_execution=True`:

```python
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
    use_tiled_execution=True,   # staged tile-v3 (foundation-pipeline-v3-tiled)
)
```

`tile-v3` keeps graph-wide `h1`/`h1_adj` without 2-hop halo recomputation,
giving substantially higher throughput than `tile-v4` (for example ~0.70 vs.
~1.1–1.4 µs/atom on RTX 5090 for MACE-OMAT-0 medium) as long as the cell fits
within ~7.2 KB/atom.

When a cell exceeds `tile-v3` memory—or for `MACE_Nonlinear`, `MACE_Polar`,
`MACEField`, or `MACELES`—enable memory-bounded spatial-tile streaming
(`tile_mode="tile-v4"`) alongside `execution_pipeline="staged"`:

```python
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    neighbor_skin=0.5,
    execution_staged={
        "tile_mode": "tile-v4",
        "tile_atoms": 1024,          # or set "memory_budget_bytes" instead
    },
)
```

`tile-v4` streams Morton-ordered spatial tiles with exact $T$-shell periodic
halos so neural activation memory stays $O(B)$ independent of total atom count
$N$, matching untiled energies, forces, and stress without truncating
interactions. It supports staged MH-0 (1L/2L), `MACEField` (2L), `MACELES`
(2L), `MACE_Nonlinear` (MH-1), and `MACE_Polar` (S/M/L). On CUDA and HIP,
`tile-v4` defaults to Kokkos device-resident spatial neighbor search and
multi-tile Verlet-skin caching when `neighbor_skin > 0`
(`SYMMETRIX_TILE_V4_SPATIAL_SEARCH=auto|device|host`).

(ase-multi-gpu)=
## One ASE trajectory on multiple GPUs on the same host

The experimental `DistributedSymmetrix` calculator splits **one structure**
across HIP devices on a single machine. ASE advances the trajectory in the
parent process. One worker per GPU evaluates a spatial domain and exchanges
features and adjoints with other workers through RCCL. For independent
trajectories see {doc}`batch_md`. For CUDA on one host see
{ref}`lammps-multi-gpu`. For multi-node runs see {doc}`lammps_md`.

### Prepare the host

1. Install the CPU frontend and HIP backend built from the same revision
   with `DistributedSymmetrix` support. Check the selected backend with
   `symmetrix backend list` and `symmetrix doctor`. For Hygon see {doc}`dcu`.
2. Use a staged, field-free, two-interaction FP32 standard MACE (MH-0)
   model. Make RCCL and shared memory available to all workers. In a
   container, check the available space in `/dev/shm`.
3. Allocate **one task** with all GPUs visible. For example, a Slurm site
   using the DCU resource name can request
   `--nodes=1 --ntasks=1 --gres=dcu:4`. Launch Python once without
   `mpirun`. Device numbers index the visible list, so with
   `HIP_VISIBLE_DEVICES=2,3` pass `--devices 0 1`. Each worker needs a
   distinct physical GPU.

### Run and check the trajectory

Download {download}`multi_gpu_ase.py <examples/multi_gpu_ase.py>` and run it
with a model JSON and an ASE-readable structure. The example runs NVE with
a 1 fs timestep. It preserves input momenta and starts from rest if none
are present. Choose a timestep suitable for your model and structure.

```bash
# Two GPUs with a 2 × 1 × 1 grid
python multi_gpu_ase.py model.json initial.extxyz --devices 0 1 \
    --steps 100 --trajectory two.traj

# Four GPUs with a 2 × 2 × 1 grid
python multi_gpu_ase.py model.json initial.extxyz --devices 0 1 2 3 \
    --steps 100 --trajectory four.traj
```

Check the initial energy against a single-device calculation on the same
structure. The script prints edge counts in device order. If one domain has
most of the edges, try a different `domain_grid` in the calculator call.
Its three dimensions must multiply to the number of devices.

Each GPU builds its own domain using Kokkos for bulk cells, slabs, wires
and isolated structures. Stress requires a nonzero ASE cell volume.
RCCL transfers can overlap computation from the first graph when a domain
has both interior and boundary rows. Add `--no-overlap` for a serialized
baseline with the same devices and input.

When adapting the script, keep the `if __name__ == "__main__":` guard so
spawned workers do not launch more workers. Use the calculator as a context
manager to release workers and shared memory. See {ref}`distributed-ase-api`
for the Python example, neighbor rebuilds and timeout behavior.

## Model-family and performance options

- **Multi-head models**: Pass `head="omat_pbe"` (inspect available names via
  `calc.available_heads`) so every MD step evaluates the intended head.
- **MACE-POLAR-1**: Set `total_charge`, `total_spin`, `fermi_level`,
  `electric_field`, and `polar_electrostatics="auto"` (or `"pme"` with
  `polar_pme_mesh=(64, 64, 64)` and `polar_pme_order=6` on large fully
  periodic cells with FFTW/cuFFT/hipFFT).
- **MACELES**: `les_electrostatics="auto"` automatically switches periodic
  cells from explicit reciprocal summation to PME on large boxes when an FFT
  provider is compiled in; override with `les_electrostatics="pme"` or
  `"explicit_sum"`. See {doc}`/mace_les`.
- **MACEField**: Pass `electric_field=[0.0, 0.0, 0.01]` to `Symmetrix(...)`
  for constant-field MD, or use `FieldAwareCalculator` when combining a
  field-free baseline potential with a MACEField correction.
- **Additive dispersion**: Attach `corrections=[D3Correction(functional="pbe")]`
  or `FourierD3Correction(...)` only when the checkpoint was trained without
  dispersion; see {doc}`dispersion_corrections`.
- **Alchemical MD**: Standard two-layer MACE supports `alchemical={"Sr": {"Sr": 0.5, "Ba": 0.5}}`
  for thermodynamic integration or disordered-site MD on both whole-module and
  staged routes; see {doc}`models`.
- **Autotuning (CUDA FP32 two-layer MH-0)**: Pass
  `execution_staged={"autotune": True}` on representative MD cells to benchmark
  and cache radial stage schedules under `SYMMETRIX_JIT_CACHE/schedules/`; see
  {doc}`execution`.
- **Bitwise-repeatable GPU forces**: On untiled staged standard `MACE`, pass
  `execution_staged={"deterministic": True}` to eliminate ULP-level atomic-add
  ordering variance across runs on CUDA (adds roughly 10% overhead).

## Diagnostics and trajectory output

### Measure time between evaluations

Run several steps per `dyn.run()` call when possible. ASE's Melchionna
integrator checks the cell and positions at the start of each call. A loop
around `dyn.run(1)` repeats that work at every step.

Start timing after warmup to see how much time passes between evaluations.
The threshold below is an example for a small cell. Set it to a gap that
would matter for your workload.

```python
dyn.run(20)
calc = atoms.calc
calc.start_calculation_timing(idle_warning_threshold_ms=0.5)
dyn.run(200)
timing = calc.stop_calculation_timing()
print(timing["idle_fraction"], timing["max_idle_ms"], timing["gaps_over_threshold"])
```

The calculator logs the first gap longer than the threshold and counts every
such gap. Omit the threshold to collect timings silently. The gap includes
ASE integration, cached property requests, observers, I/O and any other work
between calls. The calculator uses a host clock without synchronizing the GPU,
so the gap alone cannot establish device utilization. See the
{doc}`/reference/python_api` for the timing fields.

### Trajectory output

Write extended XYZ trajectories directly from an observer if you prefer plain
text over ASE's binary `.traj` format, and inspect neighbor reuse after a short
warmup to confirm that `neighbor_skin` is effective:

```python
from ase.io import write

def save_frame():
    write("md.extxyz", atoms, append=True)

dyn.attach(save_frame, interval=10)
dyn.run(200)

print(atoms.calc.neighbor_diagnostics)
```

Call `atoms.calc.close()` when finished to release staged cursors and device
workspaces promptly. If a standalone script imports both `torch` and
`symmetrix` on CUDA, run `gc.collect()` and `load_backend()._finalize_kokkos()`
(with `from symmetrix import load_backend`) before process exit so Kokkos tears
down before PyTorch releases CUDA.
