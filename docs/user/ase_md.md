# Molecular Dynamics with ASE

Use the `Symmetrix` ASE calculator to run single-trajectory molecular dynamics
(NVE, NVT, and NPT) directly in Python on CPU, CUDA, HIP, or Apple Metal.

| Workload | Recommended guide |
|---|---|
| Single trajectory in Python (10–100k+ atoms, NVE/NVT/NPT, custom hooks) | This guide |
| Very large cells or multi-GPU / multi-node domain decomposition | {doc}`lammps_md` |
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
    neighbor_skin=0.5,           # Verlet skin in Angstrom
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
- **`neighbor_skin`**: Default `0.5` Å. Larger values (for example `0.5`–`1.0`
  Å) reduce rebuild frequency at the cost of extra candidate pairs; check
  `calc.neighbor_cache_build_count` and `calc.neighbor_cache_reuse_count` to
  tune for your timestep and temperature.
- **Device neighbor lists**: On CUDA and HIP, `SYMMETRIX_NEIGHBOR_BACKEND`
  defaults to `"automatic"`, which uses the native Kokkos periodic neighbor
  builder whenever `neighbor_skin > 0` and the cell is fully periodic (from 1
  atom on CUDA and HIP for staged two-layer MH-0, from 1 atom on CUDA and 512
  atoms on HIP for staged Polar, and from 512 atoms for whole-module routes;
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

For multi-GPU MD on very large cells, use LAMMPS instead; see {doc}`lammps_md`.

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

Write extended XYZ trajectories directly from an observer if you prefer plain
text over ASE's binary `.traj` format, and inspect neighbor reuse after a short
warmup to confirm that `neighbor_skin` is effective:

```python
from ase.io import write

def save_frame():
    write("md.extxyz", atoms, append=True)

dyn.attach(save_frame, interval=10)
dyn.run(200)

print(
    "neighbor backend:", atoms.calc.neighbor_graph_backend,
    "builds:", atoms.calc.neighbor_cache_build_count,
    "reuses:", atoms.calc.neighbor_cache_reuse_count,
)
```

Call `atoms.calc.close()` when finished to release staged cursors and device
workspaces promptly. If a standalone script imports both `torch` and
`symmetrix` on CUDA, run `gc.collect()` and `load_backend()._finalize_kokkos()`
(with `from symmetrix import load_backend`) before process exit so Kokkos tears
down before PyTorch releases CUDA.
