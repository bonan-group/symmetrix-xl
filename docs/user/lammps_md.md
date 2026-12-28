# LAMMPS MD and Multi-Rank MPI

Use `pair_symmetrix` to run high-throughput molecular dynamics in LAMMPS on
CPUs and GPUs, from single-rank simulations to multi-rank / multi-GPU MPI
domain decomposition.

This guide focuses on runnable MD workflows and multi-rank MPI deployment.
For building LAMMPS from source, adding optional LAMMPS packages, and the
complete pair-style keyword reference, see {doc}`lammps`.

## Choose a LAMMPS execution mode

| Workload | Pair style & mode | Inter-rank communication |
|---|---|---|
| Single rank (CPU or 1 GPU) | `no_domain_decomposition` + `execution_stage_pipeline staged` | None |
| Multi-rank MH-0 or MH-1 (standard domain decomposition) | `mpi_message_passing` + `execution_stage_pipeline staged` | Exchanges `H1` / hidden-state slabs plus standard LAMMPS ghost coordinates/forces |
| Multi-rank large cells, zero hidden-state exchange (MH-0, `MACEField`, MH-1, Polar) | `mpi_message_passing` + `execution_stage_pipeline staged` + `tile_mode tile-v4` | $T$-hop LAMMPS coordinate/force ghosts only (plus distributed PME for Polar); $O(B)$ activation workspace |
| Multi-rank `MACE_Polar` (S/M/L) | `symmetrix/mace/polar[/float32]/kk` + `mpi_message_passing` + `polar_electrostatics pme` | Distributed PME (FFTW on OpenMP or cuFFT on CUDA) plus backbone exchange (or $T$-hop ghosts under `tile-v4`) |
| Single-GPU capacity mode (CUDA FP32 MH-0) | `no_domain_decomposition` + `execution_stage_pipeline staged` + `use_tiled_execution yes` (or `tile_mode tile-v4`) | None (`tile-v3` also supports 2 ranks on 1 GPU) |

All Symmetrix pair styles require:

- `units metal` (positions in Å, energies in eV, time in ps — so `timestep 0.001` is 1 fs),
- `atom_style atomic` (or `charge` when overlaying explicit Coulomb styles),
- `atom_modify map yes`,
- `newton on` (and `-pk kokkos neigh half newton on` when launching Kokkos
  styles with `-sf kk`),
- Kokkos enabled (`-k on`).

## Single-rank LAMMPS MD

### MH-1 or spatial-tiled MH-0 (no legacy R1/M0/R0 arguments)

Staged MH-1 (`MACE_Nonlinear`), staged `MACE_Polar`, and spatial-tiled MH-0
(`tile_mode tile-v4`) resolve and cache their per-stage modules directly during
`pair_coeff` without legacy whole-model R1/M0/R0 arguments. Save the following
as `in.md` alongside a periodic `system.data` (atom types ordered `Sr`, `Ti`,
`O`):

```text
units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on

read_data system.data

neighbor 0.5 bin
neigh_modify delay 0 every 1 check yes

# Staged FP32 MH-0 with spatial-tile streaming (works on CPU, CUDA, and HIP)
pair_style symmetrix/mace/float32/kk no_domain_decomposition &
           streamed_edges direct execution_stage_pipeline staged &
           tile_mode tile-v4 tile_atoms 1024
pair_coeff * * /absolute/path/model.json Sr Ti O

velocity all create 300.0 20261225 mom yes rot no dist gaussian
timestep 0.001

# Choose one integrator: NVE, NVT, or NPT
fix integrate all nvt temp 300.0 300.0 0.1
# fix integrate all nve
# fix integrate all npt temp 300.0 300.0 0.1 iso 0.0 0.0 1.0

thermo 100
thermo_style custom step temp pe ke etotal press vol
dump traj all custom 100 traj.lammpstrj id type x y z fx fy fz
timer full

run 5000
```

For untiled staged MH-1 (`MACE_Nonlinear`), drop `streamed_edges direct` and
`tile_mode tile-v4 tile_atoms 1024`:

```text
pair_style symmetrix/mace/float32/kk no_domain_decomposition &
           execution_stage_pipeline staged
pair_coeff * * /absolute/path/mh1-model.json Sr Ti O
```

Launch on CPU (OpenMP) or one GPU (CUDA/HIP):

```bash
export SYMMETRIX_JIT_CACHE="/dev/shm/$USER/symmetrix-jit"

# Host CPU (8 OpenMP threads)
lmp -k on t 8 -sf kk -pk kokkos neigh half newton on -in in.md

# Single GPU (CUDA or HIP)
lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in in.md
```

### Untiled staged or whole-module MH-0

Untiled staged two-layer MH-0 (and whole-module direct MH-0) additionally
passes the prepared R1/M0/R0 operator arguments fragment:

```bash
# Host build
jit_arguments=$(symmetrix_prepare_jit_host_artifact \
    --model /absolute/path/model.json --precision float32 --lammps-arguments)

# CUDA or HIP build (run on the deployment GPU with matching SYMMETRIX_BACKEND)
jit_arguments=$(symmetrix_prepare_jit_device_artifact \
    --model /absolute/path/model.json --precision float32 --lammps-arguments)
```

Then include `${jit_arguments}` on the `pair_style` line:

```text
pair_style symmetrix/mace/float32/kk no_domain_decomposition &
           streamed_edges direct execution_stage_pipeline staged &
           ${jit_arguments}
pair_coeff * * /absolute/path/model.json Sr Ti O
```

Run with `-var jit_arguments "$jit_arguments"`. Omit
`execution_stage_pipeline staged` to run the whole-module direct route.

## Multi-rank MPI LAMMPS

Use `mpi_message_passing` with `newton on` to distribute a simulation across
multiple CPU ranks or multiple GPUs.

### Cluster cache and stage-package hygiene

Before launching a multi-rank job:

1. **Use a node-local JIT cache** (`export SYMMETRIX_JIT_CACHE=/dev/shm/$USER/symmetrix-jit`
   or node-local scratch). Linux cache publishing relies on atomic no-replace
   rename, which some parallel filesystems (older Lustre/Parastor) do not
   support; see {doc}`execution`.
2. **Avoid redundant multi-rank cold compilation** in production jobs by
   prebuilding a read-only source-free stage package once and loading it with
   `stage_package_root` and `stage_compile_on_miss package-only` (or warm the
   cache with a 1-rank `run 0` on each node):

   ```bash
   python tools/symmetrix_build.py stage-package \
       --model /absolute/path/model.json --pipeline mh0 --target sm_120 \
       --precision float32 --output-root /shared/stage-packages/model-sm120 \
       --stage-jobs 4
   ```

   ```text
   pair_style symmetrix/mace/float32/kk mpi_message_passing &
              streamed_edges direct execution_stage_pipeline staged &
              stage_package_root /shared/stage-packages/model-sm120 &
              stage_compile_on_miss package-only &
              tile_mode tile-v4 tile_atoms 1024
   ```

### Multi-rank spatial-tile streaming (`tile_mode tile-v4`)

`tile_mode tile-v4` is the simplest way to scale large periodic MD across
multiple ranks for MH-0 (1L/2L), `MACEField`, MH-1 (`MACE_Nonlinear`), and
`MACE_Polar` (S/M/L):

```text
units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on

read_data large_system.data

neighbor 0.5 bin
neigh_modify delay 0 every 1 check yes

pair_style symmetrix/mace/float32/kk mpi_message_passing &
           streamed_edges direct execution_stage_pipeline staged &
           tile_mode tile-v4 tile_atoms 1024
pair_coeff * * /absolute/path/model.json Sr Ti O

velocity all create 300.0 20261225 mom yes rot no dist gaussian
timestep 0.001
fix integrate all nvt temp 300.0 300.0 0.1
thermo 100
timer full
run 10000
```

How `tile-v4` works under MPI:

- `init_style()` automatically raises `comm->cutghostuser` to at least
  $T \cdot r_{\text{cut}} + \text{skin}$ (where $T \in \{1, 2, 3\}$ is the
  model interaction depth), so every spatial tile's halo is satisfied by
  LAMMPS's coordinate ghosts with **zero inter-layer `H1`/`H2` MPI exchanges**.
- Neural activation workspace stays bounded at $O(B)$ (`tile_atoms` or
  `memory_budget_bytes`) per rank.
- On CUDA and HIP builds, `tile-v4` defaults to Kokkos device-resident spatial
  neighbor search (`SYMMETRIX_TILE_V4_SPATIAL_SEARCH=auto|device|host`) with
  zero edge H2D/D2H transfers.
- On host CPU builds (or with `SYMMETRIX_TILE_V4_SPATIAL_SEARCH=host`), the
  host tile worker pool is capped to each rank's CPU affinity mask (up to 8
  threads). Give each MPI rank multiple CPU cores when launching on CPU:

  ```bash
  mpirun -np 4 --map-by slot:PE=8 --bind-to core \
      /path/to/lammps-cpu/bin/lmp -k on t 8 -sf kk \
      -pk kokkos neigh half newton on -in in.mpi-tilev4
  ```

- `tile-v4` also admits `MACEField` (`electric_field Ex Ey Ez`) and native
  two-body `dispersion d3` under multi-rank `mpi_message_passing`. It refuses
  `newton pair off`, `execution_deterministic yes`, `use_tiled_execution yes`,
  and per-atom virials (`compute stress/atom`).

### Multi-rank MH-0 and MH-1 with hidden-state exchange

When cells are small enough to fit without spatial tiling, untiled
`mpi_message_passing` uses a single-cutoff halo and exchanges hidden features
(`H1` and `H1`-adjoint for two-layer MH-0; projected source features and
adjoints for multi-layer MH-1) across rank boundaries:

- **MH-0 (two-layer staged)**:

  ```text
  pair_style symmetrix/mace/float32/kk mpi_message_passing &
             streamed_edges direct execution_stage_pipeline staged &
             ${jit_arguments}
  pair_coeff * * /absolute/path/model.json Sr Ti O
  ```

  For whole-module direct MH-0 MPI, omit `execution_stage_pipeline staged`;
  add `use_tiled_execution yes` alongside `profile capacity` to allow the
  bounded whole-module fixed-workspace MPI plan on CUDA/HIP (the plan used for
  the 64-GPU weak-scaling benchmark in {doc}`overview`).

- **MH-1 (`MACE_Nonlinear`, staged)**:

  ```text
  pair_style symmetrix/mace/float32/kk mpi_message_passing &
             execution_stage_pipeline staged
  pair_coeff * * /absolute/path/mh1-model.json H O
  ```

(lammps-multi-gpu)=
### Multiple GPUs on one host with LAMMPS

For CUDA or HIP, use an MPI-enabled LAMMPS build for the target backend
and launch one MPI rank per GPU. Replace the example CUDA executable with
your HIP build when using DCUs. Set `-k on g` to the number of GPUs
visible to each rank. If you run ASE directly on HIP, follow
{ref}`ase-multi-gpu` for the single-task launch.

```bash
# Single node with 2 GPUs
mpirun -np 2 /path/to/lammps-cuda-sm120/bin/lmp \
    -k on g 2 -sf kk -pk kokkos neigh half newton on \
    -in in.mpi 2>&1 | tee lammps-mpi.log

# Under a scheduler (Slurm/PBS) that isolates one GPU per rank
srun --ntasks-per-node=4 --gpus-per-task=1 \
    /path/to/lammps-cuda-sm120/bin/lmp \
    -k on g 1 -sf kk -pk kokkos neigh half newton on \
    -in in.mpi
```

Note that on a single GPU, two ranks with `-k on g 1` on a `2x1x1` processor
grid are qualified on CUDA `sm_120`, while four ranks sharing one GPU remain
unqualified; see {doc}`/reference/execution_support_matrix`.

### Multi-rank MACE-POLAR-1 with distributed PME

Multi-rank `MACE_Polar` (S, M, or L) requires `mpi_message_passing`,
`newton on`, a fully periodic box, at least one owned atom per rank throughout
the run, and explicit `polar_electrostatics pme` on an OpenMP or CUDA LAMMPS
build compiled with `--particle-mesh on`:

```text
units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on

read_data water_box.data

neighbor 0.5 bin
neigh_modify delay 0 every 1 check yes

pair_style symmetrix/mace/polar/float32/kk mpi_message_passing &
           execution_stage_pipeline staged &
           polar_electrostatics pme &
           polar_pme_mesh 64 64 64 polar_pme_order 6 &
           total_charge 0.0 total_spin 0.0 fermi_level 0.0 &
           electric_field 0.0 0.0 0.0
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O

velocity all create 300.0 20261225 mom yes rot no dist gaussian
timestep 0.0005
fix integrate all nvt temp 300.0 300.0 0.05
thermo 100
timer full
run 2000
```

Add `tile_mode tile-v4 tile_atoms 1024` to the `pair_style` line to combine
distributed PME with $O(B)$ spatial-tile backbone streaming (skipping
`H1`/`H2` MPI exchanges while keeping the distributed PME collective).

Important Polar MPI constraints:

- Do **not** overlay LAMMPS `kspace_style`; Polar PME runs natively inside the
  pair style's recursive updates and reverse pass.
- Leave whole-module `jit_host_artifact` / `jit_device_artifact` unset when
  using `execution_stage_pipeline staged` or distributed PME.
- The PME mesh must provide at least one $x$-slab and one frequency pencil per
  rank, and each mesh dimension must be at least `polar_pme_order` (2–6).
- Distributed Polar PME is qualified on OpenMP and CUDA builds; multi-rank HIP
  Polar PME remains unqualified.

## MPI transport selection and GPU-aware MPI

Set `SYMMETRIX_MPI_TRANSPORT` identically on every rank. It controls the
direct MH-0 feature exchange, MH-1 hidden-state exchange and distributed
Polar PME. For untiled staged MH-0, HIP enables direct feature exchange by
default. CUDA and CPU keep LAMMPS communication by default.

| Value | Behavior |
|---|---|
| `auto` (default) | Prefers NCCL on CUDA or RCCL on HIP with distinct devices, then GPU-aware MPI, then host-staged MPI. |
| `nccl` | Loads `libnccl.so.2` at runtime and communicates on the Kokkos CUDA stream. Requires one distinct CUDA GPU per rank (cannot be used when ranks share a GPU). |
| `rccl` | Requests RCCL on HIP. Use one distinct device per rank. The log reports the shared transport name `nccl`. |
| `gpu-aware-mpi` | Passes device buffers directly to MPI (requires a GPU-aware MPI provider). |
| `host-staged-mpi` | Stages payloads through host buffers (always available; native path on CPU). |

Inspect rank-zero output for `Foundation H1 halo transport`, `MH-1 halo transport`
or `MACE Polar PME transport` to confirm the active path. For Kokkos LAMMPS halo/force communication on GPUs,
build with `--require-gpu-aware-mpi` (see {doc}`lammps`) and verify the log
contains no `Turning off GPU-aware MPI since it is not detected` warning.

### Same-host HIP feature exchange

For the untiled two-layer FP32 MH-0 input above, use the following settings
to request RCCL and try overlapping both forward and reverse feature exchange
with computation on interior atoms.

```bash
export SYMMETRIX_MPI_TRANSPORT=rccl
export SYMMETRIX_HIP_H1_OVERLAP=both
```

Look for `Foundation R1 interior I boundary B split 1` with nonzero counts.
Compare loop times with `SYMMETRIX_HIP_H1_OVERLAP=0` (the default). Leave
`compute symmetrix/timing` disabled for this comparison because it serializes
the exchanges.

This feature exchange works with the Symmetrix pair style in an unmodified
Kokkos HIP LAMMPS build. LAMMPS still handles coordinate and force exchange
separately. Using RCCL for those atom transfers requires the optional LAMMPS
patch described in `pair_symmetrix/README.md`.

## Profiling MPI communication and balance

LAMMPS includes Symmetrix's hidden-state exchange inside its `Pair` timer
category. For `pair_style symmetrix/mace[/float32]/kk` (MH-0 and MH-1), add
`compute symmetrix/timing` alongside `timer full` to separate hidden-state
communication from compute on the critical rank:

```text
compute sxt all symmetrix/timing
timer full
thermo 1000
thermo_style custom step atoms c_sxt c_sxt[1] c_sxt[2] c_sxt[3] c_sxt[10]
thermo_modify colname auto
run 1000
```

The reported columns are:

- **`SxPair`** (`c_sxt[1]`): total Symmetrix pair time in `us/atom/pair-evaluation` on the slowest rank.
- **`SxNonComm`** (`c_sxt[2]`): compute portion (excluding hidden-state exchange).
- **`SxH1Comm`** (`c_sxt[3]`): hidden-state MPI exchange time (packing, staging, send/wait, unpacking, fences).
- **`SxH1CommPct`** (`c_sxt`): critical-rank communication share (`100 * SxH1Comm / SxPair`).
- **`SxH1Imbal`** (`c_sxt[10]`): max/mean hidden-state exchange time across ranks (values well above `1.0` indicate load imbalance or uneven wait).

Because `compute symmetrix/timing` inserts bounding fences around the pair
evaluation and performs an MPI reduction on query, print it at block intervals
(for example every 1,000 steps) and omit it during pure production timing runs.

For distributed `MACE_Polar` (`pair_style symmetrix/mace/polar[/float32]/kk`),
set `SYMMETRIX_POLAR_PROFILE=1` on diagnostic runs to print per-rank phase
timings in microseconds to `stderr` (including `backbone`, `polar`, `hidden`,
`routing`, `spread`, `fft`, `transpose`, `halo`, and `gather`), and unset it
for production throughput runs.
