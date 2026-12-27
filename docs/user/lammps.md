# LAMMPS Integration

```{tip}
Looking for ready-to-run LAMMPS MD input decks and multi-rank MPI launch
recipes (NVE/NVT/NPT, `tile-v4`, MH-1, distributed Polar PME, and
`SYMMETRIX_MPI_TRANSPORT`)? See {doc}`lammps_md`. This page covers building
LAMMPS from source and the detailed pair-style options.
```

Use LAMMPS 10 Dec 2025 or newer, CMake 3.27 or newer, a C++20 compiler, and a
recursive Symmetrix-XL checkout. CPU builds additionally require a Fortran
compiler and a supported optimized BLAS installation (OpenBLAS or MKL). The
build helper installs the pair style, enables Kokkos, builds LAMMPS, and
verifies its pair styles:

```bash
python tools/symmetrix_build.py lammps \
    --source /path/to/lammps --prefix /path/to/lammps-install \
    --backend cpu --cpu-target x86-64-v3 --mpi on
```

Use `--cpu-target native` for a machine-local CPU build. `--mpi on` fails if an
MPI C++ wrapper is unavailable; pass `--mpi-cxx /path/to/mpicxx` when the module
environment does not expose it under the usual name. Use `--mpi auto` only when
silently producing a non-MPI build is acceptable.

CUDA and HIP LAMMPS executables are separate builds. Select the architecture
that will run the executable:

```bash
python tools/symmetrix_build.py lammps \
    --source /path/to/lammps --prefix /path/to/lammps-cuda-sm120 \
    --backend cuda --arch sm120 --cuda-root /usr/local/cuda-13.3 \
    --lammps-package KSPACE --lammps-package EXTRA-PAIR \
    --lammps-cmake-define FFT=FFTW3 \
    --require-gpu-aware-mpi

python tools/symmetrix_build.py lammps \
    --source /path/to/lammps --prefix /path/to/lammps-hip-gfx1151 \
    --backend hip --arch gfx1151 --rocm-root /opt/rocm \
    --require-gpu-aware-mpi
```

The helper does not download LAMMPS. `--source` must point to an existing local
LAMMPS source checkout; a binary-only LAMMPS installation cannot be extended
with this pair style. The installer adds Symmetrix source links and a marked
CMake block to that checkout, then builds into a separate fingerprinted
directory and installs under `--prefix`. Repeat `--lammps-package` for each
additional package. In the example, `KSPACE` supplies long-range electrostatics
such as Ewald and PPPM, while `EXTRA-PAIR` supplies `pair_style dispersion/d3`.
Requested packages are checked against the source tree before configuration and
against `lmp -help` after installation.

Use repeatable `--lammps-cmake-define NAME=VALUE` arguments for package-specific
choices such as `FFT=FFTW3`, `FFT=KISS`, or external-library discovery options.
These values and package selections are part of the build fingerprint, so a
different LAMMPS composition gets a fresh build directory. Backend, MPI,
Kokkos, architecture, `SYMMETRIX_*`, and `PKG_*` definitions remain managed by
the frontend; select packages with `--lammps-package` instead of passing
`PKG_NAME=ON` directly.

## Staged MH0 and MH1 execution

`pair_style symmetrix/mace/kk` evaluates MACE-MH-1 through the whole-module
plugin by default and MACE through the native monolith direct route. Staged
execution is an explicit opt-in for both families. For a single-rank host
smoke test, save the following as `in.staged` alongside an admitted two-layer
FP32 MACE-MH-1 export `model.json` containing the `native_tree_stage` block.
Use a periodic `system.data` with two atom types ordered H then O.

```text
units metal
atom_style atomic
atom_modify map yes
read_data system.data
pair_style symmetrix/mace/float32/kk no_domain_decomposition execution_stage_pipeline staged
pair_coeff * * model.json H O
run 0
```

Run this with a host Kokkos LAMMPS build that includes the Symmetrix pair style:

```bash
export SYMMETRIX_JIT_CACHE="$HOME/.cache/symmetrix/execution-jit"
lmp -k on t 2 -in in.staged
```

For a two-layer MH0 export, append `${jit_arguments}` to the example's
`pair_style` line. Prepare and pass the R1, M0, and R0 operator arguments
before running the input.

```bash
jit_arguments=$(symmetrix_prepare_jit_host_artifact --model model.json \
  --precision float32 --lammps-arguments)
lmp -k on t 2 -var jit_arguments "$jit_arguments" -in in.staged
```

The current `symmetrix/mace[/float32]/kk` staged keywords are:

| Keyword | Values | Purpose |
|---|---|---|
| `execution_stage_pipeline` | `whole-module` (default) \| `staged` | Select whole-module or staged execution. |
| `execution_deterministic` | `no` (default) \| `yes` | Enable bitwise-repeatable reverse stages and ordered reductions on single-rank staged standard MACE. |
| `use_tiled_execution` | `no` (default) \| `yes` | Enable bounded tiled workspace (`foundation-pipeline-v3-tiled` under CUDA FP32 staged, or whole-module tiled under `mpi_message_passing`). |
| `stage_prepare_request` | `<path>` | JSON policy file (`target`, `precision`, `profile`, `edge_tile`, `stage_jobs`, `variants`). |
| `stage_package_root` | `<dir>` (repeatable) | Source-free hash-addressed stage package roots (also via `SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS`). |
| `stage_compile_on_miss` | `yes` \| `no` \| `package-only` | Control runtime compilation on cache miss (also via `SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS`). |
| `mh1_walk` | `auto` \| `native` \| `whole-module` | Select the staged MH-1 walk driver. |

`stage_package_root` names source-free, hash-addressed stage entries; the user
stage cache follows those roots, and compile-on-miss follows the cache.
Compilation writes only to the user cache and never into a package root. The
rank-zero `Prepared staged ... set` log reports the resolved target, compile
policy, and counts from compilation, user cache, package roots, and requested
roots. The stage-package command below is an option for predeployment
preparation.

The staged pair style derives its target from the Kokkos build and loaded
device: `host`, CUDA `sm_<arch>`, or HIP `gfx<arch>`. CUDA `sm_120` and
HIP `gfx1151` are reference targets. Check the
{doc}`/reference/execution_support_matrix` for qualified workloads and MPI
modes. Use two-layer MH0 for device setup. Device preparation for R1-less
single-layer MH0 in LAMMPS remains open.
On host CPU, a staged single-layer model is
served under `mpi_message_passing` on one rank and on two and four ranks --
the `processors` grids 2x1x1, 1x2x1 and 2x2x1, over periodic orthogonal and
triclinic cells: a rank evaluates its owned atoms as receivers with its local
ghosts as feature sources and publishes the ghost force rows for LAMMPS's own
reverse communication. A staged two-layer model is served on one rank through
the serial path and on two and four ranks through the staged distributed
entries, which exchange the angular H1 and H1-adjoint slabs in LAMMPS's
forward and reverse communication. The multi-rank runs over these grids
match one staged rank and the whole-module route on the same rank grid in
energy, forces, and virials over repeated steps with re-neighboring, on
triclinic as on orthogonal cells. Under ownership migration, atoms directed
across a rank boundary over forced rebuilds keep per-step and per-atom
parity against the one-rank staged run. On a CUDA `sm_120` build, two ranks
on one GPU over the `processors` grid 2x1x1 with `-k on g 1` match the host
two-rank run in energy, forces, and virials at the two-rank tolerance.
Four ranks on one GPU are not qualified: the triclinic 2x2x1 grid diverges
between the staged and whole-module routes by 2.045e-4 relative in one
final force component against the 2e-4 tolerance, and the four-rank staged
net force differs from the one-rank staged net by 0.1 in z while per-atom
forces stay within tolerance. A staged MACEField model is refused by
name at `pair_coeff` under `mpi_message_passing` at every rank count, and the
native distributed entries refuse alchemical weights and a non-identity
receiver map by name. Neither pair style accepts an `alchemical` keyword,
even on one rank. Use the ASE `Symmetrix` calculator for virtual topology
and message mixing. See
`pair_symmetrix/README.md` for the artifact preparation recipes and
{doc}`/user/execution` for the source-keyed cache behavior.

`execution_deterministic yes` (default `no`) is the deterministic selection
beside `execution_stage_pipeline staged`: the native stage-set request's
`deterministic` flag overlays the `deterministic` variant of every reverse
radial stage the model's stage order declares (`r0_reverse`, and `r1_reverse`
for a two-layer model) on top of the admitted stage recipe; the recipe's other
variants stay, and a single-layer model names no `r1_reverse`. The selection
takes the ordered finalize and the ordered stress fold, so energy, forces, and
virials are bitwise equal across repeated evaluations of the same atoms on the
same graph and target. That promise is qualified in LAMMPS on host CPU; the
device arm runs the same resolver and the same stage kernels as the calculator
route, whose CUDA `sm_120` qualification is the calculator's evidence, and no
LAMMPS device run is part of it. It is served on one rank and refused by
name, those messages naming `execution_deterministic`: `yes` without
`execution_stage_pipeline staged`, a value other than `yes` or `no`, two MPI
ranks (refused at the keyword), an MH1 model (`MACE_Nonlinear` or
`MACE_Polar`; the refusal message names `MACE_Nonlinear`), `MACEField`,
`MACELES`, and the tiled plan (`use_tiled_execution yes` or a fixed-workspace
`_debug_execution_plan`); an R0 hidden width other than 32 or 64 is refused
by the stage renderer naming the width, and FP64 on a device target the
FP64 staged route does not serve — every HIP target — by the route's own
named precision refusal, neither message naming the keyword. No
`SYMMETRIX_*` environment variable selects it. Without the switch nothing
changes: the default variants, recorded numbers, pins, and messages are as
before.

### Staged tiled execution on CUDA

Beside `execution_stage_pipeline staged`, `use_tiled_execution yes` requests
the staged tiled plan `foundation-pipeline-v3-tiled`. The plan prepares the
reduced graph its walk reads, evaluates the staged walk tile by tile, and
returns the same energy, forces, and virial as the untiled staged route. It is
served on a CUDA build (`sm_120` is the qualified reference) in FP32 only: use the
`symmetrix/mace/float32/kk` style with `profile capacity` (its default) and
`streamed_edges direct`. Prepare the R1/M0/R0 fragment once, then append the
option to the staged line:

```text
pair_style symmetrix/mace/float32/kk no_domain_decomposition &
           streamed_edges direct execution_stage_pipeline staged &
           stage_compile_on_miss no ${jit_arguments} &
           use_tiled_execution yes
pair_coeff * * model.json Sr Ti O
```

One rank runs the one-call walk under `no_domain_decomposition`. Two ranks on
one GPU run the three-phase walk under `mpi_message_passing`, with both ranks
on the same device:

```bash
mpirun -n 2 /path/to/lammps-cuda-sm120/bin/lmp \
    -k on g 1 -sf kk -pk kokkos neigh half newton on \
    -in in.tiled 2>&1 | tee tiled-2rank.log
```

Four ranks on one GPU are not qualified. The tile size is the plan's
`single_layer_workspace_receiver_limit`; no pair-style keyword sets it. After
the first tiled evaluation, rank 0 prints the plan and its published
workspace once per run command:

```text
Symmetrix staged tiled plan: plan=foundation-pipeline-v3-tiled \
workspace_nodes=... workspace_edges=... tile_row_capacity=... \
tile_edge_capacity=... workspace_estimate_bytes=... \
measured_workspace_bytes=...
```

Without the option the staged route names its plan on the rank-0 graph
capacity line instead: `...; plan=foundation-pipeline-v2-active-csr; fixed
workspace=disabled; ...`. The tiled request is refused by name on a host or
HIP build (`use_tiled_execution yes under execution_stage_pipeline staged
requires a CUDA build`); with `execution_deterministic yes`; for a field-coupled or
`MACELES` model; and for a model the walk does not serve. Under
`mpi_message_passing` every owned atom must stay in the neighbor list, as for
the untiled staged route.

The untiled staged plan is planned by its own byte estimate, and the tiled
plan by its smaller workspace bound plus the graph's arrays. A cell whose
untiled plan requires more device bytes than are available is therefore
refused when the option is absent and completes when it is present: the
untiled arm stops at setup with `Foundation pipeline memory plan requires ...
device bytes ... but only ... bytes are available after the reserve`, while
the tiled arm runs and prints its plan line. Tiled staged execution is a
capacity mode: at small sizes where the untiled plan already fits, it adds
overhead relative to the untiled staged walk, while allowing large cells
(hundreds of thousands of atoms per GPU) to complete within device memory.

Staged MACEField admission requires a compatible two-layer FP32 export. Under
untiled staged execution, MACEField is served on one rank with
`no_domain_decomposition`, and `use_tiled_execution yes` / `mpi_message_passing`
refuse field models. Under `tile_mode tile-v4`, staged MACEField is served on
both single-rank and multi-rank `mpi_message_passing` runs (`newton pair on`,
$T$-hop coordinate ghosts, zero `H1` MPI exchange). Stage resolution also checks
the model shape, including the requirement for R1 channels to be a multiple of
32. See the {doc}`/reference/execution_support_matrix` for qualification scope.

### Spatial-tile streaming (`tile_mode tile-v4`)

Both `pair_style symmetrix/mace[/float32]/kk` (MH0 1L/2L, `MACEField`, and MH1)
and `pair_style symmetrix/mace/polar[/float32]/kk` (`MACE_Polar` S/M/L) accept
`tile_mode tile-v4` alongside `execution_stage_pipeline staged`, with optional
`tile_atoms <B>` and `memory_budget_bytes <M>` bounds:

```text
pair_style symmetrix/mace/float32/kk mpi_message_passing &
           streamed_edges direct execution_stage_pipeline staged &
           tile_mode tile-v4 tile_atoms 1024
pair_coeff * * model.json H O
```

```text
pair_style symmetrix/mace/polar/float32/kk mpi_message_passing &
           polar_electrostatics pme execution_stage_pipeline staged &
           tile_mode tile-v4 tile_atoms 1024
pair_coeff * * MACE-POLAR-1-M.json H O
```

* **Single rank (`comm->nprocs == 1`)**: streams spatial tiles directly over
  `[0, nlocal)` using the LAMMPS periodic box without duplicating $T$-hop
  ghosts, keeping neural activation workspace bounded at $O(B)$.
* **Multi-rank MPI (`mpi_message_passing`, `newton pair on`)**: `init_style()`
  raises `comm->cutghostuser` to at least $T \cdot r_{\text{cut}} + \text{skin}$
  and validates `comm->get_comm_cutoff() >= T * r_cut` at evaluation time.
  Tiles stream over owned atoms `[0, nlocal)` with ghosts `[nlocal, nlocal + nghost)`
  supplying halo search candidates, requiring zero inter-layer `H1`/`H2` MPI
  exchanges; forces accumulate into owned and ghost rows for LAMMPS's standard
  reverse communication. Multi-rank `MACE_Polar` `tile-v4` requires
  `polar_electrostatics pme` and runs the distributed PME collective at the
  barrier between the forward and reverse spatial-tile passes. On CUDA and HIP
  builds, `tile-v4` defaults to Kokkos device-resident per-shell neighbor
  search (`SYMMETRIX_TILE_V4_SPATIAL_SEARCH=auto|device|host`) with zero edge
  H2D/D2H transfers; when running on CPU or with `SYMMETRIX_TILE_V4_SPATIAL_SEARCH=host`,
  the host spatial-tile worker pool is capped to the rank's CPU affinity mask
  (up to 8 threads), so multi-rank OpenMPI host jobs benefit from multiple CPU
  cores per rank (for example `mpirun --bind-to none` or `--map-by slot:PE=8 --bind-to core`).
* **Fail-closed contracts**: `tile_mode tile-v4` requires
  `execution_stage_pipeline staged` and refuses `use_tiled_execution yes`,
  `polar_tile_rows`, `execution_deterministic yes`, `newton pair off` on multi-rank
  MPI, and per-atom virials (`compute stress/atom`). `tile_atoms` and
  `memory_budget_bytes` require `tile_mode tile-v4`. MH0 `tile-v4` does not
  require legacy whole-model R1/M0/R0 artifacts.

### Prebuilt stage packages

An optional source-free stage package can be prepared after a native build:

```bash
python tools/symmetrix_build.py stage-package \
    --model model.json --pipeline mh1 --target host \
    --output-root /path/to/stage-package --stage-jobs 4
```

### Native two-body D3 dispersion in LAMMPS

`pair_style symmetrix/mace/kk` (and `symmetrix/mace/float32/kk`) also supports
native two-body DFT-D3 dispersion directly on eligible standard MACE models:

```text
pair_style symmetrix/mace/float32/kk streamed_edges direct &
           dispersion d3 pbe bj 12.0 8.0 ...
```

Syntax: `dispersion d3 <functional> <damping> <pair_cutoff> <coordination_cutoff>`
with `coordination_cutoff <= pair_cutoff` (lengths in Å). This option refuses
`MACEField`, `MACE_Nonlinear`, and `pair_style hybrid`/`hybrid/overlay`. Symmetrix-XL's D2
and FourierD3 corrections remain ASE calculator features.

## MACE Polar

`pair_style symmetrix/mace/polar/kk` calls the same family-owned native
whole-model evaluator as the ASE adapter. It does not call Python and does not
invoke the public ordinary MACE evaluator. The FP32 spelling is
`symmetrix/mace/polar/float32/kk`; LAMMPS may append `/kk` when launched with
`-sf kk`.

By default, exactly one MPI rank owns the complete system. For distributed
PME, use `mpi_message_passing` on two or more ranks, `newton on`, a fully
periodic box, and explicit `polar_electrostatics pme`. Every rank must retain
at least one owned atom. Each FFT rank stores an x slab with spline overlap
and a slice of the frequency pencils. Particle routing follows ownership
changes even when LAMMPS splits the box along other axes.

Polar PME and MH-1 hidden-state exchange share `SYMMETRIX_MPI_TRANSPORT`.
The default `auto` prefers NCCL on distinct CUDA devices, then GPU-aware MPI,
then host-staged MPI. Rank zero reports the choice. Set `nccl`,
`gpu-aware-mpi`, or `host-staged-mpi` on every rank to require a specific
transport. NCCL loads `libnccl.so.2` at runtime. Ranks sharing a GPU cannot
use NCCL. LAMMPS still manages position and force communication.

The pair style returns energy, forces, and global virial.
Use `polar_dipole yes` to log the global dipole. Hybrid use and per-atom
energy or virial are unsupported. The atom-type map must cover every LAMMPS
type, the model must be `MACE_Polar`, and the global atom count must fit the
native flattened-index capacity.

For example, a qualified FP32 CPU invocation is:

```text
pair_style symmetrix/mace/polar/float32/kk &
           total_charge 0.0 total_spin 0.0 fermi_level 0.0 &
           electric_field 0.0 0.0 0.0 &
           polar_electrostatics auto
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

Set graph inputs with `total_charge`, `total_spin`, `fermi_level`, and
`electric_field EX EY EZ`. Use `head` to select a prediction head and
`polar_electrostatics` to select the solver. The sections below describe
staged execution, node tiling and PME mesh options.

For single-rank whole-module execution, select at most one prepared artifact with either `jit_host_artifact` or `jit_device_artifact`.
With no artifact, the consumer uses the portable `pair_spline_v1` backbone. A
matching artifact selects the generated/direct backbone. Supplying both
artifact settings, or repeating one, is an error. The artifact must match the
JSON, precision, backend, and JIT ABI.

### Staged MACE Polar backbone

Polar S, M, and L exports with a `native_tree_stage` block per interaction
support staged execution in LAMMPS on host CPU,
CUDA, and HIP builds (`sm_<arch>` / `gfx<arch>` derived from the loaded device)
in both FP64 (`symmetrix/mace/polar/kk`) and FP32
(`symmetrix/mace/polar/float32/kk`):

```text
pair_style symmetrix/mace/polar/float32/kk &
           execution_stage_pipeline staged &
           stage_compile_on_miss yes &
           polar_electrostatics auto
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

Staged Polar accepts `execution_stage_pipeline staged|whole-module`,
`stage_prepare_request <path>`, `stage_package_root <dir>` (repeatable, or
`SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS`), and
`stage_compile_on_miss yes|no|package-only` (or
`SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS`). Staged execution
cannot be combined with `jit_host_artifact`, `jit_device_artifact`, or
`jit_product_artifact`. On one rank, `use_tiled_execution yes` tiles the node
programs. Set `polar_tile_rows` to a positive row count or leave it at zero
for automatic selection.

### Whole-module generated Polar backbone and electrostatics

The generated backbone runs each interaction layer's product contraction from a
separate M0 or M1 module. Give `jit_product_artifact LAYER PATH BLOCKS` once
per layer: the layer from 0, the module, and the persistent blocks per compute
unit it is launched with. `jit_device_artifact` selects the CUDA or HIP
backend of the build and is refused by a CPU build. `pair_coeff` stops when an
artifact comes without one module per layer; nothing falls back to the portable
backbone. Every artifact is read with the `manifest.json` of its own JIT cache
entry. Prepare the matching backbone and product modules explicitly for
generated LAMMPS execution. The ASE calculator's
`streamed_edges="direct"` route needs no generated Polar artifacts.
The `pair_symmetrix/README.md` file shows the `pair_style` settings.
The LAMMPS log reports
`MACE Polar JIT executed N/N product layers` after a generated evaluation.

Backbone artifact selection is independent of the electrostatic solver. The
JSON remains solver-neutral. On one rank, `polar_electrostatics auto` chooses
real space for isolated systems, direct reciprocal space for partial PBC,
and PME for fully periodic systems at the 40 million atom-mode threshold
when the provider and backend support it. Build with `--particle-mesh on`
for FFTW on OpenMP, cuFFT on CUDA, or hipFFT on HIP. Explicit PME accepts
`polar_pme_mesh NX NY NZ` (default 64 on each axis) and
`polar_pme_order N` (2–6, default 6). Each extent must cover the order.
Use `execution_stage_pipeline staged` for the MH-1 backbone of S, M or L.

This native Polar electrostatics is independent of LAMMPS `kspace_style`.
Enabling the `KSPACE` package or selecting LAMMPS PPPM does not provide the
family-owned Polar PME solver and must not be overlaid as if it were that model
component.

## Combining with other pair styles and GPU-aware MPI

Package installation does not select the corrections at runtime. For example,
the following illustrates a learned potential overlaid with explicit Coulomb
and D3 terms:

```text
atom_style charge
pair_style hybrid/overlay &
    symmetrix/mace/kk streamed_edges direct &
    coul/long 10.0 &
    dispersion/d3 original pbe 30.0 20.0
pair_coeff * * symmetrix/mace/kk /absolute/path/model.json C H O
pair_coeff * * coul/long
pair_coeff * * dispersion/d3 C H O
kspace_style pppm 1.0e-5
```

Set atom charges and replace the elements, D3 damping method, functional, and
cutoffs with values appropriate to the model. Only overlay a correction that
is absent from the model's training target, otherwise its energy and forces are
double counted. See the LAMMPS
[`hybrid/overlay`](https://docs.lammps.org/pair_hybrid.html),
[`dispersion/d3`](https://docs.lammps.org/pair_dispersion_d3.html), and
[`kspace_style`](https://docs.lammps.org/kspace_style.html) documentation for
the full runtime syntax.

A `pair_coeff` line that gives the pairs of some atom types to another
sub-style, such as `pair_coeff 1 * zero` under `hybrid` or `pair_coeff 1 * none`
under `hybrid/overlay`, removes those atoms from the Symmetrix neighbor list.
`no_domain_decomposition` evaluates the model on the remaining atoms, on one
rank. `mpi_message_passing` requires every owned atom in the list and stops with
an error; on more than one rank a type-filtered list therefore needs
`no_domain_decomposition` on one rank, or `mpi_message_passing` with every type
pair kept.

The Symmetrix pair styles require `units metal`.

`pair_coeff` loads the model with the options of the preceding `pair_style`
line. A later `pair_style` line for the same style that changes an option
needs a new `pair_coeff`; otherwise the pair style stops at the next run.

`--require-gpu-aware-mpi` implies `--mpi on`. Before CMake runs, the helper
compiles a small program with the selected `mpicxx` and requires the same
provider extension that LAMMPS queries: `MPIX_Query_cuda_support()` for CUDA or
`MPIX_Query_rocm_support()` for HIP. An MPI installation without that extension,
or one whose query returns false, fails immediately. Select a site or vendor
wrapper explicitly with `--mpi-cxx /path/to/mpicxx`. The positive query, wrapper
identity, and wrapper path are recorded under
`provenance.mpi.gpu_aware` in `qualification.json` and
`lammps-invocation.json`.

Use ordinary `--mpi on` without `--require-gpu-aware-mpi` when host-staged
communication is intentional. The helper cannot prove arbitrary vendor-specific
GPU transport interfaces, so the required mode currently accepts providers
that expose the Open MPI-compatible `MPIX` query used by LAMMPS.

The currently qualified accelerator configuration uses CUDA or HIP for device
execution and Kokkos Serial for host work; Kokkos OpenMP is disabled. This is a
tested configuration rather than an intrinsic Kokkos requirement.

The build-time query proves that the linked MPI provider advertises device
buffers; it does not prove the selected inter-node transport. Qualify the
installed executable in the same module and scheduler environment used for
production. Launch one rank per GPU and let LAMMPS auto-detect GPU awareness:

```bash
mpirun -np 2 /path/to/lammps-cuda-sm120/bin/lmp \
    -k on g 2 -sf kk -pk kokkos neigh half newton on \
    -in in.mace 2>&1 | tee lammps-gpu-aware.log

rg 'Turning off GPU-aware MPI|GPU-aware MPI' lammps-gpu-aware.log
```

When the scheduler exposes one GPU to each rank, use `-k on g 1`. A qualified
run has a positive recorded `MPIX` query and no `Turning off GPU-aware MPI since
it is not detected` warning. Do not force `-pk kokkos gpu/aware on` to suppress
auto-detection: a successful multi-rank model calculation, correct provider
capability query, and absence of the fallback warning are the required evidence.
Cross-node GPUDirect qualification remains specific to the site's MPI provider,
network, and scheduler configuration.

## See whether communication dominates

LAMMPS accounts the Symmetrix hidden-state exchange inside its `Pair` category,
because the exchange occurs during pair evaluation. Add the Symmetrix timing
compute to separate that work and display its share directly:

```text
compute sxt all symmetrix/timing
timer full
thermo 1000
thermo_style custom step atoms c_sxt c_sxt[1] c_sxt[2] c_sxt[3] c_sxt[10]
thermo_modify colname auto
run 1000
```

The headings are supplied by the compute, so the final row is self-describing:

```text
Step  Atoms  SxH1CommPct  SxPair  SxNonComm  SxH1Comm  SxH1Imbal
1000  32768          58.3    4.82       2.01      2.81       1.07
```

`SxPair`, `SxNonComm`, and `SxH1Comm` are run-to-date averages in
`us/atom/pair-evaluation` from the rank with the largest measured Symmetrix pair
time. The normalization assumes the atom count remains fixed during the measured
run. They are also `us/atom/step` when the pair is evaluated once per timestep.
`SxPair = SxNonComm + SxH1Comm`, and `SxH1CommPct` is the matching,
rank-correlated hidden-state communication share. A value of 50% or more means
hidden-state communication dominates Symmetrix pair evaluation on the critical
rank. It does not mean that communication occupies the same fraction of the
complete LAMMPS timestep; inspect LAMMPS's `timer full` breakdown for that
broader question. `SxH1Imbal` is maximum divided by mean hidden-state
communication time across ranks; values appreciably above one indicate
imbalance or uneven MPI wait.

The timed communication path includes packing, host/device staging, MPI send and
wait, unpacking, and completion at the existing Kokkos fences. It is deliberately
not called network latency: load imbalance can appear as MPI wait. Ordinary
LAMMPS halo and force communication remains in LAMMPS's `Comm` category.
Defining `compute symmetrix/timing` also places fences around the complete
Kokkos pair call so its denominator includes completed device work. Those
measurement-only fences are absent when the compute is not defined; compare a
warmed run with and without the compute when quantifying instrumentation
overhead.

The run-to-date measurement window begins after LAMMPS's setup force evaluation.
The initial thermo row therefore reports `nan` for the percentage because no
timed pair evaluation has occurred. Querying the compute performs an MPI
reduction, so use a thermo interval equal to the measurement block instead of
printing it every timestep. The remaining vector fields provide forward/reverse
and rank-spread diagnostics:

| Field | Meaning |
| --- | --- |
| `c_sxt[4]` | Same critical-rank percentage as scalar `c_sxt` |
| `c_sxt[5]`, `c_sxt[6]` | Critical-rank forward and reverse communication in `us/atom/pair-evaluation` |
| `c_sxt[7:9]` | Minimum, mean, and maximum communication percentage across ranks |
| `c_sxt[11:12]` | Minimum and maximum forward calls per pair evaluation |
| `c_sxt[13:14]` | Minimum and maximum reverse calls per pair evaluation |

Dual-layer `mpi_message_passing` normally reports one forward and one reverse
call per pair evaluation. Single-layer and non-message-passing modes report zero
communication time and calls. Library clients can also read the cumulative
rank-local `symmetrix_mpi_hidden_state_seconds`, forward/reverse seconds and call
counters, and `symmetrix_pair_seconds` through `extract_pair`.
The complete-pair counter is populated after `compute symmetrix/timing` has
initialized for the current pair style, because accurate accelerator timing
requires the bounding fences.

`--dry-run` performs target and MPI preflight checks but does not create or
modify a build directory. It prints one JSON document containing the resolved
commands, selected environment, fingerprint, and provenance.

## Whole-module direct LAMMPS execution

LAMMPS does not compile whole-module direct artifacts (unlike staged
execution, which can compile missing stages during `pair_coeff` when
`stage_compile_on_miss yes` is active). Prepare a matching host or device
artifact before a whole-module two-layer direct run; single-layer models have
no R1 stage and do not require an R1 artifact. The atom-ID map and Newton pair
setting are required:

```bash
jit_artifact=$(symmetrix_prepare_jit_host_artifact \
    --model srtio3-mace.json --precision float32 --path-only)
lmp -var jit_artifact "$jit_artifact" -in in.mace
```

```text
units metal
atom_style atomic
atom_modify map yes
package kokkos neigh half newton on
newton on
pair_style symmetrix/mace/float32/kk mpi_message_passing streamed_edges direct &
           profile capacity jit_host_artifact ${jit_artifact}
pair_coeff * * /absolute/path/srtio3-mace.json Sr Ti O
run 0
```

The three element names map LAMMPS atom types 1, 2, and 3 to Sr, Ti, and O.
They must match the atom types in the SrTiO₃ data file and be supported by the
model.

`profile capacity` is the default and matches ASE's capacity profile. Use
`profile speed` to select the retained throughput plan. The deprecated
`low_memory yes|no` spelling maps to `profile capacity|speed`; the alias never
enables fixed workspace.
`use_tiled_execution` defaults to `no`. Set it to `yes` only with
`profile capacity` to permit bounded tiled workspace selection; it does not
force that plan when another qualified capacity plan is preferred.
Whole-module fixed-workspace plans run under `mpi_message_passing`;
`no_domain_decomposition` refuses whole-module `use_tiled_execution yes`
(whereas staged tiled execution runs on one rank under
`no_domain_decomposition` as described above).
Single-layer direct MPI does not require an R1 artifact. Its retained plan is
backend-independent; its fixed-workspace plan requires CUDA or HIP.
Dual-layer fixed-workspace MPI requires an ordinary two-layer standard-MACE
model, CUDA or HIP FP32 or FP64, direct prepared execution, and a
precision-matched generated device artifact with tiled R1 support. It bounds
receiver and edge intermediates but retains local-plus-ghost H1 and H1-adjoint
state. MACEField,
parameter gradients, and execution observers remain unsupported for this
tiled MPI plan.
LAMMPS communication counts remain signed `int` values, so the H1 width times
the largest rank-local ghost count must fit that ABI. The bound applies to a
halo message, not to the full local-plus-ghost feature tensor.

Artifact preparation uses the Python runtime, not the LAMMPS executable. Install
the `symmetrix-xl` CPU frontend first and then install the backend matching the
LAMMPS executable. For CUDA/HIP, activate that backend and generate the device
artifact on the deployment GPU:

```bash
python tools/symmetrix_build.py install --backend cpu --cpu-target native
python tools/symmetrix_build.py install \
    --backend cuda --arch sm120 --cuda-root /usr/local/cuda-13.3

jit_arguments=$(symmetrix_prepare_jit_device_artifact \
    --model srtio3-mace.json --precision float32 --lammps-arguments)
lmp -var jit_arguments "$jit_arguments" -in in.mace
```

For HIP, replace the second install command with `--backend hip --arch gfx1151
--rocm-root /opt/rocm`. Backend packages are architecture-specific; do not use
an artifact or native backend built for a different device target.

Use the rendered arguments with `symmetrix/mace/float32/kk`. Use
`--precision float64` with `symmetrix/mace/kk` when FP64 is required. Use
`no_domain_decomposition` for a one-rank GPU input or
`mpi_message_passing` for the qualified direct MPI mode. Use the float32 pair
style only with a float32 artifact. MACEField is Kokkos-only and needs
`electric_field Ex Ey Ez`. The detailed, retained `pair_symmetrix/README.md`
covers pair-style options, MPI constraints, and CUDA-aware MPI qualification.
