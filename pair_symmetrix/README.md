# Using `pair_symmetrix`

> [!WARNING]
> Symmetrix-XL requires the 10 December 2025 LAMMPS release, or newer, matching
> the version check enforced by the installer and build helper.

Contributors should read the [repository guidance](../AGENTS.md) and
[integration guidance](AGENTS.md) before changing the pair styles, build, or
MPI tests.

### Generating a model

First, extract your model in `.json` form. See the Symmetrix-XL [Python package documentation](../symmetrix/README.md) for details.
You will need a Python environment with a compatible `mace` module installed.

The appropriate LAMMPS pair style commands are
```
pair_style    symmetrix/mace/kk
pair_coeff    * * srtio3-mace.json Sr Ti O
```

For a multi-head JSON, select one model-wide prediction head in `pair_style`:

```text
pair_style    symmetrix/mace/kk head omat_pbe
pair_coeff    * * srtio3-mace.json Sr Ti O
```

`pair_symmetrix` provides Kokkos pair styles only, so LAMMPS must be launched
with Kokkos enabled (`-k on`). Launching with `-sf kk` appends the `/kk` suffix,
which lets the styles be named without it. For a two-interaction model,
the first-class direct path requires the matching prepared host or
device R1 artifact described below. Single-layer models do not require R1
artifacts.

Without `head NAME`, the JSON's declared default head is used. Original
single-head JSON files use their existing behavior.

The pair styles require `units metal`: the models take positions in Angstrom
and return energies in eV.

The final `Sr Ti O` assumes that Sr, Ti, and O correspond to LAMMPS
types `1`, `2`, and `3`, respectively. A compact universal JSON can be reused by a
different input with another element mapping; active radial tables are built
once during `pair_coeff` for that mapping.

`pair_coeff` loads the model with the options of the preceding `pair_style`
line. After a `pair_style` line for the same style that changes an option, such
as the domain mode, `streamed_edges`, `profile`, `head` or an artifact, issue
`pair_coeff` again; otherwise the pair style stops at the next run. The
electric field components, and the Polar pair style's charge, spin, Fermi
level and electrostatics settings, can change without a new `pair_coeff`.

Current compact universal exports use Symmetrix-XL format version 4. The original
Symmetrix pair-spline format (named v1 here) is retired: the pair styles reject
a format-1 model with a re-export message instead of warning and falling back.
Convert an old artifact by re-exporting the checkpoint with
`symmetrix_extract_mace`; compact is the only radial format.

### Staged execution (`execution_stage_pipeline staged`)

`MACE_Nonlinear` models, including MACE-MH-1, run on
`pair_style symmetrix/mace/kk` in `no_domain_decomposition` mode on one MPI rank.
For CPU or CUDA domain decomposition, select `mpi_message_passing` with
`newton on` and a full neighbor list. Each rank runs the node programs and
readouts on its owned atoms. The first interaction uses species tables.
Later interactions exchange projected source features before radial evaluation
and return their adjoints to the owners before reversing the projection. The
[MPI transport](#mh-1-and-polar-mpi-transport) is shared with Polar.
The portable
whole-module route is the default. Staged execution is an explicit opt-in through
`execution_stage_pipeline staged`. The pair style derives the stage set
natively from the model and the high-level target policy and resolves it stage
by stage, in this order:

1. explicitly requested, source-retaining roots (none are exposed by the pair
   style yet, so this step is empty);
2. installed package roots named by `stage_package_root <dir>` (repeatable), or
   `SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS`, or
   `SYMMETRIX_STAGE_PACKAGE_ROOTS`.
   An installed entry is `<root>/<stage-key>/{manifest.json,artifact}` with no
   generated source; it is admitted from its hash-addressed location, manifest,
   artifact size/digest, and the evaluator's model identity — never from a path
   alone;
3. the user-local stage cache (`SYMMETRIX_JIT_CACHE`, else
   `$XDG_CACHE_HOME/symmetrix/execution-jit`, else
   `$HOME/.cache/symmetrix/execution-jit`), whose entries retain their source
   and are re-identified on every hit;
4. compile-on-miss.

No bundle manifest and no request-keyed transport participates. The
source-keyed lookup resolves each stage independently; its key is the SHA-256
of that stage's semantic generated source, with exactly one delimited
query-only metadata block excluded. An ordered stage set is just the
independently resolved source keys. A local cache entry retains its generated
source and is re-identified on every hit. An installed entry is source-free:
it is trusted release provenance rather than a locally recomputed identity,
and package roots are never modified or written.

Cold cache compiles only the missing stages. Warm cache validates and reuses
the existing entries without a compiler. Compile concurrency defaults to four
workers, bounded by the number of distinct missing stages; `stage_jobs` in a
`stage_prepare_request` document (or `stage_jobs=1`) sets it explicitly, and
the worker count is never an identity input.

Host stage keys are key-bearing on the CPU tier. `automatic` tries native then
portable (x86-64-v3) candidates; a package built for a declared tier must be
consumed with `SYMMETRIX_JIT_HOST_TARGET` set to the same tier, or its keys do
not match. Device stage keys are derived from the loaded CUDA (`sm_<arch>`) or
HIP (`gfx<arch>`) architecture and have no cross-architecture portability
fallback.

The following keywords apply to `symmetrix/mace/kk` and
`symmetrix/mace/float32/kk`. See [MACE Polar](#mace-polar) for the separate
Polar pair style and its tiling options.

| Keyword | Values | Purpose |
|---|---|---|
| `execution_stage_pipeline` | `whole-module` (default) \| `staged` | Select whole-module or staged execution. |
| `execution_deterministic` | `no` (default) \| `yes` | Enable bitwise-repeatable reverse stages and ordered reductions on single-rank staged standard MACE (refused for whole-module, multi-rank, MH-1, Polar, MACEField, MACELES, and tiled plans). |
| `use_tiled_execution` | `no` (default) \| `yes` | Enable bounded tiled workspace (`foundation-pipeline-v3-tiled` on CUDA FP32 staged, or whole-module tiled under `mpi_message_passing`). |
| `stage_prepare_request` | `<path>` | High-level JSON policy (`target`, `precision`, `profile`, `edge_tile`, `stage_jobs`, `variants`). |
| `stage_package_root` | `<dir>` (repeatable) | Source-free hash-addressed stage package roots. Also settable through `SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS`. |
| `stage_compile_on_miss` | `yes` (default) \| `no` \| `package-only` | Control runtime compilation of missing stages during `pair_coeff`. Also settable through `SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS`. |
| `mh1_walk` | `auto` (default) \| `native` \| `whole-module` | Select the staged MH-1 walk driver. |

The smallest staged MH1 run:

```text
pair_style    symmetrix/mace/kk no_domain_decomposition execution_stage_pipeline staged
pair_coeff    * * mh1-model.json H Si
```

Foundation (MH0) staged execution additionally needs the FP32 evaluator, an
explicit `streamed_edges direct`, the generated whole-model direct artifact
that admits the direct graph, and the state-free M0/R0 modules the capacity
direct plan executes. On a host build these are the generated host plugins;
on a CUDA (`sm_<arch>`, `SM120` qualified) or HIP (`gfx<arch>`, `gfx1151`
qualified) build they are the device modules. Prepare the complete fragment
in one step (it names R1, M0, the M0 schedule, and R0 from the prepared
operator records, never from a path heuristic):

```bash
jit_arguments=$(symmetrix_prepare_jit_host_artifact \
    --model standard-l1-model.json \
    --precision float32 \
    --lammps-arguments)
```

and use it in the pair-style line:

```text
pair_style    symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct execution_stage_pipeline staged ${jit_arguments}
pair_coeff    * * standard-l1-model.json H O
```

On a CUDA or HIP build, prepare the same fragment with
`symmetrix_prepare_jit_device_artifact --precision float32 --lammps-arguments`;
it emits `jit_device_artifact`, the M0/R0 device artifacts, and their launch
policies.

On the same staged line, `use_tiled_execution yes` on a CUDA build (`sm_120` qualified) runs the
staged tiled plan `foundation-pipeline-v3-tiled` instead of the untiled walk:
the pair style prepares the reduced graph, evaluates the staged walk tile by
tile at the plan's receiver limit, and returns the same energy, forces, and
virial. The request is FP32 and CUDA-only. One rank runs the one-call walk
under `no_domain_decomposition`; two ranks on one GPU run the three-phase walk
under `mpi_message_passing` with `-k on g 1`. Four ranks on one GPU are not
qualified. Rank 0 prints the plan once per run command:

```text
Symmetrix staged tiled plan: plan=foundation-pipeline-v3-tiled \
workspace_nodes=... workspace_edges=... tile_row_capacity=... \
tile_edge_capacity=... workspace_estimate_bytes=... \
measured_workspace_bytes=...
```

Without the option the staged route prints `...;
plan=foundation-pipeline-v2-active-csr; fixed workspace=disabled; ...` on its
rank-0 graph capacity line. A host or HIP build, `execution_deterministic yes`,
a field-coupled or MACELES model, and a model the walk does not serve refuse
the request by name. The untiled plan's
byte estimate can exceed the device while the tiled plan's own bound fits, so
a large cell is refused by the by-bytes admission without the option and runs
with it. The capacity log reports the selected plan and its workspace sizes.

For portable spatial-tile streaming across host CPU, CUDA, and HIP, select
`tile_mode tile-v4` alongside `execution_stage_pipeline staged` on either
`symmetrix/mace[/float32]/kk` (MH0 1L/2L, `MACEField`, and MH1) or
`symmetrix/mace/polar[/float32]/kk` (`MACE_Polar` S/M/L):

```text
pair_style    symmetrix/mace/float32/kk mpi_message_passing &
              streamed_edges direct execution_stage_pipeline staged &
              tile_mode tile-v4 tile_atoms 1024
pair_coeff    * * model.json H O
```

The tile-streaming keywords are `tile_mode untiled|tiled|tile-v3|tile-v4`
(`tile-v3` is MH0-only; `tiled` is MH1/Polar-only), optional positive
`tile_atoms <B>`, and optional positive `memory_budget_bytes <M>` (both require
`tile_mode tile-v4`). Under `tile_mode tile-v4`, MH0 does not require legacy
whole-model R1/M0/R0 artifacts and supports `MACEField` (`electric_field`) and
additive `dispersion d3` on both single-rank and multi-rank MPI runs. On one
rank (`comm->nprocs == 1`), `tile-v4` streams directly over owned atoms
`[0, nlocal)` using the periodic LAMMPS cell without extra multi-hop ghost
copies. Under multi-rank `mpi_message_passing` (`newton pair on` required),
`init_style()` raises `comm->cutghostuser` to at least `T * r_cut + skin`
(where `T` is the interaction depth, 1–3) so every tile halo is satisfied from
LAMMPS's explicit coordinate ghosts with zero inter-layer `H1`/`H2` MPI
exchanges (`comm_forward = comm_reverse = 0`), scattering forces onto owned and
ghost atoms for LAMMPS's standard reverse communication. Multi-rank `MACE_Polar`
`tile-v4` requires `mpi_message_passing` and `polar_electrostatics pme`, reusing
the distributed PME collective while skipping `H1`/`H2` MPI exchanges. On CUDA
and HIP builds, `tile-v4` defaults to Kokkos device-resident spatial neighbor
search (`SYMMETRIX_TILE_V4_SPATIAL_SEARCH=auto|device|host`) with zero edge
H2D/D2H round-trips; on CPU builds or with `SYMMETRIX_TILE_V4_SPATIAL_SEARCH=host`,
the host worker pool is capped by the rank's CPU affinity mask (up to 8
threads), so giving each rank multiple CPU cores (e.g., `mpirun --bind-to none`
or `--map-by slot:PE=8 --bind-to core`) avoids single-core host stalls.
`tile_mode tile-v4` refuses `whole-module`, `use_tiled_execution yes`,
`polar_tile_rows`, `execution_deterministic yes`, and per-atom virials
(`vflag_atom`) by name.

The measured route, on one RTX 5090 (CUDA `sm_120`, FP32, driver 610.43.02)
with the two-layer OMAT-0 medium model on cubic SrTiO3: at 5,000 atoms the
one-rank tiled plan measured 1.208 `us/atom/step` against the untiled staged
route's 0.800 (1.51 times, with the whole graph in one tile), and two ranks
on the one GPU measured 423.7 `us/atom/step`, where the H1 exchange dominates
the small cell. At 625,000 atoms the tiled plan measured 0.928
`us/atom/step` at a sampled peak of 13,140 MiB with 32,768-row tiles, while
the untiled plan was refused at setup, requiring 44.34 GB against 26.18 GB
available; the tiled arm finished in 17.8 s and the refused arm in 13.5 s,
inside the 60-second benchmark budget.

A single-interaction (`num_interactions 1`) model takes the same staged flag,
but its fragment has no `jit_host_artifact`. Such a model has no R1 execution
contract at all, so there is no whole-model artifact to admit the graph; its
capacity direct plan still executes state-free M0/R0 operators, so the fragment
names those two and nothing else:

```bash
jit_arguments=$(symmetrix_prepare_jit_host_artifact \
    --model single-layer-model.json \
    --precision float32 \
    --lammps-arguments)
```

```text
pair_style    symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct execution_stage_pipeline staged stage_compile_on_miss yes ${jit_arguments}
pair_coeff    * * single-layer-model.json H O
```

The set is `r0_forward, m0_forward, readout, m0_reverse, r0_reverse`: there is
no R1 or M1 interaction stage. `--path-only` refuses a single-layer model by
name, because it prepares no R1 artifact path. The operator-only route is a
host route; the device adapter still requires an R1 contract. Single-layer
staged execution runs under `no_domain_decomposition` on one rank and, on host
CPU, under `mpi_message_passing` on one, two, and four ranks (`2x1x1`,
`1x2x1`, `2x2x1`): a rank evaluates its owned atoms as receivers with its local
ghosts as feature sources, the ZBL stage types a ghost source by feature index,
and the pair style publishes the ghost force rows for LAMMPS's own reverse
communication. The staged adjoint-reuse default resolves to
`full-retention-v1` on such a graph.

An optional source-free stage package can be generated only after a native
build produced the prepare executable:

```bash
python tools/symmetrix_build.py stage-package \
    --model mh1-model.json --pipeline mh1 --target host \
    --output-root /path/to/stage-package --stage-jobs 4
```

Use `--pipeline mh0` for foundation models and `--target sm_120` for a device
package. `--stage-jobs` defaults to four. Add `--wheel` and `--output-wheel`
to inject a validated package into a new wheel. The command runs the same
native resolver, hashing, scheduler, and loader as runtime preparation; there
is no CMake stage-prebuild target and no configure/build dependency.

Without `execution_stage_pipeline staged` the pair style loads no stage set and
evaluates the native monolith; the two owners never fall back to each other.
`mh1_walk auto` (the default on a staged MH1 run) selects the native staged
walk on host, CUDA (`SM120` qualified), and HIP (`gfx1151` qualified) builds;
`mh1_walk native|whole-module` makes the choice explicit. The native walk
receives every LAMMPS skin candidate with its raw current geometry and compacts
on the device, where `0 < r < r_cut` (strict) is the only active test; a pair
that enters the cutoff between neighbor rebuilds is therefore evaluated without
a rebuild. The whole-module evaluator keeps the strict cutoff prefilter in the
pair style.

`stage_prepare_request <path>` supplies high-level policy as data — only
`target`, `precision`, `profile`, `edge_tile`, `stage_jobs`, and `variants`.
A document carrying a bundle manifest, a request identity, or an expanded
stage list is refused by name, and its target/precision must agree with this
backend's.

Compile-on-miss is ON by default. `stage_compile_on_miss no` (or
`SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS=0`) and
`stage_compile_on_miss package-only` probe the roots without a compiler: a miss
then aborts `pair_coeff` naming the model, the target, the policy, and the
searched roots, and nothing is compiled. Installed package entries are
source-free and read-only; compilation never writes into a package root.

Each stage module's embedded identity is verified at `pair_coeff` through the
kind-5 loader; an identity mismatch, a malformed entry, or a load failure
aborts setup instead of falling back to another execution path. Host CPU,
CUDA, and HIP builds implement staged MH0 and MH1 (with `sm_120`, `sm_80`, and
`gfx1151` as the development/qualification targets), and the maintained suite
checks numerical parity over repeated steps in single-rank execution. On host
CPU, a staged model is also served under `mpi_message_passing`: single-layer
and two-layer models on one, two, and four ranks (`2x1x1`, `1x2x1`, `2x2x1`),
where multi-rank runs match one staged rank and the whole-module route on the
same rank grid in energy, forces, and virials over repeated steps with
re-neighboring. CUDA `sm_120` qualification covers two ranks on one GPU on a
2×1×1 processor grid. Four ranks on one GPU remain unqualified.
A staged MACEField model is refused by name at `pair_coeff`
under `mpi_message_passing` at every rank count, and the native distributed
entries refuse alchemical weights and a non-identity receiver map by name.
Development and qualification happen on `sm_120`, `sm_80`, and `gfx1151`
(recorded evidence, not an admission list); any other CUDA or HIP architecture
derives its stage target from the loaded device and surfaces any build or run
failure, and no host, whole-module, or other-device fallback is taken.
`MACE_Polar` is a separate model family with its own pair style
(`symmetrix/mace/polar/kk` and `symmetrix/mace/polar/float32/kk`) and native
whole-model evaluator; `MACE_Polar` models with one to three interactions also admit
`execution_stage_pipeline staged` to mount the MH-1 backbone stage set while
keeping the global polar chain native (see [MACE Polar](#mace-polar)).

### D3 dispersion

The Kokkos pair style applies a D3 dispersion correction itself:

```
pair_style    symmetrix/mace/kk dispersion d3 pbe bj 10.0 10.0
pair_coeff    * * model.json H O
```

The four arguments after `d3` are the functional, the damping form
(`zero|bj|zerom|bjm`), the pair cutoff, and the coordination cutoff, both in
Angstrom. Damping and functional are resolved by the native D3 evaluator, which
refuses an unsupported combination by name. Element codes come from the
`pair_coeff` element symbols, so that line must still name one element per
LAMMPS type; an atom type without an element is refused instead of skipped.

The correction adds to `eng_vdwl`, to per-atom energies under `eflag_atom`, to
the force array, and to the global virial with the LAMMPS `r.f` sign. Atomic
virials stay unsupported, as they are for the model terms. A coefficient map
this style does not own, a `hybrid` or `hybrid/overlay` wrapper, and
`MACE_Field` or `MACE_Nonlinear` models are refused by name, as is a cell with
zero volume, since the native kernels take stress from the cell. Re-issuing the
`pair_style` line with different dispersion arguments drops the evaluator, so
the next setup rebuilds it and the correction always follows the current
parameters.
`dispersion d3` widens the pair's neighbor cutoff to the D3 range, so
the model's own terms can reorder at the 1e-11 eV level between a corrected and
an uncorrected run on the same coordinates: a difference of two such runs
isolates the correction to that accuracy, not to machine precision.

Graph construction follows the rank count, because the native periodic graph
wraps whatever nodes it is handed and can only stand in for the whole system
when one rank owns every atom. A single-rank fully periodic run uses that graph.
More than one rank, or a box with a fixed or shrink-wrapped axis, instead reads
the pair's own full neighbor list, contributes only its owned rows to the
energy, force, and virial sums, and requests ghost rows with a communication
halo of twice the D3 range so that an owned atom's partner still carries a
complete coordination number. Both routes reproduce the native evaluator on the
same coordinates, and the distributed route partitions one system across ranks
instead of summing partial boxes.

### MACE Polar

Use `symmetrix/mace/polar/kk` for FP64 or
`symmetrix/mace/polar/float32/kk` for FP32. By default, exactly one MPI rank owns the complete system.
For domain decomposition, select `mpi_message_passing` explicitly.
Hybrid use, per-atom energy, and per-atom virial remain unsupported.
The type map must cover every LAMMPS type, the model must be `MACE_Polar`, and
the complete-system atom count must fit the native flattened-index capacity.

```text
pair_style symmetrix/mace/polar/float32/kk &
           total_charge 0.0 total_spin 0.0 fermi_level 0.0 &
           electric_field 0.0 0.0 0.0 &
           polar_electrostatics auto
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

The family JSON is solver-neutral. `polar_electrostatics auto` selects exact
real space for a fully non-periodic system and direct reciprocal space for
partial periodicity. Fully periodic inputs use direct reciprocal space until
the 40 million atom-mode crossover on PME-capable builds. To force PME,
build with `--particle-mesh on` and use, for example,

```text
pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged &
           polar_electrostatics pme polar_pme_mesh 56 60 64 polar_pme_order 5
```

PME runs inside the model's recursive updates and reverse pass. Do not add a
LAMMPS KSPACE overlay. Explicit PME requires full periodicity and an FFT
provider. The default mesh is 64 × 64 × 64. Each dimension must be at least
the spline order (2–6, default 6). Only explicit PME accepts a mesh override.
Automatic selection sizes the mesh from the cell and accepts an order override.
The log reports the resolved solver and effective mesh when they change.
Compare ranks with identical grids, spline orders and model precision.
Direct reciprocal evaluation truncates the mode sum at the model cutoff.
PME uses the frequencies represented on the grid, so refining the grid can
leave a residual difference from the direct sum.

Other optional settings are `head` and the graph-level values shown
above. Select at most one prepared backbone artifact with
`jit_host_artifact` or `jit_device_artifact`. With no artifact, the consumer
uses the portable `pair_spline_v1` backbone; a matching artifact selects the
generated/direct backbone. Supplying both, or repeating one, is an error.
Artifact selection does not change `polar_electrostatics`. The pair style
returns energy, forces, and global virial. Use `polar_dipole yes` to log the
three model dipole components per evaluation for validation.

#### Distributed Polar PME

Use a fully periodic box and at least two ranks. Each rank needs at least one
owned atom throughout the run. The mesh needs at least one x slab and one
frequency pencil per rank. Leave whole-module JIT artifacts unset.
For two CUDA devices on a single host, launch with
`mpiexec -n 2 lmp -k on g 2 -pk kokkos neigh half newton on -in in.polar`.
The package setting permits Newton communication. The Polar pair style
requests a full receiver list for its own graph.

```text
newton on
pair_style symmetrix/mace/polar/float32/kk mpi_message_passing &
           execution_stage_pipeline staged polar_electrostatics pme &
           polar_pme_mesh 64 64 64 polar_pme_order 6
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

Each rank passes only owned rows to the Polar heads. The forward and reverse
passes reduce charge, spin, and field contributions across the communicator.
Particle stencils go to the x slab that owns the first spline point. Each
rank stores its own planes plus `polar_pme_order - 1` overlap planes. Spread
adds overlapping planes to their owners and gather copies them back. The
FFT transposes between these slabs and local frequency pencils. Spectral
operators and cell derivatives work on those pencils. The LAMMPS processor
grid can split any axis independently of the FFT. LAMMPS sums the partial
energies and virials and returns ghost forces through Newton communication.
`auto` and direct reciprocal are single-rank choices.

OpenMP and CUDA builds with a mesh provider admit Polar PME. HIP Polar PME
remains unqualified and an explicit request fails with a backend error.
To check the distributed transform separately on a mesh-enabled MPI build,
run the following from the repository root with `build` set to the LAMMPS
CMake build directory.

```bash
cmake --build "$build" --target symmetrix_polar_mesh_mpi_test
mpiexec -n 2 "$build/symmetrix_polar_mesh_mpi_test"
mpiexec -n 3 "$build/symmetrix_polar_mesh_mpi_test"
mpiexec -n 4 "$build/symmetrix_polar_mesh_mpi_test"
```

For the coupled regression, set `SYMMETRIX_LAMMPS_EXECUTABLE` to the
matching LAMMPS binary, `SYMMETRIX_LAMMPS_POLAR_PME=1`, and
`SYMMETRIX_LAMMPS_POLAR_S_MODEL`, `SYMMETRIX_LAMMPS_POLAR_MODEL` and
`SYMMETRIX_LAMMPS_POLAR_L_MODEL` to the S, M and L JSON exports, respectively.
Select the matching `SYMMETRIX_BACKEND` and set
`SYMMETRIX_LAMMPS_KOKKOS_GPUS=2` for two local GPUs. Run
`python -m pytest -n 0 pair_symmetrix/test/test_pair_symmetrix_mace_polar_staged.py`.
The migration cases move an atom across the partition and compare every
force, the six virial components, energy and dipole over four NVE steps.
The processor-grid cases use 2×1×1, 1×2×1, 1×1×2 and 2×2×1.

#### MH-1 and Polar MPI transport

Set `SYMMETRIX_MPI_TRANSPORT` consistently on all ranks. Look for
`MH-1 halo transport` or `MACE Polar PME transport` in the rank-zero log
to check the selected path and reason.

| Value | Behavior |
| --- | --- |
| `auto` (default) | Prefer NCCL on distinct CUDA devices, then GPU-aware MPI, then host-staged MPI. |
| `nccl` | Load `libnccl.so.2` at runtime. Each rank needs a distinct CUDA device. |
| `gpu-aware-mpi` | Pass device buffers to MPI. The MPI extension query must confirm support when available. Otherwise the Kokkos GPU-aware setting applies. |
| `host-staged-mpi` | Use MPI on host buffers. CPU uses its native buffers and accelerators stage the payload. |

An unavailable explicit choice stops the run. NCCL sends mesh planes,
transpose blocks, particle data and hidden rows on the Kokkos CUDA stream
and reduces device-resident graph sums there. MPI still bootstraps NCCL
and exchanges routing metadata. A new step reads one particle count per
rank from the device and reuses the stencil through the recursive updates
and their adjoints. Neighbor rebuilds refresh the hidden-row ownership map.

The first `MH-1 graph receivers R features F ghosts G` line describes rank
zero. `R` counts owned atoms, `F` includes one additional row per distinct
remote atom, and `G` counts all LAMMPS ghost images. Local images use their
owner's row. Each edge keeps its own image displacement for the force and
virial. LAMMPS returns each remote atom's net force through one representative
ghost during Newton reverse communication. Polar runs its charge and spin
updates and computes the backbone seeds on the `R` owned rows.

For diagnostic runs set `SYMMETRIX_POLAR_PROFILE=1`. Each rank writes
`Polar phases_us` to standard error with exclusive wall times in microseconds.
`hidden` covers backbone exchange, `routing` covers particle redistribution,
`halo` covers mesh planes and `transpose` includes packing and unpacking.
The timers fence at phase boundaries. Disable them for throughput measurements.
For standalone MH-1, enable `compute symmetrix/timing` to time hidden exchanges.

#### Experimental HIP overlap of R1 computation and H1 exchange

For untiled FP32 two-layer MH0 runs with `mpi_message_passing`,
`streamed_edges direct` and `execution_stage_pipeline staged`, select
`SYMMETRIX_MPI_TRANSPORT=rccl` and set `SYMMETRIX_HIP_H1_OVERLAP` on
all ranks. The optional LAMMPS atom patch is independent of this setting.

| Value | R1 schedule |
| --- | --- |
| `0` (default) | Exchange and compute in sequence, using one R1 launch per direction. |
| `split` | Use separate interior and boundary launches with serialized transfers as a timing control. |
| `forward` | Overlap forward RCCL transfer with interior R1 forward. |
| `both` | Also overlap reverse RCCL transfer with interior R1 reverse. |
| `queued` | Diagnostic control for both directions with only a device-side wait for packing. |

For `forward` and `both`, the host waits for the HIP pack event before
submitting each overlapped transfer. This gives RCCL a chance to start
before interior R1 occupies the device on gfx906. The host can submit
interior work while the transfer is in flight. A second event orders the
receive buffer reads on the compute stream. Compare with `queued` when
testing other HIP devices or runtimes.

At each graph rebuild, any candidate edge to a remote owner marks its
receiver as a boundary row. This includes skin edges that could enter the
cutoff before the next rebuild. Forward boundary work waits for remote H1.
Reverse boundary work produces the outgoing H1 adjoints before the send.
Received adjoints are merged after interior work finishes. All messages
retain FP32 precision. Row ordering and atomic accumulation can change
floating-point rounding.

Check the rank-zero log for `Foundation R1 interior I boundary B split 1`.
Ranks with an empty partition use the serial schedule. Enabling
`compute symmetrix/timing` also serializes the exchanges so their counters
can be interpreted independently. Compare loop times without that compute
when measuring overlap. The `split` control separates the cost of splitting
the graph from the benefit of running the transfer on a second HIP stream.

To run `pair_symmetrix/test/test_hip_h1_overlap.py`, set
`SYMMETRIX_LAMMPS_EXECUTABLE`, `SYMMETRIX_LAMMPS_KOKKOS_GPUS`,
`SYMMETRIX_TEST_H1_MODEL` (OMAT-0 medium with Sr, Ti, O),
`SYMMETRIX_TEST_H1_DATA` (a rattled 10 × 10 × 8 periodic SrTiO3 cell
with 3.905 Å lattice constant and 4,000 atoms), and
`SYMMETRIX_TEST_H1_JIT` (the prepared device argument fragment).
Warm the stages in the same private JIT cache before testing.

#### Optional HIP atom communication with RCCL

The patch in `patches/lammps-hip-rccl-atom.patch` targets the 4 Jul 2026
development version of LAMMPS. It uses the RCCL loader installed by
`pair_symmetrix/install.sh`. Apply it to a separate LAMMPS source tree from
the Symmetrix root before configuring a fresh HIP and MPI build.

```sh
patch -d "$LAMMPS_SRC" -p1 < pair_symmetrix/patches/lammps-hip-rccl-atom.patch
export CXXFLAGS="${CXXFLAGS:-} -DLMP_ENABLE_RCCL_ATOM_HALO"
```

Use the same compile definition for all translation units including
`comm_kokkos.h`. The patch has no effect on CPU or CUDA builds. On HIP,
set `LAMMPS_KOKKOS_HIP_RCCL=1` on every rank to enable the transport.
The default is `0`. For example, on four local devices with host MPI:

```sh
LAMMPS_KOKKOS_HIP_RCCL=1 mpirun -np 4 lmp -k on g 4 -sf kk \
  -pk kokkos neigh half newton on gpu/aware off -in in.mace
```

Look for `Kokkos RCCL atom halos enabled` in the startup log. This path
requires a distinct HIP device per rank and device communication with
three coordinate and three force components per atom. Ghost velocities
are optional. Explicit host communication, pair-only mode, incompatible
atom payloads and unavailable RCCL produce errors when requested on
multiple ranks. Single-rank runs use the existing local copies.

The new communicator carries double-precision LAMMPS atom buffers. It
preserves brick swap order, including reverse force accumulation.
Migration and border construction retain the configured MPI path.
`SYMMETRIX_MPI_TRANSPORT` controls the separate pair exchange. Compare
whole-step time along with `Comm` because asynchronous device work can
finish in the next timer interval.

To exercise periodic crossings and forced rebuilds with a model-free
Lennard-Jones input, run the following on a four-device node.

```sh
SYMMETRIX_TEST_RCCL_ATOM=1 SYMMETRIX_LAMMPS_KOKKOS_GPUS=4 \
  SYMMETRIX_LAMMPS_EXECUTABLE=/path/to/lmp \
  python -m pytest -n 0 pair_symmetrix/test/test_lammps_rccl_atom.py
```

#### Staged MACE Polar backbone

`execution_stage_pipeline whole-module` is the default and preserves the
whole-model behavior above when omitted. Polar S, M, and L exports that
carry `native_tree_stage` for each interaction also admit explicit staged
backbone execution through `execution_stage_pipeline staged` in both FP64
(`symmetrix/mace/polar/kk`) and FP32 (`symmetrix/mace/polar/float32/kk`):

```text
pair_style symmetrix/mace/polar/float32/kk &
           polar_electrostatics auto &
           execution_stage_pipeline staged &
           stage_compile_on_miss yes
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

On a single rank, add `use_tiled_execution yes` to the staged pair style to
tile the node programs. Pin the tile size with `polar_tile_rows 128` or
leave it at zero for automatic selection. This uses legacy layer zero and
recomputes node intermediates during reverse. Retained features, the graph,
the third layer's product adjoint and the Polar mesh remain full size.

The pair style derives and resolves the 9-, 17-, or 25-stage MH-1 backbone set
(`polar-mh1-backbone-bundle`, matching ASE
`Symmetrix(..., execution_pipeline="staged")`) natively in the same precision
and backend target as the pair style (`host` on CPU, `sm_<arch>` on CUDA with
`sm_120` as the runtime-qualified reference, and `gfx<arch>` on HIP), while the
long-range polar delta chain stays native inside the single-walk Polar
transaction. It supports `stage_prepare_request <path>`, repeatable
`stage_package_root <dir>`, and `stage_compile_on_miss yes|no|package-only`
(plus `SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS`,
`SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS`, and `SYMMETRIX_STAGE_PACKAGE_ROOTS`).

Unsupported combinations fail closed without falling back to whole-module
execution:

- `execution_stage_pipeline staged` cannot be combined with
  `jit_host_artifact`, `jit_device_artifact`, or `jit_product_artifact`.
- `stage_prepare_request`, `stage_package_root`, and `stage_compile_on_miss`
  require `execution_stage_pipeline staged`, and a `stage_prepare_request`
  document whose `target` or `precision` disagrees with the pair style is
  refused.
- A cache/package miss under `stage_compile_on_miss no` or `package-only` aborts
  `pair_coeff` without compiling or falling back.

After the first staged evaluation the log reports
`MACE Polar staged walk executed ...; backbone fallbacks 0`.

The generated backbone holds no product contraction of its own: each
interaction layer runs a separate M0 or M1 module. Name the backbone with
`jit_host_artifact` (or `jit_device_artifact` on a CUDA or HIP build) and each
layer's module with `jit_product_artifact LAYER PATH BLOCKS`, where `LAYER`
counts from 0 and `BLOCKS` is the number of persistent blocks per compute unit
a CUDA or HIP module is launched with (1 to 32; a host module does not use it).
Each artifact is read together with the `manifest.json` beside it, so leave
each file in its JIT cache entry:

```text
pair_style symmetrix/mace/polar/float32/kk polar_electrostatics auto &
           jit_host_artifact "/path/to/jit-cache/artifacts/<backbone entry>/jit_mh1_host_plugin_gen20_src<hash>.so" &
           jit_product_artifact 0 "/path/to/jit-cache/artifacts/<layer 0 entry>/execution_m0_host_module_gen20_src<hash>.so" 8 &
           jit_product_artifact 1 "/path/to/jit-cache/artifacts/<layer 1 entry>/execution_m0_host_module_gen20_src<hash>.so" 8
pair_coeff * * /absolute/path/MACE-POLAR-1-M.json H O
```

A one-layer scalar model (the S topology) has one `execution_m1_…` module.
Layers with the same product structure name the same module.

`pair_coeff` stops when an artifact comes without one module per layer; the
pair style never falls back to the portable backbone. After the first
evaluation the log reports `MACE Polar JIT executed N/N product layers;
backbone fallbacks 0`.

The ASE calculator's `streamed_edges="direct"` route needs no generated
Polar artifacts. Prepare the backbone and all product modules explicitly for
the model, precision, and backend of the LAMMPS build. Use the
`pair_style` settings above to point LAMMPS at those cache entries.
Use `-k on g 1` for a CUDA or HIP build.

### MACEField, whole-module direct execution, and MPI

For MACEField JSON models, use the Kokkos pair style with an explicit
uniform electric field:
```
pair_style    symmetrix/mace/kk electric_field 0.01 0.0 0.0
pair_coeff    * * srtio3-macefield.json Sr Ti O
```
Equivalently, LAMMPS can add the `/kk` suffix when launched with `-sf kk`.
The field is currently a static graph-level vector in the active LAMMPS
unit system. Per-atom fields, time-dependent fields, field-response
properties, non-Kokkos MACEField LAMMPS runs, and atomic virials are not
yet supported.

Staged MACEField admission requires a compatible two-layer FP32 export and one
rank with `no_domain_decomposition`. Stage resolution checks the shape and
refuses models whose R1 channel count is not a multiple of 32. Tiling and
`mpi_message_passing` refuse field models. The D3 correction is available in the pair style
itself (`dispersion d3`, see [D3 dispersion](#d3-dispersion)), but it refuses a
field-coupled model: the package's D2/FourierD3 corrections remain
ASE-calculator features with no pair-style keyword.

The Kokkos pair style recognizes
`streamed_edges auto|direct` for compact MACE and MACEField models. Every
other spelling is refused at parse time. `auto` always selects `direct`; an
explicit `direct` is equivalent.

`direct` supports both `no_domain_decomposition` and the default
`mpi_message_passing` domain-decomposition mode. The MPI path computes the
first-interaction H1 state for owned atoms, uses LAMMPS forward communication to
populate ghost H1 state, and reverse-communicates H1 adjoints before reversing
the first interaction. It retains the full LAMMPS skin neighbor list, clamps
inactive candidates at the compact polynomial cutoff where their radial
contribution is zero, and reuses the device topology and prepared factorized
schedule until LAMMPS rebuilds that list. `newton pair on` remains required.
The qualified Kokkos CUDA launch uses `package kokkos neigh half newton on` to
override Kokkos's default Newton policy. The pair style itself requests the
full neighbor list needed by the model, irrespective of that package-level
neighbor preference.
`mpi_message_passing` can be a sub-style of
`pair_style hybrid/overlay/kk`; this keeps Symmetrix assigned to every type
pair and preserves its full many-body neighbor list. Other hybrid wrappers are
rejected because their coefficient mapping can install a type-filtered
neighbor list, which is incompatible with the owned-and-ghost hidden-state
exchange. Host sub-styles such as `dispersion/d3` retain their own independent
forward and reverse communication inside the overlay.
Other hybrid wrappers are rejected while parsing, before any workspace exists.
A `pair_coeff` line that gives the pairs of some atom types to another
sub-style (`pair_coeff 1 * zero` under `hybrid`, or `pair_coeff 1 * none` under
`hybrid/overlay`) removes those atoms from this style's neighbor list.
`no_domain_decomposition` evaluates the model on the remaining atoms, on one
rank. `mpi_message_passing` requires every owned atom in its list and stops with
an error; a filtered list on more than one rank therefore needs
`no_domain_decomposition` on one rank, or `mpi_message_passing` with every type
pair kept.
A JIT-generated CPU shared library can be selected with
`jit_host_artifact /path/to/plugin.so`; CUDA/HIP modules use
`jit_device_artifact /path/to/module.cubin` (or `.hsaco`). The native loaders
verify ABI, model contract, precision, and backend before use; device modules
also validate their GPU target. Host artifacts do not encode a CPU ISA, so the
deployment machine must support the compiler target selected during artifact
preparation. Exactly one R1 host or device artifact is accepted. Models whose
M0 or R0 topology does not match a built-in module additionally use
`jit_m0_device_artifact` and/or `jit_r0_device_artifact`; M0 also records its
validated `chunk32` or `table` schedule through `jit_m0_device_schedule`.
On host builds, those same historical keyword names load host M0/R0 plugins
(including operator-only staged single-layer models without an R1 artifact);
on device builds, they load device operator modules after R1 and before
low-memory admission. Explicit `direct` requires a matching R1 artifact for
two-interaction models and never falls back. Single-layer models have no R1
stage and use the built-in direct executor.
The removed `receiver_factorized` selector is rejected by every retained
evaluator, including the LAMMPS pair style.
The pair style loads prepared whole-module artifacts; only an explicit staged
request (`execution_stage_pipeline staged`) may compile missing stages during
setup on host, CUDA (`sm_<arch>`), and HIP (`gfx<arch>`) builds when
`stage_compile_on_miss yes` is active. `stage_compile_on_miss no` and
`package-only` never invoke a compiler.

`profile capacity` is the default and activates the same qualified M1
recomputation and MH-0 adjoint-reuse bundle as the Python API. Use `profile
speed` for the retained throughput plan. FP32 capacity execution also uses
compact unit-direction geometry, while FP64 retains Cartesian double-precision
geometry. Direct dual-layer execution requires a validated host or device
artifact; single-layer models have no R1 contract and use the built-in direct
executor without an R1 artifact. Incompatible configurations fail during
`pair_coeff` rather than falling back.
Under whole-module execution, optional M0/R0 operator modules require the
matching R1 artifact for that execution space (`jit_host_artifact` on host or
`jit_device_artifact` on device); under `execution_stage_pipeline staged`,
`settings()` also enforces `profile capacity` when M0/R0 operator modules are
supplied. `low_memory yes|no` remains a deprecated alias for `profile
capacity|speed` and never enables fixed workspace.
Bounded fixed-workspace plans are disabled by default. Add
`use_tiled_execution yes` alongside `profile capacity` to permit their
selection when the planner determines that they reduce the graph memory
requirement. The option permits selection and does not force a tiled plan.
Whole-module fixed-workspace plans run under `mpi_message_passing`
(`no_domain_decomposition` refuses whole-module `use_tiled_execution yes`),
whereas CUDA FP32 staged tiled execution (`execution_stage_pipeline staged`
with `use_tiled_execution yes`) runs on one rank under
`no_domain_decomposition` and on two ranks on one GPU under
`mpi_message_passing`.

Single-layer direct MPI evaluates owned receivers and local-plus-ghost sources
without communicating H1 or H1 adjoints. Retained single-layer plans are
backend-independent; fixed-workspace single-layer plans admit
CUDA and HIP in FP32 and FP64. The dual-layer fixed-workspace planner admits
ordinary two-layer standard MACE with CUDA or HIP FP32 or FP64, direct prepared
execution, and a precision-matched generated device artifact with tiled R1
support. It keeps the existing one-forward/one-reverse
H1 communication protocol. Receiver- and edge-sized intermediates are bounded,
while H1 and its adjoint necessarily retain local-plus-ghost feature storage.
MACEField, parameter gradients, and execution observers are excluded from
this tiled MPI plan. Multi-rank HIP remains unqualified. Dual-layer
retained and non-tiled capacity plans keep the same H1 packet ABI.

Multi-rank direct execution with pre-generated Kokkos OpenMP host artifacts is
qualified for FP32 and FP64 standard MACE and MACEField in two-rank periodic
orthogonal and triclinic cells, including the low-memory bundle and ownership
migration. FP32 direct low-memory MACEField is additionally qualified with four
ranks in a `1x2x2` decomposition. Generic MPI execution is qualified for FP32
and FP64 standard MACE and MACEField in two-rank periodic orthogonal and
triclinic cells. CUDA/HIP use the same evaluator phases,
packet ABI, generated R1 sources, and LAMMPS communication hooks. CUDA FP32
standard MACE low-memory execution is qualified with two ranks sharing one GPU
and host-staged MPI in periodic orthogonal and triclinic cells. It is also
qualified on one node with one, two, and four A5000 GPUs, one rank per GPU, and
CUDA-aware NVIDIA HPC-X OpenMPI 4.1.7a1. CUDA FP32 direct low-memory MACEField
is qualified on two A100-80GB GPUs with CUDA-aware OpenMPI 4.1.6, one rank per
GPU, and a `1x1x2` decomposition. The repeated-run gate includes ownership and
topology changes, allocation-free in-capacity graph updates, alias-safe
exceptional growth, and exact-capacity allocation when the advisory memory
estimate leaves no room for optional slack. FP64 CUDA, HIP MPI,
other MPI providers, and cross-node GPU-aware communication remain
qualification targets.

On every direct MACEField topology rebuild, each rank formats one fixed-size
capacity record containing active and planned receiver/feature/edge counts,
the selected low-memory policy, and graph, geometry, result, M0, alias, and
communicated-H1 counters. One `MPI_Gather` sends these records to rank zero,
which logs them in rank order. This avoids relying on non-root standard error,
which some MPI launchers suppress. Active counts are the kernel ranges;
planned counts are allocation high-water marks and must not be interpreted as
additional atoms or edges in the current graph.

When LAMMPS selects its legacy pair callbacks, Symmetrix-XL gathers and stages only
the boundary H1 or H1-adjoint packet. It does not mirror the complete
local-plus-ghost feature tensor. Reusable packet and index buffers avoid
per-swap allocation after their first use. The pair `extract` interface exposes
the cumulative legacy-callback counters `symmetrix_mpi_staged_packet_d2h_bytes`,
`symmetrix_mpi_staged_packet_h2d_bytes`, and
`symmetrix_mpi_staged_index_h2d_bytes` for profiling through the LAMMPS library
API. They remain zero when LAMMPS uses direct device-buffer pair communication,
but zero alone is not a positive transport diagnostic because it also occurs
when no pair communication callback runs.

LAMMPS represents each pair communication count with a signed `int`.
Symmetrix-XL therefore validates the H1 width against a global upper bound on
the atoms in any halo message, derived from the largest rank-local ghost count,
rather than against the complete local-plus-ghost feature tensor. This permits
large interior atom counts while retaining the ABI guard on every actual pack
and unpack callback.

### Hidden-state communication timing

Hidden-state forward and reverse communication runs inside the pair style, so
LAMMPS includes it in `Pair` rather than `Comm`. The pair styles maintain
rank-local cumulative timers for the complete blocking path: packing,
host/device staging, MPI wait, unpacking, and completion at the existing Kokkos
fences. They are exposed as
`symmetrix_mpi_hidden_state_forward_seconds`,
`symmetrix_mpi_hidden_state_reverse_seconds`,
`symmetrix_mpi_hidden_state_seconds`, and corresponding `_calls` counters. The
matching complete pair-style wall time is `symmetrix_pair_seconds`.
The communication timers add no Kokkos fence. Defining
`compute symmetrix/timing` enables bounding fences around the complete Kokkos
pair call so that its device-work denominator is valid; those measurement-only
fences are absent otherwise, and `symmetrix_pair_seconds` is then not populated.

Executable users can request a rank-correlated summary:

```text
compute sxt all symmetrix/timing
timer full
thermo 1000
thermo_style custom step atoms c_sxt c_sxt[1] c_sxt[2] c_sxt[3] c_sxt[10]
thermo_modify colname auto
run 1000
```

The scalar `c_sxt` is `SxH1CommPct`, the hidden-state communication percentage on
the rank with the largest Symmetrix pair time. The first three vector elements
are `SxPair`, `SxNonComm`, and `SxH1Comm` in
`us/atom/pair-evaluation`; element 10 is the max/mean rank imbalance. At or above
50%, hidden-state communication dominates Symmetrix pair evaluation on the
critical rank. The normalization assumes a fixed atom count during the measured
run. This is not a percentage of the complete LAMMPS timestep and is not pure
network latency. See the
[LAMMPS integration guide](../docs/user/lammps.md#see-whether-communication-dominates)
for the complete vector schema and interpretation.

The compute requires exactly one Symmetrix pair instance, including under a
hybrid style. It snapshots counters after the unmeasured setup force evaluation
and reduces only when queried. Do not put it in per-timestep thermo output for a
performance measurement; use one query at the end of a warmed measurement
block. A `run ... every ...` command remains one measurement window. A full new
run setup starts a new window.

### Preparing whole-module artifacts and GPU-aware MPI

LAMMPS does not compile whole-module direct artifacts (unlike staged
execution, which can compile missing stages during `pair_coeff` when
`stage_compile_on_miss yes` is active). Prepare a host artifact in the same
Symmetrix-XL CPU environment before launching whole-module CPU LAMMPS:

```bash
jit_artifact=$(symmetrix_prepare_jit_host_artifact \
    --model srtio3-mace.json \
    --precision float32 \
    --path-only)

lmp -var jit_artifact "$jit_artifact" -in in.mace
```

Use the matching artifact in `in.mace`:

```text
pair_style symmetrix/mace/float32/kk mpi_message_passing streamed_edges direct &
           profile capacity jit_host_artifact ${jit_artifact}
pair_coeff * * srtio3-mace.json Sr Ti O
```

The default host target is optimized for the preparation machine. Use
`--host-target portable` to generate an x86-64-v3 artifact for compatible
deployment machines. Host artifacts still remain model-, precision-, ABI-, and
JIT-generation-specific. The deployment CPU must support the selected native or
x86-64-v3 compiler target.

`--path-only` keeps the legacy R1-only output. For staged MH0 execution,
`--lammps-arguments` prints the complete pair-style fragment instead: the R1
host artifact, the state-free M0 and R0 host plugins prepared through the same
planner and submitted artifact jobs as the device route, and the M0 schedule.
It requires exactly one precision. The pair style loads those host plugins
through the historical `jit_m0_device_artifact`/`jit_r0_device_artifact`
keywords on a host build (and the device modules from the same keywords on a
device build). The generated R0 plugin's identity includes the host JIT
policy's effective target, so the LAMMPS process must resolve the same policy:
export the same `SYMMETRIX_JIT_HOST_TARGET`/`SYMMETRIX_JIT_HOST_FLAGS` used for
preparation (the default native policy matches when neither is set).

When starting from a PyTorch checkpoint, conversion and device preparation can
be performed together on the target GPU:

```bash
symmetrix_extract_mace --model mace-omat-0-medium.model \
    --output srtio3-mace.json \
    --prepare-jit-device-artifact
```

This produces the preferred universal format-v4 JSON. Its compact radial model
is shared across the checkpoint's element domain rather than expanded into
pair-specific spline tables, so the same file can be mapped to different LAMMPS
type compositions without quadratic pair-table growth. The file still contains
the checkpoint's element-indexed learned parameters. Use an explicit element
subset only for a deliberately restricted deployment.

This prepares both FP32 and FP64 artifact sets in one Kokkos runtime session.
Its JSON array labels each result with `precision`, the R1 `artifact_path`, and
the optional low-memory `operator_modules`. For a LAMMPS launch, render one
precision's complete pair-style settings with the dedicated command below.

Prepare a device artifact before launching LAMMPS on the target GPU. FP32 is
the first-class precision:

```bash
jit_arguments=$(symmetrix_prepare_jit_device_artifact \
    --model srtio3-mace.json \
    --precision float32 \
    --lammps-arguments)

lmp -var jit_arguments "$jit_arguments" -in in.mace
```

Use the variable in `in.mace`:

```text
pair_style symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct &
           profile capacity &
           ${jit_arguments}
pair_coeff * * srtio3-mace.json Sr Ti O
```

For FP64, prepare with `--precision float64` and use
`pair_style symmetrix/mace/kk`.

For a model covered by built-in M0 and R0 modules, the rendered fragment
contains only `jit_device_artifact` and
`jit_device_blocks_per_compute_unit`. For other compatible compact models it
also contains the exact M0/R0 artifact paths and M0 schedule required for
low-memory admission. This avoids silently passing only R1 to LAMMPS.

The checked-in M0/R0 topology specializations are frozen compatibility
accelerators. Extending that compile-time specialization mechanism is
deprecated; new compatible topologies should be prepared as RTC operator
modules. Existing built-ins remain selectable and require no extra LAMMPS
arguments during the compatibility period.

For domain decomposition, replace `no_domain_decomposition` with
`mpi_message_passing` and launch LAMMPS with the desired MPI rank count. The
same direct implementation and JIT artifact are used on every rank; this
configuration has the narrow same-node qualification described above. On a
one-GPU CUDA node, request
the device explicitly with `-k on g 1` in addition to the half-neighbor/Newton
package policy above.
The mode can also be a sub-style of `pair_style hybrid/overlay/kk`, including
an overlay with host-side `dispersion/d3`; the pair style's own
`dispersion d3` correction is refused under any hybrid wrapper because it spans
every element pair. Other hybrid wrappers are rejected:
their coefficient mapping can give Symmetrix a type-filtered neighbor list,
while hidden-state communication requires one receiver for every owned atom.
When all GPUs are visible to every rank on a multi-GPU node, pass the visible
device count, for example `-k on g 4`, and normally launch one local MPI rank
per GPU. When the scheduler masks one physical GPU into each rank, as in the
qualified scheduler jobs, each rank sees one logical device and must use `g 1`.

For MH-0 the linked LAMMPS Kokkos runtime selects GPU-aware MPI.
OpenMPI/HPC-X builds are queried through `MPIX_Query_cuda_support()` and
the qualified logs contain no LAMMPS fallback warning. Other MPI providers may
require an explicit `-pk kokkos gpu/aware off` if their device-buffer support is
unknown or fails at runtime. Same-node success does not qualify cross-node
GPUDirect transport. NCCL is available for
[MH-1 and Polar](#mh-1-and-polar-mpi-transport) only.

For `pair_style symmetrix/mace/float32/kk`, prepare with
`--precision float32`. The command emits JSON by default. `--path-only`
retains the legacy R1-only output, while `--lammps-arguments` emits the complete
R1/M0/R0 settings and requires exactly one precision. It constructs only the
native evaluator and loads each cached module once to validate the ABI, model
contract, precision, and active CUDA/HIP target before LAMMPS starts. The
artifacts remain in the content-addressed Symmetrix-XL JIT cache and can be reused
by later runs.
Eight persistent blocks per compute unit is the qualified default and is part
of CUDA artifact validation. If a
`SYMMETRIX_JIT_CUDA_R1_EDGE_BLOCKS_PER_SM` override was used during
preparation, `--lammps-arguments` includes the matching
`jit_device_blocks_per_compute_unit` value. In JSON mode the same value is
available as `persistent_blocks_per_compute_unit`. HIP accepts the setting for
portable input files but validates its launch policy from the artifact
descriptor; the LAMMPS pair style warns when an explicit value differs from that
descriptor. M0 and R0 device modules loaded with `jit_m0_device_artifact` and
`jit_r0_device_artifact` honor the setting on both backends unless their own
keywords set it; the built-in M0 and R0 modules do not use it. Each operator
module keeps its own launch policy: `--lammps-arguments` prints
`jit_m0_device_blocks_per_compute_unit N` and
`jit_r0_device_blocks_per_compute_unit N jit_r0_device_schedule S` from the
prepared modules, and the pair passes them to the M0 and R0 loaders only. The
generated R0 schedule requires its own count (4 for HIP FP32 on gfx1201, 3 for
CUDA FP32, 4 for CUDA FP64), which need not equal R1's. A fragment without
these keywords keeps the common setting for M0 and R0 and the default R0
schedule `receiver-edge16`.

### Building LAMMPS

From a recursive Symmetrix-XL checkout, the standalone build frontend applies the
same detected backend and architecture policy to LAMMPS:

```bash
python tools/symmetrix_build.py lammps \
    --source /path/to/lammps \
    --backend cuda --arch sm120 --cuda-root /usr/local/cuda-13.3 \
    --lammps-package KSPACE --lammps-package EXTRA-PAIR \
    --lammps-cmake-define FFT=FFTW3 \
    --require-gpu-aware-mpi \
    --prefix /path/to/install
```

Use `--backend cpu --cpu-target x86-64-v3`, `--backend cuda --arch sm120`, or
`--backend hip --arch gfx1151` to select an explicit target. A manifest written
by `symmetrix_build.py detect --output target.json` can be replayed with
`--target-manifest target.json`. The tool validates LAMMPS 10 Dec 2025 or
newer, installs the pair sources, creates a fingerprinted build directory,
uses LAMMPS's own Kokkos runtime, and checks that the installed executable
reports both MACE precision pair styles (`symmetrix/mace/kk` and
`symmetrix/mace/float32/kk`; `symmetrix/mace/polar/kk` and
`symmetrix/mace/polar/float32/kk` are also registered). The build identity includes Symmetrix-XL and
LAMMPS source identities, the install prefix, and the selected MPI wrapper and
provider. A matching qualified executable is verified and reused without
reconfiguring its CMake cache. Failed or stale attempts retain their logs and
retry in a fresh directory.

The frontend does not download LAMMPS. `--source` accepts an existing local
LAMMPS source checkout, not a binary-only installation; build and install
outputs remain separate under the fingerprinted build directory and `--prefix`.
Repeat `--lammps-package` to compose Symmetrix with other LAMMPS functionality.
For example, `KSPACE` enables long-range electrostatics and `EXTRA-PAIR`
contains `pair_style dispersion/d3`. Repeat `--lammps-cmake-define NAME=VALUE`
for unmanaged package settings such as `FFT=FFTW3`. Package selections and
extra definitions are validated and fingerprinted, and the installed executable
must report every requested package. The frontend retains control of its
compiler, MPI, Kokkos, architecture, `SYMMETRIX_*`, and `PKG_*` definitions. The
[LAMMPS integration guide](../docs/user/lammps.md) shows how to compose the
installed Symmetrix, long-range electrostatics, and D3 styles at runtime.

`--require-gpu-aware-mpi` implies `--mpi on` and fails before CMake unless a
program compiled by the selected MPI wrapper reports support through
`MPIX_Query_cuda_support()` or `MPIX_Query_rocm_support()`, matching the query
used by LAMMPS. Pass `--mpi-cxx /path/to/mpicxx` for a site-specific wrapper.
The qualification and invocation JSON files record the wrapper, provider, and
positive query. Use ordinary `--mpi on` when host-staged MPI is intentional;
use `--mpi auto` only when falling back to a non-MPI executable is acceptable.

The provider query is build-time evidence, not a cross-node transport test. Run
the installed executable with one MPI rank per GPU in the production module and
scheduler environment. Keep LAMMPS auto-detection enabled and require the log to
contain no `Turning off GPU-aware MPI since it is not detected` warning. Do not
force `-pk kokkos gpu/aware on` as a substitute for that check. See the
[LAMMPS integration guide](../docs/user/lammps.md) for the qualification command
and per-rank GPU visibility rules.

CPU builds require a Fortran compiler and a supported optimized BLAS
implementation because the KokkosKernels BLAS check uses the Fortran ABI. CUDA
and HIP builds use Kokkos Serial for host execution and disable Kokkos OpenMP;
this is the qualified Symmetrix-XL configuration, not a general Kokkos
limitation.

For site module environments and cross-compilation, pass explicit compiler,
toolkit, MPI-wrapper, generator, and architecture options to the build frontend
instead of maintaining separate raw CMake recipes. Use `--dry-run` to inspect
the resolved invocation before starting a build. A dry run performs preflight
checks without creating a build directory and emits one JSON document with the
commands, environment, fingerprint, and provenance.
