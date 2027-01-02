# Python API

This reference is generated from the public source contract and is deliberately
kept independent of a native extension, so documentation can render without a
particular CPU/GPU backend installed.

## Frontend and Backend Selection

- `symmetrix.available_backends()` — returns installed backend descriptors
  without loading native extensions or probing device availability. Use
  `symmetrix backend list` for a usability inventory.
- `symmetrix.load_backend(request=None)` — loads the automatic or named
  backend and permanently binds it for the process.
- `symmetrix.selected_backend()` — returns the bound backend descriptor after
  selection.
- `symmetrix.BackendError` — exception raised when backend selection, loading,
  or switching fails.

Select a backend before loading a calculator or importing any native symbol
re-exported from `symmetrix` (such as `MACEKokkos`, `MACEKokkosFloat`,
`MACENonlinearKokkos`, `CubicSpline*`, `E3Linear*`, `ZBL*`, or `sph_harm*`).

## Symmetrix

```python
Symmetrix(
    model_file, dtype="float32", *,
    streamed_edges="direct", execution_profile="capacity",
    execution_pipeline="whole-module",
    execution_staged=None,
    use_tiled_execution=False,
    low_memory=<compatibility switch>, jit=None,
    kernel_launch_policy="automatic", m1_polynomial_policy="automatic",
    edge_geometry_policy="cartesian-f64-v1",
    neighbor_skin="auto", joined_neighbor_skin=None,
    head=None, alchemical=None,
    polar_electrostatics="auto", polar_pme_mesh=(64, 64, 64),
    polar_pme_order=6, polar_shared_batches=False,
    total_charge=None, total_spin=None, fermi_level=None,
    les_electrostatics="auto", les_pme_mesh=None, les_pme_order=6,
    corrections=None,
    dispersion=False, dispersion_damping="bj", dispersion_xc="pbe",
    dispersion_cutoff=None, dispersion_device=None, metal=False,
    **ase_kwargs,  # also accepts electric_field for MACEField / MACE_Polar
)
```

`Symmetrix` is an ASE calculator supporting standard MACE (MH-0), MACEField,
MACELES, MACE-MH-1 (`MACE_Nonlinear`), and MACE-POLAR-1 (`MACE_Polar`).
Ordinary models expose `energy`, `free_energy`, `energies`, `forces`, and
`stress`; `MACEField` additionally exposes `polarization`, `becs`, and
`polarizability`; `MACELES` adds `les_energy`, `mace_les_energy`, and
`latent_charges`; and `MACE_Polar` adds `dipole`. Every argument after `dtype`
is keyword-only (the retired third positional argument and `use_kokkos` keyword
are rejected explicitly). Model family resolution and evaluator dispatch are
driven by `symmetrix.family_registry` (`mace_family.py`,
`mace_nonlinear_family.py`, `mace_polar_family.py`).

### Core parameters

| Parameter | Default | Description |
|---|---|---|
| `model_file` | required | Path to a compact Symmetrix-XL JSON model (or checkpoint when converter dependencies are installed). |
| `dtype` | `"float32"` | `"float32"` or `"float64"`. JIT artifacts are precision-specific. |
| `execution_pipeline` | `"whole-module"` | `"whole-module"` (native monolith/plugin default) or `"staged"` (per-stage artifacts). Falls back to `SYMMETRIX_EXECUTION_PIPELINE` when omitted. |
| `execution_staged` | `None` | Family-specific staged option mapping (see *Staged options* below). Replaces deprecated `execution_mh0_*`, `execution_mh1_*`, `execution_deterministic`, and `mh1_pipeline_walk` keywords. |
| `streamed_edges` | `"direct"` | `"direct"` (default), `"auto"`, or throughput aliases `"factorized"` / `"direct_streamed"` (which shift default `capacity` to `speed`). Retired `receiver_factorized` and `use_kokkos` are rejected. |
| `execution_profile` | `"capacity"` | `"capacity"` (memory-aware plan selection) or `"speed"` (retained throughput plan). Legacy `low_memory=True\|False` maps to `capacity\|speed`. |
| `use_tiled_execution` | `False` | Enables bounded tiled workspace plans where supported (whole-module CUDA/HIP MH-0, staged host/CUDA MH-0 `foundation-pipeline-v3-tiled`, and staged MH-1 node tiling). |
| `neighbor_skin` / `joined_neighbor_skin` | `"auto"` / `None` | Automatic single-structure skin starts at 0.5 Å. Numeric widths are fixed. The independent joined skin defaults to at least 1.0 Å and must cover the configured starting width. |
| `head` | `None` | Prediction head name for multi-head models (defaults to the JSON's declared default head). |
| `alchemical` | `None` | `dict`, `ElementMixture`, or `AlchemicalConfig` for training-free alchemical message mixing. |
| `corrections` | `None` | Sequence of native dispersion correction objects (`D2Correction`, `D3Correction`, `FourierD3Correction`). |
| `metal` | `False` | Enables Apple Silicon Metal GPU stages (FP32 whole-module; two-layer standard MACE, or the backbone tensor products of `MACE_Polar`). |

`direct` is the only retained routing and requires a contract-bound artifact
for two-interaction models (admitted single-layer models have no R1 stage and
use built-in direct execution with optional M0/R0 operator modules). Missing or
stale artifacts fail closed with a four-way diagnostic (empty cache with
working compiler, no compiler, missing prebuilt artifact, or stale cached
artifact) rather than falling back to a slower algorithm. `mace-torch` is the
reference implementation. `jit` is deprecated and ignored;
`SYMMETRIX_JIT_POLICY` controls specialization policy.

### Staged execution

`execution_pipeline="staged"` dispatches to each family's staged mechanism:

- **`MACE` (one- and two-layer) and two-layer `MACEField`**:
  `staged_mechanism="foundation-cursor"`. Standard `MACE` serves FP32 and
  FP64 on host and CUDA targets (`sm_120` qualified; FP64 matches
  `MACEKokkos<double>` within `rtol=1e-9, atol=1e-10`). `MACEField` serves
  FP32 (two-layer only; one-layer `MACEField` refuses by name). On two-layer
  `MACEField`, staged `polarizability` and `becs` use six-point central finite
  differences at `E ± h e_s` (`h = 1.6e-2`, `_STAGED_RESPONSE_FIELD_STEP`),
  requiring six extra staged evaluations on the prepared graph (`Pipeline`
  sessions publish `polarization` only).
- **`MACELES`**: `staged_mechanism="foundation-in-evaluator"` (FP32 only; FP64
  refuses by name). Installs the MH-0 foundation bundle while LES terms remain
  native.
- **`MACE_Nonlinear` (MH-1) and `MACE_Polar`** use
  `staged_mechanism="mh1-bundle"` on host, CUDA, and qualified HIP `gfx`
  targets. Polar S, M, and L use `polar-mh1-backbone-bundle` with 9, 17,
  and 25 stages respectively. Each interaction needs a `native_tree_stage`
  block in the export. A staged two-interaction `MACE_Nonlinear` calculator
  retains one `Pipeline` session across in-skin
  `calculate()` calls (`PipelineSession.update_geometry`) and retires and
  rebuilds it on out-of-skin motion, atom count/species/cell/periodicity
  changes, bundle/stage generation changes, launch-policy changes, or a
  different calling thread; `close()` releases the session without releasing
  the evaluator. Pass `execution_staged={"pipeline_walk": "python"}` only for
  the per-call reference walk.

The retired `execution_mh1_pipeline` keyword,
`SYMMETRIX_MH1_EXECUTION_PIPELINE`, and `"bundle"` value have no alias.
`calc.execution_pipeline`, `calc.staged_mechanism`, `calc.staged_recipe`,
`calc.staged_stage_variants`, and `calc.staged_target` report the active
staged state.

### Staged tiled execution

`use_tiled_execution=True` separately permits bounded tiled workspace plans
for qualified CUDA FP32 direct capacity execution, and under
`execution_pipeline='staged'` it is the explicit request for the staged
MH-0 tiled plan `foundation-pipeline-v3-tiled` on host and device (equivalent
to `execution_staged={"tile_mode": "tile-v3"}`). It defaults to `False`, does
not force the whole-module planner to select a tiled plan, and is refused by
name where no tiled plan is served; passing `use_tiled_execution=True` beside
an explicit `tile_mode="untiled"` or `tile_mode="tile-v4"` raises `ValueError`.

For memory-bounded spatial-tile streaming whose neural activations stay
$O(B)$ independent of total atom count $N$, pass
`execution_staged={"tile_mode": "tile-v4"}` (optionally with `"tile_atoms": B`
or `"memory_budget_bytes": M`) under `execution_pipeline="staged"`. `tile-v4`
adapts the spatial-tile halo and barrier-partitioned rematerialization
strategy of ERStream — Xiaoyun Yu, Yicheng Chen, and Peichen Zhong, *"Scaling
charge-aware machine learning molecular dynamics through memory-bounded GPU
streaming"*, arXiv:2611.37665 — onto Symmetrix-XL's native Kokkos staged
execution engine:

- **Shared algorithmic foundation with ERStream (arXiv:2611.37665)**:
  Morton-ordered spatial partitioning of owned atoms into compact tiles of $B$
  atoms, self-contained $T$-shell periodic halo subgraphs ($T \in \{1, 2, 3\}$)
  with exact lattice translations so site energies, forces, and virial/stress
  match whole-graph evaluation without truncating interactions, and
  barrier-partitioned two-pass rematerialization across global electrostatic
  solves (`MACELES`, `MACE_Polar`).
- **Symmetrix-XL native differences**: executes over Symmetrix-XL's native
  Kokkos staged bundles (host `.so`, CUDA NVRTC, HIP hipRTC) with segmented
  species-sorted prefix windowing, single-pass short-range forward+reverse
  tiles with intra-tile adjoint reuse (`reuse-adjoints-v1` on standard
  `MACE`, `MACEField`, and two-layer alchemical), in-tile central field
  differences for `MACEField` `polarizability` and `becs`, lazy per-tile
  virtual expansion for two-layer alchemical message mixing
  (`AlchemicalConfig` and `ElementMixture`, including `MACEField` +
  alchemical), persistent high-water tile workspaces, Kokkos device-resident
  spatial neighbor search on CUDA/HIP (`SYMMETRIX_TILE_V4_SPATIAL_SEARCH=auto|device|host`,
  defaulting to `device` on GPU builds with zero edge H2D/D2H round-trips),
  single-tile Verlet-skin geometry refresh, and device-resident multi-tile
  Verlet-skin caching with balanced periodic bisection and inactive halo
  receiver pruning when `neighbor_skin > 0` on MH-0. Pairwise Born effective
  charge ($\mathbf{Z}^*_{\text{pair}}$) contractions and multi-GPU NCCL tile
  distribution are not part of `tile-v4`.
- **Plan IDs**: `foundation-pipeline-v4-tiled` (MH-0 `MACE` 1L/2L,
  `MACEField` 2L, two-layer alchemical `MACE`/`MACEField`, and `MACELES` 2L),
  `mh1-pipeline-v4-tiled` (`MACE_Nonlinear`), and `polar-pipeline-v4-tiled`
  (`MACE_Polar` S/M/L).

On staged `MACE_Nonlinear` and `MACE_Polar`, `use_tiled_execution=True` selects the native
MH1 node grid (`tile_mode="tiled"`). Pass `execution_staged={"tile_rows": 128}` to pin a row
count. Zero selects automatically. The forward and reverse share one grid.
The flag conflicts with an explicit `tile_mode="untiled"` or
`tile_mode="tile-v4"` and the Python reference walk. Combining `tile_rows`
with `tile_mode="tile-v4"`, or `tile_atoms`/`memory_budget_bytes` with
`tile_mode="untiled"` or `tile_mode="tiled"`, raises `ValueError`. The third
layer retains its interlayer product adjoint
across tiles until the second layer has consumed it.
Polar uses the legacy layer-zero kernels for tiles. Node-grid tiling limits
node-program scratch while the graph, retained features, Polar update state,
and FFT grids remain global to the evaluation; `tile_mode="tile-v4"` instead
streams self-contained $T$-shell spatial tiles so heavy backbone state stays
$O(B)$. For two-layer MH1, `Pipeline`
also accepts the flag with `staged={"tile_rows": 128}`. Foundation cursors
use the calculator's fixed-workspace plan instead.

On foundation-cursor models, `Symmetrix(model, execution_pipeline="staged",
streamed_edges="direct", execution_profile="capacity",
use_tiled_execution=True)` selects `foundation-pipeline-v3-tiled` on host and
CUDA for one- and two-layer field-free standard `MACE` (including two-layer
`alchemical=` in FP32 and FP64), pinning `state_policy` to
`"full-retention-v1"`.

- **Refusals**: field coupling (`MACEField`), `MACELES`, single-layer
  alchemical weights, `MACE_Nonlinear` / `MACE_Polar` (which use MH-1 node
  tiling instead), execution parameter gradients, execution observers,
  explicit adjoint reuse (`foundation-pipeline-v3-tiled requires
  full-retention-v1`), tile sizes other than
  `single_layer_workspace_receiver_limit`, and
  `execution_staged={"deterministic": True}`.
- **Two-layer walk**: runs three tile passes separated by
  `Dual-layer tiled walk H1 boundary` and
  `Dual-layer tiled walk H1 adjoint boundary`, with `stage_launch_count ==
  12*tiles` and `launch_count == 20*tiles + 1`.
- **Workspace accounting**: `evaluator.foundation_pipeline_report` reports
  `workspace_estimate_bytes` and `measured_workspace_bytes` (exact agreement
  at the tile limit), `workspace_nodes`, `workspace_edges`,
  `workspace_rows_high_water`, and `workspace_edges_high_water`. Graph-sized
  terms are receiver/species offsets, the four density rows (dots and
  inverses), row/node maps, and (for two layers) whole-graph `h1`, `h1_adj`,
  and the readout skip-seed carry. Allocated `workspace_bytes` exceeds
  `logical_workspace_bytes` by 32 B per candidate edge (the cursor's geometry
  staging).
- **Determinism**: No session exercises the deterministic kernels under a tile
  window (windowed folds accumulate through atomics), and the calculator
  refuses `execution_staged={"deterministic": True}` with any fixed-workspace
  tiled plan.
- **Whole-module tiled plans**: `mh0-single-layer-tiled-v1`,
  `mh0-dual-layer-tiled-v1`, and `mh0-direct-capacity-y-only` require
  `execution_pipeline="whole-module"`.

### Reproducibility (`deterministic`)

`execution_staged={"deterministic": True}` (default `False`) requires
`execution_pipeline="staged"` and overlays the `deterministic` variant on
every reverse radial stage (`r0_reverse`, plus `r1_reverse` for two-layer
models) alongside the ordered finalize and ordered stress fold. This yields
bitwise-repeatable energy, forces, and stress across repeated evaluations on
the same graph and target (host and CUDA `sm_120`, one- and two-layer
standard `MACE` in FP32 and FP64, including two-layer alchemical weights).

No `SYMMETRIX_*` environment variable selects it. Refusals (spelling
`execution_deterministic` in error messages) reject whole-module execution,
MH-1 (`MACE_Nonlinear`, `MACE_Polar`), `MACEField`, `MACELES`, tiled plans
(`use_tiled_execution=True` or fixed-workspace `_debug_execution_plan`), and
multi-rank staged distributed walks. The R0 deterministic body specializes
hidden widths 32 and 64 only; unsupported widths or device precisions (such as
FP64 on HIP) fail by name in the stage renderer or precision check. Both
parameter-gradient replay modes (`host` and `kokkos`) are already fixed-order
and are unaffected by the switch.

### Evaluator observers and parameter gradients

- **Execution observer**: `evaluator._set_factorized_observer(enabled,
  max_bytes=256*1024*1024)` is admitted on whole-module direct and staged
  MH-0 `MACE` / `MACEField` routes (refused by `MACELES` and staged tiled
  plans). On staged routes, `evaluator.foundation_pipeline_observer` (also
  published as `results["factorized_observer"]`) exposes `{"shape", "ready",
  "bytes", "array"}` for retained slabs (`phi0`, `a0`, `m0`, `h1`, `phi1`,
  `a1`, `m1` and their adjoints) in l-major row-sorted order; any unretained
  field or field exceeding `max_bytes` is published with `ready=False` and an
  empty `array`. Enabling the observer pins `full-retention-v1` (conflicting
  with an explicit `execution_staged={"state_policy": "reuse-adjoints-v1"}`,
  which is refused by name) and keeps the host neighbor builder.
- **Parameter gradients**:
  `evaluator.set_execution_parameter_gradients(enabled,
  max_bytes=256*1024*1024)` is admitted on whole-module direct and staged MH-0
  `MACE` / `MACEField` routes (refused by `MACELES`, staged tiled plans, and
  distributed staged walks — the latter raising `"Foundation pipeline parameter
  gradients are not gathered across ranks on a distributed staged walk."`). It
  publishes `H0_weights`, `A0_weights.l*`, `A1_weights.l*`,
  `compact_radial.R0.weights.*`, and `compact_radial.R1.weights.*` (excluding
  density-network families `compact_radial.A0/A1.weights.*`; single-layer
  staged models serve `H0`, `A0`, and `R0`, whereas whole-module refuses models
  without an `R1` compact network) via
  `evaluator.execution_parameter_gradients()` and
  `evaluator.execution_parameter_gradient_group(name)` under schema
  `symmetrix.execution.parameter-gradients` v1 (`dtype=float64`,
  `parameterization="staged-table-fold-v1"`). Enabling gradients pins
  `full-retention-v1` (refusing explicit `reuse-adjoints-v1` by name) and uses
  the host neighbor builder.
- **Replay mode**: `evaluator.set_execution_parameter_gradient_replay("host" |
  "kokkos")` (read via `evaluator.execution_parameter_gradient_replay`,
  default `"host"`) selects either the reference host replay or the
  fixed-order two-phase Kokkos reduce (16-edge chunks, bitwise repeatable,
  within `rtol=1e-10` of `host`, and dramatically lower host-memory footprint
  and per-atom cost on large cells). `max_bytes` bounds host bytes only.
- **Single-layer ghost-feature graphs**: on staged one-layer `MACE`,
  `_prepare_factorized_graph` accepts keyword-only `num_receivers`,
  `receiver_feature_indices`, and `feature_types` (`num_feature_nodes >=
  num_receivers`), setting `foundation_pipeline_report["distributed_shape"] ==
  "single_layer_ghost_features"` and resolving state policy to
  `full-retention-v1`.

### Additive dispersion corrections

```python
D2Correction(functional="pbe", cutoff=40 * ase.units.Bohr, skin=0.5)
D3Correction(
    functional="pbe", damping="bj",
    cutoff=40 * ase.units.Bohr, coordination_cutoff=40 * ase.units.Bohr,
    skin=0.5,
)
FourierD3Correction(
    functional="pbe",
    coordination_cutoff=40.0 * ase.units.Bohr,
    skin=0.5,
    mesh=None, mesh_spacing=None,
    spline_order=4, decomposition_tolerance=1e-4,
    rank_cap=None, chunk_size=512,
)
```

Pass one immutable configuration in `corrections=[...]` to add native DFT-D2,
two-body DFT-D3 (`damping` in `{"zero", "bj", "zerom", "bjm"}`), or
fully-periodic reciprocal `FourierD3Correction` (fixed BJ damping, default
`mesh_spacing=1.0` Å when neither `mesh_spacing` nor `mesh` is supplied,
provider-gated KokkosFFT with no real-space D3 fallback). All lengths are in
Å; all three contribute `energy`, `free_energy`, per-atom `energies`,
`forces`, and ASE Voigt `stress` on the loaded Kokkos backend with no PyTorch
or `torch-dftd` dependency.

Legacy `dispersion=True` (with `dispersion_damping`, `dispersion_xc`,
`dispersion_cutoff`, `dispersion_device`) is deprecated (`FutureWarning`),
maps to one `D3Correction`, and cannot be combined with `corrections`. See
{doc}`/user/dispersion_corrections`.

### MACE Polar (`MACE_Polar`) and `MACELES` electrostatics

MACE Polar uses a dedicated native whole-model evaluator sharing the neutral
backbone engine (not `MACENonlinearKokkos`). Graph inputs are `total_charge`,
`total_spin`, `fermi_level`, and `electric_field`; public outputs are
`energy`, `free_energy`, `forces`, `stress`, and `dipole`. Explicit Polar-only
options are rejected for other families.

- `polar_electrostatics="auto"` selects exact real space for fully
  non-periodic cells and direct reciprocal space for periodic cells (or
  automatic PME at the 40 million atom-mode threshold for fully periodic
  cells on supported builds). Explicit `"realspace"`, `"periodic"`, `"direct_reciprocal"`,
  and `"pme"` are accepted; `"pme"` uses `polar_pme_mesh` (default
  `(64, 64, 64)`) and `polar_pme_order` (default `6`) on OpenMP, CUDA, or HIP
  builds with an FFT provider for fully 3D-periodic cells. Single-rank Polar
  PME (whole-module, untiled staged, and `tile-v4`) defaults to lane-chunked
  transforms (`max(source_components, receiver_components)` lanes with
  zero-allocation cell-strain reductions), while distributed multi-rank PME
  attaches a monolithic collective workspace. Read the selected solver from
  `polar_electrostatics_diagnostics["resolved_solver"]`.
- Polar S, M, and L models also support `execution_pipeline="staged"` and
  multi-structure batches. Evaluating exported JSON is native and does not
  require Python/PyTorch; the same transaction powers
  `symmetrix/mace/polar[/float32]/kk` in LAMMPS.
- For `MACELES`, `les_electrostatics` (`{"auto", "explicit_sum", "pme"}`, default
  `"auto"`), `les_pme_mesh` (`None` for automatic 7-smooth Nyquist-safe sizing or
  a 3-tuple of positive ints), and `les_pme_order` (`2..6`, default `6`) control
  the periodic reciprocal solver across `whole-module`, untiled `staged`, and
  `tile-v4` routes (and are rejected on non-`MACELES` models). `"auto"` switches
  fully periodic cells to `"pme"` at the 2 million analytic atom-mode threshold
  when an FFT provider is compiled in, and `calculator.les_diagnostics` reports
  `requested_solver`, `resolved_solver`, `solver_reason`, `pme_mesh`, and
  `pme_order`. See {doc}`/mace_les` for details.

### Neighbor graphs and `sm_80` FP16x3 GEMM

The default `neighbor_skin="auto"` adjusts single-structure, untiled staged
MH-0 MACE and MACELES calculations without alchemical weights. Other routes
use a fixed 0.5 Å. Tuning starts at 0.5 Å. When a list needs replacing,
the calculator increases the width by 0.5 Å if the list served 2–16
evaluations. It decreases the width by 0.5 Å if the list served only one
evaluation or at least 64. Otherwise it keeps the width unchanged. Widths
stay between 0.5 and 1.5 Å. The old width governs the full displacement
and cell deformation check. A wider list increases storage and candidate screening
work even when the model compacts active edges. The physical cutoff stays
fixed. Set a number to pin the width, including zero to disable reuse.

After evaluation, `calc.neighbor_diagnostics` reports the current `skin` in Å,
`adaptive`, `builds`, `candidate_edges` and `backend` for these single-structure
routes. `calc.neighbor_skin` holds the configured starting value. Standalone
`Pipeline` sessions and source-keyed joined caches keep their own settings.

For single structures with `neighbor_skin > 0`, fully periodic `direct` Kokkos evaluations can build
and retain the candidate neighbor graph natively on CUDA/HIP:

- `SYMMETRIX_NEIGHBOR_BACKEND=automatic` (default): uses the host builder on
  CPU/Serial/OpenMP. For fully periodic cells with a positive neighbor skin,
  the CUDA/HIP threshold for whole-module direct is 512 atoms. Staged
  two-layer `MACE` uses Kokkos from one atom on CUDA and HIP. Staged Polar
  uses the one-atom threshold on CUDA and 512 atoms on HIP. Untiled staged
  MACELES uses 128 atoms on CUDA and 512 on HIP, including residual models whose
  whole-module schedule would require the host builder.
- `SYMMETRIX_NEIGHBOR_BACKEND=host|kokkos`: pins either builder. Explicit
  `kokkos` is refused by name when `neighbor_skin == 0`, on non-periodic cells,
  or on staged one-layer `MACE` and `MACEField` (which keep the stateful
  execution profile); evaluators with observers or parameter gradients enabled
  use the host builder.
- `Pipeline.prepare` defaults to `neighbor_backend="host"`.
  `PipelineSession.evaluate` defaults to `"automatic"`. A
  `PolarPipelineSession` keeps the backend selected at preparation.
- Host graph construction lives in `symmetrix.neighbor_graph` and uses
  `matscipy` when `symmetrix-xl[neighbors]` is installed (falling back to ASE).
  Inspect `calc.neighbor_graph_backend` for the active builder.

`SYMMETRIX_STAGED_FUSED_FP16_GEMM=1|true|on` (or `0|false|off` to disable)
enables fused 3×FP16 whole-product GEMMs for FP32 MH-0 staged execution on
CUDA `sm_80` (A100). Operands and weights are range-checked (`< 65504`,
finite); out-of-range operands raise a named error so the caller can retry in
FP32. Refused on CPU, HIP, and non-`sm_80` CUDA devices.
`evaluator.foundation_pipeline_report` (a read-only `dict` property) records
`fused_fp16_gemm_mode`, `fused_fp16_gemm_served`, and fallback counters.

### Multi-structure batch evaluation

Two public entry points in `symmetrix.batch` share one strict admission and
evaluate a sequence of `ase.Atoms` as one joined, disconnected neighbor graph
before splitting the results back per structure:

- `Symmetrix.evaluate_batch(structures, properties=("energy", "forces"))` (and
  module function `symmetrix.batch.evaluate_batch(calculator, structures, ...)`):
  one-shot batch evaluation returning an index-aligned `list` of `dict`.
- `symmetrix.JoinedBatchEvaluator(calculator, *, native_atoms=None, neighbor_cache_size=64)`:
  persistent evaluator that keeps per-trajectory neighbor caches and the
  prepared joined graph across calls (see also
  `symmetrix.batch.uses_ase_neighbor_list()`). Each trajectory carries a
  `symmetrix.JoinedBatchSource` token in `Atoms.info[JOINED_BATCH_SOURCE_KEY]`
  (literal `"atombatch_source"`, preserving the `atombatch` 0.1.x compatibility
  contract). `native_atoms` optionally routes structures at or above that atom
  count through `calculator.calculate()`.

Without corrections, each returned dict carries `energy` (the FP64 sum of that structure's node
energies, plus the polar long-range energy for `MACE_Polar`), `free_energy`
(the same float), `energies` (per-atom, shape `(n,)`, for non-polar families),
and `forces` (shape `(n, 3)`); `stress` (ASE Voigt 6) is present only when
`"stress"` is requested. Supported `properties` are `"energy"`, `"forces"`,
`"stress"`, `"polarization"` (`MACEField`), `"latent_charges"` (`MACELES`),
and `"dipole"` (`MACE_Polar`); at least one property is required, and
second-order field responses (`"polarizability"`, `"becs"`) or mismatched
family properties refuse by name. Caller `Atoms` are never mutated and never
retain batch state. An empty sequence returns `[]`; fewer than two structures
in the joined set refuses by name rather than silently switching routes.

Admitted routes are:

- Whole-module direct (`execution_pipeline="whole-module"`,
  `streamed_edges="direct"`) for standard `MACE` (MH-0), `MACE_Nonlinear`
  (MH-1), `MACEField`, `MACELES`, and `MACE_Polar` in `float32` or `float64`:
  combines trajectory candidate graphs into one prepared segment group and
  streams positions on the device.
- Staged foundation (`execution_pipeline="staged"`, `staged_mechanism="foundation-cursor"`)
  for `MACE` (MH-0) in `float32` or `float64` (where admitted) and `MACEField`
  in `float32`: prepares the joined segment geometry once per candidate
  topology, streams positions (and updates segment cells in place under cell
  strain) on the selected execution space, runs one retained foundation cursor,
  and reduces per-structure forces, stress, and (for `MACEField`) `polarization`
  natively without downloading compact edge arrays.
  For direct fixed-weight two-layer `MACE` with positive `neighbor_skin`,
  the automatic CUDA and HIP path builds the candidate graph with Kokkos
  across the batch. Cells and PBC are independent, including open axes.
  Use `SYMMETRIX_NEIGHBOR_BACKEND=host` for per-structure host lists.
- Staged MH-1 (`execution_pipeline="staged"`, `staged_mechanism="mh1-bundle"`)
  for `MACE_Nonlinear` in `float32` or `float64` where admitted. The native
  walk (`execution_staged={"pipeline_walk": "native"}`) requires an untiled
  plan and uses one cursor over host-built candidate lists. Set
  `SYMMETRIX_NEIGHBOR_BACKEND` to `host` or leave it at `automatic`. Each
  segment supplies its own periodic images and cell. In-skin motion reuses
  the cursor and a cell change refreshes reference edge vectors. The native
  stress reduction uses each structure's compact receiver rows and volume.
- Staged `MACELES` (`execution_pipeline="staged"`,
  `staged_mechanism="foundation-in-evaluator"`) in `float32`: joins the MH-0
  short-range backbone and latent-charge readouts into one staged pass while
  evaluating each segment's LES monopole term on its own cell and PBC,
  publishing `les_energy`, `mace_les_energy`, and `latent_charges`.
- `MACE_Polar` (`execution_pipeline="whole-module"` or untiled
  `execution_pipeline="staged"` with `staged_mechanism="mh1-bundle"`): shares
  one joined MH-1 backbone forward and reverse pass across all structures while
  preserving each segment's `total_charge`, `total_spin`, `fermi_level`,
  and `electric_field` and publishing `dipole` when requested. With explicit
  `polar_electrostatics="pme"`, up to four fully periodic segments share one
  particle-mesh FFT batch at the configured mesh dimensions, spline order,
  and precision. Each segment retains its own cell geometry, reciprocal
  vectors, mesh amplitudes and energy/force/stress reductions. Other solver
  requests evaluate the Polar delta chain per segment by default. With
  `polar_shared_batches=True`, consecutive segments that have the same PBC
  pattern and resolve the same direct-reciprocal or real-space solver share
  one evaluation, up to a fixed number of atom-mode (or atom-atom) pairs.
  Batches of small cells run much faster on GPUs, and results differ from
  separate evaluation by rounding. Segments for which `auto` selects PME are
  still evaluated one at a time.

`joined_neighbor_skin=None` uses at least 1 Angstrom of topology reserve for
source-keyed trajectories while leaving ordinary single-structure calculations
at `neighbor_skin`; an explicit value must be at least `neighbor_skin`.

With `corrections=[D3Correction()]`, joined structures share one native D3
evaluation. Each system has its own neighbors, cell and stress volume.
The joined path rebuilds its packed correction graph when evaluating a batch.
Single structures, corrections such as D2 and FourierD3, and periodic
systems requiring the native periodic graph builder use scalar evaluation.
Both routes return the same additive fields for the
same request, regardless of `native_atoms`. The default request returns
`energy`, `free_energy` (equal to the corrected energy), and `forces`.
An energy-only request returns both energy fields. A forces-only request
returns just `forces`. Request `stress` to include corrected stress. Family-specific
outputs follow the same rules as without corrections. The batch API omits
per-atom `energies` because it only applies the energy correction to the total.

Every other route refuses by name with a `ValueError`: the staged MH-1
Python reference walk or an explicit Kokkos neighbor request on staged MH-1,
unmatched staged mechanisms, non-direct execution modes,
second-order field responses (`polarizability`, `becs`), mismatched family
properties, `MACE_Polar` without configured polar deltas, mixed-axis PBC on
`MACELES`, fixed-workspace tiled plans
(`use_tiled_execution=True`), missing evaluator batch surfaces, per-structure
`atoms.info` keys (`total_charge`, `total_spin`, `electric_field`) on non-polar
families, stress without a 3D cell, unsupported atomic numbers, and
non-invertible cells on the plain whole-module arm or periodic zero lattice vectors
on the staged or alchemical arms.

Downstream batch schedulers such as `atombatch` 0.1.x remain compatible through
the `"atombatch_source"` key and shared neighbor helpers; Symmetrix never
imports `atombatch`.

Both frontends build their host graph through one neutral builder,
`symmetrix/source/symmetrix/neighbor_graph.py`, so the matscipy fast path, the
32-bit cardinality guard, the receiver-major edge order, and the skin-reuse
rule cannot differ between families. Its graph is byte-identical for identical
inputs. Install `symmetrix-xl[neighbors]` to enable the matscipy provider. The
standard installation retains the ASE provider as a correct fallback, but its
graph construction can be substantially slower for large or long-cutoff
systems. Matscipy accepts any finite, invertible cell and honours periodicity
axis by axis, including vacuum-padded slabs and finite non-periodic boxes.

### Diagnostics and runtime attributes

Useful properties, attributes, and methods on `Symmetrix` include:

- **Execution & JIT (read-only)**: `execution_plan`, `execution_pipeline`,
  `staged_mechanism`, `staged_recipe`, `staged_stage_variants`,
  `staged_target`, `staged_selection_reason`, `mh1_node_state_policy_resolved`,
  `mh1_node_state_policy_effective`, `jit_status`, `jit_reason`, `jit_origin`,
  `jit_cache_key`, `jit_artifact_id`, `jit_artifact_path`, `jit_variant_id`,
  `jit_operator_modules`, `r0_diagnostics`,
  `kernel_launch_profile_diagnostics`, `size_regime_state`,
  `low_memory_policy`, `neighbor_graph_backend`.
- **Model & inputs**: read-only `head`, `available_heads`, `alchemical`,
  `polar_electrostatics_diagnostics`; read-write properties `electric_field`,
  `total_charge`, `total_spin`, `fermi_level`, `polar_electrostatics`,
  `polar_pme_mesh`, `polar_pme_order`, `polar_shared_batches`.
- **Post-evaluation diagnostics** (populated after the first `calculate()`):
  `correction_diagnostics`, `les_diagnostics`.
- **Apple Metal**: read-only `metal_status`, `metal_device`, `metal_stages`,
  and method `metal_statistics()`.

`execution_plan` reports the native selection for the prepared graph:
requested algorithm and profile, selection source and reason, advisory memory
budget, candidate list (in declaration order, or one implicit candidate for
families without a candidate space), and per-operator tier bindings
(`binding_report_version`, `bindings`). Version `0` with an empty list
indicates the pre-binding state before prepared direct execution is active.


### Calculator timing

Call `calc.start_calculation_timing(idle_warning_threshold_ms=0.5)` to start
a fresh window for one `Symmetrix` instance. Timing is off by default.
The optional threshold is a positive finite number of milliseconds. The
`symmetrix.calculator` logger warns once per window, on the first gap strictly
above the threshold. Calling `start_calculation_timing()` without a threshold
records timings silently.

`calc.calculation_timing_report()` returns a snapshot while recording.
`calc.stop_calculation_timing()` returns the final snapshot and disables
recording. Both return `None` when recording is off.

| Field | Meaning |
|---|---|
| `calls`, `gaps` | Successful `calculate()` calls and measured intervals between consecutive calls. ASE cache hits do not count as calls. |
| `total_calculation_ms`, `last_calculation_ms` | Total and most recent evaluation wall time, including corrections. |
| `total_idle_ms`, `last_idle_ms`, `max_idle_ms` | Total, most recent and longest time between evaluations. The first call has no preceding gap. |
| `idle_fraction` | Total gap time divided by total evaluation plus gap time, or zero before any time has accumulated. |
| `idle_warning_threshold_ms`, `gaps_over_threshold` | Configured threshold and count of gaps above it. Silent recording reports `None` and zero. |

The clock measures elapsed host time without extra device synchronization.
The first call after `close()` or a failed evaluation starts a new interval
within the same window. The report excludes time before the first call and
after the last call. Missing last or maximum samples are `None`.

### ASE batch snapshots and relaxation

`symmetrix.singlepoint_batch(calculator, structures, *, properties=("energy", "forces"), batch_size=None)`
returns a list of ASE `Atoms` copies with a `SinglePointCalculator` on each.
Request any combination of `energy`, `forces` and `stress`. The output order
matches the input, with the original index in `atoms.info["input_index"]`.

`symmetrix.relax_batch(calculator, structures, *, optimizer="fire", variable_cell=False, fmax=0.05, steps=200, batch_size=None)`
uses independent ASE FIRE or LBFGS optimizers with joined model evaluations.
The final snapshots include energy, forces and, for variable cells, stress.
Each structure stops independently at the tolerance or step limit. The
`steps`, `converged`, `max_force` and `max_gradient` fields in `atoms.info`
describe the final geometry. With `variable_cell=True`, ASE's
`FrechetCellFilter` includes the cell gradient in the stopping criterion.
Use `steps=0` to evaluate the starting geometries.

Both functions accept one `Atoms` or an iterable of structures. A positive
`batch_size` bounds the number of structures evaluated together. Groups run
sequentially and a single remaining structure uses the ordinary calculator.
The default evaluates the entire collection together. See
{doc}`/user/batch_relaxation` for an example.

### In-flight relaxation with TorchSim

Install the optional `torch-sim-atomistic==0.7.0` package alongside
Symmetrix-XL. On CUDA, use a CUDA-enabled PyTorch installation with the same
visible device as the selected Symmetrix backend. Select
`SYMMETRIX_BACKEND=cuda13-sm120` (for example, on an RTX 5090) or
`SYMMETRIX_BACKEND=cpu` before starting Python.

`symmetrix.torchsim` provides an adapter for models admitted by the public
batch-evaluation API and an in-flight scheduler for independent
FIRE relaxations. Supply nonempty, unconstrained structures and either a model
JSON (staged FP32 defaults) or a configured `Symmetrix` calculator. The
configured calculator retains its family, route, precision, head, field and
alchemical settings. See {doc}`/user/batch_relaxation` for a command-line
example and installation steps.

```python
from ase.io import read, write
from symmetrix.torchsim import TorchSimModel, relax

cells = read("input.extxyz", index=":")
with TorchSimModel("model.json", cells, skin=0.5) as model:
    relaxed = relax(
        model, cells, fmax=0.05, steps=200, max_active=32, max_atoms=3200
    )
write("relaxed.extxyz", relaxed)
```

For variable-cell FIRE, construct `TorchSimModel("model.json", cells,
variable_cell=True)` and call `relax` as above. This selects the host bridge
and TorchSim's Fréchet cell filter. Use fully periodic cells with positive
volume. The model returns stress tensors of shape `(n_systems, 3, 3)` in
eV/Å³. Each snapshot contains the final cell, ASE Voigt stress, and
`atoms.info["max_gradient"]`, the largest row norm across the transformed
atomic forces and the three cell-force rows. This value controls convergence
while `max_force` reports the largest physical atomic force. For a custom
stress-capable TorchSim model, use `relax(model, cells, variable_cell=True)`.

The scheduler initializes an active batch, completes trajectories whose
maximum atomic force is below `fmax` (eV/Å) or whose individual `steps` limit
has been reached, and refills vacancies from the queue. Surviving trajectories
retain their FIRE velocities, adaptive timestep and mixing state when the
batch membership changes. `max_active` bounds the number of systems and
`max_atoms` optionally bounds their combined atom count. Choose these limits
for your workload and available memory. Systems may have different atom
counts, compositions and fixed cells, subject to batch-route admission. Each
system must fit the atom budget on its own. A final singleton can run through
the same interface. The result is a list of ASE snapshots in input order with
single-point energies and forces, plus the `input_index`, `steps`, `max_force`
and `converged` fields in `Atoms.info`. `steps=0` evaluates initial
configurations only.

The adapter selects a bridge with `bridge="auto"` by default. Standard
staged FP32 MH-0 with fully periodic, positive-volume cells on CPU or CUDA
can use the native fixed-cell simulation evaluator when TorchSim runs on the
same device. Admitted routes outside those requirements use
`JoinedBatchEvaluator` through the host bridge. The `bridge` attribute reports
the selected bridge. Pass `bridge="native"` to require the native evaluator
or `bridge="host"` to explicitly use host staging. Route-admission and runtime
errors propagate to the caller.

On CPU or CUDA, the native tensor bridge copies packed positions and
energy/force results between PyTorch-owned tensors and
the native evaluator in their shared memory space. The CUDA path keeps FIRE
state and those arrays on the device, with a full-device PyTorch
synchronization before native work and a native execution-space fence before
returning results.
TorchSim uses FP64 optimizer state by default (`dtype=torch.float32` can
select FP32). The potential uses the calculator's precision. The optional
`device` selects the TorchSim optimizer device; by default it follows the
loaded Symmetrix backend when available in PyTorch. For the host bridge on
CUDA, coordinates and
energy/force results pass through host ASE/NumPy arrays each call while
FIRE state remains on the optimizer's device. Per-trajectory source tokens
preserve neighbor-cache identities across compaction and refill.

Python manages the queue, reads trajectory identities, layout-validation
status and per-system convergence data, and creates the final ASE snapshots.
Initial structures and fixed-cell metadata come from the host. On the native
bridge, a change in batch membership prepares a fresh native packing with the
retained model evaluator and stable trajectory IDs, rebuilding the active
neighbor graphs. Within an unchanged packing, native skin checks and
neighbor-list rebuilds follow the evolving positions, with synchronized
scalar status and edge-count reductions. The optimizer supplies current
coordinates on the device after a repack. On the host bridge, trajectory
source tokens permit reuse of per-system graphs even as batch membership
changes. Singleton requests use the ordinary calculator. Variable-cell
evaluations also transfer the current lattice and stress through the host
bridge. An explicit `bridge="native"` requires fixed cells.

The underlying `symmetrix.simulation.SimulationBatch` also exposes a
synchronous tensor interface for custom fixed-cell drivers:

- `tensor_device` gives the native device string for creating tensors.
- `evaluate_tensors(positions)` accepts a contiguous floating-point PyTorch
  tensor of shape `(total_atoms, 3)` in the declared system and atom order.
  Use `torch.float32` or `torch.float64`, on the exact native device, with
  gradients disabled. It returns independent PyTorch energy and force
  tensors of shapes `(systems,)` and `(total_atoms, 3)` in the input dtype.
  DLPack exchanges ownership-safe tensor descriptors during the synchronized
  native call. The returned arrays can outlive subsequent batch evaluations.
- `repack(structures, ids=ids)` changes the packing and invalidates the graph,
  retaining the loaded evaluator. Supply unique nonnegative integer IDs and
  pass the current coordinates to the next tensor evaluation. After a failed
  native graph preparation or stage, repack before retrying.

Use a model or batch instance exclusively within one driver at a time, on
the thread that created it. For a preconfigured calculator, the adapter
preserves its neighbor skins by default. An explicit `skin` argument must
match the configured joined skin. With a model path, the native bridge
tunes each system from 0.5 Å by default. The host bridge keeps 0.5 Å.
Pass a numeric `skin` to pin the width on either bridge.

### Radial table caching

MH0 compact radial and MH1 pair-spline evaluators retain prepared element-pair
tables and assembled tables in memory. The caches belong to the evaluator and
its staged calculator session. MH0 element-pair keys are symmetric and MH1
pair keys are directed. A species set is the sorted set of element types and
is independent of atom count, ordering, and stoichiometry.

```python
# Set limits for each cache, in bytes and entries.
calc.set_radial_table_cache_limits(
    max_pair_bytes=256 * 1024**2,
    max_pair_entries=1024,
    max_set_bytes=128 * 1024**2,
    max_set_entries=4,
)
print(calc.radial_table_cache_report())
```

These are the defaults. The least recently used entries are evicted when a
limit is exceeded. A zero limit disables retention in the corresponding cache.
The report includes `pair` and `set` statistics (hits, misses, evictions,
entries, retained bytes, and configured limits). MH0 counts its native base and
staged representations as separate assembled entries. MH1 counts its native
assembled tables and, for the ASE staged calculator, also reports a
`launch_set` cache of converted tables with its own assembled-cache budget.
The configured set limits apply independently to both MH1 stores, so each
can retain up to the requested number of entries and bytes. Active tables
required by an evaluation are kept alive independently of these retention
budgets. The caches are released with their owning evaluator or calculator.

(distributed-ase-api)=
## DistributedSymmetrix (experimental, single-node HIP)

See {ref}`ase-multi-gpu` for a downloadable MD script and two- and four-GPU launches.

`DistributedSymmetrix(model_file, *, devices, domain_grid=None, neighbor_skin=0.5,
overlap=True, timeout=300.0)`
evaluates one structure with persistent local
workers and RCCL. It requires a rebuilt HIP extension and a staged, field-free,
two-interaction FP32 MACE model.

Request one Slurm task with all DCUs visible (for example,
`--nodes=1 --ntasks=1 --gres=dcu:4` at sites using the DCU resource name).
Run the following script with Python. No MPI launcher or LAMMPS is required.

```python
from ase import units
from ase.io import read
from ase.md.verlet import VelocityVerlet
from symmetrix import DistributedSymmetrix


def main():
    atoms = read("structure.extxyz")
    with DistributedSymmetrix(
        "omat-medium.json", devices=[0, 1, 2, 3], domain_grid=(2, 2, 1)
    ) as calculator:
        atoms.calc = calculator
        VelocityVerlet(atoms, timestep=1.0 * units.fs).run(100)


if __name__ == "__main__":
    main()
```

Use a guarded script because workers start via Python spawn. Keep imports that
initialize native devices inside the guard. Device indices select entries in
the inherited HIP visibility list. Each worker must resolve to a distinct PCI
device. Use the context manager to stop the workers and release shared memory.
The timeout in seconds applies to each group of worker replies. A worker
failure closes the calculator. Use a new calculator to retry.

ASE owns the atoms and dynamics. Each DCU builds Kokkos neighbors for its
own receivers, keeps edges and image shifts on device and stores one ghost
feature row per remote atom. Workers exchange features and adjoints through
RCCL. Shared memory holds atom data. An explicit
`SYMMETRIX_NEIGHBOR_BACKEND=host` request raises an error.

Periodic, partially periodic and isolated structures use the same device
planner. Supply independent lattice vectors for periodic directions. For
each open direction the search adds a vacuum gap larger than the neighbor
cutoff. This temporary box leaves the ASE cell and positions unchanged.
Stress requires a nonzero volume in the original cell.

Four devices default to a 2 × 2 × 1 grid. Other counts default to slabs
along the first axis. The grid product must equal the device count.
`calculator.domain_edges` reports edge counts in worker order.
RCCL transfers can overlap interior work from the first graph when a
domain has both interior and boundary rows. Set `overlap=False` to
serialize exchanges.

Workers update geometry on device between neighbor builds. A move of half
the skin (Å) in Cartesian coordinates or a change in cell, periodicity or
species triggers a rebuild. A zero skin forces a rebuild on each evaluation.
`calculator.rebuilds` counts completed graph preparations. The calculator
supplies energy, free energy, atomic energies, forces and stress.

## Alchemical Message Mixing

Pass one reference-element mapping to apply a shared composition to every atom
of that element. The calculator copies the mapping into an `ElementMixture`;
the physical `Atoms.numbers` remain unchanged and continue to describe the
reference structure.

```python
from symmetrix import Symmetrix

calculator = Symmetrix(
    "mace-omat-0.json",
    alchemical={"Sr": {"Sr": 0.5, "Ba": 0.5}},
    dtype="float64",
)
atoms.calc = calculator
energy = atoms.get_potential_energy()
calculator.alchemical.set_fractions({"Sr": 0.6, "Ba": 0.4})
updated_energy = atoms.get_potential_energy()
```

Element symbols or atomic numbers are accepted. The outer mapping must contain
exactly one reference element; its inner mapping must contain at least two
finite, nonnegative fractions that sum to one. Resolution happens against the
current structure when its prepared topology is built, so supercells and atom
reordering need no index updates. A missing reference element or candidate
species absent from the model is an error. The explicit equivalent is
`ElementMixture("Sr", {"Sr": 0.5, "Ba": 0.5})`.

For unusual site-specific or coupled global slots, `AlchemicalPair(atom_index,
atomic_number)` identifies a concrete virtual copy and
`AlchemicalConfig(groups, weights)` assigns one coefficient to each slot.
Groups accept `AlchemicalPair` objects or `(atom_index, atomic_number)` pairs;
atoms absent from every group stay ordinary. Unlike `ElementMixture` fractions,
these low-level slot weights are finite and nonnegative but are not normalized.

This is frozen-weight dual-topology message mixing, not interpolation of model
parameters or learned species embeddings. The physical neighbor graph is built
before virtual expansion. Messages from virtual sources to ordinary receivers
use the source-slot coefficient; virtual-to-virtual messages connect matching
global slots only. Each virtual node's complete energy contribution is weighted
once. Energies and forces are reduced to the original atoms; stress uses the
expanded directed-edge geometry.

Indexed `groups` are immutable, `weights` returns a read-only copy, and
`set_weights()` copies its input and increments `version` only when coefficients
change. `ElementMixture.set_fractions()` has the same ownership and versioning
behavior. An update invalidates ASE results while preserving the prepared graph
and geometry. Construct a new configuration/calculator to change virtual
topology or candidate species.

Alchemical calculations require the generated `streamed_edges="direct"`
routing, a two-interaction standard compact `MACE` (whole-module or staged,
including staged tiled `foundation-pipeline-v3-tiled` on host and CUDA
`sm_120` in FP32 and FP64) or staged two-interaction `MACEField` (v4
`pre_linear_up` H1 basis, FP32, untiled, host and CUDA `sm_120`), and matching
direct artifacts.
Both `capacity` and `speed` profiles are supported without whole-module
fixed/tiled workspace plans.
Compact Agnesi distance transforms, A0/A1 density conditioning, and standard
MACE ZBL pair repulsion are supported. Density sums count each concrete source
edge with its slot coefficient. ZBL retains the concrete endpoint species and
weights each directed contribution by its source coefficient and the receiver
energy by its node coefficient; it does not interpolate atomic numbers or ZBL
parameters. Unsupported combinations include single-layer models,
`first_interaction_residual=True`, non-field `pre_linear_up`, whole-module
`MACEField`, other distance transforms, `MACE_Nonlinear` (MH-1), `MACELES`,
`MACE_Polar`, dispersion corrections, parameter gradients, observers,
Metal acceleration and distributed or LAMMPS virtual topology.
`FieldContributionCalculator` and `FieldAwareCalculator` reject `alchemical=`.
The latter also rejects an alchemical Symmetrix base or ensemble because the
field correction would see only the original species.

`SymmetrixEnsemble(model_files=..., alchemical=...)` shares one configuration
across its members. Update it through `ensemble.calculators[0].alchemical`.
When supplying existing calculators, use matching configurations and update
all members together. The ensemble rejects inconsistent topologies or weights.

`Pipeline.prepare` and `PipelineSession.evaluate` take an expanded
`AlchemicalGraph` for two-layer standard MACE or staged FP32 MACEField.
Use `Symmetrix` for mixture expansion and physical-atom reduction.
Passing `alchemical=None` clears the session's bound weights even when
the graph topology is unchanged. If the evaluator still reports active
weights after clearing, evaluation stops before the unweighted walk.

For a stored multi-head model, pass `head=` at calculator construction or use
the JSON's declared default. The selected atomic reference energies, both
readouts and any head-specific ZBL coefficients apply to every virtual copy.
A missing or invalid JSON default, an unknown head, or an `atoms.info["head"]`
that conflicts with the calculator in a batch raises `ValueError`.

Both `Symmetrix.evaluate_batch` and `JoinedBatchEvaluator` support untiled
two-layer standard MACE with alchemical weights on both routes. Each structure expands
independently before joining. Results follow input order, with one energy and
force vector per physical atom and stress normalized by each physical cell's
volume. `ElementMixture` allows different atom counts and ordering provided
every structure contains the reference element. `AlchemicalConfig` shares the
same site indices and weights across equal-size structures only. Retained
batches rebind changed fractions without rebuilding an unchanged topology,
including when a fraction reaches zero.

```python
from symmetrix.batch import JoinedBatchEvaluator

batch = JoinedBatchEvaluator(calculator)
initial = batch.evaluate(structures, ("energy", "forces", "stress"))
calculator.alchemical.set_fractions({"Sr": 1.0, "Ba": 0.0})
endpoint = batch.evaluate(structures, ("energy", "forces", "stress"))
```

The native staged MH-0 bundle carries the same weights: its packet
(`foundation-pipeline/8`) holds one edge coefficient per compact active edge
(per-tile under `foundation-pipeline-v3-tiled`) and one node coefficient per
pipeline row, a missing field means unity, and all-ones
weights reproduce the unweighted results: bitwise on the host and, on a
device, within the route's own run-to-run noise, because its force and
stress reductions are order-dependent. The density fill, the R0
and R1 stages, the readout, the ZBL producer, and the staged `MACEField`
`field_reverse` / scalar-adjoint injection path each preserve the coefficients
where the route applies them. Setting weights on an evaluator
whose staged bundle is not admitted fails with
"staged alchemical requires an admitted stage bundle", and
`evaluator.foundation_pipeline_report["weights_active"]` reports `"true"` or
`"false"`. The calculator's `execution_pipeline="staged"` selection serves
alchemical models through the Python staged route of a two-layer `MACE`
(untiled or tiled) or two-layer `MACEField` (untiled, FP32)
model: it prepares the expanded graph the whole-module route builds, binds
the weights once per prepared-graph generation, topology, and slot-weight
snapshot, and reduces the expanded nodes (including virtual `E0s` for
`MACEField` `node_energy` and physical-atom `becs` across all six
perturbed-field evaluations) to the physical atoms.

The weight-aware direct packets use JIT generation 20 (`JIT_GENERATION_VERSION`).
Artifacts from earlier generations are incompatible and must be regenerated;
ordinary calculations retain unity-weight behavior.

Numerical qualification of standard MACE covers FP32 and FP64 on CPU/OpenMP
and CUDA (`sm_120`), including comparison with a frozen upstream reference for
energy, forces, and periodic stress. HIP (`gfx1151`) alchemical qualification
covers whole-module execution only. Host and CUDA coverage includes both whole-module and
`execution_pipeline="staged"` execution (including `execution_staged={"deterministic": True}`,
which is bitwise repeatable across evaluations in FP32 and FP64 on CPU/OpenMP
and CUDA `sm_120`), scalar-hidden `L_max=0` models, and the official
MACE-OMAT-0 medium checkpoint on distorted periodic SrTiO3 with Sr/Ba mixing,
including pure Sr/Ba endpoints, interior 35/65 coefficients, coupled and
site-specific slots, density conditioning, Agnesi, and ZBL. Coefficient
updates, prepared-graph reuse, dynamic geometry/cell updates, `Pipeline` API
sessions, and fail-closed refusals on unsupported routes are also covered.
For two-layer selected-head and joined alchemical calculations, CPU/OpenMP
and CUDA (`sm_120`) coverage includes FP32 and FP64 on both routes,
with pure endpoints, interior mixtures, fraction updates and cutoff crossings.

The MACE-OMAT-0 comparison uses a compact export with at least 512 radial
spline points. At 512 points the FP64 maximum stress difference from the
upstream checkpoint is `6.22e-8 eV/A^3`; the default 256-point export gives
`1.00e-6 eV/A^3` on the same structure. Use
`symmetrix_extract_mace --num-spline-points 512` when upstream-level FP64
stress accuracy is required for this checkpoint.

## Field Calculators

```python
FieldContributionCalculator(field_calculator, **ase_kwargs)
FieldAwareCalculator(base_calculator, field_calculator, **ase_kwargs)
```

`FieldContributionCalculator` returns the MACEField contribution relative to
zero field. `FieldAwareCalculator` combines that contribution with an arbitrary
ASE base calculator.

## Ensembles

```python
SymmetrixEnsemble(model_files=None, *, calculators=None, **symmetrix_kwargs)
```

Provide exactly one of `model_files` or existing `calculators`. For each
supported base property `x`, an ensemble exposes mean `x`, stacked member
values `x_comm`, and population variance `x_var`.

## Pipeline Development Sessions

`symmetrix.pipeline` and `symmetrix.pipeline_compare` expose live, stateful
evaluation over the native MH0/MH1 cursors. They do not capture or replay stage
inputs or outputs and do not serialize global evaluation state. See
{doc}`/developer/pipeline_lockstep` for route requirements, examples, swap
rules, tolerance policy, and qualification guidance.

### Staged options

Staged execution is configured by one mapping per object: `execution_staged`
on `Symmetrix` and `staged` on `Pipeline`. `None` (the default) resolves every
option to the default the model's family entry declares, so a value is only
passed when the caller wants something other than that default.

```python
Symmetrix(
    "mace-mh0-original.json",
    execution_pipeline="staged",
    execution_staged={"state_policy": "reuse-adjoints-v1", "deterministic": True},
)
Pipeline(
    "mace-mh1.json",
    target="host",
    precision="float32",
    staged={"tile_mode": "tiled", "tile_rows": 1024, "l0_route": "legacy"},
)
```

The option table belongs to the resolved family, and canonical keys are not
interchangeable between families. An unknown key, or a canonical key the
resolved family does not publish, is a `ValueError` naming the family and its
accepted key set: `tile_rows` on a `MACE` model is that error, not a silently
ignored argument. Passing a canonical key and its deprecated alias in one call
is also a `ValueError`, naming both spellings. `execution_pipeline` selects
the route and is not a staged option; `execution_mh1_pipeline` stays retired
with no alias.

- `mace` — the foundation cursor family declared by `MACE`, `MACEField`, and
  `MACELES`: `state_policy`, `stage_variants`, `compile_policy`,
  `policy_cell`, `deterministic`, `r1_schedule`, `autotune`, `tile_mode`
  (`"untiled"`, `"tile-v3"`, or `"tile-v4"`), `tile_atoms`,
  `memory_budget_bytes`. `stage_variants`, `compile_policy`, and `policy_cell`
  are admission knobs of the staged bundle and have no calculator keyword of
  their own.
- `mace_nonlinear` — the MH-1 cursor family declared by `MACE_Nonlinear` and
  mounted by `MACE_Polar`: `pipeline_walk`, `node_state_policy`,
  `node_arena_policy`, `tile_mode` (`"untiled"`, `"tiled"`, or `"tile-v4"`),
  `tile_rows`, `tile_atoms`, `memory_budget_bytes`, `l0_route`,
  `scratch_budget_bytes`.

Each surface consumes only the keys it honors. `Symmetrix` honors
`state_policy`, `deterministic`, `r1_schedule`, `autotune`, `pipeline_walk`,
`node_state_policy`, `node_arena_policy`, `tile_mode`, `tile_rows`,
`tile_atoms`, `memory_budget_bytes`, `l0_route`, and `scratch_budget_bytes`.
It derives `stage_variants`, `compile_policy`, and `policy_cell` from the
model's artifact recipe, so an explicitly supplied one of those three is a
`ValueError` naming the key and `Pipeline`'s `staged` mapping, the surface
that honors them. `Pipeline` honors `state_policy`, `node_state_policy`,
`tile_mode` (`"untiled"` and MH-1 `"tiled"` only), `tile_rows`, `l0_route`,
`stage_variants`, `compile_policy`, `policy_cell`, `r1_schedule`, `autotune`,
and `deterministic`, threading them into every session it prepares; it never
consumes `pipeline_walk`, `node_arena_policy`, `scratch_budget_bytes`,
`tile_atoms`, `memory_budget_bytes`, or `"tile-v3"`/`"tile-v4"`, so an
explicitly supplied one is a `ValueError` naming the key and the calculator's
`execution_staged` mapping, the surface that honors them. No staged key is
accepted and ignored.

The prefixed keywords that configured staged execution before this surface
remain deprecated aliases: each explicit value resolves through the same
option table and emits exactly one `DeprecationWarning` naming its
replacement. `Pipeline(mh1_l0_route="auto")` is the default spelling, not an
explicit request, so it does not warn. The aliases are deprecated in v0.3.0.

| `Symmetrix` legacy keyword | Replacement |
|---|---|
| `execution_mh0_state_policy` | `execution_staged={"state_policy": ...}` |
| `execution_mh1_node_state_policy` | `execution_staged={"node_state_policy": ...}` |
| `execution_mh1_node_arena_policy` | `execution_staged={"node_arena_policy": ...}` |
| `execution_mh1_tile_mode` | `execution_staged={"tile_mode": ...}` |
| `execution_mh1_tile_rows` | `execution_staged={"tile_rows": ...}` |
| `execution_mh1_l0_route` | `execution_staged={"l0_route": ...}` |
| `execution_mh1_scratch_budget_bytes` | `execution_staged={"scratch_budget_bytes": ...}` |
| `execution_deterministic` | `execution_staged={"deterministic": ...}` |
| `mh1_pipeline_walk` | `execution_staged={"pipeline_walk": ...}` |

| `Pipeline` legacy keyword | Replacement |
|---|---|
| `mh0_state_policy` | `staged={"state_policy": ...}` |
| `mh1_node_state_policy` | `staged={"node_state_policy": ...}` |
| `mh1_tile_mode` | `staged={"tile_mode": ...}` |
| `mh1_tile_rows` | `staged={"tile_rows": ...}` |
| `mh1_l0_route` | `staged={"l0_route": ...}` |

#### R1 schedules and diagnostics

For two-layer MH0 CUDA FP32 models, `r1_schedule` controls how the forward
and reverse R1 stages share edge data. A string applies to both stages.
A mapping can specify either or both directions. Each omitted direction
keeps its recipe. Each block launches one thread per model channel.
The logical edge tiles are 64 edges forward and 128 reverse.

```python
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    execution_staged={"r1_schedule": "adaptive"},
)
calc.get_forces(atoms)
print(calc.r1_schedule_report()["r1_reverse"])

pipeline = Pipeline(
    "model.json",
    target="sm_120",
    precision="float32",
    staged={"r1_schedule": {"r1_forward": "warp", "r1_reverse": "block"}},
)
with pipeline.prepare(atoms) as session:
    print(session.r1_schedule_report())
```

| Setting | Behavior |
|---|---|
| `auto` (default) | Preserve the existing recipe. CUDA FP32 uses warp staging for forward and for packed reverse on `sm_120`. Other CUDA targets use block staging for packed reverse. |
| `block` | Compile a fixed schedule sharing edge data across a thread block. |
| `warp` | Compile a fixed schedule staging edges privately in each warp for a 32-channel slice of a receiver. |
| `adaptive` | Compile both schedules into one stage module. The native launcher chooses between them for each launch. |
| `autotune` | Measure the R1 kernel and angular group candidates on the first nonempty launch and cache the winning configuration for this GPU architecture and compiled stage. |

Adaptive dispatch follows the target default unless a threshold is set.
Set `SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS` or
`SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS` before loading the corresponding
module. Each variable accepts a nonnegative integer. A launch with at least
that many rows uses warp staging. Smaller launches use block staging. Zero
always selects warp staging. Changes to the environment after loading do
not affect a loaded module. The threshold applies to the rows in each launch,
which can differ from the total atom count in tiled execution.

The corresponding `Pipeline` stage variants are `block_rows`, `warp_rows`,
`adaptive_rows`, and `autotune_rows`. They have distinct JIT cache keys. Conflicting requests
through `stage_variants` and `r1_schedule` raise `ValueError`. With
`deterministic=True`, leave reverse at `auto` so the deterministic variant
can run. For example, use `{"r1_schedule": {"r1_forward": "adaptive"},
"deterministic": True}` to change only the forward schedule.

`calc.r1_schedule_report()` and `session.r1_schedule_report()` return a
dictionary keyed by `r1_forward` and `r1_reverse` for available CUDA FP32
row schedules. The session reports its own active modules, including live
replacements made with `swap_stage()`. An empty dictionary means no eligible
stage reported a schedule. Each record contains the following fields.

| Fields | Meaning |
|---|---|
| `mode`, `variant`, `target`, `channels`, `threads` | Schedule mode, JIT variant, CUDA target, model width and threads per block. |
| `selected`, `entry_point`, `reason` | Last selection, kernel name and explanation. `selected` is `None` before launch, then `"warp"` or `"block"`. |
| `warp_min_rows`, `threshold_source` | Row threshold (`None` without an override) and source (`environment`, `target` or `explicit`). |
| `rows`, `edges`, `grid` | Launch row count, packet edge count and grid dimensions `[x, y, z]`. |
| `block_launches`, `warp_launches` | Successful kernel enqueues per schedule since module load. A tiled evaluation can enqueue several kernels per stage. |

#### Architecture-specific staged autotuning

The `autotune` option tunes each selected R0 and R1 stage independently on
two-layer MH0 CUDA FP32 models. Set it to `True` to tune all four directions,
or pass a sequence containing any of `r0_forward`, `r1_forward`,
`r1_reverse`, and `r0_reverse`. The default is `False`, and an empty
sequence also disables this request. With `deterministic=True`, select
forward stages explicitly so the deterministic reverse variants are preserved.
Conflicting stage selections through `r1_schedule` or `stage_variants`
raise `ValueError`. Existing `r1_schedule="autotune"` requests still tune
only R1.

```python
calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    execution_staged={"autotune": True},
)
calc.get_forces(atoms)
for stage, report in calc.autotune_report().items():
    tuning = report["tuning"]
    print(stage, tuning["status"], tuning["cache_path"])
    if tuning["result"] is not None:
        print(tuning["result"]["configuration"])

pipeline = Pipeline(
    "model.json",
    target="sm_120",
    precision="float32",
    staged={"autotune": ["r0_forward", "r0_reverse"]},
)
with pipeline.prepare(atoms) as session:
    session.run_until("finalize")
    print(session.autotune_report())
```

The lower-level R0 variant name is `autotune`. Both R1 stages use
`autotune_rows`. `calc.autotune_report()` and
`session.autotune_report()` return only stages that have a tuner, including
pending decisions. The older `r1_schedule_report()` returns the R1
schedule diagnostics as before.

Use a representative structure for the first evaluation. Each stage reuses
its decision across atom counts, active species, and neighbor degrees. For
tiled execution the tuner measures the first tile containing edges. An empty
launch keeps the target default and leaves tuning pending. The adaptive row
thresholds apply only to `adaptive`.

R0 generates four CUDA kernels per direction. They stage 32 (baseline),
16, 8, or 64 edges at a time, using the same launch geometry and arithmetic.
R1 generates seven kernels per direction. Each kernel can run with one or
four angular groups, giving 14 candidates per R1 stage.

| Edge sharing | Edges staged at once | Inner edge loop |
|---|---|---|
| Block | Smaller of 64 and the model channel count | Compiler default or two-way unrolling |
| Block | 16 | Compiler default |
| Warp | 4 forward, 3 reverse | Compiler default or two-way unrolling |
| Warp | 2 or 8 | Compiler default |

The R1 staging count controls temporary storage and the frequency of
synchronization within a block or warp. The logical edge tiles in the
R1 descriptor stay at 64 forward and 128 reverse. A single angular group
computes all angular components. Four groups divide that work across blocks.
The reverse launch adjusts receiver splitting to the grid.

Setting `SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD` before module load
keeps the per-window angular policy. This limits R1 tuning to the seven
compiled kernels with the angular shape chosen for the first window.
The threshold and whether it was explicitly set are part of the cache key.

On a cache miss the first call allocates two temporary copies of the stage's
output storage. Trial launches use zeroed scratch, so they cannot accumulate
extra forces in the evaluation. Every candidate is checked against the
baseline R0 or original block R1 kernel. The tuner checks finite outputs,
bitwise forward agreement, and absolute reverse differences up to `7e-6`
for the R1 H1 adjoint and `1e-5` for directed forces in either stage.
A disagreement raises an error before publishing a decision. CUDA events measure seven launches per candidate,
reversing the order each round and excluding warmup, scratch resets and
validation. The fastest median wins if it beats the target default by
more than 2%. Otherwise the default wins.
Only the final production launch contributes to the launch counters.

The `tuning` record contains `cache_key`, `cache_path`, `status` and `result`.
Status is `pending`, `measured`, `hit` or `memory_only` when persistence failed.
The result is `None` until a choice is available. The `configuration`
field gives the winning `entry_point`, `staging_edges`, and `median_us`.
For R1 it also gives the schedule, `unroll` (0 for compiler default), and
`angular_groups`. The `candidates` list gives these fields for every trial.
With a manual angular threshold, `angular_groups` is `None` and the latest
grid reports the actual group count. For R1 compatibility, `winner` gives
the ownership alone and the top-level `median_us` gives timings of the
original block and warp kernels. The result also includes sample count, parity and the original
tuning workload. The outer `rows` and `edges` describe the latest
launch. The tuning workload records compact edges and active species.

Decisions are separate JSON files under `schedules/` in the JIT cache.
An explicit private `Pipeline` cache takes precedence. The key includes
CUDA target, driver, precision, stage, structure fingerprint, cubin digest,
R1 angular group threshold where applicable, and tuning policy version.
An `sm_80` result cannot
select an `sm_120` schedule. An invalid record triggers new measurement.
To retune, remove the reported JSON file and load a new module, or select
a fresh `SYMMETRIX_JIT_CACHE` before starting a process. A loaded module
keeps its decision in memory.

### One declaration and one session contract

A family declares its staged surface once: `FamilyEntry.staged` is a
`StagedDeclaration` or `None`, naming the cursor family, stage order,
stage-set resolver, per-target records, and the option table above.
`family_registry.staged_of(entry)` returns it and
raises `MissingCapabilityError` naming the family when the entry declares no
staged surface; an unrequested option takes the declared default.

Both cursor families serve one evaluation contract,
`symmetrix.staged_session.StagedSession`, a `runtime_checkable` protocol with
`family`, `stages`, `bundle`, `evaluate(atoms, *, electric_field=None,
neighbor_backend="automatic", alchemical=None)`, and `close`.
`PipelineSession` is the retained implementation for both families, publishing
its `PreparedArtifacts` as `bundle`. Its
`evaluate` serves the foundation routes only: it re-prepares when the electric
field, the resolved neighbor backend, the alchemical graph, or the atoms
geometry, species, or periodicity differs from the prepared state, then runs
to `finalize`. An MH-1 session is stepped with the checkpoint API (`step`,
`run_until`) below.

The artifact seam is shared too. `symmetrix.pipeline_target.derive_target` and
`target_environment` resolve the target a staged request runs on;
`symmetrix.pipeline_artifacts.resolve_staged_stage_set`,
`prepare_staged_artifacts`, and `make_session_cursor` admit the stage set,
prepare the artifacts, and build the session cursor from the resolved entry.

```python
from symmetrix.pipeline import (
    CheckpointReport,
    NeighborGraphStaleError,
    Pipeline,
    PipelineSession,
    PolarPipelineSession,
    StaleStateViewError,
)
from symmetrix.pipeline_compare import (
    CheckpointComparisonReport,
    ComparisonReport,
    LockstepComparison,
    LockstepHaltedError,
    LockstepReport,
    common_checkpoints,
    compare_state,
)
```

### `Pipeline`

```python
Pipeline(
    model, *, target, precision, cache_root=None, neighbor_skin=0.0,
    staged=None, use_tiled_execution=False,
    mh0_state_policy=None, mh1_node_state_policy=None, model_data=None,
    mh1_tile_mode=None, mh1_tile_rows=None, mh1_l0_route="auto",
    walk_preparation=None, l0_store=None,
    polar_electrostatics=None, polar_pme_mesh=None, polar_pme_order=None,
)
```

`staged` is the option mapping described in *Staged options*.
`staged={"state_policy": None}` inherits the route default
(`reuse-adjoints-v1` on admitted foundation routes); `full-retention-v1` and
`reuse-adjoints-v1` are the explicit values. `state_policy` applies to the
foundation routes; MH1 and polar routes raise `ValueError` for a non-`None`
value. The deprecated `mh0_state_policy`, `mh1_node_state_policy`,
`mh1_tile_mode`, `mh1_tile_rows`, and `mh1_l0_route` keywords resolve to the
same entries on a route whose family declares that legacy alias, each with
one `DeprecationWarning`; a legacy keyword belonging to another cursor family is
refused by name rather than silently stored — `mh1_tile_mode` on a foundation
route raises the `mace` family's `ValueError` naming `mh1_tile_mode`.

`model` is an evaluation model JSON path. The released MACEField checkpoint is
a native `.model` file; extract it to JSON with the maintained checkpoint
tooling before constructing the `Pipeline`. `target` is `host`, a CUDA
`sm_<arch>`, or an admitted AMD `gfx<arch>`, matching the loaded backend.
CUDA `sm_120` is the runtime-qualified reference. Standard single-layer and two-layer `MACE`
supports `float32` and `float64` on the host and CUDA, with FP64 parity
qualified on the host and CUDA `sm_120`. `MACEField` and HIP foundation
routes use FP32. MH1 supports both precisions on admitted
targets. The `mh1` lockstep cursor requires two interactions. For one- or
three-interaction `MACE_Nonlinear`, use the staged calculator's native walk.
The `polar` route accepts one to three interactions. To stage `MACELES`, use
the FP32 ASE calculator route.

`neighbor_skin` is a finite nonnegative scalar in angstrom and defaults to
`0.0`. Booleans, lists, NaN, infinity, and negative values are rejected at
construction. The host candidate graph is built at
`model_cutoff + neighbor_skin`; only edges inside the model cutoff are
numerically active. Zero skin keeps the exact-cutoff graph, so candidate and
active edge counts are equal. Foundation sessions retain candidate topology and
compact active edges natively; MH1 preparation projects the active graph.

`model_data` accepts a model payload the caller already parsed, so a second
parse is never repeated. The `node_state_policy`, `tile_mode`, `tile_rows`,
and `l0_route` staged keys select the MH1 route's residency, tiling, and
layer-0 vocabulary; each defaults to the route default and is rejected by
name on a route that cannot honour it — `reuse-adjoints-v1` and a tiled walk
refuse each other, and a tiled walk requires the `legacy` layer-0 route.

`walk_preparation` and `l0_store` pass MH-1 work a caller already owns, so a
second `Pipeline` over the same model does not repeat it. A walk preparation is
a function of the model and precision alone (`session.walk_preparation()`
returns the admitted object). A layer-0 store is keyed by the model identity,
the sorted species vocabulary, and the precision, so it survives a rebuild
that only changed geometry (`session.l0_store()` returns the admitted store,
and the built-in calculator passes both when replacing a retired session).
Host and device accept both; a session never writes into either object's
entries.

```python
with Pipeline(
    "mace-mh0-original.json",
    target="host",
    precision="float32",
    neighbor_skin=0.5,
).prepare(atoms) as session:
    summary = session.state_summary()
    print(summary["graph"])
    print(
        summary["logical_extents"]["active_edges"],
        summary["logical_extents"]["candidate_edges"],
    )
```

The route is resolved from the model registry at construction: `two_layer`,
`single_layer`, `macefield`, `mh1`, or `polar`. Unsupported families or inconsistent
field-coupling flags are rejected. `cache_root` is optional unless a stage
override is present; when supplied it must be an owner-private task root
(mode `0700`, current user, outside the production JIT cache).

- `model`: the resolved model path.
- `route`: the resolved route name.
- `neighbor_skin`: the validated candidate-skin value.
- `frozen`: whether the first session has been created.
- `override_stage(name, *, source=None, source_text=None)`: register one pending
  stage source. Exactly one of a readable `source` path or nonempty
  `source_text` is required. The stage name and source form are validated at
  registration; compilation and full contract validation happen during
  `prepare`. Repeated calls replace the pending source until the configuration
  freezes. MH1 overrides apply to every transition served by that artifact.
  MACEField native-only transitions are rejected by name. Polar does not
  accept source overrides.
- `prepare(graph, *, electric_field=None, handle=None, prepared=None,
  packet_extents=None, volume=None, neighbor_backend="host", alchemical=None)`
  validates the requested route and returns a `PolarPipelineSession` for
  Polar or a `PipelineSession` for other families, starting at `initial`. `graph` is
  an ASE `Atoms`-like object with nonempty `(N, 3)` positions, `numbers`,
  `cell`, `pbc`, and `get_volume()`; every element must exist in the model.
  The first successful call freezes the `Pipeline`. `handle`, `prepared`, and
  `packet_extents` share an already admitted evaluator and bundle; a session
  over a shared handle never releases the caller's evaluator on `close()` and
  refuses stage overrides. `volume` overrides the reverse chain's stress
  denominator for zero-volume cells.
- `close()`: prevent new sessions and clear pending overrides. Existing
  sessions remain independent and valid.

MACEField and Polar accept `electric_field` as one finite `float64` vector
of shape `(3,)`. Other routes reject a non-`None` field. A prepared MACEField
walk uses a fixed field (zero by default). Passing a new field to
`PipelineSession.evaluate` replaces the prepared graph and cursor.

### `PolarPipelineSession`

Use the session on its preparing thread in a `with` block. Polar owns its
evaluator, artifacts and volume, so `prepare` rejects overrides for `handle`,
`prepared`, `packet_extents` and `volume`. Set the solver and PME options
on `Pipeline` at construction. Omit `walk_preparation` and `l0_store`.
Polar sessions do not expose intermediate state, live swaps or lockstep
comparison.

The forward pass, Polar updates and seeded reverse pass share one checkpoint,
`finalize`. Call `session.finalize()` to finish any pending evaluation and
return a copy of its results. Call `session.evaluate(atoms, electric_field=...)`
to run a new evaluation on the retained evaluator. Changing the neighbor
backend requires a new session. See {doc}`/developer/pipeline_lockstep` for
a complete example.

### `PipelineSession`

The session is confined to the preparing thread and does
not support concurrent operations. It is a context manager and must be closed,
or used in a `with` block, to release its native owners.

- `family`, `stages`, `bundle`, `graph_backend`, `graph_edges`: session
  family/stage/bundle and active graph metadata.
- `checkpoints`: ordered semantic checkpoint names exposed by the route.
- `position`: `initial`, a checkpoint name, or the route's final checkpoint.
- `finished`: whether final-result publication has completed.
- `evaluate(atoms, *, electric_field=None, neighbor_backend="automatic", alchemical=None)`:
  high-level foundation-route evaluation helper implementing `StagedSession`.
- `update_geometry(positions, cell=None, *, volume=None)`: update positions
  (and optionally cell/volume) in place while staying within the prepared
  neighbor skin; raises `NeighborGraphStaleError` when the skin is exceeded.
- `walk_preparation()` / `l0_store()`: return the session's admitted MH-1 walk
  preparation or layer-0 store for reuse across rebuilt sessions.
- `step()`: execute exactly one native transition and return
  `CheckpointReport(checkpoint, executed, memoized)`. Raises `StopIteration` at
  completion; it does not add an implicit transition.
- `run_until(name)`: advance through a checkpoint ahead of `position`. Unknown,
  already-passed, or unreachable names raise `ValueError` before native work.
- `reset()`: return to `initial` and clear dynamic state, final-result
  publication, and recorded failure state without recompiling artifacts or
  rebuilding the graph. MACEField also clears `electric_field_adj`.
- `swap_stage(name, *, source=None, source_text=None)`: compile, validate, and
  transactionally replace one artifact for its future launches. The artifact
  must not have served a consumable transition in the current evaluation;
  otherwise the call fails and names the consumed transitions. A successful
  swap preserves position, logical state, model tables, parameter packs, and
  unrelated generations, increments the artifact generation, and invalidates
  host inspection views. A failed swap leaves the old module and state
  untouched. Returns the new `artifact_info` record.
- `state_summary()`: compact metadata only: checkpoint, finished flag, route,
  backend, valid fields and their dtype/shape/active extents, `logical_extents`
  (`nodes`, `edges`, `active_edges`, `candidate_edges`, with `edges` equal to
  the active count), `graph` (`cutoff`, `neighbor_skin`, `effective_cutoff`,
  `active_edges`, `candidate_edges`, candidate-graph `identity`), fallback
  reason, bundle/artifact generations and coverage, and (MACEField only)
  native-only transition names.
- `state_array(name)`: one current valid field. On host it returns a read-only
  zero-copy guarded view whose lifetime ends at the next `step`, `run_until`,
  `reset`, or successful `swap_stage`; retained aliases then raise
  `StaleStateViewError`. Copy with `np.array(view, copy=True)`,
  `np.asarray(view)`, or `view.copy()` to retain data. `np.array(view,
  copy=False)` is refused. On CUDA it returns an owned read-only host copy that
  survives later transitions. Unknown or currently invalid fields raise
  `ValueError`.
- `artifact_info(name)`: current source origin and hashes, artifact hash,
  variant, target, cache key, path, generation, and served-transition coverage.
  MACEField native-only transitions have no artifact identity and are rejected.
- `target_backend()`: `host`, `sm_120`, or the admitted gfx target.
- `close()`: release native owners; idempotent. No session operation changes
  the process-selected backend.

`CheckpointReport` is a frozen dataclass with `checkpoint`, `executed`, and
`memoized`. `StaleStateViewError` is raised when a host inspection view is used
after the transition that invalidated it.

### `compare_state`

```python
compare_state(
    reference,
    development,
    *,
    tolerance=0.0,
    rtol=0.0,
    output_tolerances=None,
    fields=None,
)
```

Stateless comparison of two sessions at their current, identical checkpoint. It
validates matching model identity, route, family, field contract, backend,
target, precision, candidate graph identity, and global electric field, and
raises `ValueError` for a position or identity mismatch. The candidate graph
identity includes topology outside the model cutoff, so different skins cannot
be compared.

By default it compares every valid common logical field. Names, shapes, dtypes,
active extents, validity, and integral values must agree exactly; floating
fields use their resolved policy. `fields` is an explicit diagnostic subset and
is reported as reduced coverage; it does not approve reduced checkpoint
coverage for a lockstep run. `output_tolerances` maps field names to
`(atol, rtol)` or a mapping with `atol`, `rtol`, and optional `max_ulp` and
`ulp_advisory`. Policy precedence is caller per-field override, then the
route-declared backend policy, then the scalar `(tolerance, rtol)` fallback.
Fields marked exact remain exact by default; an explicit caller override takes
precedence for floating-point fields. `int32` fields always remain exact. Zero
tolerance means bitwise equality for fields using that policy.

`ComparisonReport` contains `backend`, `checkpoint`, `ok`,
`coverage_reduced`, `selected_fields`, per-field verdict summaries, structural
errors, failing fields, and bounded device-to-host byte counts. Each field
entry carries the native `determinism` classification
(`deterministic`, `atomic`, or `atomic_dependent`) and the observed
`max_abs_reference` magnitude for the compared reference elements, alongside
`max_abs_error`, `max_rel_error`, policy provenance, drift, and policy-failure
flags. `max_abs_reference` is not an error or tolerance and remains present for
bitwise and exact fields. `to_dict()` returns a JSON-ready document without
arrays.

### `common_checkpoints`

```python
common_checkpoints(reference, development)
```

Return the ordered semantic intersection of two sessions' checkpoint names (or
two name sequences). The result follows the reference order and requires the
shared names to keep the same relative order in both sequences; an
incompatible order raises `ValueError` rather than being reconciled.

### `LockstepComparison`

```python
LockstepComparison(
    reference,
    development,
    *,
    checkpoints=None,
    tolerance=0.0,
    rtol=0.0,
    output_tolerances=None,
)
```

A stateful runner around `compare_state`. The two sessions remain caller-owned
and must be distinct. The constructor validates their identities and matching
position, then plans checkpoint coverage.

- `checkpoints=None`: strict coverage; the development session must expose
  every live reference checkpoint. Extra development-only checkpoints are
  advanced independently and are not compared as shared targets.
- `checkpoints=[...]`: the only way to approve reduced coverage. Names must be
  unique, known live reference checkpoints, in reference and development
  execution order, and ahead of both positions. Omitted reference checkpoints
  are reported.
- `checkpoints`, `omitted_checkpoints`, `reduced_coverage`, `halted`,
  `position`, `finished`: run-plan and state properties.
- `step()`: advance both sessions to the next planned checkpoint, verify each
  transition's read-only fields, compare the target, and return
  `CheckpointComparisonReport`. Raises `StopIteration` when the plan is
  complete and `LockstepHaltedError` while halted.
- `run()`: step to completion or the first failure and return `LockstepReport`.
  A numerical failure is a result, not an exception. If the runner is already
  halted, `run()` raises `LockstepHaltedError`.
- `continue_after_failure()`: clear one failure halt without stepping either
  session; returns whether the runner had been halted. The first failure stays
  in the report history.
- `report`: a `LockstepReport` snapshot with planned and omitted checkpoints,
  coverage/tolerance metadata, halt and position state, `first_drift`,
  `first_failure`, per-checkpoint `steps`, and a scalar `final` summary.
  `LockstepReport.ok` is true when no failure was recorded.
- `close()`: clear runner metadata only. It never closes, resets, or rewinds the
  caller's sessions.

`first_drift` records the first bitwise difference that remained within an
accepted policy; it does not halt the run. `first_failure` records the first
policy, structural, or read-only-mutation failure and persists for the run. A
failed step leaves both sessions paused at the failed checkpoint. Further
`step()`/`run()` calls raise `LockstepHaltedError` until
`continue_after_failure()`. Manual session stepping remains available for
inspection.

Process-local MH1 resource generations (bundle, parameter packs, probes,
probe artifacts, and reverse validation state) are same-session
integrity metadata and are not compare-visible logical fields. Reports contain
metadata and scalar summaries only, never stored arrays.

Comparison fences and state scans perturb execution. Use reports as
correctness evidence only; measure launch performance with separate
single-pipeline benchmark runs.

## Model Preparation, Export, and Batched Simulation

### `symmetrix.prepare`

```python
from symmetrix.prepare import (
    HOST_TARGET_ENVIRONMENT_VARIABLE,
    PrepareReport,
    prepare_model,
    retained_route_for,
)
```

`prepare_model(model_json, *, backend="host", precision=None, stages=False,
execution_profile=None) -> PrepareReport` is the public Python entry point
behind `symmetrix prepare` (the CLI uses internal planning for `--dry-run`).
`precision=None` defaults to `"float64"`, and `execution_profile=None` leaves
profile unset (passing an explicit `execution_profile` raises `ValueError` on
families without policy cells such as `MACELES` and `MACE_Polar`).
`retained_route_for(model_type: str) -> str | None` takes a model type
string and returns its retained non-staged route name or `None` if no such
route is registered. Legacy whole-module helpers `prepare_jit_host_artifact(...)` and
`prepare_jit_device_artifact(...)` (with `Jit*ArtifactError` /
`Jit*ArtifactResult`) remain available for LAMMPS artifact-fragment workflows
and emit `DeprecationWarning`.

### Checkpoint extraction

For programmatic checkpoint conversion (requiring `symmetrix-xl[mace]`):

- `symmetrix.extract_mace_data.extract_mace_data(...)` / `export_mace_model(...)`
- `symmetrix.extract_mace_nonlinear.extract_mace_nonlinear_data(...)`
- `symmetrix.extract_mace_polar.extract_mace_polar_data(...)`

### `symmetrix.simulation.SimulationBatch`

`symmetrix.simulation.SimulationBatch(model, structures, *, ids=None,
skin="auto")` wraps a native batched staged FP32 MH-0 evaluator for periodic
structures with per-system neighbor-skin rebuilds, exposing
`update_geometry(structures)`, `results()`, and `close()` (snapshot momenta
are stored, while MD/thermostat stepping is not currently bound to Python).

Each system tunes its own skin using the same list lifetime rule as the ASE
calculator. A numeric `skin` fixes the width for all systems. Repacking
starts new histories. Read `batch.neighbor_diagnostics` after evaluation for
a list of per-system dictionaries containing `id`, `skin`, `adaptive`,
`builds` and `candidate_edges`. Reading this property synchronizes the
execution space and transfers counters. Tuning itself runs on the device.
For a model path, the native TorchSim bridge uses this policy by default.
A supplied calculator keeps its configured joined width.

## Staged MH-0 fine-tuning

```python
from symmetrix.training import DirectMACEEnergyTrainer, TrainingHistory
```

`DirectMACEEnergyTrainer(model_file, *, dtype="float64",
neighbor_skin=0.5, jit_cache=None, head=None, execution_pipeline="staged",
trainable="easily-trainable-v1")` (also exported as
`symmetrix.DirectMACEEnergyTrainer`) owns a full-retention staged calculator.
Supply a two-interaction, non-residual ordinary compact MACE JSON with a
`foundation_pipeline` product basis. The trainer accepts the legacy H1 skip
and the format-4 `m0_composite` layout. Use FP64 for derivative checks; FP32
uses larger directional steps to limit cancellation.

- **Step methods**: `train_step(atoms, reference_energy)`,
  `step_batch(batch, reference_energies)`,
  `step_force_batch(structures, reference_forces, displacement=None)`,
  `step_stress_batch(batch, reference_stresses, strain=None)`,
  `step_energy_force_batch(structures, reference_energies, reference_forces)`,
  and `step_energy_force_stress_batch(batch, reference_energies,
  reference_forces, reference_stresses)`. Weights `energy_weight`,
  `force_weight`, and `stress_weight` default to `1.0`, and
  `energy_normalization` is `"structure"` (default) or `"per_atom"`. When both
  force and stress terms are active, their tangent directions are combined
  into one central-difference pair.
- **Gradient inspection**: `loss_and_gradients(...)`,
  `energy_and_loss_gradients(atoms, ...)`, `force_and_loss_gradients(...)`,
  and `stress_and_loss_gradients(...)` return diagnostics and flat gradients
  without stepping the optimizer (`batch_mode="native"` or `"sequential"`).
- **Parameters and native execution**: inspect or replace flat FP64 master
  weights via `parameter_names`, `get_parameters()`, and
  `set_parameters(mapping)` (`trainable="easily-trainable-v1"` trains H1, A1,
  H2, both readouts, and M0/M1; `trainable="readout-only"` trains the linear
  and MLP readouts only; atomic energies, H0/A0, compact radial and density
  networks, and ZBL remain fixed). Both gradient accumulation and optimizer
  updates run natively on the evaluator's Kokkos execution space (`d_params`,
  `d_grad_accum`, moment buffers), with lazy host transfers on
  `get_parameters()`, `set_parameters()`, and `save_training_state()`. Reserve
  the trainer's evaluator for staged use; export a model with
  `save_model(path)` to switch routes.
- **Optimizer, scheduler, and history**:
  `configure_optimizer(*, optimizer="adam", learning_rate=1e-4,
  weight_decay=0.0, beta1=0.9, beta2=0.999, epsilon=1e-8, amsgrad=False,
  momentum=0.0, nesterov=False, gradient_clip_norm=None,
  parameter_groups=None)` (keyword-only; supports `"adam"`, `"adamw"`,
  `"sgd"`; `parameter_groups`, when provided, must cover all parameter names
  exactly once). `configure_lr_scheduler("exponential", gamma=0.99)` advances
  on `scheduler_step()` (rejects `metric`), while
  `configure_lr_scheduler("reduce_on_plateau")` requires
  `scheduler_step(metric=...)`. Inspect training progress via `history`
  (`TrainingHistory`), `global_step`, `epoch`, `set_epoch(n)`,
  `learning_rates`, `optimizer_config`,
  `enable_reporting(jsonl_path=..., console=False, interval=1)`,
  `record_validation(metrics=..., count=n)`, and `export_history_jsonl(path)`.
  `save_training_state(path)` / `load_training_state(path)` persist NPZ
  checkpoints, and `save_model(path)` writes compact JSON with updated
  polynomial weights and stage fingerprints.

## MACE-POLAR-1 fine-tuning

`MacePolarTrainer(model_file, *, dtype="float64", learning_rate=1e-4,
betas=(0.9, 0.999), epsilon=1e-8, energy_weight=1.0, forces_weight=1.0,
displacement=None, energy_key="REF_energy", forces_key="REF_forces",
**calculator_options)` (exported as `symmetrix.MacePolarTrainer`) trains the
local-electron-energy MLP of a `MACE_Polar` model with Adam. All other weights
stay fixed, and stress is not part of the loss. Reference energies are read from
`atoms.info[energy_key]` and forces from `atoms.arrays[forces_key]`, or from the
results of an attached calculator.

`step(structures)` makes one update and `loss(structures)` evaluates the loss.
`loss_and_gradient(structures)` also returns the gradient. `parameters` and
`set_parameters(array)` access the flat weights, and `save_model(path)` writes
a model JSON for `Symmetrix`. Training takes the force term's gradient from a
central-difference pair of joined energy evaluations.

## Runtime Environment Variables

| Variable | Effect |
|---|---|
| `SYMMETRIX_BACKEND` | Explicit backend selector read before first native import (e.g., `cpu`, `cuda13-sm120`). |
| `SYMMETRIX_BACKEND_DESCRIPTOR_PATH` | Override path to backend descriptor metadata. |
| `SYMMETRIX_EXECUTION_PIPELINE` | Default `execution_pipeline` (`whole-module` or `staged`) when not passed explicitly. |
| `SYMMETRIX_JIT_CACHE` | Owner-private JIT artifact cache root (default `$XDG_CACHE_HOME/symmetrix/execution-jit` or `~/.cache/symmetrix/execution-jit`). |
| `SYMMETRIX_JIT_TRUST_SHARED_CACHE` | Set to `1` to allow reusing a cache root owned by another user. |
| `SYMMETRIX_JIT_PUBLISH` | Set to `lock-fallback` on filesystems lacking atomic `renameat2(RENAME_NOREPLACE)`. |
| `SYMMETRIX_JIT_POLICY` | Control required specialization vs. diagnostic-disabled JIT policy. |
| `SYMMETRIX_JIT_HOST_TARGET` / `SYMMETRIX_JIT_HOST_FLAGS` / `SYMMETRIX_JIT_HOST_FP_MODE` | Host JIT CPU target tier (`automatic`, `native`, `portable`), compiler flags, and FP policy. |
| `SYMMETRIX_JIT_CUDA_JIT_BACKEND` / `SYMMETRIX_JIT_HIP_JIT_BACKEND` | Override CUDA / HIP runtime JIT compiler backend. |
| `SYMMETRIX_STAGE_PACKAGE_ROOTS` | Colon-separated read-only source-free stage package roots. |
| `SYMMETRIX_NEIGHBOR_BACKEND` | Neighbor builder selection (`automatic`, `host`, `kokkos`). |
| `SYMMETRIX_STAGED_FUSED_FP16_GEMM` | Enable (`1\|true\|on`) or disable (`0\|false\|off`) fused 3×FP16 GEMMs on CUDA `sm_80`. |
| `SYMMETRIX_HOST_GEMM_BLOCKED` | Control row-blocked host foundation GEMMs (`automatic`, `on\|1\|true`, `off\|0\|false`). |
| `SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS` / `SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS` | Minimum launch rows for adaptive R1 warp staging in each direction. Set before loading the module. |
| `SYMMETRIX_FOUNDATION_ANGULAR_GROUP_THRESHOLD` | Preserve the per-window angular group policy during R1 tuning. |
| `SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS` / `SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS` | Stage package search roots and compilation policy for LAMMPS. |
| `SYMMETRIX_MPI_TRANSPORT` | MH-1 and Polar MPI transport in LAMMPS. Set all ranks to the same value (`auto`, `nccl`, `gpu-aware-mpi`, or `host-staged-mpi`). |
| `SYMMETRIX_POLAR_PROFILE` | Set to `1` to log Polar phase timings per rank. Timing fences affect throughput. |
| `SYMMETRIX_MH1_WALK` / `SYMMETRIX_MH1_DENSE_POLICY` / `SYMMETRIX_MH1_STAGE_TIMING` | MH-1 walk, dense kernel policy, and opt-in per-stage wall-time instrumentation. |
| `SYMMETRIX_CUFFT_LIBRARY` | Absolute path to `libcufft.so.11` (CUDA 12) or `libcufft.so.12` (CUDA 13) for source/system deployments. |
| `SYMMETRIX_LAUNCH_TUNING_CACHE` | Override cache directory for `symmetrix_calibrate_kernel_launch` records. |
| `SYMMETRIX_SELECTION_POLICY` / `SYMMETRIX_ORACLE_CORPUS` | Override selection policy or numerical oracle corpus root. |
| `SYMMETRIX_CUDA_MAJOR` / `SYMMETRIX_ROCM_MAJOR` | Override detected toolkit major version for `symmetrix backend install`. |
