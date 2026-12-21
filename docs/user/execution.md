# Execution Modes and Capacity

`streamed_edges="direct"` and `execution_profile="capacity"` are the default
for Kokkos evaluation. The model precision defaults to FP32. Two-interaction
direct execution requires an artifact matching that precision and fails closed
rather than silently choosing a different algorithm. Two-interaction direct
execution refuses graph preparation until a qualified R1 artifact is loaded and
reports one of four artifact causes: an empty artifact cache with a working
compiler, an unavailable compiler, a missing prebuilt artifact, or a rejected
stale artifact. Generated direct execution is the only implementation for
standard MACE energy and forces. Execution observers and parameter gradients
are admitted on that generated direct route and on the staged MH-0 `MACE`
and `MACEField` routes. Neither requires an R1 artifact, and the staged
`MACELES` route refuses parameter gradients by name. mace-torch is
the reference implementation; Symmetrix does not provide a second routing.
Admitted single-layer models have no R1 stage and use built-in direct
execution. Their capacity plans may still compile or load specialized
M0/M1/R0 operator modules.

CUDA artifact preparation compiles independent R1, M0, M1, and R0 modules in
parallel when they are all needed, then loads and validates them in R1, M0,
M1, R0 order. This whole-model operator pipeline is separate from the
per-stage scheduler described below.

On CPU, low-memory preparation compiles generated R1, M0, and M1 host plugins
concurrently, then loads and validates them in that order.

## Choosing staged or whole-module

`execution_pipeline` selects the evaluation mode: `"whole-module"` (the
default) runs the native whole-module generated evaluation, and `"staged"`
runs the family's staged implementation. `SYMMETRIX_EXECUTION_PIPELINE`
supplies the value only when the argument is omitted; an explicit argument
wins over the environment, which wins over the default. The retired
`execution_mh1_pipeline` keyword, `SYMMETRIX_MH1_EXECUTION_PIPELINE`, and the
`"bundle"` value have no alias.

Staged execution is available for `MACE` (two- and one-layer), a two-layer
`MACEField`, `MACELES`, `MACE_Nonlinear`, and `MACE_Polar` on host, CUDA, and
the qualified HIP gfx targets. `MACE` and
`MACEField` drive the foundation cursor, `MACELES` installs the foundation
bundle in the evaluator while its LES terms stay native, and `MACE_Nonlinear`
uses the MH1 stage bundle. The staged target follows the loaded device, with
CUDA `sm_120` the runtime-qualified reference. `MACE_Polar` mounts that same
stage set (`polar-mh1-backbone-bundle`). MACE-POLAR-1-S, M and L use one,
two and three interactions, respectively. Each product needs its own
`native_tree_stage` block. Re-export the original checkpoint if an older
JSON export lacks these blocks. A rejected staged request reports the
reason and stops. The staged calculator evaluates the Polar terms on the retained
backbone features and seeds the same walk's reverse pass for forces or stress.
Energy-only calls finish after the forward pass. To prepare an admitted
Polar backbone before evaluation, run
`symmetrix prepare polar.json --stages --backend cuda --precision float32`
with the matching CUDA backend installed. Use `host` for CPU and `hip` for HIP.

For large single-device Polar systems, `use_tiled_execution=True` limits
node-program scratch. Set `execution_staged={"tile_rows": 128}` to choose
the tile size. Tiles use the legacy layer-zero kernels. The neighbor graph,
retained node features, Polar update state and PME grids still span the
whole cell. Polar-L also retains the third layer's product adjoint.

A one-layer `MACEField` is also unsupported. Foundation families default to
`dtype="float32"`; one- and two-layer standard `MACE` also serve
`dtype="float64"` on host and CUDA `sm_<arch>` targets (`sm_120` is the
qualified reference) as an availability route whose energy, forces, and stress
match whole-module `MACEKokkos<double>` within `rtol=1e-9, atol=1e-10` on the
qualified shape and width grid (no performance claim is made for FP64 staged).
FP64 staged on HIP device targets and on `MACEField` and `MACELES` refuses by
name.

Two-layer standard `MACE` supports `alchemical=` with one selected head on
both whole-module and staged routes (including untiled joined batches and
single-structure staged tiled execution). Staged `MACEField` supports
single-structure alchemical evaluation in FP32 with the v4 `pre_linear_up`
basis. See {doc}`/reference/python_api` for batch admission and neighbor skins.

### `execution_staged` options

Configure staged-pipeline behavior with the `execution_staged` dictionary
argument (individual legacy keyword aliases are deprecated):

| Family | Key | Values / Default | Purpose |
|---|---|---|---|
| MH-0 (`MACE`, `MACEField`, `MACELES`) | `state_policy` | `"reuse-adjoints-v1"` (default for MACE/MACEField) or `"full-retention-v1"` (always for MACELES) | Control whether adjoints overwrite forward slabs after their last consumer. |
| Two-layer MH-0 (CUDA FP32) | `r1_schedule`, `autotune` | See {doc}`/reference/python_api` | Choose radial schedules or measure candidates during evaluation. |
| MH-0 (`MACE`) | `deterministic` | `False` (default) or `True` | Select fixed-order reverse radial stages, ordered finalize, and ordered stress fold for bitwise repeatability. |
| MH-1 / Polar (`MACE_Nonlinear`, `MACE_Polar`) | `pipeline_walk` | `None` (default: respects `SYMMETRIX_MH1_WALK`, else `"native"`), `"native"`, or `"python"` | Select the native staged walk or the per-call Python reference walk. |
| MH-1 / Polar (`MACE_Nonlinear`, `MACE_Polar`) | `tile_mode`, `tile_rows` | `tile_mode`: `"untiled"` (default) or `"tiled"`; `tile_rows`: `0` (default, auto-select) or positive `int` | Control bounded node tiling on staged MH-1 and Polar (can also be enabled via top-level `use_tiled_execution=True`). |
| MH-1 / Polar (`MACE_Nonlinear`, `MACE_Polar`) | `node_state_policy`, `node_arena_policy`, `l0_route`, `scratch_budget_bytes` | Defaults: `"full-retention-v1"`, `"throughput-v1"`, `"auto"`, `None` | Control MH-1 node state retention (`"reuse-adjoints-v1"` is refused under `staged`), arena reuse, L0 route, and scratch budget. |

On CUDA `sm_80` (A100), set `SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` (opt-in;
accepts `1|true|on` or `0|false|off`) to enable fused FP16x3 tensor-core GEMMs
on admitted staged MH-0 routes.

### Staged tiled execution (`foundation-pipeline-v3-tiled`)

On the foundation-cursor families (`MACE` and `MACEField`),
`use_tiled_execution=True` requests the staged tiled plan
`foundation-pipeline-v3-tiled` (the private
`_debug_execution_plan="foundation-pipeline-v3-tiled"` spelling translates to
the same request). It runs on host and CUDA for one- and two-layer field-free
standard `MACE` (including two-layer alchemical weights in FP32 and FP64),
automatically pins `state_policy` to `"full-retention-v1"`, and evaluates the
walk tile by tile at the evaluator's workspace receiver limit while publishing
the same result keys as the untiled route.

```python
calc = Symmetrix(
    "model.json",
    execution_pipeline="staged",
    streamed_edges="direct",
    execution_profile="capacity",
    use_tiled_execution=True,
)
```

**Graph layout and three-pass walk.** The prepared graph stores only the arrays
the staged walk reads (leaving eight whole-module-only arrays empty, without
binding neighbor offsets, and storing integer shift codes in place of double
edge vectors on device-built graphs). A two-layer walk makes three passes over
type-grouped row tiles separated by two named execution-space fences
(`Dual-layer tiled walk H1 boundary` and
`Dual-layer tiled walk H1 adjoint boundary`):

- **Pass A**: fills a tile's stream, runs ZBL and layer-0 forward
  (`r0_forward`, `gemm_r0_forward`, `m0_forward`, `gemm_h1_forward`), and folds
  ZBL forces and stress.
- **Pass B**: recomputes the tile's layer-0 forward, runs layer-1 forward and
  reverse (`r1_forward`, `gemm_a1_forward`, `m1_forward`, `readout`,
  `m1_reverse`, `gemm_a1_reverse`, `r1_reverse`) over whole-graph `h1` and
  `h1_adj`, and folds the R1 contribution.
- **Pass C**: recomputes the tile's layer-0 primals (`r0_forward`,
  `gemm_r0_forward`), restores its readout skip seed (`m0_scalar_adj`) from a
  graph-sized carry, runs layer-0 reverse (`gemm_h1_reverse`, `m0_reverse`,
  `gemm_r0_reverse`, `r0_reverse`) from the complete `h1_adj`, and folds the R0
  contribution.

Two-layer launch counters are `stage_launch_count == 12*tiles` and
`launch_count == 20*tiles + 1`.

**Refusals and admission.** Staged tiled execution refuses by name:

- field coupling (`MACEField`), `MACELES`, single-layer alchemical weights, and
  models outside one- and two-layer standard `MACE`,
- execution parameter gradients and bound execution observers,
- explicit adjoint reuse (`foundation-pipeline-v3-tiled requires full-retention-v1`),
- a tile size differing from `single_layer_workspace_receiver_limit`,
- `execution_staged={"deterministic": True}` (`execution_deterministic=True does not take a fixed-workspace tiled plan`),
- whole-module calls on a graph built for the staged tiled walk (clear
  `use_tiled_execution` and re-prepare the graph to return to whole-module).

Graph-preparation byte admission sizes the request using the tiled workspace
bound plus fixed model tables and the candidate graph's own arrays (adding
32 B per candidate edge for geometry staging on host-built graphs), so a device
that holds the tiled plan admits the request even when the untiled plan would
not fit. The same plan runs in LAMMPS via `use_tiled_execution yes` beside
`execution_stage_pipeline staged` (one rank under `no_domain_decomposition`,
two ranks on one GPU under `mpi_message_passing`; see {doc}`/user/lammps`).

**Workspace accounting.** `evaluator.foundation_pipeline_report` publishes the
plan id alongside `workspace_estimate_bytes`, `measured_workspace_bytes` (which
agree in exact bytes at the tile limit), `workspace_nodes`, `workspace_edges`,
`workspace_rows_high_water`, and `workspace_edges_high_water`. Graph-sized
terms are the neighbor graph's own arrays, receiver/species offsets,
`row_to_node`/`node_to_row`, and the four density rows (dots and inverses) —
plus, for two layers, whole-graph `h1`, `h1_adj`, and the readout skip-seed
carry. Every other row slab (`phi0`, `a0`, `a1`, `m0`, `phi1`, `m1`, and their
adjoints) is allocated at the tile size, and the compact active stream and
`directed_forces` are allocated at the largest tile's edge count.

No session exercises the deterministic kernels under a tile window — windowed
folds accumulate through `Kokkos::atomic_add` — and the calculator refuses
`execution_staged={"deterministic": True}` with any fixed-workspace tiled plan.
Whole-module bounded-workspace plans (`mh0-single-layer-tiled-v1`,
`mh0-dual-layer-tiled-v1`, `mh0-direct-capacity-y-only`) also refuse under
staged; use `execution_pipeline="whole-module"` for those plans. Under staged,
automatic selection keeps retained harmonics at every graph size, and
`metal=True` refuses by name (Metal has no staged route).

### Staged `MACEField` response properties

Staged publishes the same result keys as the whole-module route for each
family. On two-layer `MACEField`, staged `polarizability` and `becs` are
computed by central finite differences across six perturbed graph-level
electric fields (`E ± h e_s`, step `h = 1.6e-2` in model field units; one
six-evaluation sweep serves both properties when requested together):

- `polarizability`: difference of staged `polarization` divided by `2 h eps0`,
- `becs`: difference of staged `forces` divided by `2 h`.

The construction runs on both host and CUDA targets (`calc.staged_target`
identifies the stage set). `Pipeline` sessions do not publish either response
property.

### Reproducibility and `execution_staged={"deterministic": True}`

On GPU targets (such as CUDA `sm_120`), default staged forces and stress vary
at ULP scale between evaluations of the same graph because reverse radial
stages and the finalize kernel combine partial sums with unordered atomic adds
(observed bound `2e-7` for forces and `1e-10` for stress on the two-layer
alchemical qualification case; energy is bitwise on every round, and the host
backend is bitwise on every staged case).

Pass `execution_staged={"deterministic": True}` alongside
`execution_pipeline="staged"` to select the deterministic staged route:

```python
calc = Symmetrix(
    "model.json",
    execution_pipeline="staged",
    execution_staged={"deterministic": True},
)
```

This overlays the `deterministic` variant on every reverse radial stage in the
model (`r0_reverse`, plus `r1_reverse` for two-layer models) and selects the
ordered finalize and ordered stress fold, guaranteeing bitwise-identical
energy, forces, and stress across repeated evaluations on the same graph and
target on host and CUDA `sm_120` (for one- and two-layer standard `MACE` in
FP32 and FP64, including two-layer alchemical weights).

No `SYMMETRIX_*` environment variable selects it: the `deterministic` staged
option is a calculator argument (and the LAMMPS pair-style keyword
`execution_deterministic yes`), never an environment lookup. Refusals (whose
error messages spell `execution_deterministic`) reject whole-module execution,
MH-1 (`MACE_Nonlinear`, `MACE_Polar`), `MACEField`, `MACELES`, tiled plans
(`use_tiled_execution=True`), and multi-rank staged distributed walks. The R0
deterministic body specializes hidden widths 32 and 64 only; other widths and
unsupported device precisions (e.g., FP64 on HIP) fail by name in the stage
renderer or precision gate. On CUDA `sm_120`, deterministic reverse stages add
roughly 10% evaluation overhead compared to the default atomic variants. With
parameter gradients enabled, the switch orders walk energy, forces, and stress
only; both gradient replay modes (`host` and `kokkos`) are already fixed-order
by construction.

### Neighbor graphs, model shapes, and state policies

`SYMMETRIX_NEIGHBOR_BACKEND` follows the whole-module rules on staged `MACE`
and `MACEField` routes. On two-layer `MACE`, `automatic` selects the native
Kokkos periodic builder on CUDA and HIP whenever `neighbor_skin > 0` and the
cell is fully periodic (at any atom count `>= 1`), and explicit `kokkos`
requests the same builder. One-layer `MACE` and `MACEField` keep the stateful
execution profile and build the neighbor graph on the host (refusing explicit
`kokkos` by name). Explicit `kokkos` with `neighbor_skin == 0` or partial/no
PBC refuses by name. Under the same periodicity and skin conditions,
staged Polar uses the one-atom threshold on CUDA and the 512-atom
threshold on HIP.

`Pipeline.prepare` defaults to `neighbor_backend="host"`.
`PipelineSession.evaluate` defaults to `"automatic"`. Polar sessions keep
the backend chosen at preparation. Prepare a new Polar session to change it.

The staged `MACE` route derives stage shapes from the model:

- **Channels**: positive multiples of 32 from 32 to 256 (`32..256` in steps of
  32) for field-free one- and two-layer models; edge `l_max` in `0..3` and
  hidden `L_max` in `0..2` (including scalar-hidden `L_max=0` models such as
  MACE-OFF23 small).
- **Hidden widths**: R0 hidden width and scalar readout hidden width are read
  from the model (positive integers `<= 256`); the qualified parity grid covers
  R0 hidden widths `{32, 64, 128, 256}` and readout hidden widths
  `{8, 16, 32, 64, 128}`.
- **Status attributes**: inspect `calc.staged_mechanism`
  (`"foundation-cursor"`, `"foundation-in-evaluator"`, `"mh1-bundle"`, or
  `None`), `calc.staged_recipe`, `calc.staged_stage_variants`, and
  `calc.staged_target`.

On staged `MACE` and `MACEField`, MH-0 state defaults to `"reuse-adjoints-v1"`,
overwriting each forward slab with its adjoint once its last forward consumer
finishes. Pass `execution_staged={"state_policy": "full-retention-v1"}` to keep
every forward slab alongside its adjoint. `calc.mh0_state_policy` reports the
active policy and `calc.mh0_state_policy_reason` reports why reuse was
declined (for example under `execution_profile="speed"`). Staged `MACELES`
always uses `"full-retention-v1"` because its charge readout reads row-indexed
staged features through `node_to_row`.

### The tiled plan's memory record

The README's capacity table probes the MACE-OMAT-0 medium checkpoint on
cubic SrTiO3 with a 6.0 Å cutoff and a 0.5 Å neighbor skin. The
checkpoint's own model is two-layer, and the tiled plan now serves that
family; the record keeps a single-layer model at that checkpoint's widths
(128 channels, `r0_basis` 64, three species) on a cell of the same density,
because the single-layer plan's every row slab is tile-sized and the
widths and topology, not the learned weights, carry the README case. That
model's tiled workspace holds 60 B per feature node in
its graph-sized terms — the neighbour graph's own 36 B (the receiver
offsets and the per-species neighbour offsets and active counts), the four
node-indexed density rows' 16 B, and the row/node maps' 8 B — plus a
tile-bounded constant: the tile's row slabs and the largest tile's compact
stream. Those are the plan's accounting, not the walk's live device
memory: the estimate and the accounted peak count the cursor's geometry
staging at the tile, not at the whole-graph extent the cursor holds (the
paragraph after the table). `workspace_estimate_bytes` equals
`measured_workspace_bytes` at every tile limit:

| cell (74 compact edges per feature node) | limit 2 | limit 4 | limit 8 |
|---|---:|---:|---:|
| 40 atoms, 2,960 edges | 118,244 | 234,084 | 465,764 |
| 80 atoms, 5,920 edges | | | 468,164 |

The 40-atom and 80-atom points differ by 2,400 B, the 60 B per feature node
at a fixed tile size, and the 40-atom point at limit 8 exceeds 40 × 60 B by
463,364 B, the tile constant. A two-layer model of the same topology adds
the design's D2 whole-graph slabs, `h1` and `h1_adj`, 2,048 B per feature
node each (4,096 B together), and the readout's skip-seed carry,
`receivers × channels × 4` bytes — 512 B per feature node at 128 channels
in float32 — so its graph-sized term is 4,668 B per feature node
(60 + 4,096 + 512) while its row slabs and edge stream stay the tile's; the
estimate and the accounted peak still agree in exact bytes. On a 32 GiB
device (34,359,738,368 B) that
bound admits 572,654,583 feature nodes in the plan's accounting; it is the
plan's workspace without the neighbour graph's own arrays and the model
tables, which the plan does not count, so it is a bound rather than a cell
size.

The staging the plan leaves at the tile is live at the graph. The cursor
uploads its per-edge geometry staging — four doubles, 32 B per candidate
edge — at the whole-graph candidate extent and holds it for the whole walk,
while the tiled estimate and the accounted peak count it at the tile's
compact capacity; the untiled estimate counts it at the candidate capacity.
At the record's cell the untiled route's own report names that capacity:
`workspace_edges` 2,960 and `workspace_bytes` 2,273,124 against
`logical_workspace_bytes` 2,178,404, and the difference 94,720 B is 32 B ×
2,960. At 40 feature nodes the staging is therefore 2,368 B per feature
node, about 40 times the stated 60 B, so the same cell's live figure is
60 B + 2,368 B = 2,428 B per feature node, and with the 463,364 B tile
constant a 32 GiB device admits 14,151,266 feature nodes
((34,359,738,368 − 463,364) / 2,428, 1,156 B left over). That corrected
figure is still a bound: it leaves out the neighbour graph's own arrays and
the model tables, as the plan's figure does.

Beside it, the untiled staged route at the same cell holds 54,460 B per
feature node in its logical accounting (`logical_workspace_bytes` 2,178,404
at 40 atoms and 4,356,804 at 80), which admits 630,916 nodes in 32 GiB, and
the README's measured whole-module dual-layer tiled plan reaches 4,152,920
atoms on 32 GB.

On device-built graphs, storing integer shift codes instead of double edge
vectors reduces the prepared graph's own arrays to 24 B per directed edge
(12 B on host-built graphs); inspect view extents without touching the device
via `evaluator.execution_prepared_graph_extents`. On large periodic cells,
staged tiled execution is a capacity mode (trading roughly 1.2–2.5× per-atom
time at moderate tile sizes for substantially lower peak device memory when
the untiled plan does not fit).

### Execution observers

`evaluator._set_factorized_observer(enabled, max_bytes=256*1024*1024)` is the
evaluator-level observer switch, and it is admitted on the staged MH-0 `MACE`
and `MACEField` routes as well as on the generated whole-module direct route.
On the staged route the contract is the cursor's, not the whole-module
observer's: after `run_all()` the route copies the walk's retained fields —
`phi0`, `a0`, `m0`, `h1`, `phi1`, `a1`, `m1` and their adjoints, the fields its
state summary lists — from the cursor's state into evaluator-owned host
storage. `evaluator.foundation_pipeline_observer` returns one entry per field
with its `shape`, `ready`, `bytes`, and `array`; the calculator publishes the
same mapping under the `factorized_observer` result key. `bytes` is the exact
held size, and `max_bytes` bounds the sum: a field the walk did not retain, or
one the budget cannot hold, is published with `ready` false and an empty
`array`.
Enabling the observer pins `full-retention-v1`, because a forward field must
stay valid beside its adjoint; an explicit
`execution_staged={"state_policy": "reuse-adjoints-v1"}` is refused by name
while the observer is on, and enabling the observer while that policy is
pinned is refused by name; an observer-enabled evaluator keeps the host
neighbor builder. The observer is off by default and costs nothing when off.
Per-l R1 tile states and before/after force deltas are not published on the
staged route; that remains a named gap. The published A0/A1 products are the same
quantities the whole-module observer publishes as `r0_output`/`output` and
their adjoints, but in the cursor's element order: l-major slabs
`(l, receiver row, m, channel)` over the species-sorted receiver rows, against
the whole-module capture's `(node, harmonic, channel)` in atom order. The two
routes therefore hold one multiset in two element orders, and parity with the
whole-module observer is asserted over the sorted values where the quantities
coincide. The `MACELES` foundation-in-evaluator route refuses the observer by
name, because it has no cursor whose retained fields it could copy.

### Staged parameter gradients

`evaluator.set_execution_parameter_gradients(enabled, max_bytes=256*1024*1024)`
is admitted on the staged MH-0 `MACE` and `MACEField` routes and serves
whole-module's parameter-gradient groups minus the two compact
density-network families: `H0_weights`, `A0_weights.l{0..l_max}`,
`A1_weights.l{0..l_max}`, `compact_radial.R0.weights.{0..}` and
`compact_radial.R1.weights.{0..}` — thirteen groups on the two-layer
model — the `R1` and `A1` groups only when the model has an `R1`. The
compact density-network families `compact_radial.A0.weights.*` and
`compact_radial.A1.weights.*` are refused by name on a model that carries
the networks: the staged replay does not chain the density networks, and
whole-module computes both families from the density adjoints. A
single-layer staged model serves its `R0` network group
with `H0` and `A0`, while whole-module refuses gradients for models without
an R1 compact network, so single-layer models have no whole-module reference
and their chain is covered by the finite difference alone.
`evaluator.execution_parameter_gradient_group(name)` returns one published
group and raises for a name the model does not carry, with a message naming
the staged route and the served groups. After a completed walk,
`evaluator.execution_parameter_gradients()` carries the same
`symmetrix.execution.parameter-gradients` schema as whole-module — version 1,
`dtype` float64, the group names, layouts and shapes — with a staged-specific
`parameterization` (`"staged-table-fold-v1"`), `coverage`
(`"staged-reverse-pass-replay"`) and `source_checkpoint_mapping`
(`"R0-A0-H0-A1-R1-staged-table-fold"`). The values are a replay over the
walk's retained forward and adjoint slabs after the reverse pass, on the
chain the modes share: `phi0` and
`a0_adj` for the `H0` and `A0` groups, chained through the transpose of the
table fold that builds the staged R0 table from whole-module's `H0_weights`
and `A0_weights` and through the chain's `projection · dQ` and
`A0 · dQ^T` products; the `A1` group from the transpose of the a1 forward GEMM
over the retained `phi1` and `a1_adj` slabs; the `R0` network group from the
retained `phi0_adj` basis adjoint; and the `R1` network group from the
second-interaction fold's transpose over the retained `phi1_adj`, `h1` and
edge harmonics. The recorded tolerance against the whole-module FP64 replay
is `rtol=1e-3, atol=1e-14` on host and on the device (measured two-layer
maxima on host: 7.5e-15 absolute, 1.9e-4 relative), and the chain is also
pinned against a central finite difference in weight space
(`test_staged_parameter_gradients.py`). Every group runs on `sm_120`:
measured on one NVIDIA GeForce RTX 5090 (driver 610.43.02, compute
capability 12.0), the staged route against whole-module on the same backend
showed a maximum absolute difference of 1.2e-14 and a maximum relative
difference of 9.5e-4, and the device staged route against the host staged
route 4.6e-15 absolute and 1.1e-3 relative, gated in the device test at
`rtol=1.0e-2, atol=1.0e-13` — one-model measurements with the device named,
no speed claim. With gradients enabled, an evaluation admitted through the
distributed staged entries is refused before anything is published, with the
message "Foundation pipeline parameter gradients are not gathered across
ranks on a distributed staged walk." (Gradients enabled mid-walk meet the
same refusal at the replay head; the throwing finish abandons the walk.)
Enabling gradients pins `full-retention-v1`: an explicit
`execution_staged={"state_policy": "reuse-adjoints-v1"}` is refused by name
while they are on, and enabling them while that policy is pinned is refused by
name; the staged `MACELES` foundation-in-evaluator route refuses them by
name. Gradients are off by default and cost nothing when off.

The replay that computes them has two modes, selected with
`evaluator.set_execution_parameter_gradient_replay("host" | "kokkos")`
and read back through the `execution_parameter_gradient_replay` property
(any other value is refused by name). `host` stays the default because it is
the exact reference the parity tests compare against; select `kokkos` for
higher throughput or when a large cell exceeds the `host` replay's host-bytes
budget (the refusal names `kokkos`). In `host` the replay mirrors the walk's
per-node and per-edge slabs to the host and runs the folds as host loops and
the chain's products through the host BLAS path. In `kokkos` the two per-edge
network folds run as a
fixed-order two-phase Kokkos reduce on the evaluator's execution space,
in chunks of 16 compact edges. Phase one launches one work item per (edge
chunk of a spline coefficient cell, table function); the item sums its
chunk's edges in compact edge order into a partials entry it alone writes.
Phase two launches one work item per (cell, cubic order, function); the
item combines the cell's chunk partials in ascending chunk order and
writes the coefficient adjoint table entry once. No atomics reach a
coefficient table or a partials table, so a `kokkos` replay is bitwise
repeatable. Neither mode changes with the `deterministic` staged option: the
replay is fixed-order by its own construction on both — `host` as a
serial host loop, `kokkos` as the fixed-order two-phase reduce above — so
the switch orders the walk's energy, forces and stress and leaves the
gradient values and their summation order as they are. Its summation
order differs from the host fold's, so the
`compact_radial.*` groups agree with the `host` replay within
`rtol=1e-10` and `atol=1e-12*max(abs(host group))`, while every other
group keeps its comparison and `host` remains the exact reference. `dQ`
and the `A1` group come from double GEMMs over double copies of the
retained slabs on the execution space, and the small results are
downloaded once and scattered on the host; no per-node or per-edge slab
is mirrored to the host.

After the folds both modes run one chain. The
`A0_weights.l*` group is the elementwise sum over neighbours of `H0`
times the `projection · dQ` product, computed as two products through
the GEMM path the forward staged products use — a device GEMM on a
device backend, the host BLAS path on the host backend — with the old
nest's reduction index as the GEMM's `k` index: `projection` `(input ×
basis)` against the `(basis × out)` `dQ` block, then `A0` `(channel ×
channel)` against an explicit `(out × basis)` transposed copy of `dQ`
(the host tile policy has no transposed-weights arm, so every policy gets
one shape). The `H0_weights` and projection-adjoint groups are the
elementwise kernels over those products, one kernel each. The operands,
products and deltas live in evaluator-owned views that keep their
capacity across replays; every kernel writes every element the pass
reads, so a smaller replay never reads stale work. The replay's retained
double and transposed copies (six evaluator-owned views, grown like the
chunk views) carry the same rule.
The chain reads evaluator-owned caches, rebuilt when their key changes
and never shared between models: the Phi1 host mirrors (seven of the
model's nine tables) keyed by the Phi1 tables' data-pointer identity;
the per-pair factorized `R0` tables keyed by the species pair, cleared
when the compact model's identity changes; the network forward
activations keyed by (network, species pair), their model identity and
the reverse extent; and the `R1` term table keyed by the node count and
the per-`l` path counts. In `host` the same chain runs on the host
execution space — the products through the host BLAS path, the
elementwise kernels over them, and the folds as host loops — so it stays
the exact reference on one chain. Contract A — `compact_radial.*` within
`rtol=1e-10` and `atol=1e-12*max(abs(host group))`, and a `kokkos`
replay bitwise repeatable — is unchanged. The two
`A0` groups moved in the last bit when the chain's products became
GEMMs — the GEMM reduces over `k = basis`, then the neighbour sum,
against the old `(basis, out)` nest — with a maximum relative difference
around `1e-13` on the two-layer capture and every other group bitwise
equal before and after, within contract A.

The scratch budget (`max_bytes`, default 256 MiB) bounds host bytes only; in
`kokkos` mode, execution-space double copies are allocated outside that host
budget (so an undersized GPU raises a CUDA allocation error rather than the
named `ValueError`), while the two-phase chunk partials and coefficient tables
still count against `max_bytes`. Selecting `kokkos` substantially reduces
host-memory pressure and per-atom gradient replay cost on large cells compared
to the default `host` reference replay. Parameter gradients select the
`factorized_state` execution profile, so the neighbor graph uses the host
builder.

A staged one-layer `MACE` evaluation also admits a prepared graph whose
receivers are a subset of its feature nodes (`_prepare_factorized_graph` with
the keyword-only `num_receivers`, `receiver_feature_indices`, and
`feature_types`), the half-neighbor shape a LAMMPS rank holds under
`mpi_message_passing`. A ghost feature node owns no row: every staged slab stays
sized by the receivers, `foundation_pipeline_node_to_row` maps a ghost to `-1`,
and `atom_forces` carries one row per feature node, so a ghost row holds what
its sources contribute and LAMMPS's own reverse communication assembles the
rest. `foundation_pipeline_report["distributed_shape"]` is
`"single_layer_ghost_features"` on such a graph and `"none"` otherwise. The
unpinned state policy resolves to `full-retention-v1` there, and a pinned
`execution_staged={"state_policy": "reuse-adjoints-v1"}` is refused by name
when the graph is prepared. The report's byte estimates are keyed on the
receivers and grow only by the inverse row map, four bytes per feature node.
Two-layer staged refuses this shape by name until its hidden-state exchange
exists.

## Batched fixed-cell relaxation with TorchSim

Use native TorchSim FIRE to relax a queue of independent periodic structures.
An active batch can contain mixed atom counts and compositions from the
model's supported species. Converged structures leave the batch and pending
structures fill the available slots.

Install the optional driver into your Symmetrix-XL environment:

```bash
uv pip install torch-sim-atomistic==0.7.0
```

Choose a PyTorch installation that supports your selected device. With the
matching Symmetrix CUDA backend installed, run the
{download}`complete example <examples/torchsim_relax.py>` from the repository root:

```bash
SYMMETRIX_BACKEND=cuda13-sm120 python docs/user/examples/torchsim_relax.py \
    model.json input.extxyz relaxed.extxyz \
    --fmax 0.05 --steps 200 --max-active 100 --max-atoms 10000
```

Use `SYMMETRIX_BACKEND=cpu` for OpenMP. Here `model.json` is a standard
staged MH0 export (see {doc}`models`), and `input.extxyz` contains fully
periodic, unconstrained structures with fixed cells. Each system must fit
the atom budget on its own. Start with smaller active limits if GPU memory
is limited.

The example uses the public Python interface:

```python
from ase.io import read, write
from symmetrix.torchsim import TorchSimModel, relax

cells = read("input.extxyz", index=":")
with TorchSimModel("model.json", cells, skin=0.5) as model:
    relaxed = relax(
        model, cells, fmax=0.05, steps=200, max_active=100, max_atoms=10000
    )
write("relaxed.extxyz", relaxed)
```

Each trajectory retains its own FIRE state and stops when its maximum atomic
force is below `fmax` or its individual step limit is reached. The output
file preserves input order, energies and forces, and includes `input_index`,
`steps`, `max_force` and `converged` metadata. Structures that reach the step
limit are included so they can be inspected or continued.

CUDA FIRE and the bulk position, energy and force arrays stay on the device.
Python handles queue management and per-system convergence data. A packing
change rebuilds active neighbor graphs, while unchanged batches reuse their
native neighbor cache. The tensor interface synchronizes the PyTorch and
Kokkos execution before returning. Use `--bridge host` to compare the ASE/NumPy
staging path. See the {doc}`/reference/python_api` for the precision, ownership
and tensor interface contracts.

## Radial stage tuning and table reuse

For two-layer MH0 CUDA FP32 staged execution, opt in to autotuning with the
calculator's staged options.

```python
from symmetrix import Symmetrix

calc = Symmetrix(
    "model.json",
    dtype="float32",
    execution_pipeline="staged",
    execution_staged={"autotune": True},
)
atoms.calc = calc
atoms.get_forces()
print(calc.autotune_report())
```

The tuner measures R0 and R1 forward and reverse independently and checks each
candidate's numerical agreement. R0 varies the number of edges staged at
once. R1 also varies block or warp ownership, inner-loop unrolling, and
angular partitioning. To tune only R0, pass
`execution_staged={"autotune": ["r0_forward", "r0_reverse"]}`.
With deterministic execution, select forward stages explicitly to preserve the
deterministic reverse variants.

Use a representative structure for the first evaluation. Each selected stage
tunes on its first nonempty launch window, which may be one tile of a larger
evaluation. The initial call can take longer and needs temporary output
storage for numerical comparison. Subsequent evaluations reuse the selected
configuration. A new process also reuses a valid decision stored under
`schedules/` in its JIT cache. The decision is architecture- and
artifact-specific and is currently shared across different atom counts,
species sets, and neighbor degrees. Choose a fresh `SYMMETRIX_JIT_CACHE`
if a substantially different workload warrants retuning.

The default staged recipe is unchanged; autotuning occurs only when requested
through the staged options or the corresponding stage variants. For manual R1
schedule selection, candidate details, and cache diagnostics, see
{doc}`/reference/python_api`.

For composition-changing workloads such as structure screening, reuse one
calculator for the same model. MH0 compact radial evaluators and MH1
pair-spline evaluators retain recently prepared element-pair and assembled
species-set tables. MH0 shares symmetric pairs, and MH1 uses directed pairs.
Changing positions or atom counts with the same active species can reuse the
tables. Revisiting a set or adding a species also benefits from previously
retained pairs.

```python
print(calc.radial_table_cache_report())
calc.set_radial_table_cache_limits(
    max_pair_bytes=256 * 1024**2,
    max_pair_entries=1024,
    max_set_bytes=128 * 1024**2,
    max_set_entries=4,
)
```

These are the default limits. Least-recently-used entries are evicted as
needed. Set the byte or entry limit of a cache to zero to disable its
retention. Active evaluation storage stays alive independently of the cache
limits. MH1 staged two-layer calculators also retain converted launch tables
under an independent assembled-cache budget. Numerical radial tables are held
in memory for the lifetime of their owner. The JIT cache stores compiled
artifacts and tuning decisions across processes.

## Staged source-keyed preparation

Runtime JIT is the primary staged lifecycle. Each generated stage source is
identified by the SHA-256 of the semantic generated source: the exact source
with exactly one delimited, query-only metadata block removed. No bundle key,
request key, model-file hash, or path participates. MH0 has five stage sources
for a one-interaction model and nine for a two-interaction model. MH1 has
nine, seventeen, or twenty-five for one, two, or three interactions,
respectively. Identical semantic source reuses an existing artifact, and
changed semantic source produces a different key.

Resolution is independent per stage and ordered: explicitly requested
source-retaining roots, installed source-free package roots, the user stage
cache, then compile-on-miss. Cold preparation compiles only the missing stages.
Warm reuse validates and loads existing entries without invoking a compiler.
For MH1 forward execution, the zero-input check between each h stage's
internal up projection and its exported interlude runs once per admitted
bundle generation and workspace/layer. Bundle reloads and cross-evaluator
workspace reuse revalidate; later evaluations still launch the real h stage
and omit only the redundant probe.

A rejected native MH0 bundle load records the first refusal's text in
`evaluator.foundation_pipeline_report["rejection_reason"]`, restores the
previous native policy, and raises. A successful load on the same evaluator
clears the field. Select `execution_pipeline="whole-module"` explicitly to
evaluate through that route after a staged admission failure.

At most four workers compile distinct missing stages concurrently by default,
bounded by the number of missing stages. The standalone command accepts
`--stage-jobs 1`, and a LAMMPS `stage_prepare_request` document may set
`stage_jobs` to `1`, for sequential debugging. Cache and package hits do not
consume a worker, and the worker count is never part of identity.

Installed package entries contain only the artifact and a per-stage manifest;
they carry no generated source, and their recorded source hash is trusted
release provenance. Package roots are read-only, and a cache root equal to or
inside a package root is refused before any probe or compiler runs. Writes
always go to the user stage cache.

Host CPU stages are key-bearing on the effective host target. `automatic`
probes native then portable (x86-64-v3) candidates without invoking a compiler;
`native` and `portable` are single candidates, and portable bytes are never
published under a native key. For an explicit host-tier override, use a stage
package built with `SYMMETRIX_JIT_HOST_TARGET` set to the same tier. Device
artifacts must match the loaded CUDA or HIP architecture.

The default host `eb_tiled` `r1_forward` body evaluates only cubic spline
values: its sole tensor output is `phi1`, so it does not emit derivative scratch
or derivative arithmetic. The value expression keeps its Horner order. The
reverse bodies retain their own derivative evaluation; the opt-in
`deterministic` reverse and every device renderer are unchanged.

The default host `baseline` `r0_forward` body computes each Phi0 angular
offset once per row, species, and `lm`, then writes each 32-lane half with the
basis index as the innermost loop so consecutive stores are contiguous. Its
per-edge spline and harmonic arithmetic and the edge order accumulating into
each element are unchanged. The reverse bodies, `upstream_v03` renderers, and
device paths retain their previous emission.

The default host `baseline` `m0_forward`, `m0_reverse`, and `m1_reverse` bodies
compute component offsets once per row and evaluate their per-channel DAGs in
SIMD channel loops. Reverse stages buffer row-local channel adjoints, then run
the double density reduction and input-adjoint stores in their original
channel/component order. The DAG arithmetic is unchanged, but results can move
by single ulps against the previous scalar build; parity remains within 1e-6
for energy, 1e-4 for forces, 5e-6 for stress, and 1e-5 for polarization.
`m1_forward`, the `upstream_v03` renderers, and device paths retain their
previous emission.

The host foundation GEMMs between the stages run through a row-blocked kernel
from two host workers up; one worker keeps the whole product and one BLAS call
per product, as before. `SYMMETRIX_HOST_GEMM_BLOCKED` selects the policy and is
read once per process: `automatic` or unset applies the worker rule, `on`, `1`,
or `true` selects the kernel at one worker too, `off`, `0`, or `false` never
selects it, and any other value is refused by name. The kernel serves plain
weights only, so the transposed A1 reverse launch stays on BLAS. It serves the
single-precision staged walk only; the FP64 staged walk and the gradient
launches keep their previous policy, and a double walk never requests a
blocked selection (`runtime.host_blas.foundation_gemm_blocked_selected`
reports the worker rule at the initialized host concurrency alone, without the
precision gate). It contracts its multiply-adds and sums each output element
in one fixed order, so results can differ from BLAS at the last bit and do not
depend on the worker count. At one worker the default is identical to the base
route. Where the kernel runs, forces are within 1e-4 eV/A (largest measured
8.2e-7), stress within 5e-6 (largest 2.0e-9), polarization within 1e-5
(largest 1.3e-9), and the total energy within 1e-7 eV per atom (largest 1.7e-5
eV on 5000 atoms, 3.4e-9 eV per atom). At four host workers on 5000-atom
SrTiO3 supercells the walk takes 5.3% less time for one-layer MACE and 2.7%
less for two-layer MACE than with `SYMMETRIX_HOST_GEMM_BLOCKED=off`; MACEField
does not change beyond the spread between JIT cache instances. Those two
figures were measured on the merged route, with
`SYMMETRIX_HOST_GEMM_BLOCKED=off` as the reference, across five JIT cache
instances per arm. At one worker nothing changes by construction.

Run the optional standalone prebuild only after a native build produced the
prepare executable:

```bash
python tools/symmetrix_build.py stage-package \
    --model model.json --pipeline mh1 --target host \
    --output-root /path/to/stage-package --stage-jobs 4
```

The command invokes the same native resolver, source hashing, scheduler, and
loader as runtime preparation. Public `prepare_model` and standalone
preparation require that native engine. A private Python request-keyed
renderer remains only as a legacy parity-test oracle;
`SYMMETRIX_JIT_PREPARE_BACKEND=python` is refused by the public API and is not
a supported runtime or standalone fallback. `--pipeline` is `mh0` or `mh1`;
`--target` is `host`, `sm_120`, or a gfx architecture (for example `gfx1151`);
`--stage-jobs` defaults to four. Add `--wheel` and `--output-wheel` to inject a
validated source-free package into a new wheel.

Stage packaging is standalone: the former CMake stage-prebuild planner and
targets are removed, and the command is never a configure-time or build-time
dependency.

Generated operator resolution normally tries a matching artifact installed
with the backend package, then a validated user-cache artifact, then runtime
generation. There is one temporary exception while the frozen M0/R0 retirement
gates remain open: for an eligible low-memory M0 or R0 node whose frozen
built-in is admitted, the shadow-qualification path tries an exact installed
artifact first when one is available, but may choose the built-in after an
installed miss or rejection, before consulting cache/runtime. It may also
choose the built-in immediately when that package mode installs no candidate
for the stage. Direct execution does not silently change algorithms when
specialization is unavailable. Installed and runtime-generated
artifacts use the same canonical implementation and identity. Their origin is
reported separately as `prebuilt`, `cache`, or `runtime`; the frozen built-in
has a null artifact origin.

Portable CPU (`x86-64-v3`) and CUDA 13 `sm_120` release wheels are built with
`--prebuilt-operator-artifacts full` (the 32-artifact foundation R1/R0/M0/M1
operator catalog) and also include nine FP32 MH0 source-free stage artifacts
for compatible model contracts. Other CUDA release wheels and default source
builds include the six verified MACE R0 artifacts (`--prebuilt-operator-artifacts
r0`), and HIP source builds include MACE artifacts only. Artifact selection
compares the exact resolved layer, irrep/channel, angular, tensor-product,
radial, and normalization descriptor; paths and learned values are not
selection keys.
For capacity specialization, exact installed M0/M1/R0 artifacts are preferred.
When a contract-backed module is missing, the runtime compiler generates and
caches it in `SYMMETRIX_JIT_CACHE` for the selected backend; compiler or load
failures are reported rather than silently retaining a builtin operator or
switching backends. Models with uncommon architectures or weighted-edge
contracts compile their exact missing artifacts on first use and reuse them
from the same cache. A runtime compiler is required unless every required
stage has an exact installed artifact or was prepared earlier.

R0 diagnostics describe four independent questions. `r0_implementation` is
`generic` or `generated`; `r0_backend` is `host`, `cuda`, or `hip`;
`r0_artifact_origin` is `prebuilt`, `cache`, `runtime`, or null; and
`r0_schedule`, `r0_profile`, and `r0_module_id` identify the selected generated
schedule and canonical artifact. Do not treat origin or a loader filename as
an implementation name. The temporary frozen R0 qualification oracle has no
artifact origin and remains in the package because the CPU and HIP retirement
gates remain open. The exact-current CUDA retirement campaign has passed.

Prepare a direct host artifact before a reproducible CPU deployment:

```bash
export SYMMETRIX_JIT_CACHE=/path/to/jit-cache
symmetrix_prepare_jit_host_artifact \
    --model srtio3-mace.json --precision float32
```

On Linux, the cache must be on a filesystem supporting atomic no-replace
rename. Local ext4 and tmpfs are suitable; some parastor and Lustre
installations on older kernels are not. Prefer a node-local cache such as
`/dev/shm`. As an explicit degraded alternative, set
`SYMMETRIX_JIT_PUBLISH=lock-fallback` to use lock-file publication with a small
cross-process race window.

For explicit `dtype="float64"` evaluation, prepare the corresponding artifact
with `--precision float64`.

Symmetrix serves one prepared direct route. Use mace-torch for the reference
implementation. A direct evaluation can run without a compiler when every
required artifact is available. A missing artifact needs a compatible compiler.

`capacity` ranks qualified internal MH-0 plans using an advisory device-memory
estimate. It chooses the fastest estimated fit; when no candidate fits, it
attempts the smallest qualified plan and lets the allocator determine final
feasibility. `execution_profile="speed"` fixes the backend-qualified throughput
plan without considering available memory. For standard compact MACE, that
plan retains harmonic gradients, reuses eligible MH-0 state, and recomputes
readout state. For larger graphs, CPU and CUDA FP32 select Y-only harmonics
when that qualified path is faster. FP32 also uses compact unit-direction
geometry. FP64 retains Cartesian geometry; CUDA FP64 and HIP retain harmonic
gradients.
Bounded fixed-workspace plans require the separate
`use_tiled_execution=True` opt-in and admit FP32 and FP64 ordinary MH0
standard MACE on CUDA and HIP builds. Multi-rank HIP remains unqualified.
MACEField and MACE-MH-1 do not support fixed-workspace plans. They are
excluded by default. In LAMMPS MPI, the
ordinary two-layer standard-MACE plan uses the existing forward-H1 and
reverse-H1-adjoint exchanges between its three tiled phases. Its receiver and
edge workspace is bounded, while the hidden state remains proportional to the
local-plus-ghost feature count. Two-layer execution requires a
precision-matched generated device artifact with tiled R1 support.

```python
from ase.spacegroup import crystal
from symmetrix import Symmetrix

calc = Symmetrix(
    "srtio3-mace.json",
    execution_profile="capacity",
    use_tiled_execution=True,
)
a = 3.905
atoms = crystal(
    symbols=["Sr", "Ti", "O"],
    basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
    spacegroup=221,
    cellpar=[a, a, a, 90, 90, 90],
)
atoms.calc = calc
atoms.get_forces()  # prepares the graph
print(calc.execution_plan)  # MH-0 graph-time report
```

`low_memory=True` and `low_memory=False` remain compatibility spellings for
`capacity` and `speed`. Every documented streamed-edge spelling resolves
through one explicit alias table before the native call: `direct` (with the
compatibility aliases `factorized` and `direct_streamed`) and the temporary
compatibility request `auto`, which also selects `direct`. `factorized` and
`direct_streamed` alias `direct` and change an otherwise-`capacity` request to
the old `speed` behavior; use literal `direct` for capacity behavior. mace-torch
is the reference implementation and the comparison path. The public mode and
backend matrix is in {doc}`/reference/execution_support_matrix`; implementation
architecture is described in {doc}`/streamed_edge_execution`.

The graph-time execution-plan report currently covers MH-0 MACE and MACEField.
MH-1 direct execution has its own qualified policies but does not yet expose
the corresponding planner report. Direct execution
fails closed on a stale ABI, missing capability, wrong target, or missing exact
artifact; mace-torch remains the reference implementation and comparison
oracle.

## MH1 native stage timing

The MH1 staged composition can record where an evaluation spends its time. The
record is opt-in and off by default. Set `SYMMETRIX_MH1_STAGE_TIMING` to a value
whose first character is neither NUL nor `0` before the evaluator is
constructed, or call `evaluator.set_mh1_stage_timing_enabled(True)` at any
time; the read-only property `evaluator.mh1_stage_timing_enabled` reports the
current setting.

With timing disabled, each stage body executes directly: no fence, clock read,
allocation, or string work, and the reports carry no timing record
(`report["stage_timing"] is None`). With timing enabled, the last native forward
and reverse reports carry `stage_timing`, a mapping from a fixed stage name to
`{"count", "last_seconds", "cumulative_seconds"}`:

- forward stages: `begin`, `e`, `h0_up_interlude`, `h0_forward_probe`,
  `r0_forward`, `h0_forward`, `h1_up_interlude`, `h1_forward_probe`,
  `r1_forward`, `h1_forward`, `readout`, `energy_tail`;
- reverse stages: `begin`, `h1_reverse`, `m1_reverse`, `r1_reverse`, `fold`,
  `h0_reverse`, `m0_reverse`, `r0_reverse`, `zbl`, `node_forces`, `stress`.

Times are seconds of host-observed stage wall time. `count` is the number of
completed executions in that composition. The h probes and the message proofs
are memoized per admitted bundle and workspace, so on a warm evaluation their
count is zero and no time is reported: an absent stage is never rendered as a
zero duration. A model without the ZBL arm likewise keeps `zbl` at count zero;
the direct `_execute_mh1_pipeline_reverse` binding runs the same evaluator entry
point, so its record carries `zbl` too.

Enabled timing fences around every stage, which serializes device work and
perturbs the execution it measures. Never compare a stage sum with a disabled
whole-evaluation wall time, and never use these numbers as a throughput
measurement. The stage sum also excludes the walk's work outside the two
compositions (neighbor harmonics and execution-space mirrors, parameter fill,
and the final deep copies); that work appears as the residual between an
evaluation's wall time and the forward plus reverse stage sums.

The record travels in the existing report dictionaries: the direct
`_execute_mh1_pipeline_forward` and `_execute_mh1_pipeline_reverse` bindings and
the walk's `_mh1_walk_forward_report_for_testing` and
`_mh1_walk_reverse_report_for_testing` accessors. No benchmark schema change is
needed; consumers that do not read `stage_timing` ignore it.

## Fine-tune a staged potential on DFT cells

For an EDDP or AIRSS iteration, start with a compact two-layer MACE-OMAT-0
export covering every element in the batch. Keep each DFT reference on
the same energy baseline as the starting potential. `DirectMACEEnergyTrainer`
defaults to `dtype="float64"`, `execution_pipeline="staged"`, and
`trainable="easily-trainable-v1"` (also accepts `"readout-only"`). In this
example `cells` contains periodic ASE structures with stored DFT results:

```python
from symmetrix import DirectMACEEnergyTrainer, Symmetrix

trainer = DirectMACEEnergyTrainer("omat.json")
trainer.configure_optimizer(optimizer="adamw", learning_rate=1e-6)
energies = [a.get_potential_energy() for a in cells]
forces = [a.get_forces() for a in cells]
stresses = [a.get_stress() for a in cells]
for epoch in range(5):
    metrics = trainer.step_energy_force_stress_batch(
        cells, energies, forces, stresses,
        energy_normalization="per_atom", stress_weight=100.0,
    )
    print(metrics["energy_rmse"], metrics["force_rmse"], metrics["stress_rmse"])
trainer.save_training_state("iteration.npz")
trainer.save_model("specialized.json")
calculator = Symmetrix("specialized.json", execution_pipeline="staged")
```

Supply energies in eV, forces in eV/Å, and tensile-positive ASE stresses in
eV/Å³ ordered `(xx, yy, zz, yz, xz, xy)`. Choose loss weights using the target
accuracy in each unit and check held-out cells before another search.
The metrics describe predictions before the update.

A joint force-and-stress step runs one base walk plus **one combined
central-difference pair** on the same candidate graph (mixing force and stress
tangent directions into a single perturbed pair when both are active). Force
directions use a maximum atomic displacement of 0.0003 Å in FP64 or 0.002 Å in
FP32; stress directions use symmetric strain with spectral norm 0.0001 or 0.001
respectively. Each cell has its own volume and direction normalization, and the
trainer strains the cell and positions together including periodic images.
Override these steps with `displacement` and `strain`. Four times the
displacement must fit within `neighbor_skin`, and strain times the candidate
cutoff must be strictly smaller than the skin. Zero residuals skip the
directional pair.
