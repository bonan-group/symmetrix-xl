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

A one-layer `MACEField`
refuses by name too. Foundation families
default to `dtype="float32"`; the two-layer standard `MACE` family also serves
`dtype="float64"` on the host and CUDA `sm_120` targets as an
availability route: its energy, forces, and stress match whole-module
`dtype="float64"` (`MACEKokkos<double>`) within the recorded tolerance
(`rtol` 1e-9, `atol` 1e-10) on the default shape and the default-profile
width grid, and no performance claim is made for it. FP64 staged on the
HIP device targets and on `MACEField` and `MACELES` refuses by name.
Two-layer standard `MACE` supports `alchemical=` with one selected head
on both whole-module and staged routes. Joined alchemical batches use
these untiled routes. Staged `MACEField` supports single-structure
alchemical evaluation in FP32 with the v4 `pre_linear_up` basis.
See {doc}`/reference/python_api` for batch admission and neighbor skins.

On the foundation-cursor families (`MACE` and `MACEField`),
`use_tiled_execution=True` is the explicit request for the staged tiled
plan `foundation-pipeline-v3-tiled` (the private
`_debug_execution_plan="foundation-pipeline-v3-tiled"` spelling translates
to the same request): the route serves it on host and CUDA for
one- and two-layer field-free standard `MACE` only, pins the MH-0 state
policy to `full-retention-v1` itself, and runs the staged walk tile by tile
at the workspace receiver limit — the plan's tile size — publishing the
same result keys as the untiled route. The graph it prepares carries only
the arrays the staged walk reads: eight arrays that only whole-module
code reads are left empty, the neighbour offsets are not bound, and a
device-built graph stores integer shift codes in place of double edge
vectors (the same formula the whole-module tiled plans use). The request's
own requirements are
`streamed_edges="direct"` and `execution_profile="capacity"`, so the
calculator keywords are `Symmetrix(model, execution_pipeline="staged",
streamed_edges="direct", execution_profile="capacity",
use_tiled_execution=True)`; the plan id is
`foundation-pipeline-v3-tiled`. A two-layer walk makes three passes over
the type-grouped row tiles. Pass A fills a tile's stream, runs ZBL and the
first layer's forward (`r0_forward`, `gemm_r0_forward`, `m0_forward`,
`gemm_h1_forward`), and folds the ZBL forces and stress; pass B recomputes
the tile's first-layer forward, runs the second layer's forward and
reverse (`r1_forward`, `gemm_a1_forward`, `m1_forward`, `readout`,
`m1_reverse`, `gemm_a1_reverse`, `r1_reverse`) over the whole-graph `h1`
and `h1_adj`, and folds the R1 contribution; pass C fills the stream once
more, recomputes the tile's own first-layer primals (`r0_forward`,
`gemm_r0_forward`) — the reverse's value-stack rebuild reads `a0`, which
pass B left at the last tile's rows — restores the tile's readout skip
seed (`m0_scalar_adj`) from a graph-sized carry, runs the first layer's
reverse (`gemm_h1_reverse`, `m0_reverse`, `gemm_r0_reverse`,
`r0_reverse`) from the complete `h1_adj`, and folds the
R0 contribution. Two named execution-space fences separate the passes —
`Dual-layer tiled walk H1 boundary` between the first and the second,
`Dual-layer tiled walk H1 adjoint boundary` between the second and the
third, so every tile's `r1_reverse` must land in `h1_adj` before any
`gemm_h1_reverse` reads it — and `h1_adj` is zeroed once, before pass B's
first tile. The two-layer launch counters are `stage_launch_count ==
12*tiles` (the rendered-module launches) and `launch_count == 20*tiles + 1`
(adding the cursor's transitions and the finalize); the once-only prefix
and finalize do not grow with the tile count.
Two-layer standard MACE supports tiled alchemical weights in FP32 and FP64.
The request is refused by name for field coupling, `MACELES`, single-layer
alchemical weights, and models outside standard one- and two-layer MACE
(`the staged tiled walk serves one-
and two-layer field-free standard MACE only`); for execution parameter
gradients (`the staged tiled walk refuses execution parameter gradients`);
for a bound execution observer (`the staged tiled walk serves no execution
observer: disable the observer or leave use_tiled_execution unset`); for
adjoint reuse (`the staged tiled walk refuses adjoint reuse`; the plan
itself pins `full-retention-v1` and refuses an explicit reuse policy with
`foundation-pipeline-v3-tiled requires full-retention-v1`); for a tile size
other than the evaluator's `single_layer_workspace_receiver_limit` (`the
staged tiled walk requires tile_rows equal to the evaluator's
single_layer_workspace_receiver_limit`); and for
`execution_staged={"deterministic": True}` (`execution_deterministic=True does
not take a fixed-workspace tiled plan`). The graph the plan prepares is not a
whole-module graph: `compute_node_energies_forces`,
`compute_node_energies_forces_field` and
`begin_foundation_distributed_evaluation` refuse by name, before any other
validation, on a graph built for the staged tiled walk (`the prepared graph
was built for the staged tiled walk and carries no whole-module edge tables;
evaluate through the staged tiled walk, or clear use_tiled_execution and
prepare the graph again`), and preparing the graph again without the
request restores the whole-module arrays. A three-interaction model is
refused before the request reaches the plan: the model-level validation
keeps the single-layer readout contract's interaction count and raises
`interaction count 3 does not match the 2 interactions ...` while the
calculator is constructed, and the family gate's interaction clause stays
as the second line of defence.
The graph-preparation byte admission sizes the request by this plan's own
workspace bound — the tile's row slabs and the largest tile's listed edges,
which the walk never exceeds — plus the fixed model tables and the candidate
graph's own arrays, which `foundation_pipeline_tiled_graph_bytes` reads at
the candidate's counts; a candidate graph that carries no positions geometry
adds the cursor's explicit geometry staging at the listed edges (32 B per
candidate edge). A staged evaluator plans an explicit staged tiled request
by the staged plan's bytes, so the whole-module tiled refusal
`mh0-single-layer-tiled-v1` / `mh0-dual-layer-tiled-v1` and the whole-module
tiled policy do not apply to it, and a device that holds the tiled plan
admits the request even when the untiled plan's bytes do not fit. The same
plan is the one the LAMMPS pair style serves: `use_tiled_execution yes` beside
`execution_stage_pipeline staged` runs it on one rank under
`no_domain_decomposition` and on two ranks on one GPU under
`mpi_message_passing`; {doc}`/user/lammps` states the pair-style route and its
refusals.
The plan's report (`evaluator.foundation_pipeline_report`) carries the plan
id beside `workspace_estimate_bytes` and `measured_workspace_bytes`; the
estimate is the allocation term for term and the measured figure is the sum
of the allocated extents, and the two agree in exact bytes at the tile
limit for one- and two-layer models. The graph-sized terms are the
neighbour graph's own arrays and the state its rows index: the receiver
offsets (one int per row plus one), the per-species neighbour offsets and
active counts (one int per row and receiver type plus one), the
`row_to_node` and `node_to_row` maps (one int per row and feature node),
and the four density rows (dots and inverses), one scalar per node — plus,
for two layers, the whole-graph `h1` and `h1_adj` (the design's D2: the
second interaction reads `h1` at the graph's source nodes and adds into
`h1_adj` there, because an earlier tile's `r1_reverse` writes while a later
tile's `readout` still reads `m0`) and the skip-seed carry, one graph-sized
scalar row per node: pass B's `readout` writes each tile's
`m0_scalar_adj` rows and pass C's `m0_reverse` reads them back. Every other row slab is the tile:
`phi0`, `phi0_adj`, `a0`, `a0_adj`, `a1`, `a1_adj`, `m0`, `m0_adj`,
`phi1`, `phi1_adj`, `m1`, `m1_adj` and `m0_scalar_adj`, allocated at the
tile's row count and published as `workspace_nodes`; the compact active
stream's per-edge views and `directed_forces` are allocated at the largest
tile's edge count and published as `workspace_edges`. The report also
publishes `workspace_rows_high_water`, the largest row count the workspace
allocation branch has sized the row slabs at since the evaluator was
constructed: the tile on a tiled walk, from its first allocation, and the
graph's rows on the untiled route, and `workspace_edges_high_water`, the
largest per-edge extent the compact stream's views have ever been given: the
carving's largest tile on a tiled walk (the first allocation takes none, so
no graph-extent per-edge transient precedes the carving) and the graph's
edge count on the untiled route. The cursor's
per-edge geometry staging rides that same tile edge extent in the plan,
while the live cursor holds it at the whole-graph candidate extent (see
the memory record below). The tile size is the
evaluator's `single_layer_workspace_receiver_limit`; no public calculator
parameter sets it (only the testing seam
`_set_single_layer_workspace_receiver_limit_for_testing` does), and the walk
refuses a tile size that differs from that limit. The
allocated bytes exceed the logical figure (`logical_workspace_bytes`) by
32 B per candidate edge — the cursor's geometry staging, four doubles per
edge — so on the untiled staged route `workspace_bytes` reads 125,152
against `logical_workspace_bytes` 124,960 at the three-node water fixture.
On CUDA `sm_120`, the single-layer tiled walk is qualified against the
untiled staged route at receiver limits 2, 4, and 8, and the estimate and
the accounted peak are the native accounting (sums of allocated extents,
computed outside the walk), not an allocation measurement, agreeing in
exact bytes at every swept limit; the two-layer walk's device parity is
pinned by `symmetrix/test/test_foundation_pipeline_cuda.py` at the same
limits — on the six-row dimer, inside the cell's `rtol 2e-4` and
`atol 5e-4`, the tiled request's energy difference from the untiled
staged route was 0.000e+00, forces agreed to 1.1e-08 of 10.47 eV/A (1e-9
relative), and the compared stress is the ZBL-dominated one (6.6e-03),
the learned stress (8.8e-12 without ZBL) sitting below the device's
float32 cancellation floor for this model family (1.6e-12 without
defect) — so the host and the device qualifications name the same
tolerances; the real-scale stress agreement is the README-case acceptance
(largest difference 1.4e-08 of 0.33 at nine tile limits on
`cuda13-sm120`). The
deterministic switch stays refused on a tiled plan: the ordered folds
composed with the tiled walk (the design's D6) are not delivered. No
session exercises the deterministic kernels under a tile window — the
windowed folds accumulate through `Kokkos::atomic_add` — and the calculator
refuses `execution_staged={"deterministic": True}` with a fixed-workspace
tiled plan by name (`execution_deterministic=True does not take a
fixed-workspace tiled plan`), so no calculator session selects the combination.
The whole-module
bounded-workspace plans `mh0-single-layer-tiled-v1`,
`mh0-dual-layer-tiled-v1`, and `mh0-direct-capacity-y-only` still refuse by
name at configuration under staged: use `execution_pipeline='whole-module'`
for those plans. A staged `MACELES` with a tiled or Y-only pin refuses in
the plan resolver; under staged, `use_tiled_execution=True` is the tiled
request and `MACELES` is refused by the walk's family message, while the
model-capability message is whole-module's refusal for the same opt-in.
Under staged, the automatic request keeps retained harmonics at every graph
size; the automatic Y-only throughput arm at or above 40,960 directed candidate
edges is a whole-module choice and does not apply; an explicit
`execution_profile="speed"` request is unchanged. `metal=True`
refuses by name before any platform or device check: no Metal staged route
exists in this release. Execution observers and parameter gradients are
admitted on the staged MH-0 `MACE` and `MACEField` routes, and an observer is
refused by name under the staged tiled request; see *Execution observers* and
*Staged parameter gradients* below. Staged publishes
the same result keys as the whole-module route for that family. On a two-layer `MACEField` model, staged `polarizability` and
`becs` are computed by central finite differences at six perturbed
graph-level electric fields, `E + h e_s` and `E - h e_s` for each axis `s`,
with one step `h = 1.6e-2` in the model's field units (the module constant
`_STAGED_RESPONSE_FIELD_STEP`); when both are requested, the same six
evaluations serve both. `polarizability` is the difference of the staged
`polarization` divided by `2 h eps0`, which is the whole-module identity
`polarizability = -hessian / volume / eps0` written on its first-order
derivative. `becs` is the difference of the staged forces divided by
`2 h`, the whole-module field derivative of the force in its atom /
field component / cartesian order. Either costs six further staged
evaluations on the prepared graph. `polarizability` is gated against the
whole-module analytic value (`atol` 3e-3, `rtol` 1e-3), against halving the
step (`atol` 1e-3) and against the `MACEField` oracle tolerance
(`atol` 0.005); `becs` against the whole-module analytic value (`atol`
2e-2, `rtol` 1e-3), against halving the step (`atol` 1e-2) and against
the oracle tolerance (`atol` 0.05), each on the zero-field water,
field-on-water and SrTiO3 cases. The step lies between two limits measured
on those cases: below `8e-3` the stage rounding of the water forces (up to
291 eV/A) moves `becs` on halving by more than its gate, and from `5e-2`
the truncation does. The native response entries keep their refusals, and
the whole-module response is never called on a staged evaluator.

On CUDA `sm_120`, the staged route's forces and stress are reproducible only
within a recorded bound from one evaluation of one graph to the next: the
rendered reverse stages and the finalize kernel combine partial sums with
unordered atomic adds, so ULP-scale bits of the reduction vary run to run.
The recorded bound is `2e-7` for forces and `1e-10` for stress — ten times
the largest difference observed over twenty rounds in one process and ten
fresh processes, measured on the two-layer alchemical staged model of the
qualification suite; the plain two-layer staged model over the Kokkos device
graph drifts at `3e-16` force scale. The energy is bitwise in every observed
round, the single-layer staged route on the host graph is bitwise, and the
whole-module route reduces each edge in a fixed order and stays bitwise. The
parity gates between the staged and whole-module routes use their recorded
tolerances and are unaffected. On the host backend every staged case is
bitwise.

`execution_staged={"deterministic": True}` selects the deterministic staged
route and closes that gap; it is an opt-in beside `execution_pipeline='staged'`
(`Symmetrix(..., execution_pipeline="staged",
execution_staged={"deterministic": True})`). It selects the `deterministic`
variant of every reverse radial stage the model's stage order declares
(`r0_reverse`, and `r1_reverse` for a two-layer model), on top of the
admitted stage recipe; the recipe's other variants stay, and a
single-layer model has no `r1_reverse` so the overlay names only stages
present. The selection also takes the ordered finalize and the ordered
stress fold, so the promise is: energy, forces and stress are bitwise
equal across repeated evaluations of the same atoms on the same graph and
target, on host and CUDA `sm_120`, for the single-layer and two-layer
`MACE` staged routes, including alchemical weights on two-layer models only. The FP64 host and CUDA
`sm_120` targets render the same deterministic variants. The default
`False` changes nothing: without the switch every selected variant,
recorded number, pin and message is as without it. No `SYMMETRIX_*`
environment variable selects it: the `deterministic` staged option is a
calculator argument (and the LAMMPS pair-style keyword
`execution_deterministic yes`), never an environment lookup. Refused by name,
with the refusal messages spelling the deprecated keyword
`execution_deterministic`: whole-module (the switch requires
`execution_pipeline='staged'`); an MH1 model (`MACE_Nonlinear`,
`MACE_Polar`); `MACEField` and `MACELES` until their deterministic bodies
are qualified; the tiled plan (`use_tiled_execution=True` or a
fixed-workspace `_debug_execution_plan`: `mh0-single-layer-tiled-v1`,
`mh0-dual-layer-tiled-v1`, `foundation-pipeline-v3-tiled`); and a multi-rank staged
distributed walk, refused at the staged distributed begin. A target
without a deterministic body fails through the check that owns it, and
that message names the variant or the precision rather than the switch:
the R0 deterministic body specialises hidden widths 32 and 64 only, so
another width is refused by the stage renderer naming the width, and
FP64 on a device target the FP64 staged route does not serve — every HIP
target — is refused by the route's own named precision refusal. A
selected arm that cannot run fails; it never skips. On a HIP target the
ordered finalize runs but the ordered stress fold is CUDA-only, and no
HIP build ran on this branch, so the HIP arm is unverified. The
deterministic variants are slower than the defaults on the device — a
median of 2.436 against 2.221 us/atom over five fresh processes per arm on
the 192-atom two-layer qualification workload, about ten percent more —
and promoting them to defaults is a later decision. With parameter
gradients enabled the switch orders the walk's energy, forces and stress
only: the replay that computes the gradients is fixed-order by its own
construction on both replay modes (`host` a serial host loop, `kokkos` the
fixed-order two-phase reduce), so the replay does not change with the
switch and the published gradients are the same with it on or off.

The construction is the same on every backend, and the response properties are
served on host and CUDA `sm_120`: a device run differences the `sm_120` stage
outputs. The calculator's `staged_target` (reported beside `staged_mechanism`
and `staged_recipe`) names the stage set that produced them, and the
qualification tests assert it so a host-compiled stage set cannot pass as a
device result. These fixture sizes build the prepared graph on the host (below
512 atoms at the default `neighbor_skin` of 0.5); the response difference
itself is unaffected. `Pipeline` sessions do not publish either property.

`SYMMETRIX_NEIGHBOR_BACKEND` follows the whole-module rules on the staged
`MACE` and `MACEField` routes. On the two-layer `MACE` route an explicit
`kokkos` builds the graph with the native Kokkos periodic builder, and
`automatic` does so with a positive `neighbor_skin` on CUDA and HIP from 512
atoms. The one-layer `MACE` and `MACEField` evaluators keep the stateful
execution profile, which the native builder does not prepare, so they build
the host graph and refuse an explicit `kokkos` by name. An explicit `kokkos`
request on a zero `neighbor_skin` or on a cell that is not fully periodic
refuses by name. `Pipeline` sessions keep the host graph.

The staged `MACE` route derives its stage shapes from the model.
Field-free one- and two-layer models support 32, 64, 96, or 128 channels,
edge `l_max` from 0 to 3 and hidden `L_max` from 0 to 2. Scalar hidden
features (`L_max=0`) include MACE-OFF23 small. The R0 hidden
width and the scalar readout hidden width are read from the model and become
constants of the rendered stages, so one width is one stage source and one
stage key. Each must be a positive integer at most 256; any other value is
refused by name at model validation and by the native stage registry. The
qualified grid is an R0 hidden width of 32, 64, 128, or 256 and a readout
hidden width of 8, 16, 32, 64, or 128, where staged matches whole-module in
energy, forces, and stress on one- and two-layer models on host and on CUDA
`sm_120`, and the staged workspace estimate follows the R0 hidden width at
every grid point on both routes with no readout hidden term; other admitted
widths carry no parity claim. The bound of 256 on each width is a
feasibility bound for compile time and register pressure, not a
qualification claim: a cold preparation of the staged stages at the widest
grid point completes within one minute on host and on `sm_120`. A channel
count that is not a positive multiple of 32 no greater than 128, an edge
`l_max` outside 0..3, and a hidden `L_max` outside 0..2 are refused by name
at model validation. An edge `l_max` of 0 with a hidden `L_max`
above 0 cannot reach that hidden momentum and lies outside the qualified
set.

The status attributes are `staged_mechanism` (`"foundation-cursor"`,
`"foundation-in-evaluator"`, `"mh1-bundle"`, or `None` for whole-module),
`staged_recipe`, `staged_stage_variants`, and `staged_target`. The policy cell
continues to report its own pipeline; the staged recipe is recorded beside it,
never substituted into it.

On the staged `MACE` and `MACEField` routes, MH-0 state defaults to
`reuse-adjoints-v1`: once the last stage has read a forward field, its adjoint
overwrites that storage, so the pipeline holds one set of slabs instead of a
forward and an adjoint copy. This is the storage policy the whole-module
direct plans already apply. Pass
`execution_staged={"state_policy": "full-retention-v1"}` to keep every
forward field beside its adjoint; an explicit value survives the implied
capacity plan.
`mh0_state_policy` reports the effective policy and `mh0_state_policy_reason`
the first unmet admission condition when the default is refused, which is the
expected outcome under `execution_profile="speed"`. Under reuse a forward
field is valid only until the reverse stage that overwrites it. At the end of
the evaluation the overwritten fields are not valid and `state_array` raises
for them, exactly as for an unreached field, so compared lockstep sessions
must share the policy. Staged `MACELES` always uses `full-retention-v1`,
because its charge readout is not reuse-safe. It reads the row-indexed staged
features through the node-to-row map, so charges, forces and stress match
whole-module for atoms in any order.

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

The two-layer production cell. The probe's record on the README case is the
MACE-OMAT-0 medium export (`omat0-medium.json`, sha256
`46ae21780ba32f5d24f35544c81ad25c0f3c160999d3b0eff07ee8dfbf1db442`) on
10×10×10 cubic SrTiO3 — 5,000 atoms, a 6.0 Å cutoff and a 0.5 Å skin (6.5 Å
effective), float32, energy, energies, forces and stress, 514,000 directed
edges. Until staged against the tiled request at receiver limits 8, 64 and
512:

| arm | tiles | workspace bytes (estimate = measured) | GPU used MiB, sampled peak (baseline before the point) | median (min–max) us/atom | stage launches per evaluation (all launches) |
|---|---:|---:|---:|---:|---:|
| untiled staged | 1 | 323,564,004 (`workspace_bytes`) | 1,360 (5) | 1.019 (1.017–1.030) | 9 (9) |
| limit 8 | 625 | 24,237,540 | 1,080 (131) | 77.42 (77.34–77.65) | 7,500 (12,501) |
| limit 64 | 79 | 30,520,292 | 1,084 (129) | 10.69 (10.67–10.71) | 948 (1,581) |
| limit 512 | 10 | 80,782,308 | 1,148 (127) | 2.543 (2.530–2.558) | 120 (201) |

Every tiled point's estimate equals its accounted peak in exact bytes. Each
point runs seven evaluations (one first evaluation, one warm-up and five
timed samples), and its counters are `12 × tiles` stage launches and
`20 × tiles + 1` launches per evaluation. The per-tile constant is the
estimate less the 4,668 B per feature node: 897,540 B at limit 8, 7,180,292 B
at 64 and 57,442,308 B at 512. The untiled route holds 61,423 B per feature
node in its logical accounting and 64,712 B with the cursor's 32 B per
candidate edge staging (3,289.6 B per node at this cell's 102.8 edges); with
that staging the tiled plan's live figure is 4,668 + 3,289.6 = 7,957.6 B per
feature node, so 32 GiB admits 4,317,739 nodes at limit 8 (2,591,605 B left
over), 4,316,949 at 64 and 4,310,633 at 512 — bounds that still leave out the
neighbour graph's own arrays, the model tables, the CUDA context and JIT
modules, and the allocator slack. The first run of this record was taken
while the controller's device jobs ran (two foreign GPU processes using
9,478, 4,274, 5,980 and 1,312 MiB before the four points), so its sampled
peaks and timings are not the record. The sampled peak is the whole device's used
memory sampled every 50 ms, not the process's allocated bytes; the baseline
differs per arm (5 MiB on the untiled arm, 131, 129 and 127 MiB on the tiled
arms) because the point's preparation loads the CUDA context at different
depths, and the untiled arm's peak exceeds the largest tiled peak by 212 MiB
against a 242.8 MB (231.5 MiB) workspace difference. On this case the tiled
walk at receiver limit 512 costs 2.5 times the untiled staged walk per atom,
10.5 times at 64 and 76 times at 8; this is a capacity record, not a
performance recommendation.

The large cells. Measured at `9957cc99` on CUDA `sm_120` (RTX 5090,
32,607 MiB), the README model on 20×20×20, 30×30×30 and 39×39×39 cubic
SrTiO3 cells (40,000, 135,000 and 296,595 atoms; 4,112,000, 13,878,000 and
30,489,966 directed edges), a 6.0 Å cutoff and a 0.5 Å skin, float32, the
native periodic neighbour graph (the route's automatic choice on an
accelerator from 512 atoms), energy, energies, forces and stress. One
process per point under `timeout 60`, one first evaluation, one warm-up and
three timed samples, no foreign compute process at any point. us/atom is the
median (min–max). The device column is the whole device's peak used memory
sampled every 50 ms, not the process's allocated bytes; the exact peak is
the process's live allocated bytes rebuilt from one `nsys` pass's allocation
events, taken in a separate run of one evaluation without a warm-up.

| atoms | arm | tiles | workspace bytes (estimate = measured) | exact live peak | device used MiB, sampled peak | median (min–max) us/atom |
|---|---|---:|---:|---:|---:|---:|
| 40,000 | whole-module, untiled | 1 | | | 4,248 | 1.509 (1.505–1.511) |
| 40,000 | untiled staged | 1 | 2,588,512,004 | | 3,612 | 0.979 (0.979–0.981) |
| 40,000 | limit 512 | 79 | 244,162,308 | 0.74 GiB | 1,504 | 2.441 (2.437–2.441) |
| 40,000 | limit 2048 | 20 | 416,489,220 | 0.90 GiB | 1,672 | 1.398 (1.396–1.400) |
| 40,000 | limit 8192 | 5 | 1,104,027,396 | 1.54 GiB | 2,324 | 1.155 (1.154–1.156) |
| 135,000 | whole-module, untiled | 1 | | | 11,434 | 1.548 (1.546–1.550) |
| 135,000 | untiled staged | 1 | 8,736,228,004 | | 9,834 | 0.939 (0.936–0.940) |
| 135,000 | limit 512 | 264 | 687,622,308 | 1.79 GiB | 2,576 | 2.484 (2.473–2.491) |
| 135,000 | limit 2048 | 66 | 859,949,220 | 1.95 GiB | 2,746 | 1.397 (1.383–1.418) |
| 135,000 | limit 8192 | 17 | 1,549,256,868 | 2.59 GiB | 3,400 | 1.180 (1.179–1.180) |
| 296,595 | whole-module, untiled | 1 | | | 23,650 | 1.549 (1.548–1.550) |
| 296,595 | untiled staged | 1 | 19,193,492,920 | | 20,414 | 0.965 (0.964–0.965) |
| 296,595 | limit 512 | 580 | 1,441,947,768 | 3.58 GiB | 4,404 | 2.563 (2.560–2.564) |
| 296,595 | limit 2048 | 145 | 1,614,274,680 | 3.73 GiB | 4,568 | 1.414 (1.410–1.416) |
| 296,595 | limit 8192 | 37 | 2,303,582,328 | 4.37 GiB | 5,228 | 1.145 (1.145–1.146) |

The tiled walk's peak device memory is bounded from its first evaluation:
every row slab is allocated at the tile and every per-edge view at the
largest tile's edge count from the walk's first allocation. At 296,595
atoms the exact live peak is 3.58 to 4.37 GiB at the three tile limits, of
which the workspace is 1.34 to 2.15 GiB; the remainder does not depend on
the tile limit (0.51 GiB at 40,000 atoms, 1.15 GiB at 135,000 and 2.23 GiB
at 296,595: the neighbour graph's own arrays and the model tables). The
estimate equals the measured bytes at every tiled point, the launch counts
are `20 × tiles + 1` and `12 × tiles`, and the compact stream follows the
tile rather than the cell: 44,032 edges at limit 512, 176,128 at 2048 and
686,080 to 704,512 at 8192.

Two defects of the record taken at `c6fa86e3` are fixed. The walk then
constructed its cursor before the carving published the tile, so the
cursor's first allocation took every row slab at the graph's extent and
shrank it afterwards: a live peak of 15.50 GiB at 135,000 atoms at every
tile limit and 4.72 GiB at 40,000, by allocation events, and 16,604 and
16,602 MiB sampled at limits 2048 and 8192. The walk now publishes the row
tile first and keeps the first allocation free of graph-extent slabs and
edge views (`63f2f184`, `d0f6cef3`). And at 296,595 atoms every tiled request
was refused with `Foundation pipeline memory plan requires 35024633468
device bytes`, the untiled workspace under the request's policies, because
the byte admission sized the untiled plan; an explicit tiled request is now
admitted by the tiled plan's own requirement, the tiled estimate at a
fail-closed bound plus the fixed tables (`d98a7242`), and now also the
candidate graph's own arrays (`39aa21bb`); on a host neighbour graph, where
the cursor receives explicit `xyz`/`radii` at the listed extent, the
requirement also counts that geometry staging (32 B per candidate edge),
and the three requests are served. On this device the
untiled staged route remains faster per atom than the tiled walk at every
size and tile limit measured and still fits at 0.3 M atoms; this is a
capacity record, not a performance recommendation.

The staged tiled graph. Measured on 11 December 2026 at `39aa21bb`, native
tree `2f68c0a327ba5179` (`python tools/symmetrix_build.py verify` ok), on
CUDA `sm_120` (NVIDIA GeForce RTX 5090, 32,607 MiB, driver 610.43.02,
compute capability 12.0): the MACE-OMAT-0 medium checkpoint (sha256
`46ae21780ba32f5d24f35544c81ad25c0f3c160999d3b0eff07ee8dfbf1db442`) on
cubic SrTiO3, float32, a 6.0 Å cutoff and a 0.5 Å skin, at the plan's
workspace receiver limit of 512, one fresh process per point through
`benchmarks/srtio3_capacity_probe.py`, device memory from the probe's
record. This branch at the probe's defaults:

| cells per axis | atoms | directed edges | wall | device after the neighbour graph | device peak | median evaluation |
|---|---:|---:|---:|---:|---:|---:|
| 80 | 2,560,000 | 263,168,000 | 76.6 s | 7,070 MiB | 18,652 MiB | 8,966.6 ms (3.503 us/atom) |
| 82 | 2,756,840 | 283,403,152 | 74.5 s | 7,558 MiB | 20,026 MiB | 9,925.9 ms (3.600 us/atom) |

A device-built graph under this plan stores integer shift codes instead of
double edge vectors — one inline helper,
`libsymmetrix/source/mace_kokkos_edge_geometry_shift.hpp`, shared with the whole-module
tiled plans' per-tile rebuild and the staged walk's two kernels — and
everything stays double. Its own arrays are 24 B per directed edge (12 B of
index views and 12 B of shift codes) on a device-built graph and 12 B on a
host-built graph; the prepared graph was accounted at 80 B per directed
edge before this plan. The graph on the device measures 25.6 B per directed
edge at 80 and 82 cells per axis and 25.5 at 84 (the memory after the
neighbour graph minus the memory after construction, divided by the directed
edges), against 70.1 B at 80 and 70.1 B at 82 on the tree before this plan;
the 24 B figure excludes the graph's per-node arrays, which the measured
figure includes. The evaluator's read-only `execution_prepared_graph_extents`
reports one extent per prepared array from the view metadata, without
touching the device.

The comparison is the tree before this plan, `632ec573`, measured the same
way with the probe patch that bypassed the planner's refusal, so it is not a
released configuration. At 82 cells per axis that tree held 19,694 MiB after
the neighbour graph and 32,098 MiB after the measurement at 78 s of wall
time; the earlier record at 80 cells per axis on that tree gives 18,318 MiB
after the neighbour graph and 29,900 MiB peak.

The largest completing cell is 82 cells per axis. The first point that
does not complete is 84 cells per axis, 2,963,520 atoms and 304,649,856
directed edges, and the device is not what stops it: six processes have
been killed there, none with more than 19,976 MiB on the device. Four ran
through the probe on the build before the fix wave (three attempts and one
instrumented diagnostic run) and held 8,182 to 8,833 MiB after the neighbour
graph, 8,182 on the clean device;
one ran through the probe on this branch with
`SYMMETRIX_NEIGHBOR_BACKEND=kokkos` and held 8,056 MiB after the neighbour
graph; one ran through the staged route's own API and reached 19,976 MiB
(sampled `nvidia-smi memory.used`, not allocation events). Each process is
killed by the host's out-of-memory killer when its resident memory passes
about 60 GiB. The host side of the staged evaluation costs about 200 B per
directed edge: peak resident memory is 50.2 GiB at 80 cells per axis and
58.0 GiB at 82 on this branch, and 57.97 GiB at 82 on the tree before this
plan, so that cost predates this plan. The machine has 121 GiB with about
66 GiB available and its swap full; the kill is inferred from the
resident-memory timeline, the available-memory timeline and the session's
kill counter, because the kernel log is not readable by this user.

The shift-code geometry's round-off, on one periodic two-layer cell of 500
SrTiO3 atoms with every atom displaced by up to 0.03 Å from a fixed seed at
tile 64, the tiled walk against the untiled staged route on the same build,
maximum absolute differences: before the change, energies 1.025e-06 against
the largest entry 9.586, forces 1.758e-06 against 1.162 and stress
3.309e-09 against 3.026e-02; after, energies 1.025e-06, forces 1.54e-06 and
stress 1.15e-09. Between two runs on that cell the energy difference is
identical to all printed digits, the untiled route's largest force entry
moves by 1.6e-07 and the tiled-against-untiled force difference between
1.57e-06 and 1.76e-06. On a symmetric cell of the same size, where the
forces are numerical zero, two untiled evaluations of the same route differ
by 7.4e-07 in forces and 1.1e-09 in stress and not at all in energy.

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
(any other value is refused by name). `host` stays the default: it is the
exact reference the parity tests compare against, and the record below is
the owner's input to a decision on the default, not a change of it. On
that record `kokkos` is the faster mode at every measured size, so select
it for a cell the `host` admission refuses on its host-bytes budget, and
the refusal names it. In `host` the replay mirrors the walk's per-node and
per-edge slabs to the host and runs the folds as host loops and the
chain's products through the host BLAS path. In `kokkos` the two per-edge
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

The scratch budget bounds host bytes only: in
`kokkos` mode the execution-space double copies (about 360 MB at the
3,993-atom cell below) are allocated outside the budget, so the budget
does not bound device memory, and on a device too small for them the
failure is the CUDA allocation error, not the named `ValueError`. The
folds' chunk partials are, per fold, the per-cell sum of
`ceil(cell_edges/16)` chunk entries of `4*functions` doubles each — the
two occupied coefficient cells of the qualification fixture give 129
chunks at the 1,029-atom cell and 500 at the 3,993-atom one — 264,192
bytes for R0 and 5,283,840 bytes for R1 at 1,029 atoms, 1,024,000 and
20,480,000 bytes at 3,993 atoms. The
admission sums them with the coefficient tables, so on every backend they
count against the host-bytes budget. On the 11 by 11 by 11 supercell of
the 3-atom cell (3,993 atoms) the `host` replay requires 309,549,492 host
bytes and is refused at the 256 MiB default budget, while the `kokkos`
first replay at that cell admits 6,783,916 host bytes; once the fold
views carry that cell's extents (they count one replay late, as the
member views always have) the admission counts 30,365,612 host bytes and
still serves the cell at the default budget (published groups 3,344,384
bytes). On the host backend the retained chain views and the double
copies are host bytes outside that admission, as they are outside it by
design on a device backend, where they are execution-space memory: the
admission's sums and the budget's statements do not change, and in
`host` mode the estimate-against-measured gap widens by the retained
capacity. Parameter gradients are not served on the Kokkos device graph:
enabling them selects the `factorized_state` execution profile, whose
source schedule the native periodic builder does not prepare, so the
neighbor graph falls back to the host builder.

Recorded cost of the two gradient modes (the synthetic two-layer model
of the staged gradient tests, FP32, `cuda13-sm120`, one NVIDIA GeForce
RTX 5090, driver 610.43.02, compute capability 12.0;
`OMP_NUM_THREADS=2 KOKKOS_NUM_THREADS=2 MKL_NUM_THREADS=2
OPENBLAS_NUM_THREADS=2`, with host GEMMs pinned to one BLAS thread by
the non-OpenMP OpenBLAS build): measured on the installed tree of commit
`fd1f2f4a` (source content hash `6500cd7dda8a336c`, native
`39e1c8f7a033fdcc`), one fresh process per point, the GPU process list
empty and the one-minute load average below 3.0 at each start, each
point running one warm-up evaluation and three timed
`calculator.calculate(atoms, properties=["energy", "forces"])`
evaluations of the staged walk (JIT, graph and neighbor-list
construction excluded from the timing) and reporting the median, over
supercells of the 3-atom cell. The before column is the record of commit
`ddb7081`; the after column was measured after this branch's three
host-side commits:

| Atoms | Arm | Before (us/atom) | After (us/atom) |
| --- | --- | --- | --- |
| 3 | walk | 163.0 | 166.1 |
| 3 | `host` | 3810.4 | 2574.7 |
| 3 | `kokkos` | 3279.4 | 1552.5 |
| 81 | walk | 7.2 | 7.0 |
| 81 | `host` | 1117.5 | 1071.6 |
| 81 | `kokkos` | 138.3 | 75.5 |
| 375 | walk | 1.8 | 2.0 |
| 375 | `host` | 983.0 | 998.0 |
| 375 | `kokkos` | 33.8 | 18.7 |
| 1,029 | walk | 1.0 | 1.0 |
| 1,029 | `host` | 968.0 | 980.4 |
| 1,029 | `kokkos` | 14.3 | 8.6 |

At 1,029 atoms the gradient cost per atom — (time with gradients minus
the walk time) / atoms — after the host-side pass is 979.4 us/atom in
`host` and 7.7 us/atom in `kokkos` (before: 967.0 and 13.3). The two
ratios at 1,029 atoms: the `kokkos` gradient cost is 7.8 times the
walk's per-atom cost (7.7 against 1.0 us/atom), now below the ten times
the walk the survey set as the target, and the `host` gradient cost per
atom is 127.9 times the `kokkos` one's (before: 13.5 times the walk, and
72.5 times). The `kokkos` gradient cost at 1,029 atoms is below eleven
us/atom; the default nonetheless stays `host`, because the record is the
owner's input to a decision on the default, not a change of it —
one-model measurements with the device named, no speed claim.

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

Official CPU and CUDA packages include the six verified MACE R0 artifacts
(three foundation-model channel shapes in FP32 and FP64).
HIP packages include only
the MACE artifacts.
Published packages do not include the larger optional MACE R1/R0/M0/M1
operator bundle. The source-free stage package described above is a separate
hash-addressed artifact set; a wheel carries it only when explicitly injected.
Artifact selection compares the exact
resolved layer, irrep/channel, angular, tensor-product, radial, and
normalization descriptor; paths and learned values are not selection keys.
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
the same energy baseline as the starting potential. In this example
`cells` contains periodic ASE structures with stored DFT results.

```python
from symmetrix import DirectMACEEnergyTrainer, Symmetrix

trainer = DirectMACEEnergyTrainer("omat.json", execution_pipeline="staged")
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

Supply energies in eV, forces in eV/Å and tensile-positive ASE stresses in
eV/Å³ ordered xx, yy, zz, yz, xz, xy. Choose loss weights using the target
accuracy in each unit and check held-out cells before another search.
The metrics describe predictions before the update.

A joint step runs one base walk and two central pairs on the same
candidate graph. Force directions use a maximum atomic displacement of
0.0003 Å in FP64 or 0.002 Å in FP32. Stress directions use symmetric
strain with spectral norm 0.0001 or 0.001 respectively. Each cell has its
own volume and direction normalization. The trainer strains the cell and
positions together, including periodic images. Override these steps with
`displacement` and `strain`. Four times the displacement must fit within
`neighbor_skin`, and strain times the candidate cutoff must be strictly
smaller than the skin. Zero residuals skip their directional pair.
