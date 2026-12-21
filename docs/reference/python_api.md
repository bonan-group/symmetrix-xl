# Python API

This reference is generated from the public source contract and is deliberately
kept independent of a native extension, so documentation can render without a
particular CPU/GPU backend installed.

## Frontend and Backend Selection

`symmetrix.available_backends()` returns installed backend descriptors without
loading their native extensions or probing whether their target devices are
available. Use `symmetrix backend list` for a usability inventory.
`symmetrix.load_backend(request=None)` loads the automatic or named backend and
permanently selects it for the process. `symmetrix.selected_backend()` exposes
the resolved descriptor after selection.

Select a backend before loading a calculator or native symbol.

## Symmetrix

```python
Symmetrix(
    model_file, dtype="float32",
    streamed_edges="direct", execution_profile="capacity",
    execution_pipeline="whole-module",
    execution_staged=None,
    use_tiled_execution=False,
    low_memory=<compatibility switch>, jit=None,
    kernel_launch_policy="automatic", m1_polynomial_policy="automatic",
    edge_geometry_policy="cartesian-f64-v1",
    neighbor_skin=0.5, joined_neighbor_skin=None,
    head=None, alchemical=None,
    polar_electrostatics="auto", total_charge=None, total_spin=None,
    fermi_level=None, electric_field=None,
    corrections=None,
    dispersion=False, dispersion_damping="bj", dispersion_xc="pbe",
    dispersion_cutoff=None, dispersion_device=None, metal=False,
    **ase_kwargs,
)
```

`execution_staged` is the staged configuration surface: one mapping keyed by the
option names the model's family entry declares, and `None` (the default)
resolves every option to that declaration's default. The prefixed
`execution_mh0_*`, `execution_mh1_*`, `execution_deterministic`, and
`mh1_pipeline_walk` keywords that configured staged execution before it remain
as deprecated aliases; *Staged options* below lists the canonical keys per
family and the replacement and retirement of every alias.

`Symmetrix` is an ASE calculator. `dtype` defaults to `"float32"` and also
accepts `"float64"`. Select float64 explicitly for high-precision calculations.
`streamed_edges` accepts the routing `direct` (default), the temporary
compatibility request `auto`, and the compatibility aliases `factorized` and
`direct_streamed`. Every documented spelling resolves through one declared
vocabulary, so the accepted spellings have a single source. In the Python frontend the compatibility
aliases preserve the former throughput behavior by changing an
otherwise-`capacity` request to the `speed` profile. Use literal `direct` for
capacity behavior. The removed `receiver_factorized` selector is rejected.

`direct` runs the prepared plan against a contract-bound generated (T3)
artifact and fails at graph preparation when none is qualified. It is the only
routing; mace-torch is the reference implementation and the comparison path,
and the removed spellings raise with that guidance. The third positional
argument of `Symmetrix` and the `use_kokkos` keyword are retired and rejected
explicitly.

Both frontends prepare the artifact a `direct` request executes through from
the family's declared adapter for the target the build binds, and both read the
family's declared evaluator surface rather than probing the evaluator. A
preparation that cannot produce a qualified
artifact fails there — before any evaluator is constructed — and reports the
same four-way diagnostic (empty cache with a working compiler, no compiler, a
missing prebuilt artifact, or a cached artifact rejected as stale) for every
family.

Both frontends resolve the model family and its native evaluator class through
the declared family registry
(`symmetrix/source/symmetrix/family_registry.py`) instead of branching on the
model type or architecture string. Each family declares one entry beside its
own modules — `mace_family.py` for the compact models and their field variant,
`mace_nonlinear_family.py` for the nonlinear models, `mace_polar_family.py` for
the polarisable long-range models — and that entry owns the family's detection
keys, evaluator variants per
precision and execution space, contract route, its schema, extractor,
generator, and artifact-adapter declarations, and the evaluator surface each
execution mode reads. The execution-mode vocabulary is not an entry's: the two
compact families share `family_registry.COMPACT_MODE_VOCABULARY`, declared
beside the entry data model the declarations are written against and read by
the calculator as `_MODE_VOCABULARY`. A mode that
needs a prepared-path method the evaluator does not provide fails naming the
family, the capability, and the method; no request silently resolves to a
slower path.
`execution_profile` is `capacity` (default) or `speed`;
the compatibility `low_memory=True` and `low_memory=False` spellings map to
those profiles.

`execution_pipeline` is `"whole-module"` (default) or `"staged"` and selects
the evaluation mode for every family. `SYMMETRIX_EXECUTION_PIPELINE` supplies
the value only when the argument is omitted; an explicit argument wins over the
environment, which wins over the default. `execution_mh1_pipeline`,
`SYMMETRIX_MH1_EXECUTION_PIPELINE`, and the value `"bundle"` are removed with
no alias. Staged is dispatched per family through the mechanism that family
already implements: `MACE` (two- and one-layer) and a two-layer `MACEField`
use the foundation cursor; `MACELES` installs the foundation bundle in the
evaluator and keeps its LES terms native; `MACE_Nonlinear` uses the MH1 stage
set, and `MACE_Polar` mounts that same stage set (`polar-mh1-backbone-bundle`,
one to three interactions): the staged target follows the loaded device, so a
polar staged request runs on host, CUDA, and the qualified HIP gfx targets, and
a HIP architecture outside the qualified set is refused by name, with no
whole-module fallback. A one-layer `MACEField` is refused too (no single-layer
field coupling). Foundation families default to `dtype="float32"`; one- and two-layer
standard `MACE` serves `dtype="float64"` on the host and CUDA
`sm_120` targets as an availability route (energy, forces, and stress match
whole-module `dtype="float64"` — `MACEKokkos<double>` — within `rtol`
1e-9, `atol` 1e-10 on the default shape and the default-profile width grid;
no performance claim), while an FP64 request on HIP, `MACEField` or
`MACELES` refuses by name. Two-layer `MACE` (FP32 and FP64, untiled and
tiled `foundation-pipeline-v3-tiled`) and two-layer `MACEField` (FP32,
untiled, v4 `pre_linear_up` basis) models with `alchemical=` run on the
staged route and publish the family's reduced physical-atom keys (`energy`,
`free_energy`, `energies`, `forces`, `stress`, and for `MACEField`
`node_energy` with reduced virtual `E0s`, `polarization`, `becs`, and
`polarizability`).
`joined_neighbor_skin` is admitted at any value at least `neighbor_skin`, and
the multi-structure batch surface below serves staged MH-0 `MACE` and MH-1
`MACE_Nonlinear`.
On the foundation-cursor families (`MACE` and `MACEField`),
`Symmetrix(model, execution_pipeline="staged", streamed_edges="direct",
execution_profile="capacity", use_tiled_execution=True)` is the explicit
request for the staged tiled plan `foundation-pipeline-v3-tiled` (the
`_debug_execution_plan` spelling of that id translates to the same
request), served on host and device backends for one- and two-layer field-free
standard `MACE` (including two-layer `alchemical=` in FP32 and FP64 on host
and CUDA `sm_120`) with the MH-0 state policy pinned to `full-retention-v1`.
It is refused by name for field
coupling, `MACELES`, single-layer alchemical, `MACE_Nonlinear`, `MACE_Polar`,
and any model that is not one- or
two-layer field-free standard `MACE`; for execution parameter gradients,
a bound execution observer, adjoint reuse (an explicit reuse policy also
fails `foundation-pipeline-v3-tiled requires full-retention-v1`), a tile
size other than the evaluator's `single_layer_workspace_receiver_limit`,
and `execution_staged={"deterministic": True}`. A three-interaction model is refused by
the model-level validation's interaction count before the request's family
gate. Its graph-preparation byte admission requires the tiled plan's
workspace bound plus the fixed model tables, not the untiled plan's bytes;
on a host neighbour graph, whose cursor receives explicit `xyz`/`radii`,
it also counts the cursor's geometry staging at the listed edge extent
(32 B per candidate edge).
The route runs the staged walk tile by tile at the workspace receiver
limit: a two-layer model makes three passes over the tiles — ZBL and the
first layer's forward, the second layer's forward and reverse over the
whole-graph `h1` and `h1_adj`, the first layer's reverse from the complete
`h1_adj` after recomputing the tile's own first-layer primals
(`r0_forward`, `gemm_r0_forward`) and restoring its readout skip seed from
the graph-sized carry — with two named execution-space fences between the
passes (`Dual-layer tiled walk H1 boundary`, `Dual-layer tiled walk H1
adjoint boundary`) and a once-only `h1_adj` zero before the second pass, and
its launch
counters are `stage_launch_count == 12*tiles` and
`launch_count == 20*tiles + 1`. Its
report carries `workspace_estimate_bytes` beside
`measured_workspace_bytes`, which agree in exact bytes at the tile limit
for one- and two-layer models: both count each tile's row slabs (`phi0`,
`phi0_adj`, `a0`, `a0_adj`, `a1`, `a1_adj`, `m0`, `m0_adj`, `phi1`,
`phi1_adj`, `m1`, `m1_adj` and `m0_scalar_adj`, published as
`workspace_nodes`, the tile's row count) and the largest tile's compact
active stream and `directed_forces` (`workspace_edges`), plus the
graph-sized terms — the receiver offsets, the per-species neighbour
offsets and active counts, the four density rows (dots and inverses), the
row/node maps, and, for two layers, the whole-graph `h1` and `h1_adj`
(the design's D2). `workspace_rows_high_water` publishes the largest row
count the allocation branch has sized the row slabs at since the
evaluator's construction — the tile on a tiled walk from its first
allocation, the graph's rows on the untiled route — and
`workspace_edges_high_water` the largest per-edge extent the compact
stream's views have been given: the carving's largest tile on a tiled walk
(the first allocation takes none) and the graph's edge count on the untiled
route. The tile size is the
evaluator's `single_layer_workspace_receiver_limit`; no public calculator
parameter sets it, and the walk refuses a tile size that differs from
that limit.
The allocated bytes exceed `logical_workspace_bytes` by 32 B per candidate
edge (the cursor's geometry staging: on the untiled staged route
`workspace_bytes` 125,152 against `logical_workspace_bytes` 124,960 at the
three-node water fixture). The untiled staged route's `workspace_bytes`
carries the same contract: the reserved figure counts the cursor's per-edge
geometry staging (32 B per candidate edge) while
`logical_workspace_bytes` stays the staging-free figure. No
session exercises the deterministic kernels under a tile window (the
windowed folds accumulate through atomics), and the calculator refuses
`execution_staged={"deterministic": True}` with a fixed-workspace tiled plan by name:
the ordered folds composed with the tiled walk (the design's D6) are not
delivered.
The whole-module
plans `mh0-single-layer-tiled-v1`, `mh0-dual-layer-tiled-v1`, and
`mh0-direct-capacity-y-only` still refuse by name at configuration under
staged: use `execution_pipeline='whole-module'` for a bounded-workspace
plan. A staged `MACELES` with a tiled or Y-only pin refuses in
the plan resolver; under staged, `use_tiled_execution=True` is the tiled
request and `MACELES` is refused by the walk's family message, while the
model-capability message is whole-module's refusal for the same opt-in.
Under staged, the automatic request keeps retained harmonics at every graph
size; the automatic Y-only throughput arm at or above 40,960 directed candidate
edges is a whole-module choice and does not apply; an explicit
`execution_profile="speed"` request is unchanged.
`SYMMETRIX_NEIGHBOR_BACKEND` follows the whole-module eligibility rules: the
staged two-layer `MACE` route builds its graph with the native Kokkos periodic
builder under an explicit `kokkos` request and under `automatic` with a
positive `neighbor_skin` on CUDA and HIP at any cell size (the route holds its
graph in the native builder's state), refuses an explicit
request on a zero `neighbor_skin` or on a non-periodic cell, and uses the host
graph otherwise; the staged one-layer `MACE` and `MACEField` evaluators keep
the stateful execution profile, so they build the host graph and refuse an
explicit `kokkos` by name. `Pipeline` sessions keep the host graph. Staged
publishes exactly the keys the whole-module route publishes for that family.
On a two-layer `MACEField` model, staged `polarizability` and `becs` are
central differences at `E + h e_s` and `E - h e_s`, with the module constant
`_STAGED_RESPONSE_FIELD_STEP` (`1.6e-2`, in the model's field units) as the
one step: six further staged evaluations on the prepared graph, the same
six for both properties when both are requested. `polarizability` is the
difference of the staged `polarization` divided by `2 h eps0`, gated
against the whole-module analytic value (`atol` 3e-3, `rtol` 1e-3),
against halving the step (`atol` 1e-3) and against the `MACEField` oracle
tolerance (`atol` 0.005). `becs` is the difference of the staged forces
divided by `2 h`, in whole-module's atom / field component / cartesian
order, gated against the whole-module analytic value (`atol` 2e-2,
`rtol` 1e-3), against the step halving (`atol` 1e-2) and against the
oracle tolerance (`atol` 0.05). The construction is backend-agnostic over the
staged route and is qualified on host and CUDA `sm_120`; a device run
differences `sm_120` stage outputs, and the qualification tests assert
`staged_target` so a host stage set cannot pass. `Pipeline` sessions publish
`polarization` only.
The status
attributes are `execution_pipeline`, `staged_mechanism`
(`"foundation-cursor"`, `"foundation-in-evaluator"`, `"mh1-bundle"`, or
`None`), `staged_recipe`, `staged_stage_variants`, and `staged_target`.

A staged `MACE_Nonlinear` calculator drives one retained `Pipeline` session
over its own admitted evaluator and bundle, so the candidate topology, the
harmonics, the prepared schedules, and the workspace survive between calls
instead of being rebuilt per `calculate()`. A call whose positions stay inside
the prepared neighbor skin advances that session in place
(`PipelineSession.update_geometry`); a geometry the skin no longer covers, a
change of node count, species, cell, or periodicity, a bundle or stage
generation change, a launch-policy change, and a different calling thread each
retire the session and build a fresh one, so no stale graph is ever reused. The
calculator exposes the retained carrier's own residency through
`mh1_node_state_policy_resolved` and `mh1_node_state_policy_effective`, and
`close()` releases the session without releasing the evaluator the calculator
owns. `execution_staged={"pipeline_walk": "python"}` keeps the per-call reference walk for
comparison and is never selected as a fallback.

`use_tiled_execution=True` separately permits bounded tiled workspace plans
for qualified CUDA FP32 direct capacity execution, and under
`execution_pipeline='staged'` it is the explicit request for the staged
MH-0 tiled plan `foundation-pipeline-v3-tiled` on host and device. It
defaults to `False`, does not force the whole-module planner to select a
tiled plan, and is refused by name where no tiled plan is served.

On staged `MACE_Nonlinear` and `MACE_Polar`, `use_tiled_execution=True` selects the native
MH1 node grid. Pass `execution_staged={"tile_rows": 128}` to pin a row
count. Zero selects automatically. The forward and reverse share one grid.
The flag conflicts with an explicit `tile_mode="untiled"` and the Python
reference walk. The third layer retains its interlayer product adjoint
across tiles until the second layer has consumed it.
Polar uses the legacy layer-zero kernels for tiles. Tiling limits node-program
scratch while the graph, retained features, Polar update state, and FFT grids
remain global to the evaluation. For two-layer MH1, `Pipeline`
also accepts the flag with `staged={"tile_rows": 128}`. Foundation cursors
use the calculator's fixed-workspace plan instead.

The `deterministic` staged option defaults to `False` and requires
`execution_pipeline='staged'`: when true it selects the `deterministic`
variant of every reverse radial stage the model's stage order declares
(`r0_reverse`, and `r1_reverse` for a two-layer model), on top of the
admitted stage recipe; the recipe's other variants stay. A single-layer
model has no `r1_reverse`, so the overlay names only stages present. With the
ordered finalize and the ordered stress fold that selection already takes, ten
evaluations of one positions set are bitwise in energy, forces and stress
on the same graph and target (host and CUDA `sm_120`, the single-layer and
two-layer `MACE` staged routes, including alchemical weights on two-layer
models only. FP64 renders the
same deterministic variants on the host and CUDA `sm_120` targets). A run
without the switch changes nothing. No `SYMMETRIX_*` environment variable
selects it. Refused by name, with the refusal messages spelling the deprecated
keyword `execution_deterministic`:
whole-module; an MH1 model (`MACE_Nonlinear`, `MACE_Polar`); `MACEField`
and `MACELES` until their deterministic bodies are qualified; the tiled
plan (`use_tiled_execution=True` or a fixed-workspace
`_debug_execution_plan`: `mh0-single-layer-tiled-v1`,
`mh0-dual-layer-tiled-v1`, `foundation-pipeline-v3-tiled`); and a
multi-rank staged distributed walk
(the staged distributed begin refuses it). A target without a
deterministic body fails through the check that owns it, naming the
variant or the precision rather than the switch: the R0 deterministic
body specialises hidden widths 32 and 64 only, so another width is
refused by the stage renderer naming the width, and FP64 on a device
target the FP64 staged route does not serve — every HIP target — is
refused by the route's own named precision refusal. The parameter-gradient
replay is fixed-order by its own construction on both replay modes
(`host` serial host loops, `kokkos` the fixed-order two-phase reduce) and
does not change with the switch, so gradients enabled beside it are
admitted and the published gradients are the same with it on or off.

An evaluator-level execution observer is admitted on the staged MH-0 `MACE`
and `MACEField` routes; the staged `MACELES` route and the staged tiled
request refuse it by name.
`evaluator._set_factorized_observer(enabled,
max_bytes=256*1024*1024)` copies the cursor's retained fields (`phi0`, `a0`,
`m0`, `h1`, `phi1`, `a1`, `m1` and their adjoints) into evaluator-owned host
storage after each completed walk, and
`evaluator.foundation_pipeline_observer` returns one
`{"shape", "ready", "bytes", "array"}` entry per field. It is empty while the
observer is off or before the first evaluation, and the calculator publishes
the same mapping under `results["factorized_observer"]`. `bytes` is the exact
held size and `max_bytes` bounds the sum: a field the walk did not retain, or
one the budget cannot hold, is published with `ready` false and an empty
`array`.
Enabling the observer pins `full-retention-v1`, so an explicit
`execution_staged={"state_policy": "reuse-adjoints-v1"}` is refused by name
while it is on, and enabling the observer while that policy is pinned is
refused by name;
the evaluator keeps the host neighbor builder. Per-l R1 tile states and
before/after force deltas are not published on the staged route. The A0/A1
fields carry the same
values as the whole-module observer's `r0_output`/`output` and their adjoints,
in the cursor's element order — l-major slabs over the species-sorted receiver
rows — rather than the whole-module capture's `(node, harmonic, channel)` atom
order, so the two are one multiset in two element orders and parity is
compared over the sorted values.

An evaluator-level parameter-gradient surface is admitted on the staged MH-0
`MACE` and `MACEField` routes; the staged `MACELES` route refuses it by name.
`evaluator.set_execution_parameter_gradients(enabled, max_bytes=256*1024*1024)`
serves whole-module's parameter-gradient groups minus the two compact
density-network families — `H0_weights`, `A0_weights.l*`, `A1_weights.l*`,
`compact_radial.R0.weights.*` and `compact_radial.R1.weights.*`, thirteen
groups on the two-layer model, the `R1` and `A1` groups only when the model
has an `R1`, while `compact_radial.A0.weights.*` and
`compact_radial.A1.weights.*` are refused by name on a model that carries
the networks (the staged replay does not chain the density networks;
whole-module computes both families from the density adjoints) — under
the same
`symmetrix.execution.parameter-gradients` result schema as whole-module
(version 1, `dtype` float64, the group names, layouts and shapes; the staged
result declares the `"staged-table-fold-v1"` parameterization, the
`"staged-reverse-pass-replay"` coverage and the `source_checkpoint_mapping`
`"R0-A0-H0-A1-R1-staged-table-fold"`), and
`evaluator.execution_parameter_gradient_group(name)` returns one published
group while a name the model does not carry is refused by name. After each
completed walk the published values are a replay over the retained
forward and adjoint slabs on the chain both modes share — `phi0`/`a0_adj`
for `H0`/`A0`, the retained
`phi1`/`a1_adj` for `A1`, and the basis adjoints for the compact R0/R1
networks —
chained through the transposes of the staged table folds, the a1 forward
GEMM and the chain's `projection · dQ` and `A0 · dQ^T` products, and agree
with the whole-module FP64 replay within the recorded
tolerance `rtol=1e-3, atol=1e-14` on host and on the device (measured
two-layer maxima on host: 7.5e-15 absolute, 1.9e-4 relative); the same
replay is pinned against a central finite difference in weight space.
Whole-module refuses gradients for models without an R1 compact network (a
pre-existing whole-module refusal), so a single-layer staged model serves
its `R0` group with `H0` and `A0` and has no whole-module reference — its
gradient chain is covered by the staged finite difference. Every group runs
on `sm_120`: on one NVIDIA GeForce RTX 5090 (driver 610.43.02, compute
capability 12.0), the measured maxima of the staged route against
whole-module on the same backend are 1.2e-14 absolute and 9.5e-4 relative,
and against the host staged route 4.6e-15 absolute and 1.1e-3 relative,
gated in the device test at `rtol=1.0e-2, atol=1.0e-13` — one-model
measurements, no speed claim. With gradients enabled, an evaluation
admitted through the distributed staged entries is refused before anything
is published, with the message "Foundation pipeline parameter gradients are
not gathered across ranks on a distributed staged walk." Enabling gradients
pins `full-retention-v1`: an explicit
`execution_staged={"state_policy": "reuse-adjoints-v1"}` is refused by name
while they are on, and enabling them while that policy is pinned is refused
by name. There is no calculator keyword; read the result from the evaluator.

The replay's computation mode is selected with
`evaluator.set_execution_parameter_gradient_replay("host" | "kokkos")`
and read back through the `execution_parameter_gradient_replay` property
(any other value is refused by name). `host` stays the default: it is the
exact reference the parity tests compare against, and the recorded cost
below is the owner's input to a decision on the default, not a change of
it. On that record `kokkos` is the faster mode at every measured size
(7.7 against 979.4 us/atom of gradient cost at 1,029 atoms; below eleven
us/atom and below ten times the walk), so select
it for a cell the `host` admission refuses, and the refusal names it. In
`host` the replay mirrors the walk's per-node and per-edge slabs to the
host and runs the folds as host loops and the chain's products through
the host BLAS path. In
`kokkos` the two per-edge network folds run as a fixed-order two-phase
Kokkos reduce on the evaluator's execution space, in chunks of 16 compact
edges: phase one launches one work item per (edge chunk of a spline
coefficient cell, table function) and sums the chunk's edges in compact
edge order into a partials entry the item alone writes; phase two
launches one work item per (cell, cubic order, function) and combines the
cell's chunk partials in ascending chunk order, writing the coefficient
adjoint table entry once. No atomics reach a coefficient table or a
partials table, so a `kokkos` replay is bitwise repeatable; the summation
order differs from the host fold's, so the `compact_radial.*` groups
agree with the `host` replay within `rtol=1e-10` and
`atol=1e-12*max(abs(host group))`, every other group keeps its
comparison, and `host` remains the exact reference. The node-slab
products (`dQ` and the `A1` group) come from double GEMMs over double
copies of the retained slabs, with the small results downloaded once and
scattered on the host. After the folds both modes run one chain, which
`host` shares: the `A0_weights.l*` group is the neighbour sum of `H0`
times the `projection · dQ` product, computed as two products through the
same GEMM path (device GEMMs, or the host BLAS path on the host backend)
with the old nest's reduction index as the GEMM's `k` index, and the
`H0_weights` and projection-adjoint groups are the elementwise kernels
over those products. The operands, products and deltas are
evaluator-owned views that keep capacity across replays, and the chain
reads evaluator-owned caches, rebuilt when their key changes and never
shared between models: the Phi1 host mirrors by the Phi1 tables'
data-pointer identity; the per-pair factorized `R0` tables by the species
pair and the compact model's identity; the network forward activations by
(network, species pair), their model identity and the reverse extent;
and the `R1` term table by the node count and the per-`l` path counts.
Contract A is unchanged: `compact_radial.*` agrees with `host` within
`rtol=1e-10` and `atol=1e-12*max(abs(host group))`, and a `kokkos`
replay is bitwise repeatable. The `A0` groups moved in the last bit when
their products became GEMMs — a maximum relative difference around
`1e-13` on the two-layer capture, every other group bitwise equal —
within contract A. The `max_bytes` budget bounds host bytes only: in
`kokkos` mode the execution-space double copies (about 360 MB at the
3,993-atom supercell of the 3-atom water cell) are allocated outside the
budget, so the budget does not bound device memory, and on a device too
small for them the failure is the CUDA allocation error, not the named
`ValueError`. The folds' chunk partials are, per fold, the per-cell sum
of `ceil(cell_edges/16)` chunk entries of `4*functions` doubles each
(264,192 bytes for R0 and 5,283,840 bytes for R1 at 1,029 atoms,
1,024,000 and 20,480,000 bytes at 3,993 atoms; the two occupied
coefficient cells of the qualification fixture give 129 chunks at the
1,029-atom cell and 500 at the 3,993-atom one), and the admission sums
them with the coefficient tables,
so on every backend they count against the host-bytes budget. On the
host backend the retained chain views and the double copies are host
bytes outside that admission (on a device backend they are
execution-space memory): the admission's sums do not change, and in
`host` mode the estimate-against-measured gap widens by the retained
capacity. Parameter
gradients are not served on the Kokkos device graph — the neighbor graph
falls back to the host builder when they are enabled.

On a staged one-layer `MACE` evaluator, `_prepare_factorized_graph` takes the
keyword-only `num_receivers`, `receiver_feature_indices`, and `feature_types`
beside its five positional views and admits `num_feature_nodes >=
num_receivers`: the receivers are a subset of the feature nodes and every other
feature node is a ghost source. `atom_forces` then has `3 * num_feature_nodes`
entries and `foundation_pipeline_report["distributed_shape"]` is
`"single_layer_ghost_features"` (`"none"` on a full graph). Fewer feature nodes
than receivers, a two-layer evaluator, and a pinned
`execution_staged={"state_policy": "reuse-adjoints-v1"}` are each refused by
name; the unpinned policy resolves to `full-retention-v1` on such a graph.

`direct` is the first-class performance path. Two-interaction models require a
matching admitted R1 artifact; admitted single-layer models run without R1
specialization, although capacity planning may still compile or load M0/R0
operator modules. There is no compiler-free execution mode; use mace-torch for
the reference implementation. The `jit` argument is deprecated and ignored;
`SYMMETRIX_JIT_POLICY` controls required specialization or the explicit
diagnostic-disabled policy.

Pass `corrections=[D2Correction(...)]`,
`corrections=[D3Correction(...)]`, or
`corrections=[FourierD3Correction(...)]` to add one native dispersion correction.
`D2Correction(functional="pbe", cutoff=40 * ase.units.Bohr, skin=0.5)` uses
fixed coefficients and zero damping. `D3Correction` additionally accepts
`damping` (`zero`, `bj`, `zerom`, or `bjm`) and
`coordination_cutoff`. All lengths are Angstrom. Both corrections contribute
energy, free energy, per-atom energies, forces, and ASE-order stress through
the loaded Kokkos backend. They require no optional Python package; the empty
`dispersion` extra exists only for installation compatibility.

`FourierD3Correction` is the fully periodic reciprocal-space modified D3(BJ)
model. It accepts either `mesh_spacing` (default 1.0 Angstrom) or an explicit
three-axis `mesh`, plus `spline_order`, `decomposition_tolerance`, optional
`rank_cap`, `chunk_size`, `coordination_cutoff`, and `skin`. It requires a
provider-capable KokkosFFT build and has no real-space D3 fallback. See the
user guide for the model distinction, geometry gate, mesh convergence, and
backend qualification boundary.

`dispersion=True` is deprecated and translates to one `D3Correction` with the
legacy damping, functional, and cutoff arguments, emitting `FutureWarning`.
It cannot be combined with `corrections`. `dispersion_device` checks that a
legacy request matches the already-loaded backend and never transfers work to
another device. See {doc}`/user/dispersion_corrections` for graph ownership,
neighbor policy, units, diagnostics, and unsupported method families.

Ordinary models implement `energy`, `free_energy`, `energies`, `forces`, and
`stress`. MACEField models additionally expose `polarization`, `becs`, and
`polarizability` when supported by the model and requested calculation.

MACE Polar is a separate public native evaluator over the same non-public
backbone engine; it does not invoke `MACENonlinearKokkos`. Its family adapter
passes compact graph inputs to one native whole-model transaction and receives
energy, free energy, forces, stress, and dipole. Retained features, product
seeds, electrostatic tables, and adjoints remain native and device-resident.
Explicit Polar-only options are rejected for other model families.

`polar_electrostatics="auto"` uses real space for an isolated system and
direct reciprocal space for partial periodicity. For full periodicity it can
select PME at the 40 million atom-mode threshold on a supported build.
Use `polar_electrostatics="pme"` with `polar_pme_mesh=(64, 64, 64)` and
`polar_pme_order=6` to pin the mesh and order on OpenMP or CUDA with an
enabled FFT provider. The calculator reports its selection through
`polar_electrostatics_diagnostics["resolved_solver"]`. The
exported JSON carries no solver or reverse-strategy selection. FP32 and FP64 E,
EF, EFS, and dipole are qualified on CPU and CUDA for the released M
checkpoint; isolated public stress is exactly zero. Mixed-system batches are
not supported.

Checkpoint extraction may require Python and upstream MACE. Evaluating an
exported MACE Polar JSON is owned by the native family evaluator; the Python
calculator is only an ASE adapter. The same native transaction is available to
the compact C++ consumer and the LAMMPS pair
style described in {doc}`/user/lammps`.

With a positive `neighbor_skin`, fully periodic `direct` Kokkos calculations
construct and retain the candidate neighbor graph in native Kokkos memory.
The ASE layer keeps only node-sized state for Verlet validity checks. Energy,
forces, stress, polarization, polarizability, and MACEField BECs use this path;
host edge arrays are retained only by the legacy pair-derivative BEC reduction,
which evaluators exposing the device-bins reduction no longer need. The
diagnostic environment variable `SYMMETRIX_NEIGHBOR_BACKEND=host|kokkos` pins
either implementation. On CUDA and HIP, the default `automatic` selects the host
builder below 512 atoms and Kokkos at 512 atoms or above when native
construction is eligible; the staged MH0 route instead takes Kokkos at every
cell size on those execution spaces, because it prepares its graph per
evaluation. Serial and OpenMP use the host builder by default.
An evaluator in a stateful execution profile (the factorized observer or
execution parameter gradients) uses the host builder under either setting,
because native construction prepares only the direct-profile schedule.
The calculator attribute `neighbor_graph_backend` reports the implementation
that built the current cached graph.

`SYMMETRIX_STAGED_FUSED_FP16_GEMM=1|true|on` enables fused 3×FP16
whole-product GEMMs for FP32 MH0 staged execution on CUDA `sm_80` (A100).
The FP32 cuBLAS path remains the default and handles shapes the fused
kernel does not admit. Each served operand is checked in the kernel. An
operand that is non-finite or has magnitude at least 65504 triggers a named
error before the staged evaluation publishes results. The error names the
product index, and the finalizer clears the status word for the next call.
Weight tables are checked at model load. A range error requires the caller
to retry with FP32 if desired. The option is refused by name on CPU, HIP,
and CUDA builds or devices outside `sm_80`.

`foundation_pipeline_report()` records the selected mode
(`fused_fp16_gemm_mode`), served products (`fused_fp16_gemm_served`),
and fallback counters while the opt-in is active.

### Multi-structure batch evaluation

Two public entry points in `symmetrix.batch` share one strict admission and
evaluate a sequence of `ase.Atoms` as one joined, disconnected neighbor graph
before splitting the results back per structure:

- `Symmetrix.evaluate_batch(structures, properties=("energy", "forces"))`:
  one-shot batch evaluation returning an index-aligned `list` of `dict`.
- `symmetrix.JoinedBatchEvaluator(calculator, *, native_atoms=None, neighbor_cache_size=64)`:
  persistent evaluator that keeps per-trajectory neighbor caches and the
  prepared joined graph across calls. Each trajectory carries a
  `symmetrix.JoinedBatchSource` token in `Atoms.info[JOINED_BATCH_SOURCE_KEY]`
  (literal `"atombatch_source"`, preserving the `atombatch` 0.1.x compatibility
  contract). `native_atoms` optionally routes structures at or above that atom
  count through `calculator.calculate()`.

Each returned dict carries `energy` (the FP64 sum of that structure's node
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
- Staged MH-1 (`execution_pipeline="staged"`, `staged_mechanism="mh1-bundle"`)
  for `MACE_Nonlinear` in `float32` or `float64` where admitted. The native
  walk (`mh1_pipeline_walk="native"`) requires an untiled plan and uses one
  cursor over host-built candidate lists. Set `SYMMETRIX_NEIGHBOR_BACKEND`
  to `host` or leave it at `automatic`. Each segment supplies
  its own periodic images and cell. In-skin motion reuses the cursor and a
  cell change refreshes reference edge vectors. The native stress reduction
  uses each structure's compact receiver rows and volume.
- Staged `MACELES` (`execution_pipeline="staged"`,
  `staged_mechanism="foundation-in-evaluator"`) in `float32`: joins the MH-0
  short-range backbone and latent-charge readouts into one staged pass while
  evaluating each segment's LES monopole term on its own cell and PBC,
  publishing `les_energy`, `mace_les_energy`, and `latent_charges`.
- `MACE_Polar` (`execution_pipeline="whole-module"` or untiled
  `execution_pipeline="staged"` with `staged_mechanism="mh1-bundle"`): shares
  one joined MH-1 backbone forward and reverse pass across all structures while
  running the polar delta chain per segment, supporting per-structure
  `total_charge`, `total_spin`, `fermi_level`, and `electric_field` and
  publishing `dipole` when requested.

`joined_neighbor_skin=None` uses at least 1 Angstrom of topology reserve for
source-keyed trajectories while leaving ordinary single-structure calculations
at `neighbor_skin`; an explicit value must be at least `neighbor_skin`.

Every other route refuses by name with a `ValueError`: the staged MH-1
Python reference walk or an explicit Kokkos neighbor request on staged MH-1,
unmatched staged mechanisms, non-direct execution modes,
second-order field responses (`polarizability`, `becs`), mismatched family
properties, `MACE_Polar` without configured polar deltas, mixed-axis PBC on
`MACELES`, dispersion corrections, fixed-workspace tiled plans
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

Useful run-time attributes include `execution_plan`, `jit_status`,
`jit_reason`, `jit_artifact_id`, `jit_variant_id`, `low_memory_policy`, `head`,
and `available_heads`.

`execution_plan` reports the native selection for the prepared graph: the
requested algorithm and profile, the selection source and reason, the advisory
memory budget, and the candidate list. The candidates are the plan space the
model family declares, in declaration order, each with its plan id, whether it
is qualified, its estimated graph bytes, and the reason for that verdict. A
family that declares no plan space reports the single plan it selected as one
implicit candidate instead of an empty list. The plan ids are the same
cross-language contract the private `_debug_execution_plan` argument accepts.
The report also carries the per-operator tier binding: `binding_report_version`
and `bindings`, one entry per operator node with the bound implementation id,
its tier, its target and precision policy, its identity fingerprint, whether an
implementation below the generated tier serves it (`portable_covered`), and
whether the artifact is therefore required (`artifact_required`). Version 0 with
an empty list is the pre-binding state a report carries while the prepared
direct path is not the active mode.

A family that
declares no plan candidate space reports the single implementation it selected
as its one implicit candidate, so the report is never an empty plan.


### In-flight fixed-cell relaxation with TorchSim

Install the optional `torch-sim-atomistic==0.7.0` package alongside
Symmetrix-XL. On CUDA, use a CUDA-enabled PyTorch installation with the same
visible device as the selected Symmetrix backend. Select
`SYMMETRIX_BACKEND=cuda13-sm120` (for example, on an RTX 5090) or
`SYMMETRIX_BACKEND=cpu` before starting Python.

`symmetrix.torchsim` provides an adapter for standard staged MH-0 models and
an in-flight scheduler for independent fixed-cell FIRE relaxations. Supply
nonempty, unconstrained, fully periodic cells and an MH-0 model JSON.
See {doc}`/user/execution` for the command-line example and installation steps.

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

The scheduler initializes an active batch, completes trajectories whose
maximum atomic force is below `fmax` (eV/Å) or whose individual `steps` limit
has been reached, and refills vacancies from the queue. Surviving trajectories
retain their FIRE velocities, adaptive timestep and mixing state when the
batch membership changes. `max_active` bounds the number of systems and
`max_atoms` optionally bounds their combined atom count. Choose these limits
for your workload and available memory. Systems may have different atom
counts, compositions and fixed cells. Each system must fit the atom budget
on its own. A final singleton can run through the same interface. The result
is a list of ASE snapshots in input order with single-point energies and forces, plus the `input_index`, `steps`,
`max_force` and `converged` fields in `Atoms.info`. `steps=0` evaluates initial
configurations only.

By default the adapter uses the native fixed-cell simulation evaluator and
the same device for TorchSim. On CPU or CUDA, the tensor bridge copies
packed positions and energy/force results between PyTorch-owned tensors and
the native evaluator in their shared memory space. The CUDA path keeps FIRE
state and those arrays on the device, with a full-device PyTorch
synchronization before native work and a native execution-space fence before
returning results.
TorchSim uses FP64 optimizer state by default, while the staged MH-0
potential evaluates in FP32. Set `bridge="host"` for the ASE/NumPy staging
route if you need to compare the two bridges.

Python manages the queue, reads trajectory identities, layout-validation
status and per-system convergence data, and creates the final ASE snapshots.
Initial structures and fixed-cell metadata come from the host. A change in
batch membership prepares a fresh native packing with the retained model
evaluator and stable trajectory IDs, rebuilding the active neighbor graphs.
Within an unchanged packing, native
skin checks and neighbor-list rebuilds follow the evolving positions, with
synchronized scalar status and edge-count reductions. The optimizer supplies current coordinates on the device after a repack. The
host bridge uses ASE/NumPy copies for each potential call (and the ordinary
calculator for singleton calls). The current adapter provides energy
and forces for fixed-cell FIRE. The native evaluator also computes stress
internally. Stress-dependent optimization and variable cell filters require
a TorchSim model that returns stress.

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
the thread that created it.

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

The weight-aware direct packets use implementation generation 13. Artifacts
from earlier generations are incompatible and must be regenerated; ordinary
calculations retain unity-weight behavior.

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
  `policy_cell`, `deterministic`, `r1_schedule`, `autotune`.
  `stage_variants`, `compile_policy`, and `policy_cell` are admission knobs
  of the staged bundle and have no calculator keyword of their own.
- `mace_nonlinear` — the MH-1 cursor family declared by `MACE_Nonlinear` and
  mounted by `MACE_Polar`: `pipeline_walk`, `node_state_policy`,
  `node_arena_policy`, `tile_mode`, `tile_rows`, `l0_route`,
  `scratch_budget_bytes`.

Each surface consumes only the keys it honors. `Symmetrix` honors
`state_policy`, `deterministic`, `r1_schedule`, `autotune`, `pipeline_walk`,
`node_state_policy`, `node_arena_policy`, `tile_mode`, `tile_rows`, `l0_route`, and
`scratch_budget_bytes`.
It derives `stage_variants`, `compile_policy`, and `policy_cell` from the
model's artifact recipe, so an explicitly supplied one of those three is a
`ValueError` naming the key and `Pipeline`'s `staged` mapping, the surface
that honors them. `Pipeline` honors `state_policy`, `node_state_policy`,
`tile_mode`, `tile_rows`, `l0_route`, `stage_variants`, `compile_policy`,
`policy_cell`, `r1_schedule`, `autotune`, and `deterministic`, threading them
into every session it prepares; it never consumes `pipeline_walk`,
`node_arena_policy`, or `scratch_budget_bytes`, so an explicitly supplied one of those three is a
`ValueError` naming the key and the calculator's `execution_staged` mapping,
the surface that honors them. No staged key is accepted and ignored.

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
    Pipeline,
    PipelineSession,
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
Pipeline(model, *, target, precision, cache_root=None, neighbor_skin=0.0,
         staged=None, use_tiled_execution=False, model_data=None)
```

`staged` is the option mapping described in *Staged options*.
`staged={"state_policy": None}` inherits the route default
(`reuse-adjoints-v1` on admitted foundation routes); `full-retention-v1` and
`reuse-adjoints-v1` are the explicit values. `state_policy` applies to the
foundation routes; MH1 and polar routes raise `ValueError` for a non-`None`
value. The deprecated `mh0_state_policy`, `mh1_node_state_policy`,
`mh1_tile_mode`, `mh1_tile_rows`, and `mh1_l0_route` keywords resolve to the
same entries on a route whose family declares the canonical entry, each with
one `DeprecationWarning`; a keyword belonging to another cursor family is
refused by name rather than silently stored — `mh1_tile_mode` on a foundation
route raises the `mace` family's `ValueError` naming `tile_mode` and its
accepted options.

`model` is an evaluation model JSON path. The released MACEField checkpoint is
a native `.model` file; extract it to JSON with the maintained checkpoint
tooling before constructing the `Pipeline`. `target` is `host`, a CUDA
`sm_<arch>`, or an admitted AMD `gfx<arch>`, matching the loaded backend.
CUDA `sm_120` is the runtime-qualified reference. Standard single-layer and two-layer `MACE`
supports `float32` and `float64` on the host and CUDA, with FP64 parity
qualified on the host and CUDA `sm_120`. `MACEField` and HIP foundation
routes use FP32. MH1 supports both precisions on admitted
targets. To stage `MACELES`, use the FP32 ASE calculator route.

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
a function of the model and precision alone: `session.walk_preparation()` is
the admitted object, `Pipeline(...).walk_preparation` is the one this object
built, and an object that prepares more than one session builds it once. A
layer-0 store is keyed by the model identity, the sorted species vocabulary,
and the precision, not by the graph, so it survives a rebuild that only changed
geometry; `session.l0_store()` is the admitted store and
`Pipeline(...).l0_store` the one this object owns, and the built-in calculator
passes both to the session that replaces a retired one. Host and device accept
both; a session never writes into either object's entries.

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
`single_layer`, `macefield`, or `mh1`. Unsupported families or inconsistent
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
  MACEField native-only transitions are not artifacts and are rejected by name.
- `prepare(graph, *, electric_field=None, handle=None, prepared=None,
  packet_extents=None, volume=None)`: validate the target, precision, cache,
  field, overrides, and graph; compile/admit the complete artifact set; prepare
  the graph and native cursor; and return an independent `PipelineSession` at
  `initial`. `graph` is an ASE `Atoms`-like object with nonempty `(N, 3)`
  positions, `numbers`, `cell`, `pbc`, and `get_volume()`; every element must
  exist in the model. The first successful call freezes the `Pipeline`.
  `handle`, `prepared`, and `packet_extents` share an already admitted
  evaluator and bundle, which is how the staged calculator reuses its own
  admission instead of compiling a second copy; the session then never releases
  that evaluator, and a session over a shared handle refuses stage overrides.
  `volume` overrides the reverse chain's stress denominator, which a zero-volume
  cell needs because ASE reports `0.0` there.
- `close()`: prevent new sessions and clear pending overrides. Existing
  sessions remain independent and valid.

`electric_field` is accepted only by MACEField. It is one finite `float64`
vector of shape `(3,)`; `None` means zero field. It is immutable for the
session, so a different field requires a new session. Non-field routes reject a
non-`None` value rather than ignoring it.

### `PipelineSession`

Returned by `Pipeline.prepare`; it is confined to the preparing thread and does
not support concurrent operations. It is a context manager and must be closed,
or used in a `with` block, to release its native owners.

- `checkpoints`: ordered semantic checkpoint names exposed by the route.
- `position`: `initial`, a checkpoint name, or the route's final checkpoint.
- `finished`: whether final-result publication has completed.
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


## Direct Artifacts

`prepare_jit_host_artifact(...)` and `prepare_jit_device_artifact(...)` are
the Python APIs behind the corresponding command-line tools. They prepare R1
artifacts for standard MACE and MACEField compact JSON models; MACE-MH-1 uses
its separate generated program during calculator construction. Artifacts are
specific to the model contract, precision, ABI, implementation generation, and
backend target. Use the command-line wrappers for repeatable deployments.

## Staged MH-0 fine-tuning

`symmetrix.DirectMACEEnergyTrainer(model_file, *, dtype="float64",
neighbor_skin=0.5, jit_cache=None, head=None, execution_pipeline="staged",
trainable="easily-trainable-v1")` owns a full-retention staged calculator.
Supply a two-interaction, non-residual ordinary compact MACE JSON with a
`foundation_pipeline` product basis. The trainer accepts the legacy H1
skip and the format-4 `m0_composite` layout. Use FP64 for derivative
checks. FP32 uses larger directional steps to limit cancellation.

- `train_step(atoms, reference_energy)` and
  `step_batch(batch, reference_energies)` fit total energies.
- `step_force_batch(structures, reference_forces, displacement=None)` and
  `step_stress_batch(batch, reference_stresses, strain=None)` fit one
  derivative observable.
- `step_energy_force_batch(structures, reference_energies, reference_forces)`
  and `step_energy_force_stress_batch(batch, reference_energies,
  reference_forces, reference_stresses)` take one optimizer step over
  the weighted objective. The keyword weights `energy_weight`,
  `force_weight`, and `stress_weight` default to one. Each term is half
  the mean squared residual across all its components. Set
  `energy_normalization="per_atom"` to divide each total energy residual
  by its atom count before squaring. The default is `"structure"`.
- `loss_and_gradients(batch, reference_energies=None, reference_forces=None,
  reference_stresses=None)` returns diagnostics and flat gradients without
  updating weights. Omitted labels disable a term. The batch methods take
  `batch_mode="native"` (one disconnected graph) or `"sequential"`.
  `energy_and_loss_gradients(atoms)` returns energy, `None`, and the
  energy gradient. Passing a target gives the loss and loss gradient.
- Use `parameter_names`, `get_parameters()`, and `set_parameters(mapping)`
  to inspect or replace flat FP64 master weights. The default trains H1,
  A1, H2, both readouts, and M0/M1 in species, coupled basis, channel
  order. `trainable="readout-only"` selects the linear and two MLP arrays.
  Atomic energies, H0/A0, compact radial and density networks, and ZBL stay
  fixed. The native CPU or CUDA walk supplies the retained primals and
  adjoints. Host NumPy contracts them, updates optimizer state, and
  uploads the changed tables into the same evaluator. Reserve the trainer's
  evaluator for staged use. Export a new model to switch execution routes.
- `configure_optimizer(optimizer="adam", learning_rate=1e-4)` also supports
  `"sgd"` and `"adamw"`, `weight_decay`, `gradient_clip_norm`, and a list
  of `parameter_groups` covering all names exactly once. Each group has
  `names` and optional learning rate and decay overrides.
  `configure_lr_scheduler("exponential", gamma=0.95)` and
  `configure_lr_scheduler("reduce_on_plateau")` take effect on explicit
  `scheduler_step()` and `scheduler_step(metric=...)` calls respectively.
  Use `enable_reporting(jsonl_path=...)` and
  `record_validation(metrics={"loss": value}, count=n)` to log a run.
  `save_training_state(path)` and `load_training_state(path)` use NPZ.
  `save_model(path)` writes compact JSON in the input layout and updates
  both the coupled and expanded polynomial weights and stage fingerprints.
