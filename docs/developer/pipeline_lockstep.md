# Stateful Pipeline Development and Lockstep Comparison

`symmetrix.pipeline` exposes a stateful development interface over the native
MH0 and MH1 cursors. `symmetrix.pipeline_compare` compares two caller-owned
sessions. Both operate on live native evaluations: there is no stage capture,
replay log, serialized global evaluation state, or whole-state download.

The public objects are:

- `Pipeline` in `symmetrix.pipeline`: a frozen model, target, precision, private
  override cache, and pending stage sources.
- `PipelineSession` in `symmetrix.pipeline`: one independent evaluator and
  native cursor at a semantic checkpoint.
- `PolarPipelineSession` in `symmetrix.pipeline` runs the complete Polar
  transaction and exposes a single `finalize` checkpoint.
- `compare_state` and `LockstepComparison` in `symmetrix.pipeline_compare`:
  a stateless comparison of two matching checkpoints and a stateful lockstep
  run that advances two sessions together.

Source overrides are compiled through the same production stage compiler used
by a normal staged evaluation. A live swap installs a compiled production
module into the running session. Neither path records stage inputs or replays
stage outputs.

## Supported routes

The model registry resolves one route. All routes use the same public interface
with route-specific checkpoint and logical-state schemas; there is no global
"nine stages" assumption.

| Route | Model contract | Precision | Final checkpoint |
|---|---|---|---|
| `two_layer` | `MACE`, `num_interactions=2`, field coupling absent | `float32` or `float64` | `finalize` |
| `single_layer` | `MACE`, `num_interactions=1`, `single_layer_readout=true`, field coupling absent | `float32` or `float64` | `finalize` |
| `macefield` | `MACEField`, `has_field_coupling=true`, two interactions | `float32` | `finalize` |
| `mh1` | Two-interaction `MACE_Nonlinear`, field coupling absent | `float32` or `float64` | `finished` |
| `polar` | `MACE_Polar`, one to three interactions | `float32` or `float64` | `finalize` |

Unsupported family/flag combinations fail when the `Pipeline` is constructed.
A MACEField model must declare field coupling; a nonlinear model must not.
Single-layer field coupling is refused. An unregistered family has no pipeline
route; a standard non-field MACE model must declare one or two interactions.

Polar's staged route mounts the MH-1 stage set unchanged and admits the
targets the polar evaluator admits (host, CUDA, and HIP today); there is no
separate staged-target flag on the declaration.

The MACE-POLAR-1 staged calculator selects the backbone packet by depth.
M keeps sequence v3. S and L use sequence v4 with one and three interactions
respectively. S has one linear head and no interlayer fold. L has two linear
heads and a nonlinear bias head. Each reverse fold must finish before the
receiving layer merges its Polar seed. The calculator drives this native
transaction directly.
Polar node-program tiles share the retained feature and adjoint slabs.
The third layer's transpose writes a full-graph product seed before the
second layer's reverse begins.

`Pipeline.prepare(atoms)` returns a thread-confined `PolarPipelineSession`
for Polar models. The backbone forward pass, recursive field updates and
seeded reverse pass share one `finalize` checkpoint. The session owns its
evaluator and retains the staged bundle across calls.

```python
from symmetrix.pipeline import Pipeline

pipeline = Pipeline(
    "polar.json", target="host", precision="float64",
    polar_electrostatics="direct_reciprocal",
)
with pipeline.prepare(atoms) as session:
    session.run_until("finalize")
    first = session.finalize()
    second = session.evaluate(next_atoms)
```

`finalize()` completes a pending transaction and returns an independent copy
of the results, including energy, forces, stress and dipole. `reset()` allows
the current input to run again. Pass a global `electric_field` to `prepare`
or `evaluate`, or supply it alongside `total_charge`, `total_spin` and
`fermi_level` in `atoms.info`. The calculator's `polar_electrostatics`,
`polar_pme_mesh` and `polar_pme_order` options are available on `Pipeline`.
Select the neighbor backend when preparing the session. For explicit
`kokkos`, supply a positive skin and a fully periodic cell.

Polar exposes no intermediate cursor state. Lockstep comparison, state
arrays, source overrides and stage swaps require a cursor session. The
cursor-specific instructions below apply to the other routes.

A released MH1 evaluation export must select head `omat_pbe`, retain all 89
elements and ZBL, and use 1024 radial spline points. Generalized test models and
fixed-seed fixtures are not acceptance checkpoints. The MH0 export is generated
from the released OMAT-0 medium checkpoint; the MACEField input is the native
model checkpoint; and single-layer qualification uses the merged canonical
one-interaction models and their staged controls.

The target is `host`, a CUDA `sm_<arch>`, or a HIP `gfx<arch>`, and it must
match the backend loaded in the process. Development and qualification happen
on `sm_120`, `sm_80`, and `gfx1151`; those are the architectures with recorded
evidence, not an admission list — any other CUDA or HIP architecture is not
refused by name, and any build or run failure surfaces with no host,
whole-module, or other-device fallback. Foundation routes
(`two_layer`, `single_layer`, `macefield`) support FP32 only on HIP (and FP64
on host and CUDA for one- and two-layer standard MACE); MH1 supports FP32 and FP64.

## Preparing sessions on CPU, SM120, and gfx1151

Run each backend in a fresh process, because backend selection is process-wide.
The examples below use an illustrative 320-atom SrTiO3 structure; real
qualification uses its own pinned structure, seed, cutoff, skin, and noise.

```python
import numpy as np
from ase.build import bulk
from symmetrix.pipeline import Pipeline

# Supported models. The single-layer file is any admitted one-interaction
# export with single_layer_readout=true. The MACEField entry is an evaluation
# JSON extracted from the released native .model checkpoint; see below.
ROUTE_MODELS = {
    "two_layer": ("mace-mh0-original.json", None),
    "single_layer": ("mace-single-layer.json", None),
    "macefield": (
        "macefield-omat-dielectric.json",
        np.array([0.01, -0.02, 0.03], dtype=np.float64),
    ),
    "mh1": ("mace-mh-1-omat_pbe-s1024.json", None),
}

atoms = bulk("SrTiO3", "perovskite", a=3.905, cubic=True).repeat(4)


def open_route(route: str, target: str):
    model, field = ROUTE_MODELS[route]
    return Pipeline(model, target=target, precision="float32").prepare(
        atoms, electric_field=field
    )

# CPU process:
#   OMP_NUM_THREADS=1 KOKKOS_NUM_THREADS=1 SYMMETRIX_BACKEND=cpu python script.py
for route in ROUTE_MODELS:
    with open_route(route, "host") as session:
        assert session.target_backend() == "host"

# SM120 process (a separate run):
#   SYMMETRIX_BACKEND=cuda13-sm120 python script.py
for route in ROUTE_MODELS:
    with open_route(route, "sm_120") as session:
        assert session.target_backend() == "sm_120"

# gfx1151 process (a separate run):
#   SYMMETRIX_BACKEND=rocm7-gfx1151 python script.py
for route in ROUTE_MODELS:
    with open_route(route, "gfx1151") as session:
        assert session.target_backend() == "gfx1151"
```

Select the backend before importing Symmetrix when using the environment
variable. `target` must match the loaded backend; asking a CPU build for
`sm_120`, or an SM120 build for `host`, fails at `prepare` rather than falling
back silently.

`prepare(graph)` accepts an ASE `Atoms`-like object with `positions`,
`numbers`, `cell`, `pbc`, and `get_volume()`. The positions must be a nonempty
`(N, 3)` array and every element must appear in the model's `atomic_numbers`.
The graph is prepared once per session and is immutable for that session.

A `Pipeline` may create multiple independent sessions, but its configuration
freezes after the first successful `prepare`. Each session has its own
evaluator, workspace, prepared graph, and artifact generations. A session is
confined to the thread that prepared it; concurrent operations on one session
are refused.

## Candidate neighbor skin

`Pipeline(..., neighbor_skin=0.0)` controls the candidate neighbor graph, not
the numerical model cutoff. The skin must be a finite nonnegative scalar; a
boolean, list, NaN, infinity, or negative value is rejected at construction.
The default `0.0` preserves exact-cutoff behavior: the candidate graph is built
at the model cutoff and candidate and active edge counts are identical.

With a positive skin, the host neighbor graph is built at
`effective_cutoff = model_cutoff + neighbor_skin`. Only edges with
`radius < model_cutoff` are numerically active; an edge in the skin is retained
as candidate topology for a later reuse path and never enters a computation.
Foundation routes keep the candidate topology in the native cursor and compact
the active edges natively by the model cutoff. MH1 preparation projects the
active graph (`radius < model_cutoff`) before constructing its cursor. Neither
path changes an active numerical kernel.

## Sharing an admitted evaluator

`Pipeline(..., model_data=...)` accepts an already-parsed model payload, and
`prepare(graph, handle=..., prepared=..., packet_extents=..., volume=...)`
accepts an already-admitted evaluator, its prepared artifacts, and its packet
extents. That is how the staged calculator drives one session over its own
admission instead of compiling a second copy: the session never releases the
shared evaluator, and a session prepared over a shared handle refuses stage
source overrides because the owner admits its own bundle. `model_data` is an
independent optional parameter, and the staged options keep the route's own
defaults, so an existing caller is unchanged: the MH1 tiling selection is
`staged={"tile_mode": ..., "tile_rows": ...}` and the layer-0 route is
`staged={"l0_route": ...}`. The deprecated `mh1_tile_mode`, `mh1_tile_rows`,
and `mh1_l0_route` keywords still resolve to those entries. `volume` overrides
the reverse chain's stress denominator, which the MH1 route needs on a
zero-volume cell.

```python
with Pipeline(
    "mace-mh0-original.json",
    target="host",
    precision="float32",
    neighbor_skin=0.5,
).prepare(atoms) as session:
    summary = session.state_summary()
    graph = summary["graph"]
    extents = summary["logical_extents"]
    print(graph["cutoff"], graph["neighbor_skin"], graph["effective_cutoff"])
    print(extents["active_edges"], extents["candidate_edges"])
```

`state_summary()["logical_extents"]` reports `nodes`, `edges`, `active_edges`,
and `candidate_edges`; `edges` is the active count. `state_summary()["graph"]`
reports:

- `cutoff`: the model cutoff;
- `neighbor_skin`: the configured skin;
- `effective_cutoff`: the candidate graph cutoff;
- `active_edges` and `candidate_edges`;
- `identity`: a SHA-256 digest of the complete candidate graph (positions,
  numbers, cell, periodicity, sources, edge vectors, radii, and effective
  cutoff).

The graph identity and both edge counts are stable across `reset()` and
reaching the final checkpoint. A lockstep comparison requires the candidate
graph identity to match, so sessions with different skins or candidate topology
cannot be compared. For qualification, record the measured active and
candidate counts separately; do not infer either from the atom count. The
lockstep qualification driver (`benchmarks/pipeline_lockstep.py`) uses a 0.5 Å
skin over a 6.0 Å model cutoff and reports both measured extents.

## Global electric field input

Only the MACEField route accepts `electric_field`. It is one finite `float64`
array of shape `(3,)` and is immutable for the session. `None` means zero field.
Per-node fields, extra axes, non-finite values, and `float32` vectors are
refused. Non-field routes reject a non-`None` field instead of ignoring it.

The released MACEField checkpoint is a native `.model` file, not a JSON
evaluation file. Extract it in an owner task root using the maintained
checkpoint extraction tooling, then pass the resulting JSON path to
`Pipeline`. The released checkpoint uses the `mp-dielectric` head:

```python
import json
from pathlib import Path
from symmetrix.extract_mace_data import extract_mace_data

data = extract_mace_data(
    "MACEField-MH-0-omat-dielectric.model",
    species=sorted(set(atoms.numbers.tolist())),
    head="mp-dielectric",
)
Path("macefield-omat-dielectric.json").write_text(json.dumps(data))
```

The extracted model retains two interactions and the field-coupled affine
pre-linear-up contract. A single-layer field model is not a supported route.

```python
field = np.array([0.01, -0.02, 0.03], dtype=np.float64)
session = Pipeline(
    "macefield-omat-dielectric.json",  # extracted from the released .model
    target="host",
    precision="float32",
).prepare(atoms, electric_field=field)
```

A different field requires a new session; `reset()` retains the field. The
comparison identity includes the exact field bytes and shape, so two sessions
with different fields cannot be compared.

After the final checkpoint, MACEField exposes `electric_field_adj` and
`polarization`. The native reduced result defines

```text
polarization = -electric_field_adj / volume
```

where `volume` is the prepared cell volume. Both are shaped `(3,)` and are
available through `state_array` and are listed in
`state_summary()["valid_fields"]`. Qualification checks `electric_field_adj`
and polarization against the unmodified whole-model route, and checks
polarization against a field finite difference of energy using the established
0.01 field step and a 1e-5 absolute gate. `reset()` clears
`electric_field_adj` and every other dynamic field before the next evaluation.

`polarizability` and `becs` are not `PipelineSession` state fields. The staged
calculator route publishes them by central field differences of the
first-order staged outputs; see *Supported routes* for the construction, the
step, and the gates.

## Checkpoints and logical state

`PipelineSession.position` is `initial`, a semantic checkpoint name, or the
route's final checkpoint. `checkpoints` is the ordered tuple of transitions
this route exposes. Use it rather than hard-coding a stage list:

```python
with open_route("mh1", "host") as session:
    print(session.checkpoints)
```

The two-layer MH0 route covers all nine artifact stages, six interleaved GEMM
transition checkpoints, and final force, density, and result publication.
Final energy, forces, and stress are logical state fields (for example
`node_energies`, `atom_forces`, `directed_forces`, and `stress`), not a
whole-model calculator result.

The single-layer MH0 route covers its five artifact stages and the native R0/H1
GEMM transitions. Its `readout` artifact is fused: it produces M1/H1 and
initializes the H1 adjoint. R1/A1/M1 fields are invalid and absent from the
single-layer state rather than being zero-filled placeholders. An override or
swap of `readout` therefore retains the fused access contract (`h1` is
read-only and M1 storage is absent), not the two-layer contract.

The MACEField route covers the two-layer artifact stages plus native
product-forward, field-composition, linear-up-forward, linear-up-reverse,
readout-scalar injection, field-reverse, and product-reverse transitions.
Those seven native H1 transitions have no swappable artifact identity:

```text
gemm_h1_product_forward
field_composition
gemm_h1_linear_up_forward
readout_scalar_forward
field_reverse
readout_scalar_adjoint_injection
gemm_h1_product_reverse
```

They are inspectable checkpoints and valid-state transitions, not stages.
`state_summary()["native_only_transitions"]` lists them for a MACEField
session, and `artifact_info(name)` rejects them by name rather than inventing
an artifact record. They cannot be passed to `override_stage` or `swap_stage`.
Field-owned logical buffers from these transitions are still compared normally.

The calculator route (`Symmetrix(..., execution_pipeline="staged")`) uses the
same checkpoints and additionally publishes `polarizability` and `becs`. Those
are response properties, not checkpoints or native transitions: the cursor
returns only the first-order field adjoint, so the calculator evaluates the
prepared staged graph at `E + h e_s` and `E - h e_s` for the three axes and
differences the reduced outputs. `polarizability` is the difference of
`polarization` divided by `2 h eps0`, the whole-module
`-hessian / volume / eps0` identity on its first-order derivative; `becs` is
the difference of the forces divided by `2 h`. One module step `h = 1.6e-2`
serves both properties, so requesting both runs one set of six perturbed
evaluations after the unperturbed evaluation, on one graph generation. Gates
are the whole-module analytic value, a step-halving comparison, and the
MACEField oracle fixture. The construction is backend-agnostic Python over the
staged route and is qualified on the host and on CUDA `sm_120`: a device run
differences `sm_120` stage outputs, while the prepared graph stays host-built
at these fixture sizes (below 512 atoms at the default `neighbor_skin` of
0.5). A `PipelineSession` still exposes `electric_field_adj` and `polarization`
only, and the native response entries keep their refusals.

The MH1 route follows the native MH1 pipeline sequence and adds native
transitions for begin/setup, up interludes, probes, fold, and final reductions.
It covers both legacy and factored layer-0 routes. Superseded stages appear in
coverage metadata but do not produce steps.

A two-layer MH0 rank that owns only part of its local features (the
half-neighbor shape a LAMMPS rank holds under `mpi_message_passing`) prepares
the owned receivers and every remaining local feature as a ghost receiver row
that owns no edge. The prepared graph therefore has one receiver row per
feature node, owned rows first, and the single cursor refuses that shape by
name; it runs through three native entries over the ordinary two-layer
cursor, which pause the walk at two existing checkpoints. The single-rank
checkpoint tuple and the checkpoint tables are unchanged.
`begin_foundation_distributed_evaluation` stops after `gemm_h1_forward`,
where the caller exchanges `h1` forward; `continue_foundation_distributed_evaluation` accepts the communicated ghost rows and stops after
`r1_reverse`, where the caller exchanges `h1_adj` in reverse;
`finish_foundation_distributed_evaluation` runs the rest of the walk and
reduces the forces. The `h1` and `h1_adj` slabs are angular-major
`[l][row][m][channel]` with the feature-count node stride, so every row is
addressable by the rendered stages; the row helpers read and write a row's
`(2l+1)*channels` block per `l` and the view accessors return gathered
`[row][num_LM][channel]` copies, not a reinterpretation. Two costs are
accepted on such a graph: every per-node slab (`m0`, `phi1`, `m1`, the
readout and their adjoints) grows by the ghost fraction, and a ghost row's
readout is computed and discarded. Parity against the full graph is pinned by
`test_staged_distributed_native.py` on a model with signal.

`state_summary()` returns compact metadata only:

- `checkpoint`, `finished`, `route`, and `backend`;
- every currently valid field with `dtype`, `shape`, `active_elements`, and
  `valid`;
- `logical_extents` with `nodes`, `edges`, `active_edges`, and
  `candidate_edges`, where `edges` equals the active count;
- `graph` with `cutoff`, `neighbor_skin`, `effective_cutoff`, `active_edges`,
  `candidate_edges`, and the candidate-graph `identity` digest;
- the `fallback` route reason, if any;
- bundle and per-artifact `generation` values with each artifact's checkpoint
  `coverage`;
- for MACEField only, `native_only_transitions`.

`artifact_info(name)` returns the stage's current `source_origin`,
`source_sha256`, `artifact_sha256`, `variant`, `target`, `cache_key`, `path`,
`generation`, and served-transition `coverage`. Neither call returns arrays.

An enabled execution observer (`_set_factorized_observer`) copies the valid
fields of that state view into `foundation_pipeline_observer` after the walk.
The A0/A1 entries are not laid out like the whole-module observer's
`r0_output`/`output`, which index `(node, harmonic, channel)` in atom order
(`capture_standard_r0_output`); the staged slab is l-major,
`((l²·nodes) + row·(2l+1) + m)·channels + channel`, and its row axis is the
species-sorted receiver row (`node_to_row`). Both routes hold one multiset in
two element orders — the same values, and the same harmonic components at
exact zero on a symmetric geometry — so a lockstep comparison of those
quantities against a whole-module observer compares the sorted values.

### Tile windows and staged tiled walks

The staged launch packet carries a tile window (`row_begin`, `row_count`,
`edge_begin`, `edge_count`; added in packet ABI 7, with slab origin fields
`slab_row_begin`, `slab_rows`, `slab_edge_begin` added in packet ABI 8 in
`symmetrix/source/symmetrix/foundation_pipeline_abi.h`). Every rendered stage
body derives
its row and edge bounds from the window: a window covering the whole graph
runs the same arithmetic and launch order as the untiled walk (bitwise), a
partial window writes only its rows' and edges' elements, and a declared
window is refused by name when the packet is built: windows whose rows or
edges exceed the graph, whose edges reach outside their rows or are not
exactly the edges of their rows, an empty window (rows must not be empty),
and a window whose producer attached no host receiver-offset mirror (a
declared tile window requires the graph receiver offsets). The evaluator serves the
type-grouped row tiles the window bounds — consecutive runs of receiver rows
in the species-sorted row order, each with its compact active edge range and
per-tile `node_to_row` and `receiver_offsets` views (global row and edge
indices) — through `foundation_pipeline_tiles_for_testing`. A per-tile walk
keeps the layer invariant: every transition and every earlier stage runs on
the full window, then the stage runs once per tile on the tile's window, and
the fields assembled in row order reproduce the untiled walk.
`test_foundation_pipeline_tile_window.py` pins the full-window bitwise
identity, the per-stage window bounding, and the several-tile parity.

The staged tiled walk is the native driver over that window:
`compute_tiled_foundation_pipeline_evaluation(tile_rows)` on the evaluator
(and its snake-case testing entry) drives one Foundation cursor through the
whole-graph prefix — the compact active stream and the ZBL pass — then carves
the type-grouped row tiles. A single-layer model launches every rendered
stage and layer transition once per tile inside that tile's window, then the
finalize once on the full window. A two-layer model makes three passes over
the tiles — ZBL and the first layer's forward, the second layer's forward and
reverse over the whole-graph `h1`/`h1_adj`, and the first layer's reverse
from the complete `h1_adj` — recomputing the tile's own first-layer primals
(`r0_forward`, `gemm_r0_forward`) and restoring its readout skip seed from
the graph-sized carry before that reverse, because the reverse's
value-stack rebuild reads `a0` and `m0_scalar_adj` rows pass B's per-tile
writes left at the last tile — with two named execution-space fences between
the passes (`Dual-layer tiled walk H1 boundary`, `Dual-layer tiled walk H1
adjoint boundary`), a once-only `h1_adj` zero before the second pass, and a
per-phase
force and virial fold; the finalize runs once. The walk refuses by name what
it does not serve: a field, LES or alchemical model (`the staged tiled walk
serves one- and two-layer field-free standard MACE only`), execution
parameter gradients, adjoint reuse (`the staged tiled walk refuses adjoint
reuse`; pin the MH-0 state policy to `full-retention-v1`), a tile size other
than the evaluator's receiver limit, and a nonpositive or non-finite stress
volume.
`test_staged_tiled_walk.py` pins the untiled-staged parity at the staged
tolerance (one and two layers, with and without ZBL), the launch counts
(`5*tiles` and `9*tiles + 1` for one layer; `12*tiles` and `20*tiles + 1`
for two), the phase-C contract cell that renders every first-layer
reverse variant and pins its primal reads to the recomputed set, the
retained-field equality with more tiles than types, the zero
net force, the walk over NaN-poisoned slabs, and the named refusals; on a
CUDA backend it also pins the whole-module tiled reference
(`mh0-single-layer-tiled-v1`, at that plan's own tolerance — the plan refuses
every non-CUDA build by name, so the reference arm skips on host).

## Stepping and inspection lifetimes

`step()` executes exactly one native transition and returns a
`CheckpointReport(checkpoint, executed, memoized)`. At the end it raises
`StopIteration`; it never performs an extra transition to detect completion.
`run_until(name)` advances through `name` and stops after it. The name must be
a checkpoint ahead of the current position; unknown, already-passed, or
unreachable names fail before native work.

`state_array(name)` exposes one current valid field without downloading the
whole state:

- On the host it returns a read-only, zero-copy, NumPy-compatible guarded view.
  Indexing, slicing, arithmetic, reshaping, and reductions remain views or
  results of the same cursor storage.
- The host view is valid only until the next `step`, `run_until`, `reset`, or
  successful `swap_stage`. After that, touching the view or any retained alias
  raises `StaleStateViewError`. Copy the data to retain it:
  `durable = np.array(view, copy=True)`, `durable = np.asarray(view)`, or
  `durable = view.copy()`.
- `np.array(view, copy=False)` is refused because it would expose unchecked
  native storage.
- On CUDA the binding synchronizes and copies only that field into an owned
  read-only host array. That array remains independent of later transitions.

An unknown field, a field that is not valid at the current checkpoint, or an
empty name raises `ValueError`. `state_summary()` is the cheap way to discover
which fields are valid.

The per-step script is:

```python
with open_route("two_layer", "host") as session:
    while True:
        try:
            report = session.step()
        except StopIteration:
            break
        print(report.checkpoint, report.executed, report.memoized)
    assert session.finished
```

`reset()` returns to `initial` without recompiling artifacts or rebuilding the
graph. It retains the evaluator, workspace allocation, admitted artifacts,
model tables, and immutable graph preparation, and clears dynamic fields,
final-result publication, and recorded failure state. For MACEField it clears
`electric_field_adj` before reuse.

## Source overrides

`Pipeline.override_stage(name, *, source=None, source_text=None)` registers a
pending source for one route artifact. Exactly one source form is required:
`source` is a readable file path, `source_text` is nonempty literal text.
Repeated calls for the same stage before the configuration freezes replace the
pending source; the latest one wins.

The stage name, source form, and readable source path are checked when the
override is registered; compilation and full contract validation happen during
`prepare`. A compilation or contract failure identifies the stage and leaves no
session. The candidate must preserve model and stage identity, target,
precision, topology and variant, logical input/output extents, access and alias
declarations, required entry points, and route capabilities.

```python
from pathlib import Path

cache = Path.home() / "tmp" / "pipeline-development"
cache.mkdir(parents=True, exist_ok=True, mode=0o700)

development = Pipeline(
    "mace-mh0-original.json",
    target="host",          # use "sm_120" in the CUDA process
    precision="float32",
    cache_root=cache,
)
development.override_stage(
    "r0_forward",
    source=Path("candidates/r0_forward.cpp"),  # .cu for sm_120
)
session = development.prepare(atoms)
```

`cache_root` is mandatory whenever an override is present. If supplied, even
without an override, it must be an owner-private task root: owned by the
current user, mode `0700`, and outside the production JIT cache. The production
root and its descendants are refused. The cache path is also the compilation
cache for swapped candidates.

An MH1 stage override applies to every transition served by that stage
artifact, not only the same-named transition. `artifact_info(stage)["coverage"]`
reports the served transitions. Editing a source path and preparing again
recompiles when its content changes.

After the first session is created, the `Pipeline` is frozen: another
`override_stage` raises `RuntimeError` and requires a new `Pipeline`.
Already-created sessions remain valid because they own independent evaluators
and cursors. `Pipeline.close()` prevents new sessions and clears pending
overrides; it does not close or invalidate existing sessions.

## Safe live swap and reset

`swap_stage(name, *, source=None, source_text=None)` transactionally replaces
one artifact for its future launches. It is for development after both
pipelines have reached a safe checkpoint:

```python
ref.run_until("h1_reverse")
dev.run_until("h1_reverse")

info = dev.swap_stage(
    "r1_reverse",
    source=Path("candidates/r1_reverse.cu"),
)

ref.run_until("r1_reverse")
dev.run_until("r1_reverse")
```

The operation:

1. compiles and validates the candidate completely before changing the
   session;
2. compares its contract against the admitted artifact;
3. refuses a candidate whose artifact has already served a transition in the
   current evaluation;
4. preserves cursor position, logical state, model tables, parameter packs,
   and every unrelated artifact generation;
5. loads the candidate into a temporary module and commits it only after all
   checks pass;
6. increments that artifact's generation and updates provenance and coverage;
7. invalidates associated MH1 probe validation state without discarding
   unrelated valid packs.

A successful swap invalidates existing host inspection views. A failed swap
leaves the old module, position, logical state, signatures, and host-view token
untouched. Route or capability changes are refused; create a new session with
a supported built-in route instead.

An artifact may be swapped only before its first consumed launch in the
current evaluation. If any transition it serves has already run, the call
fails and names the consumed transitions. `swap_stage` never rewinds work. To
select another candidate for an already consumed artifact, call `reset()`
first, then swap and evaluate again.

`reset()` and `swap_stage` are distinct: reset reinitializes dynamic state for
the same admitted artifacts; swap changes one admitted artifact before its next
launch. Neither recompiles the full bundle or rebuilds the graph.

## Lockstep comparison

`compare_state` is stateless. It compares two sessions only at their current,
identical checkpoint and owns no history:

```python
from symmetrix.pipeline_compare import compare_state

ref.run_until("h1_reverse")
dev.run_until("h1_reverse")
report = compare_state(ref, dev)
print(report.to_dict())
```

Before comparing, it validates the immutable session identity: model type,
family, route, field-coupling contract, model identity and model-file identity,
backend, target, precision, candidate graph identity, and global electric
field. The candidate graph identity covers the complete graph, including
edges that the skin retains outside the model cutoff, so sessions with
different skins or candidate topology cannot be compared. The two positions
must be the same. A mismatch raises `ValueError`; it is never silently
reconciled.

By default the comparison covers every valid common logical field. Names,
shapes, dtypes, active logical extents, validity, and integral values must
agree exactly. Floating values use their resolved policy. Missing common
fields or a mismatched valid-field set are structural errors. Additional
private fields are not treated as common state. `fields=[...]` is an explicit
diagnostic subset and is reported as reduced coverage; it never approves
reduced checkpoint coverage for a run.

Each compared field entry carries the native `determinism` classification
(`deterministic`, `atomic`, or `atomic_dependent`) and the observed
`max_abs_reference`, the maximum absolute reference payload over the compared
elements. `max_abs_reference` is a magnitude observation, not an error and not
a tolerance. It remains present for bitwise and exact fields, where
`max_abs_error` is zero. These metrics, together with `max_abs_error`,
`max_rel_error`, policy provenance, drift, and policy-failure flags, are
correctness evidence; they carry no launch-performance claim.

`LockstepComparison` owns the run around that primitive while the two sessions
remain caller-owned:

```python
from symmetrix.pipeline_compare import LockstepComparison

with LockstepComparison(ref, dev, checkpoints=None) as run:
    report = run.run()
    document = report.to_dict()
```

With `checkpoints=None`, strict coverage is required before execution: the
development session must expose every live reference checkpoint. Extra
development-only checkpoints are allowed; the runner advances each side
through its own transitions and compares only the shared planned target.
Shared checkpoint order must be compatible.

Reduced coverage is available only by explicitly passing an ordered subset:

```python
run = LockstepComparison(ref, dev, checkpoints=["readout", "finalize"])
print(run.reduced_coverage, run.omitted_checkpoints)
```

The explicit names must be unique, known live reference checkpoints, in the
reference execution order, in the development execution order, and ahead of
both current positions. Omitted reference checkpoints are recorded in
`omitted_checkpoints`; they are never silently skipped. `run.checkpoints`
reports the planned sequence.

Each `run.step()` advances both sessions to the next planned checkpoint,
verifies that every transition preserved its declared read-only fields, and
compares the shared checkpoint. A read-only input may lose validity only when
the same transition declares an `overwrite` alias partner and the cursor's
before-state view reports that pair as an active `exact` alias; the pinned
`full-retention-v1` layout reports the pair as `disjoint` and keeps the strict
rule. Content changes and every other read-only field remain failures. A side
that has no transition needed for the target is not stepped. The report stores
per-side transition mutation diagnostics but no state arrays.

`run.run()` steps through completion or the first failure and returns a
`LockstepReport`. A numerical failure is a result, not an exception. The report
distinguishes:

- `first_drift`: the first bitwise difference that remained inside an
  accepted policy, with checkpoint, field, index, and drift count. It does not
  halt the run.
- `first_failure`: the first policy, structural, or read-only-mutation
  failure, with checkpoint, kind, field, index, values, tolerances, and
  details. It persists for the life of the run.
- `steps`: one compact `CheckpointComparisonReport` per compared checkpoint,
  including transitions, mutation verdicts, and the `ComparisonReport`.
- `final`: the last checkpoint's scalar error summary and finished states.

A failed step halts the runner and leaves both sessions paused at the failed
checkpoint. Further `step()` or `run()` calls raise `LockstepHaltedError`.
`continue_after_failure()` clears that halt once, returns whether the runner
was halted, and does not step either session. Manual session stepping remains
available for inspection; the runner does not hold a lock over the sessions.

Closing a `LockstepComparison` clears only runner metadata. It never closes,
resets, or rewinds the caller's sessions. Use the sessions' context managers or
explicit `close()` calls to release their native owners. All session operations
are synchronous; native transitions release the GIL but never call back into
Python.

### End-to-end control and failure localization

This host/FP32 example uses the released MH0 evaluation export and a five-atom
SrTiO3 cell. It first compares two identical sessions over strict checkpoint
coverage, then changes one expression in `r0_reverse` and locates the first
numerical failure. Run CPU comparisons with one OpenMP/Kokkos/BLAS thread.

```python
from pathlib import Path

from ase import Atoms
from symmetrix.pipeline import Pipeline
from symmetrix.pipeline_compare import LockstepComparison

model = Path("mace-mh0-original.json")
cache = Path.home() / "tmp" / "pipeline-lockstep-example-cache"
cache.mkdir(parents=True, exist_ok=True, mode=0o700)

atoms = Atoms(
    "SrTiO3",
    positions=[
        [0.00, 0.00, 0.00],
        [1.95, 1.95, 1.95],
        [1.95, 1.95, 0.00],
        [1.95, 0.00, 1.95],
        [0.00, 1.95, 1.95],
    ],
    cell=[3.9, 3.9, 3.9],
    pbc=True,
)


def new_pipeline():
    return Pipeline(
        model,
        target="host",
        precision="float32",
        cache_root=cache,
    )


# Reference/reference control: every live checkpoint must pass.
with (
    new_pipeline().prepare(atoms) as reference,
    new_pipeline().prepare(atoms) as identical,
):
    with LockstepComparison(reference, identical) as run:
        control = run.run()

print("control ok:", control.to_dict()["ok"])

# Development candidate: perturb one expression in r0_reverse.
with new_pipeline().prepare(atoms) as reference:
    artifact = Path(reference.artifact_info("r0_reverse")["path"])
    source = (artifact.parent / "plugin.cpp").read_text()
    marker = "tg_T[0][b] += aC_T[3][b];"
    assert marker in source
    candidate_source = source.replace(
        marker,
        "tg_T[0][b] += aC_T[3][b] + 1.0e-3f;",
        1,
    )

    development_pipeline = new_pipeline()
    development_pipeline.override_stage(
        "r0_reverse", source_text=candidate_source
    )
    with development_pipeline.prepare(atoms) as development:
        with LockstepComparison(reference, development) as run:
            perturbed = run.run()

print("first failure:", perturbed.to_dict()["first_failure"])
```

The observed control passed all 19 checkpoints and finished at `finalize` with
`ok=true`. The perturbed run remained identical through `gemm_r0_reverse`,
then halted at `r0_reverse` with this compact failure record:

```json
{
  "kind": "policy",
  "checkpoint": "r0_reverse",
  "field": "directed_forces",
  "index": 2,
  "reference": -0.0018476773984730244,
  "candidate": -0.0017070216126739979,
  "atol": 0.0,
  "rtol": 0.0,
  "details": ["directed_forces:policy"]
}
```

The failed runner leaves both sessions at `r0_reverse`; it does not silently
continue to final energies or forces. The example's generated-source marker is
specific to this host MH0 artifact. An SM120 override uses `module.cu` and the
corresponding device kernel source.

## Numerical policy

Each field has a determinism class and an optional route-declared policy per
backend. The precedence is:

1. caller per-field `output_tolerances[name]`, as `(atol, rtol)` or a mapping
   with `atol`, `rtol`, and optionally `max_ulp` and `ulp_advisory`;
2. the field's route-declared policy for the current backend;
3. the scalar `(tolerance, rtol)` fallback.

A floating-point field marked exact uses bitwise comparison by default, but an
explicit caller override takes precedence and supplies its numerical policy.
`int32` fields are always compared exactly regardless of those settings.

Zero absolute and relative tolerance means bitwise equality, including signed
zero, for fields that use that policy. Undeclared deterministic fields fall
back to the scalar policy; an explicit per-field override is the only way to
loosen a field that already declares a policy, because the scalar fallback never
overrides a declaration.

Determinism is backend-sensitive:

- CPU bitwise comparisons of the staged MH-0 routes at two or more threads
  need the opt-in `deterministic` host `r1_reverse` variant
  (`stage_variants={"r1_reverse": "deterministic"}`). The default `eb_tiled`
  host body scatters source-row adjoints under per-row spinlocks, so
  multithreaded comparisons of its atomic or atomic-dependent fields require
  explicit nonzero policies; do not present them as bitwise. One OpenMP
  thread, for example `OMP_NUM_THREADS=1 KOKKOS_NUM_THREADS=1` before
  process start, is strict with either body.
- On GPU targets (CUDA `sm_<arch>` / HIP `gfx<arch>`, with `sm_120` and
  `gfx1151` as the qualified references), an `atomic` or `atomic_dependent`
  field must declare a nonzero absolute/relative policy. A missing or zero
  declaration is a schema error, even when the caller supplies an override.
  These fields are never forced to bitwise equality.
- Deterministic GPU fields may declare a bitwise policy; the scalar fallback
  does not override it.
- GPU reference/reference repetitions must pass the declared policy and the
  observed reference/reference spread must be recorded. Tolerances are never
  widened during a run to turn a failure into a pass. A policy change needs
  separate repeatability evidence and review.

The default staged device route is not bitwise reproducible, which is the
measured fact behind the GPU atomic-field rule: on the CUDA `sm_120` target
the default variants' forces and stress vary from one evaluation of one graph
to the next within a recorded bound — forces `2e-7`, stress `1e-10`, ten
times the largest difference observed over twenty rounds in one process and
ten fresh processes on the two-layer alchemical staged model — while the
energy is bitwise and the whole-module route is bitwise. The three unordered
accumulations, each with the `deterministic` variant that replaces it:

1. **`r0_reverse` per-edge force atomics** (`libsymmetrix/source/jit_stage_render_r0.cpp`):
   the `baseline` body's warp-leader fp32 atomics are replaced by
   `kR0ReverseDeterministicKernel`, which stages warp partials in shared
   memory and adds them in fixed warp order.
2. **`r1_reverse` source-adjoint scatter** (`libsymmetrix/source/jit_stage_render_r1.cpp`):
   the packed-edge fp32 atomic scatter is replaced by
   `kR1RowDeterministicTemplate`, which traverses the evaluator's source-row
   index (one owner per row, edges in ascending order, one writer per `h1_adj`
   element) and adds per-edge forces in fixed warp order.
3. **Finalize force scatter and stress fold** (`libsymmetrix/source/mace_kokkos_foundation_pipeline.cpp`
   and `libsymmetrix/source/mace_kokkos_evaluate.cpp`): the finalize kernel's
   fp64 atomic force scatter is replaced by the two-phase ordered finalize
   (`foundation_pipeline_forces_ordered_kernel`, where one 32-lane warp owns
   each `atom_forces` row and sums incoming/outgoing edges in ascending order),
   and the stress kernel's cross-block `atomicAdd` is replaced by
   `foundation_pipeline_stress_ordered_kernel` (CUDA-only; HIP keeps the
   Kokkos stress reduction).

Whole-module reduces each edge in a fixed order and stores it in fp64. One
request selects all deterministic stages together: the calculator option
`Symmetrix(..., execution_pipeline="staged", execution_staged={"deterministic": True})`
and the LAMMPS pair-style keyword `pair_style symmetrix/mace/kk
execution_stage_pipeline staged execution_deterministic yes`, both of which
overlay the `deterministic` variant of every reverse radial stage the
model's stage order declares. With that selection, energy, forces and
stress are bitwise across repeated evaluations of the same atoms on the
same graph and target on host and CUDA `sm_120`; the default variants keep
the recorded bound above. The recording test is
`symmetrix/test/test_staged_device_reproducibility.py`, and the
user-facing statement is `docs/user/execution.md`.

A per-field override can be supplied to either the stateless comparison or the
runner:

```python
LockstepComparison(
    ref,
    dev,
    output_tolerances={"directed_forces": (1.0e-5, 1.0e-3)},
)
```

Do not use a scalar tolerance to mask an atomic-field declaration; use the
route's declared policy unless a reviewed candidate explicitly requires a
different one.

## Process-local MH1 metadata

MH1 uses process-local resource generations as integrity keys: the bundle
generation, parameter-pack generations, probe and probe-artifact generations,
reverse validation generations, and their artifact-generation
counterparts. They key memoization, staleness, ownership, and transition
integrity inside one session.

These generations are metadata, not logical state payload. `state_summary()`
reports the bundle and per-artifact generations plus checkpoint coverage;
`artifact_info()` reports a stage's current generation. The cursor's detailed
state metadata carries the remaining pack, probe, and reverse validation
generations for same-session diagnostics. They are absent from every
compare-visible logical field set. A default comparison therefore covers every
valid common logical field without comparing raw process identities.
Reference/reference identity remains the control and must pass at every
checkpoint under the route's policy.

If an artifact revision ever needs cross-session meaning, expose it as a
deterministic logical revision or content identity, never as a process-global
numeric ID.

## Lifecycle and ownership

Native transition snapshots own their field arrays in their original memory
space. They preserve guards, capacity, logical extents, and tails, deduplicate
exact aliases, and never borrow mutable evaluator workspace. Device snapshots
use device-to-device copies; transition verification and lockstep comparison do
not download device state payloads to the host.

`PipelineSession` and the two compared sessions are caller-owned. Use a
`with` block or an explicit `close()` in `finally`; closing a session releases
its native evaluator, cursor, and carrier. A closed session refuses every
operation, and a host inspection view retained past the closing transition is
already stale. Replacing a session does not make an old session's views valid.

`LockstepComparison` owns only run metadata. Its `close()` or context-manager
exit never closes, resets, or rewinds the sessions it compared; close the
sessions separately. A `Pipeline.close()` prevents new sessions and clears
pending overrides but does not invalidate sessions already created from it.

Sessions are confined to the thread that prepared them, and concurrent
operations on one session are unsupported. Native transitions release the GIL
and never call Python from native code, so no callback cancellation or
background worker exists. Kokkos is initialized once per process and may be
finalized only after every native owner is gone. No session operation changes
the process-selected backend.

## Qualification evidence

Both native cursor families expose `workspace_bytes`, the exact retained
native pipeline workspace for the prepared graph capacities. Qualification
tooling reads it from the session's native cursor; it is a positive integer and
must remain stable across `reset()` and repeated final evaluations. The
lockstep qualification driver (`benchmarks/pipeline_lockstep.py`, covered by
`benchmarks/tests/test_pipeline_lockstep.py`) samples it for both sessions
across repeats and rejects growth.
This is retained-workspace evidence, not process RSS, device free/total
memory, or per-process CUDA attribution; no per-process attribution is claimed
for a global device-memory observation.

Graph evidence is reported separately from state payload: the model cutoff, the
configured skin, the effective candidate cutoff, the measured active and
candidate edge counts, and the candidate-graph identity. On the correctness
workload the driver uses a 0.5 A skin over a 6.0 A model cutoff, requires
`candidate_edges > active_edges`, and reports both counts. Comparison field
entries add the native `determinism` classification and the observed
`max_abs_reference` magnitude. These are correctness and bounded-memory
evidence, not performance measurements.

## Performance evidence is separate

Stepping, state scans, read-only mutation checks, and lockstep comparisons
fence execution and perturb launch timing. Reports from this interface are
correctness evidence, never launch-performance evidence.

Measure performance with separate single-pipeline benchmark runs, not with a
`LockstepComparison` run. Record the exact model identity, backend, target,
precision, thread count, graph, cutoff, skin, and workload before making any
support or performance claim. A comparison report contains no array payloads
and no performance claim.
