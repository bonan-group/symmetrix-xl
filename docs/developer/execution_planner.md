# Execution Planner

The public defaults are `streamed_edges="direct"` and
`execution_profile="capacity"`, with `use_tiled_execution=False`. The Python
frontend owns artifact discovery and compatibility diagnostics; native code
provides contract validation, backend capability, graph-size and memory
information. Fixed-workspace candidates require explicit frontend opt-in.
The current detailed graph-time plan report applies to MH-0 MACE/MACEField.

The candidate space is family-declared data. Each family registers one
descriptor per whole plan it can run -- the stable plan id, the qualification
predicate, and the byte estimator -- in declaration order, and the report
consumes that list instead of a planner-owned table. MH-0 registers its five
direct plans: `mh0-direct-speed`, `mh0-direct-capacity-y-only`,
`mh0-direct-capacity-retained`, `mh0-single-layer-tiled-v1`, and
`mh0-dual-layer-tiled-v1`. Those ids are the same cross-language string
contract the Python calculators accept as `_debug_execution_plan`, and the
native plan pin validates a requested id against the declared list. A family
that declares no plan space reports the one plan it selected as a single
implicit candidate, with no alternatives to qualify.


## Tier binding

Two layers are separate. The model-architecture layer compiles a loaded model
into a program: a DAG of operator nodes carrying contract parameters and
buffer/layout requirements as pure versioned data
(`libsymmetrix/source/family_interface.hpp`). The execution layer
(`libsymmetrix/source/implementation_registry.hpp`) maps an operator kind to
tiered implementations and binds the highest qualified tier per node.

The tiers are `reference` (T0, single-thread execution of the generic
implementation on the default host execution space, which defines contract
numerics), `portable` (T1, the generic Kokkos implementation, the host-first
correctness backbone), `frozen` (T2, the legacy built-in module topology, still
admitted for the single-layer contracts that ship it and never created anew),
and `generated` (T3, the JIT/RTC artifact). A generated implementation only
qualifies when its artifact is ready, so a direct request without one fails at
graph-preparation time rather than degrading silently.

### Frozen built-in module retirement: performance-gated

The generated R0 pipeline now serves the qualified host, CUDA, and HIP
contracts through one canonical identity and dispatch contract. Installed,
cache-hit, and newly compiled artifacts are physical origins of that same T3
implementation. Exact installed R0 takes precedence over the frozen T2 route;
unsupported but valid shapes continue through runtime generation. The public
R0 report intentionally collapses physical loader names to `generic` or
`generated`, while exposing backend, origin, schedule, profile, and artifact ID
as independent fields.

The frozen `mace_standard_r0` implementation nevertheless remains as the
shadow-qualification oracle because the CPU and HIP deletion gates have not
all passed. For an eligible low-memory M0/R0 node, this temporary path tries
an exact installed artifact when the package supplies a candidate, but an
installed miss or rejection may bind the frozen built-in before cache lookup
or runtime generation (and when the package mode supplies no candidate, the
built-in may bind immediately). Thus installed-to-cache-to-runtime is the
normal generated resolver order, not a universal claim while the frozen oracle
is admitted. The CUDA R0 retirement gate has passed; `mace_standard_r0.hpp`,
admission, and frozen dispatch stay until the CPU and HIP gates also pass
stable recorded campaigns (see {doc}`jit_and_artifacts`).

Other frozen modules have separate coverage and dependency constraints. In
particular, `mace_standard_m0.hpp` still owns term data consumed by the neutral
product-basis plan. R0 artifact-pipeline completion does not claim retirement
of M0/M1 or full generated-only execution.

Admission is per family-backend: a host backend admits a node only when a
qualified implementation below the generated tier serves it, while an
accelerator backend may serve nodes with generated implementations only and
then requires the artifact those implementations were qualified against.
Capabilities are declared honestly per backend, and a capability a backend
cannot serve is reported false instead of silently degraded.

### MH-1 artifact boundary (JIT generation 20)

The current generated host contract is count-agnostic **ABI v7**, and the
model-specific device module is **ABI v5** paired with launch-plan version 7
and **JIT generation 20** (`libsymmetrix/source/jit_generation_version.hpp`,
`symmetrix/source/symmetrix/generated_operator_version.py`). Common M0/M1
product modules own symmetric contractions with disjoint buffers; loaders fail
closed on retired ABIs or generations. See {doc}`jit_and_artifacts` for the
full composition ABI, schedule revisions, and capability masks.

The plan report gained two additive fields, `binding_report_version` and
`bindings`. Version 1 always accompanies a binding list, and version 0 with an
empty list is the pre-binding state a report carries when the prepared direct
path is not the active mode. Each retained evaluator also exposes its compiled
program, its binding report, its capability set, its artifact readiness, and
its diagnostics through the Python bindings (`family_program`,
`family_binding_report`, `family_capabilities`, `family_artifact_readiness`,
`family_diagnostics`). Every pre-existing report field is unchanged.

For standard compact MH-0 models, `speed` is a capability-selected throughput
bundle rather than a synonym for retaining all intermediate state. It retains
harmonic gradients for small graphs and switches to Y-only harmonic storage at
40,960 directed edges when qualified on CPU or CUDA FP32. CUDA FP64 and HIP
retain harmonic gradients. Both variants reuse eligible MH-0 state and
recompute readout state. FP32 uses compact geometry; FP64 retains Cartesian
geometry. Capacity selection uses the same throughput candidate first and may
also select Y-only storage when the estimated device-memory budget requires it.
Debug plan identifiers remain exact even on hosts where no device-memory query
exists.

The public direct-execution matrix is maintained in
{doc}`/reference/execution_support_matrix`; architecture and planner invariants
are described in {doc}`/streamed_edge_execution`. Exact debug-plan identifiers
remain private implementation details in `symmetrix.calculator`.

Staged execution is a separate policy pipeline. The promoted defaults remain
unchanged: `MACE_Nonlinear` uses the whole-module plugin and `MACE` uses the
direct R1 route; `execution_pipeline="staged"` is an explicit opt-in. The policy's
`artifact_recipes` table names every pipeline a cell can select, and the
generated support matrix documents one preparation route per pipeline. Stage
sources are identified by the SHA-256 of their semantic generated source,
resolved independently in requested/installed/user-cache/compile order, and
compiled with four workers by default. The staged route never replaces the
whole-module or R1 default silently.

### MH0 staged R1 compact-radial resolution

Ordinary compact-MH0 extraction remains R0=R1=256 points with
`spline_grid_min=1e-12`, and the retained direct and whole-module routes are
unchanged. Explicit export controls can request a separate R1 grid and grid
minimum:

```json
"compact_radial": {
  "num_spline_points": 256,
  "num_spline_points_by_interaction": {"0": 256, "1": 1024},
  "spline_grid_min": 0.5
}
```

The controls are `r1_num_spline_points` (`--r1-spline-points`) and
`spline_grid_min` (`--spline-grid-min`). With both absent, extraction is
byte-identical to the ordinary 256-point, `1e-12` export. MH1/nonlinear and
Polar reject them by family; a single-interaction compact model rejects an R1
count. The canonical exporter
forwards an optional per-model `canonical_export` block, so canonical release
inputs are generated rather than hand-edited.

The per-interaction field is consumed by the Python and native R1 renderers and
by the runtime table owner. R0 and R1 materialize independent point counts,
spacings, coefficient tables, derivative operators, active-stream metadata, and
packet extents. The selected R1 point count is part of semantic R1 source
identity; the whole-model/native payload identity continues to cover the grid
minimum, basis, networks, and every other numerical input. No second cache-key
scheme is introduced.

Experimental staged `upstream_v03` recipes on the R0=256 / R1=1024 grid are
numerically qualified for independent runtime tables but remain an explicit
opt-in rather than a promoted default.

```{toctree}
:hidden:

/streamed_edge_execution
```
