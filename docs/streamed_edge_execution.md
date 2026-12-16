# Direct Execution Architecture

Symmetrix-XL evaluates supported compact MACE models with
`streamed_edges="direct"` and `execution_profile="capacity"` by default. Edge
streaming is therefore an implementation property of the normal execution
path, not a feature that users need to enable.

This page describes the architecture and its invariants. Public modes and
backend coverage are maintained in {doc}`reference/execution_support_matrix`;
user-facing capacity controls are documented in {doc}`user/execution`.

## Execution Model

Direct execution specializes eligible radial and equivariant contractions for
the model contract while keeping graph shape and learned weights as runtime
values. Its principal goals are:

- consume, aggregate, or recompute edge intermediates without retaining every
  materialized edge tensor;
- select a qualified storage plan from the graph size, precision, backend, and
  requested properties;
- compile model-specific host, CUDA, or HIP kernels and cache the resulting
  artifact; and
- fail clearly when a required contract or artifact is unavailable instead of
  silently changing algorithms.

The implementation is part of Symmetrix-XL. The upstream direct-execution
project is used as an algorithmic reference and validation oracle, not as a
build or runtime dependency.

The compact two-interaction pipeline contains radial stages R0/R1, node
message stages M0/M1, dense transforms, readouts, and coordinate or field
reverse stages. Native built-in modules remain available on execution paths
that do not request operator specialization. When capacity planning requests a
contract-backed M0, M1, or R0 module, resolution prefers an exact installed
artifact and otherwise compiles and caches the module for the requested
backend. Compilation or loading failures are reported; the planner does not
silently retain a builtin operator or change execution backends. R1 and
compatible MACE-MH-1 programs are specialized from versioned model contracts.

Stage-bundle admission requires exactly two interactions, each with one tied
channel width of its own: the packet carries `layer_0`/`layer_1` node widths in
`layer_N.channels` and message widths in `layer_N.edge_channels`, and its
top-level `channels` and `edge_channels` are the declared maxima over those two
layers rather than a single shared value. A released MACE-Polar checkpoint is
512/128, so the two layers differ and both stage sets render at their own
layer's width. Admission rejects a layer whose own tensor-product paths
disagree with each other, and also a layer whose declared
`layer_N.edge_channels` is not the width those paths tie at, because in both
cases that layer has no single width to declare; preparation refuses such a
model before rendering rather than producing a stage set the bundle calculator
will not accept.

For admitted MH-1 models, each nonlinear layer stops at a canonical product
boundary. Non-final products dispatch ordinary M0 modules and the final scalar
product dispatches M1. These modules are type-agnostic (`type_count=1`) and see
a zero type-index view even for multi-element models. Product output linear,
skip, readout, gates, conditioned messages, density normalization, tensor
products, and their nonlinear reverse phases remain inside the MH-1 pipeline;
the common module owns only the symmetric contraction and its reverse.

One common module is loaded per product layer and invoked in both directions.
Its identity and origin are independent of the full nonlinear plugin. Thus an
installed common module may be reused exactly across standard MACE and MH-1
while the surrounding MH-1 plugin comes from the cache or runtime compilation.
Reporting the whole plugin as prebuilt because one or more product modules are
prebuilt is incorrect.

## Public Selection

The supported public spellings are:

| Request | Role |
|---|---|
| `direct` | Default prepared execution; two-interaction models require a matching R1 specialization, while admitted single-layer models use prepared R0/M0 execution without an R1 specialization. Capacity may still specialize their M0/R0 operators. |
| `auto` | Temporary compatibility request that selects `direct`. |

`factorized` and `direct_streamed` are compatibility aliases for `direct`; in
the Python frontend they preserve the former throughput behavior by changing
an otherwise-`capacity` request to the `speed` profile. Use literal `direct`
for capacity behavior. They do not emit a deprecation warning. The removed
`receiver_factorized` selector is rejected;
historical benchmark records that mention it describe an earlier
implementation.

There is one evaluator stack. A `direct` request runs the prepared path against
a contract-bound generated artifact and fails at graph preparation without one;
mace-torch is the reference implementation and the comparison path. The retired
`use_kokkos` argument and the standalone
CPU-native evaluators it selected are gone; both legacy forms of the argument
are rejected explicitly.

## Capacity Planning

`execution_profile="capacity"` ranks qualified internal plans using an advisory
memory estimate and selects the fastest estimated fit. If none fits the
advisory budget, it attempts the smallest qualified plan and lets allocation
determine feasibility. `execution_profile="speed"` selects the qualified
throughput plan without consulting available device memory.

The planner can vary harmonic-gradient retention, compact geometry, M1/readout
recomputation, and reuse of dead forward storage. Bounded tiled workspace is a
separate opt-in through `use_tiled_execution=True`; enabling it permits the
planner to consider those plans but does not force their selection.

`low_memory=True` and `low_memory=False` remain deprecated compatibility
spellings for the capacity and speed profiles. New callers should use
`execution_profile`.

After graph preparation, `calculator.execution_plan` reports the requested
algorithm and profile, selected MH-0 plan, active graph dimensions, planned
capacities, estimated bytes, and the selection reason. Private debug plan pins
exist for implementation tests and qualification drivers; they are not public
workflow controls.

## Runtime Artifacts

Model-specialized two-interaction direct execution requires a model-,
precision-, ABI-, generation-, and target-specific artifact:

- Serial and OpenMP use a C++20 host compiler selected by `CXX` or `c++`.
- CUDA uses NVRTC by default for device specialization.
- HIP uses hipRTC by default for device specialization.
- LAMMPS consumes prepared artifacts. An explicit staged request may compile
  missing stages during setup on the supported host and `sm_120` paths when
  compile-on-miss is enabled; `stage_compile_on_miss no` and `package-only`
  never invoke a compiler.

Whole-model operator preparation compiles independent R1, M0, M1, and R0
generated units concurrently when they are all needed, then loads and
validates them in R1, M0, M1, R0 order. That operator pipeline is separate
from the per-stage scheduler described below. GCC and Clang do not have a
portable single-translation-unit equivalent of NVRTC split compilation, so
host parallelism is applied between independent artifacts rather than within
one compiler invocation.

Compilation or loading failure is fatal for direct execution. Set
`SYMMETRIX_JIT_POLICY=none` only for diagnosis; there is no compiler-free
execution route.

Generation-19 MH-1 device composition admits common operator ABI v3 with the
`chunk32` production schedule. `tiled128x4-v1` remains disabled and is not a
production alternative. The model-specific device module is version 5 and its
launch plan is version 6; the current host plugin ABI is v7. Release evidence
requires plan schema `/6`, plan version 6, device ABI 5, generation 19, and
`split_phase_composition=true`; the old `external_product` marker is not a
release-compatible alias. Stale, incomplete, or partial identities are rejected
rather than adapted. Common product buffers are disjoint. Device M0 uses
`table` revision 1, `chunk32` revision 2, and experimental `tiled128x4-v1`
revision 3 with capability mask `0x1b`; device M1 uses revisions 2, 3, and 4
respectively with capability mask `0x0b`. Host M1 `chunk32` remains revision 2
with the host-ABI `0x1b` mask. No device schedule advertises alias safety, and
exact input/output and input/input-adjoint aliases are rejected before launch.
HIP follows the same contract and artifact split, but runtime support
must be qualified on accessible architecture-matched AMD hardware. Compiler and
rendered-source checks alone are not a HIP execution claim.

Artifacts are stored below a per-user cache created with owner-only
permissions. Set `SYMMETRIX_JIT_CACHE` before Python starts to choose an
explicit location. Cache roots, artifact directories, entries, manifests,
sources, and compiled modules writable by group or other are rejected. Paths
must be owned by the current user by default; a foreign-owned read-only cache
is admitted only when `SYMMETRIX_JIT_TRUST_SHARED_CACHE=1` is set explicitly.
Trust is checked again immediately before loading compiled code. Publication
uses content-addressed entries and validates permissions, ownership, manifests,
target identity, file size, and SHA-256 digests before reuse.

Concurrent cache misses compile in private staging directories. Publication
requires atomic no-replace rename by default. On Linux, the cache must
therefore live on a filesystem supporting
`renameat2(..., RENAME_NOREPLACE)`, such as local ext4 or tmpfs. Some parastor
and Lustre deployments on older kernels do not.
Use node-local storage such as `/dev/shm`, or explicitly set
`SYMMETRIX_JIT_PUBLISH=lock-fallback` to publish under a destination-adjacent
exclusive lock file with ordinary rename. The fallback has a small
cross-process race window and is intentionally not the default. Compilation
remains outside the publication lock, so shared HPC caches retain concurrent
builds.

Prepare deployable artifacts with:

```bash
symmetrix_prepare_jit_host_artifact \
    --model model.json --precision float32

symmetrix_prepare_jit_device_artifact \
    --model model.json --precision float32
```

Use `--host-target portable` only for an x86-64-v3 host artifact. Device
artifacts must be prepared for the exact architecture used by the installed
backend and deployment GPU.

## Source-Keyed Stage Preparation

This source-keyed stage preparation is a separate, explicit lifecycle from
the whole-model operator path. Runtime JIT is primary: for each evaluator or pair
instance, native code resolves the model's stage sources once (nine stages for
a two-interaction MH0 model, five for a single-interaction one, seventeen for
MH1), and each entry receives its own stage key.

The stage key is the SHA-256 of the semantic generated source: the exact source
bytes with exactly one delimited query-only metadata block removed. No bundle
key, request key, model-file hash, output path, or worker count participates. A
metadata-only difference never recompiles; changed semantic source produces a
different key.

Each stage is resolved independently and in this order: explicitly requested
source-retaining roots, installed source-free package roots, the user stage
cache, then compile-on-miss. Cold preparation compiles only missing stages;
warm reuse validates and loads existing entries. At most four workers compile
distinct missing stages concurrently by default, bounded by the missing-stage
count; `stage_jobs=1` compiles sequentially. Cache and package hits consume no
worker. Identical keys share one compile, each entry publishes atomically, and
a failed stage never publishes a staged-set success record.

Local cache entries retain generated source and recompute the stage key before
admission. Installed package entries contain only the artifact and a per-stage
manifest; the recorded source hash is trusted release provenance. Package roots
are read-only, and compilation writes only to the user cache; a cache root
equal to or inside a package root is refused before any probe or compiler.

Host stages are key-bearing on the effective host target. `automatic` tries
native then portable (x86-64-v3) candidates without a compiler probe; `native`
and `portable` each have exactly one candidate, and portable bytes are never
published under a native key. A package built for a declared tier must be
consumed with `SYMMETRIX_JIT_HOST_TARGET` set to the same tier. CUDA `sm_120`
is fixed and has no portability fallback.

The optional standalone prebuild runs only after a native build:

```bash
python tools/symmetrix_build.py stage-package \
    --model model.json --pipeline mh1 --target host \
    --output-root /path/to/stage-package --stage-jobs 4
```

It invokes the same native registry, resolver, source hashing, scheduler, and
loader as runtime. There is no CMake stage-prebuild target and no bundle
manifest or request-keyed transport in the supported runtime or standalone
path. The private Python request-keyed renderer is retained only for legacy
parity tests; public preparation refuses it and never uses it as a fallback.
LAMMPS staged execution supports MH0 and MH1 on host CPU and CUDA `sm_120`; HIP
builds and CUDA devices other than SM120 refuse an explicit staged request by
name with no fallback. A single-interaction MH0 model is admitted on the same
terms with an operator-only fragment: it has no R1 execution contract, so no
whole-model artifact exists to admit its graph, while its capacity direct plan
still executes the generated state-free M0/R0 operators. Its set is the five
stages `r0_forward`, `m0_forward`, `readout`, `m0_reverse`, `r0_reverse`; there
is no R1 or M1 interaction stage. Operator-only preparation is a host route.
That route is single-rank only and refuses a run on more than one rank at
`pair_coeff`, before any stage is compiled. Without `execution_stage_pipeline staged`, MH1 remains on the
whole-module plugin.

### Field-Coupled MH0 Composition

A two-interaction `MACEField` model admitted to the staged MH-0 route replaces
the field-free fused `C = P*U` H1 leg with three legs: the per-slab product
`S0 = M0*P_l`, the field composition `S1 = S0 + field`, and the per-slab
linear-up `S2 = S1*U_l`. The split is required because the readout input of a
field-coupled model is `P*M0 + field`, which no map on `M0` alone represents;
the staged route never forms the `U^-1` compensation that a fused basis would
need. Admission requires the two-interaction graph, the `pre_linear_up` H1
basis together with field coupling, and a graph-level `(3,)` electric field;
a per-node field is refused.

The three legs use four evaluation-scoped buffers, allocated only when the
model declares `has_field_coupling`:

| Buffer | Content |
|---|---|
| `foundation_pipeline_h1_pre_field` | `S0`, consumed by the field forward and reread by the field reverse |
| `foundation_pipeline_h1_pre_linear_up` | `S1`, whose slab 0 is the readout input |
| `foundation_pipeline_h1_pre_adj` | `S1_adj`, written by the linear-up reverse and the readout injection |
| `foundation_pipeline_h1_pre_product_adj` | `S0_adj`, written by the field reverse and consumed by the product reverse |

The field kernels forbid in-place operation, so the reverse legs keep distinct
receivers: the linear-up reverse produces `S1_adj` from the H1 adjoint, the
field reverse rereads `S0` and writes the fresh `S0_adj`, and the product
reverse consumes that receiver. The forward values therefore need no save
copy beyond the buffers themselves.

The readout stage reads packet field `m0`, so after the field leg and before
launch 4 the driver copies `S1` slab 0 — `nodes*channels` elements, contiguous
because slab 0 is stored first — into `m0` slab 0. The readout and the H1 to H2
skip then see the post-field, pre-linear-up scalar block; the remaining `m0`
shells are dead by then. On the reverse side, after the linear-up reverse, the
readout's scalar adjoint is added into `S1_adj` slab 0 and the packet
`m0_scalar_adj` field is zeroed in the same pass. Zeroing is mandatory:
`m0_reverse` consumes that packet field and would otherwise add the same
adjoint a second time.

All four buffers and both elementwise passes are gated on
`has_field_coupling`. A field-free model allocates none of them; its allocation
sequence, fused H1 leg, and launch order are unchanged. The field reverse also
accumulates the graph-level field adjoint, which the calculator reports as
polarization.

## Backend Invariants

Only one Kokkos backend may be initialized in a process. CUDA and HIP backends
are separate architecture-qualified packages because Kokkos and SpheriCart
device code is compiled ahead of time; runtime compilation cannot make an
extension portable to another GPU architecture.

OpenMP deployments must be checked in the actual Python and module environment
with `symmetrix doctor --json`. Strict qualification verifies the expected
OpenMP runtime, loaded runtime identity, worker participation, and admitted
host-worker BLAS policy. Static `ldd` output alone is not sufficient.

Qualified owner-local CBLAS calls are controlled centrally. Runtime-compatible
OpenMP OpenBLAS, sequential MKL, and compatible GNU-threaded MKL may be admitted;
pthread OpenBLAS is admitted only with one OpenMP worker. Intel-threaded MKL,
unidentified, runtime-incompatible, duplicate-runtime, and nested-enabled
configurations use Kokkos contractions instead, as does pthread OpenBLAS with
multiple OpenMP workers. See
{doc}`openmp_simd_coding_standard`.

## Prepared Graph Lifecycle

Prepared direct execution stores receiver-major schedules and reusable graph
state. With a positive neighbor skin, candidate edges are built at the model
cutoff plus the skin and reused until the Verlet displacement threshold is
crossed. Candidates outside the exact model cutoff contribute zero through the
compact radial boundary, keeping the prepared schedule stable.

The frontend submits that topology to the evaluator once per neighbor-cache
generation. Geometry-only steps update positions and reference geometry and
leave the prepared schedule untouched; an evaluator that drops its prepared
graph (generation zero, as happens on a schedule, species, or planner change)
is re-prepared on the next step.

Capacity allocation uses high-water marks. In-capacity graph updates reuse
storage; exceptional growth replaces it without exposing partially updated
state. Diagnostics distinguish active graph dimensions from planned allocation
capacities.

LAMMPS domain decomposition additionally communicates the boundary H1 state
and its adjoint for two-interaction models. The narrower MPI and transport
qualification boundary is maintained in {doc}`user/lammps` and the
`pair_symmetrix` source guide.

## Implementation Map

- Public selection and artifact orchestration:
  `symmetrix/source/symmetrix/calculator.py`
- Declared family registry, the shared compact mode vocabulary, and the
  per-family declarations beside each family's modules:
  `symmetrix/source/symmetrix/family_registry.py` with `mace_family.py`,
  `mace_nonlinear_family.py`, and `mace_polar_family.py`
- Neutral host neighbor-graph builder shared by both frontends:
  `symmetrix/source/symmetrix/neighbor_graph.py`
- Public, family-neutral mode parser: `libsymmetrix/source/execution_mode.hpp`
- Native execution planner: `libsymmetrix/source/execution_plan.hpp`
- MACE Kokkos lifecycle and execution:
  `libsymmetrix/source/mace_kokkos_factorized_lifecycle.cpp` and
  `libsymmetrix/source/mace_kokkos_factorized_execution.cpp`
- Host, CUDA, and HIP artifact loaders: `libsymmetrix/source/mace_jit_host_plugin.cpp`,
  `libsymmetrix/source/mace_jit_cuda_plugin.cpp`, and
  `libsymmetrix/source/mace_jit_hip_plugin.cpp`
- CUDA and HIP runtime compilers: `libsymmetrix/source/jit_nvrtc.cpp` and
  `libsymmetrix/source/jit_hiprtc.cpp`
- Generated MH-1 contracts and source:
  `symmetrix/source/symmetrix/mace_nonlinear_execution_contract.py` and
  `symmetrix/source/symmetrix/mace_nonlinear_jit_codegen.py`

The detailed native ownership map is maintained in
{doc}`mace_kokkos_source_layout`. Benchmark Markdown files are dated evidence,
not current API documentation.
