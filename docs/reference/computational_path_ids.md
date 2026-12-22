# Computational path IDs

_Stable identifiers for ASE, native, CUDA-graph, and LAMMPS performance comparisons._

## Scope and naming

These IDs cover standard MACE (MH0) and nonlinear/foundation MH1 execution. Polar,
NequIP, MACELES field/LES corrections, and D3 corrections are separate paths and
MUST NOT be folded into these identifiers.

A complete benchmark label appends one backend and one timing boundary:

```text
<path-id>-<backend> / <timing-id>
X0-Staged-SM120 / T-NativeCompute
```

Backends include `Host`, `SM120`, `SM80`, `GFX1151`, and other exact
`SM<cc>` / `GFX<arch>` device targets. Do not compare rates when the family,
model, structure, precision, properties, execution plan, backend, or timing
boundary differs.

## Upstream Symmetrix v0.3.0

`U` denotes the upstream reference implementation. `U0` is standard MACE/MH0;
`U1` is nonlinear MACE/MH1.

| ID | Interface and model input | Computational path | Backend |
|---|---|---|---|
| `U0-Generic` | `symmetrix.Symmetrix`, standard extracted JSON | Generic MACE evaluator without `MACEFoundation` specialization | Host or CUDA Kokkos |
| `U1-Generic` | `symmetrix.Symmetrix`, format-3 JSON from `extract_mace_nonlinear.py` | Generic nonlinear MACE evaluator without `MACEFoundation` specialization | Host or CUDA Kokkos |
| `U0-Eager` | `symmetrix.experimental.MACEFoundation`, standard extracted JSON | Historical driver label for complete native foundation `compute`; the extension may still select internal graph replay automatically | Host or CUDA |
| `U0-Graph` | Same native entry with explicit `cuda_graph=True` where exposed | Complete native foundation `compute`; explicitly requested captured CUDA-graph replay | CUDA |
| `U1-Eager` | `symmetrix.experimental.MACEFoundation`, format-3 nonlinear JSON | Historical driver label for native nonlinear foundation `compute`, including ordered pairs, separate node channels, H1, and residual/gated second interaction; automatic graph selection remains possible | Host or CUDA |
| `U1-Graph` | Same native entry with explicit `cuda_graph=True` where exposed | Nonlinear foundation `compute` through explicitly requested captured CUDA-graph replay | CUDA |

Aliases used in earlier notes: `U-Eager` means `U0-Eager`; `U-Graph` means
`U0-Graph`. `U-Host` is not a sufficient identifier; use the full family and
execution ID. The `Eager` label is not launch-path evidence: Nsight Systems on
fresh upstream extension `f0490301` showed internal CUDA-graph replay for the
`U0-Eager` record. Every comparison MUST record graph mode or the observed
launch mechanism rather than infer it from the historical ID.

Upstream source evidence: `symmetrix/experimental.py`,
`cpp/mace_foundation/{cpu.cpp,cuda.cu}`, and
`libsymmetrix/source/mace_foundation.hpp`. The nonlinear extractor is
`symmetrix/extract_mace_nonlinear.py`.

## Current `symmetrix-xl` ASE paths

`X` denotes the current Python/ASE frontend. No ID on this page implies LAMMPS.

| ID | Public request | Computational path | Artifacts |
|---|---|---|---|
| `X0-Direct` | MH0 `execution_pipeline="whole-module"` (default), `streamed_edges="direct"` | Native monolith/direct R1 with native M0/R0/readout | Generated R1 plus admitted M0/R0 modules |
| `X0-Staged` | MH0 `execution_pipeline="staged"` | Nine ordered stages for two-layer models (or five stages for admitted single-layer models): untiled `foundation-pipeline-v2-active-csr`, row-tiled `foundation-pipeline-v3-tiled`, or spatial-tile streaming `foundation-pipeline-v4-tiled` via `execution_staged={"tile_mode": "tile-v4"}` | Nine (or five) independently keyed host plugins or device binaries |
| `X1-Whole` | MH1 `execution_pipeline="whole-module"` (default), `streamed_edges="direct"` | Generated whole-module nonlinear program | One whole-module host plugin or device binary |
| `X1-Staged` | MH1 `execution_pipeline="staged"` | Seventeen-stage native nonlinear pipeline (untiled, node-grid `tile_mode="tiled"`, or spatial-tile streaming `mh1-pipeline-v4-tiled` via `execution_staged={"tile_mode": "tile-v4"}`) | Seventeen independently keyed host plugins or device binaries |

Spatial-tile streaming (`tile-v4`: `foundation-pipeline-v4-tiled`,
`mh1-pipeline-v4-tiled`, and for `MACE_Polar` `polar-pipeline-v4-tiled`) adapts
the Morton-ordered $T$-shell halo tiling and barrier-partitioned
rematerialization strategy of ERStream — Xiaoyun Yu, Yicheng Chen, and Peichen
Zhong, *"Scaling charge-aware machine learning molecular dynamics through
memory-bounded GPU streaming"*, arXiv:2611.37665 — onto Symmetrix-XL's native
Kokkos staged execution engine. Always record the active `tile_mode` and
`tile_atoms` alongside the path ID when comparing tiled and untiled records.

Earlier aliases `X-Direct` and `X-Staged` mean their `X0-*` counterparts.
`direct` alone does not mean staged: `X0-Direct` and `X1-Whole` are the
retained defaults. The removed `X-Reference` and `X0-Reference`/`X1-Reference`
paths are not execution routes; use `mace-torch` for the reference
implementation.

## Current LAMMPS paths

`L` denotes `pair_symmetrix`. These paths share native kernels and artifacts with
the ASE paths but have a different caller and timing boundary.

| ID | Pair-style request | Computational path | Default |
|---|---|---|---|
| `L0-Whole` | MH0 without `execution_stage_pipeline staged` | Native monolith/direct R1 corresponding to `X0-Direct` | Yes |
| `L0-Staged` | MH0 `execution_stage_pipeline staged` | Nine-stage (two-layer) or five-stage (single-layer) foundation pipeline corresponding to `X0-Staged` | No |
| `L1-Whole` | MH1 without `execution_stage_pipeline staged` (or `execution_stage_pipeline staged mh1_walk whole-module`) | Whole-module nonlinear program corresponding to `X1-Whole` | Yes |
| `L1-Staged` | MH1 `execution_stage_pipeline staged` with native walk (`mh1_walk auto\|native`) | Seventeen-stage pipeline corresponding to `X1-Staged` | No |

Earlier aliases `L-Whole` and `L-Staged` mean `L0-Whole` and `L0-Staged`.
`mh1_walk` is rejected unless `execution_stage_pipeline staged` is present.
Explicit staged requests never fall back silently to whole-module execution.

## Timing boundaries

| ID | Included interval | Exclusions that must be verified |
|---|---|---|
| `T-NativeCompute` | Native `MACEFoundation.compute` or the matching current native staged compute call, with the documented synchronization and result retrieval | Model loading, artifact preparation, and one-time graph capture unless explicitly being measured |
| `T-NativeResult` | Prepared current ASE graph through native-result return | Preparation, compilation, and neighbor-list construction |
| `T-PairCritical` | LAMMPS `Pair` time per atom per measured step | Setup, compilation, and neighbor-list rebuilds; report `Comm` separately |
| `T-ColdPrepare` | Cold model resolution and artifact compilation | Steady-state evaluation |
| `T-WarmPrepare` | Warm model resolution and cache loading | Steady-state evaluation |

Eager and graph results are separate paths even when both use
`T-NativeCompute`. Do not substitute `T-PairCritical` for `T-NativeCompute` in a
kernel regression gate.

## Valid comparisons

| Comparison | Interpretation |
|---|---|
| `X0-Staged-SM120 / T-NativeCompute` ↔ `U0-Eager-SM120 / T-NativeCompute` | Current staged MH0 versus upstream eager MH0 |
| `X0-Staged-SM120 / T-NativeCompute` ↔ `U0-Graph-SM120 / T-NativeCompute` | Current staged MH0 versus upstream graph MH0; label graph capture policy |
| `X1-Staged-SM120 / T-NativeCompute` ↔ `U1-Eager` or `U1-Graph` | Current staged MH1 versus the corresponding upstream nonlinear path |
| `X0-Staged-Host` ↔ `X0-Direct-Host` at the same timing ID | Host staged-owner overhead; not an upstream GPU comparison |
| `L0-Staged` ↔ `L0-Whole` at `T-PairCritical` | LAMMPS route overhead; not an ASE/native-compute comparison |
| Any current path ↔ its same-ID post-migration revision | Migration regression, provided all workload and identity fields match |

A performance record MUST prove the selected owner with loaded artifact IDs and
launch counters. Zero stage launches or a false
`evaluator.direct_foundation_pipeline_requested` property invalidates an
`X0-Staged` record, regardless of its filename.
