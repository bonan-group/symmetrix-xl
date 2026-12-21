# Native Architecture

Symmetrix-XL compiles a loaded model into an execution program and then binds
every operator node to a qualified implementation. Two layers are separate, and
both are family-neutral:

- **Model-architecture layer** (`libsymmetrix/source/family_interface.hpp`).
  A family compiles its model into a `Program`: a DAG of `OperatorNode`s carrying
  contract parameters plus `BufferContract`/`LayoutContract` data, with a
  `Program::fingerprint`, a `FamilyCapabilities` set, `ArtifactRequest`/
  `ArtifactReadiness`, and `FamilyDiagnostics`. The `FamilyEvaluator` concept and
  its `TieredFamilyEvaluator` refinement are the compile-time contract each
  retained evaluator asserts in its own translation unit.
- **Execution layer** (`libsymmetrix/source/implementation_registry.hpp`).
  Each family declares an `ImplementationRegistry` per backend, mapping an
  `OperatorKind` to tiered implementations — `reference` (T0), `portable` (T1),
  `frozen` (T2), and `generated` (T3). `plan_program()` binds the highest
  qualified tier per node; `family_backend_admits()` admits a host program only
  with portable coverage below the generated tier, while an accelerator backend
  may require a ready generated artifact and fails at graph preparation instead
  of degrading silently.

Execution uses two complementary native paths:

- **Whole-module `direct` (default)**: eligible radial and equivariant
  contractions are specialized for the model contract while graph shape and
  learned weights stay runtime values, and whole-plan candidates are
  family-declared data (`libsymmetrix/source/plan_candidate_space.hpp`).
  Standard MACE/MACEField (`MACEKokkos`) keeps its R0/R1/M0/M1 pipeline,
  `MACELESKokkos` derives from `MACEKokkos` with native reciprocal monopole
  LES, `MaceNonlinearKokkosT` runs MH-1 whole-module plugins, and
  `MacePolarKokkosT` shares `MaceBackboneKokkosT` with a family-owned
  whole-model electrostatic transaction.
- **Staged execution (`execution_pipeline="staged"`)**: per-stage rendered
  artifacts keyed by the semantic generated source — `FoundationPipelineCursor`
  for MH-0 `MACE`/`MACEField` (5 or 9 stages), foundation-in-evaluator for
  `MACELES`, and `Mh1PipelineCursorT` for `MACE_Nonlinear` and
  `MACE_Polar` (9, 17, or 25 stages depending on depth). Shared multi-structure batching (`batch.py`),
  native batched periodic MD (`simulation.{hpp,cpp}`), and native Kokkos
  staged E/F/S fine-tuning (`mace_kokkos_staged_training.cpp`, `training.py`)
  layer on top of these evaluators.

`mace-torch` is the reference implementation and comparison path.

| Family | Native evaluator | Whole-module route | Staged route |
|---|---|---|---|
| `MACE` / `MACEField` | `MACEKokkos<Precision>` | Monolith + R1/M0/M1/R0 plugins | `FoundationPipelineCursor` (5 or 9 stages) |
| `MACELES` (MH-0 family) | `MACELESKokkos<Precision> : MACEKokkos` | Monolith + native LES | MH-0 foundation bundle in evaluator + native LES |
| `MACE_Nonlinear` (MH-1) | `MaceNonlinearKokkosT<Precision>` | Whole-module MH-1 plugin + M0/M1 | `Mh1PipelineCursorT` (9, 17, or 25 stages on the native walk) |
| `MACE_Polar` | `MacePolarKokkosT<Precision>` | Shared backbone + native polar chain | Mounted MH-1 bundle (9, 17, or 25 stages) + native polar chain |

Families plug in through their own modules: a Python declaration in a
`*_family.py` module beside their frontend, plus the family's native evaluator,
contract, code generator, and artifact adapters. No shared scientific kernel
carries a family token.

- Execution planning, tier binding, and the plan report:
  {doc}`execution_planner`
- Execution model, public spellings, artifacts, and backend invariants:
  {doc}`/streamed_edge_execution`
- Native source ownership map: {doc}`/mace_kokkos_source_layout`
- Landing a new family: {doc}`adding_a_family`

## Additive correction architecture

Dispersion is an additive pipeline beside model execution, not a model family
or an operator tier. Immutable `D2Correction`, `D3Correction`, and
`FourierD3Correction` configurations select concrete native runtimes
(`d2_kokkos*`, `d3_kokkos*`, `fourier_d3_*`). Each runtime declares a
`GraphRequirement` (pair cutoff, optional coordination cutoff, skin, and
topology kind; the pair cutoff is absent for a `global` interaction such as
`FourierD3Correction`, which declares only its short coordination graph), owns
its graph cache, computes only requested ASE quantities, and returns values to
the family-neutral `CorrectionPipeline`. The pipeline validates shapes and
finiteness and composes energy/free energy, per-atom energies, forces, and
stress without knowing dispersion internals.

The topology requirements of existing and prospective methods are materially
different:

| Method | Status | Required runtime state |
|---|---|---|
| DFT-D2 (`D2Correction`) | Implemented | pair graph |
| Two-body DFT-D3 (`D3Correction`) | Implemented | pair graph plus coordination-number node state |
| Reciprocal FourierD3 (`FourierD3Correction`) | Implemented | fully periodic global reciprocal mesh (KokkosFFT: FFTW / cuFFT / hipFFT) plus short coordination graph |
| D3 ATM | Unsupported | triplet topology |
| DFT-D4 | Unsupported | charge solver plus pair/triplet topology |
| MBD | Unsupported | global coupled-dipole linear algebra |

Adding another correction configuration requires a runtime factory and an
honest `GraphRequirement`; it does not require a branch in
`CorrectionPipeline`. Pair, triplet, and global implementations should remain
concrete native evaluators so device kernels do not use C++ virtual dispatch.
D3 ATM, D4, and MBD are currently unsupported rather than approximated through
the pair-only evaluator.

D2 and D3 use correction-owned, grow-only Kokkos graph storage and the neutral
neighbor reuse policy shared with model graphs. Keeping ownership separate is
load-bearing: the dispersion cutoff can be much longer than the model cutoff,
and D3 coordination state has a distinct membership cutoff. Fully periodic,
nonsingular cells can build the correction graph in Kokkos memory; partial or
nonperiodic ASE cells use the neutral host builder and upload topology. Runtime
failure on the selected device is not a host fallback.

```{toctree}
:hidden:

/mace_kokkos_source_layout
```
