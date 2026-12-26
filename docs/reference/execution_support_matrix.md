# Execution Support Matrix

This matrix describes the public execution algorithms. Internal kernels,
storage policies, and historical selector names are not separate public modes.
The request, capability, preparation, stage-record, LAMMPS staged, and removed
interface tables are generated from the declared family registry and selection
policy, so a family or policy pipeline that gains a mode, a capability, or an
artifact recipe cannot leave them behind; the surrounding prose states the
boundaries the tables cannot.

## Execution capabilities

<!-- BEGIN GENERATED EXECUTION SUPPORT MATRIX -->
Generated from the declared family registry and selection policy by
`tools/generate_execution_support_matrix.py`; regenerate it instead of
editing this block.

## Public execution requests

| Family | Public request | Accepted spellings | Model boundary | Declared evaluator spaces | Shipped Kokkos backends | Runtime artifact | LAMMPS |
|---|---|---|---|---|---|---|---|
| `MACE_Nonlinear` (mace-nonlinear) | `direct` | `direct` (public), `auto` (primary), `direct_streamed` (alias), `factorized` (alias) | `model_type` `MACE_Nonlinear` | Kokkos (float32, float64) | Serial, OpenMP, CUDA, HIP | The generated MH-1 node program; a host or device plugin artifact is required | Compatible MH-1 models use one rank with `no_domain_decomposition` or `mpi_message_passing` with ghost exchange. See the staged LAMMPS table for backend coverage. |
| `MACE` (MH-0 compact model) | `direct` | `direct` (public), `auto` (primary), `direct_streamed` (alias), `factorized` (alias) | `model_type` `MACE`/`MACELES`/`MACEField` | Kokkos (float32, float64; `model_type` `MACE`/`MACEField`); Kokkos (float32, float64; `model_type` `MACELES`) | Serial, OpenMP, CUDA, HIP | Two-interaction MACE, MACEField, and MACELES require an R1 artifact; MACELES evaluates its LES term in the direct routing. MACELES does not support fixed-workspace plans; single-layer standard MACE runs without R1 specialization, but capacity may specialize M0/R0 | Standard MACE and MACEField; the R1 artifact is required for two-interaction models, but not for single-layer models. MACELES is not supported in LAMMPS |
| `MACE_Polar` (polar-mace) | `direct` | `direct` (public), `auto` (primary), `direct_streamed` (alias), `factorized` (alias) | `model_type` `MACE_Polar` | Kokkos (float32, float64) | Serial, OpenMP, CUDA, HIP | None; the whole-model direct route needs no generated artifact, while the long-range polar program remains native | `symmetrix/mace/polar/kk` (FP64) and `symmetrix/mace/polar/float32/kk` (FP32) default to the artifact-free portable `pair_spline_v1` backbone with one MPI rank owning the complete system. MPI domain decomposition requires `mpi_message_passing` and explicit PME. S/M/L admit explicit `execution_stage_pipeline staged` opt-in mounting the MH-1 backbone stage set. Fully periodic PME accepts `polar_pme_mesh` and `polar_pme_order` with an enabled FFT provider |

## Declared evaluator capabilities

| Family | Capability | Declared status | Scope | Limits |
|---|---|---|---|---|
| `MACE_Nonlinear` (mace-nonlinear) | `target` | build-dependent | the default execution space | host, CUDA, or HIP |
| `MACE_Nonlinear` (mace-nonlinear) | `precision` | qualified | float32 and float64 | none |
| `MACE_Nonlinear` (mace-nonlinear) | `reference` | qualified | host-build prepared execution | mace-torch remains the reference implementation |
| `MACE_Nonlinear` (mace-nonlinear) | `portable` | qualified | the prepared Kokkos path without an artifact | no artifact required |
| `MACE_Nonlinear` (mace-nonlinear) | `generated` | qualified | the generated node program | a prepared artifact is required |
| `MACE_Nonlinear` (mace-nonlinear) | `stress` | qualified | the prepared-path stress reduction | none |
| `MACE_Nonlinear` (mace-nonlinear) | `field` | qualified | a model property | present only when the model couples a field |
| `MACE_Nonlinear` (mace-nonlinear) | `parameter_gradients` | unsupported | - | not implemented for this family |
| `MACE_Nonlinear` (mace-nonlinear) | `host_artifact` | qualified | every build | none |
| `MACE_Nonlinear` (mace-nonlinear) | `device_artifact` | build-dependent | device execution spaces | an accelerator-capable build is required: CUDA, or HIP on a gfx target where the family route is qualified. HIP `gfx1151` qualifies staged FP32 and FP64 energy, forces and stress with unfactored R0 and R1 forward and reverse. HIP refuses factored R0 by name because its forward kernel assumes a 32-lane `__syncwarp` barrier. Other HIP architectures remain unqualified |
| `MACE` (MH-0 compact model) | `target` | build-dependent | the default execution space | host, CUDA, or HIP |
| `MACE` (MH-0 compact model) | `precision` | qualified | float32 and float64 | none |
| `MACE` (MH-0 compact model) | `reference` | qualified | host-build prepared execution | mace-torch remains the reference implementation |
| `MACE` (MH-0 compact model) | `portable` | qualified | the prepared Kokkos path without an artifact | no artifact required |
| `MACE` (MH-0 compact model) | `generated` | qualified | the JIT/RTC artifact or a frozen built-in module | a prepared artifact is required |
| `MACE` (MH-0 compact model) | `stress` | qualified | the prepared-path stress reduction | none |
| `MACE` (MH-0 compact model) | `field` | qualified | MACEField models | ordinary MACE declares no field coupling |
| `MACE` (MH-0 compact model) | `parameter_gradients` | qualified | the prepared factorized path and the staged foundation walk | the staged route serves the thirteen groups H0_weights, A0_weights.l*, A1_weights.l*, compact_radial.R0.weights.* and compact_radial.R1.weights.* (the R1 and A1 groups only when the model has an R1) and refuses the compact density families compact_radial.A0.weights.* and compact_radial.A1.weights.* by name — the staged replay does not chain the density networks, and whole-module computes them from the density adjoints; a name the model does not carry is refused by name there |
| `MACE` (MH-0 compact model) | `host_artifact` | qualified | every build | none |
| `MACE` (MH-0 compact model) | `device_artifact` | build-dependent | device execution spaces | an accelerator-capable build is required: CUDA, or HIP with the qualified gfx1151 target; other HIP architectures remain unqualified |
| `MACE_Polar` (polar-mace) | `target` | build-dependent | the default execution space | CPU and CUDA are runtime-qualified; HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified |
| `MACE_Polar` (polar-mace) | `precision` | qualified | float32 and float64 | none |
| `MACE_Polar` (polar-mace) | `reference` | qualified | the artifact-free portable MH-1 backbone and native polar program | CPU and CUDA runtime-qualified; HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified |
| `MACE_Polar` (polar-mace) | `portable` | qualified | the layer-local MH-1 fast path and the long-range kind group's portable nodes | independent per-layer UVU widths; supported keep-last layouts only |
| `MACE_Polar` (polar-mace) | `generated` | qualified | the generated MH-1 backbone subprogram with retained outputs and external product seeds | a prepared artifact and a recognized keep-last schedule are required; CPU and CUDA are runtime-qualified, while HIP gfx1151 is runtime-qualified from source builds only; other HIP architectures remain unqualified |
| `MACE_Polar` (polar-mace) | `stress` | qualified | released M FP32/FP64 EFS: exact-zero isolated stress and composed periodic stress | CPU and CUDA sm120; HIP gfx1151 source-build/runtime evidence covers Polar S/M/L FP32/FP64 direct molecule, slab, and bulk energy/forces/stress; this HIP qualification excludes wheels, other HIP architectures, distributed execution and PME. Distributed Polar LAMMPS requires explicit PME on OpenMP or CUDA with an FFT provider |
| `MACE_Polar` (polar-mace) | `field` | qualified | a program property | declared when the model's compiled program carries the external-field projection node |
| `MACE_Polar` (polar-mace) | `parameter_gradients` | unsupported | - | not implemented for this family |
| `MACE_Polar` (polar-mace) | `host_artifact` | qualified | every build | none |
| `MACE_Polar` (polar-mace) | `device_artifact` | build-dependent | device execution spaces | an accelerator-capable build is required: CUDA or HIP; HIP gfx1151 is runtime-qualified from source builds only, and other HIP architectures remain unqualified |

## Multi-structure batch evaluation

`Symmetrix.evaluate_batch(structures, properties=("energy", "forces"))` and `JoinedBatchEvaluator(calculator, *, native_atoms=None, neighbor_cache_size=64)` evaluate a sequence of `ase.Atoms` as one joined, disconnected neighbor graph and return one `dict` per input structure, index-aligned with the input sequence -- that is the ordering guarantee. Each dict carries `energy` (the FP64 sum of that structure's node energies), `free_energy` (the same float), `energies` (per-atom, shape `(n,)`), and `forces` (shape `(n, 3)`); `stress` (ASE Voigt 6) is present only when `"stress"` is requested. Unrequested keys are absent. The whole-module direct route serves `MACE` (MH-0), `MACE_Nonlinear` (MH-1), `MACEField`, `MACELES`, and `MACE_Polar`. Staged execution uses the MH-0 foundation cursor (`foundation-cursor` for `MACE` and `MACEField`), the in-evaluator MH-0 bundle (`foundation-in-evaluator` for `MACELES`), or the MH-1 bundle (`mh1-bundle` for `MACE_Nonlinear` and `MACE_Polar`). `MACEField` batches share the calculator's electric field and publish `node_energy` plus per-structure `polarization` when requested; `MACELES` publishes `les_energy`, `mace_les_energy`, and `latent_charges` with per-segment monopole evaluation; `MACE_Polar` shares one joined backbone pass across structures while allowing per-structure `total_charge`, `total_spin`, `fermi_level`, and `electric_field` and publishing `dipole` when requested. Admission requires the evaluator's batch surfaces and the requested precision on the selected target. There is no backend fallback.

Staged MH-1 requires an untiled native walk (`execution_staged={"pipeline_walk": "native"}`) and host-built neighbor lists (`SYMMETRIX_NEIGHBOR_BACKEND=automatic` or `host`). One retained cursor evaluates the joined graph in `float32` or `float64` where admitted. Each structure keeps its own periodic images, cell and stress normalization.

Two-layer standard `MACE` also supports alchemical batches on both routes with one selected prediction head. `ElementMixture` resolves the reference element independently in each structure. `AlchemicalConfig` shares site indices across equal-size structures. The joined graph retains zero-weight copies across updates and reduces energies and forces to physical atoms.

| Family | Dtypes | Qualified backend | Joined-versus-single parity (host) |
|---|---|---|---|
| `MACE` (MH-0) | `float32`, `float64` | host CPU/OpenMP, CUDA `sm_120`, HIP `gfx1151` | whole-module `dE 4.3e-07 eV`, `dF 8.7e-13 eV/A`, `dS 1.1e-14` (float32), `dF 3.6e-15 eV/A` (float64); staged bit-exact energy, `dF 7.9e-18 eV/A`, `dS 2.2e-19` (float32), `dF 2.6e-26 eV/A` (float64) |
| `MACE_Nonlinear` (MH-1) | `float32`, `float64` | host CPU/OpenMP, CUDA `sm_120` | whole-module bit-exact energy and forces, `dS 1.4e-20` (float32); `dF 1.4e-17 eV/A`, `dS 5.1e-20` (float64). Staged batch tests compare energy, per-atom energies, forces and stress with absolute tolerances of `1e-5` (float32) and `1e-12` (float64) |
| `MACEField` | `float32`, `float64` (whole-module); `float32` (staged) | host CPU/OpenMP, CUDA `sm_120` | whole-module `dE 6.6e-09 eV`, `dF 2.2e-16 eV/A`, `dS 1.7e-18`, `dP 8.6e-21` (float32), bit-exact energy, `dF 2.2e-16 eV/A`, `dP 2.8e-28` (float64); staged `dE 1.1e-16 eV`, bit-exact per-atom energies, `dF 2.2e-16 eV/A`, `dP 4.3e-21` (float32) |
| `MACELES` | `float32`, `float64` (whole-module); `float32` (staged) | host CPU/OpenMP, CUDA `sm_120` | whole-module `dE 6.5e-07 eV`, `dF 1.4e-14 eV/A`, `dq 5.4e-20` (float32), `dE 3.6e-15 eV`, `dF 5.9e-14 eV/A`, `dq 1.6e-19` (float64); staged `dE 4.4e-07 eV`, `dF 4.8e-07 eV/A`, `dS 5.7e-10`, `dE_les 2.1e-22`, `dq 2.0e-20` (float32) |
| `MACE_Polar` | `float32`, `float64` | host CPU/OpenMP, CUDA `sm_120` | joined backbone + per-segment polar delta chain: `dE 9.7e-07 eV`, `dF 2.3e-06 eV/A`, `dS 4.2e-09`, `dmu 1.9e-06` (float32); `dE 9.1e-13 eV`, `dF 4.4e-15 eV/A`, `dS 4.3e-18`, `dmu 2.2e-16` (float64) |

Refused by name, each a `ValueError` naming the limit and the remedy: an inactive MH-1 bundle, a staged MH-1 Python reference walk or an explicit `SYMMETRIX_NEIGHBOR_BACKEND=kokkos` request on staged MH-1; an unmatched staged mechanism; an execution mode that is not a prepared direct mode; mixed prediction heads or unequal site counts with indexed alchemical groups; second-order field responses (`polarizability`, `becs`) or family-mismatched properties (`polarization`, `dipole`, `latent_charges`); `MACE_Polar` evaluators without configured polar deltas or empty structures; mixed-axis PBC on `MACELES`; a selected fixed-workspace tiled plan (`use_tiled_execution=True`); a missing evaluator batch surface (the message names the missing surface); a non-polar structure carrying `atoms.info` keys `total_charge`, `total_spin`, or `electric_field`; stress requested while a structure has no three-dimensional cell; an atomic number the model does not support; a non-invertible cell on the plain whole-module arm or a periodic zero lattice vector on the staged or alchemical arm; and the joined segment-group branch not being taken (a defensive refusal rather than a silent fallback).

An empty sequence returns `[]`; fewer than two structures in the joined set refuses by name (the joined path requires at least two segments). Head selection is load-time, so a batch cannot mix heads. Caller `Atoms` are never mutated and never retain batch state. `JoinedBatchEvaluator` keeps one neighbor cache per trajectory (a `Source` token in `Atoms.info["atombatch_source"]`) and the joined graph across calls, so a molecular-dynamics loop pays for neighbor lists and the joined schedule once per topology change; `native_atoms` optionally routes structures at or above that atom count through the calculator's own single-structure path. The atombatch 0.1.x compatibility surface is unchanged.

## Preparation routes

| Route | Policy pipeline | Public entry point | Preparation lifecycle | Compilation and workers | Writes |
|---|---|---|---|---|---|
| Runtime JIT (primary) | `bundle` | `Symmetrix(..., execution_pipeline='staged')`, `prepare_model(..., stages=True)`, and the MH1 `resolve_mh1_stage_set_bundle` flow | Cold preparation renders the model's stage sources once, probes each stage key independently, and compiles only the missing stages. Warm preparation reuses validated entries; no stage is reparsed or rerendered per lookup arm. | At most four workers compile distinct missing stages concurrently by default. A positive override bounds the pool, and `stage_jobs=1` compiles sequentially. Cache and package hits do not consume a worker; worker count is scheduling policy and never enters identity. | Compilation publishes only to the user stage cache; installed package roots are read-only. |
| Standalone native prebuild | `bundle` | `python tools/symmetrix_build.py stage-package --model ... --pipeline mh0|mh1 --target host|sm_120|gfx<arch> --output-root ...`, which runs the native `symmetrix-stage-bundle-prepare` executable | Runs only after a native build produced the prepare executable and invokes the same native registry, resolver, source hashing, scheduler, and loader as runtime. Identical stage keys hit existing artifacts and compile nothing. It has no configure-time or build-time dependency. | The same four-worker default and explicit `--stage-jobs` override as runtime preparation. | Writes hash-addressed per-stage entries under `--output-root`; `--wheel/--output-wheel` injects a validated source-free root into a new wheel and never edits a wheel in place. |
| Whole-module plugin (retained default) | `whole-module` | Default `direct` execution for `MACE_Nonlinear`; no stage set is loaded. | Loads one whole-module host or device plugin. The staged and whole-module owners never fall back to each other. | The whole-module plugin uses its own JIT path; the stage scheduler is not used. | User cache only. |
| Direct R1 whole-module (retained default) | `whole-module` | Default `direct` execution for `MACE`/`MACEField`. | Resolves the matching R1 specialization. Admitted single-layer models use prepared M0/R0 execution without an R1 stage. | Generated-operator resolution, not the per-stage scheduler. | User cache only. |

## Stage identity and package/cache behavior

| Record | Contents | Admission |
|---|---|---|
| Stage key | SHA-256 of the semantic generated source: the exact source bytes with exactly one delimited query-only metadata block removed. | Recomputed from stored source on every user-cache hit. No bundle key, request key, model-file key, or path participates; a metadata-only difference never recompiles. |
| User cache entry | Generated source, compiled artifact, and a per-stage manifest. | Re-hashes the stored source, checks the stage-key directory name, artifact size, and SHA-256, then admits the entry. |
| Installed package entry | Installed package entries contain only the artifact and its per-stage manifest; there is no generated-source payload. | Admitted from the hash-addressed location, manifest, artifact digest and size, and generic module structure. The recorded source hash is trusted release provenance and cannot be recomputed locally. |
| Write boundary | Installed package roots are read-only and are never a write target. | Compilation writes only to the user stage cache. A cache root equal to or inside a package root is refused before any probe or compiler runs. |

## Explicit staged preparation

`prepare_model(..., stages=True)` and the calculator's explicit stage request select a named bundle recipe, never a cell's execution profile or a registry default. A backend without an admitting cell refuses the request by name; there is no host, whole-module, or other-device fallback. The staged MACELES and MACEField contracts are FP32-only: an FP64 request refuses before any compile, on every backend. The standard MACE contract serves FP64 on the host and CUDA `sm_120` targets as an availability route (staged matches whole-module MACEKokkos<double> within rtol 1e-9 / atol 1e-10 on the default shape and the default-profile width grid; no performance claim), and an FP64 request on the HIP device targets refuses by name.
For `MACE_Nonlinear`, `use_tiled_execution=True` under staged direct capacity execution selects the native MH1 cursor's node tiles on host and CUDA `sm_120` in FP32 and FP64. Use `execution_staged={"tile_rows": 128}` to pin the grid or leave the row count at zero for automatic selection. `Pipeline(..., use_tiled_execution=True)` selects the same MH1 mode. The tile estimate covers both layers' tile buffers. Full-graph state and lazy host mirrors are accounted separately. The Python reference walk refuses the flag. Staged Polar S, M and L can tile the native node programs with legacy layer zero. The graph, retained features and long-range workspace remain global. The third layer retains a full-graph product adjoint.
`Symmetrix(..., execution_pipeline='staged', use_tiled_execution=True)` (with `streamed_edges='direct'` and `execution_profile='capacity'`, the option's own requirements) is the explicit request for the staged tiled plan `foundation-pipeline-v3-tiled` (the `_debug_execution_plan` spelling of that id translates to it): the route runs the staged walk tile by tile at the workspace receiver limit on host and device backends, for one- and two-layer field-free standard MACE (including hidden L_max=0, and two-layer standard MACE with `alchemical=` in FP32 and FP64 on host and CUDA `sm_120`) with `full-retention-v1`, and the plan's report carries its workspace estimate beside the accounted peak in exact bytes: both count the tile's row slabs (`workspace_nodes`, the tile's row count) and the largest tile's compact active stream (`workspace_edges`, including per-tile alchemical `edge_weights` when active), plus the graph-sized terms -- the receiver offsets, the per-species neighbour offsets and active counts, the four density rows (dots and inverses), the row/node maps, graph-sized alchemical `node_weights` when active, and, for two layers, the whole-graph `h1` and `h1_adj` plus the skip-seed carry (one graph-sized scalar row per node: pass B's readout writes each tile's `m0_scalar_adj` rows, pass C's `m0_reverse` reads them back). A two-layer walk makes three passes over the tiles (ZBL and the first layer's forward; the second layer's forward and reverse over the whole-graph `h1`/`h1_adj`; the first layer's reverse from the complete `h1_adj` after recomputing the tile's own first-layer primals and restoring its skip seed), with two named execution-space fences between the passes (`Dual-layer tiled walk H1 boundary`, `Dual-layer tiled walk H1 adjoint boundary`) and a once-only `h1_adj` zero, and its counters are `stage_launch_count == 12*tiles` and `launch_count == 20*tiles + 1`. The tile size is the evaluator's `single_layer_workspace_receiver_limit`; no public calculator parameter sets it, and the walk refuses a tile size that differs from it. Refused by name: field coupling, MACELES, single-layer alchemical, execution parameter gradients, a bound execution observer, adjoint reuse, `execution_staged={"deterministic": True}`, and a three-interaction model (by the model-level interaction count). The allocated bytes exceed `logical_workspace_bytes` by 32 B per candidate edge (the cursor's geometry staging: on the untiled staged route 125,152 against 124,960 at the three-node water fixture). No session exercises the deterministic kernels under a tile window (the windowed folds accumulate through atomics), and the calculator refuses the combination by name: the ordered folds composed with the tiled walk (the design's D6) are not delivered. An automatic capacity request never selects a tiled plan. Qualified on CUDA `sm_120`: the single-layer tiled walk matches the untiled staged route at receiver limits 2, 4, and 8, and the estimate and the accounted peak are the native accounting (sums of allocated extents, computed outside the walk), not an allocation measurement, agreeing in exact bytes at every swept limit. The two-layer arm is qualified on the same device by `test_foundation_pipeline_cuda.py` at receiver limits 2, 4 and 8: inside the cell's `rtol 2e-4` and `atol 5e-4`, the six-row dimer's energy difference is 0.000e+00, forces agree to 1.1e-08 of 10.47 eV/A (1e-9 relative), and the compared stress is the ZBL-dominated one (6.6e-03), the learned stress (8.8e-12 without ZBL) sitting below the device's float32 cancellation floor for this model family (1.6e-12 without defect); the real-scale stress agreement is the README-case acceptance (largest difference 1.4e-08 of 0.33 at nine tile limits on `cuda13-sm120`).
Under `execution_pipeline='staged'`, `execution_staged={"tile_mode": "tile-v4"}` (optionally with `tile_atoms` or `memory_budget_bytes`) selects memory-bounded spatial-tile streaming (`foundation-pipeline-v4-tiled` for 1L/2L `MACE`, 2L `MACEField` with in-tile response differences, 2L alchemical `MACE`/`MACEField` with lazy per-tile virtual expansion, and 2L `MACELES`, `mh1-pipeline-v4-tiled` for `MACE_Nonlinear`, and `polar-pipeline-v4-tiled` for `MACE_Polar` S/M/L). `tile-v4` adapts the Morton-ordered T-shell halo tiling and barrier-partitioned rematerialization strategy of ERStream (Xiaoyun Yu, Yicheng Chen, and Peichen Zhong, *"Scaling charge-aware machine learning molecular dynamics through memory-bounded GPU streaming"*, arXiv:2611.37665) onto Symmetrix-XL's native Kokkos staged execution engine so heavy neural activations remain O(B) independent of atom count N.

| Model type | Stage recipe | Host CPU | CUDA `sm_120` | HIP | Other CUDA architectures | Contract notes |
|---|---|---|---|---|---|---|
| `MACE` | `mh0-foundation-bundle` | supported | supported | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | Retained default is the generated R1 direct route; `stages=True` is explicit opt-in; shapes derive from the model (channels 32..256 in steps of 32, edge l_max 0..3, hidden L_max 0..2, with scalar edges requiring scalar hidden features). HIP `gfx1151` FP32 coverage includes OFF23-small (C96, L_max=0) and OFF23-medium (C128, L_max=1). First-interaction residuals use the split `pre_linear_up` basis for two interactions and a fused addition for one interaction. Residual models require an untiled walk. The qualified width grid is R0 hidden 32, 64, 128, or 256 by readout hidden 8, 16, 32, 64, or 128 on host and CUDA `sm_120`; other admitted widths up to 256 are a feasibility bound, not a qualification claim. FP64 (`dtype='float64'`) is served on the host and CUDA `sm_120` targets as an availability route — staged matches whole-module `MACEKokkos<double>` within `rtol` 1e-9 / `atol` 1e-10 on the default shape and the default-profile width grid, with no performance claim — while an FP64 request on the HIP device targets refuses by name; on CUDA `sm_80`, the opt-in `SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` serves the staged MH-0 float whole-product GEMMs through the fused 3xFP16 kernel (see the opt-in section below) |
| `MACEField` | `macefield-foundation-bundle` | supported | supported | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | Two-layer field models only; single-layer field coupling has no staged route and refuses by name. FP32-only: an FP64 request refuses by name before any compile. Alchemical message mixing (`alchemical=`) is admitted on staged two-layer `MACEField` (v4 `pre_linear_up` H1 basis, host and CUDA `sm_120`, FP32): each virtual copy receives the same external electric field, node-weighted readout seeds flow through `field_reverse`, virtual reference energies (`E0s`), energies, forces, stress, and total polarization reduce onto physical atoms, and all six perturbed-field evaluations carry the expanded alchemical topology and weights with physical-atom `becs` reduction (whole-module `MACEField` alchemical and unweighted field wrappers remain refused by name). `polarizability` and `becs` are served by central field differences of the staged `polarization` and forces at six perturbed electric fields with one step (six further staged evaluations, shared when both are requested) and meet the oracle tolerances; the native response entries keep their refusals. Qualified on host, CUDA `sm_120` and HIP `gfx1151`. Device tests verify the selected stage target for each field difference. Retained default is the generated R1 direct route; `stages=True` is explicit opt-in |
| `MACELES` | `mh0-les-foundation-bundle` | supported | supported | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | FP32-only: an FP64 request refuses by name before any compile. Residual-first models use the `pre_linear_up` basis. Retained default is the generated R1 route; the pipeline-session route refuses MACELES by name, so parity evidence comes from the calculator route |
| `MACE_Nonlinear` | `mh1-host-bundle` | supported | supported | supported with the legacy L0 route on `gfx1151`. Factored L0 requires host or CUDA. | supported: the stage target derives from the loaded device | Retained default is the whole-module plugin; `stages=True` is explicit opt-in. The stage target follows the loaded CUDA device, so a staged artifact builds and loads on any qualified `sm_<arch>`; `sm_120` is the runtime-qualified reference and another CUDA architecture is a separate cross-architecture gate |
| `MACE_Polar` | `polar-mh1-backbone-bundle` | supported | supported | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | Admitted through the shared MH-1 backbone cells: the polar model projects through the MH-1 node program while the family's global half stays native, so the stage target follows the loaded device exactly as `MACE_Nonlinear`'s does, with `sm_120` the runtime-qualified reference. Retained default is the native whole-model polar route. Staged S, M and L require one product tree per layer. HIP evidence covers M in FP32 and FP64. |

## Staged MH0 fused FP16x3 GEMM opt-in

CUDA `sm_80` (A100) supports the opt-in `SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` for FP32 MH0 staged whole-product GEMMs. The fused kernel uses three FP16 tensor-core products and checks each served operand. The staged finalizer raises a named error before publishing results when a fused operand is non-finite or has magnitude at least 65504. FP32 cuBLAS remains the default and handles shapes the fused kernel does not admit. The option is refused by name on CPU, HIP, and CUDA builds or devices outside `sm_80`.

## Staged execution observers

Execution observers are admitted on the staged MH-0 `MACE` and `MACEField` routes. `_set_factorized_observer` copies the cursor's retained fields (`phi0`, `a0`, `m0`, `h1`, `phi1`, `a1`, `m1` and their adjoints) into evaluator-owned host storage bounded by its `max_bytes`, exposes them through `evaluator.foundation_pipeline_observer`, and the calculator publishes the same mapping under `factorized_observer`. Enabling it pins `full-retention-v1`, and enabling it while that policy is pinned refuses by name. Per-l R1 tile states and force deltas are not published on the staged route, and the staged `MACELES` foundation-in-evaluator route and the staged tiled request refuse the observer by name.

## Staged MH-0 fine-tuning

`DirectMACEEnergyTrainer` uses the staged two-layer ordinary compact MACE walk with full retention on CPU and CUDA `sm_120` in FP64 or FP32. It trains readouts or the `easily-trainable-v1` subset in the coupled product basis. Energy gradients use retained adjoints. Joint force and periodic stress losses combine both directions in one fixed-graph central-difference pair. Gradient accumulation and optimizer updates run in the evaluator's Kokkos execution space. Single-layer, residual-first, field, LES, MH-1 and Polar models are unsupported. `MacePolarTrainer` separately trains the local-electron-energy MLP of `MACE_Polar` on energies and forces.

## Staged parameter gradients

Parameter gradients are admitted on the staged MH-0 `MACE` and `MACEField` routes for whole-module's parameter-gradient groups minus the two compact density-network families: `H0_weights`, `A0_weights.l*`, `A1_weights.l*`, `compact_radial.R0.weights.*` and `compact_radial.R1.weights.*`, thirteen groups on the two-layer model, the `R1` and `A1` groups only when the model has an `R1`, while `compact_radial.A0.weights.*` and `compact_radial.A1.weights.*` are refused by name on a model that carries the networks (the staged replay does not chain the density networks; whole-module computes both families from the density adjoints). A single-layer staged model serves its `R0` group with `H0` and `A0`, while whole-module refuses gradients for models without an R1 compact network. `set_execution_parameter_gradients` publishes them after the walk under the same `symmetrix.execution.parameter-gradients` schema as whole-module (version 1, dtype float64, names, layouts, shapes; the staged result declares the `staged-table-fold-v1` parameterization, the `staged-reverse-pass-replay` coverage and the `source_checkpoint_mapping` `R0-A0-H0-A1-R1-staged-table-fold`), as a replay over the retained forward and adjoint slabs chained through the transposes of the staged table folds, the a1 forward GEMM and the chain's `projection · dQ` and `A0 · dQ^T` products, within the recorded tolerance `rtol=1e-3, atol=1e-14` of the whole-module FP64 replay on host and on the device (measured two-layer maxima on host: 7.5e-15 absolute, 1.9e-4 relative); single-layer models have no whole-module reference and are covered by the finite difference. Every group runs on `sm_120` (measured on one NVIDIA GeForce RTX 5090, driver 610.43.02, compute capability 12.0: against whole-module on the same backend 1.2e-14 absolute and 9.5e-4 relative, against the host staged route 4.6e-15 absolute and 1.1e-3 relative, gated in the device test at `rtol=1.0e-2, atol=1.0e-13`; one-model measurements, no speed claim). `execution_parameter_gradient_group(name)` refuses a name the model does not carry by name, naming the staged route and the served groups. An evaluation admitted through the distributed staged entries is refused before anything is published when gradients are on: 'Foundation pipeline parameter gradients are not gathered across ranks on a distributed staged walk.' Enabling gradients pins `full-retention-v1`, enabling them while that policy is pinned is refused by name, and the staged `MACELES` foundation-in-evaluator route refuses them by name. The replay mode is selected with `set_execution_parameter_gradient_replay` (`host` or `kokkos`, read back through the `execution_parameter_gradient_replay` property, any other value refused by name; `host` stays the default, the exact reference): `host` mirrors the walk's per-node and per-edge slabs to the host and runs the folds as host loops and the chain's products through the host BLAS path, while `kokkos` runs the two per-edge folds as a fixed-order two-phase reduce on the execution space in chunks of 16 compact edges (phase one: one work item per chunk and table function writes a partials entry it alone sums in compact edge order; phase two: one work item per cell, cubic order and function combines the cell's chunks in ascending order and writes the table entry once; no atomics, so a replay is bitwise repeatable), and the node-slab products as double GEMMs over double copies of the retained slabs, downloading the small results once and scattering them on the host. The summation order differs from the host fold's, so the `compact_radial.*` groups agree with `host` within `rtol=1e-10` and `atol=1e-12*max(abs(host group))`; every other group keeps its comparison. After the folds both modes run one chain, which `host` shares: the `A0_weights.l*` group is the neighbour sum of `H0` times the `projection · dQ` product, computed as two products through the same GEMM path (device GEMMs, or the host BLAS path on the host backend) with the old nest's reduction index as the GEMM's `k` index, and the `H0_weights` and projection-adjoint groups are the elementwise kernels over those products; the operands, products and deltas are evaluator-owned views that keep capacity across replays, and the chain reads evaluator-owned caches rebuilt when their key changes (the Phi1 host mirrors by the Phi1 tables' data-pointer identity; the per-pair factorized `R0` tables by the species pair and the compact model's identity; the network forward activations by (network, species pair), their model identity and the reverse extent; and the `R1` term table by the node count and the per-`l` path counts). The `A0` groups moved in the last bit when their products became GEMMs — a maximum relative difference around `1e-13` on the two-layer capture, every other group bitwise equal — within contract A. On the record `kokkos` is the faster mode at every measured size (7.7 against 979.4 us/atom of gradient cost at 1,029 atoms, below eleven us/atom and below ten times the walk), so it is selected for a cell the `host` admission refuses on its host-bytes budget, and the refusal names it. The folds' chunk partials (per fold, the per-cell sum of `ceil(cell_edges/16)` entries of `4*functions` doubles; 264,192 and 5,283,840 bytes for R0 and R1 at 1,029 atoms, 1,024,000 and 20,480,000 bytes at 3,993 atoms) are summed with the coefficient tables, so on every backend they count against the host-bytes budget. The scratch budget bounds host bytes only: in `kokkos` mode the execution-space double copies (about 360 MB at the 3,993-atom cell) are allocated outside the budget, so the budget does not bound device memory, and on a device too small for them the failure is the CUDA allocation error, not the named refusal; on the host backend the retained chain views and the double copies are host bytes outside that admission (on a device backend they are execution-space memory), so the admission's sums do not change and the `host` estimate-against-measured gap widens by the retained capacity. Parameter gradients are not served on the Kokkos device graph; the neighbor graph falls back to the host builder when they are enabled.

## Staged deterministic execution

The `deterministic` staged option (`execution_staged={"deterministic": True}`) defaults to `False` and is the opt-in beside `execution_pipeline='staged'` that selects the `deterministic` variant of every reverse radial stage the model's stage order declares (`r0_reverse`, and `r1_reverse` for a two-layer model), on top of the admitted stage recipe; the recipe's other variants stay, and a single-layer model names no `r1_reverse`. The selection takes the ordered finalize and the ordered stress fold, so energy, forces and stress are bitwise equal across repeated evaluations of the same atoms on the same graph and target, on host and CUDA `sm_120`, for the single-layer and two-layer `MACE` staged routes, including alchemical weights on two-layer models only. The FP64 host and CUDA `sm_120` targets render the same deterministic variants. The LAMMPS spelling is the pair-style keyword `execution_deterministic yes`, which sets the native stage-set request's `deterministic` flag; the resolver applies the same overlay where the model's stage order is known. In LAMMPS the keyword is qualified on host CPU on one rank; the device arm runs the same resolver and the same stage kernels as the calculator route, whose CUDA `sm_120` qualification is the calculator's evidence, and no LAMMPS device run is part of it. No `SYMMETRIX_*` environment variable selects it. Refused by name, those messages naming `execution_deterministic`: whole-module; an MH1 model (`MACE_Nonlinear`, `MACE_Polar`); `MACEField` and `MACELES` until their deterministic bodies are qualified; the tiled plan (`use_tiled_execution=True` or a fixed-workspace `_debug_execution_plan`: `mh0-single-layer-tiled-v1`, `mh0-dual-layer-tiled-v1`, `foundation-pipeline-v3-tiled`); and a multi-rank staged distributed walk: refused in the calculator at the staged distributed begin, and in LAMMPS at the `execution_deterministic` keyword (one rank is required). A target without a deterministic body fails through the check that owns it, naming the variant or the precision rather than the switch: the R0 deterministic body specialises hidden widths 32 and 64 only, and FP64 on a device target the FP64 staged route does not serve — every HIP target — is refused by the route's own named precision refusal. The default changes nothing: without the switch every selected variant, recorded number, pin and message is as without it.

## LAMMPS staged execution

`execution_stage_pipeline staged` is admitted on host CPU, HIP, and CUDA builds for MH0, MH1, and `MACE_Polar`, with the device stage target derived from the loaded device's architecture. For `MACE_Polar` (`symmetrix/mace/polar/kk` for FP64 and `symmetrix/mace/polar/float32/kk` for FP32), staged execution mounts 9, 17 or 25 MH-1 stages for S, M or L. The long-range chain stays native. Multiple ranks require explicit PME and `mpi_message_passing`. Each FFT rank stores a local x slab with spline overlap and local frequency pencils. CUDA uses a tiled transpose and skips self transfers. The MH-1 and Polar node programs run on owned receivers. Periodic images share one source row per distinct atom on each rank. Polar PME and MH-1 hidden rows share `SYMMETRIX_MPI_TRANSPORT`. The default `auto` selects NCCL on distinct CUDA devices when available, then GPU-aware MPI, then host-staged MPI. Rank zero reports the selection. Explicit `nccl`, `gpu-aware-mpi` and `host-staged-mpi` requests require the chosen transport. Development and qualification happen on `sm_120`, `sm_80`, and `gfx1151`; those are the architectures with recorded evidence, not an admission list. Any other CUDA or HIP architecture is not refused by name — the stage target derives from the loaded device and any build or run failure surfaces; there is no host, whole-module, or other-device fallback. MH0 retains the nine-stage two-interaction set and uses five stages for admitted one-interaction standard MACE. Without `execution_stage_pipeline staged`, MH1 executes the whole-module plugin, MH0 executes the native monolith direct route, and `MACE_Polar` executes its native whole-model route; staged is explicit opt-in for all admitted families. On host CPU a staged single-layer model is also served under `mpi_message_passing` on one rank and on two, and a staged two-layer model on one rank (the serial path) and on two ranks (the staged distributed entries), where the two-rank run matches one-rank staged and whole-module two-rank energies, forces, and virials over repeated re-neighbored steps. The CUDA `sm_120` qualification covers two ranks on one GPU with a 2×1×1 processor grid. Four ranks on one GPU remain unqualified. A staged MACEField model is refused by name under `mpi_message_passing` at every rank count, and the native distributed entries refuse alchemical weights and a non-identity receiver map by name.

The staged MH-0 pair styles run the staged adjoint-reuse default: an active staged route with an unpinned `execution_mh0_state_policy` resolves to `reuse-adjoints-v1` through the native predicate whenever the admission conditions hold, except on a graph whose receivers are a subset of its feature nodes (a rank under `mpi_message_passing`), where the default is `full-retention-v1` and a pinned `reuse-adjoints-v1` is refused by name. The staged MACELES calculator route is the exception: it refuses reuse and stays on `full-retention-v1` because its charge readout is not reuse-safe; MACELES has no LAMMPS pair style.

On CUDA (`sm_120` is the qualified reference), `use_tiled_execution yes` beside `execution_stage_pipeline staged` requests the staged tiled plan `foundation-pipeline-v3-tiled` in FP32: on one rank under `no_domain_decomposition`, and on two ranks on one GPU under `mpi_message_passing` with `-k on g 1`. The plan prepares the reduced graph its walk reads, prints `Symmetrix staged tiled plan:` with the workspace numbers, and leaves the untiled staged plan `foundation-pipeline-v2-active-csr` unchanged without the option. A host build, HIP, `execution_deterministic yes`, a field-coupled or MACELES model, and a model the walk does not serve refuse the request by name; four ranks on one GPU are not qualified. The tile size is the plan's `single_layer_workspace_receiver_limit`, and no pair-style keyword sets it.

Current pair keywords: `execution_stage_pipeline staged|whole-module`, `execution_deterministic yes|no`, `use_tiled_execution yes|no`, `stage_prepare_request <path>`, `stage_package_root <dir>`, `stage_compile_on_miss yes|no|package-only`, and `mh1_walk auto|native|whole-module`.

| Family | Model types | Staged pipeline | Host CPU | CUDA `sm_120` | HIP | Other CUDA architectures | Retained default without staged |
|---|---|---|---|---|---|---|---|
| `MACE` | `MACE` | `mh0` | supported, including `tile_mode tile-v4` (single-rank and multi-rank `mpi_message_passing` with $T$-hop ghosts) | supported, including `tile_mode tile-v4` (single-rank and multi-rank `mpi_message_passing` with $T$-hop ghosts) and the staged tiled plan (`use_tiled_execution yes`) on one rank and on two ranks on one GPU under `mpi_message_passing` | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | Native monolith direct (R1); staged is an explicit opt-in |
| `MACE` | `MACEField` | `mh0` | supported for compatible models on one untiled rank, and on single-rank or multi-rank `mpi_message_passing` under `tile_mode tile-v4` | supported for compatible models on one untiled rank, and on single-rank or multi-rank `mpi_message_passing` under `tile_mode tile-v4` | supported: the stage target derives from the loaded device. Requires a compatible model on one untiled rank (or `tile_mode tile-v4`). | supported: the stage target derives from the loaded device. Requires a compatible model on one untiled rank (or `tile_mode tile-v4`). | Native monolith direct (R1); staged is an explicit opt-in |
| `MACE` | `MACELES` | none | unsupported: no MACELES LAMMPS pair style | unsupported: no MACELES LAMMPS pair style | unsupported: no MACELES LAMMPS pair style | unsupported: no MACELES LAMMPS pair style | Not supported in LAMMPS; native generated R1 remains the default |
| `MACE_Nonlinear` | `MACE_Nonlinear` | `mh1` | supported with explicit MPI halo exchange and under `tile_mode tile-v4` (single-rank and multi-rank MPI) | supported, including `tile_mode tile-v4` (single-rank and multi-rank MPI) | supported: the stage target derives from the loaded device. Qualification covers one rank on `gfx1151` with legacy L0. | supported: the stage target derives from the loaded device | Whole-module plugin on host and CUDA. HIP uses the explicit staged route. |
| `MACE_Polar` | `MACE_Polar` | `mh1` | supported, including `tile_mode tile-v4` (single-rank and multi-rank MPI with distributed PME) | supported, including `tile_mode tile-v4` (single-rank and multi-rank MPI with distributed PME) | supported: the stage target derives from the loaded device (gfx1151 qualified) | supported: the stage target derives from the loaded device | Native whole-model pair style by default. Explicit staged FP32 and FP64 backbones for one to three interactions. Domain decomposition requires explicit PME and `mpi_message_passing`. |

## Removed stage interfaces

| Removed interface | Status and replacement |
|---|---|
| CMake stage-prebuild planner and targets | Removed. Stage packaging is the standalone `stage-package` command after a native build, with no configure-time or build-time dependency. |
| LAMMPS pair keywords `execution_mh1_pipeline`, `mh1_bundle`, `mh1_prepare_request`, `mh1_package_bundles`, and `mh1_compile_on_miss` | Removed without aliases. The current pair keywords are `execution_stage_pipeline`, `stage_prepare_request`, `stage_package_root`, `stage_compile_on_miss`, and `mh1_walk`. |
| Bundle manifest and request-keyed stage transport | Removed. Each entry is resolved independently by its semantic source key; an ordered stage set is assembled without another identity. |
<!-- END GENERATED EXECUTION SUPPORT MATRIX -->

Runtime JIT is the primary staged lifecycle. Two-interaction MH0 renders nine
stage sources and admitted one-interaction standard MACE renders five.
MH-1 backbones render 9, 17, or 25 stages for one, two, or three interactions
respectively, including Polar S, M, and L. Each stage is looked up independently
by its semantic source key. Cold preparation compiles the missing stages at up to four concurrent
workers by default, while warm preparation reuses validated user-cache or
installed-package entries without compiling. `stage_jobs=1` selects sequential
compilation, and the worker count is never an identity input. An optional
standalone `python tools/symmetrix_build.py stage-package` run uses the same
native resolver, scheduler, and loader after the native build; there is no
CMake stage-prebuild target and no bundle manifest or request-keyed transport.
Installed stage packages carry only artifacts and per-stage manifests and are
read-only: compilation writes only to the user stage cache.

The staged route does not replace the retained defaults. Without an explicit
staged request, MACE-MH-1 executes the whole-module plugin and MH0 executes
the native monolith direct route. On LAMMPS, host CPU, CUDA, and HIP builds
implement staged MH0, MH1, and `MACE_Polar` (S, M, and L) with numerical parity
over repeated steps; development and qualification happen on `sm_120`, `sm_80`,
and `gfx1151` (recorded evidence, not an admission list), while any other CUDA
or HIP architecture derives its stage target from the loaded device and
surfaces any build or run failure with no host, whole-module, or other-device
fallback. MH-1 ranks exchange hidden features and their adjoints. Distributed
Polar also requires explicit PME on a fully periodic system. See the generated
*LAMMPS staged execution* table above for transport and backend coverage.

For MH-0, the table records single- and two-rank qualification, including
two-rank CUDA `sm_120` on `2x1x1` with `use_tiled_execution yes`. Host CPU
staged MPI additionally passes four-rank grids (`2x2x1`) in the distributed
qualification suite.

Alchemical weights are carried by the MH0 staged packet itself
(`foundation-pipeline/8`): `edge_weights` and `node_weights` are nullable
`double` fields, bound only while weights are active, so an unweighted
evaluation loads the same stage sources with unity weights and
bitwise-identical results on the host. The host arm is qualified against the
whole-module route on a staged-admissible two-interaction model without ZBL
(density fill, R0, R1 and readout, forward and reverse); the weighted ZBL
producer is checked against pure-species endpoints. The CUDA arm
(`cuda13-sm120`, RTX 5090) runs the same native tests with weights active
and no fallback, matches the whole-module route on that model to 4e-9 eV in
energy and 4e-8 eV/A in force, and compiles every device family the registry
admits for the weighted stages (R0 `baseline` and `upstream_v03`, R1 forward
`baseline`, `packed_edge` and `upstream_v03`, R1 reverse `baseline`,
`sparse_hoist`, `sparse_hoist_v4`, `upstream_full`, `packed_edge` and
`upstream_v03`, readout `baseline`, `warp_float` and `warp_double`; edge
tiles 64 and 128) within float32 rounding of the default device selection.
The device route reduces forces and stress in a run-dependent order, so
all-ones weights are checked there against the route's own run-to-run noise,
not bitwise (selecting `execution_staged={"deterministic": True}` restores
bitwise repeatability across evaluations in both FP32 and FP64 on host OpenMP
and CUDA `sm_120`). HIP is not qualified for staged alchemical. The
calculator supports two-layer standard `MACE` with `alchemical=` in FP32
and FP64 on host and CUDA `sm_120`, including scalar-hidden `L_max=0`,
density conditioning, Agnesi, and ZBL. Both whole-module and staged
execution support one selected prediction head and untiled joined batches.
A single staged calculation can use `foundation-pipeline-v3-tiled`.
Staged two-layer `MACEField` with the v4 `pre_linear_up` basis supports
untiled FP32 alchemical calculations, including field responses.

`Pipeline.prepare(..., alchemical=...)` accepts an expanded graph for
two-layer standard MACE or MACEField and rejects MH-1 and single-layer
requests before compiling. The session rebinds weights when the graph
generation, topology, version, or slot coefficients change. Returning to
`alchemical=None` clears the bound weights even on an unchanged topology.
The calculator accepts a finite `joined_neighbor_skin` at least as large
as `neighbor_skin`.

### FP64 staged MH0

One- and two-layer standard `MACE` FP64 staged contracts are served on host
and CUDA `sm_<arch>` targets (`sm_120` is the qualified reference) as an
availability route: the scalar-typed `foundation-pipeline/8` packet ABI, the
precision-carrying stage key, and the double renderer spelling match
whole-module `MACEKokkos<double>` within `rtol=1e-9` / `atol=1e-10`, with no
performance claim. On a device target the FP64 R1 reverse default is
precision-aware: the declared `baseline` body (edge tile 64) is the default at
scalar size 8 because the promoted `packed_edge` tile of 128 edges needs
63,488 static shared bytes at double scalars and exceeds the 48 KiB CUDA
static shared window; scalar size 4, the host table, and an explicit variant
request are unchanged. FP64 staged on HIP device targets and on `MACEField`
and `MACELES` refuses by name before any compile; retained whole-module
`MACELES` FP64 remains supported.

### MH0 staged R1 compact-radial grid (experimental)

Ordinary compact-MH0 extraction keeps `R0=R1=256` and
`spline_grid_min=1e-12`; the retained direct and whole-module routes are
unchanged. An explicit export may declare `R0=256` with `R1=1024` and
`spline_grid_min=0.5`, and the runtime materializes independent
per-interaction tables. Experimental staged `upstream_v03` recipes on this
grid remain opt-in rather than a default promotion.

For MACE Polar, `direct` selects the generated or portable backbone
implementation. They do not select electrostatic boundary conditions.
The independent runtime request `polar_electrostatics` defaults to `auto`,
which chooses real space for an all-FFF single system. Periodic inputs use
direct reciprocal space unless the backend, FFT provider, multipole order,
and fully periodic system size admit automatic PME selection. This runtime
choice is independent of the model JSON. PME requires an FFT provider on
OpenMP or CUDA. The strict periodic frozen-oracle configuration selects
`direct_reciprocal`. The separate LAMMPS domain-decomposition route
requires `mpi_message_passing` and `polar_electrostatics pme`.

### Native additive corrections

| Correction | Configuration | Properties | Graph requirement | Kokkos builds | Boundary |
|---|---|---|---|---|---|
| DFT-D2 | `D2Correction`; fixed zero damping | energy/free energy, per-atom energies, forces, stress | independent pair graph | CPU/OpenMP, CUDA, HIP | ASE integration |
| two-body DFT-D3 | `D3Correction`; `zero`, `bj`, `zerom`, or `bjm` | energy/free energy, per-atom energies, forces, stress | independent pair graph plus coordination-number node state | CPU/OpenMP, CUDA, HIP | ASE integration; no ATM |
| reciprocal FourierD3 | `FourierD3Correction`; fixed BJ damping | energy/free energy, per-atom energies, forces, stress | fully periodic global reciprocal mesh plus an independent short coordination graph | CPU/FFTW, CUDA/cuFFT, HIP/hipFFT | ASE integration; provider-gated, no real-space fallback |

The table describes implementation availability. Accelerator qualification is
backend- and architecture-specific: required CUDA/HIP tests must run on a
matching installed backend and visible device. CPU-only test results are not
accelerator execution or performance evidence. The device graph-reuse and
precision-parity gates exercise the `bj` damping configuration; the `zero`,
`zerom`, and `bjm` variants are covered by the host-side D3 suite. See
{doc}`/user/dispersion_corrections` for neighbor-building policy and explicit
D3-ATM, D4, and MBD limitations.

FourierD3 implementation availability follows the KokkosFFT provider selected
at build time. CPU/FFTW and CUDA/cuFFT are runtime-qualified in FP32 and FP64.
HIP/hipFFT is runtime-qualified in FP32 and FP64 on the recorded
`rocm7-gfx1151` configuration. This evidence is architecture-specific. The
recorded run does not qualify other HIP architectures. A provider-capable
build reports the exact Kokkos, KokkosFFT, provider, and execution-backend
identity through the CLI probes; compile success alone is not runtime-qualified
evidence.

Every family declares exactly one frontend routing. `direct` is the generated
(T3) implementation and needs a prepared artifact. There is one evaluator
stack: the retired non-Kokkos evaluator and its `use_kokkos=False` selector are
gone, so a request that cannot reach the prepared path fails instead of running
a second implementation. mace-torch is the reference implementation.

MACE_Nonlinear device plugins retain capacity for two interaction slots.
The generated Polar-S specialization admits one active interaction for its
validated scalar-only retained product and linear energy readout. The
count-agnostic composed ABI-v7 host plugin does not imply support for arbitrary
interaction counts on devices. On HIP, `MACE_Nonlinear` staged execution is
qualified on `gfx1151` (FP32 and FP64 with legacy L0, see the generated table
above); whole-module `MACE_Nonlinear` device plugins on HIP and released
Polar-L remain outside the qualified release boundary.

Periodic stress derivatives are reduced, symmetrized, and volume-scaled on the
execution device. CUDA transfers only the final nine-double tensor, and a
stress request after cached energy/forces reuses the completed graph.
See {doc}`/user/models` for artifact controls, and
{doc}`publications` for citation guidance.

`factorized` and `direct_streamed` are compatibility aliases for `direct` and,
in the Python frontend, preserve the former throughput-oriented behavior by
changing an otherwise-`capacity` request to the `speed` profile. Use the
literal `direct` request for capacity behavior. The removed
`receiver_factorized` selector is rejected, and the removed execution-mode
spellings name mace-torch as the reference implementation.

The accepted spellings are compact-family vocabulary, and each frontend
resolves its own accepted set from the family declaration it serves before any
native call: a compact-family calculator accepts only its own literal set,
so no alias from another family resolves there. The compact MACE-MH-1
evaluator admits only the `direct` routing, and the removed spellings are
refused natively as well, so no public or direct native request reaches them.
These admission rules are native contract data, not additional public modes.

Ordinary MACE exposes energy, free energy, per-atom energies, forces, and
stress. MACEField additionally exposes polarization and admitted analytical
Born effective charge and polarizability calculations. Property, precision,
and MPI qualification can be narrower than implementation availability; dated
benchmark reports provide the evidence for a specific backend and workload.

`execution_profile="capacity"` and `"speed"` select resource objectives inside
the direct algorithm. `use_tiled_execution=True` separately permits bounded
tiled workspace for qualified ordinary MH0 standard MACE models on CUDA and HIP
in FP32 and FP64 (whole-module); under `execution_pipeline="staged"` the same
opt-in (or `execution_staged={"tile_mode": "tile-v3"}`) selects
`foundation-pipeline-v3-tiled` on host and device backends for one- and
two-layer field-free standard `MACE` (including two-layer alchemical in FP32
and FP64) with full retention, as well as node tiling (`tile_mode="tiled"`) for
staged `MACE_Nonlinear` and Polar S, M, and L (see the generated *Explicit
staged preparation* section above). `MACEField` and `MACELES` do not support
`tile-v3` fixed-workspace plans. Passing
`execution_staged={"tile_mode": "tile-v4"}` under `execution_pipeline="staged"`
selects memory-bounded spatial-tile streaming (`foundation-pipeline-v4-tiled`
for 1L/2L `MACE`, 2L `MACEField` with in-tile response differences, 2L
alchemical `MACE`/`MACEField` with lazy per-tile virtual expansion, and 2L
`MACELES`, `mh1-pipeline-v4-tiled` for `MACE_Nonlinear`, and
`polar-pipeline-v4-tiled` for `MACE_Polar` S/M/L), keeping heavy neural
activations bounded by tile size $B$ rather than total atom count $N$.
`tile-v4` adapts the Morton-ordered $T$-shell spatial halo and
barrier-partitioned rematerialization strategy of ERStream (Xiaoyun Yu,
Yicheng Chen, and Peichen Zhong, *"Scaling charge-aware machine learning
molecular dynamics through memory-bounded GPU streaming"*, arXiv:2611.37665) onto
Symmetrix-XL's native Kokkos staged execution engine with segmented
species-sorted prefix windowing, single-pass short-range execution with
intra-tile adjoint reuse, and persistent high-water tile workspaces; pairwise
Born effective charge ($\mathbf{Z}^*_{\text{pair}}$) contractions and multi-GPU
NCCL tile distribution are not implemented. These controls do not create
additional execution modes.

LAMMPS `mpi_message_passing` supports the dual-layer fixed-workspace plan for
ordinary two-interaction standard MACE with CUDA or HIP FP32 or FP64 direct
execution and a precision-matched generated tiled R1 device artifact. The
receiver- and edge-sized workspace is bounded, while H1 and its adjoint remain
sized to all local and ghost feature nodes. Field-coupled models, parameter
gradients, and execution observers are outside this qualification boundary.
Multi-rank HIP remains unqualified.

See {doc}`/streamed_edge_execution` for the architecture, {doc}`/user/execution`
for user controls, and {doc}`/user/lammps` for the narrower LAMMPS boundary.
