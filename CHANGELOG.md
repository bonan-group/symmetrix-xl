# Changelog

All notable changes to Symmetrix-XL are documented in this file.

## Unreleased

### Fixes

- Fixed missing periodic neighbors when atoms wrap or move at a fixed
  strain. Reuse checks and geometry updates now use the same atom images.

## 0.3.1 - 2026-12-30

### Installation and compatibility

- The Python package now requires NumPy 2.x. Upgrade NumPy 1.x environments
  and install GPU add-ons matching the frontend version.
- Added [Hygon DCU support](docs/user/dcu.md) for Z100/Z200 (`gfx906`),
  K100 AI (`gfx928`) and BW (`gfx936`). The installation guide covers source
  builds and offline DTK wheels for cluster environments.
- On compatible Hygon C86 hosts, the host JIT uses `-march=x86-64-v3` and
  `-mtune=znver1` when the compiler rejects `-march=native`.

### Large systems and multiple GPUs

- Added [spatial-tile streaming](docs/user/execution.md#spatial-tile-streaming-tile-v4)
  with `tile_mode="tile-v4"`. The staged evaluator builds local neighbor
  shells and reuses a bounded workspace across tiles. CUDA and HIP can
  build these shells on the device and reuse them between evaluations.
- Added the experimental [DistributedSymmetrix calculator](docs/user/ase_md.md#one-ase-trajectory-on-multiple-gpus-on-the-same-host)
  for one FP32, two-interaction standard MACE trajectory across HIP devices
  on a single host. Workers exchange features and adjoints over RCCL.
- Added direct FP32 feature and adjoint exchange for staged LAMMPS on HIP,
  with RCCL transport and communication overlap. Standard Kokkos HIP
  LAMMPS builds can use this path.

- Added staged LAMMPS execution for Polar S, M, and L, single-rank Polar
  node tiling, distributed Polar PME, and multi-GPU MH-1 halo exchange.
- Extended the staged MH-1 walk to one, two or three interactions. Added
  HIP Polar PME and [automatic PME selection for periodic MACELES](docs/mace_les.md#periodic-electrostatics-and-automatic-pme-switchover).

### Batches and training

- Added ordered ASE batch evaluation and relaxation, including fixed-cell
  and variable-cell [TorchSim FIRE](docs/user/batch_relaxation.md). Converged
  structures leave the active batch as new structures enter.
- Extended staged alchemical evaluation for two-layer standard MACE to
  joined batches and tiled single structures. Added energy, force and stress
  fine-tuning. See the [training example](docs/user/execution.md#fine-tune-a-staged-potential-on-dft-cells).
- Added `polar_shared_batches=True`, which evaluates the direct-reciprocal and
  real-space electrostatics of compatible `MACE_Polar` batch structures in
  shared calls.
- Skipped a backbone reverse pass whose result `MACE_Polar` energy and force
  evaluations discarded.
- Added dispersion corrections to joined batch results. Eligible D3 batches
  share one native evaluation with separate cells, forces and stress per system.
- Added `MacePolarTrainer` for energy and force fine-tuning of the
  MACE-POLAR-1 local-electron-energy MLP.
- Added [joined MH-0 examples](benchmarks/README.md#four-way-mh0-molecular-dynamics)
  for molecular dynamics and fixed-cell FIRE relaxation.

### Execution and accuracy

- Restored packaged FP32 whole-module CPU throughput for standard MACE by
  selecting the R1 kernel for the available CPU instruction set.
- Added Metal execution of the MACE-POLAR-1 backbone tensor products.
- HIP now defaults to rocBLAS for MH-1 FP32 matrix products. On `gfx1151`,
  the custom batched kernel retains its tile-count threshold. Use
  `SYMMETRIX_MH1_GEMM_TILE_THRESHOLD` to override the device policy.
- DCU execution can pack R1 spline coefficients into eight bytes when the
  full table exceeds the target L1 cache. This changes numerical results.
  Set `SYMMETRIX_R1_PACKED_BP8=0` for full FP32 coefficients. The
  [DCU guide](docs/user/dcu.md#bp8-throughput-and-force-accuracy-on-z200)
  reports force differences and phonon comparisons on Z200.
- Refresh FP32 reference coordinates after geometry changes and clear
  neighbor image shifts on nonperiodic axes. Fixed CUDA 13.0 builds of `tile-v4`
  with GCC 13 and limited spatial-search workers to the job's CPU affinity.
- Added opt-in R0 and R1 stage autotuning for two-layer staged CUDA FP32 MH0
  models, with architecture-specific cached decisions, model-width R1
  specialization, and schedule diagnostics.
- Added bounded in-memory radial element-pair and species-set table caches
  for MH0 and MH1, including configurable retention limits and diagnostics
  for repeated composition-changing evaluations.
- Reduced radial table preparation and MH1 calculator construction through
  batched operations and reuse of model-derived parameters. See the
  [Python API reference](docs/reference/python_api.md) for the new options.

## 0.3.0 - 2026-12-16

### Breaking changes and migration

The usual `Symmetrix(model_file)` ASE call still uses whole-module
execution. Staged execution is opt-in.

- **Execution routing.** Replace `streamed_edges="reference"` and its former
  spellings `non-compiled`, `materialized`, `generic`, and `all_interactions`
  with `streamed_edges="direct"` for Symmetrix-XL evaluation. Use mace-torch
  when you need the reference implementation. Custom policies should use
  `whole-module` for the whole-model pipeline value.
- **Tiled execution.** Replace the Python keyword
  `allow_fixed_workspace=True` with `use_tiled_execution=True`. In LAMMPS
  input, replace `allow_fixed_workspace yes` with `use_tiled_execution yes`.
  Tiling requires the capacity profile and a supported model and backend.
- **Model export.** Remove `--radial-format` from export commands and
  `radial_format=` from calls to `extract_mace_data`. Compact is now the only
  export format. Re-export format-1 pair-spline models from their checkpoints
  with `symmetrix_extract_mace`. To upgrade an existing format-2 compact
  file without the checkpoint, use
  `symmetrix_recompose_mace_json --input old.json --output new.json`.
- **LAMMPS communication.** Replace `no_mpi_message_passing` with
  `no_domain_decomposition` for single-rank jobs that own the full system,
  or `mpi_message_passing` for domain-decomposed execution. See the
  [pair-style guide](pair_symmetrix/README.md) for model and MPI restrictions.
- **Low-level Python bindings.** The native MH-1 evaluator's node energies
  and force and stress reduction methods return NumPy arrays. Code that
  expects Python lists can convert the arrays with `.tolist()`.
- **Optional export dependency.** The `mace` extra now installs
  `mace-field-torch==1.1.0` in place of `mace-torch`. The MACE checkpoint
  extras require PyTorch 2.5 through 2.15 because e3nn 0.4.4 uses TorchScript.
  Compact JSON models can be evaluated without PyTorch.

### Staged execution

- Added opt-in staged execution in ASE (`execution_pipeline="staged"`) and the
  Python `Pipeline` API. On the 5,000-atom FP32 SrTiO₃ benchmark, staged
  execution is **4.03× as fast on an RTX 5090** and **2.03× as fast on one
  Ryzen 9 9950X3D2 core** as v0.3.0 whole-module execution. The comparison uses
  the staged `capacity` profile and the whole-module `speed` profile. Staged execution
  supports a subset of whole-module features. For example, staged MACEField
  and MACELES are limited to FP32. Whole-module execution is the default. See
  model, precision, property, and backend coverage in the
  [execution support matrix](docs/reference/execution_support_matrix.md).
- Stage artifacts use a source-keyed cache. Cold preparation compiles missing
  stages with up to four workers by default. A standalone stage-package builder
  can precompile stages for a selected model and target. The portable CPU and
  CUDA 13 `sm_120` release wheels include FP32 MH0 stages for compatible model
  contracts. Other models can prepare missing stages at runtime.
- Fixed Polar backbone preparation through `symmetrix prepare --stages` and
  `prepare_model(..., stages=True)` on accelerator backends.
- Added staged MH-0 and MH-1 LAMMPS execution through
  `execution_stage_pipeline staged`, with fixed-workspace staged MH-0 on
  qualified CUDA configurations. Added an optional deterministic reverse for
  supported MH-0 graphs.
- Added one-shot and persistent joined-batch evaluation for supported
  contracts. Retained graphs refresh their species data when atom types change.
- Exposed intermediate stage outputs and lockstep comparisons for debugging
  custom kernels.

### Performance and correctness

- Reduced temporary edge storage, kernel launches, and host-device transfers
  in staged MH-0 and MH-1. Warm FP32 ASE evaluation on the 5,000-atom SrTiO3
  workload reaches 104.217 µs/atom on one CPU core and 0.479 µs/atom on an
  RTX 5090. The [README](README.md#demonstrated-speed) compares these staged
  timings with the published Symmetrix-XL v0.2.0 direct-execution results.
- A matched test of the published portable CPU wheels found higher
  whole-module latency in v0.3.0 on one Ryzen 9 9950X3D2 core. On the same
  5,000-atom FP32 SrTiO₃ workload, latency increased from 225.2 to
  278.0 µs/atom with the default `capacity` profile and from 333.0 to
  371.4 µs/atom with `speed`. See the
  [v0.3.0 release notes](https://github.com/bonan-group/symmetrix-xl/releases/tag/v0.3.0)
  for the matched CPU and RTX 5090 results.
- Added the A100 opt-in `SYMMETRIX_STAGED_FUSED_FP16_GEMM=1` for eligible
  FP32 staged MH-0 products. Out-of-range operands raise an error before
  results are returned.
- Fixed neighbor-list reuse when a larger cutoff or skin requires more
  candidate edges and improved cache admission for fully periodic cells.
- Enabled fixed-workspace MH-0 plans on HIP. The support matrix describes
  architecture and route qualification.

## 0.2.0 - 2026-11-17

### Execution and JIT

- Refactored every model family onto a declared registry and exactly two
  execution routings. `direct` executes a contract-bound generated artifact
  and fails closed when the artifact cannot be prepared; `reference` executes
  the generic implementation without an artifact. Removed the standalone
  serial MACE and MACE-MH-1 evaluators, the serial LAMMPS pair style, the
  `use_kokkos` argument, and silent JIT fallback paths.
- Made artifact identities bind the generated architecture, scalar width,
  backend, target architecture, compiler/toolchain, source-content hashes, ABI,
  and generation version. Runtime caches retain the private-directory trust
  policy; prebuilt artifacts are startup optimizations rather than correctness
  fallbacks. Learned weights and model paths are not artifact-selection keys.
- Added generated host and CUDA M0, R0, R1, and M1 operators and generation-19
  catalogs. Generated M1 passed CUDA parity and routing qualification on the
  exact 5,000-atom MACE-OMAT-0 medium workload with zero fallback. Frozen R0
  remains available while CPU and HIP retirement gates are open.
- Unified MACE-MH-1 symmetric-product contractions with ordinary MACE's
  canonical generated operators: non-final layers use M0 and the final scalar
  layer uses M1. MH-1 retains its model-specific nonlinear stages, while every
  product layer reports its own exact artifact identity and origin.
- Fixed `pair_style symmetrix/mace/polar/kk` with a prepared backbone
  artifact. The generated backbone takes each layer's product contraction
  from a separate M0 or M1 module, which the pair style never loaded, so
  `jit_host_artifact` stopped at the first evaluation with `Execution MH-1
  shared product composition is incomplete; fallback is forbidden`, and
  `jit_device_artifact` stopped at `pair_coeff` on every build because its
  target was passed on as `device`. `jit_product_artifact LAYER PATH BLOCKS`
  now names each layer's module, `jit_device_artifact` selects the CUDA or HIP
  backend of the build, and `pair_coeff` stops when an artifact comes without
  its complete product set. Supply explicitly prepared Polar artifacts for
  this LAMMPS route. The ASE direct route needs no generated Polar artifacts.
- Fixed the CUDA dual-layer fixed-workspace plan (`mh0-dual-layer-tiled-v1`)
  for format-4 models when it runs more than one tile: each tile's
  second-interaction reverse added its direct M0 adjoint to rows that still
  held the previous tile's, so forces and stress were wrong while energies
  were right. Each tile now starts from cleared rows.
- Fixed the A1 channel-tile kernels that the same plan runs under the Phi1
  policy `channel-tiled-64`: they read the evaluator's channel count through
  the host object pointer, which a GPU can dereference only where it can
  access host memory. They now copy it before the launch, as the neighbouring
  kernels do; the values are unchanged.
- Fixed the per-atom energies of the CUDA dual-layer fixed-workspace plan
  after a calculator moved to a structure with fewer atoms: the plan kept the
  larger result storage and left the node energies bound to all of its rows,
  so `energies` had the old length and `energy` included the old structure's
  extra rows. The node energies now cover the current receivers only.
- Removed the compiled `team_cached` and `tiled_coupling` R1 strategies and
  runtime executor overrides. Generated execution is the only `direct` route
  for standard two-interaction MACE energy and forces; the in-evaluator serial
  reference remains an internal numerical oracle.
- `prepare_jit_device_artifact --lammps-arguments` prints the M0 and R0 device
  modules' own persistent block counts and the R0 schedule
  (`jit_m0_device_blocks_per_compute_unit`,
  `jit_r0_device_blocks_per_compute_unit`, `jit_r0_device_schedule`), and the
  pair style passes them to those loaders only. Before, R0 received R1's count
  and the documented flow stopped at the R0 load ("persistent-block profile
  does not match the generated backend schedule"). A fragment without the new
  keywords behaves as before.
- Fixed run-to-run variation of stresses and edge forces for A0-scaled models
  in the capacity profile with the generated M0: the R0 reverse prepare now
  reduces the A0 scale adjoint in a fixed order instead of the generated M0
  adding it with an FP64 atomic. The built-in M0 is unchanged.
- Fixed a race in the built-in R0 reverse prepare on GPUs
  (`StandardR0::reverse_prepare`): with the precomputed scale adjoint of the
  MH-0 adjoint reuse, a warp or wave could read `density_state(receiver)`
  after another had overwritten it, giving wrong forces with correct energies
  on models with A0 density scaling such as OMAT-0. A team barrier now
  orders the two; the values are otherwise unchanged.
- Fixed the same race in the generated R0 device module
  (`symmetrix_r0_reverse_prepare_v1`), with or without the precomputed scale
  adjoint: a block barrier now orders the read of `density_state[receiver]`
  before its overwrite, and the values are otherwise unchanged. The R0 device
  schedule revision moves to 7, so a prebuilt module or a LAMMPS
  `jit_r0_device_artifact` from the former generator is refused at load;
  prepare the artifact again. JIT caches rebuild by themselves.
- Fixed periodic calculations with the factorized observer or execution
  parameter gradients where the native Kokkos neighbor builder is selected
  (CUDA and HIP at 512 atoms or more, or `SYMMETRIX_NEIGHBOR_BACKEND=kokkos`):
  they now build the graph on the host instead of stopping with `Execution R1
  source schedule has not been prepared`, and enabling either after an
  evaluation rebuilds the topology instead of reusing a released graph token.
- Fixed the Kokkos pair style accepting fixed-workspace tiled plans under
  `no_domain_decomposition` (`allow_fixed_workspace yes` or a tiled
  `_debug_execution_plan`), which then failed during `run`. `pair_style` now
  refuses them and names `mpi_message_passing`, and the generic evaluation
  entry refuses edge vectors under an active tiled plan unless they are the
  registered geometry or the prepared workspace.
- Fixed the Kokkos pair style under `pair_style hybrid/overlay/kk` with
  `mpi_message_passing`, the default on more than one MPI rank: the wrapper
  kept the message sizes it had before `pair_coeff` set this style's, LAMMPS
  sized the host communication buffers from them, and the per-atom message
  passing wrote past those buffers (a crash in CPU Kokkos builds).
  `init_style()` now raises the wrapper's sizes to this style's.
- Fixed the default float32 calculator route (`streamed_edges="direct"` with
  compact edge geometry) on frames without edges, such as an isolated atom or
  atoms farther apart than the cutoff: it raised "Spherical-harmonic
  coordinates do not cover all edge radii." instead of returning the atomic
  energies. The float64 and reference routes already evaluated these frames.
- Fixed the direct route on a graph without receivers, as in the first run of
  a box created without atoms or on an MPI rank that owns no atom and no
  ghost: H1 kept no trailing extents, the R1 launch stopped with "R1 tensor
  shape is inconsistent with the plugin contract", and the run aborted. H1 and
  its adjoint now keep the model's trailing extents with zero rows.
- Fixed the Kokkos pair style on type-filtered neighbor lists, where
  `pair_style hybrid` or `hybrid/overlay` gives the pairs of some atom types to
  another sub-style and the list skips those atoms. `no_domain_decomposition`
  indexed each neighbor by its local atom instead of its receiver row, which
  read the wrong features or crashed whenever a skipped atom came before a
  MACE atom; it now maps atoms to receiver rows. `mpi_message_passing`, which
  needs every owned atom in its list, stops with an error naming the cause
  instead of writing past its receiver rows.
- Fixed the prepared `no_domain_decomposition` route of the Kokkos pair style
  (`streamed_edges direct`) after an atom type changes without a neighbor list
  build, as in `fix sgcmc`: it kept the graph built for the old types and
  returned the energy and forces of the old species. The pair style now
  compares the receivers' types with the graph's on each step and rebuilds the
  graph when one differs.
- Fixed the Kokkos and Polar pair styles after a re-issued `pair_style` line
  changes their options following `pair_coeff`. LAMMPS passes such a line to
  the existing pair style, which kept the model loaded with the earlier
  options: a new `streamed_edges`, `profile`, `head` or artifact was ignored
  silently, and a change of the domain mode crashed, for
  `no_mpi_message_passing` also after a new `pair_coeff`. The next run now
  stops with an error; issue `pair_coeff` again after the change. An identical
  line, or one that changes only the electric field components or the Polar
  charge, spin, Fermi level or electrostatics settings, still needs none.
- Fixed `pair_coeff` of the Kokkos pair style terminating the process when
  the model cannot be loaded (an unreadable file, a malformed model or an
  unknown `head`). It now reports a LAMMPS error, which a Python `lammps` host
  can catch.
- Fixed both pair styles reading positions and returning energies in the
  wrong units, without a message, under unit styles other than `metal`. They
  now require `units metal` and stop with an error otherwise.

### Dispersion corrections

- Added native DFT-D2 and two-body DFT-D3 through `D2Correction` and
  `D3Correction`, including energy, per-atom energies, forces, and stress.
  D3 supports zero, Becke-Johnson, modified-zero, and modified-Becke-Johnson
  damping. Corrections own independent reusable neighbor graphs and do not
  require PyTorch or torch-dftd at runtime; three-body ATM is not implemented.
- Added reciprocal-space `FourierD3Correction` for fully periodic systems,
  with a short coordination graph, low-rank particle-mesh evaluation,
  analytic forces and stress, and reusable FFT plans and workspaces. FourierD3
  is a modified two-body BJ-damped model, not a numerically interchangeable
  replacement for finite-cutoff D3, and never falls back to real-space D3.
- Added shared particle-mesh infrastructure with backend-selected FFTW on
  CPU, cuFFT on CUDA, and hipFFT on HIP. FourierD3 requires the matching FFT
  provider; implementation availability does not replace architecture-specific
  runtime qualification.

### Models, properties, and backends

- Added native MACE-POLAR-1 evaluation for polarizable MACE models, including
  energy, forces, stress, and total dipole, with total charge, total spin,
  Fermi level, and external electric field as graph inputs. Generated `direct`
  and artifact-free `reference` backbones compose with the native Polar
  forward and reverse program. Nonperiodic systems use exact real-space
  electrostatics; periodic systems support direct reciprocal electrostatics.
  PME implementation and automatic selection exist but remain outside the
  qualified public release contract. Distributed Polar LAMMPS is unsupported;
  the Polar pair style
  currently requires one MPI rank owning the complete system.
- Added specialized Polar-S `direct` execution for the one-interaction,
  retained scalar-only backbone with a linear energy readout, alongside the
  artifact-free `reference` route. Generated forward and seeded reverse use
  the validated layer contract; unsupported layouts fail explicitly. Polar
  S/M/L HIP `gfx1151` source-build/runtime evidence covers FP32/FP64,
  `reference` and `direct`, single-GPU molecule, slab, and bulk
  energy/forces/stress. HIP wheels, other HIP architectures,
  multi-GPU/distributed execution, PME publication, and distributed Polar
  LAMMPS remain outside this release contract.
- Corrected the generated retained-state bias-readout reverse and Polar-S
  reference retained-feature/skin-graph handling. Strict frozen Polar oracle
  comparisons explicitly use 4096 radial spline points; the public 256-point
  default and frozen numerical tolerances are unchanged.
- Fixed MACE_Nonlinear (MH-1-architecture) models trained with
  `apply_cutoff=True`, mace-torch's default, on the default `direct` route.
  Their edge functions depend on the element embeddings and do not vanish at
  `r_max`, but the direct route evaluated the edges between `r_max` and
  `r_max` + skin at `r_max` instead of dropping them (energies off by up to
  3.4 eV/atom on a small test model). The default and `auto` now select
  `reference` for such models and an explicit `direct` refuses them; models
  trained with `apply_cutoff=False`, such as MACE-MH-1, keep `direct`.
- Fixed MACE-MH-1 and MACE-Polar calculations on periodic cells with the
  native Kokkos neighbor builder (CUDA and HIP at 512 atoms or more, or
  `SYMMETRIX_NEIGHBOR_BACKEND=kokkos`) after a cell change inside the
  neighbor-reuse window (NPT, cell relaxation). MACE-MH-1 stopped with
  `MissingCapabilityError: family 'MACE_Nonlinear' declares no
  'prepared_cell_update' evaluator capability`; MACE-Polar rebuilt its graph
  but judged later frames against the old geometry and could miss a pair that
  came within the cutoff. Both now rebuild the device graph at the new cell
  and measure later neighbor reuse from it.
- Added native MACELES evaluation and checkpoint export for two-interaction
  MACE models with learned scalar charges and intrinsic LES electrostatics.
  Both execution routings evaluate the complete fitted model, including charge
  derivatives in forces and stress, and expose `les_energy`,
  `mace_les_energy`, and `latent_charges`. Fully periodic and nonperiodic
  systems are supported; mixed periodicity, fixed-workspace plans, alchemical
  mixing, distributed evaluation, and LAMMPS are outside the supported boundary.
  checkpoint-free qualification passed on CPU/OpenMP and HIP `gfx1151` for
  FP32/FP64, reference/direct routing, periodic and nonperiodic structures,
  energy, forces, stress, and latent charges. HIP remains experimental and
  source-build/runtime only; the v0.2.0 decision keeps MACELES single-GPU.
- Added frozen-weight alchemical message mixing for standard two-interaction
  compact MACE models, including Agnesi radial functions, A0/A1 density
  conditioning, ZBL, energy, forces, stress, and reusable coefficient updates.
  CPU/OpenMP and `gfx1151` HIP FP32/FP64 parity is qualified; CUDA alchemical
  execution remains outside that record.
- Published KokkosKernels TPL configuration to the native targets so compiled
  accelerator batched-BLAS routes and runtime capability reporting agree.
- Fixed the `Symmetrix` calculator's MACE stress for cells that have a volume
  and a nonperiodic axis, such as a vacuum-padded slab, a wire, or a molecule
  in a box. It was divided by the volume of the cell that mace-torch's
  neighbor search extends along each nonperiodic axis, which grows with the
  atoms' distance from the origin, so it was not the strain derivative of the
  energy per cell volume and changed under a rigid shift. The stress is again
  divided by the cell volume, as in 0.1.2, whenever the cell has three lattice
  vectors with a positive volume, so for these cells it differs from
  mace-torch's stress by the ratio of the two volumes; only a cell without a
  volume keeps the extended mace-torch volume. Fully periodic cells are
  unchanged. MACELES accepts only fully periodic or fully nonperiodic
  structures, so for it the change concerns a molecule in a box; MACE Polar
  has its own stress policy and is unchanged. The MACELES correctness driver
  compares with mace-torch on mace-torch's volume, so its tolerances keep
  their meaning.
- Fixed two Clang build stops. The Polar Kokkos pair style instantiated its
  templates outside `namespace LAMMPS_NS`, which Clang rejects, so every
  HIP (and other Clang) LAMMPS build stopped there. `-fbracket-depth=1024`,
  needed by the several-hundred-operand standard M0 folds, was passed to
  Apple builds only; it now reaches every Clang build, including ROCm 7.1
  (clang 20). GCC and nvcc builds are unchanged.
- Retained architecture-qualified CPU, CUDA, and HIP backend packages with
  exact frontend-version dependencies and source/native provenance. HIP support
  for ordinary MACE remains available.
- Fixed MACE export for checkpoints whose stored symmetric-contraction U
  matrices differ in sign from the recomputed ones, such as MACE-MP-0b2-large
  (`mace-large-density-agnesi-stress.model`). The exporter takes each recomputed
  U column's sign from the checkpoint's `U_matrix_<nu>` buffer and refuses a
  buffer that matches neither sign. Exports of checkpoints that already
  matched are unchanged.
- Fixed MACE export of options the JSON cannot represent. A non-linear readout
  gate other than SiLU (for example `tanh`) or a joint embedding
  (`embedding_specs`) was exported silently and evaluated a different model;
  `NonLinearBiasReadoutBlock` lost its biases; a missing gate,
  `use_agnostic_product`, `use_last_readout_only` and plain `MACE` models
  failed with an `AttributeError` or `IndexError`. The exporter now refuses
  each with a `ValueError` that names the option. Supported models export
  unchanged.
- Fixed MACE export of models with correlation order 1 or 2 in any layer,
  including mixed orders such as `correlation=[3, 2]`, which failed with
  `IndexError: index 1 is out of range`. Orders above 3 are now refused with
  a message instead of failing or exporting a truncated product, and so are
  mixed orders in a multi-head model, which MACE's head selection cannot
  rebuild. Order-3 exports are unchanged.
- Fixed pair-spline export (`radial_format="pair-splines"`) of models with
  `apply_cutoff=False`: MACE then returns the polynomial cutoff separately and
  multiplies it into the radial weights and edge densities, but the exporter
  dropped it, so the R0, R1, A0 and A1 tables did not vanish at the cutoff
  (forces off by 2e-2 eV/A on a small test model, 0.46 eV/A with density
  blocks). The tables now include the cutoff. Exports of models with the
  cutoff in the radial basis are unchanged.

### CUDA packaging

- Added lazy external cuFFT loading in place of a direct cuFFT link or
  bundled vendor payload. Normal installs still require the matching NVIDIA
  cuFFT package; this reduces the Symmetrix wheel itself, not the total
  dependency download. FFT requests and explicit runtime probes load cuFFT;
  non-FFT execution can proceed when cuFFT is unavailable.
- A CUDA 13/sm120 development wheel passed FP32/FP64 FFT/particle-mesh checks
  and the cuFFT dependency/content audit. Final integrated release wheels,
  CUDA 12 execution, and portable manylinux repair remain unqualified; the
  development wheel is not a publication artifact.

### Migration

- Remove `use_kokkos` from `Symmetrix(...)`. Use
  `streamed_edges="direct"` for generated execution or
  `streamed_edges="reference"` for the artifact-free generic route.
- Re-export original Symmetrix pair-spline (v1) models with
  `radial_format="compact"`. For LAMMPS, replace `pair_style symmetrix/mace`
  with a Kokkos spelling and rerun `pair_symmetrix/install.sh`.
- Regenerate JIT artifacts created before generation 19; incompatible cached
  artifacts are rejected rather than reused.

## 0.1.2 - 2026-11-04

- Added an opt-in Apple Metal backend for FP32 standard-MACE execution on
  Apple silicon, with installation guidance, examples, and runtime
  qualification tools.
- Added native response and capacity execution for MACEField models, including
  electric-field observables, polarization, Born effective charges,
  polarizability, trusted execution-JIT cache handling, and streamed-edge
  coverage.
- Added source provenance to PEP 517 builds and expanded backend diagnostics,
  build qualification, and runtime checks.
- Added extractor support for forwarding `--num-spline-points` to
  MACE_Nonlinear exports.
- Expanded CPU and CUDA wheel builds and hardened release automation for
  reruns, ABI-tagged extensions, compound manylinux tags, and AVX-512 codegen
  checks.
- Refreshed user and developer documentation, paper benchmarks, citations, and
  benchmark guidance; removed superseded benchmark drivers.
- Improved CUDA execution and its qualification workflow.
- Hardened host OpenMP execution by blocking unsafe worker GEMMs, selecting the
  compatible OpenBLAS runtime, and fixing BLAS/LAPACK wiring.
- Model JSON format version 4 for every exported variant: the first readout and
  the H1->H2 skip are stored without the inverse of `interactions[1].linear_up`
  (`h1_affine_mode` `m0_composite` or `pre_linear_up`). Format-1/2 files still
  load with the old arithmetic and print a warning with an fp32 cancellation
  estimate computed from the file; `symmetrix_recompose_mace_json` converts
  them. Loading an old file does not opt it into the improved arithmetic:
  re-exporting the original MACE checkpoint to v4 is strongly recommended.
  Use `symmetrix_recompose_mace_json` only when the original checkpoint is not
  available.
- In the 192-atom MACE-MPA-0 water validation against the original fp64 e3nn
  model, a v0.1.2 v4 export measured maximum fp32 force deviations of
  `6.24e-5 eV/A` with 256 radial spline points and `1.98e-6 eV/A` with 512
  points. The v0.1.1 LAMMPS comparison in
  [Liu et al., arXiv:2610.23371v1](https://arxiv.org/abs/2610.23371v1)
  reported `1.6e-4 eV/A` for its legacy 256-point export; its scripts and input
  structure are archived in the
  [`mace-million` paper snapshot](https://github.com/ShiQiaoL/mace-million/tree/paper-d572103).
  The v4 fp32 result with 256 points is already small, and the corresponding
  fp64 256-point results agree (`6.15e-5 eV/A` here and `6.1e-5 eV/A` in the
  paper of Liu et al.). Because the fp32 error decreased while retaining the
  same 256-point grid, the larger legacy fp32 deviation was primarily caused by
  the inverse-based H1 affine arithmetic removed by format v4, rather than by
  the radial-grid density. Increasing the grid to 512 points further reduces
  interpolation error but is not required to address that legacy format issue.
  The benefit of a denser radial grid is workload-dependent and is generally
  more pronounced when structures sample short bonds, compressed environments,
  or close contacts, where radial derivatives vary rapidly. For those
  workloads, export with `--num-spline-points 512` and validate representative
  configurations.
- The serial `symmetrix/mace` pair style and the field-free `compute_H1` entry
  refuse MACEField models (the serial pair style crashed on them); MACEField
  runs through `symmetrix/mace/kk electric_field Ex Ey Ez` or the field entries.
- Fixed the LAMMPS pair styles' `mpi_message_passing` and
  `no_mpi_message_passing` modes, which omitted the first-interaction residual
  of residual-first models.


## 0.1.1 - 2026-09-22

- Added automatic installation of architecture-qualified accelerator backends.
- Improved LAMMPS MPI execution, including fixed-workspace and FP64 support.
- Hardened periodic neighbor-graph indexing for large flattened edge arrays.
- Updated public documentation and qualified performance summaries.

## 0.1.0 - 2026-09-16

Initial public Symmetrix-XL release.

- Added streamed-edge MACE and MACEField execution for reduced graph workspace.
- Added model-specialized host, CUDA, and HIP execution with runtime-compiled
  artifacts.
- Added separately installable CPU, CUDA, and HIP backend packages with runtime
  diagnostics.
- Added ASE calculators, ensemble evaluation, prediction heads, and LAMMPS pair
  styles.
- Added reproducible correctness, capacity, performance, and backend
  qualification harnesses.
